import os
import glob
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm




def get_feature_extractor(checkpoint_path, device):
    """
    加载你训练好的跨视角特征提取网络 (CrossViewNet)。
    """
    
    from cross_view_net import CrossViewNet
    
    
    
    
    model = CrossViewNet(num_classes=120, img_size=384, pretrained_path=checkpoint_path)
    
    
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        
        
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        
        try:
            
            model.load_state_dict(new_state_dict, strict=False)
            print(f"-> 成功加载特征提取网络完整权重: {checkpoint_path}")
        except Exception as e:
            print(f"-> [报错] 权重加载失败，请检查结构: {e}")
            raise e
    else:
        print(f"-> [严重警告] 未找到权重文件 {checkpoint_path}，将使用随机特征！")

    model = model.to(device)
    model.eval()
    return model




def extract():
    device = torch.device('npu:0' if torch.npu.is_available() else 'cpu')
    
    
    data_root = "/data/CxW/SUES-200-512x512" 
    checkpoint_path = "./checkpoints/best_model.pth"
    output_path = "./marl/vit_features.pth_"
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    
    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    
    model = get_feature_extractor(checkpoint_path, device)

    num_scenes = 200
    heights = ['150', '200', '250', '300']
    valid_exts = ('.jpg', '.jpeg', '.png', '.tif', '.bmp')

    
    all_drone_feats = torch.zeros(num_scenes, 4, 50, 512) 
    all_sat_feats = torch.zeros(num_scenes, 512)

    print("==================================================")
    print(" 🚀 开始基于真实模型与目录提取 SUES-200 全量特征")
    print("==================================================")

    with torch.no_grad():
        
        
        
        print("\n[1/2] 正在提取卫星图特征...")
        for i in tqdm(range(num_scenes)):
            scene_id = i + 1 
            
            sat_folder = os.path.join(data_root, 'satellite-view', f'{scene_id:04d}')
            
            sat_img_path = None
            if os.path.isdir(sat_folder):
                files = sorted(glob.glob(os.path.join(sat_folder, '*')))
                files = [f for f in files if f.lower().endswith(valid_exts)]
                if len(files) > 0:
                    sat_img_path = files[0]
            
            if sat_img_path is not None:
                img = Image.open(sat_img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                
                feat = model(img_tensor) 
                all_sat_feats[i] = feat.cpu().squeeze()
            else:
                print(f"缺失卫星图数据: {sat_folder}")

        
        
        
        print("\n[2/2] 正在提取无人机多高度特征...")
        for h_idx, h_val in enumerate(heights):
            print(f" -> 正在处理高度: {h_val}m")
            for i in tqdm(range(num_scenes), leave=False):
                scene_id = i + 1
                
                drone_folder = os.path.join(data_root, 'drone_view_512', f'{scene_id:04d}', h_val)
                
                if not os.path.isdir(drone_folder):
                    continue

                drone_files = sorted(glob.glob(os.path.join(drone_folder, '*')))
                drone_files = [f for f in drone_files if f.lower().endswith(valid_exts)]
                
                batch_imgs = []
                valid_indices = []
                
                for view_idx, img_path in enumerate(drone_files[:50]):
                    img = Image.open(img_path).convert('RGB')
                    batch_imgs.append(transform(img))
                    valid_indices.append(view_idx)
                
                if len(batch_imgs) > 0:
                    batch_tensor = torch.stack(batch_imgs).to(device)
                    
                    
                    feats = model(batch_tensor)
                    
                    for idx_in_batch, original_view_idx in enumerate(valid_indices):
                        all_drone_feats[i, h_idx, original_view_idx] = feats[idx_in_batch].cpu()

    
    
    
    if torch.sum(torch.abs(all_sat_feats)) == 0:
        print("\n[致命错误] 卫星图特征全为 0，请检查图片是否成功读取！")
        return
        
    print("\n-> 正在保存特征矩阵到磁盘...")
    torch.save({
        'drone': all_drone_feats, 
        'sat': all_sat_feats
    }, output_path)
    
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"🎉 提取完美结束！真实特征文件已生成: {output_path} (大小约 {file_size_mb:.2f} MB)")

if __name__ == "__main__":
    extract()