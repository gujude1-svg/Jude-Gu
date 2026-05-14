import os
import argparse
import yaml
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

try:
    import torch_npu
except ImportError:
    pass

from cross_view_net import CrossViewNet
from sues_dataset import SUES200Dataset

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def compute_metrics(query_feats, gallery_feats, query_labels, gallery_labels):
    """
    计算检索指标: Recall@1 和 Average Precision (AP)
    """
    
    sim_matrix = torch.matmul(query_feats, gallery_feats.T)
    
    
    sorted_indices = torch.argsort(sim_matrix, dim=-1, descending=True)
    
    recall_1 = 0.0
    aps = []
    num_queries = query_feats.size(0)
    
    for i in range(num_queries):
        
        y_true = (gallery_labels[sorted_indices[i]] == query_labels[i]).int()
        
        
        if y_true[0] == 1:
            recall_1 += 1
            
        
        relevant_positions = torch.nonzero(y_true).squeeze(-1) + 1
        if len(relevant_positions) > 0:
            precision_at_k = torch.arange(1, len(relevant_positions) + 1, device=y_true.device).float() / relevant_positions.float()
            aps.append(precision_at_k.mean().item())
        else:
            aps.append(0.0)
            
    recall_1 = (recall_1 / num_queries) * 100
    mean_ap = (sum(aps) / max(1, len(aps))) * 100
    return recall_1, mean_ap

def extract_features(model, dataloader, device):
    """
    提取特征，并自动对卫星图进行去重，构建干净的 Query 和 Gallery 库
    """
    model.eval()
    drone_feats = []
    drone_labels = []
    
    
    sat_feats_dict = {} 
    
    print("-> 正在提取测试集特征，请稍候...")
    with torch.no_grad():
        for step, (drone_img, sat_img, labels) in enumerate(dataloader):
            drone_img = drone_img.to(device, non_blocking=True)
            sat_img = sat_img.to(device, non_blocking=True)
            
            
            d_feat = model(drone_img)
            s_feat = model(sat_img)
            
            
            drone_feats.append(d_feat.cpu())
            drone_labels.append(labels.cpu())
            
            
            labels_np = labels.cpu().numpy()
            s_feat_cpu = s_feat.cpu()
            for i, lbl in enumerate(labels_np):
                if lbl not in sat_feats_dict:
                    sat_feats_dict[lbl] = s_feat_cpu[i]
                    
            if (step + 1) % 50 == 0:
                print(f"   已处理 {step + 1} 个 Batch...")

    
    drone_feats = torch.cat(drone_feats, dim=0)
    drone_labels = torch.cat(drone_labels, dim=0)
    
    
    sat_labels = torch.tensor(list(sat_feats_dict.keys()))
    sat_feats = torch.stack(list(sat_feats_dict.values()), dim=0)
    
    print(f"-> 提取完成！无人机图像数量: {drone_feats.size(0)}, 独立卫星图像数量: {sat_feats.size(0)}\n")
    return drone_feats, drone_labels, sat_feats, sat_labels

def test():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='train_config.yaml', help='配置文件路径')
    parser.add_argument('--height', type=str, default=None, help='覆盖配置文件中的高度测试 (如 150m, 200m 或 all)')
    args = parser.parse_args()

    cfg = load_config(args.config)
    
    
    test_height = args.height if args.height else cfg['height']

    
    if 'npu' in str(torch.device('npu' if torch.npu.is_available() else 'cpu')):
        device = torch.device('npu:0')
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
    print(f"==== SUES-200 测试评估开始 ====")
    print(f"计算设备: {device}")
    print(f"测试高度: {test_height}")

    
    best_model_path = os.path.join(cfg['save_dir'], "best_model.pth")
    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f"未找到最优模型权重: {best_model_path}，请确认训练是否成功保存。")
    
    model = CrossViewNet(
        backbone_name=cfg['backbone'], 
        embed_dim=cfg['embed_dim'], 
        num_classes=cfg['num_classes'],
        pretrained_path=best_model_path,
        img_size=384 
    ).to(device)
    
    print(f"-> 正在加载最优模型权重: {best_model_path}")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    print("-> 权重加载成功！\n")

    
    test_transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = SUES200Dataset(root_dir=cfg['data_root'], height=test_height, mode='test', transform=test_transform)
    
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=cfg['num_workers'])

    
    drone_feats, drone_labels, sat_feats, sat_labels = extract_features(model, test_loader, device)

    
    print("==== 评估结果 ====")
    
    r1_ds, ap_ds = compute_metrics(drone_feats, sat_feats, drone_labels, sat_labels)
    print(f"🎯 [Task 1: Drone -> Satellite]")
    print(f"   Recall@1 : {r1_ds:.2f}%")
    print(f"   AP       : {ap_ds:.2f}%\n")
    
    
    r1_sd, ap_sd = compute_metrics(sat_feats, drone_feats, sat_labels, drone_labels)
    print(f"🎯 [Task 2: Satellite -> Drone]")
    print(f"   Recall@1 : {r1_sd:.2f}%")
    print(f"   AP       : {ap_sd:.2f}%")
    print("==================\n")

if __name__ == "__main__":
    test()