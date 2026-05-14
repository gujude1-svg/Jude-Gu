
import os
import torch
from PIL import Image
from torch.utils.data import Dataset

class SUES200Dataset(Dataset):
    def __init__(self, root_dir, height='all', mode='train', transform=None):
        super(SUES200Dataset, self).__init__()
        self.root_dir = root_dir
        
        self.height = height.replace('m', '').lower() 
        self.mode = mode
        self.transform = transform
        self.data_pairs = self._parse_dataset()
        
        print(f"==> SUES200Dataset [{mode}]: 成功加载 {len(self.data_pairs)} 组数据对 (高度模式: {self.height})")

    def _parse_dataset(self):
        pairs = []
        drone_root = os.path.join(self.root_dir, 'drone_view_512')
        sat_root = os.path.join(self.root_dir, 'satellite-view')
        
        if not os.path.exists(drone_root) or not os.path.exists(sat_root):
            print(f"警告：找不到无人机或卫星图的根目录 {self.root_dir}")
            return pairs

        
        target_heights = ['150', '200', '250', '300'] if self.height == 'all' else [self.height]
            
        for scene_folder in sorted(os.listdir(drone_root)):
            scene_id = int(scene_folder) 
            
            if self.mode == 'train' and scene_id > 120:
                continue
            if self.mode == 'test' and scene_id <= 120:
                continue
                
            sat_dir = os.path.join(sat_root, scene_folder)
            if not os.path.exists(sat_dir):
                continue
                
            sat_path = None
            for f in os.listdir(sat_dir):
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif')):
                    sat_path = os.path.join(sat_dir, f)
                    break
                    
            if sat_path is None:
                continue
            
            
            for h in target_heights:
                drone_dir = os.path.join(drone_root, scene_folder, h)
                if not os.path.exists(drone_dir):
                    continue
                    
                for drone_img in os.listdir(drone_dir):
                    if not drone_img.lower().endswith(('.png', '.jpg', '.jpeg')): 
                        continue
                    
                    drone_path = os.path.join(drone_dir, drone_img)
                    label_id = scene_id - 1 
                    
                    pairs.append({
                        'drone': drone_path,
                        'sat': sat_path,
                        'label': label_id
                    })
                
        return pairs

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        item = self.data_pairs[idx]
        drone_img = Image.open(item['drone']).convert('RGB')
        sat_img = Image.open(item['sat']).convert('RGB')
        label = item['label']

        if self.transform:
            drone_img = self.transform(drone_img)
            sat_img = self.transform(sat_img)

        return drone_img, sat_img, label

if __name__ == "__main__":
    real_path = "/data/CxW/SUES-200-512x512" 
    
    train_dataset = SUES200Dataset(root_dir=real_path, height='all', mode='train')
    if len(train_dataset) > 0:
        print(f"验证成功！总数据量应为 24000 (120场景 * 4高度 * 50张): 实际加载 {len(train_dataset)}")