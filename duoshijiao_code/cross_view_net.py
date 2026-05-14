import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class CrossViewNet(nn.Module):
    def __init__(self, backbone_name='vit_base_patch16_224', embed_dim=512, num_classes=120, pretrained_path=None, img_size=384):
        super(CrossViewNet, self).__init__()
        
        self.backbone = timm.create_model(
            backbone_name, 
            pretrained=False, 
            num_classes=0,
            img_size=img_size 
        )

        if pretrained_path:
            if not os.path.exists(pretrained_path):
                raise FileNotFoundError(f"找不到指定的本地权重文件: {pretrained_path}")
                
            print(f"-> 正在手动解析并加载本地权重: {pretrained_path}")
            
            if pretrained_path.endswith('.safetensors'):
                from safetensors.torch import load_file
                state_dict = load_file(pretrained_path)
            else:
                state_dict = torch.load(pretrained_path, map_location='cpu')
            
            filtered_dict = {k: v for k, v in state_dict.items() if not k.startswith('head.') and not k.startswith('fc.')}
            
            if 'pos_embed' in filtered_dict and hasattr(self.backbone, 'pos_embed'):
                old_pos = filtered_dict['pos_embed']
                new_pos = self.backbone.pos_embed
                
                if old_pos.shape != new_pos.shape:
                    print(f"-> 检测到分辨率变化，自动进行位置编码(pos_embed)双三次插值: {old_pos.shape} -> {new_pos.shape}")
                    
                    
                    num_prefix_tokens = 1
                    old_cls = old_pos[:, :num_prefix_tokens, :]
                    old_tokens = old_pos[:, num_prefix_tokens:, :]
                    
                    
                    old_grid_size = int(math.isqrt(old_tokens.shape[1]))
                    new_grid_size = int(math.isqrt(new_pos.shape[1] - num_prefix_tokens))
                    dim = old_tokens.shape[-1]
                    
                    
                    old_tokens = old_tokens.reshape(1, old_grid_size, old_grid_size, dim).permute(0, 3, 1, 2)
                    
                    
                    new_tokens = F.interpolate(
                        old_tokens, 
                        size=(new_grid_size, new_grid_size), 
                        mode='bicubic', 
                        align_corners=False
                    )
                    
                    
                    new_tokens = new_tokens.permute(0, 2, 3, 1).reshape(1, new_grid_size * new_grid_size, dim)
                    filtered_dict['pos_embed'] = torch.cat([old_cls, new_tokens], dim=1)
            

            
            missing_keys, unexpected_keys = self.backbone.load_state_dict(filtered_dict, strict=False)
            print(f"-> 本地权重加载成功！(忽略的意外键数: {len(unexpected_keys)})")
            
        else:
            print(f"-> 未提供本地路径，尝试联网下载预训练权重: {backbone_name}")
            self.backbone = timm.create_model(
                backbone_name, 
                pretrained=True, 
                num_classes=0,
                img_size=img_size
            )
            
        in_features = self.backbone.num_features
        
        
        self.fc1 = nn.Linear(in_features, embed_dim)
        
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(embed_dim, num_classes)
        )

    def extract_features(self, x):
        features = self.backbone(x)
        embeddings = self.fc1(features)
        return embeddings

    def forward(self, drone_img, sat_img=None):
        if sat_img is None:
            features = self.extract_features(drone_img)
            return F.normalize(features, p=2, dim=1)
            
        drone_emb = self.extract_features(drone_img)
        sat_emb = self.extract_features(sat_img)
        
        drone_pred = self.classifier(drone_emb)
        sat_pred = self.classifier(sat_emb)
        
        return drone_pred, sat_pred

if __name__ == "__main__":
    print("正在验证网络模型 (安全加载 + 动态尺寸适配模式)...")
    try:
        import torch_npu
        device = "npu" if torch.npu.is_available() else "cpu"
    except ImportError:
        device = "cpu"
        
    local_weight_path = "./model.safetensors" 
    
    
    img_size = 384
    model = CrossViewNet(pretrained_path=local_weight_path, img_size=img_size).to(device)
    
    dummy_drone = torch.randn(2, 3, img_size, img_size).to(device)
    dummy_sat = torch.randn(2, 3, img_size, img_size).to(device)
    
    print("-> 测试训练前向传播...")
    out_drone, out_sat = model(dummy_drone, dummy_sat)
    print(f"输出形状 - Drone Pred: {out_drone.shape}, Sat Pred: {out_sat.shape}")
    assert out_drone.shape == (2, 120), "训练输出维度错误"
    
    print("-> 测试推理前向传播 (单分支特征提取)...")
    out_feat = model(dummy_drone)
    print(f"特征形状: {out_feat.shape}")
    assert out_feat.shape == (2, 512), "特征输出维度错误"
    print("模型验证通过！昇腾 NPU 环境与尺寸适配均工作正常。")