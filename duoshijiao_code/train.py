
import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import transforms
import swanlab

try:
    import torch_npu
    from torch.npu.amp import autocast, GradScaler
except ImportError:
    from torch.cuda.amp import autocast, GradScaler

from cross_view_net import CrossViewNet
from sues_dataset import SUES200Dataset
from distributed import setup_ddp, cleanup_ddp, is_main_process

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def compute_metrics(query_feats, gallery_feats, query_labels, gallery_labels):
    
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


def evaluate(model, dataloader, device):
    model.eval()
    drone_feats, sat_feats = [], []
    all_labels = []
    
    print("-> 正在提取测试集特征并进行验证...")
    with torch.no_grad():
        for drone_img, sat_img, labels in dataloader:
            drone_img = drone_img.to(device, non_blocking=True)
            sat_img = sat_img.to(device, non_blocking=True)
            
            
            d_feat = model(drone_img)
            s_feat = model(sat_img)
            
            drone_feats.append(d_feat.cpu())
            sat_feats.append(s_feat.cpu())
            all_labels.append(labels.cpu())
            
    drone_feats = torch.cat(drone_feats, dim=0)
    sat_feats = torch.cat(sat_feats, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    
    r1, ap = compute_metrics(drone_feats, sat_feats, all_labels, all_labels)
    return r1, ap

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='train_config.yaml')
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print(f"未找到 {args.config}，进入独立测试模式(跳过实际训练循环)")
        return
    cfg = load_config(args.config)

    is_ddp = setup_ddp()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f'npu:{local_rank}' if 'npu' in str(torch.device('npu' if torch.npu.is_available() else 'cpu')) else f'cuda:{local_rank}')

    if is_main_process():
        swanlab.init(project=cfg['project_name'], name=cfg['experiment_name'], config=cfg)

    
    train_transform = transforms.Compose([
        transforms.Resize((384, 384)), 
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(384, padding=8),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    
    test_transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = SUES200Dataset(root_dir=cfg['data_root'], height=cfg['height'], mode='train', transform=train_transform)
    test_dataset = SUES200Dataset(root_dir=cfg['data_root'], height=cfg['height'], mode='test', transform=test_transform)
    
    sampler = DistributedSampler(train_dataset) if is_ddp else None
    
    train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], sampler=sampler, shuffle=(sampler is None), num_workers=cfg['num_workers'], pin_memory=True)
    
    
    test_loader = DataLoader(test_dataset, batch_size=cfg['batch_size'] * 2, shuffle=False, num_workers=cfg['num_workers'], pin_memory=True)

    model = CrossViewNet(backbone_name=cfg['backbone'], embed_dim=cfg['embed_dim'], num_classes=cfg['num_classes'], pretrained_path=cfg.get('pretrained_path', None), img_size=384).to(device)

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)

    criterion = nn.CrossEntropyLoss().to(device)
    
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if 'classifier' in name or 'fc1' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)
            
    lr = float(cfg['learning_rate'])
    weight_decay = float(cfg['weight_decay'])
    optimizer = optim.SGD([
        {'params': backbone_params, 'lr': lr * 0.1},
        {'params': head_params, 'lr': lr}
    ], momentum=float(cfg['momentum']), weight_decay=weight_decay)

    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 80], gamma=0.1)
    scaler = GradScaler() 

    best_r1 = 0.0 
    os.makedirs(cfg['save_dir'], exist_ok=True)

    for epoch in range(cfg['epochs']):
        if is_ddp: sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        
        for step, (drone_img, sat_img, labels) in enumerate(train_loader):
            drone_img = drone_img.to(device, non_blocking=True)
            sat_img = sat_img.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            with autocast():
                drone_pred, sat_pred = model(drone_img, sat_img)
                loss_d = criterion(drone_pred, labels)
                loss_s = criterion(sat_pred, labels)
                loss = loss_d + loss_s

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

            if is_main_process() and step % 10 == 0:
                swanlab.log({
                    "train/batch_loss": loss.item(),
                    "train/loss_drone": loss_d.item(),
                    "train/loss_sat": loss_s.item(),
                    "train/lr": optimizer.param_groups[0]['lr']
                })

        scheduler.step()
        
        
        if is_main_process():
            avg_epoch_loss = epoch_loss / max(1, len(train_loader))
            print(f"\n[Epoch {epoch+1}/{cfg['epochs']}] 训练 Loss: {avg_epoch_loss:.4f}")
            swanlab.log({"train/epoch_loss": avg_epoch_loss}, step=epoch+1)
            
            
            r1, ap = evaluate(model.module if is_ddp else model, test_loader, device)
            
            
            print(f"[验证结果] Recall@1: {r1:.2f}%, AP: {ap:.2f}%")
            
            
            swanlab.log({"val/Recall@1": r1, "val/AP": ap}, step=epoch+1)
            
            
            if r1 > best_r1:
                print(f"🌟 发现新最优模型！Recall@1 从 {best_r1:.2f}% 提升至 {r1:.2f}%")
                best_r1 = r1
                best_save_path = os.path.join(cfg['save_dir'], "best_model_.pth")
                torch.save(model.module.state_dict() if is_ddp else model.state_dict(), best_save_path)
                print(f"💾 已将当前权重保存至: {best_save_path}\n")

    cleanup_ddp()

if __name__ == '__main__':
    train()