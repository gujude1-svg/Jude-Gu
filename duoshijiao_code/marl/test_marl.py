import os
import yaml
import torch
import numpy as np
from marl_networks import RNNAgent

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def compute_metrics(query_feats, gallery_feats, query_labels, gallery_labels):
    """计算检索指标"""
    
    query_feats = query_feats.to(gallery_feats.device)
    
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
            
    return (recall_1 / num_queries) * 100, np.mean(aps) * 100

def test():
    
    cfg = load_config('marl_config.yaml')
    device = torch.device('npu:0' if torch.npu.is_available() else 'cpu')

    
    feature_path = "./vit_features.pth"
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"找不到特征文件 {feature_path}，请先运行 extract_features.py")
    
    print(f"-> 正在加载真实离线特征: {feature_path}")
    all_features = torch.load(feature_path, map_location='cpu')
    
    
    
    
    test_drone_feats = all_features['drone'][120:200]
    test_sat_feats = all_features['sat'][120:200]
    
    
    agent = RNNAgent(cfg['obs_shape'], cfg).to(device)
    model_path = os.path.join(cfg['save_dir'], "marl_agent_final.pth")
    if os.path.exists(model_path):
        
        state_dict = torch.load(model_path, map_location=device)
        agent.load_state_dict(state_dict)
        print(f"-> 成功加载 MARL 策略权重: {model_path}")
    else:
        print("警告：未找到权重，将使用随机初始化测试！")

    agent.eval()
    
    
    heights = ['150', '200', '250', '300']
    print(f"\n==== MARL-AVSF 性能评估 (真实特征 + 智能体数: {cfg['n_agents']}) ====")
    
    results_table = []
    
    with torch.no_grad():
        for h_idx, h_name in enumerate(heights):
            selected_drone_feats = []
            
            
            for s_idx in range(80):
                
                sat_obs = test_sat_feats[s_idx].unsqueeze(0).to(device)
                
                
                
                hiddens = [torch.zeros(1, cfg['rnn_hidden_dim']).to(device) for _ in range(cfg['n_agents'])]
                
                actions = []
                
                avail_actions = torch.ones(1, 50).to(device)
                
                for i in range(cfg['n_agents']):
                    q_values, h_new = agent(sat_obs, hiddens[i])
                    
                    
                    q_values[avail_actions == 0] = -1e9
                    action = torch.argmax(q_values, dim=-1).item()
                    actions.append(action)
                    
                    
                    avail_actions[0, action] = 0
                    hiddens[i] = h_new
                
                
                picked_feats = test_drone_feats[s_idx, h_idx, actions] 
                fused_feat = torch.mean(picked_feats, dim=0)
                fused_feat = torch.nn.functional.normalize(fused_feat, p=2, dim=-1)
                selected_drone_feats.append(fused_feat)
            
            
            query_feats = torch.stack(selected_drone_feats).to(device)
            gallery_feats = test_sat_feats.to(device)
            labels = torch.arange(80).to(device) 
            
            r1, ap = compute_metrics(query_feats, gallery_feats, labels, labels)
            results_table.append((h_name, r1, ap))
            
    
    print("-" * 35)
    print(f"| Height | Recall@1 |    AP    |")
    print("-" * 35)
    for h, r1, ap in results_table:
        print(f"|  {h}m  |  {r1:7.2f}% | {ap:7.2f}% |")
    print("-" * 35)

    avg_r1 = np.mean([x[1] for x in results_table])
    print(f"\n四高度平均 Recall@1: {avg_r1:.2f}%")

if __name__ == "__main__":
    test()