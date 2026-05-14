import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import swanlab


from marl_networks import RNNAgent, QMixer
from marl_env import CrossViewActiveEnv

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.npu.manual_seed_all(seed)

def train():
    
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    if world_size > 1:
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="hccl")
    
    device = torch.device(f'npu:{local_rank}')
    torch.npu.set_device(device)

    
    cfg_path = os.path.join(os.path.dirname(__file__), 'marl_config.yaml')
    args = load_config(cfg_path)
    setup_seed(42)

    
    if local_rank == 0:
        swanlab.init(
            project=args['project_name'], 
            name=args['experiment_name'], 
            config=args
        )

    
    if local_rank == 0:
        print(f"-> 正在 Rank {local_rank} 初始化 NPU 环境并加载真实特征...")
    
    feature_path = "./vit_features.pth" 
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"未找到特征文件 {feature_path}，请先运行 extract_features.py！")
    
    features = torch.load(feature_path, map_location='cpu')
    env = CrossViewActiveEnv(features, device)

    
    agent = RNNAgent(args['obs_shape'], args).to(device)
    mixer = QMixer(args).to(device)
    
    target_agent = RNNAgent(args['obs_shape'], args).to(device)
    target_mixer = QMixer(args).to(device)
    
    target_agent.load_state_dict(agent.state_dict())
    target_mixer.load_state_dict(mixer.state_dict())

    if world_size > 1:
        agent = torch.nn.parallel.DistributedDataParallel(agent, device_ids=[local_rank])
        mixer = torch.nn.parallel.DistributedDataParallel(mixer, device_ids=[local_rank])

    optimizer = torch.optim.Adam(
        list(agent.parameters()) + list(mixer.parameters()), 
        lr=args['lr']
    )

    if local_rank == 0:
        print(f"-> MARL 训练启动！智能体数: {args['n_agents']} (已启用动作掩码避免撞车)")

    total_epochs = 20000 
    
    
    for epoch in range(total_epochs):
        epsilon = max(0.05, 0.9 - epoch / 10000) 
        
        indices = torch.randint(0, 120, (args['batch_size'],)).to(device)
        h_idx = np.random.randint(0, 4) 
        
        obs, state = env.reset(indices, h_idx)
        
        hiddens = [torch.zeros(args['batch_size'], args['rnn_hidden_dim']).to(device) for _ in range(args['n_agents'])]
        
        
        
        avail_actions = torch.ones(args['batch_size'], 50).to(device)
        
        agent_qs = []
        chosen_actions = []

        for i in range(args['n_agents']):
            q_values, h_new = agent(obs, hiddens[i])
            
            
            
            q_values[avail_actions == 0] = -1e9
            
            
            if np.random.rand() < epsilon:
                
                rand_q = torch.rand_like(q_values)
                rand_q[avail_actions == 0] = -1e9
                action = torch.argmax(rand_q, dim=-1)
            else:
                action = torch.argmax(q_values, dim=-1)
            
            
            
            avail_actions.scatter_(1, action.unsqueeze(1), 0)
            
            agent_qs.append(torch.gather(q_values, 1, action.unsqueeze(1)))
            chosen_actions.append(action)
            hiddens[i] = h_new

        combined_agent_qs = torch.cat(agent_qs, dim=1) 
        actions = torch.stack(chosen_actions, dim=1) 
        
        reward, _ = env.step(actions)
        
        
        
        reward = reward.to(device) 

        q_tot = mixer(combined_agent_qs, state)
        loss = F.mse_loss(q_tot, reward)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        
        if epoch % args['target_update_interval'] == 0:
            m_a = agent.module if hasattr(agent, 'module') else agent
            m_m = mixer.module if hasattr(mixer, 'module') else mixer
            target_agent.load_state_dict(m_a.state_dict())
            target_mixer.load_state_dict(m_m.state_dict())

        
        if local_rank == 0 and epoch % 10 == 0:
            swanlab.log({
                "train/loss": loss.item(),
                "train/reward": reward.mean().item(),
                "train/epsilon": epsilon,
                "train/epoch": epoch
            })
            if epoch % 500 == 0:
                print(f"Epoch [{epoch}/{total_epochs}] | Reward: {reward.mean().item():.4f} | Loss: {loss.item():.4f}")

    
    if local_rank == 0:
        os.makedirs(args['save_dir'], exist_ok=True)
        save_path = os.path.join(args['save_dir'], "marl_agent_final_.pth")
        final_model = agent.module if hasattr(agent, 'module') else agent
        torch.save(final_model.state_dict(), save_path)
        print(f"-> 训练结束，策略网络已保存至: {save_path}")

    if world_size > 1:
        torch.distributed.destroy_process_group()

if __name__ == "__main__":
    train()