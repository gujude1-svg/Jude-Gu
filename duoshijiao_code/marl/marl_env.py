import torch
import torch.nn.functional as F

class CrossViewActiveEnv:
    """
    基于离线特征的跨视角主动挑选环境
    主要用于 MARL 训练，无需读取原图，极大提升训练速度
    """
    def __init__(self, offline_features, device):
        
        
        
        self.drone_feats = offline_features['drone'].to(device)
        self.sat_feats = offline_features['sat'].to(device)
        self.device = device
        self.num_scenes = self.drone_feats.shape[0]

        
        self.current_scenes = None
        self.current_height = None

    def reset(self, scene_indices, height_idx):
        """
        在每个 Episode 开始时，重置当前观测场景
        """
        
        self.current_scenes = scene_indices.to(self.device)
        self.current_height = height_idx
        
        
        
        obs = self.sat_feats[self.current_scenes]
        state = self.sat_feats[self.current_scenes]
        
        return obs, state

    def step(self, actions):
        """
        执行智能体给出的动作，计算特征融合结果并返回 Reward
        actions shape: [batch_size, n_agents]
        """
        batch_size = actions.shape[0]
        n_agents = actions.shape[1]
        
        
        sat_batch = self.sat_feats[self.current_scenes] 
        
        
        agent_feats_list = []
        for b in range(batch_size):
            scene_idx = self.current_scenes[b]
            view_indices = actions[b] 
            
            
            feats = self.drone_feats[scene_idx, self.current_height, view_indices]
            agent_feats_list.append(feats)
            
        
        agent_feats_tensor = torch.stack(agent_feats_list)
        
        
        fused_feat = torch.mean(agent_feats_tensor, dim=1) 
        fused_feat = F.normalize(fused_feat, p=2, dim=-1) 
        
        
        
        joint_sim = torch.sum(fused_feat * sat_batch, dim=-1) 

        
        
        
        
        individual_sims = torch.bmm(agent_feats_tensor, sat_batch.unsqueeze(2)).squeeze(2)
        
        
        max_individual_sim = torch.max(individual_sims, dim=1)[0] 
        
        
        
        
        reward = (joint_sim - max_individual_sim) * 10.0
        
        
        
        reward = torch.where(joint_sim > 0.8, reward + 2.0, reward)
        
        
        reward = reward.unsqueeze(1)
        
        done = True 
        return reward, done