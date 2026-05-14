import torch
import torch.nn as nn
import torch.nn.functional as F

class RNNAgent(nn.Module):
    """
    针对昇腾 NPU 优化的手动实现版 GRU 智能体。
    避开了 nn.GRUCell 在某些 NPU 版本上的算子冲突。
    """
    def __init__(self, input_shape, args):
        super(RNNAgent, self).__init__()
        self.args = args
        hidden_dim = args['rnn_hidden_dim']
        
        
        self.fc1 = nn.Linear(input_shape, hidden_dim)
        
        
        
        self.w_rz = nn.Linear(hidden_dim, hidden_dim * 2)
        self.u_rz = nn.Linear(hidden_dim, hidden_dim * 2)
        
        
        self.w_n = nn.Linear(hidden_dim, hidden_dim)
        self.u_n = nn.Linear(hidden_dim, hidden_dim)
        
        
        self.fc2 = nn.Linear(hidden_dim, args['n_actions'])

    def init_hidden(self):
        
        return torch.zeros(1, self.args['rnn_hidden_dim'])

    def forward(self, inputs, h_in):
        x = F.relu(self.fc1(inputs)) 
        h_in = h_in.reshape(-1, self.args['rnn_hidden_dim'])

        
        gate_x = self.w_rz(x)
        gate_h = self.u_rz(h_in)
        
        r_x, z_x = gate_x.chunk(2, 1)
        r_h, z_h = gate_h.chunk(2, 1)
        
        r = torch.sigmoid(r_x + r_h) 
        z = torch.sigmoid(z_x + z_h) 
        
        n_x = self.w_n(x)
        n_h = self.u_n(h_in)
        n = torch.tanh(n_x + r * n_h) 
        
        h_new = (1 - z) * n + z * h_in 
        
        q = self.fc2(h_new)
        return q, h_new

class QMixer(nn.Module):
    """QMIX 混合网络：实现价值分解"""
    def __init__(self, args):
        super(QMixer, self).__init__()
        self.args = args
        self.n_agents = args['n_agents']
        self.state_shape = args['state_shape']
        self.embed_dim = args['mixing_embed_dim']

        
        self.hyper_w1 = nn.Linear(self.state_shape, self.embed_dim * self.n_agents)
        self.hyper_w2 = nn.Linear(self.state_shape, self.embed_dim)

        
        self.hyper_b1 = nn.Linear(self.state_shape, self.embed_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(self.state_shape, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 1)
        )

    def forward(self, agent_qs, states):
        
        
        bs = agent_qs.size(0)
        states = states.reshape(-1, self.state_shape)
        agent_qs = agent_qs.view(-1, 1, self.n_agents)

        
        w1 = torch.abs(self.hyper_w1(states))
        w1 = w1.view(-1, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(states).view(-1, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs, w1) + b1)

        
        w2 = torch.abs(self.hyper_w2(states))
        w2 = w2.view(-1, self.embed_dim, 1)
        b2 = self.hyper_b2(states).view(-1, 1, 1)

        q_tot = torch.bmm(hidden, w2) + b2
        return q_tot.view(bs, -1)