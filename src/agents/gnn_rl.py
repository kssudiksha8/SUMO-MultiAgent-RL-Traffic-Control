import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


class GCNLayer(nn.Module):
    """Simple Graph Convolutional Layer"""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
    
    def forward(self, x, adj):
        # x: (n_nodes, input_dim)
        # adj: (n_nodes, n_nodes) adjacency matrix
        # Simple GCN: H' = ReLU(A * H * W)
        support = self.linear(x)
        output = torch.matmul(adj, support)
        return torch.relu(output)


class GCNEncoder(nn.Module):
    """Graph Convolutional Network for encoding road network structure"""
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super().__init__()
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.convs.append(GCNLayer(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNLayer(hidden_dim, hidden_dim))
        self.output_dim = hidden_dim
    
    def forward(self, x, adj=None):
        # x: (n_nodes, input_dim)
        # adj: (n_nodes, n_nodes) adjacency matrix
        if adj is None:
            # Default: fully connected graph with self-loops
            n = x.shape[0]
            adj = torch.eye(n, device=x.device) + torch.ones(n, n, device=x.device)
            adj = adj / adj.sum(dim=1, keepdim=True)  # Normalize
        
        for i, conv in enumerate(self.convs):
            x = conv(x, adj)
        return x


class GNNActor(nn.Module):
    """Actor network that uses GCN for feature extraction"""
    def __init__(self, obs_dim, act_dim, gnn_hidden=64, mlp_hidden=(128, 128)):
        super().__init__()
        # Simple graph: each agent is a node, fully connected
        # For simplicity, we'll use a simplified GNN that processes local + neighbor info
        self.gnn = GCNEncoder(obs_dim, gnn_hidden, num_layers=2)
        
        # MLP for action output
        layers = []
        sizes = [gnn_hidden] + list(mlp_hidden) + [act_dim]
        for j in range(len(sizes)-1):
            layers += [nn.Linear(sizes[j], sizes[j+1]), 
                      nn.ReLU() if j < len(sizes)-2 else nn.Tanh()]
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, obs, adj=None):
        # obs: (n_agents, obs_dim)
        # Encode with GNN
        x = self.gnn(obs, adj)
        # x should be (n_agents, hidden_dim) after GNN
        return self.mlp(x)


class GNNCritic(nn.Module):
    """Centralized critic using GNN"""
    def __init__(self, obs_dim, act_dim, n_agents, gnn_hidden=64, mlp_hidden=(128, 128)):
        super().__init__()
        self.gnn = GCNEncoder(obs_dim + act_dim, gnn_hidden, num_layers=2)
        layers = []
        sizes = [gnn_hidden] + list(mlp_hidden) + [1]
        for j in range(len(sizes)-1):
            layers += [nn.Linear(sizes[j], sizes[j+1]),
                      nn.ReLU() if j < len(sizes)-2 else nn.Identity()]
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, obs, actions, adj=None):
        # Concatenate obs and actions
        x = torch.cat([obs, actions], dim=-1)
        # Encode with GNN
        x = self.gnn(x, adj)
        # Global pooling for centralized value (mean over agents)
        x = x.mean(dim=0) if x.shape[0] > 1 else x.squeeze(0)
        return self.mlp(x).squeeze(-1)


class GNNAgent:
    """GNN-based RL agent using MAPPO-style training"""
    def __init__(self, obs_dim, act_dim, n_agents, lr=3e-4, clip=0.2, 
                 gamma=0.99, epochs=4, device=None):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_agents = n_agents
        self.device = device or torch.device('cpu')
        
        self.actor = GNNActor(obs_dim, act_dim).to(self.device)
        self.critic = GNNCritic(obs_dim, act_dim, n_agents).to(self.device)
        
        self.optimizer = optim.Adam(list(self.actor.parameters()) + 
                                   list(self.critic.parameters()), lr=lr)
        self.clip = clip
        self.gamma = gamma
        self.epochs = epochs
    
    def select_action(self, obs):
        # obs: (n_agents, obs_dim)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions = self.actor(obs_t)  # (n_agents, act_dim)
        std = 0.1
        dist = Normal(actions, std)
        sampled = dist.sample()
        logp = dist.log_prob(sampled).sum(-1)
        return sampled.detach().cpu().numpy(), logp.detach().cpu().numpy()
    
    def compute_returns(self, rewards, dones, last_value=0.0):
        returns = []
        R = last_value
        for r, d in zip(reversed(rewards), reversed(dones)):
            R = r + self.gamma * R * (1.0 - float(d))
            returns.insert(0, R)
        return returns
    
    def update(self, rollouts):
        obs = np.stack([r['obs'] for r in rollouts])  # (T, n_agents, obs_dim)
        acts = np.stack([r['actions'] for r in rollouts])
        logps = np.stack([r['logp'] for r in rollouts])
        rewards = np.stack([r['rewards'] for r in rollouts])  # (T, n_agents)
        dones = np.stack([r['done'] for r in rollouts])
        
        T = obs.shape[0]
        
        # Compute values using GNN critic
        obs_flat = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        acts_flat = torch.as_tensor(acts, dtype=torch.float32, device=self.device)
        
        with torch.no_grad():
            values = []
            for t in range(T):
                val = self.critic(obs_flat[t], acts_flat[t])
                values.append(val.item())
            values = np.array(values)
        
        # Sum rewards across agents
        rewards_sum = rewards.sum(axis=1)
        dones_any = dones.any(axis=1)
        returns = self.compute_returns(rewards_sum.tolist(), dones_any.tolist(), last_value=0.0)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        
        # Flatten for actor updates
        obs_agents = obs.reshape(T*self.n_agents, self.obs_dim)
        acts_agents = acts.reshape(T*self.n_agents, self.act_dim)
        old_logps = logps.reshape(T*self.n_agents)
        
        obs_agents_t = torch.as_tensor(obs_agents, dtype=torch.float32, device=self.device)
        acts_agents_t = torch.as_tensor(acts_agents, dtype=torch.float32, device=self.device)
        old_logps_t = torch.as_tensor(old_logps, dtype=torch.float32, device=self.device)
        
        values_t = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        adv = (returns_t - values_t).unsqueeze(1).repeat(1, self.n_agents).reshape(-1)
        
        for _ in range(self.epochs):
            # New log probs
            mu = self.actor(obs_agents_t)
            dist = Normal(mu, 0.1)
            new_logps = dist.log_prob(acts_agents_t).sum(-1)
            
            ratio = torch.exp(new_logps - old_logps_t)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv
            actor_loss = -torch.min(surr1, surr2).mean()
            
            # Critic loss
            values_pred = []
            for t in range(T):
                val = self.critic(obs_flat[t], acts_flat[t])
                values_pred.append(val)
            values_pred = torch.stack(values_pred)
            critic_loss = ((returns_t - values_pred)**2).mean()
            
            loss = actor_loss + 0.5 * critic_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
    
    def save(self, path):
        torch.save({'actor': self.actor.state_dict(), 
                   'critic': self.critic.state_dict()}, path)
    
    def load(self, path):
        data = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(data['actor'])
        self.critic.load_state_dict(data['critic'])
