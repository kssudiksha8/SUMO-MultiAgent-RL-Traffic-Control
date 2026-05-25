import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """Individual Q-network for each agent"""
    def __init__(self, obs_dim, n_actions, hidden_sizes=(128, 128)):
        super().__init__()
        self.net = mlp([obs_dim] + list(hidden_sizes) + [n_actions], 
                      activation=nn.ReLU, output_activation=nn.Identity)
    
    def forward(self, x):
        return self.net(x)


class MixingNetwork(nn.Module):
    """Mixing network that combines individual Q-values"""
    def __init__(self, n_agents, state_dim, hidden_dim=64):
        super().__init__()
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        
        # Hypernetworks for mixing weights
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim * n_agents),
            nn.ReLU()
        )
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU()
        )
        self.hyper_b1 = nn.Linear(state_dim, hidden_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, q_values, state):
        # q_values: (batch, n_agents)
        # state: (batch, state_dim) - global state
        batch_size = q_values.shape[0]
        
        # First layer
        w1 = torch.abs(self.hyper_w1(state))
        w1 = w1.view(batch_size, self.n_agents, self.hidden_dim)
        b1 = self.hyper_b1(state)
        b1 = b1.view(batch_size, 1, self.hidden_dim)
        
        hidden = torch.bmm(q_values.unsqueeze(1), w1) + b1
        hidden = torch.relu(hidden)
        
        # Second layer
        w2 = torch.abs(self.hyper_w2(state))
        w2 = w2.view(batch_size, self.hidden_dim, 1)
        b2 = self.hyper_b2(state)
        b2 = b2.view(batch_size, 1, 1)
        
        q_total = torch.bmm(hidden, w2) + b2
        return q_total.squeeze(-1).squeeze(-1)


class QMIX:
    def __init__(self, obs_dim, n_actions, n_agents, state_dim=None, 
                 lr=5e-4, gamma=0.99, device=None):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.n_agents = n_agents
        self.gamma = gamma
        self.device = device or torch.device('cpu')
        
        # State dimension for mixing network (concatenated observations)
        if state_dim is None:
            state_dim = obs_dim * n_agents
        
        # Individual Q-networks for each agent
        self.q_networks = [QNetwork(obs_dim, n_actions).to(self.device) 
                          for _ in range(n_agents)]
        self.q_targets = [QNetwork(obs_dim, n_actions).to(self.device) 
                          for _ in range(n_agents)]
        
        # Copy weights to target networks
        for i in range(n_agents):
            self.q_targets[i].load_state_dict(self.q_networks[i].state_dict())
        
        # Mixing network
        self.mixing_net = MixingNetwork(n_agents, state_dim).to(self.device)
        self.mixing_target = MixingNetwork(n_agents, state_dim).to(self.device)
        self.mixing_target.load_state_dict(self.mixing_net.state_dict())
        
        # Optimizer
        params = list(self.mixing_net.parameters())
        for q_net in self.q_networks:
            params += list(q_net.parameters())
        self.optimizer = optim.RMSprop(params, lr=lr)
        
        # Replay buffer
        self.replay_buffer = deque(maxlen=50000)
        self.eps = 1.0
        self.eps_min = 0.05
        self.eps_decay = 0.9995
    
    def select_action(self, obs):
        # obs: (n_agents, obs_dim)
        actions = []
        for i in range(self.n_agents):
            if random.random() < self.eps:
                action = random.randrange(self.n_actions)
            else:
                obs_t = torch.as_tensor(obs[i], dtype=torch.float32, device=self.device).unsqueeze(0)
                q_values = self.q_networks[i](obs_t)
                action = q_values.argmax().item()
            actions.append(action)
        return np.array(actions), None
    
    def store(self, obs, actions, rewards, next_obs, done, state=None, next_state=None):
        if state is None:
            state = obs.reshape(-1)
        if next_state is None:
            next_state = next_obs.reshape(-1)
        self.replay_buffer.append((obs.copy(), actions.copy(), rewards.copy(), 
                                  next_obs.copy(), done, state.copy(), next_state.copy()))
    
    def update(self, batch_size=32):
        if len(self.replay_buffer) < batch_size:
            return
        
        batch = random.sample(self.replay_buffer, batch_size)
        obs_batch = np.array([e[0] for e in batch])  # (batch, n_agents, obs_dim)
        acts_batch = np.array([e[1] for e in batch])  # (batch, n_agents) or (batch, n_agents, 1)
        rew_batch = np.array([e[2] for e in batch])  # (batch, n_agents)
        next_obs_batch = np.array([e[3] for e in batch])
        done_batch = np.array([e[4] for e in batch])
        state_batch = np.array([e[5] for e in batch])  # (batch, state_dim)
        next_state_batch = np.array([e[6] for e in batch])
        
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        # Handle actions - they might be (batch, n_agents, 1) or (batch, n_agents)
        acts_batch_flat = acts_batch.reshape(acts_batch.shape[0], -1)
        if acts_batch_flat.shape[1] == self.n_agents:
            acts_t = torch.as_tensor(acts_batch_flat, dtype=torch.long, device=self.device)
        else:
            # If it's (batch, n_agents, 1), squeeze
            acts_t = torch.as_tensor(acts_batch_flat[:, :self.n_agents], dtype=torch.long, device=self.device)
        rew_t = torch.as_tensor(rew_batch, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs_batch, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done_batch, dtype=torch.float32, device=self.device)
        state_t = torch.as_tensor(state_batch, dtype=torch.float32, device=self.device)
        next_state_t = torch.as_tensor(next_state_batch, dtype=torch.float32, device=self.device)
        
        # Compute Q-values for current state
        q_values = []
        for i in range(self.n_agents):
            q_vals = self.q_networks[i](obs_t[:, i])  # (batch, n_actions)
            # acts_t is (batch, n_agents), extract action for agent i
            act_idx = acts_t[:, i].long().view(-1, 1)  # (batch, 1)
            q_selected = q_vals.gather(1, act_idx)  # (batch, 1)
            q_values.append(q_selected.squeeze(1))  # (batch,)
        q_values = torch.stack(q_values, dim=1)  # (batch, n_agents)
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = []
            for i in range(self.n_agents):
                next_q_vals = self.q_targets[i](next_obs_t[:, i])
                next_q_values.append(next_q_vals.max(1)[0])
            next_q_values = torch.stack(next_q_values, dim=1)  # (batch, n_agents)
            
            # Total reward (sum across agents)
            total_rew = rew_t.sum(dim=1)  # (batch,)
            total_q_next = self.mixing_target(next_q_values, next_state_t)
            # done_t might be (batch, n_agents) or (batch,), handle both
            if done_t.dim() > 1:
                done_t = done_t.any(dim=1).float()  # (batch,)
            target_q_total = total_rew + self.gamma * total_q_next * (1.0 - done_t)
        
        # Current total Q-value
        q_total = self.mixing_net(q_values, state_t)
        
        # Loss
        loss = ((q_total - target_q_total) ** 2).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.optimizer.param_groups[0]['params'], 10.0)
        self.optimizer.step()
        
        # Update epsilon
        self.eps = max(self.eps_min, self.eps * self.eps_decay)
        
        # Soft update target networks
        tau = 0.01
        for i in range(self.n_agents):
            for param, target_param in zip(self.q_networks[i].parameters(), 
                                          self.q_targets[i].parameters()):
                target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
        
        for param, target_param in zip(self.mixing_net.parameters(), 
                                      self.mixing_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    
    def save(self, path):
        state = {
            'q_networks': [self.q_networks[i].state_dict() for i in range(self.n_agents)],
            'mixing_net': self.mixing_net.state_dict(),
        }
        torch.save(state, path)
    
    def load(self, path):
        state = torch.load(path, map_location=self.device)
        for i in range(self.n_agents):
            self.q_networks[i].load_state_dict(state['q_networks'][i])
            self.q_targets[i].load_state_dict(state['q_networks'][i])
        self.mixing_net.load_state_dict(state['mixing_net'])
        self.mixing_target.load_state_dict(state['mixing_net'])
