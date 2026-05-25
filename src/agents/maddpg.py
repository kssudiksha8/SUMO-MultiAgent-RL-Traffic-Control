import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import random
from collections import deque


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_sizes=(128, 128)):
        super().__init__()
        self.net = mlp([obs_dim] + list(hidden_sizes) + [act_dim], 
                      activation=nn.ReLU, output_activation=nn.Tanh)

    def forward(self, x):
        return self.net(x)


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, n_agents, hidden_sizes=(128, 128)):
        super().__init__()
        # Centralized critic: takes all observations and actions
        input_dim = obs_dim * n_agents + act_dim * n_agents
        self.net = mlp([input_dim] + list(hidden_sizes) + [1], 
                      activation=nn.ReLU, output_activation=nn.Identity)

    def forward(self, obs_all, acts_all):
        # obs_all: (batch, n_agents, obs_dim)
        # acts_all: (batch, n_agents, act_dim)
        x = torch.cat([obs_all.reshape(obs_all.shape[0], -1),
                       acts_all.reshape(acts_all.shape[0], -1)], dim=-1)
        return self.net(x).squeeze(-1)


class MADDPG:
    def __init__(self, obs_dim, act_dim, n_agents, lr_actor=1e-4, lr_critic=1e-3, 
                 gamma=0.95, tau=0.01, device=None):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_agents = n_agents
        self.gamma = gamma
        self.tau = tau
        self.device = device or torch.device('cpu')
        
        # Actors and critics for each agent
        self.actors = [Actor(obs_dim, act_dim).to(self.device) for _ in range(n_agents)]
        self.critics = [Critic(obs_dim, act_dim, n_agents).to(self.device) for _ in range(n_agents)]
        
        # Target networks
        self.actors_target = [Actor(obs_dim, act_dim).to(self.device) for _ in range(n_agents)]
        self.critics_target = [Critic(obs_dim, act_dim, n_agents).to(self.device) for _ in range(n_agents)]
        
        # Copy weights to target networks
        for i in range(n_agents):
            self.actors_target[i].load_state_dict(self.actors[i].state_dict())
            self.critics_target[i].load_state_dict(self.critics[i].state_dict())
        
        # Optimizers
        self.actor_optimizers = [optim.Adam(self.actors[i].parameters(), lr=lr_actor) 
                                 for i in range(n_agents)]
        self.critic_optimizers = [optim.Adam(self.critics[i].parameters(), lr=lr_critic) 
                                  for i in range(n_agents)]
        
        # Replay buffer
        self.replay_buffer = deque(maxlen=100000)
        self.noise_scale = 0.1
        
    def select_action(self, obs, add_noise=True):
        # obs: (n_agents, obs_dim)
        actions = []
        for i in range(self.n_agents):
            obs_t = torch.as_tensor(obs[i], dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                action = self.actors[i](obs_t).squeeze(0).cpu().detach().numpy()
            if add_noise:
                action += np.random.normal(0, self.noise_scale, size=action.shape)
                action = np.clip(action, -1.0, 1.0)
            actions.append(action)
        return np.array(actions), None
    
    def store(self, obs, actions, rewards, next_obs, done):
        self.replay_buffer.append((obs.copy(), actions.copy(), rewards.copy(), 
                                  next_obs.copy(), done))
    
    def update(self, batch_size=64):
        if len(self.replay_buffer) < batch_size:
            return
        
        batch = random.sample(self.replay_buffer, batch_size)
        obs_batch = np.array([e[0] for e in batch])  # (batch, n_agents, obs_dim)
        acts_batch = np.array([e[1] for e in batch])  # (batch, n_agents, act_dim)
        rew_batch = np.array([e[2] for e in batch])  # (batch, n_agents)
        next_obs_batch = np.array([e[3] for e in batch])
        done_batch = np.array([e[4] for e in batch])
        
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        acts_t = torch.as_tensor(acts_batch, dtype=torch.float32, device=self.device)
        rew_t = torch.as_tensor(rew_batch, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs_batch, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done_batch, dtype=torch.float32, device=self.device)
        
        # Update each agent
        for i in range(self.n_agents):
            # Critic update
            with torch.no_grad():
                next_acts = []
                for j in range(self.n_agents):
                    next_acts.append(self.actors_target[j](next_obs_t[:, j]))
                next_acts_t = torch.stack(next_acts, dim=1)
                q_next = self.critics_target[i](next_obs_t, next_acts_t)
                target_q = rew_t[:, i] + self.gamma * q_next * (1.0 - done_t)
            
            q_pred = self.critics[i](obs_t, acts_t)
            critic_loss = ((q_pred - target_q) ** 2).mean()
            
            self.critic_optimizers[i].zero_grad()
            critic_loss.backward()
            self.critic_optimizers[i].step()
            
            # Actor update
            new_acts = []
            for j in range(self.n_agents):
                if j == i:
                    new_acts.append(self.actors[i](obs_t[:, j]))
                else:
                    new_acts.append(acts_t[:, j])
            new_acts_t = torch.stack(new_acts, dim=1)
            
            actor_loss = -self.critics[i](obs_t, new_acts_t).mean()
            
            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            self.actor_optimizers[i].step()
            
            # Soft update target networks
            for param, target_param in zip(self.actors[i].parameters(), 
                                          self.actors_target[i].parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
            for param, target_param in zip(self.critics[i].parameters(), 
                                          self.critics_target[i].parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, path):
        state = {
            'actors': [self.actors[i].state_dict() for i in range(self.n_agents)],
            'critics': [self.critics[i].state_dict() for i in range(self.n_agents)],
        }
        torch.save(state, path)
    
    def load(self, path):
        state = torch.load(path, map_location=self.device)
        for i in range(self.n_agents):
            self.actors[i].load_state_dict(state['actors'][i])
            self.critics[i].load_state_dict(state['critics'][i])
