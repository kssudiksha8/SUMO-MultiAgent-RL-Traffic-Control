import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)


class A2CAgent:
    def __init__(self, obs_dim, act_dim, lr=3e-4, device=None):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device or torch.device('cpu')
        self.actor = mlp([obs_dim, 128, 128, act_dim]).to(self.device)
        self.critic = mlp([obs_dim, 128, 128, 1]).to(self.device)
        self.optimizer = optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)

    def select_action(self, obs):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mu = self.actor(obs_t)
        dist = Normal(mu, 0.1)
        act = dist.sample()
        logp = dist.log_prob(act).sum(-1)
        return act.detach().cpu().numpy(), logp.detach().cpu().numpy()

    def update(self, obs, actions, returns):
        obs_t = torch.as_tensor(obs.reshape(-1, self.obs_dim), dtype=torch.float32, device=self.device)
        acts_t = torch.as_tensor(actions.reshape(-1, self.act_dim), dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        mu = self.actor(obs_t)
        dist = Normal(mu, 0.1)
        logp = dist.log_prob(acts_t).sum(-1)
        values = self.critic(obs_t).squeeze(-1)
        adv = returns_t - values
        actor_loss = -(logp * adv.detach()).mean()
        critic_loss = adv.pow(2).mean()
        loss = actor_loss + 0.5 * critic_loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    
    def save(self, path):
        torch.save({'actor': self.actor.state_dict(), 'critic': self.critic.state_dict()}, path)
    
    def load(self, path):
        data = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(data['actor'])
        self.critic.load_state_dict(data['critic'])