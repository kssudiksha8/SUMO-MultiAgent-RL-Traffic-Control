import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


def mlp(sizes, activation=nn.Tanh, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_sizes=(64,64)):
        super().__init__()
        self.net = mlp([obs_dim]+list(hidden_sizes)+[act_dim], activation=nn.ReLU, output_activation=nn.Tanh)

    def forward(self, x):
        return self.net(x)


class Critic(nn.Module):
    def __init__(self, global_obs_dim, hidden_sizes=(128,128)):
        super().__init__()
        self.net = mlp([global_obs_dim]+list(hidden_sizes)+[1], activation=nn.ReLU, output_activation=nn.Identity)

    def forward(self, x):
        return torch.squeeze(self.net(x), -1)


class MAPPO:
    def __init__(self, obs_dim, act_dim, n_agents, lr=3e-4, clip=0.2, gamma=0.99, epochs=4, device=None):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_agents = n_agents
        self.device = device or torch.device('cpu')

        # shared actor for agents
        self.actor = Actor(obs_dim, act_dim).to(self.device)
        # centralized critic takes concatenated observations
        self.critic = Critic(obs_dim * n_agents).to(self.device)

        self.optimizer = optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
        self.clip = clip
        self.gamma = gamma
        self.epochs = epochs

    def select_action(self, obs):
        # obs: (n_agents, obs_dim) numpy
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions = self.actor(obs_t)  # (n_agents, act_dim)
        # treat output as mean of Normal with fixed std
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
        # rollouts: list of dicts per step containing obs, actions, logp, rewards, dones
        obs = np.stack([r['obs'] for r in rollouts])  # (T, n_agents, obs_dim)
        acts = np.stack([r['actions'] for r in rollouts])
        logps = np.stack([r['logp'] for r in rollouts])
        rewards = np.stack([r['rewards'] for r in rollouts])  # (T, n_agents)
        dones = np.stack([r['done'] for r in rollouts])

        T = obs.shape[0]

        # compute global values
        obs_flat = torch.as_tensor(obs.reshape(T, -1), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            values = self.critic(obs_flat).cpu().numpy()  # (T,)

        # sum rewards across agents for centralized return
        rewards_sum = rewards.sum(axis=1)
        dones_any = dones.any(axis=1)
        returns = self.compute_returns(rewards_sum.tolist(), dones_any.tolist(), last_value=0.0)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        # Flatten per-agent observations for actor updates
        obs_agents = obs.reshape(T*self.n_agents, self.obs_dim)
        acts_agents = acts.reshape(T*self.n_agents, self.act_dim)
        old_logps = logps.reshape(T*self.n_agents)

        obs_agents_t = torch.as_tensor(obs_agents, dtype=torch.float32, device=self.device)
        acts_agents_t = torch.as_tensor(acts_agents, dtype=torch.float32, device=self.device)
        old_logps_t = torch.as_tensor(old_logps, dtype=torch.float32, device=self.device)

        # advantage per time step (shared for agents) = return - value
        values_t = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        adv = (returns_t - values_t).unsqueeze(1).repeat(1, self.n_agents).reshape(-1)

        for _ in range(self.epochs):
            # new log probs
            mu = self.actor(obs_agents_t)
            dist = Normal(mu, 0.1)
            new_logps = dist.log_prob(acts_agents_t).sum(-1)

            ratio = torch.exp(new_logps - old_logps_t)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv
            actor_loss = -torch.min(surr1, surr2).mean()

            # critic loss (MSE between returns and value)
            values_pred = self.critic(obs_flat)
            critic_loss = ((returns_t - values_pred)**2).mean()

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
