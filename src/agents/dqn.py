import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReplayBuffer:
    def __init__(self, size=10000):
        self.size = size
        self.buf = []

    def add(self, item):
        self.buf.append(item)
        if len(self.buf) > self.size:
            self.buf.pop(0)

    def sample(self, batch_size):
        idx = random.sample(range(len(self.buf)), batch_size)
        return [self.buf[i] for i in idx]


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)


class DQNAgent:
    def __init__(self, obs_dim, n_actions, n_agents=1, lr=1e-3, device=None):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.device = device or torch.device('cpu')
        self.net = mlp([obs_dim, 128, 128, n_actions]).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)
        self.replay = ReplayBuffer(5000)
        self.gamma = 0.99
        self.eps = 0.2

    def select_action(self, obs):
        # obs: (n_agents, obs_dim)
        obses = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        q = self.net(obses)  # (n_agents, n_actions)
        if random.random() < self.eps:
            a_idx = np.array([random.randrange(self.n_actions) for _ in range(q.shape[0])])
        else:
            a_idx = q.argmax(dim=1).cpu().numpy()
        # map discrete to continuous actions later in runner
        return a_idx, None

    def store(self, s, a, r, s2, done):
        self.replay.add((s, a, r, s2, done))

    def update(self, batch_size=64):
        if len(self.replay.buf) < batch_size:
            return
        batch = self.replay.sample(batch_size)
        s, a, r, s2, d = zip(*batch)
        s = torch.as_tensor(np.concatenate(s, axis=0), dtype=torch.float32, device=self.device)
        a = torch.as_tensor(np.concatenate(a, axis=0).reshape(-1), dtype=torch.long, device=self.device)
        r = torch.as_tensor(np.concatenate(r, axis=0).reshape(-1), dtype=torch.float32, device=self.device)
        s2 = torch.as_tensor(np.concatenate(s2, axis=0), dtype=torch.float32, device=self.device)
        d = torch.as_tensor(np.concatenate(d, axis=0).reshape(-1), dtype=torch.float32, device=self.device)

        q_all = self.net(s)
        q = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
        q_next = self.net(s2).max(1)[0].detach()
        target = r + self.gamma * q_next * (1.0 - d)
        loss = ((q - target)**2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def save(self, path):
        torch.save(self.net.state_dict(), path)
