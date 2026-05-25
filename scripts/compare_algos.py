"""Run trainings for MAPPO, GNN+RL, MADDPG, QMIX, A2C, and DQN and save metrics for comparison."""
import os
import sys
import numpy as np

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.envs.sumo_env import SumoMultiAgentEnv
from src.agents.mappo import MAPPO
from src.agents.gnn_rl import GNNAgent
from src.agents.maddpg import MADDPG
from src.agents.qmix import QMIX
from src.agents.a2c import A2CAgent
from src.agents.dqn import DQNAgent
from src.utils.logger import save_metrics


def discretize_action_indices(idx_array, act_dim, n_bins=5):
    # map discrete index to continuous vector in [-1,1]^act_dim
    choices = np.linspace(-1.0, 1.0, n_bins)
    acts = []
    for idx in idx_array:
        coords = []
        x = int(idx)
        for d in range(act_dim):
            coords.append(choices[x % n_bins])
            x //= n_bins
        acts.append(coords[::-1])
    return np.array(acts, dtype=np.float32)


def run_agent(agent_name, agent, env, steps=500, skip_save_model=True):
    obs = env.reset()
    total_steps = 0
    episode_rewards = []
    ep_rew = np.zeros(env.n_agents)
    rollouts = []
    
    # Track metrics
    all_waiting_times = []
    all_queue_lengths = []
    all_throughputs = []
    all_delays = []

    while total_steps < steps:
        if agent_name in ('DQN', 'QMIX'):
            a_idx, _ = agent.select_action(obs)
            if agent_name == 'DQN':
                actions = discretize_action_indices(a_idx, env.action_space.shape[1], n_bins=5)
            else:
                # QMIX uses discrete actions, need to map to continuous
                actions = discretize_action_indices(a_idx, env.action_space.shape[1], n_bins=5)
            logp = None
        else:
            actions, logp = agent.select_action(obs)

        next_obs, rewards, done, infos = env.step(actions)
        
        # Collect metrics
        if not env.mock and len(infos) > 0:
            metrics = infos.get(0, {})
            all_waiting_times.append(metrics.get('total_waiting_time', 0.0))
            queue_data = metrics.get('queue_length', [])
            if isinstance(queue_data, list) and len(queue_data) > 0:
                all_queue_lengths.append(queue_data[-1])
            else:
                all_queue_lengths.append(queue_data if isinstance(queue_data, (int, float)) else 0)
            all_throughputs.append(metrics.get('vehicles_passed', 0))
            all_delays.append(metrics.get('total_delay', 0.0))

        if agent_name == 'DQN':
            # store per-agent transitions
            agent.store(obs, a_idx.reshape(-1,1), rewards.reshape(-1,1), next_obs, np.array([done]*env.n_agents).reshape(-1,1))
            agent.update()
        elif agent_name == 'QMIX':
            # QMIX needs state for mixing network
            state = obs.reshape(-1)
            next_state = next_obs.reshape(-1)
            agent.store(obs, a_idx.reshape(-1,1), rewards.reshape(-1,1), next_obs, np.array([done]*env.n_agents).reshape(-1,1), state, next_state)
            agent.update()
        elif agent_name == 'MADDPG':
            agent.store(obs, actions, rewards, next_obs, done)
            agent.update()
        else:
            rollouts.append({'obs': obs.copy(), 'actions': actions.copy(), 'logp': logp if logp is not None else np.zeros(env.n_agents), 'rewards': rewards, 'done': np.array([done]*env.n_agents)})

        ep_rew += rewards
        obs = next_obs
        total_steps += 1

        if done or total_steps >= steps:
            episode_rewards.append(ep_rew.sum())
            ep_rew = np.zeros(env.n_agents)
            obs = env.reset()
            
            # Update agents
            if agent_name in ('MAPPO', 'GNN+RL') and len(rollouts) > 0:
                agent.update(rollouts)
                rollouts = []
            elif agent_name == 'A2C' and len(rollouts) > 0:
                returns = np.array([r['rewards'].sum() for r in rollouts])
                agent.update(np.concatenate([r['obs'] for r in rollouts], axis=0), 
                           np.concatenate([r['actions'] for r in rollouts], axis=0), 
                           np.repeat(returns, env.n_agents))
                rollouts = []

    metrics_dict = {
        'episode_rewards': np.array(episode_rewards),
        'waiting_times': np.array(all_waiting_times) if all_waiting_times else np.array([0.0]),
        'queue_lengths': np.array(all_queue_lengths) if all_queue_lengths else np.array([0.0]),
        'throughputs': np.array(all_throughputs) if all_throughputs else np.array([0.0]),
        'delays': np.array(all_delays) if all_delays else np.array([0.0])
    }
    
    return metrics_dict


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--sumo_cfg', type=str, default=None, help='Path to SUMO config file (e.g., Agents/double.sumocfg)')
    parser.add_argument('--mock', type=lambda x: x.lower() == 'true', default=True, help='Use mock environment')
    parser.add_argument('--steps', type=int, default=1000, help='Training steps per algorithm')
    parser.add_argument('--n_agents', type=int, default=2, help='Number of agents')
    args = parser.parse_args()
    
    os.makedirs('results/compare', exist_ok=True)
    
    # Use double.sumocfg if provided, otherwise mock
    env = SumoMultiAgentEnv(
        sumo_cfg=args.sumo_cfg, 
        mock=args.mock, 
        n_agents=args.n_agents, 
        obs_dim=8, 
        action_dim=2, 
        max_steps=200
    )

    results = {}

    print("Training MAPPO...")
    mappo = MAPPO(obs_dim=8, act_dim=2, n_agents=args.n_agents)
    results['MAPPO'] = run_agent('MAPPO', mappo, env, steps=args.steps)
    env.close()
    env = SumoMultiAgentEnv(sumo_cfg=args.sumo_cfg, mock=args.mock, n_agents=args.n_agents, obs_dim=8, action_dim=2, max_steps=200)

    print("Training GNN+RL...")
    gnn_rl = GNNAgent(obs_dim=8, act_dim=2, n_agents=args.n_agents)
    results['GNN+RL'] = run_agent('GNN+RL', gnn_rl, env, steps=args.steps)
    env.close()
    env = SumoMultiAgentEnv(sumo_cfg=args.sumo_cfg, mock=args.mock, n_agents=args.n_agents, obs_dim=8, action_dim=2, max_steps=200)

    print("Training MADDPG...")
    maddpg = MADDPG(obs_dim=8, act_dim=2, n_agents=args.n_agents)
    results['MADDPG'] = run_agent('MADDPG', maddpg, env, steps=args.steps)
    env.close()
    env = SumoMultiAgentEnv(sumo_cfg=args.sumo_cfg, mock=args.mock, n_agents=args.n_agents, obs_dim=8, action_dim=2, max_steps=200)

    print("Training QMIX...")
    qmix = QMIX(obs_dim=8, n_actions=25, n_agents=args.n_agents)
    results['QMIX'] = run_agent('QMIX', qmix, env, steps=args.steps)
    env.close()
    env = SumoMultiAgentEnv(sumo_cfg=args.sumo_cfg, mock=args.mock, n_agents=args.n_agents, obs_dim=8, action_dim=2, max_steps=200)

    print("Training A2C...")
    a2c = A2CAgent(obs_dim=8, act_dim=2)
    results['A2C'] = run_agent('A2C', a2c, env, steps=args.steps)
    env.close()
    env = SumoMultiAgentEnv(sumo_cfg=args.sumo_cfg, mock=args.mock, n_agents=args.n_agents, obs_dim=8, action_dim=2, max_steps=200)

    print("Training DQN...")
    dqn = DQNAgent(obs_dim=8, n_actions=25, n_agents=args.n_agents)
    results['DQN'] = run_agent('DQN', dqn, env, steps=args.steps)
    env.close()

    # Flatten results for saving
    save_dict = {}
    for algo, metrics in results.items():
        for key, value in metrics.items():
            save_dict[f'{algo}_{key}'] = value
    
    # save metrics
    save_metrics('results/compare/compare_metrics.npz', save_dict)
    print('Saved compare metrics to results/compare/compare_metrics.npz')


if __name__ == '__main__':
    main()
