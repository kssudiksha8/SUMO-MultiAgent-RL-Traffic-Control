"""Unified training script for all 6 models with double.sumocfg"""
import argparse
import os
import sys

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
from src.utils.logger import save_metrics, append_log
import numpy as np


def discretize_action_indices(idx_array, act_dim, n_bins=5):
    """Map discrete index to continuous vector in [-1,1]^act_dim"""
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


def train_model(model_name, model, env, steps=2000, save_dir=None):
    """Train a single model"""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    rollouts = []
    episode_rewards = []
    obs = env.reset()
    total_steps = 0
    ep_rew = np.zeros(env.n_agents)
    
    # Track metrics
    all_waiting_times = []
    all_queue_lengths = []
    all_throughputs = []
    all_delays = []
    
    while total_steps < steps:
        if model_name in ('DQN', 'QMIX'):
            a_idx, _ = model.select_action(obs)
            if model_name == 'DQN':
                actions = discretize_action_indices(a_idx, env.action_space.shape[1], n_bins=5)
            else:
                actions = discretize_action_indices(a_idx, env.action_space.shape[1], n_bins=5)
            logp = None
        else:
            actions, logp = model.select_action(obs)
        
        next_obs, rewards, done, infos = env.step(actions)
        
        # Collect metrics
        if not env.mock and len(infos) > 0:
            metrics = infos.get(0, {})
            all_waiting_times.append(metrics.get('total_waiting_time', 0.0))
            if metrics.get('queue_length'):
                all_queue_lengths.append(metrics['queue_length'][-1] if isinstance(metrics['queue_length'], list) else metrics['queue_length'])
            all_throughputs.append(metrics.get('vehicles_passed', 0))
            all_delays.append(metrics.get('total_delay', 0.0))
        
        if model_name == 'DQN':
            model.store(obs, a_idx.reshape(-1,1), rewards.reshape(-1,1), next_obs, np.array([done]*env.n_agents).reshape(-1,1))
            model.update()
        elif model_name == 'QMIX':
            state = obs.reshape(-1)
            next_state = next_obs.reshape(-1)
            model.store(obs, a_idx.reshape(-1,1), rewards.reshape(-1,1), next_obs, np.array([done]*env.n_agents).reshape(-1,1), state, next_state)
            model.update()
        elif model_name == 'MADDPG':
            model.store(obs, actions, rewards, next_obs, done)
            model.update()
        else:
            rollouts.append({
                'obs': obs.copy(), 
                'actions': actions.copy(), 
                'logp': logp if logp is not None else np.zeros(env.n_agents), 
                'rewards': rewards, 
                'done': np.array([done]*env.n_agents)
            })
        
        ep_rew += rewards
        obs = next_obs
        total_steps += 1
        
        if done or total_steps >= steps:
            episode_rewards.append(ep_rew.sum())
            if save_dir:
                append_log(os.path.join(save_dir, f'{model_name}_episodes.json'), 
                          {'step': total_steps, 'episode_reward': float(ep_rew.sum())})
            ep_rew = np.zeros(env.n_agents)
            obs = env.reset()
            
            # Update models
            if model_name in ('MAPPO', 'GNN+RL') and len(rollouts) > 0:
                model.update(rollouts)
                rollouts = []
            elif model_name == 'A2C' and len(rollouts) > 0:
                returns = np.array([r['rewards'].sum() for r in rollouts])
                model.update(
                    np.concatenate([r['obs'] for r in rollouts], axis=0), 
                    np.concatenate([r['actions'] for r in rollouts], axis=0), 
                    np.repeat(returns, env.n_agents)
                )
                rollouts = []
        
        if total_steps % 100 == 0:
            print(f"  Step {total_steps}/{steps}, Episode Reward: {ep_rew.sum():.2f}")
    
    # Save model
    if save_dir:
        try:
            model_path = os.path.join(save_dir, f'{model_name}_final.pt')
            model.save(model_path)
            print(f"  Saved model to {model_path}")
        except Exception as e:
            print(f"  Warning: Failed to save model: {e}")
    
    # Save metrics
    metrics = {
        'episode_rewards': np.array(episode_rewards),
        'waiting_times': np.array(all_waiting_times) if all_waiting_times else np.array([0.0]),
        'queue_lengths': np.array(all_queue_lengths) if all_queue_lengths else np.array([0.0]),
        'throughputs': np.array(all_throughputs) if all_throughputs else np.array([0.0]),
        'delays': np.array(all_delays) if all_delays else np.array([0.0])
    }
    
    if save_dir:
        save_metrics(os.path.join(save_dir, f'{model_name}_metrics.npz'), metrics)
    
    print(f"  Training completed. Average reward: {np.mean(episode_rewards):.2f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Train all 6 RL models for traffic control')
    parser.add_argument('--sumo_cfg', type=str, default='Agents/double.sumocfg', 
                       help='Path to SUMO config file')
    parser.add_argument('--mock', type=lambda x: x.lower() == 'true', default=False,
                       help='Use mock environment (True/False)')
    parser.add_argument('--steps', type=int, default=2000, help='Training steps per model')
    parser.add_argument('--n_agents', type=int, default=2, help='Number of agents')
    parser.add_argument('--save_dir', type=str, default='results/training',
                       help='Directory to save results')
    parser.add_argument('--models', type=str, nargs='+', 
                       default=['MAPPO', 'GNN+RL', 'MADDPG', 'QMIX', 'A2C', 'DQN'],
                       help='Models to train')
    args = parser.parse_args()
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Check if SUMO config exists
    if not args.mock and not os.path.exists(args.sumo_cfg):
        print(f"Warning: SUMO config {args.sumo_cfg} not found. Using mock mode.")
        args.mock = True
    
    all_results = {}
    
    # Train each model
    for model_name in args.models:
        # Create environment
        env = SumoMultiAgentEnv(
            sumo_cfg=args.sumo_cfg if not args.mock else None,
            mock=args.mock,
            n_agents=args.n_agents,
            obs_dim=8,
            action_dim=2,
            max_steps=200
        )
        
        # Create model
        if model_name == 'MAPPO':
            model = MAPPO(obs_dim=8, act_dim=2, n_agents=args.n_agents)
        elif model_name == 'GNN+RL':
            model = GNNAgent(obs_dim=8, act_dim=2, n_agents=args.n_agents)
        elif model_name == 'MADDPG':
            model = MADDPG(obs_dim=8, act_dim=2, n_agents=args.n_agents)
        elif model_name == 'QMIX':
            model = QMIX(obs_dim=8, n_actions=25, n_agents=args.n_agents)
        elif model_name == 'A2C':
            model = A2CAgent(obs_dim=8, act_dim=2)
        elif model_name == 'DQN':
            model = DQNAgent(obs_dim=8, n_actions=25, n_agents=args.n_agents)
        else:
            print(f"Unknown model: {model_name}, skipping...")
            env.close()
            continue
        
        # Train
        metrics = train_model(model_name, model, env, steps=args.steps, save_dir=args.save_dir)
        all_results[model_name] = metrics
        
        env.close()
    
    # Save combined results for comparison
    save_dict = {}
    for algo, metrics in all_results.items():
        for key, value in metrics.items():
            save_dict[f'{algo}_{key}'] = value
    
    save_metrics(os.path.join(args.save_dir, 'all_models_metrics.npz'), save_dict)
    print(f"\n{'='*60}")
    print("All models trained successfully!")
    print(f"Results saved to: {args.save_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
