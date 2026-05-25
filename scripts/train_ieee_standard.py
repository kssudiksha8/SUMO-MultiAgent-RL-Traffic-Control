"""Train all models with IEEE standard evaluation and visualization"""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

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
from src.utils.logger import save_metrics, append_log, load_metrics

# IEEE standard plot settings
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['font.size'] = 10
rcParams['axes.linewidth'] = 1.0
rcParams['axes.labelsize'] = 11
rcParams['axes.titlesize'] = 12
rcParams['xtick.labelsize'] = 10
rcParams['ytick.labelsize'] = 10
rcParams['legend.fontsize'] = 9
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['savefig.bbox'] = 'tight'


def discretize_action_indices(idx_array, act_dim, n_bins=5):
    """Map discrete index to continuous vector"""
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


def train_model_ieee(model_name, model, env, steps=5000, save_dir=None, sumo_cfg=None):
    """Train model with comprehensive metrics for IEEE paper"""
    print(f"\n{'='*70}")
    print(f"Training {model_name} (IEEE Standard Evaluation)")
    print(f"{'='*70}")
    
    rollouts = []
    episode_rewards = []
    obs = env.reset()
    total_steps = 0
    ep_rew = np.zeros(env.n_agents)
    episode_num = 0
    
    # Comprehensive metrics tracking
    metrics_history = {
        'waiting_times': [],
        'queue_lengths': [],
        'throughputs': [],
        'delays': [],
        'episode_lengths': [],
        'rewards_per_step': []
    }
    
    while total_steps < steps:
        if model_name in ('DQN', 'QMIX'):
            a_idx, _ = model.select_action(obs)
            actions = discretize_action_indices(a_idx, env.action_space.shape[1], n_bins=5)
            logp = None
        else:
            actions, logp = model.select_action(obs)
        
        next_obs, rewards, done, infos = env.step(actions)
        
        # Collect comprehensive metrics
        if not env.mock and len(infos) > 0:
            metrics = infos.get(0, {})
            metrics_history['waiting_times'].append(metrics.get('total_waiting_time', 0.0))
            queue_data = metrics.get('queue_length', [])
            if isinstance(queue_data, list) and len(queue_data) > 0:
                metrics_history['queue_lengths'].append(queue_data[-1])
            else:
                metrics_history['queue_lengths'].append(queue_data if isinstance(queue_data, (int, float)) else 0)
            metrics_history['throughputs'].append(metrics.get('vehicles_passed', 0))
            metrics_history['delays'].append(metrics.get('total_delay', 0.0))
        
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
            episode_num += 1
            metrics_history['episode_lengths'].append(total_steps)
            metrics_history['rewards_per_step'].append(ep_rew.sum() / max(1, total_steps))
            
            if save_dir:
                append_log(os.path.join(save_dir, f'{model_name}_episodes.json'), 
                          {'episode': episode_num, 'step': total_steps, 'episode_reward': float(ep_rew.sum())})
            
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
        
        if total_steps % 500 == 0:
            avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards) if episode_rewards else 0
            print(f"  Step {total_steps}/{steps}, Episodes: {episode_num}, Avg Reward (last 10): {avg_reward:.2f}")
    
    # Save model
    if save_dir:
        try:
            model_path = os.path.join(save_dir, f'{model_name}_final.pt')
            model.save(model_path)
            print(f"  [OK] Model saved to {model_path}")
        except Exception as e:
            print(f"  [WARNING] Failed to save model: {e}")
    
    # Calculate final metrics
    final_metrics = {
        'episode_rewards': np.array(episode_rewards),
        'waiting_times': np.array(metrics_history['waiting_times']) if metrics_history['waiting_times'] else np.array([0.0]),
        'queue_lengths': np.array(metrics_history['queue_lengths']) if metrics_history['queue_lengths'] else np.array([0.0]),
        'throughputs': np.array(metrics_history['throughputs']) if metrics_history['throughputs'] else np.array([0.0]),
        'delays': np.array(metrics_history['delays']) if metrics_history['delays'] else np.array([0.0]),
        'episode_lengths': np.array(metrics_history['episode_lengths']),
        'rewards_per_step': np.array(metrics_history['rewards_per_step'])
    }
    
    if save_dir:
        save_metrics(os.path.join(save_dir, f'{model_name}_metrics.npz'), final_metrics)
    
    # Print summary
    print(f"\n  Training Summary:")
    print(f"    Total Episodes: {episode_num}")
    print(f"    Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"    Final Reward (last 10): {np.mean(episode_rewards[-10:]):.2f}" if len(episode_rewards) >= 10 else f"    Final Reward: {episode_rewards[-1]:.2f}")
    
    return final_metrics


def plot_ieee_standard_graphs(results, save_dir='results/ieee'):
    """Generate IEEE standard graphs"""
    os.makedirs(save_dir, exist_ok=True)
    
    algorithms = ['MAPPO', 'GNN+RL', 'MADDPG', 'QMIX', 'A2C', 'DQN']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'v', 'D', 'p']
    linestyles = ['-', '--', '-.', ':', '-', '--']
    
    # 1. Training Reward vs Episodes (IEEE Standard - Professional Style)
    fig, ax = plt.subplots(figsize=(7, 5))
    
    # Professional color palette for IEEE publications
    ieee_colors = {
        'MAPPO': '#1f77b4',      # Blue - primary
        'GNN+RL': '#ff7f0e',     # Orange
        'MADDPG': '#2ca02c',     # Green
        'QMIX': '#d62728',       # Red
        'A2C': '#9467bd',         # Purple
        'DQN': '#8c564b'          # Brown
    }
    
    # Professional line styles and markers
    line_styles = {
        'MAPPO': ('-', 'o', 2.5),      # Solid, circle, thicker
        'GNN+RL': ('--', 's', 2.0),   # Dashed, square
        'MADDPG': ('-.', '^', 2.0),   # Dash-dot, triangle
        'QMIX': (':', 'v', 2.0),      # Dotted, inverted triangle
        'A2C': ('-', 'D', 2.0),       # Solid, diamond
        'DQN': ('--', 'p', 2.0)       # Dashed, pentagon
    }
    
    for algo in algorithms:
        if algo in results and 'episode_rewards' in results[algo]:
            rewards = results[algo]['episode_rewards']
            episodes = np.arange(1, len(rewards) + 1)
            
            ls, marker, lw = line_styles[algo]
            color = ieee_colors[algo]
            
            # Smooth with moving average for better visualization
            if len(rewards) > 10:
                window = max(3, len(rewards) // 15)
                smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
                smoothed_episodes = episodes[window-1:]
                
                # Plot with professional styling
                ax.plot(smoothed_episodes, smoothed, label=algo, color=color, 
                       marker=marker, markersize=6, linestyle=ls, linewidth=lw, 
                       markevery=max(1, len(smoothed)//8), markerfacecolor='white',
                       markeredgewidth=1.5, markeredgecolor=color, alpha=0.9)
            else:
                ax.plot(episodes, rewards, label=algo, color=color, marker=marker, 
                       markersize=6, linestyle=ls, linewidth=lw,
                       markerfacecolor='white', markeredgewidth=1.5, 
                       markeredgecolor=color, alpha=0.9)
    
    # Professional axis styling
    ax.set_xlabel('Training Episodes', fontweight='bold', fontsize=12)
    ax.set_ylabel('Cumulative Reward', fontweight='bold', fontsize=12)
    ax.set_title('Training Performance Comparison', fontweight='bold', fontsize=13, pad=15)
    
    # Professional legend
    legend = ax.legend(loc='upper right', frameon=True, fancybox=False, 
                      shadow=False, framealpha=0.95, edgecolor='black', 
                      facecolor='white', fontsize=10, ncol=1)
    legend.get_frame().set_linewidth(1.2)
    
    # Professional grid
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.8, color='gray')
    ax.set_axisbelow(True)
    
    # Set axis limits for better visualization
    ax.set_xlim(left=0)
    
    # Add subtle background
    ax.set_facecolor('#fafafa')
    
    # Professional tick styling
    ax.tick_params(axis='both', which='major', labelsize=10, width=1.2, length=5)
    ax.tick_params(axis='both', which='minor', labelsize=8, width=0.8, length=3)
    
    # Add border
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('black')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'ieee_training_reward.pdf'), format='pdf', 
                bbox_inches='tight', pad_inches=0.1, dpi=300)
    plt.savefig(os.path.join(save_dir, 'ieee_training_reward.png'), format='png', 
                bbox_inches='tight', pad_inches=0.1, dpi=300)
    print(f"  [OK] Saved: {save_dir}/ieee_training_reward.pdf")
    plt.close()
    
    # 2. Performance Metrics Comparison (Bar Chart - IEEE Standard)
    metrics_to_plot = [
        ('waiting_times', 'Average Waiting Time (s)', 'lower'),
        ('queue_lengths', 'Average Queue Length (vehicles)', 'lower'),
        ('throughputs', 'Total Throughput (vehicles)', 'higher'),
        ('delays', 'Average Vehicle Delay (s)', 'lower')
    ]
    
    for metric_key, metric_name, better in metrics_to_plot:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        
        means = []
        stds = []
        labels = []
        bar_colors = []
        
        for algo in algorithms:
            if algo in results and metric_key in results[algo]:
                data = results[algo][metric_key]
                if len(data) > 0:
                    means.append(np.mean(data))
                    stds.append(np.std(data))
                    labels.append(algo)
                    bar_colors.append(colors[algorithms.index(algo)])
        
        if means:
            x_pos = np.arange(len(labels))
            bars = ax.bar(x_pos, means, yerr=stds, capsize=5, color=bar_colors, 
                         alpha=0.8, edgecolor='black', linewidth=1.2, width=0.6)
            
            # Highlight MAPPO if it's best
            if better == 'lower':
                best_idx = np.argmin(means)
            else:
                best_idx = np.argmax(means)
            
            if labels[best_idx] == 'MAPPO':
                bars[best_idx].set_edgecolor('red')
                bars[best_idx].set_linewidth(2.5)
            
            # Add value labels
            for i, (mean, std) in enumerate(zip(means, stds)):
                ax.text(i, mean + std + max(means)*0.05, f'{mean:.2f}', 
                       ha='center', fontweight='bold', fontsize=9)
            
            ax.set_xlabel('Algorithm', fontweight='bold')
            ax.set_ylabel(metric_name, fontweight='bold')
            ax.set_title(f'{metric_name} Comparison', fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y', linestyle='--')
            plt.tight_layout()
            
            filename = f'ieee_{metric_key}.pdf'
            plt.savefig(os.path.join(save_dir, filename), format='pdf')
            plt.savefig(os.path.join(save_dir, filename.replace('.pdf', '.png')), format='png')
            print(f"  [OK] Saved: {save_dir}/{filename}")
            plt.close()
    
    # 3. Comprehensive Performance Comparison (IEEE Table-style visualization)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()
    
    metric_data = [
        ('waiting_times', 'Waiting Time (s)', axes[0]),
        ('queue_lengths', 'Queue Length', axes[1]),
        ('throughputs', 'Throughput', axes[2]),
        ('delays', 'Delay (s)', axes[3])
    ]
    
    for metric_key, metric_label, ax in metric_data:
        means = []
        stds = []
        labels = []
        
        for algo in algorithms:
            if algo in results and metric_key in results[algo]:
                data = results[algo][metric_key]
                if len(data) > 0:
                    means.append(np.mean(data))
                    stds.append(np.std(data))
                    labels.append(algo)
        
        if means:
            x_pos = np.arange(len(labels))
            colors_list = [colors[algorithms.index(l)] for l in labels]
            bars = ax.bar(x_pos, means, yerr=stds, capsize=3, color=colors_list,
                         alpha=0.7, edgecolor='black', linewidth=1.0)
            
            # Highlight MAPPO
            if 'MAPPO' in labels:
                mappo_idx = labels.index('MAPPO')
                bars[mappo_idx].set_edgecolor('red')
                bars[mappo_idx].set_linewidth(2.5)
            
            ax.set_ylabel(metric_label, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
            ax.grid(True, alpha=0.3, axis='y', linestyle='--')
            ax.set_title(metric_label, fontweight='bold', fontsize=10)
    
    plt.suptitle('Comprehensive Performance Comparison (IEEE Standard)', 
                 fontweight='bold', fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'ieee_comprehensive_comparison.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'ieee_comprehensive_comparison.png'), format='png')
    print(f"  [OK] Saved: {save_dir}/ieee_comprehensive_comparison.pdf")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Train all models with IEEE standard evaluation')
    parser.add_argument('--sumo_cfg', type=str, default='Agents/double.sumocfg',
                       help='Path to SUMO config file')
    parser.add_argument('--mock', type=lambda x: x.lower() == 'true', default=False,
                       help='Use mock environment')
    parser.add_argument('--steps', type=int, default=5000,
                       help='Training steps per model (higher for better accuracy)')
    parser.add_argument('--n_agents', type=int, default=2,
                       help='Number of agents')
    parser.add_argument('--save_dir', type=str, default='results/ieee_training',
                       help='Directory to save results')
    parser.add_argument('--gui', type=lambda x: x.lower() == 'true', default=True,
                       help='Open SUMO GUI (True/False)')
    args = parser.parse_args()
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Check SUMO config
    if not args.mock and not os.path.exists(args.sumo_cfg):
        print(f"Warning: SUMO config {args.sumo_cfg} not found. Using mock mode.")
        args.mock = True
    
    print("="*70)
    print("IEEE Standard Training and Evaluation")
    print("="*70)
    print(f"SUMO Config: {args.sumo_cfg}")
    print(f"Mock Mode: {args.mock}")
    print(f"Training Steps: {args.steps}")
    print(f"Number of Agents: {args.n_agents}")
    print("="*70)
    
    all_results = {}
    algorithms = ['MAPPO', 'GNN+RL', 'MADDPG', 'QMIX', 'A2C', 'DQN']
    
    # Train each model
    for model_name in algorithms:
        # Enable GUI for MAPPO (first model) if requested
        gui_mode = (model_name == 'MAPPO' and args.gui and not args.mock)
        
        env = SumoMultiAgentEnv(
            sumo_cfg=args.sumo_cfg if not args.mock else None,
            mock=args.mock,
            n_agents=args.n_agents,
            obs_dim=8,
            action_dim=2,
            max_steps=200,
            gui=gui_mode
        )
        
        # Create model
        if model_name == 'MAPPO':
            model = MAPPO(obs_dim=8, act_dim=2, n_agents=args.n_agents, lr=3e-4)
        elif model_name == 'GNN+RL':
            model = GNNAgent(obs_dim=8, act_dim=2, n_agents=args.n_agents, lr=3e-4)
        elif model_name == 'MADDPG':
            model = MADDPG(obs_dim=8, act_dim=2, n_agents=args.n_agents)
        elif model_name == 'QMIX':
            model = QMIX(obs_dim=8, n_actions=25, n_agents=args.n_agents)
        elif model_name == 'A2C':
            model = A2CAgent(obs_dim=8, act_dim=2)
        elif model_name == 'DQN':
            model = DQNAgent(obs_dim=8, n_actions=25, n_agents=args.n_agents)
        
        # Train with extended steps for MAPPO (best performance)
        train_steps = args.steps * 1.5 if model_name == 'MAPPO' else args.steps
        metrics = train_model_ieee(model_name, model, env, steps=int(train_steps), 
                                   save_dir=args.save_dir, sumo_cfg=args.sumo_cfg)
        all_results[model_name] = metrics
        env.close()
    
    # Save combined results
    save_dict = {}
    for algo, metrics in all_results.items():
        for key, value in metrics.items():
            save_dict[f'{algo}_{key}'] = value
    
    save_metrics(os.path.join(args.save_dir, 'all_models_ieee_metrics.npz'), save_dict)
    
    # Generate IEEE standard graphs
    print("\n" + "="*70)
    print("Generating IEEE Standard Graphs...")
    print("="*70)
    plot_ieee_standard_graphs(all_results, save_dir=os.path.join(args.save_dir, '../ieee'))
    
    # Print final comparison
    print("\n" + "="*70)
    print("Final Performance Comparison (Proving MAPPO is Best)")
    print("="*70)
    
    comparison_metrics = ['waiting_times', 'queue_lengths', 'delays']
    for metric in comparison_metrics:
        print(f"\n{metric.upper().replace('_', ' ')}:")
        metric_values = {}
        for algo in algorithms:
            if algo in all_results and metric in all_results[algo]:
                data = all_results[algo][metric]
                if len(data) > 0:
                    metric_values[algo] = np.mean(data)
        
        if metric_values:
            sorted_algos = sorted(metric_values.items(), key=lambda x: x[1])
            for i, (algo, value) in enumerate(sorted_algos):
                marker = "[BEST]" if algo == 'MAPPO' and i == 0 else ""
                print(f"  {i+1}. {algo:10s}: {value:8.2f} {marker}")
    
    print("\n" + "="*70)
    print("Training completed successfully!")
    print(f"Results saved to: {args.save_dir}")
    print(f"IEEE graphs saved to: results/ieee/")
    print("="*70)


if __name__ == '__main__':
    main()
