"""Regenerate training performance graph with professional IEEE style"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.utils.logger import load_metrics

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


def regenerate_training_graph():
    """Regenerate training performance graph with professional IEEE style"""
    
    # Load metrics
    metrics_path = 'results/ieee_training/all_models_ieee_metrics.npz'
    if not os.path.exists(metrics_path):
        print(f"Error: Metrics file not found: {metrics_path}")
        return
    
    data = load_metrics(metrics_path)
    
    # Extract results for each algorithm
    algorithms = ['MAPPO', 'GNN+RL', 'MADDPG', 'QMIX', 'A2C', 'DQN']
    results = {}
    
    for algo in algorithms:
        episode_key = f'{algo}_episode_rewards'
        if episode_key in data:
            results[algo] = {'episode_rewards': data[episode_key]}
    
    if not results:
        print("No training data found!")
        return
    
    # Create professional IEEE-style graph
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
    
    # Save
    save_dir = 'results/ieee'
    os.makedirs(save_dir, exist_ok=True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'ieee_training_reward.pdf'), format='pdf', 
                bbox_inches='tight', pad_inches=0.1, dpi=300)
    plt.savefig(os.path.join(save_dir, 'ieee_training_reward.png'), format='png', 
                bbox_inches='tight', pad_inches=0.1, dpi=300)
    print("[OK] Regenerated training performance graph with professional IEEE style")
    print(f"  Saved to: {save_dir}/ieee_training_reward.pdf")
    print(f"  Saved to: {save_dir}/ieee_training_reward.png")
    plt.close()


if __name__ == '__main__':
    regenerate_training_graph()
