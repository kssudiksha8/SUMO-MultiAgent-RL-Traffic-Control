import numpy as np
import matplotlib.pyplot as plt
import os

def ieee_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 8,
        'axes.titlesize': 9,
        'axes.labelsize': 8,
        'legend.fontsize': 7,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'lines.linewidth': 1.0,
        'lines.markersize': 4,
        'figure.dpi': 300,
    })


def main():
    path = 'results/compare/compare_metrics.npz'
    if not os.path.exists(path):
        print('Metrics file not found:', path)
        return
    data = np.load(path)

    ieee_style()
    # IEEE two-column width ~3.5 inches; use slightly wider for readability
    fig, ax = plt.subplots(figsize=(3.5, 2.2))

    styles = {
        'MAPPO': {'marker':'s','linestyle':'-','color':'#1f77b4'},
        'PPO': {'marker':'o','linestyle':'--','color':'#ff7f0e'},
        'A2C': {'marker':'^','linestyle':':','color':'#2ca02c'},
        'DQN': {'marker':'D','linestyle':'-.','color':'#d62728'},
    }

    for k in data.files:
        vals = np.array(data[k])
        s = styles.get(k, {})
        ax.plot(vals, label=k, marker=s.get('marker','o'), linestyle=s.get('linestyle','-'), color=s.get('color',None),
                markeredgewidth=0.5, markerfacecolor='white')

    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Reward (sum across agents)')
    ax.set_title('Algorithm Comparison')
    # subtle grid as IEEE usually prefers clean figures
    ax.grid(axis='y', linestyle=':', linewidth=0.5, alpha=0.7)
    ax.legend(frameon=False, loc='best')
    plt.tight_layout()
    out = 'results/compare/compare_plot_ieee.png'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches='tight')
    print('Saved IEEE-style comparison plot to', out)

if __name__ == '__main__':
    main()
