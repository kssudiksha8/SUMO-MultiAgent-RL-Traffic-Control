import numpy as np
import matplotlib.pyplot as plt
import os

def main():
    path = 'results/compare/compare_metrics.npz'
    if not os.path.exists(path):
        print('Metrics file not found:', path)
        return
    data = np.load(path)
    algos = data.files
    # collect arrays
    arrs = [np.array(data[k]) for k in algos]

    fig, axes = plt.subplots(1,2, figsize=(7,3))

    # Boxplot on left
    axes[0].boxplot(arrs, labels=algos, notch=True, patch_artist=True,
                    boxprops=dict(facecolor='lightgray', color='black'))
    axes[0].set_title('Reward Distribution')
    axes[0].set_ylabel('Episode Reward (sum across agents)')

    # Bar chart mean +/- std on right
    means = [a.mean() for a in arrs]
    stds = [a.std() for a in arrs]
    x = np.arange(len(algos))
    axes[1].bar(x, means, yerr=stds, capsize=4, color=['#4C72B0','#DD8452','#55A868','#C44E52'])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(algos)
    axes[1].set_title('Mean ± STD')

    plt.tight_layout()
    out = 'results/compare/compare_plot_alt.png'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=200)
    print('Saved alternative comparison plot to', out)

if __name__ == '__main__':
    main()
