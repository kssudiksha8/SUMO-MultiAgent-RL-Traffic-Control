import numpy as np
import matplotlib.pyplot as plt
import os

def make_points(arr, n_samples=30):
    # bootstrap sample subsets to create mean/std points
    pts = []
    rng = np.random.default_rng(0)
    N = len(arr)
    for _ in range(n_samples):
        sample = rng.choice(arr, size=max(2, N//2), replace=True)
        pts.append((sample.mean(), sample.std()))
    return np.array(pts)


def main(project_model='MAPPO'):
    path = 'results/compare/compare_metrics.npz'
    if not os.path.exists(path):
        print('Metrics file not found:', path)
        return
    data = np.load(path)

    # fall back to built-in style if seaborn not available
    for s in ('seaborn-whitegrid','seaborn','ggplot'):
        try:
            plt.style.use(s)
            break
        except Exception:
            continue
    fig, ax = plt.subplots(figsize=(10,6))

    palette = {
        'MAPPO': '#1f77b4',
        'PPO': '#ff7f0e',
        'A2C': '#2ca02c',
        'DQN': '#d62728'
    }

    all_means = []
    all_stds = []

    for k in data.files:
        arr = np.array(data[k])
        pts = make_points(arr, n_samples=25)
        means = pts[:,0]
        stds = pts[:,1]
        all_means.append(means)
        all_stds.append(stds)
        ax.scatter(means, stds, label=k, alpha=0.9, s=40, color=palette.get(k, None), edgecolors='k', linewidths=0.3)

    # Highlight project model's centroid
    if project_model in data.files:
        arr = np.array(data[project_model])
        centroid = (arr.mean(), arr.std())
        ax.scatter([centroid[0]], [centroid[1]], s=220, facecolors='none', edgecolors='k', linewidths=1.4)
        ax.scatter([centroid[0]], [centroid[1]], s=140, color=palette.get(project_model,'k'), alpha=0.6)
        ax.annotate(f"Project model: {project_model}", xy=centroid, xytext=(10, -15), textcoords='offset points', fontsize=10, fontweight='bold')

    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Mean Travel Time (s)')
    ax.set_ylabel('Standard Deviation Travel Time (s)')
    ax.set_title('Traffic Signal Control\nHyperparameter Comparison', fontsize=14)
    ax.legend(frameon=True)

    out = 'results/compare/compare_scatter_project.png'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    print('Saved scatter comparison to', out)

if __name__ == '__main__':
    main()
