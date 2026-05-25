import numpy as np
import matplotlib.pyplot as plt
import os

def publication_style_plot(npz_path='results/compare/compare_metrics.npz', out_png='results/compare/compare_plot_publication.png', out_pdf='results/compare/compare_plot_publication.pdf'):
    if not os.path.exists(npz_path):
        print('Metrics file not found:', npz_path)
        return
    data = np.load(npz_path)

    algos = list(data.files)
    arrs = [np.array(data[k]) for k in algos]

    # Colors chosen for clear differentiation (paper-friendly)
    colors = ['#2166ac', '#67a9cf', '#d1e5f0', '#fddbc7', '#ef8a62', '#b2182b']
    # ensure len(colors) >= len(algos)
    if len(colors) < len(algos):
        colors = colors * ((len(algos)//len(colors))+1)

    fig, ax = plt.subplots(figsize=(14,6))

    # create boxplot
    bp = ax.boxplot(arrs, patch_artist=True, labels=algos, showfliers=True, widths=0.6)

    # color boxes
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor('black')
        patch.set_alpha(0.9)

    # style other elements
    for element in ('whiskers','caps','medians','fliers'):
        for item in bp[element]:
            item.set_color('black')
            item.set_linewidth(0.8)

    # compute stats and annotate (mean, std, median) above each box
    for i, a in enumerate(arrs, start=1):
        mu = np.mean(a)
        sd = np.std(a)
        med = np.median(a)
        txt = f"({int(mu)}, {int(sd)}, {int(med)})"
        # position: slightly above max whisker
        y = max(a.max(), med) + max(1.0, 0.05 * abs(mu))
        ax.text(i, y, txt, ha='center', va='bottom', fontsize=10, fontweight='bold', color='black')

    ax.set_title('Traffic Signal Controller\nTravel Time', fontsize=18, fontweight='bold')
    ax.set_ylabel('Travel Time (s)\n(μ, σ, median)', fontsize=12)
    ax.set_xlabel('Traffic Signal Controller', fontsize=12)

    ax.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=300)
    try:
        plt.savefig(out_pdf, dpi=300)
    except Exception:
        # PDF write may fail in some environments, ignore gracefully
        pass
    print('Saved publication-style plots to', out_png, 'and', out_pdf)


if __name__ == '__main__':
    publication_style_plot()
