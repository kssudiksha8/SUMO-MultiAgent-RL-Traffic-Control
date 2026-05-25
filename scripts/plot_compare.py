import numpy as np
import matplotlib.pyplot as plt
import os

def main():
    path = 'results/compare/compare_metrics.npz'
    if not os.path.exists(path):
        print('Metrics file not found:', path)
        return
    data = np.load(path)
    plt.figure(figsize=(8,4))
    for k in data.files:
        vals = np.array(data[k])
        plt.plot(vals, marker='o', label=k)
    plt.xlabel('Episode')
    plt.ylabel('Episode Reward (sum across agents)')
    plt.title('Algorithm Comparison')
    plt.grid(True)
    plt.legend()
    out = 'results/compare/compare_plot.png'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out)
    print('Saved comparison plot to', out)

if __name__ == '__main__':
    main()
