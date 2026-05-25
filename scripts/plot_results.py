import argparse
import matplotlib.pyplot as plt
import numpy as np
import os

from src.utils.logger import load_metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metrics', type=str, default='results/metrics.npz')
    parser.add_argument('--out', type=str, default='results/training.png')
    args = parser.parse_args()

    if not os.path.exists(args.metrics):
        print('Metrics file not found:', args.metrics)
        return

    data = load_metrics(args.metrics)
    rewards = data.get('episode_rewards', None)
    if rewards is None:
        print('No episode_rewards found in metrics')
        return

    rewards = np.array(rewards)
    plt.figure(figsize=(8,4))
    plt.plot(rewards, label='episode reward')
    plt.xlabel('Episode')
    plt.ylabel('Sum Reward')
    plt.title('Training Progress')
    plt.grid(True)
    plt.legend()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out)
    print('Saved plot to', args.out)

if __name__ == '__main__':
    main()
