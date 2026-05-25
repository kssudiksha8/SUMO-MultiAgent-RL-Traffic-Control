"""Main script to run the complete project workflow:
1. Train all 6 models
2. Compare algorithms
3. Generate all visualizations
"""
import argparse
import os
import sys
import subprocess


def main():
    parser = argparse.ArgumentParser(description='Run complete SUMO RL traffic control project')
    parser.add_argument('--sumo_cfg', type=str, default='Agents/double.sumocfg',
                       help='Path to SUMO config file')
    parser.add_argument('--mock', type=lambda x: x.lower() == 'true', default=False,
                       help='Use mock environment (True/False)')
    parser.add_argument('--steps', type=int, default=2000,
                       help='Training steps per model')
    parser.add_argument('--n_agents', type=int, default=2,
                       help='Number of agents')
    parser.add_argument('--skip_training', action='store_true',
                       help='Skip training and only generate visualizations')
    args = parser.parse_args()
    
    print("="*70)
    print("SUMO Multi-Agent RL Traffic Control Project")
    print("="*70)
    
    # Step 1: Train all models
    if not args.skip_training:
        print("\n[Step 1/3] Training all models...")
        print("-"*70)
        cmd = [
            sys.executable, 'scripts/train_all_models.py',
            '--sumo_cfg', args.sumo_cfg,
            '--mock', str(args.mock),
            '--steps', str(args.steps),
            '--n_agents', str(args.n_agents),
            '--save_dir', 'results/training'
        ]
        subprocess.run(cmd, check=True)
    
    # Step 2: Compare algorithms
    print("\n[Step 2/3] Comparing algorithms...")
    print("-"*70)
    cmd = [
        sys.executable, 'scripts/compare_algos.py',
        '--sumo_cfg', args.sumo_cfg,
        '--mock', str(args.mock),
        '--steps', str(args.steps),
        '--n_agents', str(args.n_agents)
    ]
    subprocess.run(cmd, check=True)
    
    # Step 3: Generate all visualizations
    print("\n[Step 3/3] Generating visualizations...")
    print("-"*70)
    
    # Plot all metrics
    cmd = [
        sys.executable, 'scripts/plot_all_metrics.py',
        '--metrics_path', 'results/compare/compare_metrics.npz'
    ]
    subprocess.run(cmd, check=True)
    
    # Visualize traffic
    cmd = [
        sys.executable, 'scripts/visualize_traffic.py',
        '--sumo_cfg', args.sumo_cfg,
        '--output_dir', 'results/visualizations'
    ]
    subprocess.run(cmd, check=True)
    
    print("\n" + "="*70)
    print("Project completed successfully!")
    print("="*70)
    print("\nGenerated files:")
    print("  - Training results: results/training/")
    print("  - Comparison metrics: results/compare/compare_metrics.npz")
    print("  - Graphs: results/compare/*.png")
    print("  - Visualizations: results/visualizations/")
    print("\nGraphs generated:")
    print("  1. Training Reward vs Episodes")
    print("  2. Average Waiting Time by Algorithm")
    print("  3. Average Queue Length by Algorithm")
    print("  4. Traffic Throughput by Algorithm")
    print("  5. Average Vehicle Delay by Algorithm")


if __name__ == '__main__':
    main()
