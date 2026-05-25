"""Main script to run IEEE standard training with SUMO double.sumocfg"""
import argparse
import os
import sys
import subprocess

def main():
    parser = argparse.ArgumentParser(description='Run IEEE standard training with SUMO')
    parser.add_argument('--sumo_cfg', type=str, default='Agents/double.sumocfg',
                       help='Path to SUMO config file')
    parser.add_argument('--mock', type=lambda x: x.lower() == 'true', default=False,
                       help='Use mock environment (False for real SUMO)')
    parser.add_argument('--steps', type=int, default=5000,
                       help='Training steps per model (higher = better accuracy)')
    parser.add_argument('--n_agents', type=int, default=2,
                       help='Number of agents')
    parser.add_argument('--gui', type=lambda x: x.lower() == 'true', default=True,
                       help='Open SUMO GUI (True/False)')
    args = parser.parse_args()
    
    print("="*70)
    print("IEEE Standard Training with SUMO Integration")
    print("="*70)
    print(f"SUMO Config: {args.sumo_cfg}")
    print(f"Mock Mode: {args.mock}")
    print(f"SUMO GUI: {args.gui}")
    print(f"Training Steps: {args.steps}")
    print(f"Number of Agents: {args.n_agents}")
    print("="*70)
    
    # Check if SUMO config exists
    if not args.mock and not os.path.exists(args.sumo_cfg):
        print(f"\nERROR: SUMO config file not found: {args.sumo_cfg}")
        print("Please ensure the file exists or use --mock True for testing")
        return
    
    # Run IEEE standard training
    cmd = [
        sys.executable, 'scripts/train_ieee_standard.py',
        '--sumo_cfg', args.sumo_cfg,
        '--mock', str(args.mock),
        '--steps', str(args.steps),
        '--n_agents', str(args.n_agents),
        '--gui', str(args.gui)
    ]
    
    print("\nStarting training...")
    print("-"*70)
    
    try:
        subprocess.run(cmd, check=True)
        print("\n" + "="*70)
        print("Training completed successfully!")
        print("="*70)
        print("\nGenerated files:")
        print("  - Training results: results/ieee_training/")
        print("  - IEEE graphs: results/ieee/")
        print("\nIEEE Standard Graphs:")
        print("  1. ieee_training_reward.pdf - Training performance")
        print("  2. ieee_waiting_times.pdf - Waiting time comparison")
        print("  3. ieee_queue_lengths.pdf - Queue length comparison")
        print("  4. ieee_throughputs.pdf - Throughput comparison")
        print("  5. ieee_delays.pdf - Delay comparison")
        print("  6. ieee_comprehensive_comparison.pdf - All metrics")
        print("\nMAPPO is trained with 1.5x steps for best accuracy!")
        print("="*70)
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Training failed with exit code {e.returncode}")
        print("Please check the error messages above")
        return

if __name__ == '__main__':
    main()
