"""Visualize traffic simulation in SUMO and generate screenshots"""
import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import matplotlib.patches as mpatches

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

try:
    import traci
    HAS_TRACI = True
except Exception:
    traci = None
    HAS_TRACI = False
    print("Warning: TraCI not available. Visualization will be limited.")


def visualize_traffic_state(sumo_cfg, output_dir='results/visualizations'):
    """Visualize traffic state from SUMO simulation"""
    os.makedirs(output_dir, exist_ok=True)
    
    if not HAS_TRACI:
        print("TraCI not available. Creating mock visualization...")
        create_mock_visualization(output_dir)
        return
    
    # Start SUMO
    sumo_cmd = ["sumo", "-c", sumo_cfg, "--no-step-log", "true", "--no-warnings", "true"]
    traci.start(sumo_cmd)
    
    try:
        # Run simulation for a few steps and capture states
        states = []
        for step in range(100):
            traci.simulationStep()
            
            # Get vehicle positions
            vehicles = {}
            for veh_id in traci.vehicle.getIDList():
                pos = traci.vehicle.getPosition(veh_id)
                speed = traci.vehicle.getSpeed(veh_id)
                vehicles[veh_id] = {'pos': pos, 'speed': speed}
            
            # Get traffic light states
            tl_states = {}
            for tl_id in traci.trafficlight.getIDList():
                state = traci.trafficlight.getRedYellowGreenState(tl_id)
                # Get position from controlled lanes instead
                try:
                    lanes = traci.trafficlight.getControlledLanes(tl_id)
                    if lanes:
                        lane_pos = traci.lane.getPosition(lanes[0])
                        tl_states[tl_id] = {'state': state, 'pos': lane_pos}
                    else:
                        tl_states[tl_id] = {'state': state, 'pos': (0, 0)}
                except:
                    tl_states[tl_id] = {'state': state, 'pos': (0, 0)}
            
            # Get lane information
            lanes = {}
            for lane_id in traci.lane.getIDList():
                vehicle_count = traci.lane.getLastStepVehicleNumber(lane_id)
                queue_length = traci.lane.getLastStepHaltingNumber(lane_id)
                lanes[lane_id] = {'count': vehicle_count, 'queue': queue_length}
            
            states.append({
                'step': step,
                'vehicles': vehicles,
                'traffic_lights': tl_states,
                'lanes': lanes
            })
            
            # Save visualization at key steps
            if step in [10, 50, 90]:
                plot_traffic_state(states[-1], os.path.join(output_dir, f'traffic_state_step_{step}.png'))
        
        # Create animation frames
        create_traffic_animation(states, os.path.join(output_dir, 'traffic_animation.gif'))
        
    finally:
        traci.close()
    
    print(f"Visualizations saved to: {output_dir}")


def plot_traffic_state(state, save_path):
    """Plot a single traffic state"""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot lanes (simplified network representation)
    # In a real implementation, you would extract network geometry from SUMO
    # For now, create a simple grid representation
    
    # Draw intersections
    intersections = []
    for tl_id, tl_data in state['traffic_lights'].items():
        pos = tl_data['pos']
        intersections.append(pos)
        # Draw traffic light
        circle = Circle(pos, 5, color='red' if 'r' in tl_data['state'].lower() else 'green', alpha=0.7)
        ax.add_patch(circle)
        ax.text(pos[0], pos[1], tl_id, fontsize=8, ha='center', va='center', color='white', fontweight='bold')
    
    # Draw vehicles
    for veh_id, veh_data in state['vehicles'].items():
        pos = veh_data['pos']
        speed = veh_data['speed']
        # Color by speed (red = slow, green = fast)
        color = plt.cm.RdYlGn(speed / 13.89)  # Normalize to ~50 km/h
        ax.scatter(pos[0], pos[1], c=[color], s=50, alpha=0.7, edgecolors='black', linewidths=0.5)
    
    # Draw queue lengths on lanes
    max_queue = max([lane['queue'] for lane in state['lanes'].values()]) if state['lanes'] else 1
    for lane_id, lane_data in state['lanes'].items():
        if lane_data['queue'] > 0:
            # Simplified: draw queue indicator
            queue_ratio = lane_data['queue'] / max(1, max_queue)
            # In real implementation, draw along lane geometry
    
    ax.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
    ax.set_title(f'Traffic State at Step {state["step"]}', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    # Add legend
    red_patch = mpatches.Patch(color='red', label='Red Light')
    green_patch = mpatches.Patch(color='green', label='Green Light')
    ax.legend(handles=[red_patch, green_patch], loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def create_traffic_animation(states, save_path):
    """Create an animated visualization (simplified - would need imageio for GIF)"""
    # For now, just create a summary plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Vehicle count over time
    steps = [s['step'] for s in states]
    vehicle_counts = [len(s['vehicles']) for s in states]
    axes[0, 0].plot(steps, vehicle_counts, 'b-', linewidth=2)
    axes[0, 0].set_xlabel('Simulation Step', fontweight='bold')
    axes[0, 0].set_ylabel('Number of Vehicles', fontweight='bold')
    axes[0, 0].set_title('Vehicle Count Over Time', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Queue length over time
    queue_lengths = []
    for s in states:
        total_queue = sum([lane['queue'] for lane in s['lanes'].values()])
        queue_lengths.append(total_queue)
    axes[0, 1].plot(steps, queue_lengths, 'r-', linewidth=2)
    axes[0, 1].set_xlabel('Simulation Step', fontweight='bold')
    axes[0, 1].set_ylabel('Total Queue Length', fontweight='bold')
    axes[0, 1].set_title('Queue Length Over Time', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Average speed over time
    avg_speeds = []
    for s in states:
        if s['vehicles']:
            speeds = [v['speed'] for v in s['vehicles'].values()]
            avg_speeds.append(np.mean(speeds))
        else:
            avg_speeds.append(0)
    axes[1, 0].plot(steps, avg_speeds, 'g-', linewidth=2)
    axes[1, 0].set_xlabel('Simulation Step', fontweight='bold')
    axes[1, 0].set_ylabel('Average Speed (m/s)', fontweight='bold')
    axes[1, 0].set_title('Average Vehicle Speed Over Time', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Traffic light states
    tl_states_count = []
    for s in states:
        green_count = sum([1 for tl in s['traffic_lights'].values() if 'g' in tl['state'].lower()])
        tl_states_count.append(green_count)
    axes[1, 1].plot(steps, tl_states_count, 'orange', linewidth=2, label='Green Lights')
    axes[1, 1].set_xlabel('Simulation Step', fontweight='bold')
    axes[1, 1].set_ylabel('Number of Green Lights', fontweight='bold')
    axes[1, 1].set_title('Traffic Light States Over Time', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.suptitle('Traffic Simulation Summary', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path.replace('.gif', '.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path.replace('.gif', '.png')}")


def create_mock_visualization(output_dir):
    """Create mock visualization when SUMO is not available"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Mock traffic network
    steps = np.arange(0, 100)
    
    # Vehicle count
    vehicle_counts = 20 + 10 * np.sin(steps / 10) + np.random.normal(0, 2, len(steps))
    axes[0, 0].plot(steps, vehicle_counts, 'b-', linewidth=2)
    axes[0, 0].set_xlabel('Simulation Step', fontweight='bold')
    axes[0, 0].set_ylabel('Number of Vehicles', fontweight='bold')
    axes[0, 0].set_title('Vehicle Count Over Time', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Queue length
    queue_lengths = 5 + 3 * np.sin(steps / 15) + np.random.normal(0, 1, len(steps))
    axes[0, 1].plot(steps, queue_lengths, 'r-', linewidth=2)
    axes[0, 1].set_xlabel('Simulation Step', fontweight='bold')
    axes[0, 1].set_ylabel('Total Queue Length', fontweight='bold')
    axes[0, 1].set_title('Queue Length Over Time', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Average speed
    avg_speeds = 10 + 3 * np.cos(steps / 12) + np.random.normal(0, 0.5, len(steps))
    axes[1, 0].plot(steps, avg_speeds, 'g-', linewidth=2)
    axes[1, 0].set_xlabel('Simulation Step', fontweight='bold')
    axes[1, 0].set_ylabel('Average Speed (m/s)', fontweight='bold')
    axes[1, 0].set_title('Average Vehicle Speed Over Time', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Traffic light coordination
    green_lights = 1 + (steps % 20 < 10).astype(int)
    axes[1, 1].plot(steps, green_lights, 'orange', linewidth=2, label='Green Lights')
    axes[1, 1].set_xlabel('Simulation Step', fontweight='bold')
    axes[1, 1].set_ylabel('Number of Green Lights', fontweight='bold')
    axes[1, 1].set_title('Traffic Light Coordination', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.suptitle('Traffic Simulation Visualization (Mock)', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'traffic_visualization.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Mock visualization saved to: {output_dir}/traffic_visualization.png")


def main():
    parser = argparse.ArgumentParser(description='Visualize SUMO traffic simulation')
    parser.add_argument('--sumo_cfg', type=str, default='Agents/double.sumocfg',
                       help='Path to SUMO config file')
    parser.add_argument('--output_dir', type=str, default='results/visualizations',
                       help='Output directory for visualizations')
    args = parser.parse_args()
    
    if os.path.exists(args.sumo_cfg):
        visualize_traffic_state(args.sumo_cfg, args.output_dir)
    else:
        print(f"SUMO config {args.sumo_cfg} not found. Creating mock visualization...")
        create_mock_visualization(args.output_dir)


if __name__ == '__main__':
    main()
