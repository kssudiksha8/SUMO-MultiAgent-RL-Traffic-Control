"""Test SUMO configuration with vehicles"""
import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

try:
    import traci
    import sumolib
    
    print("Testing SUMO configuration with vehicles...")
    print("="*70)
    
    sumo_cfg = os.path.join(project_root, 'Agents', 'double.sumocfg')
    
    if not os.path.exists(sumo_cfg):
        print(f"ERROR: Config file not found: {sumo_cfg}")
        sys.exit(1)
    
    # Load network to verify edges
    net_file = os.path.join(project_root, 'Agents', 'double.net.xml')
    net = sumolib.net.readNet(net_file)
    
    print(f"Network loaded: {len(net.getEdges())} edges")
    
    # Get some edge IDs
    edges = net.getEdges()
    edge_ids = [e.getID() for e in edges[:10]]
    print(f"Sample edge IDs: {edge_ids}")
    
    # Check route file
    route_file = os.path.join(project_root, 'Agents', 'double.rou.xml')
    if os.path.exists(route_file):
        print(f"\nRoute file found: {route_file}")
        with open(route_file, 'r') as f:
            content = f.read()
            vehicle_count = content.count('<vehicle')
            flow_count = content.count('<flow')
            print(f"  Vehicles defined: {vehicle_count}")
            print(f"  Flows defined: {flow_count}")
    else:
        print(f"\nWARNING: Route file not found: {route_file}")
    
    print("\n" + "="*70)
    print("Configuration check complete!")
    print("="*70)
    print("\nTo test with SUMO GUI:")
    print(f"  sumo-gui -c {sumo_cfg}")
    print("\nOr run training:")
    print(f"  python run_ieee_sumo.py --sumo_cfg {sumo_cfg} --mock False --gui True")
    
except ImportError as e:
    print(f"ERROR: SUMO libraries not available: {e}")
    print("Please install SUMO and python-sumolib")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
