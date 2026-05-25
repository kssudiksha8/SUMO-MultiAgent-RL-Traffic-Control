# Vehicles Setup for double.sumocfg

## ✅ Configuration Complete

### Files Created/Updated:

1. **`Agents/double.rou.xml`** - Route file with vehicles
   - 28 individual vehicles with specific departure times (0-11 seconds)
   - 5 continuous flows for extended simulation
   - Multiple routes through both intersections
   - Mix of cars and trucks

2. **`Agents/double.sumocfg`** - Updated SUMO configuration
   - Added route file reference
   - Simulation time: 0-3600 seconds (1 hour)
   - Ready for vehicle traffic

### Vehicle Configuration:

#### Individual Vehicles (28 vehicles):
- **Departure times**: Starting from 0 seconds, spaced 0.5-2 seconds apart
- **Routes**: 8 different routes covering all directions
- **Vehicle types**: Cars and trucks
- **Departure behavior**: Best lane, base position, max speed

#### Continuous Flows (5 flows):
- **Flow 1**: West-East route, every 15 seconds
- **Flow 2**: South-North route, every 18 seconds  
- **Flow 3**: East-West route, every 20 seconds
- **Flow 4**: North-South route, every 22 seconds
- **Flow 5**: Trucks on West-East route, every 60 seconds

### Routes Defined:

1. **route1**: West to East through intersection 1
2. **route2**: East to West through intersection 1
3. **route3**: North to South through intersection 1
4. **route4**: South to North through intersection 1
5. **route5**: Through both intersections (West to East)
6. **route6**: Through both intersections (North to South)
7. **route7**: South to North through intersection 2
8. **route8**: North to South through intersection 2

### How to Use:

#### Option 1: Test with SUMO GUI
```bash
cd Agents
sumo-gui -c double.sumocfg
```
- Click "Start" button
- Vehicles will appear and travel according to their departure times
- Watch vehicles move through intersections controlled by RL agents

#### Option 2: Run Training with Vehicles
```bash
python run_ieee_sumo.py --sumo_cfg Agents/double.sumocfg --mock False --gui True --steps 5000
```
- SUMO GUI will open showing vehicles
- RL agents will control traffic lights
- Vehicles will travel and be tracked for metrics

### Vehicle Behavior:

- **Departure**: Vehicles start at their specified departure times
- **Travel**: Follow defined routes through intersections
- **Traffic Control**: RL agents control traffic lights to optimize flow
- **Metrics**: Waiting time, queue length, throughput, and delay are tracked

### Project Rules Compliance:

✅ Vehicles included in double.net.xml network (via route file)
✅ Departure times set (starting from 0)
✅ Vehicles travel when simulation starts
✅ Multiple routes for realistic traffic
✅ Continuous flows for extended simulation
✅ Mix of vehicle types (cars and trucks)
✅ All directions covered (N-S, S-N, E-W, W-E)

### Next Steps:

1. **Test the setup**:
   ```bash
   sumo-gui -c Agents/double.sumocfg
   ```

2. **Run training**:
   ```bash
   python run_ieee_sumo.py --sumo_cfg Agents/double.sumocfg --mock False --gui True
   ```

3. **Watch vehicles travel** through intersections controlled by RL agents!
