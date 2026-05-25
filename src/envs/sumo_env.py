import numpy as np
import gym
from gym import spaces
import os
import sys

try:
    import traci
    HAS_TRACI = True
except Exception:
    traci = None
    HAS_TRACI = False


class SumoMultiAgentEnv(gym.Env):
    """Multi-agent environment wrapper for SUMO with TraCI integration.
    
    Tracks metrics: waiting time, queue length, throughput, vehicle delay.
    Observations and actions are per-agent arrays.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(self, sumo_cfg=None, n_agents=2, obs_dim=8, action_dim=2, max_steps=200, mock=True, 
                 sumo_binary=None, gui=False):
        super().__init__()
        self.sumo_cfg = sumo_cfg
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.max_steps = max_steps
        self.mock = mock or (not HAS_TRACI)
        self.gui = gui
        self.sumo_binary = sumo_binary

        # observation and action spaces are per-agent
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.n_agents, self.obs_dim), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.n_agents, self.action_dim), dtype=np.float32)

        self._step = 0
        self.sumo_started = False
        
        # Metrics tracking
        self.metrics = {
            'waiting_time': [],
            'queue_length': [],
            'throughput': [],
            'vehicle_delay': [],
            'vehicles_passed': 0,
            'total_waiting_time': 0.0,
            'total_delay': 0.0
        }
        self.vehicle_ids = set()
        self.vehicle_start_times = {}

        if not self.mock and not HAS_TRACI:
            raise RuntimeError("TraCI not available for SUMO mode; install SUMO and python-sumolib/traci or use --mock True")

        if not self.mock and self.sumo_cfg:
            # Will start SUMO in reset()
            pass

    def _start_sumo(self):
        """Start SUMO with TraCI"""
        if self.sumo_started:
            return
        
        if self.sumo_cfg is None:
            raise ValueError("sumo_cfg must be provided for non-mock mode")
        
        sumo_cmd = []
        if self.sumo_binary:
            sumo_cmd.append(self.sumo_binary)
        else:
            sumo_cmd.append("sumo" if not self.gui else "sumo-gui")
        
        sumo_cmd.extend([
            "-c", self.sumo_cfg,
            "--step-length", "1.0",
            "--no-step-log", "true"
        ])
        
        if not self.gui:
            sumo_cmd.append("--no-warnings")
        
        traci.start(sumo_cmd)
        self.sumo_started = True

    def reset(self):
        self._step = 0
        
        # Reset metrics
        self.metrics = {
            'waiting_time': [],
            'queue_length': [],
            'throughput': [],
            'vehicle_delay': [],
            'vehicles_passed': 0,
            'total_waiting_time': 0.0,
            'total_delay': 0.0
        }
        self.vehicle_ids = set()
        self.vehicle_start_times = {}
        
        if self.mock:
            obs = np.random.randn(self.n_agents, self.obs_dim).astype(np.float32)
            return obs
        else:
            if not self.sumo_started:
                self._start_sumo()
            else:
                # Close and restart SUMO for reset
                try:
                    traci.close()
                except:
                    pass
                self.sumo_started = False
                self._start_sumo()
            
            # Get initial observations from SUMO
            obs = self._get_observations()
            return obs

    def _get_observations(self):
        """Extract observations from SUMO state"""
        if self.mock:
            return np.random.randn(self.n_agents, self.obs_dim).astype(np.float32)
        
        # Get traffic light IDs (assuming n_agents traffic lights)
        tl_ids = traci.trafficlight.getIDList()
        if len(tl_ids) < self.n_agents:
            # If not enough traffic lights, pad with zeros
            obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
            for i, tl_id in enumerate(tl_ids[:self.n_agents]):
                # Extract features: queue length, waiting time, vehicle count, etc.
                controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
                queue_len = sum([traci.lane.getLastStepHaltingNumber(lane) for lane in controlled_lanes])
                waiting_time = sum([traci.lane.getWaitingTime(lane) for lane in controlled_lanes])
                vehicle_count = sum([traci.lane.getLastStepVehicleNumber(lane) for lane in controlled_lanes])
                mean_speed = np.mean([traci.lane.getLastStepMeanSpeed(lane) for lane in controlled_lanes]) if controlled_lanes else 0.0
                
                # Normalize features
                obs[i] = np.array([
                    queue_len / 10.0,  # Normalize
                    waiting_time / 100.0,
                    vehicle_count / 20.0,
                    mean_speed / 13.89,  # ~50 km/h
                    np.random.randn() * 0.1,  # Additional features
                    np.random.randn() * 0.1,
                    np.random.randn() * 0.1,
                    np.random.randn() * 0.1
                ], dtype=np.float32)
            return obs
        else:
            obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
            for i, tl_id in enumerate(tl_ids[:self.n_agents]):
                controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
                queue_len = sum([traci.lane.getLastStepHaltingNumber(lane) for lane in controlled_lanes])
                waiting_time = sum([traci.lane.getWaitingTime(lane) for lane in controlled_lanes])
                vehicle_count = sum([traci.lane.getLastStepVehicleNumber(lane) for lane in controlled_lanes])
                mean_speed = np.mean([traci.lane.getLastStepMeanSpeed(lane) for lane in controlled_lanes]) if controlled_lanes else 0.0
                
                obs[i] = np.array([
                    queue_len / 10.0,
                    waiting_time / 100.0,
                    vehicle_count / 20.0,
                    mean_speed / 13.89,
                    np.random.randn() * 0.1,
                    np.random.randn() * 0.1,
                    np.random.randn() * 0.1,
                    np.random.randn() * 0.1
                ], dtype=np.float32)
            return obs

    def _compute_rewards(self):
        """Compute rewards based on traffic metrics"""
        if self.mock:
            return np.random.randn(self.n_agents).astype(np.float32)
        
        rewards = np.zeros(self.n_agents, dtype=np.float32)
        
        # Get traffic light IDs
        tl_ids = traci.trafficlight.getIDList()
        for i, tl_id in enumerate(tl_ids[:self.n_agents]):
            controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
            
            # Reward: negative of waiting time and queue length
            waiting_time = sum([traci.lane.getWaitingTime(lane) for lane in controlled_lanes])
            queue_len = sum([traci.lane.getLastStepHaltingNumber(lane) for lane in controlled_lanes])
            
            # Reward is negative of penalties
            rewards[i] = -(waiting_time * 0.01 + queue_len * 0.1)
        
        return rewards

    def _update_metrics(self):
        """Update traffic metrics"""
        if self.mock:
            return
        
        # Get all vehicles
        current_vehicles = set(traci.vehicle.getIDList())
        
        # Track new vehicles
        new_vehicles = current_vehicles - self.vehicle_ids
        for veh_id in new_vehicles:
            self.vehicle_start_times[veh_id] = traci.simulation.getTime()
        
        # Track departed vehicles (throughput)
        departed = traci.simulation.getDepartedIDList()
        self.metrics['vehicles_passed'] += len(departed)
        
        # Update waiting time and delay
        total_waiting = 0.0
        total_delay = 0.0
        total_queue = 0
        
        for veh_id in current_vehicles:
            try:
                waiting_time = traci.vehicle.getWaitingTime(veh_id)
                total_waiting += waiting_time
                
                # Delay = actual time - expected time
                if veh_id in self.vehicle_start_times:
                    elapsed = traci.simulation.getTime() - self.vehicle_start_times[veh_id]
                    distance = traci.vehicle.getDistance(veh_id)
                    if distance > 0:
                        expected_time = distance / 13.89  # Assuming 50 km/h
                        delay = max(0, elapsed - expected_time)
                        total_delay += delay
            except:
                pass
        
        # Queue length
        for lane_id in traci.lane.getIDList():
            total_queue += traci.lane.getLastStepHaltingNumber(lane_id)
        
        self.metrics['waiting_time'].append(total_waiting / max(1, len(current_vehicles)))
        self.metrics['queue_length'].append(total_queue)
        self.metrics['vehicle_delay'].append(total_delay / max(1, len(current_vehicles)))
        self.metrics['total_waiting_time'] = total_waiting
        self.metrics['total_delay'] = total_delay
        
        self.vehicle_ids = current_vehicles

    def step(self, actions):
        self._step += 1
        
        if self.mock:
            obs = np.random.randn(self.n_agents, self.obs_dim).astype(np.float32)
            rewards = np.random.randn(self.n_agents).astype(np.float32)
            done = self._step >= self.max_steps
            infos = {i: {} for i in range(self.n_agents)}
            return obs, rewards, done, infos
        else:
            # Apply actions to traffic lights
            tl_ids = traci.trafficlight.getIDList()
            for i, tl_id in enumerate(tl_ids[:self.n_agents]):
                # Map action to phase change (simplified)
                # actions[i] is in [-1, 1], map to phase index
                try:
                    current_phase = traci.trafficlight.getPhase(tl_id)
                    # Get program and determine number of phases
                    # Get phase count from current program
                    try:
                        program = traci.trafficlight.getCompleteRedYellowGreenDefinition(tl_id)
                        if len(program) > 0 and hasattr(program[0], 'phases'):
                            n_phases = len(program[0].phases)
                        else:
                            # Fallback: use default phase count
                            n_phases = 4
                    except:
                        # If we can't get program, use default
                        n_phases = 4
                    
                    if n_phases > 0:
                        # Simple action: change phase based on action value
                        phase_change = int(np.clip(actions[i][0] * 2, -1, 1))
                        new_phase = (current_phase + phase_change) % n_phases
                        traci.trafficlight.setPhase(tl_id, new_phase)
                except Exception as e:
                    # If phase control fails, just continue
                    pass
            
            # Step simulation
            traci.simulationStep()
            
            # Update metrics
            self._update_metrics()
            
            # Get observations and rewards
            obs = self._get_observations()
            rewards = self._compute_rewards()
            done = self._step >= self.max_steps or traci.simulation.getMinExpectedNumber() == 0
            
            infos = {i: self.metrics.copy() for i in range(self.n_agents)}
            return obs, rewards, done, infos

    def get_metrics(self):
        """Get current traffic metrics"""
        return self.metrics.copy()

    def render(self, mode="human"):
        if not self.mock and self.sumo_started:
            # SUMO GUI handles rendering
            pass

    def close(self):
        if not self.mock and HAS_TRACI and self.sumo_started:
            try:
                traci.close()
                self.sumo_started = False
            except Exception:
                pass
