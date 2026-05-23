#!/usr/bin/env python3
"""
Multi-Directional Obstacle Rangefinder Array Simulator
------------------------------------------------------
Simulates a sensor suite comprising 4 lateral LiDARs (Front, Back, Left, Right)
and 1 downward radar. 

Calculates real-time distance ranges by intersecting the drone's simulated coordinates
with an environmental geometry model (containing simulated walls, ceilings, and trees).
Applies Gaussian noise and median filtering to mimic real-world sensor performance.
"""

import asyncio
import random
import logging

logger = logging.getLogger("ObstacleSensor")
logger.setLevel(logging.INFO)

class SensorOutlierFilter:
    """Implements a rolling median filter to suppress signal spikes and errors."""
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.buffer = []

    def filter_value(self, raw_value: float) -> float:
        self.buffer.append(raw_value)
        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)
        # Calculate median
        sorted_buf = sorted(self.buffer)
        n = len(sorted_buf)
        if n % 2 == 1:
            return sorted_buf[n // 2]
        else:
            return (sorted_buf[(n // 2) - 1] + sorted_buf[n // 2]) / 2.0

class SimulatedEnvironment:
    """Defines obstacle models in a 3D cartesian coordinate box."""
    def __init__(self):
        # Bounds of the local simulation space (meters)
        self.wall_north_y = 25.0
        self.wall_south_y = -25.0
        self.wall_east_x = 25.0
        self.wall_west_x = -25.0
        self.ground_z = 0.0
        self.ceiling_z = 18.0
        
        # Specific point obstacles (e.g. poles, trees) specified as (x, y, radius)
        self.obstacles = [
            (5.0, 5.0, 1.2),    # Tree 1
            (-8.0, 12.0, 0.8),  # Light pole
            (12.0, -10.0, 2.0)  # Large pillar
        ]

    def compute_ranges(self, drone_x: float, drone_y: float, drone_z: float):
        """Intersects drone coordinates with the bounding box and objects to calculate distance."""
        # Bounding box distances (straight line along axes)
        front_raw = self.wall_north_y - drone_y
        back_raw = drone_y - self.wall_south_y
        right_raw = self.wall_east_x - drone_x
        left_raw = drone_x - self.wall_west_x
        down_raw = drone_z - self.ground_z
        
        # Intersect with physical point obstacles
        for ox, oy, radius in self.obstacles:
            # Distance from drone to center of obstacle
            dx = ox - drone_x
            dy = oy - drone_y
            dist_to_center = (dx**2 + dy**2)**0.5
            dist_to_surface = dist_to_center - radius
            
            # Check if obstacle lies in front/back/left/right vectors
            # Simple quadrant mapping for range finder vectors
            if abs(dx) < radius * 2.0:  # Obstacle is north or south
                if dy > 0.0:
                    front_raw = min(front_raw, dist_to_surface)
                else:
                    back_raw = min(back_raw, dist_to_surface)
            if abs(dy) < radius * 2.0:  # Obstacle is east or west
                if dx > 0.0:
                    right_raw = min(right_raw, dist_to_surface)
                else:
                    left_raw = min(left_raw, dist_to_surface)
                    
        # Clamp ranges to sensor max limits (e.g. 30.0m max range)
        max_range = 30.0
        return (
            max(0.0, min(max_range, front_raw)),
            max(0.0, min(max_range, back_raw)),
            max(0.0, min(max_range, left_raw)),
            max(0.0, min(max_range, right_raw)),
            max(0.0, min(max_range, down_raw))
        )

class ObstacleSensor:
    def __init__(self, safety_manager, sample_rate_hz=10.0):
        self.safety_manager = safety_manager
        self.sample_rate = sample_rate_hz
        self.running = False
        
        self.env = SimulatedEnvironment()
        
        # Setup independent median filters for each sensor path
        self.filters = {
            "FRONT": SensorOutlierFilter(window_size=5),
            "BACK": SensorOutlierFilter(window_size=5),
            "LEFT": SensorOutlierFilter(window_size=5),
            "RIGHT": SensorOutlierFilter(window_size=5),
            "DOWN": SensorOutlierFilter(window_size=3)
        }
        
        # Drone current position tracker for distance queries
        self.drone_pos = [0.0, 0.0, 0.0]  # X, Y, Z coordinates

    def update_drone_position(self, x, y, z):
        """Sets the current coordinates of the drone for physics calculations."""
        self.drone_pos = [x, y, z]

    async def start_sensing(self):
        """Asynchronous execution loop simulating range sensors emitting at sample_rate."""
        self.running = True
        logger.info(f"LiDAR / Sonar sensor array powered on. Sample Rate: {self.sample_rate}Hz")
        
        while self.running:
            # 1. Get raw ranges from environment geometry
            f_raw, b_raw, l_raw, r_raw, d_raw = self.env.compute_ranges(
                self.drone_pos[0], self.drone_pos[1], self.drone_pos[2]
            )
            
            # 2. Inject Gaussian noise (e.g. +/- 0.05m noise) & random outlier spikes (5% chance)
            f_noise = f_raw + random.gauss(0, 0.03)
            b_noise = b_raw + random.gauss(0, 0.03)
            l_noise = l_raw + random.gauss(0, 0.03)
            r_noise = r_raw + random.gauss(0, 0.03)
            d_noise = d_raw + random.gauss(0, 0.02)
            
            # Outlier spikes (representing brief beam dropouts or refraction errors)
            if random.random() < 0.04:
                f_noise = 0.01  # False obstacle detection
            if random.random() < 0.04:
                d_noise = 25.0  # LiDAR beam dropout
                
            # 3. Apply rolling median filtering to eliminate spikes
            f_clean = self.filters["FRONT"].filter_value(f_noise)
            b_clean = self.filters["BACK"].filter_value(b_noise)
            l_clean = self.filters["LEFT"].filter_value(l_noise)
            r_clean = self.filters["RIGHT"].filter_value(r_noise)
            d_clean = self.filters["DOWN"].filter_value(d_noise)
            
            # Ensure measurements are non-negative
            f_clean = max(0.0, f_clean)
            b_clean = max(0.0, b_clean)
            l_clean = max(0.0, l_clean)
            r_clean = max(0.0, r_clean)
            d_clean = max(0.0, d_clean)
            
            # 4. Transmit filtered readings to Safety Supervisor
            self.safety_manager.update_obstacle_ranges(
                front=f_clean,
                back=b_clean,
                left=l_clean,
                right=r_clean,
                down=d_clean
            )
            
            # Warn if close to walls
            if min(f_clean, b_clean, l_clean, r_clean) < 3.0:
                logger.warning(
                    f"PROXIMITY WARNING: "
                    f"F={f_clean:.2f}m, B={b_clean:.2f}m, L={l_clean:.2f}m, R={r_clean:.2f}m"
                )
                
            # Run delay
            await asyncio.sleep(1.0 / self.sample_rate)

    def stop_sensing(self):
        self.running = False
        logger.info("Rangefinder array powered down.")
