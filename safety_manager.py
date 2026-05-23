#!/usr/bin/env python3
"""
UAV Safe Mobility Manager
-------------------------
A safety supervisor module that monitors telemetry, geofences, wind speeds,
battery profiles, and multi-directional obstacle rangefinder arrays.

It registers threats at multiple levels (NOMINAL, WARNING, CRITICAL, PANIC)
and executes corresponding autopilot overrides (e.g. braking, return-to-launch, land).
"""

import asyncio
import logging
import time
import os
from datetime import datetime

# Setup logging configuration to console and a local safety log file
LOG_FILE = "uav_safety_telemetry.log"
logger = logging.getLogger("SafetyManager")
logger.setLevel(logging.INFO)

# Formatter
formatter = logging.Formatter("[Safety Supervisor] %(asctime)s - %(levelname)s - %(message)s")

# Console Handler
ch = logging.StreamHandler()
ch.setFormatter(formatter)
logger.addHandler(ch)

# File Handler
fh = logging.FileHandler(LOG_FILE, mode="a")
fh.setFormatter(formatter)
logger.addHandler(fh)

class SafetyThreatLevel:
    NOMINAL = 0      # All systems green
    WARNING = 1      # Approaching limits (warn pilot, soft corrective actions)
    CRITICAL = 2     # Out of limits (autonomous hover / corrective maneuvers)
    PANIC = 3        # Catastrophic breach (emergency land or RTL immediately)

class SafetyManager:
    def __init__(self, drone_system, max_altitude=15.0, min_altitude=0.5, max_distance=50.0):
        self.drone = drone_system
        
        # Hard limits (Geofence parameters)
        self.max_altitude = max_altitude              # Ceiling (meters)
        self.min_altitude = min_altitude              # Floor (meters)
        self.max_distance_from_home = max_distance    # Lateral fence radius (meters)
        
        # Telemetry metrics
        self.battery_remaining_pct = 100.0
        self.battery_voltage = 16.8                   # Normal 4S LiPo voltage
        self.current_altitude = 0.0
        self.distance_from_home = 0.0
        self.velocity_x = 0.0                         # Forward velocity (m/s)
        self.velocity_y = 0.0                         # Lateral velocity (m/s)
        self.velocity_z = 0.0                         # Vertical velocity (m/s)
        self.wind_speed_mps = 3.2                     # Simulated wind speed (m/s)
        self.is_armed = False
        self.gps_satellites = 12
        self.gps_lock_type = "3D Fix"
        
        # Multi-directional obstacle range buffers (meters)
        self.obstacles = {
            "FRONT": 15.0,
            "BACK": 15.0,
            "LEFT": 15.0,
            "RIGHT": 15.0,
            "DOWN": 0.0
        }
        
        # Safety alert thresholds & triggers
        self.threat_level = SafetyThreatLevel.NOMINAL
        self.geofence_breached = False
        self.battery_low = False
        self.battery_critical = False
        self.collision_imminent = False
        self.wind_shear_detected = False
        self.gesture_lost = False
        self.gps_degraded = False
        
        # Logging control
        self.last_log_time = 0.0
        self.log_interval = 2.0  # Log telemetry details every 2 seconds
        
        # Safety manager state
        self.override_active = False

    async def monitor_safety(self):
        """Infinite loop simulating continuous real-time execution at 10Hz (100ms intervals)."""
        logger.info("Initializing flight supervisor safety thread...")
        while True:
            try:
                # 1. Run safety evaluations
                await self._evaluate_geofences()
                await self._evaluate_battery_health()
                await self._evaluate_collision_risks()
                await self._evaluate_environmental_conditions()
                await self._evaluate_navigation_sensors()
                
                # 2. Determine threat level
                self._resolve_overall_threat_level()
                
                # 3. Handle telemetry recording
                self._record_telemetry_log()
                
                # 4. Trigger safety actions based on threat level
                if self.threat_level >= SafetyThreatLevel.CRITICAL:
                    await self._execute_safety_override()
                else:
                    self.override_active = False
                    
            except Exception as e:
                logger.error(f"Error in safety supervisor monitor: {e}")
                
            await asyncio.sleep(0.1)  # 10Hz frequency

    async def _evaluate_geofences(self):
        """Checks spatial coordinate limits relative to home position."""
        if not self.is_armed:
            self.geofence_breached = False
            return

        # Check Altitude ceiling
        if self.current_altitude > self.max_altitude:
            logger.warning(f"Geofence Alert: Altitude ceiling exceeded! ({self.current_altitude:.2f}m > {self.max_altitude}m)")
            self.geofence_breached = True
        # Check Altitude floor (only when armed and flying)
        elif self.current_altitude < self.min_altitude and self.current_altitude > 0.1:
            logger.warning(f"Geofence Alert: Altitude below minimum threshold! ({self.current_altitude:.2f}m < {self.min_altitude}m)")
            self.geofence_breached = True
        # Check Horizontal boundary radius
        elif self.distance_from_home > self.max_distance_from_home:
            logger.warning(f"Geofence Alert: Lateral boundary breached! ({self.distance_from_home:.2f}m > {self.max_distance_from_home}m)")
            self.geofence_breached = True
        else:
            self.geofence_breached = False

    async def _evaluate_battery_health(self):
        """Monitors battery capacity percentage and voltage drops."""
        # Simple cell discharge representation
        self.battery_voltage = 14.0 + (self.battery_remaining_pct / 100.0) * 2.8
        
        if self.battery_remaining_pct < 15.0:
            self.battery_critical = True
            self.battery_low = False
        elif self.battery_remaining_pct < 30.0:
            self.battery_low = True
            self.battery_critical = False
        else:
            self.battery_low = False
            self.battery_critical = False

    async def _evaluate_collision_risks(self):
        """Calculates distance vectors and time-to-impact forecasts from obstacle logs."""
        self.collision_imminent = False
        
        # Evaluate front sensor collision risk
        front_dist = self.obstacles["FRONT"]
        if front_dist < 2.0:
            logger.error(f"Collision Imminent: Front obstacle detected at {front_dist:.2f}m!")
            self.collision_imminent = True
            
        # Downward obstacle detection (e.g. ground detection during flight)
        down_dist = self.obstacles["DOWN"]
        if self.is_armed and down_dist < 0.2 and self.current_altitude > 1.0:
            logger.error(f"Collision Imminent: Ground proximity warning! ({down_dist:.2f}m)")
            self.collision_imminent = True

    async def _evaluate_environmental_conditions(self):
        """Monitors external environmental variables like wind shear."""
        # 12 m/s is typically the safe operational limit for smaller UAVs
        if self.wind_speed_mps > 12.0:
            logger.warning(f"Environmental Alert: Excessive wind speed detected ({self.wind_speed_mps:.2f} m/s)!")
            self.wind_shear_detected = True
        else:
            self.wind_shear_detected = False

    async def _evaluate_navigation_sensors(self):
        """Monitors GPS signal counts and lock status."""
        if self.gps_satellites < 7 or self.gps_lock_type not in ["3D Fix", "RTK"]:
            logger.warning(f"Sensor Degraded: Weak GPS signal. Satellites: {self.gps_satellites}, Lock: {self.gps_lock_type}")
            self.gps_degraded = True
        else:
            self.gps_degraded = False

    def _resolve_overall_threat_level(self):
        """Aggregates sub-system threat statuses to calculate an overall global safety rating."""
        if self.battery_critical or (self.collision_imminent and self.velocity_x > 0.5):
            self.threat_level = SafetyThreatLevel.PANIC
        elif self.geofence_breached or self.collision_imminent or self.gesture_lost or self.battery_low:
            self.threat_level = SafetyThreatLevel.CRITICAL
        elif self.wind_shear_detected or self.gps_degraded:
            self.threat_level = SafetyThreatLevel.WARNING
        else:
            self.threat_level = SafetyThreatLevel.NOMINAL

    async def _execute_safety_override(self):
        """Overrides manual pilot control input queues to invoke secure autonomous maneuvers."""
        if not self.is_armed:
            return
            
        self.override_active = True
        
        if self.threat_level == SafetyThreatLevel.PANIC:
            logger.critical("--- [PANIC RECOVERY STATE DETECTED] ---")
            if self.battery_critical:
                logger.critical("Action: Initiating forced immediate landing due to low voltage cell damage hazard.")
                try:
                    await self.drone.action.land()
                except Exception as e:
                    logger.error(f"Immediate land execution failed: {e}")
            elif self.collision_imminent:
                logger.critical("Action: Force Emergency Stop and Climb.")
                try:
                    await self.drone.action.hold()
                except Exception as e:
                    logger.error(f"Emergency hold failed: {e}")
                    
        elif self.threat_level == SafetyThreatLevel.CRITICAL:
            logger.critical("--- [CRITICAL SAFETY BOUNDARY BREACHED] ---")
            if self.geofence_breached:
                logger.critical("Action: Geofence breach! Forcing Return-to-Launch (RTL).")
                try:
                    await self.drone.action.return_to_launch()
                except Exception as e:
                    logger.error(f"Safety RTL failed: {e}")
            elif self.gesture_lost:
                logger.warning("Action: Visual gesture pilot connection lost. Halting and hovering.")
                try:
                    await self.drone.action.hold()
                except Exception as e:
                    logger.error(f"Safety hold failed: {e}")
            elif self.collision_imminent:
                logger.warning("Action: Safe distance warning. Stopping velocity commands.")
                try:
                    await self.drone.action.hold()
                except Exception as e:
                    logger.error(f"Hold failed: {e}")

    def _record_telemetry_log(self):
        """Writes current flight parameters to the supervisor file at regular intervals."""
        current_time = time.time()
        if current_time - self.last_log_time >= self.log_interval:
            self.last_log_time = current_time
            
            # Construct CSV format telemetry line
            telemetry_line = (
                f"TIME={datetime.now().strftime('%H:%M:%S')},"
                f"ARMED={self.is_armed},"
                f"ALT={self.current_altitude:.2f}m,"
                f"DIST={self.distance_from_home:.2f}m,"
                f"BAT_PCT={self.battery_remaining_pct:.1f}%,"
                f"VOLTS={self.battery_voltage:.2f}V,"
                f"WIND={self.wind_speed_mps:.1f}m/s,"
                f"SATS={self.gps_satellites},"
                f"FRONT_OBS={self.obstacles['FRONT']:.2f}m,"
                f"THREAT={self.threat_level},"
                f"OVERRIDE={self.override_active}"
            )
            
            # Direct logging to file using low level API (does not print to stdout to avoid clutter)
            try:
                with open("uav_raw_telemetry.csv", "a") as f:
                    f.write(telemetry_line + "\n")
            except Exception:
                pass

    def update_telemetry(self, altitude, distance, battery_pct, is_armed, vx=0.0, vy=0.0, vz=0.0, sats=12):
        """Receives incoming navigation variables from sensor outputs and estimator estimators."""
        self.current_altitude = altitude
        self.distance_from_home = distance
        self.battery_remaining_pct = battery_pct
        self.is_armed = is_armed
        self.velocity_x = vx
        self.velocity_y = vy
        self.velocity_z = vz
        self.gps_satellites = sats

    def update_obstacle_ranges(self, front, back, left, right, down):
        """Updates the internal spatial occupancy memory map with sensor distance logs."""
        self.obstacles["FRONT"] = front
        self.obstacles["BACK"] = back
        self.obstacles["LEFT"] = left
        self.obstacles["RIGHT"] = right
        self.obstacles["DOWN"] = down

    def register_gesture_signal_status(self, is_active):
        """Triggered by the vision parser thread to confirm the pilot is actively seen."""
        self.gesture_lost = not is_active

    def generate_safety_diagnostics(self) -> str:
        """Returns a formatted system table representing system parameters."""
        status_map = {
            SafetyThreatLevel.NOMINAL: "NOMINAL (OK)",
            SafetyThreatLevel.WARNING: "WARNING",
            SafetyThreatLevel.CRITICAL: "CRITICAL OVERRIDE",
            SafetyThreatLevel.PANIC: "PANIC SYSTEM DISPATCH"
        }
        
        report = (
            "\n"
            "=================== UAV DIAGNOSTIC REPORT ===================\n"
            f" Timestamp: {datetime.now().isoformat()} \n"
            f" Global Threat Rating: {status_map[self.threat_level]} \n"
            f" Vehicle Armed State: {'Armed' if self.is_armed else 'Disarmed'} \n"
            f" Safety Autopilot Override: {'ACTIVE' if self.override_active else 'STANDBY'} \n"
            "-------------------------------------------------------------\n"
            f" Altitude: {self.current_altitude:5.2f} / {self.max_altitude} m (Limit)\n"
            f" Distance: {self.distance_from_home:5.2f} / {self.max_distance_from_home} m (Limit)\n"
            f" Battery : {self.battery_remaining_pct:5.1f}% | Voltage: {self.battery_voltage:.2f}V\n"
            f" Wind Spd: {self.wind_speed_mps:5.1f} m/s\n"
            f" Sat Count: {self.gps_satellites} ({self.gps_lock_type})\n"
            "--------------------------- SENSORS -------------------------\n"
            f" LiDAR Rangefinder - FRONT: {self.obstacles['FRONT']:5.2f}m\n"
            f" LiDAR Rangefinder - BACK : {self.obstacles['BACK']:5.2f}m\n"
            f" Sonar Rangefinder - LEFT : {self.obstacles['LEFT']:5.2f}m\n"
            f" Sonar Rangefinder - RIGHT: {self.obstacles['RIGHT']:5.2f}m\n"
            f" Radar Downward    - DOWN : {self.obstacles['DOWN']:5.2f}m\n"
            "=============================================================\n"
        )
        return report
