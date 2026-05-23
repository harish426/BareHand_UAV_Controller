#!/usr/bin/env python3
"""
UAV Hand Gesture Controller & Safe Mobility Demonstrator
--------------------------------------------------------
Bridges MediaPipe Hand Gesture Recognition with PX4 Autopilot flight commands
via MAVSDK. Includes a built-in telemetry physics simulator that models drone coordinates,
battery discharge, and spatial movement in a simulated environment.

This allows demonstrating safe mobility features (collision avoidance, geofencing, 
signal loss triggers, and battery recovery) without needing external simulators.
"""

import asyncio
import cv2
import os
import sys
import time
import math
import random
from collections import deque, Counter

# Safe Mobility Imports
try:
    from safety_manager import SafetyManager, SafetyThreatLevel
    from obstacle_sensor import ObstacleSensor
except ImportError:
    SafetyManager = None
    ObstacleSensor = None

# Configurations
MODEL_PATH = "gesture_recognizer.task"
CONNECTION_ADDRESS = "udp://:14540"  # Default address for PX4 SITL simulator
CONFIDENCE_THRESHOLD = 0.65

# -------------------------------------------------------------
# DYNAMIC VEHICLE PHYSICS SIMULATOR (Mock MAVSDK Fallback)
# -------------------------------------------------------------
class SimulatedUAVPhysics:
    """Simulates 3D spatial physics, telemetry updates, and battery decay."""
    def __init__(self):
        self.x = 0.0          # East position (meters)
        self.y = 0.0          # North position (meters)
        self.z = 0.0          # Altitude (meters)
        self.vx = 0.0         # Velocity X (m/s)
        self.vy = 0.0         # Velocity Y (m/s)
        self.vz = 0.0         # Velocity Z (m/s)
        self.yaw = 0.0        # Yaw angle (degrees)
        self.battery = 100.0  # Battery percentage
        self.is_armed = False
        self.flight_mode = "DISARMED"
        
        # Home point
        self.home_x = 0.0
        self.home_y = 0.0
        self.home_z = 0.0

    def get_distance_from_home(self) -> float:
        return math.sqrt((self.x - self.home_x)**2 + (self.y - self.home_y)**2)

    def step(self, dt=0.1):
        """Physics integration step run at 10Hz."""
        if not self.is_armed:
            self.vx, self.vy, self.vz = 0.0, 0.0, 0.0
            self.z = max(0.0, self.z - 9.8 * dt)  # gravity falls to ground if disarmed
            self.flight_mode = "DISARMED"
            return
            
        # Update coordinates based on velocities
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.z += self.vz * dt
        
        # Clamp drone to ground floor
        if self.z <= 0.0:
            self.z = 0.0
            self.vz = max(0.0, self.vz)
            
        # Simulated slow battery drain
        drain_rate = 0.05 if self.flight_mode == "OFFBOARD" else 0.02
        self.battery = max(0.0, self.battery - drain_rate)

# Instantiated simulator physics singleton
uav_sim = SimulatedUAVPhysics()

class MockAction:
    async def arm(self):
        print("[Sim Autopilot] Arming drone motors...")
        uav_sim.is_armed = True
        uav_sim.flight_mode = "ARMED"
        await asyncio.sleep(0.3)
        
    async def disarm(self):
        print("[Sim Autopilot] Disarming drone motors...")
        uav_sim.is_armed = False
        uav_sim.flight_mode = "DISARMED"
        await asyncio.sleep(0.3)
        
    async def takeoff(self):
        if not uav_sim.is_armed:
            print("[Sim Autopilot] Takeoff failed: Motors not armed.")
            return
        print("[Sim Autopilot] Executing Takeoff. Climbing to 2.5m...")
        uav_sim.flight_mode = "TAKEOFF"
        uav_sim.vz = 0.8  # Ascend velocity
        # Async climb simulation
        while uav_sim.z < 2.5:
            await asyncio.sleep(0.1)
        uav_sim.z = 2.5
        uav_sim.vz = 0.0
        uav_sim.flight_mode = "HOLD"
        print("[Sim Autopilot] Takeoff complete. Hovering.")
        
    async def land(self):
        print("[Sim Autopilot] Executing Landing sequence...")
        uav_sim.flight_mode = "LANDING"
        uav_sim.vz = -0.5  # Descend speed
        uav_sim.vx, uav_sim.vy = 0.0, 0.0
        while uav_sim.z > 0.05:
            await asyncio.sleep(0.1)
        uav_sim.z = 0.0
        uav_sim.vz = 0.0
        uav_sim.is_armed = False
        uav_sim.flight_mode = "DISARMED"
        print("[Sim Autopilot] Touchdown complete. Disarmed.")
        
    async def hold(self):
        print("[Sim Autopilot] Offboard overridden: Holding position (Hover).")
        uav_sim.flight_mode = "HOLD"
        uav_sim.vx, uav_sim.vy, uav_sim.vz = 0.0, 0.0, 0.0
        await asyncio.sleep(0.2)
        
    async def return_to_launch(self):
        print("[Sim Autopilot] Command: RTL (Return to Launch). Flying home...")
        uav_sim.flight_mode = "RTL"
        # Fly back to home coordinates (0,0)
        # Climb to safety return altitude first
        safe_return_alt = max(uav_sim.z, 5.0)
        uav_sim.vz = 1.0
        while uav_sim.z < safe_return_alt:
            await asyncio.sleep(0.1)
        uav_sim.z = safe_return_alt
        uav_sim.vz = 0.0
        
        # Navigate laterally home
        dist = uav_sim.get_distance_from_home()
        while dist > 0.2:
            dx = uav_sim.home_x - uav_sim.x
            dy = uav_sim.home_y - uav_sim.y
            angle = math.atan2(dy, dx)
            uav_sim.vx = 2.0 * math.cos(angle)
            uav_sim.vy = 2.0 * math.sin(angle)
            await asyncio.sleep(0.1)
            dist = uav_sim.get_distance_from_home()
            
        uav_sim.vx, uav_sim.vy = 0.0, 0.0
        print("[Sim Autopilot] Reached Home coordinate. Landing...")
        await self.land()

class MockOffboard:
    async def start(self):
        print("[Sim Autopilot] Offboard session initiated.")
        uav_sim.flight_mode = "OFFBOARD"
        await asyncio.sleep(0.1)
        
    async def stop(self):
        print("[Sim Autopilot] Offboard session terminated.")
        uav_sim.vx, uav_sim.vy, uav_sim.vz = 0.0, 0.0, 0.0
        await asyncio.sleep(0.1)
        
    async def set_velocity_body(self, vel):
        # Update velocities in body frame coordinates
        uav_sim.vx = vel.right_m_s
        uav_sim.vy = vel.forward_m_s
        uav_sim.vz = -vel.down_m_s

class MockSystem:
    def __init__(self):
        self.action = MockAction()
        self.offboard = MockOffboard()
    async def connect(self, system_address=None):
        print(f"[Sim SDK] Connecting to MAVLink endpoint: {system_address}")
        await asyncio.sleep(0.5)
        print("[Sim SDK] MAVLink active.")

# Connect MAVSDK structures
try:
    from mavsdk import System
    from mavsdk.offboard import OffboardVelocityBodyYawspeed
except ImportError:
    System = MockSystem
    class OffboardVelocityBodyYawspeed:
        def __init__(self, forward_m_s, right_m_s, down_m_s, yawspeed_deg_s):
            self.forward_m_s = forward_m_s
            self.right_m_s = right_m_s
            self.down_m_s = down_m_s
            self.yawspeed_deg_s = yawspeed_deg_s

# -------------------------------------------------------------
# UAV GESTURE BRIDGE LOGIC
# -------------------------------------------------------------
class UAVGestureBridge:
    def __init__(self, drone_sys: System, safety_manager=None):
        self.drone = drone_sys
        self.safety_manager = safety_manager
        self.current_state = "LANDED"  
        self.offboard_active = False
        self.smoothing_buffer = deque(maxlen=8)
        self.last_gesture = "NONE"
        
    async def process_gesture(self, gesture: str):
        """Processes hand sign transitions and dispatches commands."""
        # 1. Ignore manual gesture inputs if Safety override is actively suppressing controls
        if self.safety_manager and self.safety_manager.override_active:
            if gesture != "NONE" and gesture != self.last_gesture:
                print(f"[Bridge Override] Gesture '{gesture}' ignored. Safe Mobility Supervisor is in control.")
            self.last_gesture = gesture
            return

        if gesture == self.last_gesture:
            return  # Trigger command changes on transition edges only
            
        self.last_gesture = gesture
        print(f"\n[Command Dispatch] Gesture: {gesture.upper()}")
        
        try:
            if gesture == "Thumb_Up":
                # Arm + Takeoff
                if uav_sim.flight_mode in ["DISARMED", "HOLD"] and uav_sim.z < 0.2:
                    self.current_state = "TAKING_OFF"
                    await self.drone.action.arm()
                    # Trigger non-blocking takeoff task
                    asyncio.create_task(self.drone.action.takeoff())
                    self.current_state = "FLYING"
                    
            elif gesture == "Thumb_Down":
                # Land
                if uav_sim.z > 0.1:
                    self.current_state = "LANDING"
                    if self.offboard_active:
                        await self.drone.offboard.stop()
                        self.offboard_active = False
                    asyncio.create_task(self.drone.action.land())
                    self.current_state = "LANDED"
                    
            elif gesture == "Closed_Fist":
                # Hover Hold
                if uav_sim.z > 0.1:
                    self.current_state = "FLYING"
                    if self.offboard_active:
                        await self.drone.offboard.stop()
                        self.offboard_active = False
                    await self.drone.action.hold()
                    
            elif gesture == "Open_Palm":
                # Fly Forward
                if uav_sim.z > 0.4:
                    self.current_state = "OFFBOARD"
                    if not self.offboard_active:
                        await self.drone.offboard.set_velocity_body(OffboardVelocityBodyYawspeed(0,0,0,0))
                        await self.drone.offboard.start()
                        self.offboard_active = True
                    
                    # Command forward body velocity (2.0 m/s forward speed)
                    await self.drone.offboard.set_velocity_body(OffboardVelocityBodyYawspeed(2.0, 0, 0, 0))
                    
            elif gesture == "Victory":
                # Return to Launch
                if uav_sim.z > 0.1:
                    self.current_state = "RTL"
                    if self.offboard_active:
                        await self.drone.offboard.stop()
                        self.offboard_active = False
                    asyncio.create_task(self.drone.action.return_to_launch())
                    
            elif gesture == "NONE":
                # Halt offboard moving if hand signals are lost
                if self.offboard_active:
                    print("[Bridge LOS] Hand gesture signal lost. Engaging auto hold.")
                    await self.drone.offboard.stop()
                    self.offboard_active = False
                    await self.drone.action.hold()
                    self.current_state = "FLYING"
                    
        except Exception as e:
            print(f"[Bridge Error] Command dispatch failed: {e}")

# -------------------------------------------------------------
# GRAPHICAL HUD DISPLAY & MAIN LOOP
# -------------------------------------------------------------
def draw_detailed_hud(frame, bridge, safety_mgr):
    """Draws a professional avionics primary flight display (PFD) HUD overlay."""
    h, w, _ = frame.shape
    
    # 1. Overlay card container
    hud_overlay = frame.copy()
    cv2.rectangle(hud_overlay, (15, 15), (330, 240), (20, 20, 20), -1)
    
    # Border transitions based on safety override statuses
    border_color = (0, 255, 100)      # Green (Nominal)
    if safety_mgr:
        if safety_mgr.threat_level == SafetyThreatLevel.WARNING:
            border_color = (0, 215, 255)  # Orange
        elif safety_mgr.threat_level == SafetyThreatLevel.CRITICAL:
            border_color = (0, 0, 255)    # Red
        elif safety_mgr.threat_level == SafetyThreatLevel.PANIC:
            border_color = (0, 0, 255)    # Red flashing
            
    cv2.rectangle(hud_overlay, (15, 15), (330, 240), border_color, 2)
    cv2.addWeighted(hud_overlay, 0.75, frame, 0.25, 0, frame)

    # 2. Text layout parameters
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Title Header
    cv2.putText(frame, "AVIONICS HUD DOCK", (30, 38), font, 0.55, (255, 255, 255), 2)
    cv2.line(frame, (30, 48), (315, 48), (80, 80, 80), 1)
    
    # Flight State parameters
    cv2.putText(frame, f"FLIGHT MODE: {uav_sim.flight_mode}", (30, 68), font, 0.42, (220, 220, 220), 1)
    cv2.putText(frame, f"COORDINATES: X={uav_sim.x:5.1f} Y={uav_sim.y:5.1f}", (30, 88), font, 0.42, (200, 200, 200), 1)
    cv2.putText(frame, f"ALTITUDE   : {uav_sim.z:5.2f} / 15m", (30, 108), font, 0.42, (200, 200, 200), 1)
    
    # Speed velocity indicators
    speed = math.sqrt(uav_sim.vx**2 + uav_sim.vy**2 + uav_sim.vz**2)
    cv2.putText(frame, f"VELOCITY   : {speed:5.2f} m/s", (30, 128), font, 0.42, (200, 200, 200), 1)
    
    # Battery scale bar
    battery_color = (0, 255, 100) if uav_sim.battery > 30 else (0, 0, 255)
    cv2.putText(frame, f"BATTERY    : {uav_sim.battery:5.1f}%", (30, 150), font, 0.42, (200, 200, 200), 1)
    cv2.rectangle(frame, (150, 142), (280, 150), (40, 40, 40), -1)
    fill_w = int(130 * (uav_sim.battery / 100.0))
    if fill_w > 0:
        cv2.rectangle(frame, (150, 142), (150 + fill_w, 150), battery_color, -1)
        
    # Sensor displays
    if safety_mgr:
        cv2.putText(frame, f"FRONT LiDAR: {safety_mgr.obstacles['FRONT']:5.2f}m", (30, 172), font, 0.42, (0, 255, 255), 1)
        cv2.putText(frame, f"DOWN RADAR : {safety_mgr.obstacles['DOWN']:5.2f}m", (30, 192), font, 0.42, (0, 255, 255), 1)
        
        # Global alarm indicators
        if safety_mgr.override_active:
            override_overlay = frame.copy()
            cv2.rectangle(override_overlay, (30, 203), (315, 230), (0, 0, 255), -1)
            cv2.addWeighted(override_overlay, 0.8, frame, 0.2, 0, frame)
            cv2.putText(frame, "!!! SAFETY OVERRIDE ACTIVE !!!", (45, 221), font, 0.45, (255, 255, 255), 2)
        else:
            cv2.putText(frame, f"SYSTEM STATUS: NOMINAL", (30, 221), font, 0.42, (0, 255, 100), 1)

    # 3. Legend / Interactive Guide
    cv2.rectangle(frame, (w - 280, 15), (w - 15, 220), (30, 30, 30), -1)
    cv2.rectangle(frame, (w - 280, 15), (w - 15, 220), (100, 100, 100), 1)
    cv2.putText(frame, "SIMULATION CONTROLS", (w - 260, 35), font, 0.48, (255, 215, 0), 2)
    cv2.line(frame, (w - 260, 42), (w - 35, 42), (100, 100, 100), 1)
    
    controls = [
        "[T] - Arm & Takeoff (Simulate)",
        "[L] - Trigger Landing sequence",
        "[W] - Move Forward (N: Y+)",
        "[S] - Move Backward (S: Y-)",
        "[A] - Slide Left (W: X-)",
        "[D] - Slide Right (E: X+)",
        "[O] - Spawn Obstacle at 1.5m",
        "[B] - Simulate Wind Gust (15m/s)"
    ]
    for idx, text in enumerate(controls):
        cv2.putText(frame, text, (w - 265, 62 + idx * 19), font, 0.38, (230, 230, 230), 1)

async def run_uav_vision_loop(bridge: UAVGestureBridge, safety_mgr: SafetyManager):
    """Webcam feed execution and keyboard emulator controls loop."""
    # Search for MediaPipe task file
    use_cam = True
    if not os.path.exists(MODEL_PATH):
        print(f"Warning: MediaPipe task file '{MODEL_PATH}' was not found.")
        print("Falling back to pure Keyboard Emulator Mode...")
        use_cam = False

    cap = None
    recognizer = None
    if use_cam:
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE
        )
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Webcam offline or inaccessible. Falling back to Keyboard simulation...")
            use_cam = False
        else:
            recognizer = vision.GestureRecognizer.create_from_options(options)

    # Graphical Window Setup
    win_name = "Safe UAV Mobility Gestures & Simulator Panel"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 960, 540)
    
    print("\n----------------- FLYING CENTER DOCK ACTIVE -----------------")
    print("Use keyboard keys (T, L, W, S, A, D, O, B) in the display window")
    print("to pilot the drone manually or show hand gestures to the camera.")
    print("Watch how the Safety Supervisor overrides movements when values breach thresholds.")
    print("-------------------------------------------------------------")

    last_frame_time = time.time()
    
    # Physics Loop thread run alongside vision
    async def physics_loop():
        while True:
            # 10Hz step integrations
            uav_sim.step(dt=0.1)
            # Sync coordinates to obstacle rangefinder calculator
            if safety_mgr:
                safety_mgr.drone.offboard = MockOffboard()  # mock loop binds
            await asyncio.sleep(0.1)
            
    asyncio.create_task(physics_loop())

    try:
        # Loop frames
        while cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) >= 1:
            frame = None
            if use_cam and cap:
                ret, frame = cap.read()
                if not ret:
                    use_cam = False
                    
            if frame is None:
                # Create a beautiful dark grid simulation background if camera is not used
                frame = np_grid_frame = np_blank = bytes([0])
                # Generate simple virtual black field
                import numpy as np
                frame = np.zeros((540, 960, 3), dtype=np.uint8)
                # Draw subtle background grid pattern
                for y in range(0, 540, 40):
                    cv2.line(frame, (0, y), (960, y), (20, 20, 20), 1)
                for x in range(0, 960, 40):
                    cv2.line(frame, (x, 0), (x, 540), (20, 20, 20), 1)
                # Watermark
                cv2.putText(frame, "SIMULATION GRID (CAMERA DISCONNECTED)", (300, 280), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)

            frame = cv2.flip(frame, 1)
            
            # Gesture detection path
            active_gesture = "NONE"
            if use_cam and recognizer and cap:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                results = recognizer.recognize(mp_image)
                
                if results.gestures and len(results.gestures) > 0:
                    top_gesture = results.gestures[0][0]
                    if top_gesture.score >= CONFIDENCE_THRESHOLD:
                        active_gesture = top_gesture.category_name
                        
            # Smooth gesture values
            bridge.smoothing_buffer.append(active_gesture)
            counter = Counter(bridge.smoothing_buffer)
            smoothed_gesture = counter.most_common(1)[0][0]
            
            # Feed state updates to safety supervisor
            if safety_mgr:
                safety_mgr.register_gesture_signal_status(smoothed_gesture != "NONE")
                # Feed rangefinder simulated position coordinates
                obstacle_sensor = next((t for t in asyncio.all_tasks() if "sensing" in str(t)), None)
                # Update position coordinate properties in safety mgr
                safety_mgr.update_telemetry(
                    altitude=uav_sim.z,
                    distance=uav_sim.get_distance_from_home(),
                    battery_pct=uav_sim.battery,
                    is_armed=uav_sim.is_armed,
                    vx=uav_sim.vx,
                    vy=uav_sim.vy,
                    vz=uav_sim.vz
                )
                
            # Submit inputs
            asyncio.create_task(bridge.process_gesture(smoothed_gesture))
            
            # Key presses emulator handler
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('t') or key == ord('T'):
                # Simulate takeoff request
                print("[Manual Keyboard Command] ARM & TAKEOFF")
                bridge.smoothing_buffer.clear()
                asyncio.create_task(bridge.process_gesture("Thumb_Up"))
            elif key == ord('l') or key == ord('L'):
                # Simulate land request
                print("[Manual Keyboard Command] LAND")
                bridge.smoothing_buffer.clear()
                asyncio.create_task(bridge.process_gesture("Thumb_Down"))
            elif key == ord('w') or key == ord('W'):
                # Accelerate forward
                if uav_sim.z > 0.4 and not (safety_mgr and safety_mgr.override_active):
                    uav_sim.flight_mode = "OFFBOARD"
                    uav_sim.vy = 2.0
                    print(f"[Manual Move] Accelerating Forward. Y={uav_sim.y:.1f}m")
            elif key == ord('s') or key == ord('S'):
                # Accelerate backward
                if uav_sim.z > 0.4 and not (safety_mgr and safety_mgr.override_active):
                    uav_sim.flight_mode = "OFFBOARD"
                    uav_sim.vy = -2.0
                    print(f"[Manual Move] Accelerating Backward. Y={uav_sim.y:.1f}m")
            elif key == ord('a') or key == ord('A'):
                # Slide Left
                if uav_sim.z > 0.4 and not (safety_mgr and safety_mgr.override_active):
                    uav_sim.flight_mode = "OFFBOARD"
                    uav_sim.vx = -2.0
                    print(f"[Manual Move] Sliding Left. X={uav_sim.x:.1f}m")
            elif key == ord('d') or key == ord('D'):
                # Slide Right
                if uav_sim.z > 0.4 and not (safety_mgr and safety_mgr.override_active):
                    uav_sim.flight_mode = "OFFBOARD"
                    uav_sim.vx = 2.0
                    print(f"[Manual Move] Sliding Right. X={uav_sim.x:.1f}m")
            elif key == ord('o') or key == ord('O'):
                # Inject mock wall in front (spawn wall close by)
                if safety_mgr:
                    print("[Environment SIM] Spawning simulated object directly in front of LiDAR beam!")
                    safety_mgr.obstacles["FRONT"] = 1.2
            elif key == ord('b') or key == ord('B'):
                # Inject high wind shear speed
                if safety_mgr:
                    print("[Environment SIM] Wind speed gust injected: 15.2 m/s!")
                    safety_mgr.wind_speed_mps = 15.2
                    
            # Render HUD Display graphics
            draw_detailed_hud(frame, bridge, safety_mgr)
            
            # Print diagnostic reports in terminal if 'P' or 'p' is pressed
            if key == ord('p') or key == ord('P'):
                if safety_mgr:
                    print(safety_mgr.generate_safety_diagnostics())
            
            cv2.imshow(win_name, frame)
            await asyncio.sleep(0.03)  # limit UI rendering to 30fps
            
    finally:
        if cap:
            cap.release()
        if recognizer:
            recognizer.close()
        cv2.destroyAllWindows()
        print("[System] Safe mobility demonstrator closed successfully.")

async def main():
    print("Initiating Safe UAV Mobility system bridge...")
    
    # Initialize Autopilot connection MAVSDK System
    drone = System()
    await drone.connect(system_address=CONNECTION_ADDRESS)
    
    # Create safe mobility components
    safety_mgr = None
    sensor = None
    if SafetyManager and ObstacleSensor:
        safety_mgr = SafetyManager(drone)
        sensor = ObstacleSensor(safety_mgr)
        
        # Start safety and rangefinder monitoring
        t1 = asyncio.create_task(safety_mgr.monitor_safety(), name="safety_monitor")
        t2 = asyncio.create_task(sensor.start_sensing(), name="sensing")
        
        # Attach position updater task to link coordinate physics to sensors
        async def position_sync_loop():
            while True:
                sensor.update_drone_position(uav_sim.x, uav_sim.y, uav_sim.z)
                await asyncio.sleep(0.05)
                
        asyncio.create_task(position_sync_loop())
        
    bridge = UAVGestureBridge(drone, safety_mgr)
    
    # Launch UI Loop
    await run_uav_vision_loop(bridge, safety_mgr)

if __name__ == "__main__":
    asyncio.run(main())
