# Hand Gesture-Based UAV Controller 🛸👋

An interactive hand gesture recognition system designed to control unmanned aerial vehicles (UAVs) running the PX4 Autopilot. This application bridges deep learning computer vision (MediaPipe) with autonomous flight controllers (MAVLink/MAVSDK) to enable direct, touchless human-drone interaction.

---

## 🌟 Key Features
- **Real-Time Hand Tracking**: Uses a high-performance deep learning model (MediaPipe Tasks Vision) to locate and track 21 hand landmarks in real-time.
- **Glassmorphic HUD Overlay**: Provides a beautiful, translucent head-up display showing active gesture detection, confidence scores, tracked hand details (left/right), and camera frame rate.
- **Neon Skeleton Visualization**: High-contrast, color-coded skeleton layout for rapid debugging and beautiful visual output.
- **PX4 Autopilot Integration**: Translates human hand expressions into industry-standard MAVLink/Offboard commands via MAVSDK.
- **Command Smoothing**: Employs rolling window prediction filtering to prevent erratic drone behaviors from momentary classification fluctuations.
- **Safety Supervisor Overlay**: Includes automatic geofencing, obstacle-avoidance, signal loss hold-modes, and critical battery fail-safes.

---

## 🛡️ Safe UAV Mobility & Fail-Safes
Safety is a core design requirement of this gesture control platform. The application employs safety guardrails that run in parallel with the gesture engine:
1. **Safety Supervisor Overlay ([safety_manager.py](file:///d:/freelancing/Deep%20Learning%20Model/safety_manager.py))**: An independent supervisor monitoring altitude, battery life, signal continuity, and sensor readings. It is granted higher priority than human gesture commands and can force an override.
2. **Collision Avoidance System ([obstacle_sensor.py](file:///d:/freelancing/Deep%20Learning%20Model/obstacle_sensor.py))**: Simulates rangefinder/LiDAR data feeds. If the range to an obstacle falls below $2.0\text{ meters}$, manual forward commands are blocked, and the UAV is forced into a stationary hover.
3. **Geofencing Constraints**: Hardcoded limits keep the drone within a safe virtual bubble: a max altitude of $15.0\text{ meters}$ and max radius of $50.0\text{ meters}$ from home.
4. **Loss of Signal (LOS) Fail-Safe**: If a hand gesture is not actively tracked for a continuous frame threshold, the drone immediately halts forward speed and hovers in place.
5. **Critical Battery Recovery**: Automatically triggers immediate landing if battery levels drop below $20\%$.

---

## 🏗️ Architecture & Data Flow

```mermaid
graph TD
    A[Webcam Feed / Video Capture] -->|BGR Frame| B[OpenCV Processing]
    B -->|Mirror & SRGB Conversion| C[MediaPipe Gesture Recognizer]
    C -->|Hand Landmarks & Category| D[Prediction Smoothing Buffer]
    D -->|Filtered Gesture Sign| E[UAV Gesture Controller]
    E -->|MAVLink Protocol| F[PX4 Autopilot Software/Hardware]
    F -->|Telemetry feedback| E
```

---

## 🕹️ Hand Gesture to Flight Command Mappings

The gesture detection engine maps visual signs to flight controllers using the following preset logic:

| Gesture Name | Hand Gesture Sign | Flight Command | Action Description |
| :--- | :---: | :---: | :--- |
| **Thumb Up** | 👍 | `TAKEOFF` | Disarm, Arm, and ascend to a default altitude of 2.5m |
| **Thumb Down** | 👎 | `LAND` | Descend slowly at current coordinates and disarm upon touchdown |
| **Closed Fist** | ✊ | `HOLD / HOVER` | Pause offboard control and hover in place (Hold mode) |
| **Open Palm** | 🖐️ | `MOVE FORWARD` | Transition to Offboard mode and move forward at $1.5\text{ m/s}$ |
| **Victory / Peace** | ✌️ | `RETURN TO LAUNCH` | Trigger Return-to-Launch (RTL) mode to fly back to home point |

---

## 🛠️ Requirements & Installation

This project utilizes `pymavlink` and `mavsdk` for drone telemetry and commands, along with standard deep learning vision tools.

### Prerequisites
- Python 3.8 - 3.11
- A standard USB webcam

### Setup
1. **Clone the project workspace**
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Download Model File**: The gesture recognition task model (`gesture_recognizer.task`) will automatically download from the Google CDN upon the first run of the script.

---

## 🚀 Running the Controller

The application can be run in two modes: **Webcam Gestures** (default, with fallback to keyboard inputs) or **Keyboard Emulator** (if no camera is connected).

### Step 1: Initialize Virtual Environment & Dependencies
Ensure your dependencies are installed inside the workspace virtual environment:
```bash
# Activate virtual environment (Windows)
.\venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### Step 2: Start the Controller
Run the main controller entry script:
```bash
python uav_controller.py
```
> [!NOTE]
> On the first startup, the MediaPipe Gesture Recognizer model (`gesture_recognizer.task`) will download automatically from Google's CDN to the root folder.

### Step 3: Piloting the Drone

#### Option A: Hand Gestures (Camera Mode)
Show your hand to the webcam. The system will detect hand joint skeletons in real-time and dispatch commands to the flight controller:
* 👍 **Thumb Up**: Arms motors and climbs to a default takeoff height ($2.5\text{m}$).
* 🖐️ **Open Palm**: Transitions into offboard mode and flies forward at $2.0\text{ m/s}$.
* ✊ **Closed Fist**: Cancels velocity commands and enters a stationary hovering GPS hold.
* ✌️ **Victory (Peace Sign)**: Commands the UAV to fly back to the coordinate origin and land.
* 👎 **Thumb Down**: Initiates immediate landing sequence and disarms motors on touchdown.

#### Option B: Keyboard Emulator (Simulation Mode)
If a webcam is not available, the dashboard defaults to simulation grid mode. Focus the window and press the following keys to trigger flight state changes and test safety responses:
* `T` — Arm & Takeoff (Climb to $2.5\text{m}$)
* `W` — Move Forward (Increments North Y-coordinate, flying closer to simulated walls)
* `S` — Move Backward (Decrements North Y-coordinate)
* `A` / `D` — Slide Left / Right (Adjusts East X-coordinate)
* `L` — Command Landing sequence
* `O` — Spawn a mock obstacle directly in front of the LiDAR beam (tests collision braking)
* `B` — Simulate high wind gust shear (tests wind safety hover triggers)
* `P` — Print detailed safety diagnostics report in the terminal console
* `Q` — Gracefully disconnect and exit
