import cv2
import os
import sys
import time
import urllib.request
from collections import deque, Counter

# Ensure dependencies are available before importing mediapipe
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except ImportError:
    print("Error: MediaPipe is not installed. Please install it using 'pip install mediapipe'.")
    sys.exit(1)

# Configuration
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
MODEL_PATH = "gesture_recognizer.task"
CONFIDENCE_THRESHOLD = 0.5

# Skeleton connection map for hand joints (21 landmarks)
CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (9, 10), (10, 11), (11, 12),
    # Ring finger
    (13, 14), (14, 15), (15, 16),
    # Pinky finger
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Knuckles / Palm Base
    (5, 9), (9, 13), (13, 17)
]

def download_model():
    """Download the pre-trained MediaPipe Gesture Recognizer model if it doesn't exist."""
    if not os.path.exists(MODEL_PATH):
        print(f"Model file '{MODEL_PATH}' not found. Downloading from Google CDN...")
        print("This is a one-time download (~5.6 MB). Please wait...")
        
        def reporthook(blocknum, blocksize, totalsize):
            readsofar = blocknum * blocksize
            if totalsize > 0:
                percent = min(100.0, readsofar * 100.0 / totalsize)
                sys.stdout.write(f"\rDownloading: {percent:5.1f}% [{readsofar}/{totalsize} bytes]")
                sys.stdout.flush()
            else:
                sys.stdout.write(f"\rRead {readsofar} bytes")
                sys.stdout.flush()
                
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook)
            print("\nDownload complete! Model saved successfully.")
        except Exception as e:
            print(f"\nError downloading model: {e}")
            print(f"Please download the model manually from:")
            print(MODEL_URL)
            print(f"and save it as '{MODEL_PATH}' in this folder.")
            sys.exit(1)

def draw_hand_skeleton(frame, landmarks):
    """Draw a gorgeous, color-coded neon skeleton and label the fingertips."""
    h, w, _ = frame.shape
    coords = []
    
    # Calculate pixel coordinates for all 21 landmarks
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        coords.append((cx, cy))
        
    # Map connections to specific BGR colors for each finger
    # BGR format: (Blue, Green, Red)
    connection_colors = {
        # Thumb: Neon Orange-Red
        (0, 1): (0, 120, 255), (1, 2): (0, 120, 255), (2, 3): (0, 120, 255), (3, 4): (0, 120, 255),
        # Index: Neon Green
        (0, 5): (0, 255, 100), (5, 6): (0, 255, 100), (6, 7): (0, 255, 100), (7, 8): (0, 255, 100),
        # Middle: Neon Yellow
        (9, 10): (0, 235, 235), (10, 11): (0, 235, 235), (11, 12): (0, 235, 235),
        # Ring: Neon Cyan/Blue
        (13, 14): (255, 150, 0), (14, 15): (255, 150, 0), (15, 16): (255, 150, 0),
        # Pinky: Neon Magenta/Pink
        (0, 17): (200, 0, 255), (17, 18): (200, 0, 255), (18, 19): (200, 0, 255), (19, 20): (200, 0, 255),
        # Knuckles / Palm Base: Muted Silver/Grey
        (5, 9): (200, 200, 200), (9, 13): (200, 200, 200), (13, 17): (200, 200, 200)
    }
    
    # Draw bones with respective finger colors
    for connection in CONNECTIONS:
        pt1 = coords[connection[0]]
        pt2 = coords[connection[1]]
        # Look up color with bidirectional key check
        color = connection_colors.get(connection, connection_colors.get((connection[1], connection[0]), (255, 120, 0)))
        cv2.line(frame, pt1, pt2, color, 2, cv2.LINE_AA)
        
    # Define fingertip indices, names and their corresponding colors
    fingertips = {
        4: ("THUMB", (0, 120, 255)),
        8: ("INDEX", (0, 255, 100)),
        12: ("MIDDLE", (0, 235, 235)),
        16: ("RING", (255, 150, 0)),
        20: ("PINKY", (200, 0, 255))
    }
    
    # Draw joints and fingertip labels
    for idx, pt in enumerate(coords):
        if idx in fingertips: # Fingertips
            name, color = fingertips[idx]
            # Draw fingertip joint circle matching the finger color
            cv2.circle(frame, pt, 6, color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 8, color, 1, cv2.LINE_AA)
            
            # Position label slightly above and to the right of the fingertip
            label_pos = (pt[0] + 12, pt[1] - 8)
            
            # Ensure label doesn't go off-screen
            label_x = min(max(label_pos[0], 0), w - 80)
            label_y = min(max(label_pos[1], 15), h - 10)
            
            # Draw black drop-shadow for high legibility
            cv2.putText(frame, name, (label_x + 1, label_y + 1), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, name, (label_x, label_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            
        elif idx == 0: # Wrist
            # Larger concentric tracker (Neon Purple/Pink)
            cv2.circle(frame, pt, 9, (255, 0, 128), 2, cv2.LINE_AA)
            cv2.circle(frame, pt, 4, (255, 0, 128), -1, cv2.LINE_AA)
        else:
            # Other joints (Neon Purple)
            cv2.circle(frame, pt, 4, (200, 0, 255), -1, cv2.LINE_AA)

def draw_hud(frame, gesture, confidence, hand_type, fps):
    """Draw a translucent glassmorphic card on the upper-left corner of the stream."""
    h, w, _ = frame.shape
    
    # Positioning of the card
    card_x1, card_y1 = 20, 20
    card_x2, card_y2 = 300, 190
    
    # Create translucent dark overlay background
    overlay = frame.copy()
    cv2.rectangle(overlay, (card_x1, card_y1), (card_x2, card_y2), (30, 25, 25), -1) # Dark charcoal background
    cv2.rectangle(overlay, (card_x1, card_y1), (card_x2, card_y2), (255, 0, 128), 1) # Neon magenta border
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    
    # App branding title
    cv2.putText(frame, "HAND SIGN DETECTOR", (card_x1 + 15, card_y1 + 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1, cv2.LINE_AA) # Gold
                
    # Decorative separation line
    cv2.line(frame, (card_x1 + 15, card_y1 + 35), (card_x2 - 15, card_y1 + 35), (80, 80, 80), 1, cv2.LINE_AA)
    
    # Recognized sign (Large text)
    display_gesture = gesture.replace("_", " ").upper()
    if display_gesture == "NONE":
        display_gesture = "SEARCHING..."
        gesture_color = (150, 150, 150) # Muted gray
    else:
        gesture_color = (0, 255, 100) # Bright neon green
        
    cv2.putText(frame, display_gesture, (card_x1 + 15, card_y1 + 68), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, gesture_color, 2, cv2.LINE_AA)
                
    # Hand context & Current frame rate
    info_text = f"Hand: {hand_type}  |  FPS: {int(fps)}"
    cv2.putText(frame, info_text, (card_x1 + 15, card_y1 + 95), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
                
    # Confidence metrics
    conf_text = f"Confidence: {confidence:.1%}" if gesture != "NONE" else "Confidence: --"
    cv2.putText(frame, conf_text, (card_x1 + 15, card_y1 + 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
                
    # Draw Confidence Progress Bar
    bar_x1 = card_x1 + 15
    bar_y1 = card_y1 + 135
    bar_w = card_x2 - card_x1 - 30
    bar_h = 6
    
    # Track bar background
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (40, 40, 40), -1)
    
    # Track bar fill (only if we have an active gesture)
    if gesture != "NONE":
        fill_w = int(bar_w * confidence)
        if confidence > 0.80:
            bar_color = (0, 255, 100) # Neon green
        elif confidence > 0.50:
            bar_color = (0, 200, 255) # Yellow-gold
        else:
            bar_color = (0, 0, 255)   # Red
            
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y1 + bar_h), bar_color, -1)
            
    # Keyboard shortcut guidelines
    cv2.putText(frame, "Press 'Q' to Exit", (20, h - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

def main():
    # 1. Download model file if missing
    download_model()
    
    # 2. Configure MediaPipe Options
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.GestureRecognizerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE
    )
    
    print("\nInitializing camera stream...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) # Use CAP_DSHOW on Windows for faster startup
    if not cap.isOpened():
        print("Camera index 0 failed, trying default API index...")
        cap = cv2.VideoCapture(0)
        
    if not cap.isOpened():
        print("Error: Could not open any webcam. Please check your camera connection.")
        sys.exit(1)
        
    # Window setup
    window_name = "Hand Sign Recognition - MediaPipe Deep Learning"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)
    
    # Performance trackers
    prev_time = 0
    fps = 0
    
    # Buffer to smooth predictions and avoid rapid screen flickering
    smoothing_buffer = deque(maxlen=8)
    
    print("\nGesture Recognizer loaded! Press 'q' in the window to quit.")
    
    with vision.GestureRecognizer.create_from_options(options) as recognizer:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Failed to capture image from camera.")
                break
                
            # Flip the frame horizontally to feel more natural (mirror effect)
            frame = cv2.flip(frame, 1)
            
            # FPS calculation
            curr_time = time.time()
            if prev_time > 0:
                fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time
            
            # Convert BGR frame to MediaPipe SRGB format
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            # Run inference synchronously
            results = recognizer.recognize(mp_image)
            
            active_gesture = "NONE"
            active_confidence = 0.0
            active_hand = "N/A"
            
            # Process inference results if hand is detected
            if results.gestures and len(results.gestures) > 0:
                # We analyze the first hand detected (multi-hand logic is similar)
                hand_gestures = results.gestures[0]
                hand_landmarks = results.hand_landmarks[0]
                handedness = results.handedness[0]
                
                # Draw skeleton
                draw_hand_skeleton(frame, hand_landmarks)
                
                # Classify gesture name and score
                if hand_gestures:
                    top_gesture = hand_gestures[0]
                    name = top_gesture.category_name
                    score = top_gesture.score
                    
                    if score >= CONFIDENCE_THRESHOLD:
                        active_gesture = name
                        active_confidence = score
                        
                if handedness:
                    # MediaPipe left/right hand tracking can be mirrored depending on the flip
                    # Usually, the detector reports handedness relative to the camera frame.
                    active_hand = handedness[0].category_name
            
            # Smooth gesture predictions over time using majority vote
            smoothing_buffer.append(active_gesture)
            counter = Counter(smoothing_buffer)
            smoothed_gesture = counter.most_common(1)[0][0]
            
            # If the smoothed prediction is different, we use it, otherwise keep the raw one
            # We want to display the smoothed category, but the actual raw confidence
            display_gesture = smoothed_gesture
            if display_gesture == "NONE":
                active_confidence = 0.0
                active_hand = "N/A"
            
            # Render HUD Dashboard
            draw_hud(frame, display_gesture, active_confidence, active_hand, fps)
            
            # Render window
            cv2.imshow(window_name, frame)
            
            # Key listener for graceful exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    cap.release()
    cv2.destroyAllWindows()
    print("Application closed successfully.")

if __name__ == "__main__":
    main()
