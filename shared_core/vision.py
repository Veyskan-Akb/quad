# Handles all visual perception:
# Pipeline A — YOLO: fast real-time object detection
# Pipeline B — Scene description: rich natural language description
#              using GPT-4o Vision via the Anthropic-compatible API
# ─────────────────────────────────────────────────────────────

import time
import cv2
import base64
import anthropic
import numpy as np
from ultralytics import YOLO
from shared_core.config import (
  YOLO_MODEL,
  YOLO_CONFIDENCE,
  SCENE_DESCRIPTION_INTERVAL,
  ANTHROPIC_API_KEY
)

class VisionSystem:
    """
    Handles camera input and visual understanding.

    Two pipelines:
    - detect_objects(): runs YOLO on current webcam frame
                        returns list of detected objects + positions
                        fast enough to run on every query

    - describe_scene(): captures frame, sends to GPT-4o Vision
                        returns rich natural language description
                        slower — run on demand or every few seconds
    """

    def __init__(self):
        print("[VISION] Loading YOLO model...")

        # YOLO() automatically downloads the model weights on first run
        # and caches them locally for future use
        self.yolo = YOLO(YOLO_MODEL)

        # OpenCV VideoCapture — 0 means "use the default camera"
        # On your Mac this is the built-in FaceTime camera
        self.camera = cv2.VideoCapture(0)

        # Check if camera opened successfully
        if not self.camera.isOpened():
            raise RuntimeError(
                "[VISION] Could not open camera. "
                "Check System Settings → Privacy → Camera."
            )
        
        # Anthropic client for GPT-4o Vision scene descriptions
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        # Cache the last scene description so we don't call the API
        # every single time describe_scene is invoked
        self.last_scene_description = "No scene description available yet."
        self.last_description_time = None

        print("[VISION] Camera ready.")

    def _capture_frame(self) -> np.ndarray:
        """
        Capture a single frame from the webcam.
        Returns a numpy array (height × width × 3 color channels).
        """

        ret, frame = self.camera.read()

        # ret is a boolean: True if frame was captured successfully
        if not ret:
            raise RuntimeError("[VISION] Failed to capture frame from camera.")
        
        return frame
    
    def _frame_to_base64(self, frame: np.ndarray) -> str:
        """
        Convert a numpy image array to a base64-encoded JPEG string.
        This is the format the Vision API expects for image input.

        Steps:
        1. cv2.imencode compresses the numpy array into JPEG bytes
        2. .tobytes() converts from numpy array to Python bytes
        3. base64.b64encode encodes bytes as base64
        4. .decode('utf-8') converts from bytes to a plain string
        """

        _, buffer = cv2.imencode('.jpg', frame)
        return base64.b64encode(buffer.tobytes()).decode('utf-8')
    
    def detect_objects(self):
        """
        Pipeline A: Run YOLO on the current webcam frame.

        Returns a natural language string describing detected objects
        and their approximate positions in the frame.
        """

        frame = self._capture_frame()

        # yolo() runs inference on the frame
        # verbose=False suppresses YOLO's own console output
        results = self.yolo(frame, verbose=False, conf=YOLO_CONFIDENCE)

        # results[0].boxes contains all detections for this frame
        # Each box has: xyxy (coordinates), conf (confidence), cls (class id)
        boxes = results[0].boxes

        if len(boxes) == 0:
            return "No objects detected in the current view."
        
        # Get frame dimensions to calculate relative positions
        frame_height, frame_width = frame.shape[:2]
        frame_center_x = frame_width / 2

        detections = []
        for box in boxes:
            # Get the class name from the class ID
            class_id = int(box.cls[0])
            class_name = self.yolo.names[class_id]

            # Get confidence score as a percentage
            confidence = float(box.conf[0]) * 100

            # Get bounding box center x to determine left/center/right
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            box_center_x = (x1 + x2) / 2

            # Determine horizontal position in frame
            if box_center_x < frame_center_x * 0.66:
                position = "on the left"

            elif box_center_x > frame_center_x * 1.33:
                position = "on the right"

            else:
                position = "in the center"

            detections.append(
                f"{class_name} ({confidence:.0f}% confidence, {position})"
            )

        objects_str = ", ".join(detections)
        return f"Detected objects: {objects_str}."
    
    def describe_scene(self) -> str:
        """
        Pipeline B: Send current webcam frame to Claude Vision
        for a rich natural language scene description.

        This is slower than YOLO (API call involved) so we cache
        the result and only refresh every SCENE_DESCRIPTION_INTERVAL seconds.
        """

        # Check if we have a recent enough cached description
        now = time.time()
        if(self.last_description_time is not None and 
           now - self.last_description_time < SCENE_DESCRIPTION_INTERVAL):
            return f"[Cached] {self.last_scene_description}"
        
        # Capture and encode frame
        frame = self._capture_frame()
        image_data = self._frame_to_base64(frame)

        # Send to Claude Vision
        response = self.client.messages.create(
            model = "claude-opus-4-5",
            max_tokens = 300,
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_data
                            }
                        },
                        {
                            "type": "text",
                            "text": (
                                "Describe what you see in this image concisely "
                                "in 2-3 sentences. Focus on the main objects, "
                                "people, and overall scene. Be specific and factual."
                            )
                        }
                    ]
                }
            ]
        )

        description = response.content[0].text.strip()

        # Cache the result
        self.last_scene_description = description
        self.last_description_time = now

        return description
    
    def get_full_scene_context(self) -> str:
        """
        Combines YOLO detections + scene description into one
        context string for the brain to reason about.
        This is what gets passed to describe_scene tool in brain.py.
        """

        objects = self.detect_objects()
        description = self.describe_scene()

        return(
            f"Visual context:\n"
            f"Object detection: {objects}\n"
            f"Scene description: {description}"
        )
    
    def release(self):
        """
        Release the camera when shutting down.
        Always call this before exiting — leaving the camera
        open can cause issues on next startup.
        """

        self.camera.release()
        print("[VISION] Camera released.")