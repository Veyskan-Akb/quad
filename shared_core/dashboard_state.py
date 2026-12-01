# Shared state between the main voice loop and the dashboard.
# Both sides import this module and read/write the same object.
#
# Python modules are singletons — when two parts of the program
# import the same module, they get the same object in memory.
# This is what makes the shared state pattern work without
# needing a database or file system.
# ─────────────────────────────────────────────────────────────

from datetime import datetime
from collections import deque

class DashboardState:
    """
    Central state container for the dashboard.
    
    Uses deque (double-ended queue) for conversation and events
    because deque has a maxlen parameter — when full, adding a
    new item automatically removes the oldest one. This prevents
    memory growing indefinitely during long sessions.
    """

    def __init__(self):
        # ── Conversation ───────────────────────────────────────
        # Last 50 conversation turns stored as dicts
        self.conversation = deque(maxlen=50)

        # ── Detected Objects ───────────────────────────────────
        # Latest YOLO detection result as a string
        self.detected_objects = "No detections yet"

        # ── Scene Description ──────────────────────────────────
        # Latest scene description from Claude Vision
        self.scene_description = "No scene description yet"

        # ── Memory ─────────────────────────────────────────────
        # Latest memory list as a string (from list_all())
        self.memory_contents = "No memories loaded yet"
        self.memory_count = 0

        # ── Last Tool Call ─────────────────────────────────────
        self.last_tool_name = "None"
        self.last_tool_input = {}
        self.last_tool_result = "None"

        # ── System Status ──────────────────────────────────────
        self.brain_status = "Initializing"
        self.search_status = "Initializing"
        self.vision_status = "Initializing"
        self.voice_status = "Initializing"

        # ── Session Info ───────────────────────────────────────
        self.session_start = datetime.now().strftime("%H:%M:%S")
        self.last_update = datetime.now().strftime("%H:%M:%S")

        # ── Current Activity ───────────────────────────────────
        # What the system is doing right now
        self.current_activity = "Starting up"

    def add_conversation(self, role: str, text: str):
        """
        Add a conversation turn.
        role is either "user" or "robot"
        """
        self.conversation.append({
            "role": role,
            "text": text,
            "time": datetime.now().strftime("%H:%M:%S")
        })
        self._touch()

    def update_tool(self, name: str, input_data: dict, result: str):
        """Update the last tool call information."""

        self.last_tool_name = name
        self.last_tool_input = input_data

        # Truncate result for display
        self.last_tool_result = result[:200] + "..." if len(result) > 200 else result
        self._touch()

    def update_vision(self, objects: str, description: str):
        """Update vision pipeline results."""
        self.detected_objects = objects
        self.scene_description = description
        self._touch()

    def update_memory(self, contents: str, count: int):
        """Update memory display."""
        self.memory_contents = contents
        self.memory_count = count
        self._touch()

    def set_activity(self, activity: str):
        """Update what the system is currently doing."""
        self.current_activity = activity
        self._touch()

    def set_status(self, component: str, status: str):
        """
        Update status of a system component.
        component is one of: brain, search, vision, voice
        """

        if component == "brain":
            self.brain_status = status
        
        elif component == "search":
            self.search_status = status

        elif component == "vision":
            self.vision_status = status

        elif component == "voice":
            self.voice_status = status
        
        self._touch()

    def _touch(self):
        """Update the last_update timestamp."""
        self.last_update = datetime.now().strftime("%H:%M:%S")

# ── Singleton instance ─────────────────────────────────────────
# Created once when the module loads. Every import of this module
# gets this same object — this is the shared state mechanism.
state = DashboardState()