# Conversation logging — saves every session to a text file.
# Logs include timestamps, user input, QUAD responses,
# tool calls, and system events.
# ─────────────────────────────────────────────────────────────

import os
from datetime import datetime
from shared_core.config import ROBOT_NAME

class ConversationLogger:
    """
    Logs every conversation session to a timestamped text file.

    Each session creates a new file so logs don't get mixed
    together across restarts. Files are plain text — easy to
    read, search, and share.
    """

    def __init__(self, log_dir: str = "./logs"):
        # Create logs directory if it doesn't exist
        # exist_ok=True means no error if folder already exists
        os.makedirs(log_dir, exist_ok=True)

        # Generate session filename from current timestamp
        # Format: session_2026-07-13_16-10-22.txt
        session_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_path = os.path.join(log_dir, f"session_{session_time}.txt")

        # Open file in append mode — "a" means writes add to the
        # end of the file rather than overwriting it.
        # encoding="utf-8" handles non-ASCII characters safely.
        self.log_file = open(self.log_path, "a", encoding="utf-8")

        # Write session header
        self._write_header()

        print(f"[LOGGER] Logging to: {self.log_path}")

    def _write_header(self):
        """Write session start information at top of log file."""
        self._write(f"{'='*60}")
        self._write(f"{ROBOT_NAME} Session Log")
        self._write(f"Started: {datetime.now().strftime('%A, %B %d %Y at %H:%M:%S')}")
        self._write(f"{'='*60}")
        self._write("")

    def _write(self, text: str):
        """
        Write a line to the log file and flush immediately.

        flush() forces Python to write the buffer to disk right away
        rather than waiting — ensures logs are saved even if the
        program crashes mid-session.
        """
        self.log_file.write(text + "\n")
        self.log_file.flush()

    def _timestamp(self) -> str:
        """Return current time as a short string for log entries."""
        return datetime.now().strftime("%H:%M:%S")
    
    # ── Public Logging Methods ─────────────────────────────────

    def log_user(self, text: str):
        """Log what the user said."""
        self._write(f"[{self._timestamp()}] YOU: {text}")

    def log_robot(self, text: str):
        """Log what Robot responded."""
        self._write(f"[{self._timestamp()}] {ROBOT_NAME}: {text}")

    def log_tool(self, tool_name: str, tool_input: dict, result: str):
        """
        Log a tool call — name, input, and result.
        Results are truncated to 200 chars to keep logs readable.
        """
        truncated_result = result[:200] + "..." if len(result) > 200 else result
        self._write(
            f"[{self._timestamp()}] TOOL: {tool_name} "
            f"→ input={tool_input} "
            f"→ result={truncated_result}"
        )

    def log_system(self, event: str):
        """
        Log a system event — startup, shutdown, errors, etc.
        Useful for debugging and understanding session flow.
        """
        self._write(f"[{self._timestamp()}] SYSTEM: {event}")

    def log_error(self, error: str):
        """Log an error event."""
        self._write(f"[{self._timestamp()}] ERROR: {error}")

    def close(self):
        """
        Write session footer and close the file cleanly.
        Always call this before the program exits.
        """
        self._write("")
        self._write(f"{'='*60}")
        self._write(f"Session ended: {datetime.now().strftime('%H:%M:%S')}")
        self._write(f"{'='*60}")
        self.log_file.close()
        print(f"[LOGGER] Session saved to: {self.log_path}")