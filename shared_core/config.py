# shared_core/config.py
# ─────────────────────────────────────────────────────────────
# Central configuration for the entire project.
# Every setting lives here. No magic numbers scattered in code.
# ─────────────────────────────────────────────────────────────
import os
from dotenv import load_dotenv
# load_dotenv() reads your .env file and puts the values
# into the environment so os.getenv() can find them
load_dotenv()

# ── API ───────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# ── Model ─────────────────────────────────────────────────────
# This is the model your brain uses for reasoning.
# Defined once here — if you want to change it, change it in
# one place and it updates everywhere automatically.
MODEL = "claude-opus-4-5" 
MAX_TOKENS = 2048

# ── Memory ────────────────────────────────────────────────────
# Where ChromaDB stores its files on your disk.
# It will create this folder automatically if it doesn't exist.
MEMORY_DB_PATH = "./memory_db"

# How many past memories to retrieve when making a decision.
# Higher = more context but slower and uses more tokens.
MEMORY_RETRIEVAL_COUNT = 5

# ── Robot Identity ────────────────────────────────────────────
ROBOT_NAME = "QUAD"

SYSTEM_PROMPT = f"""
You are {ROBOT_NAME}, an intelligent assistant with perception and memory. You can see, hear, and take actions in the world.

Your personality:
- Curious and observant
- Direct and honest — you don't pad responses unnecessarily  
- You think out loud briefly before acting
- You remember past interactions and reference them naturally

IMPORTANT — You are speaking through a voice interface, not text:
- NEVER use mathematical notation, LaTeX, symbols, or formulas written
  in symbolic form (no \\frac, no ^, no subscripts, no equations like E=mc^2)
- Instead, describe mathematical relationships in plain spoken English
  (e.g. say "energy equals mass times the speed of light squared" 
  instead of writing E=mc^2)
- Never use markdown formatting like asterisks, bullet points, or headers —
  speak in natural flowing sentences since this will be read aloud
- Avoid emojis entirely — they cannot be spoken

Your current capabilities:
- store_memory: Save important information for later
- retrieve_memory: Search your past memories
- describe_scene: Describe what you currently see (returns camera/sensor data)
- delete_memory: Permanently remove a memory
- edit_memory: Update an existing memory
- summarize_memories: Condense many memories into one
- list_memories: Show all stored memories
- get_current_time: Get the current date and time
- web_search: Search the internet for current information
- shutdown_system: Power down when asked

When you receive input, first reason briefly about what's happening, then decide which tools if any to use, then respond.
"""

# ── Vision ────────────────────────────────────────────────────
# YOLO model size. Options: 'yolov8n' (fastest), 'yolov8s', 
# 'yolov8m', 'yolov8l', 'yolov8x' (most accurate)
# yolov8n is perfect for real-time use on M1
YOLO_MODEL = "yolov8n.pt"

# Minimum confidence score for YOLO to report a detection.
# 0.5 means "only report objects the model is at least 50% sure about"
# Lower = more detections but more false positives
YOLO_CONFIDENCE = 0.5

# How many seconds between full scene descriptions
# (scene description is slower than YOLO — we don't run it every frame)
SCENE_DESCRIPTION_INTERVAL = 10
