# FastAPI web server serving the dashboard UI.
# Runs in a background thread alongside the main voice loop.
# ─────────────────────────────────────────────────────────────

import threading
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from shared_core.dashboard_state import state
from shared_core.config import ROBOT_NAME

# ── FastAPI app ────────────────────────────────────────────────
app = FastAPI(title=f"{ROBOT_NAME} Dashboard")

# ── Routes ────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Serve the main dashboard page."""
    return HTMLResponse(content=get_html())

@app.get("/api/state")
async def get_state():
    """
    Return current state as JSON.
    The browser polls this every 2 seconds to update the UI.
    This is called a polling pattern — simpler than WebSockets
    for a dashboard that doesn't need instant updates.
    """

    return JSONResponse({
        "conversation": list(state.conversation),
        "detected_objects": state.detected_objects,
        "scene_description": state.scene_description,
        "memory_contents": state.memory_contents,
        "memory_count": state.memory_count,
        "last_tool_name": state.last_tool_name,
        "last_tool_input": str(state.last_tool_input),
        "last_tool_result": state.last_tool_result,
        "brain_status": state.brain_status,
        "search_status": state.search_status,
        "vision_status": state.vision_status,
        "voice_status": state.voice_status,
        "session_start": state.session_start,
        "last_update": state.last_update,
        "current_activity": state.current_activity,
    })



# ── HTML Template ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def get_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{ROBOT_NAME} Dashboard</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}

        body {{
            background: #0a0a0a;
            color: #e0e0e0;
            font-family: 'Courier New', monospace;
            font-size: 13px;
            height: 100vh;
            overflow: hidden;
        }}

        header {{
            background: #111;
            border-bottom: 1px solid #222;
            padding: 10px 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}

        header h1 {{
            font-size: 16px;
            color: #4fc3f7;
            letter-spacing: 3px;
            text-transform: uppercase;
        }}

        .live-indicator {{
            display: flex;
            align-items: center;
            gap: 6px;
            color: #4caf50;
            font-size: 12px;
        }}

        .live-dot {{
            width: 8px;
            height: 8px;
            background: #4caf50;
            border-radius: 50%;
            animation: pulse 1.5s infinite;
        }}

        @keyframes pulse {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.3; }}
        }}

        .grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            grid-template-rows: 1fr 1fr;
            gap: 1px;
            background: #222;
            height: calc(100vh - 45px);
        }}

        .panel {{
            background: #0d0d0d;
            padding: 12px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
        }}

        .panel-title {{
            font-size: 10px;
            letter-spacing: 2px;
            text-transform: uppercase;
            color: #555;
            margin-bottom: 8px;
            padding-bottom: 6px;
            border-bottom: 1px solid #1a1a1a;
            flex-shrink: 0;
        }}

        .panel-content {{
            flex: 1;
            overflow-y: auto;
            scrollbar-width: thin;
            scrollbar-color: #333 transparent;
        }}

        /* ── Conversation ── */
        .message {{
            margin-bottom: 8px;
            line-height: 1.5;
        }}

        .message-time {{
            color: #444;
            font-size: 11px;
            margin-right: 6px;
        }}

        .message-role-user {{
            color: #4fc3f7;
            font-weight: bold;
        }}

        .message-role-robot {{
            color: #81c784;
            font-weight: bold;
        }}

        .message-text {{
            color: #ccc;
            margin-top: 2px;
            padding-left: 12px;
        }}

        /* ── Status Panel ── */
        .status-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 8px;
            margin-bottom: 12px;
        }}

        .status-item {{
            background: #111;
            border: 1px solid #1a1a1a;
            padding: 8px;
            border-radius: 2px;
        }}

        .status-label {{
            color: #555;
            font-size: 10px;
            letter-spacing: 1px;
            text-transform: uppercase;
        }}

        .status-value {{
            color: #4caf50;
            margin-top: 3px;
            font-size: 12px;
        }}

        .status-value.warning {{ color: #ff9800; }}
        .status-value.error {{ color: #f44336; }}

        /* ── Tool Call ── */
        .tool-name {{
            color: #ce93d8;
            font-size: 14px;
            margin-bottom: 6px;
        }}

        .tool-section-label {{
            color: #444;
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-top: 8px;
            margin-bottom: 3px;
        }}

        .tool-value {{
            color: #aaa;
            font-size: 12px;
            line-height: 1.4;
            word-break: break-all;
        }}

        /* ── Memory ── */
        .memory-count {{
            color: #ce93d8;
            font-size: 11px;
            margin-bottom: 8px;
        }}

        .memory-text {{
            color: #888;
            font-size: 12px;
            line-height: 1.6;
            white-space: pre-wrap;
        }}

        /* ── Activity ── */
        .activity {{
            color: #ffb74d;
            font-size: 12px;
            margin-bottom: 8px;
        }}

        /* ── Vision ── */
        .vision-section {{
            margin-bottom: 10px;
        }}

        .vision-label {{
            color: #444;
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 4px;
        }}

        .vision-value {{
            color: #aaa;
            font-size: 12px;
            line-height: 1.5;
        }}

        .update-time {{
            color: #333;
            font-size: 10px;
            margin-top: 4px;
        }}
    </style>
</head>
<body>

<header>
    <h1>{ROBOT_NAME} // Dashboard</h1>
    <div style="display:flex; gap:20px; align-items:center;">
        <span class="update-time" id="last-update">--</span>
        <div class="live-indicator">
            <div class="live-dot"></div>
            LIVE
        </div>
    </div>
</header>

<div class="grid">

    <!-- Top Left: Conversation -->
    <div class="panel">
        <div class="panel-title">Conversation</div>
        <div class="panel-content" id="conversation"></div>
    </div>

    <!-- Top Right: System Status + Tool Call -->
    <div class="panel">
        <div class="panel-title">System Status</div>
        <div class="panel-content">
            <div class="status-grid">
                <div class="status-item">
                    <div class="status-label">Brain</div>
                    <div class="status-value" id="brain-status">--</div>
                </div>
                <div class="status-item">
                    <div class="status-label">Vision</div>
                    <div class="status-value" id="vision-status">--</div>
                </div>
                <div class="status-item">
                    <div class="status-label">Search</div>
                    <div class="status-value" id="search-status">--</div>
                </div>
                <div class="status-item">
                    <div class="status-label">Voice</div>
                    <div class="status-value" id="voice-status">--</div>
                </div>
            </div>

            <div class="panel-title" style="margin-top:8px;">Current Activity</div>
            <div class="activity" id="current-activity">--</div>

            <div class="panel-title" style="margin-top:8px;">Last Tool Call</div>
            <div class="tool-name" id="tool-name">--</div>
            <div class="tool-section-label">Input</div>
            <div class="tool-value" id="tool-input">--</div>
            <div class="tool-section-label">Result</div>
            <div class="tool-value" id="tool-result">--</div>
        </div>
    </div>

    <!-- Bottom Left: Vision -->
    <div class="panel">
        <div class="panel-title">Vision</div>
        <div class="panel-content">
            <div class="vision-section">
                <div class="vision-label">Detected Objects</div>
                <div class="vision-value" id="detected-objects">--</div>
            </div>
            <div class="vision-section">
                <div class="vision-label">Scene Description</div>
                <div class="vision-value" id="scene-description">--</div>
            </div>
        </div>
    </div>

    <!-- Bottom Right: Memory -->
    <div class="panel">
        <div class="panel-title">Memory</div>
        <div class="panel-content">
            <div class="memory-count" id="memory-count">0 memories stored</div>
            <div class="memory-text" id="memory-contents">--</div>
        </div>
    </div>

</div>

<script>
    // Poll the API every 2 seconds for fresh state
    async function updateDashboard() {{
        try {{
            const response = await fetch('/api/state');
            const data = await response.json();

            // ── Conversation ──
            const conv = document.getElementById('conversation');
            conv.innerHTML = data.conversation.map(msg => `
                <div class="message">
                    <span class="message-time">${{msg.time}}</span>
                    <span class="message-role-${{msg.role}}">${{msg.role.toUpperCase()}}</span>
                    <div class="message-text">${{msg.text}}</div>
                </div>
            `).join('');
            // Auto-scroll to latest message
            conv.scrollTop = conv.scrollHeight;

            // ── Status ──
            document.getElementById('brain-status').textContent = data.brain_status;
            document.getElementById('vision-status').textContent = data.vision_status;
            document.getElementById('search-status').textContent = data.search_status;
            document.getElementById('voice-status').textContent = data.voice_status;
            document.getElementById('current-activity').textContent = data.current_activity;

            // ── Tool Call ──
            document.getElementById('tool-name').textContent = data.last_tool_name;
            document.getElementById('tool-input').textContent = data.last_tool_input;
            document.getElementById('tool-result').textContent = data.last_tool_result;

            // ── Vision ──
            document.getElementById('detected-objects').textContent = data.detected_objects;
            document.getElementById('scene-description').textContent = data.scene_description;

            // ── Memory ──
            document.getElementById('memory-count').textContent =
                data.memory_count + ' memories stored';
            document.getElementById('memory-contents').textContent = data.memory_contents;

            // ── Last update time ──
            document.getElementById('last-update').textContent =
                'Updated: ' + data.last_update;

        }} catch (err) {{
            console.error('Dashboard update failed:', err);
        }}
    }}

    // Update immediately then every 2 seconds
    updateDashboard();
    setInterval(updateDashboard, 2000);
</script>

</body>
</html>"""


# ── Server Launcher ────────────────────────────────────────────

def start_dashboard(host: str = "127.0.0.1", port: int = 8080):
    """
    Start the dashboard server in a background daemon thread.

    daemon=True means this thread automatically dies when the
    main program exits — no need to explicitly shut it down.
    """

    def run():
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="error"  # suppress uvicorn's own logging
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    print(f"[DASHBOARD] Running at http://{host}:{port}")
    return thread