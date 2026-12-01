# shared_core/brain.py
# ─────────────────────────────────────────────────────────────
# The reasoning core. Takes inputs, thinks, calls tools, responds.
# This file is the heart of the entire project.
# ─────────────────────────────────────────────────────────────

import anthropic
import time
import random
from datetime import datetime
from shared_core.config import ANTHROPIC_API_KEY, MODEL, MAX_TOKENS, SYSTEM_PROMPT
from shared_core.memory import MemorySystem
from shared_core.search import SearchSystem
from shared_core.dashboard_state import state

class RobotBrain:
    """
    The main AI reasoning system.
    
    Responsibilities:
    - Maintain conversation history
    - Define what tools/actions are available
    - Send perception data + history to Claude
    - Parse Claude's response and execute tool calls
    - Return the final response
    """

    def __init__(self, vision = None, logger = None):
        # Initialize the Anthropic client with our API key
        self.client = anthropic.Anthropic(api_key = ANTHROPIC_API_KEY)

        # Initialize the memory system
        self.memory = MemorySystem()

        # Vision system — injected from main.py
        # None means vision not available (Phase 1/2 mode)
        # Passing a VisionSystem instance enables real camera perception
        self.vision = vision

        # Search system — initialized directly, always available
        self.search = SearchSystem()

        # Logger — optional, injected from main.py
        # If None, tool calls are not logged to file
        self.logger = logger

        # Update dashboard status
        state.set_status("brain", "Ready")
        state.update_memory(
            self.memory.list_all(),
            self.memory.count()
        )

        # Conversation history — list of message dicts.
        # We keep this in memory during a session so the LLM
        # has context of the full conversation.
        self.conversation_history = []

        # Flag that gets set to True when the shutdown_system tool fires.
        # main.py checks this after each think() call to know when to exit.
        self.shutdown_requested = False

        # Define the tools available to the brain.
        # These descriptions are read by Claude — write them
        # clearly because Claude uses them to decide when to call each tool.

        self.tools = [
                {
                    "name": "store_memory",
                    "description": (
                        "Permanently save important information to long-term memory. "
                        "Use this for: user preferences, important facts learned, "
                        "observations worth remembering across sessions."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "description": "The information to store"
                            },
                            "category": {
                                "type": "string",
                                "description": "Category tag: 'observation', 'user_preference', 'fact', 'event'",
                                "enum": ["observation", "user_preference", "fact", "event", "general"]
                            }
                        },
                        "required": ["content"]
                    }
                },
                {
                    "name": "retrieve_memory",
                    "description": (
                        "Search long-term memory for relevant past information. "
                        "Use this when the user references something from the past, "
                        "or when past context would help answer a question."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "What to search for in memory"
                            }
                        },
                        "required": ["query"]
                    }
                },
                {
                    "name": "describe_scene",
                    "description": (
                        "Get a description of what the robot currently sees. "
                        "Use when the user asks about surroundings, or when "
                        "visual context would help with the response."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {}
                    }
                },
                {
                    "name": "shutdown_system",
                    "description": (
                        "Call this ONLY when the user clearly wants to end the "
                        "conversation and power down the assistant — phrases like "
                        "'shut down', 'turn yourself off', 'goodbye', 'that's all "
                        "for now', 'power off'. "
                        "Do NOT call this if the user is asking ABOUT shutdown as "
                        "a topic of conversation, for example 'how do I exit a "
                        "Python loop' or 'explain shutdown procedures in Linux' — "
                        "those are questions to answer normally, not commands."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {}
                    }
                },
                {
                    "name": "delete_memory",
                    "description": (
                        "Permanently delete a memory that matches the description. "
                        "Use when the user says things like 'forget that I X', "
                        "'remove the memory about X', 'that information is wrong, delete it'."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Description of the memory to find and delete"
                            }
                        },
                        "required": ["query"]
                    }
                },
                {
                    "name": "edit_memory",
                    "description": (
                        "Find an existing memory and update its content. "
                        "Use when the user says things like 'update X to Y', "
                        "'actually my university is X', 'correct that — I meant X'."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Description of the memory to find and update"
                            },
                            "new_content": {
                                "type": "string",
                                "description": "The corrected or updated content to replace it with"
                            }
                        },
                        "required": ["query", "new_content"]
                    }
                },
                {
                    "name": "summarize_memories",
                    "description": (
                        "Condense multiple memories of the same category into "
                        "one comprehensive summary. Use when the user asks to "
                        "organize or clean up memories, or when there are many "
                        "similar memories that could be consolidated."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "category": {
                                "type": "string",
                                "description": "Which category to summarize",
                                "enum": ["observation", "user_preference", "fact", "event", "general"]
                            }
                        },
                        "required": ["category"]
                    }
                },
                {
                    "name": "list_memories",
                    "description": (
                        "Show all stored memories grouped by category. "
                        "Use when the user asks what you remember, wants to "
                        "review all memories, or asks how many memories are stored."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {}
                    }
                },
                {
                    "name": "get_current_time",
                    "description": (
                        "Get the current date and time. ALWAYS call this "
                        "fresh whenever the user asks what time it is, or "
                        "needs any time-based calculation like 'how long "
                        "until X' or 'what day is tomorrow'. Never rely on "
                        "a previously retrieved time — always call this tool "
                        "again for an up to date reading."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {}
                    }
                },
                {
                    "name": "web_search",
                    "description": (
                        "Search the internet for current information. "
                        "Use this for: recent news, current events, live data, "
                        "anything that may have changed since training, "
                        "specific facts you're not certain about, prices, "
                        "weather, sports scores, recent releases. "
                        "Do NOT use for general knowledge questions you "
                        "already know the answer to — only search when "
                        "current or specific information is needed."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query — be specific for better results"
                            },
                            "max_results": {
                                "type": "integer",
                                "description": "Number of results to return (1-5, default 3)",
                                "default": 3
                            }
                        },
                        "required": ["query"]
                    }
                }
            ]

        print(f"[BRAIN] Initialized. Ready.")
    
 # ── Tool Execution ─────────────────────────────────────────

    def _execute_tool(self, tool_name: str, tool_input: dict) -> str:
        """
        Route a tool call to the correct function.
        The underscore prefix (_) is Python convention meaning
        "internal method - not meant to be called from outside this class."
        """

        if tool_name == "store_memory":
            return self.memory.store(
                text = tool_input["content"],
                category = tool_input.get("category", "general")
                # .get() with a default is safer than ["category"]
                # because category is not in "required" — it might be absent
                )
        
        elif tool_name == "retrieve_memory":
            return self.memory.retrieve(query=tool_input["query"])
    
        elif tool_name == "describe_scene":
            # If vision system is connected, use real camera data
            if self.vision is not None:
                return self.vision.get_full_scene_context()
            
            # Fallback if vision not initialized
            return "Vision system not available."
        
        elif tool_name == "shutdown_system":
            # Set the flag — main.py will check this after think() returns
            # and exit the program loop accordingly
            self.shutdown_requested = True
            return "Shutdown acknowledged."
        
        elif tool_name == "delete_memory":
            return self.memory.delete(query=tool_input["query"])
        
        elif tool_name == "edit_memory":
            return self.memory.edit(
                query=tool_input["query"],
                new_content=tool_input["new_content"]
            )
        
        elif tool_name == "summarize_memories":
            return self.memory.summarize(
                category=tool_input["category"],
                llm_client=self.client
            )
        
        elif tool_name == "list_memories":
            return self.memory.list_all()
        
        elif tool_name == "get_current_time":
            now = datetime.now()
            return now.strftime("Current time: %H:%M on %A, %B %d %Y")
        
        elif tool_name == "web_search":
            return self.search.search(
                query=tool_input["query"],
                max_results= tool_input.get("max_results", 3)
            )

        else: 
            return f"Unknown tool: {tool_name}"
        

    def _call_claude_with_retry(self, max_retries: int = 5):
        """
        Calls the Claude API with automatic retry if the server
        is temporarily overloaded (error 529). Waits a bit longer
        each time before retrying (exponential backoff).
        """
        for attempt in range(max_retries):
            try:
                return self.client.messages.create(
                    model= MODEL,
                    max_tokens= MAX_TOKENS,
                    system= SYSTEM_PROMPT,
                    tools= self.tools,
                    messages= self.conversation_history
                )
            except anthropic.APIStatusError as e:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                print(f"[BRAIN] Server busy, retrying in {wait_time}s... ({attempt + 1}/{max_retries})")
                time.sleep(wait_time)
        
        # If all retries fail, raise a clear error instead of crashing silently
        raise RuntimeError("Claude API is currently unavailable after multiple retries.")

    

# ── Main Think Loop ────────────────────────────────────────

    def think(self, user_input: str) -> str:
        """
        The main entry point. Give it user input, get a response.
    
        This method:
        1. Adds user input to conversation history
        2. Sends everything to Claude
        3. If Claude calls tools, executes them and sends results back
        4. Returns Claude's final text response
    
        The tool call loop handles cases where Claude calls multiple
        tools before giving a final answer — it keeps going until
        Claude produces a text response with no more tool calls.
        """

        # Add the new user message to our running history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        # Tell dashboard we're thinking
        state.set_activity("Thinking...")

        # Keep looping until we get a final text response
        # (Claude might call several tools before answering)
        while True:
            response = self._call_claude_with_retry()

            # ── Case 1: Claude wants to use tools ─────────────
            if response.stop_reason == "tool_use":
                # Collect all tool calls from this response
                tool_calls = [
                    block for block in response.content
                    if block.type == "tool_use"
                    ]

                # Add Claude's response (including tool call intent)
                # to history — Claude needs to see its own decisions
                self.conversation_history.append({
                "role": "assistant",
                "content": response.content # full content, not just text
                })

                # Execute each tool and collect results
                tool_results = []
                for tool_call in tool_calls:
                    print(f"[BRAIN] Using tool: {tool_call.name} -> {tool_call.input}")
                    state.set_activity(f"Using tool: {tool_call.name}")
                    result = self._execute_tool(tool_call.name, tool_call.input)
                    print(f"[BRAIN] Tool result: {result[:80]}...")

                    # Update dashboard with tool call
                    state.update_tool(tool_call.name, tool_call.input, result)

                    # Refresh memory display if a memory tool was called
                    if tool_call.name in (
                        "store_memory", "delete_memory",
                        "edit_memory", "summarize_memories"
                    ):
                        state.update_memory(
                            self.memory.list_all(),
                            self.memory.count()
                        )

                    # Update vision display if describe_scene was called
                    if tool_call.name == "describe_scene" and self.vision:
                        state.update_vision(
                            self.vision.detect_objects(),
                            self.vision.last_scene_description
                        )

                    # Log tool call if logger is available
                    if self.logger:
                        self.logger.log_tool(
                            tool_call.name,
                            tool_call.input,
                            result
                        )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_call.id,  # links result to the specific call
                        "content": result
                    })

                # Add tool results to history so Claude can see them
                self.conversation_history.append({
                    "role": "user", # tool results go in user role
                    "content": tool_results
                })

                # Loop again — Claude will now respond with the tool results in context
            

            # ── Case 2: Claude gives a final text response ─────

            else:
                # Extract the text from the response
                final_text = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        final_text += block.text

                # Fallback for empty shutdown response
                if self.shutdown_requested and not final_text.strip():
                    final_text = "Of course. It was good talking with you."

                # Add Claude's final response to history
                self.conversation_history.append({
                    "role": "assistant",
                    "content": final_text
                })

                state.set_activity("Listening")

                return final_text