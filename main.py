import time
from shared_core.brain import RobotBrain
from shared_core.audio import VoiceSystem
from shared_core.vision import VisionSystem
from shared_core.logger import ConversationLogger
from shared_core.dashboard import start_dashboard
from shared_core.dashboard_state import state
from shared_core.config import ROBOT_NAME


def main():
    print("=" * 50)
    print("  ROBOT BRAIN — PHASE 5")
    print("  Press Ctrl+C to exit")
    print("=" * 50)

    # Initialize vision first — it triggers camera permission
    # on macOS if not already granted
    vision = VisionSystem()
    logger = ConversationLogger()

    # Start dashboard before brain so UI is ready immediately
    start_dashboard()
    
    brain = RobotBrain(vision=vision, logger=logger)
    voice = VoiceSystem()

    logger.log_system("Session started — all systems initialized")
    state.set_status("voice", "Ready")
    state.set_status("search", "Ready")
    state.set_status("vision", "Ready")
    state.set_activity("Listening")
    print("\nReady. Speak naturally.\n")
    try: 
        while True:
            try:
                # Record from mic and transcribe
                user_input = voice.listen()

                # If Whisper heard nothing meaningful, skip this loop
                if not user_input:
                    print("[MAIN] Nothing heard, listening again...")
                    continue

                # Validate transcription quality before sending to brain
                is_valid, reason = voice.is_valid_input(user_input)
                if not is_valid:
                    print(f"[MAIN] Discarding garbled input: '{user_input}' — {reason}")
                    voice.speak("Sorry, I didn't catch that clearly. Could you say that again?")
                    continue

                # Send to brain — it decides via the shutdown_robot tool
                # whether this input was a real shutdown command or just
                # a topic of conversation.
                try:
                    # Log what the user said
                    logger.log_user(user_input)

                    state.add_conversation("user", user_input)
                    state.set_activity("Thinking...")

                    response = brain.think(user_input)
                    print(f"\n{ROBOT_NAME}: {response}\n")

                    # Log what Robot responded
                    logger.log_robot(response)
                    state.add_conversation("robot", response)
                    state.set_activity("Speaking")

                    voice.speak(response)
                    time.sleep(0.8)  # Small pause before next listening cycle
                    state.set_activity("Listening")

                    # Check if the brain decided to shut down during this turn
                    if brain.shutdown_requested:
                        logger.log_system("Shutdown requested by user")

                        print("[MAIN] Shutdown requested by brain.")
                        voice.speak("Goodbye. Shutting down now.")
                        time.sleep(1.0)
                        break

                except RuntimeError as e:
                    print(f"[MAIN] {e}")
                    logger.log_error(str(e))
                    voice.speak("Sorry, I'm having trouble connecting right now. Let's try again in a moment.")
                    time.sleep(1.0)

            except KeyboardInterrupt:
                print("\nShutting down.")
                break
    
    finally: 
        logger.log_system("Session ending — releasing all systems")
        logger.close()
        # Always release camera on exit
        vision.release()
        print("[MAIN] All systems released. Goodbye.")
        

if __name__ == "__main__":
    main()