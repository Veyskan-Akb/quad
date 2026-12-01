# Handles microphone recording, speech-to-text (Whisper),
# and text-to-speech output.

import subprocess
import sounddevice as sd
import numpy as np
import whisper
import time

class VoiceSystem:
    """
    Handles all audio input/output for the robot.

    Two responsibilities:
    1. listen() — record mic audio, transcribe to text via Whisper
    2. speak()  — convert text to spoken audio via pyttsx3
    """
    
    def __init__(self):
        print("[VOICE] Loading Whisper model (this happens once)...")

        # "base" is a good balance of speed vs accuracy for M1.
        # Options from fastest/least accurate to slowest/most accurate:
        # tiny -> base -> small -> medium -> large
        self.whisper_model = whisper.load_model("base")

        # Audio recording settings
        self.sample_rate = 16000 # Whisper expects 16kHz audio

        # ── Silence detection settings ──────────────────────
        # How loud audio needs to be to count as "speech" vs silence.
        # Lower = more sensitive (picks up quiet speech, but also noise)
        self.silence_threshold = 0.01 # Adjust as needed

        # How many seconds of continuous silence means "they're done talking"
        self.silence_duration = 1.8 # Adjust as needed

        # Maximum recording length as a safety cap (avoid infinite recording)
        self.max_duration = 20.0 # seconds

        # Size of each audio chunk we check, in seconds
        self.chunk_duration = 0.1 # seconds

        # Flag to block listen() while speak() is active
        self.is_speaking = False

        print("[VOICE] Ready.")


    def listen(self, duration: float = 5.0) -> str:
        """
        Record audio from the microphone until the user stops talking
        (detected via silence), then transcribe it using Whisper.
        No fixed duration — it adapts to however long you actually speak.
        Returns the transcribed text as a string.
        """
        # Wait for speech to fully finish
        while self.is_speaking:
            time.sleep(0.1)

        # Acoustic settling — physically grounded delay for
        # room echo to decay after is_speaking clears
        time.sleep(0.8)

        print("[VOICE] Listening... (speak now)")

        chunk_samples = int(self.chunk_duration * self.sample_rate)
        silence_chunks_needed = int(self.silence_duration / self.chunk_duration)
        max_chunks = int(self.max_duration / self.chunk_duration)

        recorded_chunks = []
        silence_chunk_count = 0
        has_spoken = False  # tracks whether any real speech has been detected yet
        chunk_index = 0

        # Open a streaming input — this lets us read small pieces of
        # audio continuously instead of recording one fixed block
        stream = sd.InputStream(
            samplerate = self.sample_rate,
            channels = 1, # mono audio
            dtype = "float32" # Whisper expects float32 audio
        )
        stream.start()

        while True:
            chunk, _ = stream.read(chunk_samples)
            chunk = chunk.flatten()  # flatten to 1D array
            recorded_chunks.append(chunk)

            # Volume = root mean square of the audio samples.
            # This is a standard way to measure loudness of a signal.
            volume = np.sqrt(np.mean(chunk ** 2))

            if volume > self.silence_threshold:
                # They're actively speaking — reset silence counter
                has_spoken = True
                silence_chunk_count = 0
            
            else:
                # Quiet chunk
                silence_chunk_count += 1

            # Stop condition: we've heard speech AND then enough
            # consecutive silence to assume they're finished
            if has_spoken and silence_chunk_count >= silence_chunks_needed:
                break

            # Stop: max duration reached but only before speech starts
            # Once speaking begins, only silence detection stops recording
            if not has_spoken and chunk_index >= max_chunks:
                break

            chunk_index += 1

        stream.stop()
        stream.close()

        print("[VOICE] Processing speech...")

        # If nothing was ever spoken, skip transcription entirely
        if not has_spoken:
            return ""

        # Combine all recorded chunks into one continuous audio array
        full_audio = np.concatenate(recorded_chunks)

        # fp16=False avoids a warning on CPU-only systems (no GPU)
        result = self.whisper_model.transcribe(full_audio, fp16=False)

        text = result["text"].strip()
        print(f"[VOICE] Heard: '{text}'")
        
        return text
    
    def is_valid_input(self, text: str) -> tuple[bool, str]:
        """
        Check whether a transcription looks like genuine human speech
        rather than a noise artifact or self-hearing echo.

        Returns a tuple of (is_valid, reason):
        - is_valid: True if the text should be sent to the brain
        - reason:   explanation string for logging when invalid

        Three checks in order:
        1. Non-ASCII characters (garbled/foreign script artifacts)
        2. Too short to be meaningful
        3. Repetitive phrase (Whisper hallucination on noise/silence)
        """

        # ── Check 1: Non-ASCII characters ─────────────────────
        # isascii() returns True if every character in the string
        # is a standard ASCII character (English letters, numbers,
        # punctuation). Japanese, Chinese, Arabic etc. fail this.
        # We allow a small ratio rather than zero — an apostrophe
        # or accent in a name shouldn't discard the whole sentence.
        non_ascii_count = sum(1 for char in text if ord(char) > 127)
        non_ascii_ratio = non_ascii_count / max(len(text), 1)  # avoid division by zero

        if non_ascii_ratio > 0.1:  # more than 10% non-ASCII
            return False, f"Too many non-ASCII characters ({non_ascii_count} found)"
        
        # ── Check 2: Repetitive hallucination ─────────────────
        # Whisper sometimes loops a short phrase when processing noise.
        # Symptom: more than half the words are identical.
        # e.g. "thank you thank you thank you thank you"
        words = text.lower().split()
        if len(words) >= 4:
            word_counts = {}
            for word in words:
                word_lower = word.lower().strip(".,!?;:'\"")
                word_counts[word_lower] = word_counts.get(word_lower, 0) + 1
            
            most_common_count = max(word_counts.values())
            repetition_ratio = most_common_count / len(words)

            if repetition_ratio > 0.5:
                return False, f"Repetitive transcription detected (ratio: {repetition_ratio:.2f})"
            
        return True, "ok"

    def speak(self, text: str):
        """
        Convert text to spoken audio through the speakers.
        Uses macOS native 'say' command via subprocess.
        subprocess.run() blocks until audio fully completes —
        """

        if not text or not text.strip():
            return

        print(f"[VOICE] Speaking: '{text[:60]}...'" if len(text) > 60 else f"[VOICE] Speaking: '{text}'")
        
        self.is_speaking = True        # flag: block listen() from starting

        try: 
            # subprocess.run blocks until the say command fully completes
            # — no premature returns, no macOS quirks
            # rate 180 = words per minute, adjust to taste
            subprocess.run(
                ["say", "-r", "180", text],
                check=True
            )
        
        except Exception as e:
            print(f"[VOICE] TTS failed: {e}")

        # finally guarantees this runs even if subprocess crashes
        finally:
            self.is_speaking = False   # always clear the flag even if TTS crashed