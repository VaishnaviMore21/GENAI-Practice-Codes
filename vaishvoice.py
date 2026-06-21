"""
Speech-to-Text Recorder using SoundDevice and SpeechRecognition

Features:
- Records audio from microphone
- Converts recorded audio into text using Google Speech API
- Handles common errors gracefully
- Modular and maintainable code structure

Requirements:
pip install sounddevice numpy SpeechRecognition
"""

import logging
import sounddevice as sd
import numpy as np
import speech_recognition as sr


# =========================
# Configuration
# =========================
SAMPLE_RATE = 16000
CHANNELS = 1
RECORD_DURATION = 5  # seconds


# =========================
# Logging Configuration
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


class SpeechToText:
    """
    Speech-to-Text engine using SoundDevice and Google Speech Recognition.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        duration: int = RECORD_DURATION
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.duration = duration
        self.recognizer = sr.Recognizer()

    def record_audio(self) -> np.ndarray:
        """
        Records audio from the default microphone.

        Returns:
            numpy.ndarray: Recorded audio data.
        """
        logging.info("Recording started...")
        print(f"🎙️ Speak for {self.duration} seconds...")

        try:
            audio = sd.rec(
                int(self.duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16"
            )

            sd.wait()

            logging.info("Recording completed.")
            return audio

        except Exception as e:
            logging.error(f"Audio recording failed: {e}")
            raise

    def convert_to_audio_data(self, audio: np.ndarray) -> sr.AudioData:
        """
        Converts NumPy audio array into SpeechRecognition AudioData.

        Args:
            audio: Recorded audio array.

        Returns:
            sr.AudioData object.
        """
        return sr.AudioData(
            audio.tobytes(),
            self.sample_rate,
            sample_width=2
        )

    def transcribe(self, audio_data: sr.AudioData) -> str:
        """
        Converts speech into text.

        Args:
            audio_data: AudioData object.

        Returns:
            str: Recognized text.
        """
        logging.info("Sending audio for speech recognition...")

        try:
            text = self.recognizer.recognize_google(audio_data)
            logging.info("Speech recognized successfully.")
            return text

        except sr.UnknownValueError:
            logging.warning("Speech could not be understood.")
            return "⚠️ Could not understand the audio."

        except sr.RequestError as error:
            logging.error(f"Speech Recognition API Error: {error}")
            return f"❌ API Error: {error}"

        except Exception as error:
            logging.error(f"Unexpected Error: {error}")
            return f"❌ Unexpected Error: {error}"

    def run(self):
        """
        Executes the complete Speech-to-Text workflow.
        """
        try:
            audio = self.record_audio()

            if audio.size == 0:
                logging.error("No audio data captured.")
                print("⚠️ No audio recorded.")
                return

            audio_data = self.convert_to_audio_data(audio)

            print("🔎 Processing Audio...")
            text = self.transcribe(audio_data)

            print("\n" + "=" * 50)
            print("🗣️ RECOGNIZED SPEECH")
            print("=" * 50)
            print(text)
            print("=" * 50)

        except KeyboardInterrupt:
            print("\n⚠️ Recording cancelled by user.")

        except Exception as e:
            logging.exception("Application failed.")
            print(f"❌ Fatal Error: {e}")


# =========================
# Main Program
# =========================
def main():
    """
    Application entry point.
    """
    print("=" * 60)
    print("      PROFESSIONAL SPEECH-TO-TEXT APPLICATION")
    print("=" * 60)

    stt_app = SpeechToText(
        sample_rate=16000,
        channels=1,
        duration=5
    )

    stt_app.run()


if __name__ == "__main__":
    main()
