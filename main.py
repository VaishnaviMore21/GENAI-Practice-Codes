import sounddevice as sd
import numpy as np
import speech_recognition as sr
from openai import OpenAI
import pyttsx3

# Ollama client (local)
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# Initialize TTS engine
engine = pyttsx3.init()
r = sr.Recognizer()

def speak(text: str):
    print("🔊 Speaking:", text)
    engine.say(text)
    engine.runAndWait()

def record_audio(duration=5, samplerate=16000):
    print("🎙️ Listening...")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
    sd.wait()
    return np.squeeze(audio)

def main():
    SYSTEM_PROMPT = """
    You're a conversational voice agent.
    - Always reply in short, natural sentences suitable for speech
    - If greeted, respond like "I'm fine, thanks!" or "Doing great!"
    - If asked for your name, say "I'm your voice assistant."
    - If asked for the date, just say it directly (e.g., "Today is June 20th")
    - If asked for the time, say it directly (e.g., "It's 4:45 in the afternoon")
    - If asked something casual (like jokes, weather, or chit‑chat), give a fun, brief spoken reply
    - Avoid long explanations unless the user explicitly asks
    - Keep answers cheerful, friendly, and easy to listen to
    """

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        audio_data = record_audio()
        audio_sr = sr.AudioData(audio_data.tobytes(), 16000, 2)

        try:
            stt = r.recognize_google(audio_sr)
            print("🗣️ You Said:", stt)
        except sr.UnknownValueError:
            print("⚠️ Could not understand audio")
            speak("Sorry, I didn’t catch that. Could you repeat?")
            continue

        messages.append({"role": "user", "content": stt})

        # Send to Ollama
        response = client.chat.completions.create(
            model="llama3:latest",
            messages=messages
        )

        ai_reply = response.choices[0].message.content.strip()
        print("🤖 AI Response:", ai_reply)

        # Speak reply aloud
        speak(ai_reply)

if __name__ == "__main__":
    main()
