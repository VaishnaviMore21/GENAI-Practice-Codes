import sounddevice as sd
import numpy as np
import speech_recognition as sr

def main():
    r = sr.Recognizer()

    # Record audio with sounddevice
    print("🎙️ Speak Something...")
    audio_data = sd.rec(int(5 * 16000), samplerate=16000, channels=1, dtype='int16')
    sd.wait()

    # Convert numpy array to AudioData for speech_recognition
    audio_sr = sr.AudioData(audio_data.tobytes(), 16000, 2)

    print("🔎 Processing Audio (STT)")
    try:
        stt = r.recognize_google(audio_sr)
        print("🗣️ You Said:", stt)
    except sr.UnknownValueError:
        print("⚠️ Could not understand audio")
    except sr.RequestError as e:
        print
        
main()