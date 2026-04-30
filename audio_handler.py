import whisper
import pyttsx3
import speech_recognition as sr

# Load local Whisper model once to save time
stt_model = whisper.load_model("base")

def get_voice_input():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        audio_data = recognizer.listen(source)
        
    # Save temporarily for Whisper to "Clean" and transcribe
    with open("input.wav", "wb") as f:
        f.write(audio_data.get_wav_data())
    
    result = stt_model.transcribe("input.wav", fp16=False)
    return result["text"]

def text_to_speech(text):
    engine = pyttsx3.init()
    # TTS Engine: Offline and Free
    voices = engine.getProperty('voices')
    engine.setProperty('voice', voices[1].id)
    engine.say(text)
    engine.runAndWait()

# def text_to_speech_file(text):
#     engine = pyttsx3.init()
#     voices = engine.getProperty('voices')
#     engine.setProperty('voice', voices[1].id)
#     # Save to a temporary file for the web UI to pick up
#     output_path = "response_audio.wav"
#     engine.save_to_file(text, output_path)
#     engine.runAndWait()
#     return output_path

import whisper
import pyttsx3
import os

# Load Whisper Model (Use "tiny" for faster response on CPU)
stt_model = whisper.load_model("base")

def text_to_speech_file(text):
    """Converts text to a WAV file for the UI to autoplay."""
    engine = pyttsx3.init()
    output_path = "response_audio.wav"
    
    # Optional: Change voice (0 for male, 1 for female)
    voices = engine.getProperty('voices')
    engine.setProperty('voice', voices[1].id if len(voices) > 1 else voices[0].id)
    
    engine.save_to_file(text, output_path)
    engine.runAndWait()
    print(f"--- Audio saved to: {os.path.abspath(output_path)} ---")
    return output_path