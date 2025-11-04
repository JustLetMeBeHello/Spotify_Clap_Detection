import tkinter as tk
from threading import Thread
import sounddevice as sd
import numpy as np
import librosa
import tensorflow as tf
import time
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import subprocess
import sys
import pyttsx3

tts = pyttsx3.init()

voice_mode_active = False
voice_process = None

def run_script(path):
    python_exec = sys.executable  # use same venv
    subprocess.Popen([python_exec, path])

# --- CONFIG ---
model_file = "Spotify_Clap_Detection/clap_cnn_checkpoint.keras"
sr = 16000
n_mfcc = 40
max_frames = 32
rms_threshold = 0.02  # ignore quiet audio
log_max = 5           # max number of entries in the log
last_clap_time = 0
clap_timeout = 0.4  # waiting time for second clap
pending_single = False

SINGLE_CLAP_SCRIPT = "/Users/shishirmaddineni/Desktop/Multilingual_Room_Automation/Voice_Agent/audio-recognition.py"
DOUBLE_CLAP_SCRIPT = "/Users/shishirmaddineni/Desktop/Multilingual_Room_Automation/Voice_AI/whisper_ai.py"

# Load model
model = tf.keras.models.load_model(model_file)
from pynput.keyboard import Controller, Key
keyboard = Controller()

import subprocess

def play_pause_spotify():
    subprocess.run([
        "osascript", "-e",
        'tell application "Spotify" to playpause'
    ])

def pause_spotify():
    subprocess.run([
        "osascript", "-e",
        'tell application "Spotify" to pause'
    ])

def next_track_spotify():
    subprocess.run([
        "osascript", "-e",
        'tell application "Spotify" to next track'
    ])

def handle_clap_action(clap_class):
    if clap_class == 1:
        play_pause_spotify()
    elif clap_class == 2:
        next_track_spotify()


        # max number of entries in the log


# --- Prediction function ---
def predict_clap(audio):
    """Return 0=negative, 1=single clap, 2=double clap"""
    if len(audio) < sr:
        audio = np.pad(audio, (0, sr - len(audio)))
    else:
        audio = audio[:sr]

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    if mfcc.shape[1] < max_frames:
        mfcc = np.pad(mfcc, ((0,0),(0,max_frames - mfcc.shape[1])), mode='constant')
    else:
        mfcc = mfcc[:, :max_frames]
    mfcc = mfcc[np.newaxis, :, :, np.newaxis]

    pred = model.predict(mfcc, verbose=0)[0]
    return np.argmax(pred)

def handle_clap_prediction(clap_class):
    global last_clap_time, pending_single
    now = time.time()

    # Cooldown: prevent rapid repeated triggers
    if now - last_clap_time < 0.25:
        return

    last_clap_time = now

    if clap_class == 1:
        if pending_single:
            # Second clap within time → double clap
            pending_single = False
            update_status("👏👏 Double clap detected!")
            next_track_spotify()
        else:
            # First clap → wait to confirm
            pending_single = True
            root.after(int(clap_timeout * 1000), finalize_single)

    elif clap_class == 2:
        pending_single = False
        update_status("👏👏 Double clap detected!")
        next_track_spotify()

def finalize_single():
    global pending_single, voice_mode_active, voice_process
    
    if pending_single and not voice_mode_active:
        pending_single = False
        voice_mode_active = True

        pause_spotify()
        update_status("🎤 Voice Mode Enabled — I'm listening")

        python_exec = sys.executable
        voice_process = subprocess.Popen([python_exec, SINGLE_CLAP_SCRIPT])

        # When script exits → allow voice mode again
        def check_process():
            global voice_mode_active
            if voice_process.poll() is not None:
                voice_mode_active = False
            else:
                root.after(500, check_process)

        check_process()
        update_status("👏 Single clap detected!")

# --- Tkinter GUI setup ---
root = tk.Tk()
root.title("Clap Detector")
root.geometry("350x250")

status_label = tk.Label(root, text="Listening for claps...", font=("Arial", 14))
status_label.pack(pady=10)

log_label = tk.Label(root, text="", font=("Arial", 12), justify="left")
log_label.pack(pady=10)

clap_log = []

def update_status(msg):
    global clap_log
    timestamp = time.strftime("%H:%M:%S")
    entry = f"[{timestamp}] {msg}"
    clap_log.append(entry)
    # Keep only latest log_max entries
    clap_log = clap_log[-log_max:]
    status_label.config(text=msg)
    log_label.config(text="\n".join(clap_log))

# --- Audio callback ---
def callback(indata, frames, time_info, status):
    if status:
        print(status)
    audio = indata[:, 0]
    rms = np.sqrt(np.mean(audio**2))
    if rms < rms_threshold:
        return
    clap_class = predict_clap(audio)
    handle_clap_prediction(clap_class)

# --- Audio streaming in background thread ---
def start_stream():
    with sd.InputStream(channels=1, samplerate=sr, blocksize=sr, callback=callback):
        while True:
            sd.sleep(1000)

stream_thread = Thread(target=start_stream, daemon=True)
stream_thread.start()

root.mainloop()
