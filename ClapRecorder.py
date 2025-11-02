import sounddevice as sd
from scipy.io.wavfile import write
import tkinter as tk
from datetime import datetime
import os
import numpy as np
import time

fs = 16000      # sample rate
duration = 1.0  # seconds per recording
save_folder = "clap_data/Claplike-sounds/background_noises"
total_claps = 200  # number of recordings

os.makedirs(save_folder, exist_ok=True)

def play_ding():
    # Generate 0.2 s sine wave beep (A4 = 440 Hz)
    t = np.linspace(0, 0.2, int(fs*0.2), False)
    beep = 0.5 * np.sin(2 * np.pi * 440 * t)
    sd.play(beep, samplerate=fs)
    sd.wait()  # wait until done


def record_clap(count_temporary):
    # Determine count from current files in folder
    count = len(os.listdir(save_folder)) + 1
    if count_temporary > total_claps:
        status_label.config(text="All recordings done!")
        root.update()
        return
    
    def update_count_label():
        count_temporary += 1
    # Play ding
    play_ding()
    
    # Short pause before recording
    
    status_label.config(text=f"Recording {count_temporary}/{total_claps}...")
    root.update()
    
    # Record audio
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    
    # Save file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{save_folder}/clap_{count}_{timestamp}.wav"
    write(filename, fs, recording)
    
    # Update GUI
    status_label.config(text=f"Saved: {filename}")
    root.update()
    
    # Schedule next recording after short delay
    root.after(500, update_count_label, record_clap(count_temporary))

def start_recording():
    record_clap(count_temporary=0)

# GUI
root = tk.Tk()
root.title("Clap Data Collector")
root.geometry("350x150")

info_label = tk.Label(root, text="Clap when prompted!", font=("Arial", 14))
info_label.pack(pady=10)

status_label = tk.Label(root, text="", font=("Arial", 12))
status_label.pack(pady=10)

start_button = tk.Button(root, text=f"Start Collecting {total_claps} Claps", command=start_recording)
start_button.pack(pady=10)

root.mainloop()
