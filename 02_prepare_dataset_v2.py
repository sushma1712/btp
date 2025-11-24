import mne
import numpy as np
import os
from glob import glob


DATA_DIR = r"C:\Users\sushm\Downloads\DDD\data"
OUTPUT_PATH = os.path.join(DATA_DIR, "combined_eeg.npy")

all_trials = []


fif_files = glob(os.path.join(DATA_DIR, "**", "trial_*_data.fif"), recursive=True)
print(f"Found {len(fif_files)} FIF files")

for path in fif_files:
    try:
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        data, _ = raw[:]
        all_trials.append(data)
    except Exception as e:
        print(f"Skipping {path} due to: {e}")

print(f"Loaded {len(all_trials)} EEG trials.")

if len(all_trials) > 0:
    np.save(OUTPUT_PATH, np.array(all_trials, dtype=object))
    print(f"\n Combined EEG dataset saved at: {OUTPUT_PATH}")
else:
    print("No valid trials found. Check folder structure or .fif files.")
