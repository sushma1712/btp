# src/01_visualize_eeg.py
import os
import mne


DATA_DIR = r"C:\Users\sushm\Downloads\DDD\data"

# Search for all FIF files in subfolders
eeg_files = []
for root, dirs, files in os.walk(DATA_DIR):
    for f in files:
        if f.endswith(".fif"):
            eeg_files.append(os.path.join(root, f))

print(f"Found {len(eeg_files)} EEG files:")
for f in eeg_files:
    print(" ", f)


if not eeg_files:
    print("No EEG files found. Please check your data folder path.")
    exit()


first_file = eeg_files[0]
print(f"\nLoading file: {first_file}")
raw = mne.io.read_raw_fif(first_file, preload=True)
print(raw.info)


raw.plot(duration=5, n_channels=10, scalings='auto')
