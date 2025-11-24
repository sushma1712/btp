import numpy as np
import os

DATA_PATH = r"C:\Users\sushm\Downloads\DDD\data\combined_eeg.npy"
SAVE_PATH = r"C:\Users\sushm\Downloads\DDD\data\combined_eeg_clean.npy"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")


eeg_data = np.load(DATA_PATH, allow_pickle=True)
print(f"Loaded {len(eeg_data)} entries from {DATA_PATH}\n")

valid_trials = []

for i, d in enumerate(eeg_data):
    try:
        
        if isinstance(d, np.ndarray) and d.ndim == 2:
            
            d = d.astype(np.float32)
            if not np.isnan(d).any() and np.isfinite(d).all():
                valid_trials.append(d)
            else:
                print(f"Skipping trial {i}: contains NaN or Inf")
        else:
            print(f"Skipping trial {i}: invalid type or shape ({type(d)}, ndim={getattr(d, 'ndim', 'N/A')})")
    except Exception as e:
        print(f"Skipping trial {i} due to error: {e}")

if len(valid_trials) == 0:
    raise RuntimeError("No valid EEG trials found after cleaning.")

np.save(SAVE_PATH, np.array(valid_trials, dtype=object))
print(f"\nCleaned dataset saved as: {SAVE_PATH}")
print(f"Kept {len(valid_trials)} valid EEG trials out of {len(eeg_data)}")
