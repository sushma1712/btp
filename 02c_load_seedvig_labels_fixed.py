import os
import numpy as np
import scipy.io as sio

# ------------------- Paths -------------------
DATA_ROOT = r"C:\Users\sushm\Downloads\DDD\data"
OUTPUT_PATH = os.path.join(DATA_ROOT, "combined_eeg_clean.npy")

# Recursively scan ALL subfolders under data
all_mat_files = []
for root, dirs, files in os.walk(DATA_ROOT):
    for file in files:
        if file.endswith("_postProcbest.mat"):
            all_mat_files.append(os.path.join(root, file))

if not all_mat_files:
    print("\nNo .mat files found in subfolders.")
    exit()

print(f"\nFound {len(all_mat_files)} .mat files.")

all_X, all_y = [], []

# ------------------- Load all subjects -------------------
for mat_path in all_mat_files:
    print(f"\nLoading {os.path.basename(mat_path)} ...")
    try:
        mat = sio.loadmat(mat_path)
        if "Xproc" not in mat or "Yproc" not in mat:
            print(f"  Skipping {mat_path} (missing Xproc/Yproc keys)")
            continue

        X = np.array(mat["Xproc"], dtype=float)
        Y = np.array(mat["Yproc"], dtype=float).flatten()

        print(f"  Found Xproc shape: {X.shape}, Yproc shape: {Y.shape}")

        # Flatten EEG trial (30, 1250, N) → (N, 30*1250)
        X = X.reshape(X.shape[0] * X.shape[1], X.shape[2]).T

        all_X.append(X)
        all_y.append(Y)

    except Exception as e:
        print(f"  Error loading {mat_path}: {e}")

# ------------------- Combine and Save in Batches -------------------
if len(all_X) > 0:
    X_combined = np.vstack(all_X)
    y_combined = np.concatenate(all_y)
    print(f"\nCombined data shape: {X_combined.shape}, Labels shape: {y_combined.shape}")

    # Save in smaller chunks to prevent memory overflow
    batch_size = 5000
    num_batches = int(np.ceil(len(y_combined) / batch_size))
    print(f"\nSaving in {num_batches} batches...")

    with open(OUTPUT_PATH, 'wb') as f:
        for i in range(num_batches):
            start = i * batch_size
            end = min((i + 1) * batch_size, len(y_combined))
            data_batch = np.empty(end - start, dtype=object)
            for j in range(end - start):
                data_batch[j] = (X_combined[start + j], y_combined[start + j])
            np.save(f, data_batch, allow_pickle=True)
            print(f"Saved batch {i + 1}/{num_batches}")

    print(f"\nFinal combined dataset saved to: {OUTPUT_PATH}")
else:
    print("\nNo valid .mat files were processed.")
