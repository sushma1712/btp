import numpy as np
import joblib
import os

data_path = r"C:\Users\sushm\Downloads\DDD\data\combined_eeg_clean.npy"
model_path = r"C:\Users\sushm\Downloads\DDD\data\drowsiness_model.pkl"

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model not found at: {model_path}")

print(f"Loading trained model from: {model_path}")
model = joblib.load(model_path)

if not os.path.exists(data_path):
    raise FileNotFoundError(f"EEG data not found at: {data_path}")

data = np.load(data_path, allow_pickle=True)
print(f"Loaded {len(data)} EEG trials from cleaned dataset.\n")

sample_idx = np.random.randint(0, len(data))
sample = data[sample_idx]

if isinstance(sample, dict):
    X = sample.get("eeg")
    label = sample.get("label", None)
else:
    X = sample
    label = None


X_flat = X.flatten().reshape(1, -1)

prediction = model.predict(X_flat)[0]
prediction_label = "Drowsy " if prediction == 1 else "Alert "

print(f"Predicted state for sample {sample_idx}: {prediction_label}")

if label is not None:
    print(f"Actual label: {'Drowsy ' if label == 1 else 'Alert '}")

print("\nPrediction complete.")
