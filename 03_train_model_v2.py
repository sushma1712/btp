import os
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


base_dir = r"C:\Users\sushm\Downloads\DDD\data"
data_path = os.path.join(base_dir, "combined_eeg_clean.npy")

print(f"Loading cleaned EEG data from: {data_path}")
data = np.load(data_path, allow_pickle=True)
print(f"Loaded {len(data)} EEG trials")


X = []
y = []

for d in data:
    if isinstance(d, dict):
        eeg = d.get("eeg")
        label = d.get("label", 0)
    else:
        eeg = d
        label = 0 
    if isinstance(eeg, np.ndarray):
        X.append(eeg.flatten())
        y.append(label)

X = np.array(X)
y = np.array(y)

print(f"Feature matrix shape: {X.shape}")
print(f"Labels shape: {y.shape}")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
)


print("\nTraining Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Training complete.")


y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


model_path = os.path.join(base_dir, "drowsiness_model.pkl")
with open(model_path, "wb") as f:
    pickle.dump(model, f)

print(f"\nModel saved at: {model_path}")
