

import os
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


DATA_PATH = r"C:\Users\sushm\Downloads\DDD\data\combined_eeg_clean.npy"
MODEL_DIR = r"C:\Users\sushm\Downloads\DDD\models"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "memristive_reservoir_model.pkl")


print(f"Loading dataset from: {DATA_PATH}")
data = np.load(DATA_PATH, allow_pickle=True)
X_flat = np.stack([item[0] for item in data])
y_cont = np.array([float(item[1]) for item in data])

N, F = X_flat.shape
n_channels = 30
time_len = F // n_channels
X_eeg = X_flat.reshape(N, n_channels, time_len)


downsample = 2
X_eeg = X_eeg[:, :, ::downsample]
threshold = np.median(y_cont)
y = (y_cont > threshold).astype(int)

subset = 5000 if N > 5000 else N
X_eeg, y, y_cont = X_eeg[:subset], y[:subset], y_cont[:subset]

X_train, X_test, y_train, y_test = train_test_split(
    X_eeg, y, test_size=0.2, random_state=42, stratify=y
)
print("Train:", X_train.shape, "Test:", X_test.shape)



class EnsembleMemristiveReservoir:
    def _init_(self, input_size, reservoir_size=800, n_ensembles=3):
        self.ensembles = [
            TemporalReservoirVariant(
                input_size=input_size,
                reservoir_size=reservoir_size,
                alpha=alpha,
                beta=beta,
                spectral_scale=scale,
                noise=noise,
            )
            for alpha, beta, scale, noise in [
                (1.0, 0.25, 0.95, 0.01),
                (1.1, 0.30, 0.99, 0.02),
                (0.9, 0.20, 0.97, 0.005),
            ]
        ]
        self.reservoir_size = reservoir_size * n_ensembles

    def transform(self, X):
        all_states = [res.transform(X) for res in self.ensembles]
        return np.concatenate(all_states, axis=1)


class TemporalReservoirVariant:
    def _init_(self, input_size, reservoir_size=400, alpha=1.0, beta=0.25, spectral_scale=0.98, noise=0.01):
        self.input_size = input_size
        self.reservoir_size = reservoir_size
        self.alpha = alpha
        self.beta = beta
        self.noise = noise
        rng = np.random.default_rng()

        self.W_in = rng.uniform(-0.6, 0.6, (reservoir_size, input_size))
        W_raw = rng.uniform(-0.5, 0.5, (reservoir_size, reservoir_size))
        eigvals = np.linalg.eigvals(W_raw)
        self.W_res = (W_raw / np.max(np.abs(eigvals))) * spectral_scale
        self.state = np.zeros(reservoir_size)

    def reset(self):
        self.state[:] = 0.0

    def step(self, u):
        u = np.asarray(u, dtype=float).flatten()
        combined = np.dot(self.W_in, u) + np.dot(self.W_res, self.state)
        self.state = (
            (1 - self.beta) * self.state
            + self.beta * np.tanh(self.alpha * combined + self.noise * np.random.randn(self.reservoir_size))
        )

    def transform(self, X):
        N, C, T = X.shape
        states = np.zeros((N, self.reservoir_size))
        for i in range(N):
            self.reset()
            for t in range(T):
                self.step(X[i, :, t])
            
            mean_state = np.mean(self.state)
            var_state = np.var(self.state)
            states[i] = self.state * 0.8 + mean_state * 0.1 + var_state * 0.1
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{N}")
        return states



reservoir = EnsembleMemristiveReservoir(input_size=n_channels)

print("Feeding EEG through ensemble temporal reservoir...")
X_train_res = reservoir.transform(X_train)
X_test_res = reservoir.transform(X_test)


X_train_exp = np.hstack([X_train_res, np.tanh(X_train_res), X_train_res ** 2])
X_test_exp = np.hstack([X_test_res, np.tanh(X_test_res), X_test_res ** 2])

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_exp)
X_test_scaled = scaler.transform(X_test_exp)


clf = MLPClassifier(
    hidden_layer_sizes=(512, 256, 128, 64),
    activation="relu",
    solver="adam",
    max_iter=400,
    learning_rate_init=0.0005,
    alpha=0.0001,
    batch_size=64,
    random_state=42,
)
clf.fit(X_train_scaled, y_train)

y_pred = clf.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc*100:.2f}%")
print(classification_report(y_test, y_pred, digits=4))

joblib.dump((clf, scaler, reservoir, threshold), MODEL_PATH)
print("\nModel saved at:", MODEL_PATH)