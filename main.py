import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Шаг 1. Загружаем цифры и готовим свой набор для определения чётности.
X, digit = load_digits(return_X_y=True)
X = X / 16
Xs, Xr, ds, dr = train_test_split(
    X, digit, test_size=0.4, stratify=digit, random_state=42
)
Xa, Xt, da, dt = train_test_split(
    Xr, dr, test_size=0.5, stratify=dr, random_state=42
)
ya, yt = da % 2, dt % 2
print("=== Шаг 1. Размеры выборок ===")
print("Source:", len(Xs), "Adapt:", len(Xa), "Test:", len(Xt))
custom = pd.DataFrame(Xa, columns=[f"p{i}" for i in range(64)])
custom["parity"] = ya
custom.to_csv("custom_parity.csv", index=False)
print("Создан custom_parity.csv, размер:", custom.shape)

# Шаг 2. Обучаем исходную сеть распознавать десять цифр.
base = MLPClassifier(
    hidden_layer_sizes=(32,), max_iter=300,
    random_state=42, early_stopping=True
)
base.fit(Xs, ds)
W = base.coefs_[0].copy()
b = base.intercepts_[0].copy()
print("\n=== Шаг 2. Исходная сеть ===")
print("Форма W:", W.shape, "Форма b:", b.shape)

def features(data):
    return np.maximum(0, data @ W + b)

print("Новые признаки:", features(Xa).shape)
np.savez("frozen_weights.npz", W=W, b=b)

# Шаг 3. Сравниваем обучение без переноса и с переносом признаков.
baseline = LogisticRegression(max_iter=1000, random_state=42)
head = LogisticRegression(max_iter=1000, random_state=42)
baseline.fit(Xa, ya)
head.fit(features(Xa), ya)
base_score = accuracy_score(yt, baseline.predict(Xt))
transfer_score = accuracy_score(yt, head.predict(features(Xt)))
print("\n=== Шаг 3. Сравнение моделей ===")
print("Без переноса:", round(base_score, 3))
print("С переносом:", round(transfer_score, 3))
joblib.dump(head, "parity_head.joblib")
loaded = np.load("frozen_weights.npz")
assert np.array_equal(W, loaded["W"])
assert np.array_equal(b, loaded["b"])
print("Веса сохранены и проверены")

# Самостоятельная практика 1. Обучаем обе модели только на 100 примерах.
print("\n=== Практика 1. Меньше данных ===")
small_baseline = LogisticRegression(max_iter=1000, random_state=42)
small_head = LogisticRegression(max_iter=1000, random_state=42)
small_baseline.fit(Xa[:100], ya[:100])
small_head.fit(features(Xa[:100]), ya[:100])
print("Без переноса на 100 примерах:", round(accuracy_score(yt, small_baseline.predict(Xt)), 3))
print("С переносом на 100 примерах:", round(accuracy_score(yt, small_head.predict(features(Xt))), 3))

# Самостоятельная практика 2. Обучаем новую нейросеть с нуля на задаче чётности.
print("\n=== Практика 2. Новая сеть с нуля ===")
new_net = MLPClassifier(
    hidden_layer_sizes=(32,), max_iter=300,
    random_state=42, early_stopping=True
)
new_net.fit(Xa, ya)
new_score = accuracy_score(yt, new_net.predict(Xt))
print("Новая сеть:", round(new_score, 3))
print("Эта сеть обучалась на задаче чётности с нуля, старые веса не переносились.")

# Самостоятельная практика 3. Загружаем сохранённые веса и голову, проверяем прогнозы.
print("\n=== Практика 3. Проверка сохранения ===")
loaded_weights = np.load("frozen_weights.npz")
W_loaded = loaded_weights["W"]
b_loaded = loaded_weights["b"]
loaded_head = joblib.load("parity_head.joblib")
old_features = np.maximum(0, Xt[:3] @ W + b)
new_features = np.maximum(0, Xt[:3] @ W_loaded + b_loaded)
old_predictions = head.predict(old_features)
new_predictions = loaded_head.predict(new_features)
print("До загрузки:", old_predictions)
print("После загрузки:", new_predictions)
assert np.array_equal(old_predictions, new_predictions)
print("Все три предсказания совпали.")

print("\nПроверка нескольких меток:", list(zip(dt[:5], yt[:5])))

# Мини-челлендж. Пустое изображение не содержит ярких пикселей цифры.
print("\n=== Мини-челлендж ===")
blank_image = np.zeros((1, 64))
print("Прогноз чётности для пустого изображения:", head.predict(features(blank_image))[0])
print("Это пограничный пример: пустое изображение не является настоящей цифрой.")
