import tensorflow as tf
from tensorflow.keras import layers
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import numpy as np


# 1. Load numeric dataset (Wine)
wine = load_wine()
X = wine.data  # 13 numeric features
y = wine.target  # 3 classes


print("Feature sample (raw):", X[0])

# 2. Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

print("Feature sample (normalized):", X[0])

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Build simple numeric NN
model = tf.keras.Sequential(
    [
        layers.Dense(16, activation="relu", input_shape=(13,)),
        layers.Dense(8, activation="relu"),
        layers.Dense(3),  # 3 classes logits
    ]
)

model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

model.fit(X_train, y_train, epochs=20, batch_size=8)

model.evaluate(X_test, y_test)

pred_logits = model.predict(X_test)

pred_wine = np.argmax(pred_logits, axis=1)

print("Accuracy:", accuracy_score(y_test, pred_wine))
print("Classification Report:\n", classification_report(y_test, pred_wine, target_names=wine.target_names))

for i in  range(5):
    sample = X_test[i:i+1]
    pred = np.argmax(model.predict(sample), axis=1)[0]
    print(f"\nWine {i+1}: {wine.target_names[pred]}")