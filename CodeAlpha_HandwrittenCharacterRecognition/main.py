"""CNN for handwritten digit recognition (MNIST)."""
import gzip, urllib.request, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

BASE = "https://raw.githubusercontent.com/fgnt/mnist/master/"

def load(name, offset):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)
    with gzip.open(name) as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)

tf.keras.utils.set_random_seed(42)
images = lambda n: load(n, 16).reshape(-1, 28, 28, 1).astype("float32") / 255
Xtr, ytr = images("train-images-idx3-ubyte.gz"), load("train-labels-idx1-ubyte.gz", 8)
Xte, yte = images("t10k-images-idx3-ubyte.gz"), load("t10k-labels-idx1-ubyte.gz", 8)

model = tf.keras.Sequential([
    tf.keras.layers.Input((28, 28, 1)),
    tf.keras.layers.RandomRotation(0.05), tf.keras.layers.RandomTranslation(0.08, 0.08),
    tf.keras.layers.Conv2D(32, 3, activation="relu"), tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"), tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(), tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
hist = model.fit(Xtr, ytr, validation_split=0.1, epochs=8, batch_size=128, verbose=2)
model.save("model.keras")

pred = model.predict(Xte, verbose=0).argmax(1)
report = f"Test accuracy: {(pred == yte).mean():.4f}\n\n" + classification_report(yte, pred, digits=4)
print(report); open("results.txt", "w").write(report)
ConfusionMatrixDisplay.from_predictions(yte, pred, cmap="Blues")
plt.savefig("confusion_matrix.png", dpi=150); plt.close()
plt.plot(hist.history["accuracy"], label="train"); plt.plot(hist.history["val_accuracy"], label="validation")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.savefig("training_curve.png", dpi=150)
