import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, Bidirectional, LSTM
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

os.makedirs("model", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

df = pd.read_csv("data/spam.csv")

le = LabelEncoder()
df["label_num"] = le.fit_transform(df["label"])

max_words = 1000
max_len = 20

tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
tokenizer.fit_on_texts(df["message"])

sequences = tokenizer.texts_to_sequences(df["message"])
X = pad_sequences(sequences, maxlen=max_len, padding="post")
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Sequential([
    Embedding(input_dim=max_words, output_dim=32),
    Bidirectional(LSTM(32)),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test, y_test),
    verbose=1
)

model.save("model/spam_model.keras")

with open("model/tokenizer.pickle", "wb") as f:
    pickle.dump(tokenizer, f)

plt.figure(figsize=(8, 4))
plt.plot(history.history["accuracy"], label="Train Accuracy", marker="o")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy", marker="o")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/accuracy.png")
plt.close()

plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Train Loss", marker="o")
plt.plot(history.history["val_loss"], label="Validation Loss", marker="o")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/loss.png")
plt.close()

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Final Test Accuracy: {accuracy:.4f}")
print("Training complete.")
print("Model saved in model folder.")
print("Graphs saved in graphs folder.")