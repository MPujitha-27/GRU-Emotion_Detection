
import warnings
warnings.filterwarnings("ignore")

import os
import pickle
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    GRU,
    Dense,
    Dropout,
    Bidirectional
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

from tensorflow.keras.optimizers import Adam

# =====================================================
# CONFIG
# =====================================================

TRAIN_PATH = "../data/train.txt"
VAL_PATH = "../data/val.txt"
TEST_PATH = "../data/test.txt"

MODEL_DIR = "../models"

MAX_WORDS = 20000
MAX_LEN = 150

os.makedirs(MODEL_DIR, exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================

train_df = pd.read_csv(
    TRAIN_PATH,
    sep=";",
    header=None,
    names=["text", "label"]
)

val_df = pd.read_csv(
    VAL_PATH,
    sep=";",
    header=None,
    names=["text", "label"]
)

test_df = pd.read_csv(
    TEST_PATH,
    sep=";",
    header=None,
    names=["text", "label"]
)

print("Train:", train_df.shape)
print("Val  :", val_df.shape)
print("Test :", test_df.shape)

# =====================================================
# LABEL ENCODING
# =====================================================

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(
    train_df["label"]
)

y_val = label_encoder.transform(
    val_df["label"]
)

y_test = label_encoder.transform(
    test_df["label"]
)

joblib.dump(
    label_encoder,
    f"{MODEL_DIR}/label_encoder.pkl"
)

print("\nClasses:")
print(label_encoder.classes_)

# =====================================================
# CLASS WEIGHTS
# =====================================================

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(
    enumerate(class_weights)
)

print("\nClass Weights:")
print(class_weights)

# =====================================================
# TOKENIZER
# =====================================================

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(
    train_df["text"]
)

joblib.dump(
    tokenizer,
    f"{MODEL_DIR}/tokenizer.pkl"
)

# =====================================================
# TEXT TO SEQUENCES
# =====================================================

X_train = tokenizer.texts_to_sequences(
    train_df["text"]
)

X_val = tokenizer.texts_to_sequences(
    val_df["text"]
)

X_test = tokenizer.texts_to_sequences(
    test_df["text"]
)

# =====================================================
# PADDING
# =====================================================

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_val = pad_sequences(
    X_val,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

print("\nTrain Shape:", X_train.shape)

# =====================================================
# MODEL
# =====================================================

model = Sequential()

model.add(
    Embedding(
        input_dim=MAX_WORDS,
        output_dim=128,
        input_shape=(MAX_LEN,)
    )
)

model.add(
    Bidirectional(
        GRU(
            128,
            return_sequences=True
        )
    )
)

model.add(
    Dropout(0.3)
)

model.add(
    Bidirectional(
        GRU(
            64
        )
    )
)

model.add(
    Dropout(0.3)
)

model.add(
    Dense(
        128,
        activation="relu"
    )
)

model.add(
    Dropout(0.3)
)

model.add(
    Dense(
        len(label_encoder.classes_),
        activation="softmax"
    )
)

model.compile(
    optimizer=Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.build(
    input_shape=(None, MAX_LEN)
)

model.summary()

# =====================================================
# CALLBACKS
# =====================================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        filepath=f"{MODEL_DIR}/gru_model.keras",
        monitor="val_accuracy",
        save_best_only=True
    )
]

# =====================================================
# TRAIN
# =====================================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(
        X_val,
        y_val
    ),
    epochs=20,
    batch_size=64,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# =====================================================
# SAVE HISTORY
# =====================================================

with open(
    f"{MODEL_DIR}/history.pkl",
    "wb"
) as f:

    pickle.dump(
        history.history,
        f
    )

# =====================================================
# PREDICTIONS
# =====================================================

pred_probs = model.predict(
    X_test
)

preds = np.argmax(
    pred_probs,
    axis=1
)

# =====================================================
# METRICS
# =====================================================

accuracy = accuracy_score(
    y_test,
    preds
)

precision = precision_score(
    y_test,
    preds,
    average="weighted"
)

recall = recall_score(
    y_test,
    preds,
    average="weighted"
)

f1 = f1_score(
    y_test,
    preds,
    average="weighted"
)

print("\nAccuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

print(
    classification_report(
        y_test,
        preds,
        target_names=label_encoder.classes_
    )
)

# =====================================================
# SAVE METRICS
# =====================================================

metrics = {
    "Accuracy": float(accuracy),
    "Precision": float(precision),
    "Recall": float(recall),
    "F1": float(f1)
}

joblib.dump(
    metrics,
    f"{MODEL_DIR}/metrics.pkl"
)

print("\nTraining Completed Successfully!")

