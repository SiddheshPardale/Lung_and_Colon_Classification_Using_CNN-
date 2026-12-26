import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (SPLIT_DIR, IMG_SIZE, BATCH_SIZE, EPOCHS,
                    CLASS_NAMES, MODEL_PATH, OUT_DIR)

train_gen = ImageDataGenerator(
    rescale=1./255, rotation_range=20, zoom_range=0.2,
    horizontal_flip=True, vertical_flip=True
).flow_from_directory(SPLIT_DIR / "train", target_size=IMG_SIZE,
                      batch_size=BATCH_SIZE, class_mode="categorical")

val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    SPLIT_DIR / "val", target_size=IMG_SIZE,
    batch_size=BATCH_SIZE, class_mode="categorical")

# Safety check: class order must match config
assert list(train_gen.class_indices.keys()) == CLASS_NAMES, train_gen.class_indices

model = models.Sequential([
    layers.Input(shape=(*IMG_SIZE, 3)),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(len(CLASS_NAMES), activation="softmax"),
])
model.compile(optimizer=Adam(1e-3), loss="categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

history = model.fit(
    train_gen, validation_data=val_gen, epochs=EPOCHS,
    callbacks=[
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True),
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ],
)

# Training curves
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(history.history["accuracy"], label="train")
ax[0].plot(history.history["val_accuracy"], label="val")
ax[0].set_title("Accuracy"); ax[0].legend()
ax[1].plot(history.history["loss"], label="train")
ax[1].plot(history.history["val_loss"], label="val")
ax[1].set_title("Loss"); ax[1].legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "training_history.png")
print("Saved model to", MODEL_PATH)