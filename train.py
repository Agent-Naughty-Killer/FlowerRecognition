import tensorflow as tf
import os

# =========================
# ✅ FORCE GPU USAGE
# =========================
gpus = tf.config.list_physical_devices('GPU')

if gpus:
    try:
        # Enable memory growth (prevents crashes)
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

        print(f"✅ GPU detected: {gpus}")
    except RuntimeError as e:
        print(e)
else:
    print("❌ No GPU found. Training will use CPU.")

# =========================
# IMPORTS
# =========================
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

train_dir = "data/flowers"

# =========================
# DATA GENERATOR
# =========================
datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
    validation_split=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="training"
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="validation"
)

print("✅ Data loaded successfully")

# =========================
# MODEL
# =========================
print("⚙️ Building model...")

base_model = EfficientNetB0(weights="imagenet", include_top=False)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
output = Dense(5, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# CALLBACKS (PROGRESS + SAFETY)
# =========================
callbacks = [
    ModelCheckpoint(
        "model/flower_model.h5",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=3,
        verbose=1,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        verbose=1
    )
]

# =========================
# TRAINING (WITH PROGRESS)
# =========================
print("🚀 Starting training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1  # ✅ Shows progress bar
)

print("✅ Training completed!")

# =========================
# SAVE FINAL MODEL
# =========================
os.makedirs("model", exist_ok=True)
model.save("model/flower_model_final.h5")

print("✅ Final model saved!")