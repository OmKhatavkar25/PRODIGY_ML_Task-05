import os
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import pandas as pd

MODEL_PATH = "food_recognition_model.h5"

# =======================
# Load Dataset (TFDS)
# =======================
(train_ds, val_ds), info = tfds.load(
    "food101",
    split=["train[:80%]", "train[80%:]"],
    as_supervised=True,
    with_info=True
)

def preprocess(image, label):
    image = tf.image.resize(image, (224, 224))
    image = image / 255.0
    return image, label

train_ds = train_ds.map(preprocess).batch(32).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(preprocess).batch(32).prefetch(tf.data.AUTOTUNE)

class_names = info.features["label"].names
print("Total classes:", len(class_names))

# =======================
# Load or Train Model
# =======================
if os.path.exists(MODEL_PATH):
    print("Loading trained model...")
    model = tf.keras.models.load_model(MODEL_PATH)
else:
    print("Training model...")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(101, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10
    )

    model.save(MODEL_PATH)
    print("Model trained and saved.")

# =======================
# Load Calorie Data
# =======================
calorie_df = pd.read_csv("food_calories.csv")

# =======================
# Prediction Function
# =======================
def predict_food_and_calories(image_path):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    img = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    food_name = class_names[class_index]

    row = calorie_df[calorie_df.food == food_name]
    if row.empty:
        return food_name, "Calories not available"
    else:
        return food_name, int(row.calories.values[0])

# =======================
# Run Prediction (ONLY if image exists)
# =======================
TEST_IMAGE = "test_food.jpg"

if os.path.exists(TEST_IMAGE):
    food, calories = predict_food_and_calories(TEST_IMAGE)
    print("Food:", food)
    print("Calories:", calories)
else:
    print("No test image found. Skipping prediction.")
