import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import cv2

MODEL_PATH = "model/flower_model.h5"

model = tf.keras.models.load_model(MODEL_PATH)

CLASSES = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
IMG_SIZE = 224


def preprocess_image(image_path):
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
    return img_array


# ✅ TOP-3
def predict_top3(image_path):
    img = preprocess_image(image_path)
    preds = model.predict(img, verbose=0)[0]

    top3_idx = preds.argsort()[-3:][::-1]
    results = [(CLASSES[i], float(preds[i])) for i in top3_idx]

    return results


# ✅ FIND LAST CONV LAYER AUTOMATICALLY
def get_last_conv_layer():
    for layer in reversed(model.layers):
        if "conv" in layer.name:
            return layer.name
    raise ValueError("No convolutional layer found")


# ✅ GRAD-CAM
def generate_gradcam(image_path):
    img_array = preprocess_image(image_path)

    last_conv_layer_name = get_last_conv_layer()

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    # Load original image
    original = cv2.imread(image_path)
    original = cv2.resize(original, (IMG_SIZE, IMG_SIZE))

    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

    return superimposed