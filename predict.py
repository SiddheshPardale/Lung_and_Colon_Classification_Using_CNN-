import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.models import load_model

from config import (IMG_SIZE, MODEL_PATH, NEW_IMAGES_DIR, OUT_DIR,
                    CLASS_NAMES, LABEL_TO_BM)

model = load_model(MODEL_PATH)
model(tf.zeros((1, *IMG_SIZE, 3)))  # make sure layers are built


def build_grad_model(model):
    """Return a model that outputs (last_conv_feature_map, predictions)."""
    conv_idx = max(i for i, l in enumerate(model.layers)
                   if isinstance(l, layers.Conv2D))
    inp = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x, conv_out = inp, None
    for i, layer in enumerate(model.layers):
        x = layer(x)
        if i == conv_idx:
            conv_out = x
    return Model(inp, [conv_out, x])


grad_model = build_grad_model(model)


def gradcam(img_batch, class_idx):
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(tf.convert_to_tensor(img_batch))
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.maximum(cam, 0)
    cam = cam / (tf.reduce_max(cam) + 1e-10)
    return cam.numpy()


def check_image(path: Path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        print(f"Could not read {path.name}")
        return
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    x = cv2.resize(rgb, IMG_SIZE).astype("float32") / 255.0
    x = np.expand_dims(x, 0)

    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    label = CLASS_NAMES[idx]
    bm = LABEL_TO_BM[label]
    conf = probs[idx] * 100
    print(f"{path.name}: {label} ({bm}) {conf:.2f}%")

    # Grad-CAM -> location of strongest activation, on the original-size image
    h, w = rgb.shape[:2]
    cam = cv2.resize(gradcam(x, idx), (w, h))
    _, _, _, (cx, cy) = cv2.minMaxLoc(cam)

    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(bgr, 0.6, heat, 0.4, 0)
    cv2.circle(overlay, (cx, cy), int(min(h, w) * 0.2), (0, 0, 255), 2)
    cv2.putText(overlay, f"{label} | {bm} | {conf:.1f}%", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    out = OUT_DIR / "predictions"
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / f"processed_{path.name}"), overlay)


if __name__ == "__main__":
    # python predict.py                -> all images in data/test_images_to_predict
    # python predict.py path/to/img.jpg -> single image
    if len(sys.argv) > 1:
        check_image(Path(sys.argv[1]))
    else:
        for p in sorted(NEW_IMAGES_DIR.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                check_image(p)
    print("Results saved in", OUT_DIR / "predictions")