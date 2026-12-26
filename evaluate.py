import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import SPLIT_DIR, IMG_SIZE, BATCH_SIZE, MODEL_PATH, OUT_DIR

model = load_model(MODEL_PATH)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    SPLIT_DIR / "test", target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode="categorical", shuffle=False)

loss, acc = model.evaluate(test_gen)
print(f"Test accuracy: {acc:.4f} | loss: {loss:.4f}")

y_true = test_gen.classes
names = list(test_gen.class_indices.keys())
y_pred = np.argmax(model.predict(test_gen), axis=1)

report = classification_report(y_true, y_pred, target_names=names)
print(report)
(OUT_DIR / "classification_report.txt").write_text(report)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=names, yticklabels=names)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.png")
print("Saved results to", OUT_DIR)