from flask import Flask, render_template, request
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model("plastic_model.h5")

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]

        if file:
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)

            # -------- MODEL PREDICTION --------
            img = cv2.imread(path)
            img_resized = cv2.resize(img, (224, 224)) / 255.0
            img_input = np.expand_dims(img_resized, axis=0)

            pred = model.predict(img_input)[0][0]

            if pred <= 0.5:
                return render_template("index.html", result="No Plastic ❌")

            # -------- PATCH SEGMENTATION --------
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, _ = img.shape

            patch_size = 96
            step = 48

            mask = np.zeros((h, w), dtype=np.uint8)

            for y in range(0, h, step):
                for x in range(0, w, step):

                    patch = img[y:y+patch_size, x:x+patch_size]

                    if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                        continue

                    patch_resized = cv2.resize(patch, (224, 224)) / 255.0
                    patch_input = np.expand_dims(patch_resized, axis=0)

                    p = model.predict(patch_input)[0][0]

                    if p > 0.6:
                        mask[y:y+patch_size, x:x+patch_size] = 255

            # Overlay
            overlay = img_rgb.copy()
            overlay[mask == 255] = [255, 0, 0]

            output = cv2.addWeighted(img_rgb, 0.7, overlay, 0.3, 0)

            result_path = os.path.join(RESULT_FOLDER, file.filename)
            cv2.imwrite(result_path, cv2.cvtColor(output, cv2.COLOR_RGB2BGR))

            return render_template("index.html",
                       result="Plastic Detected ✅",
                       image=result_path,
                       original=path,
                       confidence=round(float(pred), 3))

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)