import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("./model/model_best.keras")
class_names = ["BEN", "BCC", "MEL"]

def predict(img):
    img = img.resize((224, 224))
    x = np.array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)[0]

    return class_names[np.argmax(preds)], {
        class_names[i]: float(preds[i]) for i in range(3)
    }

ui = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=["text", "label"],
    title="Skin Cancer Classification (HAM10000)"
)

ui.launch()
