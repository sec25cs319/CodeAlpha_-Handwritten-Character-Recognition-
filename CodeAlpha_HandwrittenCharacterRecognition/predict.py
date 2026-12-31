"""Usage: python predict.py my_digit.png"""
import sys
import numpy as np, tensorflow as tf
from PIL import Image, ImageOps

img = Image.open(sys.argv[1]).convert("L")
if np.array(img).mean() > 127:          # dark ink on light paper -> invert like MNIST
    img = ImageOps.invert(img)
img = img.point(lambda v: v if v > 60 else 0)
img = img.crop(img.getbbox())
img.thumbnail((20, 20))
canvas = Image.new("L", (28, 28), 0)
canvas.paste(img, ((28 - img.width) // 2, (28 - img.height) // 2))
x = np.array(canvas, "float32")[None, :, :, None] / 255
p = tf.keras.models.load_model("model.keras").predict(x, verbose=0)[0]
print(f"Digit: {p.argmax()}  (confidence {p.max():.1%})")
