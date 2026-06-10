import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("mnist_model.h5")
# Load image
img = Image.open("digit.png").convert("L")

# Resize to 28x28
img = img.resize((28, 28))

# Convert to numpy
img = np.array(img)

# Invert colors if needed
img = 255 - img

# Normalize
img = img / 255.0

# Reshape
img = img.reshape(1, 28, 28, 1)

# Predict
prediction = model.predict(img)

digit = np.argmax(prediction)

print("Predicted Digit:", digit)