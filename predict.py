import tensorflow as tf
import numpy as np
import cv2
import os

# Step 1: Load the trained model
model = tf.keras.models.load_model('model/image_classifier.h5')

# Step 2: Load and preprocess the image
image_path = 'images/test.jpg'
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image file not found at path: {image_path}")

image = cv2.resize(image, (150, 150))  # Same size used during training
image = image / 255.0  # Normalize (0 to 1)
image = np.expand_dims(image, axis=0)  # Add batch dimension

# Step 3: Make prediction
prediction = model.predict(image)

# Step 4: Get class label
class_names = os.listdir('dataset/train')

predicted_index = np.argmax(prediction)
predicted_label = class_names[predicted_index]

# Step 5: Show result
print(f"🧠 I think this image is: {predicted_label}")
