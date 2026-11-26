# Image Classification Using Pretrained Model
# Model: MobileNetV2
# Developed using Python and TensorFlow

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

from tensorflow.keras.preprocessing import image

import os

# Load the pretrained MobileNetV2 model
print("Loading the pretrained model...")

model = MobileNetV2(weights="imagenet")

print("Model loaded successfully!")


# Function to classify an image
def classify_image(image_path):

    # Check whether the image exists
    if not os.path.exists(image_path):
        print("Image not found:", image_path)
        return

    # Load and resize the image
    img = image.load_img(
        image_path,
        target_size=(224, 224)
    )

    # Convert image into an array
    img_array = image.img_to_array(img)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Preprocess the image
    img_array = preprocess_input(img_array)

    # Predict the image category
    predictions = model.predict(img_array, verbose=0)

    # Get the top 3 predicted labels
    results = decode_predictions(predictions, top=3)[0]

    # Display image
    plt.imshow(img)
    plt.axis("off")
    plt.title("Image Classification Result")
    plt.show()

    # Display predictions
    print("\nImage:", image_path)
    print("Predicted Labels:")

    for _, label, score in results:

        print(
            label.replace("_", " "),
            "-",
            round(float(score) * 100, 2),
            "%"
        )


# Main program
if __name__ == "__main__":

    print("\n===== IMAGE CLASSIFICATION SYSTEM =====")

    # Sample image paths
    image_folder = "sample_images"

    sample_images = [
        "cat.jpg",
        "dog.jpg",
        "car.jpg"
    ]

    # Classify each sample image
    for img_name in sample_images:

        img_path = os.path.join(image_folder, img_name)

        classify_image(img_path)

    print("\nImage classification completed!")