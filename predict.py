import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# Define your class_indices and reverse mapping
class_indices = {
    'ripe_banana': 0,
    'ripe_grape': 1,
    'ripe_mango': 2,
    'ripe_orange': 3,
    'ripe_pineapple': 4,
    'ripe_pomegranate': 5,
    'unripe_banana': 6,
    'unripe_grape': 7,
    'unripe_mango': 8,
    'unripe_orange': 9,
    'unripe_pineapple': 10,
    'unripe_pomegranate': 11
}
index_to_class = {v: k for k, v in class_indices.items()}

# Load your trained model
model = load_model('mobilenetv2_fine_tuned_classifier_with_class_weights.keras')

# Preprocess image
def preprocess_image(img_path):
    img = load_img(img_path, target_size=(224, 224))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array, img

# Predict function
def predict_image(img_path):
    img_array, img = preprocess_image(img_path)
    preds = model.predict(img_array)
    predicted_class_index = np.argmax(preds[0])  # Get predicted class index
    confidence = preds[0][predicted_class_index]
    predicted_class_name = index_to_class[predicted_class_index]

    plt.imshow(img)
    plt.title(f"Prediction: {predicted_class_name} ({confidence:.2f})")
    plt.axis('off')
    plt.show()

    print(f"Predicted Class: {predicted_class_name}")
    print(f"Confidence: {confidence:.4f}")

# Example usage:
test_image_path = 'test17.jpeg'
predict_image(test_image_path)
