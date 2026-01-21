import os
import cv2
import pickle
import numpy as np
from preprocess import preprocess_image
from feautures import extract_features

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'best_model.pk1')
IMG_SIZE = 150
CATEGORIES = ['glioma', 'meningioma', 'notumor', 'pituitary']

def predict_single_image(image_path):
    """
    Loads an image, processes it, and predicts the class using the trained model.
    """
    if not os.path.exists(image_path):
        print(f"Error: The image '{image_path}' does not exist.")
        return

    # Load the model
    if not os.path.exists(MODEL_PATH):
        print("Error: Model file not found. Please run train.py first.")
        return
    
    # print(f"Loading model...") 
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)

    # Load and preprocess image
    # print(f"Processing image...")
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print("Error: Could not read image. Please check the file format.")
        return

    # Preprocess (Resize & Normalize)
    processed_img = preprocess_image(img, img_size=IMG_SIZE)
    if processed_img is None:
        print("Error in preprocessing.")
        return

    # Reshape for the model: Model expects an array of images
    # We create a 'batch' of 1 image
    input_batch = np.array([processed_img])
    
    # Extract features (Flatten)
    features = extract_features(input_batch)

    # Predict
    prediction_index = model.predict(features)[0]
    predicted_class = CATEGORIES[prediction_index]
    
    print("\n" + "="*30)
    print(f"RESULT: {predicted_class.upper()}")
    print("="*30)
    
    # Get probability/confidence if the model supports it
    try:
        probabilities = model.predict_proba(features)[0]
        confidence = probabilities[prediction_index] * 100
        print(f"Confidence: {confidence:.2f}%")
        print("-" * 20)
        print("Probabilities per class:")
        for cat, prob in zip(CATEGORIES, probabilities):
            print(f"  {cat:<12}: {prob*100:.2f}%")
    except AttributeError:
        pass
    print("="*30 + "\n")

if __name__ == "__main__":
    import sys
    
    # 1. If an image path is provided via command line
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        predict_single_image(img_path)
        
    # 2. Otherwise provided an interactive demo
    else:
        print("No image path provided.")
        choice = input("Do you want to test a random image from the Testing folder? (y/n): ").strip().lower()
        
        if choice == 'y':
            import random
            testing_dir = os.path.join(BASE_DIR, 'Testing')
            if os.path.exists(testing_dir):
                # Pick a random category
                random_category = random.choice(CATEGORIES)
                cat_path = os.path.join(testing_dir, random_category)
                # Pick a random image
                if os.path.exists(cat_path) and len(os.listdir(cat_path)) > 0:
                    random_image = random.choice(os.listdir(cat_path))
                    full_path = os.path.join(cat_path, random_image)
                    
                    print(f"\nSelecting random image from: {random_category}")
                    print(f"Image Path: {full_path}")
                    predict_single_image(full_path)
                else:
                    print(f"No images found in {random_category}")
        else:
            path = input("Please enter the full path to your image file: ").strip()
            # Remove quotes if the user pasted them
            path = path.replace('"', '').replace("'", "")
            predict_single_image(path)
