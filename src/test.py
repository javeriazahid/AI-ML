import os
import pickle
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from data_loader import load_data
from preprocess import preprocess_batch
from feautures import extract_features

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DIR = os.path.join(BASE_DIR, 'Testing')
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'best_model.pk1')
IMG_SIZE = 150
CATEGORIES = ['glioma', 'meningioma', 'notumor', 'pituitary']

def test_model():
    print("Loading test data...")
    X_test_raw, y_test = load_data(TEST_DIR, categories=CATEGORIES)
    
    print(f"Loaded {len(X_test_raw)} testing images.")
    
    print("Preprocessing images...")
    X_test_processed = preprocess_batch(X_test_raw, img_size=IMG_SIZE)
    
    print("Extracting features...")
    X_test_features = extract_features(X_test_processed)
    
    print("Loading model...")
    if not os.path.exists(MODEL_PATH):
        print("Model file not found. Please run train.py first.")
        return

    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
        
    print("Predicting...")
    y_pred = model.predict(X_test_features)
    
    print("\nModel Evaluation:")
    print("-" * 30)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CATEGORIES))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    test_model()
