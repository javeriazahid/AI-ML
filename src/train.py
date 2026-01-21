import os
import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from data_loader import load_data
from preprocess import preprocess_batch
from feautures import extract_features

# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, 'Training')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.pk1')
IMG_SIZE = 150

def train_and_compare_models():
    print("Loading training data...")
    X_raw, y = load_data(TRAIN_DIR)
    
    print(f"Loaded {len(X_raw)} images.")
    
    print("Preprocessing images...")
    X_processed = preprocess_batch(X_raw, img_size=IMG_SIZE)
    
    print("Extracting features...")
    X_features = extract_features(X_processed)
    
    # Split data for validation to compare models fairly
    print("Splitting data for model comparison (80% train, 20% validation)...")
    X_train, X_val, y_train, y_val = train_test_split(X_features, y, test_size=0.2, random_state=42)
    
    # Define models to compare
    models = {
        "SVM (Linear)": SVC(kernel='linear', random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
    }
    
    results = {}
    best_acc = 0
    best_model_name = ""
    best_model_instance = None
    
    print("\nTraining and Comparing Models...")
    print("=" * 60)
    print(f"{'Model Name':<25} | {'Validation Accuracy':<20}")
    print("-" * 60)
    
    for name, model in models.items():
        # Train on the split training set
        model.fit(X_train, y_train)
        
        # Evaluate on validation set
        y_pred = model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        results[name] = acc
        
        print(f"{name:<25} | {acc * 100:.2f}%")
        
        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model_instance = models[name] # Keep the model configuration
            
    print("-" * 60)
    print(f"\nBest Performing Model: {best_model_name} with {best_acc * 100:.2f}% accuracy")
    
    print(f"\nRetraining {best_model_name} on the FULL dataset for final production...")
    # Retrain the best model type on the entire dataset (X_features, y)
    best_model_instance.fit(X_features, y)
    
    print("Saving best model...")
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    with open(BEST_MODEL_PATH, 'wb') as f:
        pickle.dump(best_model_instance, f)
        
    print(f"Best model saved to {BEST_MODEL_PATH}")

if __name__ == "__main__":
    train_and_compare_models()
