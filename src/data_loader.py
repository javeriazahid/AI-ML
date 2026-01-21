import os
import cv2
import numpy as np

def load_data(data_dir, categories=['glioma', 'meningioma', 'notumor', 'pituitary']):
    """
    Loads images and labels from the specified directory.
    
    Args:
        data_dir (str): Path to the dataset directory (e.g., 'Training' or 'Testing').
        categories (list): List of class names.
        
    Returns:
        images (list): List of loaded images.
        labels (list): List of corresponding labels.
    """
    data = []
    labels = []
    
    for category in categories:
        path = os.path.join(data_dir, category)
        class_num = categories.index(category)
        
        if not os.path.exists(path):
            print(f"Warning: Directory {path} does not exist.")
            continue
            
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                # Read image in grayscale
                img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img_array is not None:
                    data.append(img_array)
                    labels.append(class_num)
            except Exception as e:
                print(f"Error loading {img_name}: {e}")
                
    return data, np.array(labels)
