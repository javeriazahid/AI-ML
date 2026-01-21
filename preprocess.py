import cv2
import numpy as np

def preprocess_image(image, img_size=150):
    """
    Resizes and normalizes the image.
    
    Args:
        image (numpy.ndarray): Input image.
        img_size (int): Target size for resizing (img_size x img_size).
        
    Returns:
        processed_image (numpy.ndarray): Preprocessed image.
    """
    try:
        # Resize image
        resized_arr = cv2.resize(image, (img_size, img_size))
        # Normalize pixel values to be between 0 and 1
        normalized_arr = resized_arr / 255.0
        return normalized_arr
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return None

def preprocess_batch(images, img_size=150):
    """
    Preprocesses a list of images.
    """
    processed_data = []
    for img in images:
        processed_img = preprocess_image(img, img_size)
        if processed_img is not None:
            processed_data.append(processed_img)
    return np.array(processed_data)
