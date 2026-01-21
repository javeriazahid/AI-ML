import numpy as np

def extract_features(images):
    """
    Flattens the images to create a feature vector for each image.
    
    Args:
        images (numpy.ndarray): Array of preprocessed images of shape (n_samples, height, width).
        
    Returns:
        features (numpy.ndarray): Flattened features of shape (n_samples, height*width).
    """
    # Flatten the images
    # images.shape is (n_samples, height, width)
    # create a 2D array where each row is a flattened image
    n_samples = images.shape[0]
    features = images.reshape(n_samples, -1)
    return features
