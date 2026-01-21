# Brain Tumor Detection AI - Project Report

## 1. Project Overview
**Title:** Brain Tumor Detection using Machine Learning  
**Objective:** To develop an automated system capable of detecting and classifying brain tumors from MRI images. The system distinguishes between three types of tumors (Glioma, Meningioma, Pituitary) and healthy brains (No Tumor).

## 2. Dataset
The project utilizes a dataset of MRI brain scans organized into two main directories: `Training` and `Testing`.
- **Classes:**
  1.  **Glioma**
  2.  **Meningioma**
  3.  **No Tumor** (Healthy)
  4.  **Pituitary**
- **Image Format:** JPG images of varying sizes.

## 3. Methodology

### 3.1 Data Preprocessing
Before feeding images into the machine learning models, raw MRI scans undergo the following transformations:
1.  **Grayscale Conversion:** Images are converted to grayscale to reduce computational complexity while retaining structural details.
2.  **Resizing:** All images are resized to a fixed dimension of **150x150 pixels** to ensure consistency.
3.  **Normalization:** Pixel values (0-255) are scaled to a range of **0 to 1** to improve model convergence.

### 3.2 Feature Extraction
- **Technique:** Flattening
- **Description:** The 2D image arrays (150x150) are flattened into 1D feature vectors (length 22,500). This simple feature extraction method allows standard machine learning algorithms to process the visual data.

### 3.3 Model Selection & Training
We implemented and compared four different machine learning algorithms to determine the best performer:
1.  **Support Vector Machine (SVM)** (Linear Kernel)
2.  **Random Forest Classifier** (100 estimators)
3.  **K-Nearest Neighbors (KNN)** (k=5)
4.  **Logistic Regression**

**Training Strategy:**
- The `Training` dataset was split: **80% for Training** and **20% for Validation**.
- Models were trained and evaluated on the validation set.
- The best-performing model was then **retrained on the full Training dataset** and saved for final testing.

## 4. Experimental Results

### 4.1 Model Comparison (Validation Phase)
During the model selection phase, the algorithms achieved the following accuracies on the validation set:

| Model Name | Accuracy |
| :--- | :--- |
| **Random Forest** | **92.74%** (Winner) |
| SVM (Linear) | 89.68% |
| Logistic Regression | 88.80% |
| KNN (k=5) | 85.39% |

### 4.2 Final Evaluation (Testing Phase)
The **Random Forest** model was selected as the best model and evaluated on the independent `Testing` dataset (1,311 images).

**Final Test Accuracy:** **93.36%**

**Classification Report Highlights:**
- **No Tumor:** Precision 0.98, Recall 1.00 (Perfect detection of healthy brains)
- **Glioma:** Precision 0.97, Recall 0.83
- **Meningioma:** Precision 0.85, Recall 0.91
- **Pituitary:** Precision 0.94, Recall 0.97

**Confusion Matrix:**
```
[[249  45   0   6]  <- Glioma (Most misclassifications here)
 [  7 279   8  12]  <- Meningioma
 [  0   0 405   0]  <- No Tumor (Perfectly classified)
 [  2   6   1 291]] <- Pituitary
```

## 5. Conclusion
The project successfully developed a Brain Tumor Detection system with high accuracy (**93.36%**). The **Random Forest** classifier proved to be the most robust algorithm for this task, significantly outperforming KNN and slightly edging out SVM and Logistic Regression.

The system is particularly reliable at identifying healthy patients (100% recall for 'No Tumor'), making it a safe tool for initial screening.

## 6. Future Scope
- **Deep Learning:** Implementing Convolutional Neural Networks (CNNs) could potentially improve accuracy further, especially for distinguishing between tumor types (Glioma vs. Meningioma).
- **Data Augmentation:** Techniques like rotation and flipping could be used to increase the training dataset size and reduce overfitting.
- **UI Development/Deployment:** Creating a web interface (using Streamlit or Flask) to allow doctors to upload images easily.
