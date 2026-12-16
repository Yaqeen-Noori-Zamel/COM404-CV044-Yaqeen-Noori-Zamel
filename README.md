# Concrete Crack Detection for Building Inspection

## 1. Project Description
This project aims to detect cracks in concrete surfaces using image processing and machine learning techniques.

The system classifies concrete images into two classes:
- Cracked
- Intact

## 2. Dataset and Source
Dataset: Concrete Crack Images for Classification.

Source:
https://data.mendeley.com/datasets/5y9wdsg2zt/2

The project uses 4,000 images per class.

## 3. Method
The following techniques are used:
- Canny Edge Detection
- Histogram of Oriented Gradients (HOG)
- Linear Support Vector Machine (SVM)
- Random Forest Classifier

## 4. Testing
The models are tested under three conditions:
- Clean images
- Blurred images
- Noisy images

## 5. Results
The project evaluates model performance using:
- Accuracy
- Precision
- Recall
- ROC Curve

Robustness results are saved in robustness_results.csv.

The ROC curve is saved in roc_curve.png.

## 6. How to Run
1. Install the required Python libraries.
2. Download the dataset from the link above.
3. Run the following command:

python  "zain fail.py"

## 7. Project Files
- zain fail.py: Main project code.
- robustness_results.csv: Robustness evaluation results.
- roc_curve.png: ROC curve visualization.
- CV-044_Project_Report_Final.pdf: Final project report.
