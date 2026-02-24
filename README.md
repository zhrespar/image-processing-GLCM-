GLCM-Based Texture Classification (4-Angle Comparative Analysis)
=================================================================

OVERVIEW
--------
This project implements a texture classification system using 
Gray-Level Co-occurrence Matrix (GLCM) feature extraction and 
machine learning models.

The study analyzes texture images from four classes:
- Fabric
- Paper
- Stone
- Wood

GLCM features are extracted at four different orientations 
(0°, 45°, 90°, 135°) to evaluate how directional texture 
information affects classification performance.

Best result:
Accuracy: 88.23%
Kappa: 0.8422


PROJECT OBJECTIVES
------------------
- Extract statistical texture features using GLCM
- Compare performance across four directional angles
- Generate structured datasets (CSV and ARFF)
- Train and evaluate multiple machine learning models
- Analyze results using Accuracy, Kappa, F1-score and Confusion Matrix


METHODOLOGY
-----------

1) Preprocessing
- Images converted to grayscale
- GLCM computed with distance = 1
- Four angles analyzed:
  0°   (horizontal)
  45°
  90°  (vertical)
  135°

2) Feature Extraction

For each image, the following features were extracted:
- Contrast (mean, std)
- Dissimilarity (mean, std)
- Homogeneity (mean, std)
- ASM (mean, std)
- Energy (mean, std)
- Correlation (mean, std)

Total: 12 features per image


DATASET
-------
- Total images: 87
- 4 texture classes
- Balanced distribution

Output files:
- features.csv
- features.arff (for WEKA)


MODELS EVALUATED
----------------
The following classifiers were tested:

- Random Forest
- REP Tree
- J48
- IBk (kNN)

Best overall model:
REP Tree
Accuracy: 88.23%
Kappa: 0.8422


RESULTS (Angle Comparison)
---------------------------

Angle   | Best Model     | Accuracy
-------------------------------------
0°      | RandomForest   | 84.70%
45°     | REP Tree       | 88.23%
90°     | RandomForest   | 82.35%
135°    | REP Tree       | 87.05%

Observation:
45° and 135° orientations provided stronger discriminative power.
Homogeneity_std and Correlation_std were the most informative features.


PERFORMANCE METRICS
-------------------
- Accuracy
- Kappa Statistic
- Precision
- Recall
- F1-score
- Confusion Matrix

Kappa value above 0.80 indicates strong agreement beyond chance,
showing that the model performs significantly better than random guessing.


PROJECT STRUCTURE
-----------------
dataset/
    fabric/
    paper/
    stone/
    wood/

src/
    glcm_feature_extraction.py

outputs/
    features.csv
    features.arff

README.md


TECHNOLOGIES USED
-----------------
- Python 3.x
- NumPy
- scikit-image
- Pandas
- WEKA


KEY FINDINGS
------------
- GLCM is highly effective for classical texture classification.
- Decision tree-based models performed best for this dataset size.
- Directional texture information significantly affects performance.


FUTURE WORK
-----------
- Combine GLCM with LBP features
- Increase dataset size
- Compare with CNN-based deep learning models
- Perform feature selection in Python


AUTHOR
------
Zahra Esparghami
Computer Engineering Student
Focused on AI, Computer Vision & Applied Machine Learning
