# ApherAI Pro

<p align="center">
  <strong>An End-to-End Machine Learning and Explainable AI Platform for Tabular Classification</strong>
</p>

<p align="center">
  <a href="https://youtu.be/VXaMLW4Cy5o?si=Rx-cTU2fTTihzjDn">
    <img src="https://img.shields.io/badge/Watch-Demo-red?style=for-the-badge&logo=youtube">
  </a>
  <a href="APPLICATION_DOWNLOAD_LINK">
    <img src="https://img.shields.io/badge/Download-Application-blue?style=for-the-badge&logo=windows">
  </a>
  <a href="docs/ApherAI-Project-Report.pdf">
    <img src="https://img.shields.io/badge/Read-Project_Report-green?style=for-the-badge&logo=adobeacrobatreader">
  </a>
</p>

---

## About ApherAI Pro

**ApherAI Pro** is an end-to-end machine learning and Explainable AI platform designed to simplify the complete workflow of tabular classification projects.

The platform allows users to upload a dataset, validate its structure, prepare the data, configure training settings, compare multiple machine learning models, evaluate results, test new samples, generate model explanations, and export a complete workflow report.

The system was originally developed using a clinical case study focused on predicting stem cell mobilization and apheresis outcomes. However, the final platform is designed as a general-purpose classification workflow and can be used with other tabular datasets.

> ApherAI Pro is a research-oriented machine learning platform and is not a certified medical diagnostic product.

---

## Project Background

The project was developed in two main phases.

### Phase I — Machine Learning Study

The first phase investigated whether machine learning could predict stem cell mobilization outcomes using real clinical data.

The dataset contained:

- 989 patient records
- 44 clinical and laboratory features
- Binary target:
  - `1` = Successful mobilization
  - `0` = Failed mobilization
- Original class distribution:
  - 786 success cases
  - 203 failure cases

Eleven supervised machine learning models were evaluated using stratified 5-fold cross-validation.

The best model was **CatBoost**, achieving:

| Metric | Result |
|---|---:|
| Accuracy | 0.93 |
| Precision | 0.94 |
| Recall | 0.97 |
| F1-score | 0.95 |

The study demonstrated that machine learning could identify meaningful predictive patterns in the dataset. However, the original workflow depended on separate scripts, notebooks, and manual preprocessing steps.

### Phase II — ApherAI Pro Platform

The second phase transformed the manual machine learning workflow into a complete software platform.

ApherAI Pro integrates the entire process into one guided environment, reducing repetitive work and improving reproducibility, usability, and explainability.

---

## Main Features

- Upload CSV and Excel datasets
- Automatic dataset validation
- Numerical and categorical feature detection
- Missing-value analysis and imputation
- Outlier detection and handling
- Feature selection and ranking
- Class imbalance handling
- Multiple model-training modes
- Hyperparameter optimization
- Comparison of eleven machine learning models
- Performance evaluation and error analysis
- Prediction on new datasets
- Explainable AI using PIA, SHAP, LIME, and DiCE
- Automatic workflow tracking
- Downloadable PDF report generation
- Desktop application packaged using Electron

---

## Complete Workflow

ApherAI Pro provides an eight-step guided workflow:

```text
1. Uploading
       ↓
2. Validation
       ↓
3. Data Preparation
       ↓
4. Training Setup
       ↓
5. Optimization & Training
       ↓
6. Results & Test
       ↓
7. Explain Models
       ↓
8. Workflow Review
```

### 1. Uploading

Users upload a tabular dataset in CSV or Excel format.

### 2. Validation

The platform checks:

- File structure
- Column types
- Missing values
- Duplicate rows
- Invalid values
- Target-column compatibility

### 3. Data Preparation

Users can configure:

- Missing-value imputation
- Numerical and categorical preprocessing
- Outlier handling
- Feature inclusion and exclusion

### 4. Training Setup

Users select:

- Target column
- Input features
- Training mode
- Machine learning models
- Feature-selection method
- Class-balancing strategy
- Evaluation metric

### 5. Optimization and Training

The system supports:

- Default model training
- Grid Search
- Random Search
- Fast, balanced, and deep optimization presets

### 6. Results and Test

The results page displays:

- Accuracy
- Precision
- Recall
- F1-score
- AUC
- Confusion matrix
- Error analysis
- Overfitting analysis
- Model comparison
- Prediction on new data

### 7. Explain Models

ApherAI Pro integrates four Explainable AI methods:

- **PIA** — Permutation Importance Analysis
- **SHAP** — Global and local feature-effect explanations
- **LIME** — Local explanation for individual predictions
- **DiCE** — Counterfactual explanations showing possible feature changes

### 8. Workflow Review

The complete workflow is summarized in a timeline containing:

- Dataset information
- Preprocessing decisions
- Training configuration
- Model results
- Explainability outputs
- Exportable PDF report

---

## Supported Machine Learning Models

ApherAI Pro supports eleven supervised classifiers:

### Linear and Probabilistic

- Logistic Regression
- Naive Bayes

### Distance-Based and Tree-Based

- K-Nearest Neighbors
- Support Vector Machine
- Decision Tree

### Neural Network

- Multi-Layer Perceptron

### Ensemble and Gradient Boosting

- Random Forest
- AdaBoost
- XGBoost
- LightGBM
- CatBoost

---

## Data Preparation Options

### Missing-Value Handling

The platform supports configurable strategies such as:

- Mean imputation
- Median imputation
- Most-frequent imputation
- Model-based imputation

### Class Balancing

Supported methods include:

- Random Oversampling
- Random Undersampling
- SMOTE
- ADASYN

Balancing is applied only to the training data to reduce the risk of data leakage.

### Feature Ranking

The platform supports:

- ANOVA
- Chi-Square
- Mutual Information
- Kruskal-Wallis
- MRMR
- Automatic feature selection
- Manual feature selection

---

## Explainable AI

### Permutation Importance Analysis

Measures how much model performance decreases when a feature is randomly shuffled.

### SHAP

Provides global and local explanations based on Shapley values and shows how each feature influences model predictions.

### LIME

Explains individual predictions by creating a simple local model around the selected sample.

### DiCE

Generates counterfactual examples showing how selected feature values could be changed to produce a different model prediction.

These explanations are intended to improve transparency and research analysis and should not be interpreted as medical recommendations.

---

## Technology Stack

### Frontend

- React 18
- Vite
- JavaScript
- Electron
- Axios

### Backend

- Python
- Django
- Django REST Framework

### Machine Learning

- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Imbalanced-learn
- Pandas
- NumPy
- SciPy

### Explainable AI

- SHAP
- LIME
- DiCE
- Permutation Importance

### Reporting and Packaging

- ReportLab
- PyInstaller
- Electron Builder

---

## System Architecture

```text
ApherAI Pro Desktop Application
│
├── React / Electron Frontend
│
├── REST API Communication
│
└── Django Backend
    │
    ├── Dataset Validation
    ├── Data Preparation
    ├── Feature Selection
    ├── Model Training
    ├── Hyperparameter Optimization
    ├── Model Evaluation
    ├── Prediction
    ├── Explainable AI
    └── PDF Report Generation
```

---

## Project Structure

```text
ApherAI-Pro/
│
├── README.md
│
├── LICENSE
│
├── docs/
│   └── ApherAI-Project-Report.pdf
│
├── images/
│   ├── project-cover.png
│   ├── workflow.png
│   ├── upload-page.png
│   ├── validation-page.png
│   ├── training-page.png
│   ├── results-page.png
│   ├── shap-page.png
│   ├── lime-page.png
│   └── dice-page.png
│
├── ApherAI-Frontend/
│   └── React and Electron source code
│
└── ApherAI_Backend/
    └── Django REST backend source code
```

---

## Demo

Watch the full project demonstration:

[![ApherAI Pro Demo](images/video-thumbnail.png)](https://youtu.be/VXaMLW4Cy5o?si=Rx-cTU2fTTihzjDn)

The video demonstrates:

- Dataset uploading and validation
- Data preparation
- Feature and model selection
- Model training
- Result comparison
- New-data testing
- SHAP, LIME, PIA, and DiCE explanations
- PDF report generation

---

## Download the Application

The packaged desktop version of ApherAI Pro can be downloaded from the link below:

### [Download ApherAI Pro](APPLICATION_DOWNLOAD_LINK)

The desktop package includes:

- Electron frontend
- Packaged Django backend
- Required machine learning libraries
- Local application workflow

> Windows may display a security warning because the application is not distributed using a commercial code-signing certificate.

---

## Project Report

The complete graduation project report includes:

- Clinical and research background
- Related work
- Phase I machine learning study
- Dataset and preprocessing methodology
- Model comparison and evaluation
- Software requirements
- System architecture
- Implementation details
- Explainable AI methods
- Testing and validation
- Results and future improvements

### [Read the Full Project Report](docs/ApherAI-Project-Report.pdf)

---

## Results

The initial machine learning study showed that ensemble and gradient-boosting models performed strongly on the clinical dataset.

CatBoost achieved the strongest Phase I performance:

```text
Accuracy: 0.93
Precision: 0.94
Recall: 0.97
F1-score: 0.95
```

In the final platform, the complete workflow was successfully executed from dataset upload to model explanation and report generation.

---

## Future Improvements

- Database integration and workflow history
- Regression support
- Bayesian hyperparameter optimization
- Additional explainability methods
- External dataset validation
- Automated model recommendation
- Multi-source data support
- User accounts and project management
- Cloud and collaborative deployment
- More comprehensive automated testing

---

## Project Team

- Abdulmajeed Fathi Alremali
- Mert Özdemir
- Yaren Dinç
- Bekir Berk Yıldırım

### Advisor

- Doç. Dr. Hilal Arslan

### Academic Information

- **University:** Ankara Yıldırım Beyazıt University
- **Faculty:** Engineering and Natural Sciences
- **Department:** Software Engineering
- **Project:** Graduation Project II
- **Year:** 2026

---

## Disclaimer

ApherAI Pro is a research-oriented workflow automation prototype.

It is not a certified medical device and should not be used independently for clinical diagnosis, treatment decisions, or patient management.

---

## License

This project was developed for academic and research purposes.
