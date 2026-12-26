
# Titanic Survival Prediction

## Project Overview

This project uses Python and Machine Learning to analyze Titanic passenger data and predict passenger survival.

It includes Exploratory Data Analysis (EDA), data preprocessing, feature selection, Random Forest classification, model evaluation, and an interactive Streamlit application.

## Academic Information

- **University:** SZABIST
- **Faculty:** Dr. Ali Orangzed
- **Student Name:** Abdul Majid
- **Course:** Data Science
- **Project Type:** Practical Project Assignment

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

## Project Structure

```text
Titanic-Survival-Prediction-Project/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── titanic.csv
│
└── screenshots/
```

## Features

- Dataset exploration and statistical analysis
- Missing value handling
- Duplicate record removal
- Categorical encoding
- Numerical feature scaling
- Feature selection
- Random Forest classification
- Accuracy, Precision, Recall and F1-score
- Confusion Matrix
- Interactive passenger survival prediction
- Data visualization and analytics dashboard

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Majid-Razzaq/Titanic-Survival-Prediction-Project.git
```

### 2. Navigate to the Project Directory

```bash
cd Titanic-Survival-Prediction-Project
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

## Dataset

The project uses the Titanic passenger dataset, containing passenger information and survival outcomes.

**Dataset Source:**

https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv

## Machine Learning

Random Forest Classifier is used for passenger survival prediction.

The dataset is divided into:

- 80% Training Data
- 20% Testing Data

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Feature selection is performed using SelectFromModel.

## Application Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:**

https://titanic-survival-data.streamlit.app/

## Author

**Abdul Majid**

**University:** SZABIST  
**Faculty:** Dr. Ali Orangzed  
**Course:** Data Science

---
