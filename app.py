
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Titanic Survival Prediction")
st.write(
    "An interactive Data Science application for "
    "exploratory data analysis and machine learning."
)

st.markdown("---")

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("data/titanic.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset not found. Please place titanic.csv inside the data folder.")
    st.stop()
except Exception as error:
    st.error(f"Error loading dataset: {error}")
    st.stop()

# --------------------------------------------------
# 3. DATA PREPROCESSING
# --------------------------------------------------

original_rows = len(df)
duplicate_count = df.duplicated().sum()

df = df.drop_duplicates().copy()

# Select relevant columns
features = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked"
]

target = "survived"

df = df[features + [target]].copy()

X = df[features]
y = df[target].astype(int)

numeric_features = [
    "pclass",
    "age",
    "sibsp",
    "parch",
    "fare"
]

categorical_features = [
    "sex",
    "embarked"
]

# --------------------------------------------------
# 4. DATASET INFORMATION
# --------------------------------------------------

st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Passengers", len(df))
col2.metric("Total Features", len(features))
col3.metric("Missing Values", int(df.isnull().sum().sum()))

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

st.subheader("Dataset Dimensions")
st.write(f"Rows: {df.shape[0]}")
st.write(f"Columns: {df.shape[1]}")

st.subheader("Data Types")
st.dataframe(
    df.dtypes.astype(str).reset_index().rename(
        columns={"index": "Column", 0: "Data Type"}
    ),
    use_container_width=True
)

st.subheader("Statistical Summary")
st.dataframe(df.describe(), use_container_width=True)

st.subheader("Missing Values")
missing = df.isnull().sum().reset_index()
missing.columns = ["Column", "Missing Values"]
st.dataframe(missing, use_container_width=True)

st.write(f"Duplicate records removed: {duplicate_count}")

# --------------------------------------------------
# 5. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

st.markdown("---")
st.header("2. Exploratory Data Analysis")

# Age Distribution
st.subheader("A. Passenger Age Distribution")

fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(
    df["age"].dropna(),
    bins=30,
    kde=True,
    ax=ax
)
ax.set_title("Distribution of Passenger Ages")
ax.set_xlabel("Age")
ax.set_ylabel("Number of Passengers")
st.pyplot(fig)
plt.close(fig)

st.write(
    "This visualization shows the distribution of passenger ages. "
    "It helps identify the most common age groups and understand "
    "the age variation among passengers."
)

# Fare Distribution
st.subheader("B. Passenger Fare Distribution")

fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(
    df["fare"].dropna(),
    bins=30,
    kde=True,
    ax=ax
)
ax.set_title("Distribution of Passenger Fares")
ax.set_xlabel("Fare")
ax.set_ylabel("Number of Passengers")
st.pyplot(fig)
plt.close(fig)

st.write(
    "The fare distribution shows how much passengers paid for their tickets. "
    "Most passengers paid relatively lower fares, while a smaller number "
    "paid higher fares."
)

# Survival by Gender
st.subheader("C. Survival Rate by Gender")

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(
    data=df,
    x="sex",
    y="survived",
    errorbar=None,
    ax=ax
)
ax.set_title("Survival Rate by Gender")
ax.set_xlabel("Gender")
ax.set_ylabel("Survival Rate")
st.pyplot(fig)
plt.close(fig)

st.write(
    "This chart compares survival rates between male and female passengers. "
    "It generally shows that female passengers had a higher survival rate "
    "than male passengers."
)

# Survival by Passenger Class
st.subheader("D. Survival Rate by Passenger Class")

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(
    data=df,
    x="pclass",
    y="survived",
    errorbar=None,
    ax=ax
)
ax.set_title("Survival Rate by Passenger Class")
ax.set_xlabel("Passenger Class")
ax.set_ylabel("Survival Rate")
ax.set_xticklabels(["First Class", "Second Class", "Third Class"])
st.pyplot(fig)
plt.close(fig)

st.write(
    "This visualization compares survival rates across passenger classes. "
    "First-class passengers generally had higher survival rates, "
    "while third-class passengers had lower survival rates."
)

# --------------------------------------------------
# 6. PREPROCESSING AND MODEL DEVELOPMENT
# --------------------------------------------------

st.markdown("---")
st.header("3. Machine Learning Model")

st.subheader("Data Preprocessing")

st.write("""
The following preprocessing techniques are applied:

1. Missing numerical values are replaced with the median.
2. Missing categorical values are replaced with the most frequent value.
3. Categorical variables are converted using One-Hot Encoding.
4. Numerical features are scaled using StandardScaler.
5. Feature selection is performed using SelectFromModel.
6. The dataset is divided into training and testing sets.
""")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Feature selection
feature_selector = SelectFromModel(
    RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ),
    threshold="median"
)

# Final Random Forest model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("feature_selection", feature_selector),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced"
    ))
])

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# --------------------------------------------------
# 7. MODEL EVALUATION
# --------------------------------------------------

st.subheader("Model Performance")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Precision", f"{precision * 100:.2f}%")
col3.metric("Recall", f"{recall * 100:.2f}%")
col4.metric("F1-Score", f"{f1 * 100:.2f}%")

st.write("### Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Survived", "Survived"],
    yticklabels=["Not Survived", "Survived"],
    ax=ax
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
st.pyplot(fig)
plt.close(fig)

st.write("### Classification Report")

report = classification_report(
    y_test,
    y_pred,
    target_names=["Not Survived", "Survived"],
    output_dict=True,
    zero_division=0
)

st.dataframe(pd.DataFrame(report).transpose())

st.write("""
**Model Evaluation Interpretation:**

- Accuracy measures the overall percentage of correct predictions.
- Precision measures how many predicted survivors actually survived.
- Recall measures how many actual survivors were correctly identified.
- F1-score is the harmonic mean of precision and recall.

The confusion matrix displays correct and incorrect predictions for both
survival classes.
""")

# --------------------------------------------------
# 8. FEATURE SELECTION INFORMATION
# --------------------------------------------------

st.subheader("Selected Features")

feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

selected_mask = model.named_steps[
    "feature_selection"
].get_support()

selected_features = feature_names[selected_mask]

st.write("Features selected by the feature selection technique:")
st.write(list(selected_features))

st.write(
    "SelectFromModel uses feature importance from a Random Forest "
    "to select relevant features. Features with importance at or above "
    "the median importance threshold are retained."
)

# --------------------------------------------------
# 9. INTERACTIVE SURVIVAL PREDICTION
# --------------------------------------------------

st.markdown("---")
st.header("4. Passenger Survival Prediction")

st.write(
    "Enter passenger details below to predict the survival category."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        passenger_class = st.selectbox(
            "Passenger Class",
            [1, 2, 3]
        )

        gender = st.selectbox(
            "Gender",
            ["male", "female"]
        )

        age = st.number_input(
            "Age",
            min_value=0.0,
            max_value=100.0,
            value=25.0
        )

        siblings = st.number_input(
            "Number of Siblings/Spouses",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:
        parents = st.number_input(
            "Number of Parents/Children",
            min_value=0,
            max_value=10,
            value=0
        )

        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            max_value=600.0,
            value=30.0
        )

        embarked = st.selectbox(
            "Port of Embarkation",
            ["S", "C", "Q"]
        )

    submitted = st.form_submit_button(
        "Predict Survival"
    )

if submitted:

    passenger = pd.DataFrame([{
        "pclass": passenger_class,
        "sex": gender,
        "age": age,
        "sibsp": siblings,
        "parch": parents,
        "fare": fare,
        "embarked": embarked
    }])

    prediction = model.predict(passenger)[0]
    probability = model.predict_proba(passenger)[0][1]

    if prediction == 1:
        st.success("Prediction: Passenger is likely to survive.")
    else:
        st.error("Prediction: Passenger is likely not to survive.")

    st.write(
        f"Estimated survival probability: {probability * 100:.2f}%"
    )

# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.markdown("---")

st.write(
    "Titanic Survival Prediction | Data Science Practical Project"
)

st.caption("Developed using Python, Pandas, Seaborn, Scikit-learn and Streamlit.")
