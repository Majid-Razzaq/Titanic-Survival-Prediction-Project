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
    classification_report,
    roc_curve,
    auc
)

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Titanic Analytics",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* Global */
#MainMenu, footer {
    visibility: hidden;
}

/* Keep the header so the sidebar can be reopened */
header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"] {
    display: none;
}

[data-testid="stExpandSidebarButton"] *,
[data-testid="stSidebarCollapsedControl"] * {
    color: #172033;
}

.stApp {
    background-color: #F5F7FB;
    color: #172033;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    max-width: 1500px;
    padding: 2rem 3rem 3rem 3rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263244;
}

section[data-testid="stSidebar"] > div {
    padding: 1.5rem 1rem;
}

section[data-testid="stSidebar"] * {
    color: #E5E7EB;
}

.sidebar-brand {
    padding: 10px 8px 28px 8px;
    border-bottom: 1px solid #374151;
    margin-bottom: 25px;
}

.sidebar-brand h2 {
    color: #FFFFFF;
    font-size: 21px;
    font-weight: 700;
    margin: 0;
}

.sidebar-brand p {
    color: #9CA3AF;
    font-size: 12px;
    margin-top: 7px;
}

/* Navigation */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 8px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border-radius: 8px;
    padding: 11px 13px;
    transition: all 0.2s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #263244;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #263B60;
    border: 1px solid #355B91;
}

/* Main headings */
.page-heading {
    font-size: 29px;
    font-weight: 750;
    color: #172033;
    letter-spacing: -0.8px;
    margin-bottom: 5px;
}

.page-subheading {
    color: #748094;
    font-size: 14px;
    margin-bottom: 28px;
}

.section-heading {
    font-size: 18px;
    font-weight: 700;
    color: #172033;
    margin: 25px 0 14px 0;
}

.eyebrow {
    color: #64748B;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 8px;
}

/* KPI cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 12px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E7EBF2;
    border-radius: 12px;
    padding: 19px 20px;
    min-height: 118px;
    box-shadow: 0 2px 7px rgba(15, 23, 42, 0.025);
}

.metric-label {
    color: #778398;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 12px;
}

.metric-value {
    font-size: 27px;
    font-weight: 750;
    color: #172033;
    letter-spacing: -0.6px;
}

.metric-description {
    color: #8490A3;
    font-size: 11px;
    margin-top: 7px;
}

/* Content panels */
.content-panel {
    background: #FFFFFF;
    border: 1px solid #E7EBF2;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}

/* Hero */
.hero-panel {
    background: linear-gradient(115deg, #172A4A, #244B79);
    border-radius: 15px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero-panel h2 {
    color: #FFFFFF;
    font-size: 25px;
    font-weight: 750;
    margin-bottom: 8px;
}

.hero-panel p {
    color: #CBD9EB;
    font-size: 13px;
    margin: 0;
}

/* Insight boxes */
.insight-box {
    background: #EFF6FF;
    border-left: 3px solid #3B82F6;
    border-radius: 7px;
    padding: 14px 16px;
    color: #334155;
    font-size: 13px;
    line-height: 1.6;
    margin: 10px 0 20px 0;
}

/* Tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #E7EBF2;
    border-radius: 9px;
    overflow: hidden;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: #2455A4;
    color: white;
    border: 1px solid #2455A4;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 650;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #193F7E;
    border-color: #193F7E;
    color: white;
}

/* Inputs */
.stSelectbox > div > div,
.stNumberInput > div > div,
.stTextInput > div > div {
    border-radius: 8px;
}

/* Select labels */
.stSelectbox label,
.stNumberInput label,
.stTextInput label {
    color: #344054;
    font-weight: 600;
    font-size: 13px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
    border-bottom: 1px solid #E5EAF1;
}

.stTabs [data-baseweb="tab"] {
    color: #667085;
    font-weight: 600;
    padding: 12px 5px;
}

.stTabs [aria-selected="true"] {
    color: #2455A4;
}

/* Dividers */
hr {
    border-color: #E6EAF0;
}

/* Responsive */
@media (max-width: 768px) {
    .block-container {
        padding: 1.2rem 1rem 2rem 1rem;
    }

    .page-heading {
        font-size: 23px;
    }

    .metric-value {
        font-size: 23px;
    }

    .hero-panel {
        padding: 22px;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. DATA AND MODEL
# =========================================================

FEATURES = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
    "family_size",
    "is_alone"
]

NUMERIC_FEATURES = [
    "age",
    "sibsp",
    "parch",
    "fare",
    "family_size"
]

ORDINAL_FEATURES = [
    "pclass",
    "is_alone"
]

CATEGORICAL_FEATURES = [
    "sex",
    "embarked"
]

TARGET = "survived"


@st.cache_data
def load_dataset():

    data = pd.read_csv("data/titanic.csv")

    data.columns = data.columns.str.lower()

    original_count = len(data)
    duplicates = int(data.duplicated().sum())

    data = data.drop_duplicates().copy()

    data["family_size"] = data["sibsp"] + data["parch"] + 1
    data["is_alone"] = (data["family_size"] == 1).astype(int)

    data = data[FEATURES + [TARGET]].copy()

    data[TARGET] = data[TARGET].astype(int)

    return data, original_count, duplicates


@st.cache_resource
def train_model(data):

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="if_binary",
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERIC_FEATURES),
        ("ordinal", "passthrough", ORDINAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    selector = SelectFromModel(
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ),
        threshold="median"
    )

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=3,
        random_state=42
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("feature_selection", selector),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0)
    }

    matrix = confusion_matrix(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        target_names=["Not Survived", "Survived"],
        output_dict=True,
        zero_division=0
    )

    transformed_names = model.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    selected_mask = model.named_steps[
        "feature_selection"
    ].get_support()

    selector_model = model.named_steps["feature_selection"]

    importance_df = pd.DataFrame({
        "Feature": [name.split("__")[1] for name in transformed_names],
        "Importance": selector_model.estimator_.feature_importances_,
        "Selected": selected_mask
    }).sort_values("Importance", ascending=False)

    selection_threshold = selector_model.threshold_

    return (
        model,
        X_test,
        y_test,
        predictions,
        probabilities,
        metrics,
        matrix,
        report,
        importance_df,
        selection_threshold
    )


# =========================================================
# 4. LOAD AND INITIALIZE
# =========================================================

try:

    df, original_count, duplicate_count = load_dataset()

    (
        model,
        X_test,
        y_test,
        predictions,
        probabilities,
        metrics,
        matrix,
        report,
        importance_df,
        selection_threshold
    ) = train_model(df)

except FileNotFoundError:

    st.error(
        "Dataset file not found. Please place titanic.csv "
        "inside the data folder."
    )

    st.stop()

except Exception as error:

    st.error(f"Application initialization failed: {error}")

    st.stop()


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def page_header(title, description):

    st.markdown(
        f"""
        <div class="page-heading">{title}</div>
        <div class="page-subheading">{description}</div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, description):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_title(title):

    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def insight(text):

    st.markdown(
        f'<div class="insight-box">{text}</div>',
        unsafe_allow_html=True
    )


def style_chart(ax):

    ax.set_facecolor("#FFFFFF")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#E5EAF1")
    ax.spines["bottom"].set_color("#E5EAF1")

    ax.tick_params(colors="#667085", labelsize=9)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
        color="#94A3B8"
    )

    ax.set_axisbelow(True)


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">
            <h2>Titanic Analytics</h2>
            <p>Data Science & Prediction Platform</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<p style="color:#94A3B8;font-size:11px;'
        'font-weight:700;letter-spacing:1px;">WORKSPACE</p>',
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "Navigation",
        [
            "Overview",
            "Exploratory Analysis",
            "Model Performance",
            "Survival Prediction",
            "Dataset Explorer"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="padding:8px;">
            <p style="color:#9CA3AF;font-size:11px;">MODEL INFORMATION</p>
            <p style="color:#FFFFFF;font-size:14px;font-weight:600;">
                Random Forest
            </p>
            <p style="color:#9CA3AF;font-size:11px;">
                200 Estimators<br>
                80% Training / 20% Testing
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="padding:8px;color:#9CA3AF;font-size:11px;">
            Titanic Survival Prediction<br>
            Data Science Practical Project<br><br>
            SZABIST University
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 7. OVERVIEW PAGE
# =========================================================

if selected_page == "Overview":

    page_header(
        "Dashboard Overview",
        "Explore Titanic passenger statistics and machine learning insights."
    )

    total_passengers = len(df)

    survived = int(df[TARGET].sum())

    not_survived = total_passengers - survived

    survival_rate = df[TARGET].mean() * 100

    average_age = df["age"].mean()

    average_fare = df["fare"].mean()

    st.markdown(
        """
        <div class="hero-panel">
            <h2>Titanic Passenger Intelligence</h2>
            <p>
                A data-driven overview of passenger demographics,
                survival patterns and predictive model performance.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="eyebrow">KEY PERFORMANCE INDICATORS</div>',
                unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Passengers",
            f"{total_passengers:,}",
            "Records in processed dataset"
        )

    with col2:
        metric_card(
            "Survival Rate",
            f"{survival_rate:.1f}%",
            f"{survived} passengers survived"
        )

    with col3:
        metric_card(
            "Average Age",
            f"{average_age:.1f}",
            "Years"
        )

    with col4:
        metric_card(
            "Model Accuracy",
            f"{metrics['accuracy'] * 100:.1f}%",
            "Random Forest test performance"
        )

    section_title("Passenger Survival Overview")

    col1, col2 = st.columns([1.2, 1])

    with col1:

        fig, ax = plt.subplots(figsize=(7, 4))

        values = [survived, not_survived]
        labels = ["Survived", "Not Survived"]

        ax.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#2563EB", "#CBD5E1"],
            wedgeprops={
                "width": 0.42,
                "edgecolor": "white",
                "linewidth": 3
            },
            textprops={"color": "#344054", "fontsize": 10}
        )

        ax.set_title(
            "Passenger Survival Distribution",
            fontsize=12,
            fontweight="bold",
            color="#172033"
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:

        metric_card(
            "Survived",
            f"{survived:,}",
            f"{survival_rate:.1f}% of passengers"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        metric_card(
            "Did Not Survive",
            f"{not_survived:,}",
            f"{100 - survival_rate:.1f}% of passengers"
        )

    section_title("Survival by Passenger Class")

    class_survival = (
        df.groupby("pclass")["survived"].mean() * 100
    )

    fig, ax = plt.subplots(figsize=(10, 3.8))

    bars = ax.bar(
        ["First Class", "Second Class", "Third Class"],
        class_survival.values,
        color=["#2455A4", "#5284C7", "#91ADD5"],
        width=0.55
    )

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{height:.1f}%",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Survival Rate (%)")
    ax.set_title("Survival Rate Across Passenger Classes")

    style_chart(ax)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    insight(
        "First-class passengers had the highest survival rate, "
        "while third-class passengers had the lowest survival rate. "
        "Passenger class was therefore an important factor associated "
        "with survival."
    )

    section_title("Dataset Summary")

    summary = pd.DataFrame({
        "Metric": [
            "Original Records",
            "Processed Records",
            "Duplicate Records Removed",
            "Numerical Features",
            "Categorical Features",
            "Missing Values"
        ],
        "Value": [
            original_count,
            total_passengers,
            duplicate_count,
            len(NUMERIC_FEATURES),
            len(CATEGORICAL_FEATURES),
            int(df.isnull().sum().sum())
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 8. EXPLORATORY DATA ANALYSIS PAGE
# =========================================================

elif selected_page == "Exploratory Analysis":

    page_header(
        "Exploratory Data Analysis",
        "Understand passenger demographics, ticket fares and survival patterns."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Age Distribution",
        "Fare Distribution",
        "Gender Analysis",
        "Class Analysis",
        "Family Size"
    ])

    with tab1:

        section_title("Passenger Age Distribution")

        fig, ax = plt.subplots(figsize=(11, 4.5))

        sns.histplot(
            data=df,
            x="age",
            bins=30,
            kde=True,
            color="#3268AE",
            ax=ax
        )

        ax.set_title("Distribution of Passenger Ages")
        ax.set_xlabel("Age in Years")
        ax.set_ylabel("Number of Passengers")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 4.5))

        sns.histplot(
            data=df.assign(
                Outcome=df["survived"].map({0: "Not Survived", 1: "Survived"})
            ),
            x="age",
            hue="Outcome",
            hue_order=["Not Survived", "Survived"],
            palette=["#94A3B8", "#2563EB"],
            bins=30,
            element="step",
            ax=ax
        )

        ax.set_title("Age Distribution by Outcome")
        ax.set_xlabel("Age in Years")
        ax.set_ylabel("Number of Passengers")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        insight(
            "The age distribution shows the number of passengers "
            "in different age groups. The median is used to handle "
            "missing age values during model preprocessing."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card(
                "Average Age",
                f"{df['age'].mean():.1f}",
                "Years"
            )

        with col2:
            metric_card(
                "Median Age",
                f"{df['age'].median():.1f}",
                "Years"
            )

        with col3:
            metric_card(
                "Youngest Passenger",
                f"{df['age'].min():.0f}",
                "Years"
            )

    with tab2:

        section_title("Passenger Fare Distribution")

        fig, ax = plt.subplots(figsize=(11, 4.5))

        sns.histplot(
            data=df,
            x="fare",
            bins=35,
            kde=True,
            color="#398A75",
            ax=ax
        )

        ax.set_title("Distribution of Passenger Ticket Fares")
        ax.set_xlabel("Fare")
        ax.set_ylabel("Number of Passengers")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 4.5))

        sns.boxplot(
            data=df,
            x="pclass",
            y="fare",
            color="#8FC1B2",
            ax=ax
        )

        ax.set_title("Ticket Fare by Passenger Class")
        ax.set_xlabel("Passenger Class")
        ax.set_ylabel("Fare")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        insight(
            "The fare distribution is positively skewed. Most passengers "
            "paid relatively lower fares, while a smaller group paid "
            "substantially higher fares."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card(
                "Average Fare",
                f"{df['fare'].mean():.2f}",
                "Dataset currency units"
            )

        with col2:
            metric_card(
                "Median Fare",
                f"{df['fare'].median():.2f}",
                "Dataset currency units"
            )

        with col3:
            metric_card(
                "Maximum Fare",
                f"{df['fare'].max():.2f}",
                "Dataset currency units"
            )

    with tab3:

        section_title("Survival Analysis by Gender")

        gender_data = (
            df.groupby("sex")["survived"].mean() * 100
        )

        fig, ax = plt.subplots(figsize=(9, 4.5))

        bars = ax.bar(
            gender_data.index.str.title(),
            gender_data.values,
            color=["#7C9CCB", "#D28AA2"],
            width=0.5
        )

        for bar in bars:

            height = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1,
                f"{height:.1f}%",
                ha="center",
                fontsize=11,
                fontweight="bold"
            )

        ax.set_ylim(0, 100)
        ax.set_ylabel("Survival Rate (%)")
        ax.set_title("Survival Rate by Gender")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        insight(
            "Female passengers had a substantially higher survival "
            "rate than male passengers. This indicates that gender "
            "was strongly associated with survival outcomes."
        )

        gender_table = df.groupby("sex").agg(
            Total_Passengers=("survived", "count"),
            Survivors=("survived", "sum"),
            Survival_Rate=("survived", "mean")
        ).reset_index()

        gender_table["Survival_Rate"] = (
            gender_table["Survival_Rate"] * 100
        ).round(2)

        st.dataframe(
            gender_table,
            use_container_width=True,
            hide_index=True
        )

    with tab4:

        section_title("Survival Analysis by Passenger Class")

        class_data = (
            df.groupby("pclass")["survived"].mean() * 100
        )

        fig, ax = plt.subplots(figsize=(9, 4.5))

        bars = ax.bar(
            ["First Class", "Second Class", "Third Class"],
            class_data.values,
            color=["#2455A4", "#5284C7", "#91ADD5"],
            width=0.55
        )

        for bar in bars:

            height = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1,
                f"{height:.1f}%",
                ha="center",
                fontsize=11,
                fontweight="bold"
            )

        ax.set_ylim(0, 100)
        ax.set_ylabel("Survival Rate (%)")
        ax.set_title("Survival Rate by Passenger Class")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        insight(
            "First-class passengers had the highest survival rate. "
            "The results show a difference in survival outcomes "
            "across the three passenger classes."
        )

        class_table = df.groupby("pclass").agg(
            Total_Passengers=("survived", "count"),
            Survivors=("survived", "sum"),
            Survival_Rate=("survived", "mean")
        ).reset_index()

        class_table["pclass"] = class_table["pclass"].map({
            1: "First Class",
            2: "Second Class",
            3: "Third Class"
        })

        class_table["Survival_Rate"] = (
            class_table["Survival_Rate"] * 100
        ).round(2)

        st.dataframe(
            class_table,
            use_container_width=True,
            hide_index=True
        )

        section_title("Survival Rate by Gender and Class")

        combined = (
            df.groupby(["pclass", "sex"])["survived"].mean() * 100
        ).unstack()

        combined.index = ["First Class", "Second Class", "Third Class"]
        combined.columns = combined.columns.str.title()

        fig, ax = plt.subplots(figsize=(9, 4.5))

        combined.plot(
            kind="bar",
            color=["#7C9CCB", "#D28AA2"],
            rot=0,
            ax=ax
        )

        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f%%", padding=2, fontsize=9)

        ax.set_ylim(0, 110)
        ax.set_xlabel("")
        ax.set_ylabel("Survival Rate (%)")
        ax.set_title("Survival Rate (%) by Gender and Class")
        ax.legend(title="Gender", frameon=False)

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tab5:

        section_title("Survival Analysis by Family Size")

        family_data = df.groupby("family_size")["survived"].mean() * 100

        fig, ax = plt.subplots(figsize=(11, 4.5))

        bars = ax.bar(
            family_data.index.astype(str),
            family_data.values,
            color="#3268AE",
            width=0.6
        )

        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=9)

        ax.set_ylim(0, 100)
        ax.set_xlabel("Family Size")
        ax.set_ylabel("Survival Rate (%)")
        ax.set_title("Survival Rate by Family Size")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        insight(
            "Passengers in families of 2 to 4 survived more often than "
            "those travelling alone. Larger families did poorly, although "
            "those groups are small."
        )


# =========================================================
# 9. MODEL PERFORMANCE PAGE
# =========================================================

elif selected_page == "Model Performance":

    page_header(
        "Model Performance",
        "Evaluate the Random Forest classification model using testing data."
    )

    st.markdown(
        '<div class="eyebrow">CLASSIFICATION METRICS</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%",
            "Overall correct predictions"
        )

    with col2:
        metric_card(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%",
            "Positive prediction quality"
        )

    with col3:
        metric_card(
            "Recall",
            f"{metrics['recall'] * 100:.2f}%",
            "Actual survivors identified"
        )

    with col4:
        metric_card(
            "F1-Score",
            f"{metrics['f1'] * 100:.2f}%",
            "Balance of precision and recall"
        )

    section_title("Confusion Matrix")

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap=sns.light_palette("#2455A4", as_cmap=True),
        linewidths=2,
        linecolor="white",
        xticklabels=["Not Survived", "Survived"],
        yticklabels=["Not Survived", "Survived"],
        annot_kws={"size": 15, "weight": "bold"},
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("Actual vs Predicted Results")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    tn, fp, fn, tp = matrix.ravel()

    col1, col2 = st.columns(2)

    with col1:

        metric_card(
            "True Positives",
            str(tp),
            "Survivors correctly predicted"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        metric_card(
            "True Negatives",
            str(tn),
            "Non-survivors correctly predicted"
        )

    with col2:

        metric_card(
            "False Positives",
            str(fp),
            "Non-survivors predicted as survivors"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        metric_card(
            "False Negatives",
            str(fn),
            "Survivors predicted as non-survivors"
        )

    section_title("Feature Importance")

    fig, ax = plt.subplots(figsize=(10, 5))

    importance_plot = importance_df.sort_values(
        "Importance",
        ascending=True
    )

    ax.barh(
        importance_plot["Feature"],
        importance_plot["Importance"],
        color=np.where(importance_plot["Selected"], "#3974B9", "#CBD5E1")
    )

    ax.axvline(
        selection_threshold,
        color="#DC2626",
        linestyle="--",
        label="Median threshold"
    )

    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance Used for Selection")
    ax.legend(frameon=False)

    style_chart(ax)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    insight(
        "Blue features are at or above the median importance and were "
        "kept; grey features were removed. This describes model-based "
        "importance, not proof of causation."
    )

    section_title("Classification Report")

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    section_title("Model Configuration")

    configuration = pd.DataFrame({
        "Parameter": [
            "Algorithm",
            "Number of Estimators",
            "Maximum Depth",
            "Minimum Samples Leaf",
            "Training Data",
            "Testing Data",
            "Random State"
        ],
        "Value": [
            "Random Forest Classifier",
            "200",
            "None",
            "3",
            "80%",
            "20%",
            "42"
        ]
    })

    st.dataframe(
        configuration,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 10. SURVIVAL PREDICTION PAGE
# =========================================================

elif selected_page == "Survival Prediction":

    page_header(
        "Passenger Survival Prediction",
        "Enter passenger details to generate a machine learning prediction."
    )

    st.markdown(
        """
        <div class="hero-panel">
            <h2>Passenger Prediction</h2>
            <p>
                Provide passenger characteristics below.
                The trained Random Forest model will estimate the
                probability of survival.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_title("Passenger Information")

    with st.form("passenger_prediction"):

        col1, col2 = st.columns(2)

        with col1:

            passenger_class = st.selectbox(
                "Passenger Class",
                [1, 2, 3],
                format_func=lambda x: {
                    1: "First Class",
                    2: "Second Class",
                    3: "Third Class"
                }[x]
            )

            gender = st.selectbox(
                "Gender",
                ["female", "male"]
            )

            age = st.number_input(
                "Passenger Age",
                min_value=0.0,
                max_value=100.0,
                value=25.0,
                step=1.0
            )

            siblings = st.number_input(
                "Siblings / Spouses Aboard",
                min_value=0,
                max_value=10,
                value=0
            )

        with col2:

            parents = st.number_input(
                "Parents / Children Aboard",
                min_value=0,
                max_value=10,
                value=0
            )

            fare = st.number_input(
                "Ticket Fare",
                min_value=0.0,
                max_value=600.0,
                value=30.0,
                step=1.0
            )

            embarked = st.selectbox(
                "Port of Embarkation",
                ["S", "C", "Q"],
                format_func=lambda x: {
                    "S": "Southampton",
                    "C": "Cherbourg",
                    "Q": "Queenstown"
                }[x]
            )

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if submitted:

        passenger = pd.DataFrame([{
            "pclass": passenger_class,
            "sex": gender,
            "age": age,
            "sibsp": siblings,
            "parch": parents,
            "fare": fare,
            "embarked": embarked,
            "family_size": siblings + parents + 1,
            "is_alone": int(siblings + parents == 0)
        }])

        prediction = model.predict(passenger)[0]

        probability = model.predict_proba(passenger)[0][1]

        st.markdown("---")

        section_title("Prediction Results")

        col1, col2 = st.columns([1, 1])

        with col1:

            if prediction == 1:

                st.success("Predicted Outcome: Likely to Survive")

            else:

                st.error("Predicted Outcome: Likely Not to Survive")

        with col2:

            metric_card(
                "Survival Probability",
                f"{probability * 100:.2f}%",
                "Estimated probability from Random Forest"
            )

        st.markdown("#### Survival Probability")

        st.progress(float(probability))

        st.caption(
            "This is a statistical model prediction, not a guarantee "
            "of an actual survival outcome."
        )

        st.markdown("#### Submitted Passenger Details")

        st.dataframe(
            passenger.rename(columns={
                "pclass": "Passenger Class",
                "sex": "Gender",
                "age": "Age",
                "sibsp": "Siblings / Spouses",
                "parch": "Parents / Children",
                "fare": "Fare",
                "embarked": "Embarkation",
                "family_size": "Family Size",
                "is_alone": "Is Alone"
            }),
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# 11. DATASET EXPLORER PAGE
# =========================================================

elif selected_page == "Dataset Explorer":

    page_header(
        "Dataset Explorer",
        "Inspect passenger records, data types, missing values and statistics."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "Total Records",
            f"{len(df):,}",
            "Processed passenger records"
        )

    with col2:
        metric_card(
            "Total Columns",
            str(df.shape[1]),
            "Selected dataset attributes"
        )

    with col3:
        metric_card(
            "Missing Values",
            str(int(df.isnull().sum().sum())),
            "Values remaining in raw data"
        )

    section_title("Passenger Records")

    search = st.text_input(
        "Search passenger records",
        placeholder="Enter a value such as male, female, S or C"
    )

    if search:

        filtered_df = df[
            df.astype(str).apply(
                lambda column: column.str.contains(
                    search,
                    case=False,
                    na=False
                )
            ).any(axis=1)
        ]

    else:

        filtered_df = df

    st.caption(
        f"Displaying {len(filtered_df)} of {len(df)} records."
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        height=420
    )

    section_title("Data Types")

    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(
        dtype_df,
        use_container_width=True,
        hide_index=True
    )

    section_title("Statistical Summary")

    st.dataframe(
        df.describe().round(2),
        use_container_width=True
    )

    section_title("Missing Value Analysis")

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        ).round(2)
    })

    st.dataframe(
        missing_df,
        use_container_width=True,
        hide_index=True
    )

    section_title("Download Dataset")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Processed Dataset",
        data=csv,
        file_name="titanic_processed.csv",
        mime="text/csv",
        use_container_width=True
    )


# =========================================================
# 12. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        display:flex;
        justify-content:space-between;
        flex-wrap:wrap;
        gap:10px;
        padding:10px 0;
        color:#8490A3;
        font-size:11px;
    ">
        <span>Titanic Analytics | Data Science Project</span>
        <span>Built with Python, Scikit-learn and Streamlit</span>
    </div>
    """,
    unsafe_allow_html=True
)