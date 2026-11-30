
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "HR-Employee-Attrition.csv"

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Employee Attrition Analytics",
    page_icon="",
    layout="wide"
)

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    df = load_data()
except Exception as error:
    st.error(f"Dataset loading failed: {error}")
    st.stop()

# ==========================================
# HEADER
# ==========================================

st.title("Employee Attrition Analytics Platform")

st.caption(
    "HR workforce analytics, employee attrition prediction "
    "and machine learning insights."
)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "HR Overview",
        "Department Analysis",
        "Workforce Demographics",
        "Employee Prediction",
        "Model Performance"
    ]
)

# ==========================================
# HR OVERVIEW
# ==========================================

if page == "HR Overview":

    st.header("HR Overview")

    total_employees = len(df)
    attrition_count = (df["Attrition"] == "Yes").sum()
    retained_count = (df["Attrition"] == "No").sum()
    attrition_rate = attrition_count / total_employees * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Employees", f"{total_employees:,}")
    col2.metric("Employees Left", f"{attrition_count:,}")
    col3.metric("Employees Retained", f"{retained_count:,}")
    col4.metric("Historical Attrition Share", f"{attrition_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Employee Attrition Distribution")

        attrition_data = (
            df["Attrition"]
            .value_counts()
            .reset_index()
        )
        attrition_data.columns = ["Attrition", "Employees"]

        fig = px.pie(
            attrition_data,
            names="Attrition",
            values="Employees",
            hole=0.45,
            title="Attrition vs Retention"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Monthly Income Distribution")

        fig = px.histogram(
            df,
            x="MonthlyIncome",
            color="Attrition",
            nbins=30,
            title="Monthly Income by Attrition Status"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Historical attrition share describes this dataset. "
        "It is not a forecast of future employee departures."
    )

# ==========================================
# DEPARTMENT ANALYSIS
# ==========================================

elif page == "Department Analysis":

    st.header("Department Analysis")

    department_data = (
        df.groupby("Department")
        .agg(
            TotalEmployees=("Attrition", "count"),
            EmployeesLeft=("Attrition", lambda x: (x == "Yes").sum())
        )
        .reset_index()
    )

    department_data["AttritionRate"] = (
        department_data["EmployeesLeft"]
        / department_data["TotalEmployees"] * 100
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            department_data,
            x="Department",
            y="TotalEmployees",
            color="Department",
            title="Employees by Department"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            department_data,
            x="Department",
            y="AttritionRate",
            color="Department",
            title="Historical Attrition Share by Department",
            labels={"AttritionRate": "Attrition Share (%)"}
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Department Summary")

    st.dataframe(
        department_data.round(2),
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# WORKFORCE DEMOGRAPHICS
# ==========================================

elif page == "Workforce Demographics":

    st.header("Workforce Demographics")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df,
            x="Age",
            color="Attrition",
            nbins=20,
            title="Age Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        gender_data = (
            df.groupby(["Gender", "Attrition"])
            .size()
            .reset_index(name="Employees")
        )

        fig = px.bar(
            gender_data,
            x="Gender",
            y="Employees",
            color="Attrition",
            barmode="group",
            title="Gender-wise Workforce Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Attrition by Job Role")

    role_data = (
        df.groupby(["JobRole", "Attrition"])
        .size()
        .reset_index(name="Employees")
    )

    fig = px.bar(
        role_data,
        x="JobRole",
        y="Employees",
        color="Attrition",
        barmode="group",
        title="Employee Attrition Across Job Roles"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# EMPLOYEE PREDICTION
# ==========================================

elif page == "Employee Prediction":

    st.header("Employee Attrition Prediction")

    st.write(
        "Enter employee information to estimate attrition probability."
    )

    with st.form("employee_prediction_form"):

        st.subheader("Personal Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age", 18, 60, 35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital = st.selectbox(
                "Marital Status",
                ["Single", "Married", "Divorced"]
            )

        with c2:
            distance = st.number_input(
                "Distance From Home", 1, 29, 10
            )
            education = st.selectbox(
                "Education",
                [1, 2, 3, 4, 5],
                index=2
            )
            education_field = st.selectbox(
                "Education Field",
                [
                    "Life Sciences",
                    "Medical",
                    "Marketing",
                    "Technical Degree",
                    "Human Resources",
                    "Other"
                ]
            )

        with c3:
            business_travel = st.selectbox(
                "Business Travel",
                [
                    "Travel_Rarely",
                    "Travel_Frequently",
                    "Non-Travel"
                ]
            )
            department = st.selectbox(
                "Department",
                [
                    "Research & Development",
                    "Sales",
                    "Human Resources"
                ]
            )
            job_role = st.selectbox(
                "Job Role",
                [
                    "Research Scientist",
                    "Laboratory Technician",
                    "Manufacturing Director",
                    "Healthcare Representative",
                    "Manager",
                    "Sales Executive",
                    "Sales Representative",
                    "Research Director",
                    "Human Resources"
                ]
            )

        st.divider()
        st.subheader("Job and Satisfaction Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            overtime = st.selectbox("OverTime", ["Yes", "No"])
            job_level = st.selectbox(
                "Job Level", [1, 2, 3, 4, 5], index=1
            )
            involvement = st.selectbox(
                "Job Involvement", [1, 2, 3, 4], index=2
            )
            environment = st.selectbox(
                "Environment Satisfaction", [1, 2, 3, 4], index=1
            )
            job_satisfaction = st.selectbox(
                "Job Satisfaction", [1, 2, 3, 4], index=1
            )

        with c2:
            relationship = st.selectbox(
                "Relationship Satisfaction", [1, 2, 3, 4], index=1
            )
            work_life = st.selectbox(
                "Work Life Balance", [1, 2, 3, 4], index=1
            )
            performance = st.selectbox(
                "Performance Rating", [3, 4], index=0
            )
            stock = st.selectbox(
                "Stock Option Level", [0, 1, 2, 3]
            )
            training = st.number_input(
                "Training Times Last Year", 0, 6, 2
            )

        with c3:
            num_companies = st.number_input(
                "Number of Companies Worked", 0, 9, 2
            )
            total_years = st.number_input(
                "Total Working Years", 0, 40, 8
            )
            years_company = st.number_input(
                "Years at Company", 0, 40, 5
            )
            years_role = st.number_input(
                "Years in Current Role", 0, 18, 3
            )
            years_manager = st.number_input(
                "Years with Current Manager", 0, 17, 3
            )

        years_promotion = st.number_input(
            "Years Since Last Promotion", 0, 15, 1
        )

        st.divider()
        st.subheader("Compensation and Work Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            daily_rate = st.number_input(
                "Daily Rate", 102, 1499, 800
            )
            hourly_rate = st.number_input(
                "Hourly Rate", 30, 100, 65
            )
            monthly_income = st.number_input(
                "Monthly Income", 1009, 19999, 5000
            )

        with c2:
            monthly_rate = st.number_input(
                "Monthly Rate", 2094, 26999, 15000
            )
            salary_hike = st.number_input(
                "Percent Salary Hike", 11, 25, 13
            )

        submitted = st.form_submit_button(
            "Predict Employee Attrition",
            use_container_width=True
        )

    if submitted:

        employee = {
            "Age": age,
            "BusinessTravel": business_travel,
            "DailyRate": daily_rate,
            "Department": department,
            "DistanceFromHome": distance,
            "Education": education,
            "EducationField": education_field,
            "EnvironmentSatisfaction": environment,
            "Gender": gender,
            "HourlyRate": hourly_rate,
            "JobInvolvement": involvement,
            "JobLevel": job_level,
            "JobRole": job_role,
            "JobSatisfaction": job_satisfaction,
            "MaritalStatus": marital,
            "MonthlyIncome": monthly_income,
            "MonthlyRate": monthly_rate,
            "NumCompaniesWorked": num_companies,
            "OverTime": overtime,
            "PercentSalaryHike": salary_hike,
            "PerformanceRating": performance,
            "RelationshipSatisfaction": relationship,
            "StockOptionLevel": stock,
            "TotalWorkingYears": total_years,
            "TrainingTimesLastYear": training,
            "WorkLifeBalance": work_life,
            "YearsAtCompany": years_company,
            "YearsInCurrentRole": years_role,
            "YearsSinceLastPromotion": years_promotion,
            "YearsWithCurrManager": years_manager
        }

        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=employee,
                timeout=30
            )

            response.raise_for_status()
            result = response.json()

            st.subheader("Prediction Result")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Attrition Prediction",
                result["attrition_prediction"]
            )

            col2.metric(
                "Attrition Probability",
                f"{result['attrition_probability'] * 100:.2f}%"
            )

            col3.metric(
                "Risk Category",
                result["risk_category"]
            )

            st.progress(
                float(result["attrition_probability"])
            )

            st.caption(
                f"Classification threshold: "
                f"{result['classification_threshold']}"
            )

            st.warning(result["note"])

        except requests.exceptions.RequestException as error:
            st.error(
                f"Could not connect to prediction API: {error}"
            )

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Model Performance")

    # Metrics from the saved test-set evaluation
    metrics = {
        "Accuracy": 0.8571,
        "Precision": 0.5714,
        "Recall": 0.4255,
        "F1 Score": 0.4878,
        "ROC-AUC": 0.8020
    }

    cols = st.columns(5)

    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value * 100:.2f}%")

    st.divider()

    st.subheader("Model Information")

    st.write("**Selected Model:** Linear Discriminant Analysis")
    st.write("**Classification Threshold:** 0.40")
    st.write("**Validation Method:** Stratified 5-Fold Cross-Validation")
    st.write("**Prediction API:** FastAPI")

    performance_df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Score": list(metrics.values())
    })

    fig = px.bar(
        performance_df,
        x="Metric",
        y="Score",
        text=performance_df["Score"].apply(
            lambda value: f"{value:.2%}"
        ),
        title="Final LDA Model Performance"
    )

    fig.update_yaxes(range=[0, 1])

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "These test-set metrics are based on the selected "
        "LDA model evaluated at threshold 0.40. "
        "They are provisional because the test set was used "
        "during earlier model comparisons."
    )
