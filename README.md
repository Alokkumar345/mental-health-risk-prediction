# Student Social Media and Mental Health Impact Prediction
**URL**: https://mental-health-score-predict-1.onrender.com

A regression project that uses student demographics, social media habits, study routines, sleep, physical activity, and self-reported stress to estimate a `Mental_Health_Score`. The repository includes a Jupyter notebook, CSV dataset, saved scikit-learn pipeline, FastAPI prediction service, and a standalone HTML form.

> **Disclaimer:** This project is for educational and research use. Its output is not a clinical assessment or diagnosis and must not be used as a substitute for professional care.

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Dataset Information](#dataset-information)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Model Evaluation](#model-evaluation)
- [Backend Development](#backend-development)
- [API Request and Response Examples](#api-request-and-response-examples)
- [Frontend Integration](#frontend-integration)
- [Project Architecture](#project-architecture)
- [Installation and Setup](#installation-and-setup)
- [Deployment](#deployment)
- [Project Folder Structure](#project-folder-structure)
- [Future Improvements](#future-improvements)
- [Limitations and Disclaimer](#limitations-and-disclaimer)
- [Author](#author)

## Project Overview

Student life can involve competing demands from social platforms, academic work, sleep, exercise, and stress. Looking at these factors together can support exploratory analysis of how lifestyle indicators relate to a student-reported mental health score.

This project trains a supervised regression model to estimate the continuous `Mental_Health_Score` from the other student attributes. A FastAPI endpoint accepts one student's information and returns the predicted score plus a simple `Strong`, `Moderate`, or `Weak` label derived from fixed score thresholds. The label is an application-level grouping, not a clinical category.

## Problem Statement

The project explores whether the dataset's social media usage and lifestyle features can be used to estimate the provided mental health score. The task is formulated as regression because the target is numeric. Predictions describe patterns represented in this dataset and do not establish cause and effect.

## Project Objectives

- Inspect and clean the supplied student dataset, including duplicate rows and a physically impossible negative activity value.
- Explore the target and relationships among numeric and categorical variables.
- Build a reusable preprocessing-and-regression pipeline for raw feature input.
- Compare Linear Regression and Random Forest models, then evaluate a randomized hyperparameter search for the Random Forest.
- Save a model pipeline and expose predictions through a validated FastAPI endpoint.
- Provide a browser-based HTML form that submits inputs to the local API.

## Dataset Information

The repository contains `Student Social Media And Mental Health Impact.csv`. The notebook does not identify an external publisher or source URL, so no external provenance is claimed here.

- **Rows and columns:** 5,000 rows and 13 columns in the CSV as supplied.
- **Missing values:** The notebook reports zero missing values in every column.
- **Duplicates:** The notebook finds 2 duplicated rows and drops duplicate rows before model preparation; this leaves 4,998 rows for the downstream workflow.
- **Target:** `Mental_Health_Score` (continuous; observed range in the supplied data: 3.6–9.4).

| Feature | Description from field name / observed values |
|---|---|
| `Age` | Student age |
| `Gender` | Gender category |
| `Country` | Country/category value |
| `Academic_Level` | High School, Undergraduate, or Graduate |
| `Most_Used_Platform` | Most-used social platform |
| `Purpose_Of_Use` | Reported purpose such as Education or Entertainment |
| `Avg_Daily_Usage_Hours` | Average daily social media use in hours |
| `Daily_Unlocks` | Daily phone unlock count |
| `Study_Hours` | Study hours |
| `Physical_Activity_Hours` | Physical activity hours |
| `Sleep_Hours_Per_Night` | Sleep hours per night |
| `Stress_Level` | Low, Medium, High, or Very High |
| `Mental_Health_Score` | Regression target |

The notebook creates an additional `Grouped_country` feature from `Country` using the ten most frequent country values. That engineered feature is not a column in the original CSV.

## Exploratory Data Analysis

The notebook performs and/or displays the following analyses:

- **Missing values:** Per-column null counts; all are zero.
- **Duplicates:** Detects two duplicate rows and displays the repeated observations.
- **Outliers:** Uses the 1.5×IQR rule on numeric columns. The notebook output flags 2 values in `Study_Hours` and 22 in `Physical_Activity_Hours`; these values are counted, not removed through a separate outlier procedure.
- **Univariate analysis:** Target summary statistics and a histogram with KDE; numeric summary statistics and skewness; platform frequency counts and a count plot.
- **Bivariate analysis:** Stress level versus score with an ordered box plot; social media usage hours versus score with a scatter plot; sleep hours versus score with a scatter plot.
- **Correlation analysis:** Annotated heatmap of correlations among numeric columns.
- **Data correction:** Clips `Physical_Activity_Hours` at zero to correct negative values after identifying the minimum of -0.4 hours.

The notebook creates figures with Matplotlib and Seaborn. These are notebook outputs; the repository does not include exported chart image files.

## Machine Learning Workflow

1. **Cleaning:** Drop duplicate rows and clip negative `Physical_Activity_Hours` to zero. The notebook reports no missing values and does not add an imputation step.
2. **Feature engineering:** Add `Grouped_country`; values outside the ten most frequent country values are grouped as `Other` during notebook preparation.
3. **Features and target:** Use 12 input features (including `Grouped_country`) to predict `Mental_Health_Score`. The original `Country` column is not included in the training feature list once grouping is created.
4. **Encoding and transformation:**
   - Apply `log1p` and `StandardScaler` to `Study_Hours`.
   - Apply `StandardScaler` to the other numeric inputs: `Age`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Physical_Activity_Hours`, and `Sleep_Hours_Per_Night`.
   - Ordinal-encode `Stress_Level` in the order Low, Medium, High, Very High.
   - One-hot encode `Gender`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, and `Grouped_country`, with unknown categories ignored.
5. **Train-test split:** `train_test_split(test_size=0.30, random_state=42)`. This is a 70/30 split, giving 1,500 test records after duplicate removal.
6. **Model training:** Fit a Linear Regression baseline and a default `RandomForestRegressor(random_state=42)` within scikit-learn pipelines.
7. **Hyperparameter search:** Run `RandomizedSearchCV` on the Random Forest with 15 iterations, 5-fold cross-validation, R² scoring, and `random_state=42`. The search checks the listed tree count, depth, split, and leaf-size choices.
8. **Model saving:** The notebook saves `rf_pipeline` to `Mental_Health_Model.pkl`. This is the default Random Forest pipeline, not `rf_best_pipeline` returned by the tuning search. The FastAPI service loads that saved artifact and submits raw input columns to its preprocessing pipeline.

## Model Evaluation

The notebook reports the following results on the held-out test split. R² is unitless; MAE and RMSE are in target-score points.

| Model | Test R² | Train R² | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|
| Linear Regression | 0.739794 | 0.723677 | 0.536178 | 0.676032 |
| Random Forest (default) | 0.878017 | 0.980907 | 0.346502 | 0.462870 |
| Random Forest (tuned) | 0.865226 | 0.954656 | 0.368665 | 0.486533 |

The reported tuned-search parameters are `n_estimators=200`, `min_samples_split=5`, `min_samples_leaf=2`, and `max_depth=15`. On this split, the default Random Forest scores better than the tuned model on the reported test metrics. The saved artifact is the default Random Forest pipeline, consistent with that comparison.

These are notebook outputs for one random train-test split, not a guarantee of performance on new populations or future data. Although the notebook imports `mean_squared_error` and calculates RMSE in the evaluation section, RMSE is not part of the FastAPI response.

## Backend Development

`main.py` defines a FastAPI application and loads `Mental_Health_Model.pkl` with Joblib. The `StudentData` Pydantic model validates required fields, category values, and numeric bounds. The backend builds a one-row pandas DataFrame, calls `model.predict`, rounds the result to two decimal places, and returns a score with a status label.

### Endpoints

| Method | Path | Behavior |
|---|---|---|
| `GET` | `/` | Returns the greeting value `"welcome to alok ai engineering"`. |
| `POST` | `/predict` | Validates student inputs and returns the predicted score and status. |

`/predict` requires the 12 JSON fields shown below. `Age` must be 10–100; average use, study, activity, and sleep hours must each be 0–24; `Daily_Unlocks` must be non-negative. The categorical fields use the exact literal choices specified in the request example.

The status is mapped from the raw prediction: `Strong` for scores ≥ 7, `Moderate` for scores ≥ 4 and < 7, and `Weak` for scores < 4.

**Configuration note:** `main.py` currently loads the model from a machine-specific absolute Windows path. For another machine or a cloud service, that path must point to the deployed model file (preferably a path relative to the application). The current repository does not include a Render configuration. The backend also applies country grouping differently from the notebook's `group_countries` function: the API maps listed top countries to `Other` and leaves other country strings unchanged. Because `Grouped_country` is a model input, align this logic with training before relying on deployed predictions.

## API Request and Response Examples

Example request to `POST /predict` (field names and category spellings follow `StudentData`):

```json
{
  "Age": 21,
  "Gender": "Male",
  "Country": "India",
  "Academic_Level": "Undergraduate",
  "Most_Used_Platform": "Instagram",
  "Purpose_Of_Use": "Education",
  "Avg_Daily_Usage_Hours": 4.5,
  "Daily_Unlocks": 150,
  "Study_Hours": 3.0,
  "Physical_Activity_Hours": 1.0,
  "Sleep_Hours_Per_Night": 7.0,
  "Stress_Level": "Medium"
}
```

Example response shape (the numeric value below is illustrative; the API computes it from the loaded model):

```json
{
  "predicted_mental_health_score": 6.42,
  "status": "Moderate"
}
```

The `GET /` route returns:

```json
["welcome to alok ai engineering"]
```

## Frontend Integration

The repository includes `gemini-code-1796923874050.html`, a standalone HTML/CSS/JavaScript form. It gathers the same 12 input fields, posts JSON to `http://127.0.0.1:8000/predict`, and displays the returned score and status. This URL is fixed to localhost in the file, so a deployed frontend would need the API URL changed to its backend host. The API currently enables CORS for all origins, methods, and headers.

## Project Architecture

```mermaid
flowchart LR
    A[Dataset CSV] --> B[Data preprocessing]
    A --> C[Exploratory data analysis]
    B --> D[ML model training and evaluation]
    C --> D
    D --> E[Save model pipeline]
    E --> F[FastAPI backend]
    F --> G[HTML frontend]
    G --> H[Prediction result]
```

## Installation and Setup

Run these commands from the project root. Python 3.10+ is a practical environment for the listed stack; the repository does not pin package versions.

### 1. Clone the repository

```bash
git clone https://github.com/Alokkumar345/mental-health-score_predict.git
cd mental-health-score_predict
```


### 2. Create and activate a virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

The backend imports FastAPI, Uvicorn, Pydantic, Joblib, pandas, and scikit-learn. These commands install those imports directly:

```bash
python -m pip install --upgrade pip
python -m pip install fastapi uvicorn pydantic joblib pandas scikit-learn
```

`requirements.txt` is also provided, but currently spells the Pydantic package as `pydentic`; the backend imports `pydantic`. Correct that dependency spelling in the requirements file if you choose to install with `pip install -r requirements.txt`.

### 4. Run the notebook (optional)

Install Jupyter if it is not already available, then launch the notebook:

```bash
python -m pip install notebook
jupyter notebook ML_project-1.ipynb
```

The notebook currently reads the CSV from a machine-specific absolute Windows path. Update its data path for your local checkout before rerunning it.

### 5. Start the FastAPI service

After ensuring the model load path in `main.py` points to `Mental_Health_Model.pkl` in your checkout:

```bash
uvicorn main:app --reload
```

The API is then available at `http://127.0.0.1:8000`; FastAPI's interactive documentation is at `http://127.0.0.1:8000/docs`. Open the HTML file in a browser to use the form with the default local API URL.

## Deployment

The repository contains no `render.yaml`, `Procfile`, or other Render-specific configuration, so a Render deployment is not configured here. The API code can serve as a starting point for deployment after making the model path portable, correcting country grouping, and configuring the service's build and start commands.

For a Python web service, typical commands would be:

- **Build:** `pip install -r requirements.txt` (after correcting the `pydentic` typo)
- **Start:** `uvicorn main:app --host 0.0.0.0 --port $PORT`

These are suggested commands, not configuration already present in this repository. A cloud service must also include the model artifact and provide a correct path to it; the current browser form uses localhost and would need its API URL changed after deployment.

## Project Folder Structure

```text
.
├── main.py
├── ML_project-1.ipynb
├── Student Social Media And Mental Health Impact.csv
├── Mental_Health_Model.pkl
├── gemini-code-1796923874050.html
├── requirements.txt
└── README.md
```

## Future Improvements

The following are suggestions and are not implemented features:

- Add repeatable validation, additional model families, and broader cross-validation before selecting a production model.
- Improve data documentation, provenance, representativeness checks, and monitoring for changes in the input population.
- Add explainability tools such as feature importance or local explanations, with careful interpretation.
- Make API and frontend URLs configurable, package the saved model with a portable relative path, and add a deployment configuration.
- Align country grouping between training and serving, and validate that unseen categories follow the intended policy.
- Improve the frontend with clearer input guidance, accessibility checks, and deployment-aware error handling.

## Limitations and Disclaimer

The model learns associations in a supplied dataset and cannot show that social media use or another input causes a mental health outcome. The dataset source is not documented in the repository, and model performance may not transfer to other student groups or settings. The status bands are fixed rules in the API and are not clinically validated. Input values and model predictions may be inaccurate or biased.

This tool is intended for educational and research purposes only. It is not a mental health screening instrument, clinical mental health diagnosis, or medical advice. Anyone concerned about their mental health should consult a qualified professional.

## Author

**Alok Kumar**
GitHub: [Alokkumar345](https://github.com/Alokkumar345)
#   m e n t a l - h e a l t h - r i s k - p r e d i c t i o n  
 