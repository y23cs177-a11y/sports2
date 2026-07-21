# Sports-Course-Management-System

A full-stack Flask + SQLite sports course management system with machine learning risk prediction based on CART, Random Forest, and XGBoost.

## Project Structure

```
Sports-Course-Management-System/
│── app.py
│── preprocessing.py
│── train_cart.py
│── random_forest.py
│── xgboost_compare.py
│── config.py
│── database.py
│── requirements.txt
│
├── models/
├── data/
├── reports/
├── plots/
├── templates/
│      login.html
│      admin.html
│      student.html
│      instructor.html
│      analytics.html
│      report.html
│
├── static/
│      css/
│      js/
│      images/
└── README.md
```

## Implemented Methodology

- Missing value handling with **Median Imputation** for numeric columns and mode fill for categorical columns.
- **IQR Outlier Detection** and filtering.
- **Composite Fitness Score** engineering.
- **One-Hot Encoding** for categorical variables.
- **CART Decision Tree** training.
- Hyperparameter tuning with **GridSearchCV**.
- **Cost Complexity Pruning (ccp_alpha)** for CART.
- **Random Forest** and **XGBoost** comparison.
- Metrics: Accuracy, Precision, Recall, F1, ROC AUC, Confusion Matrix.
- **Feature Importance** and **Decision Tree Visualization**.

## Setup

1. Create virtual environment and activate it:
   - Linux/macOS:
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run ML Pipeline

```bash
python train_cart.py
python random_forest.py
python xgboost_compare.py
```

Generated outputs:

- `models/` trained model artifacts
- `reports/` metrics and comparison tables
- `plots/` figures (Figure 2–Figure 5)

Copy generated plots into `static/images/` for dashboard chart rendering:

```bash
cp plots/*.png static/images/
```

## Initialize and Run Web App

```bash
python app.py
```

Open `http://localhost:5000`

Default users:

- Admin: `admin / admin123`
- Instructor: `instructor / instructor123`
- Student: `student / student123`

## Web Modules

- Login system
- Admin dashboard
- Instructor dashboard
- Student dashboard
- Course management
- Student management
- Prediction module
- Recommendation module
- Analytics dashboard with charts
- PDF report export
- Excel report export
