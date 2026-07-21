from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
PLOTS_DIR = BASE_DIR / "plots"
STATIC_IMAGES_DIR = BASE_DIR / "static" / "images"

DATABASE_URL = f"sqlite:///{BASE_DIR / 'sports_course_management.db'}"
SECRET_KEY = "change-this-in-production"

DATASET_PATH = DATA_DIR / "student_performance.csv"
TRAINED_CART_PATH = MODELS_DIR / "cart_model.joblib"
TRAINED_RF_PATH = MODELS_DIR / "random_forest_model.joblib"
TRAINED_XGB_PATH = MODELS_DIR / "xgboost_model.joblib"

for directory in [DATA_DIR, MODELS_DIR, REPORTS_DIR, PLOTS_DIR, STATIC_IMAGES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
