from pathlib import Path
import time

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "results" / "improvement" / "datasets" / "train_behavior.csv"

TRAINING_RESULTS_DIR = PROJECT_ROOT / "results" / "improvement" / "training_results"
MODELS_DIR = PROJECT_ROOT / "results" / "improvement" / "models"

STORE_COLUMNS = [f"store_avlb_{i}" for i in range(1, 11)]

FEATURE_COLUMNS = [
    "product_id",
    "category",
    "price",
    "special",
    "brand",
    "distance_moyenne",
    "group",
] + STORE_COLUMNS + [
    "discount_sensitivity",
    "preferred_category",
    "preferred_store",
    "is_preferred_category",
]

TARGET_COLUMN = "bought"


def check_required_columns(data):
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data.columns]

    if missing_columns:
        print(f"Error: missing required columns: {missing_columns}")
        raise ValueError(f"Missing required columns: {missing_columns}")


def load_training_data():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)
    check_required_columns(data)

    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET_COLUMN].copy()

    for column in FEATURE_COLUMNS:
        X[column] = pd.to_numeric(X[column], errors="coerce").fillna(0)

    y = pd.to_numeric(y, errors="coerce").fillna(0).astype(int)

    return X, y


def save_grid_search_results(model_name, grid_search, training_time_seconds, output_path):
    results = pd.DataFrame(grid_search.cv_results_)
    results["model_name"] = model_name
    results["training_time_seconds"] = training_time_seconds
    results["is_best_params"] = results["rank_test_score"] == 1

    output_columns = [
        "model_name",
        "params",
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
        "training_time_seconds",
        "is_best_params",
    ]

    results[output_columns].to_csv(output_path, index=False)


def train_and_save_model(model_name, model, parameter_grid, X, y, results_path, model_path):
    print(f"\nTraining {model_name}")

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=parameter_grid,
        scoring="f1",
        cv=5,
        n_jobs=-1,
    )

    start_time = time.time()
    grid_search.fit(X, y)
    end_time = time.time()
    training_time_seconds = end_time - start_time

    save_grid_search_results(
        model_name, grid_search, training_time_seconds, results_path
    )
    joblib.dump(grid_search.best_estimator_, model_path)

    print(f"Model name: {model_name}")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best 5-fold CV F1 score: {grid_search.best_score_:.4f}")
    print(f"Training time seconds: {training_time_seconds:.2f}")
    print(f"Training results: {results_path}")
    print(f"Saved model: {model_path}")


def get_scale_pos_weight(y):
    negative_count = int((y == 0).sum())
    positive_count = int((y == 1).sum())

    if positive_count == 0:
        raise ValueError("The target column has no bought=1 rows.")

    return negative_count / positive_count


def main():
    TRAINING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_training_data()
    scale_pos_weight = get_scale_pos_weight(y)

    models = [
        {
            "name": "Logistic Regression",
            "model": LogisticRegression(max_iter=1000, solver="liblinear"),
            "parameter_grid": {
                "C": [0.1, 1, 10],
                "class_weight": ["balanced"],
            },
            "results_path": TRAINING_RESULTS_DIR
            / "logistic_regression_training_results.csv",
            "model_path": MODELS_DIR / "logistic_regression_model.joblib",
        },
        {
            "name": "Decision Tree",
            "model": DecisionTreeClassifier(random_state=42),
            "parameter_grid": {
                "max_depth": [5, 10, 20],
                "min_samples_leaf": [1, 5, 10],
                "class_weight": ["balanced"],
            },
            "results_path": TRAINING_RESULTS_DIR / "decision_tree_training_results.csv",
            "model_path": MODELS_DIR / "decision_tree_model.joblib",
        },
        {
            "name": "Random Forest",
            "model": RandomForestClassifier(random_state=42, n_jobs=-1),
            "parameter_grid": {
                "n_estimators": [100],
                "max_depth": [10, 20],
                "min_samples_leaf": [1, 5],
                "class_weight": ["balanced"],
            },
            "results_path": TRAINING_RESULTS_DIR / "random_forest_training_results.csv",
            "model_path": MODELS_DIR / "random_forest_model.joblib",
        },
        {
            "name": "XGBoost",
            "model": XGBClassifier(
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
                scale_pos_weight=scale_pos_weight,
            ),
            "parameter_grid": {
                "n_estimators": [100],
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
                "reg_lambda": [1, 5],
            },
            "results_path": TRAINING_RESULTS_DIR / "xgboost_training_results.csv",
            "model_path": MODELS_DIR / "xgboost_model.joblib",
        },
    ]

    for model_config in models:
        train_and_save_model(
            model_config["name"],
            model_config["model"],
            model_config["parameter_grid"],
            X,
            y,
            model_config["results_path"],
            model_config["model_path"],
        )


if __name__ == "__main__":
    main()
