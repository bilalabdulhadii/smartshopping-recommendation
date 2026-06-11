from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_PATH = PROJECT_ROOT / "results" / "improvement" / "datasets" / "test_behavior.csv"
MODELS_DIR = PROJECT_ROOT / "results" / "improvement" / "models"
OUTPUT_DIR = PROJECT_ROOT / "results" / "improvement" / "evaluation"
OUTPUT_PATH = OUTPUT_DIR / "test_classification_metrics.csv"

CHUNK_SIZE = 500_000
NCF_BATCH_SIZE = 8192
NCF_THRESHOLD = 0.5

STORE_COLUMNS = [f"store_avlb_{i}" for i in range(1, 11)]

CLASSIC_FEATURE_COLUMNS = [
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

NCF_BEHAVIOR_COLUMNS = [
    "discount_sensitivity",
    "preferred_category",
    "preferred_store",
    "is_preferred_category",
]

TEST_COLUMNS = sorted(
    set(["user_id", "product_id", "bought"] + CLASSIC_FEATURE_COLUMNS + NCF_BEHAVIOR_COLUMNS)
)

CLASSIC_MODELS = [
    {
        "model_name": "Logistic Regression",
        "path": MODELS_DIR / "logistic_regression_model.joblib",
    },
    {
        "model_name": "Decision Tree",
        "path": MODELS_DIR / "decision_tree_model.joblib",
    },
    {
        "model_name": "Random Forest",
        "path": MODELS_DIR / "random_forest_model.joblib",
    },
    {
        "model_name": "XGBoost",
        "path": MODELS_DIR / "xgboost_model.joblib",
    },
]

NCF_MODEL_NAME = "NCF"
NCF_MODEL_PATH = MODELS_DIR / "ncf_model.pt"
NCF_USER_ENCODER_PATH = MODELS_DIR / "ncf_user_encoder.joblib"
NCF_PRODUCT_ENCODER_PATH = MODELS_DIR / "ncf_product_encoder.joblib"


class BehaviorAwareNCF(nn.Module):
    def __init__(self, num_users, num_products, embedding_dim, behavior_feature_count):
        super().__init__()

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.product_embedding = nn.Embedding(num_products, embedding_dim)

        self.network = nn.Sequential(
            nn.Linear(embedding_dim * 2 + behavior_feature_count, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, user_index, product_index, behavior_features):
        user_vector = self.user_embedding(user_index)
        product_vector = self.product_embedding(product_index)
        combined_features = torch.cat(
            [user_vector, product_vector, behavior_features], dim=1
        )
        return self.network(combined_features).squeeze(1)


def check_file_exists(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def check_required_columns(data):
    missing_columns = [column for column in TEST_COLUMNS if column not in data.columns]

    if missing_columns:
        print(f"Error: missing required columns: {missing_columns}")
        raise ValueError(f"Missing required columns: {missing_columns}")


def load_classic_models():
    models = []

    for model_info in CLASSIC_MODELS:
        check_file_exists(model_info["path"])
        models.append(
            {
                "model_name": model_info["model_name"],
                "model": joblib.load(model_info["path"]),
            }
        )

    return models


def load_ncf_model(device):
    check_file_exists(NCF_MODEL_PATH)
    check_file_exists(NCF_USER_ENCODER_PATH)
    check_file_exists(NCF_PRODUCT_ENCODER_PATH)

    checkpoint = torch.load(NCF_MODEL_PATH, map_location=device)
    user_encoder = joblib.load(NCF_USER_ENCODER_PATH)
    product_encoder = joblib.load(NCF_PRODUCT_ENCODER_PATH)

    embedding_dim = checkpoint.get("embedding_dim", 32)
    model = BehaviorAwareNCF(
        num_users=checkpoint["num_users"],
        num_products=checkpoint["num_products"],
        embedding_dim=embedding_dim,
        behavior_feature_count=len(NCF_BEHAVIOR_COLUMNS),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    user_map = {str(value): index for index, value in enumerate(user_encoder.classes_)}
    product_map = {
        str(value): index for index, value in enumerate(product_encoder.classes_)
    }

    return model, user_map, product_map


def prepare_numeric_features(data, feature_columns):
    features = data[feature_columns].copy()

    for column in feature_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce").fillna(0)

    return features


def empty_metric_counter():
    return {
        "true_positive_count": 0,
        "predicted_positive_count": 0,
        "actual_positive_count": 0,
        "rows_evaluated": 0,
        "evaluation_time_seconds": 0,
        "rows_skipped": 0,
    }


def update_counts(counter, y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    counter["true_positive_count"] += int(((y_true == 1) & (y_pred == 1)).sum())
    counter["predicted_positive_count"] += int((y_pred == 1).sum())
    counter["actual_positive_count"] += int((y_true == 1).sum())
    counter["rows_evaluated"] += int(len(y_true))


def predict_ncf(model, chunk, user_map, product_map, device):
    user_indices = chunk["user_id"].astype(str).map(user_map).fillna(-1).astype(int)
    product_indices = (
        chunk["product_id"].astype(str).map(product_map).fillna(-1).astype(int)
    )
    valid_rows = (user_indices >= 0) & (product_indices >= 0)
    skipped_rows = int((~valid_rows).sum())

    if valid_rows.sum() == 0:
        return np.array([], dtype=int), chunk.loc[valid_rows, "bought"].values, skipped_rows

    valid_user_indices = user_indices[valid_rows].to_numpy()
    valid_product_indices = product_indices[valid_rows].to_numpy()
    behavior_features = prepare_numeric_features(
        chunk.loc[valid_rows, :], NCF_BEHAVIOR_COLUMNS
    ).astype("float32")

    predictions = []

    with torch.no_grad():
        for start in range(0, len(valid_user_indices), NCF_BATCH_SIZE):
            end = start + NCF_BATCH_SIZE
            user_tensor = torch.tensor(
                valid_user_indices[start:end], dtype=torch.long, device=device
            )
            product_tensor = torch.tensor(
                valid_product_indices[start:end], dtype=torch.long, device=device
            )
            behavior_tensor = torch.tensor(
                behavior_features.iloc[start:end].values,
                dtype=torch.float32,
                device=device,
            )

            logits = model(user_tensor, product_tensor, behavior_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy()
            batch_predictions = (probabilities >= NCF_THRESHOLD).astype(int)
            predictions.extend(batch_predictions)

    y_true = chunk.loc[valid_rows, "bought"].values
    return np.array(predictions, dtype=int), y_true, skipped_rows


def calculate_metrics(counter):
    true_positive_count = counter["true_positive_count"]
    predicted_positive_count = counter["predicted_positive_count"]
    actual_positive_count = counter["actual_positive_count"]

    if predicted_positive_count > 0:
        precision = true_positive_count / predicted_positive_count
    else:
        precision = 0

    if actual_positive_count > 0:
        recall = true_positive_count / actual_positive_count
    else:
        recall = 0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0

    return precision, recall, f1


def main():
    check_file_exists(TEST_DATA_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    classic_models = load_classic_models()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ncf_model, user_map, product_map = load_ncf_model(device)

    counters = {
        model_info["model_name"]: empty_metric_counter()
        for model_info in classic_models
    }
    counters[NCF_MODEL_NAME] = empty_metric_counter()

    print("Evaluating test classification metrics")

    for chunk_number, chunk in enumerate(
        pd.read_csv(TEST_DATA_PATH, usecols=TEST_COLUMNS, chunksize=CHUNK_SIZE), 1
    ):
        if chunk_number == 1:
            check_required_columns(chunk)

        chunk["bought"] = pd.to_numeric(chunk["bought"], errors="coerce").fillna(0)
        y_true = chunk["bought"].astype(int).values

        print(f"Processing chunk {chunk_number}: {len(chunk)} rows")

        classic_features = prepare_numeric_features(chunk, CLASSIC_FEATURE_COLUMNS)

        for model_info in classic_models:
            model_name = model_info["model_name"]
            start_time = time.time()
            y_pred = model_info["model"].predict(classic_features)
            y_pred = np.asarray(y_pred).astype(int)
            counters[model_name]["evaluation_time_seconds"] += time.time() - start_time
            update_counts(counters[model_name], y_true, y_pred)

        start_time = time.time()
        ncf_predictions, ncf_true, skipped_rows = predict_ncf(
            ncf_model, chunk, user_map, product_map, device
        )
        counters[NCF_MODEL_NAME]["evaluation_time_seconds"] += time.time() - start_time
        counters[NCF_MODEL_NAME]["rows_skipped"] += skipped_rows
        update_counts(counters[NCF_MODEL_NAME], ncf_true, ncf_predictions)

    result_rows = []

    for model_name, counter in counters.items():
        precision, recall, f1 = calculate_metrics(counter)
        result_rows.append(
            {
                "model_name": model_name,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "true_positive_count": counter["true_positive_count"],
                "predicted_positive_count": counter["predicted_positive_count"],
                "actual_positive_count": counter["actual_positive_count"],
                "rows_evaluated": counter["rows_evaluated"],
                "evaluation_time_seconds": counter["evaluation_time_seconds"],
            }
        )

        if model_name == NCF_MODEL_NAME:
            print(f"NCF skipped rows with unseen users/products: {counter['rows_skipped']}")

    results = pd.DataFrame(result_rows)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nTest classification summary")
    display_columns = [
        "model_name",
        "precision",
        "recall",
        "f1_score",
        "rows_evaluated",
        "evaluation_time_seconds",
    ]
    print(results[display_columns].to_string(index=False))
    print(f"\nOutput: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
