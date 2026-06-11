from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_PATH = PROJECT_ROOT / "results" / "improvement" / "datasets" / "test_behavior.csv"
TRAIN_DATA_PATH = PROJECT_ROOT / "results" / "improvement" / "datasets" / "train_behavior.csv"
MODELS_DIR = PROJECT_ROOT / "results" / "improvement" / "models"
OUTPUT_DIR = PROJECT_ROOT / "results" / "improvement" / "recommendations_filtered"

MAX_TOP_K = 10
CHUNK_SIZE = 500_000
NCF_BATCH_SIZE = 8192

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

OUTPUT_COLUMNS = ["model_name", "user_id", "product_id", "rank", "score", "bought"]

CLASSIC_MODELS = [
    {
        "model_name": "Logistic Regression",
        "file_name": "logistic_regression",
        "path": MODELS_DIR / "logistic_regression_model.joblib",
    },
    {
        "model_name": "Decision Tree",
        "file_name": "decision_tree",
        "path": MODELS_DIR / "decision_tree_model.joblib",
    },
    {
        "model_name": "Random Forest",
        "file_name": "random_forest",
        "path": MODELS_DIR / "random_forest_model.joblib",
    },
    {
        "model_name": "XGBoost",
        "file_name": "xgboost",
        "path": MODELS_DIR / "xgboost_model.joblib",
    },
]

NCF_MODEL_NAME = "NCF"
NCF_FILE_NAME = "ncf"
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
    required_columns = (
        ["user_id", "product_id", "bought"]
        + CLASSIC_FEATURE_COLUMNS
        + NCF_BEHAVIOR_COLUMNS
    )
    missing_columns = sorted(set(required_columns) - set(data.columns))

    if missing_columns:
        print(f"Error: missing required columns: {missing_columns}")
        raise ValueError(f"Missing required columns: {missing_columns}")


def load_previous_bought_products():
    check_file_exists(TRAIN_DATA_PATH)
    previous_bought_products = set()

    for chunk in pd.read_csv(
        TRAIN_DATA_PATH, usecols=["user_id", "product_id", "bought"], chunksize=250_000
    ):
        chunk["bought"] = pd.to_numeric(chunk["bought"], errors="coerce").fillna(0)
        bought_rows = chunk[chunk["bought"] == 1]

        previous_bought_products.update(
            zip(
                bought_rows["user_id"].astype(str),
                bought_rows["product_id"].astype(str),
            )
        )

    return previous_bought_products


def load_classic_models():
    models = []

    for model_info in CLASSIC_MODELS:
        check_file_exists(model_info["path"])
        models.append(
            {
                "model_name": model_info["model_name"],
                "file_name": model_info["file_name"],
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


def filter_candidates(data, previous_bought_products):
    category = pd.to_numeric(data["category"], errors="coerce").fillna(-1)
    preferred_category = pd.to_numeric(
        data["preferred_category"], errors="coerce"
    ).fillna(-1)
    special = pd.to_numeric(data["special"], errors="coerce").fillna(0)
    discount_sensitivity = pd.to_numeric(
        data["discount_sensitivity"], errors="coerce"
    ).fillna(0)

    category_match = category == preferred_category
    discount_match = (special > 0) & (discount_sensitivity >= 0.7)
    previous_product_match = [
        (str(user_id), str(product_id)) in previous_bought_products
        for user_id, product_id in zip(data["user_id"], data["product_id"])
    ]

    return category_match | discount_match | pd.Series(
        previous_product_match, index=data.index
    )


def predict_classic_scores(model, features):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        return probabilities[:, 1]

    return model.predict(features)


def predict_ncf_scores(data, model, user_map, product_map, device):
    user_indices = data["user_id"].astype(str).map(user_map).fillna(-1).astype(int)
    product_indices = (
        data["product_id"].astype(str).map(product_map).fillna(-1).astype(int)
    )
    valid_rows = (user_indices >= 0) & (product_indices >= 0)

    scores = np.full(len(data), -1.0, dtype=np.float32)

    if valid_rows.sum() == 0:
        return scores

    valid_user_indices = user_indices[valid_rows].to_numpy()
    valid_product_indices = product_indices[valid_rows].to_numpy()
    behavior_features = prepare_numeric_features(
        data.loc[valid_rows, :], NCF_BEHAVIOR_COLUMNS
    ).astype("float32")

    valid_scores = []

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
            valid_scores.extend(probabilities)

    scores[np.where(valid_rows)[0]] = np.array(valid_scores, dtype=np.float32)
    return scores


def get_chunk_top_candidates(data, model_name, scores):
    candidates = pd.DataFrame(
        {
            "model_name": model_name,
            "user_id": data["user_id"].values,
            "product_id": data["product_id"].values,
            "score": scores,
            "bought": data["bought"].values,
        }
    )

    candidates = candidates.sort_values(
        ["user_id", "score", "product_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )

    return candidates.groupby("user_id", as_index=False).head(MAX_TOP_K)


def deduplicate_candidates(candidates):
    return candidates.groupby(
        ["model_name", "user_id", "product_id"], as_index=False
    ).agg({"score": "max", "bought": "max"})


def choose_filtered_or_fallback(filtered_candidates, unfiltered_candidates):
    filtered_candidates = deduplicate_candidates(filtered_candidates)
    unfiltered_candidates = deduplicate_candidates(unfiltered_candidates)

    filtered_count_by_user = filtered_candidates.groupby("user_id")["product_id"].nunique()
    use_filtered_users = set(
        filtered_count_by_user[filtered_count_by_user >= MAX_TOP_K].index
    )

    selected_filtered = filtered_candidates[
        filtered_candidates["user_id"].isin(use_filtered_users)
    ]
    selected_unfiltered = unfiltered_candidates[
        ~unfiltered_candidates["user_id"].isin(use_filtered_users)
    ]

    return pd.concat([selected_filtered, selected_unfiltered], ignore_index=True)


def rank_top_k(candidates, top_k):
    ranked = candidates.sort_values(
        ["user_id", "score", "product_id"],
        ascending=[True, False, True],
        kind="mergesort",
    ).copy()
    ranked["rank"] = ranked.groupby("user_id").cumcount() + 1
    ranked = ranked[ranked["rank"] <= top_k]

    return ranked[OUTPUT_COLUMNS]


def save_recommendations(file_name, candidates):
    top5_path = OUTPUT_DIR / f"{file_name}_top5.csv"
    top10_path = OUTPUT_DIR / f"{file_name}_top10.csv"

    top10 = rank_top_k(candidates, 10)
    top5 = top10[top10["rank"] <= 5].copy()

    top5.to_csv(top5_path, index=False)
    top10.to_csv(top10_path, index=False)

    return top5_path, top10_path


def main():
    check_file_exists(TEST_DATA_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    previous_bought_products = load_previous_bought_products()
    classic_models = load_classic_models()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ncf_model, user_map, product_map = load_ncf_model(device)

    all_models = classic_models + [
        {
            "model_name": NCF_MODEL_NAME,
            "file_name": NCF_FILE_NAME,
            "model": ncf_model,
        }
    ]

    filtered_candidates = {model_info["model_name"]: [] for model_info in all_models}
    unfiltered_candidates = {model_info["model_name"]: [] for model_info in all_models}
    prediction_times = {model_info["model_name"]: 0 for model_info in all_models}
    user_ids = set()
    total_rows_processed = 0
    total_filtered_candidates = 0

    print("Generating filtered Top-K recommendations")

    for chunk_number, chunk in enumerate(pd.read_csv(TEST_DATA_PATH, chunksize=CHUNK_SIZE), 1):
        if chunk_number == 1:
            check_required_columns(chunk)

        total_rows_processed += len(chunk)
        user_ids.update(chunk["user_id"].dropna().unique())

        filter_mask = filter_candidates(chunk, previous_bought_products)
        total_filtered_candidates += int(filter_mask.sum())
        filtered_chunk = chunk[filter_mask].copy()

        print(
            f"Chunk {chunk_number}: {len(chunk)} rows, "
            f"{len(filtered_chunk)} filtered candidates"
        )

        classic_features = prepare_numeric_features(chunk, CLASSIC_FEATURE_COLUMNS)

        for model_info in classic_models:
            model_name = model_info["model_name"]
            print(f"Generating filtered recommendations for {model_name}")

            start_time = time.time()
            scores = predict_classic_scores(model_info["model"], classic_features)
            unfiltered_top = get_chunk_top_candidates(chunk, model_name, scores)
            filtered_top = get_chunk_top_candidates(
                filtered_chunk, model_name, scores[filter_mask.to_numpy()]
            )
            prediction_times[model_name] += time.time() - start_time

            unfiltered_candidates[model_name].append(unfiltered_top)
            filtered_candidates[model_name].append(filtered_top)

        print(f"Generating filtered recommendations for {NCF_MODEL_NAME}")
        start_time = time.time()
        ncf_scores = predict_ncf_scores(chunk, ncf_model, user_map, product_map, device)
        ncf_unfiltered_top = get_chunk_top_candidates(chunk, NCF_MODEL_NAME, ncf_scores)
        ncf_filtered_top = get_chunk_top_candidates(
            filtered_chunk, NCF_MODEL_NAME, ncf_scores[filter_mask.to_numpy()]
        )
        prediction_times[NCF_MODEL_NAME] += time.time() - start_time

        unfiltered_candidates[NCF_MODEL_NAME].append(ncf_unfiltered_top)
        filtered_candidates[NCF_MODEL_NAME].append(ncf_filtered_top)

    number_of_users = len(user_ids)
    print(f"Rows processed: {total_rows_processed}")
    print(f"Filtered candidates: {total_filtered_candidates}")
    print(f"Number of users: {number_of_users}")

    summary_rows = []

    for model_info in all_models:
        model_name = model_info["model_name"]
        file_name = model_info["file_name"]
        print(f"Saving filtered Top-K recommendations for {model_name}")

        start_time = time.time()
        model_filtered = pd.concat(filtered_candidates[model_name], ignore_index=True)
        model_unfiltered = pd.concat(unfiltered_candidates[model_name], ignore_index=True)
        selected_candidates = choose_filtered_or_fallback(model_filtered, model_unfiltered)
        top5_path, top10_path = save_recommendations(file_name, selected_candidates)
        prediction_times[model_name] += time.time() - start_time

        print(
            f"{model_name} prediction/top-k generation time: "
            f"{prediction_times[model_name]:.2f} seconds"
        )
        print(f"Top-5 output: {top5_path}")
        print(f"Top-10 output: {top10_path}")

        summary_rows.append(
            {
                "model_name": model_name,
                "number_of_users": number_of_users,
                "number_of_rows_processed": total_rows_processed,
                "number_of_filtered_candidates": total_filtered_candidates,
                "prediction_time_seconds": prediction_times[model_name],
                "top5_output_path": str(top5_path),
                "top10_output_path": str(top10_path),
            }
        )

    summary_path = OUTPUT_DIR / "filtered_topk_generation_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Filtered Top-K generation summary: {summary_path}")


if __name__ == "__main__":
    main()
