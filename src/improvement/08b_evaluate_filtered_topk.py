from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RECOMMENDATION_DIR = PROJECT_ROOT / "results" / "improvement" / "recommendations_filtered"
TEST_DATA_PATH = PROJECT_ROOT / "results" / "improvement" / "datasets" / "test_behavior.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "improvement" / "evaluation_filtered"

SUMMARY_OUTPUT_PATH = OUTPUT_DIR / "filtered_topk_metrics.csv"
USER_METRICS_OUTPUT_PATH = OUTPUT_DIR / "filtered_topk_user_metrics.csv"

RECOMMENDATION_FILES = [
    ("Logistic Regression", 5, "logistic_regression_top5.csv"),
    ("Logistic Regression", 10, "logistic_regression_top10.csv"),
    ("Decision Tree", 5, "decision_tree_top5.csv"),
    ("Decision Tree", 10, "decision_tree_top10.csv"),
    ("Random Forest", 5, "random_forest_top5.csv"),
    ("Random Forest", 10, "random_forest_top10.csv"),
    ("XGBoost", 5, "xgboost_top5.csv"),
    ("XGBoost", 10, "xgboost_top10.csv"),
    ("NCF", 5, "ncf_top5.csv"),
    ("NCF", 10, "ncf_top10.csv"),
]

REQUIRED_RECOMMENDATION_COLUMNS = [
    "model_name",
    "user_id",
    "product_id",
    "rank",
    "score",
    "bought",
]


def check_file_exists(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def check_recommendation_columns(data, path):
    missing_columns = [
        column
        for column in REQUIRED_RECOMMENDATION_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        print(f"Error: {path} is missing columns: {missing_columns}")
        raise ValueError(f"{path} is missing columns: {missing_columns}")


def calculate_actual_bought_counts():
    check_file_exists(TEST_DATA_PATH)

    actual_bought_counts = {}

    for chunk in pd.read_csv(
        TEST_DATA_PATH, usecols=["user_id", "bought"], chunksize=500_000
    ):
        chunk["bought"] = pd.to_numeric(chunk["bought"], errors="coerce").fillna(0)
        bought_rows = chunk[chunk["bought"] == 1].copy()
        bought_rows["user_id_key"] = bought_rows["user_id"].astype(str)
        chunk_counts = bought_rows.groupby("user_id_key").size()

        for user_id, count in chunk_counts.items():
            actual_bought_counts[user_id] = actual_bought_counts.get(user_id, 0) + int(
                count
            )

    return actual_bought_counts


def calculate_user_metrics(recommendations, model_name, top_k, actual_bought_counts):
    recommendations = recommendations.copy()
    recommendations["bought"] = pd.to_numeric(
        recommendations["bought"], errors="coerce"
    ).fillna(0)

    user_rows = []

    for user_id, user_data in recommendations.groupby("user_id", sort=False):
        user_id_key = str(user_id)
        bought_recommended_count = int((user_data["bought"] == 1).sum())
        actual_bought_count = actual_bought_counts.get(user_id_key, 0)

        precision_at_k = bought_recommended_count / top_k

        if actual_bought_count > 0:
            recall_at_k = bought_recommended_count / actual_bought_count
        else:
            recall_at_k = 0

        if precision_at_k + recall_at_k > 0:
            f1_at_k = (
                2
                * precision_at_k
                * recall_at_k
                / (precision_at_k + recall_at_k)
            )
        else:
            f1_at_k = 0

        hit_rate_at_k = 1 if bought_recommended_count > 0 else 0

        user_rows.append(
            {
                "model_name": model_name,
                "K": top_k,
                "user_id": user_id,
                "precision_at_k": precision_at_k,
                "recall_at_k": recall_at_k,
                "f1_at_k": f1_at_k,
                "hit_rate_at_k": hit_rate_at_k,
                "bought_recommended_count": bought_recommended_count,
                "actual_bought_count": actual_bought_count,
            }
        )

    return pd.DataFrame(user_rows)


def summarize_metrics(user_metrics):
    return {
        "model_name": user_metrics["model_name"].iloc[0],
        "K": int(user_metrics["K"].iloc[0]),
        "number_of_users": len(user_metrics),
        "mean_precision_at_k": user_metrics["precision_at_k"].mean(),
        "mean_recall_at_k": user_metrics["recall_at_k"].mean(),
        "mean_f1_at_k": user_metrics["f1_at_k"].mean(),
        "mean_hit_rate_at_k": user_metrics["hit_rate_at_k"].mean(),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Calculating actual bought counts from test_behavior.csv")
    actual_bought_counts = calculate_actual_bought_counts()
    print(f"Users with bought products in test set: {len(actual_bought_counts)}")

    all_user_metrics = []
    summary_rows = []

    for model_name, top_k, file_name in RECOMMENDATION_FILES:
        recommendation_path = RECOMMENDATION_DIR / file_name
        check_file_exists(recommendation_path)

        print(f"Evaluating filtered {model_name} Top-{top_k}")
        recommendations = pd.read_csv(recommendation_path)
        check_recommendation_columns(recommendations, recommendation_path)

        user_metrics = calculate_user_metrics(
            recommendations, model_name, top_k, actual_bought_counts
        )
        all_user_metrics.append(user_metrics)
        summary_rows.append(summarize_metrics(user_metrics))

    summary = pd.DataFrame(summary_rows)
    user_metrics_output = pd.concat(all_user_metrics, ignore_index=True)

    summary.to_csv(SUMMARY_OUTPUT_PATH, index=False)
    user_metrics_output.to_csv(USER_METRICS_OUTPUT_PATH, index=False)

    print("\nFiltered Top-K evaluation summary")
    display_columns = [
        "model_name",
        "K",
        "mean_precision_at_k",
        "mean_recall_at_k",
        "mean_f1_at_k",
        "mean_hit_rate_at_k",
    ]
    print(summary[display_columns].to_string(index=False))

    print(f"\nSummary output: {SUMMARY_OUTPUT_PATH}")
    print(f"User-level output: {USER_METRICS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
