from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "results" / "improvement" / "datasets"

TRAIN_INPUT = DATASET_DIR / "all_train_clean.csv"
TEST_INPUT = DATASET_DIR / "all_test_clean.csv"
BEHAVIOR_INPUT = DATASET_DIR / "user_behavior_features.csv"

TRAIN_OUTPUT = DATASET_DIR / "train_behavior.csv"
TEST_OUTPUT = DATASET_DIR / "test_behavior.csv"


def add_behavior_columns(data, behavior_features):
    data = data.merge(behavior_features, on="user_id", how="left")

    data["discount_sensitivity"] = data["discount_sensitivity"].fillna(0)
    data["preferred_category"] = data["preferred_category"].fillna(-1)
    data["preferred_store"] = data["preferred_store"].fillna(-1)

    data["bought"] = (data["store_id"] > 0).astype(int)
    data["is_preferred_category"] = (
        data["category"] == data["preferred_category"]
    ).astype(int)

    return data


def main():
    train_data = pd.read_csv(TRAIN_INPUT)
    test_data = pd.read_csv(TEST_INPUT)
    behavior_features = pd.read_csv(BEHAVIOR_INPUT)

    train_behavior = add_behavior_columns(train_data, behavior_features)
    test_behavior = add_behavior_columns(test_data, behavior_features)

    train_behavior.to_csv(TRAIN_OUTPUT, index=False)
    test_behavior.to_csv(TEST_OUTPUT, index=False)

    print("Behavior dataset summary")
    print(f"Train rows: {len(train_behavior)}")
    print(f"Test rows: {len(test_behavior)}")
    print(f"Number of columns: {train_behavior.shape[1]}")
    print(f"Train output: {TRAIN_OUTPUT}")
    print(f"Test output: {TEST_OUTPUT}")


if __name__ == "__main__":
    main()
