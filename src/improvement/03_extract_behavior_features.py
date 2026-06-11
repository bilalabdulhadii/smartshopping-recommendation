from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "results" / "improvement" / "datasets"

TRAIN_INPUT = DATASET_DIR / "all_train_clean.csv"
OUTPUT_PATH = DATASET_DIR / "user_behavior_features.csv"


def most_frequent_value(data, column):
    return data[column].value_counts().idxmax()


def build_user_behavior_features(train_data):
    rows = []

    for user_id, user_data in train_data.groupby("user_id"):
        bought_rows = user_data[user_data["store_id"] > 0]

        if len(bought_rows) == 0:
            discount_sensitivity = 0
            preferred_category = -1
            preferred_store = -1
        else:
            discount_sensitivity = (bought_rows["special"] > 0).sum() / len(bought_rows)
            preferred_category = most_frequent_value(bought_rows, "category")
            preferred_store = most_frequent_value(bought_rows, "store_id")

        rows.append(
            {
                "user_id": user_id,
                "discount_sensitivity": discount_sensitivity,
                "preferred_category": preferred_category,
                "preferred_store": preferred_store,
            }
        )

    return pd.DataFrame(rows)


def main():
    train_data = pd.read_csv(TRAIN_INPUT)
    behavior_features = build_user_behavior_features(train_data)

    behavior_features.to_csv(OUTPUT_PATH, index=False)

    average_discount_sensitivity = behavior_features["discount_sensitivity"].mean()

    print("Behavior feature summary")
    print(f"Number of users: {len(behavior_features)}")
    print(f"Average discount_sensitivity: {average_discount_sensitivity:.4f}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
