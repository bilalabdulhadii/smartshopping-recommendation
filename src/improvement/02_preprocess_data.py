from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "results" / "improvement" / "datasets"

TRAIN_INPUT = DATASET_DIR / "all_train.csv"
TEST_INPUT = DATASET_DIR / "all_test.csv"

TRAIN_OUTPUT = DATASET_DIR / "all_train_clean.csv"
TEST_OUTPUT = DATASET_DIR / "all_test_clean.csv"

STORE_COLUMNS = [f"store_avlb_{i}" for i in range(1, 11)]

REQUIRED_COLUMNS = [
    "user_id",
    "order_id",
    "order_number",
    "product_id",
    "name",
    "reordered",
    "category",
    "price",
    "special",
    "brand",
    "distance_moyenne",
    "group",
    "store_id",
] + STORE_COLUMNS

NUMERIC_COLUMNS = [
    "user_id",
    "order_id",
    "order_number",
    "product_id",
    "reordered",
    "category",
    "price",
    "special",
    "distance_moyenne",
    "group",
    "store_id",
] + STORE_COLUMNS


def check_required_columns(data, file_name):
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing_columns:
        raise ValueError(f"{file_name} is missing columns: {missing_columns}")


def clean_data(data, file_name):
    check_required_columns(data, file_name)

    rows_before = len(data)
    data = data.drop_duplicates().copy()
    rows_after_duplicates = len(data)

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data[column] = data[column].fillna(0)

    negative_special_count = int((data["special"] < 0).sum())
    data.loc[data["special"] < 0, "special"] = 0

    text_columns = [column for column in data.columns if column not in NUMERIC_COLUMNS]
    for column in text_columns:
        data[column] = data[column].fillna("unknown")

    removed_duplicates = rows_before - rows_after_duplicates
    return data, removed_duplicates, negative_special_count


def main():
    train_data = pd.read_csv(TRAIN_INPUT)
    test_data = pd.read_csv(TEST_INPUT)

    train_clean, train_duplicates, train_negative_special = clean_data(
        train_data, "all_train.csv"
    )
    test_clean, test_duplicates, test_negative_special = clean_data(
        test_data, "all_test.csv"
    )

    train_clean.to_csv(TRAIN_OUTPUT, index=False)
    test_clean.to_csv(TEST_OUTPUT, index=False)

    print("Preprocessing summary")
    print(f"Train rows after cleaning: {len(train_clean)}")
    print(f"Test rows after cleaning: {len(test_clean)}")
    print(f"Train duplicate rows removed: {train_duplicates}")
    print(f"Test duplicate rows removed: {test_duplicates}")
    print(f"Train negative special values fixed: {train_negative_special}")
    print(f"Test negative special values fixed: {test_negative_special}")
    print(f"Train output: {TRAIN_OUTPUT}")
    print(f"Test output: {TEST_OUTPUT}")


if __name__ == "__main__":
    main()
