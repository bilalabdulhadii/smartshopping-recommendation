from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "results" / "improvement" / "datasets"


def get_user_folders():
    return sorted(folder for folder in DATA_DIR.iterdir() if folder.is_dir())


def read_user_files(user_folders):
    train_files = []
    test_files = []

    for user_folder in user_folders:
        train_path = user_folder / "train.csv"
        test_path = user_folder / "test.csv"

        if train_path.exists() and test_path.exists():
            train_files.append(pd.read_csv(train_path))
            test_files.append(pd.read_csv(test_path))

    all_train = pd.concat(train_files, ignore_index=True)
    all_test = pd.concat(test_files, ignore_index=True)

    return all_train, all_test, len(train_files)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    user_folders = get_user_folders()
    all_train, all_test, user_count = read_user_files(user_folders)

    train_output_path = OUTPUT_DIR / "all_train.csv"
    test_output_path = OUTPUT_DIR / "all_test.csv"

    all_train.to_csv(train_output_path, index=False)
    all_test.to_csv(test_output_path, index=False)

    print("Data loading summary")
    print(f"Users found: {user_count}")
    print(f"Total train rows: {len(all_train)}")
    print(f"Total test rows: {len(all_test)}")
    print(f"Train output: {train_output_path}")
    print(f"Test output: {test_output_path}")


if __name__ == "__main__":
    main()
