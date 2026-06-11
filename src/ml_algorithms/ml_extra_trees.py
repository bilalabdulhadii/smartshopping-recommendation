import os
import time
import warnings
from pathlib import Path
from statistics import mean

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from load_data import init_directories, load_data_from_folder


warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASSIC_ML_DIR = PROJECT_ROOT / "results" / "classic_ml"
EXTRA_TREES_DIR = CLASSIC_ML_DIR / "extra_trees"
EXTRA_TREES_RESULTS_PATH = EXTRA_TREES_DIR / "extra_trees_results.csv"


def extra_trees_model(X_train, X_test, y_train, y_test):
    X_test_diminue = X_test
    X_test_diminue = X_test_diminue.values
    X_test_diminue = X_test_diminue[:, 1:-1]

    extra_trees_clf = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    extra_trees_clf.fit(X_train, y_train)
    y_pred = extra_trees_clf.predict(X_test_diminue)

    f1 = float("{0:.3f}".format(f1_score(y_test, y_pred, average="macro", zero_division=0)))
    precision = float(
        "{0:.3f}".format(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        )
    )
    recall = float(
        "{0:.3f}".format(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        )
    )

    return f1, precision, recall


def main():
    start_time = time.time()

    results = {
        "user_id": [],
        "f1_score": [],
        "precision": [],
        "recall": [],
    }

    for directory_count, directory in enumerate(init_directories("all_products"), 1):
        print(f"Processing g{directory_count} ...")

        for filename in sorted(os.listdir(directory)):
            user_path = Path(directory) / filename
            if not user_path.is_dir():
                continue

            print(filename)

            (
                X_train,
                X_test,
                y_train,
                y_test,
                moyenne_taille_paniers,
                df_X_test,
                dataset_test_diminue,
                y_test2,
            ) = load_data_from_folder(directory, filename)

            f1, precision, recall = extra_trees_model(
                X_train, X_test, y_train, y_test
            )

            results["user_id"].append(str(filename))
            results["f1_score"].append(f1)
            results["precision"].append(precision)
            results["recall"].append(recall)

    results["user_id"].append("mean")
    results["f1_score"].append(float("{0:.3f}".format(mean(results["f1_score"]))))
    results["precision"].append(float("{0:.3f}".format(mean(results["precision"]))))
    results["recall"].append(float("{0:.3f}".format(mean(results["recall"]))))

    df_results = pd.DataFrame(results)
    print(df_results)

    EXTRA_TREES_DIR.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(EXTRA_TREES_RESULTS_PATH, index=False)

    print("Extra Trees processing completed.")
    print(f"Results saved to: {EXTRA_TREES_RESULTS_PATH}")
    print(
        "--- It took "
        + str(time.time() - start_time)
        + " seconds to run Extra Trees on dataset ---"
    )


if __name__ == "__main__":
    main()
