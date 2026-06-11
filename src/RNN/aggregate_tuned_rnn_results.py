from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TUNED_RESULTS_DIR = PROJECT_ROOT / "results" / "rnn_gru_tuned"
SUMMARY_OUTPUT_PATH = TUNED_RESULTS_DIR / "tuned_rnn_summary.csv"

RUNS = [
    {
        "run_name": "run_01",
        "learning_rate": 0.0005,
        "hidden_size": 64,
        "dropout": 0.1,
        "seed": 42,
        "result_file": TUNED_RESULTS_DIR / "run_01" / "f1_score_tuned_run_01.csv",
    },
    {
        "run_name": "run_02",
        "learning_rate": 0.0005,
        "hidden_size": 128,
        "dropout": 0.2,
        "seed": 42,
        "result_file": TUNED_RESULTS_DIR / "run_02" / "f1_score_tuned_run_02.csv",
    },
    {
        "run_name": "run_03",
        "learning_rate": 0.001,
        "hidden_size": 128,
        "dropout": 0.2,
        "seed": 7,
        "result_file": TUNED_RESULTS_DIR / "run_03" / "f1_score_tuned_run_03.csv",
    },
]


def main():
    summary_rows = []

    for run in RUNS:
        result_file = run["result_file"]

        if not result_file.exists():
            print(f"Missing result file, skipping: {result_file}")
            continue

        results = pd.read_csv(result_file)

        summary_rows.append(
            {
                "run_name": run["run_name"],
                "learning_rate": run["learning_rate"],
                "hidden_size": run["hidden_size"],
                "dropout": run["dropout"],
                "seed": run["seed"],
                "mean_f1_score": results["f1_score"].mean(),
                "number_of_users": len(results),
                "result_file": str(result_file),
            }
        )

    if not summary_rows:
        raise FileNotFoundError("No tuned RNN result files were found.")

    summary = pd.DataFrame(summary_rows)
    TUNED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_OUTPUT_PATH, index=False)

    print(summary)
    print(f"Summary output path: {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
