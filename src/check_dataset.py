from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORT_PATH = PROJECT_ROOT / "reports" / "01_dataset_check.md"
EXPECTED_FILES = ("train.csv", "test.csv")


def read_header(path: Path) -> tuple[str, ...]:
    with path.open(newline="", encoding="utf-8") as file:
        return tuple(next(csv.reader(file)))


def count_data_rows(path: Path) -> int:
    with path.open(encoding="utf-8") as file:
        return max(sum(1 for _ in file) - 1, 0)


def sort_user_dir(path: Path) -> tuple[int, int | str]:
    if path.name.isdigit():
        return 0, int(path.name)
    return 1, path.name


def main() -> None:
    user_dirs = sorted((path for path in DATA_DIR.iterdir() if path.is_dir()), key=sort_user_dir)
    missing_files: list[str] = []
    headers: dict[str, set[tuple[str, ...]]] = {filename: set() for filename in EXPECTED_FILES}
    row_counts: dict[str, int] = {filename: 0 for filename in EXPECTED_FILES}

    for user_dir in user_dirs:
        for filename in EXPECTED_FILES:
            csv_path = user_dir / filename
            if not csv_path.exists():
                missing_files.append(str(csv_path.relative_to(PROJECT_ROOT)))
                continue
            headers[filename].add(read_header(csv_path))
            row_counts[filename] += count_data_rows(csv_path)

    sample_user = DATA_DIR / "8190"
    if not sample_user.exists() and user_dirs:
        sample_user = user_dirs[0]

    lines = [
        "# Dataset Check",
        "",
        f"- Data directory: `{DATA_DIR.relative_to(PROJECT_ROOT)}/`",
        f"- User folders found: `{len(user_dirs)}`",
        f"- Missing train/test files: `{len(missing_files)}`",
        f"- Total train rows: `{row_counts['train.csv']}`",
        f"- Total test rows: `{row_counts['test.csv']}`",
        f"- Unique train schemas: `{len(headers['train.csv'])}`",
        f"- Unique test schemas: `{len(headers['test.csv'])}`",
        "",
        "## Sample User",
        "",
        f"- Sample folder: `{sample_user.relative_to(PROJECT_ROOT)}`",
    ]

    for filename in EXPECTED_FILES:
        csv_path = sample_user / filename
        if csv_path.exists():
            lines.append(f"- `{filename}` columns: `{', '.join(read_header(csv_path))}`")

    if missing_files:
        lines.extend(["", "## Missing Files", ""])
        lines.extend(f"- `{path}`" for path in missing_files[:50])
        if len(missing_files) > 50:
            lines.append(f"- ... `{len(missing_files) - 50}` more")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
