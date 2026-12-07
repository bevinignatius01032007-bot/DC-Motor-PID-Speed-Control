from pathlib import Path
import csv


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "final_report"


def experiment_group(relative_path):
    parts = relative_path.parts

    if "robustness" in parts:
        return "Parameter variation"

    if any(part.startswith("speed_validation_") for part in parts):
        return "Different target speeds"

    if relative_path.name == "pi_vs_pid_summary.csv":
        return "PI versus PID"

    if relative_path.name in {
        "load_test_summary.csv",
        "load_performance_summary.csv",
    }:
        return "Load disturbance"

    if relative_path.name == "verification_summary.csv":
        return "Tracking verification"

    return "Other"


def main():
    if not RESULTS_DIR.exists():
        raise FileNotFoundError(
            "The results folder was not found. "
            "Run this script from your existing project."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_paths = sorted(
        path
        for path in RESULTS_DIR.rglob("*.csv")
        if "summary" in path.stem.lower()
        and OUTPUT_DIR not in path.parents
    )

    if not summary_paths:
        raise FileNotFoundError(
            "No summary CSV files were found in results."
        )

    combined_rows = []
    all_fields = [
        "experiment_group",
        "source_file",
        "source_row",
    ]
    files_read = []

    for path in summary_paths:
        relative_path = path.relative_to(RESULTS_DIR)

        with path.open(
            "r",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames:
                continue

            # Read only summary files produced by the earlier scripts.
            if "controller" not in reader.fieldnames:
                continue

            for field in reader.fieldnames:
                if field not in all_fields:
                    all_fields.append(field)

            row_count = 0

            for row_number, row in enumerate(reader, start=2):
                if not any(
                    str(value).strip()
                    for value in row.values()
                    if value is not None
                ):
                    continue

                combined_rows.append({
                    **row,
                    "experiment_group": experiment_group(relative_path),
                    "source_file": str(relative_path),
                    "source_row": row_number,
                })
                row_count += 1

            files_read.append((relative_path, row_count))

    if not combined_rows:
        raise ValueError(
            "Summary files were found, but none contained "
            "controller result rows."
        )

    combined_path = OUTPUT_DIR / "all_experiment_results.csv"

    with combined_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_fields,
        )
        writer.writeheader()
        writer.writerows(combined_rows)

    image_paths = sorted(RESULTS_DIR.rglob("*.png"))
    inventory_path = OUTPUT_DIR / "results_inventory.txt"

    with inventory_path.open("w", encoding="utf-8") as file:
        file.write("SUMMARY FILES COLLECTED\n\n")

        for relative_path, row_count in files_read:
            file.write(f"{relative_path}: {row_count} rows\n")

        file.write("\nAVAILABLE PNG GRAPHS\n\n")

        for path in image_paths:
            file.write(str(path.relative_to(RESULTS_DIR)) + "\n")

        file.write(
            "\nNOTES\n"
            "- Rows are copied from existing summaries.\n"
            "- Metrics are not recalculated or normalized.\n"
            "- Blank fields mean that a source summary "
            "did not provide that metric.\n"
            "- Some experiments may overlap; do not treat "
            "duplicate runs as independent evidence.\n"
        )

    print(f"Summary files collected: {len(files_read)}")
    print(f"Result rows collected: {len(combined_rows)}")
    print(f"Graphs found: {len(image_paths)}")
    print(f"\nCombined table: {combined_path}")
    print(f"Inventory: {inventory_path}")

    print("\nCollected files:")
    for relative_path, row_count in files_read:
        print(f"  {relative_path}: {row_count} rows")


if __name__ == "__main__":
    main()