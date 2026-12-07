from pathlib import Path
import csv

import numpy as np


TARGET_SPEED = 1.0
LOAD_START = 10.0
TOLERANCE = 0.01


def recovery_time(time, speed):
    # Only examine the response after the load is applied.
    post_load = time >= LOAD_START
    post_time = time[post_load]
    post_speed = speed[post_load]

    outside_band = (
        np.abs(TARGET_SPEED - post_speed) > TOLERANCE
    )

    if not np.any(outside_band):
        return 0.0

    last_outside = np.flatnonzero(outside_band)[-1]

    if last_outside == len(post_time) - 1:
        return None

    return post_time[last_outside + 1] - LOAD_START


def analyse_file(path, label):
    data = np.genfromtxt(
        path,
        delimiter=",",
        names=True,
    )

    time = data["time_s"]
    speed = data["speed_rad_s"]
    voltage = data["voltage_V"]

    before_load = time < LOAD_START
    after_load = time >= LOAD_START
    final_window = time >= time[-1] - 2.0

    startup_peak = np.max(speed[before_load])

    overshoot_percent = max(
        0.0,
        100.0 * (startup_peak - TARGET_SPEED)
        / TARGET_SPEED,
    )

    minimum_loaded_speed = np.min(speed[after_load])

    tail_max_error = np.max(
        np.abs(TARGET_SPEED - speed[final_window])
    )

    recovery = recovery_time(time, speed)

    row = {
        "controller": label,
        "final_speed_rad_s": float(speed[-1]),
        "final_error_rad_s": float(
            TARGET_SPEED - speed[-1]
        ),
        "startup_overshoot_percent": float(
            overshoot_percent
        ),
        "minimum_speed_after_load_rad_s": float(
            minimum_loaded_speed
        ),
        "recovery_time_s": (
            recovery if recovery is not None
            else "Not recovered"
        ),
        "final_voltage_V": float(voltage[-1]),
        "final_2s_max_abs_error_rad_s": float(
            tail_max_error
        ),
        "tracking_check": (
            "PASS" if tail_max_error <= TOLERANCE
            else "FAIL"
        ),
    }

    print(f"\n{label}")
    print("-" * 40)
    print(f"Final speed: {speed[-1]:.6f} rad/s")
    print(
        f"Final error: "
        f"{TARGET_SPEED - speed[-1]:.6f} rad/s"
    )
    print(f"Startup overshoot: {overshoot_percent:.2f}%")
    print(
        f"Minimum speed after load: "
        f"{minimum_loaded_speed:.6f} rad/s"
    )

    if recovery is None:
        print("Recovery time: Not recovered within simulation")
    else:
        print(f"Recovery time after load: {recovery:.3f} s")

    print(f"Final voltage: {voltage[-1]:.6f} V")
    print(f"Tracking check: {row['tracking_check']}")

    return row


def main():
    results_dir = (
        Path(__file__).resolve().parent / "results"
    )

    cases = [
        ("load_test_p.csv", "P only"),
        ("load_test_pi.csv", "PI"),
    ]

    missing = [
        filename
        for filename, _ in cases
        if not (results_dir / filename).exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing result files: "
            + ", ".join(missing)
            + ". Run load_test.py first."
        )

    rows = []

    for filename, label in cases:
        rows.append(
            analyse_file(results_dir / filename, label)
        )

    summary_path = results_dir / "load_performance_summary.csv"

    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved summary: {summary_path}")
    print(
        "\nRecovery means entering the 1% target band "
        "and staying inside it for the rest of the saved run."
    )


if __name__ == "__main__":
    main()