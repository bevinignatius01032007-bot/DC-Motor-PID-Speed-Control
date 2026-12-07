from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from motor_model import motor_derivatives


PARAMETERS = {
    "R": 1.0,
    "L": 0.5,
    "Ke": 0.01,
    "Kt": 0.01,
    "J": 0.01,
    "B": 0.1,
}

TARGET_SPEED = 1.0
VOLTAGE_LIMIT = 24.0

SIMULATION_TIME = 30.0
ERROR_TOLERANCE = 0.01
CHECK_WINDOW = 2.0

# Leave False for your first run.
# Change to True only after checking the normal PI results.
RUN_LOAD_TEST = True

LOAD_START_TIME = 10.0
LOAD_TORQUE = 0.02


def derivatives(t, state, kp, ki, load_torque):
    current, speed, integral_error = state

    error = TARGET_SPEED - speed

    p_voltage = kp * error
    i_voltage = ki * integral_error
    requested_voltage = p_voltage + i_voltage

    applied_voltage = np.clip(
        requested_voltage,
        -VOLTAGE_LIMIT,
        VOLTAGE_LIMIT,
    )

    di_dt, dw_dt = motor_derivatives(
        t,
        [current, speed],
        applied_voltage,
        load_torque,
        PARAMETERS,
    )

    # Conditional integration: prevent the integral from
    # driving the voltage farther into saturation.
    pushing_high = (
        requested_voltage > VOLTAGE_LIMIT and error > 0
    )
    pushing_low = (
        requested_voltage < -VOLTAGE_LIMIT and error < 0
    )

    if ki == 0.0 or pushing_high or pushing_low:
        dz_dt = 0.0
    else:
        dz_dt = error

    return [di_dt, dw_dt, dz_dt]


def simulate(kp, ki, load_test=False):
    if load_test:
        segments = [
            (0.0, LOAD_START_TIME, 0.0),
            (LOAD_START_TIME, SIMULATION_TIME, LOAD_TORQUE),
        ]
    else:
        segments = [(0.0, SIMULATION_TIME, 0.0)]

    state = [0.0, 0.0, 0.0]
    time_parts = []
    state_parts = []
    load_parts = []

    for index, (start, end, load) in enumerate(segments):
        samples = int(round((end - start) * 200)) + 1
        time = np.linspace(start, end, samples)

        solution = solve_ivp(
            derivatives,
            (start, end),
            state,
            t_eval=time,
            args=(kp, ki, load),
            rtol=1e-8,
            atol=1e-10,
            max_step=0.02,
        )

        if not solution.success:
            raise RuntimeError(solution.message)

        state = solution.y[:, -1]
        selection = slice(None) if index == 0 else slice(1, None)

        time_parts.append(solution.t[selection])
        state_parts.append(solution.y[:, selection])
        load_parts.append(
            np.full(solution.t[selection].shape, load)
        )

    return (
        np.concatenate(time_parts),
        np.concatenate(state_parts, axis=1),
        np.concatenate(load_parts),
    )


def run_experiment(output_dir, load_test=False):
    cases = [
        ("P_only_Kp20", 20.0, 0.0),
        ("PI_Kp20_Ki5", 20.0, 5.0),
        ("PI_Kp20_Ki20", 20.0, 20.0),
        ("PI_Kp20_Ki100", 20.0, 100.0),
    ]

    prefix = "load_test" if load_test else "verification"

    fig, axes = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True
    )

    rows = []

    for label, kp, ki in cases:
        time, states, load = simulate(kp, ki, load_test)

        current, speed, integral_error = states
        error = TARGET_SPEED - speed

        p_voltage = kp * error
        i_voltage = ki * integral_error

        voltage = np.clip(
            p_voltage + i_voltage,
            -VOLTAGE_LIMIT,
            VOLTAGE_LIMIT,
        )

        tail = time >= SIMULATION_TIME - CHECK_WINDOW
        tail_max_error = np.max(np.abs(error[tail]))
        passed = tail_max_error <= ERROR_TOLERANCE

        overshoot = max(
            0.0,
            100.0 * (np.max(speed) - TARGET_SPEED)
            / TARGET_SPEED,
        )

        status = "PASS" if passed else "NOT WITHIN TOLERANCE"

        print(f"\n{label}")
        print(f"  Final speed: {speed[-1]:.6f} rad/s")
        print(f"  Final error: {error[-1]:.6f} rad/s")
        print(f"  Final voltage: {voltage[-1]:.6f} V")
        print(f"  Final P contribution: {p_voltage[-1]:.6f} V")
        print(f"  Final I contribution: {i_voltage[-1]:.6f} V")
        print(
            f"  Maximum absolute error in last "
            f"{CHECK_WINDOW:g} s: {tail_max_error:.6f} rad/s"
        )
        print(f"  Overshoot: {overshoot:.2f}%")
        print(f"  Tracking check: {status}")

        axes[0].plot(time, speed, label=label)
        axes[1].plot(time, voltage, label=label)

        np.savetxt(
            output_dir / f"{prefix}_{label}.csv",
            np.column_stack(
                (
                    time,
                    speed,
                    current,
                    voltage,
                    error,
                    p_voltage,
                    i_voltage,
                    load,
                )
            ),
            delimiter=",",
            header=(
                "time_s,speed_rad_s,current_A,voltage_V,"
                "error_rad_s,p_voltage_V,i_voltage_V,"
                "load_torque_Nm"
            ),
            comments="",
        )

        rows.append({
            "controller": label,
            "kp": kp,
            "ki": ki,
            "final_speed_rad_s": speed[-1],
            "final_error_rad_s": error[-1],
            "final_voltage_V": voltage[-1],
            "tail_max_abs_error_rad_s": tail_max_error,
            "overshoot_percent": overshoot,
            "tracking_check": status,
        })

    axes[0].axhline(
        TARGET_SPEED,
        color="black",
        linestyle="--",
        label="Target",
    )

    axes[0].axhspan(
        TARGET_SPEED - ERROR_TOLERANCE,
        TARGET_SPEED + ERROR_TOLERANCE,
        color="green",
        alpha=0.15,
        label="1% tolerance band",
    )

    if load_test:
        for axis in axes:
            axis.axvline(
                LOAD_START_TIME,
                color="gray",
                linestyle=":",
                label="Load applied",
            )

    title = (
        "P versus PI: Load Disturbance"
        if load_test
        else "P versus PI: Tracking Verification"
    )

    axes[0].set_title(title)
    axes[0].set_ylabel("Speed (rad/s)")
    axes[1].set_ylabel("Applied voltage (V)")
    axes[1].set_xlabel("Time (s)")

    for axis in axes:
        axis.grid(True)
        axis.legend(fontsize=8)

    fig.tight_layout()
    graph_path = output_dir / f"{prefix}_comparison.png"
    fig.savefig(graph_path, dpi=200)

    summary_path = output_dir / f"{prefix}_summary.csv"

    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved graph: {graph_path}")
    print(f"Saved summary: {summary_path}")


def main():
    project_dir = Path(__file__).resolve().parent
    output_dir = project_dir / "results"
    output_dir.mkdir(exist_ok=True)

    print(f"RUNNING FILE: {Path(__file__).resolve()}")
    print("P AND PI VERIFICATION")
    print(f"Target speed: {TARGET_SPEED:g} rad/s")
    print(f"Duration: {SIMULATION_TIME:g} s")
    print(f"Error tolerance: {ERROR_TOLERANCE:g} rad/s")

    run_experiment(output_dir)

    if RUN_LOAD_TEST:
        run_experiment(output_dir, load_test=True)

    plt.show()


if __name__ == "__main__":
    main()