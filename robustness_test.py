from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from motor_model import motor_derivatives

CASE_NAME = "higher_friction"

PARAMETERS = {
    "R": 1.0,
    "L": 0.5,
    "Ke": 0.01,
    "Kt": 0.01,
    "J": 0.01,
    "B": 0.12,
}

TARGET_SPEED = 1.0
VOLTAGE_LIMIT = 24.0

KP = 20.0
KI = 20.0
KD_VALUES = [0.0, 2.0]

FILTER_TIME = 0.02

LOAD_START = 10.0
LOAD_TORQUE = 0.02
END_TIME = 30.0

TOLERANCE = 0.01


def controller_values(state, kd):
    current, speed, integral_error, filtered_speed = state

    error = TARGET_SPEED - speed

    estimated_speed_derivative = (
        speed - filtered_speed
    ) / FILTER_TIME

    p_voltage = KP * error
    i_voltage = KI * integral_error
    d_voltage = -kd * estimated_speed_derivative

    requested_voltage = p_voltage + i_voltage + d_voltage

    applied_voltage = np.clip(
        requested_voltage,
        -VOLTAGE_LIMIT,
        VOLTAGE_LIMIT,
    )

    return (
        error,
        requested_voltage,
        applied_voltage,
        estimated_speed_derivative,
        p_voltage,
        i_voltage,
        d_voltage,
    )


def closed_loop_derivatives(t, state, kd, load):
    current, speed, integral_error, filtered_speed = state

    (
        error,
        requested_voltage,
        applied_voltage,
        estimated_speed_derivative,
        _,
        _,
        _,
    ) = controller_values(state, kd)

    di_dt, dw_dt = motor_derivatives(
        t,
        [current, speed],
        applied_voltage,
        load,
        PARAMETERS,
    )

    pushing_high = (
        requested_voltage > VOLTAGE_LIMIT and error > 0
    )
    pushing_low = (
        requested_voltage < -VOLTAGE_LIMIT and error < 0
    )

    dz_dt = 0.0 if pushing_high or pushing_low else error

    # Low-pass filtered measurement:
    # FILTER_TIME * d(filtered_speed)/dt + filtered_speed = speed
    dfiltered_dt = estimated_speed_derivative

    return [di_dt, dw_dt, dz_dt, dfiltered_dt]


def simulate(kd):
    segments = [
        (0.0, LOAD_START, 0.0),
        (LOAD_START, END_TIME, LOAD_TORQUE),
    ]

    state = [0.0, 0.0, 0.0, 0.0]
    time_parts = []
    state_parts = []
    load_parts = []

    for index, (start, end, load) in enumerate(segments):
        samples = int(round((end - start) * 200)) + 1
        time = np.linspace(start, end, samples)

        solution = solve_ivp(
            closed_loop_derivatives,
            (start, end),
            state,
            t_eval=time,
            args=(kd, load),
            rtol=1e-8,
            atol=1e-10,
            max_step=0.01,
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


def recovery_time(time, speed):
    post_load = time >= LOAD_START
    post_time = time[post_load]
    post_speed = speed[post_load]

    outside = np.abs(TARGET_SPEED - post_speed) > TOLERANCE

    if not np.any(outside):
        return 0.0

    last_outside = np.flatnonzero(outside)[-1]

    if last_outside == len(post_time) - 1:
        return None

    return float(post_time[last_outside + 1] - LOAD_START)


def main():
    output_dir = (
    Path(__file__).resolve().parent
    / "results"
    / "robustness"
    / CASE_NAME
)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 11))
    print(f"\nMotor case: {CASE_NAME}")
    print(f"J = {PARAMETERS['J']}")
    print(f"B = {PARAMETERS['B']}")

    rows = []

    print("PI VERSUS FILTERED PID COMPARISON")
    print(f"Kp = {KP:g}, Ki = {KI:g}")
    print(f"Derivative filter time = {FILTER_TIME:g} s")

    for kd in KD_VALUES:
        time, states, load = simulate(kd)

        current, speed, integral_error, filtered_speed = states

        (
            error,
            requested_voltage,
            voltage,
            estimated_derivative,
            p_voltage,
            i_voltage,
            d_voltage,
        ) = controller_values(states, kd)

        label = "PI: Kd = 0" if kd == 0 else f"PID: Kd = {kd:g}"

        before_load = time < LOAD_START
        after_load = time >= LOAD_START
        tail = time >= END_TIME - 2.0

        startup_overshoot = max(
            0.0,
            100.0 * (
                np.max(speed[before_load]) - TARGET_SPEED
            ) / TARGET_SPEED,
        )

        minimum_speed = float(np.min(speed[after_load]))

        target_dip_percent = max(
            0.0,
            100.0 * (
                TARGET_SPEED - minimum_speed
            ) / TARGET_SPEED,
        )

        recovery = recovery_time(time, speed)
        tail_error = float(np.max(np.abs(error[tail])))
        passed = tail_error <= TOLERANCE

        print(f"\n{label}")
        print(f"Final speed: {speed[-1]:.6f} rad/s")
        print(f"Final error: {error[-1]:.6f} rad/s")
        print(f"Startup overshoot: {startup_overshoot:.2f}%")
        print(f"Maximum post-load dip below target: {target_dip_percent:.2f}%")
        print(
            "Recovery time: "
            + (
                f"{recovery:.3f} s after load"
                if recovery is not None
                else "Not recovered within simulation"
            )
        )
        print(f"Final voltage: {voltage[-1]:.6f} V")
        print(f"Tracking check: {'PASS' if passed else 'FAIL'}")

        rows.append({
            "controller": label,
            "kp": KP,
            "ki": KI,
            "kd": kd,
            "filter_time_s": FILTER_TIME,
            "final_speed_rad_s": float(speed[-1]),
            "final_error_rad_s": float(error[-1]),
            "startup_overshoot_percent": startup_overshoot,
            "post_load_dip_percent": target_dip_percent,
            "recovery_time_s": (
                recovery if recovery is not None
                else "Not recovered"
            ),
            "final_voltage_V": float(voltage[-1]),
            "final_2s_max_abs_error_rad_s": tail_error,
            "tracking_check": "PASS" if passed else "FAIL",
        })

        axes[0].plot(time, speed, label=label)
        axes[1].plot(time, speed, label=label)
        axes[2].plot(time, voltage, label=label)

        np.savetxt(
            output_dir / f"pid_comparison_kd_{kd:g}.csv",
            np.column_stack((
                time,
                speed,
                current,
                voltage,
                error,
                p_voltage,
                i_voltage,
                d_voltage,
                load,
            )),
            delimiter=",",
            header=(
                "time_s,speed_rad_s,current_A,voltage_V,"
                "error_rad_s,p_voltage_V,i_voltage_V,"
                "d_voltage_V,load_torque_Nm"
            ),
            comments="",
        )

    for axis in axes[:2]:
        axis.axhline(
            TARGET_SPEED,
            color="black",
            linestyle="--",
            label="Target",
        )
        axis.axhspan(
            TARGET_SPEED - TOLERANCE,
            TARGET_SPEED + TOLERANCE,
            color="green",
            alpha=0.12,
        )
        axis.set_ylabel("Speed (rad/s)")

    axes[0].set_title("Startup: PI versus filtered PID")
    axes[0].set_xlim(0.0, 5.0)

    axes[1].set_title("Load recovery: load applied at 10 s")
    axes[1].set_xlim(9.0, 20.0)
    axes[1].axvline(LOAD_START, color="gray", linestyle=":")

    axes[2].set_title("Applied voltage over the complete run")
    axes[2].set_ylabel("Voltage (V)")
    axes[2].set_xlim(0.0, END_TIME)
    axes[2].axvline(LOAD_START, color="gray", linestyle=":")

    for axis in axes:
        axis.set_xlabel("Time (s)")
        axis.grid(True)
        axis.legend(fontsize=8)

    fig.tight_layout()

    graph_path = output_dir / "pi_vs_pid_comparison.png"
    fig.savefig(graph_path, dpi=200)

    summary_path = output_dir / "pi_vs_pid_summary.csv"

    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved graph: {graph_path}")
    print(f"Saved summary: {summary_path}")

    plt.show()


if __name__ == "__main__":
    main()