from pathlib import Path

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

LOAD_START = 10.0
LOAD_TORQUE = 0.02
END_TIME = 30.0


def closed_loop_derivatives(t, state, kp, ki, load):
    current, speed, integral_error = state

    error = TARGET_SPEED - speed
    requested_voltage = kp * error + ki * integral_error

    voltage = np.clip(
        requested_voltage,
        -VOLTAGE_LIMIT,
        VOLTAGE_LIMIT,
    )

    di_dt, dw_dt = motor_derivatives(
        t,
        [current, speed],
        voltage,
        load,
        PARAMETERS,
    )

    # Stop integration if it would push farther into saturation.
    pushing_high = (
        requested_voltage > VOLTAGE_LIMIT and error > 0
    )
    pushing_low = (
        requested_voltage < -VOLTAGE_LIMIT and error < 0
    )

    if ki == 0 or pushing_high or pushing_low:
        integral_derivative = 0.0
    else:
        integral_derivative = error

    return [di_dt, dw_dt, integral_derivative]


def simulate(kp, ki):
    # First segment: no external load.
    time_before = np.linspace(0.0, LOAD_START, 2001)

    before = solve_ivp(
        closed_loop_derivatives,
        (0.0, LOAD_START),
        [0.0, 0.0, 0.0],
        t_eval=time_before,
        args=(kp, ki, 0.0),
        rtol=1e-8,
        atol=1e-10,
        max_step=0.02,
    )

    if not before.success:
        raise RuntimeError(before.message)

    # Second segment: apply the load, preserving all states.
    time_after = np.linspace(LOAD_START, END_TIME, 4001)

    after = solve_ivp(
        closed_loop_derivatives,
        (LOAD_START, END_TIME),
        before.y[:, -1],
        t_eval=time_after,
        args=(kp, ki, LOAD_TORQUE),
        rtol=1e-8,
        atol=1e-10,
        max_step=0.02,
    )

    if not after.success:
        raise RuntimeError(after.message)

    time = np.concatenate((before.t, after.t[1:]))
    states = np.concatenate(
        (before.y, after.y[:, 1:]),
        axis=1,
    )

    return time, states


def main():
    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(exist_ok=True)

    controllers = [
        ("P only", 20.0, 0.0, "p"),
        ("PI", 20.0, 20.0, "pi"),
    ]

    fig, axes = plt.subplots(
        3, 1, figsize=(11, 10), sharex=True
    )

    print("LOAD-DISTURBANCE TEST")
    print(f"Running: {Path(__file__).resolve()}")
    print(f"Target: {TARGET_SPEED:g} rad/s")
    print(
        f"Load: {LOAD_TORQUE:g} N m "
        f"applied at {LOAD_START:g} s"
    )

    for label, kp, ki, filename in controllers:
        time, states = simulate(kp, ki)

        current, speed, integral_error = states
        error = TARGET_SPEED - speed

        voltage = np.clip(
            kp * error + ki * integral_error,
            -VOLTAGE_LIMIT,
            VOLTAGE_LIMIT,
        )

        load = np.where(
            time >= LOAD_START,
            LOAD_TORQUE,
            0.0,
        )

        # Verify tracking over the entire final two seconds.
        final_window = time >= END_TIME - 2.0
        maximum_error = np.max(
            np.abs(error[final_window])
        )
        passed = maximum_error <= 0.01

        print(f"\n{label}: Kp={kp:g}, Ki={ki:g}")
        print(f"Final speed: {speed[-1]:.6f} rad/s")
        print(f"Final error: {error[-1]:.6f} rad/s")
        print(f"Final voltage: {voltage[-1]:.6f} V")
        print(
            "Maximum absolute error in final 2 seconds: "
            f"{maximum_error:.6f} rad/s"
        )
        print(
            "Within 1% of target: "
            + ("YES" if passed else "NO")
        )

        axes[0].plot(time, speed, label=label)
        axes[1].plot(time, voltage, label=label)

        np.savetxt(
            output_dir / f"load_test_{filename}.csv",
            np.column_stack(
                (time, speed, current, voltage, error, load)
            ),
            delimiter=",",
            header=(
                "time_s,speed_rad_s,current_A,"
                "voltage_V,error_rad_s,load_torque_Nm"
            ),
            comments="",
        )

    axes[0].axhline(
        TARGET_SPEED,
        color="black",
        linestyle="--",
        label="Target speed",
    )
    axes[0].set_title("P versus PI: Load-Disturbance Test")
    axes[0].set_ylabel("Speed (rad/s)")

    axes[1].set_ylabel("Applied voltage (V)")

    axes[2].step(
        time,
        load,
        where="post",
        color="black",
        label="External load",
    )
    axes[2].set_ylabel("Load torque (N m)")
    axes[2].set_xlabel("Time (s)")

    for axis in axes:
        axis.axvline(
            LOAD_START,
            color="gray",
            linestyle=":",
        )
        axis.grid(True)
        axis.legend()

    fig.tight_layout()

    graph_path = output_dir / "load_test_comparison.png"
    fig.savefig(graph_path, dpi=200)

    print(f"\nSaved graph: {graph_path}")
    print(f"Saved CSV files in: {output_dir}")

    plt.show()


if __name__ == "__main__":
    main()