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
LOAD_TORQUE = 0.0


def pi_closed_loop_derivatives(t, state, kp, ki):
    current, speed, integral_error = state

    error = TARGET_SPEED - speed

    requested_voltage = kp * error + ki * integral_error

    applied_voltage = np.clip(
        requested_voltage,
        -VOLTAGE_LIMIT,
        VOLTAGE_LIMIT,
    )

    motor_state = [current, speed]

    current_derivative, speed_derivative = motor_derivatives(
        t,
        motor_state,
        applied_voltage,
        LOAD_TORQUE,
        PARAMETERS,
    )

    integral_derivative = error

    return [
        current_derivative,
        speed_derivative,
        integral_derivative,
    ]


def main():
    time = np.linspace(0.0, 5.0, 2001)

    kp = 20.0
    ki_values = [5.0, 20.0, 100.0]

    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True
    )

    print("PI SPEED-CONTROL TEST")
    print(f"Target speed: {TARGET_SPEED:.2f} rad/s")
    print(f"Kp: {kp:g}")

    for ki in ki_values:
        solution = solve_ivp(
            fun=pi_closed_loop_derivatives,
            t_span=(time[0], time[-1]),
            y0=[0.0, 0.0, 0.0],
            t_eval=time,
            args=(kp, ki),
            rtol=1e-8,
            atol=1e-10,
        )

        if not solution.success:
            raise RuntimeError(solution.message)

        current = solution.y[0]
        speed = solution.y[1]
        integral_error = solution.y[2]

        error = TARGET_SPEED - speed

        voltage = np.clip(
            kp * error + ki * integral_error,
            -VOLTAGE_LIMIT,
            VOLTAGE_LIMIT,
        )

        print(f"\nKi = {ki:g}")
        print(f"Final speed: {speed[-1]:.4f} rad/s")
        print(f"Final error: {error[-1]:.6f} rad/s")

        axes[0].plot(
            time,
            speed,
            label=f"Kp = {kp:g}, Ki = {ki:g}",
        )

        axes[1].plot(
            time,
            voltage,
            label=f"Kp = {kp:g}, Ki = {ki:g}",
        )

        np.savetxt(
            output_dir / f"pi_control_ki_{ki:g}.csv",
            np.column_stack(
                (time, speed, current, voltage, error)
            ),
            delimiter=",",
            header=(
                "time_s,speed_rad_s,current_A,"
                "voltage_V,error_rad_s"
            ),
            comments="",
        )

    axes[0].axhline(
        TARGET_SPEED,
        color="black",
        linestyle="--",
        label="Target speed",
    )

    axes[0].set_title("DC Motor: PI Speed Control")
    axes[0].set_ylabel("Speed (rad/s)")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Applied voltage (V)")
    axes[1].grid(True)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(
        output_dir / "pi_control_comparison.png",
        dpi=200,
    )

    plt.show()


if __name__ == "__main__":
    main()