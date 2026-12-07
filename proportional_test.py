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

TARGET_SPEED = 1.0      # rad/s
VOLTAGE_LIMIT = 24.0    # V
LOAD_TORQUE = 0.0       # N m


def closed_loop_derivatives(t, state, kp):
    current, speed = state

    error = TARGET_SPEED - speed
    requested_voltage = kp * error

    applied_voltage = np.clip(
        requested_voltage,
        -VOLTAGE_LIMIT,
        VOLTAGE_LIMIT,
    )

    return motor_derivatives(
        t,
        state,
        applied_voltage,
        LOAD_TORQUE,
        PARAMETERS,
    )


def main():
    time = np.linspace(0.0, 5.0, 2001)
    gains = [5.0, 20.0, 100.0]

    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True
    )

    print("PROPORTIONAL SPEED-CONTROL TEST")
    print(f"Target speed: {TARGET_SPEED:.2f} rad/s")
    print(f"Voltage limit: +/-{VOLTAGE_LIMIT:.1f} V")

    for kp in gains:
        solution = solve_ivp(
            fun=closed_loop_derivatives,
            t_span=(time[0], time[-1]),
            y0=[0.0, 0.0],
            t_eval=time,
            args=(kp,),
            rtol=1e-8,
            atol=1e-10,
        )

        if not solution.success:
            raise RuntimeError(solution.message)

        current = solution.y[0]
        speed = solution.y[1]

        error = TARGET_SPEED - speed
        voltage = np.clip(
            kp * error,
            -VOLTAGE_LIMIT,
            VOLTAGE_LIMIT,
        )

        # No-load equilibrium, provided voltage is not saturated.
        denominator = (
            PARAMETERS["R"] * PARAMETERS["B"]
            + PARAMETERS["Kt"] * PARAMETERS["Ke"]
            + PARAMETERS["Kt"] * kp
        )

        theoretical_speed = (
            PARAMETERS["Kt"] * kp * TARGET_SPEED
        ) / denominator

        print(f"\nKp = {kp:g}")
        print(f"Final speed: {speed[-1]:.4f} rad/s")
        print(
            f"Theoretical steady speed: "
            f"{theoretical_speed:.4f} rad/s"
        )
        print(f"Final error: {error[-1]:.4f} rad/s")

        axes[0].plot(
            time, speed, label=f"Kp = {kp:g}"
        )
        axes[1].plot(
            time, voltage, label=f"Kp = {kp:g}"
        )

        np.savetxt(
            output_dir / f"p_control_kp_{kp:g}.csv",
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
    axes[0].set_title("DC Motor: Proportional Control")
    axes[0].set_ylabel("Speed (rad/s)")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Applied voltage (V)")
    axes[1].grid(True)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(
        output_dir / "proportional_comparison.png",
        dpi=200,
    )

    plt.show()


if __name__ == "__main__":
    main()