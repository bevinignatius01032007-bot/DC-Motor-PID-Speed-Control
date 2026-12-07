from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from motor_model import motor_derivatives


def main():
    # Educational example, not parameters of a specific purchased motor.
    parameters = {
        "R": 1.0,       # Resistance: ohm
        "L": 0.5,       # Inductance: H
        "Ke": 0.01,     # Back-EMF constant: V s/rad
        "Kt": 0.01,     # Torque constant: N m/A
        "J": 0.01,      # Rotor inertia: kg m^2
        "B": 0.1,       # Viscous friction: N m s/rad
    }

    voltage = 12.0
    load_torque = 0.0
    duration = 5.0

    time = np.linspace(0.0, duration, 1001)
    initial_state = [0.0, 0.0]

    solution = solve_ivp(
        fun=motor_derivatives,
        t_span=(0.0, duration),
        y0=initial_state,
        t_eval=time,
        args=(voltage, load_torque, parameters),
        rtol=1e-8,
        atol=1e-10,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    current = solution.y[0]
    speed = solution.y[1]

    R = parameters["R"]
    Ke = parameters["Ke"]
    Kt = parameters["Kt"]
    B = parameters["B"]

    expected_speed = (
        Kt * voltage - R * load_torque
    ) / (R * B + Kt * Ke)

    expected_current = (voltage - Ke * expected_speed) / R

    print("OPEN-LOOP MOTOR TEST")
    print(f"Applied voltage: {voltage:.2f} V")
    print(f"Load torque: {load_torque:.3f} N m")
    print()
    print(f"Speed at {duration:.1f} s: {speed[-1]:.4f} rad/s")
    print(f"Theoretical steady speed: {expected_speed:.4f} rad/s")
    print()
    print(f"Current at {duration:.1f} s: {current[-1]:.4f} A")
    print(f"Theoretical steady current: {expected_current:.4f} A")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(solution.t, speed, label="Simulated speed")
    axes[0].axhline(
        expected_speed,
        color="red",
        linestyle="--",
        label="Theoretical steady speed",
    )
    axes[0].set_ylabel("Speed (rad/s)")
    axes[0].set_title("DC Motor: Open-Loop Response to 12 V")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(solution.t, current, color="green")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Current (A)")
    axes[1].grid(True)

    fig.tight_layout()

    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(exist_ok=True)

    fig.savefig(
        output_dir / "open_loop_response.png",
        dpi=200,
    )

    np.savetxt(
        output_dir / "open_loop_data.csv",
        np.column_stack((solution.t, current, speed)),
        delimiter=",",
        header="time_s,current_A,speed_rad_s",
        comments="",
    )

    plt.show()


if __name__ == "__main__":
    main()