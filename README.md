# PID-Based DC Motor Speed-Control Simulator

A laptop-only Python simulation of a DC motor with open-loop and closed-loop (P, PI, PID) speed control. No hardware is required.

## Problem Statement

DC motors are used in robots, fans, pumps, electric vehicles, and industrial drives. Their speed changes with load torque and supply conditions. This project models a DC motor and tests how proportional, integral, and derivative control affect speed tracking, overshoot, settling time, steady-state error, and disturbance rejection.

## Objectives

- Model an armature-controlled DC motor using its electrical and mechanical differential equations.
- Validate the model against hand-calculated steady-state values.
- Implement P, PI, and PID controllers with voltage limits and anti-windup.
- Compare controller performance using standard metrics.
- Test response to a sudden load-torque disturbance.
- Build an interactive Streamlit dashboard for tuning.

## Motor Model

Electrical equation:

    V = R*i + L*(di/dt) + Ke*w

Mechanical equation:

    J*(dw/dt) = Kt*i - B*w - T_L

Rearranged for simulation:

    di/dt = (V - R*i - Ke*w) / L
    dw/dt = (Kt*i - B*w - T_L) / J

| Symbol | Meaning | Unit |
|---|---|---|
| V | Applied voltage | V |
| R | Armature resistance | ohm |
| L | Armature inductance | H |
| i | Armature current | A |
| Ke | Back-EMF constant | V s/rad |
| Kt | Torque constant | N m/A |
| J | Rotor inertia | kg m^2 |
| B | Viscous friction | N m s/rad |
| w | Angular speed | rad/s |
| T_L | Load torque | N m |

Steady-state speed (used for validation):

    w_ss = (Kt*V - R*T_L) / (R*B + Kt*Ke)

## Controller

    e(t) = w_target - w(t)
    V(t) = Kp*e(t) + Ki*integral(e dt) + Kd*(de/dt)

The output voltage is limited (default +/-24 V) and the integrator uses anti-windup.

## Parameters Used

| Parameter | Value |
|---|---|
| R | 1.0 ohm |
| L | 0.5 H |
| Ke | 0.01 V s/rad |
| Kt | 0.01 N m/A |
| J | 0.01 kg m^2 |
| B | 0.1 N m s/rad |
| Voltage limit | +/-24 V |

These are educational values, not the specification of a particular commercial motor.

## Project Structure

    dc-motor-pid-simulator/
    |-- motor_model.py          # DC motor differential equations
    |-- pid_controller.py       # PID controller with limits and anti-windup
    |-- simulator.py            # Closed-loop simulation
    |-- performance.py          # Rise time, overshoot, settling time, error
    |-- main.py                 # Open-loop validation
    |-- proportional_test.py    # P-control comparison
    |-- app.py                  # Streamlit dashboard
    |-- requirements.txt
    |-- README.md
    |-- results/                # Graphs and CSV outputs
    `-- tests/                  # Unit tests

## Installation (Windows)

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install numpy matplotlib scipy streamlit

## How to Run

Open-loop validation:

    .\.venv\Scripts\python.exe main.py

Proportional-control comparison:

    .\.venv\Scripts\python.exe proportional_test.py

Dashboard:

    .\.venv\Scripts\python.exe -m streamlit run app.py

## Development Roadmap

- [x] Set up Python environment
- [x] Implement and validate open-loop motor model
- [x] Proportional-control test
- [ ] Add integral control (PI)
- [ ] Add derivative control and voltage limit (PID)
- [ ] Add anti-windup
- [ ] Add load-disturbance test
- [ ] Calculate performance metrics
- [ ] Compare P, PI, and PID controllers
- [ ] Build Streamlit dashboard
- [ ] Add unit tests
- [ ] Add results, screenshots, and demo video

## Validation

| Test | Expected | Simulated | Status |
|---|---|---|---|
| Open-loop speed at 12 V, no load | 1.1988 rad/s | fill in | |
| Open-loop current at 12 V, no load | 11.9880 A | fill in | |
| P control, Kp = 5 | 0.3331 rad/s | fill in | |
| P control, Kp = 20 | 0.6664 rad/s | fill in | |
| P control, Kp = 100 | 0.9090 rad/s | fill in | |

## Results

Add your graphs here:

    results/open_loop_response.png
    results/proportional_comparison.png
    results/pid_comparison.png
    results/load_disturbance.png

### Controller Comparison

| Controller | Kp | Ki | Kd | Rise time (s) | Overshoot (%) | Settling time (s) | Steady-state error |
|---|---:|---:|---:|---:|---:|---:|---:|
| P | | | | | | | |
| PI | | | | | | | |
| PID | | | | | | | |

## Key Findings

Fill in after testing, for example:

- Proportional control reduces but does not remove steady-state error.
- Integral action removes steady-state error.
- Derivative action affects overshoot and damping.
- Voltage saturation limits the achievable response.

## Limitations

- Constant motor parameters.
- No magnetic saturation, brush drop, or temperature effects.
- Ideal speed measurement without noise or delay.
- Fixed-step discrete controller.
- Simulation only; no hardware validation.

## Future Improvements

- Add sensor noise and measurement delay.
- Add automatic PID tuning.
- Add position control.
- Compare with a MATLAB/Simulink model.
- Add current limiting.
- Export automatic PDF reports.

## Technologies

Python, NumPy, SciPy, Matplotlib, Streamlit.

## Author

Your Name - Electrical Engineering Student

## License

MIT License
