def motor_derivatives(t, state, voltage, load_torque, parameters):
    current, speed = state

    R = parameters["R"]
    L = parameters["L"]
    Ke = parameters["Ke"]
    Kt = parameters["Kt"]
    J = parameters["J"]
    B = parameters["B"]

    di_dt = (voltage - R * current - Ke * speed) / L
    dw_dt = (Kt * current - B * speed - load_torque) / J

    return [di_dt, dw_dt]