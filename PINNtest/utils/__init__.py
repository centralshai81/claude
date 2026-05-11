
import numpy as np
import torch


def build_Ybus(n_bus, branches, baseMVA=100):
    """
    Build the nodal admittance matrix (Ybus) for the power system.
    
    Parameters:
        n_bus    : number of buses
        branches : branch data array (1-indexed buses)
                   Columns: [fbus, tbus, r, x, b] or full MATPOWER format
        baseMVA  : system MVA base (unused here, kept for API compatibility)
    
    Returns:
        Ybus : complex128 numpy array of shape (n_bus, n_bus)
    """
    Ybus = np.zeros((n_bus, n_bus), dtype=np.complex128)

    for branch in branches:
        fbus  = int(branch[0]) - 1    # convert 1-indexed to 0-indexed
        tbus  = int(branch[1]) - 1    # convert 1-indexed to 0-indexed
        r     = branch[2]
        x     = branch[3]
        b     = branch[4]
        # Handle different branch data formats
        # MATPOWER column 9 (index 8) is the transformer tap ratio
        # If not available, default to 1.0
        if len(branch) > 8:
            ratio = branch[8] if branch[8] != 0 else 1.0
        else:
            ratio = 1.0

        Z = r + 1j * x
        if abs(Z) < 1e-10:           # avoid division by zero for ideal transformers
            Y = 1e10 + 0j
        else:
            Y = 1.0 / Z

        # Standard pi-model admittance stamp with transformer ratio
        Ybus[fbus, fbus] += Y / (ratio ** 2) + 1j * b / 2
        Ybus[tbus, tbus] += Y              + 1j * b / 2
        Ybus[fbus, tbus] -= Y / ratio
        Ybus[tbus, fbus] -= Y / ratio

    return Ybus


def compute_power_injections(V, Ybus):
    S = V * np.conj(Ybus @ V)
    return np.real(S), np.imag(S)


def compute_voltage_residuals(V, Ybus, P_spec, Q_spec, v_indices, pq_indices):
    P_calc, Q_calc = compute_power_injections(V, Ybus)
    dP = P_spec[v_indices] - P_calc[v_indices]
    dQ = Q_spec[pq_indices] - Q_calc[pq_indices]
    return np.concatenate([dP, dQ])


def simulate_fault(V_normal, Ybus, fault_bus, fault_type, Rf=0.01, Xf=0.01):
    """
    Simulate a fault by modifying Ybus and solving the new power flow.
    
    The fault is modelled as an additional admittance matrix Y_fault.
    Y_total = Ybus + Y_fault
    V_fault = Y_total^{-1} * (Ybus * V_normal)
    
    Parameters:
        V_normal  : normal state voltage vector (complex)
        Ybus      : admittance matrix (complex)
        fault_bus : fault location (0-indexed)
        fault_type: '3LG', 'LG', 'LLG', or 'LL'
        Rf        : fault resistance (default 0.01)
        Xf        : fault reactance (default 0.01)
    
    Returns:
        V_fault   : voltage vector during fault
    """
    n_bus = len(V_normal)
    Zf    = Rf + 1j * Xf
    Yf    = (1.0 / Zf) if abs(Zf) > 1e-10 else 1e10
    Y_fault = np.zeros((n_bus, n_bus), dtype=np.complex128)

    if fault_type == '3LG':
        # All three phases shorted to ground at fault_bus
        # One large shunt admittance to ground
        Y_fault[fault_bus, fault_bus] = Yf

    elif fault_type == 'LG':
        # Single phase to ground
        # Zero-sequence path: factor of 3 from sequence network theory
        Y_fault[fault_bus, fault_bus] = Yf / 3.0

    elif fault_type == 'LLG':
        # Two phases to ground — DIFFERENT from LL
        # Each faulted phase has its own path to ground (Yf each)
        # Plus a phase-to-phase connection (-Yf off-diagonal)
        # Net diagonal = 2*Yf (ground path + inter-phase)
        other_bus = (fault_bus + 1) % n_bus
        Y_fault[fault_bus, fault_bus] += 2 * Yf
        Y_fault[other_bus, other_bus] += 2 * Yf
        Y_fault[fault_bus, other_bus]  = -Yf
        Y_fault[other_bus, fault_bus]  = -Yf

    elif fault_type == 'LL':
        # Two phases short together — NO ground path
        # Pure phase-to-phase connection, no shunt to ground
        other_bus = (fault_bus + 1) % n_bus
        Y_fault[fault_bus, fault_bus] += Yf    # 1*Yf (no ground path)
        Y_fault[other_bus, other_bus] += Yf    # 1*Yf (no ground path)
        Y_fault[fault_bus, other_bus]  = -Yf
        Y_fault[other_bus, fault_bus]  = -Yf

    Y_total = Ybus + Y_fault

    try:
        V_fault = np.linalg.solve(Y_total, Ybus @ V_normal)
    except np.linalg.LinAlgError:
        print(f"Warning: singular matrix for {fault_type} at bus {fault_bus}, "
              f"using fallback V = 0.5 * V_normal")
        V_fault = V_normal * 0.5

    return V_fault


def physics_loss_fn(Vm_hat, Va_hat, P_meas, Q_meas,
                    Ybus_input, lambda_physics=0.1):
    """
    Compute the physics residual loss.

    Penalises the model when its predicted voltages (Vm_hat, Va_hat)
    imply power injections that differ from the measured P_meas, Q_meas.

    Args:
        Vm_hat        : float32 tensor (batch, n_bus) — predicted voltage magnitudes
        Va_hat        : float32 tensor (batch, n_bus) — predicted voltage angles
        P_meas        : float32 tensor (batch, n_bus) — measured active power
        Q_meas        : float32 tensor (batch, n_bus) — measured reactive power
        Ybus_input    : complex64 tensor or numpy array (n_bus, n_bus)
        lambda_physics: float, weight of physics loss
    """
    device = Vm_hat.device

    # Convert Ybus to tensor if needed
    if not torch.is_tensor(Ybus_input):
        Ybus_tensor = torch.tensor(
            Ybus_input, dtype=torch.complex64, device=device
        )
    else:
        Ybus_tensor = Ybus_input.to(device)

    # Reconstruct complex voltage: V = Vm * exp(j*Va)
    # Cast Va_hat to complex for the multiplication
    V_hat = Vm_hat.to(torch.complex64) * \
            torch.exp(1j * Va_hat.to(torch.complex64))

    # Compute implied P and Q from predicted voltages
    P_hat, Q_hat = compute_power_injections_tensor(V_hat, Ybus_tensor)

    # Physics residual: how much do implied P,Q differ from measured P,Q?
    loss_p = torch.mean((P_hat - P_meas) ** 2)
    loss_q = torch.mean((Q_hat - Q_meas) ** 2)

    return lambda_physics * (loss_p + loss_q)


def compute_power_injections_tensor(V_tensor, Ybus_tensor):
    """
    Compute active (P) and reactive (Q) power injections from complex voltages.

    All operations stay in PyTorch so gradients can flow back through
    this function to the model's state_head weights.

    Args:
        V_tensor    : complex64 tensor, shape (batch_size, n_bus)
        Ybus_tensor : complex64 tensor, shape (n_bus, n_bus)

    Returns:
        P : float32 tensor, shape (batch_size, n_bus)
        Q : float32 tensor, shape (batch_size, n_bus)
    """
    # I = Ybus @ V  (batched: each row of V_tensor is one sample)
    # Equivalent to V_tensor @ Ybus.T for batch processing
    I_tensor = torch.matmul(V_tensor, Ybus_tensor.t())

    # S = V * conj(I)  →  P = real(S), Q = imag(S)
    S_tensor = V_tensor * torch.conj(I_tensor)

    P = torch.real(S_tensor).float()
    Q = torch.imag(S_tensor).float()
    return P, Q
