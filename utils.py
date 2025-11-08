from functools import partial
from pathlib import Path

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert


def UpdatePseudoSpectralRegularGridIsotropic(p_old, p_curr, Vp, kx, kz, dt):
    """Leapfrog update using the standard pseudo-spectral Laplacian."""
    u_hat = cp.fft.rfft2(p_curr)
    lap_hat = -(kx*kx + kz*kz) * u_hat
    lap = cp.fft.irfft2(lap_hat, s=p_curr.shape).real
    return 2.0 * p_curr - p_old + (Vp**2) * (dt**2) * lap


def UpdatePseudoSpectralRegularGridIsotropicInplace(
    p_old,
    p_curr,
    out,
    *,
    Vp_sq,
    dt2,
    spectral_mul,
    workspace,
):
    """Leapfrog update that writes into preallocated buffers to limit allocations."""
    u_hat = cp.fft.rfft2(p_curr)
    cp.multiply(-spectral_mul, u_hat, out=workspace["kspace"])
    workspace["lap"][...] = cp.fft.irfft2(workspace["kspace"], s=p_curr.shape).real
    cp.multiply(workspace["lap"], Vp_sq, out=workspace["lap"])
    workspace["lap"] *= dt2
    cp.multiply(p_curr, 2.0, out=out)
    out -= p_old
    out += workspace["lap"]

    ## 4th order update
    u_hat = cp.fft.rfft2(workspace["lap"])
    cp.multiply(-spectral_mul, u_hat, out=workspace["kspace"])
    workspace["lap"][...] = cp.fft.irfft2(workspace["kspace"], s=p_curr.shape).real
    cp.multiply(workspace["lap"], Vp_sq, out=workspace["lap"])
    workspace["lap"] *= dt2/12.
    out += workspace["lap"]

    return out


def UpdatePseudoSpectralVariableDensityRegularGridIsotropic(p_old, p_curr, Vp, Rho, kx, kz, dt):
    """Leapfrog update using the standard pseudo-spectral Laplacian."""
    
    Pk = cp.fft.rfft2(p_curr)

    # grad p (do NOT derive uz from ux)
    Ux = cp.fft.irfft2(1j * kx * Pk, s=p_curr.shape).real
    Uz = cp.fft.irfft2(1j * kz * Pk, s=p_curr.shape).real
    
    qx = cp.fft.rfft2(Ux/Rho)
    qz = cp.fft.rfft2(Uz/Rho)

    lap = cp.fft.irfft2(1.0j * kx * qx + 1.0j * kz * qz, s=p_curr.shape).real

    return 2.0 * p_curr - p_old + Vp**2 * Rho * dt**2 * lap


def UpdatePseudoSpectralRegularGridVTI(
    p_old,
    p_curr,
    Vp_h2,
    Vp_nmo2,
    KX,
    KZ,
    dt,
):
    """Leapfrog update for the VTI pseudo-spectral formulation."""
    u_hat = cp.fft.rfft2(p_curr)

    kx2 = KX * KX
    kz2 = KZ * KZ
    kr2 = kx2 + kz2

    p_xx = -cp.fft.irfft2(u_hat * kx2, s=p_curr.shape).real
    p_zz = -cp.fft.irfft2(u_hat * kz2, s=p_curr.shape).real

    frac = cp.zeros_like(kr2)
    mask = kr2 != 0
    frac[mask] = (kx2[mask] * kz2[mask]) / kr2[mask]
    mix = cp.fft.irfft2(u_hat * frac, s=p_curr.shape).real

    rhs = (dt * dt) * (Vp_nmo2 * p_zz + (Vp_nmo2 - Vp_h2) * mix + Vp_h2 * p_xx)

    ## 4th order update
    u_hat = cp.fft.rfft2(rhs)

    p_xx = -cp.fft.irfft2(u_hat * kx2, s=p_curr.shape).real
    p_zz = -cp.fft.irfft2(u_hat * kz2, s=p_curr.shape).real

    frac = cp.zeros_like(kr2)
    mask = kr2 != 0
    frac[mask] = (kx2[mask] * kz2[mask]) / kr2[mask]
    mix = cp.fft.irfft2(u_hat * frac, s=p_curr.shape).real

    rhs2 = (dt * dt/12.) * (Vp_nmo2 * p_zz + (Vp_nmo2 - Vp_h2) * mix + Vp_h2 * p_xx)

    return 2.0 * p_curr - p_old + rhs + rhs2


def UpdatePseudoSpectralRegularGridTTI(
    p_old,
    p_curr,
    Vp_h2,
    Vp_nmo2,
    theta,
    KX,
    KZ,
    dt,
):
    """Leapfrog update for the TTI pseudo-spectral formulation."""
    u_hat = cp.fft.rfft2(p_curr)

    kx2 = KX * KX
    kz2 = KZ * KZ

    p_xx = -cp.fft.irfft2(u_hat * kx2, s=p_curr.shape).real
    p_zz = -cp.fft.irfft2(u_hat * kz2, s=p_curr.shape).real
    p_xz = -cp.fft.irfft2(u_hat * KZ * KX, s=p_curr.shape).real

    cz = cp.cos(theta)
    cx = cp.sin(theta)
    p_tilt = cz**2 * p_zz + cx**2 * p_xx + 2 * cz * cx * p_xz

    q_field = p_zz + p_xx - p_tilt
    q_hat = cp.fft.rfft2(q_field)
    denom = kx2 + kz2
    denom[0, 0] = 1.0  # avoid divide by zero

    q_xz = -q_hat * KZ * KX / denom
    q_zz = -q_hat * kz2 / denom
    q_xx = -q_hat * kx2 / denom
    q_xz[0, 0] = 0.0
    q_zz[0, 0] = 0.0
    q_xx[0, 0] = 0.0

    q_xz_field = cp.fft.irfft2(q_xz, s=p_curr.shape).real
    q_zz_field = cp.fft.irfft2(q_zz, s=p_curr.shape).real
    q_xx_field = cp.fft.irfft2(q_xx, s=p_curr.shape).real

    h_field = cz**2 * q_zz_field + cx**2 * q_xx_field + 2 * cz * cx * q_xz_field

    rhs = Vp_nmo2 * p_tilt + Vp_h2 * q_field + (Vp_nmo2 - Vp_h2) * h_field
    return 2.0 * p_curr - p_old + (dt * dt) * rhs


def UpdatePseudoAnalyticalRegularGridISO(
    p_old,
    p_curr,
    out,
    *,
    Vp_sq,
    dt2,
    weight,
    weight_complement,
    F_K_max,
    F_K_min,
    workspace,
):
    """In-place pseudo-analytical update that reuses FFT work buffers."""
    u_hat = cp.fft.rfft2(p_curr)

    cp.multiply(F_K_max, u_hat, out=workspace["kspace"])
    workspace["lap"][...] = cp.fft.irfft2(workspace["kspace"], s=p_curr.shape).real
    cp.multiply(workspace["lap"], Vp_sq, out=workspace["lap"])
    workspace["lap"] *= dt2
    cp.multiply(workspace["lap"], weight, out=workspace["lap"])

    if cp.any(weight < 0) or cp.any(weight > 1):
        print(
            "Warning: pseudo-analytical weight outside [0,1]",
            float(weight.min()),
            float(weight.max()),
        )

    cp.multiply(p_curr, 2.0, out=out)
    out -= p_old
    out += workspace["lap"]

    if F_K_min is not None and weight_complement is not None:
        cp.multiply(F_K_min, u_hat, out=workspace["kspace"])
        workspace["lap"][...] = cp.fft.irfft2(workspace["kspace"], s=p_curr.shape).real
        cp.multiply(workspace["lap"], Vp_sq, out=workspace["lap"])
        workspace["lap"] *= dt2
        if cp.any(weight_complement < 0) or cp.any(weight_complement > 1):
            print(
                "Warning: pseudo-analytical comp-weight outside [0,1]",
                float(weight_complement.min()),
                float(weight_complement.max()),
            )

        cp.multiply(workspace["lap"], weight_complement, out=workspace["lap"])
        out += workspace["lap"]

    return out

def UpdatePseudoAnalyticalRegularGridVTI(p_old, p_curr, Vp_h2, Vp_nmo2, vh_refs, v_nmo2_refs, vz_refs, dt, kx, kz):
    """Pseudo-analytical update with blending between min/max reference velocities."""

    # Forward FFT once
    Pk = cp.fft.rfft2(p_curr) 
    kr = cp.sqrt(kx*kx + kz*kz)
    kr[0, 0] = 1.0  # avoid divide by zero when normalizing direction cosines

    nx = kx/kr
    nx[0, 0] = 0.0

    nz = kz/kr
    nz[0, 0] = 0.0
    kr = cp.sqrt(kx*kx + kz*kz)

    acc = cp.zeros_like(p_curr)

    def blend(param, refs, idx):
        if len(refs) == 1:
            return cp.ones_like(param)
        low, high = refs[0], refs[1]
        if np.isclose(high, low):
            return cp.ones_like(param)
        t = cp.clip((param - low) / (high - low), 0.0, 1.0)
        return t if idx == 1 else (1.0 - t)

    for i, vh2 in enumerate(vh_refs):
        w_vh = blend(Vp_h2, vh_refs, i)

        for j, vn2 in enumerate(v_nmo2_refs):
            w_vn = blend(Vp_nmo2, v_nmo2_refs, j)

            for k, vz2 in enumerate(vz_refs):
                w_vz = blend(Vp_nmo2 - Vp_h2, vz_refs, k)
                weight = w_vh * w_vn * w_vz

                # v_phase^2(n) on the unit sphere:
                vphase2 = vn2*nz**2 + (vz2*(nx**2)*(nz**2)) + vh2*nx**2

                F = (2.0*cp.cos(kr * cp.sqrt(cp.maximum(vphase2, 0.0))*dt) - 2.0) / (dt*dt)          # (Nz, Nx//2+1)

                y = cp.fft.irfft2(F * Pk, s=p_curr.shape).real      # corner response
                acc += weight * y                                   # trilinear blend in x-space



    # Standard leapfrog with pseudo-Laplacian already embedded in 'acc'
    p_next = 2.0 * p_curr - p_old + (dt*dt) * acc
    return p_next

def UpdateFD_8thorder(p_old, p_curr, Vp, dx, dz, dt):
    # 8th-order FD coefficients for second derivative
    c0 = -205.0 / 72.0
    c1 = 8.0 / 5.0
    c2 = -1.0 / 5.0
    c3 = 8.0 / 315.0
    c4 = -1.0 / 560.0

    # Second derivative in x (axis=1)
    d2u_dx2 = (
        c4 * cp.roll(p_curr, -4, axis=1) +
        c3 * cp.roll(p_curr, -3, axis=1) +
        c2 * cp.roll(p_curr, -2, axis=1) +
        c1 * cp.roll(p_curr, -1, axis=1) +
        c0 * p_curr +
        c1 * cp.roll(p_curr, 1, axis=1) +
        c2 * cp.roll(p_curr, 2, axis=1) +
        c3 * cp.roll(p_curr, 3, axis=1) +
        c4 * cp.roll(p_curr, 4, axis=1)
    ) / (dx ** 2)

    # Second derivative in z (axis=0)
    d2u_dz2 = (
        c4 * cp.roll(p_curr, -4, axis=0) +
        c3 * cp.roll(p_curr, -3, axis=0) +
        c2 * cp.roll(p_curr, -2, axis=0) +
        c1 * cp.roll(p_curr, -1, axis=0) +
        c0 * p_curr +
        c1 * cp.roll(p_curr, 1, axis=0) +
        c2 * cp.roll(p_curr, 2, axis=0) +
        c3 * cp.roll(p_curr, 3, axis=0) +
        c4 * cp.roll(p_curr, 4, axis=0)
    ) / (dz ** 2)

    # Time stepping (acoustic wave equation)
    p_new = 2.0 * p_curr - p_old + (Vp ** 2) * (dt ** 2) * (d2u_dx2 + d2u_dz2)

    return p_new


def _is_235_smooth(value: int) -> bool:
    """Return True if value's prime factors are limited to 2, 3, and 5."""
    if value <= 0:
        return False
    for prime in (2, 3, 5):
        while value % prime == 0:
            value //= prime
    return value == 1


def _next_235_smooth(value: int) -> int:
    """Return the smallest integer >= value whose factors are only 2, 3, or 5."""
    candidate = max(1, value)
    while not _is_235_smooth(candidate):
        candidate += 1
    return candidate


def add_extended_borders(velocity_model_cpu, n_border):
    """
    Adds extended borders to a velocity model on the CPU.
    The sides are extended laterally, the top/bottom are extended,
    and the final padded grid is enlarged (if needed) so both axes are
    5-smooth numbers (2^a * 3^b * 5^c), which improves FFT performance.
    Extra padding beyond the requested n_border is distributed to keep
    the model centered.

    Args:
        velocity_model_cpu (np.ndarray): The input 2D velocity model on the CPU.
        n_border (int): The number of cells to add for the border on all sides.

    Returns:
        np.ndarray: The new, padded velocity model on the CPU.
    """
    if n_border == 0:
        return velocity_model_cpu
        
    print(f"Adding {n_border}-cell extended borders to the model...")
    Nz, Nx = velocity_model_cpu.shape
    base_Nz = Nz + 2 * n_border
    base_Nx = Nx + 2 * n_border

    target_Nz = _next_235_smooth(base_Nz)
    target_Nx = _next_235_smooth(base_Nx)

    extra_rows = target_Nz - base_Nz
    extra_cols = target_Nx - base_Nx

    pad_top = n_border + extra_rows // 2
    pad_bottom = target_Nz - pad_top - Nz
    pad_left = n_border + extra_cols // 2
    pad_right = target_Nx - pad_left - Nx

    # Create the new padded array
    padded_model = np.zeros((target_Nz, target_Nx), dtype=np.float32)

    # --- Step 1: Copy the original model into the center ---
    padded_model[pad_top : pad_top + Nz, pad_left : pad_left + Nx] = velocity_model_cpu

    # --- Step 2: Extend the sides laterally ---
    left_border = velocity_model_cpu[:, 0:1]  # Shape (Nz, 1)
    padded_model[pad_top : pad_top + Nz, :pad_left] = left_border

    right_border = velocity_model_cpu[:, -1:]  # Shape (Nz, 1)
    padded_model[pad_top : pad_top + Nz, pad_left + Nx :] = right_border

    # --- Step 3: Extend the top and bottom, including the new corners ---
    top_border = padded_model[pad_top : pad_top + 1, :]
    padded_model[:pad_top, :] = top_border

    bottom_border = padded_model[pad_top + Nz - 1 : pad_top + Nz, :]
    padded_model[pad_top + Nz :, :] = bottom_border

    print("Border padding finished.")
    return padded_model, pad_top, pad_left


def _lanczos_kernel(x, a):
    """Lanczos kernel evaluated at x with support parameter a."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    mask = np.abs(x) < 1e-12
    out[mask] = 1.0
    mask = ~mask
    z = x[mask]
    lanc = a * np.sin(np.pi * z) * np.sin(np.pi * z / a)
    denom = (np.pi**2) * (z**2)
    out[mask] = lanc / denom
    out[np.abs(x) >= a] = 0.0
    return out


def _resample_axis_lanczos(data, dx_old, dx_new, axis, a=3):
    """Resample a 2D array along a single axis using Lanczos interpolation."""
    if np.isclose(dx_old, dx_new):
        return data

    data = np.asarray(data, dtype=np.float32)
    data = np.moveaxis(data, axis, 0)
    n_old = data.shape[0]
    rest_shape = data.shape[1:]
    length = (n_old - 1) * dx_old
    n_new = int(round(length / dx_new)) + 1

    positions = np.linspace(0, length, n_new) / dx_old
    center_idx = np.floor(positions).astype(int)
    kernel_support = a
    offsets = np.arange(-kernel_support + 1, kernel_support + 1)
    neighbor_idx = center_idx[:, None] + offsets[None, :]

    rel = positions[:, None] - neighbor_idx
    weights = _lanczos_kernel(rel, kernel_support)

    valid = (neighbor_idx >= 0) & (neighbor_idx < n_old)
    weights *= valid

    weight_sum = weights.sum(axis=1, keepdims=True)
    weight_sum[weight_sum == 0] = 1.0

    result = np.zeros((n_new,) + rest_shape, dtype=np.float32)
    for i, offset in enumerate(offsets):
        idx = np.clip(neighbor_idx[:, i], 0, n_old - 1)
        contrib = data[idx, ...]
        w = weights[:, i].reshape((n_new,) + (1,) * len(rest_shape))
        result += w * contrib

    result /= weight_sum.reshape((n_new,) + (1,) * len(rest_shape))
    result = np.moveaxis(result, 0, axis)
    return result.astype(np.float32, copy=False)


def resample_model(model, dx_old, dz_old, dx_new, dz_new, a=3):
    """
    Resample a 2D model to new spacings using separable Lanczos interpolation.

    Args:
        model (np.ndarray): Input model sampled on (dz_old, dx_old) grid.
        dx_old, dz_old (float): Original sampling intervals.
        dx_new, dz_new (float): Desired sampling intervals.
        a (int, optional): Lanczos window size; larger smooths more high-k energy.

    Returns:
        np.ndarray: Resampled model on the (dz_new, dx_new) grid.
    """
    resampled = _resample_axis_lanczos(model, dx_old, dx_new, axis=1, a=a)
    resampled = _resample_axis_lanczos(resampled, dz_old, dz_new, axis=0, a=a)
    return resampled

def wavelet_ricker(nt, freq, dt, time_init, time_lag, amp):
    """Return a Ricker wavelet centered at time_init (time_lag kept for API parity)."""
    del time_lag
    fc = freq / (3.0 * np.sqrt(np.pi))
    t = np.arange(nt) * dt - time_init
    wavelet = -amp * (2.0 * np.pi * (np.pi * fc * t) ** 2 - 1.0) * np.exp(
        -np.pi * (np.pi * fc * t) ** 2
    )
    return wavelet


def load_velocity_model(path: Path, nz: int, nx: int, n_border: int) -> np.ndarray:
    """Read velocity grid from binary file and extend with absorbing borders."""
    model = np.fromfile(path, dtype=np.float32).reshape((nz, nx), order="C")
    return model


def prepare_fft_operators(
    nz: int,
    nx: int,
    dx: float,
    dz: float
):
    """Pre-compute wavenumber grids and their squared magnitudes."""
    kx = 2.0 * np.pi * np.fft.rfftfreq(nx, d=dx)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=dz)
    kx_grid, kz_grid = np.meshgrid(kx, kz, indexing="xy")
    KX = cp.asarray(kx_grid, dtype=cp.float32)
    KZ = cp.asarray(kz_grid, dtype=cp.float32)
    spectral_mul = KX**2 + KZ**2

    return KX, KZ, spectral_mul


def build_sources(
    nt: int,
    fcut: float,
    dt: float,
    time_lag: float,
    amplitude: float,
    dx: float,
    dz: float,
):
    """Create Ricker wavelet and its Hilbert transform on GPU."""
    ricker = wavelet_ricker(
        nt=nt,
        freq=fcut,
        dt=dt,
        time_init=time_lag,
        time_lag=0.0,
        amp=amplitude,
    )
    ricker = (dt * dt / (dx * dz)) * np.asarray(ricker, dtype=np.float32)
    analytic = hilbert(ricker).imag.astype(np.float32, copy=False)
    source = cp.asarray(ricker, dtype=cp.float32)
    source_hilbert = cp.asarray(analytic, dtype=cp.float32)
    return source, source_hilbert


def create_workspace(shape, method, dtype=cp.float32):
    """Allocate reusable buffers needed by specific propagation kernels."""
    nz, nx = shape
    workspace = {}
    if method in {"PSTD_ISO_CB", "PSTD_ISO_RG", "PA_ISO_RG"}:
        workspace["lap"] = cp.empty((nz, nx), dtype=dtype)
        workspace["kspace"] = cp.empty((nz, nx // 2 + 1), dtype=cp.complex64)
    elif method == "FDTD_ISO_RG":
        workspace["dx"] = cp.empty((nz, nx), dtype=dtype)
        workspace["dz"] = cp.empty((nz, nx), dtype=dtype)
    return workspace


def build_absorbing_mask(shape, npml: int = 20, alpha: float = 3.0, dtype=cp.float32):
    """Precompute a separable damping mask for a given grid shape."""
    nz, nx = shape
    damp_x = np.ones(nx, dtype=np.float32)
    damp_z = np.ones(nz, dtype=np.float32)

    for i in range(npml):
        val = np.exp(-alpha * ((npml - i) / npml) ** 2)
        damp_x[i] *= val
        damp_x[-i - 1] *= val
        damp_z[i] *= val
        damp_z[-i - 1] *= val

    mask = damp_z[:, None] * damp_x[None, :]
    return cp.asarray(mask, dtype=dtype)


def apply_absorbing_boundary(field, mask=None, npml: int = 20, alpha: float = 3.0):
    """Apply a damping mask in place; build one on demand if needed."""
    if mask is None:
        mask = build_absorbing_mask(field.shape, npml=npml, alpha=alpha, dtype=field.dtype)
    field *= mask
    return field


def setup_visualization(initial_field):
    """Initialize a live Matplotlib view of the wavefield."""
    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(cp.asnumpy(initial_field), cmap="gray_r", origin="upper")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title("t = 0.0 s")
    return fig, ax, im


def update_visualization(im, ax, wavefield, timestep: int, dt: float):
    """Refresh the displayed wavefield every few iterations."""
    arr = cp.asnumpy(wavefield)
    im.set_data(arr)
    # mx = float(np.max(np.abs(arr))) or 1e-10
    mx = 1e-9
    im.set_clim(-mx, mx)
    ax.set_title(f"Pseudospectral wave equation t = {timestep * dt:.3f} s")
    plt.pause(0.001)


def plot_seismogram(seismogram):
    """Render recorded traces with percentile-based clipping."""
    data = seismogram.get()
    clip = np.percentile(data, 99)
    plt.figure(figsize=(16,8))
    plt.title("Seismogram")
    plt.imshow(
        data,
        vmin=-clip,
        vmax=clip,
        aspect="auto",
        cmap="gray_r",
    )
    plt.colorbar()
    plt.tight_layout()
    plt.show()


def cleanup_gpu(*arrays):
    """Release CuPy allocations and cached FFT plans."""
    for arr in arrays:
        del arr
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    cp.fft.config.clear_plan_cache()
    print("GPU memory and FFT plans cleared.")


def build_wavefield_stepper(
    method: str,
    *,
    Vp,
    Rho,
    vh2,
    v_nmo2,
    theta,
    kx,
    kz,
    dt,
    c_min,
    c_max,
    vh_refs,
    v_nmo2_refs,
    vz_refs,
    dx,
    dz,
    workspace=None,
    spectral_mul=None,
    weight=None,
    weight_complement=None,
    F_K_min=None,
    F_K_max=None,
):
    """Return the appropriate propagation kernel for the requested method."""
    if method == "PSTD_ISO_RG":
        if spectral_mul is None:
            raise ValueError("spectral_mul is required for PSTD_ISO_CB.")
        if workspace is None or "lap" not in workspace or "kspace" not in workspace:
            raise ValueError("Workspace with 'lap' and 'kspace' buffers required for PSTD_ISO_CB.")
        return partial(
            UpdatePseudoSpectralRegularGridIsotropicInplace,
            Vp_sq=cp.square(Vp),
            dt2=dt * dt,
            spectral_mul=spectral_mul,
            workspace=workspace,
        )
    if method == "PSTD_TTI_RG":
        return partial(
            UpdatePseudoSpectralRegularGridTTI,
            Vp_h2=vh2,
            Vp_nmo2=v_nmo2,
            theta=theta,
            KX=kx,
            KZ=kz,
            dt=dt,
        )
    if method == "PSTD_VTI_RG":
        return partial(
            UpdatePseudoSpectralRegularGridVTI,
            Vp_h2=vh2,
            Vp_nmo2=v_nmo2,
            KX=kx,
            KZ=kz,
            dt=dt,
        )
    # if method == "PSTD_ISO_RG":
    #     return partial(
    #         UpdatePseudoSpectralRegularGridIsotropic,
    #         Vp=Vp,
    #         kx=kx,
    #         kz=kz,
    #         dt=dt,
    #     )
    if method == "PSTD_ISO_RG_VD":
        return partial(
            UpdatePseudoSpectralVariableDensityRegularGridIsotropic,
            Vp=Vp,
            Rho=Rho,
            kx=kx,
            kz=kz,
            dt=dt,
        )
    if method == "PA_ISO_RG":
        if workspace is None or "lap" not in workspace or "kspace" not in workspace:
            raise ValueError("Workspace with 'lap' and 'kspace' buffers required for PA_ISO_RG.")
        if F_K_max is None:
            raise ValueError("F_K_max array required for PA_ISO_RG.")
        return partial(
            UpdatePseudoAnalyticalRegularGridISO,
            Vp_sq=cp.square(Vp),
            dt2=dt * dt,
            weight=weight if weight is not None else cp.ones_like(Vp),
            weight_complement=weight_complement,
            F_K_max=F_K_max,
            F_K_min=F_K_min,
            workspace=workspace,
        )
    if method == "PA_VTI_RG":
        return partial(
            UpdatePseudoAnalyticalRegularGridVTI,
            dt=dt,
            Vp_h2=vh2,
            Vp_nmo2=v_nmo2,
            vh_refs=vh_refs,
            v_nmo2_refs=v_nmo2_refs,
            vz_refs=vz_refs,
            kx=kx,
            kz=kz,
        )
    if method == "FDTD_ISO_RG":
        return partial(UpdateFD_8thorder, Vp=Vp, dx=dx, dz=dz, dt=dt)
    raise ValueError(f"Unknown wavefield update method '{method}'")
