#%%
from pathlib import Path
import sys

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np

from utils import (
    add_extended_borders,
    apply_absorbing_boundary,
    build_absorbing_mask,
    build_sources,
    build_wavefield_stepper,
    cleanup_gpu,
    create_workspace,
    load_velocity_model,
    plot_seismogram,
    prepare_fft_operators,
    setup_visualization,
    update_visualization,
    resample_model,
)

MODEL_PATH = Path("/home/ammir/Desktop/Prog/Suite/2D/Models/SaltModel_Nx676_Nz261.bin")
PLOT_INTERVAL = 50
UPDATE_METHOD = "PSTD_ISO_CB"
# UPDATE_METHOD = "PA_ISO_RG"

def main():
    print("Python:", sys.version)
    cp.cuda.Device().synchronize()

    dx = 6.25
    dz = 6.25
    nz = 1801
    nx = 12596
    n_border = 80

    dt_PA = 0.005
    dt_pstd_iso_4thorder = 0.004
    dt = dt_pstd_iso_4thorder

    tmax = 6.0

    PLOT_INTERVAL=int(0.06/dt)

    nt = int(tmax / dt) + 1

    time_lag = 0.2
    max_amplitude = 1.0
    fcut = 15.

    theta = np.deg2rad(30.0)

    sponge_args = {"npml": n_border, "alpha": 0.2}

    # model_path = "/home/ammir/Desktop/Seismic Dataset/BP Benchmark 2007/BP2007_vp_Nx12596_Nz1801_dx6.25_dz6.25.bin"
    model_path = MODEL_PATH
    velocity_cpu = load_velocity_model(model_path, nz, nx, n_border)
    
    # init = int(25000/dx)
    # end = int(40000./dz)

    init = 0
    end = nz

    velocity_cpu=velocity_cpu[:,init:end+1]
    
    model_path = "/home/ammir/Desktop/Seismic Dataset/BP Benchmark 2007/BP2007_epsilon_Nx12596_Nz1801_dx6.25_dz6.25.bin"
    epsilon = load_velocity_model(model_path, nz, nx, n_border)[:,init:end+1]

    model_path = "/home/ammir/Desktop/Seismic Dataset/BP Benchmark 2007/BP2007_delta_Nx12596_Nz1801_dx6.25_dz6.25.bin"
    delta = load_velocity_model(model_path, nz, nx, n_border)[:,init:end+1]

    model_path = "/home/ammir/Desktop/Seismic Dataset/BP Benchmark 2007/BP2007_theta_Nx12596_Nz1801_dx6.25_dz6.25.bin"
    theta = np.deg2rad(load_velocity_model(model_path, nz, nx, n_border)[:,init:end+1])

    velocity_cpu = resample_model(velocity_cpu, dx, dz, 4*dx, 4*dz)
    epsilon = resample_model(epsilon, dx, dz, 4*dx, 4*dz)
    delta = resample_model(delta, dx, dz, 4*dx, 4*dz)
    theta = resample_model(theta, dx, dz, 4*dx, 4*dz)

    # velocity_cpu[:,:]=2000.
    # epsilon[:,:]=0.2
    # delta[:,:]=0.1
    # theta[:,:]

    dx = 4*dx
    dz = 4*dz

    nz,nx = velocity_cpu.shape
    velocity_cpu, pad_top, pad_left = add_extended_borders(velocity_cpu, n_border)
    epsilon, pad_top, pad_left = add_extended_borders(epsilon, n_border)
    delta, pad_top, pad_left = add_extended_borders(delta, n_border)
    theta, pad_top, pad_left = add_extended_borders(theta, n_border)

    # velocity_cpu[:,:]=1500

    nzz, nxx = velocity_cpu.shape
    c_min = velocity_cpu.min()
    c_max = velocity_cpu.max()

    needs_anisotropy = UPDATE_METHOD in {"PSTD_TTI_RG", "PSTD_VTI_RG", "PA_VTI_RG"}

    if needs_anisotropy:
        vh2_cpu = (velocity_cpu * (1.0 + 2.0 * epsilon)) ** 2
        v_nmo2_cpu = (velocity_cpu * (1.0 + 2.0 * delta)) ** 2
    else:
        vh2_cpu = None
        v_nmo2_cpu = None

    Vp = cp.asarray(velocity_cpu, dtype=cp.float32)
    vh2 = cp.asarray(vh2_cpu, dtype=cp.float32) if vh2_cpu is not None else None
    v_nmo2 = cp.asarray(v_nmo2_cpu, dtype=cp.float32) if v_nmo2_cpu is not None else None
    theta = cp.asarray(theta, dtype=cp.float32)

    vh_refs = []
    v_nmo2_refs = []
    vz_refs = []

    if vh2 is not None and v_nmo2 is not None:
        vh_refs.append(vh2.min())
        v_nmo2_refs.append(v_nmo2.min())
        vz_refs.append((v_nmo2 - vh2).min())

        if vh_refs[0] != vh2.max():
            vh_refs.append(vh2.max())
        if v_nmo2_refs[0] != v_nmo2.max():
            v_nmo2_refs.append(v_nmo2.max())
        if vz_refs[0] != (v_nmo2 - vh2).max():
            vz_refs.append((v_nmo2 - vh2).max())

        vh_refs = cp.asarray(vh_refs)
        v_nmo2_refs = cp.asarray(v_nmo2_refs)
        vz_refs = cp.asarray(vz_refs)
    else:
        vh_refs = cp.asarray([0], dtype=cp.float32)
        v_nmo2_refs = cp.asarray([0], dtype=cp.float32)
        vz_refs = cp.asarray([0], dtype=cp.float32)


    needs_density = UPDATE_METHOD in {"PSTD_ISO_RG_VB"}
    Rho = cp.zeros_like(Vp) if needs_density else None

    source, source_hilbert = build_sources(nt, fcut, dt, time_lag, max_amplitude, dx, dz)
    _ = source_hilbert  # available for analytic-source experiments

    KX, KZ, spectral_mul = prepare_fft_operators(
        nzz, nxx, dx, dz
    )

    is_pseudo_analytical = UPDATE_METHOD == "PA_ISO_RG"
    weight = None
    weight_complement = None
    F_K_min = None
    F_K_max = None
    if is_pseudo_analytical:
        sqrt_k2 = cp.sqrt(spectral_mul)
        F_K_max = (2.0 * cp.cos(c_max * dt * sqrt_k2) - 2.0) / (c_max * c_max * dt * dt)
        if c_min != c_max:
            # weight = cp.clip((Vp - c_min) / (c_max - c_min), 0.0, 1.0)
            t = cp.clip((Vp - c_min) / (c_max - c_min + 1e-12), 0.0, 1.0)
            beta = 3.0
            denom = 1.0 - cp.exp(-beta)
            denom = denom if float(denom) != 0.0 else 1.0
            weight = (1.0 - cp.exp(-beta * t)) / denom
            weight = cp.clip(weight, 0.0, 1.0)
            weight_complement = 1.0 - weight
            F_K_min = (2.0 * cp.cos(c_min * dt * sqrt_k2) - 2.0) / (c_min * c_min * dt * dt)
        else:
            weight = cp.ones_like(Vp)
            weight_complement = None
            F_K_min = None

    p_old = cp.zeros((nzz, nxx), dtype=cp.float32)
    p_curr = cp.zeros((nzz, nxx), dtype=cp.float32)
    uses_inplace = UPDATE_METHOD in {"PSTD_ISO_CB", "PA_ISO_RG"}
    workspace = create_workspace((nzz, nxx), UPDATE_METHOD, dtype=cp.float32) if uses_inplace else None
    p_next = cp.zeros((nzz, nxx), dtype=cp.float32) if uses_inplace else None

    seismogram = cp.zeros((nt, nx), dtype=cp.float32)
    damping_mask = build_absorbing_mask((nzz, nxx), **sponge_args, dtype=cp.float32)

    src_z = 10 + pad_top
    src_x = nxx // 2

    approx_cfl = c_max * dt / dx
    print("Approximate CFL number:", approx_cfl)
    if approx_cfl > 1.0:
        print("WARNING: CFL > 1, reduce dt or increase spacing for stability.")

    step_wavefield = build_wavefield_stepper(
        UPDATE_METHOD,
        Vp=Vp,
        Rho=Rho,
        vh2=vh2,
        v_nmo2=v_nmo2,
        theta=theta,
        kx=KX,
        kz=KZ,
        dt=dt,
        c_min=c_min,
        c_max=c_max,
        vh_refs=vh_refs,
        v_nmo2_refs=v_nmo2_refs,
        vz_refs=vz_refs,
        dx=dx,
        dz=dz,
        workspace=workspace,
        spectral_mul=spectral_mul,
        weight=weight,
        weight_complement=weight_complement,
        F_K_min=F_K_min,
        F_K_max=F_K_max,
    )

    fig, ax, im = setup_visualization(p_curr)

    # Vp[:n_border,:]=0.

    for it in range(nt):
        p_curr[src_z, src_x] += source[it]

        if uses_inplace:
            new_field = step_wavefield(p_old, p_curr, p_next)
        else:
            new_field = step_wavefield(p_old, p_curr)

        apply_absorbing_boundary(new_field, mask=damping_mask)
        apply_absorbing_boundary(p_curr, mask=damping_mask)
        apply_absorbing_boundary(p_old, mask=damping_mask)

        seismogram[it, :] = new_field[src_z, pad_left:pad_left+nx]

        if it % PLOT_INTERVAL == 0:
            update_visualization(im, ax, new_field, it, dt)

        if uses_inplace:
            p_old, p_curr, p_next = p_curr, new_field, p_old
        else:
            p_old, p_curr = p_curr, new_field

    plt.ioff()
    plt.show()

    final_wavefield = cp.asnumpy(p_curr)
    plt.figure()
    plt.plot(final_wavefield[:, nxx // 2])
    plt.title("Final vertical slice")
    plt.ylim([-2.5e-9,1.9e-9])
    plt.tight_layout()
    plt.show()

    Seismogram = seismogram.get()
    perc=np.percentile(Seismogram,95)
    plt.figure()
    plt.imshow(Seismogram,cmap='gray_r', vmin=-perc, vmax=perc,aspect='auto')
    plt.show()

    cleanup_items = [p_curr, p_old, KX, KZ, spectral_mul, Vp, source, damping_mask]
    if p_next is not None:
        cleanup_items.append(p_next)
    if workspace:
        cleanup_items.extend(workspace.values())
    if F_K_max is not None:
        cleanup_items.append(F_K_max)
    if F_K_min is not None:
        cleanup_items.append(F_K_min)
    if weight is not None:
        cleanup_items.append(weight)
    if weight_complement is not None:
        cleanup_items.append(weight_complement)

    cleanup_gpu(*cleanup_items)
    print("Simulation finished.")



if __name__ == "__main__":
    main()

# import segyio
# import pandas as pd
# filename='/home/ammir/Desktop/Seismic Dataset/BP Benchmark 2007/Theta_Model.sgy'

# f=segyio.open(filename, "r", ignore_geometry=True)
# vp = f.trace.raw[:].T

# def parse_trace_headers(segyfile, n_traces):
#     '''
#     Parse the segy file trace headers into a pandas dataframe.
#     Column names are defined from segyio internal tracefield
#     One row per trace
#     '''
#     # Get all header keys
#     headers = segyio.tracefield.keys
#     # Initialize dataframe with trace id as index and headers as columns
#     df = pd.DataFrame(index=range(1, n_traces + 1),
#                     columns=headers.keys())
#     # Fill dataframe with all header values
#     for k, v in headers.items():
#         df[k] = segyfile.attributes(v)[:]
#     return df

# df = parse_trace_headers(f, f.tracecount)

# print(vp.shape)
# vp.astype('float32',order='C').tofile("/home/ammir/Desktop/Seismic Dataset/BP Benchmark 2007/BP2007_theta_Nx%i_Nz%i_dx%.2f_dz%.2f.bin" %(vp.shape[1], vp.shape[0], 6.25, 6.25))

# plt.figure()
# plt.imshow(vp,cmap='jet',aspect='auto')
# plt.show()
