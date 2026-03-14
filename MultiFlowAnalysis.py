from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import MultiParticleSimulationFunctions as multi_sim


def _voxel_linear_indices(positions: np.ndarray, l_box: float, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.floor(positions / l_box * n_bins).astype(np.int32) % n_bins
    linear = idx[:, 0] + n_bins * (idx[:, 1] + n_bins * idx[:, 2])
    return idx, linear


def compute_dense_phase_velocity_field(
    r_wrapped: np.ndarray,
    r_unwrapped: np.ndarray,
    ts: np.ndarray,
    l_box: float,
    n_bins: int,
    last_n_frames: int,
    frame_stride: int,
    dense_quantile: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Coarse-grain dense-phase velocity into a voxelized 3D field.

    Returns:
        mean_velocity: (n_bins, n_bins, n_bins, 3)
        sample_counts: (n_bins, n_bins, n_bins)
        mean_dense_threshold: mean per-frame dense voxel threshold (particle count)
    """
    if r_wrapped.shape[0] < 2:
        raise ValueError("Need at least two saved time points to estimate velocities.")

    dt = np.diff(ts)
    if np.any(dt <= 0):
        raise ValueError("Time array must be strictly increasing.")

    velocities = np.diff(r_unwrapped, axis=0) / dt[:, None, None]
    positions = r_wrapped[1:]

    n_vel_frames = velocities.shape[0]
    n_tail = min(last_n_frames, n_vel_frames)
    frame_ids = np.arange(n_vel_frames - n_tail, n_vel_frames, frame_stride, dtype=np.int32)
    if frame_ids.size == 0:
        raise ValueError("No frames selected. Reduce frame_stride or increase last_n_frames.")

    n_vox = n_bins ** 3
    vel_sum = np.zeros((n_vox, 3), dtype=np.float64)
    vel_count = np.zeros(n_vox, dtype=np.int64)
    dense_thresholds: list[float] = []

    for t_idx in frame_ids:
        pos_t = positions[t_idx]
        vel_t = velocities[t_idx]

        _, linear = _voxel_linear_indices(pos_t, l_box=l_box, n_bins=n_bins)
        voxel_counts = np.bincount(linear, minlength=n_vox)

        occupied = voxel_counts[voxel_counts > 0]
        if occupied.size == 0:
            continue

        threshold = float(np.quantile(occupied, dense_quantile))
        dense_thresholds.append(threshold)
        dense_voxels = voxel_counts >= threshold
        dense_particles = dense_voxels[linear]

        if not np.any(dense_particles):
            continue

        dense_linear = linear[dense_particles]
        dense_vel = vel_t[dense_particles]

        np.add.at(vel_count, dense_linear, 1)
        for k in range(3):
            np.add.at(vel_sum[:, k], dense_linear, dense_vel[:, k])

    mean_velocity = np.zeros((n_vox, 3), dtype=np.float64)
    valid = vel_count > 0
    mean_velocity[valid] = vel_sum[valid] / vel_count[valid, None]

    mean_velocity = mean_velocity.reshape(n_bins, n_bins, n_bins, 3)
    vel_count = vel_count.reshape(n_bins, n_bins, n_bins)
    mean_threshold = float(np.mean(dense_thresholds)) if dense_thresholds else 0.0
    return mean_velocity, vel_count, mean_threshold


def _project_field(
    mean_velocity: np.ndarray,
    sample_counts: np.ndarray,
    collapse_axis: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weights = sample_counts.astype(np.float64)
    weighted_vel = mean_velocity * weights[..., None]

    vel_proj = np.sum(weighted_vel, axis=collapse_axis)
    count_proj = np.sum(weights, axis=collapse_axis)

    out = np.zeros_like(vel_proj)
    valid = count_proj > 0
    out[valid] = vel_proj[valid] / count_proj[valid, None]
    speed = np.linalg.norm(out, axis=-1)
    return out, speed, count_proj


def plot_dense_phase_flow(
    mean_velocity: np.ndarray,
    sample_counts: np.ndarray,
    l_box: float,
    min_samples_3d: int = 5,
    quiver_stride_3d: int = 2,
    quiver_stride_2d: int = 2,
) -> None:
    n_bins = sample_counts.shape[0]
    voxel_size = l_box / n_bins
    centers_1d = (np.arange(n_bins, dtype=np.float64) + 0.5) * voxel_size
    gx, gy, gz = np.meshgrid(centers_1d, centers_1d, centers_1d, indexing="ij")

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)

    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    mask_3d = sample_counts >= min_samples_3d

    stride_mask = np.zeros_like(mask_3d, dtype=bool)
    stride_mask[::quiver_stride_3d, ::quiver_stride_3d, ::quiver_stride_3d] = True
    mask_3d &= stride_mask

    ax3d.quiver(
        gx[mask_3d],
        gy[mask_3d],
        gz[mask_3d],
        mean_velocity[..., 0][mask_3d],
        mean_velocity[..., 1][mask_3d],
        mean_velocity[..., 2][mask_3d],
        length=0.8 * voxel_size,
        normalize=False,
        linewidth=0.8,
        color="tab:blue",
        alpha=0.85,
    )
    ax3d.set_title("Dense-phase 3D velocity field")
    ax3d.set_xlim(0, l_box)
    ax3d.set_ylim(0, l_box)
    ax3d.set_zlim(0, l_box)
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")

    # XY projection (collapse z)
    vel_xy, speed_xy, count_xy = _project_field(mean_velocity, sample_counts, collapse_axis=2)
    ax_xy = fig.add_subplot(gs[0, 1])
    im_xy = ax_xy.imshow(
        speed_xy.T,
        origin="lower",
        extent=(0, l_box, 0, l_box),
        cmap="magma",
        aspect="equal",
    )
    xx, yy = np.meshgrid(centers_1d, centers_1d, indexing="ij")
    valid_xy = count_xy > 0
    stride_xy = np.zeros_like(valid_xy, dtype=bool)
    stride_xy[::quiver_stride_2d, ::quiver_stride_2d] = True
    mask_xy = valid_xy & stride_xy
    ax_xy.quiver(
        xx[mask_xy],
        yy[mask_xy],
        vel_xy[..., 0][mask_xy],
        vel_xy[..., 1][mask_xy],
        color="white",
        scale_units="xy",
        scale=1.0,
        width=0.003,
    )
    ax_xy.set_title("XY projection (speed + flow)")
    ax_xy.set_xlabel("x")
    ax_xy.set_ylabel("y")
    fig.colorbar(im_xy, ax=ax_xy, fraction=0.046, pad=0.04, label="|v| (dense phase)")

    # XZ projection (collapse y)
    vel_xz, speed_xz, count_xz = _project_field(mean_velocity, sample_counts, collapse_axis=1)
    ax_xz = fig.add_subplot(gs[1, 0])
    im_xz = ax_xz.imshow(
        speed_xz.T,
        origin="lower",
        extent=(0, l_box, 0, l_box),
        cmap="magma",
        aspect="equal",
    )
    xx, zz = np.meshgrid(centers_1d, centers_1d, indexing="ij")
    valid_xz = count_xz > 0
    stride_xz = np.zeros_like(valid_xz, dtype=bool)
    stride_xz[::quiver_stride_2d, ::quiver_stride_2d] = True
    mask_xz = valid_xz & stride_xz
    ax_xz.quiver(
        xx[mask_xz],
        zz[mask_xz],
        vel_xz[..., 0][mask_xz],
        vel_xz[..., 2][mask_xz],
        color="white",
        scale_units="xy",
        scale=1.0,
        width=0.003,
    )
    ax_xz.set_title("XZ projection (speed + flow)")
    ax_xz.set_xlabel("x")
    ax_xz.set_ylabel("z")
    fig.colorbar(im_xz, ax=ax_xz, fraction=0.046, pad=0.04, label="|v| (dense phase)")

    # YZ projection (collapse x)
    vel_yz, speed_yz, count_yz = _project_field(mean_velocity, sample_counts, collapse_axis=0)
    ax_yz = fig.add_subplot(gs[1, 1])
    im_yz = ax_yz.imshow(
        speed_yz.T,
        origin="lower",
        extent=(0, l_box, 0, l_box),
        cmap="magma",
        aspect="equal",
    )
    yy, zz = np.meshgrid(centers_1d, centers_1d, indexing="ij")
    valid_yz = count_yz > 0
    stride_yz = np.zeros_like(valid_yz, dtype=bool)
    stride_yz[::quiver_stride_2d, ::quiver_stride_2d] = True
    mask_yz = valid_yz & stride_yz
    ax_yz.quiver(
        yy[mask_yz],
        zz[mask_yz],
        vel_yz[..., 1][mask_yz],
        vel_yz[..., 2][mask_yz],
        color="white",
        scale_units="xy",
        scale=1.0,
        width=0.003,
    )
    ax_yz.set_title("YZ projection (speed + flow)")
    ax_yz.set_xlabel("y")
    ax_yz.set_ylabel("z")
    fig.colorbar(im_yz, ax=ax_yz, fraction=0.046, pad=0.04, label="|v| (dense phase)")


def main() -> None:
    # -----------------------------
    # User settings
    # -----------------------------
    simulation_load_path = "outputs/Chiral_MIPS_16000.npz"
    n_bins = 20
    last_n_frames = 100
    frame_stride = 10
    dense_quantile = 0.80

    # Optional plotting controls
    min_samples_3d = 5
    quiver_stride_3d = 2
    quiver_stride_2d = 2

    if simulation_load_path is None:
        raise ValueError("Please set simulation_load_path to a saved simulation file.")

    load_path = Path(simulation_load_path)
    if not load_path.exists():
        raise FileNotFoundError(f"Simulation file not found: {load_path}")

    result, params = multi_sim.load_simulation_result(load_path)
    ts = np.array(result["ts"])
    r_wrapped = np.array(result["r_wrapped"])
    r_unwrapped = np.array(result["r_unwrapped"])

    if "L_box" not in params:
        raise KeyError("Loaded params do not contain 'L_box'.")
    l_box = float(params["L_box"])

    mean_velocity, sample_counts, mean_threshold = compute_dense_phase_velocity_field(
        r_wrapped=r_wrapped,
        r_unwrapped=r_unwrapped,
        ts=ts,
        l_box=l_box,
        n_bins=n_bins,
        last_n_frames=last_n_frames,
        frame_stride=frame_stride,
        dense_quantile=dense_quantile,
    )

    n_active_voxels = int(np.sum(sample_counts > 0))
    print(f"Loaded simulation: {load_path}")
    print(f"Frames used for flow analysis: {min(last_n_frames, r_wrapped.shape[0] - 1)}")
    print(f"Frame stride: {frame_stride}")
    print(f"Dense quantile threshold (mean voxel count): {mean_threshold:.3f}")
    print(f"Active dense voxels in coarse field: {n_active_voxels}")

    plot_dense_phase_flow(
        mean_velocity=mean_velocity,
        sample_counts=sample_counts,
        l_box=l_box,
        min_samples_3d=min_samples_3d,
        quiver_stride_3d=quiver_stride_3d,
        quiver_stride_2d=quiver_stride_2d,
    )
    plt.show()


if __name__ == "__main__":
    main()
