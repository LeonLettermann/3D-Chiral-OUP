from __future__ import annotations

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.animation import FuncAnimation
import jax

import MultiParticleSimulationFunctions as multi_sim
from TheoreticalResults import decay_eigval_units


def local_packing_fraction_per_particle(
    r_wrapped: np.ndarray,
    l_box: float,
    radius: float,
    n_bins: int = 12,
    return_counts: bool = False,
) -> np.ndarray:
    """Estimate per-particle local packing fraction from voxel occupancy."""
    n_frames, n_particles, _ = r_wrapped.shape
    voxel_size = l_box / float(n_bins)
    voxel_volume = voxel_size ** 3
    particle_volume = (4.0 / 3.0) * np.pi * (radius ** 3)

    local_phi = np.empty((n_frames, n_particles), dtype=np.float32)

    for t in range(n_frames):
        pos = r_wrapped[t]
        idx = np.floor(pos / l_box * n_bins).astype(np.int32) % n_bins
        linear = idx[:, 0] + n_bins * (idx[:, 1] + n_bins * idx[:, 2])
        counts = np.bincount(linear, minlength=n_bins ** 3).astype(np.float32)
        local_number_density = counts[linear]
        local_phi[t] = local_number_density 
    
    if return_counts:
        counts = local_phi.copy()
        local_phi = counts / voxel_volume * particle_volume
        return local_phi, counts

    return local_phi


def main() -> None:
    t_total_start = perf_counter()
    t_init_start = perf_counter()

    plot_snaps = True
    show_anim = True
    Load = False
    rng_seed = 42
    simulation_load_path: str | None = None
    # Example:
    Load = True
    simulation_load_path = "outputs/Chiral_MIPS_16000.npz"

    simulation_save_path: str | None = None
    # Example:
    # simulation_save_path = "outputs/Chiral_MIPS_16000.npz"

    params8000 = {
        "OU_k": 1.,#2., #0.2,
        "h": 0.12, # 0.145, #0.1, #0.3,
        "Om0": 0.1,
        "alpha": np.pi / 6,
        "N_particles": 8000, # 2*2048,
        "R": 0.4,
        "L_box": 16.0, # 13.0, 
        "mu_t": 1.0,
        "k_rep": 40.0,
        "dt": 0.005,
        "n_steps": 50000,
        "save_every": 100,
        "random_orientations": True,
    }

    params = {
        "OU_k": 1.,#2., #0.2,
        "h": 0.12, # 0.145, #0.1, #0.3,
        "Om0": 0.1,
        "alpha": np.pi / 6,
        "N_particles": 16000, # 2*2048,
        "R": 0.4,
        "L_box": 20.1, # 13.0, 
        "mu_t": 1.0,
        "k_rep": 40.0,
        "dt": 0.005,
        "n_steps": 50000,
        "save_every": 100,
        "random_orientations": True,
    }

    t_init_end = perf_counter()
    print(f"Initialization time: {t_init_end - t_init_start:.3f} s")

    if Load:
        if simulation_load_path is None:
            raise ValueError("Load=True requires simulation_load_path to be set.")
        t_load_start = perf_counter()
        result, loaded_params = multi_sim.load_simulation_result(simulation_load_path)
        jax.block_until_ready(result["r_wrapped"])
        t_load_end = perf_counter()
        print(f"Loaded simulation: {simulation_load_path}")
        print(f"Load time: {t_load_end - t_load_start:.3f} s")
        if loaded_params:
            params = loaded_params
    else:
        t_sim_start = perf_counter()
        result = multi_sim.simulate_collective(params, seed=rng_seed)
        jax.block_until_ready(result["r_wrapped"])
        t_sim_end = perf_counter()
        print(f"Simulation time: {t_sim_end - t_sim_start:.3f} s")

    print("Helical radius: ", np.sin(params["alpha"]) / params["Om0"])
    print("decorelation time: ", 1 / (-decay_eigval_units(params)))
    print(
        "Peclet number: ",
        (np.cos(params["alpha"]) / (-decay_eigval_units(params) * params["R"])),
    )

    phi = (
        params["N_particles"]
        * (4.0 / 3.0)
        * np.pi
        * (params["R"] ** 3)
        / (params["L_box"] ** 3)
    )
    print(f"Approximate volume fraction phi = {phi:.4f}")

    neighbor_overflow = bool(np.array(result.get("neighbor_overflow", False)))
    if neighbor_overflow:
        print("WARNING: Neighbor list overflow detected. Increase max_neighbors or max_cell_occupancy.")

    if (simulation_save_path is not None) and (not Load):
        save_path = multi_sim.save_simulation_result(
            result=result,
            params=params,
            output_path=simulation_save_path,
        )
        print(f"Saved simulation arrays: {save_path}")

    t_post_start = perf_counter()
    ts = np.array(result["ts"])
    r_unwrapped = np.array(result["r_unwrapped"])
    r_wrapped = np.array(result["r_wrapped"])

    n_density_bins = 10


    msd = np.array(multi_sim.msd_from_trajectories(result["r_unwrapped"]))
    density_order = np.array(
        multi_sim.density_variance_order_parameter(
            result["r_wrapped"], l_box=params["L_box"], n_bins=n_density_bins
        )
    )
    omega_mean_hat = np.array(multi_sim.mean_angular_velocity_unit_vector(result["omega"]))
    omega_order = np.array(
        multi_sim.angular_velocity_polar_order_parameter(
            result["omega"], om0=params["Om0"]
        )
    )

    local_phi, counts = local_packing_fraction_per_particle(
        r_wrapped=r_wrapped,
        l_box=params["L_box"],
        radius=params["R"],
        n_bins=n_density_bins,
        return_counts=True,
    )
    color_low, color_high = np.percentile(local_phi, [5.0, 95.0])
    if np.isclose(color_low, color_high):
        color_low = float(np.min(local_phi))
        color_high = float(np.max(local_phi) + 1e-6)
    density_norm = mcolors.Normalize(vmin=color_low, vmax=color_high)
    density_cmap = "viridis"
    t_post_end = perf_counter()
    print(f"Post-processing time: {t_post_end - t_post_start:.3f} s")

    t_plot_start = perf_counter()
    n_tail = min(100, local_phi.shape[0])
    tail_counts = counts[-n_tail::10]
    density_hist_values = tail_counts.reshape(-1)

    fig_obs, ax = plt.subplots(1, 4, figsize=(17, 4))
    ax[0].plot(ts, msd, lw=2)
    ax[0].set_xlabel("Time")
    ax[0].set_ylabel("MSD")

    ax[1].plot(ts, density_order, lw=2, color="tab:orange")
    ax[1].set_xlabel("Time")
    ax[1].set_ylabel("Density order: Var(rho) / Mean(rho)^2")

    ax[2].plot(ts, omega_order, lw=2, color="tab:green")
    ax[2].set_xlabel("Time")
    ax[2].set_ylabel(r"Angular order: $||\langle\Omega\rangle||/\Omega_0$")

    print(np.max(density_hist_values))
    ax[3].hist(
        density_hist_values,
        range = (0, np.max(density_hist_values) +1),
        bins=int(np.max(density_hist_values) + 1),
        color="tab:purple",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.4,
    )
    ax[3].set_xlabel("Local packing fraction")
    ax[3].set_ylabel("Count")
    ax[3].set_title("Density histogram\n(last <=100 frames, stride 10)")

    fig_obs.tight_layout()

    if plot_snaps:
        snap_ids = [0, len(ts) // 2, len(ts) - 1]
        fig_snap = plt.figure(figsize=(12, 4), constrained_layout=True)
        center = 0.5 * params["L_box"]
        arrow_len = 0.35 * params["L_box"]
        snap_axes = []

        for i, idx in enumerate(snap_ids, start=1):
            ax3d = fig_snap.add_subplot(1, 3, i, projection="3d")
            snap_axes.append(ax3d)
            pos = r_wrapped[idx]
            om_hat = omega_mean_hat[idx]

            ax3d.scatter(
                pos[:, 0],
                pos[:, 1],
                pos[:, 2],
                c=local_phi[idx],
                cmap=density_cmap,
                norm=density_norm,
                s=5,
                alpha=0.75,
            )
            ax3d.quiver(
                center,
                center,
                center,
                om_hat[0],
                om_hat[1],
                om_hat[2],
                length=arrow_len,
                normalize=True,
                color="crimson",
                linewidth=2.5,
            )
            ax3d.set_title(f"t = {ts[idx]:.2f}")
            ax3d.set_xlim(0, params["L_box"])
            ax3d.set_ylim(0, params["L_box"])
            ax3d.set_zlim(0, params["L_box"])

        colorbar_map = plt.cm.ScalarMappable(norm=density_norm, cmap=density_cmap)
        colorbar_map.set_array([])
        fig_snap.colorbar(colorbar_map, ax=snap_axes, fraction=0.03, pad=0.08, label="Local packing fraction (voxel proxy)")

        frame_stride = 2
        positions_anim = r_wrapped[::frame_stride]
        omega_hat_anim = omega_mean_hat[::frame_stride]
        local_phi_anim = local_phi[::frame_stride]

    if show_anim:
        fig_anim = plt.figure(figsize=(6, 6))
        ax_anim = fig_anim.add_subplot(111, projection="3d")
        ax_anim.set_xlim(0, params["L_box"])
        ax_anim.set_ylim(0, params["L_box"])
        ax_anim.set_zlim(0, params["L_box"])
        ax_anim.set_xlabel("x")
        ax_anim.set_ylabel("y")
        ax_anim.set_zlabel("z")

        scat = ax_anim.scatter(
            positions_anim[0, :, 0],
            positions_anim[0, :, 1],
            positions_anim[0, :, 2],
            c=local_phi_anim[0],
            cmap=density_cmap,
            norm=density_norm,
            s=6,
            alpha=0.75,
        )
        arrow = [
            ax_anim.quiver(
                center,
                center,
                center,
                omega_hat_anim[0, 0],
                omega_hat_anim[0, 1],
                omega_hat_anim[0, 2],
                length=arrow_len,
                normalize=True,
                color="crimson",
                linewidth=2.5,
            )
        ]

        def _update(frame_idx: int):
            pos = positions_anim[frame_idx]
            om_hat = omega_hat_anim[frame_idx]

            scat._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
            scat.set_array(local_phi_anim[frame_idx])
            arrow[0].remove()
            arrow[0] = ax_anim.quiver(
                center,
                center,
                center,
                om_hat[0],
                om_hat[1],
                om_hat[2],
                length=arrow_len,
                normalize=True,
                color="crimson",
                linewidth=2.5,
            )
            t_idx = frame_idx * frame_stride
            ax_anim.set_title(
                f"t = {ts[t_idx]:.2f} | ||<Omega>||/Omega0 = {omega_order[t_idx]:.3f}"
            )
            return (scat, arrow[0])

        ani = FuncAnimation(fig_anim, _update, frames=len(positions_anim), interval=40, blit=False)
        fig_anim.colorbar(scat, ax=ax_anim, fraction=0.03, pad=0.08, label="Local packing fraction (voxel proxy)")
        t_plot_end = perf_counter()
        print(f"Plot/animation setup time: {t_plot_end - t_plot_start:.3f} s")

        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        mp4_path = out_dir / "multi_preview_with_omega.mp4"
        gif_path = out_dir / "multi_preview_with_omega.gif"

        t_save_start = perf_counter()
        try:
            ani.save(mp4_path, writer="ffmpeg", dpi=120)
            print(f"Saved animation: {mp4_path}")
        except Exception:
            ani.save(gif_path, writer="pillow", dpi=100)
            print(f"Saved animation: {gif_path}")
        t_save_end = perf_counter()
        print(f"Animation export time: {t_save_end - t_save_start:.3f} s")

        t_total_end = perf_counter()
        print(f"Total runtime: {t_total_end - t_total_start:.3f} s")

    plt.show()


if __name__ == "__main__":
    main()
