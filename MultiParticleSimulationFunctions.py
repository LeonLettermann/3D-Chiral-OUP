# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Leon Lettermann

from __future__ import annotations

import json
from typing import NamedTuple
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np


CELL_NEIGHBOR_OFFSETS = jnp.array(
    [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=jnp.int32,
)


class SimulationState(NamedTuple):
    """State container for many-particle chiral OU dynamics."""

    omega: jnp.ndarray
    n1: jnp.ndarray
    n2: jnp.ndarray
    r_unwrapped: jnp.ndarray


def _get_param(params: dict[str, float | int | bool], key: str) -> float | int | bool:
    if key not in params:
        raise KeyError(f"Missing required parameter '{key}'.")
    return params[key]


def _validate_and_cast_params(params: dict[str, float | int | bool]) -> dict[str, float | int | bool]:
    """Validate required parameters and apply defaults."""
    required = (
        "OU_k",
        "h",
        "Om0",
        "alpha",
        "N_particles",
        "R",
        "L_box",
        "mu_t",
        "k_rep",
        "dt",
        "n_steps",
    )
    for key in required:
        _get_param(params, key)

    casted = dict(params)
    casted["N_particles"] = int(casted["N_particles"])
    casted["n_steps"] = int(casted["n_steps"])
    casted["save_every"] = int(casted.get("save_every", 1))
    casted["random_orientations"] = bool(casted.get("random_orientations", True))
    casted["neighbor_skin"] = float(casted.get("neighbor_skin", 0.2 * (2.0 * float(casted["R"]))))
    casted["neighbor_rebuild_interval"] = int(casted.get("neighbor_rebuild_interval", 10))

    r_cut = 2.0 * float(casted["R"])
    r_list = r_cut + float(casted["neighbor_skin"])
    l_box = float(casted["L_box"])
    n_cells = max(1, int(l_box // r_list))
    n_total_cells = n_cells ** 3
    expected_per_cell = float(casted["N_particles"]) / float(n_total_cells)
    casted["max_cell_occupancy"] = int(
        casted.get("max_cell_occupancy", max(8, int(jnp.ceil(4.0 * expected_per_cell))))
    )

    particle_volume = (4.0 / 3.0) * jnp.pi * (float(casted["R"]) ** 3)
    expected_neighbors = (
        float(casted["N_particles"]) / (l_box ** 3)
        * (4.0 / 3.0)
        * jnp.pi
        * (r_list ** 3)
    )
    density_guard = max(1.0, float(expected_neighbors) * 3.0)
    phi_guard = max(1.0, float(particle_volume * float(casted["N_particles"]) / (l_box ** 3)) * 180.0)
    casted["max_neighbors"] = int(casted.get("max_neighbors", int(max(32.0, density_guard, phi_guard))))

    if casted["N_particles"] <= 0:
        raise ValueError("N_particles must be > 0.")
    if casted["n_steps"] <= 0:
        raise ValueError("n_steps must be > 0.")
    if casted["save_every"] <= 0:
        raise ValueError("save_every must be > 0.")
    if casted["n_steps"] % casted["save_every"] != 0:
        raise ValueError("n_steps must be divisible by save_every.")
    if casted["neighbor_skin"] <= 0.0:
        raise ValueError("neighbor_skin must be > 0.")
    if casted["neighbor_rebuild_interval"] <= 0:
        raise ValueError("neighbor_rebuild_interval must be > 0.")
    if casted["max_neighbors"] <= 0:
        raise ValueError("max_neighbors must be > 0.")
    if casted["max_cell_occupancy"] <= 0:
        raise ValueError("max_cell_occupancy must be > 0.")

    return casted


def wrap_positions(r: jnp.ndarray, l_box: float) -> jnp.ndarray:
    """Wrap coordinates into [0, L_box)."""
    return jnp.mod(r, l_box)


def minimum_image_displacement(displacement: jnp.ndarray, l_box: float) -> jnp.ndarray:
    """Apply minimum-image convention in a cubic periodic box."""
    return displacement - l_box * jnp.round(displacement / l_box)


def _normalize_rows(v: jnp.ndarray, eps: float = 1e-12) -> jnp.ndarray:
    norms = jnp.linalg.norm(v, axis=1, keepdims=True)
    return v / jnp.clip(norms, a_min=eps)


def orthonormalize_frames(n1: jnp.ndarray, n2: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Re-orthonormalize (n1, n2) to reduce integration drift."""
    n1_hat = _normalize_rows(n1)
    n2_orth = n2 - jnp.sum(n2 * n1_hat, axis=1, keepdims=True) * n1_hat
    n2_hat = _normalize_rows(n2_orth)
    return n1_hat, n2_hat


def _random_orthonormal_frames(key: jnp.ndarray, n_particles: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    key1, key2 = jr.split(key)
    n1 = _normalize_rows(jr.normal(key1, shape=(n_particles, 3)))
    aux = jr.normal(key2, shape=(n_particles, 3))
    aux_orth = aux - jnp.sum(aux * n1, axis=1, keepdims=True) * n1
    n2 = _normalize_rows(aux_orth)
    return n1, n2


def _lattice_positions(n_particles: int, l_box: float) -> jnp.ndarray:
    n_side = int(jnp.ceil(n_particles ** (1.0 / 3.0)))
    spacing = l_box / n_side
    grid_1d = (jnp.arange(n_side, dtype=jnp.float32) + 0.5) * spacing
    gx, gy, gz = jnp.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    all_points = jnp.stack((gx, gy, gz), axis=-1).reshape(-1, 3)
    return all_points[:n_particles]


def initialize_state(
    params: dict[str, float | int | bool],
    key: jnp.ndarray,
) -> SimulationState:
    """Initialize positions, orientations, and angular velocities.

    Positions are initialized on a cubic lattice with a small random jitter to
    avoid exact symmetries. Jitter size is bounded by min(0.05*L, 0.05*R).
    """
    n_particles = int(params["N_particles"])
    l_box = float(params["L_box"])
    om0 = float(params["Om0"])
    random_orientations = bool(params["random_orientations"])

    key_pos, key_jitter, key_ori = jr.split(key, 3)

    del key_pos  # Kept for explicit key-flow readability.

    r0 = _lattice_positions(n_particles, l_box)
    jitter_scale = min(0.05 * l_box, 0.05 * float(params["R"]))
    r0 = wrap_positions(r0 + jitter_scale * jr.normal(key_jitter, shape=(n_particles, 3)), l_box)

    if random_orientations:
        n1, n2 = _random_orthonormal_frames(key_ori, n_particles)
    else:
        n1 = jnp.tile(jnp.array([[0.0, 0.0, 1.0]], dtype=jnp.float32), (n_particles, 1))
        n2 = jnp.tile(jnp.array([[1.0, 0.0, 0.0]], dtype=jnp.float32), (n_particles, 1))

    omega0 = om0 * n1

    return SimulationState(
        omega=omega0,
        n1=n1,
        n2=n2,
        r_unwrapped=r0,
    )


def harmonic_steric_forces(
    r_wrapped: jnp.ndarray,
    radius: float,
    l_box: float,
    k_rep: float,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Compute pairwise harmonic overlap repulsion forces.

    If r_ij < 2R, F_ij = k_rep * (2R - r_ij) * rhat_ij, else zero.
    """
    n_particles = r_wrapped.shape[0]
    sigma = 2.0 * radius

    disp = r_wrapped[:, None, :] - r_wrapped[None, :, :]
    disp = minimum_image_displacement(disp, l_box)
    dist = jnp.sqrt(jnp.sum(disp * disp, axis=-1) + eps)

    overlap = sigma - dist
    pair_mask = overlap > 0.0
    eye = jnp.eye(n_particles, dtype=bool)
    pair_mask = jnp.logical_and(pair_mask, jnp.logical_not(eye))

    inv_dist = jnp.where(pair_mask, 1.0 / dist, 0.0)
    pair_strength = k_rep * overlap * inv_dist
    force = jnp.sum(pair_strength[..., None] * disp, axis=1)
    return force


def _build_dense_neighbor_list(
    r_wrapped: jnp.ndarray,
    l_box: float,
    r_list: float,
    max_neighbors: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    n_particles = r_wrapped.shape[0]
    idx = jnp.arange(n_particles, dtype=jnp.int32)

    disp = r_wrapped[:, None, :] - r_wrapped[None, :, :]
    disp = minimum_image_displacement(disp, l_box)
    dist2 = jnp.sum(disp * disp, axis=-1)
    valid = (dist2 < (r_list ** 2)) & (~jnp.eye(n_particles, dtype=bool))

    candidate = jnp.where(valid, idx[None, :], n_particles)
    sorted_candidate = jnp.sort(candidate, axis=1)
    n_candidates = sorted_candidate.shape[1]
    k = min(max_neighbors, n_candidates)

    neighbors = -jnp.ones((n_particles, max_neighbors), dtype=jnp.int32)
    neighbors = neighbors.at[:, :k].set(
        jnp.where(sorted_candidate[:, :k] < n_particles, sorted_candidate[:, :k], -1)
    )

    if max_neighbors < n_candidates:
        overflow = jnp.any(sorted_candidate[:, max_neighbors] < n_particles)
    else:
        overflow = jnp.array(False)

    return neighbors.astype(jnp.int32), overflow


def _build_cell_particles(
    linear_cell_idx: jnp.ndarray,
    n_total_cells: int,
    max_cell_occupancy: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    n_particles = linear_cell_idx.shape[0]
    order = jnp.argsort(linear_cell_idx)
    sorted_cells = linear_cell_idx[order]

    cell_counts = jnp.bincount(sorted_cells, length=n_total_cells)
    cell_starts = jnp.cumsum(cell_counts) - cell_counts

    rank_in_cell = jnp.arange(n_particles, dtype=jnp.int32) - cell_starts[sorted_cells]
    keep = rank_in_cell < max_cell_occupancy

    cell_particles = -jnp.ones((n_total_cells, max_cell_occupancy), dtype=jnp.int32)
    safe_rank = jnp.where(keep, rank_in_cell, max_cell_occupancy)
    cell_particles = cell_particles.at[sorted_cells, safe_rank].set(order, mode="drop")
    overflow = jnp.any(~keep)
    return cell_particles, overflow


def build_neighbor_list(
    r_wrapped: jnp.ndarray,
    l_box: float,
    radius: float,
    neighbor_skin: float,
    max_neighbors: int,
    max_cell_occupancy: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build a fixed-shape periodic Verlet neighbor list.

    Returns:
        neighbors: (N, max_neighbors) with -1 padding
        overflow: scalar bool indicating truncated neighbors/cells
    """
    n_particles = r_wrapped.shape[0]
    r_cut = 2.0 * radius
    r_list = r_cut + neighbor_skin

    n_cells = max(1, int(l_box // r_list))
    if n_cells < 3:
        return _build_dense_neighbor_list(
            r_wrapped=r_wrapped,
            l_box=l_box,
            r_list=r_list,
            max_neighbors=max_neighbors,
        )

    n_total_cells = n_cells ** 3
    scaled = r_wrapped / l_box * float(n_cells)
    cell_xyz = jnp.floor(scaled).astype(jnp.int32) % n_cells
    linear_cell_idx = cell_xyz[:, 0] + n_cells * (cell_xyz[:, 1] + n_cells * cell_xyz[:, 2])

    cell_particles, cell_overflow = _build_cell_particles(
        linear_cell_idx=linear_cell_idx,
        n_total_cells=n_total_cells,
        max_cell_occupancy=max_cell_occupancy,
    )

    nbr_cells_xyz = (cell_xyz[:, None, :] + CELL_NEIGHBOR_OFFSETS[None, :, :]) % n_cells
    nbr_cells_linear = (
        nbr_cells_xyz[:, :, 0] + n_cells * (nbr_cells_xyz[:, :, 1] + n_cells * nbr_cells_xyz[:, :, 2])
    )

    candidate = cell_particles[nbr_cells_linear].reshape(n_particles, -1)
    valid = candidate >= 0

    safe_idx = jnp.where(valid, candidate, 0)
    candidate_pos = r_wrapped[safe_idx]
    disp = minimum_image_displacement(r_wrapped[:, None, :] - candidate_pos, l_box)
    dist2 = jnp.sum(disp * disp, axis=-1)

    self_mask = candidate != jnp.arange(n_particles, dtype=jnp.int32)[:, None]
    within_list = valid & self_mask & (dist2 < (r_list ** 2))

    masked_candidate = jnp.where(within_list, candidate, n_particles)
    sorted_candidate = jnp.sort(masked_candidate, axis=1)
    n_candidates = sorted_candidate.shape[1]
    k = min(max_neighbors, n_candidates)

    neighbors = -jnp.ones((n_particles, max_neighbors), dtype=jnp.int32)
    neighbors = neighbors.at[:, :k].set(
        jnp.where(sorted_candidate[:, :k] < n_particles, sorted_candidate[:, :k], -1)
    )

    if max_neighbors < n_candidates:
        overflow_neighbors = jnp.any(sorted_candidate[:, max_neighbors] < n_particles)
    else:
        overflow_neighbors = jnp.array(False)
    overflow = cell_overflow | overflow_neighbors
    return neighbors.astype(jnp.int32), overflow


def harmonic_steric_forces_from_neighbors(
    r_wrapped: jnp.ndarray,
    neighbors: jnp.ndarray,
    radius: float,
    l_box: float,
    k_rep: float,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Compute harmonic overlap steric forces from a fixed-shape neighbor list."""
    valid = neighbors >= 0
    safe_idx = jnp.where(valid, neighbors, 0)
    nbr_pos = r_wrapped[safe_idx]

    disp = minimum_image_displacement(r_wrapped[:, None, :] - nbr_pos, l_box)
    dist = jnp.sqrt(jnp.sum(disp * disp, axis=-1) + eps)
    sigma = 2.0 * radius
    overlap = sigma - dist

    active = valid & (overlap > 0.0)
    inv_dist = jnp.where(active, 1.0 / dist, 0.0)
    pair_strength = k_rep * overlap * inv_dist
    force = jnp.sum(pair_strength[..., None] * disp, axis=1)
    return force


def _active_velocity(n1: jnp.ndarray, n2: jnp.ndarray, alpha: float) -> jnp.ndarray:
    return jnp.cos(alpha) * n1 + jnp.sin(alpha) * n2


def euler_maruyama_step(
    state: SimulationState,
    key: jnp.ndarray,
    params: dict[str, float | int | bool],
    neighbors: jnp.ndarray,
) -> SimulationState:
    """One Euler-Maruyama update for interacting many-particle dynamics."""
    ou_k = float(params["OU_k"])
    h = float(params["h"])
    om0 = float(params["Om0"])
    alpha = float(params["alpha"])
    dt = float(params["dt"])
    radius = float(params["R"])
    l_box = float(params["L_box"])
    mu_t = float(params["mu_t"])
    k_rep = float(params["k_rep"])

    xi = jr.normal(key, shape=state.omega.shape)

    d_omega_det = -ou_k * (state.omega - om0 * state.n1)
    omega_new = state.omega + d_omega_det * dt + h * jnp.sqrt(dt) * xi

    n1_new = state.n1 + jnp.cross(omega_new, state.n1) * dt
    n2_new = state.n2 + jnp.cross(omega_new, state.n2) * dt
    n1_new, n2_new = orthonormalize_frames(n1_new, n2_new)

    r_wrapped = wrap_positions(state.r_unwrapped, l_box)
    f_steric = harmonic_steric_forces_from_neighbors(
        r_wrapped=r_wrapped,
        neighbors=neighbors,
        radius=radius,
        l_box=l_box,
        k_rep=k_rep,
    )
    v_active = _active_velocity(n1_new, n2_new, alpha)

    r_new = state.r_unwrapped + (v_active + mu_t * f_steric) * dt

    return SimulationState(
        omega=omega_new,
        n1=n1_new,
        n2=n2_new,
        r_unwrapped=r_new,
    )


def _scan_block(
    carry: tuple[SimulationState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    _,
    params: dict[str, float | int | bool],
) -> tuple[
    tuple[SimulationState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
]:
    state, key, neighbors, ref_wrapped, steps_since_rebuild, overflow_any = carry
    save_every = int(params["save_every"])
    l_box = float(params["L_box"])
    radius = float(params["R"])
    neighbor_skin = float(params["neighbor_skin"])
    rebuild_interval = int(params["neighbor_rebuild_interval"])
    max_neighbors = int(params["max_neighbors"])
    max_cell_occupancy = int(params["max_cell_occupancy"])

    half_skin_sq = (0.5 * neighbor_skin) ** 2

    key, block_key = jr.split(key)
    step_keys = jr.split(block_key, save_every)

    def _step_fn(
        carry_step: tuple[SimulationState, jnp.ndarray, jnp.ndarray, jnp.ndarray],
        subkey: jnp.ndarray,
    ) -> tuple[tuple[SimulationState, jnp.ndarray, jnp.ndarray, jnp.ndarray], None]:
        state_step, neighbors_step, ref_wrapped_step, steps_step = carry_step
        wrapped_step = wrap_positions(state_step.r_unwrapped, l_box)
        disp_since_rebuild = minimum_image_displacement(wrapped_step - ref_wrapped_step, l_box)
        max_disp_sq = jnp.max(jnp.sum(disp_since_rebuild * disp_since_rebuild, axis=1))
        interval_due = steps_step >= rebuild_interval
        displacement_due = max_disp_sq > half_skin_sq
        rebuild_due = interval_due | displacement_due

        def _rebuild(_: None) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            new_neighbors, overflow = build_neighbor_list(
                r_wrapped=wrapped_step,
                l_box=l_box,
                radius=radius,
                neighbor_skin=neighbor_skin,
                max_neighbors=max_neighbors,
                max_cell_occupancy=max_cell_occupancy,
            )
            return new_neighbors, wrapped_step, jnp.array(0, dtype=jnp.int32), overflow

        def _keep(_: None) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            return neighbors_step, ref_wrapped_step, steps_step, jnp.array(False)

        neighbors_used, ref_used, steps_used, step_overflow = jax.lax.cond(
            rebuild_due,
            _rebuild,
            _keep,
            operand=None,
        )

        state_new = euler_maruyama_step(state_step, subkey, params, neighbors_used)
        return (state_new, neighbors_used, ref_used, steps_used + 1), step_overflow

    (state, neighbors, ref_wrapped, steps_since_rebuild), overflow_steps = jax.lax.scan(
        _step_fn,
        (state, neighbors, ref_wrapped, steps_since_rebuild),
        step_keys,
    )
    overflow_any = overflow_any | jnp.any(overflow_steps)

    wrapped = wrap_positions(state.r_unwrapped, l_box)
    return (state, key, neighbors, ref_wrapped, steps_since_rebuild, overflow_any), (
        state.omega,
        state.r_unwrapped,
        wrapped,
    )


def simulate_collective(
    params: dict[str, float | int | bool],
    seed: int = 0,
) -> dict[str, jnp.ndarray]:
    """Run one interacting many-particle simulation in a periodic box.

    Required params:
        OU_k, h, Om0, alpha, N_particles, R, L_box, mu_t, k_rep, dt, n_steps

    Optional params:
        save_every (default: 1), random_orientations (default: True)

    Returns:
        A dict with keys:
        - ts: (n_saved,) time points
        - omega: (n_saved, N, 3)
        - r_unwrapped: (n_saved, N, 3)
        - r_wrapped: (n_saved, N, 3)
    """
    casted = _validate_and_cast_params(params)

    dt = float(casted["dt"])
    n_steps = int(casted["n_steps"])
    save_every = int(casted["save_every"])
    l_box = float(casted["L_box"])

    n_blocks = n_steps // save_every

    key = jr.PRNGKey(seed)
    key, init_key = jr.split(key)
    state0 = initialize_state(casted, init_key)

    wrapped0 = wrap_positions(state0.r_unwrapped, l_box)
    neighbors0, overflow0 = build_neighbor_list(
        r_wrapped=wrapped0,
        l_box=l_box,
        radius=float(casted["R"]),
        neighbor_skin=float(casted["neighbor_skin"]),
        max_neighbors=int(casted["max_neighbors"]),
        max_cell_occupancy=int(casted["max_cell_occupancy"]),
    )

    (state_final, _, _, _, _, overflow_any), (omega_blocks, r_unwrapped_blocks, r_wrapped_blocks) = jax.lax.scan(
        lambda carry, x: _scan_block(carry, x, casted),
        (
            state0,
            key,
            neighbors0,
            wrapped0,
            jnp.array(0, dtype=jnp.int32),
            overflow0,
        ),
        xs=None,
        length=n_blocks,
    )

    del state_final

    omega = jnp.concatenate((state0.omega[None, ...], omega_blocks), axis=0)
    r_unwrapped = jnp.concatenate((state0.r_unwrapped[None, ...], r_unwrapped_blocks), axis=0)
    r_wrapped = jnp.concatenate((wrapped0[None, ...], r_wrapped_blocks), axis=0)

    ts = jnp.arange(n_blocks + 1, dtype=jnp.float32) * (save_every * dt)

    return {
        "ts": ts,
        "omega": omega,
        "r_unwrapped": r_unwrapped,
        "r_wrapped": r_wrapped,
        "neighbor_overflow": overflow_any,
    }


def run_collective_sims(
    params: dict[str, float | int | bool],
    n_sims: int,
    seed: int = 0,
) -> dict[str, jnp.ndarray]:
    """Run multiple independent realizations of the collective simulation."""
    if n_sims <= 0:
        raise ValueError("n_sims must be > 0.")

    seeds = jnp.arange(n_sims, dtype=jnp.uint32) + jnp.uint32(seed)
    vmapped = jax.vmap(lambda s: simulate_collective(params, seed=s))(seeds)
    return vmapped


def msd_from_trajectories(r_unwrapped: jnp.ndarray) -> jnp.ndarray:
    """Compute MSD from unwrapped coordinates.

    Accepted input shapes:
    - (T, N, 3): returns (T,)
    - (S, T, N, 3): returns (S, T)
    """
    if r_unwrapped.ndim == 3:
        disp = r_unwrapped - r_unwrapped[0:1, :, :]
        return jnp.mean(jnp.sum(disp * disp, axis=-1), axis=1)
    if r_unwrapped.ndim == 4:
        disp = r_unwrapped - r_unwrapped[:, 0:1, :, :]
        return jnp.mean(jnp.sum(disp * disp, axis=-1), axis=2)
    raise ValueError("r_unwrapped must have shape (T,N,3) or (S,T,N,3).")


def _voxel_counts(positions: jnp.ndarray, l_box: float, n_bins: int) -> jnp.ndarray:
    scaled = positions / l_box * float(n_bins)
    idx = jnp.floor(scaled).astype(jnp.int32) % n_bins
    linear = idx[:, 0] + n_bins * (idx[:, 1] + n_bins * idx[:, 2])
    return jnp.bincount(linear, length=n_bins ** 3)


def density_variance_order_parameter(
    r_wrapped: jnp.ndarray,
    l_box: float,
    n_bins: int = 8,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Compute a density inhomogeneity order parameter over time.

    The returned value is Var(rho) / Mean(rho)^2 evaluated on a regular 3D
    voxel grid. Larger values indicate stronger density inhomogeneity.

    Accepted input shapes:
    - (T, N, 3): returns (T,)
    - (S, T, N, 3): returns (S, T)
    """

    def _single_time_series(x: jnp.ndarray) -> jnp.ndarray:
        counts_t = jax.vmap(lambda pos: _voxel_counts(pos, l_box=l_box, n_bins=n_bins))(x)
        mean_counts = jnp.mean(counts_t, axis=1)
        var_counts = jnp.var(counts_t, axis=1)
        return var_counts / (mean_counts * mean_counts + eps)

    if r_wrapped.ndim == 3:
        return _single_time_series(r_wrapped)
    if r_wrapped.ndim == 4:
        return jax.vmap(_single_time_series)(r_wrapped)
    raise ValueError("r_wrapped must have shape (T,N,3) or (S,T,N,3).")


def mean_angular_velocity(omega: jnp.ndarray) -> jnp.ndarray:
    """Compute <Omega> over particles.

    Accepted input shapes:
    - (T, N, 3): returns (T, 3)
    - (S, T, N, 3): returns (S, T, 3)
    """
    if omega.ndim == 3:
        return jnp.mean(omega, axis=1)
    if omega.ndim == 4:
        return jnp.mean(omega, axis=2)
    raise ValueError("omega must have shape (T,N,3) or (S,T,N,3).")


def mean_angular_velocity_unit_vector(omega: jnp.ndarray, eps: float = 1e-12) -> jnp.ndarray:
    """Return orientation of <Omega> as a unit vector over time."""
    omega_mean = mean_angular_velocity(omega)
    norms = jnp.linalg.norm(omega_mean, axis=-1, keepdims=True)
    return omega_mean / jnp.clip(norms, a_min=eps)


def angular_velocity_polar_order_parameter(
    omega: jnp.ndarray,
    om0: float | None = None,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Compute scalar order parameter from the mean angular velocity.

    Returns ||<Omega>||, or ||<Omega>|| / Om0 if om0 is provided.
    """
    omega_mean = mean_angular_velocity(omega)
    magnitude = jnp.linalg.norm(omega_mean, axis=-1)
    if om0 is None:
        return magnitude
    return magnitude / jnp.clip(jnp.asarray(om0), a_min=eps)


def save_simulation_result(
    result: dict[str, jnp.ndarray],
    params: dict[str, float | int | bool],
    output_path: Path | str,
) -> Path:
    """Save a simulation result to a compressed NPZ file.

    If the target path already exists, this function appends an incrementing
    suffix before the file extension (e.g., ``run_1.npz``, ``run_2.npz``).

    Args:
        result: Simulation result dictionary returned by ``simulate_collective``
            or ``run_collective_sims``.
        params: Parameter dictionary used for the simulation.
        output_path: Desired output file path.

    Returns:
        The final output path that was written.
    """

    path = Path(output_path)
    if path.suffix == "":
        path = path.with_suffix(".npz")

    path.parent.mkdir(parents=True, exist_ok=True)

    final_path = path
    counter = 1
    while final_path.exists():
        final_path = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        counter += 1

    save_payload: dict[str, np.ndarray | str] = {
        key: np.asarray(value) for key, value in result.items()
    }
    save_payload["params_json"] = json.dumps(params)

    np.savez_compressed(final_path, **save_payload)
    return final_path


def load_simulation_result(
    input_path: Path | str,
) -> tuple[dict[str, jnp.ndarray], dict[str, float | int | bool]]:
    """Load simulation arrays and params from a compressed NPZ file.

    Args:
        input_path: Path to a file created by ``save_simulation_result``.

    Returns:
        A tuple ``(result, params)`` where:
        - ``result`` contains all saved arrays except ``params_json`` as JAX arrays.
        - ``params`` is parsed from ``params_json`` if present, else an empty dict.
    """

    path = Path(input_path)
    with np.load(path, allow_pickle=False) as data:
        result: dict[str, jnp.ndarray] = {
            key: jnp.asarray(data[key]) for key in data.files if key != "params_json"
        }

        if "params_json" in data.files:
            params_raw = data["params_json"]
            if isinstance(params_raw, np.ndarray):
                params_text = params_raw.item()
            else:
                params_text = params_raw
            params = json.loads(str(params_text))
        else:
            params = {}

    return result, params
