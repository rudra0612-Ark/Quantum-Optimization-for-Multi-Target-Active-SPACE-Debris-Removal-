"""Visualization utilities for Active Space-Debris Removal.

Stage 1: Dark-space 3D ECI orbit view paired with an orbital-plane (RAAN vs.
Altitude) and delta-v landscape panel so students can visually explain why
naive nearest-altitude ordering fails.
Later stages will add 3D animation of the route, captures, and obstacle avoidance.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

# Use non-interactive backend when saving headless figures
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from src.orbits import R_E, OrbitTarget, propagate_circular_orbit
from src.cost_matrix import compute_cost_matrices
from src.planner import HopTrajectory


def plot_orbits(
    catalog: list[OrbitTarget],
    save_path: str | Path = "outputs/orbits_3d.png",
    show: bool = False,
) -> Path:
    """Render a dark-space 3D ECI orbit figure + orbital plane & delta-v panels.

    Args:
        catalog: List of OrbitTarget objects (index 0 = depot).
        save_path: Output image path.
        show: Whether to call plt.show() interactively.

    Returns:
        Path to the saved figure.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    bg_color = "#060913"
    panel_color = "#0b1124"
    text_color = "#e6edf3"
    grid_color = "#1f2a44"

    fig = plt.figure(figsize=(16, 8.5), dpi=160, facecolor=bg_color)
    gs = GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.32)

    # ---- Left Panel: 3D ECI Space View ----
    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor=bg_color)
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor(panel_color)
        axis.pane.set_edgecolor(grid_color)
        axis._axinfo["grid"]["color"] = grid_color
        axis._axinfo["grid"]["linewidth"] = 0.5

    # Subtle 3D starfield on a distant shell
    rng = np.random.default_rng(7)
    n_stars = 220
    lim = R_E + max(t.altitude_km for t in catalog) + 600.0
    star_r = lim * 1.15
    phi = rng.uniform(0, 2 * np.pi, n_stars)
    cos_theta = rng.uniform(-1, 1, n_stars)
    sin_theta = np.sqrt(1 - cos_theta ** 2)
    ax3d.scatter(
        star_r * sin_theta * np.cos(phi),
        star_r * sin_theta * np.sin(phi),
        star_r * cos_theta,
        s=rng.uniform(1.0, 6.0, n_stars),
        c=rng.choice(["#ffffff", "#a8c7ff", "#ffe9c4"], n_stars),
        alpha=0.55,
        depthshade=False,
    )

    # Earth sphere with ocean/latitude shading + atmospheric limb glow
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 24)
    ex = R_E * np.outer(np.cos(u), np.sin(v))
    ey = R_E * np.outer(np.sin(u), np.sin(v))
    ez = R_E * np.outer(np.ones_like(u), np.cos(v))
    ax3d.plot_surface(ex, ey, ez, color="#123a6d", alpha=0.82, edgecolor="none", shade=True)
    ax3d.plot_wireframe(ex, ey, ez, color="#3b82f6", alpha=0.18, linewidth=0.5, rstride=3, cstride=4)

    # Equator ring for spatial orientation
    eq_t = np.linspace(0, 2 * np.pi, 120)
    ax3d.plot(
        R_E * 1.01 * np.cos(eq_t),
        R_E * 1.01 * np.sin(eq_t),
        np.zeros_like(eq_t),
        color="#60a5fa",
        alpha=0.45,
        linewidth=1.0,
    )

    # High-contrast neon palette against dark space
    palette = ["#00f5d4", "#ff595e", "#ffca3a", "#8ac926", "#c77dff", "#ff924c"]

    for idx, target in enumerate(catalog):
        color = palette[idx % len(palette)]
        times = np.linspace(0.0, target.period_s, 240)
        pos, vel = propagate_circular_orbit(target, times)

        is_depot = (target.id == 0)
        lw = 2.6 if is_depot else 1.7
        ls = "--" if is_depot else "-"

        # Glow under-stroke + main orbit curve
        ax3d.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=color, linewidth=lw + 2.5, alpha=0.18)
        ax3d.plot(
            pos[:, 0], pos[:, 1], pos[:, 2],
            color=color, linewidth=lw, linestyle=ls,
            label=f"[{target.id}] {target.name} ({target.altitude_km:.0f} km)",
        )

        # Initial position marker + velocity direction arrow
        marker = "^" if is_depot else "o"
        ax3d.scatter(
            pos[0, 0], pos[0, 1], pos[0, 2],
            color=color, marker=marker, s=95 if is_depot else 65,
            edgecolor="#ffffff", linewidth=0.9, zorder=10,
        )
        v_dir = vel[0] / np.linalg.norm(vel[0]) * 950.0
        ax3d.quiver(
            pos[0, 0], pos[0, 1], pos[0, 2],
            v_dir[0], v_dir[1], v_dir[2],
            color=color, arrow_length_ratio=0.35, linewidth=1.6,
        )
        ax3d.text(
            pos[0, 0] * 1.07, pos[0, 1] * 1.07, pos[0, 2] * 1.07,
            f" {target.id}", color=color, fontsize=10, fontweight="bold",
        )

    ax3d.set_xlim(-lim, lim)
    ax3d.set_ylim(-lim, lim)
    ax3d.set_zlim(-lim, lim)
    ax3d.set_box_aspect([1, 1, 1])
    ax3d.view_init(elev=22, azim=38)

    ax3d.set_xlabel("ECI X (km)", color=text_color, fontsize=9, labelpad=8)
    ax3d.set_ylabel("ECI Y (km)", color=text_color, fontsize=9, labelpad=8)
    ax3d.set_zlabel("ECI Z (km)", color=text_color, fontsize=9, labelpad=8)
    ax3d.tick_params(colors="#94a3b8", labelsize=7.5)
    ax3d.set_title(
        "3D ECI Circular Orbits & Velocity Vectors",
        color=text_color, fontsize=12, fontweight="bold", pad=12,
    )
    leg = ax3d.legend(
        loc="lower left", fontsize=8, frameon=True,
        facecolor="#0f172a", edgecolor=grid_color, labelcolor=text_color,
    )
    leg.get_frame().set_alpha(0.88)

    # ---- Top-Right Panel: Orbital Phase Space (RAAN vs Altitude) ----
    ax_phase = fig.add_subplot(gs[0, 1], facecolor=panel_color)
    for spine in ax_phase.spines.values():
        spine.set_color(grid_color)
    ax_phase.grid(True, color=grid_color, linestyle=":", linewidth=0.8, alpha=0.8)

    C, _ = compute_cost_matrices(catalog)
    for idx, target in enumerate(catalog):
        color = palette[idx % len(palette)]
        marker = "^" if target.id == 0 else "o"
        ax_phase.scatter(
            target.raan_deg, target.altitude_km,
            color=color, marker=marker, s=140 if target.id == 0 else 110,
            edgecolor="#ffffff", linewidth=1.0, zorder=5,
        )
        # Draw dashed cost links from Depot (0) to each debris
        if target.id != 0:
            depot = catalog[0]
            ax_phase.plot(
                [depot.raan_deg, target.raan_deg],
                [depot.altitude_km, target.altitude_km],
                color=color, alpha=0.35, linestyle="--", linewidth=1.1, zorder=2,
            )
        ax_phase.annotate(
            f"{target.id}: {target.name.split()[-1]} (i={target.inc_deg:.1f}°)",
            (target.raan_deg, target.altitude_km),
            xytext=(7, 5), textcoords="offset points",
            color=text_color, fontsize=8, fontweight="bold" if target.id == 0 else "normal",
        )

    raans = [t.raan_deg for t in catalog]
    alts = [t.altitude_km for t in catalog]
    ax_phase.set_xlim(min(raans) - 1.5, max(raans) + 3.2)
    ax_phase.set_ylim(min(alts) - 20, max(alts) + 22)
    ax_phase.set_xlabel("RAAN Ω (deg)", color=text_color, fontsize=9)
    ax_phase.set_ylabel("Altitude h (km)", color=text_color, fontsize=9)
    ax_phase.tick_params(colors="#94a3b8", labelsize=8)
    ax_phase.set_title(
        "Orbital Plane Separation (Why Altitude-Only Sorting Fails)",
        color=text_color, fontsize=10.5, fontweight="bold", pad=8,
    )

    # ---- Bottom-Right Panel: Delta-v Cost Matrix Heatmap ----
    ax_heat = fig.add_subplot(gs[1, 1], facecolor=panel_color)
    for spine in ax_heat.spines.values():
        spine.set_color(grid_color)

    im = ax_heat.imshow(C, cmap="magma", aspect="auto")
    n = len(catalog)
    ax_heat.set_xticks(range(n))
    ax_heat.set_yticks(range(n))
    ax_heat.set_xticklabels([f"{t.id}" for t in catalog], color=text_color, fontsize=9)
    ax_heat.set_yticklabels([f"{t.id}: {t.name[:10]}" for t in catalog], color=text_color, fontsize=8)
    ax_heat.set_xlabel("Arrival Target ID", color=text_color, fontsize=9)
    ax_heat.set_title("Pairwise Transfer Cost Δv (km/s)", color=text_color, fontsize=10.5, fontweight="bold", pad=8)

    c_mid = 0.5 * C.max()
    for i in range(n):
        for j in range(n):
            val = C[i, j]
            txt_c = "#0b1124" if val > c_mid else "#f8fafc"
            ax_heat.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_c, fontsize=8.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=8)
    cbar.set_label("Δv (km/s)", color=text_color, fontsize=8.5)

    fig.suptitle(
        "Active Space-Debris Removal — LEO/SSO Orbital Environment & Transfer Landscape",
        color="#ffffff", fontsize=14, fontweight="bold", y=0.97,
    )

    fig.savefig(save_path, facecolor=bg_color, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def animate_mission(
    catalog: list[OrbitTarget],
    route: list[int],
    hops: list[HopTrajectory],
    dyn_obstacles: list | None = None,
    save_path: str | Path = "outputs/mission_animation.gif",
    fps: int = 18,
    n_frames: int = 120,
    show: bool = False,
) -> Path:
    """Create a 3D dark-space Matplotlib animation of route, captures, and avoidance.

    Saves an animated GIF using PillowWriter (no external ffmpeg required).
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Concatenate mission trajectory into a single time-series for smooth interpolation
    all_t = np.concatenate([h.times_s for h in hops])
    all_p = np.vstack([h.waypoints for h in hops])
    # Remove duplicate junction timestamps for clean np.interp
    unique_mask = np.r_[True, np.diff(all_t) > 1e-6]
    all_t = all_t[unique_mask]
    all_p = all_p[unique_mask]

    t_min, t_max = float(all_t[0]), float(all_t[-1])
    frame_times = np.linspace(t_min, t_max, n_frames)

    chaser_x = np.interp(frame_times, all_t, all_p[:, 0])
    chaser_y = np.interp(frame_times, all_t, all_p[:, 1])
    chaser_z = np.interp(frame_times, all_t, all_p[:, 2])

    # Precompute cumulative delta-v and capture times per hop
    capture_times = {h.to_id: float(h.times_s[-1]) for h in hops}
    cum_dv_knots = [0.0] + list(np.cumsum([h.dv_km_s for h in hops]))
    time_knots = [t_min] + [float(h.times_s[-1]) for h in hops]

    bg_color = "#060913"
    panel_color = "#0b1124"
    text_color = "#e6edf3"
    grid_color = "#1f2a44"

    fig = plt.figure(figsize=(11, 8.5), dpi=110, facecolor=bg_color)
    ax = fig.add_subplot(111, projection="3d", facecolor=bg_color)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor(panel_color)
        axis.pane.set_edgecolor(grid_color)
        axis._axinfo["grid"]["color"] = grid_color
        axis._axinfo["grid"]["linewidth"] = 0.5

    # Starfield
    rng = np.random.default_rng(11)
    lim = R_E + max(t.altitude_km for t in catalog) + 700.0
    star_r = lim * 1.15
    phi = rng.uniform(0, 2 * np.pi, 180)
    cos_th = rng.uniform(-1, 1, 180)
    sin_th = np.sqrt(1 - cos_th ** 2)
    ax.scatter(
        star_r * sin_th * np.cos(phi),
        star_r * sin_th * np.sin(phi),
        star_r * cos_th,
        s=rng.uniform(1.0, 5.0, 180),
        c="#cbd5e1",
        alpha=0.45,
        depthshade=False,
    )

    # Earth sphere
    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 18)
    ex = R_E * np.outer(np.cos(u), np.sin(v))
    ey = R_E * np.outer(np.sin(u), np.sin(v))
    ez = R_E * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(ex, ey, ez, color="#123a6d", alpha=0.78, edgecolor="none")

    # Background orbits
    for t in catalog:
        orb_t = np.linspace(0.0, t.period_s, 140)
        orb_p, _ = propagate_circular_orbit(t, orb_t)
        ax.plot(orb_p[:, 0], orb_p[:, 1], orb_p[:, 2], color="#334155", lw=0.8, alpha=0.55)

    # Precompute target trajectories across frame_times
    target_trajs = {
        t.id: propagate_circular_orbit(t, frame_times)[0] for t in catalog
    }
    obs_trajs = (
        [(obs.name, obs.trajectory(frame_times)) for obs in dyn_obstacles]
        if dyn_obstacles
        else []
    )

    # Dynamic plot artists
    trail_line, = ax.plot([], [], [], color="#00f5d4", lw=2.4, label="Chaser Path")
    chaser_dot, = ax.plot([], [], [], marker="D", markersize=8, color="#00f5d4",
                          markeredgecolor="#ffffff", linestyle="None", label="Chaser")

    debris_dots = {}
    for t in catalog:
        is_depot = (t.id == 0)
        c = "#38bdf8" if is_depot else "#ffca3a"
        mk = "^" if is_depot else "o"
        dot, = ax.plot([], [], [], marker=mk, markersize=7 if is_depot else 6.5,
                       color=c, markeredgecolor="#ffffff", linestyle="None")
        debris_dots[t.id] = dot

    obs_dots = []
    for name, _ in obs_trajs:
        odot, = ax.plot([], [], [], marker="X", markersize=9, color="#ff595e",
                        markeredgecolor="#ffffff", linestyle="None", label=f"Hazard: {name}")
        obs_dots.append(odot)

    hud_text = ax.text2D(
        0.02, 0.96, "", transform=ax.transAxes, color=text_color, fontsize=9.5,
        family="monospace", va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor="#334155", alpha=0.88),
    )

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("ECI X (km)", color=text_color, fontsize=8.5)
    ax.set_ylabel("ECI Y (km)", color=text_color, fontsize=8.5)
    ax.set_zlabel("ECI Z (km)", color=text_color, fontsize=8.5)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    ax.set_title(
        f"Active Debris Removal 3D Mission Animation — Route {route}",
        color="#ffffff", fontsize=11.5, fontweight="bold", pad=10,
    )
    ax.legend(loc="lower left", fontsize=8, facecolor="#0f172a", edgecolor=grid_color, labelcolor=text_color)

    def _update(frame: int):
        t_now = frame_times[frame]
        trail_line.set_data_3d(chaser_x[: frame + 1], chaser_y[: frame + 1], chaser_z[: frame + 1])
        chaser_dot.set_data_3d([chaser_x[frame]], [chaser_y[frame]], [chaser_z[frame]])

        captured = 0
        for tid, dot in debris_dots.items():
            pos = target_trajs[tid][frame]
            dot.set_data_3d([pos[0]], [pos[1]], [pos[2]])
            if tid != 0 and tid in capture_times and t_now >= capture_times[tid]:
                dot.set_color("#22c55e")  # Green when captured
                captured += 1

        for idx, (_, o_traj) in enumerate(obs_trajs):
            op = o_traj[frame]
            obs_dots[idx].set_data_3d([op[0]], [op[1]], [op[2]])

        dv_now = float(np.interp(t_now, time_knots, cum_dv_knots))
        n_targets = len(route) - 1
        hud_text.set_text(
            f"Mission Time : {t_now:7.1f} s\n"
            f"Captured     : {captured}/{n_targets} debris\n"
            f"Delta-v Used : {dv_now:6.3f} km/s"
        )
        ax.view_init(elev=22, azim=35 + 0.4 * frame)
        return [trail_line, chaser_dot, hud_text, *debris_dots.values(), *obs_dots]

    anim = FuncAnimation(fig, _update, frames=n_frames, interval=1000 // fps, blit=False)
    anim.save(save_path, writer=PillowWriter(fps=fps))
    if show:
        plt.show()
    plt.close(fig)
    return save_path
