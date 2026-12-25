"""Tab 5: Live 3D mission animation GIF display, regenerate/download buttons, and telemetry cards."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.visualize import animate_mission


def render(results: dict[str, object]) -> None:
    st.caption("3D mission playback showing orbital propagation, debris captures, and hazard avoidance.")

    av_hops = results["avoidance_hops"]
    route = results["best_route"]
    events = results.get("avoidance_events", [])

    # Telemetry cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Mission Δv", f"{results['best_dv']:.4f} km/s")
    c2.metric("Mission Duration", f"{results['best_dt']:.1f} s")
    c3.metric("Debris Captured", f"{len(route) - 1} / {results['n_debris']}")
    c4.metric("Conflicts Avoided", f"{len(events)}")

    col_regen, col_dl, _ = st.columns([1.2, 1.2, 2.0])
    if col_regen.button("Regenerate Mission Animation", width='stretch'):
        with st.spinner("Rendering 3D Matplotlib animation GIF..."):
            try:
                out_gif = animate_mission(
                    results["catalog"],
                    route,
                    av_hops,
                    dyn_obstacles=results.get("dyn_obstacles", []),
                    save_path="outputs/mission_animation.gif",
                    fps=16,
                    n_frames=72,
                    show=False,
                )
                results["gif_path"] = str(out_gif)
                st.success("Animation regenerated!")
            except Exception as exc:
                st.error(f"Could not regenerate animation: {exc}")

    gif_path = results.get("gif_path")
    if gif_path and Path(gif_path).exists():
        gif_bytes = Path(gif_path).read_bytes()
        col_dl.download_button(
            "Download Mission GIF",
            data=gif_bytes,
            file_name="mission_animation.gif",
            mime="image/gif",
            width='stretch',
        )
        st.image(gif_bytes, caption=f"3D Mission Animation — Route {route}", width='stretch')
    else:
        st.info("No saved animation found yet. Click **Regenerate Mission Animation** to create it.")
