"""Shared plotting and animated telemetry replay utilities."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from IPython.display import HTML

from src.track_map import compute_track_boundaries

G0 = 9.80665


def create_telemetry_animation(
    df,
    track_df=None,
    skip=20,
    tail_points=50,
    interval_ms=50,
    title='Telemetry Replay',
    figsize=(10, 8),
):
    """Build an HTML5 animated telemetry replay for any unified-schema DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Unified telemetry DataFrame containing 'pos_E', 'pos_N', 'time'
        (and optionally 'vx', 'ay').
    track_df : pd.DataFrame or None
        Optional TUMFTM centerline DataFrame for plotting track centerline & limits.
    skip : int
        Downsampling stride across rows of `df`.
    tail_points : int
        Number of trailing downsampled points to show behind the car marker.
    interval_ms : int
        Delay between frames in milliseconds.
    title : str
        Plot title.
    figsize : tuple[int, int]
        Matplotlib figure size.

    Returns
    -------
    video_html : IPython.display.HTML
        Embedded HTML5 video player ready to display in Jupyter.
    """
    fig, ax = plt.subplots(figsize=figsize)

    valid = df.dropna(subset=['pos_E', 'pos_N']).copy()
    pos_E = valid['pos_E'].values
    pos_N = valid['pos_N'].values
    times = valid['time'].values
    vx = valid['vx'].values if 'vx' in valid.columns else None
    ay = valid['ay'].values if 'ay' in valid.columns else None

    if track_df is not None:
        ax.plot(track_df['x_m'], track_df['y_m'], 'g-', alpha=0.5, label='OSM Centerline')
        left_x, left_y, right_x, right_y = compute_track_boundaries(track_df)
        ax.plot(left_x, left_y, 'r--', alpha=0.3)
        ax.plot(right_x, right_y, 'b--', alpha=0.3)
    else:
        # Show full trajectory outline in light gray as track reference
        ax.plot(pos_E[::max(1, skip // 2)], pos_N[::max(1, skip // 2)],
                color='lightgray', lw=2.0, label='Full Trajectory')

    pos_E_ds = pos_E[::skip]
    pos_N_ds = pos_N[::skip]
    times_ds = times[::skip]
    vx_ds = vx[::skip] if vx is not None else None
    ay_ds = ay[::skip] if ay is not None else None

    telemetry_trail, = ax.plot([], [], 'k-', alpha=0.8, lw=1.8, label='Telemetry Path')
    car_dot, = ax.plot([], [], 'ro', markersize=8, label='Car')
    hud_text = ax.text(
        0.02, 0.96, '', transform=ax.transAxes, fontsize=11,
        verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
    )

    ax.set_xlabel('East Position (m)')
    ax.set_ylabel('North Position (m)')
    ax.set_title(title)
    ax.axis('equal')
    ax.grid(True, alpha=0.4)
    ax.legend(loc='upper right')

    def init():
        telemetry_trail.set_data([], [])
        car_dot.set_data([], [])
        hud_text.set_text('')
        return telemetry_trail, car_dot, hud_text

    def update(frame):
        start_idx = max(0, frame - tail_points)
        telemetry_trail.set_data(pos_E_ds[start_idx:frame + 1], pos_N_ds[start_idx:frame + 1])
        car_dot.set_data([pos_E_ds[frame]], [pos_N_ds[frame]])

        lines = [f'Time: {times_ds[frame]:6.1f} s']
        if vx_ds is not None and np.isfinite(vx_ds[frame]):
            lines.append(f'Speed: {vx_ds[frame] * 3.6:5.1f} km/h')
        if ay_ds is not None and np.isfinite(ay_ds[frame]):
            lines.append(f'Lat G: {ay_ds[frame] / G0:+5.2f} G')
        hud_text.set_text('\n'.join(lines))
        return telemetry_trail, car_dot, hud_text

    ani = animation.FuncAnimation(
        fig, update, frames=len(pos_E_ds), init_func=init, blit=True, interval=interval_ms
    )

    video_html = HTML(ani.to_html5_video())
    plt.close(fig)
    return video_html
