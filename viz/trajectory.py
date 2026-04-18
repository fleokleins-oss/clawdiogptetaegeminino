from __future__ import annotations

import matplotlib.pyplot as plt


def render_trajectory(times, capital, pressure, title: str = "Creature trajectory"):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(times, capital, pressure)
    ax.set_xlabel("Time")
    ax.set_ylabel("Capital")
    ax.set_zlabel("Pressure")
    ax.set_title(title)
    return fig, ax
