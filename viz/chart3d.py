from __future__ import annotations

import matplotlib.pyplot as plt


def render_3d_chart(x, y, z, title: str = "Encruzilhada3D"):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x, y, z)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    return fig, ax
