from __future__ import annotations

import matplotlib.pyplot as plt


def render_book_surface(X, Y, Z, title: str = "Book surface"):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, linewidth=0, antialiased=True)
    ax.set_xlabel("Time")
    ax.set_ylabel("Price")
    ax.set_zlabel("Depth")
    ax.set_title(title)
    return fig, ax
