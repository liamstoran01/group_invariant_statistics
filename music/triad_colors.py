"""
Cyclic red (majors) / blue (minors) coloring for triad overlay plots.

Fixed tab:red / tab:blue overlays stay in heatmap_theory.py and
heatmap_chordbert.py. This module is the fifths-periodic shade cycle
used by heatmap_chordbert_cyclic.py and heatmap_wordvecs.py.
"""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D

import chordlib as cl

_RED_HEX = ["#7a0410", "#c1121f", "#e63946", "#f48c8c", "#9d0208"]
_BLUE_HEX = ["#023e8a", "#0077b6", "#48cae4", "#4361ee", "#012a4a"]


def _cyclic_cmap(name, hexes):
    cols = [to_rgb(h) for h in hexes] + [to_rgb(hexes[0])]
    return LinearSegmentedColormap.from_list(name, cols, N=256)


def _sample(cmap, n):
    return np.array([cmap(i / n)[:3] for i in range(n)])


MAJOR_CYCLE = _sample(_cyclic_cmap("maj_red", _RED_HEX), 12)
MINOR_CYCLE = _sample(_cyclic_cmap("min_blue", _BLUE_HEX), 12)


def chord_colors():
    """(24, 3) RGB. Majors 0–11, minors 12–23; shade index by fifths."""
    fifths = np.array([(pc * 7) % 12 for pc in range(12)])
    cols = np.zeros((cl.N, 3))
    for pc in range(12):
        cols[pc] = MAJOR_CYCLE[fifths[pc]]
        cols[12 + pc] = MINOR_CYCLE[fifths[pc]]
    return cols


def color_overlay(ax, texts, cols=None):
    """Recolor a theory_panel / chordbert_e5_panel: points and labels."""
    if cols is None:
        cols = chord_colors()
    for i, coll in enumerate(ax.collections):
        c12 = cols[:12] if i % 2 == 0 else cols[12:]
        if i < 2:
            coll.set_facecolor("none")
            coll.set_edgecolor(c12)
        else:
            coll.set_facecolor(c12)
            coll.set_edgecolor(c12)
    for t, c in zip(texts, cols):
        t.set_color(c)
        t.set_path_effects([])


class ColorCycleHandle:
    def __init__(self, colors):
        self.colors = np.asarray(colors)


class HandlerColorCycle(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        colors = orig_handle.colors
        n = len(colors)
        y = ydescent + 0.5 * height
        artists = []
        for i, c in enumerate(colors):
            x0 = xdescent + i * width / n
            x1 = xdescent + (i + 1) * width / n
            ln = Line2D([x0, x1], [y, y], color=c, lw=5.0,
                        solid_capstyle="butt", transform=trans)
            artists.append(ln)
        return artists


def legend_handles():
    return [
        ColorCycleHandle(MAJOR_CYCLE),
        ColorCycleHandle(MINOR_CYCLE),
        Line2D([0], [0], marker="o", color="gray", linestyle="None",
               markersize=9, markerfacecolor="gray"),
        Line2D([0], [0], marker="o", color="gray", linestyle="None",
               markersize=10, markerfacecolor="none",
               markeredgecolor="gray", markeredgewidth=1.5),
    ]


def legend_kwargs():
    return dict(
        labels=["major", "minor", "empirical", "theory"],
        handler_map={ColorCycleHandle: HandlerColorCycle()},
        loc="upper center", ncol=4, frameon=False,
        handletextpad=0.3, handlelength=2.6, columnspacing=1.2,
    )
