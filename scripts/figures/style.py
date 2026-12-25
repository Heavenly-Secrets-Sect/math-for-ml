"""Style dùng chung cho mọi hình trong repo. Chỉ cần numpy và matplotlib."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"

# Thứ tự cố định: dùng từ trái sang phải, không xoay vòng.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

# Độ lớn: một màu nhạt -> đậm. Có dấu (âm/dương): hai màu, giữa là xám.
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f8fe", "#8dbdf0", BLUE, "#0d3f7a"])
DIV = LinearSegmentedColormap.from_list("div", ["#b8480f", ORANGE, "#efefef", BLUE, "#0d3f7a"])


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 100, "savefig.dpi": 160, "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "lines.linewidth": 2, "lines.markersize": 8,
        "legend.frameon": False, "figure.constrained_layout.use": True,
        "axes.prop_cycle": plt.cycler(color=SERIES),
    })


def save(fig, week, name):
    """save(fig, 1, "ngay-01-vector") -> figures/tuan-1/ngay-01-vector.png"""
    out = FIG / f"tuan-{week}" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(out.relative_to(ROOT))


def arrow(ax, start, end, color=BLUE, label=None, offset=(6, 6), lw=2.5, ls="-"):
    """Mũi tên vector từ start đến end, nhãn đặt ở đầu mũi tên."""
    ax.annotate("", xy=end, xytext=start, zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=16))
    if label:
        ax.annotate(label, xy=end, xytext=offset, textcoords="offset points",
                    color=INK, fontsize=12, fontweight="bold", zorder=4)


def plane(ax, lim=4):
    """Mặt phẳng toạ độ vuông góc, tỉ lệ hai trục bằng nhau."""
    lo, hi = (-lim, lim) if not hasattr(lim, "__len__") else lim
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.axhline(0, color="#9a9a9a", lw=1, zorder=1)
    ax.axvline(0, color="#9a9a9a", lw=1, zorder=1)


setup()
