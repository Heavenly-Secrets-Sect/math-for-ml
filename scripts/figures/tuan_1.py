"""Hình tuần 1: đại số tuyến tính. Chạy: python scripts/figures/tuan_1.py"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from style import (AQUA, BLUE, DIV, GREEN, INK, MUTED, ORANGE, SEQ, VIOLET, YELLOW,
                   arrow, plane, plt, save)

# Hình có tỉ lệ trục bằng nhau dễ bị cắt nhãn nếu không ôm sát nội dung.
plt.rcParams.update({"savefig.bbox": "tight", "savefig.pad_inches": 0.15})

O = np.zeros(2)
GREY = "#c4c4c4"
BOX = dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.5)


def rot(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def lattice(ax, A, n=6, color=GREY, lw=0.9):
    """Vẽ ảnh của lưới vuông qua ma trận A."""
    A = np.asarray(A, float)
    for k in range(-n, n + 1):
        for seg in ([[k, k], [-n, n]], [[-n, n], [k, k]]):
            ax.plot(*(A @ np.array(seg, float)), color=color, lw=lw, zorder=0.5)


def note(ax, x, y, text, **kw):
    kw = {"color": INK, "fontsize": 10.5, "bbox": BOX, "zorder": 6, **kw}
    ax.text(x, y, text, **kw)


def right_angle(ax, p, d1, d2, s=0.25):
    d1, d2 = d1 / np.linalg.norm(d1) * s, d2 / np.linalg.norm(d2) * s
    ax.plot(*np.array([p + d1, p + d1 + d2, p + d2]).T, color=INK, lw=1.2, zorder=4)


# ---------------------------------------------------------------- Ngày 01

def ngay_01_to_hop():
    u, v = np.array([2., 1.]), np.array([-1., 1.])
    fig, ax = plt.subplots(figsize=(7, 6.2))
    plane(ax, (-2, 5))
    ax.grid(False)
    lattice(ax, np.column_stack([u, v]), 8)
    ax.plot(*np.array([v, 2 * u + v]).T, color=BLUE, lw=1.5, ls="--")
    arrow(ax, O, 2 * u, BLUE, "2u", (8, -4), lw=1.8)
    arrow(ax, 2 * u, 2 * u + v, ORANGE, lw=1.8)
    arrow(ax, O, u, BLUE, "u = (2, 1)", (2, -18), lw=3.5)
    arrow(ax, O, v, ORANGE, "v = (−1, 1)", (-58, 8), lw=3.5)
    arrow(ax, O, 2 * u + v, AQUA, "2u + v = (3, 3)", (-30, 9), lw=3.5)
    note(ax, 3.6, 2.55, "+ v")
    ax.set_title("Tổ hợp tuyến tính: đi 2 bước theo u, rồi 1 bước theo v")
    ax.set_xlabel("thành phần thứ nhất")
    ax.set_ylabel("thành phần thứ hai")
    save(fig, 1, "ngay-01-to-hop-tuyen-tinh")


def ngay_01_span():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
    u = np.array([2., 1.])
    t = np.array([-3., 3.])
    for ax in axes[:2]:
        plane(ax)
        ax.plot(*np.outer(u, t), color=BLUE, lw=9, alpha=0.2, solid_capstyle="butt")
    arrow(axes[0], O, u, BLUE, "u", (4, -18))
    axes[0].set_title("span{u}: một đường thẳng")
    arrow(axes[1], O, u, BLUE, "u", (4, -18))
    arrow(axes[1], O, -1.5 * u, ORANGE, "v = −1.5u", (6, -14))
    axes[1].set_title("v cùng phương u: vẫn là đường thẳng")
    ax = axes[2]
    v = np.array([-1., 1.5])
    plane(ax)
    ax.grid(False)
    ax.axhspan(-4, 4, color=BLUE, alpha=0.1, lw=0)
    lattice(ax, np.column_stack([u, v]), 8, "#a9c9ee")
    arrow(ax, O, u, BLUE, "u", (4, -18))
    arrow(ax, O, v, ORANGE, "v", (-14, 6))
    ax.set_title("v khác phương u: cả mặt phẳng")
    for ax, s in zip(axes, ["số chiều = 1", "số chiều = 1 (phụ thuộc tuyến tính)",
                            "số chiều = 2 (độc lập tuyến tính)"]):
        ax.set_xlabel(s)
    fig.suptitle("Vùng tô xanh là span: mọi điểm tới được bằng tổ hợp tuyến tính",
                 color=INK, fontsize=12)
    save(fig, 1, "ngay-01-span")


def ngay_01_co_so():
    x = np.array([3., 3.])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.9))
    data = [(np.eye(2), (3, 3), "e₁", "e₂", "Cơ sở chuẩn: toạ độ (3, 3)"),
            (np.array([[2., -1.], [1., 1.]]), (2, 1), "u", "v", "Cơ sở {u, v}: toạ độ (2, 1)")]
    for ax, (B, c, n1, n2, title) in zip(axes, data):
        plane(ax, (-2, 5))
        ax.grid(False)
        lattice(ax, B, 9)
        b1, b2 = B.T
        ax.plot(*np.array([c[0] * b1, x]).T, color=ORANGE, ls="--", lw=1.6)
        ax.plot(*np.array([O, c[0] * b1]).T, color=BLUE, ls="--", lw=1.6)
        arrow(ax, O, b1, BLUE, n1, (2, -18))
        arrow(ax, O, b2, ORANGE, n2, (-18, 4))
        arrow(ax, O, x, AQUA, "x", (6, 4), lw=3)
        ax.set_title(title)
        ax.set_xlabel(f"x = {c[0]}·{n1} + {c[1]}·{n2}".replace("1·", ""))
    fig.suptitle("Cùng một mũi tên x, hai cơ sở, hai bộ toạ độ", color=INK, fontsize=12)
    save(fig, 1, "ngay-01-co-so-toa-do")


# ---------------------------------------------------------------- Ngày 02

def ngay_02_dot():
    a = np.array([3., 0.])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, deg, title in zip(axes, [50, 90, 130],
                              ["Góc nhọn: tích dương", "Vuông góc: tích bằng 0",
                               "Góc tù: tích âm"]):
        b = 2.5 * np.array([np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))])
        plane(ax, 4)
        ax.set_ylim(-1.5, 3.2)
        p = np.array([b[0], 0.])
        if deg != 90:
            ax.plot(*np.array([b, p]).T, color=MUTED, ls="--", lw=1.5)
            ax.plot(*np.array([O, p]).T, color=AQUA, lw=8, alpha=0.75, zorder=2,
                    solid_capstyle="butt")
            right_angle(ax, p, -p, b - p)
        else:
            right_angle(ax, O, a, b)
        arrow(ax, O, a, BLUE, "a", (2, 8))
        arrow(ax, O, b, ORANGE, "b", (6, 4))
        if deg != 90:
            th = np.linspace(0, np.deg2rad(deg), 40)
            ax.plot(0.6 * np.cos(th), 0.6 * np.sin(th), color=INK, lw=1.2)
        ax.set_title(title)
        dot = 0.0 if deg == 90 else a @ b
        ax.set_xlabel(f"góc {deg}°,  a·b = 3 × ({p[0] if deg != 90 else 0:.2f}) = {dot:.2f}"
                      .replace("-", "−"))
    axes[0].legend(handles=[Line2D([], [], color=AQUA, lw=8, alpha=0.75,
                                   label="bóng của b trên phương a")],
                   loc="lower left", fontsize=10)
    fig.suptitle("Tích vô hướng = độ dài a × bóng có dấu của b trên phương a",
                 color=INK, fontsize=12)
    save(fig, 1, "ngay-02-tich-vo-huong-goc")


def ngay_02_ball():
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    plane(ax, 1.75)
    th = np.linspace(0, 2 * np.pi, 400)
    ax.fill([1, 1, -1, -1], [1, -1, -1, 1], facecolor=AQUA, alpha=0.10)
    ax.fill(np.cos(th), np.sin(th), facecolor=ORANGE, alpha=0.12)
    ax.fill([1, 0, -1, 0], [0, 1, 0, -1], facecolor=BLUE, alpha=0.18)
    ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color=BLUE, lw=2.5, label="L1: |x₁| + |x₂| = 1")
    ax.plot(np.cos(th), np.sin(th), color=ORANGE, lw=2.5, label="L2: √(x₁² + x₂²) = 1")
    ax.plot([1, 1, -1, -1, 1], [1, -1, -1, 1, 1], color=AQUA, lw=2.5,
            label="L∞: max(|x₁|, |x₂|) = 1")
    for r, name in [(0.5, "L1"), (np.sqrt(.5), "L2"), (1, "L∞")]:
        ax.plot(r, r, "o", color=INK, ms=6, zorder=5)
        ax.annotate(name, (r, r), xytext=(7, 5), textcoords="offset points",
                    fontweight="bold", color=INK, bbox=BOX, zorder=5)
    ax.plot([0, 1.5], [0, 1.5], color=MUTED, lw=1, ls=":")
    ax.set_title("Các điểm có chuẩn bằng 1 theo ba cách đo")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.22), fontsize=10,
              columnspacing=1.2)
    save(fig, 1, "ngay-02-qua-cau-don-vi")


def ngay_02_reg():
    H, ws = np.array([[1., .3], [.3, 1.]]), np.array([0.7, 2.2])
    f = lambda w: np.einsum("...i,ij,...j->...", w - ws, H, w - ws)
    th = np.linspace(0, 2 * np.pi, 40001)
    circ = np.stack([np.cos(th), np.sin(th)], 1)
    balls = [("L1: nghiệm rơi vào góc, w₁ = 0", circ / np.abs(circ).sum(1, keepdims=True), BLUE),
             ("L2: nghiệm co lại, w₁ vẫn khác 0", circ, ORANGE)]
    g = np.linspace(-1.6, 3.4, 300)
    W = np.stack(np.meshgrid(g, g), -1)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.7))
    for ax, (title, P, c) in zip(axes, balls):
        plane(ax, (-1.6, 3.4))
        best = P[np.argmin(f(P))]
        best = np.where(np.abs(best) < 1e-3, 0, best)
        ax.contour(g, g, f(W), levels=np.sort([.15, .6, float(f(best)), 3.2, 5.5]),
                   colors=[MUTED], linewidths=1.1)
        ax.fill(*P.T, facecolor=c, alpha=0.2, edgecolor=c, lw=2.5)
        ax.plot(*ws, "x", color=INK, ms=9, mew=2.5)
        note(ax, ws[0] + .15, ws[1] - .07, "nghiệm không ràng buộc")
        ax.plot(*best, "o", color=GREEN, ms=11, zorder=6, mec="white")
        note(ax, best[0] + .2, best[1] + .12,
             f"({best[0]:.2f}; {best[1]:.2f})", fontweight="bold")
        ax.set_title(title)
        ax.set_xlabel("w₁")
        ax.set_ylabel("w₂")
        ax.legend(handles=[Line2D([], [], color=c, lw=7, alpha=.5, label="vùng chuẩn ≤ 1"),
                           Line2D([], [], color=MUTED, lw=1.1, label="đường mức của hàm mất mát"),
                           Line2D([], [], color=GREEN, marker="o", ls="", label="nghiệm có ràng buộc")],
                  loc="lower right", fontsize=9)
    save(fig, 1, "ngay-02-l1-l2-regularization")


# ---------------------------------------------------------------- Ngày 03

def ngay_03_grid():
    A = np.array([[2., -1.], [1., 1.]])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.9))
    sq = np.array([[0, 1, 1, 0], [0, 0, 1, 1]], float)
    x = np.array([1., 2.])
    for ax, M, title, n1, n2, nx, area in [
            (axes[0], np.eye(2), "Trước biến đổi", "e₁", "e₂", "x = (1, 2)", "1"),
            (axes[1], A, "Sau khi nhân với A", "Ae₁ = (2, 1)", "Ae₂ = (−1, 1)",
             "Ax = (0, 3)", "3")]:
        plane(ax, 4)
        ax.grid(False)
        lattice(ax, M, 9)
        ax.add_patch(Polygon((M @ sq).T, facecolor=YELLOW, alpha=0.4, lw=0, zorder=1))
        first = area == "1"
        arrow(ax, O, M[:, 0], BLUE, n1, (4, -16))
        arrow(ax, O, M[:, 1], ORANGE, n2, (-20, 4) if first else (-88, 6))
        arrow(ax, O, M @ x, AQUA, nx, (8, 0))
        c = (M @ sq).mean(1)
        ax.text(*c, area, ha="center", va="center", fontsize=12, color=INK, fontweight="bold")
        ax.set_title(title)
    axes[0].set_xlabel("ô vuông vàng có diện tích 1")
    axes[1].set_xlabel("ô vàng thành hình bình hành diện tích 3 = det A")
    save(fig, 1, "ngay-03-luoi-bien-dang")


def ngay_03_det():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
    sq = np.array([[0, 1, 1, 0], [0, 0, 1, 1]], float)
    for ax, A, title, sub in [
            (axes[0], [[2, 1], [0, 1.5]], "det = 3: phóng diện tích 3 lần",
             "giữ hướng quay từ xanh sang cam"),
            (axes[1], [[1, 2], [2, 1]], "det = −3: phóng 3 lần và lật",
             "hướng quay từ xanh sang cam bị đảo"),
            (axes[2], [[2, 1], [1, .5]], "det = 0: bẹp thành đường thẳng",
             "mất thông tin, không đảo ngược được")]:
        A = np.array(A, float)
        plane(ax, (-1.5, 4))
        ax.grid(False)
        if abs(np.linalg.det(A)) > 1e-9:
            lattice(ax, A, 8)
            ax.add_patch(Polygon((A @ sq).T, facecolor=YELLOW, alpha=.45, lw=0, zorder=1))
        else:
            ax.plot([-6, 6], [-3, 3], color=YELLOW, lw=9, alpha=.45)
        first_low = title.startswith("det = −3")
        arrow(ax, O, A[:, 0], BLUE, "Ae₁", (-34, 6) if first_low else (4, -18), lw=3)
        arrow(ax, O, A[:, 1], ORANGE, "Ae₂", (6, -12) if first_low else (-14, 8), lw=3)
        ax.set_title(title)
        ax.set_xlabel(sub)
    save(fig, 1, "ngay-03-dinh-thuc")


def ngay_03_order():
    F = np.array([[0, 0], [0, 2], [1.2, 2], [1.2, 1.6], [.4, 1.6], [.4, 1.2],
                  [.9, 1.2], [.9, .8], [.4, .8], [.4, 0]]).T
    R, S = rot(90), np.array([[1., 1.], [0., 1.]])
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.7))
    rows = [[(np.eye(2), "Ban đầu", BLUE), (R, "Bước 1: quay 90° (R)", BLUE),
             (S @ R, "Bước 2: trượt (S), kết quả SR", BLUE)],
            [(np.eye(2), "Ban đầu", ORANGE), (S, "Bước 1: trượt (S)", ORANGE),
             (R @ S, "Bước 2: quay 90° (R), kết quả RS", ORANGE)]]
    for r in range(2):
        for ax, (M, t, c) in zip(axes[r], rows[r]):
            plane(ax, 3.5)
            ax.set_ylim(-.8, 3.6)
            ax.add_patch(Polygon((M @ F).T, facecolor=c, alpha=.45, edgecolor=c, lw=2, zorder=2))
            ax.set_title(t, fontsize=11)
    fig.suptitle("Đổi thứ tự nhân thì kết quả khác: SR ≠ RS", color=INK, fontsize=13)
    save(fig, 1, "ngay-03-thu-tu-nhan")


# ---------------------------------------------------------------- Ngày 04

def ngay_04_lines():
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    t = np.linspace(-3, 6, 2)
    cases = [("Duy nhất một nghiệm", 3 - t, t - 1, "x + y = 3", "x − y = 1"),
             ("Vô nghiệm: song song", 3 - t, 1 - t, "x + y = 3", "2x + 2y = 2"),
             ("Vô số nghiệm: trùng nhau", 3 - t, 3 - t, "x + y = 3", "2x + 2y = 6")]
    for i, (ax, (title, y1, y2, l1, l2)) in enumerate(zip(axes, cases)):
        plane(ax, (-2, 5))
        ax.plot(t, y1, color=BLUE, lw=7 if i == 2 else 2.5, alpha=.45 if i == 2 else 1, label=l1)
        ax.plot(t, y2, color=ORANGE, lw=2.5, ls="--" if i == 2 else "-", label=l2)
        if i == 0:
            ax.plot(2, 1, "o", color=GREEN, ms=11, zorder=5, mec="white")
            note(ax, 2.4, .85, "(2, 1)", fontweight="bold")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=10)
        ax.set_xlabel(["hạng A = 2, hạng [A | b] = 2", "hạng A = 1, hạng [A | b] = 2",
                       "hạng A = 1, hạng [A | b] = 1"][i])
    save(fig, 1, "ngay-04-ba-truong-hop-nghiem")


def ngay_04_subspaces():
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6))
    t = np.array([-6., 6.])
    for ax in axes:
        plane(ax, (-5, 5))
    ax = axes[0]
    ax.plot(t, 2 * t, color=BLUE, label="không gian hàng: phương (1, 2)")
    ax.plot(t, -t / 2, color=ORANGE, label="không gian null: phương (2, −1)")
    x, n = np.array([1., 2.]), np.array([2., -1.])
    ax.plot(*np.array([x - 3 * n, x + 3 * n]).T, color=GREEN, ls="--", lw=1.6,
            label="các x có cùng Ax = (5, 10)")
    for p, s, off in [(x, "(1, 2)", (15, 3)), (x + n, "(3, 1)", (8, 6)), (x - n, "(−1, 3)", (0, 10))]:
        ax.plot(*p, "o", color=GREEN, ms=8, zorder=5)
        ax.annotate(s, p, xytext=off, textcoords="offset points", color=INK, bbox=BOX)
    right_angle(ax, O, x, n, .4)
    ax.set_title("Phía đầu vào")
    ax.legend(loc="lower left", fontsize=9.5, framealpha=1, frameon=True, edgecolor="none")
    ax = axes[1]
    ax.plot(t, 2 * t, color=AQUA, label="không gian cột: phương (1, 2)")
    ax.plot(t, -t / 2, color=VIOLET, label="không gian null trái: phương (2, −1)")
    right_angle(ax, O, x, n, .4)
    b = np.array([2., 4.])
    ax.plot(*b, "o", color=AQUA, zorder=5)
    ax.annotate("b = (2, 4): có nghiệm", b, xytext=(-162, -4), textcoords="offset points",
                color=INK, bbox=BOX)
    b2 = np.array([4., 3.])
    ax.plot(*b2, "x", color=INK, mew=2.5, zorder=5)
    ax.annotate("b = (4, 3):\nvô nghiệm", b2, xytext=(-28, -36), textcoords="offset points",
                color=INK, bbox=BOX)
    ax.set_title("Phía đầu ra")
    ax.legend(loc="lower left", fontsize=9.5, framealpha=1, frameon=True, edgecolor="none")
    fig.suptitle("Bốn không gian con của A có hai hàng (1, 2) và (2, 4), hạng 1",
                 color=INK, fontsize=12)
    save(fig, 1, "ngay-04-bon-khong-gian-con")


def ngay_04_cond():
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.7))
    t = np.linspace(-3, 6, 2)
    for ax, A, title in [(axes[0], [[1, 1], [1, -1]], "Hai đường vuông góc"),
                         (axes[1], [[1, 1], [1, 1.1]], "Hai đường gần song song")]:
        A = np.array(A, float)
        b = A @ np.array([1., 1.])
        b2 = b + [0, .2]
        s, s2 = np.linalg.solve(A, b), np.linalg.solve(A, b2)
        line = lambda k, bb: (bb[k] - A[k, 0] * t) / A[k, 1]
        plane(ax, (-2.5, 4.5))
        ax.plot(t, line(0, b), color=BLUE, label="phương trình 1")
        ax.plot(t, line(1, b), color=ORANGE, label="phương trình 2")
        ax.plot(t, line(1, b2), color=ORANGE, ls="--", label="phương trình 2, b₂ tăng 0.2")
        ax.plot(*s, "o", color=INK, zorder=5)
        ax.plot(*s2, "o", color=GREEN, zorder=5)
        fmt = lambda p: f"({p[0]:g}; {p[1]:g})".replace("-", "−")
        f1 = "nghiệm cũ " + fmt(np.round(s, 3) + 0.0)
        f2 = "nghiệm mới " + fmt(np.round(s2, 3) + 0.0)
        ax.annotate(f1, s, xytext=(12, 12), textcoords="offset points", bbox=BOX, zorder=6)
        ax.annotate(f2, s2, xytext=(12, -22 if title.startswith("Hai đường cắt") else 6),
                    textcoords="offset points", bbox=BOX, zorder=6)
        ax.set_title(title)
        ax.set_xlabel(f"số điều kiện = {np.linalg.cond(A):.1f}")
        ax.legend(loc="lower left", fontsize=9.5, frameon=True, framealpha=1, edgecolor="none")
    save(fig, 1, "ngay-04-so-dieu-kien")


# ---------------------------------------------------------------- Ngày 05

def ngay_05_proj():
    fig = plt.figure(figsize=(8, 6.4))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    g = np.array([-.4, 3.2])
    X, Y = np.meshgrid(g, g)
    ax.plot_surface(X, Y, 0 * X, color=BLUE, alpha=.16, zorder=0)
    for k in np.linspace(*g, 7):
        ax.plot([k, k], g, [0, 0], color=BLUE, alpha=.2, lw=.8, zorder=1)
        ax.plot(g, [k, k], [0, 0], color=BLUE, alpha=.2, lw=.8, zorder=1)
    y, p = np.array([2., 2.2, 2.2]), np.array([2., 2.2, 0.])
    q = dict(arrow_length_ratio=.1, lw=2.8)
    ax.quiver(0, 0, 0, 2.6, .5, 0, color=MUTED, **{**q, "lw": 1.8}, zorder=2)
    ax.quiver(0, 0, 0, .4, 2.6, 0, color=MUTED, **{**q, "lw": 1.8}, zorder=2)
    ax.quiver(0, 0, 0, *p, color=AQUA, zorder=3, **q)
    ax.quiver(0, 0, 0, *y, color=ORANGE, zorder=4, **q)
    ax.quiver(*p, *(y - p), color=VIOLET, zorder=4, **q)
    s, d = .25, -p / np.linalg.norm(p)
    ra = np.array([p + s * d, p + s * d + [0, 0, s], p + [0, 0, s]])
    ax.plot(*ra.T, color=INK, lw=1.2, zorder=5)
    for pos, txt in [((2.7, .5, 0), "a₁"), ((.25, 2.75, 0), "a₂"),
                     ((2.0, 2.2, 2.35), "y"), ((2.1, 2.45, 1.05), "r = y − ŷ"),
                     ((2.15, 2.25, -.3), "ŷ = Xw")]:
        ax.text(*pos, txt, color=INK, fontsize=12, fontweight="bold", zorder=9)
    ax.text(1.3, -.85, 0, "không gian cột của X", color=INK, fontsize=10.5, zorder=9,
            ha="center")
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, .72), zoom=1.25)
    ax.set_zlim(-.2, 2.5)
    ax.view_init(20, -58)
    ax.set_title("ŷ là điểm gần y nhất trong không gian cột; phần dư r vuông góc với nó",
                 fontsize=11.5, y=.88)
    save(fig, 1, "ngay-05-hinh-chieu-khong-gian-cot")


def ngay_05_reg():
    x, y = np.array([0., 1., 2.]), np.array([1., 2., 4.])
    X = np.column_stack([np.ones(3), x])
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    t = np.array([-.4, 2.5])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
    for ax, ww, title in [(axes[0], w, "Bình phương tối thiểu: y = 5/6 + 1.5x"),
                          (axes[1], np.array([1., 1.]), "Đường khác: y = 1 + x")]:
        ax.plot(t, ww[0] + ww[1] * t, color=BLUE, label="đường dự đoán")
        for a, b in zip(x, y):
            ax.plot([a, a], [b, ww[0] + ww[1] * a], color=VIOLET, lw=3)
        ax.plot([], [], color=VIOLET, lw=3, label="phần dư")
        ax.plot(x, y, "o", color=ORANGE, ms=10, zorder=4, label="dữ liệu")
        sse = ((X @ ww - y) ** 2).sum()
        note(ax, 1.25, .75, f"tổng bình phương phần dư = {sse:.3f}",
             ha="center")
        ax.set(xlabel="x", xlim=(-.4, 2.5), ylim=(.4, 5))
        ax.set_title(title)
    axes[0].set_ylabel("y")
    axes[0].legend(loc="upper left")
    save(fig, 1, "ngay-05-hoi-quy-phan-du")


def ngay_05_gs():
    a1, a2 = np.array([3., 1.]), np.array([1.5, 2.5])
    q1 = a1 / np.linalg.norm(a1)
    p = (q1 @ a2) * q1
    u2 = a2 - p
    q2 = u2 / np.linalg.norm(u2)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
    for ax in axes:
        plane(ax, (-1.3, 3.5))
    arrow(axes[0], O, a1, BLUE, "a₁", (-2, 8))
    arrow(axes[0], O, a2, ORANGE, "a₂", (6, 0))
    axes[0].set_title("1. Hai vector chưa vuông góc")
    ax = axes[1]
    arrow(ax, O, a1, GREY, "a₁", (-2, 8), lw=2)
    arrow(ax, O, p, AQUA, "bóng của a₂", (-22, -20))
    arrow(ax, O, a2, ORANGE, "a₂", (6, 0))
    arrow(ax, p, a2, VIOLET, lw=2.5)
    right_angle(ax, p, -p, a2 - p)
    note(ax, 2.05, 1.85, "u₂")
    ax.set_title("2. Trừ bóng trên a₁, còn u₂")
    ax = axes[2]
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GREY, lw=1.2))
    arrow(ax, O, q1, BLUE, "q₁", (6, 2))
    arrow(ax, O, q2, VIOLET, "q₂", (-10, 8))
    right_angle(ax, O, q1, q2, .18)
    ax.set_title("3. Chia cho độ dài: cơ sở trực chuẩn")
    save(fig, 1, "ngay-05-gram-schmidt")


# ---------------------------------------------------------------- Ngày 06

def ngay_06_eig():
    A = np.array([[2., 1.], [1., 2.]])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.9))
    r = np.sqrt(.5)
    th = np.linspace(0, 2 * np.pi, 300)
    circ = np.stack([np.cos(th), np.sin(th)])
    angs = [0, 90, 165]
    for ax, M, title in [(axes[0], np.eye(2), "Trước: các vector dài 1"),
                         (axes[1], A, "Sau khi nhân với A")]:
        plane(ax, 3.4)
        ax.plot(*(M @ circ), color=GREY, lw=1.5)
        for d in ([1, 1], [1, -1]):
            ax.plot(*np.outer(d, [-4, 4]), color=MUTED, ls=":", lw=1.3)
        for k in angs:
            v = np.array([np.cos(np.deg2rad(k)), np.sin(np.deg2rad(k))])
            if M is A:
                arrow(ax, O, v, "#dddddd", lw=1.8)
            arrow(ax, O, M @ v, "#8f8f8f", lw=2)
        arrow(ax, O, M @ [r, r], BLUE, "v₁" if M is not A else "Av₁ = 3v₁",
              (4, 6) if M is not A else (-72, 6), lw=3.5)
        arrow(ax, O, M @ [r, -r], ORANGE, "v₂" if M is not A else "Av₂ = v₂", (6, -12), lw=3.5)
        ax.set_title(title)
    axes[0].set_xlabel("đường chấm: hai phương riêng")
    axes[1].set_xlabel("v₁, v₂ nằm yên trên phương của mình; vector xám bị xoay")
    save(fig, 1, "ngay-06-vector-rieng-giu-huong")


def ngay_06_quad():
    g = np.linspace(-2, 2, 200)
    X, Y = np.meshgrid(g, g)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    data = [([[2, 1], [1, 2]], "Xác định dương: cái bát", "trị riêng 3 và 1"),
            ([[1, 1], [1, 1]], "Nửa xác định dương: máng", "trị riêng 2 và 0"),
            ([[1, 2], [2, 1]], "Không xác định: yên ngựa", "trị riêng 3 và −1")]
    for ax, (A, title, sub) in zip(axes, data):
        A = np.array(A, float)
        Z = A[0, 0] * X**2 + 2 * A[0, 1] * X * Y + A[1, 1] * Y**2
        cs = ax.contourf(X, Y, Z, levels=np.linspace(-12, 12, 25), cmap=DIV, extend="max")
        ax.contour(X, Y, Z, levels=[-3, -1, 1, 3, 6, 9], colors="white", linewidths=1)
        ax.set_aspect("equal")
        ax.grid(False)
        r = np.sqrt(.5)
        for d in ([r, r], [r, -r]):
            ax.plot(*np.outer(d, [-2.6, 2.6]), color=INK, ls=":", lw=1.5)
        ax.set(xlim=(-2, 2), ylim=(-2, 2), xlabel="x₁ (" + sub + ")")
        ax.set_title(title)
    axes[0].set_ylabel("x₂")
    fig.colorbar(cs, ax=axes, shrink=.8, label="giá trị xᵀAx", ticks=[-12, -6, 0, 6, 12])
    fig.suptitle("Dấu của trị riêng quyết định hình dạng của xᵀAx (đường chấm: phương riêng)",
                 color=INK, fontsize=12)
    save(fig, 1, "ngay-06-dang-toan-phuong")


def ngay_06_power():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    A = np.array([[2., 1.], [1., 2.]])
    x = np.array([1., -.7])
    x /= np.linalg.norm(x)
    ax = axes[0]
    plane(ax, (-1.25, 1.25))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GREY, lw=1.2))
    ax.plot([-2, 2], [-2, 2], color=MUTED, ls=":", lw=1.5)
    for k in range(5):
        arrow(ax, O, x, SEQ(.35 + .15 * k), f"x{'₀₁₂₃₄'[k]}", (6, 0), lw=2.5)
        x = A @ x
        x /= np.linalg.norm(x)
    ax.set_title("Vector xoay dần về phương riêng trội")
    ax.set_xlabel("đường chấm: phương của v₁, A có trị riêng 3 và 1")
    ax = axes[1]
    k = np.arange(21)
    r = np.sqrt(.5)
    for l2, c in [(1., BLUE), (2., ORANGE), (2.7, AQUA)]:
        a = (3 - l2) / 2
        M = np.array([[(3 + l2) / 2, a], [a, (3 + l2) / 2]])
        v, e = np.array([1., 0.]), []
        for _ in k:
            e.append(abs(v @ [r, -r]) / abs(v @ [r, r]))
            v = M @ v
            v /= np.linalg.norm(v)
        ax.semilogy(k, e, color=c, marker="o", ms=4, label=f"λ₂/λ₁ = {l2 / 3:.2f}")
    ax.set(xlabel="số bước lặp", ylabel="tan của góc lệch so với v₁", xticks=range(0, 21, 5))
    ax.set_title("λ₂ càng gần λ₁ thì hội tụ càng chậm")
    ax.legend()
    save(fig, 1, "ngay-06-power-iteration")


# ---------------------------------------------------------------- Ngày 07

def ngay_07_svd():
    A = np.array([[3., 0.], [4., 5.]])
    U = np.array([[1., -3.], [3., 1.]]) / np.sqrt(10)
    V = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2)
    S = np.diag([3 * np.sqrt(5), np.sqrt(5)])
    assert np.allclose(U @ S @ V.T, A)
    th = np.linspace(0, 2 * np.pi, 300)
    circ = np.stack([np.cos(th), np.sin(th)])
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.7))
    for ax, M, t, s, l in [
            (axes[0], np.eye(2), "Ban đầu", "v₁, v₂ trực chuẩn", ("v₁", "v₂")),
            (axes[1], V.T, "1. Xoay: Vᵀ", "đưa v₁, v₂ về hai trục", ("", "")),
            (axes[2], S @ V.T, "2. Co giãn: Σ", "σ₁ = 6.71 và σ₂ = 2.24", ("σ₁", "σ₂")),
            (axes[3], A, "3. Xoay: U", "hai bán trục là σ₁u₁, σ₂u₂", ("σ₁u₁", "σ₂u₂"))]:
        plane(ax, 7.6)
        P = M @ circ
        ax.fill(*P, facecolor=YELLOW, alpha=.22, edgecolor=YELLOW, lw=2)
        arrow(ax, O, M @ V[:, 0], BLUE, l[0], (-14, 8) if t == "2. Co giãn: Σ" else (4, 4), lw=3)
        arrow(ax, O, M @ V[:, 1], ORANGE, l[1], (-20, 5), lw=3)
        ax.set_title(t)
        ax.set_xlabel(s)
    fig.suptitle("SVD: mọi ma trận là xoay (hoặc lật), co giãn theo trục, rồi xoay (hoặc lật)",
                 color=INK, fontsize=12)
    save(fig, 1, "ngay-07-svd-xoay-co-gian")


def anh_tu_sinh(n=128):
    """Ảnh xám tự sinh: nền chuyển sắc, hình tròn, hình chữ nhật, sọc chéo."""
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    img = .25 + .35 * x + .15 * np.sin(6 * y)
    img[(x - .35)**2 + (y - .38)**2 < .055] = .95
    img[(x - .35)**2 + (y - .38)**2 < .015] = .15
    img[(x > .6) & (x < .88) & (y > .55) & (y < .85)] = .05
    band = np.abs(x + y - 1.55) < .035
    img[band] = .8
    return np.clip(img, 0, 1)


def ngay_07_image():
    img = anh_tu_sinh()
    U, s, Vt = np.linalg.svd(img, full_matrices=False)
    n = img.shape[0]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5))
    for ax, k in zip(axes, [1, 5, 20, None]):
        if k is None:
            Z, t, sub = img, "Ảnh gốc 128 × 128", f"{n * n} số"
        else:
            Z = (U[:, :k] * s[:k]) @ Vt[:k]
            err = np.linalg.norm(img - Z) / np.linalg.norm(img)
            t = f"Hạng k = {k}"
            sub = (f"lưu {k * (2 * n + 1)} số ({k * (2 * n + 1) / n**2:.0%}), "
                   f"sai số {err * 100:.1f}%")
        ax.imshow(Z, cmap="gray", vmin=0, vmax=1)
        ax.set(xticks=[], yticks=[], xlabel=sub)
        ax.grid(False)
        ax.set_title(t)
    fig.suptitle("Xấp xỉ hạng thấp của một ảnh tự sinh (mô phỏng); "
                 "sai số tương đối theo chuẩn Frobenius", color=INK, fontsize=12)
    save(fig, 1, "ngay-07-nen-anh")


def ngay_07_spectrum():
    s = np.linalg.svd(anh_tu_sinh(), compute_uv=False)
    k = np.arange(1, 41)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].semilogy(k, s[:40], color=BLUE, marker="o", ms=4)
    axes[0].set(xlabel="chỉ số i", ylabel="σᵢ (thang log)")
    axes[0].set_title("Giá trị kỳ dị giảm nhanh")
    e = np.sqrt(np.maximum(1 - np.cumsum(s**2) / (s**2).sum(), 0))
    axes[1].plot(k, 100 * e[:40], color=ORANGE, marker="o", ms=4)
    for kk in (5, 20):
        axes[1].annotate(f"k = {kk}: {100 * e[kk - 1]:.1f}%",
                         (kk, 100 * e[kk - 1]), xytext=(12, 16), textcoords="offset points",
                         arrowprops=dict(arrowstyle="-", color=MUTED))
    axes[1].set(xlabel="hạng k giữ lại", ylabel="sai số Frobenius tương đối (%)")
    axes[1].set_ylim(0)
    axes[1].set_title("Sai số còn lại theo số thành phần")
    fig.suptitle("Phổ của ảnh tự sinh (mô phỏng), 40 giá trị đầu", color=INK, fontsize=12)
    save(fig, 1, "ngay-07-pho-gia-tri-ky-di")


def ngay_07_pca():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 2)) @ np.diag([2., .6]) @ rot(30).T + [4, 3]
    mu = X.mean(0)
    Xc = X - mu
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    Vt = Vt * np.sign(Vt[np.arange(2), [0, 1]])[:, None]
    sd = s / np.sqrt(len(X) - 1)
    ratio = s**2 / (s**2).sum()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    ax = axes[0]
    ax.scatter(*X.T, s=26, color=BLUE, alpha=.55, lw=0)
    arrow(ax, mu, mu + 2 * sd[0] * Vt[0], ORANGE, "PC1", (4, 6), lw=3.5)
    arrow(ax, mu, mu + 2 * sd[1] * Vt[1], VIOLET, "PC2", (-10, 8), lw=3.5)
    ax.set_title("Hướng dữ liệu trải rộng nhất")
    ax.set_xlabel(f"mũi tên dài 2 độ lệch chuẩn; PC1 giữ {ratio[0]:.0%} phương sai")
    ax = axes[1]
    Z = mu + np.outer(Xc @ Vt[0], Vt[0])
    for a, b in zip(X, Z):
        ax.plot(*np.array([a, b]).T, color=GREY, lw=1, zorder=1)
    ax.scatter(*X.T, s=26, color=BLUE, alpha=.55, lw=0, label="dữ liệu gốc", zorder=2)
    ax.scatter(*Z.T, s=26, color=ORANGE, lw=0, label="hình chiếu lên PC1", zorder=3)
    ax.set_title("Giảm từ 2 chiều xuống 1 chiều")
    ax.set_xlabel("đoạn xám: thông tin bị bỏ, vuông góc với PC1")
    ax.legend(loc="upper left")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set(xlim=(-1.5, 9.5), ylim=(-1.2, 7.7))
    fig.suptitle("PCA trên dữ liệu mô phỏng (120 điểm, seed 0)", color=INK, fontsize=12)
    save(fig, 1, "ngay-07-pca")


if __name__ == "__main__":
    for f in (ngay_01_to_hop, ngay_01_span, ngay_01_co_so,
              ngay_02_dot, ngay_02_ball, ngay_02_reg,
              ngay_03_grid, ngay_03_det, ngay_03_order,
              ngay_04_lines, ngay_04_subspaces, ngay_04_cond,
              ngay_05_proj, ngay_05_reg, ngay_05_gs,
              ngay_06_eig, ngay_06_quad, ngay_06_power,
              ngay_07_svd, ngay_07_image, ngay_07_spectrum, ngay_07_pca):
        f()
