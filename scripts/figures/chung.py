"""Hình chung: tổng quan khoá học (README) và dự án ngày 29. Xuất ra figures/chung/."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from style import (AQUA, BLUE, FIG, INK, MUTED, ORANGE, ROOT, SEQ, SURFACE, VIOLET,
                   YELLOW, arrow, plane, plt)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import du_an_ngay_29 as da


def save(fig, name):
    out = FIG / "chung" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(out.relative_to(ROOT))


def tong_quan():
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))

    # Tuần 1: lưới vuông và ảnh của nó qua A
    ax = axes[0, 0]
    A = np.array([[1.5, 0.5], [0.5, 1.0]])
    for c in range(-6, 7):
        for line in (np.array([[c, c], [-9, 9]]), np.array([[-9, 9], [c, c]])):
            ax.plot(*(A @ line), color=BLUE, lw=0.8, alpha=0.35, zorder=1)
    square = np.array([[0, 1, 1, 0], [0, 0, 1, 1]])
    ax.add_patch(Polygon(square.T, facecolor=MUTED, alpha=0.3, zorder=2))
    ax.add_patch(Polygon((A @ square).T, facecolor=BLUE, alpha=0.25, zorder=2))
    plane(ax, (-0.9, 2.6))
    ax.grid(False)
    arrow(ax, (0, 0), A[:, 0], BLUE, "$Ae_1$", offset=(6, 2))
    arrow(ax, (0, 0), A[:, 1], ORANGE, "$Ae_2$", offset=(-8, 8))
    ax.set_xlabel("Ô vuông đơn vị (xám) thành hình bình hành (xanh),\n"
                  "diện tích |det A| = 1.25")
    ax.set_title("Tuần 1. Ma trận biến đổi không gian")

    # Tuần 2: đường mức và gradient tính bằng công thức
    ax = axes[0, 1]
    g = np.linspace(-2.5, 2.5, 200)
    U, V = np.meshgrid(g, g)
    ax.contourf(U, V, 0.5 * U**2 + V**2, levels=12, cmap=SEQ, alpha=0.55)
    ax.contour(U, V, 0.5 * U**2 + V**2, levels=12, colors="white", linewidths=1)
    plane(ax, 2.5)
    ax.grid(False)
    for t in np.linspace(0, 2 * np.pi, 8, endpoint=False) + 0.3:
        p = np.array([1.8 * np.cos(t), 1.8 / np.sqrt(2) * np.sin(t)])
        arrow(ax, p, p + 0.35 * np.array([p[0], 2 * p[1]]), ORANGE)
        ax.plot(*p, "o", ms=5, color=INK, zorder=4)
    ax.set_xlabel("f(x, y) = ½x² + y². Gradient (cam) vuông góc với\n"
                  "đường mức, chỉ hướng tăng nhanh nhất")
    ax.set_title("Tuần 2. Gradient trên đường mức")

    # Tuần 3: mật độ chuẩn
    ax = axes[1, 0]
    x = np.linspace(-4, 4, 400)
    pdf = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
    ax.plot(x, pdf, color=AQUA)
    for k, alpha in ((2, 0.2), (1, 0.4)):
        m = np.abs(x) <= k
        ax.fill_between(x[m], pdf[m], color=AQUA, alpha=alpha, lw=0)
    for k, h, text in ((1, 0.12, "68.3%"), (2, 0.025, "95.4%")):
        ax.annotate("", (k, h), (-k, h), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
        ax.text(0, h + 0.006, text, ha="center", va="bottom", color=INK, fontweight="bold")
    ax.set_xticks([-2, -1, 0, 1, 2], ["μ−2σ", "μ−σ", "μ", "μ+σ", "μ+2σ"])
    ax.set_ylim(0, 0.46)
    ax.set_ylabel("Mật độ (σ = 1)")
    ax.set_title("Tuần 3. Phân phối chuẩn")

    # Tuần 4: gradient descent chạy thật
    ax = axes[1, 1]
    U, V = np.meshgrid(np.linspace(-1.2, 4.6, 200), np.linspace(-2.4, 2.9, 200))
    Z = 0.5 * (U**2 + 6 * V**2)
    ax.contourf(U, V, Z, levels=14, cmap=SEQ, alpha=0.55)
    ax.contour(U, V, Z, levels=14, colors="white", linewidths=1)
    ax.grid(False)
    for eta, color, marker in ((0.05, YELLOW, "s"), (0.28, VIOLET, "o")):
        w = np.array([4.0, 1.8])
        path = [w]
        for _ in range(15):
            w = w - eta * np.array([w[0], 6 * w[1]])
            path.append(w)
        ax.plot(*np.array(path).T, color=color, marker=marker, ms=5,
                label=f"η = {eta:.2f}")
    ax.plot(0, 0, "*", ms=16, color=INK, zorder=5, label="cực tiểu")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor="none")
    ax.set_xlabel("$w_1$")
    ax.set_ylabel("$w_2$")
    ax.set_title("Tuần 4. Gradient descent, 15 bước")
    save(fig, "tong-quan-khoa-hoc")


def scatter(ax, X, y, wrong=None):
    for c, color, marker in ((0, BLUE, "o"), (1, ORANGE, "^")):
        ax.scatter(*X[y == c].T, s=20, color=color, marker=marker, alpha=0.75, lw=0)
    if wrong is not None:
        ax.scatter(*X[wrong].T, s=70, facecolors="none", edgecolors=INK, lw=1.2)


def bien_quyet_dinh(r):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharex=True, sharey=True)
    U, V = np.meshgrid(np.linspace(-1.9, 2.9, 300), np.linspace(-1.5, 2.0, 300))
    G = (np.c_[U.ravel(), V.ravel()] - r["mean"]) / r["std"]
    scatter(axes[0], r["X_train"], r["y_train"])
    axes[0].set_title("Tập train (600 điểm mô phỏng)")
    for ax, name, zg, z in (
            (axes[1], "Logistic", da.logistic_forward(r["logistic"], G), r["z_log"]),
            (axes[2], "MLP 16 nơ-ron, Adam", da.mlp_forward(r["mlp"], G)[0], r["z_mlp"])):
        Z = zg.reshape(U.shape)
        ax.contourf(U, V, Z, levels=[-1e9, 0, 1e9], colors=[BLUE, ORANGE], alpha=0.13)
        ax.contour(U, V, Z, levels=[0], colors=[INK], linewidths=2)
        wrong = (z > 0) != r["y_test"]
        scatter(ax, r["X_test"], r["y_test"], wrong)
        ax.set_title(f"{name}: sai {wrong.sum()}/400 điểm test")
    for ax in axes:
        ax.set_xlabel("$x_1$")
        ax.grid(False)
        ax.set_aspect("equal")
    axes[0].set_ylabel("$x_2$")
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=BLUE, label="lớp 0"),
               Line2D([], [], ls="", marker="^", ms=6, color=ORANGE, label="lớp 1"),
               Line2D([], [], color=INK, label="biên quyết định, logit = 0"),
               Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec=INK, label="dự đoán sai")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    save(fig, "ngay-29-bien-quyet-dinh")


def duong_loss(r):
    fig, ax = plt.subplots(figsize=(9, 5))
    steps = np.arange(1, len(r["loss_log"]) + 1)
    for key, color, ls, label in (("loss_log", BLUE, "-", "Logistic, GD (η = 0.5)"),
                                  ("loss_gd", ORANGE, "--", "MLP, GD (η = 0.5)"),
                                  ("loss_adam", AQUA, "-", "MLP, Adam (η = 0.01)")):
        ax.plot(steps, r[key], color=color, ls=ls, label=label)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_ylim(0, None)
    ax.set_xlabel("Bước cập nhật (thang log)")
    ax.set_ylabel("Cross-entropy trên train")
    ax.set_title("Đường loss khi huấn luyện, dữ liệu mô phỏng")
    ax.legend()
    save(fig, "ngay-29-duong-loss")


def danh_gia(r):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[1.5, 1])
    y = r["y_test"]
    n = len(y)
    rows = (("Logistic, GD", r["z_log"], BLUE), ("MLP, GD", r["z_gd"], ORANGE),
            ("MLP, Adam", r["z_mlp"], AQUA))
    for i, (name, z, color) in enumerate(rows):
        k = int(np.sum((z > 0) == y))
        lo, hi = da.wilson(k, n)
        ax.plot([lo, hi], [i, i], color=color, lw=4, solid_capstyle="round")
        ax.plot(k / n, i, "o", color=color, mec=SURFACE, mew=1.5, ms=11)
        ax.text(k / n, i - 0.17, f"{k / n:.4f}", ha="center", color=INK)
    ax.set_yticks(range(3), [name for name, *_ in rows])
    ax.set_ylim(2.5, -0.6)
    ax.set_xlim(0.84, 0.99)
    ax.set_xticks([0.85, 0.90, 0.95], ["0.85", "0.90", "0.95"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy trên 400 điểm test mô phỏng")
    ax.set_title("Accuracy và khoảng tin cậy Wilson 95%")

    a, b = (r["z_log"] > 0) == y, (r["z_mlp"] > 0) == y
    M = np.array([[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]])
    face = [[SURFACE, BLUE], [AQUA, SURFACE]]
    for i in range(2):
        for j in range(2):
            bx.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=face[i][j], alpha=0.3, lw=0))
            bx.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="#bdbdbd"))
            bx.text(j + 0.5, i + 0.5, str(M[i, j]), ha="center", va="center", fontsize=22,
                    fontweight="bold", color=INK)
    bx.set_xlim(0, 2)
    bx.set_ylim(2, 0)
    bx.grid(False)
    bx.spines[:].set_visible(False)
    bx.tick_params(length=0)
    bx.set_xticks([0.5, 1.5], ["MLP đúng", "MLP sai"])
    bx.set_yticks([0.5, 1.5], ["Logistic\nđúng", "Logistic\nsai"])
    p = f"{da.mcnemar_exact(M[1, 0], M[0, 1]):.5f}"
    bx.set_xlabel(f"McNemar chỉ dùng hai ô tô màu: p = {p}")
    bx.set_title("Logistic và MLP (Adam)")
    save(fig, "ngay-29-danh-gia")


if __name__ == "__main__":
    tong_quan()
    result = da.run()
    bien_quyet_dinh(result)
    duong_loss(result)
    danh_gia(result)
