"""Hình cho bảy phụ lục mở rộng. Chạy: python scripts/figures/phu_luc_mo_rong.py [tên hàm ...]"""
import math
import sys

import numpy as np

from phu_luc import kmeans, normal, save
from style import AQUA, BLUE, DIV, INK, MUTED, ORANGE, SEQ, plt

SEED = 0


def rng():
    return np.random.default_rng(SEED)


def note(fig, text):
    fig.suptitle(text, x=0.01, ha="left", color=MUTED)


def ax3d(fig, pos, elev, azim, zoom=0.84):
    ax = fig.add_subplot(*pos, projection="3d", computed_zorder=False)
    ax.view_init(elev, azim)
    ax.set_box_aspect(None, zoom=zoom)
    ax.locator_params(nbins=5)
    ax.xaxis.labelpad = ax.yaxis.labelpad = 9
    return ax


# ---------- Khoảng cách và số chiều ----------
def kc_qua_cau():
    fig = plt.figure(figsize=(12.5, 4.4))
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 121), np.linspace(0, np.pi, 61))
    d = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)])
    for k, (p, t) in enumerate(((1, "p = 1: bát diện"), (2, "p = 2: quả cầu"), (np.inf, "p = ∞: khối lập phương")), 1):
        r = np.abs(d).max(0) if p == np.inf else (np.abs(d) ** p).sum(0) ** (1 / p)
        x, y, z = d / r
        ax = ax3d(fig, (1, 3, k), 22, -58, 0.9)
        if p == np.inf:
            q = np.linspace(-1, 1, 9)
            A, B = np.meshgrid(q, q)
            for i in range(3):
                for s in (-1, 1):
                    face = [A, B]
                    face.insert(i, np.full_like(A, s))
                    ax.plot_surface(*face, color=[BLUE, "#8dbdf0", "#cfe2f8"][i], lw=0.4, edgecolor="white", shade=False,
                                    zorder=3 if (i, s) in ((0, 1), (1, -1), (2, 1)) else 1)
        else:
            ax.plot_surface(x, y, z, color="#8dbdf0", rstride=3, cstride=3, lw=0.3, edgecolor="white", shade=True)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1], zticks=[-1, 0, 1])
        ax.set_title(t, loc="center", y=0.98)
    save(fig, "khoang-cach-qua-cau-3d")


def kc_mahalanobis():
    S = np.array([[1.0, 0.8], [0.8, 1.0]])
    x = rng().multivariate_normal([0, 0], S, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
    g = np.linspace(-3.6, 3.6, 200)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X, Y], -1)
    P1 = np.linalg.inv(S)
    for ax, D, t in ((axes[0], np.sqrt((P**2).sum(-1)), "Euclid: A và B cách tâm bằng nhau"),
                     (axes[1], np.sqrt(np.einsum("...i,ij,...j", P, P1, P)), "Mahalanobis: B xa gấp 3 lần A")):
        ax.scatter(*x.T, s=14, color=BLUE, alpha=0.35, lw=0)
        c = ax.contour(X, Y, D, levels=[1, 2, 3], colors=[INK], linewidths=1.3)
        ax.clabel(c, fmt="%g")
        for q, n in (((1.5, 1.5), "A"), ((1.5, -1.5), "B")):
            ax.scatter(*q, s=130, color=ORANGE, edgecolor="white", zorder=5)
            ax.annotate(n, q, xytext=(9, 7), textcoords="offset points", fontweight="bold", fontsize=14, zorder=6)
        ax.set(xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), aspect="equal", xlabel="x1", ylabel="x2", title=t)
    note(fig, "Mô phỏng 400 điểm, tương quan 0.8; đường mức là khoảng cách tới tâm")
    save(fig, "khoang-cach-mahalanobis")


def kc_so_chieu():
    r = rng()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for d, c, ls in ((2, BLUE, "-"), (20, ORANGE, "--"), (1000, AQUA, ":")):
        x, q = r.random((2000, d)), r.random((200, d))
        D = np.sqrt(np.maximum((q**2).sum(1)[:, None] + (x**2).sum(1) - 2 * q @ x.T, 0))
        D = (D / D.mean(1, keepdims=True)).ravel()
        h, e = np.histogram(D, bins=np.linspace(0, 2.5, 126), density=True)
        axes[0].plot((e[1:] + e[:-1]) / 2, h / h.max(), color=c, ls=ls, label=f"d = {d}")
    axes[0].set(xlabel="khoảng cách / khoảng cách trung bình", ylabel="mật độ (đỉnh = 1)", title="Khoảng cách dồn quanh một giá trị")
    axes[0].legend()
    ds = np.unique(np.logspace(0, 3.3, 24).astype(int))
    m = []
    for d in ds:
        x, q = r.random((1000, d)), r.random((40, d))
        D = np.sqrt(np.maximum((q**2).sum(1)[:, None] + (x**2).sum(1) - 2 * q @ x.T, 0))
        m.append(np.median(D.min(1) / D.max(1)))
    axes[1].semilogx(ds, m, color=BLUE, marker="o", ms=5)
    axes[1].set(ylim=(0, 1), xlabel="số chiều d", ylabel="gần nhất / xa nhất", title="Điểm gần nhất tiến gần điểm xa nhất")
    note(fig, "Mô phỏng: toạ độ độc lập, đều trên [0, 1]")
    save(fig, "khoang-cach-so-chieu")


# ---------- Ổn định số ----------
def os_float():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.logspace(-6, 10, 400)
    for t, c, ls, n in ((np.float16, AQUA, ":", "float16"), (np.float32, ORANGE, "--", "float32"), (np.float64, BLUE, "-", "float64")):
        xs = x[x < np.finfo(t).max]
        axes[0].loglog(xs, np.spacing(xs.astype(t)).astype(float), color=c, ls=ls, label=n)
    axes[0].axhline(1, color=INK, lw=1)
    axes[0].text(2e-6, 2.2, "khoảng cách = 1", color=INK, fontsize=10)
    axes[0].set(xlabel="giá trị x", ylabel="khoảng cách tới số kế tiếp", title="Số càng lớn, lưới số càng thưa")
    axes[0].legend(loc="lower right")
    h = np.logspace(-16, 0, 200)
    f, d = np.exp, math.e
    axes[1].loglog(h, np.maximum(np.abs((f(1 + h) - f(1)) / h - d), 1e-17), color=BLUE, label="sai phân tiến")
    axes[1].loglog(h, np.maximum(np.abs((f(1 + h) - f(1 - h)) / (2 * h) - d), 1e-17), color=ORANGE, ls="--", label="sai phân trung tâm")
    axes[1].set(ylim=(1e-13, 30), xlabel="bước h", ylabel="sai số tuyệt đối", title="Đạo hàm số của exp tại x = 1")
    axes[1].text(2e-16, 2e-12, "h nhỏ: sai số\nlàm tròn thắng", color=INK, fontsize=10)
    axes[1].text(6e-3, 2e-12, "h lớn: sai số\nTaylor thắng", color=INK, fontsize=10)
    axes[1].legend(loc="upper center")
    save(fig, "on-dinh-so-dau-phay-dong")


def os_lse_3d():
    g = np.linspace(-4, 4, 81)
    X, Y = np.meshgrid(g, g)
    fig = plt.figure(figsize=(12.5, 5))
    s, t0 = np.meshgrid(np.linspace(-4, 4, 41), np.linspace(-6, 6, 81))
    for k, (Z, t) in enumerate(((np.maximum(X, Y), "max(a, b): có nếp gấp"), (np.logaddexp(X, Y), "log(eᵃ + eᵇ): trơn"),
                                (np.logaddexp(0, -np.abs(t0)), "Hiệu: tối đa ln 2 trên đường a = b")), 1):
        ax = ax3d(fig, (1, 3, k), 26, -125 if k < 3 else -75)
        U, V = (X, Y) if k < 3 else (s + t0 / 2, s - t0 / 2)
        ax.plot_surface(U, V, Z, cmap=SEQ, rstride=2, cstride=2, lw=0.1, edgecolor="white")
        ax.set(xlabel="a", ylabel="b")
        ax.set_title(t, loc="center", y=0.98)
    save(fig, "on-dinh-so-log-sum-exp-3d")


def os_binh_phuong():
    r, c = rng(), np.logspace(0, 12, 25)
    out = {"QR": [], "chuẩn": []}
    for k in c:
        e = {"QR": [], "chuẩn": []}
        for _ in range(15):
            U, _ = np.linalg.qr(r.normal(size=(60, 6)))
            V, _ = np.linalg.qr(r.normal(size=(6, 6)))
            A = U * np.logspace(0, -math.log10(k), 6) @ V.T
            w = r.normal(size=6)
            b = A @ w
            Q, R = np.linalg.qr(A)
            for n, s in (("QR", lambda: np.linalg.solve(R, Q.T @ b)), ("chuẩn", lambda: np.linalg.solve(A.T @ A, A.T @ b))):
                e[n].append(np.linalg.norm(s() - w) / np.linalg.norm(w))
        for n in e:
            out[n].append(np.median(e[n]))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.loglog(c, out["chuẩn"], color=ORANGE, ls="--", marker="^", ms=5, label="phương trình chuẩn")
    ax.loglog(c, out["QR"], color=BLUE, marker="o", ms=5, label="QR")
    ax.axhline(1, color=INK, lw=1)
    ax.text(1.3, 1.6, "sai 100%", fontsize=10)
    ax.set(xlabel="số điều kiện của A", ylabel="sai số tương đối của nghiệm", title="Phương trình chuẩn mất chính xác nhanh gấp đôi (theo số chữ số)")
    ax.legend(loc="lower right")
    note(fig, "Mô phỏng, float64, trung vị 15 lần, b nằm đúng trong không gian cột")
    save(fig, "on-dinh-so-qr")


# ---------- Lasso ----------
def soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0)


def la_nguong():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.linspace(-2, 2, 200)
    axes[0].plot(x, abs(x), color=BLUE, lw=3, zorder=3)
    for g in (-1, -0.5, 0, 0.5, 1):
        axes[0].plot(x, g * x, color=ORANGE, lw=1.3, ls="--")
    axes[0].set(ylim=(-1, 2), xlabel="w", ylabel="|w|", title="Tại 0, mọi độ dốc từ −1 đến 1 đều nằm dưới |w|")
    z = np.linspace(-3, 3, 400)
    axes[1].plot(z, z, color=MUTED, lw=1.2, label="không phạt")
    axes[1].plot(z, z / 2, color=ORANGE, ls="--", label="L2: z / (1 + λ)")
    axes[1].plot(z, soft(z, 1), color=BLUE, lw=3, label="L1: S(z, λ)")
    axes[1].axvspan(-1, 1, color=BLUE, alpha=0.09, lw=0)
    axes[1].text(0, -2.6, "nghiệm L1\nđúng bằng 0", ha="center", fontsize=10)
    axes[1].set(xlabel="z (nghiệm khi không phạt)", ylabel="nghiệm khi có phạt", title="λ = 1: L1 cắt về 0, L2 chỉ co lại")
    axes[1].legend(loc="upper left")
    save(fig, "lasso-nguong-mem")


def la_3d():
    H, c, lam = np.array([[1.0, 0.3], [0.3, 1.0]]), np.array([1.6, 0.5]), 0.8
    g = np.linspace(-1.5, 2.5, 101)
    X, Y = np.meshgrid(g, g)
    D = np.stack([X - c[0], Y - c[1]], -1)
    Q = 0.5 * np.einsum("...i,ij,...j", D, H, D)
    fig = plt.figure(figsize=(13, 5.2))
    w = np.zeros(2)
    for _ in range(500):
        w = soft(w - 0.5 * H @ (w - c), 0.5 * lam)
    w2 = np.linalg.solve(H + lam * np.eye(2), H @ c)
    for k, (Z, p, t) in enumerate(((Q + lam * (abs(X) + abs(Y)), w, "L1: nghiệm nằm trên nếp gấp w2 = 0"),
                                   (Q + lam / 2 * (X**2 + Y**2), w2, "L2: đáy trơn, cả hai khác 0")), 1):
        ax = ax3d(fig, (1, 2, k), 38, -62, 0.88)
        ax.plot_surface(X, Y, Z, cmap=SEQ, rstride=4, cstride=4, lw=0.2, edgecolor="white", alpha=0.95, zorder=1)
        z = Z[np.abs(g - p[1]).argmin(), np.abs(g - p[0]).argmin()]
        ax.contour(X, Y, Z, levels=z + np.array([0.05, 0.2, 0.5, 1, 2]), zdir="z", offset=-1.5, colors=[MUTED], linewidths=0.9)
        ax.plot([p[0]] * 2, [p[1]] * 2, [-1.5, z], color=INK, lw=1, ls=":", zorder=4)
        ax.scatter(*p, z, s=70, color=ORANGE, edgecolor="white", zorder=5)
        ax.scatter(*p, -1.5, s=40, color=ORANGE, edgecolor="white", zorder=5)
        ax.set(xlabel="w1", ylabel="w2", zlim=(-1.5, 9))
        ax.set_title(f"{t}\nnghiệm ({p[0]:.2f}, {p[1]:.2f})", loc="center", y=0.98)
    save(fig, "lasso-mat-3d")
    print("lasso", w, "ridge", w2)


def la_duong():
    r = rng()
    X = r.normal(size=(100, 8))
    X = (X - X.mean(0)) / X.std(0)
    wt = np.array([3, -2, 1, 0, 0, 0, 0, 0.0])
    y = X @ wt + r.normal(size=100)
    y -= y.mean()
    n = 100
    lams = np.logspace(0.6, -2, 60)
    L = np.linalg.eigvalsh(X.T @ X / n)[-1]
    w, P1, P2 = np.zeros(8), [], []
    for l in lams:
        for _ in range(400):
            w = soft(w - X.T @ (X @ w - y) / n / L, l / L)
        P1.append(w)
        P2.append(np.linalg.solve(X.T @ X / n + l * np.eye(8), X.T @ y / n))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, P, t in ((axes[0], np.array(P1), "Lasso: hệ số lần lượt bằng đúng 0"), (axes[1], np.array(P2), "Ridge: nhỏ dần nhưng không bằng 0")):
        for j in range(8):
            ax.semilogx(lams, P[:, j], color=[BLUE, ORANGE, AQUA][j] if j < 3 else "#b0b0b0", lw=2.4 if j < 3 else 1.2, ls=["-", "--", ":"][j] if j < 3 else "-",
                        label=f"w{j + 1} (thật {wt[j]:g})" if j < 3 else ("5 hệ số thật bằng 0" if j == 3 else None))
        ax.set(xlabel="λ", title=t)
    axes[0].set_ylabel("hệ số ước lượng")
    axes[1].set_ylim(-2.3, 4.7)
    axes[1].legend(loc="upper right")
    note(fig, "Mô phỏng 100 mẫu, 8 đặc trưng, nhiễu chuẩn")
    save(fig, "lasso-duong-he-so")


# ---------- Kernel ----------
def rings():
    r = rng()
    a = r.uniform(0, 2 * np.pi, 160)
    rad = np.where(np.arange(160) < 80, 0.6, 1.6) + r.normal(0, 0.12, 160)
    return np.c_[rad * np.cos(a), rad * np.sin(a)], np.where(np.arange(160) < 80, 1, -1)


def ke_nang():
    X, y = rings()
    fig = plt.figure(figsize=(12.5, 5.6))
    ax = fig.add_subplot(1, 2, 1)
    b = ax3d(fig, (1, 2, 2), 16, -60, 0.9)
    g = np.linspace(-2, 2, 2)
    G, H = np.meshgrid(g, g)
    z = (X**2).sum(1)
    up = z > 1.2
    b.set(xlabel="x1", ylabel="x2", zlabel="x1² + x2²", zlim=(0, 4))
    for m, lab, c, mk in ((y == 1, "lớp +1", BLUE, "o"), (y == -1, "lớp −1", ORANGE, "^")):
        ax.scatter(*X[m].T, s=34, color=c, marker=mk, edgecolor="white", lw=0.4, label=lab)
        for s, zo in ((~up, 1), (up, 3)):
            if (m & s).any():
                b.scatter(*X[m & s].T, z[m & s], s=26, color=c, marker=mk, edgecolor="white", lw=0.3, zorder=zo, depthshade=False)
    b.plot_surface(G, H, np.full_like(G, 1.2), color=AQUA, alpha=0.35, zorder=2)
    ax.add_patch(plt.Circle((0, 0), math.sqrt(1.2), fill=False, color=INK, lw=1.6, ls="--"))
    ax.set(aspect="equal", xlabel="x1", ylabel="x2", title="2D: không đường thẳng nào tách được")
    ax.legend(loc="upper right")
    b.set_title("3D: một mặt phẳng ngang là đủ", loc="center", y=0.98)
    note(fig, "Mô phỏng; đường gạch bên trái là giao của mặt phẳng với mặt nâng")
    save(fig, "kernel-nang-chieu-3d")


def svm(K, y, C, it=400):
    """Đi lên theo từng toạ độ của đối ngẫu, độ lệch b gộp vào kernel (K + 1)."""
    Q = (K + 1) * np.outer(y, y)
    a = np.zeros(len(y))
    for _ in range(it):
        for i in range(len(y)):
            a[i] = np.clip(a[i] + (1 - Q[i] @ a) / Q[i, i], 0, C)
    return a


def rbf(A, B, g):
    return np.exp(-g * ((A[:, None] - B) ** 2).sum(-1))


def moons(n=80, s=0.12):
    r = rng()
    t = r.uniform(0, np.pi, 2 * n)
    X = np.where((np.arange(2 * n) < n)[:, None], np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return X + r.normal(0, s, X.shape), np.repeat([1, -1], n)


def ke_rbf():
    X, y = moons(60, 0.2)
    g1, g2 = np.linspace(-1.7, 2.7, 160), np.linspace(-1.3, 1.8, 130)
    G = np.stack(np.meshgrid(g1, g2), -1).reshape(-1, 2)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, (g, t) in zip(axes, ((0.05, "γ = 0.05: gần như thẳng"), (1, "γ = 1: ôm theo dữ liệu"), (60, "γ = 60: khoanh từng điểm"))):
        a = svm(rbf(X, X, g), y, 5.0)
        F = ((rbf(G, X, g) + 1) @ (a * y)).reshape(130, 160)
        ax.contourf(g1, g2, F, levels=[-1e9, 0, 1e9], colors=["#fde3d5", "#d9e8fb"])
        ax.contour(g1, g2, F, levels=[0], colors=[INK], linewidths=1.8)
        ax.contour(g1, g2, F, levels=[-1, 1], colors=[MUTED], linewidths=1, linestyles="--")
        for v, c, mk in ((1, BLUE, "o"), (-1, ORANGE, "^")):
            ax.scatter(*X[y == v].T, s=26, color=c, marker=mk, edgecolor="white", lw=0.4)
        ax.set(xlabel="x1", title=f"{t}\n{(a > 1e-6).sum()}/{len(y)} vector hỗ trợ")
        ax.grid(False)
    axes[0].set_ylabel("x2")
    note(fig, "Mô phỏng, SVM kernel RBF, C = 5")
    save(fig, "kernel-rbf-gamma")


def ke_doi_ngau():
    """min x^2 với x >= 1; L(x, a) = x^2 + a (1 - x)."""
    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_subplot(1, 2, 1)
    a = np.linspace(0, 4, 200)
    ax.plot(a, a - a**2 / 4, color=BLUE, label="q(α) = α − α²/4")
    ax.axhline(1, color=ORANGE, ls="--", label="giá trị tối ưu gốc p* = 1")
    ax.scatter([2], [1], s=90, color=INK, zorder=5)
    ax.annotate("α* = 2, chạm nhau", (2, 1), xytext=(0, -26), textcoords="offset points", ha="center")
    ax.set(ylim=(0, 1.3), xlabel="α", ylabel="giá trị", title="Đối ngẫu luôn nằm dưới, chạm ở đỉnh")
    ax.legend(loc="lower center")
    b = ax3d(fig, (1, 2, 2), 28, -128, 0.86)
    X, A = np.meshgrid(np.linspace(-0.5, 2.5, 61), np.linspace(0, 4, 61))
    b.plot_surface(X, A, X**2 + A * (1 - X), cmap=SEQ, rstride=3, cstride=3, lw=0.2, edgecolor="white", alpha=0.9, zorder=1)
    b.plot(a / 2, a, a - a**2 / 4, color=ORANGE, lw=3, zorder=3)
    b.scatter([1], [2], [1], s=80, color=INK, zorder=4)
    b.set(xlabel="x", ylabel="α", zlabel="L")
    b.set_title("L(x, α): nghiệm là điểm yên ngựa\nđường cam: đáy theo x ứng với mỗi α", loc="center", y=0.96)
    save(fig, "kernel-doi-ngau-3d")


# ---------- EM ----------
MU = np.array([[-2.0, -0.6], [1.6, 1.4], [1.8, -2.0]])
SI = np.array([[[1.0, 0.6], [0.6, 0.8]], [[0.5, -0.2], [-0.2, 0.7]], [[1.2, 0.0], [0.0, 0.3]]])
PI = np.array([0.45, 0.3, 0.25])


def gauss2(P, m, S):
    D = P - m
    return np.exp(-0.5 * np.einsum("...i,ij,...j", D, np.linalg.inv(S), D)) / (2 * np.pi * math.sqrt(np.linalg.det(S)))


def em_data(n=500):
    r = rng()
    z = r.choice(3, n, p=PI)
    return np.array([r.multivariate_normal(MU[k], SI[k]) for k in z]), z


def em_run(X, m, it):
    n, K = len(X), len(m)
    p, S, hist, ll = np.full(K, 1 / K), np.array([np.eye(2)] * K), [], []
    for _ in range(it):
        W = np.stack([p[k] * gauss2(X, m[k], S[k]) for k in range(K)], 1)
        ll.append(np.log(W.sum(1)).sum())
        R = W / W.sum(1, keepdims=True)
        hist.append((p, m, S, R))
        N = R.sum(0)
        p, m = N / n, R.T @ X / N[:, None]
        S = np.array([(R[:, k, None] * (X - m[k])).T @ (X - m[k]) / N[k] for k in range(K)])
    return hist, np.array(ll)


def em_mat_3d():
    g = np.linspace(-5, 5, 121)
    P = np.stack(np.meshgrid(g, g), -1)
    Ps = [PI[k] * gauss2(P, MU[k], SI[k]) for k in range(3)]
    Z = sum(Ps)
    fig = plt.figure(figsize=(13, 5.4))
    ax = ax3d(fig, (1, 2, 1), 34, -62, 0.88)
    ax.plot_surface(P[..., 0], P[..., 1], Z, cmap=SEQ, rstride=3, cstride=3, lw=0.15, edgecolor="white")
    ax.set(xlabel="x1", ylabel="x2", zlabel="p(x)")
    ax.set_title("Mật độ trộn p(x)", loc="center", y=0.98)
    b = ax3d(fig, (1, 2, 2), 34, -62, 0.88)
    R = np.stack(Ps, -1) / Z[..., None]
    from matplotlib.colors import to_rgb
    C = np.clip(R @ np.array([to_rgb(c) for c in (BLUE, ORANGE, AQUA)]), 0, 1)
    b.plot_surface(P[..., 0], P[..., 1], Z, facecolors=C, rstride=2, cstride=2, lw=0, shade=False)
    b.set(xlabel="x1", ylabel="x2", zlabel="p(x)")
    b.set_title("Tô theo trách nhiệm r của ba thành phần", loc="center", y=0.98)
    save(fig, "em-mat-do-tron-3d")


def ellipse(ax, m, S, c):
    w, V = np.linalg.eigh(S)
    t = np.linspace(0, 2 * np.pi, 100)
    E = m + 2 * (np.c_[np.cos(t), np.sin(t)] * np.sqrt(w)) @ V.T
    ax.plot(*E.T, color="white", lw=4.5)
    ax.plot(*E.T, color=c, lw=2.4)


def em_buoc():
    from matplotlib.colors import to_rgb
    X, _ = em_data()
    init = np.array([[-1.0, 2.5], [0.0, 2.5], [1.0, 2.5]])
    h, ll = em_run(X, init, 61)
    cols = (BLUE, ORANGE, AQUA)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
    for ax, i in zip(axes, (0, 3, 15, 60)):
        _, m, S, R = h[i]
        ax.scatter(*X.T, s=12, color=np.clip(R @ np.array([to_rgb(c) for c in cols]), 0, 1), alpha=0.6, lw=0)
        for k, c in enumerate(cols):
            ellipse(ax, m[k], S[k], c)
            ax.scatter(*m[k], s=80, color=c, edgecolor=INK, marker="X", zorder=5)
        ax.set(aspect="equal", xlim=(-5, 5), ylim=(-4.5, 4.8), xlabel="x1", title=f"Sau {i} vòng\nlog-likelihood {ll[i]:.0f}")
    axes[0].set_ylabel("x2")
    note(fig, "Mô phỏng 500 điểm; elip là mức 2 độ lệch chuẩn, màu điểm là trách nhiệm")
    save(fig, "em-cac-buoc")
    print("min bước tăng", np.diff(ll).min())


def em_chan():
    """Trộn hai Gauss, chỉ mu của thành phần 2 chưa biết."""
    r = rng()
    x = np.r_[r.normal(0, 1, 30), r.normal(4, 1, 30)]
    f = lambda m: np.log(0.5 * normal(x[:, None], 0) + 0.5 * normal(x[:, None], m)).sum(0)
    g = np.linspace(0.5, 7, 400)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(g, f(g), color=INK, lw=2.6, label="log-likelihood")
    m = 1.8
    for c, ls, n in ((BLUE, "--", "1"), (ORANGE, "-.", "2")):
        a, b = 0.5 * normal(x, 0), 0.5 * normal(x, m)
        q = b / (a + b)
        E = ((1 - q)[:, None] * np.log(a / (1 - q))[:, None] + q[:, None] * (np.log(0.5 * normal(x[:, None], g)) - np.log(q)[:, None])).sum(0)
        ax.plot(g, E, color=c, ls=ls, label=f"chặn dưới ELBO, vòng {n}")
        ax.scatter([m], f(np.array([m])), s=70, color=c, edgecolor="white", zorder=5)
        new = (q * x).sum() / q.sum()
        ax.scatter([new], [E.max()], s=80, marker="^", color=c, edgecolor="white", zorder=5)
        m = new
    ax.set(ylim=(-240, -85), xlabel="μ₂", ylabel="giá trị", title="E: dựng chặn dưới chạm tại điểm tròn. M: nhảy tới đỉnh (tam giác)")
    ax.legend(loc="upper left")
    note(fig, "Mô phỏng 60 điểm từ hai Gauss, chỉ μ₂ chưa biết")
    save(fig, "em-chan-duoi")


# ---------- Markov và đồ thị ----------
def ma_hoi_tu():
    P = np.array([[0.8, 0.15, 0.05], [0.3, 0.5, 0.2], [0.1, 0.3, 0.6]])
    w, V = np.linalg.eig(P.T)
    pi = np.real(V[:, w.real.argmax()])
    pi /= pi.sum()
    fig = plt.figure(figsize=(13, 5.0))
    ax = fig.add_subplot(1, 2, 1)
    b = fig.add_subplot(1, 2, 2)
    corners = np.array([[0, 0], [1, 0], [0.5, math.sqrt(3) / 2]])
    b.plot(*corners[[0, 1, 2, 0]].T, color=INK, lw=1.4)
    for s, (c, ls) in enumerate(((BLUE, "-"), (ORANGE, "--"), (AQUA, ":"))):
        p, H = np.eye(3)[s], []
        for _ in range(16):
            H.append(p)
            p = p @ P
        H = np.array(H)
        ax.semilogy(np.abs(H - pi).sum(1) / 2, color=c, ls=ls, marker="o", ms=5, label=f"bắt đầu ở trạng thái {s + 1}")
        b.plot(*(H @ corners).T, color=c, ls=ls, marker="o", ms=6)
        b.annotate(f"trạng thái {s + 1}", corners[s], xytext=((-10, -20), (10, -20), (0, 10))[s], textcoords="offset points", ha="center")
    b.scatter(*(pi @ corners), s=190, marker="*", color=INK, zorder=6)
    b.annotate(f"π = ({pi[0]:.2f}, {pi[1]:.2f}, {pi[2]:.2f})", pi @ corners, xytext=(60, 62), textcoords="offset points", zorder=7, bbox=dict(fc="white", ec="none", pad=2), arrowprops=dict(arrowstyle="-", color=MUTED))
    b.set(aspect="equal", xlim=(-0.15, 1.15), ylim=(-0.12, 0.98))
    b.axis("off")
    b.set_title("Mọi điểm xuất phát đều về cùng π", loc="center")
    ax.set(xlabel="số bước", ylabel="khoảng cách tới π", title="Khoảng cách giảm theo cấp số nhân")
    ax.legend()
    save(fig, "markov-hoi-tu")


def ma_mcmc_3d():
    f = lambda P: 0.6 * gauss2(P, np.array([-1.5, -0.5]), np.array([[0.6, 0.25], [0.25, 0.6]])) + 0.4 * gauss2(P, np.array([1.6, 1.0]), np.eye(2) * 0.5)
    r, x, S = rng(), np.array([-3.5, 3.0]), []
    for _ in range(20000):
        y = x + r.normal(0, 1.0, 2)
        if r.random() < f(y) / f(x):
            x = y
        S.append(x)
    S = np.array(S)
    g = np.linspace(-4.5, 4.5, 91)
    P = np.stack(np.meshgrid(g, g), -1)
    fig = plt.figure(figsize=(14.5, 5))
    ax = ax3d(fig, (1, 3, 1), 38, -62, 0.88)
    ax.plot_surface(P[..., 0], P[..., 1], f(P), cmap=SEQ, rstride=2, cstride=2, lw=0.1, edgecolor="white")
    ax.set(xlabel="x1", ylabel="x2")
    ax.set_title("Mật độ đích", loc="center", y=0.98)
    b = fig.add_subplot(1, 3, 2)
    b.contour(g, g, f(P), levels=8, colors=[MUTED], linewidths=0.8)
    b.plot(*S[:150].T, color=ORANGE, lw=1, marker="o", ms=3)
    b.scatter(*S[0], s=80, color=INK, zorder=5)
    b.annotate("bắt đầu", S[0], xytext=(8, 8), textcoords="offset points")
    b.set(aspect="equal", xlim=(-4.5, 4.5), ylim=(-4.5, 4.5), xlabel="x1", ylabel="x2", title="150 bước đầu của Metropolis")
    c = ax3d(fig, (1, 3, 3), 38, -62, 0.88)
    H, e, _ = np.histogram2d(*S[1000:].T, bins=24, range=[[-4.5, 4.5]] * 2, density=True)
    xx, yy = np.meshgrid(e[:-1], e[:-1], indexing="ij")
    w = e[1] - e[0]
    m = H.ravel() > 1e-3
    c.computed_zorder = True
    c.bar3d(xx.ravel()[m], yy.ravel()[m], 0, w, w, H.ravel()[m], color=SEQ(H.ravel()[m] / H.max()), edgecolor="white", lw=0.2)
    c.set(xlabel="x1", ylabel="x2", xlim=(-4.5, 4.5), ylim=(-4.5, 4.5))
    c.set_title("Tần suất của 19000 mẫu sau", loc="center", y=0.98)
    note(fig, "Mô phỏng; đề xuất là bước chuẩn, độ lệch chuẩn 1")
    save(fig, "markov-mcmc-3d")


def ma_pho():
    X, y = moons(150, 0.1)
    D = ((X[:, None] - X) ** 2).sum(-1)
    N = np.argsort(D, 1)[:, 1:11]
    W = np.zeros_like(D)
    W[np.arange(len(X))[:, None], N] = 1
    W = np.maximum(W, W.T)
    L = np.diag(W.sum(1)) - W
    lam, V = np.linalg.eigh(L)
    km = kmeans(X)
    sp = (V[:, 1] > 0).astype(int)
    acc = [max((l == (y == 1)).mean(), 1 - (l == (y == 1)).mean()) for l in (km, sp)]
    fig = plt.figure(figsize=(14.5, 4.9))
    for k, (l, t) in enumerate(((km, "k-means"), (sp, "dấu của vector riêng thứ hai"))):
        ax = fig.add_subplot(1, 3, 1 + 2 * k)
        if k:
            I, J = np.nonzero(np.triu(W))
            for i, j in zip(I, J):
                ax.plot(*X[[i, j]].T, color="#cccccc", lw=0.5, zorder=1)
        for v, c, mk in ((0, BLUE, "o"), (1, ORANGE, "^")):
            ax.scatter(*X[l == v].T, s=22, color=c, marker=mk, edgecolor="white", lw=0.3, zorder=2)
        ax.set(aspect="equal", xlabel="x1", ylabel="x2", title=f"{t}\nđúng nhóm thật {acc[k]:.1%}")
    b = ax3d(fig, (1, 3, 2), 24, -72, 0.88)
    b.scatter(X[:, 0], X[:, 1], V[:, 1], c=V[:, 1], cmap=DIV, s=18, depthshade=False)
    b.set(xlabel="x1", ylabel="x2")
    b.set_title("Độ cao = vector riêng thứ hai của L", loc="center", y=0.98)
    note(fig, "Mô phỏng 300 điểm, đồ thị 10 láng giềng gần nhất")
    save(fig, "markov-phan-cum-pho-3d")
    print("trị riêng", lam[:4], acc)


# ---------- Thống kê bổ sung ----------
def tk_fisher_3d():
    fig = plt.figure(figsize=(14, 5))
    ax = fig.add_subplot(1, 3, 1)
    p = np.linspace(0.02, 0.98, 300)
    for n, c, ls in ((10, BLUE, "-"), (100, ORANGE, "--")):
        k = 0.3 * n
        l = k * np.log(p) + (n - k) * np.log(1 - p)
        ax.plot(p, l - l.max(), color=c, ls=ls, label=f"n = {n}, tỉ lệ 0.3")
    ax.set(ylim=(-8, 1.8), xlabel="p", ylabel="log-likelihood − cực đại", title="Bernoulli: nhiều dữ liệu, đỉnh nhọn")
    ax.legend(loc="upper right")
    M, S = np.meshgrid(np.linspace(-1.5, 1.5, 81), np.linspace(0.6, 2, 81))
    for i, n in enumerate((10, 100), 2):
        Z = -n * np.log(S) - n * (1 + M**2) / (2 * S**2) + n / 2
        b = ax3d(fig, (1, 3, i), 30, -60, 0.88)
        b.plot_surface(M, S, np.exp(Z), cmap=SEQ, rstride=2, cstride=2, lw=0.1, edgecolor="white")
        b.set(xlabel="μ", ylabel="σ")
        b.set_title(f"Gauss, n = {n}\nlikelihood / cực đại", loc="center", y=0.96)
    save(fig, "thong-ke-fisher-3d")


def rank(v):
    return np.array([(v < a).sum() + ((v == a).sum() + 1) / 2 for a in v])


def tk_spearman():
    r = rng()
    x = np.sort(r.uniform(0, 5, 40))
    A = (x, np.exp(1.5 * x))
    u = r.normal(size=40)
    B = (np.r_[u, 12], np.r_[r.normal(size=40), 12])
    v = np.linspace(-2, 2, 41)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    for ax, (a, b), t in zip(axes, (A, B, (v, np.round(v**2, 6))), ("Đơn điệu nhưng cong", "Một ngoại lai", "Phụ thuộc không đơn điệu")):
        ax.scatter(a, b, s=36, color=BLUE, edgecolor="white", lw=0.4)
        ax.set(xlabel="x", ylabel="y", title=f"{t}\nPearson {np.corrcoef(a, b)[0, 1] + 0:.2f}, Spearman {np.corrcoef(rank(a), rank(b))[0, 1] + 0:.2f}".replace("-0.00", "0.00"))
    note(fig, "Mô phỏng")
    save(fig, "thong-ke-spearman")


def F(g):
    a = np.concatenate(g)
    k, n = len(g), len(a)
    b = sum(len(v) * (v.mean() - a.mean()) ** 2 for v in g) / (k - 1)
    return b / (sum(((v - v.mean()) ** 2).sum() for v in g) / (n - k))


def tk_anova():
    r = rng()
    g = [r.normal(m, 1, 20) for m in (5.0, 5.3, 6.2)]
    f, a = F(g), np.concatenate(g)
    null = np.array([F(np.split(r.permutation(a), 3)) for _ in range(5000)])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for i, (v, c) in enumerate(zip(g, (BLUE, ORANGE, AQUA))):
        axes[0].scatter(i + r.uniform(-0.12, 0.12, 20), v, s=30, color=c, edgecolor="white", lw=0.4)
        axes[0].plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=INK, lw=2.4)
    axes[0].axhline(a.mean(), color=MUTED, ls="--", lw=1.4)
    axes[0].text(2.45, a.mean() + 0.06, "trung bình chung", ha="right", fontsize=9, color=INK)
    axes[0].set(xticks=range(3), xticklabels=["nhóm A", "nhóm B", "nhóm C"], ylabel="giá trị", title="Vạch đen: trung bình từng nhóm")
    axes[1].hist(null, bins=60, color=BLUE, edgecolor="white", lw=0.4)
    axes[1].axvline(f, color=ORANGE, lw=2.5)
    p = (1 + (null >= f).sum()) / 5001
    axes[1].annotate(f"F quan sát = {f:.2f}\np ≈ {p:.4f}", (f, axes[1].get_ylim()[1] * 0.6), xytext=(-8, 0), textcoords="offset points", ha="right")
    axes[1].set(xlabel="F", ylabel="số lần", title="F khi xáo nhãn nhóm 5000 lần")
    note(fig, "Mô phỏng 3 nhóm, mỗi nhóm 20 mẫu")
    save(fig, "thong-ke-anova")


ALL = [kc_qua_cau, kc_mahalanobis, kc_so_chieu, os_float, os_lse_3d, os_binh_phuong, la_nguong, la_3d, la_duong,
       ke_nang, ke_rbf, ke_doi_ngau, em_mat_3d, em_buoc, em_chan, ma_hoi_tu, ma_mcmc_3d, ma_pho,
       tk_fisher_3d, tk_spearman, tk_anova]

if __name__ == "__main__":
    for fn in ALL:
        if len(sys.argv) == 1 or fn.__name__ in sys.argv[1:]:
            fn()
