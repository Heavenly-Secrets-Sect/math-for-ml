"""Hình tuần 2: Giải tích. Chạy: python scripts/figures/tuan_2.py"""
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

from style import (AQUA, BLUE, DIV, GRID, INK, MUTED, ORANGE, SEQ, VIOLET, YELLOW,
                   arrow, plane, plt, save)

BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------- Ngày 08 ----------
def n08_cat_tuyen():
    f = lambda x: x**2
    x = np.linspace(-0.4, 2.9, 300)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for ax, h in zip(axes, [1.5, 0.75, 0.2]):
        s = (f(1 + h) - f(1)) / h
        ax.plot(x, f(x), color=BLUE, label="f(x) = x²")
        ax.plot(x, 1 + s * (x - 1), color=ORANGE, label="cát tuyến")
        ax.plot(x, 1 + 2 * (x - 1), color=AQUA, ls="--", label="tiếp tuyến, dốc 2")
        ax.plot([1, 1 + h, 1 + h], [1, 1, f(1 + h)], color=MUTED, lw=1, ls=":")
        ax.plot([1, 1 + h], [1, f(1 + h)], "o", color=INK, ms=6, zorder=5)
        ax.set(title=f"h = {h:g}: độ dốc cát tuyến = {s:.2f}", xlabel="x", ylim=(-1.5, 8))
        ax.text(1 + h / 2, 0.45, "h", ha="center", color=INK)
    axes[0].set_ylabel("f(x)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Khi h nhỏ dần, cát tuyến qua hai điểm tiến về tiếp tuyến tại x = 1",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, 2, "ngay-08-cat-tuyen")


def n08_lien_tuc_kha_vi():
    x = np.linspace(-2, 2, 401)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
    a = axes[0]
    a.plot(x[x < 0], np.zeros((x < 0).sum()), color=BLUE)
    a.plot(x[x > 0], np.ones((x > 0).sum()), color=BLUE)
    a.plot(0, 1, "o", color=BLUE)
    a.plot(0, 0, "o", mfc="white", mec=BLUE, mew=2)
    a.set(title="Không liên tục: hàm bậc thang", ylim=(-0.4, 1.6))
    a.text(0.15, 0.4, "giới hạn trái 0,\ngiới hạn phải 1", color=INK)
    a = axes[1]
    a.plot(x, np.maximum(0, x), color=BLUE)
    a.plot(0, 0, "o", color=INK)
    a.set(title="Liên tục, không khả vi tại 0: ReLU", ylim=(-0.4, 2.2))
    a.text(-1.9, 0.75, "độ dốc bên trái 0,\nbên phải 1", color=INK)
    a = axes[2]
    a.plot(x, np.log1p(np.exp(x)), color=BLUE)
    a.plot(x, np.log(2) + x / 2, color=ORANGE, ls="--")
    a.plot(0, np.log(2), "o", color=INK)
    a.set(title="Khả vi khắp nơi: softplus", ylim=(-0.4, 2.2))
    a.text(-1.9, 1.35, "tiếp tuyến duy nhất tại 0,\nđộ dốc 0.5", color=INK)
    for a in axes:
        a.set_xlabel("x")
    save(fig, 2, "ngay-08-lien-tuc-kha-vi")


def n08_kich_hoat():
    z = np.linspace(-5, 5, 1001)
    s, t = sigmoid(z), np.tanh(z)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3))
    a.plot(z, s, color=BLUE, label="sigmoid")
    a.plot(z, t, color=ORANGE, label="tanh")
    a.plot(z, np.maximum(0, z), color=AQUA, label="ReLU")
    a.set(title="Hàm kích hoạt", xlabel="z", ylim=(-1.2, 2.2))
    a.legend(loc="upper left")
    b.plot(z, s * (1 - s), color=BLUE, label="sigmoid′")
    b.plot(z, 1 - t**2, color=ORANGE, label="tanh′")
    b.plot(z[z < 0], 0 * z[z < 0], color=AQUA, label="ReLU′")
    b.plot(z[z > 0], 0 * z[z > 0] + 1, color=AQUA)
    b.plot([0, 0], [0, 1], "o", mfc="white", mec=AQUA, mew=2, ms=7)
    b.plot(0, 0.25, "o", color=BLUE, ms=6)
    b.annotate("đỉnh chỉ 0.25", (0, 0.25), (1.9, 0.42), color=INK,
               arrowprops=dict(arrowstyle="->", color=MUTED))
    b.set(title="Đạo hàm của chúng", xlabel="z", ylim=(-0.08, 1.25))
    b.legend(loc="upper left")
    save(fig, 2, "ngay-08-ham-kich-hoat")


def n08_sai_phan():
    h = np.logspace(-15, 0, 400)
    x, true = 1.0, np.cos(1.0)
    e1 = np.abs((np.sin(x + h) - np.sin(x)) / h - true)
    e2 = np.abs((np.sin(x + h) - np.sin(x - h)) / (2 * h) - true)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.loglog(h, e1 + 1e-17, color=BLUE, lw=1.3, label="sai phân tiến")
    ax.loglog(h, e2 + 1e-17, color=ORANGE, lw=1.3, label="sai phân trung tâm")
    ax.loglog(h, h * np.sin(1) / 2, color=BLUE, ls="--", lw=1.2, label="cắt cụt bậc h")
    ax.loglog(h, h**2 * np.cos(1) / 6, color=ORANGE, ls="--", lw=1.2, label="cắt cụt bậc h²")
    ax.loglog(h, 1.1e-16 / h, color=MUTED, ls=":", lw=1.8, label="làm tròn cỡ ε/h")
    ax.set(ylim=(1e-13, 3), xlim=(1e-15, 1), xlabel="bước h", ylabel="sai số tuyệt đối",
           title="Đạo hàm số của sin x tại x = 1: h quá nhỏ cũng tệ như h quá lớn")
    ax.text(2e-15, 2e-9, "lỗi làm tròn\nchiếm ưu thế", color=INK, bbox=BOX)
    ax.text(2.2e-3, 3e-10, "lỗi cắt cụt\nchiếm ưu thế", color=INK, bbox=BOX)
    ax.legend(loc="upper center", ncols=2)
    save(fig, 2, "ngay-08-sai-phan-so")


# ---------- Ngày 09 ----------
def n09_taylor():
    x = np.linspace(-7, 7, 600)
    terms = {1: x, 3: -x**3 / 6, 5: x**5 / 120, 7: -x**7 / 5040}
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(x, np.sin(x), color=INK, lw=3, label="sin x")
    total = 0
    for (k, t), c in zip(terms.items(), [BLUE, ORANGE, AQUA, YELLOW]):
        total = total + t
        ax.plot(x, total, color=c, label=f"Taylor bậc {k}")
    ax.plot(0, 0, "o", color=INK)
    ax.set(ylim=(-2.6, 2.6), xlabel="x",
           title="Bậc càng cao, đa thức Taylor quanh 0 bám sin x càng xa")
    fig.legend(loc="outside lower center", ncols=5)
    save(fig, 2, "ngay-09-taylor-cac-bac")


def n09_cuc_tri():
    x = np.linspace(-1.5, 1.5, 300)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    data = [(x**2, "x²", "f″(0) = 2 > 0\ncực tiểu"), (-x**2, "−x²", "f″(0) = −2 < 0\ncực đại"),
            (x**4, "x⁴", "f″(0) = 0\nvẫn là cực tiểu"), (x**3, "x³", "f″(0) = 0\nkhông phải cực trị")]
    for ax, (y, name, note) in zip(axes, data):
        ax.axhline(0, color=ORANGE, ls="--", lw=1.5)
        ax.plot(x, y, color=BLUE)
        ax.plot(0, 0, "o", color=INK)
        ax.set(title=f"f(x) = {name}", ylim=(-2.2, 2.6), xlabel="x")
        ax.text(0, 1.45 if name == "−x²" else -1.6, note, ha="center", color=INK, bbox=BOX)
    axes[0].text(-1.45, 0.12, "tiếp tuyến\nngang", color=INK, fontsize=9)
    save(fig, 2, "ngay-09-dieu-kien-cuc-tri")


def n09_buoc_gradient():
    f = lambda x: np.log(np.cosh(x)) + 0.1 * x**2
    d = lambda x: np.tanh(x) + 0.2 * x
    x = np.linspace(-3.4, 3.4, 500)
    x0, L = 2.2, 1.2
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4))
    a.plot(x, f(x), color=BLUE, label="hàm mất mát f")
    a.plot(x, f(x0) + d(x0) * (x - x0), color=ORANGE, ls="--", label="Taylor bậc 1 tại x₀")
    a.plot(x, f(x0) + d(x0) * (x - x0) + L / 2 * (x - x0)**2, color=AQUA,
           label="parabol chặn trên (L = 1.2)")
    x1 = x0 - d(x0) / L
    a.plot([x0, x1], [f(x0), f(x1)], "o", color=INK, zorder=5)
    a.vlines([x0, x1], -0.6, [f(x0), f(x1)], color=MUTED, lw=1, ls=":")
    a.text(x0 + 0.08, -0.5, "x₀", color=INK)
    a.text(x1 + 0.08, -0.5, "x₁", color=INK)
    a.set(ylim=(-0.6, 4), xlabel="x", title="Nhảy tới đáy parabol thì f chắc chắn giảm")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13))
    eta = np.linspace(0, 3.4, 400)
    b.plot(eta, f(x0 - eta * d(x0)), color=BLUE, label="f(x₀ − η f′(x₀)) thật")
    b.plot(eta, f(x0) - eta * d(x0)**2, color=ORANGE, ls="--", label="dự báo bậc 1")
    b.plot(eta, f(x0) - eta * (1 - L * eta / 2) * d(x0)**2, color=AQUA, label="chặn trên")
    b.axhline(f(x0), color=MUTED, lw=1, ls=":")
    b.axvline(2 / L, color=MUTED, lw=1, ls=":")
    b.text(2 / L + 0.05, -0.45, "η = 2/L", color=INK)
    b.text(0.03, f(x0) + 0.07, "mức f(x₀)", color=INK)
    b.set(ylim=(-0.6, 4), xlabel="tốc độ học η", title="Bước quá dài thì mất bảo đảm giảm")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13))
    save(fig, 2, "ngay-09-buoc-gradient")


def n09_loi():
    x = np.linspace(-2.2, 2.2, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, f, p, q, t in [
        (axes[0], lambda x: 0.5 * x**2 + 0.3 * x, -1.6, 1.7, "Lồi: dây cung nằm trên đồ thị"),
        (axes[1], lambda x: 0.4 * x**4 - 1.3 * x**2 + 0.2 * x + 1, -1.35, 1.2,
         "Không lồi: có đoạn dây cung nằm dưới"),
    ]:
        ax.plot(x, f(x), color=BLUE, label="f")
        s = np.linspace(p, q, 100)
        c = f(p) + (f(q) - f(p)) * (s - p) / (q - p)
        ax.plot(s, c, color=ORANGE, label="dây cung")
        ax.fill_between(s, f(s), c, color=ORANGE, alpha=0.15, lw=0)
        ax.plot([p, q], [f(p), f(q)], "o", color=INK, ms=6)
        ax.set(title=t, xlabel="x")
        ax.legend(loc="upper center")
    axes[1].set_ylim(-0.7, 3)
    save(fig, 2, "ngay-09-ham-loi")


# ---------- Ngày 10 ----------
def n10_riemann():
    f = lambda x: x**2
    x = np.linspace(0, 2, 300)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, n in zip(axes, [4, 10, 40]):
        h = 2 / n
        left = np.arange(n) * h
        ax.bar(left, f(left), width=h, align="edge", color=BLUE, alpha=0.35,
               edgecolor=BLUE, lw=0.8, label="tổng Riemann trái")
        ax.plot(x, f(x), color=ORANGE, label="f(x) = x²")
        ax.set(title=f"n = {n}: tổng = {h * f(left).sum():.3f}", xlabel="x")
    axes[0].legend(loc="upper left")
    fig.suptitle("Chia càng mịn, tổng hình chữ nhật càng gần 8/3 ≈ 2.667",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, 2, "ngay-10-tong-riemann")


def n10_co_ban():
    f = lambda t: 1 + np.sin(t)
    F = lambda t: t + 1 - np.cos(t)
    t = np.linspace(0, 6, 400)
    x0, h = 2.5, 0.5
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    a.plot(t, f(t), color=BLUE)
    m = t <= x0
    a.fill_between(t[m], f(t[m]), color=BLUE, alpha=0.2, lw=0)
    s = np.linspace(x0, x0 + h, 50)
    a.fill_between(s, f(s), color=ORANGE, alpha=0.65, lw=0)
    a.text(0.75, 0.6, "diện tích F(x)", color=INK)
    a.annotate("dải mới ≈ f(x)·h", (x0 + h / 2, 0.8), (3.6, 1.45), color=INK,
               arrowprops=dict(arrowstyle="->", color=MUTED))
    a.set(title="Hàm f: thêm h thì diện tích thêm ≈ f(x)·h", xlabel="t", ylim=(0, 2.4))
    b.plot(t, F(t), color=BLUE, label="F(x)")
    u = np.linspace(1.2, 3.9, 20)
    b.plot(u, F(x0) + f(x0) * (u - x0), color=ORANGE, ls="--",
           label=f"tiếp tuyến, dốc f(2.5) = {f(x0):.2f}")
    b.plot(x0, F(x0), "o", color=INK)
    b.set(title="Diện tích tích luỹ F: độ dốc chính là f", xlabel="x")
    b.legend(loc="upper left")
    save(fig, 2, "ngay-10-dinh-ly-co-ban")


def n10_gauss():
    x = np.linspace(-3, 3, 400)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    a.plot(x, np.exp(-x**2), color=BLUE)
    a.fill_between(x, np.exp(-x**2), color=BLUE, alpha=0.2, lw=0)
    a.text(0, 0.3, "diện tích\n√π ≈ 1.772", ha="center", color=INK)
    a.set(title="Một chiều: không có nguyên hàm sơ cấp", xlabel="x", ylabel="exp(−x²)")
    X, Y = np.meshgrid(x, x)
    c = b.contourf(X, Y, np.exp(-X**2 - Y**2), levels=12, cmap=SEQ)
    fig.colorbar(c, ax=b, label="exp(−x² − y²)")
    th = np.linspace(0, 2 * np.pi, 200)
    for r in (1.5, 1.8):
        b.plot(r * np.cos(th), r * np.sin(th), color=ORANGE)
    b.fill(np.r_[1.8 * np.cos(th), 1.5 * np.cos(th[::-1])],
           np.r_[1.8 * np.sin(th), 1.5 * np.sin(th[::-1])], color=ORANGE, alpha=0.35, lw=0)
    b.text(0, -2.55, "vành bán kính r, dày dr\ncó diện tích 2πr dr", ha="center", color=INK, bbox=BOX)
    b.grid(False)
    b.set(title="Hai chiều: cộng theo vành tròn, được π", xlabel="x", ylabel="y", aspect="equal")
    save(fig, 2, "ngay-10-tich-phan-gauss")


def n10_monte_carlo():
    rng = np.random.default_rng(0)
    ns = np.unique(np.logspace(1, 5, 25).astype(int))
    I = 0.7468241328124271
    rms = [np.sqrt(np.mean([(np.exp(-rng.random(n)**2).mean() - I)**2 for _ in range(200)]))
           for n in ns]
    sd = np.sqrt((lambda u: np.mean(np.exp(-2 * u**2)))((np.arange(10**5) + .5) / 1e5) - I**2)
    f = lambda x: np.exp(-x**2)
    trap = [abs((f(np.linspace(0, 1, n + 1))[1:] + f(np.linspace(0, 1, n + 1))[:-1]).sum()
                / (2 * n) - I) for n in ns]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.loglog(ns, rms, "o-", color=BLUE, ms=5, label="Monte Carlo (RMSE của 200 lần, mô phỏng)")
    ax.loglog(ns, sd / np.sqrt(ns), color=ORANGE, ls="--", label="lý thuyết σ/√n")
    ax.loglog(ns, trap, "s-", color=AQUA, ms=5, label="quy tắc hình thang, bậc n⁻²")
    ax.set(xlabel="số lần tính hàm n", ylabel="sai số",
           title="Tích phân exp(−x²) trên [0, 1]: một chiều thì lưới thắng Monte Carlo")
    ax.legend(loc="lower left")
    save(fig, 2, "ngay-10-monte-carlo")


# ---------- Ngày 11 ----------
def n11_gradient():
    f = lambda x, y: 0.5 * x**2 + y**2
    x = np.linspace(-3.2, 3.2, 300)
    X, Y = np.meshgrid(x, x)
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    c = ax.contourf(X, Y, f(X, Y), levels=14, cmap=SEQ, alpha=0.75)
    fig.colorbar(c, ax=ax, label="f(x, y)")
    pts = [(np.sqrt(6) * np.cos(a), np.sqrt(3) * np.sin(a)) for a in np.radians([25, 130, 205, 290])]
    ax.contour(X, Y, f(X, Y), levels=[3], colors=[INK], linewidths=1.5)
    for k, (px, py) in enumerate(pts):
        g = np.array([px, 2 * py])
        arrow(ax, (px, py), (px + 0.42 * g[0], py + 0.42 * g[1]), ORANGE)
        t = np.array([-g[1], g[0]]) / np.linalg.norm(g)
        ax.plot([px - t[0], px + t[0]], [py - t[1], py + t[1]], color=AQUA, lw=2.5)
        ax.plot(px, py, "o", color=INK, ms=6, zorder=5)
    ax.plot([], [], color=ORANGE, lw=2.5, label="gradient (thu nhỏ 0.42 lần)")
    ax.plot([], [], color=AQUA, lw=2.5, label="tiếp tuyến của đường mức")
    ax.grid(False)
    ax.set(xlabel="x", ylabel="y", aspect="equal", xlim=(-3.2, 3.2), ylim=(-3.2, 3.2),
           title="f = x²/2 + y²: gradient vuông góc đường mức")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2)
    save(fig, 2, "ngay-11-gradient-duong-muc")


def n11_mat_phang():
    f = lambda x, y: 0.5 * x**2 + y**2
    x = np.linspace(-2, 2, 60)
    X, Y = np.meshgrid(x, x)
    fig = plt.figure(figsize=(12, 5))
    a = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    a.plot_surface(X, Y, f(X, Y), cmap=SEQ, alpha=0.8, lw=0, zorder=1)
    s = np.linspace(-0.9, 0.9, 10)
    U, V = np.meshgrid(1 + s, -1 + s * 0.7)
    a.plot_surface(U, V, 1.5 + (U - 1) - 2 * (V + 1), color=ORANGE, alpha=0.6, lw=0, zorder=2)
    a.scatter([1], [-1], [1.5], color=INK, s=35, zorder=3)
    a.set(xlabel="x", ylabel="y", zlabel="f", title="Mặt phẳng tiếp xúc tại (1, −1)")
    a.set(xticks=range(-2, 3), yticks=range(-2, 3))
    a.view_init(28, -62)
    a.set_box_aspect(None, zoom=0.88)
    b = fig.add_subplot(1, 2, 2)
    t = np.linspace(-1.8, 1.8, 200)
    b.plot(t, f(1 + t, -1), color=BLUE, label="cắt theo trục x")
    b.plot(t, 1.5 + t, color=BLUE, ls="--", lw=1.4, label="tiếp tuyến dốc ∂f/∂x = 1")
    b.plot(t, f(1, -1 + t), color=ORANGE, label="cắt theo trục y")
    b.plot(t, 1.5 - 2 * t, color=ORANGE, ls="--", lw=1.4, label="tiếp tuyến dốc ∂f/∂y = −2")
    b.plot(0, 1.5, "o", color=INK, zorder=5)
    b.set(title="Hai lát cắt cho hai đạo hàm riêng", xlabel="độ dời t khỏi điểm (1, −1)",
          ylabel="f", ylim=(-1.5, 9))
    b.legend(loc="upper right")
    save(fig, 2, "ngay-11-mat-phang-tiep-xuc")


def n11_huong():
    g = np.array([4.0, 4.0])
    th = np.linspace(0, 2 * np.pi, 400)
    D = g[0] * np.cos(th) + g[1] * np.sin(th)
    deg = np.degrees(th)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(deg, D, color=BLUE)
    ax.axhline(0, color="#9a9a9a", lw=1)
    m = np.sqrt(32)
    for a, v, s, off in [(45, m, "cùng hướng gradient: tăng nhanh nhất, +5.66", (12, 6)),
                         (135, 0, "vuông góc: không đổi (bậc 1)", (12, 6)),
                         (225, -m, "ngược gradient: giảm nhanh nhất, −5.66", (-110, -20)),
                         (315, 0, "vuông góc", (-72, 6))]:
        ax.plot(a, v, "o", color=ORANGE, zorder=5)
        ax.annotate(s, (a, v), xytext=off, textcoords="offset points", color=INK)
    ax.set(xlabel="góc của hướng u (độ)", ylabel="đạo hàm theo hướng", ylim=(-7.8, 7.8),
           xticks=range(0, 361, 45),
           title="f = x² + 2y² tại (2, 1): đạo hàm theo hướng là một đường cosin")
    save(fig, 2, "ngay-11-dao-ham-theo-huong")


def n11_mse():
    X = np.array([[1, 1], [1, 2], [1, 3.0]])
    y = np.array([1, 2, 2.0])
    b, w = np.meshgrid(np.linspace(-1.2, 2.6, 250), np.linspace(-0.4, 1.6, 250))
    L = sum((b * r[0] + w * r[1] - t)**2 for r, t in zip(X, y)) / 3
    p, path = np.zeros(2), [np.zeros(2)]
    for _ in range(60):
        p = p - 0.15 * 2 / 3 * X.T @ (X @ p - y)
        path.append(p)
    path, best = np.array(path), np.linalg.lstsq(X, y, rcond=None)[0]
    fig, (a, c) = plt.subplots(1, 2, figsize=(12, 4.6))
    cs = a.contourf(b, w, L, levels=[0, .06, .1, .2, .4, .8, 1.6, 3, 6, 12, 24], cmap=SEQ,
                    norm=plt.matplotlib.colors.PowerNorm(0.4, 0, 24))
    fig.colorbar(cs, ax=a, label="MSE")
    a.plot(*path.T, "o-", color=ORANGE, ms=4, lw=1.5, label="gradient descent, η = 0.15")
    a.plot(*best, "*", color=INK, ms=14, label="nghiệm bình phương tối thiểu")
    a.grid(False)
    a.set(xlabel="hệ số chặn b", ylabel="hệ số góc w", title="Mặt mất mát MSE nhìn từ trên")
    a.legend(loc="lower left", fontsize=10)
    t = np.array([0.5, 3.5])
    c.plot(X[:, 1], y, "o", color=INK, label="dữ liệu")
    for k, col in zip([0, 1, 5, 60], [BLUE, ORANGE, AQUA, YELLOW]):
        c.plot(t, path[k][0] + path[k][1] * t, color=col, label=f"sau {k} bước")
    c.set(xlabel="x", ylabel="y", title="Mỗi điểm trên mặt là một đường thẳng", ylim=(-0.3, 4.6))
    c.legend(loc="upper left", ncols=2)
    save(fig, 2, "ngay-11-mat-mat-mse")


# ---------- Ngày 12 ----------
def n12_diem_dung():
    x = np.linspace(-1.5, 1.5, 50)
    X, Y = np.meshgrid(x, x)
    fig = plt.figure(figsize=(12.5, 4.8))
    for k, (Z, t) in enumerate([(X**2 + Y**2, "Cực tiểu: x² + y²\ntrị riêng 2 và 2"),
                                (-X**2 - Y**2, "Cực đại: −x² − y²\ntrị riêng −2 và −2"),
                                (X**2 - Y**2, "Điểm yên ngựa: x² − y²\ntrị riêng 2 và −2")], 1):
        a = fig.add_subplot(1, 3, k, projection="3d", computed_zorder=False)
        a.plot_surface(X, Y, Z, cmap=DIV, vmin=-4.5, vmax=4.5, alpha=0.9, lw=0, zorder=1)
        s = np.sign(Z[25, -1]), np.sign(Z[-1, 25])
        a.plot(x, 0 * x, s[0] * x**2, color=INK, lw=2, zorder=3)
        a.plot(0 * x, x, s[1] * x**2, color=INK, lw=2, ls="--", zorder=3)
        a.scatter([0], [0], [0], color=INK, s=40, zorder=4)
        a.set(xlabel="x", ylabel="y", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        a.set_title(t, loc="center", y=0.97)
        a.view_init(28, -55)
        a.set_box_aspect(None, zoom=0.95)
    save(fig, 2, "ngay-12-diem-dung-3d")


def n12_elip():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
    a = np.radians(30)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    for ax, (l1, l2) in zip(axes, [(1, 1), (4, 1), (16, 1)]):
        H = R @ np.diag([l1, l2]) @ R.T
        g = np.linspace(-3, 3, 200)
        X, Y = np.meshgrid(g, g)
        Q = 0.5 * (H[0, 0] * X**2 + 2 * H[0, 1] * X * Y + H[1, 1] * Y**2)
        plane(ax, 3)
        ax.contour(X, Y, Q, levels=[0.5, 1, 3.5], colors=["#8dbdf0"], linewidths=1.2)
        ax.add_patch(Ellipse((0, 0), 4 / np.sqrt(l1), 4 / np.sqrt(l2), angle=30,
                             fill=False, ec=BLUE, lw=2.5))
        arrow(ax, (0, 0), tuple(R[:, 0] * 2 / np.sqrt(l1)), ORANGE)
        arrow(ax, (0, 0), tuple(R[:, 1] * 2 / np.sqrt(l2)), AQUA)
        ax.set(title=f"λ₁ = {l1}, λ₂ = {l2}, κ = {l1 // l2}", xlabel="x₁")
    axes[0].set_ylabel("x₂")
    h = [plt.Line2D([], [], color=c, lw=2.5) for c in (BLUE, ORANGE, AQUA)]
    fig.legend(h, ["đường mức ½ xᵀHx = 2", "bán trục 2/√λ₁ (cong nhiều)", "bán trục 2/√λ₂ (cong ít)"],
               loc="outside lower center", ncols=3)
    fig.suptitle("Trị riêng lớn thì trục elip ngắn: đi một đoạn nhỏ hàm đã tăng nhiều",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, 2, "ngay-12-elip-do-cong")


def n12_jacobian():
    F = lambda x, y: (x + 0.3 * y**2, y + 0.3 * np.sin(2 * x))
    p = np.array([0.8, 1.0])
    J = np.array([[1, 0.6 * p[1]], [0.6 * np.cos(2 * p[0]), 1]])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5))
    t = np.linspace(0, 2, 60)
    for k in np.linspace(0, 2, 11):
        a.plot(t, 0 * t + k, color="#8dbdf0", lw=1)
        a.plot(0 * t + k, t, color="#8dbdf0", lw=1)
        b.plot(*F(t, 0 * t + k), color="#8dbdf0", lw=1)
        b.plot(*F(0 * t + k, t), color="#8dbdf0", lw=1)
    d = 0.4
    q = np.array(F(*p))
    a.add_patch(Rectangle(p, d, d, color=YELLOW, alpha=0.35, lw=0))
    sq = np.array([[0, 0], [d, 0], [d, d], [0, d]]) @ J.T + q
    b.fill(*sq.T, color=YELLOW, alpha=0.4, lw=0)
    for ax, o, M in [(a, p, np.eye(2)), (b, q, J)]:
        arrow(ax, tuple(o), tuple(o + d * M[:, 0]), BLUE)
        arrow(ax, tuple(o), tuple(o + d * M[:, 1]), ORANGE)
        ax.plot(*o, "o", color=INK, ms=6)
        ax.set_aspect("equal")
        ax.grid(False)
    a.set(title="Đầu vào x", xlabel="x₁", ylabel="x₂")
    b.set(title="Đầu ra f(x): ô nhỏ thành gần hình bình hành", xlabel="f₁", ylabel="f₂")
    h = [plt.Line2D([], [], color=c, lw=2.5) for c in (BLUE, ORANGE)]
    fig.legend(h, ["bước theo x₁ → cột 1 của J", "bước theo x₂ → cột 2 của J"],
               loc="outside lower center", ncols=2)
    save(fig, 2, "ngay-12-jacobian-luoi")


# ---------- Ngày 13 ----------
def n13_kich_thuoc():
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.set(xlim=(0, 13.6), ylim=(0.9, 5.4), aspect="equal")
    ax.axis("off")

    def mat(x, r, c, col, name, size):
        y = 3.2 - r * 0.25
        ax.add_patch(Rectangle((x, y), c * 0.5, r * 0.5, fc=col, alpha=0.3, lw=0))
        for i in range(r + 1):
            ax.plot([x, x + c * 0.5], [y + i * 0.5] * 2, color=col, lw=1)
        for j in range(c + 1):
            ax.plot([x + j * 0.5] * 2, [y, y + r * 0.5], color=col, lw=1)
        ax.text(x + c * 0.25, y + r * 0.5 + 0.2, name, ha="center", color=INK, fontsize=13)
        ax.text(x + c * 0.25, y - 0.45, size, ha="center", color=INK, fontsize=11)

    mat(0.6, 3, 1, VIOLET, "gradient", "d × 1")
    ax.text(2.1, 3.2, "=  2/n ·", va="center", color=INK, fontsize=14)
    mat(3.9, 3, 6, BLUE, "Xᵀ", "d × n")
    ax.text(7.45, 3.2, "(", va="center", color=INK, fontsize=70)
    mat(8.5, 6, 3, BLUE, "X", "n × d")
    mat(10.4, 3, 1, ORANGE, "w", "d × 1")
    ax.text(11.45, 3.2, "−", va="center", color=INK, fontsize=18)
    mat(12.1, 6, 1, AQUA, "y", "n × 1")
    ax.text(12.9, 3.2, ")", va="center", color=INK, fontsize=70)
    ax.set_title("Kích thước tự kiểm tra công thức: (d × n)(n × 1) = d × 1, ví dụ n = 6, d = 3")
    save(fig, 2, "ngay-13-kich-thuoc")


def n13_gradient_check():
    rng = np.random.default_rng(1)
    X, w = rng.normal(size=(50, 4)), rng.normal(size=4)
    y = (rng.random(50) < sigmoid(X @ w)).astype(float)

    def loss(w):
        z = X @ w
        return np.mean(np.logaddexp(0, z) - y * z)

    good = X.T @ (sigmoid(X @ w) - y) / 50
    bad = good.copy()
    bad[2] *= -1
    hs = np.logspace(-12, 0, 49)
    rel = {"ok": [], "bad": []}
    for h in hs:
        num = np.array([(loss(w + h * e) - loss(w - h * e)) / (2 * h) for e in np.eye(4)])
        for k, g in (("ok", good), ("bad", bad)):
            rel[k].append(np.linalg.norm(g - num) / (np.linalg.norm(g) + np.linalg.norm(num)))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.loglog(hs, rel["ok"], "o-", ms=4, color=BLUE, label="gradient đúng")
    ax.loglog(hs, rel["bad"], "s-", ms=4, color=ORANGE, label="gradient sai dấu một thành phần")
    ax.axhspan(1e-12, 1e-6, color=AQUA, alpha=0.12, lw=0)
    ax.text(1.5e-12, 2.5e-12, "vùng chấp nhận (< 10⁻⁶)", color=INK)
    ax.set(ylim=(1e-12, 30), xlabel="bước h của sai phân trung tâm", ylabel="sai số tương đối",
           title="Gradient check cho hồi quy logistic (dữ liệu mô phỏng)")
    ax.legend(loc="upper center", ncols=2)
    save(fig, 2, "ngay-13-gradient-check")


# ---------- Ngày 14 ----------
def n14_vanishing():
    rng = np.random.default_rng(0)
    depth, width = 30, 100

    def norms(kind):
        var = 2 / width if kind == "ReLU" else 1 / width
        act = {"sigmoid": sigmoid, "tanh": np.tanh, "ReLU": lambda z: np.maximum(0, z)}[kind]
        der = {"sigmoid": lambda z: sigmoid(z) * (1 - sigmoid(z)),
               "tanh": lambda z: 1 - np.tanh(z)**2, "ReLU": lambda z: (z > 0) * 1.0}[kind]
        out = []
        for _ in range(20):
            h, st = rng.normal(size=width), []
            for _ in range(depth):
                W = rng.normal(0, np.sqrt(var), (width, width))
                z = h @ W
                st.append((W, z))
                h = act(z)
            g = rng.normal(size=width)
            r = [np.linalg.norm(g)]
            for W, z in reversed(st):
                g = (g * der(z)) @ W.T
                r.append(np.linalg.norm(g))
            out.append(np.array(r) / r[0])
        return np.exp(np.log(out).mean(0))

    k = np.arange(depth + 1)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for name, c, lab in [("sigmoid", BLUE, "sigmoid, Var(W) = 1/100"),
                         ("tanh", ORANGE, "tanh, Var(W) = 1/100"),
                         ("ReLU", AQUA, "ReLU, Var(W) = 2/100")]:
        ax.semilogy(k, norms(name), color=c, label=lab)
    ax.semilogy(k, 0.25**k, color=MUTED, ls=":", label="0.25 mũ k")
    ax.set(xlabel="số lớp k mà gradient đã đi ngược qua", ylabel="chuẩn gradient (chia cho lúc đầu)",
           title="Gradient qua mạng sigmoid co theo cấp số nhân (mô phỏng, rộng 100, 20 lần)")
    ax.legend(loc="lower left")
    save(fig, 2, "ngay-14-vanishing-gradient")


def n14_mlp():
    rng = np.random.default_rng(3)
    n = 200
    r = np.r_[np.full(n // 2, 0.8), np.full(n // 2, 2.0)] + rng.normal(0, 0.22, n)
    th = rng.uniform(0, 2 * np.pi, n)
    X = np.c_[r * np.cos(th), r * np.sin(th)]
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)][:, None]
    W1, b1 = rng.normal(size=(2, 8)), np.zeros(8)
    W2, b2 = rng.normal(size=(8, 1)) / np.sqrt(8), np.zeros(1)
    hist = []
    for _ in range(1500):
        H = np.tanh(X @ W1 + b1)
        z = H @ W2 + b2
        hist.append(np.mean(np.logaddexp(0, z) - y * z))
        d2 = (sigmoid(z) - y) / n
        d1 = d2 @ W2.T * (1 - H**2)
        W2 -= 0.5 * H.T @ d2
        b2 -= 0.5 * d2.sum(0)
        W1 -= 0.5 * X.T @ d1
        b1 -= 0.5 * d1.sum(0)
    g = np.linspace(-3, 3, 200)
    G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    P = sigmoid(np.tanh(G @ W1 + b1) @ W2 + b2).reshape(200, 200)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.7))
    a.plot(hist, color=BLUE)
    a.set(yscale="log", xlabel="số bước", ylabel="cross-entropy", title="Mất mát giảm nhờ backprop")
    c = b.contourf(g, g, P, levels=np.linspace(0, 1, 11), cmap=DIV, alpha=0.55)
    fig.colorbar(c, ax=b, label="xác suất dự báo lớp 1")
    b.contour(g, g, P, levels=[0.5], colors=[INK], linewidths=2)
    for v, col, m in [(0, ORANGE, "o"), (1, BLUE, "s")]:
        q = X[y[:, 0] == v]
        b.scatter(*q.T, s=22, c=col, marker=m, edgecolors="white", lw=0.6, label=f"lớp {v}")
    b.grid(False)
    b.set(aspect="equal", xlabel="x₁", ylabel="x₂",
          title="Ranh giới học được (dữ liệu mô phỏng)")
    b.legend(loc="upper left", ncols=2, frameon=True, fontsize=9)
    save(fig, 2, "ngay-14-mlp-huan-luyen")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name[:3] in {f"n{d:02d}" for d in range(8, 15)}:
            fn()
