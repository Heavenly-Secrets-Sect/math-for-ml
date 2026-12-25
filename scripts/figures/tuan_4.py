"""Hình tuần 4: thống kê và tối ưu. Chạy: python scripts/figures/tuan_4.py"""
import math

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Polygon

from style import (AQUA, BLUE, GREEN, INK, MUTED, ORANGE, RED, SEQ, VIOLET, YELLOW,
                   arrow, plt, save)

BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.88)


def norm_pdf(x, m=0.0, s=1.0):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def t_pdf(x, df):
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    return c * (1 + x**2 / df) ** (-(df + 1) / 2)


def beta_pdf(p, a, b):
    logc = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return np.exp(logc + (a - 1) * np.log(p) + (b - 1) * np.log(1 - p))


# ---------- Ngày 22 ----------
def n22_bia_ban():
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 8.4))
    for r, (vname, sd) in enumerate([("variance thấp", 0.22), ("variance cao", 0.75)]):
        for c, (bname, mu) in enumerate([("Bias thấp", (0, 0)), ("Bias cao", (1.25, 1.0))]):
            ax = axes[r, c]
            for rad, col in zip((3, 2, 1), ("#f3f8fe", "#d5e6fa", "#b3d2f5")):
                ax.add_patch(Circle((0, 0), rad, fc=col, ec="white", lw=1.5))
            p = rng.normal(mu, sd, (25, 2))
            m = p.mean(0)
            ax.scatter(*p.T, s=32, color=ORANGE, ec="white", lw=0.7, zorder=3)
            ax.plot(0, 0, "+", color=INK, ms=16, mew=2.5, zorder=4)
            ax.plot(*m, "D", color=VIOLET, ms=9, mec="white", zorder=5)
            ax.set(xlim=(-3.1, 3.1), ylim=(-3.1, 3.1), aspect="equal",
                   title=f"{bname}, {vname}")
            ax.axis("off")
    h = [Line2D([], [], marker="o", ls="", color=ORANGE, label="một lần ước lượng"),
         Line2D([], [], marker="D", ls="", color=VIOLET, label="trung bình các lần"),
         Line2D([], [], marker="+", ls="", color=INK, ms=12, mew=2.5, label="giá trị thật")]
    fig.legend(handles=h, loc="outside lower center", ncol=3)
    fig.suptitle("Mỗi phát bắn là một ước lượng từ một mẫu mới (mô phỏng)", fontweight="bold")
    save(fig, 4, "ngay-22-bia-ban")


def n22_trung_binh_trung_vi():
    rng = np.random.default_rng(3)
    x = np.minimum(rng.lognormal(3.0, 0.65, 400), 158)
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.4, 5), sharex=True, height_ratios=[4, 1.2])
    a.hist(x, bins=40, color=BLUE, alpha=0.55, ec="white")
    top = a.get_ylim()[1] * 1.12
    a.set_ylim(0, top)
    a.axvline(np.median(x), color=GREEN, label=f"trung vị = {np.median(x):.1f} ms")
    a.axvline(x.mean(), color=ORANGE, ls="--", label=f"trung bình = {x.mean():.1f} ms")
    a.legend()
    a.set(ylabel="số yêu cầu", title="Đuôi dài bên phải kéo trung bình đi, trung vị gần như đứng yên (mô phỏng)")
    b.boxplot(x, orientation="horizontal", widths=0.5, patch_artist=True,
              boxprops=dict(facecolor="#d5e6fa", edgecolor=BLUE),
              medianprops=dict(color=GREEN, lw=2.5), whiskerprops=dict(color=BLUE),
              capprops=dict(color=BLUE),
              flierprops=dict(marker="o", ms=4, mfc=RED, mec="none", alpha=0.6))
    b.set(yticks=[], xlabel="độ trễ (ms); hộp: từ Q1 đến Q3, chấm đỏ: ngoài 1.5 IQR")
    save(fig, 4, "ngay-22-trung-binh-trung-vi")


def n22_n_tru_1():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2, (100_000, 5))
    v0, v1 = x.var(1), x.var(1, ddof=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, v, col, name in [(axes[0], v0, ORANGE, "Chia n: tâm lệch về bên trái"),
                             (axes[1], v1, BLUE, "Chia n − 1: tâm trùng giá trị thật")]:
        ax.hist(v, bins=np.linspace(0, 16, 65), density=True, color=col, alpha=0.5)
        ax.axvline(4, color=INK, lw=2, label="phương sai thật = 4")
        ax.axvline(v.mean(), color=VIOLET, ls="--", lw=2.5, label=f"trung bình ước lượng = {v.mean():.2f}")
        ax.set(title=name, xlabel="phương sai ước lượng từ một mẫu")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("mật độ")
    fig.suptitle("100 000 mẫu, mỗi mẫu n = 5 điểm từ phân phối chuẩn (mô phỏng)", fontsize=11, color=MUTED)
    save(fig, 4, "ngay-22-n-tru-1")


def n22_bias_variance():
    rng = np.random.default_rng(0)
    f = lambda x: np.sin(2 * np.pi * x)
    x, g = np.linspace(0, 1, 25), np.linspace(0, 1, 200)
    sig = 0.3

    def fits(deg, m=400):
        V = np.polynomial.legendre.legvander(2 * x - 1, deg)
        G = np.polynomial.legendre.legvander(2 * g - 1, deg)
        Y = f(x) + rng.normal(0, sig, (m, len(x)))
        return (G @ np.linalg.lstsq(V, Y.T, rcond=None)[0]).T

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, deg, t in [(axes[0], 1, "Bậc 1: bias cao"), (axes[1], 14, "Bậc 14: variance cao")]:
        P = fits(deg)
        ax.plot(g, P[:25].T, color=ORANGE, lw=0.8, alpha=0.45)
        ax.plot(g, f(g), color=INK, lw=2.5)
        ax.plot(g, P.mean(0), color=VIOLET, lw=2.5, ls="--")
        ax.set(ylim=(-2, 2), title=t, xlabel="x", ylabel="y")
    axes[0].legend(handles=[Line2D([], [], color=ORANGE, lw=1, label="25 mô hình, 25 tập huấn luyện"),
                            Line2D([], [], color=INK, label="hàm thật"),
                            Line2D([], [], color=VIOLET, ls="--", label="mô hình trung bình")],
                   loc="lower left", fontsize=9)
    degs = np.arange(0, 16)
    b2, va = [], []
    for d in degs:
        P = fits(d)
        b2.append(np.mean((P.mean(0) - f(g)) ** 2))
        va.append(np.mean(P.var(0)))
    b2, va = np.array(b2), np.array(va)
    ax = axes[2]
    ax.plot(degs, b2, "o-", ms=5, color=BLUE, label="bias²")
    ax.plot(degs, va, "s-", ms=5, color=ORANGE, label="variance")
    ax.plot(degs, b2 + va + sig**2, "D-", ms=5, color=VIOLET, label="tổng sai số kỳ vọng")
    ax.axhline(sig**2, color=MUTED, ls=":", label="nhiễu σ² = 0.09")
    best = degs[np.argmin(b2 + va)]
    ax.set(title=f"Tổng nhỏ nhất ở bậc {best}", xlabel="bậc đa thức", ylabel="sai số bình phương", ylim=(0, 0.65),
           xticks=range(0, 16, 3))
    ax.legend(fontsize=9, loc="upper right")
    fig.suptitle("Bias–variance trade-off khi khớp đa thức (mô phỏng)", fontweight="bold")
    save(fig, 4, "ngay-22-bias-variance")


# ---------- Ngày 23 ----------
def n23_likelihood_bernoulli():
    p = np.linspace(0.001, 0.999, 1000)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    a.plot(p, p**7 * (1 - p) ** 3 * 1000, color=BLUE)
    a.plot(0.7, 0.7**7 * 0.3**3 * 1000, "o", color=ORANGE, zorder=4)
    a.axvline(0.7, color=ORANGE, ls="--", lw=1.5)
    a.annotate("đỉnh tại p = 7/10", (0.7, 2.22), (0.16, 2.1), color=INK,
               arrowprops=dict(arrowstyle="->", color=MUTED))
    a.set(title="Likelihood: 7 lần đúng trong 10 lần", xlabel="tham số p", ylabel="L(p) × 1000")
    for n, col in [(10, BLUE), (100, ORANGE), (1000, AQUA)]:
        ll = n * (0.7 * np.log(p) + 0.3 * np.log(1 - p))
        b.plot(p, ll - n * (0.7 * np.log(0.7) + 0.3 * np.log(0.3)), color=col, label=f"n = {n}")
    b.set(ylim=(-8, 0.5), xlim=(-0.02, 1.02), title="Càng nhiều dữ liệu, đỉnh càng nhọn", xlabel="tham số p",
          ylabel="log-likelihood trừ giá trị lớn nhất")
    b.legend(title="tỉ lệ đúng 70%", loc="upper left")
    save(fig, 4, "ngay-23-likelihood-bernoulli")


def n23_mat_likelihood():
    x = np.random.default_rng(5).normal(5, 2, 20)
    n, m, s = len(x), x.mean(), x.std()
    mu, sg = np.meshgrid(np.linspace(m - 2.2, m + 2.2, 220), np.linspace(1.0, 4.2, 220))
    ll = -n * np.log(sg * np.sqrt(2 * np.pi)) - ((x[:, None, None] - mu) ** 2).sum(0) / (2 * sg**2)
    d = ll - ll.max()
    fig = plt.figure(figsize=(12, 5))
    a = fig.add_subplot(1, 2, 1, projection="3d")
    a.plot_surface(mu, sg, np.maximum(d, -20), cmap=SEQ, lw=0, rstride=4, cstride=4)
    a.plot([m], [s], [0.6], "o", color=ORANGE, ms=9, zorder=10)
    a.set(xlabel="μ", ylabel="σ", title="Mặt log-likelihood (cắt ở −20)")
    a.view_init(35, -60)
    b = fig.add_subplot(1, 2, 2)
    cf = b.contourf(mu, sg, d, levels=[-40, -20, -10, -6, -4, -2, -1, -0.5, 0.001], cmap=SEQ, extend="min")
    fig.colorbar(cf, ax=b, label="log-likelihood trừ giá trị lớn nhất")
    b.plot(m, s, "o", color=ORANGE, ms=11, mec="white", mew=1.5)
    b.annotate(f"MLE: μ = {m:.2f}, σ = {s:.2f}", (m, s), (0, 48), textcoords="offset points",
               ha="center", color=INK, bbox=BOX, arrowprops=dict(arrowstyle="->", color=INK))
    b.set(xlabel="μ", ylabel="σ", title="Nhìn từ trên xuống")
    fig.suptitle("20 điểm mô phỏng từ phân phối chuẩn μ = 5, σ = 2", fontsize=11, color=MUTED)
    save(fig, 4, "ngay-23-mat-likelihood-gauss")


def n23_prior_posterior():
    p = np.linspace(0.001, 0.999, 800)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
    for ax, (k, n) in zip(axes, [(3, 4), (15, 20), (150, 200)]):
        ax.plot(p, beta_pdf(p, 5, 5), color=BLUE, label="prior Beta(5, 5)")
        ax.plot(p, beta_pdf(p, k + 1, n - k + 1), color=ORANGE, ls="--", label="likelihood (đã chuẩn hoá)")
        q = beta_pdf(p, 5 + k, 5 + n - k)
        ax.plot(p, q, color=VIOLET, lw=2.5, label="posterior")
        ax.fill_between(p, q, color=VIOLET, alpha=0.15)
        mp = (4 + k) / (8 + n)
        ax.axvline(mp, color=VIOLET, ls=":", lw=1.5)
        ax.set(title=f"{k} đúng / {n} lần\nMLE = {k/n:.2f}, MAP = {mp:.2f}", xlabel="tham số p")
    axes[0].set_ylabel("mật độ")
    axes[0].set_ylim(0, 15.5)
    axes[0].legend(loc="upper left", fontsize=10)
    fig.suptitle("Ít dữ liệu thì posterior nghiêng về prior; nhiều dữ liệu thì bám theo likelihood", fontweight="bold")
    save(fig, 4, "ngay-23-prior-likelihood-posterior")


def n23_map_ridge():
    x, y = np.array([1.0, 2, 3]), np.array([2.0, 3, 5])
    w = np.linspace(-1, 3, 800)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    for ax, t2 in zip(axes, (0.5, 0.05)):
        lam = 1 / t2
        ax.plot(w, norm_pdf(w, 0, math.sqrt(t2)), color=BLUE, label="prior N(0, τ²)")
        ax.plot(w, norm_pdf(w, 23 / 14, 14**-0.5), color=ORANGE, ls="--", label="likelihood (đã chuẩn hoá)")
        ax.plot(w, norm_pdf(w, 23 / (14 + lam), (14 + lam) ** -0.5), color=VIOLET, label="posterior")
        ax.set(title=f"τ² = {t2:g}, λ = σ²/τ² = {lam:g}: w MAP = {23/(14+lam):.2f}", xlabel="trọng số w")
    axes[0].set_ylabel("mật độ")
    axes[0].set_ylim(0, 3.1)
    axes[0].legend(loc="upper left", fontsize=10)
    fig.suptitle("Prior càng hẹp (τ² nhỏ) thì λ càng lớn, w bị kéo về 0 càng mạnh; MLE = 1.64", fontweight="bold")
    save(fig, 4, "ngay-23-map-ridge")


# ---------- Ngày 24 ----------
def n24_phan_phoi_t():
    x = np.linspace(-5, 5, 600)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for df, crit, col in [(2, 4.303, ORANGE), (4, 2.776, AQUA), (30, 2.042, VIOLET)]:
        ax.plot(x, t_pdf(x, df), color=col, label=f"t, {df} bậc tự do: 95% nằm trong ±{crit:.3f}")
    ax.plot(x, norm_pdf(x), color=INK, ls="--", label="chuẩn N(0, 1): 95% nằm trong ±1.960")
    ax.set(ylim=(0, 0.56), xlabel="giá trị thống kê", ylabel="mật độ",
           title="Càng ít dữ liệu, đuôi phân phối t càng dày")
    ax.legend(loc="upper left", fontsize=9.5)
    save(fig, 4, "ngay-24-phan-phoi-t")


def n24_100_khoang():
    rng = np.random.default_rng(8)
    x = rng.normal(50, 10, (100, 20))
    m, h = x.mean(1), 2.093 * x.std(1, ddof=1) / np.sqrt(20)
    miss = np.abs(m - 50) > h
    fig, ax = plt.subplots(figsize=(11, 4.8))
    i = np.arange(100)
    for mask, col, z in [(~miss, BLUE, 2), (miss, RED, 3)]:
        ax.vlines(i[mask], (m - h)[mask], (m + h)[mask], color=col, lw=2, alpha=0.9, zorder=z)
        ax.scatter(i[mask], m[mask], s=14, color=col, zorder=z + 1)
    ax.axhline(50, color=INK, lw=1.8)
    ax.set(xlabel="lần lấy mẫu thứ", ylabel="giá trị", xlim=(-2, 101), ylim=(36, 67),
           title=f"100 mẫu, 100 khoảng tin cậy 95%: {miss.sum()} khoảng trượt giá trị thật (mô phỏng)")
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=4, label=f"chứa giá trị thật ({(~miss).sum()})"),
                       Line2D([], [], color=RED, marker="o", ms=4, label=f"trượt ({miss.sum()})"),
                       Line2D([], [], color=INK, label="trung bình thật = 50")], ncol=3, loc="upper left")
    save(fig, 4, "ngay-24-100-khoang-tin-cay")


def n24_wilson():
    n, z = 30, 1.96
    k = np.arange(n + 1)
    ph = k / n
    hw = z * np.sqrt(ph * (1 - ph) / n)
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    hz = z / (1 + z * z / n) * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    p = np.linspace(0.5, 0.995, 600)
    logc = np.array([math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in k])
    pmf = np.exp(logc + k * np.log(p)[:, None] + (n - k) * np.log(1 - p)[:, None])
    cov = lambda lo, hi: (pmf * ((lo <= p[:, None]) & (p[:, None] <= hi))).sum(1)
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.plot(p, cov(ph - hw, ph + hw), color=ORANGE, lw=1.8, label="Wald (xấp xỉ chuẩn)")
    ax.plot(p, cov(c - hz, c + hz), color=BLUE, lw=1.8, label="Wilson")
    ax.axhline(0.95, color=INK, ls="--", lw=1.5, label="mức danh nghĩa 95%")
    ax.set(ylim=(0.35, 1.02), xlabel="accuracy thật p", ylabel="tỉ lệ khoảng chứa p",
           title="Với n = 30, khoảng Wald hụt mức 95% khi p gần 1")
    ax.legend(loc="lower left")
    save(fig, 4, "ngay-24-wald-wilson")


def n24_bootstrap():
    rng = np.random.default_rng(4)
    x = rng.lognormal(3, 0.6, 60)
    b = np.median(x[rng.integers(0, 60, (10_000, 60))], axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    fig, (a, c) = plt.subplots(1, 2, figsize=(11, 4.2))
    a.hist(x, bins=18, color=BLUE, alpha=0.6, ec="white")
    a.axvline(np.median(x), color=ORANGE, label=f"trung vị mẫu = {np.median(x):.1f}")
    a.set(title="Mẫu gốc: 60 độ trễ (mô phỏng)", xlabel="độ trễ (ms)", ylabel="số yêu cầu")
    a.legend()
    c.hist(b, bins=45, color=AQUA, alpha=0.65, ec="white", lw=0.4)
    c.axvspan(lo, hi, color=VIOLET, alpha=0.12, label=f"khoảng 95%: [{lo:.1f}, {hi:.1f}]")
    c.axvline(np.median(x), color=ORANGE, label="trung vị mẫu gốc")
    c.set(title="10 000 trung vị từ 10 000 lần lấy lại mẫu", xlabel="trung vị bootstrap (ms)", ylabel="số lần")
    c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=10)
    save(fig, 4, "ngay-24-bootstrap")


# ---------- Ngày 25 ----------
def n25_p_value():
    x = np.linspace(-5.5, 5.5, 900)
    y = t_pdf(x, 5)
    t = 2 / math.sqrt(2 / 6)
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.plot(x, y, color=BLUE)
    for s in (-1, 1):
        ax.fill_between(x, y, where=s * x >= t, color=RED, alpha=0.75, lw=0)
        ax.axvline(s * 2.571, color=MUTED, ls=":", lw=1.5, ymax=0.57)
        ax.text(s * 2.571, 0.245, f"ngưỡng\n{'−' if s < 0 else '+'}2.571", ha="center", color=MUTED, fontsize=9.5)
    ax.annotate("t quan sát = 3.46", (t, 0.012), (3.5, 0.13), ha="left", color=INK,
                arrowprops=dict(arrowstyle="->", color=INK))
    ax.annotate("p-value = tổng hai\nphần đỏ = 0.018", (-3.7, 0.007), (-5.4, 0.10), color=INK,
                arrowprops=dict(arrowstyle="->", color=INK))
    ax.set(title="Nếu H₀ đúng, t tuân theo đường này (5 bậc tự do)", xlabel="thống kê t", ylabel="mật độ",
           ylim=(0, 0.41), xlim=(-5.6, 5.8))
    save(fig, 4, "ngay-25-p-value")


def n25_power():
    x = np.linspace(-4, 7, 900)
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.6), sharex=True, sharey=True)
    for ax, n in zip(axes, (10, 32)):
        d = 0.5 * math.sqrt(n)
        h0, h1 = norm_pdf(x), norm_pdf(x, d)
        power = 0.5 * math.erfc((1.96 - d) / math.sqrt(2)) + 0.5 * math.erfc((1.96 + d) / math.sqrt(2))
        ax.plot(x, h0, color=BLUE)
        ax.plot(x, h1, color=ORANGE)
        ax.fill_between(x, h1, where=(x >= 1.96), color=AQUA, alpha=0.3, lw=0)
        ax.fill_between(x, h1, where=(np.abs(x) < 1.96), color=YELLOW, alpha=0.45, lw=0)
        ax.fill_between(x, h0, where=(np.abs(x) >= 1.96), color=RED, alpha=0.8, lw=0)
        for s in (-1.96, 1.96):
            ax.axvline(s, color=INK, ls="--", lw=1.3)
        ax.set(title=f"n = {n}: power = {power:.2f}, β = {1-power:.2f}", ylabel="mật độ", ylim=(0, 0.52))
        ax.text(0, 0.415, "H₀ đúng", ha="center", color=INK)
        ax.text(d + 0.8, 0.36, "H₁ đúng (δ = 0.5σ)", color=INK)
    axes[1].set_xlabel("thống kê z")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, alpha=a, label=l) for c, a, l in
                        [(RED, .8, "α: sai lầm loại I (hai phía, tổng 0.05)"), (YELLOW, .45, "β: sai lầm loại II"),
                         (AQUA, .3, "power = 1 − β")]], loc="outside lower center", ncol=3)
    save(fig, 4, "ngay-25-sai-lam-power")


def n25_hoan_vi():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0.79, 0.04, 15), rng.normal(0.755, 0.04, 15)
    z, obs = np.r_[a, b], a.mean() - b.mean()
    P = np.array([(q[:15].mean() - q[15:].mean()) for q in (rng.permutation(z) for _ in range(20_000))])
    ext = np.abs(P) >= abs(obs) - 1e-12
    pv = (ext.sum() + 1) / (len(P) + 1)
    bins = np.linspace(-0.055, 0.055, 70)
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.hist(P[~ext], bins=bins, color=BLUE, alpha=0.6, label="hiệu trung bình khi xáo nhãn A/B")
    ax.hist(P[ext], bins=bins, color=RED, label=f"cực đoan ít nhất bằng quan sát: p = {pv:.4f}")
    ax.axvline(obs, color=INK, lw=2, label=f"hiệu quan sát = {obs:.3f}")
    ax.axvline(-obs, color=INK, lw=1.3, ls=":", ymax=0.7)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.set(title="Phân phối hoán vị, 20 000 lần xáo nhãn (mô phỏng)",
           xlabel="hiệu trung bình A − B", ylabel="số lần")
    ax.legend(loc="upper left", fontsize=10)
    save(fig, 4, "ngay-25-hoan-vi")


def n25_da_kiem_dinh():
    m = np.arange(1, 101)
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.plot(m, 1 - 0.95**m, color=ORANGE, label="không hiệu chỉnh, mỗi phép thử α = 0.05")
    ax.plot(m, 1 - (1 - 0.05 / m) ** m, color=BLUE, label="Bonferroni, mỗi phép thử α = 0.05/m")
    ax.plot(20, 1 - 0.95**20, "o", color=ORANGE)
    ax.annotate("20 phép thử: 64%", (20, 1 - 0.95**20), (30, 0.5), color=INK,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set(xlabel="số kiểm định độc lập m (mọi H₀ đều đúng)", ylabel="xác suất có ít nhất một\nphát hiện giả",
           ylim=(0, 1.02), title="Thử càng nhiều, càng dễ gặp kết quả \"có ý nghĩa\" do may rủi")
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.3))
    save(fig, 4, "ngay-25-da-kiem-dinh")


# ---------- Ngày 26 ----------
def n26_phan_du():
    rng = np.random.default_rng(6)
    x = np.sort(rng.uniform(0, 10, 90))
    e = rng.normal(0, 1, 90)
    ys = [2 + x + e, 2 + x + 0.25 * (x - 5) ** 2 + e, 2 + x + e * (0.15 + 0.3 * x), 2 + x + 0.7 * e]
    ys[3][-1] += 9
    names = ["Ổn: phần dư rải đều quanh 0", "Cong: thiếu số hạng phi tuyến", "Hình phễu: phương sai thay đổi",
             "Một điểm ngoại lai"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    for ax, y, t in zip(axes.flat, ys, names):
        A = np.c_[np.ones(90), x]
        fit = A @ np.linalg.lstsq(A, y, rcond=None)[0]
        r = y - fit
        ax.axhline(0, color=INK, lw=1.3)
        ax.scatter(fit, r, s=28, color=BLUE, alpha=0.75, ec="white", lw=0.5)
        if "Cong" in t:
            q = np.polyfit(fit, r, 2)
            ax.plot(np.sort(fit), np.polyval(q, np.sort(fit)), color=ORANGE, lw=2.5)
        if "phễu" in t:
            g = np.sort(fit)
            sd = np.polyval(np.polyfit(fit, np.abs(r), 1), g) * 2.5
            ax.plot(g, sd, g, -sd, color=ORANGE, lw=2)
        if "ngoại" in t:
            ax.scatter(fit[-1], r[-1], s=160, fc="none", ec=RED, lw=2.5)
        lim = np.abs(r).max() * 1.2
        ax.set(title=t, xlabel="giá trị dự đoán", ylabel="phần dư", ylim=(-lim, lim))
    fig.suptitle("Bốn dạng đồ thị phần dư (mô phỏng)", fontweight="bold")
    save(fig, 4, "ngay-26-phan-du")


def n26_he_so():
    rng = np.random.default_rng(0)
    n = 50
    z1, z2 = rng.normal(size=(2, n))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5), sharex=True, sharey=True)
    for ax, rho in zip(axes, (0.0, 0.95)):
        X = np.c_[z1, rho * z1 + math.sqrt(1 - rho**2) * z2]
        X = X - X.mean(0)
        Y = X @ [1.0, 1.0] + rng.normal(size=(1500, n))
        W = np.linalg.solve(X.T @ X, X.T @ Y.T).T
        ax.scatter(*W.T, s=8, color=BLUE, alpha=0.35, lw=0)
        S = np.linalg.inv(X.T @ X)
        ev, U = np.linalg.eigh(S)
        ax.add_patch(Ellipse((1, 1), *(2 * np.sqrt(5.991 * ev)), angle=np.degrees(np.arctan2(U[1, 0], U[0, 0])),
                             fc="none", ec=ORANGE, lw=2.5, zorder=4))
        ax.plot(1, 1, "+", color=INK, ms=15, mew=2.5, zorder=5)
        ax.set(title=f"Tương quan đặc trưng {np.corrcoef(X.T)[0,1]:.2f}\nSE lý thuyết của w₁ = {math.sqrt(S[0,0]):.2f}",
               xlabel="ước lượng w₁", ylabel="ước lượng w₂", xlim=(-1.3, 3.3), ylim=(-1.3, 3.3), aspect="equal")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=BLUE, label="ước lượng từ một bộ nhiễu mới"),
                        Line2D([], [], color=ORANGE, label="elip 95% theo σ²(XᵀX)⁻¹"),
                        Line2D([], [], marker="+", ls="", ms=12, mew=2.5, color=INK, label="hệ số thật (1, 1)")],
               loc="outside lower center", ncol=3)
    fig.suptitle("Đa cộng tuyến kéo dài đám mây ước lượng (mô phỏng 1500 lần)", fontweight="bold")
    save(fig, 4, "ngay-26-phan-phoi-he-so")


def n26_odds():
    x = np.linspace(-6, 6, 500)
    s = lambda v: 1 / (1 + np.exp(-v))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3))
    a.plot(x, x * 0.7, color=BLUE)
    b.plot(x, s(0.7 * x), color=BLUE)
    for x0, col in [(-2, ORANGE), (0, VIOLET), (4, GREEN)]:
        for ax, g in [(a, lambda v: 0.7 * v), (b, lambda v: s(0.7 * v))]:
            ax.plot([x0, x0 + 1, x0 + 1], [g(x0), g(x0), g(x0 + 1)], color=col, lw=2.5)
        a.annotate("+0.70", (x0 + 1, 0.7 * x0 + 0.35), (6, -5), textcoords="offset points", color=INK)
        b.annotate(f"+{s(.7*(x0+1))-s(.7*x0):.2f}", (x0 + 1, (s(.7 * (x0 + 1)) + s(.7 * x0)) / 2), (6, -9),
                   textcoords="offset points", color=INK)
    a.set(title="Log-odds: mỗi đơn vị x cộng 0.7 ở mọi nơi", xlabel="x", ylabel="log-odds")
    b.set(title="Xác suất: mức tăng tuỳ vị trí", xlabel="x", ylabel="P(y = 1)")
    fig.suptitle("Hệ số logistic w = 0.7: odds luôn nhân e^0.7 ≈ 2.01, xác suất thì không", fontweight="bold")
    save(fig, 4, "ngay-26-log-odds")


# ---------- Ngày 27 ----------
def n27_loi():
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
    e = np.linspace(0, 2 * np.pi, 200)
    axes[0].add_patch(Polygon(np.c_[1.5 * np.cos(e), np.sin(e)], fc="#d5e6fa", ec=BLUE, lw=2))
    axes[0].plot([-1.0, 0.9], [-0.4, 0.6], "o-", color=GREEN)
    axes[0].set_title("Tập lồi")
    r = 1 + 0.45 * np.cos(2 * e)
    axes[1].add_patch(Polygon(np.c_[r * np.cos(e), 1.15 * r * np.sin(e) - 0.9 * np.cos(e) ** 2 + 0.4], fc="#fde3d5", ec=ORANGE, lw=2))
    axes[1].plot([-1.05, 1.05], [-0.62, -0.62], "o-", color=RED)
    axes[1].set_title("Tập không lồi: đoạn nối lọt ra")
    for ax in axes[:2]:
        ax.set(xlim=(-1.8, 1.8), ylim=(-1.6, 1.6), aspect="equal")
        ax.axis("off")
    x = np.linspace(-2, 2.2, 300)
    f, g = lambda v: 0.6 * v**2 + 0.3, lambda v: 0.35 * v**4 - 1.1 * v**2 + 0.2 * v + 1.6
    for ax, h, (p, q), col, t in [(axes[2], f, (-1.5, 1.8), GREEN, "Hàm lồi: dây cung nằm trên"),
                                  (axes[3], g, (-1.35, 1.2), RED, "Không lồi: dây cung nằm dưới")]:
        ax.plot(x, h(x), color=BLUE, label="đồ thị f")
        ax.plot([p, q], [h(p), h(q)], "o-", color=col, label="dây cung")
        ax.set(ylim=(-0.2, 3.4), xlabel="x", title=t)
        ax.legend(loc="upper center", fontsize=9.5)
    for ax in axes:
        ax.title.set_fontsize(11)
    save(fig, 4, "ngay-27-tap-loi-ham-loi")


def n27_l_smooth():
    f = lambda v: np.log1p(np.exp(v)) + np.log1p(np.exp(-v)) + 0.05 * v**2
    d = lambda v: np.tanh(v / 2) + 0.1 * v
    x, x0, L, mu = np.linspace(-5, 5, 500), 2.6, 0.6, 0.1
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.plot(x, f(x), color=BLUE, lw=2.8, label="f(x)")
    ax.plot(x, f(x0) + d(x0) * (x - x0) + L / 2 * (x - x0) ** 2, color=ORANGE, ls="--", label="cận trên L-smooth, L = 0.6")
    ax.plot(x, f(x0) + d(x0) * (x - x0) + mu / 2 * (x - x0) ** 2, color=AQUA, ls="--", label="cận dưới lồi mạnh, μ = 0.1")
    x1 = x0 - d(x0) / L
    ax.plot(x0, f(x0), "o", color=INK, zorder=5)
    ax.plot(x1, f(x0) - d(x0) ** 2 / (2 * L), "D", color=ORANGE, zorder=5)
    ax.plot(x1, f(x1), "o", color=VIOLET, zorder=5)
    ax.annotate("điểm hiện tại", (x0, f(x0)), (22, -20), textcoords="offset points", color=INK)
    ax.annotate("đáy cận trên:\nbước η = 1/L", (x1, f(x0) - d(x0) ** 2 / (2 * L)), (-50, 58), textcoords="offset points",
                color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("f sau bước này còn thấp hơn", (x1, f(x1)), (48, -36), textcoords="offset points",
                color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set(ylim=(-0.2, 6.2), xlabel="x", title="f bị kẹp giữa hai parabol tiếp xúc tại điểm hiện tại")
    ax.legend(loc="upper center")
    save(fig, 4, "ngay-27-l-smooth")


def n27_learning_rate():
    w = np.linspace(-6, 6, 300)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    for ax, eta, t in zip(axes, (0.1, 1.0, 1.8, 2.1),
                          ("η = 0.1: chậm", "η = 1/L = 1: tới đích ngay", "η = 1.8 < 2/L: dao động, vẫn hội tụ",
                           "η = 2.1 > 2/L: phân kỳ")):
        p = [3.2]
        for _ in range(8):
            p.append(p[-1] * (1 - eta))
        p = np.array(p)
        ax.plot(w, w**2 / 2, color=BLUE, alpha=0.6)
        for a, b in zip(p[:-1], p[1:]):
            if abs(a - b) > 1e-9:
                ax.annotate("", (b, b * b / 2), (a, a * a / 2), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
        ax.plot(p, p**2 / 2, "o", color=ORANGE, ms=6, zorder=4)
        ax.plot(p[0], p[0] ** 2 / 2, "s", color=INK, ms=8, zorder=5)
        ax.set(ylim=(-0.8, 25), xlim=(-7.2, 7.2), xlabel="w")
        ax.set_title(t, fontsize=10.5)
        ax.set_xlim(-7.4, 7.4)
    axes[0].set_ylabel("f(w) = w²/2")
    axes[0].legend(handles=[Line2D([], [], marker="s", ls="", color=INK, label="điểm xuất phát"),
                            Line2D([], [], marker="o", color=ORANGE, label="8 bước GD")], loc="upper center")
    save(fig, 4, "ngay-27-learning-rate")


def n27_zigzag():
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 7))
    for ax, k in [(axes[0], 1.5), (axes[1], 20)]:
        gx, gy = np.meshgrid(np.linspace(-3, 11, 300), np.linspace(-3.4, 3.4, 200))
        ax.contour(gx, gy, 0.5 * (gx**2 + k * gy**2), levels=np.geomspace(0.3, 90, 12), cmap=SEQ, linewidths=1)
        eta = 2 / (1 + k)
        p = [np.array([10.0, 1.0])]
        while np.linalg.norm(p[-1]) > 0.1 and len(p) < 200:
            p.append(p[-1] - eta * p[-1] * [1, k])
        q = np.array(p)
        ax.plot(*q.T, "o-", color=ORANGE, ms=4, lw=1.8)
        ax.plot(0, 0, "*", color=GREEN, ms=16, zorder=5)
        ax.plot(*q[0], "s", color=INK, ms=8, zorder=5)
        ax.set(aspect="equal", xlabel="w₁", ylabel="w₂",
               title=f"Số điều kiện κ = {k}: {len(p)-1} bước để cách đáy dưới 0.1")
    fig.legend(handles=[Line2D([], [], marker="s", ls="", color=INK, label="xuất phát"),
                        Line2D([], [], marker="o", ms=5, color=ORANGE, label="GD với η = 2/(L + μ)"),
                        Line2D([], [], marker="*", ls="", ms=13, color=GREEN, label="cực tiểu")],
               loc="outside lower center", ncol=3)
    save(fig, 4, "ngay-27-zigzag")


def n27_toc_do():
    k = np.arange(1, 1001)
    lam = np.geomspace(1e-7, 1, 3000)
    sub = np.array([(0.5 * lam * (1 - lam) ** (2 * i)).mean() for i in k])
    lam2 = np.geomspace(0.02, 1, 3000)
    lin = np.array([(0.5 * lam2 * (1 - lam2) ** (2 * i)).mean() for i in k])
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=True)
    for ax, sc in zip(axes, ("log", "linear")):
        ax.plot(k, sub, color=BLUE, label="lồi, μ gần 0")
        ax.plot(k, 1 / (2 * k), color=BLUE, ls=":", lw=1.6, label="cận 1/(2ηk)·‖w₀ − w*‖²")
        ax.plot(k, lin, color=ORANGE, label="lồi mạnh, μ/L = 0.02")
        ax.plot(k, (0.5 * lam2).mean() * 0.98**k, color=ORANGE, ls=":", lw=1.6, label="cận (1 − μ/L)^k·(f₀ − f*)")
        ax.set(xscale=sc, yscale="log", ylim=(1e-11, 1), xlabel="số bước k")
    axes[0].set(title="Trục k log: tốc độ 1/k là đường thẳng", ylabel="f(w_k) − f*")
    axes[1].set(title="Trục k thường: hội tụ tuyến tính là đường thẳng", xlim=(0, 500))
    axes[0].legend(loc="lower left", fontsize=9.5)
    save(fig, 4, "ngay-27-toc-do-hoi-tu")


# ---------- Ngày 28 ----------
def n28_optimizer():
    H = np.array([1.0, 30.0])
    f = lambda q: 0.5 * (H * q**2).sum(-1)

    def run(kind, T=60):
        w = np.array([-9.0, 2.2])
        m = v = np.zeros(2)
        out = [w]
        for t in range(1, T + 1):
            g = H * w
            if kind == "gd":
                w = w - 0.06 * g
            elif kind == "mom":
                m = 0.8 * m + g
                w = w - 0.03 * m
            else:
                m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
                w = w - 0.4 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
            out.append(w)
        return np.array(out)

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), width_ratios=[1.45, 1])
    gx, gy = np.meshgrid(np.linspace(-10, 4, 300), np.linspace(-3.2, 3.2, 200))
    a.contour(gx, gy, 0.5 * (gx**2 + 30 * gy**2), levels=np.geomspace(0.5, 170, 11), cmap=SEQ, linewidths=1)
    for kind, col, mk, name in [("gd", BLUE, "o", "GD, η = 0.06"), ("mom", ORANGE, "s", "Momentum, η = 0.03, β = 0.8"),
                                ("adam", VIOLET, "D", "Adam, η = 0.4")]:
        q = run(kind)
        a.plot(*q[:41].T, color=col, marker=mk, ms=3.5, lw=1.5, label=name)
        b.semilogy(f(q), color=col, label=name)
    a.plot(0, 0, "*", color=GREEN, ms=17, zorder=6)
    a.plot(-9, 2.2, "s", color=INK, ms=8, zorder=6)
    a.set(ylim=(-3.2, 4.6), xlabel="w₁ (thoải)", ylabel="w₂ (dốc)", title="40 bước đầu trên thung lũng hẹp κ = 30")
    a.legend(loc="upper right", fontsize=9.5)
    b.set(xlabel="bước", ylabel="f(w)", title="Giá trị hàm mất mát")
    b.legend(fontsize=9.5)
    fig.suptitle("Gradient chính xác, không nhiễu; thứ hạng đổi theo bài toán và learning rate", fontsize=11, color=MUTED)
    save(fig, 4, "ngay-28-so-sanh-optimizer")


def n28_nhieu_sgd():
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(400), rng.normal(size=400)]
    y = X @ [1.0, 2.0] + rng.normal(0, 1, 400)
    ws = np.linalg.lstsq(X, y, rcond=None)[0]
    L = lambda w: np.mean((y - X @ w) ** 2)

    def run(b, sched, T=3000, lan=100):
        w, out = np.tile([-2.0, -1.0], (lan, 1)), []
        for t in range(T):
            i = rng.integers(0, 400, (lan, b))
            r = y[i] - np.einsum("rbj,rj->rb", X[i], w)
            w = w + sched(t) * 2 / b * np.einsum("rbj,rb->rj", X[i], r)
            out.append(np.mean((y - w @ X.T) ** 2) - L(ws))
        return np.array(out)

    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    for b, s, col, name in [(4, lambda t: 0.05, ORANGE, "batch 4, η = 0.05 cố định"),
                            (64, lambda t: 0.05, BLUE, "batch 64, η = 0.05 cố định"),
                            (4, lambda t: 0.05 / (1 + t / 100), VIOLET, "batch 4, η giảm dần như 1/t")]:
        ax.semilogy(run(b, s), color=col, lw=1.6, label=name)
    ax.set(xlabel="bước cập nhật", ylabel="L(w) − L(w*), trung bình 100 lần chạy",
           title="Learning rate cố định: SGD dừng ở một mức nhiễu (mô phỏng)")
    ax.legend()
    save(fig, 4, "ngay-28-nhieu-sgd")


def n28_l1_l2():
    c = np.array([2.6, 0.8])
    A = np.array([[1.0, 0.35], [0.35, 1.0]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    gx, gy = np.meshgrid(np.linspace(-1.7, 4.2, 400), np.linspace(-1.7, 2.7, 400))
    F = A[0, 0] * (gx - c[0]) ** 2 + 2 * A[0, 1] * (gx - c[0]) * (gy - c[1]) + A[1, 1] * (gy - c[1]) ** 2
    e = np.linspace(0, 2 * np.pi, 400_001)
    circ = np.c_[np.cos(e), np.sin(e)]
    for ax, name, reg in [(axes[0], "L1", circ / np.abs(circ).sum(1, keepdims=True)), (axes[1], "L2", circ)]:
        v = np.einsum("ij,jk,ik->i", reg - c, A, reg - c)
        s, lv = reg[v.argmin()], v.min()
        ax.add_patch(Polygon(reg[::1000], fc="#d5e6fa", ec=BLUE, lw=2.5, zorder=2))
        ax.contour(gx, gy, F, levels=[0.15, 0.6, 1.4], colors=[ORANGE], linewidths=1, alpha=0.6)
        ax.contour(gx, gy, F, levels=[lv], colors=[ORANGE], linewidths=2.6)
        ax.axhline(0, color="#9a9a9a", lw=1)
        ax.axvline(0, color="#9a9a9a", lw=1)
        ax.plot(*c, "*", color=GREEN, ms=16, zorder=5)
        ax.annotate("nghiệm không ràng buộc", c, (0, 14), textcoords="offset points", ha="center", color=INK, bbox=BOX)
        ax.plot(*s, "o", color=VIOLET, ms=11, mec="white", zorder=6)
        ax.annotate(f"({abs(s[0]):.2f}, {abs(s[1]):.2f})", s, (12, -22), textcoords="offset points", color=INK,
                    fontweight="bold", bbox=BOX, zorder=7)
        ax.set(xlim=(-1.7, 4.2), ylim=(-1.7, 2.7), aspect="equal", xlabel="w₁", ylabel="w₂")
    axes[0].set_title("L1: chạm ở góc nhọn, w₂ = 0")
    axes[1].set_title("L2: chạm ở cung tròn, w₂ nhỏ nhưng khác 0")
    fig.legend(handles=[Line2D([], [], color=BLUE, label="biên miền cho phép, bán kính 1"),
                        Line2D([], [], color=ORANGE, label="đường mức của hàm mất mát"),
                        Line2D([], [], marker="o", ls="", color=VIOLET, label="nghiệm có ràng buộc")],
               loc="outside lower center", ncol=3)
    save(fig, 4, "ngay-28-l1-l2")


def n28_kkt():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    gx, gy = np.meshgrid(np.linspace(-1.5, 4.5, 200), np.linspace(-1.5, 3.5, 200))
    for ax, b, s, t in [(axes[0], 1, (1, 0), "Ràng buộc chặt: nghiệm ở biên, α = 2 > 0"),
                        (axes[1], 4, (2, 1), "Ràng buộc lỏng: nghiệm trùng đáy của f, α = 0")]:
        ax.contourf(gx, gy, gx + gy - b, levels=[-99, 0], colors=["#d5e6fa"])
        ax.contour(gx, gy, gx + gy - b, levels=[0], colors=[BLUE], linewidths=2.5)
        ax.contour(gx, gy, (gx - 2) ** 2 + (gy - 1) ** 2, levels=[0.4, 1, 2, 4, 7], colors=[ORANGE], linewidths=1.2)
        ax.plot(*s, "o", color=VIOLET, ms=11 if b == 1 else 22, mec="white", zorder=5)
        ax.plot(2, 1, "*", color=GREEN if b == 1 else "white", ms=17 if b == 1 else 13, zorder=6)
        ax.text(-1.3, -1.25, f"miền cho phép x + y ≤ {b}", color=INK, bbox=BOX)
        ax.set(aspect="equal", xlim=(-1.5, 4.5), ylim=(-1.5, 3.5), xlabel="x", ylabel="y", title=t)
    arrow(axes[0], (1, 0), (1.8, 0.8), GREEN, "−∇f", (4, -18))
    arrow(axes[0], (1, 0), (0.2, -0.8), RED, "−α∇g", (-50, 8))
    fig.legend(handles=[Line2D([], [], color=ORANGE, label="đường mức của f"),
                        Line2D([], [], marker="*", ls="", ms=13, color=GREEN, label="đáy của f"),
                        Line2D([], [], marker="o", ls="", color=VIOLET, label="nghiệm có ràng buộc")],
               loc="outside lower center", ncol=3)
    save(fig, 4, "ngay-28-kkt")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("n2") and callable(fn):
            fn()
