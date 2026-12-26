"""Hình cho phụ lục: biến đổi dữ liệu và phân phối. Chạy: python scripts/figures/phu_luc.py"""
import math
from statistics import NormalDist

import numpy as np

from style import AQUA, BLUE, FIG, INK, MUTED, ORANGE, ROOT, SEQ, plt

SEED = 0
PHI_INV = np.vectorize(NormalDist().inv_cdf)


def save(fig, name):
    out = FIG / "phu-luc" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(out.relative_to(ROOT))


def normal(x, mu=0.0, s=1.0):
    return np.exp(-0.5 * ((x - mu) / s) ** 2) / (s * math.sqrt(2 * math.pi))


def lognormal(y, mu=0.0, s=1.0):
    return normal(np.log(y), mu, s) / y


def gamma_pdf(x, k, theta):
    return np.exp((k - 1) * np.log(x) - x / theta - math.lgamma(k) - k * math.log(theta))


def beta_pdf(x, a, b):
    c = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return np.exp(c + (a - 1) * np.log(x) + (b - 1) * np.log(1 - x))


def box_cox(x, lam):
    return np.log(x) if abs(lam) < 1e-12 else (x**lam - 1) / lam


def skew(x):
    z = (x - x.mean()) / x.std()
    return (z**3).mean()


def loglik(x, lam):
    """Log-likelihood của Box-Cox sau khi thế MLE của mu và sigma, bỏ hằng số."""
    return -0.5 * len(x) * np.log(box_cox(x, lam).var()) + (lam - 1) * np.log(x).sum()


def sample(n=2000, s=0.8):
    return np.exp(np.random.default_rng(SEED).normal(0, s, n))


def hinh_dang():
    x = sample()
    cases = [("Gốc", x, BLUE), ("Sau z-score", (x - x.mean()) / x.std(), BLUE), ("Sau log", np.log(x), ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    for ax, (t, v, c) in zip(axes, cases):
        ax.hist(v, bins=45, color=c, edgecolor="white", linewidth=0.6)
        ax.axvline(v.mean(), color=INK, lw=1.6)
        ax.axvline(np.median(v), color=INK, lw=1.6, ls="--")
        ax.set(title=f"{t}: độ lệch {skew(v):.2f}", xlabel="giá trị", ylabel="số mẫu")
    axes[0].plot([], [], color=INK, lw=1.6, label="trung bình")
    axes[0].plot([], [], color=INK, lw=1.6, ls="--", label="trung vị")
    axes[0].legend(loc="upper right")
    fig.suptitle("Mô phỏng 2000 mẫu log-normal: z-score chỉ đổi số trên trục, log mới đổi hình dạng", x=0.01, ha="left", color=MUTED)
    save(fig, "bien-doi-hinh-dang")


def doi_bien():
    """Hai mật độ đặt trên hai trục của đường cong x = ln y."""
    fig = plt.figure(figsize=(8.6, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.6], height_ratios=[2.6, 1])
    m, l, b = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 1])
    y = np.linspace(0.03, 8, 900)
    m.plot(y, np.log(y), color=INK)
    x = np.linspace(-3, 2.6, 600)
    l.plot(normal(x), x, color=ORANGE)
    b.plot(y, lognormal(y), color=BLUE)
    for lo, hi, h in ((-1.0, -0.5, "////"), (1.0, 1.5, "....")):
        a, c = math.exp(lo), math.exp(hi)
        t = np.linspace(lo, hi, 60)
        l.fill_betweenx(t, 0, normal(t), color=ORANGE, alpha=0.35, hatch=h, edgecolor=ORANGE, lw=0)
        u = np.linspace(a, c, 60)
        b.fill_between(u, 0, lognormal(u), color=BLUE, alpha=0.35, hatch=h, edgecolor=BLUE, lw=0)
        for v, e in ((lo, a), (hi, c)):
            m.plot([0, e, e], [v, v, -3], color="#9a9a9a", lw=1, ls=":")
    m.set(xlim=(0, 8), ylim=(-3, 2.6), title="Đường cong x = ln y: dốc ở gần 0, thoải ở xa")
    l.set(ylim=(-3, 2.6), xlabel="mật độ", ylabel="x = ln y", title="X chuẩn")
    l.invert_xaxis()
    b.set(xlim=(0, 8), ylim=(0, None), xlabel="y", ylabel="mật độ", title="Y log-normal")
    p = [NormalDist().cdf(h) - NormalDist().cdf(k) for k, h in ((-1, -0.5), (1, 1.5))]
    b.annotate(f"gạch chéo: {p[0]:.3f} ở cả hai trục\nchấm: {p[1]:.3f} ở cả hai trục", (3.7, 0.3), color=INK)
    save(fig, "bien-doi-doi-bien")


def mat_3d():
    """Mật độ đồng thời trước và sau log."""
    r = 0.6
    det = 1 - r * r

    def joint(u, v):
        return np.exp(-(u * u - 2 * r * u * v + v * v) / (2 * det)) / (2 * math.pi * math.sqrt(det))

    fig = plt.figure(figsize=(12.5, 5.4))
    g = np.linspace(0.05, 4, 160)
    A, B = np.meshgrid(g, g)
    s = 0.8
    a = fig.add_subplot(1, 2, 1, projection="3d")
    a.plot_surface(A, B, joint(np.log(A) / s, np.log(B) / s) / (s * s * A * B), cmap=SEQ, lw=0, rcount=90, ccount=90)
    a.set(xlabel="chi tiêu", ylabel="số lần mua", title="Trước log: dồn vào góc, đuôi kéo dài")
    h = np.linspace(-3, 3, 160)
    U, V = np.meshgrid(h, h)
    b = fig.add_subplot(1, 2, 2, projection="3d")
    b.plot_surface(U, V, joint(U, V), cmap=SEQ, lw=0, rcount=90, ccount=90)
    b.set(xlabel="log chi tiêu (chuẩn hoá)", ylabel="log số lần mua (chuẩn hoá)", title="Sau log: quả đồi Gauss, tương quan 0.6")
    for ax in (a, b):
        ax.view_init(32, -58)
        ax.locator_params(nbins=5)
        ax.xaxis.labelpad = ax.yaxis.labelpad = 9
        ax.set_zlabel("mật độ", labelpad=9)
        ax.set_box_aspect(None, zoom=0.84)
    save(fig, "bien-doi-mat-do-3d")


def qq():
    x = sample(300)
    n = len(x)
    q = PHI_INV((np.arange(1, n + 1) - 0.5) / n)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for ax, v, t, c in ((axes[0], x, "Gốc: cong lên ở đuôi phải", BLUE), (axes[1], np.log(x), "Sau log: bám đường thẳng", ORANGE)):
        z = np.sort((v - v.mean()) / v.std())
        ax.plot(q, z, "o", ms=5, color=c, mec="white", mew=0.4)
        ax.plot([-3, 3], [-3, 3], color=INK, lw=1.4, ls="--")
        ax.set(xlabel="phân vị của N(0, 1)", ylabel="phân vị của mẫu (z-score)", title=t)
    axes[0].annotate("nếu là phân phối chuẩn,\nđiểm nằm trên đường này", (-1.6, -1.6), (-2.9, 2.2), color=INK,
                     arrowprops=dict(arrowstyle="->", color=MUTED))
    fig.suptitle("Mô phỏng 300 mẫu log-normal", x=0.01, ha="left", color=MUTED)
    save(fig, "bien-doi-qq")


def box_cox_3d():
    fig = plt.figure(figsize=(12.5, 5.4))
    a = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    x, lam = np.linspace(0.25, 4, 120), np.linspace(-1, 2, 121)
    X, L = np.meshgrid(x, lam)
    Z = np.array([box_cox(x, round(v, 6)) for v in lam])
    a.plot_surface(X, L, Z, cmap=SEQ, alpha=0.85, lw=0, zorder=1)
    for v, name in ((-1, "λ = −1: 1 − 1/x"), (0, "λ = 0: ln x"), (1, "λ = 1: x − 1"), (2, "λ = 2: (x² − 1)/2")):
        c = ORANGE if v == 0 else INK
        a.plot(x, 0 * x + v, box_cox(x, v), color=c, lw=3.2 if v == 0 else 1.6, zorder=3)
        a.text(4.15, v, box_cox(np.array([4.0]), v)[0], name, color=INK, fontsize=9, zorder=4)
    a.set(xlabel="x", ylabel="λ")
    a.set(xticks=range(5), yticks=[-1, 0, 1, 2], zticks=[-2, 0, 2, 4, 6])
    a.set_title("Box-Cox là một mặt liên tục; ln x nằm giữa\n(trục đứng: giá trị sau biến đổi)", fontsize=11)
    a.view_init(24, -62)
    a.set_box_aspect(None, zoom=0.82)
    b = fig.add_subplot(1, 2, 2)
    d = sample(500)
    g = np.linspace(-1, 1.2, 441)
    f = np.array([loglik(d, v) for v in g])
    k = f.argmax()
    b.plot(g, f - f[k], color=BLUE)
    b.plot(g[k], 0, "o", color=INK)
    b.annotate(f"cực đại tại λ = {g[k]:.2f}", (g[k], 0), (g[k] + 0.15, 12), color=INK)
    for v, t in ((0, "log"), (0.5, "căn"), (1, "giữ nguyên")):
        b.axvline(v, color="#9a9a9a", lw=1, ls=":")
        b.text(v + 0.02, -395, t, color=MUTED)
    b.set(xlabel="λ", ylabel="log-likelihood so với cực đại", ylim=(-410, 40), xlim=(-1.1, 1.45), title="Dữ liệu tự chọn λ (mô phỏng, 500 mẫu)")
    save(fig, "bien-doi-box-cox-3d")
    return g[k]


def ho_phan_phoi():
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    x = np.linspace(0.01, 12, 900)
    u = np.linspace(0.002, 0.998, 900)
    groups = [
        (axes[0, 0], "Log-normal, μ = 0", x[x < 6], [(f"σ = {s}", lambda t, s=s: lognormal(t, 0, s)) for s in (0.25, 0.5, 1)]),
        (axes[0, 1], "Gamma(k, θ = 1)", x, [(f"k = {k}" + (" (mũ)" if k == 1 else ""), lambda t, k=k: gamma_pdf(t, k, 1)) for k in (1, 2, 5)]),
        (axes[1, 0], "Beta(a, b)", u, [(f"({a}, {b})", lambda t, a=a, b=b: beta_pdf(t, a, b)) for a, b in ((2, 5), (5, 5), (20, 5))]),
        (axes[1, 1], "χ² với ν bậc tự do", x, [(f"ν = {v}", lambda t, v=v: gamma_pdf(t, v / 2, 2)) for v in (2, 4, 7)]),
    ]
    for ax, t, g, fs in groups:
        for (name, f), c, ls in zip(fs, (BLUE, ORANGE, AQUA), ("-", "--", "-.")):
            ax.plot(g, f(g), color=c, ls=ls, label=name)
        ax.set(title=t, xlabel="giá trị", ylabel="mật độ", ylim=(0, None))
        ax.legend()
    save(fig, "bien-doi-ho-phan-phoi")


def dirichlet_3d():
    fig = plt.figure(figsize=(13, 5.0))
    n = 90
    pts = np.array([(i, j, n - i - j) for i in range(1, n) for j in range(1, n - i)]) / n
    px, py = pts[:, 1] + 0.5 * pts[:, 2], math.sqrt(3) / 2 * pts[:, 2]
    for k, (al, t) in enumerate((((1, 1, 1), "α = (1, 1, 1)\nmọi tỉ lệ như nhau"),
                                 ((6, 6, 6), "α = (6, 6, 6)\ntrộn đều ba chủ đề"),
                                 ((0.7, 0.7, 0.7), "α = (0.7, 0.7, 0.7)\nnghiêng về một chủ đề")), 1):
        c = math.lgamma(sum(al)) - sum(math.lgamma(v) for v in al)
        d = np.exp(c + ((np.array(al) - 1) * np.log(pts)).sum(1))
        d = np.minimum(d, 14)
        ax = fig.add_subplot(1, 3, k, projection="3d", computed_zorder=False)
        ax.plot_trisurf(px, py, d, cmap=SEQ, vmin=0, vmax=14, lw=0, antialiased=False, zorder=2)
        ax.plot([0, 1, 0.5, 0], [0, 0, math.sqrt(3) / 2, 0], 0, color=INK, lw=1.4, zorder=1)
        for q, name, dx, dy in (((0, 0), "A", -0.09, -0.06), ((1, 0), "B", 0.05, -0.06), ((0.5, 0.87), "C", 0, 0.08)):
            ax.text(q[0] + dx, q[1] + dy, 0, name, color=INK, fontweight="bold", zorder=3)
        ax.set(xticks=[], yticks=[], zlim=(0, 14))
        ax.set_title(t, loc="center", y=0.93)
        ax.view_init(38, -70)
        ax.set_box_aspect(None, zoom=0.92)
    save(fig, "bien-doi-dirichlet-3d")


def kmeans(z, k=2, runs=20):
    rng, best = np.random.default_rng(SEED), None
    for _ in range(runs):
        c = z[rng.choice(len(z), k, replace=False)]
        for _ in range(200):
            lab = ((z[:, None] - c) ** 2).sum(2).argmin(1)
            new = np.array([z[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        sse = ((z - c[lab]) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, lab)
    return best[1]


def phan_cum():
    rng = np.random.default_rng(SEED)
    log = np.vstack([rng.normal([3.0, 0.7], [0.9, 0.45], (400, 2)), rng.normal([6.0, 2.6], [0.9, 0.45], (200, 2))])
    true = np.repeat([0, 1], [400, 200])
    x = np.exp(log)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    acc = []
    for ax, v, t in ((axes[0], x, "k-means trên z-score của dữ liệu gốc"), (axes[1], log, "k-means trên z-score của log")):
        lab = kmeans((v - v.mean(0)) / v.std(0))
        if v[lab == 0, 0].mean() > v[lab == 1, 0].mean():
            lab = 1 - lab
        acc.append((lab == true).mean())
        for j, c, m in ((0, BLUE, "o"), (1, ORANGE, "^")):
            ax.scatter(*v[lab == j].T, s=26, color=c, marker=m, edgecolor="white", lw=0.4, label=f"cụm {j + 1}: {(lab == j).sum()} khách")
        ax.set_title(f"{t}\nđúng nhóm thật: {acc[-1]:.1%}")
        ax.legend(loc="lower right")
    axes[0].set(xlabel="chi tiêu", ylabel="số lần mua")
    axes[1].set(xlabel="log chi tiêu", ylabel="log số lần mua")
    fig.suptitle("Mô phỏng 400 khách thường và 200 khách thân thiết", x=0.01, ha="left", color=MUTED)
    save(fig, "bien-doi-phan-cum")
    return acc


if __name__ == "__main__":
    hinh_dang()
    doi_bien()
    mat_3d()
    qq()
    print("lambda", box_cox_3d())
    ho_phan_phoi()
    dirichlet_3d()
    print("đúng nhóm", phan_cum())
