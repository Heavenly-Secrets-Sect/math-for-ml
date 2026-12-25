"""Hình cho tuần 3: Xác suất. Chạy: python scripts/figures/tuan_3.py"""
import math

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Rectangle

from style import (AQUA, BLUE, GRID, INK, MUTED, ORANGE, SEQ, SURFACE, YELLOW, arrow, plane, plt, save)

NEUTRAL = "#d9d9d9"


def normal_pdf(x, mu=0.0, sigma=1.0):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def normal_cdf(x, mu=0.0, sigma=1.0):
    z = (np.asarray(x) - mu) / (sigma * math.sqrt(2))
    return 0.5 * (1 + np.vectorize(math.erf)(z))


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------- Ngày 15 ----------
def ngay_15_venn():
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.55))
    gx, gy = np.meshgrid(np.linspace(-3, 3, 900), np.linspace(-2, 2, 600))

    def disk(cx, r=1.25):
        return (gx - cx) ** 2 + gy ** 2 <= r ** 2

    a, b = disk(-0.7), disk(0.7)
    cases = [
        ("Hợp: A ∪ B", a | b, 0.7, "A hoặc B (hoặc cả hai)\nP(A)+P(B)−P(A∩B)", 1.25),
        ("Giao: A ∩ B", a & b, 0.7, "cả A lẫn B cùng xảy ra", 1.25),
        ("Phần bù: Aᶜ", ~a, 0.7, "A không xảy ra\n1 − P(A)", 1.25),
        ("Xung khắc: A ∩ B = ∅", disk(-1.4) | disk(1.4), 1.4, "không thể cùng xảy ra\nP(A∪B) = P(A)+P(B)", 1.25),
    ]
    for ax, (title, mask, c, note, r) in zip(axes, cases):
        ax.contourf(gx, gy, mask.astype(float), levels=[0.5, 1.5], colors=[BLUE], alpha=0.45)
        for cx, name in ((-c, "A"), (c, "B")):
            ax.add_patch(Circle((cx, 0), r, fill=False, ec=INK, lw=1.6))
            ax.text(cx * 1.75 if c < 1 else cx, 0, name, ha="center", va="center", fontsize=15, fontweight="bold")
        ax.add_patch(Rectangle((-3, -2), 6, 4, fill=False, ec="#9a9a9a", lw=1.5))
        ax.text(-2.85, 1.6, "Ω", fontsize=13, color=MUTED)
        ax.text(0, -2.2, note, ha="center", va="top", color=MUTED, fontsize=10.5)
        ax.set_xlim(-3.1, 3.1)
        ax.set_ylim(-2.95, 2.1)
        ax.set_aspect("equal")
        ax.set_title(title)
        clean(ax)
    fig.suptitle("Biến cố là tập con của không gian mẫu Ω (vùng tô xanh là biến cố đang xét)", fontsize=13)
    save(fig, 3, "ngay-15-venn")


def ngay_15_hai_xuc_xac():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), width_ratios=[1, 1.15])
    ax = axes[0]
    for i in range(1, 7):
        for j in range(1, 7):
            s = i + j
            color = BLUE if s == 7 else ORANGE if s >= 10 else "#f3f3f3"
            ax.add_patch(Rectangle((i - 0.46, j - 0.46), 0.92, 0.92, fc=color, alpha=0.55 if s == 7 or s >= 10 else 1))
            ax.text(i, j, str(s), ha="center", va="center", fontsize=12)
    ax.set(xlim=(0.4, 6.6), ylim=(0.4, 6.6), xlabel="xúc xắc 1", ylabel="xúc xắc 2",
           title="36 kết quả đồng khả năng (số trong ô là tổng)")
    ax.set_aspect("equal")
    ax.grid(False)
    ax = axes[1]
    sums = np.arange(2, 13)
    counts = 6 - np.abs(sums - 7)
    colors = [BLUE if s == 7 else ORANGE if s >= 10 else NEUTRAL for s in sums]
    ax.bar(sums, counts / 36, color=colors, width=0.8)
    for s, c in zip(sums, counts):
        ax.text(s, c / 36 + 0.003, f"{c}/36", ha="center", fontsize=9.5)
    ax.set(xticks=sums, ylim=(0, 0.2), xlabel="tổng hai mặt", ylabel="xác suất",
           title="Đếm ô rồi chia cho 36")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(color=BLUE, label="tổng = 7: 6/36"), Patch(color=ORANGE, label="tổng ≥ 10: 6/36"),
                       Patch(color=NEUTRAL, label="còn lại")], loc="upper left", fontsize=9.5)
    save(fig, 3, "ngay-15-hai-xuc-xac")


def ngay_15_su_kien_hiem():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax = axes[0]
    n = np.logspace(0, 4, 400)
    for p, c in zip((0.1, 0.01, 0.001), (BLUE, ORANGE, AQUA)):
        ax.plot(n, 1 - (1 - p) ** n, color=c, label=f"p = {p:g}")
        ax.plot(1 / p, 1 - (1 - p) ** (1 / p), "o", color=c)
    ax.axhline(1 - math.exp(-1), color="#9a9a9a", ls="--", lw=1.2)
    ax.text(1.1, 0.65, "n = 1/p: ≈ 0.63", color=MUTED, fontsize=9.5)
    ax.set(xscale="log", xlabel="số lần thử độc lập n (thang log)", ylabel="P(xảy ra ít nhất một lần)",
           title="Sự kiện hiếm vẫn xảy ra khi thử nhiều lần", ylim=(0, 1.03))
    ax.legend(loc="lower right")
    ax = axes[1]
    k = np.arange(1, 61)
    prob = np.array([1 - math.prod((365 - i) / 365 for i in range(m)) for m in k])
    ax.plot(k, prob, color=BLUE)
    ax.plot(23, prob[22], "o", color=BLUE)
    ax.axhline(0.5, color="#9a9a9a", ls="--", lw=1.2)
    ax.annotate(f"23 người: {prob[22]:.3f}", (23, prob[22]), xytext=(27, 0.4), color=INK)
    ax.set(xlabel="số người trong phòng", ylabel="P(có ít nhất hai người trùng ngày sinh)", ylim=(0, 1.03),
           title="Bài toán ngày sinh: trùng lặp đến rất sớm")
    save(fig, 3, "ngay-15-su-kien-hiem")


# ---------- Ngày 16 ----------
def ngay_16_thu_hep():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    cases = [("Phụ thuộc: biết B làm xác suất của A đổi", 0.4, 0.75, 0.2),
             ("Độc lập: hai vạch ngang bằng nhau", 0.4, 0.42, 0.42)]
    for ax, (title, pb, ab, anb) in zip(axes, cases):
        ax.add_patch(Rectangle((0, 0), pb, ab, fc=BLUE, alpha=0.75, ec=SURFACE, lw=3))
        ax.add_patch(Rectangle((0, ab), pb, 1 - ab, fc=BLUE, alpha=0.18, ec=SURFACE, lw=3))
        ax.add_patch(Rectangle((pb, 0), 1 - pb, anb, fc=ORANGE, alpha=0.75, ec=SURFACE, lw=3))
        ax.add_patch(Rectangle((pb, anb), 1 - pb, 1 - anb, fc=ORANGE, alpha=0.18, ec=SURFACE, lw=3))
        ax.text(pb / 2, ab / 2, f"A ∩ B\n{pb * ab:.3g}", ha="center", va="center", fontweight="bold")
        ax.text((1 + pb) / 2, anb / 2, f"A ∩ Bᶜ\n{(1 - pb) * anb:.3g}", ha="center", va="center", fontweight="bold")
        ax.text(pb / 2, (1 + ab) / 2, "Aᶜ ∩ B", ha="center", va="center")
        ax.text((1 + pb) / 2, (1 + anb) / 2, "Aᶜ ∩ Bᶜ", ha="center", va="center")
        ax.text(pb / 2, 1.02, f"P(B) = {pb:g}", ha="center", va="bottom")
        ax.text((1 + pb) / 2, 1.02, f"P(Bᶜ) = {1 - pb:g}", ha="center", va="bottom")
        ax.text(-0.02, ab, f"P(A | B)\n= {ab:g}", ha="right", va="center")
        ax.text(1.02, anb, f"P(A | Bᶜ)\n= {anb:g}", ha="left", va="center")
        ax.set(xlim=(-0.24, 1.27), ylim=(-0.12, 1.1))
        ax.text(0.5, -0.03, f"P(A) = tổng hai ô đậm = {pb * ab + (1 - pb) * anb:.2f}", ha="center", va="top", color=MUTED)
        ax.set_title(title)
        ax.set_aspect("equal")
        clean(ax)
    fig.suptitle("Hình vuông diện tích 1: bề rộng cột là P(B), chiều cao phần đậm là xác suất có điều kiện", fontsize=12.5)
    save(fig, 3, "ngay-16-thu-hep")


def ngay_16_luoi():
    # tỉ lệ bệnh 2%, độ nhạy 90%, độ đặc hiệu 95%
    tp, fn, fp, tn = 18, 2, 49, 931
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), width_ratios=[2.3, 1])
    ax = axes[0]
    labels = np.repeat([0, 1, 2, 3], [tp, fn, fp, tn])
    colors = np.array([BLUE, YELLOW, ORANGE, "#dedede"])[labels]
    x, y = np.arange(1000) // 25, 24 - np.arange(1000) % 25
    ax.scatter(x, y, c=colors, s=44, marker="o", linewidths=0)
    ax.set(xlim=(-1, 40), ylim=(-1, 25))
    ax.set_aspect("equal")
    ax.set_title("1000 người, mỗi chấm một người")
    clean(ax)
    names = [f"có bệnh, dương tính: {tp}", f"có bệnh, âm tính (bỏ sót): {fn}",
             f"khoẻ, dương tính (báo nhầm): {fp}", f"khoẻ, âm tính: {tn}"]
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=t)
                       for c, t in zip((BLUE, YELLOW, ORANGE, "#dedede"), names)],
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=10)
    ax = axes[1]
    c = np.repeat([BLUE, ORANGE], [tp, fp])
    i = np.arange(tp + fp)
    ax.scatter(i % 8, 8 - i // 8, c=c, s=110, linewidths=0)
    ax.set(xlim=(-1, 8), ylim=(-3.6, 9))
    ax.set_aspect("equal")
    ax.set_title("Chỉ giữ 67 người dương tính")
    ax.text(3.5, -1.2, "P(bệnh | dương tính)\n= 18 / 67 ≈ 0.27", ha="center", va="top", fontsize=12.5, fontweight="bold")
    clean(ax)
    fig.suptitle("Tỉ lệ bệnh 2%, độ nhạy 90%, độ đặc hiệu 95%: đa số ca dương tính vẫn là người khoẻ", fontsize=12.5)
    save(fig, 3, "ngay-16-luoi-1000-nguoi")


def ngay_16_ppv():
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    prev = np.logspace(-4, math.log10(0.5), 300)
    for spec, c in zip((0.90, 0.95, 0.99), (BLUE, ORANGE, AQUA)):
        ppv = 0.9 * prev / (0.9 * prev + (1 - spec) * (1 - prev))
        ax.plot(prev, ppv, color=c, label=f"độ đặc hiệu {spec:.0%}")
    p0 = 0.02
    v = 0.9 * p0 / (0.9 * p0 + 0.05 * (1 - p0))
    ax.plot(p0, v, "o", color=ORANGE)
    ax.annotate(f"ví dụ trong bài:\ntỉ lệ 2% → {v:.2f}", (p0, v), xytext=(0.032, 0.13), color=INK, fontsize=10)
    ax.set(xscale="log", ylim=(0, 1.02), xlabel="tỉ lệ bệnh trong nhóm được xét nghiệm (thang log)",
           ylabel="P(bệnh | dương tính)", title="Cùng một xét nghiệm (độ nhạy 90%), base rate quyết định độ tin cậy")
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 0.5], ["0.01%", "0.1%", "1%", "10%", "50%"])
    ax.legend(loc="upper left")
    save(fig, 3, "ngay-16-ppv-theo-ty-le")


# ---------- Ngày 17 ----------
def binom_pmf(n, p):
    return np.array([math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])


def poisson_pmf(lam, kmax):
    return np.array([math.exp(-lam) * lam ** k / math.factorial(k) for k in range(kmax + 1)])


def ngay_17_roi_rac():
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4))
    cases = [("Bernoulli(p = 0.3)", np.array([0.7, 0.3])),
             ("Nhị thức(n = 10, p = 0.3)", binom_pmf(10, 0.3)),
             ("Poisson(λ = 3)", poisson_pmf(3, 10))]
    for col, (name, pmf) in enumerate(cases):
        k = np.arange(len(pmf))
        ax = axes[0, col]
        ax.vlines(k, 0, pmf, color=BLUE, lw=3)
        ax.plot(k, pmf, "o", color=BLUE)
        ax.set(title=name, ylim=(0, pmf.max() * 1.15), xticks=k, xlim=(-0.8, len(pmf) - 0.2))
        ax = axes[1, col]
        cdf = np.cumsum(pmf)
        edges = np.r_[-0.8, k, len(pmf) - 0.2]
        ax.hlines(np.r_[0, cdf], edges[:-1], edges[1:], color=ORANGE, lw=2.2)
        ax.plot(k, cdf, "o", color=ORANGE, ms=6)
        ax.plot(k, np.r_[0, cdf[:-1]], "o", mfc=SURFACE, mec=ORANGE, ms=6)
        ax.set(ylim=(-0.04, 1.08), xticks=k, xlim=(-0.8, len(pmf) - 0.2), xlabel="k")
    axes[0, 0].set_ylabel("PMF: P(X = k)")
    axes[1, 0].set_ylabel("CDF: P(X ≤ k)")
    fig.suptitle("Phân phối rời rạc: độ cao cột PMF là xác suất, bước nhảy của CDF bằng đúng độ cao đó", fontsize=12.5)
    save(fig, 3, "ngay-17-roi-rac")


def ngay_17_lien_tuc():
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4))
    xs = [np.linspace(-1, 5, 1201), np.linspace(-0.5, 5, 1201), np.linspace(-4, 4, 1201)]
    x0, x1, x2 = xs
    pdfs = [np.where((x0 >= 0) & (x0 <= 4), 0.25, 0.0), np.where(x1 >= 0, np.exp(-np.maximum(x1, 0)), 0.0), normal_pdf(x2)]
    cdfs = [np.clip(x0 / 4, 0, 1), np.where(x1 >= 0, 1 - np.exp(-np.maximum(x1, 0)), 0.0), normal_cdf(x2)]
    for col, (name, a, b) in enumerate([("Đều U(0, 4)", 1, 2), ("Mũ Exp(λ = 1)", 0.5, 1.5), ("Chuẩn N(0, 1)", -1, 1)]):
        x, f, F = xs[col], pdfs[col], cdfs[col]
        m = (x >= a) & (x <= b)
        area = np.interp(b, x, F) - np.interp(a, x, F)
        ax = axes[0, col]
        ax.plot(x, f, color=BLUE)
        ax.fill_between(x[m], f[m], color=BLUE, alpha=0.3)
        ax.text((a + b) / 2, f[m].min() * 0.45, f"{area:.3f}", ha="center", va="center", fontweight="bold")
        ax.set(title=name, ylim=(0, f.max() * 1.18))
        ax = axes[1, col]
        ax.plot(x, F, color=ORANGE)
        for q in (a, b):
            h = np.interp(q, x, F)
            ax.plot([q, q, x[0]], [0, h, h], color="#9a9a9a", ls="--", lw=1.1)
            ax.plot(q, h, "o", color=ORANGE, ms=6)
            ax.text(q + (x[-1] - x[0]) * 0.03, h - 0.04, f"{h:.3f}", fontsize=9.5, va="top")
        ax.set(ylim=(0, 1.08), xlabel="x", xlim=axes[0, col].get_xlim())
    axes[0, 0].set_ylabel("PDF: mật độ p(x)")
    axes[1, 0].set_ylabel("CDF: P(X ≤ x)")
    fig.suptitle("Phân phối liên tục: xác suất là diện tích dưới PDF, bằng hiệu hai giá trị CDF", fontsize=12.5)
    save(fig, 3, "ngay-17-lien-tuc")


def ngay_17_mat_do():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    for (a, b), c in zip(((0, 1), (0, 0.2)), (BLUE, ORANGE)):
        h = 1 / (b - a)
        ax.add_patch(Rectangle((a, 0), b - a, h, fc=c, alpha=0.4, ec=c, lw=2))
    ax.text(0.23, 4.5, "U(0, 0.2): cao 5, rộng 0.2\ndiện tích = 1", va="center")
    ax.text(0.62, 1.3, "U(0, 1): cao 1, rộng 1\ndiện tích = 1", ha="center", va="center")
    ax.set(xlim=(-0.05, 1.1), ylim=(0, 5.6), xlabel="x", ylabel="mật độ p(x)",
           title="Mật độ có thể lớn hơn 1, diện tích thì không")
    ax = axes[1]
    n, p = 40, 0.3
    k = np.arange(0, 26)
    ax.bar(k, binom_pmf(n, p)[:26], color=BLUE, alpha=0.45, width=0.9, label="PMF Nhị thức(40, 0.3)")
    x = np.linspace(0, 25, 400)
    ax.plot(x, normal_pdf(x, n * p, math.sqrt(n * p * (1 - p))), color=ORANGE, label="PDF N(12, 8.4)")
    ax.plot(np.arange(26), poisson_pmf(12, 25), "o", color=AQUA, ms=5, label="PMF Poisson(12)")
    ax.set(xlabel="k", ylabel="PMF, hoặc mật độ × bề rộng 1", ylim=(0, 0.19),
           title="n = 40, p = 0.3: Gauss khớp, Poisson chưa khớp")
    ax.legend(loc="upper right", fontsize=9.5)
    save(fig, 3, "ngay-17-mat-do-va-xap-xi")


# ---------- Ngày 18 ----------
def ngay_18_can_bang():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axes[0]
    x, p = np.array([0, 1, 2, 6]), np.array([0.3, 0.3, 0.2, 0.2])
    mu = float(x @ p)
    ax.bar(x, p, width=0.55, color=BLUE)
    for a, b in zip(x, p):
        ax.text(a, b + 0.008, f"{b:g}", ha="center")
    ax.axhline(0, color=INK, lw=2.5)
    ax.add_patch(Polygon([[mu, 0], [mu - 0.25, -0.05], [mu + 0.25, -0.05]], fc=ORANGE))
    ax.text(mu + 0.4, -0.035, f"E[X] = {mu:g}", va="center", fontweight="bold")
    ax.set(xlim=(-0.7, 6.7), ylim=(-0.07, 0.38), xlabel="x", ylabel="P(X = x)", title="Kỳ vọng là điểm cân bằng của khối xác suất")
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax = axes[1]
    x = np.linspace(-7, 7, 600)
    for s, c in zip((0.7, 1.5, 3), (BLUE, ORANGE, AQUA)):
        ax.plot(x, normal_pdf(x, 0, s), color=c, label=f"σ = {s:g}, phương sai = {s * s:g}")
    ax.axvline(0, color="#9a9a9a", ls="--", lw=1.2)
    ax.set(xlabel="x", ylabel="mật độ", ylim=(0, 0.62), title="Cùng kỳ vọng 0, khác phương sai")
    ax.legend(loc="upper right", fontsize=9.5)
    save(fig, 3, "ngay-18-can-bang")


def ngay_18_jensen():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    x = np.linspace(-0.4, 4.4, 300)
    ax = axes[0]
    f = lambda t: 0.5 * t ** 2 + 1
    ax.plot(x, f(x), color=BLUE, label="f(x) = x²/2 + 1 (lồi)")
    ax.plot([0, 4], [f(0), f(4)], "o-", color=ORANGE, label="dây cung nối hai giá trị của X")
    ax.plot([2, 2], [f(2), 5], color="#9a9a9a", ls="--", lw=1.4)
    ax.plot(2, 5, "D", color=ORANGE)
    ax.plot(2, f(2), "D", color=BLUE)
    ax.text(1.85, 5.15, "E[f(X)] = 5", ha="right", va="bottom", fontweight="bold")
    ax.text(2.15, f(2) - 0.1, "f(E[X]) = 3", va="top", fontweight="bold")
    ax.set(xlabel="x (X bằng 0 hoặc 4, xác suất 1/2)", ylabel="f(x)", ylim=(0, 11.5), title="Hàm lồi: E[f(X)] ≥ f(E[X])")
    ax.legend(loc="upper left", fontsize=9.5)
    ax = axes[1]
    x = np.linspace(0.25, 8.6, 300)
    ax.plot(x, np.log(x), color=BLUE, label="log x (lõm)")
    ax.plot([1, 8], [0, math.log(8)], "o-", color=ORANGE, label="dây cung nối hai giá trị của X")
    m, e = 4.5, math.log(8) / 2
    ax.plot([m, m], [e, math.log(m)], color="#9a9a9a", ls="--", lw=1.4)
    ax.plot(m, e, "D", color=ORANGE)
    ax.plot(m, math.log(m), "D", color=BLUE)
    ax.text(m + 0.2, e - 0.08, f"E[log X] = {e:.2f}", va="top", fontweight="bold")
    ax.text(m - 0.15, math.log(m) + 0.1, f"log E[X] = {math.log(m):.2f}", ha="right", va="bottom", fontweight="bold")
    ax.set(xlabel="x (X bằng 1 hoặc 8, xác suất 1/2)", ylabel="log x", ylim=(-1.4, 3.3), title="Hàm lõm: E[log X] ≤ log E[X]")
    ax.legend(loc="upper left", fontsize=9.5)
    save(fig, 3, "ngay-18-jensen")


def ngay_18_doi_bien():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.linspace(-3, 2, 700)
    y = np.linspace(0.001, 7.4, 1500)
    fy = normal_pdf(np.log(y)) / y
    bands = [(-1, -0.5, ORANGE), (0.5, 1, AQUA)]
    ax = axes[0]
    ax.plot(x, normal_pdf(x), color=BLUE)
    for a, b, c in bands:
        m = (x >= a) & (x <= b)
        ax.fill_between(x[m], normal_pdf(x[m]), color=c, alpha=0.6)
        ax.text((a + b) / 2, 0.12, "0.15", ha="center", fontweight="bold")
    ax.set(xlabel="x", ylabel="mật độ của X", ylim=(0, 0.7), title="X ~ N(0, 1)")
    ax = axes[1]
    ax.plot(x, np.exp(x), color=BLUE)
    for a, b, c in bands:
        for q in (a, b):
            ax.plot([q, q, -3], [0, math.exp(q), math.exp(q)], color=c, lw=1.2)
        ax.fill_between([a, b], 0, 0.12, color=c)
        ax.fill_between([-3, -2.85], math.exp(a), math.exp(b), color=c)
    ax.set(xlabel="x", ylabel="y = exp(x)", xlim=(-3, 2), ylim=(0, 5), title="Ánh xạ co hoặc giãn đoạn")
    ax = axes[2]
    ax.plot(y, fy, color=BLUE)
    for a, b, c in bands:
        m = (y >= math.exp(a)) & (y <= math.exp(b))
        ax.fill_between(y[m], fy[m], color=c, alpha=0.6)
    ax.annotate("0.15", (0.48, 0.3), xytext=(1.0, 0.6), fontweight="bold", arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.annotate("0.15", (2.15, 0.08), xytext=(2.7, 0.27), fontweight="bold", arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set(xlabel="y", ylabel="mật độ của Y", xlim=(0, 6), ylim=(0, 0.7), title="Y = exp(X): log-chuẩn")
    fig.suptitle("Đổi biến giữ nguyên xác suất (diện tích cùng màu bằng nhau), không giữ nguyên mật độ", fontsize=12.5)
    save(fig, 3, "ngay-18-doi-bien")


def ngay_18_khoi_tao():
    rng = np.random.default_rng(18)
    n, layers = 512, 20
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    for c_var, c, note in ((1, BLUE, "nhỏ dần"), (2, ORANGE, "giữ ổn định (He)"), (4, AQUA, "bùng nổ")):
        h = rng.standard_normal((200, n))
        out = []
        for _ in range(layers):
            z = h @ (rng.standard_normal((n, n)) * math.sqrt(c_var / n))
            out.append((z ** 2).mean())
            h = np.maximum(z, 0)
        ax.plot(np.arange(1, layers + 1), out, "o-", ms=5, color=c, label=f"Var(w) = {c_var}/n: {note}")
    ax.set(yscale="log", xlabel="lớp thứ", ylabel="E[z²] trung bình (thang log)", xticks=np.arange(1, 21, 2),
           title="Mô phỏng mạng ReLU 20 lớp, n = 512, đầu vào N(0, 1)")
    ax.legend(loc="upper left", fontsize=10)
    ax.set_ylim(1e-7, 1e10)
    save(fig, 3, "ngay-18-khoi-tao")


# ---------- Ngày 19 ----------
def gauss2(gx, gy, mu, cov):
    d = np.stack([gx - mu[0], gy - mu[1]], -1)
    q = np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d)
    return np.exp(-q / 2) / (2 * math.pi * math.sqrt(np.linalg.det(cov))), np.sqrt(q)


def ngay_19_duong_muc():
    covs = [("Σ = I: đường tròn", [[1, 0], [0, 1]]), ("Phương sai khác nhau", [[2.5, 0], [0, 0.6]]),
            ("Tương quan dương ρ = 0.8", [[1.5, 1.2], [1.2, 1.5]]), ("Tương quan âm ρ = −0.6", [[2, -0.849], [-0.849, 1]])]
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.1))
    g = np.linspace(-4, 4, 300)
    gx, gy = np.meshgrid(g, g)
    for ax, (title, cov) in zip(axes, covs):
        cov = np.array(cov, float)
        pdf, dist = gauss2(gx, gy, (0, 0), cov)
        ax.contourf(gx, gy, pdf / pdf.max(), levels=np.linspace(0.02, 1, 12), cmap=SEQ, alpha=0.6)
        ax.contour(gx, gy, dist, levels=[1, 2], colors=INK, linewidths=1, linestyles=["-", "--"])
        lam, vec = np.linalg.eigh(cov)
        for i, c in ((1, ORANGE), (0, AQUA)):
            v = vec[:, i] * (1 if vec[np.argmax(np.abs(vec[:, i])), i] > 0 else -1)
            arrow(ax, (0, 0), tuple(v * math.sqrt(lam[i])), color=c)
        plane(ax, 4)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"Σ = [[{cov[0, 0]:g}, {cov[0, 1]:.2g}], [{cov[1, 0]:.2g}, {cov[1, 1]:g}]]\n"
                      f"trị riêng: {lam[1]:.2f} và {lam[0]:.2f}", fontsize=10)
    fig.legend(handles=[Line2D([], [], color=ORANGE, lw=3, label="√λ₁ · u₁ (trục dài)"),
                        Line2D([], [], color=AQUA, lw=3, label="√λ₂ · u₂ (trục ngắn)"),
                        Line2D([], [], color=INK, lw=1, label="Mahalanobis = 1"),
                        Line2D([], [], color=INK, lw=1, ls="--", label="Mahalanobis = 2")],
               loc="outside lower center", ncol=4, fontsize=10)
    fig.suptitle("Đường mức Gauss hai chiều là elip, trục theo vector riêng của Σ, bán trục tỉ lệ với căn trị riêng", fontsize=12.5)
    save(fig, 3, "ngay-19-duong-muc-gauss")


def ngay_19_bien_dieu_kien():
    rho, x0 = 0.8, 1.5
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.4), width_ratios=[2.4, 1.3], height_ratios=[1, 2.4])
    axes[0, 1].axis("off")
    g = np.linspace(-3.6, 3.6, 300)
    gx, gy = np.meshgrid(g, g)
    pdf, _ = gauss2(gx, gy, (0, 0), np.array([[1, rho], [rho, 1]]))
    ax = axes[1, 0]
    ax.contourf(gx, gy, pdf, levels=np.linspace(0.004, pdf.max(), 10), cmap=SEQ, alpha=0.8)
    ax.axvline(x0, color=ORANGE, lw=2.2)
    ax.plot(g, rho * g, color=INK, ls="--", lw=1.3)
    ax.annotate("E[Y | X = x] = 0.8x", (-2.4, -1.92), xytext=(-3.4, 1.2), fontsize=10,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.text(x0 + 0.1, -3.3, "x = 1.5", fontsize=10)
    ax.set(xlabel="x", ylabel="y", xlim=(-3.6, 3.6), ylim=(-3.6, 3.6))
    ax.set_title("Mật độ đồng thời p(x, y), ρ = 0.8", fontsize=11)
    ax = axes[0, 0]
    ax.plot(g, normal_pdf(g), color=BLUE)
    ax.fill_between(g, normal_pdf(g), color=BLUE, alpha=0.2)
    ax.set(xlim=(-3.6, 3.6), ylim=(0, 0.45))
    ax.set_title("Phân phối biên p(x): cộng dồn theo y", fontsize=11)
    ax = axes[1, 1]
    ax.plot(normal_pdf(g), g, color=BLUE, label="biên p(y): N(0, 1)")
    ax.fill_betweenx(g, normal_pdf(g), color=BLUE, alpha=0.2)
    s = math.sqrt(1 - rho ** 2)
    ax.plot(normal_pdf(g, rho * x0, s), g, color=ORANGE, label="p(y | x = 1.5):\nN(1.2, 0.36)")
    ax.fill_betweenx(g, normal_pdf(g, rho * x0, s), color=ORANGE, alpha=0.2)
    ax.set(ylim=(-3.6, 3.6), xlim=(0, 0.75), xlabel="mật độ")
    ax.set_title("Hai phân phối của y", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    save(fig, 3, "ngay-19-bien-va-dieu-kien")


def ngay_19_tuong_quan():
    rng = np.random.default_rng(19)
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.3))
    x, e = rng.standard_normal((2, 2000))
    u = rng.uniform(-2, 2, 2000)
    data = [("Tương quan dương", x, 0.9 * x + math.sqrt(0.19) * e), ("Tương quan âm yếu", x, -0.4 * x + math.sqrt(0.84) * e),
            ("Độc lập", x, e), ("Phụ thuộc, ρ lý thuyết = 0", u, u ** 2 - 4 / 3 + 0.15 * e)]
    for ax, (t, a, b) in zip(axes, data):
        ax.scatter(a, b, s=8, color=BLUE, alpha=0.35, linewidths=0)
        ax.set(xlim=(-4, 4), ylim=(-4, 4), xlabel="x")
        ax.set_aspect("equal")
        ax.set_title(f"{t}\nr trên mẫu = {np.corrcoef(a, b)[0, 1]:.2f}", fontsize=11)
    axes[0].set_ylabel("y")
    fig.suptitle("Tương quan chỉ đo quan hệ tuyến tính (dữ liệu mô phỏng, 2000 điểm mỗi hình)", fontsize=12.5)
    save(fig, 3, "ngay-19-tuong-quan")


def ngay_19_mahalanobis():
    rng = np.random.default_rng(190)
    cov = np.array([[1, 0.9], [0.9, 1]])
    pts = rng.multivariate_normal([0, 0], cov, 400)
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    ax.scatter(*pts.T, s=14, color=NEUTRAL, linewidths=0, label="dữ liệu mô phỏng")
    g = np.linspace(-4, 4, 300)
    gx, gy = np.meshgrid(g, g)
    _, d = gauss2(gx, gy, (0, 0), cov)
    cs = ax.contour(gx, gy, d, levels=[1, 2, 3], colors="#8a8a8a", linewidths=1.2)
    ax.clabel(cs, fmt=lambda v: f"d = {v:g}", fontsize=9, colors=INK)
    ax.add_patch(Circle((0, 0), 2 * math.sqrt(2) * 0.75, fill=False, ec=MUTED, ls=":", lw=1.5, label="cùng khoảng cách Euclid 2.12"))
    for p, c, name, off in (((1.5, 1.5), BLUE, "A", (10, -4)), ((1.5, -1.5), ORANGE, "B", (10, -4))):
        v = np.array(p)
        m = math.sqrt(v @ np.linalg.inv(cov) @ v)
        ax.plot(*p, "o", color=c, ms=11, label=f"{name}: Euclid {np.linalg.norm(v):.2f}, Mahalanobis {m:.2f}")
        ax.annotate(name, p, xytext=off, textcoords="offset points", fontsize=13, fontweight="bold")
    plane(ax, 4)
    ax.set_title("A và B cách tâm như nhau, chỉ B là bất thường")
    ax.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor=SURFACE, edgecolor=GRID, framealpha=0.95)
    save(fig, 3, "ngay-19-mahalanobis")


# ---------- Ngày 20 ----------
def ngay_20_lln():
    rng = np.random.default_rng(20)
    n = np.arange(1, 5001)
    p = 0.3
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    se = np.sqrt(p * (1 - p) / n)
    ax.fill_between(n, p - 2 * se, p + 2 * se, color=NEUTRAL, alpha=0.6, label="0.3 ± 2 sai số chuẩn")
    for i, c in enumerate((BLUE, ORANGE, AQUA, YELLOW)):
        ax.plot(n, np.cumsum(rng.random(n.size) < p) / n, color=c, lw=1.6, label=f"lần chạy {i + 1}")
    ax.axhline(p, color=INK, ls="--", lw=1.2, label="kỳ vọng 0.3")
    ax.set(xscale="log", xlim=(1, 5000), ylim=(0, 1), xlabel="số mẫu n (thang log)", ylabel="trung bình mẫu",
           title="Luật số lớn: trung bình mẫu Bernoulli(0.3) dồn về 0.3 (mô phỏng)")
    ax.legend(loc="upper right", ncol=2, fontsize=9.5)
    save(fig, 3, "ngay-20-luat-so-lon")


def ngay_20_clt():
    rng = np.random.default_rng(201)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    x = np.linspace(-4, 5, 400)
    for ax, n in zip(axes, (1, 5, 30, 200)):
        means = rng.exponential(1, (40000, n)).mean(1)
        ax.hist((means - 1) * math.sqrt(n), bins=np.linspace(-4, 5, 61), density=True, color=BLUE, alpha=0.5, label="trung bình mẫu đã chuẩn hoá")
        ax.plot(x, normal_pdf(x), color=ORANGE, label="mật độ N(0, 1)")
        ax.set(title=f"n = {n}", xlabel="z = √n (X̄ − μ) / σ", xlim=(-4, 5))
        ax.text(4.9, 0.86, f"độ bất đối xứng: 2/√n = {2 / math.sqrt(n):.2f}", fontsize=9.5, color=MUTED, ha="right")
    axes[0].set_ylabel("mật độ")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2)
    fig.suptitle("CLT từ phân phối mũ rất lệch: n tăng, histogram khớp dần với Gauss (mô phỏng, 40000 lần lặp)", fontsize=12.5)
    save(fig, 3, "ngay-20-clt")


def ngay_20_chebyshev():
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    k = np.linspace(1, 5, 300)
    ax.plot(k, 1 / k ** 2, color=BLUE, label="chặn trên Chebyshev 1/k²")
    ax.plot(k, np.exp(-(1 + k)), color=ORANGE, label="xác suất thật với Exp(1)")
    ax.plot(k, 2 * (1 - normal_cdf(k)), color=AQUA, label="xác suất thật với Gauss")
    ax.set(yscale="log", ylim=(1e-6, 1.5), xlabel="k (số độ lệch chuẩn)", ylabel="P(|X − μ| ≥ kσ), thang log",
           title="Chebyshev đúng với mọi phân phối có phương sai hữu hạn, nên lỏng")
    ax.legend(loc="lower left")
    save(fig, 3, "ngay-20-chebyshev")


def ngay_20_monte_carlo():
    rng = np.random.default_rng(202)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), width_ratios=[1, 1.35])
    ax = axes[0]
    pts = rng.random((1500, 2))
    inside = (pts ** 2).sum(1) <= 1
    ax.scatter(*pts[inside].T, s=9, color=BLUE, linewidths=0, label=f"trong: {inside.sum()}")
    ax.scatter(*pts[~inside].T, s=9, color=ORANGE, linewidths=0, label=f"ngoài: {(~inside).sum()}")
    t = np.linspace(0, math.pi / 2, 100)
    ax.plot(np.cos(t), np.sin(t), color=INK, lw=1.5)
    ax.set(xlim=(0, 1), ylim=(0, 1), title=f"π ≈ 4 × {inside.sum()}/1500 = {4 * inside.mean():.3f}")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, markerscale=2)
    ax = axes[1]
    ns = np.unique(np.logspace(1, 5, 13).astype(int))
    hits = np.array([rng.binomial(n, math.pi / 4, 2000) / n * 4 for n in ns])
    rmse = np.sqrt(((hits - math.pi) ** 2).mean(1))
    sigma = 4 * math.sqrt(math.pi / 4 * (1 - math.pi / 4))
    ax.plot(ns, sigma / np.sqrt(ns), color=ORANGE, label="lý thuyết: 1.64 / √n")
    ax.plot(ns, rmse, "o", color=BLUE, label="RMSE mô phỏng (2000 lần lặp)")
    ax.set(xscale="log", yscale="log", xlabel="số mẫu n (thang log)", ylabel="sai số RMSE (thang log)",
           title="Số mẫu gấp 100 lần, sai số giảm 10 lần")
    ax.legend(loc="upper right")
    fig.suptitle("Monte Carlo ước lượng π từ điểm ngẫu nhiên trong hình vuông đơn vị (mô phỏng)", fontsize=12.5)
    save(fig, 3, "ngay-20-monte-carlo")


# ---------- Ngày 21 ----------
def ngay_21_entropy():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    p = np.linspace(0.005, 1, 500)
    ax = axes[0]
    ax.plot(p, -np.log2(p), color=BLUE)
    for q in (0.5, 0.25, 0.125):
        ax.plot(q, -math.log2(q), "o", color=BLUE)
        ax.annotate(f"p = {q:g} → {-math.log2(q):.0f} bit", (q, -math.log2(q)), xytext=(8, 5), textcoords="offset points")
    ax.set(xlabel="xác suất p của kết quả đã xảy ra", ylabel="lượng tin −log₂ p (bit)", ylim=(0, 7.6),
           title="Càng hiếm, càng bất ngờ")
    ax = axes[1]
    p = np.linspace(1e-6, 1 - 1e-6, 500)
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    ax.plot(p, h, color=BLUE)
    ax.fill_between(p, h, color=BLUE, alpha=0.12)
    ax.plot(0.5, 1, "o", color=BLUE)
    ax.annotate("cực đại 1 bit tại p = 0.5", (0.5, 1), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.plot(0.9, 0.469, "o", color=BLUE)
    ax.annotate("p = 0.9: 0.469 bit", (0.9, 0.469), xytext=(-10, -4), textcoords="offset points", ha="right")
    ax.set(xlabel="p = P(X = 1)", ylabel="entropy H(X) (bit)", ylim=(0, 1.15), title="Entropy của Bernoulli(p)")
    save(fig, 3, "ngay-21-entropy")


def ngay_21_kl():
    x = np.linspace(-12, 12, 2401)
    dx = x[1] - x[0]
    p = 0.5 * normal_pdf(x, -2, 0.6) + 0.5 * normal_pdf(x, 2, 0.6)
    lp = np.log(p)

    def lq(m, s):
        return -0.5 * ((x - m) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))

    best = {}
    for m in np.linspace(0, 3, 61):
        for s in np.linspace(0.4, 3, 131):
            q = lq(m, s)
            fwd = float((p * (lp - q)).sum() * dx)
            rev = float((np.exp(q) * (q - lp)).sum() * dx)
            for key, val in (("fwd", fwd), ("rev", rev)):
                if key not in best or val < best[key][0]:
                    best[key] = (val, m, s, fwd, rev)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, key, title in ((axes[0], "fwd", "Tối thiểu KL(P ‖ Q): Q phủ cả hai đỉnh"),
                           (axes[1], "rev", "Tối thiểu KL(Q ‖ P): Q bám một đỉnh")):
        _, m, s, fwd, rev = best[key]
        ax.plot(x, p, color=BLUE, label="P (hỗn hợp hai Gauss)")
        ax.fill_between(x, p, color=BLUE, alpha=0.15)
        ax.plot(x, np.exp(lq(m, s)), color=ORANGE, label=f"Q tốt nhất: μ = {m:.2f}, σ = {s:.2f}")
        ax.text(-5.8, 0.57, f"KL(P‖Q) = {fwd:.2f} nat\nKL(Q‖P) = {rev:.2f} nat", va="center")
        ax.set(xlim=(-6, 6), ylim=(0, 0.92), xlabel="x", title=title)
        ax.legend(loc="upper left", fontsize=10)
    axes[0].set_ylabel("mật độ")
    save(fig, 3, "ngay-21-kl-khong-doi-xung")


def ngay_21_cross_entropy():
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    q = np.linspace(0.005, 0.995, 500)
    ax = axes[0]
    ax.plot(q, -np.log(q), color=BLUE, label="nhãn y = 1: −log q")
    ax.plot(q, -np.log(1 - q), color=ORANGE, label="nhãn y = 0: −log(1 − q)")
    ax.plot(0.5, math.log(2), "o", color=INK, ms=6)
    ax.annotate("đoán 0.5: 0.693 nat", (0.5, math.log(2)), xytext=(0, -20), textcoords="offset points", ha="center")
    ax.plot(0.01, -math.log(0.01), "o", color=BLUE)
    ax.annotate("sai mà rất tự tin:\nq = 0.01 → 4.61 nat", (0.01, 4.605), xytext=(12, -22), textcoords="offset points")
    ax.set(xlabel="q = xác suất mô hình gán cho lớp 1", ylabel="mất mát (nat)", ylim=(0, 6.6), title="Binary cross-entropy phạt nặng khi tự tin sai")
    ax.legend(loc="upper center", ncol=2, fontsize=9.5)
    ax = axes[1]
    z = np.array([3.0, 2.0, 1.0, 0.0])
    width = 0.27
    for i, (T, c) in enumerate(zip((0.5, 1, 3), (BLUE, ORANGE, AQUA))):
        s = np.exp(z / T) / np.exp(z / T).sum()
        ent = float(-(s * np.log(s)).sum())
        ax.bar(np.arange(4) + (i - 1) * width, s, width=width * 0.94, color=c, label=f"T = {T:g}, entropy {ent:.2f} nat")
    ax.set_xticks(range(4), [f"lớp {i + 1}\nlogit {v:g}" for i, v in enumerate(z)])
    ax.set(ylabel="xác suất softmax", ylim=(0, 1), title="Nhiệt độ T chỉnh độ nhọn của softmax")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, 3, "ngay-21-cross-entropy-softmax")


ALL = [ngay_15_venn, ngay_15_hai_xuc_xac, ngay_15_su_kien_hiem, ngay_16_thu_hep, ngay_16_luoi, ngay_16_ppv,
       ngay_17_roi_rac, ngay_17_lien_tuc, ngay_17_mat_do, ngay_18_can_bang, ngay_18_jensen, ngay_18_doi_bien,
       ngay_18_khoi_tao, ngay_19_duong_muc, ngay_19_bien_dieu_kien, ngay_19_tuong_quan, ngay_19_mahalanobis,
       ngay_20_lln, ngay_20_clt, ngay_20_chebyshev, ngay_20_monte_carlo, ngay_21_entropy, ngay_21_kl,
       ngay_21_cross_entropy]

if __name__ == "__main__":
    for draw in ALL:
        draw()
