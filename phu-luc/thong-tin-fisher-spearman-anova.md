# Phụ lục: Thông tin Fisher, tương quan hạng và ANOVA

> **Học xong bài này bạn làm được:** tính sai số chuẩn của MLE từ độ cong của log-likelihood, chọn giữa Pearson và Spearman, so sánh trung bình của nhiều nhóm bằng một kiểm định.
>
> **Cần học trước:** [Ngày 12](../tuan-2-giai-tich/ngay-12-jacobian-hessian.md) (Hessian), [Ngày 19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md) (tương quan), [Ngày 23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md) (MLE), [Ngày 25](../tuan-4-thong-ke-toi-uu/ngay-25-kiem-dinh-gia-thuyet.md) (kiểm định).

## 1. Trực giác

MLE là đỉnh của log-likelihood. Đỉnh nhọn nghĩa là lệch một chút đã kém hẳn, nên ta biết khá chắc tham số nằm đâu. Đỉnh tù nghĩa là nhiều giá trị giải thích dữ liệu tốt gần như nhau. **Thông tin Fisher** đo độ nhọn đó.

![Log-likelihood Bernoulli với n bằng 10 và 100, cùng hai mặt likelihood 3D của Gauss: nhiều dữ liệu thì đỉnh nhọn hơn hẳn](../figures/phu-luc/thong-ke-fisher-3d.png)

Hai phần sau bổ sung công cụ hay gặp khi khám phá dữ liệu: tương quan hạng và so sánh nhiều nhóm.

## 2. Khái niệm

### 2.1. Thông tin Fisher

**Score** là $s(\theta) = \frac{\partial}{\partial\theta}\log p(X; \theta)$. Với các điều kiện chính quy (được đổi thứ tự đạo hàm và tích phân, giá của $p$ không phụ thuộc $\theta$), $\mathbb{E}[s] = 0$ và:

```math
I(\theta) = \mathrm{Var}(s(\theta)) = -\mathbb{E}\left[\frac{\partial^2}{\partial\theta^2}\log p(X; \theta)\right]
```

$n$ mẫu độc lập cùng phân phối cho thông tin $nI(\theta)$.

**Chặn Cramér–Rao.** Mọi ước lượng không chệch $\hat{\theta}$ đều có:

```math
\mathrm{Var}(\hat{\theta}) \ge \frac{1}{nI(\theta)}
```

**MLE.** Khi $n$ lớn và mô hình đúng, MLE xấp xỉ $\mathcal{N}(\theta, 1/(nI(\theta)))$, tức là đạt chặn này trong giới hạn.

| Mô hình | $I(\theta)$ mỗi mẫu | Sai số chuẩn |
|---|---|---|
| Bernoulli $p$ | $1/(p(1 - p))$ | $\sqrt{p(1 - p)/n}$ |
| Gauss, $\mu$ (biết $\sigma$) | $1/\sigma^2$ | $\sigma/\sqrt{n}$ |
| Poisson $\lambda$ | $1/\lambda$ | $\sqrt{\lambda/n}$ |

Với nhiều tham số, $\mathbf{I}(\boldsymbol{\theta})$ là ma trận và là độ cong của KL: $\mathrm{KL}(p_{\boldsymbol{\theta}} \Vert p_{\boldsymbol{\theta} + \boldsymbol{\delta}}) \approx \frac{1}{2}\boldsymbol{\delta}^\top\mathbf{I}(\boldsymbol{\theta})\boldsymbol{\delta}$. Natural gradient dùng ma trận này để đo độ dài bước đi.

### 2.2. Tương quan Spearman

Pearson đo quan hệ **tuyến tính**. Spearman là Pearson tính trên **hạng**, nên đo quan hệ **đơn điệu**. Khi không có giá trị trùng, với $d_i$ là hiệu hai hạng:

```math
\rho_S = 1 - \frac{6\sum_i d_i^2}{n(n^2 - 1)}
```

![Ba đám mây điểm: quan hệ mũ có Spearman bằng 1 dù Pearson chỉ 0.74; một ngoại lai kéo Pearson lên 0.78; parabol cho cả hai bằng 0](../figures/phu-luc/thong-ke-spearman.png)

Hạng không đổi qua mọi phép biến đổi tăng ngặt, nên lấy log hay không thì Spearman vẫn vậy. Hình phải nhắc lại: cả hai bằng 0 vẫn chưa phải là độc lập.

### 2.3. ANOVA một yếu tố

So trung bình của $k$ nhóm, tổng $n$ mẫu. $H_0$: mọi trung bình bằng nhau. Tổng bình phương tách thành hai phần:

```math
\sum_{g}\sum_{i} (x_{gi} - \bar{x})^2 = \underbrace{\sum_g n_g(\bar{x}_ g - \bar{x})^2}_{SS_B} + \underbrace{\sum_g\sum_i (x_{gi} - \bar{x}_ g)^2}_{SS_W}
```

```math
F = \frac{SS_B/(k - 1)}{SS_W/(n - k)}
```

$SS_B$ là phần giữa các nhóm, $SS_W$ là phần trong nhóm. $F$ lớn nghĩa là các nhóm cách nhau xa so với độ rộng của chúng. Nếu mẫu độc lập, mỗi nhóm chuẩn và cùng phương sai thì dưới $H_0$, $F$ có phân phối $F_{k-1, n-k}$. Khi nghi ngờ giả định chuẩn, có thể xáo nhãn nhóm để tính p-value.

![Bên trái: ba nhóm mô phỏng với trung bình khác nhau. Bên phải: F quan sát 19.77 nằm xa ngoài phân phối F khi xáo nhãn](../figures/phu-luc/thong-ke-anova.png)

**Vì sao không làm nhiều t-test?** Với 5 nhóm có 10 cặp. Nếu các kiểm định độc lập ở mức 0.05, xác suất có ít nhất một báo động giả là $1 - 0.95^{10} \approx 0.40$. ANOVA hỏi một câu duy nhất. Khi bác bỏ $H_0$ mới so từng cặp, kèm hiệu chỉnh đa kiểm định.

## 3. Ví dụ tính tay

**Ví dụ 1 (Fisher).** Bernoulli: $\log p = x\ln p + (1 - x)\ln(1 - p)$. Đạo hàm bậc hai: $-x/p^2 - (1 - x)/(1 - p)^2$. Lấy kỳ vọng rồi đổi dấu: $1/p + 1/(1 - p) = 1/(p(1 - p))$. Với $p = 0.3$, $n = 100$: sai số chuẩn $\sqrt{0.21/100} \approx 0.0458$.

**Ví dụ 2 (Spearman).** $x = (1, 2, 3, 4, 5)$, $y = (1, 4, 2, 8, 100)$. Hạng của $y$: $(1, 3, 2, 4, 5)$. $\sum d_i^2 = 0 + 1 + 1 + 0 + 0 = 2$, nên $\rho_S = 1 - 12/120 = 0.9$.

**Ví dụ 3 (ANOVA).** Ba nhóm $(1, 2, 3)$, $(2, 3, 4)$, $(6, 7, 8)$. Trung bình 2, 3, 7, trung bình chung 4.

- $SS_B = 3(4 + 1 + 9) = 42$, $SS_W = 2 + 2 + 2 = 6$.
- $F = (42/2)/(6/6) = 21$.
- Tỉ lệ biến thiên giải thích được: $\eta^2 = 42/48 = 0.875$.

## 4. Ứng dụng trong ML và Data Mining

- **Chọn đặc trưng.** Điểm F giữa một cột số và nhãn lớp chính là ANOVA. Cột phân loại thì dùng χ² ([phụ lục biến đổi](bien-doi-du-lieu-va-phan-phoi.md)).
- **Khám phá dữ liệu.** Tính cả Pearson và Spearman. Lệch nhau nhiều là dấu hiệu quan hệ cong hoặc có ngoại lai.
- **Hồi quy logistic.** Sai số chuẩn của hệ số lấy từ nghịch đảo của ma trận thông tin $\mathbf{X}^\top\mathbf{S}\mathbf{X}$ với $S_{ii} = \hat{p}_ i(1 - \hat{p}_ i)$.
- **Học liên tục.** Elastic weight consolidation dùng thông tin Fisher để biết trọng số nào quan trọng với tác vụ cũ.

## 5. Code NumPy

```python
import numpy as np
rng = np.random.default_rng(0)

p, n = 0.3, 100
phat = rng.binomial(n, p, 100000) / n
print(f"sd của MLE: mô phỏng {phat.std():.4f}, Fisher {np.sqrt(p * (1 - p) / n):.4f}")

def rank(v):                                   # hạng trung bình khi có giá trị trùng
    return np.array([(v < a).sum() + ((v == a).sum() + 1) / 2 for a in v])
def corr(a, b):
    return round(float(np.corrcoef(a, b)[0, 1]), 3)
x, y = np.arange(1, 6), np.array([1, 4, 2, 8, 100])
print("Pearson:", corr(x, y), " Spearman:", corr(rank(x), rank(y)), " sau log:", corr(rank(x), rank(np.log(y))))

def anova(groups):
    a = np.concatenate(groups)
    ssb = sum(len(g) * (g.mean() - a.mean())**2 for g in groups)
    ssw = sum(((g - g.mean())**2).sum() for g in groups)
    k = len(groups)
    return ssb, ssw, ssb / (k - 1) / (ssw / (len(a) - k))
G = [np.array([1., 2, 3]), np.array([2., 3, 4]), np.array([6., 7, 8])]
ssb, ssw, F = anova(G)
print(f"SSB = {ssb:.0f}, SSW = {ssw:.0f}, F = {F:.0f}, eta^2 = {ssb / (ssb + ssw):.3f}")
a = np.concatenate(G)
null = np.array([anova(np.split(rng.permutation(a), 3))[2] for _ in range(20000)])
print(f"p-value khi xáo nhãn: {(1 + (null >= F - 1e-9).sum()) / 20001:.3f}")

# Tỉ lệ báo động giả khi 5 nhóm thật ra giống nhau
X = rng.normal(size=(4000, 5, 20))
m, v = X.mean(2), X.var(2, ddof=1)
i, j = np.triu_indices(5, 1)
t = np.abs(m[:, i] - m[:, j]) / np.sqrt((v[:, i] + v[:, j]) / 20)
print(f"10 t-test ở mức 5%: có ít nhất một báo động giả trong {(t > 2.024).any(1).mean():.0%} lần")
```

```text
sd của MLE: mô phỏng 0.0458, Fisher 0.0458
Pearson: 0.741  Spearman: 0.9  sau log: 0.9
SSB = 42, SSW = 6, F = 21, eta^2 = 0.875
p-value khi xáo nhãn: 0.018
10 t-test ở mức 5%: có ít nhất một báo động giả trong 27% lần
```

Con số cuối nhỏ hơn 40% vì mười cặp dùng chung dữ liệu nên không độc lập, nhưng vẫn cao hơn 5% rất nhiều. Ngưỡng 2.024 là phân vị 97.5% của phân phối t với 38 bậc tự do.

## 6. Lỗi thường gặp

- Áp chặn Cramér–Rao cho ước lượng chệch. Ước lượng chệch có thể có phương sai nhỏ hơn, ridge là ví dụ.
- Dùng công thức Fisher cho phân phối đều trên $[0, \theta]$: giá phụ thuộc $\theta$ nên điều kiện chính quy không thoả.
- Dùng công thức $1 - 6\sum d_i^2/(n(n^2 - 1))$ khi có nhiều giá trị trùng. Hãy tính Pearson trên hạng trung bình.
- Kết luận từ ANOVA rằng *mọi* nhóm khác nhau. Bác bỏ $H_0$ chỉ nói có ít nhất một nhóm khác.
- Báo cáo p-value mà không báo cáo độ lớn hiệu ứng như $\eta^2$. Mẫu lớn thì khác biệt vô nghĩa cũng có p nhỏ.

## 7. Bài tập

**Bài 1.** Tính thông tin Fisher của Poisson $\lambda$.

<details>
<summary>Lời giải</summary>

$\log p = x\ln\lambda - \lambda - \ln x!$, đạo hàm bậc hai $-x/\lambda^2$. Vì $\mathbb{E}[X] = \lambda$ nên $I = 1/\lambda$.

</details>

**Bài 2.** Với $\sigma = 2$, cần bao nhiêu mẫu để sai số chuẩn của ước lượng $\mu$ bằng 0.1?

<details>
<summary>Lời giải</summary>

$2/\sqrt{n} = 0.1$ nên $n = 400$. Không ước lượng không chệch nào cần ít mẫu hơn, theo Cramér–Rao.

</details>

**Bài 3.** $y = x^3$ với $x$ gồm các giá trị khác nhau. Spearman bằng bao nhiêu?

<details>
<summary>Lời giải</summary>

Bằng 1, vì $x^3$ tăng ngặt nên hạng của $y$ trùng hạng của $x$.

</details>

**Bài 4.** Hai nhóm $(1, 3)$ và $(4, 6)$. Tính $F$ và so với bình phương của thống kê t (phương sai gộp).

<details>
<summary>Lời giải</summary>

Trung bình 2 và 5, chung 3.5. $SS_B = 2(2.25 + 2.25) = 9$, $SS_W = 2 + 2 = 4$, $F = 9/(4/2) = 4.5$. Phương sai gộp là 2, $t = 3/\sqrt{2(1/2 + 1/2)} = 3/\sqrt{2}$, $t^2 = 4.5$. Với hai nhóm, $F = t^2$.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| Thông tin Fisher | $-\mathbb{E}[\partial^2\log p/\partial\theta^2]$ | điều kiện chính quy |
| Cramér–Rao | $\mathrm{Var}(\hat{\theta}) \ge 1/(nI(\theta))$ | $\hat{\theta}$ không chệch |
| Spearman | $1 - 6\sum_i d_i^2/(n(n^2 - 1))$ | không có giá trị trùng |
| ANOVA | $F = (SS_B/(k - 1))/(SS_W/(n - k))$ | độc lập, chuẩn, cùng phương sai |

## 9. Đọc thêm

- [AoS](https://doi.org/10.1007/978-0-387-21736-9): thông tin Fisher và tính chất của MLE.
- [PML](https://probml.github.io/pml-book/book1.html): ma trận thông tin Fisher.
- [ISL](https://www.statlearning.com/): thống kê F và đa kiểm định.

---

[Lộ trình](../lo-trinh.md) · [Bảng công thức](bang-cong-thuc.md) · Liên quan: [Ngày 23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md), [Ngày 25](../tuan-4-thong-ke-toi-uu/ngay-25-kiem-dinh-gia-thuyet.md)
