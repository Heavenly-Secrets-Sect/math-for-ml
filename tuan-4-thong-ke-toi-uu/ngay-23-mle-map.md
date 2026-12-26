# Ngày 23: Ước lượng hợp lý cực đại và MAP

> **Học xong bài này bạn sẽ:** tự dẫn ra được ước lượng hợp lý cực đại cho Bernoulli và Gauss, giải thích được MSE, cross-entropy và L2 regularization từ đâu mà có.
>
> **Cần học trước:** ngày 16 (Bayes), ngày 17 (Bernoulli, Gauss), ngày 21 (cross-entropy), ngày 22 (ước lượng).

## 1. Trực giác

Một mô hình trả lời đúng 7 trong 10 câu hỏi. Xác suất đúng thật sự $p$ của nó là bao nhiêu?

Thử từng giá trị. Nếu $p = 0.1$, chuyện đúng 7 câu gần như không thể xảy ra. Nếu $p = 0.7$, chuyện đó khá bình thường. **Ước lượng hợp lý cực đại** (maximum likelihood estimation, MLE) chọn giá trị tham số làm cho dữ liệu đã thấy trở nên dễ xảy ra nhất.

![Đường likelihood của 7 lần đúng trong 10 lần có đỉnh tại 0.7, và log-likelihood nhọn dần khi n tăng từ 10 lên 1000](../figures/tuan-4/ngay-23-likelihood-bernoulli.png)

Hình phải cho thấy thêm một điều: vị trí đỉnh là câu trả lời, còn độ nhọn của đỉnh nói ta chắc chắn tới đâu.

Nếu trước khi xem dữ liệu ta đã có hiểu biết về $p$ (ví dụ mô hình cùng loại thường đúng khoảng một nửa), ta có thể đưa nó vào dưới dạng **prior**. Khi đó ta có ước lượng **MAP** (maximum a posteriori).

## 2. Khái niệm

### 2.1. Likelihood

Dữ liệu $\mathcal{D} = (x_1, \dots, x_n)$ i.i.d. từ phân phối $p(x \mid \theta)$. **Likelihood** là xác suất (hoặc mật độ) của dữ liệu, xem như hàm của $\theta$:

```math
L(\theta) = \prod_{i=1}^{n} p(x_i \mid \theta), \qquad
\ell(\theta) = \log L(\theta) = \sum_{i=1}^{n} \log p(x_i \mid \theta), \qquad
\hat{\theta}_{\mathrm{MLE}} = \arg\max_{\theta} \ell(\theta)
```

(Trong bài này $L$ và $\ell$ là likelihood và log-likelihood, không phải hàm mất mát.) Ta dùng log vì ba lý do: log tăng nên không đổi vị trí đỉnh, tích thành tổng nên dễ đạo hàm, và tích hàng nghìn số nhỏ hơn 1 sẽ tràn về 0 trên máy tính.

**Likelihood không phải phân phối xác suất của $\theta$.** Dữ liệu cố định, $\theta$ chạy, và diện tích dưới đường $L(\theta)$ nói chung khác 1.

### 2.2. MLE cho Bernoulli

Có $n$ lần thử, $k$ lần thành công:

```math
\ell(p) = k \log p + (n-k)\log(1-p), \qquad
\ell'(p) = \frac{k}{p} - \frac{n-k}{1-p} = 0 \;\Rightarrow\; \hat{p} = \frac{k}{n}
```

Đạo hàm bậc hai $-\frac{k}{p^2} - \frac{n-k}{(1-p)^2}$ âm, nên đó là cực đại. Trường hợp $k = 0$ hoặc $k = n$, cực đại nằm ở biên và công thức vẫn là $k/n$.

### 2.3. MLE cho Gauss

```math
\ell(\mu, \sigma^2) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{n}(x_i - \mu)^2
```

Đạo hàm theo $\mu$ rồi theo $\sigma^2$, cho bằng 0:

```math
\hat{\mu} = \bar{x}, \qquad \hat{\sigma}^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i - \bar{x})^2
```

![Mặt log-likelihood của Gauss theo mu và sigma nhìn nghiêng và nhìn từ trên, đỉnh là nghiệm MLE](../figures/tuan-4/ngay-23-mat-likelihood-gauss.png)

MLE của phương sai chia cho $n$, nên bị chệch (ngày 22). MLE không hứa hẹn tính không chệch. Với các điều kiện chính quy thông thường (mô hình đúng, tham số nhận diện được, nằm bên trong miền...), nó nhất quán và có phân phối gần chuẩn khi $n$ lớn.

### 2.4. Từ prior đến MAP

Coi $\theta$ là ngẫu nhiên với phân phối **prior** $p(\theta)$. Định lý Bayes cho **posterior**:

```math
p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\, p(\theta)}{p(\mathcal{D})} \propto p(\mathcal{D} \mid \theta)\, p(\theta),
\qquad
\hat{\theta}_{\mathrm{MAP}} = \arg\max_{\theta} \big[\ell(\theta) + \log p(\theta)\big]
```

Ký hiệu $\propto$ nghĩa là "tỉ lệ với". MAP là MLE cộng thêm một số hạng phạt $\log p(\theta)$. Prior phẳng thì MAP trùng MLE.

**Prior liên hợp** (conjugate prior) là prior cho posterior cùng họ với nó. Cặp hay dùng nhất là Beta và Bernoulli. Phân phối $\mathrm{Beta}(a, b)$ trên $(0,1)$ có mật độ tỉ lệ với $p^{a-1}(1-p)^{b-1}$. Nhân với likelihood $p^k(1-p)^{n-k}$, số mũ cộng lại:

```math
p \mid \mathcal{D} \sim \mathrm{Beta}(a + k,\; b + n - k)
```

```math
\hat{p}_{\mathrm{MAP}} = \frac{a + k - 1}{a + b + n - 2} \;\;(a + k > 1,\; b + n - k > 1),
\qquad
\mathbb{E}[p \mid \mathcal{D}] = \frac{a + k}{a + b + n}
```

Có thể đọc $a - 1$ và $b - 1$ như số lần thành công và thất bại "ảo" có sẵn trước khi xem dữ liệu. Cách đọc này dành cho MAP; với trung bình của posterior, số lần ảo là $a$ và $b$.

![Prior Beta(5,5), likelihood và posterior với 4, 20 và 200 lần thử, posterior tiến dần về likelihood](../figures/tuan-4/ngay-23-prior-likelihood-posterior.png)

MAP chỉ là một điểm của posterior. Bayes đầy đủ giữ lại cả đường tím.

## 3. Ví dụ tính tay

**Ví dụ 1: Bernoulli.** 7 đúng trên 10. MLE: $\hat{p} = 0.7$. Với prior $\mathrm{Beta}(2, 2)$, posterior là $\mathrm{Beta}(9, 5)$.

- MAP: $\frac{9 - 1}{9 + 5 - 2} = \frac{8}{12} \approx 0.667$.
- Trung bình posterior: $\frac{9}{14} \approx 0.643$.

Cả hai bị kéo từ 0.7 về phía tâm prior 0.5.

**Ví dụ 2: Gauss.** Dữ liệu 2, 4, 6. $\hat{\mu} = 4$, $\hat{\sigma}^2 = (4 + 0 + 4)/3 = 8/3 \approx 2.667$. Nếu chia cho $n-1$ thì được 4.

**Ví dụ 3: MAP cho một trọng số.** Mô hình $y = wx + \varepsilon$, nhiễu chuẩn phương sai $\sigma^2 = 1$, prior $w \sim \mathcal{N}(0, \tau^2)$ với $\tau^2 = 0.5$. Dữ liệu: $x = (1, 2, 3)$, $y = (2, 3, 5)$.

1. $\sum x_i y_i = 2 + 6 + 15 = 23$ và $\sum x_i^2 = 1 + 4 + 9 = 14$.
2. MLE: $\hat{w} = 23/14 \approx 1.643$.
3. $\lambda = \sigma^2/\tau^2 = 2$ (chứng minh ở mục 4).
4. MAP: $\hat{w} = 23/(14 + 2) = 1.4375$.

![Prior, likelihood và posterior của trọng số w với hai mức tau bình phương, prior hẹp kéo w mạnh hơn về 0](../figures/tuan-4/ngay-23-map-ridge.png)

## 4. Ứng dụng trong ML

```mermaid
flowchart LR
  G["Nhiễu Gauss"]:::d --> M["Hàm mất mát MSE"]:::l
  B["Nhãn Bernoulli"]:::d --> C["Binary cross-entropy"]:::l
  K["Nhãn phân loại K lớp"]:::d --> S["Softmax cross-entropy"]:::l
  LA["Nhiễu Laplace"]:::d --> A["Hàm mất mát MAE"]:::l
  PG["Prior Gauss"]:::p --> R2["Phạt L2"]:::r
  PL["Prior Laplace"]:::p --> R1["Phạt L1"]:::r
  classDef d fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef l fill:#f2a600,color:#191919,stroke:#9a6900
  classDef p fill:#6a4ce2,color:#ffffff,stroke:#3f2a96
  classDef r fill:#00b894,color:#191919,stroke:#00705a
```

**MSE từ nhiễu Gauss.** Giả sử $y_i = f_{\mathbf{w}}(\mathbf{x}_ i) + \varepsilon_i$ với $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ độc lập, $\sigma^2$ không đổi. Khi đó

```math
-\log p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}) = \frac{1}{2\sigma^2}\sum_{i=1}^{n}\big(y_i - f_{\mathbf{w}}(\mathbf{x}_i)\big)^2 + \mathrm{const}
```

Cực đại likelihood theo $\mathbf{w}$ chính là cực tiểu tổng bình phương sai số.

**Cross-entropy từ Bernoulli.** Nhãn $y_i \in \lbrace 0, 1 \rbrace$, mô hình cho $\hat{p}_ i = P(y_i = 1 \mid \mathbf{x}_ i)$. Xác suất của nhãn là $\hat{p}_ i^{y_i}(1 - \hat{p}_ i)^{1 - y_i}$. Lấy âm log rồi trung bình được đúng binary cross-entropy:

```math
-\frac{1}{n}\sum_{i=1}^{n}\big[y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i)\big]
```

**L2 từ prior Gauss.** Cho $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$, tức $-\log p(\mathbf{w}) = \frac{1}{2\tau^2}\lVert\mathbf{w}\rVert^2 + \mathrm{const}$. Với hồi quy tuyến tính nhiễu Gauss, MAP cực tiểu

```math
\frac{1}{2\sigma^2}\lVert\mathbf{y} - \mathbf{X}\mathbf{w}\rVert^2 + \frac{1}{2\tau^2}\lVert\mathbf{w}\rVert^2
```

Nhân cả biểu thức với $2\sigma^2 \gt 0$, nghiệm không đổi:

```math
\hat{\mathbf{w}}_{\mathrm{MAP}} = \arg\min_{\mathbf{w}} \; \lVert\mathbf{y} - \mathbf{X}\mathbf{w}\rVert^2 + \lambda\lVert\mathbf{w}\rVert^2,
\qquad \lambda = \frac{\sigma^2}{\tau^2}
```

Đây là ridge regression. Hệ số $\lambda$ phụ thuộc vào cách viết hàm mất mát, nên phải đọc kỹ công thức của thư viện:

| Hàm mục tiêu | Hệ số tương ứng |
|---|---|
| Tổng bình phương + $\lambda\lVert\mathbf{w}\rVert^2$ | $\lambda = \sigma^2/\tau^2$ |
| Một nửa tổng bình phương + $\frac{\lambda}{2}\lVert\mathbf{w}\rVert^2$ | $\lambda = \sigma^2/\tau^2$ |
| Trung bình bình phương (chia $n$) + $\lambda\lVert\mathbf{w}\rVert^2$ | $\lambda = \sigma^2/(n\tau^2)$ |
| Trung bình cross-entropy + $\frac{\lambda}{2}\lVert\mathbf{w}\rVert^2$ | $\lambda = 1/(n\tau^2)$ |

Với SGD thường, đạo hàm của phạt L2 làm trọng số co lại mỗi bước, nên người ta gọi là weight decay. Với Adam thì hai thứ này khác nhau (ngày 28).

## 5. Code NumPy

```python
import numpy as np

k, n = 7, 10
p = np.linspace(0.001, 0.999, 999)
loglik = k * np.log(p) + (n - k) * np.log(1 - p)
log_prior = np.log(p) + np.log(1 - p)               # Beta(2, 2), bỏ hằng số
print("MLE  trên lưới:", round(p[loglik.argmax()], 3), " công thức:", k / n)
print("MAP  trên lưới:", round(p[(loglik + log_prior).argmax()], 3), " công thức:", round(8 / 12, 3))

# tích nhiều xác suất bị tràn về 0, tổng log thì không
q = np.full(2000, 0.5)
print("tích:", q.prod(), "  tổng log:", round(np.log(q).sum(), 2))
```

```text
MLE  trên lưới: 0.7  công thức: 0.7
MAP  trên lưới: 0.667  công thức: 0.667
tích: 0.0   tổng log: -1386.29
```

Kiểm tra MAP bằng gradient descent trên âm log posterior trùng với công thức ridge có $\lambda = \sigma^2/\tau^2$:

```python
import numpy as np

rng = np.random.default_rng(0)
n, sigma2, tau2 = 40, 0.25, 0.1
X = rng.normal(size=(n, 3))
y = X @ np.array([1.0, -0.5, 0.2]) + rng.normal(0, np.sqrt(sigma2), n)

w = np.zeros(3)
for _ in range(2000):
    grad = -X.T @ (y - X @ w) / sigma2 + w / tau2   # gradient của -log posterior
    w -= 0.003 * grad
lam = sigma2 / tau2
ridge = np.linalg.solve(X.T @ X + lam * np.eye(3), X.T @ y)
mle = np.linalg.solve(X.T @ X, X.T @ y)
print("lambda      ", lam)
print("MAP bằng GD ", w.round(4))
print("ridge       ", ridge.round(4))
print("MLE         ", mle.round(4))
```

```text
lambda       2.5
MAP bằng GD  [ 1.0745 -0.5623  0.2176]
ridge        [ 1.0745 -0.5623  0.2176]
MLE          [ 1.131  -0.6207  0.2227]
```

## 6. Lỗi thường gặp

- **Đọc $L(\theta)$ như xác suất của $\theta$.** Muốn nói về xác suất của $\theta$ phải có prior rồi tính posterior.
- **Dùng MLE với rất ít dữ liệu.** Đúng 3 trên 3 cho $\hat{p} = 1$, tức là khẳng định mô hình không bao giờ sai. Naive Bayes gặp từ chưa thấy sẽ nhân với 0; làm trơn Laplace sửa lỗi này.
- **Chép $\lambda$ giữa hai thư viện.** Một bên lấy tổng, một bên lấy trung bình thì $\lambda$ lệch nhau $n$ lần.
- **Phạt cả hệ số chặn.** Thông thường không đặt prior co về 0 lên bias $b$, vì nó chỉ dời mức chung của dự đoán.
- **Nghĩ rằng dùng MSE buộc dữ liệu phải chuẩn.** MSE là MLE khi nhiễu Gauss. Dùng MSE khi nhiễu không chuẩn vẫn hợp lệ, chỉ là không còn là MLE và nhạy với điểm ngoại lai.

## 7. Bài tập

**Bài 1.** Một mô hình đúng 18 trên 20 câu. Tính MLE, rồi MAP và trung bình posterior với prior $\mathrm{Beta}(2, 2)$.

<details><summary>Lời giải</summary>

MLE $= 18/20 = 0.9$. Posterior $\mathrm{Beta}(20, 4)$. MAP $= 19/22 \approx 0.864$. Trung bình posterior $= 20/24 \approx 0.833$.

</details>

**Bài 2.** Số lỗi mỗi ngày theo phân phối Poisson với tham số $r$: $p(x \mid r) = e^{-r}r^x/x!$. Tìm MLE của $r$ và tính với dữ liệu 2, 3, 1, 4, 0.

<details><summary>Lời giải</summary>

$\ell(r) = -nr + (\sum x_i)\log r + \mathrm{const}$. Đạo hàm: $-n + \sum x_i / r = 0$ nên $\hat{r} = \bar{x} = 10/5 = 2$. Đạo hàm bậc hai âm nên là cực đại.

</details>

**Bài 3.** Hồi quy tuyến tính có nhiễu $\sigma^2 = 4$ và prior $\tau^2 = 0.5$. Hàm mất mát là **trung bình** bình phương sai số cộng $\lambda\lVert\mathbf{w}\rVert^2$. Tính $\lambda$ khi $n = 100$ và $n = 200$. Vì sao nó giảm?

<details><summary>Lời giải</summary>

$\lambda = \sigma^2/(n\tau^2) = 8/n$, tức 0.08 và 0.04. Prior có trọng lượng cố định, còn likelihood lớn dần theo $n$. Khi đã chia mất mát cho $n$, phần của prior cũng phải chia cho $n$.

</details>

**Bài 4.** Prior Laplace có mật độ $p(w_j) = \frac{1}{2b}\exp(-\lvert w_j \rvert/b)$, độc lập giữa các trọng số. Viết bài toán MAP của hồi quy tuyến tính nhiễu Gauss.

<details><summary>Lời giải</summary>

$-\log p(\mathbf{w}) = \frac{1}{b}\lVert\mathbf{w}\rVert_1 + \mathrm{const}$. Cộng với $\frac{1}{2\sigma^2}\lVert\mathbf{y} - \mathbf{X}\mathbf{w}\rVert^2$ rồi nhân $2\sigma^2$: cực tiểu $\lVert\mathbf{y} - \mathbf{X}\mathbf{w}\rVert^2 + \lambda\lVert\mathbf{w}\rVert_1$ với $\lambda = 2\sigma^2/b$. Đây là lasso.

</details>

**Bài 5.** Chứng minh cực đại log-likelihood tương đương cực tiểu KL giữa phân phối thực nghiệm $\hat{p}_ {\mathcal{D}}$ và mô hình $p_\theta$ (trường hợp rời rạc).

<details><summary>Lời giải</summary>

$\mathrm{KL}(\hat{p}_ {\mathcal{D}} \parallel p_\theta) = \sum_x \hat{p}_ {\mathcal{D}}(x)\log \hat{p}_ {\mathcal{D}}(x) - \sum_x \hat{p}_ {\mathcal{D}}(x)\log p_\theta(x)$. Số hạng đầu không chứa $\theta$. Số hạng sau, kể cả dấu trừ, bằng $-\frac{1}{n}\sum_i \log p_\theta(x_i) = -\ell(\theta)/n$. Vậy KL nhỏ nhất đúng khi $\ell(\theta)$ lớn nhất.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức |
|---|---|
| MLE | $\arg\max_\theta \sum_i \log p(x_i \mid \theta)$ |
| MAP | $\arg\max_\theta \big[\sum_i \log p(x_i \mid \theta) + \log p(\theta)\big]$ |
| Bernoulli | $\hat{p} = k/n$ |
| Gauss | $\hat{\mu} = \bar{x}$, $\hat{\sigma}^2 = \frac{1}{n}\sum(x_i - \bar{x})^2$ |
| Beta–Bernoulli | posterior $\mathrm{Beta}(a + k, b + n - k)$ |
| Ridge (tổng bình phương) | $\lambda = \sigma^2/\tau^2$ |

## 9. Đọc thêm

- **MML**: Deisenroth và cộng sự, [Mathematics for Machine Learning](https://mml-book.github.io/), chương 9 về hồi quy, có MLE và MAP.
- **PML**: Murphy, [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html), phần thống kê.
- **ST**: [Seeing Theory](https://seeing-theory.brown.edu/), phần suy luận Bayes.
- Học tiếp ở phụ lục: [EM và mô hình trộn Gauss](../phu-luc/em-mo-hinh-tron.md), [Lasso và tối ưu không trơn](../phu-luc/lasso-duoi-gradient.md), [Thông tin Fisher, Spearman, ANOVA](../phu-luc/thong-tin-fisher-spearman-anova.md).

---

Bài trước: [Ngày 22: Thống kê mô tả và ước lượng điểm](ngay-22-thong-ke-mo-ta-uoc-luong.md) · [Trang tuần 4](README.md) · Bài sau: [Ngày 24: Khoảng tin cậy và bootstrap](ngay-24-khoang-tin-cay-bootstrap.md)
