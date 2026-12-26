# Phụ lục: Thuật toán EM và mô hình trộn Gauss

> **Học xong bài này bạn làm được:** suy ra chặn dưới ELBO, chứng minh EM không làm giảm likelihood, tự cài đặt mô hình trộn Gauss (GMM), chỉ ra k-means là trường hợp giới hạn của nó.
>
> **Cần học trước:** [Ngày 16](../tuan-3-xac-suat/ngay-16-xac-suat-co-dieu-kien-bayes.md) (Bayes), [Ngày 19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md) (Gauss nhiều chiều), [Ngày 21](../tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md) (KL), [Ngày 23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md) (MLE).

## 1. Trực giác

Dữ liệu đến từ vài nhóm nhưng nhãn nhóm bị mất. Biết nhãn thì ước lượng từng nhóm rất dễ. Biết tham số từng nhóm thì đoán nhãn cũng dễ. Ta không biết cả hai, nên **luân phiên**: đoán nhãn mềm (bước E), rồi ước lượng lại tham số (bước M).

![Hai mặt mật độ 3D của một mô hình trộn ba thành phần; mặt bên phải tô màu theo thành phần chịu trách nhiệm chính](../figures/phu-luc/em-mat-do-tron-3d.png)

Màu ở hình phải là câu trả lời của bước E. Quanh mỗi đỉnh màu gần như thuần, ở ranh giới màu pha trộn.

## 2. Khái niệm

### 2.1. Mô hình trộn

Biến ẩn $z \in \lbrace 1, \dots, K \rbrace$ có $P(z = k) = \pi_k$, và $\mathbf{x} \mid z = k$ có phân phối $\mathcal{N}(\boldsymbol{\mu}_ k, \boldsymbol{\Sigma}_ k)$:

```math
p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k\,\mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_ k, \boldsymbol{\Sigma}_ k)
```

Log-likelihood chứa log của một tổng, nên đặt đạo hàm bằng 0 không cho nghiệm dạng đóng.

### 2.2. Chặn dưới ELBO

Lấy phân phối $q(z)$ bất kỳ. Vì log lõm, Jensen cho:

```math
\log p(\mathbf{x}) = \log\sum_z q(z)\frac{p(\mathbf{x}, z)}{q(z)} \ge \sum_z q(z)\log\frac{p(\mathbf{x}, z)}{q(z)} = \mathrm{ELBO}(q, \theta)
```

Phần hụt đúng bằng một KL:

```math
\log p(\mathbf{x}) = \mathrm{ELBO}(q, \theta) + \mathrm{KL}\left(q(z) \,\Vert\, p(z \mid \mathbf{x})\right)
```

### 2.3. EM

- **E**: giữ $\theta$, chọn $q(z) = p(z \mid \mathbf{x}; \theta)$. KL về 0, chặn dưới chạm log-likelihood.
- **M**: giữ $q$, chọn $\theta$ làm ELBO lớn nhất.

![Đường log-likelihood và hai chặn dưới: mỗi chặn chạm đường log-likelihood tại điểm hiện tại, rồi bước M nhảy tới đỉnh của chặn](../figures/phu-luc/em-chan-duoi.png)

**Mệnh đề.** Log-likelihood $\ell$ không giảm sau mỗi vòng.

*Chứng minh.* $\ell(\theta_{\text{new}}) \ge \mathrm{ELBO}(q, \theta_{\text{new}}) \ge \mathrm{ELBO}(q, \theta_{\text{old}}) = \ell(\theta_{\text{old}})$. Dấu đầu do ELBO là chặn dưới, dấu hai do bước M, dấu bằng do bước E. $\blacksquare$

EM không hứa tới cực đại toàn cục, kết quả phụ thuộc điểm khởi tạo.

### 2.4. Công thức cho GMM

Bước E tính **trách nhiệm** bằng Bayes:

```math
r_{ik} = \frac{\pi_k\,\mathcal{N}(\mathbf{x}_ i; \boldsymbol{\mu}_ k, \boldsymbol{\Sigma}_ k)}{\sum_{j} \pi_j\,\mathcal{N}(\mathbf{x}_ i; \boldsymbol{\mu}_ j, \boldsymbol{\Sigma}_ j)}
```

Bước M là MLE có trọng số, với $N_k = \sum_i r_{ik}$:

```math
\pi_k = \frac{N_k}{n}, \qquad \boldsymbol{\mu}_ k = \frac{1}{N_k}\sum_i r_{ik}\mathbf{x}_ i, \qquad \boldsymbol{\Sigma}_ k = \frac{1}{N_k}\sum_i r_{ik}(\mathbf{x}_ i - \boldsymbol{\mu}_ k)(\mathbf{x}_ i - \boldsymbol{\mu}_ k)^\top
```

![Bốn thời điểm của EM: ba elip bắt đầu chồng nhau phía trên rồi tách ra, sau 60 vòng mỗi elip ôm một nhóm](../figures/phu-luc/em-cac-buoc.png)

### 2.5. k-means là giới hạn của GMM

Cho mọi $\boldsymbol{\Sigma}_ k = \sigma^2\mathbf{I}$, giữ các $\pi_k$ dương, và cho $\sigma \to 0$. Thành phần có tâm gần nhất thắng tuyệt đối, $r_{ik}$ thành 0 hoặc 1 (nếu không có hoà). Bước E thành "gán vào tâm gần nhất", bước M thành "lấy trung bình cụm". Đó là k-means.

| | k-means | GMM |
|---|---|---|
| Gán | cứng | mềm, có xác suất |
| Hình dạng cụm | tròn, cỡ tương đương | elip tuỳ ý |
| Chọn $K$ | elbow, silhouette | BIC, likelihood trên validation |

**BIC** $= m\ln n - 2\ell$ với $m$ là số tham số tự do, chọn mô hình có BIC nhỏ nhất. GMM đầy đủ trong $d$ chiều có $m = (K - 1) + Kd + Kd(d + 1)/2$.

## 3. Ví dụ tính tay

Dữ liệu $0, 1, 5$. Hai thành phần, $\pi = (0.5, 0.5)$, phương sai cố định bằng 1, tâm ban đầu $\mu_1 = 0$, $\mu_2 = 4$.

**Bước E.** Với $x = 1$: tỉ số hai mật độ là $e^{-0.5}/e^{-4.5} = e^4$, nên $r_1 = 1/(1 + e^{-4}) \approx 0.98201$. Tương tự $x = 0$ cho $r_1 \approx 0.99966$, $x = 5$ cho $r_1 \approx 0.00001$.

**Bước M.** $N_1 \approx 1.98168$, nên $\mu_1 \approx 0.98204/1.98168 \approx 0.4956$. Phần còn lại $N_2 \approx 1.01832$ cho $\mu_2 \approx 5.01796/1.01832 \approx 4.9277$.

Một vòng đã đưa hai tâm về gần 0.5 và 5, trung bình của hai nhóm.

## 4. Ứng dụng trong ML và Data Mining

- **Phân cụm mềm.** Khách hàng thuộc nhóm A 60%, nhóm B 40% thay vì bị ép vào một nhóm.
- **Phát hiện bất thường.** Điểm có $p(\mathbf{x})$ rất nhỏ là ứng viên ngoại lai.
- **Dữ liệu thiếu.** Coi giá trị thiếu là biến ẩn và chạy EM, thay cho điền trung bình.
- **Chủ đề, chuỗi.** Mô hình Markov ẩn dùng EM. LDA dùng dạng biến phân của cùng ý tưởng.
- **VAE.** $q$ là một mạng nơ-ron và ELBO được tối ưu bằng gradient, vì hậu nghiệm thật không tính được.

## 5. Code NumPy

```python
import numpy as np

# Ví dụ tính tay
x, mu = np.array([0., 1., 5.]), np.array([0., 4.])
r = np.exp(-0.5 * (x[:, None] - mu)**2)
r /= r.sum(1, keepdims=True)
print("trách nhiệm của thành phần 1:", r[:, 0].round(5), " tâm mới:", (r.T @ x / r.sum(0)).round(4))

def log_gauss(X, m, S):
    L = np.linalg.cholesky(S)
    y = np.linalg.solve(L, (X - m).T)
    return -0.5 * (y**2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * len(m) * np.log(2 * np.pi)

def gmm(X, K, seed, iters=300):
    n, d = X.shape
    m = X[np.random.default_rng(seed).choice(n, K, replace=False)]
    S, p, ll = np.array([np.cov(X.T)] * K), np.full(K, 1 / K), []
    for _ in range(iters):
        A = np.stack([np.log(p[k]) + log_gauss(X, m[k], S[k]) for k in range(K)], 1)
        top = A.max(1, keepdims=True)                     # log-sum-exp
        l = top + np.log(np.exp(A - top).sum(1, keepdims=True))
        ll.append(l.sum())
        R = np.exp(A - l)                                 # bước E
        N = R.sum(0)                                      # bước M
        p, m = N / n, R.T @ X / N[:, None]
        S = np.array([(R[:, k, None] * (X - m[k])).T @ (X - m[k]) / N[k] + 1e-6 * np.eye(d) for k in range(K)])
    return p, m, np.array(ll)

rng = np.random.default_rng(1)                            # dữ liệu mô phỏng, ba nhóm
X = np.vstack([rng.multivariate_normal(m, S, n) for m, S, n in (
    ([-2, -0.6], [[1, 0.6], [0.6, 0.8]], 450), ([1.6, 1.4], [[0.5, -0.2], [-0.2, 0.7]], 300),
    ([1.8, -2], [[1.2, 0], [0, 0.3]], 250))])
for K in (1, 2, 3, 4):
    p, m, ll = max((gmm(X, K, s) for s in range(5)), key=lambda t: t[2][-1])
    params = K - 1 + 2 * K + 3 * K
    print(f"K={K}: log-likelihood {ll[-1]:.0f}, BIC {params * np.log(len(X)) - 2 * ll[-1]:.0f}")
    if K == 3:
        best = (p, m, ll)
o = np.argsort(best[1][:, 0])
print("trọng số:", best[0][o].round(2), " tâm:", best[1][o].round(1).tolist())
print("likelihood không giảm:", bool((np.diff(best[2]) > -1e-3).all()))
```

```text
trách nhiệm của thành phần 1: [9.9966e-01 9.8201e-01 1.0000e-05]  tâm mới: [0.4956 4.9277]
K=1: log-likelihood -3931, BIC 7896
K=2: log-likelihood -3545, BIC 7166
K=3: log-likelihood -3363, BIC 6844
K=4: log-likelihood -3358, BIC 6874
trọng số: [0.45 0.31 0.25]  tâm: [[-1.9, -0.5], [1.6, 1.4], [1.9, -2.0]]
likelihood không giảm: True
```

Log-likelihood luôn tăng theo $K$, còn BIC nhỏ nhất ở $K = 3$, đúng số nhóm đã mô phỏng.

## 6. Lỗi thường gặp

- **Likelihood vô hạn.** Một thành phần co lại đúng một điểm thì phương sai về 0 và likelihood tới vô cùng. Cộng một lượng nhỏ vào đường chéo, như `1e-6` ở trên.
- Chạy một lần duy nhất. Nên khởi tạo nhiều lần, hoặc khởi tạo bằng k-means.
- Nhân xác suất trực tiếp. Dùng [log-sum-exp](on-dinh-so.md).
- So thứ tự thành phần giữa hai lần chạy. Hoán vị nhãn cho cùng likelihood.
- Chọn $K$ theo likelihood trên tập huấn luyện: luôn ra $K$ lớn nhất.

## 7. Bài tập

**Bài 1.** GMM có $K = 3$, $d = 2$, hiệp phương sai đầy đủ. Đếm số tham số tự do.

<details>
<summary>Lời giải</summary>

$2 + 6 + 9 = 17$: hai trọng số tự do, ba tâm hai chiều, ba ma trận đối xứng mỗi ma trận ba số.

</details>

**Bài 2.** Hai thành phần cùng phương sai 1, cùng trọng số, tâm 0 và 4. Tính trách nhiệm tại $x = 2$ và $x = 3$.

<details>
<summary>Lời giải</summary>

$x = 2$ ở chính giữa: mỗi bên $0.5$. $x = 3$: $r_1 = e^{-4.5}/(e^{-4.5} + e^{-0.5}) = 1/(1 + e^4) \approx 0.018$.

</details>

**Bài 3.** Chứng minh $\log p(\mathbf{x}) - \mathrm{ELBO} = \mathrm{KL}(q \Vert p(z \mid \mathbf{x}))$.

<details>
<summary>Lời giải</summary>

Thay $p(\mathbf{x}, z) = p(z \mid \mathbf{x}) p(\mathbf{x})$ vào ELBO: $\mathrm{ELBO} = \sum_z q(z)\log\frac{p(z \mid \mathbf{x})}{q(z)} + \log p(\mathbf{x})$. Số hạng đầu là $-\mathrm{KL}$.

</details>

**Bài 4.** Vì sao khởi tạo mọi thành phần giống hệt nhau thì EM mắc kẹt?

<details>
<summary>Lời giải</summary>

Mọi trách nhiệm bằng $\pi_k$ với mọi điểm, nên bước M cho các thành phần cùng tâm và cùng hiệp phương sai. Chúng giống nhau mãi mãi. Cần khởi tạo khác nhau để phá đối xứng.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| Phân rã | $\log p = \mathrm{ELBO} + \mathrm{KL}(q \Vert p(z \mid \mathbf{x}))$ | $q$ bất kỳ có giá phù hợp |
| Bước E | $q(z) = p(z \mid \mathbf{x})$ | hậu nghiệm tính được |
| Tâm mới | $\sum_i r_{ik}\mathbf{x}_ i/N_k$ | $N_k = \sum_i r_{ik} \gt 0$ |
| Giới hạn k-means | $r_{ik} \in \lbrace 0, 1 \rbrace$ | $\boldsymbol{\Sigma}_ k = \sigma^2\mathbf{I}$, $\sigma \to 0$ |
| BIC | $m\ln n - 2\ell$ | nhỏ hơn là tốt hơn |

## 9. Đọc thêm

- [EM77](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x): Dempster, Laird, Rubin, bài gốc.
- [MML](https://mml-book.github.io/), chương 11: ước lượng mật độ bằng GMM.
- [CS229](https://cs229.stanford.edu/): ghi chú về EM.

---

[Lộ trình](../lo-trinh.md) · [Bảng công thức](bang-cong-thuc.md) · Liên quan: [Ổn định số](on-dinh-so.md), [Xích Markov và đồ thị](xich-markov-va-do-thi.md)
