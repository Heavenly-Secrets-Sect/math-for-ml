# Ngày 19: Phân phối đồng thời, hiệp phương sai và Gauss nhiều chiều

> **Học xong bài này bạn làm được:** lấy phân phối biên và có điều kiện từ phân phối đồng thời, tính và đọc ma trận hiệp phương sai, vẽ được đường mức Gauss từ vector riêng, dùng khoảng cách Mahalanobis để tìm điểm bất thường.
>
> **Cần học trước:** [Ngày 18](ngay-18-ky-vong-phuong-sai.md), [Ngày 16](ngay-16-xac-suat-co-dieu-kien-bayes.md), [Ngày 6](../tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md) (trị riêng, ma trận đối xứng).

## 1. Trực giác

Chiều cao 1.85 m là bình thường. Cân nặng 45 kg là bình thường. Một người cao 1.85 m **và** nặng 45 kg thì bất thường. Nhìn riêng từng đặc trưng sẽ bỏ lỡ điều này. Ta cần mô tả các biến **cùng nhau**: đó là phân phối đồng thời.

![Hai điểm A và B cách tâm bằng nhau, A nằm dọc hướng dữ liệu còn B nằm ngang](../figures/tuan-3/ngay-19-mahalanobis.png)

Hai điểm A và B cách tâm cùng 2.12 đơn vị. A nằm dọc theo hướng dữ liệu trải dài nên bình thường. B đi ngược hướng nên rất lạ. Khoảng cách Euclid không thấy khác biệt, khoảng cách Mahalanobis thì thấy: 1.54 so với 6.71.

## 2. Khái niệm

### 2.1. Phân phối đồng thời, biên, có điều kiện

Với hai biến $X, Y$, hàm **đồng thời** (joint) $p(x, y)$ là $P(X = x, Y = y)$ nếu rời rạc, là mật độ trên mặt phẳng nếu liên tục.

**Phân phối biên** (marginal): bỏ qua $Y$ bằng cách cộng hoặc tích phân hết theo $y$.

```math
p(x) = \sum_y p(x, y) \qquad \mathrm{or} \qquad p(x) = \int p(x, y)\,dy
```

**Phân phối có điều kiện** (conditional): cắt một lát tại $x$ rồi chia lại cho tổng bằng 1, cần $p(x) \gt 0$.

```math
p(y \mid x) = \frac{p(x, y)}{p(x)}
```

$X, Y$ **độc lập** khi $p(x, y) = p(x)p(y)$ với mọi $x, y$ (với mật độ: ngoại trừ một tập có diện tích 0).

![Mật độ đồng thời với phân phối biên của x ở trên, phân phối biên và có điều kiện của y ở bên phải](../figures/tuan-3/ngay-19-bien-va-dieu-kien.png)

Đường cam đứng là lát cắt $x = 1.5$. Bên phải, đường cam hẹp hơn đường xanh: biết $x$ làm ta chắc chắn hơn về $y$.

### 2.2. Hiệp phương sai và tương quan

Đặt $\mu_X, \mu_Y$ là hai kỳ vọng. **Hiệp phương sai** (covariance):

```math
\mathrm{Cov}(X, Y) = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)] = \mathbb{E}[XY] - \mu_X \mu_Y
```

Dương nghĩa là hai biến có xu hướng cùng lớn hơn trung bình hoặc cùng nhỏ hơn. Nó phụ thuộc đơn vị đo, nên ta chia cho hai độ lệch chuẩn để được **hệ số tương quan** (correlation):

```math
\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y}, \qquad -1 \le \rho \le 1
```

Chặn $[-1, 1]$ là hệ quả của bất đẳng thức Cauchy–Schwarz. $\lvert \rho \rvert = 1$ khi và chỉ khi $Y$ là hàm tuyến tính (affine) của $X$ với xác suất 1.

### 2.3. Độc lập và không tương quan

- Độc lập (và có phương sai hữu hạn) $\Rightarrow$ $\rho = 0$, vì $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$.
- $\rho = 0$ $\not\Rightarrow$ độc lập. Tương quan chỉ đo phần **tuyến tính**.

![Bốn đám mây điểm: tương quan dương, âm, độc lập, và hình parabol có tương quan bằng 0](../figures/tuan-3/ngay-19-tuong-quan.png)

Hình cuối: biết $x$ gần như biết chính xác $y$, vậy mà tương quan lý thuyết bằng 0 vì nửa trái đi xuống, nửa phải đi lên và triệt tiêu nhau.

### 2.4. Ma trận hiệp phương sai

Với vector ngẫu nhiên $\mathbf{x} \in \mathbb{R}^d$ có kỳ vọng $\boldsymbol{\mu}$:

```math
\boldsymbol{\Sigma} = \mathbb{E}\left[(\mathbf{x} - \boldsymbol{\mu})(\mathbf{x} - \boldsymbol{\mu})^\top\right], \qquad \Sigma_{ij} = \mathrm{Cov}(x_i, x_j)
```

Đường chéo là các phương sai. Ma trận **đối xứng** và **nửa xác định dương**, vì với mọi $\mathbf{a}$:

```math
\mathbf{a}^\top \boldsymbol{\Sigma}\,\mathbf{a} = \mathrm{Var}(\mathbf{a}^\top \mathbf{x}) \ge 0
```

Biến đổi tuyến tính $\mathbf{y} = \mathbf{A}\mathbf{x} + \mathbf{b}$ cho kỳ vọng $\mathbf{A}\boldsymbol{\mu} + \mathbf{b}$ và hiệp phương sai

```math
\mathrm{Cov}(\mathbf{y}) = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top
```

Công thức này đúng cho mọi phân phối có phương sai hữu hạn, không riêng Gauss.

### 2.5. Gauss nhiều chiều

$\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ với $\boldsymbol{\Sigma}$ **xác định dương** có mật độ

```math
p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2} \det(\boldsymbol{\Sigma})^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})\right)
```

Mật độ chỉ phụ thuộc $\mathbf{x}$ qua **khoảng cách Mahalanobis**:

```math
d_M(\mathbf{x}) = \sqrt{(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})}
```

Các điểm cùng $d_M$ có cùng mật độ, tạo thành **đường mức**. Theo định lý phổ, $\boldsymbol{\Sigma} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top$ với cột của $\mathbf{U}$ là vector riêng đơn vị $\mathbf{u}_ i$, trị riêng $\lambda_i$. Trong hệ trục vector riêng, $d_M^2 = \sum_i c_i^2/\lambda_i$ với $c_i = \mathbf{u}_ i^\top(\mathbf{x} - \boldsymbol{\mu})$. Đó là phương trình elip có bán trục $d_M\sqrt{\lambda_i}$.

![Đường mức của bốn ma trận hiệp phương sai, mũi tên là vector riêng nhân căn trị riêng](../figures/tuan-3/ngay-19-duong-muc-gauss.png)

### 2.6. Ba tính chất đặc biệt của Gauss

1. **Biên của Gauss là Gauss.** Chỉ cần nhặt đúng hàng, cột của $\boldsymbol{\mu}$ và $\boldsymbol{\Sigma}$.
2. **Có điều kiện của Gauss là Gauss.** Trong hai chiều:

```math
Y \mid X = x \;\sim\; \mathcal{N}\left(\mu_Y + \rho\frac{\sigma_Y}{\sigma_X}(x - \mu_X),\; \sigma_Y^2(1 - \rho^2)\right)
```

Kỳ vọng có điều kiện là hàm tuyến tính của $x$, chính là đường hồi quy. Phương sai giảm theo hệ số $1 - \rho^2$ và **không** phụ thuộc $x$.

3. **Gauss đồng thời và không tương quan thì độc lập.** Khi $\boldsymbol{\Sigma}$ chéo, mật độ tách thành tích. Điều kiện "đồng thời" là bắt buộc: hai biến mỗi biến đều Gauss vẫn có thể không tương quan mà phụ thuộc (bài tập 4).

## 3. Ví dụ tính tay

**Ví dụ 1. Bảng rời rạc.** $X$ là "có hút thuốc" (0/1), $Y$ là "có bệnh" (0/1), số liệu bịa để tính:

| $p(x, y)$ | $y = 0$ | $y = 1$ | biên $p(x)$ |
|---|---|---|---|
| $x = 0$ | 0.60 | 0.10 | 0.70 |
| $x = 1$ | 0.15 | 0.15 | 0.30 |
| biên $p(y)$ | 0.75 | 0.25 | 1 |

- Có điều kiện: $P(Y=1 \mid X=1) = 0.15/0.30 = 0.5$, còn $P(Y=1 \mid X=0) = 0.10/0.70 \approx 0.143$. Hai biến phụ thuộc.
- $\mathbb{E}[XY] = 0.15$ nên $\mathrm{Cov} = 0.15 - 0.30 \cdot 0.25 = 0.075$.
- $\rho = 0.075 / \sqrt{0.21 \cdot 0.1875} \approx 0.378$.

**Ví dụ 2. Mahalanobis.** $\boldsymbol{\mu} = \mathbf{0}$, $\boldsymbol{\Sigma}$ có đường chéo 1, ngoài đường chéo 0.9. Định thức $1 - 0.81 = 0.19$ và

```math
\boldsymbol{\Sigma}^{-1} = \frac{1}{0.19}\begin{bmatrix} 1 & -0.9 \\ -0.9 & 1 \end{bmatrix}
```

- A = $(1.5, 1.5)$: $d_M^2 = \frac{2.25(1 - 1.8 + 1)}{0.19} = \frac{0.45}{0.19} \approx 2.368$, nên $d_M \approx 1.54$.
- B = $(1.5, -1.5)$: $d_M^2 = \frac{2.25(1 + 1.8 + 1)}{0.19} = \frac{8.55}{0.19} = 45$, nên $d_M \approx 6.71$.

Trị riêng của $\boldsymbol{\Sigma}$ là 1.9 theo hướng $(1,1)$ và 0.1 theo hướng $(1,-1)$. Kiểm tra nhanh: $4.5/1.9 \approx 2.368$ và $4.5/0.1 = 45$, với $4.5$ là bình phương khoảng cách Euclid.

## 4. Ứng dụng trong ML

**PCA** (Ngày 7) tìm vector riêng của ma trận hiệp phương sai mẫu. Thành phần chính thứ nhất là trục dài nhất của elip, phương sai dọc theo nó là $\lambda_1$.

**Phát hiện bất thường.** Khớp $\boldsymbol{\mu}, \boldsymbol{\Sigma}$ trên dữ liệu bình thường, cảnh báo khi $d_M$ lớn. Nếu dữ liệu thật sự Gauss $d$ chiều thì $d_M^2$ có phân phối chi bình phương với $d$ bậc tự do. Riêng $d = 2$: $P(d_M \gt r) = e^{-r^2/2}$, vậy $r = 3$ chỉ báo nhầm khoảng 1.1%.

**GMM** (Gaussian mixture model) ghép $K$ Gauss với trọng số $\pi_k \ge 0$, tổng bằng 1:

```math
p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k\,\mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)
```

Xác suất điểm $\mathbf{x}$ thuộc cụm $k$ là posterior theo Bayes: prior $\pi_k$ nhân likelihood của cụm, chia tổng. Khác với k-means, mỗi cụm có thể là elip và phép gán là mềm. **Công thức Gauss có điều kiện** ở mục 2.6 là lõi của Gaussian process và bộ lọc Kalman.

**Lấy mẫu.** Phân tích Cholesky $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$. Với $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, vector $\boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ có hiệp phương sai $\mathbf{L}\mathbf{I}\mathbf{L}^\top = \boldsymbol{\Sigma}$. VAE dùng đúng cách này với $\mathbf{L}$ chéo.

## 5. Code NumPy

```python
import numpy as np

rng = np.random.default_rng(19)
Sigma = np.array([[1.0, 0.8], [0.8, 1.0]])
mu = np.zeros(2)

# Lấy mẫu bằng Cholesky
L = np.linalg.cholesky(Sigma)
X = mu + rng.standard_normal((500_000, 2)) @ L.T
print("hiệp phương sai mẫu:\n", np.round(np.cov(X, rowvar=False), 2))

# Trục elip: vector riêng của Sigma
lam, U = np.linalg.eigh(Sigma)
print("trị riêng:", np.round(lam, 2))

# Phân phối có điều kiện: lấy các điểm có x gần 1.5
y = X[np.abs(X[:, 0] - 1.5) < 0.1, 1]
print(f"Y | X = 1.5: trung bình {y.mean():.2f} (lý thuyết 1.20), phương sai {y.var():.2f} (lý thuyết 0.36)")

# Mahalanobis: giải hệ thay vì tính nghịch đảo
def mahalanobis(P, mu, S):
    D = P - mu
    return np.sqrt(np.sum(D * np.linalg.solve(S, D.T).T, axis=1))

S9 = np.array([[1, 0.9], [0.9, 1]])
print("d_M của A, B:", np.round(mahalanobis(np.array([[1.5, 1.5], [1.5, -1.5]]), mu, S9), 2))
print(f"P(d_M > 3) = {(mahalanobis(X, mu, Sigma) > 3).mean():.4f}, lý thuyết {np.exp(-4.5):.4f}")

# Không tương quan nhưng phụ thuộc
u = rng.uniform(-1, 1, 500_000)
print(f"tương quan(u, u^2) = {abs(np.corrcoef(u, u**2)[0, 1]):.2f}")
```

```text
hiệp phương sai mẫu:
 [[1.  0.8]
 [0.8 1. ]]
trị riêng: [0.2 1.8]
Y | X = 1.5: trung bình 1.19 (lý thuyết 1.20), phương sai 0.37 (lý thuyết 0.36)
d_M của A, B: [1.54 6.71]
P(d_M > 3) = 0.0113, lý thuyết 0.0111
tương quan(u, u^2) = 0.00
```

## 6. Lỗi thường gặp

- **"Tương quan bằng 0 nên độc lập".** Nói chung sai. Đúng khi các biến Gauss **đồng thời**. Luôn vẽ đồ thị phân tán.
- **"Tương quan nên có nhân quả".** Biến ẩn thứ ba có thể tác động lên cả hai.
- **Nhầm lát cắt với phân phối có điều kiện.** Lát cắt $p(x_0, y)$ chưa có tích phân bằng 1, phải chia cho $p(x_0)$.
- **Dùng khoảng cách Euclid khi các đặc trưng khác thang đo hoặc tương quan.**
- **$\boldsymbol{\Sigma}$ suy biến.** Khi số mẫu $n \le d$ hoặc có cột trùng nhau, ma trận mẫu không khả nghịch. Cách chữa thường dùng: cộng $\epsilon\mathbf{I}$.
- **Quên `rowvar=False`** trong `np.cov` khi mỗi hàng là một mẫu.

## 7. Bài tập

**Bài 1.** Cho $p(0,0) = 0.3$, $p(0,1) = 0.2$, $p(1,0) = 0.3$, $p(1,1) = 0.2$. Tính hai phân phối biên. $X, Y$ có độc lập không?

<details>
<summary>Lời giải</summary>

$p(x) = (0.5, 0.5)$, $p(y) = (0.6, 0.4)$. Kiểm tra bốn ô: $0.5 \cdot 0.6 = 0.3$ và $0.5 \cdot 0.4 = 0.2$, khớp cả bốn. Độc lập.

</details>

**Bài 2.** $\mathrm{Var}(X) = 4$, $\mathrm{Var}(Y) = 9$, $\rho = 0.5$. Tính $\mathrm{Cov}(X,Y)$, $\mathrm{Var}(X - Y)$ và viết $\boldsymbol{\Sigma}$.

<details>
<summary>Lời giải</summary>

$\mathrm{Cov} = 0.5 \cdot 2 \cdot 3 = 3$. $\mathrm{Var}(X - Y) = 4 + 9 - 2 \cdot 3 = 7$. Cách khác: $\mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a}$ với $\mathbf{a} = (1, -1)^\top$.

$\boldsymbol{\Sigma}$ có hai hàng $(4, 3)$ và $(3, 9)$.

</details>

**Bài 3.** Chiều cao và cân nặng Gauss đồng thời: $\mu_X = 165$ cm, $\sigma_X = 8$, $\mu_Y = 60$ kg, $\sigma_Y = 10$, $\rho = 0.6$ (số liệu giả định). Dự đoán cân nặng của người cao 181 cm và độ lệch chuẩn của dự đoán.

<details>
<summary>Lời giải</summary>

Kỳ vọng: $60 + 0.6 \cdot \frac{10}{8} \cdot 16 = 60 + 12 = 72$ kg. Phương sai: $100(1 - 0.36) = 64$, độ lệch chuẩn 8 kg. Người này cao hơn trung bình 2 độ lệch chuẩn, nhưng cân nặng dự đoán chỉ hơn 1.2 độ lệch chuẩn. Đây là hiện tượng hồi quy về trung bình.

</details>

**Bài 4.** $X \sim \mathcal{N}(0,1)$, $S = \pm 1$ với xác suất $1/2$, độc lập với $X$, và $Y = SX$. Chứng minh $Y \sim \mathcal{N}(0,1)$, $\mathrm{Cov}(X,Y) = 0$, nhưng $X, Y$ không độc lập.

<details>
<summary>Lời giải</summary>

$\mathcal{N}(0,1)$ đối xứng nên $-X$ có cùng phân phối với $X$, do đó $Y$ cũng vậy. $\mathrm{Cov}(X, Y) = \mathbb{E}[SX^2] = \mathbb{E}[S]\mathbb{E}[X^2] = 0$. Nhưng luôn có $\lvert Y \rvert = \lvert X \rvert$: biết $X = 2$ thì $Y$ chỉ có thể là $2$ hoặc $-2$. Vậy phụ thuộc. Cặp $(X, Y)$ nằm trên hai đường chéo, không phải Gauss đồng thời, nên không mâu thuẫn tính chất 3.

</details>

**Bài 5.** $\boldsymbol{\Sigma}$ có đường chéo $(3, 3)$, ngoài đường chéo 1. Tìm hướng và độ dài các bán trục của đường mức $d_M = 1$. Sau đó tìm ma trận $\mathbf{W}$ sao cho $\mathbf{W}\mathbf{x}$ có hiệp phương sai $\mathbf{I}$ (whitening).

<details>
<summary>Lời giải</summary>

Trị riêng: $3 + 1 = 4$ với hướng $(1,1)/\sqrt{2}$, và $3 - 1 = 2$ với hướng $(1,-1)/\sqrt{2}$. Bán trục dài $2$, ngắn $\sqrt{2} \approx 1.414$.

Lấy $\mathbf{W} = \boldsymbol{\Lambda}^{-1/2}\mathbf{U}^\top$. Khi đó $\mathbf{W}\boldsymbol{\Sigma}\mathbf{W}^\top = \boldsymbol{\Lambda}^{-1/2}\mathbf{U}^\top\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top\mathbf{U}\boldsymbol{\Lambda}^{-1/2} = \mathbf{I}$. Với $\boldsymbol{\mu} = \mathbf{0}$, $\lVert \mathbf{W}\mathbf{x} \rVert = d_M(\mathbf{x})$: Mahalanobis chính là Euclid sau khi làm trắng dữ liệu.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Ghi nhớ |
|---|---|---|
| Biên | $p(x) = \int p(x,y)dy$ | cộng dồn biến không cần |
| Có điều kiện | $p(y \mid x) = p(x,y)/p(x)$ | cắt lát rồi chuẩn hoá |
| Hiệp phương sai | $\mathbb{E}[XY] - \mu_X\mu_Y$ | có đơn vị |
| Tương quan | $\rho = \mathrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$ | chỉ đo phần tuyến tính |
| Biến đổi | $\mathrm{Cov}(\mathbf{A}\mathbf{x}) = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top$ | mọi phân phối |
| Mahalanobis | $d_M^2 = (\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})$ | đo theo hình dạng dữ liệu |
| Elip | bán trục $d_M\sqrt{\lambda_i}$ theo $\mathbf{u}_ i$ | trục là vector riêng |
| Gauss có điều kiện | phương sai $\sigma_Y^2(1-\rho^2)$ | cần Gauss đồng thời |

## 9. Đọc thêm

- [MML](https://mml-book.github.io/), chương 6 (Gauss nhiều chiều), chương 10 (PCA), chương 11 (GMM).
- Murphy, [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html): Gauss đồng thời và có điều kiện.
- [CS229](https://cs229.stanford.edu/): Gaussian discriminant analysis và GMM.
- Học tiếp ở phụ lục: [EM và mô hình trộn Gauss](../phu-luc/em-mo-hinh-tron.md), [Khoảng cách và số chiều](../phu-luc/khoang-cach-va-so-chieu.md).

---

Bài trước: [Ngày 18: Kỳ vọng, phương sai và biến đổi biến ngẫu nhiên](ngay-18-ky-vong-phuong-sai.md) | Bài sau: [Ngày 20: Luật số lớn, định lý giới hạn trung tâm và Monte Carlo](ngay-20-luat-so-lon-gioi-han-trung-tam.md)
