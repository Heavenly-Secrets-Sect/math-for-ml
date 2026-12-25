# Ngày 29: Dự án, hồi quy logistic và MLP từ con số không

> **Học xong bạn làm được:** tự viết bằng NumPy một pipeline phân loại đầy đủ, từ sinh dữ liệu đến so sánh hai mô hình có kiểm định, và chỉ ra từng dòng code dùng kiến thức ngày nào.
> **Cần học trước:** cả bốn tuần, nhất là ngày 13, 14, 21, 25 và 28.

Code đầy đủ: [`scripts/du_an_ngay_29.py`](../scripts/du_an_ngay_29.py). Chạy mất vài giây:

```bash
python scripts/du_an_ngay_29.py
```

## 1. Trực giác

Dữ liệu gồm hai nửa vòng tròn lồng vào nhau. Một đường thẳng không tách được chúng. Hồi quy logistic chỉ vẽ được đường thẳng, nên có một mức lỗi mà huấn luyện lâu hơn cũng không giảm được. MLP một lớp ẩn uốn được biên quyết định.

![Ba ô: tập train gồm hai cụm hình lưỡi liềm; logistic chia bằng đường thẳng và sai 43 trên 400 điểm test; MLP chia bằng đường cong và sai 18 trên 400 điểm test](../figures/chung/ngay-29-bien-quyet-dinh.png)

Nhìn hình thì MLP tốt hơn. Dự án trả lời thêm hai câu: gradient ta tự viết có đúng không, và chênh lệch 25 điểm test có thể chỉ do may rủi không.

```mermaid
flowchart LR
  A["Sinh dữ liệu<br/>ngày 17, 19"]:::xs --> B["Chia train/test<br/>ngày 15"]:::xs
  B --> C["Chuẩn hoá<br/>ngày 18, 27"]:::xs
  C --> D["Forward<br/>ngày 3, 8"]:::la
  D --> E["Cross-entropy<br/>ngày 21, 23"]:::xs
  E --> F["Backprop<br/>ngày 13, 14"]:::gt
  F --> G["Gradient check<br/>ngày 8, 13"]:::gt
  G --> H["GD, Adam<br/>ngày 27, 28"]:::tu
  H --> I["Khoảng tin cậy, McNemar<br/>ngày 24, 25"]:::tk
  classDef la fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef gt fill:#f47230,color:#191919,stroke:#b8480f
  classDef xs fill:#00b894,color:#191919,stroke:#00705a
  classDef tk fill:#6a4ce2,color:#ffffff,stroke:#3f2a96
  classDef tu fill:#f2a600,color:#191919,stroke:#9a6900
```

## 2. Khái niệm

Dữ liệu $\mathbf{X} \in \mathbb{R}^{n \times d}$, nhãn $\mathbf{y} \in \lbrace 0, 1 \rbrace^n$, lớp ẩn có $h$ nơ-ron, $\mathbf{1}$ là vector cột toàn số 1.

**Hai mô hình.** Cả hai trả về logit $\mathbf{z} \in \mathbb{R}^n$; xác suất lớp 1 là $\sigma(z_i)$, dự đoán lớp 1 khi $z_i \gt 0$.

```math
\begin{aligned}
\mathrm{Logistic:}\quad & \mathbf{z} = \mathbf{X}\mathbf{w} + b\mathbf{1} \\
\mathrm{MLP:}\quad & \mathbf{A} = \mathbf{X}\mathbf{W}_1 + \mathbf{1}\mathbf{b}_1^\top, \quad \mathbf{H} = \tanh(\mathbf{A}), \quad \mathbf{z} = \mathbf{H}\mathbf{w}_2 + b_2\mathbf{1}
\end{aligned}
```

Cỡ: $\mathbf{W}_ 1$ là $d \times h$; $\mathbf{b}_ 1, \mathbf{w}_ 2$ là vector cột $h$ phần tử; $\mathbf{A}, \mathbf{H}$ là $n \times h$.

**Hàm mất mát.** Coi $y_i$ là Bernoulli với xác suất $\sigma(z_i)$, âm log-likelihood trung bình chính là cross-entropy. Thay $\log \sigma(z) = -\log(1 + e^{-z})$ và rút gọn:

```math
L = \frac{1}{n}\sum_{i=1}^{n} \left[ \log(1 + e^{z_i}) - y_i z_i \right]
```

**Gradient.** Đạo hàm của $\log(1 + e^z)$ là $\sigma(z)$, nên

```math
\mathbf{r} = \frac{\partial L}{\partial \mathbf{z}} = \frac{1}{n}\left(\sigma(\mathbf{z}) - \mathbf{y}\right)
```

Với logistic: $\nabla_{\mathbf{w}} L = \mathbf{X}^\top \mathbf{r}$ và $\partial L / \partial b = \mathbf{1}^\top \mathbf{r}$. Với MLP, đi ngược từng lớp ($\odot$ là nhân từng phần tử):

```math
\begin{aligned}
\nabla_{\mathbf{w}_2} L &= \mathbf{H}^\top \mathbf{r}, & \frac{\partial L}{\partial b_2} &= \mathbf{1}^\top \mathbf{r} \\
\mathbf{D} = \frac{\partial L}{\partial \mathbf{A}} &= (\mathbf{r}\mathbf{w}_2^\top) \odot (1 - \mathbf{H} \odot \mathbf{H}) & & \\
\nabla_{\mathbf{W}_1} L &= \mathbf{X}^\top \mathbf{D}, & \nabla_{\mathbf{b}_1} L &= \mathbf{D}^\top \mathbf{1}
\end{aligned}
```

Mỗi gradient phải cùng cỡ với tham số của nó. Đây là cách kiểm tra nhanh nhất khi viết công thức.

**Tính lồi.** $L$ của logistic lồi theo $(\mathbf{w}, b)$, nên mọi điểm dừng là cực tiểu toàn cục. $L$ của MLP không lồi: kết quả phụ thuộc điểm khởi tạo.

## 3. Ví dụ tính tay

MLP với $h = 2$, một mẫu $\mathbf{x} = (1, 2)^\top$, nhãn $y = 0$, mọi bias bằng 0:

```math
\mathbf{W}_1 = \begin{bmatrix} 0.5 & -1 \\ 0 & 0.5 \end{bmatrix}, \qquad \mathbf{w}_2 = \begin{bmatrix} 1 \\ 2 \end{bmatrix}
```

**Forward**

1. $\mathbf{x}^\top \mathbf{W}_ 1 = (0.5,\ -1 + 1) = (0.5,\ 0)$.
2. Lớp ẩn: $(\tanh 0.5,\ \tanh 0) = (0.4621,\ 0)$.
3. Logit: $z = 0.4621 \cdot 1 + 0 \cdot 2 = 0.4621$.
4. Loss: $\log(1 + e^{0.4621}) - 0 = 0.9507$.

**Backward**

1. $r = \sigma(0.4621) - 0 = 0.6135$.
2. $\nabla_{\mathbf{w}_ 2} L = r \cdot (0.4621,\ 0)^\top = (0.2835,\ 0)^\top$ và $\partial L / \partial b_2 = 0.6135$.
3. $1 - \tanh^2$ tại hai nơ-ron: $0.7864$ và $1$. Vậy $\mathbf{D} = (0.6135 \cdot 1 \cdot 0.7864,\ 0.6135 \cdot 2 \cdot 1) = (0.4825,\ 1.2270)$.
4. $\nabla_{\mathbf{W}_ 1} L = \mathbf{x}\mathbf{D}$, hàng hai gấp đôi hàng một vì $x_2 = 2x_1$:

```math
\nabla_{\mathbf{W}_1} L = \begin{bmatrix} 0.4825 & 1.2270 \\ 0.9650 & 2.4541 \end{bmatrix}
```

Đi một bước gradient descent với $\eta = 0.1$ trên mọi tham số, loss giảm từ $0.9507$ xuống $0.2840$. Mục 5 kiểm lại các số này bằng code.

## 4. Ứng dụng trong ML

Các đoạn dưới đây trích nguyên văn từ script.

### Bước 1. Sinh dữ liệu mô phỏng ([ngày 17](../tuan-3-xac-suat/ngay-17-bien-ngau-nhien-phan-phoi.md), [ngày 19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md))

Góc $t$ lấy từ phân phối đều trên $[0, \pi]$, rồi cộng nhiễu Gauss đẳng hướng có độ lệch chuẩn 0.25. Seed cố định nên lần chạy nào cũng ra cùng dữ liệu.

```py
def make_moons(n, noise, rng):
    """Hai nửa vòng tròn lồng nhau, cộng nhiễu Gauss. Trả về X (n, 2), y (n,)."""
    y = rng.permutation(np.arange(n) % 2)
    t = rng.uniform(0, np.pi, n)
    X = np.where(y[:, None] == 0,
                 np.c_[np.cos(t), np.sin(t)],
                 np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return X + rng.normal(0, noise, X.shape), y.astype(float)
```

### Bước 2. Chia train/test ([ngày 15](../tuan-3-xac-suat/ngay-15-bien-co-xac-suat.md))

Hoán vị ngẫu nhiên chỉ số rồi cắt: 600 mẫu train, 400 mẫu test. Tập test chỉ dùng một lần ở bước 9. Nếu cần chọn $\eta$ hay $h$, hãy tách thêm tập validation từ train.

```py
def split(X, y, n_test, rng):
    idx = rng.permutation(len(y))
    test, train = idx[:n_test], idx[n_test:]
    return X[train], y[train], X[test], y[test]
```

### Bước 3. Chuẩn hoá ([ngày 18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md), [ngày 27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md))

Trung bình và độ lệch chuẩn chỉ tính trên train, rồi áp dụng nguyên hai con số đó cho test. Các đặc trưng cùng thang đo thường làm số điều kiện của Hessian nhỏ hơn, gradient descent nhờ vậy hội tụ nhanh hơn.

```py
def fit_scaler(X_train):
    return X_train.mean(axis=0), X_train.std(axis=0)
```

```py
    mean, std = fit_scaler(X_train)
    A_train, A_test = (X_train - mean) / std, (X_test - mean) / std
```

Trong code, `A_train` là dữ liệu đã chuẩn hoá, không phải ma trận $\mathbf{A}$ của lớp ẩn.

### Bước 4 và 5. Forward và cross-entropy ổn định số ([ngày 3](../tuan-1-dai-so-tuyen-tinh/ngay-03-ma-tran-bien-doi-tuyen-tinh.md), [ngày 21](../tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md), [ngày 23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md))

Tính $\sigma(z)$ trước rồi mới lấy log sẽ hỏng khi $z$ lớn: máy làm tròn $\sigma(40)$ thành đúng 1, và $\log(1 - 1) = -\infty$. Dùng thẳng logit thì không gặp lỗi này. `np.logaddexp(0, z)` tính $\log(e^0 + e^z)$ mà không tràn số.

```py
def bce_with_logits(z, y):
    return np.mean(np.logaddexp(0, z) - y * z)


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))
```

### Bước 6. Backprop vector hoá ([ngày 13](../tuan-2-giai-tich/ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md), [ngày 14](../tuan-2-giai-tich/ngay-14-lan-truyen-nguoc.md))

Mỗi dòng ứng với một công thức ở mục 2. Không có vòng lặp theo mẫu.

```py
def mlp_forward(p, X):
    H = np.tanh(X @ p["W1"] + p["b1"])         # (n, h)
    return H @ p["w2"] + p["b2"], H            # logit (n,), lớp ẩn


def mlp_loss_and_grad(p, X, y):
    z, H = mlp_forward(p, X)
    r = (sigmoid(z) - y) / len(y)              # dL/dz, cỡ (n,)
    D = np.outer(r, p["w2"]) * (1 - H**2)      # dL/dA, cỡ (n, h)
    grad = {"W1": X.T @ D, "b1": D.sum(axis=0), "w2": H.T @ r, "b2": r.sum()}
    return bce_with_logits(z, y), grad
```

Trọng số khởi tạo từ $\mathcal{N}(0, 1/d)$ và $\mathcal{N}(0, 1/h)$ để phương sai tín hiệu không phình theo số đầu vào của lớp ([ngày 18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md)). Logistic khởi tạo bằng 0 được vì bài toán lồi; MLP thì không, xem bài tập 3.

### Bước 7. Gradient check ([ngày 8](../tuan-2-giai-tich/ngay-08-ham-so-gioi-han-dao-ham.md), [ngày 13](../tuan-2-giai-tich/ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md))

So từng đạo hàm riêng với sai phân trung tâm, sai số cắt cụt cỡ $\varepsilon^2$:

```math
\frac{\partial L}{\partial \theta_j} \approx \frac{L(\boldsymbol{\theta} + \varepsilon \mathbf{e}_j) - L(\boldsymbol{\theta} - \varepsilon \mathbf{e}_j)}{2\varepsilon}, \qquad \mathrm{err} = \frac{\lVert \mathbf{g} - \mathbf{g}_{\mathrm{num}} \rVert}{\lVert \mathbf{g} \rVert + \lVert \mathbf{g}_{\mathrm{num}} \rVert}
```

Với $\varepsilon = 10^{-5}$ và số thực 64 bit, sai số tương đối ở đây cỡ $10^{-11}$, dưới xa ngưỡng $10^{-7}$. Làm bước này trước khi huấn luyện: gradient sai vẫn có thể làm loss giảm, nên nhìn đường loss không đủ để phát hiện.

### Bước 8. Huấn luyện ([ngày 27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md), [ngày 28](../tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md))

Dữ liệu nhỏ nên mỗi bước dùng cả tập train (full-batch), 2000 bước.

```py
def train_gd(loss_and_grad, p, X, y, lr, steps):
    p, losses = dict(p), []
    for _ in range(steps):
        loss, g = loss_and_grad(p, X, y)
        losses.append(loss)
        p = {k: p[k] - lr * g[k] for k in p}
    return p, losses


def train_adam(loss_and_grad, p, X, y, lr, steps, beta1=0.9, beta2=0.999, eps=1e-8):
    p, losses = dict(p), []
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(u) for k, u in p.items()}
    for t in range(1, steps + 1):
        loss, g = loss_and_grad(p, X, y)
        losses.append(loss)
        for k in p:
            m[k] = beta1 * m[k] + (1 - beta1) * g[k]
            v[k] = beta2 * v[k] + (1 - beta2) * g[k]**2
            m_hat, v_hat = m[k] / (1 - beta1**t), v[k] / (1 - beta2**t)
            p[k] = p[k] - lr * m_hat / (np.sqrt(v_hat) + eps)
    return p, losses
```

![Ba đường cross-entropy trên train theo số bước, trục ngang thang log: logistic dừng ở khoảng 0.33 sau chừng 100 bước; hai đường MLP đi ngang gần mức đó rồi giảm tiếp xuống khoảng 0.18 với GD và 0.16 với Adam](../figures/chung/ngay-29-duong-loss.png)

- Logistic dừng ở 0.3304. Vì bài toán lồi, đây là giá trị nhỏ nhất mà mô hình tuyến tính đạt được trên tập train này, không phải do thiếu bước.
- MLP nằm ngang quanh 0.33 một lúc, tức là mới tốt ngang mô hình tuyến tính, rồi mới giảm tiếp.
- Hai optimizer dùng $\eta$ khác nhau và chưa được tinh chỉnh. Hình này không chứng minh Adam nói chung tốt hơn GD.

### Bước 9. Đánh giá ([ngày 24](../tuan-4-thong-ke-toi-uu/ngay-24-khoang-tin-cay-bootstrap.md), [ngày 25](../tuan-4-thong-ke-toi-uu/ngay-25-kiem-dinh-gia-thuyet.md))

Accuracy là tỉ lệ $\hat{p} = k/n$, nên dùng khoảng Wilson với $z = 1.96$:

```math
\frac{\hat{p} + \frac{z^2}{2n}}{1 + \frac{z^2}{n}} \pm \frac{z}{1 + \frac{z^2}{n}} \sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}
```

Hai mô hình được chấm trên **cùng** 400 mẫu nên kết quả của chúng đi theo cặp. McNemar chỉ xét các mẫu mà đúng một mô hình trả lời đúng: $n_{01}$ mẫu chỉ MLP đúng, $n_{10}$ mẫu chỉ logistic đúng. Nếu hai mô hình có cùng xác suất đúng, mỗi mẫu bất đồng nghiêng về bên nào cũng với xác suất 1/2, nên khi cố định $m = n_{01} + n_{10}$:

```math
n_{10} \sim \mathrm{Bin}(m, 1/2), \qquad p = \min\left(1,\ 2\sum_{i=0}^{\min(n_{01}, n_{10})} \binom{m}{i} 2^{-m}\right)
```

```py
def wilson(k, n, z=Z95):
    """Khoảng tin cậy Wilson 95% cho tỉ lệ k/n."""
    ph = k / n
    center = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2))
    return center - half, center + half


def mcnemar_exact(n01, n10):
    """p-value hai phía, dựa trên Bin(n01 + n10, 1/2)."""
    m, k = n01 + n10, min(n01, n10)
    return min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2**m)
```

![Bên trái: accuracy và khoảng Wilson 95% của logistic GD 0.8925, MLP GD 0.9525, MLP Adam 0.9550. Bên phải: bảng 2 nhân 2 với 349 mẫu cả hai đúng, 8 mẫu chỉ logistic đúng, 33 mẫu chỉ MLP đúng, 10 mẫu cả hai sai](../figures/chung/ngay-29-danh-gia.png)

**Đọc kết quả.** MLP hơn 6.25 điểm phần trăm, khoảng tin cậy 95% xấp xỉ từ 3.2 đến 9.3 điểm. Với $p \approx 1.1 \times 10^{-4}$, ta bác bỏ giả thuyết hai mô hình có cùng xác suất đúng ở mức 5%.

**Giới hạn.** Kết luận chỉ áp dụng cho hai bộ trọng số đã huấn luyện này, trên phân phối dữ liệu này. McNemar không đo dao động do đổi seed khởi tạo hay đổi tập train, xem bài tập 6.

## 5. Code NumPy

Kết quả khi chạy `python scripts/du_an_ngay_29.py`:

```text
train (600, 2), test (400, 2), tỉ lệ lớp 1 trong test 0.530
gradient check logistic: đạt (ngưỡng 1e-7)
gradient check MLP: đạt (ngưỡng 1e-7)

mô hình        loss train  loss test     đúng     acc  KTC 95% Wilson
logistic, GD       0.3304     0.2745  357/400  0.8925  [0.8583, 0.9192]
MLP, GD            0.1794     0.1313  381/400  0.9525  [0.9270, 0.9694]
MLP, Adam          0.1606     0.1219  382/400  0.9550  [0.9300, 0.9713]

cả hai đúng 349, chỉ logistic đúng 8, chỉ MLP đúng 33, cả hai sai 10
MLP hơn logistic 0.0625, KTC 95% [0.0317, 0.0933]
McNemar chính xác: p = 1.1e-04
```

Loss test ở đây thấp hơn loss train cho cả ba mô hình. Đó là chuyện của riêng lần chia ngẫu nhiên này: 400 mẫu test tình cờ dễ hơn. Thông thường ta chờ đợi điều ngược lại.

Khối sau tự chạy được. Nó kiểm lại ví dụ ở mục 3 và cho thấy vì sao cần cross-entropy tính từ logit.

```python
import numpy as np

def forward(W1, b1, w2, b2, x):
    h = np.tanh(x @ W1 + b1)
    return h, h @ w2 + b2

softplus = lambda z: np.logaddexp(0, z)
x = np.array([1.0, 2.0])                     # nhãn y = 0 nên loss = softplus(z)
W1, b1 = np.array([[0.5, -1.0], [0.0, 0.5]]), np.zeros(2)
w2, b2 = np.array([1.0, 2.0]), 0.0

h, z = forward(W1, b1, w2, b2, x)
r = 1 / (1 + np.exp(-z))
D = r * w2 * (1 - h**2)
print("z, loss, r:", np.round([z, softplus(z), r], 4))
print("grad w2:", np.round(r * h, 4))
print("grad W1:", np.round(np.outer(x, D), 4).tolist())

lr = 0.1
_, z_new = forward(W1 - lr * np.outer(x, D), b1 - lr * D, w2 - lr * r * h, b2 - lr * r, x)
print("loss sau một bước:", round(float(softplus(z_new)), 4))

s = 1 / (1 + np.exp(-40.0))
with np.errstate(divide="ignore"):
    print("cách ngây thơ:", -np.log(1 - s), "| từ logit:", softplus(40.0))
```

```text
z, loss, r: [0.4621 0.9507 0.6135]
grad w2: [0.2835 0.    ]
grad W1: [[0.4825, 1.227], [0.965, 2.4541]]
loss sau một bước: 0.284
cách ngây thơ: inf | từ logit: 40.0
```

## 6. Lỗi thường gặp

- **Chuẩn hoá trước khi chia tập.** Trung bình và độ lệch chuẩn khi đó chứa thông tin của test (data leakage).
- **Trộn cỡ `(n,)` với `(n, 1)`.** `sigmoid(z) - y` lặng lẽ broadcast thành ma trận $n \times n$. Script giữ mọi nhãn và logit ở cỡ `(n,)`.
- **Quên hệ số $1/n$** trong gradient trong khi loss lấy trung bình. Gradient check bắt được ngay.
- **Cập nhật $\mathbf{w}_ 2$ rồi mới dùng nó để tính $\mathbf{D}$.** Phải tính xong mọi gradient rồi mới cập nhật.
- **Quên hiệu chỉnh bias trong Adam**, hoặc đếm $t$ từ 0 dẫn tới chia cho 0.
- **Chọn siêu tham số theo accuracy trên test.** Con số báo cáo sẽ lạc quan hơn thực tế.
- **Kết luận từ việc hai khoảng tin cậy có chồng nhau hay không.** Hai mô hình chấm trên cùng mẫu cần kiểm định theo cặp.

## 7. Bài tập

**Bài 1.** Đếm số tham số của logistic ($d = 2$) và của MLP ($d = 2$, $h = 16$).

<details><summary>Lời giải</summary>

Logistic: $2 + 1 = 3$. MLP: $\mathbf{W}_ 1$ có $2 \cdot 16 = 32$, $\mathbf{b}_ 1$ có 16, $\mathbf{w}_ 2$ có 16, $b_2$ có 1. Tổng 65.

</details>

**Bài 2.** Mô hình đúng 18 trên 20 mẫu. Tính khoảng 95% theo công thức chuẩn $\hat{p} \pm 1.96\sqrt{\hat{p}(1 - \hat{p})/n}$ và theo Wilson. Nên dùng khoảng nào?

<details><summary>Lời giải</summary>

$\hat{p} = 0.9$, sai số chuẩn $\sqrt{0.09/20} = 0.0671$, khoảng chuẩn là $[0.769,\ 1.031]$, vượt quá 1.

Wilson: $z^2 = 3.8416$, mẫu số $1 + 3.8416/20 = 1.1921$. Tâm $(0.9 + 0.0960)/1.1921 = 0.8356$. Nửa độ rộng $\frac{1.96}{1.1921}\sqrt{0.0045 + 0.0024} = 0.1366$. Khoảng $[0.699,\ 0.972]$.

Dùng Wilson: khoảng luôn nằm trong $[0, 1]$ và tỉ lệ phủ gần 95% hơn khi $n$ nhỏ hoặc $\hat{p}$ gần 0 hay 1.

</details>

**Bài 3.** Khởi tạo mọi tham số MLP bằng 0. Chứng minh rằng gradient descent chỉ thay đổi được $b_2$.

<details><summary>Lời giải</summary>

$\mathbf{W}_ 1 = \mathbf{0}, \mathbf{b}_ 1 = \mathbf{0}$ cho $\mathbf{H} = \tanh(\mathbf{0}) = \mathbf{0}$, nên $\nabla_{\mathbf{w}_ 2} L = \mathbf{H}^\top \mathbf{r} = \mathbf{0}$.

$\mathbf{w}_ 2 = \mathbf{0}$ cho $\mathbf{D} = \mathbf{0}$, nên gradient theo $\mathbf{W}_ 1$ và $\mathbf{b}_ 1$ cũng bằng 0.

Sau mỗi bước, ba khối này vẫn bằng 0 nên lập luận lặp lại (quy nạp). Chỉ $b_2$ đổi: mô hình đoán cùng một xác suất cho mọi mẫu, tiến về tỉ lệ lớp 1 trong train nếu $\eta$ đủ nhỏ.

</details>

**Bài 4.** Thay $\tanh$ bằng hàm đồng nhất. MLP có vẽ được biên cong không?

<details><summary>Lời giải</summary>

Không. Khi đó $\mathbf{z} = (\mathbf{X}\mathbf{W}_ 1 + \mathbf{1}\mathbf{b}_ 1^\top)\mathbf{w}_ 2 + b_2\mathbf{1} = \mathbf{X}(\mathbf{W}_ 1\mathbf{w}_ 2) + (\mathbf{b}_ 1^\top\mathbf{w}_ 2 + b_2)\mathbf{1}$.

Đây là logistic với $\mathbf{w} = \mathbf{W}_ 1\mathbf{w}_ 2$ và $b = \mathbf{b}_ 1^\top\mathbf{w}_ 2 + b_2$. Hợp của các phép affine vẫn là phép affine, nên cần hàm kích hoạt phi tuyến.

</details>

**Bài 5.** Dùng bootstrap 10 000 lần để tính khoảng 95% cho chênh lệch accuracy giữa MLP (Adam) và logistic. Phải lấy mẫu lại thế nào?

<details><summary>Lời giải</summary>

Lấy mẫu lại **chỉ số mẫu test**, dùng cùng chỉ số cho cả hai mô hình để giữ cấu trúc cặp. Đặt đoạn này trong thư mục `scripts/`:

```py
import numpy as np
from du_an_ngay_29 import run

r = run()
y = r["y_test"]
d = ((r["z_mlp"] > 0) == y).astype(float) - ((r["z_log"] > 0) == y)
idx = np.random.default_rng(0).integers(0, len(d), (10_000, len(d)))
print(np.quantile(d[idx].mean(axis=1), [0.025, 0.975]))
```

Kết quả $[0.0325,\ 0.0925]$, gần khoảng $[0.0317,\ 0.0933]$ mà script tính bằng xấp xỉ chuẩn.

</details>

**Bài 6.** Huấn luyện MLP (Adam) với 10 seed khởi tạo khác nhau trên cùng dữ liệu. Accuracy dao động bao nhiêu? Thí nghiệm này bổ sung gì cho McNemar?

<details><summary>Lời giải</summary>

Với `init_mlp(2, 16, np.random.default_rng(s))`, $s = 0, \dots, 9$, số mẫu đúng nằm trong khoảng 376 đến 382 trên 400, tức accuracy từ 0.940 đến 0.955. Cả 10 lần đều cao hơn logistic (357).

McNemar chỉ xét một cặp mô hình đã huấn luyện. Thí nghiệm này cho thấy kết luận không phụ thuộc một seed khởi tạo may mắn. Muốn nói về *thuật toán huấn luyện*, còn phải đổi cả tập train.

</details>

## 8. Tóm tắt

| Bước | Công thức | Ngày |
|---|---|---|
| Chuẩn hoá | $(x - \hat{\mu}_ {train}) / \hat{\sigma}_ {train}$ | 18, 27 |
| Loss từ logit | $\log(1 + e^z) - yz$ | 21, 23 |
| Gradient theo logit | $(\sigma(\mathbf{z}) - \mathbf{y})/n$ | 13 |
| Gradient logistic | $\mathbf{X}^\top \mathbf{r}$ | 13 |
| Gradient lớp ẩn | $\mathbf{X}^\top[(\mathbf{r}\mathbf{w}_ 2^\top) \odot (1 - \mathbf{H} \odot \mathbf{H})]$ | 14 |
| Gradient check | $[L(\theta + \varepsilon) - L(\theta - \varepsilon)] / (2\varepsilon)$ | 8, 13 |
| Cập nhật GD | $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla L$ | 27 |
| So sánh theo cặp | $n_{10} \sim \mathrm{Bin}(n_{01} + n_{10}, 1/2)$ dưới $H_0$ | 25 |

## 9. Đọc thêm

- MML, chương 5 (giải tích vector) và chương 7 (tối ưu): [mml-book.github.io](https://mml-book.github.io/).
- DL, chương 6 (mạng truyền thẳng và backprop): [deeplearningbook.org](https://www.deeplearningbook.org/).
- Adam: [Kingma, Ba (2014)](https://arxiv.org/abs/1412.6980).
- Parr18: [The Matrix Calculus You Need For Deep Learning](https://arxiv.org/abs/1802.01528).

---

Bài trước: [Ngày 28](../tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md) · Bài sau: [Ngày 30, ôn tập cuối khoá](ngay-30-on-tap-cuoi-khoa.md) · [Lộ trình](../lo-trinh.md)
