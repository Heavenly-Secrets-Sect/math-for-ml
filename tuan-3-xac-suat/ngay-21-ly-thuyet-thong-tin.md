# Ngày 21: Lý thuyết thông tin

> **Học xong bài này bạn làm được:** tính entropy, cross-entropy, KL và thông tin tương hỗ, giải thích vì sao tối thiểu cross-entropy là đưa mô hình lại gần dữ liệu, viết softmax cross-entropy ổn định số, hiểu KL trong VAE và information gain trong cây quyết định.
>
> **Cần học trước:** [Ngày 18](ngay-18-ky-vong-phuong-sai.md) (kỳ vọng, Jensen), [Ngày 17](ngay-17-bien-ngau-nhien-phan-phoi.md) (categorical), [Ngày 12](../tuan-2-giai-tich/ngay-12-jacobian-hessian.md) (softmax Jacobian).

## 1. Trực giác

"Hôm nay mặt trời mọc" không cho bạn thông tin gì. "Hôm nay Sài Gòn có tuyết" cho rất nhiều. Kết quả càng hiếm, khi xảy ra càng mang nhiều thông tin.

Ta muốn một hàm đo lượng tin $I(p)$ của kết quả có xác suất $p$, sao cho:

- kết quả chắc chắn cho 0: $I(1) = 0$
- càng hiếm càng nhiều tin
- hai kết quả **độc lập** cho tổng lượng tin: $I(p_1 p_2) = I(p_1) + I(p_2)$

Hàm biến tích thành tổng là logarit. Vậy $I(p) = -\log p$.

![Lượng tin tăng khi xác suất giảm, và entropy của Bernoulli đạt cực đại tại 0.5](../figures/tuan-3/ngay-21-entropy.png)

**Đơn vị.** Dùng $\log_2$ thì đơn vị là **bit**, dùng logarit tự nhiên thì đơn vị là **nat**. $1$ nat $= \log_2 e \approx 1.443$ bit. PyTorch và TensorFlow tính cross-entropy bằng nat. Trong bài, $\log$ là logarit tự nhiên trừ khi ghi $\log_2$.

## 2. Khái niệm

Dưới đây $p$ và $q$ là hai phân phối rời rạc trên cùng một tập giá trị. Quy ước $0 \log 0 = 0$, vì $t\log t \to 0$ khi $t \to 0^+$.

### 2.1. Entropy

**Entropy** là lượng tin trung bình của một lần quan sát:

```math
H(p) = \mathbb{E}_{x \sim p}[-\log p(x)] = -\sum_x p(x)\log p(x)
```

Nó đo độ bất định của phân phối. Với $K$ giá trị:

```math
0 \le H(p) \le \log K
```

Bằng 0 khi một giá trị có xác suất 1. Bằng $\log K$ khi phân phối đều. **Chứng minh chặn trên** bằng Jensen cho hàm lõm $\log$, lấy tổng trên các $x$ có $p(x) \gt 0$:

```math
H(p) = \mathbb{E}\left[\log\frac{1}{p(x)}\right] \le \log \mathbb{E}\left[\frac{1}{p(x)}\right] = \log \sum_{x:\,p(x)>0} 1 \le \log K
```

Entropy (bit) cũng là chặn dưới của số bit trung bình mỗi ký hiệu cần để mã hoá không mất mát dữ liệu lấy từ $p$.

### 2.2. Cross-entropy

Dữ liệu thật theo $p$, nhưng ta dùng mô hình $q$ để gán lượng tin. Trung bình phải trả:

```math
H(p, q) = -\sum_x p(x)\log q(x)
```

Trọng số lấy từ $p$ (thực tế xảy ra gì), log lấy từ $q$ (ta tin gì). Nếu có $x$ mà $p(x) \gt 0$ nhưng $q(x) = 0$ thì $H(p, q) = \infty$: mô hình nói "không thể" với điều đã xảy ra.

### 2.3. Phân kỳ KL

Phần trả **thừa** vì dùng $q$ thay cho $p$ là **phân kỳ Kullback–Leibler**:

```math
\mathrm{KL}(p \,\Vert\, q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = H(p, q) - H(p)
```

**KL không âm**, và bằng 0 khi và chỉ khi $p = q$. Chứng minh bằng Jensen, tổng lấy trên các $x$ có $p(x) \gt 0$:

```math
-\mathrm{KL}(p \,\Vert\, q) = \sum_x p(x)\log\frac{q(x)}{p(x)} \le \log \sum_x p(x)\frac{q(x)}{p(x)} = \log\sum_x q(x) \le \log 1 = 0
```

Dấu bằng: vì $\log$ lõm ngặt, dấu $\le$ thứ nhất là đẳng thức chỉ khi $q(x)/p(x)$ bằng cùng một hằng số $c$ tại mọi $x$ có $p(x) \gt 0$. Dấu $\le$ thứ hai là đẳng thức chỉ khi tổng các $q(x)$ đó bằng 1, nên $c = 1$, tức $p = q$.

```mermaid
flowchart LR
  H["H(p)<br/>entropy của dữ liệu<br/>không phụ thuộc mô hình"]:::h -->|"cộng"| CE["H(p, q)<br/>cross-entropy<br/>hàm mất mát"]:::ce
  KL["KL(p ‖ q) ≥ 0<br/>phần trả thừa<br/>vì mô hình sai"]:::kl -->|"cộng"| CE
  CE -->|"giảm bằng gradient descent<br/>trong khi H(p) đứng yên"| T["KL giảm<br/>q tiến gần p"]:::kq
  classDef h fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef kl fill:#f47230,color:#191919,stroke:#b8480f
  classDef ce fill:#00b894,color:#191919,stroke:#00705a
  classDef kq fill:#f2a600,color:#191919,stroke:#9a6900
```

### 2.4. KL không đối xứng

$\mathrm{KL}(p \Vert q) \neq \mathrm{KL}(q \Vert p)$ nói chung, nên KL **không phải khoảng cách**. Hình dưới khớp một Gauss $Q$ vào $P$ có hai đỉnh, theo hai chiều.

![Tối thiểu KL thuận cho Gauss rộng phủ hai đỉnh, tối thiểu KL ngược cho Gauss hẹp bám một đỉnh](../figures/tuan-3/ngay-21-kl-khong-doi-xung.png)

- **KL thuận** $\mathrm{KL}(P \Vert Q)$ phạt nặng khi $P$ có khối lượng mà $Q$ gần 0. Kết quả: $Q$ trải rộng để phủ hết. Huấn luyện bằng likelihood thuộc loại này.
- **KL ngược** $\mathrm{KL}(Q \Vert P)$ phạt nặng khi $Q$ đặt khối lượng vào nơi $P$ gần 0. Kết quả: $Q$ chọn một đỉnh. Variational inference thuộc loại này. Đỉnh bên trái cho kết quả tốt ngang đỉnh bên phải.

### 2.5. Entropy có điều kiện và thông tin tương hỗ

**Entropy có điều kiện** là độ bất định còn lại của $Y$ sau khi biết $X$, lấy trung bình theo $X$:

```math
H(Y \mid X) = \sum_x p(x)\,H(Y \mid X = x)
```

**Thông tin tương hỗ** (mutual information) là lượng bất định giảm được:

```math
I(X; Y) = H(Y) - H(Y \mid X) = \mathrm{KL}\left(p(x, y) \,\Vert\, p(x)p(y)\right)
```

Từ dạng KL: $I(X;Y) \ge 0$, đối xứng, và bằng 0 **khi và chỉ khi** $X, Y$ độc lập. Đây là ưu điểm so với tương quan: nó thấy cả quan hệ phi tuyến.

### 2.6. Biến liên tục

Thay tổng bằng tích phân được **entropy vi phân** $h(p) = -\int p(x)\log p(x) dx$. Nó **có thể âm** (mật độ có thể lớn hơn 1) và thay đổi khi đổi đơn vị đo. $\mathcal{N}(\mu, \sigma^2)$ có $h = \frac{1}{2}\log(2\pi e\sigma^2)$. KL giữa hai mật độ thì vẫn không âm và không đổi khi đổi đơn vị.

Hai Gauss một chiều:

```math
\mathrm{KL}\left(\mathcal{N}(\mu_1, \sigma_1^2) \,\Vert\, \mathcal{N}(\mu_2, \sigma_2^2)\right) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}
```

### 2.7. Softmax

Mạng cho ra vector số thực tuỳ ý $\mathbf{z} \in \mathbb{R}^K$, gọi là **logit**. **Softmax** đổi nó thành phân phối:

```math
q_k = \frac{e^{z_k / T}}{\sum_{j=1}^{K} e^{z_j / T}}
```

$T \gt 0$ là **nhiệt độ**, mặc định 1. $T$ nhỏ làm phân phối nhọn, $T$ lớn làm nó gần đều. Cộng cùng một hằng số vào mọi logit không đổi kết quả.

![Bên trái: binary cross-entropy theo xác suất dự đoán. Bên phải: softmax với ba nhiệt độ](../figures/tuan-3/ngay-21-cross-entropy-softmax.png)

## 3. Ví dụ tính tay

**Ví dụ 1. Entropy, cross-entropy, KL.** $p = (0.5, 0.25, 0.25)$, $q = (1/3, 1/3, 1/3)$, dùng $\log_2$:

- $H(p) = 0.5 \cdot 1 + 0.25 \cdot 2 + 0.25 \cdot 2 = 1.5$ bit.
- $H(p, q) = \log_2 3 \approx 1.585$ bit.
- $\mathrm{KL}(p \Vert q) = 1.585 - 1.5 = 0.085$ bit.
- Chiều ngược: $\mathrm{KL}(q \Vert p) = \frac{1}{3}\left(\log_2\frac{2}{3} + 2\log_2\frac{4}{3}\right) \approx \frac{-0.585 + 0.830}{3} \approx 0.082$ bit. Khác nhau, dù ở đây khá gần.

**Ví dụ 2. Softmax cross-entropy.** Logit $\mathbf{z} = (2, 1, 0)$, lớp đúng là lớp 2.

- $e^2 \approx 7.389$, $e^1 \approx 2.718$, $e^0 = 1$, tổng $11.107$.
- $q \approx (0.665, 0.245, 0.090)$.
- Mất mát: $-\log 0.2447 \approx 1.408$ nat.

**Ví dụ 3. Information gain.** Nút có 8 mẫu, 4 dương 4 âm: $H = 1$ bit. Chia thành trái (3 dương, 1 âm) và phải (1 dương, 3 âm). Mỗi bên có

```math
H = -0.75\log_2 0.75 - 0.25\log_2 0.25 \approx 0.811
```

Entropy còn lại $\frac{4}{8} \cdot 0.811 + \frac{4}{8} \cdot 0.811 = 0.811$. Độ lợi $1 - 0.811 = 0.189$ bit. Đây là thông tin tương hỗ giữa câu hỏi chia và nhãn, tính trên dữ liệu ở nút.

## 4. Ứng dụng trong ML

**Hàm mất mát phân loại.** Nhãn one-hot $\mathbf{y}$ có 1 tại lớp đúng $c$. Khi đó $H(\mathbf{y}, \mathbf{q}) = -\log q_c$, và $H(\mathbf{y}) = 0$ nên cross-entropy bằng luôn KL. Lấy trung bình trên tập dữ liệu ta được âm log-likelihood của mô hình (Ngày 23).

**Gradient gọn bất ngờ.** Với $T = 1$, $\ell = -z_c + \log\sum_j e^{z_j}$. Đạo hàm theo $z_k$:

```math
\frac{\partial \ell}{\partial z_k} = q_k - y_k
```

Dự đoán trừ nhãn. Khi mô hình tự tin sai, gradient gần $\pm 1$, không bị bão hoà. Dùng MSE trên đầu ra sigmoid thì gradient có thêm thừa số $q(1-q)$, gần 0 đúng lúc sai nặng nhất.

**Mức gốc để kiểm tra.** Mô hình $K$ lớp mới khởi tạo thường cho gần phân phối đều, nên mất mát ban đầu khoảng $\log K$. Với 10 lớp là 2.303 nat. Thấy số khác xa, hãy tìm lỗi trong code.

**Perplexity** của mô hình ngôn ngữ là $e^{\mathrm{CE}}$ với CE tính bằng nat trên mỗi token. Perplexity 20 nghĩa là trung bình mô hình phân vân như chọn đều giữa 20 token.

**VAE** thêm số hạng kéo phân phối mã ẩn về $\mathcal{N}(0, 1)$. Thay $\mu_2 = 0, \sigma_2 = 1$ vào công thức KL hai Gauss, mỗi chiều cho

```math
\mathrm{KL} = \frac{1}{2}\left(\mu^2 + \sigma^2 - 1 - \log\sigma^2\right)
```

**Knowledge distillation** cho mô hình nhỏ bắt chước softmax nhiệt độ cao của mô hình lớn, đo bằng KL.

## 5. Code NumPy

```python
import numpy as np

def entropy(p, log=np.log):
    p = np.asarray(p, float)
    p = p[p > 0]                      # quy ước 0 log 0 = 0
    return -(p * log(p)).sum()

def kl(p, q, log=np.log):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return (p[m] * log(p[m] / q[m])).sum()

p, q = [0.5, 0.25, 0.25], [1 / 3, 1 / 3, 1 / 3]
print(f"H(p) = {entropy(p, np.log2):.3f} bit = {entropy(p):.3f} nat")
print(f"KL(p||q) = {kl(p, q, np.log2):.4f} bit, KL(q||p) = {kl(q, p, np.log2):.4f} bit")

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)   # logit lớn nhất thành 0, exp không tràn
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

z, c = np.array([2.0, 1.0, 0.0]), 1
loss = lambda z: -log_softmax(z)[c]
grad = np.exp(log_softmax(z)) - np.eye(3)[c]
num = [(loss(z + 1e-5 * e) - loss(z - 1e-5 * e)) / 2e-5 for e in np.eye(3)]
print(f"loss = {loss(z):.4f}, gradient = {np.round(grad, 4)}, sai phân = {np.round(num, 4)}")
print("logit rất lớn vẫn ổn:", log_softmax(np.array([1000.0, 0.0])))

# Thông tin tương hỗ thấy quan hệ mà tương quan bỏ sót: Y = X^2, X đều trên {-1, 0, 1}
joint = np.array([[0, 1 / 3], [1 / 3, 0], [0, 1 / 3]])     # hàng x = -1, 0, 1; cột y = 0, 1
prod = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
print(f"I(X;Y) = {kl(joint.ravel(), prod.ravel(), np.log2):.3f} bit, trong khi Cov(X,Y) = 0")

# KL của VAE: công thức so với Monte Carlo, mu = 1, sigma = 0.5
rng = np.random.default_rng(21)
mu, s = 1.0, 0.5
x = rng.normal(mu, s, 1_000_000)
mc = (-np.log(s) - 0.5 * ((x - mu) / s) ** 2 + 0.5 * x**2).mean()
print(f"KL VAE: công thức {0.5 * (mu**2 + s**2 - 1 - np.log(s**2)):.3f}, Monte Carlo {mc:.3f}")
```

```text
H(p) = 1.500 bit = 1.040 nat
KL(p||q) = 0.0850 bit, KL(q||p) = 0.0817 bit
loss = 1.4076, gradient = [ 0.6652 -0.7553  0.09  ], sai phân = [ 0.6652 -0.7553  0.09  ]
logit rất lớn vẫn ổn: [    0. -1000.]
I(X;Y) = 0.918 bit, trong khi Cov(X,Y) = 0
KL VAE: công thức 0.818, Monte Carlo 0.818
```

## 6. Lỗi thường gặp

- **Đưa xác suất vào hàm cần logit.** `CrossEntropyLoss` của PyTorch đã có log-softmax bên trong. Thêm softmax trước đó khiến softmax bị áp dụng hai lần.
- **Tính `log(softmax(z))` theo hai bước.** Xác suất có thể thành 0 và log thành $-\infty$. Dùng log-softmax với phép trừ max.
- **Nhầm bit với nat.** So sánh với bài báo phải biết họ dùng cơ số nào.
- **Gọi KL là khoảng cách** rồi đổi chỗ hai đối số tuỳ ý.
- **Coi loss gần 0 là đích.** Nếu nhãn có nhiễu, giá trị kỳ vọng thấp nhất đạt được là $H(p) \gt 0$. Xuống dưới mức đó trên tập huấn luyện là dấu hiệu học thuộc.
- **Hiểu xác suất softmax là độ tin cậy đã hiệu chỉnh.** Mạng sâu có thể cho 0.99 mà vẫn sai nhiều hơn 1%.

## 7. Bài tập

**Bài 1.** Tính entropy (bit) của: đồng xu cân đối, xúc xắc 8 mặt cân đối, phân phối $(0.9, 0.1)$.

<details>
<summary>Lời giải</summary>

$1$ bit. $\log_2 8 = 3$ bit. $-0.9\log_2 0.9 - 0.1\log_2 0.1 \approx 0.137 + 0.332 = 0.469$ bit.

</details>

**Bài 2.** Lớp đúng là lớp 1. Mô hình A cho $(0.6, 0.4)$, mô hình B cho $(0.99, 0.01)$, mô hình C cho $(0.01, 0.99)$. Tính cross-entropy (nat) từng mô hình. Accuracy có phân biệt A với B không?

<details>
<summary>Lời giải</summary>

A: $-\log 0.6 \approx 0.511$. B: $-\log 0.99 \approx 0.010$. C: $-\log 0.01 \approx 4.605$. A và B đều đoán đúng lớp nên accuracy như nhau, cross-entropy thì thưởng B vì tự tin đúng.

</details>

**Bài 3.** $p(0,0) = p(1,1) = 0.4$, $p(0,1) = p(1,0) = 0.1$. Tính $I(X; Y)$ theo bit.

<details>
<summary>Lời giải</summary>

Hai biên đều là $(0.5, 0.5)$, tích biên mỗi ô $0.25$.

$\displaystyle I = 0.8\log_2\frac{0.4}{0.25} + 0.2\log_2\frac{0.1}{0.25} \approx 0.8 \cdot 0.678 - 0.2 \cdot 1.322 \approx 0.278$

Kiểm tra: $H(Y) - H(Y \mid X) = 1 - H\big((0.8, 0.2)\big) \approx 1 - 0.722 = 0.278$ bit.

</details>

**Bài 4.** Chứng minh $\partial \ell / \partial z_k = q_k - y_k$ với $\ell = -z_c + \log\sum_j e^{z_j}$. Tổng các thành phần gradient bằng bao nhiêu, vì sao?

<details>
<summary>Lời giải</summary>

Số hạng đầu cho $-1$ nếu $k = c$, 0 nếu khác, tức $-y_k$. Số hạng sau: $\frac{e^{z_k}}{\sum_j e^{z_j}} = q_k$. Cộng lại được $q_k - y_k$.

Tổng: $\sum_k q_k - \sum_k y_k = 1 - 1 = 0$. Lý do: cộng cùng một hằng số vào mọi logit không đổi mất mát, nên đạo hàm theo hướng $(1, \dots, 1)$ bằng 0.

</details>

**Bài 5.** Nhãn thật ngẫu nhiên: với đầu vào $x$ nào đó, $P(y=1 \mid x) = 0.8$. Mô hình cho $q$. Viết mất mát kỳ vọng theo $q$, tìm $q$ tối ưu và giá trị nhỏ nhất (nat).

<details>
<summary>Lời giải</summary>

$L(q) = -0.8\log q - 0.2\log(1-q)$. Đạo hàm $-\frac{0.8}{q} + \frac{0.2}{1-q} = 0$ cho $q = 0.8$. Hàm lồi nên đó là cực tiểu. Giá trị: $H\big((0.8, 0.2)\big) \approx 0.500$ nat. Vậy cross-entropy khuyến khích báo đúng xác suất thật, và mất mát không thể thấp hơn entropy của nhãn.

</details>

**Bài 6.** Tính $\mathrm{KL}(\mathcal{N}(0, 1) \Vert \mathcal{N}(0, 4))$ và chiều ngược lại. Nhớ 4 là phương sai.

<details>
<summary>Lời giải</summary>

$\sigma_1 = 1, \sigma_2 = 2$: $\log 2 + \frac{1}{8} - \frac{1}{2} \approx 0.693 - 0.375 = 0.318$ nat.

Chiều ngược: $\log\frac{1}{2} + \frac{4}{2} - \frac{1}{2} \approx -0.693 + 1.5 = 0.807$ nat. Dùng Gauss hẹp để mô tả dữ liệu rộng tốn kém hơn, vì nó gán mật độ quá nhỏ cho các điểm xa.

</details>

## 8. Tóm tắt

| Đại lượng | Công thức | Ghi nhớ |
|---|---|---|
| Lượng tin | $-\log p(x)$ | hiếm thì nhiều tin |
| Entropy | $-\sum_x p\log p$ | từ 0 đến $\log K$ |
| Cross-entropy | $-\sum_x p\log q$ | bằng $H(p) + \mathrm{KL}(p \Vert q)$ |
| KL | $\sum_x p\log(p/q)$ | không âm, không đối xứng |
| Thông tin tương hỗ | $H(Y) - H(Y \mid X)$ | bằng 0 khi và chỉ khi độc lập |
| Softmax | $e^{z_k}/\sum_j e^{z_j}$ | tính qua log-softmax |
| Gradient theo logit | $q_k - y_k$ | dự đoán trừ nhãn |
| KL của VAE | $\frac{1}{2}(\mu^2 + \sigma^2 - 1 - \log\sigma^2)$ | mỗi chiều ẩn, đơn vị nat |

## 9. Đọc thêm

- Goodfellow và cộng sự, [Deep Learning](https://www.deeplearningbook.org/), chương 3: lý thuyết thông tin. Chương 6: đầu ra softmax và hàm mất mát.
- Murphy, [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html): entropy, KL, thông tin tương hỗ.
- [MML](https://mml-book.github.io/), chương 6: nền tảng xác suất của các đại lượng trên.
- Học tiếp ở phụ lục: [Ổn định số](../phu-luc/on-dinh-so.md).

---

Bài trước: [Ngày 20: Luật số lớn, định lý giới hạn trung tâm và Monte Carlo](ngay-20-luat-so-lon-gioi-han-trung-tam.md) | Bài sau: [Ngày 22: Thống kê mô tả và ước lượng điểm](../tuan-4-thong-ke-toi-uu/ngay-22-thong-ke-mo-ta-uoc-luong.md)
