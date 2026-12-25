# Ngày 14: Lan truyền ngược và đồ thị tính toán

> **Học xong bạn làm được:** vẽ đồ thị tính toán và lan truyền ngược bằng tay, viết backprop cho MLP 2 lớp với đủ kích thước, giải thích vì sao autograd dùng reverse mode và vì sao gradient biến mất trong mạng sâu.
> **Cần học trước:** [ngày 13](ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md).

## 1. Trực giác

Mạng nơ-ron là một chuỗi phép tính nhỏ nối nhau. Mỗi phép tính biết đạo hàm *của riêng nó*. Lan truyền ngược (backpropagation) là cách ghép các đạo hàm nhỏ đó bằng quy tắc chuỗi, đi từ mất mát về tham số, và **dùng lại** kết quả trung gian thay vì tính lại.

Hãy hình dung việc truy trách nhiệm. Mất mát lớn. Đầu ra chịu bao nhiêu trách nhiệm? Từ đó, lớp ẩn chịu bao nhiêu? Rồi từng trọng số chịu bao nhiêu? Mỗi nút nhận "phần trách nhiệm" từ phía sau, nhân với độ nhạy của mình, rồi chuyển về phía trước.

## 2. Khái niệm

### Đồ thị tính toán

Đồ thị tính toán (computational graph) là đồ thị có hướng, không có chu trình. Nút là giá trị, cạnh là quan hệ "được dùng để tính". Ví dụ một nơ-ron với mất mát bình phương: $u = wx$, $z = u + b$, $a = \sigma(z)$, $e = a - y$, $\ell = e^2$. Cho $w = 1$, $x = 2$, $b = -1$, $y = 1$.

```mermaid
flowchart LR
  w["w<br/>giá trị 1<br/>gradient -0,2115"]:::p --> u["u = w · x<br/>giá trị 2<br/>gradient -0,1058"]:::v
  x["x<br/>giá trị 2<br/>gradient -0,1058"]:::d --> u
  u --> z["z = u + b<br/>giá trị 1<br/>gradient -0,1058"]:::v
  b["b<br/>giá trị -1<br/>gradient -0,1058"]:::p --> z
  z --> a["a = sigmoid(z)<br/>giá trị 0,7311<br/>gradient -0,5379"]:::v
  a --> e["e = a - y<br/>giá trị -0,2689<br/>gradient -0,5379"]:::v
  y["y<br/>giá trị 1"]:::d --> e
  e --> l["loss = e²<br/>giá trị 0,0723<br/>gradient 1"]:::l
  l -.->|"nhân 2e = -0,5379"| e
  e -.->|"nhân 1"| a
  a -.->|"nhân a(1-a) = 0,1966"| z
  z -.->|"nhân 1"| u
  u -.->|"nhân x = 2"| w
  classDef p fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef d fill:#f3f3f3,color:#191919,stroke:#9a9a9a
  classDef v fill:#fdece2,color:#191919,stroke:#f47230
  classDef l fill:#f47230,color:#191919,stroke:#b8480f
```

"Gradient" ở mỗi nút là đạo hàm của mất mát theo nút đó. Mũi tên liền là chiều tính xuôi (forward), mũi tên đứt là chiều ngược (backward).

### Thuật toán

1. **Forward:** tính giá trị từng nút theo thứ tự, lưu những giá trị sẽ cần khi đi ngược.
2. Đặt gradient của nút mất mát bằng 1, các nút khác bằng 0.
3. **Backward:** duyệt nút theo thứ tự ngược. Mỗi nút gửi về từng đầu vào: *gradient của nó nhân đạo hàm cục bộ*.
4. Nút được dùng ở nhiều chỗ thì **cộng dồn** gradient nhận được. Đây chính là phép cộng theo đường đi của ngày 13.

### Jacobian–vector product và hai chế độ

Cho hàm hợp $\mathbf{f} = \mathbf{f}_ 3 \circ \mathbf{f}_ 2 \circ \mathbf{f}_ 1$ từ $\mathbb{R}^d$ đến $\mathbb{R}^m$, $\mathbf{J} = \mathbf{J}_ 3\mathbf{J}_ 2\mathbf{J}_ 1$. Nhân từ phải sang trái hay từ trái sang phải đều ra cùng kết quả, nhưng chi phí khác nhau xa.

| | Forward mode | Reverse mode |
|---|---|---|
| Phép tính cơ bản | JVP: $\mathbf{J}\mathbf{v}$, $(m \times d)(d \times 1)$ | VJP: $\mathbf{J}^\top\mathbf{u}$, $(d \times m)(m \times 1)$ |
| Một lượt cho ra | một **cột** của $\mathbf{J}$ (khi $\mathbf{v} = \mathbf{e}_ j$) | một **hàng** của $\mathbf{J}$ (khi $\mathbf{u} = \mathbf{e}_ i$) |
| Số lượt cho cả $\mathbf{J}$ | $d$ (số đầu vào) | $m$ (số đầu ra) |
| Bộ nhớ | không cần lưu các bước trước | phải lưu giá trị trung gian |
| Hợp khi | ít đầu vào, nhiều đầu ra | nhiều đầu vào, ít đầu ra |

VJP viết đầy đủ là vector–Jacobian product, $\mathbf{u}^\top\mathbf{J}$; ta dùng dạng chuyển vị để được vector cột.

Huấn luyện mạng có $d$ hàng triệu tham số nhưng $m = 1$ mất mát. Một lượt reverse cho **toàn bộ** gradient, tốn cỡ vài lần một lượt forward. Forward mode hoặc sai phân số cần cỡ $d$ lượt. Backprop chính là reverse mode áp dụng cho hàm có một đầu ra.

Điểm mấu chốt: **không cần lập ma trận Jacobian**. Mỗi phép toán chỉ cần biết cách tính $\mathbf{J}^\top\mathbf{u}$.

| Phép toán | Nhận gradient $\mathbf{G}$ của đầu ra, trả về |
|---|---|
| $\mathbf{Y} = \mathbf{A} + \mathbf{B}$ (cùng cỡ) | $\mathbf{G}$ cho cả hai |
| $\mathbf{Y} = \mathbf{A} \odot \mathbf{B}$ (nhân từng phần tử) | $\mathbf{G}\odot\mathbf{B}$ cho $\mathbf{A}$; $\mathbf{G}\odot\mathbf{A}$ cho $\mathbf{B}$ |
| $\mathbf{Y} = \phi(\mathbf{Z})$ từng phần tử | $\mathbf{G}\odot\phi'(\mathbf{Z})$ |
| $\mathbf{Y} = \mathbf{X}\mathbf{W}$ | $\mathbf{X}^\top\mathbf{G}$ cho $\mathbf{W}$; $\mathbf{G}\mathbf{W}^\top$ cho $\mathbf{X}$ |

### Backprop cho MLP 2 lớp

Phân loại nhị phân: $n$ mẫu, $d$ đặc trưng, $m$ nơ-ron ẩn, một đầu ra. $\mathbf{y} \in \mathbb{R}^{n}$ là nhãn 0 hoặc 1. Tham số: $\mathbf{W}_ 1 \in \mathbb{R}^{d \times m}$, $\mathbf{b}_ 1 \in \mathbb{R}^{m}$, $\mathbf{w}_ 2 \in \mathbb{R}^{m}$, $b_2 \in \mathbb{R}$. Vector $\mathbf{1} \in \mathbb{R}^n$ gồm toàn số 1.

**Forward**

| Bước | Công thức | Kích thước |
|---|---|---|
| 1 | $\mathbf{Z}_ 1 = \mathbf{X}\mathbf{W}_ 1 + \mathbf{1}\mathbf{b}_ 1^\top$ | $n \times m$ |
| 2 | $\mathbf{H} = \phi(\mathbf{Z}_ 1)$ | $n \times m$ |
| 3 | $\mathbf{z}_ 2 = \mathbf{H}\mathbf{w}_ 2 + b_2\mathbf{1}$ | $n \times 1$ |
| 4 | $\mathbf{p} = \sigma(\mathbf{z}_ 2)$, $L$ là cross-entropy trung bình | $n \times 1$, số |

**Backward**

| Bước | Công thức | Kích thước |
|---|---|---|
| 4 | $\boldsymbol{\delta}_ 2 = \nabla_{\mathbf{z}_ 2}L = \frac1n(\mathbf{p}-\mathbf{y})$ | $n \times 1$ |
| 3 | $\nabla_{\mathbf{w}_ 2}L = \mathbf{H}^\top\boldsymbol{\delta}_ 2$ | $(m \times n)(n \times 1)$ |
| 3 | $\partial L/\partial b_2 = \mathbf{1}^\top\boldsymbol{\delta}_ 2$ | $(1 \times n)(n \times 1)$ |
| 3 | $\nabla_{\mathbf{H}}L = \boldsymbol{\delta}_ 2\mathbf{w}_ 2^\top$ | $(n \times 1)(1 \times m)$ |
| 2 | $\boldsymbol{\Delta}_ 1 = \nabla_{\mathbf{Z}_ 1}L = \nabla_{\mathbf{H}}L \odot \phi'(\mathbf{Z}_ 1)$ | $n \times m$ |
| 1 | $\nabla_{\mathbf{W}_ 1}L = \mathbf{X}^\top\boldsymbol{\Delta}_ 1$ | $(d \times n)(n \times m)$ |
| 1 | $\nabla_{\mathbf{b}_ 1}L = \boldsymbol{\Delta}_ 1^\top\mathbf{1}$ | $(m \times n)(n \times 1)$ |

Mỗi gradient cùng cỡ với tham số của nó. $\boldsymbol{\delta}_ 2$ tính một lần, dùng ba lần.

### Vanishing và exploding gradient

Mạng sâu: $\mathbf{h}_ l = \phi(\mathbf{W}_ l^\top\mathbf{h}_ {l-1})$ với $\mathbf{h}_ l$ là vector cột đầu ra lớp $l$. Đặt $\mathbf{z}_ l = \mathbf{W}_ l^\top\mathbf{h}_ {l-1}$. Gradient đi qua một lớp:

```math
\nabla_{\mathbf{h}_{l-1}}L = \mathbf{W}_l\,\mathrm{diag}(\phi'(\mathbf{z}_l))\,\nabla_{\mathbf{h}_l}L
\quad\Rightarrow\quad
\lVert\nabla_{\mathbf{h}_{l-1}}L\rVert \le \lVert\mathbf{W}_l\rVert_2 \cdot \max_i\lvert\phi'(z_{l,i})\rvert \cdot \lVert\nabla_{\mathbf{h}_l}L\rVert
```

$\lVert\mathbf{W}_ l\rVert_2$ là singular value lớn nhất. Đi qua $k$ lớp là nhân $k$ thừa số. Với sigmoid, $\phi' \le 1/4$, nên nếu chuẩn các ma trận trọng số không vượt quá 1 thì gradient không vượt quá $(1/4)^k$ lần gradient ban đầu. Sau 10 lớp còn dưới một phần triệu. Đó là **vanishing gradient**: lớp gần đầu vào gần như không học. Ngược lại, nếu mỗi lớp thực sự phóng to gradient (hệ số phóng thường lớn hơn 1) thì ta có **exploding gradient**. Chặn trên lớn hơn 1 chỉ cho biết điều này có thể xảy ra, chưa chắc đã xảy ra.

![Chuẩn gradient theo số lớp đã đi ngược: sigmoid giảm theo cấp số nhân gần đường 0.25 mũ k, tanh giảm chậm, ReLU với khởi tạo He gần như không đổi](../figures/tuan-2/ngay-14-vanishing-gradient.png)

Cách khắc phục, và vì sao có tác dụng:

- **ReLU**: đạo hàm bằng 1 ở phía dương, không co gradient.
- **Khởi tạo đúng cỡ**: phương sai $1/m$ (kiểu Xavier khi hai lớp cùng rộng $m$) cho tanh, $2/m$ (He) cho ReLU, giữ chuẩn tín hiệu ổn định qua các lớp.
- **Kết nối tắt** (residual): $\mathbf{h}_ l = \mathbf{h}_ {l-1} + \mathbf{g}(\mathbf{h}_ {l-1})$ có Jacobian $\mathbf{I} + \mathbf{J}_ {\mathbf{g}}$. Thành phần $\mathbf{I}$ cho gradient một đường đi thẳng.
- **Chuẩn hoá** theo batch hoặc theo lớp giữ $\mathbf{z}_ l$ ở vùng chưa bão hoà. **Gradient clipping** xử lý exploding, không xử lý vanishing.

## 3. Ví dụ tính tay

MLP với ReLU, một mẫu, mất mát $L = \frac12(\hat{y} - y)^2$, đầu ra tuyến tính, không có bias. Viết mẫu dạng hàng, $n = 1$:

```math
\mathbf{X} = \begin{pmatrix} 1 & 2 \end{pmatrix},\quad
\mathbf{W}_1 = \begin{pmatrix} 1 & -1 \\ 0.5 & 0 \end{pmatrix},\quad
\mathbf{w}_2 = \begin{pmatrix} 1 \\ -1 \end{pmatrix},\quad y = 3
```

**Forward**

1. $\mathbf{Z}_ 1 = \mathbf{X}\mathbf{W}_ 1 = (1 + 1,\ -1 + 0) = (2,\ -1)$
2. $\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}_ 1) = (2,\ 0)$
3. $\hat{y} = 2 \cdot 1 + 0 \cdot (-1) = 2$, $L = \frac12(2-3)^2 = 0.5$

**Backward**

1. $\delta_2 = \hat{y} - y = -1$
2. $\nabla_{\mathbf{w}_ 2}L = \mathbf{H}^\top\delta_2 = (-2, 0)^\top$, cỡ $2 \times 1$
3. $\nabla_{\mathbf{H}}L = \delta_2\mathbf{w}_ 2^\top = (-1, 1)$, cỡ $1 \times 2$
4. $\boldsymbol{\Delta}_ 1 = (-1, 1) \odot (1, 0) = (-1, 0)$
5. $\nabla_{\mathbf{W}_ 1}L = \mathbf{X}^\top\boldsymbol{\Delta}_ 1 = \begin{pmatrix} -1 & 0 \cr -2 & 0 \end{pmatrix}$, cỡ $2 \times 2$

Nơ-ron ẩn thứ hai có $z = -1 \lt 0$ nên ReLU chặn gradient: cả cột hai bằng 0. Mẫu này không dạy được gì cho nó.

## 4. Ứng dụng trong ML

- **Autograd** trong PyTorch, JAX và TensorFlow ghi lại đồ thị tính toán, mỗi phép toán có sẵn một hàm VJP. Lệnh `loss.backward()` chạy đúng thuật toán ở mục 2.
- **`optimizer.zero_grad()`** cần thiết vì PyTorch cộng dồn gradient vào `.grad`, đúng theo quy tắc cộng ở bước 4.
- **Bộ nhớ khi huấn luyện lớn hơn khi suy luận**, vì phải giữ $\mathbf{X}, \mathbf{Z}_ 1, \mathbf{H}$ cho chiều ngược. Gradient checkpointing lưu ít hơn và tính lại khi cần, đổi thời gian lấy bộ nhớ.
- **Fine-tuning đóng băng lớp đầu**: đặt `requires_grad=False` thì gradient của các tham số đó không cần tính.

![Trái: cross-entropy giảm theo số bước. Phải: ranh giới phân loại của MLP tanh 8 nơ-ron ẩn bao quanh cụm lớp 0 trên dữ liệu mô phỏng](../figures/tuan-2/ngay-14-mlp-huan-luyen.png)

MLP trong hình được huấn luyện đúng bằng các công thức ở bảng Backward, không dùng thư viện autograd.

## 5. Code NumPy

**MLP 2 lớp: gradient check rồi học XOR.** XOR không tách được bằng một đường thẳng, nên bắt buộc phải có lớp ẩn.

```python
import numpy as np

def forward(P, X):
    W1, b1, w2, b2 = P
    Z1 = X @ W1 + b1                 # n x m
    H = np.tanh(Z1)                  # n x m
    return H, H @ w2 + b2            # z2: n

def loss(P, X, y):
    z = forward(P, X)[1]
    return np.mean(np.logaddexp(0, z) - y * z)

def backward(P, X, y):
    W1, b1, w2, b2 = P
    H, z = forward(P, X)
    d2 = (1 / (1 + np.exp(-z)) - y) / len(y)      # n
    D1 = np.outer(d2, w2) * (1 - H ** 2)          # n x m
    return [X.T @ D1, D1.sum(0), H.T @ d2, d2.sum()]

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]])
y = np.array([0, 1, 1, 0.0])
rng = np.random.default_rng(1)
P = [rng.normal(size=(2, 4)), np.zeros(4), rng.normal(size=4), np.zeros(())]

for name, p, g in zip(["W1", "b1", "w2", "b2"], P, backward(P, X, y)):
    t = np.zeros_like(p)
    for i in np.ndindex(p.shape):
        old = p[i].copy()
        p[i] = old + 1e-5; up = loss(P, X, y)
        p[i] = old - 1e-5; down = loss(P, X, y)
        p[i] = old
        t[i] = (up - down) / 2e-5
    print(name, np.shape(g), "đúng" if np.allclose(g, t, atol=1e-8) else "SAI")

for step in range(2001):
    if step % 1000 == 0:
        print(f"bước {step:4d}: loss = {loss(P, X, y):.4f}")
    P = [p - 0.5 * g for p, g in zip(P, backward(P, X, y))]
print("dự báo:", (forward(P, X)[1] > 0).astype(int))
```

```text
W1 (2, 4) đúng
b1 (4,) đúng
w2 (4,) đúng
b2 () đúng
bước    0: loss = 0.6712
bước 1000: loss = 0.0051
bước 2000: loss = 0.0024
dự báo: [0 1 1 0]
```

Thử đổi seed thành 0: loss dừng quanh 0.35 và dự báo sai một nửa. Gradient vẫn đúng, chỉ là mất mát của MLP không lồi nên điểm khởi tạo quyết định nơi dừng.

**Autograd tí hon.** Mỗi `Value` nhớ các đầu vào và đạo hàm cục bộ. `backward` chỉ là vòng lặp nhân rồi cộng dồn.

```python
import math

class Value:
    def __init__(self, data, parents=()):
        self.data, self.parents, self.grad = data, parents, 0.0   # parents: (nút, đạo hàm cục bộ)
    def __add__(self, o):
        return Value(self.data + o.data, ((self, 1.0), (o, 1.0)))
    def __mul__(self, o):
        return Value(self.data * o.data, ((self, o.data), (o, self.data)))
    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        return Value(s, ((self, s * (1 - s)),))
    def backward(self):
        order, seen = [], set()
        def visit(v):                         # sắp xếp topo
            if v not in seen:
                seen.add(v)
                for p, _ in v.parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            for p, local in v.parents:
                p.grad += v.grad * local      # cộng dồn, không gán đè

w, x, b, minus_y = Value(1.0), Value(2.0), Value(-1.0), Value(-1.0)
e = (w * x + b).sigmoid() + minus_y
l = e * e                                     # e dùng hai lần: gradient tự cộng thành 2e
l.backward()
print(f"loss {l.data:.4f}  de {e.grad:.4f}  dw {w.grad:.4f}  dx {x.grad:.4f}  db {b.grad:.4f}")
```

```text
loss 0.0723  de -0.5379  dw -0.2115  dx -0.1058  db -0.1058
```

Các số khớp với sơ đồ ở mục 2.

## 6. Lỗi thường gặp

- **Gán đè thay vì cộng dồn** gradient khi một nút được dùng nhiều lần.
- **Cập nhật tham số giữa lượt backward.** Phải tính xong mọi gradient bằng tham số cũ rồi mới cập nhật.
- **Khởi tạo mọi trọng số bằng nhau.** Các nơ-ron ẩn nhận gradient giống hệt nhau và mãi giống nhau. Cần khởi tạo ngẫu nhiên để phá đối xứng.
- **Nhân ma trận thay vì nhân từng phần tử** ở bước hàm kích hoạt.
- **Cho rằng backprop là thuật toán tối ưu.** Backprop chỉ *tính* gradient. SGD hay Adam mới *dùng* nó để cập nhật.

## 7. Bài tập

**Bài 1.** $f = (x + y) \cdot z$ tại $x = -2, y = 5, z = -4$. Tính mọi gradient bằng đồ thị.

<details><summary>Lời giải</summary>

Đặt $q = x + y = 3$, $f = qz = -12$. Ngược: $\partial f/\partial q = z = -4$, $\partial f/\partial z = q = 3$, $\partial f/\partial x = \partial f/\partial y = -4 \cdot 1 = -4$.

</details>

**Bài 2.** $L = s^2 + 3s$ với $s = wx$, $w = 2$, $x = 1$. Nút $s$ có hai nhánh ra. Tính $\partial L/\partial w$.

<details><summary>Lời giải</summary>

$s = 2$. Nhánh bình phương gửi về $2s = 4$, nhánh tuyến tính gửi về 3, cộng lại 7. $\partial L/\partial w = 7 \cdot x = 7$.

</details>

**Bài 3.** Chuỗi $\mathbf{J}_ 3\mathbf{J}_ 2\mathbf{J}_ 1$ có cỡ $(1 \times 100)(100 \times 100)(100 \times 1000)$. Đếm số phép nhân khi nhân từ trái (reverse) và từ phải (forward).

<details><summary>Lời giải</summary>

Từ trái: $1 \cdot 100 \cdot 100 + 1 \cdot 100 \cdot 1000 = 110000$. Từ phải: $100 \cdot 100 \cdot 1000 + 1 \cdot 100 \cdot 1000 = 10100000$. Reverse rẻ hơn khoảng 92 lần.

</details>

**Bài 4.** Trong MLP tanh ở mục 2, đặt mọi trọng số và bias bằng 0. Tham số nào được cập nhật ở bước đầu?

<details><summary>Lời giải</summary>

$\mathbf{H} = \tanh(\mathbf{0}) = \mathbf{0}$ nên $\nabla_{\mathbf{w}_ 2}L = \mathbf{H}^\top\boldsymbol{\delta}_ 2 = \mathbf{0}$. $\mathbf{w}_ 2 = \mathbf{0}$ nên $\nabla_{\mathbf{H}}L = \mathbf{0}$, kéo theo gradient của $\mathbf{W}_ 1, \mathbf{b}_ 1$ bằng 0. Chỉ $b_2$ thay đổi (nếu tổng của $\boldsymbol{\delta}_ 2$ khác 0). Sau đó mọi thứ vẫn vậy: mạng chỉ học được một hằng số.

</details>

**Bài 5.** Đổi đầu ra sang $K$ lớp với softmax. Viết lại các bước backward cho lớp cuối, kèm kích thước.

<details><summary>Lời giải</summary>

$\mathbf{W}_ 2 \in \mathbb{R}^{m \times K}$, $\mathbf{b}_ 2 \in \mathbb{R}^K$, $\mathbf{Z}_ 2 = \mathbf{H}\mathbf{W}_ 2 + \mathbf{1}\mathbf{b}_ 2^\top$, $\mathbf{P}, \mathbf{Y} \in \mathbb{R}^{n \times K}$.

$\boldsymbol{\Delta}_ 2 = \frac1n(\mathbf{P}-\mathbf{Y})$, cỡ $n \times K$; $\nabla_{\mathbf{W}_ 2}L = \mathbf{H}^\top\boldsymbol{\Delta}_ 2$, cỡ $(m \times n)(n \times K)$; $\nabla_{\mathbf{b}_ 2}L = \boldsymbol{\Delta}_ 2^\top\mathbf{1}$, cỡ $K \times 1$; $\nabla_{\mathbf{H}}L = \boldsymbol{\Delta}_ 2\mathbf{W}_ 2^\top$, cỡ $(n \times K)(K \times m)$. Phần còn lại giữ nguyên.

</details>

**Bài 6.** Mạng một chiều $h_l = \sigma(w h_{l-1})$, mọi lớp cùng $w$. Cần $\lvert w \rvert$ tối thiểu bao nhiêu để gradient *có thể* không co qua một lớp? Vì sao tăng $w$ không giải quyết được vấn đề?

<details><summary>Lời giải</summary>

Thừa số mỗi lớp là $w\sigma'(z)$, độ lớn không quá $\lvert w \rvert/4$, nên cần $\lvert w \rvert \ge 4$. Nhưng $w$ lớn làm $\lvert z \rvert = \lvert w h_{l-1} \rvert$ thường lớn, sigmoid bão hoà, $\sigma'(z)$ giảm theo hàm mũ và kéo tích xuống lại. Vì vậy người ta đổi hàm kích hoạt hoặc thêm kết nối tắt.

</details>

## 8. Tóm tắt

| Nội dung | Công thức |
|---|---|
| Quy tắc tại mỗi nút | gradient đầu vào += gradient đầu ra × đạo hàm cục bộ |
| Reverse mode | $\mathbf{J}^\top\mathbf{u}$, một lượt cho mỗi đầu ra |
| Lớp cuối (sigmoid hoặc softmax với CE) | $\frac1n(\mathbf{P}-\mathbf{Y})$ |
| Trọng số | $(\text{input})^\top \times$ delta |
| Qua kích hoạt | $\odot\ \phi'(\mathbf{Z})$ |
| Về lớp trước | delta $\times\ \mathbf{W}^\top$ |
| Vanishing | tích của nhiều thừa số nhỏ hơn 1; sigmoid có $\sigma' \le 1/4$ |

## 9. Đọc thêm

- 3Blue1Brown, chuỗi [Neural Networks](https://www.3blue1brown.com/topics/neural-networks): trực quan hoá backprop.
- DL, chương 6 (backprop) và chương 8 (tối ưu, khởi tạo): [deeplearningbook.org](https://www.deeplearningbook.org/).
- Parr18: [The Matrix Calculus You Need For Deep Learning](https://arxiv.org/abs/1802.01528).
- MML, chương 5 (backpropagation và vi phân tự động): [mml-book.github.io](https://mml-book.github.io/).

---

Bài trước: [Ngày 13: Đạo hàm ma trận và quy tắc chuỗi](ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md) · Bài sau: [Ngày 15: Biến cố, tiên đề xác suất và đếm](../tuan-3-xac-suat/ngay-15-bien-co-xac-suat.md) · [Ôn tập tuần 2](README.md)
