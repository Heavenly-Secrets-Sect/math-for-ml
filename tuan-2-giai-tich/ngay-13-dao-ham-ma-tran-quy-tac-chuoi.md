# Ngày 13: Đạo hàm ma trận và quy tắc chuỗi

> **Học xong bạn làm được:** suy ra gradient theo vector và ma trận mà không phải viết từng chỉ số, dùng kích thước để tự bắt lỗi, và kiểm tra gradient bằng số.
> **Cần học trước:** [ngày 11](ngay-11-dao-ham-rieng-gradient.md), [ngày 12](ngay-12-jacobian-hessian.md), và phép nhân ma trận ở [ngày 03](../tuan-1-dai-so-tuyen-tinh/ngay-03-ma-tran-bien-doi-tuyen-tinh.md).

## 1. Trực giác

Một lớp linear có 1000 đầu vào, 500 đầu ra thì có 500 000 trọng số. Không ai viết 500 000 đạo hàm riêng. Ta viết **một** công thức ma trận, chẳng hạn $\mathbf{X}^\top\mathbf{G}$, và nó chứa tất cả.

Công cụ kiểm tra rẻ nhất là kích thước. Gradient theo tham số nào thì phải cùng cỡ với tham số đó. Từ đây, thường chỉ có một cách xếp các ma trận sao cho phép nhân hợp lệ.

![Sơ đồ kích thước của gradient MSE: vector d × 1 bằng 2/n nhân Xᵀ cỡ d × n nhân hiệu của Xw và y cỡ n × 1](../figures/tuan-2/ngay-13-kich-thuoc.png)

## 2. Khái niệm

### Quy ước layout

Sách và thư viện dùng hai cách xếp khác nhau. Lẫn lộn hai cách là nguồn gốc của phần lớn lỗi thừa hoặc thiếu chuyển vị.

| Đại lượng | Layout tử số (numerator) | Layout mẫu số (denominator) |
|---|---|---|
| số $L$ theo vector $\mathbf{x} \in \mathbb{R}^d$ | hàng $1 \times d$ | cột $d \times 1$ |
| vector $\mathbf{y} \in \mathbb{R}^m$ theo $\mathbf{x} \in \mathbb{R}^d$ | $m \times d$ | $d \times m$ |

**Khoá này thống nhất:** gradient của một số luôn **cùng cỡ với biến** (cột $d \times 1$, hoặc ma trận cùng cỡ $\mathbf{W}$). Jacobian luôn là $m \times d$ với $J_{ij} = \partial f_i/\partial x_j$. Hai quy ước nối với nhau bằng một phép chuyển vị: khi $m = 1$ thì $\nabla f = \mathbf{J}^\top$.

### Quy tắc chuỗi nhiều biến

**Dạng tổng theo đường đi.** Nếu $L$ phụ thuộc $x$ qua các biến trung gian $y_1, \dots, y_m$, và các hàm đều khả vi:

```math
\frac{\partial L}{\partial x} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i}\,\frac{\partial y_i}{\partial x}
```

Nhân dọc theo mỗi đường đi, rồi cộng các đường lại.

**Dạng Jacobian.** Với $\mathbf{y} = \mathbf{f}(\mathbf{x})$, $\mathbf{x} \in \mathbb{R}^d$, $\mathbf{y} \in \mathbb{R}^m$, và $\mathbf{u} = \mathbf{g}(\mathbf{y}) \in \mathbb{R}^k$:

```math
\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{y})\,\mathbf{J}_{\mathbf{f}}(\mathbf{x}), \qquad (k \times d) = (k \times m)(m \times d)
```

**Dạng gradient**, dùng nhiều nhất. Khi $L$ là một số, chuyển vị hai vế:

```math
\nabla_{\mathbf{x}} L = \mathbf{J}_{\mathbf{f}}(\mathbf{x})^\top\,\nabla_{\mathbf{y}} L, \qquad (d \times 1) = (d \times m)(m \times 1)
```

Đọc là: gradient ở đầu ra, đi ngược qua một hàm, bị nhân với Jacobian *chuyển vị*.

```mermaid
flowchart LR
  W["w<br/>d x 1"]:::p -->|"Jacobian X: n x d"| Z["z = Xw<br/>n x 1"]:::v
  Z -->|"Jacobian đường chéo: n x n"| P["p = sigmoid(z)<br/>n x 1"]:::v
  P -->|"gradient: n x 1"| L["L<br/>một số"]:::l
  L -.->|"p - y, chia n"| Z
  Z -.->|"nhân X chuyển vị"| W
  classDef p fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef v fill:#f3f3f3,color:#191919,stroke:#9a9a9a
  classDef l fill:#f47230,color:#191919,stroke:#b8480f
```

### Phương pháp vi phân

Cách suy công thức an toàn nhất gồm hai bước:

1. Cho biến một nhiễu nhỏ $d\mathbf{x}$ và viết phần thay đổi bậc nhất $dL$.
2. Đưa về dạng $dL = \mathbf{g}^\top d\mathbf{x}$. Khi đó $\nabla_{\mathbf{x}} L = \mathbf{g}$.

Với biến ma trận, dạng cần đưa về là $dL = \mathrm{tr}(\mathbf{G}^\top d\mathbf{X})$, tức tổng $\sum_{ij} G_{ij} dX_{ij}$. Khi đó $\nabla_{\mathbf{X}} L = \mathbf{G}$. Ký hiệu $\mathrm{tr}$ (trace) là tổng đường chéo, có tính chất xoay vòng $\mathrm{tr}(\mathbf{A}\mathbf{B}) = \mathrm{tr}(\mathbf{B}\mathbf{A})$ khi cả hai tích đều xác định.

*Ví dụ:* $f = \mathbf{x}^\top\mathbf{A}\mathbf{x}$. Ta có $df = d\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{x}^\top\mathbf{A} d\mathbf{x}$. Số hạng đầu là một số nên bằng chuyển vị của nó, $\mathbf{x}^\top\mathbf{A}^\top d\mathbf{x}$. Vậy $df = \mathbf{x}^\top(\mathbf{A} + \mathbf{A}^\top)d\mathbf{x}$ và $\nabla f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$.

### Các công thức thông dụng

**Theo vector** $\mathbf{x} \in \mathbb{R}^d$; các đại lượng khác là hằng.

| Hàm | Đạo hàm | Kích thước |
|---|---|---|
| $\mathbf{a}^\top\mathbf{x}$, $\mathbf{a} \in \mathbb{R}^d$ | $\nabla = \mathbf{a}$ | $d \times 1$ |
| $\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $\mathbf{A} \in \mathbb{R}^{d \times d}$ | $\nabla = (\mathbf{A}+\mathbf{A}^\top)\mathbf{x}$ | $(d \times d)(d \times 1)$ |
| như trên, $\mathbf{A}$ đối xứng | $\nabla = 2\mathbf{A}\mathbf{x}$ | $(d \times d)(d \times 1)$ |
| $\lVert\mathbf{A}\mathbf{x}-\mathbf{b}\rVert^2$, $\mathbf{A} \in \mathbb{R}^{m \times d}$ | $\nabla = 2\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})$ | $(d \times m)(m \times 1)$ |
| $\mathbf{A}\mathbf{x}$, $\mathbf{A} \in \mathbb{R}^{m \times d}$ | $\mathbf{J} = \mathbf{A}$ | $m \times d$ |
| $\phi(\mathbf{x})$ từng phần tử | $\mathbf{J} = \mathrm{diag}(\phi'(\mathbf{x}))$ | $d \times d$ |

**Theo ma trận** $\mathbf{W} \in \mathbb{R}^{d \times k}$.

| Hàm | $\nabla_{\mathbf{W}}$ | Kích thước |
|---|---|---|
| $\mathbf{a}^\top\mathbf{W}\mathbf{b}$, $\mathbf{a} \in \mathbb{R}^d$, $\mathbf{b} \in \mathbb{R}^k$ | $\mathbf{a}\mathbf{b}^\top$ | $(d \times 1)(1 \times k)$ |
| $\mathrm{tr}(\mathbf{A}^\top\mathbf{W})$, $\mathbf{A} \in \mathbb{R}^{d \times k}$ | $\mathbf{A}$ | $d \times k$ |
| $\lVert\mathbf{W}\rVert_F^2 = \sum_{ij} W_{ij}^2$ | $2\mathbf{W}$ | $d \times k$ |
| $\log\det\mathbf{W}$, $d = k$, $\det\mathbf{W} \gt 0$ | $(\mathbf{W}^{-1})^\top$ | $d \times d$ |

Công thức $\log\det$ giả thiết các phần tử của $\mathbf{W}$ thay đổi độc lập với nhau.

### Lớp linear: công thức quan trọng nhất

Cho $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ với $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W} \in \mathbb{R}^{d \times k}$, $\mathbf{b} \in \mathbb{R}^{k}$, và $\mathbf{1} \in \mathbb{R}^n$ toàn số 1. Giả sử đã biết $\mathbf{G} = \nabla_{\mathbf{Y}} L \in \mathbb{R}^{n \times k}$. Khi đó:

```math
\nabla_{\mathbf{W}} L = \underbrace{\mathbf{X}^\top\mathbf{G}}_{(d \times n)(n \times k)}, \qquad
\nabla_{\mathbf{X}} L = \underbrace{\mathbf{G}\mathbf{W}^\top}_{(n \times k)(k \times d)}, \qquad
\nabla_{\mathbf{b}} L = \underbrace{\mathbf{G}^\top\mathbf{1}}_{(k \times n)(n \times 1)}
```

*Chứng minh công thức đầu:* $dL = \mathrm{tr}(\mathbf{G}^\top d\mathbf{Y}) = \mathrm{tr}(\mathbf{G}^\top\mathbf{X} d\mathbf{W}) = \mathrm{tr}((\mathbf{X}^\top\mathbf{G})^\top d\mathbf{W})$. So với dạng chuẩn, ta được $\nabla_{\mathbf{W}} L = \mathbf{X}^\top\mathbf{G}$.

### Gradient check

So gradient công thức $\mathbf{g}$ với gradient sai phân trung tâm $\tilde{\mathbf{g}}$ bằng sai số tương đối:

```math
\text{rel} = \frac{\lVert \mathbf{g} - \tilde{\mathbf{g}} \rVert}{\lVert \mathbf{g} \rVert + \lVert \tilde{\mathbf{g}} \rVert}
```

Với số thực 64 bit và $h \approx 10^{-5}$: dưới $10^{-6}$ thường là đúng, trên $10^{-3}$ gần như chắc chắn có lỗi, ở giữa thì cần xem lại (hàm có điểm gãy như ReLU cũng gây ra). Đây là kinh nghiệm, không phải định lý. Nếu cả hai gradient đều xấp xỉ $\mathbf{0}$ thì hãy xem sai số tuyệt đối.

![Sai số tương đối theo h: gradient đúng xuống tới khoảng 1e-10 khi h gần 1e-5, gradient sai dấu một thành phần nằm ngang ở mức khoảng 0.6](../figures/tuan-2/ngay-13-gradient-check.png)

Gradient sai thì không giá trị $h$ nào cứu được: đường cam nằm ngang.

## 3. Ví dụ tính tay

**Ví dụ 1: cộng các đường đi.** $L = x^2 y$ với $x = t$, $y = t^2$. Có hai đường từ $t$ đến $L$:

- qua $x$: $\frac{\partial L}{\partial x}\frac{dx}{dt} = 2xy \cdot 1 = 2t^3$;
- qua $y$: $\frac{\partial L}{\partial y}\frac{dy}{dt} = x^2 \cdot 2t = 2t^3$.

Tổng là $4t^3$, khớp với đạo hàm trực tiếp của $L = t^4$.

**Ví dụ 2: ma trận không đối xứng.** $\mathbf{x} = (1, 1)^\top$ và

```math
\mathbf{A} = \begin{pmatrix} 1 & 2 \\ 0 & 3 \end{pmatrix}
```

Khai triển: $\mathbf{x}^\top\mathbf{A}\mathbf{x} = x_1^2 + 2x_1x_2 + 3x_2^2$, gradient $(2x_1 + 2x_2,\ 2x_1 + 6x_2)^\top = (4, 8)^\top$.

Công thức:

```math
(\mathbf{A}+\mathbf{A}^\top)\mathbf{x} = \begin{pmatrix} 2 & 2 \\ 2 & 6 \end{pmatrix}\begin{pmatrix} 1 \\ 1 \end{pmatrix} = \begin{pmatrix} 4 \\ 8 \end{pmatrix}
```

Nếu dùng nhầm $2\mathbf{A}\mathbf{x}$ thì ra $(6, 6)^\top$, sai.

**Ví dụ 3: một bước hồi quy logistic.** Hai mẫu, cột đầu là hệ số chặn:

```math
\mathbf{X} = \begin{pmatrix} 1 & 0 \\ 1 & 2 \end{pmatrix},\quad \mathbf{y} = \begin{pmatrix} 0 \\ 1 \end{pmatrix},\quad \mathbf{w} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}
```

1. $\mathbf{z} = \mathbf{X}\mathbf{w} = (0, 0)^\top$, $\mathbf{p} = (0.5;\ 0.5)^\top$, mất mát $\log 2 \approx 0.6931$.
2. $\mathbf{p} - \mathbf{y} = (0.5;\ -0.5)^\top$.
3. $\nabla L = \frac12\mathbf{X}^\top(\mathbf{p}-\mathbf{y}) = \frac12(0.5 - 0.5;\ 0 - 1)^\top = (0;\ -0.5)^\top$.
4. Bước với $\eta = 1$: $\mathbf{w} = (0;\ 0.5)^\top$. Mất mát mới $\frac12(0.6931 + 0.3133) = 0.5032$, đã giảm.

## 4. Ứng dụng trong ML

**Hồi quy tuyến tính.** Đặt $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ thì $L = \frac1n\mathbf{r}^\top\mathbf{r}$, $\nabla_{\mathbf{r}}L = \frac2n\mathbf{r}$, Jacobian của $\mathbf{r}$ theo $\mathbf{w}$ là $\mathbf{X}$. Quy tắc chuỗi cho ngay $\nabla L = \frac2n\mathbf{X}^\top(\mathbf{X}\mathbf{w}-\mathbf{y})$, khớp với ngày 11.

**Hồi quy logistic.** $\mathbf{z} = \mathbf{X}\mathbf{w}$, $\mathbf{p} = \sigma(\mathbf{z})$, và mất mát cross-entropy

```math
L = -\frac1n\sum_{i=1}^{n}\left[y_i\log p_i + (1-y_i)\log(1-p_i)\right]
```

Ở ngày 08 (bài 5) ta đã có đạo hàm theo điểm số là $p_i - y_i$. Vậy $\nabla_{\mathbf{z}}L = \frac1n(\mathbf{p}-\mathbf{y})$ và

```math
\nabla_{\mathbf{w}}L = \frac1n\,\mathbf{X}^\top(\mathbf{p} - \mathbf{y}), \qquad (d \times 1) = (d \times n)(n \times 1)
```

**Hồi quy softmax** với $K$ lớp, $\mathbf{W} \in \mathbb{R}^{d \times K}$, nhãn one-hot $\mathbf{Y} \in \mathbb{R}^{n \times K}$: $\nabla_{\mathbf{W}}L = \frac1n\mathbf{X}^\top(\mathbf{P}-\mathbf{Y})$, cỡ $d \times K$.

Cả ba có cùng hình dạng: *đặc trưng chuyển vị nhân sai số*. Lớp cuối của mạng nơ-ron cũng vậy, chỉ thay $\mathbf{X}$ bằng đầu ra của lớp ẩn.

## 5. Code NumPy

```python
import numpy as np

def num_grad(f, W, h=1e-5):
    """Gradient số cho W có cỡ bất kỳ."""
    G = np.zeros_like(W)
    for idx in np.ndindex(W.shape):
        E = np.zeros_like(W)
        E[idx] = h
        G[idx] = (f(W + E) - f(W - E)) / (2 * h)
    return G

def check(name, f, grad, W):
    g, t = grad(W), num_grad(f, W)
    rel = np.linalg.norm(g - t) / (np.linalg.norm(g) + np.linalg.norm(t))
    print(f"{name:22s} cỡ {str(g.shape):7s} {'đúng' if rel < 1e-6 else f'SAI, rel = {rel:.2f}'}")

rng = np.random.default_rng(0)
n, d, K = 8, 3, 4
X, x, w = rng.normal(size=(n, d)), rng.normal(size=d), rng.normal(size=d)
A, a, b = rng.normal(size=(d, d)), rng.normal(size=d), rng.normal(size=K)
W = rng.normal(size=(d, K))
y = np.array([0, 1, 1, 0, 1, 0, 0, 1.0])
Y = np.eye(K)[rng.integers(0, K, n)]

def softmax(Z):
    E = np.exp(Z - Z.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True)

logistic = lambda w: np.mean(np.logaddexp(0, X @ w) - y * (X @ w))
sig = lambda z: 1 / (1 + np.exp(-z))

check("x'Ax", lambda x: x @ A @ x, lambda x: (A + A.T) @ x, x)
check("x'Ax, dùng nhầm 2Ax", lambda x: x @ A @ x, lambda x: 2 * A @ x, x)
check("a'Wb", lambda W: a @ W @ b, lambda W: np.outer(a, b), W)
check("|W|_F^2", lambda W: (W ** 2).sum(), lambda W: 2 * W, W)
check("MSE", lambda w: np.mean((X @ w - y) ** 2), lambda w: 2 / n * X.T @ (X @ w - y), w)
check("logistic", logistic, lambda w: X.T @ (sig(X @ w) - y) / n, w)
check("softmax regression", lambda W: -(Y * np.log(softmax(X @ W))).sum() / n,
      lambda W: X.T @ (softmax(X @ W) - Y) / n, W)
B = np.eye(d) + 0.1 * A                         # det(B) > 0
check("log det", lambda B: np.linalg.slogdet(B)[1], lambda B: np.linalg.inv(B).T, B)
print("det(B) > 0:", bool(np.linalg.det(B) > 0))
```

```text
x'Ax                   cỡ (3,)    đúng
x'Ax, dùng nhầm 2Ax    cỡ (3,)    SAI, rel = 0.14
a'Wb                   cỡ (3, 4)  đúng
|W|_F^2                cỡ (3, 4)  đúng
MSE                    cỡ (3,)    đúng
logistic               cỡ (3,)    đúng
softmax regression     cỡ (3, 4)  đúng
log det                cỡ (3, 3)  đúng
det(B) > 0: True
```

`np.logaddexp(0, z)` tính $\log(1 + e^z)$ mà không tràn số.

## 6. Lỗi thường gặp

- **Trộn hai layout** khi chép công thức từ hai nguồn. Luôn kiểm tra gradient có cùng cỡ với tham số không.
- **Dùng $2\mathbf{A}\mathbf{x}$ khi $\mathbf{A}$ không đối xứng.**
- **Chuỗi ma trận nhân sai thứ tự.** Ma trận không giao hoán. Với gradient, Jacobian chuyển vị đứng bên *trái*.
- **Kích thước đúng nhưng hệ số sai.** Thiếu $\frac1n$ hay số 2 thì kích thước không báo, gradient check mới báo.
- **Gradient check khi dropout đang bật** hoặc trên dữ liệu ngẫu nhiên đổi mỗi lần gọi. Hàm phải tất định.
- **Quên cộng gradient** khi một biến được dùng ở nhiều chỗ.

## 7. Bài tập

**Bài 1.** Tính gradient của $f(\mathbf{x}) = (\mathbf{x}^\top\mathbf{x})^2$.

<details><summary>Lời giải</summary>

Đặt $s = \mathbf{x}^\top\mathbf{x}$, $f = s^2$. $\nabla f = 2s \cdot 2\mathbf{x} = 4\lVert\mathbf{x}\rVert^2\mathbf{x}$, cỡ $d \times 1$.

</details>

**Bài 2.** Ridge: $L(\mathbf{w}) = \frac1n\lVert\mathbf{X}\mathbf{w}-\mathbf{y}\rVert^2 + \lambda\lVert\mathbf{w}\rVert^2$ với $\lambda \gt 0$. Tìm nghiệm bằng cách cho gradient bằng $\mathbf{0}$ và giải thích vì sao nghiệm duy nhất.

<details><summary>Lời giải</summary>

$\frac2n\mathbf{X}^\top(\mathbf{X}\mathbf{w}-\mathbf{y}) + 2\lambda\mathbf{w} = \mathbf{0}$ cho $(\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I})\mathbf{w} = \mathbf{X}^\top\mathbf{y}$, với $\mathbf{I}$ cỡ $d \times d$. Ma trận vế trái có mọi trị riêng $\ge n\lambda \gt 0$ nên khả nghịch. Hessian $\frac2n(\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I})$ xác định dương nên đây là cực tiểu toàn cục duy nhất.

</details>

**Bài 3.** Hồi quy nhiều đầu ra: $L(\mathbf{W}) = \frac1n\lVert\mathbf{X}\mathbf{W}-\mathbf{Y}\rVert_F^2$, $\mathbf{W} \in \mathbb{R}^{d \times k}$. Tìm $\nabla_{\mathbf{W}}L$ bằng công thức lớp linear.

<details><summary>Lời giải</summary>

Đặt $\hat{\mathbf{Y}} = \mathbf{X}\mathbf{W}$. $\mathbf{G} = \nabla_{\hat{\mathbf{Y}}}L = \frac2n(\hat{\mathbf{Y}}-\mathbf{Y})$, cỡ $n \times k$. Vậy $\nabla_{\mathbf{W}}L = \frac2n\mathbf{X}^\top(\mathbf{X}\mathbf{W}-\mathbf{Y})$, cỡ $(d \times n)(n \times k) = d \times k$.

</details>

**Bài 4.** Tìm Hessian của mất mát logistic và chứng minh nó lồi.

<details><summary>Lời giải</summary>

$\nabla L = \frac1n\mathbf{X}^\top(\mathbf{p}-\mathbf{y})$. Jacobian của $\mathbf{p}$ theo $\mathbf{w}$ là $\mathbf{S}\mathbf{X}$ với $\mathbf{S} = \mathrm{diag}(p_i(1-p_i)) \in \mathbb{R}^{n \times n}$. Vậy $\mathbf{H} = \frac1n\mathbf{X}^\top\mathbf{S}\mathbf{X}$, cỡ $(d \times n)(n \times n)(n \times d)$.

Với $\mathbf{v}$ bất kỳ: $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \frac1n\sum_i p_i(1-p_i)(\mathbf{x}_ i^\top\mathbf{v})^2 \ge 0$ nên $L$ lồi.

</details>

**Bài 5.** Gradient check báo sai số tương đối xấp xỉ 0.333 ở mọi $h$. Lỗi có thể là gì?

<details><summary>Lời giải</summary>

Nếu $\mathbf{g} = 2\tilde{\mathbf{g}}$ thì rel $= \frac{\lVert\tilde{\mathbf{g}}\rVert}{3\lVert\tilde{\mathbf{g}}\rVert} = \frac13$. Trường hợp $\mathbf{g} = \frac12\tilde{\mathbf{g}}$ cũng cho $\frac13$. Vậy nghi ngờ trước tiên: thừa hoặc thiếu hệ số 2, ví dụ khi hàm mất mát dùng $\frac12(\cdot)^2$ còn gradient thì không.

</details>

**Bài 6.** Cho $\mathbf{y} = \mathbf{X}\mathbf{w}$, $L = \mathbf{y}^\top\mathbf{B}\mathbf{y}$ với $\mathbf{B} \in \mathbb{R}^{n \times n}$. Tìm $\nabla_{\mathbf{w}}L$ bằng hai cách.

<details><summary>Lời giải</summary>

Quy tắc chuỗi: $\nabla_{\mathbf{y}}L = (\mathbf{B}+\mathbf{B}^\top)\mathbf{y}$, Jacobian $\mathbf{X}$, nên $\nabla_{\mathbf{w}}L = \mathbf{X}^\top(\mathbf{B}+\mathbf{B}^\top)\mathbf{X}\mathbf{w}$.

Thay trực tiếp: $L = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{B}\mathbf{X})\mathbf{w}$, áp dụng công thức dạng toàn phương với $\mathbf{A} = \mathbf{X}^\top\mathbf{B}\mathbf{X}$ ra cùng kết quả. Kích thước: $(d \times n)(n \times n)(n \times d)(d \times 1) = d \times 1$.

</details>

## 8. Tóm tắt

| Nội dung | Công thức | Kích thước |
|---|---|---|
| Quy tắc chuỗi | $\nabla_{\mathbf{x}}L = \mathbf{J}^\top\nabla_{\mathbf{y}}L$ | $(d \times m)(m \times 1)$ |
| Dạng toàn phương | $(\mathbf{A}+\mathbf{A}^\top)\mathbf{x}$ | $d \times 1$ |
| Lớp linear, theo $\mathbf{W}$ | $\mathbf{X}^\top\mathbf{G}$ | $(d \times n)(n \times k)$ |
| Lớp linear, theo $\mathbf{X}$ | $\mathbf{G}\mathbf{W}^\top$ | $(n \times k)(k \times d)$ |
| MSE | $\frac2n\mathbf{X}^\top(\mathbf{X}\mathbf{w}-\mathbf{y})$ | $d \times 1$ |
| Logistic | $\frac1n\mathbf{X}^\top(\mathbf{p}-\mathbf{y})$ | $d \times 1$ |

## 9. Đọc thêm

- Parr18: [The Matrix Calculus You Need For Deep Learning](https://arxiv.org/abs/1802.01528), rất hợp với bài này. Chú ý quy ước hàng và cột của bài báo.
- MCB: [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf), để tra công thức.
- MML, chương 5: [mml-book.github.io](https://mml-book.github.io/).

---

Bài trước: [Ngày 12: Jacobian, Hessian và Taylor nhiều biến](ngay-12-jacobian-hessian.md) · Bài sau: [Ngày 14: Lan truyền ngược và đồ thị tính toán](ngay-14-lan-truyen-nguoc.md)
