# Phụ lục: Lasso và tối ưu hàm không trơn

> **Học xong bài này bạn làm được:** tính dưới gradient, suy ra công thức ngưỡng mềm, giải thích vì sao L1 cho hệ số đúng bằng 0, tự cài đặt Lasso bằng NumPy.
>
> **Cần học trước:** [Ngày 05](../tuan-1-dai-so-tuyen-tinh/ngay-05-hinh-chieu-binh-phuong-toi-thieu.md) (ridge), [Ngày 23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md) (MAP), [Ngày 27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md) (hàm lồi, gradient descent).

## 1. Trực giác

Phạt L2 kéo hệ số về 0 với lực tỉ lệ với độ lớn của nó: càng gần 0 lực càng yếu, nên không bao giờ tới hẳn. Phạt L1 kéo với lực **không đổi**, nên hệ số yếu bị kéo tới đúng 0.

![Hai mặt mục tiêu 3D: phạt L1 có nếp gấp và nghiệm nằm đúng trên nếp gấp w2 bằng 0; phạt L2 trơn và cả hai hệ số khác 0](../figures/phu-luc/lasso-mat-3d.png)

Mặt L1 có nếp gấp dọc hai trục. Đáy của mặt rơi vào nếp gấp nên $w_2 = 0$.

## 2. Khái niệm

### 2.1. Dưới gradient

Hàm $\lvert w \rvert$ không có đạo hàm tại 0. Với hàm lồi $f$, vector $\mathbf{g}$ là **dưới gradient** (subgradient) tại $\mathbf{x}$ nếu:

```math
f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{g}^\top(\mathbf{y} - \mathbf{x}) \quad \text{for all } \mathbf{y}
```

Tập mọi dưới gradient ký hiệu $\partial f(\mathbf{x})$. Nơi $f$ khả vi, tập này chỉ có đúng gradient. Với $\lvert w \rvert$: $\partial = \lbrace 1 \rbrace$ khi $w \gt 0$, $\lbrace -1 \rbrace$ khi $w \lt 0$, và cả đoạn $[-1, 1]$ khi $w = 0$.

**Điều kiện tối ưu.** $\mathbf{x}^\star$ là cực tiểu toàn cục của hàm lồi $f$ khi và chỉ khi $\mathbf{0} \in \partial f(\mathbf{x}^\star)$. Chứng minh: thay $\mathbf{g} = \mathbf{0}$ vào định nghĩa.

### 2.2. Ngưỡng mềm

Bài toán một chiều: cực tiểu $\frac{1}{2}(w - z)^2 + \lambda\lvert w \rvert$ với $\lambda \ge 0$. Điều kiện tối ưu là $0 \in w - z + \lambda \partial\lvert w \rvert$:

- Nếu $w \gt 0$: $w = z - \lambda$, cần $z \gt \lambda$.
- Nếu $w \lt 0$: $w = z + \lambda$, cần $z \lt -\lambda$.
- Nếu $w = 0$: cần $z \in [-\lambda, \lambda]$.

```math
S(z, \lambda) = \mathrm{sign}(z)\max(\lvert z \rvert - \lambda, 0)
```

![Bên trái: mọi đường thẳng qua gốc có độ dốc từ âm 1 đến 1 đều nằm dưới trị tuyệt đối. Bên phải: ngưỡng mềm có đoạn nằm ngang bằng 0, còn L2 chỉ là đường thẳng ít dốc hơn](../figures/phu-luc/lasso-nguong-mem.png)

### 2.3. Lasso

```math
\min_{\mathbf{w}} \; \frac{1}{2n}\lVert \mathbf{y} - \mathbf{X}\mathbf{w} \rVert^2 + \lambda\lVert \mathbf{w} \rVert_1
```

Gọi $\mathbf{r} = \mathbf{y} - \mathbf{X}\mathbf{w}$ và $\mathbf{x}_ j$ là cột $j$. Nghiệm thoả:

- $w_j \ne 0$: $\mathbf{x}_ j^\top\mathbf{r}/n = \lambda \mathrm{sign}(w_j)$.
- $w_j = 0$: $\lvert \mathbf{x}_ j^\top\mathbf{r} \rvert/n \le \lambda$.

Đọc thành lời: một đặc trưng chỉ được dùng khi nó tương quan đủ mạnh với phần dư. Suy ra $\lambda_{\max} = \max_j \lvert \mathbf{x}_ j^\top\mathbf{y} \rvert/n$ là mức nhỏ nhất khiến mọi hệ số bằng 0.

### 2.4. Proximal gradient (ISTA)

Mục tiêu có dạng $g + h$, với $g$ trơn và $h = \lambda\lVert \cdot \rVert_1$ không trơn. Mỗi vòng đi một bước gradient theo $g$ rồi áp ngưỡng mềm từng thành phần:

```math
\mathbf{w} \leftarrow S\left(\mathbf{w} - \eta\nabla g(\mathbf{w}),\; \eta\lambda\right), \qquad \nabla g(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})
```

Với $\eta = 1/L$, $L$ là trị riêng lớn nhất của $\mathbf{X}^\top\mathbf{X}/n$, sai số của hàm mục tiêu giảm cỡ $1/k$. Bản có quán tính (FISTA) đạt $1/k^2$.

![Đường đi của hệ số theo lambda: Lasso đưa từng hệ số về đúng 0, ridge chỉ làm chúng nhỏ dần](../figures/phu-luc/lasso-duong-he-so.png)

## 3. Ví dụ tính tay

**Ví dụ 1.** $\lambda = 1$. $S(3, 1) = 2$; $S(0.5, 1) = 0$; $S(-2.5, 1) = -1.5$.

**Ví dụ 2 (hình 3D ở mục 1).** $g$ là hàm bậc hai có đáy $\mathbf{c} = (1.6, 0.5)$, Hessian có đường chéo 1 và ngoài đường chéo 0.3, $\lambda = 0.8$. Thử $w_2 = 0$, $w_1 \gt 0$:

- Thành phần 1: $(w_1 - 1.6) + 0.3(0 - 0.5) + 0.8 = 0$, nên $w_1 = 0.95$.
- Thành phần 2: $0.3(0.95 - 1.6) + (0 - 0.5) = -0.695$. Trị tuyệt đối không quá 0.8 nên $w_2 = 0$ hợp lệ.

Hàm lồi nên $(0.95, 0)$ là cực tiểu toàn cục.

## 4. Ứng dụng trong ML và Data Mining

- **Chọn đặc trưng.** Lasso vừa khớp mô hình vừa bỏ cột, tức là chọn đặc trưng kiểu *embedded* trong bước tiền xử lý của Data Mining.
- **Nhìn theo Bayes.** Lasso là MAP với prior Laplace, ridge là MAP với prior Gauss ([Ngày 23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md)).
- **Elastic net.** Thêm phạt $\frac{\lambda_2}{2}\lVert \mathbf{w} \rVert^2$ để ổn định khi các cột tương quan mạnh.
- **Ở nơi khác.** ReLU và hinge loss cũng không trơn. Các framework chọn một dưới gradient tại điểm gãy, thường là 0 cho ReLU.

## 5. Code NumPy

```python
import numpy as np

def soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0)

def lasso(X, y, lam, iters=2000):
    n, w = len(y), np.zeros(X.shape[1])
    L = np.linalg.eigvalsh(X.T @ X / n)[-1]
    for _ in range(iters):
        w = soft(w + X.T @ (y - X @ w) / n / L, lam / L)
    return w

print("ngưỡng mềm:", soft(np.array([3, 0.5, -2.5]), 1) + 0.0)

rng = np.random.default_rng(0)               # dữ liệu mô phỏng
X = rng.normal(size=(100, 8))
X = (X - X.mean(0)) / X.std(0)
y = X @ np.array([3, -2, 1, 0, 0, 0, 0, 0]) + rng.normal(size=100)
y -= y.mean()

w = lasso(X, y, 0.2)
ridge = np.linalg.solve(X.T @ X / 100 + 0.2 * np.eye(8), X.T @ y / 100)
print("lasso:", w.round(2) + 0.0)
print("ridge:", ridge.round(2) + 0.0)
c = X.T @ (y - X @ w) / 100
print("tương quan với phần dư:", c.round(2) + 0.0)
print("điều kiện tối ưu:", np.allclose(c[w != 0], 0.2 * np.sign(w[w != 0])) and bool((np.abs(c) <= 0.2 + 1e-9).all()))
lmax = np.abs(X.T @ y).max() / 100
print("số hệ số khác 0 tại lambda_max:", int((lasso(X, y, lmax * 1.0001) != 0).sum()))
```

```text
ngưỡng mềm: [ 2.   0.  -1.5]
lasso: [ 2.71 -1.77  0.79  0.    0.    0.    0.    0.  ]
ridge: [ 2.41 -1.61  0.78 -0.16 -0.02  0.15 -0.03  0.14]
tương quan với phần dư: [ 0.2  -0.2   0.2  -0.17 -0.03  0.17 -0.02  0.11]
điều kiện tối ưu: True
số hệ số khác 0 tại lambda_max: 0
```

Ba hệ số thật được giữ, năm hệ số thừa bằng đúng 0. Ba hệ số giữ lại đều bị co về phía 0, đó là cái giá của L1.

## 6. Lỗi thường gặp

- Không chuẩn hoá cột: cột có đơn vị nhỏ cần hệ số lớn nên bị phạt oan.
- Phạt cả hệ số chặn. Hãy căn giữa $\mathbf{y}$ và $\mathbf{X}$, hoặc loại hệ số chặn khỏi phần phạt.
- Coi đặc trưng bị loại là vô ích. Khi hai cột tương quan mạnh, Lasso có thể giữ một cột gần như tuỳ ý.
- Dùng gradient descent thường với dưới gradient rồi chờ hệ số bằng đúng 0. Nó dao động quanh 0, cần bước ngưỡng mềm.
- Tính p-value thông thường trên các biến Lasso đã chọn: dữ liệu bị dùng hai lần nên p-value quá lạc quan.

## 7. Bài tập

**Bài 1.** Tìm $\partial f(0)$ với $f(x) = \max(0, x)$.

<details>
<summary>Lời giải</summary>

Đạo hàm trái là 0, đạo hàm phải là 1, nên $\partial f(0) = [0, 1]$.

</details>

**Bài 2.** Cực tiểu $\frac{1}{2}(w - z)^2 + \frac{\lambda}{2}w^2$ và so với ngưỡng mềm.

<details>
<summary>Lời giải</summary>

$w - z + \lambda w = 0$ cho $w = z/(1 + \lambda)$. Nghiệm chỉ bằng 0 khi $z = 0$, còn ngưỡng mềm cho 0 trên cả đoạn $[-\lambda, \lambda]$.

</details>

**Bài 3.** Giả sử $\mathbf{X}^\top\mathbf{X}/n = \mathbf{I}$. Viết nghiệm Lasso theo nghiệm bình phương tối thiểu.

<details>
<summary>Lời giải</summary>

Mục tiêu tách thành từng bài toán một chiều với $z_j = \mathbf{x}_ j^\top\mathbf{y}/n$, chính là nghiệm bình phương tối thiểu. Vậy $w_j = S(z_j, \lambda)$.

</details>

**Bài 4.** Suy ra toán tử ngưỡng của elastic net: cực tiểu $\frac{1}{2}(w - z)^2 + \lambda_1\lvert w \rvert + \frac{\lambda_2}{2}w^2$.

<details>
<summary>Lời giải</summary>

Với $w \gt 0$: $w(1 + \lambda_2) = z - \lambda_1$. Trường hợp âm tương tự. Vậy $w = S(z, \lambda_1)/(1 + \lambda_2)$.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| Tối ưu lồi không trơn | $\mathbf{0} \in \partial f(\mathbf{x}^\star)$ | $f$ lồi |
| Ngưỡng mềm | $\mathrm{sign}(z)\max(\lvert z \rvert - \lambda, 0)$ | $\lambda \ge 0$ |
| Hệ số bằng 0 | $\lvert \mathbf{x}_ j^\top\mathbf{r} \rvert/n \le \lambda$ | mục tiêu có $1/(2n)$ |
| ISTA | $S(\mathbf{w} - \eta\nabla g, \eta\lambda)$ | $0 \lt \eta \le 1/L$ |
| Mọi hệ số bằng 0 | $\lambda \ge \max_j \lvert \mathbf{x}_ j^\top\mathbf{y} \rvert/n$ | |

## 9. Đọc thêm

- [Lasso96](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x): Tibshirani, bài gốc.
- [FISTA](https://doi.org/10.1137/080716542): Beck, Teboulle, ISTA và bản tăng tốc.
- [ISL](https://www.statlearning.com/): so sánh ridge và Lasso.

---

[Lộ trình](../lo-trinh.md) · [Bảng công thức](bang-cong-thuc.md) · Liên quan: [Kernel và SVM](kernel-doi-ngau-svm.md), [Ngày 27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md)
