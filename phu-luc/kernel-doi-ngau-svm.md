# Phụ lục: Đối ngẫu, kernel và SVM

> **Học xong bài này bạn làm được:** lập bài toán đối ngẫu, suy ra đối ngẫu của SVM từ KKT, kiểm tra một hàm có phải kernel không, huấn luyện SVM kernel bằng NumPy.
>
> **Cần học trước:** [Ngày 02](../tuan-1-dai-so-tuyen-tinh/ngay-02-tich-vo-huong-chuan.md) (tích vô hướng), [Ngày 06](../tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md) (nửa xác định dương), [Ngày 28](../tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md) (Lagrange, KKT).

## 1. Trực giác

Hai lớp nằm lồng nhau như hai vòng tròn thì không đường thẳng nào tách được. Thêm một chiều cao bằng $x_1^2 + x_2^2$, vòng ngoài được nâng lên và một mặt phẳng ngang là đủ.

![Bên trái: hai vòng dữ liệu lồng nhau trong 2D. Bên phải: sau khi thêm chiều cao, một mặt phẳng ngang tách hai lớp](../figures/phu-luc/kernel-nang-chieu-3d.png)

**Kernel** cho phép làm việc trong không gian nhiều chiều đó mà không cần tính toạ độ mới. Để thấy vì sao làm được, ta cần bài toán **đối ngẫu**, nơi dữ liệu chỉ xuất hiện qua tích vô hướng.

## 2. Khái niệm

### 2.1. Đối ngẫu Lagrange

Bài toán gốc: cực tiểu $f(\mathbf{x})$ với $g_i(\mathbf{x}) \le 0$, giá trị tối ưu $p^\star$. Đặt $L(\mathbf{x}, \boldsymbol{\alpha}) = f(\mathbf{x}) + \sum_i \alpha_i g_i(\mathbf{x})$. **Hàm đối ngẫu** là:

```math
q(\boldsymbol{\alpha}) = \inf_{\mathbf{x}} L(\mathbf{x}, \boldsymbol{\alpha})
```

**Đối ngẫu yếu.** Với mọi $\boldsymbol{\alpha} \ge \mathbf{0}$, $q(\boldsymbol{\alpha}) \le p^\star$.

*Chứng minh.* Lấy $\mathbf{x}$ khả thi bất kỳ. Vì $\alpha_i g_i(\mathbf{x}) \le 0$ nên $q(\boldsymbol{\alpha}) \le L(\mathbf{x}, \boldsymbol{\alpha}) \le f(\mathbf{x})$. Lấy cận dưới theo $\mathbf{x}$. $\blacksquare$

**Đối ngẫu mạnh.** Bài toán lồi thoả điều kiện Slater thì $\max_{\boldsymbol{\alpha} \ge \mathbf{0}} q(\boldsymbol{\alpha}) = p^\star$.

![Bên trái: hàm đối ngẫu nằm dưới giá trị tối ưu và chạm tại alpha bằng 2. Bên phải: mặt Lagrange 3D có điểm yên ngựa tại nghiệm](../figures/phu-luc/kernel-doi-ngau-3d.png)

Hình vẽ bài toán cực tiểu $x^2$ với $x \ge 1$. Nghiệm là đáy theo $x$ và đỉnh theo $\alpha$.

### 2.2. SVM lề cứng

Dữ liệu $(\mathbf{x}_ i, y_i)$ với $y_i = \pm 1$. Khoảng cách từ $\mathbf{x}_ i$ tới mặt phẳng $\mathbf{w}^\top\mathbf{x} + b = 0$ là $\lvert \mathbf{w}^\top\mathbf{x}_ i + b \rvert/\lVert \mathbf{w} \rVert$. Chọn thang đo để điểm gần nhất có giá trị 1, bề rộng lề là $2/\lVert \mathbf{w} \rVert$. Lề rộng nhất:

```math
\min_{\mathbf{w}, b} \; \frac{1}{2}\lVert \mathbf{w} \rVert^2 \quad \text{s.t.} \quad y_i(\mathbf{w}^\top\mathbf{x}_ i + b) \ge 1
```

Đạo hàm Lagrange theo $\mathbf{w}$ và $b$ bằng 0 cho $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_ i$ và $\sum_i \alpha_i y_i = 0$. Thay vào:

```math
\max_{\boldsymbol{\alpha}} \; \sum_i \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j \, \mathbf{x}_ i^\top\mathbf{x}_ j \quad \text{s.t.} \quad \alpha_i \ge 0, \; \sum_i \alpha_i y_i = 0
```

- **Vector hỗ trợ.** Điều kiện bù trừ nói $\alpha_i \gt 0$ chỉ khi điểm nằm đúng trên lề. Các điểm khác bỏ đi thì nghiệm không đổi.
- **Lề mềm.** Cho phép vi phạm với giá $C$ mỗi đơn vị, ràng buộc thành $0 \le \alpha_i \le C$. Tương đương cực tiểu hinge loss $\max(0, 1 - y_i f(\mathbf{x}_ i))$ cộng phạt L2.

### 2.3. Kernel

Dữ liệu chỉ xuất hiện qua $\mathbf{x}_ i^\top\mathbf{x}_ j$. Thay bằng $k(\mathbf{x}_ i, \mathbf{x}_ j) = \phi(\mathbf{x}_ i)^\top\phi(\mathbf{x}_ j)$, ta có SVM trong không gian của $\phi$:

```math
f(\mathbf{x}) = \sum_i \alpha_i y_i \, k(\mathbf{x}_ i, \mathbf{x}) + b
```

**Khi nào $k$ hợp lệ?** Khi và chỉ khi $k$ đối xứng và ma trận Gram $K_{ij} = k(\mathbf{x}_ i, \mathbf{x}_ j)$ nửa xác định dương với mọi tập điểm hữu hạn. Chiều dễ: $\mathbf{c}^\top\mathbf{K}\mathbf{c} = \lVert \sum_i c_i\phi(\mathbf{x}_ i) \rVert^2 \ge 0$.

| Kernel | Công thức | Ghi chú |
|---|---|---|
| Tuyến tính | $\mathbf{x}^\top\mathbf{z}$ | |
| Đa thức | $(\mathbf{x}^\top\mathbf{z} + c)^m$ | $c \ge 0$, $m$ nguyên dương |
| RBF | $\exp(-\gamma\lVert \mathbf{x} - \mathbf{z} \rVert^2)$ | $\gamma \gt 0$, $\phi$ vô hạn chiều |

Tổng, tích và bội dương của các kernel vẫn là kernel.

![Ba biên quyết định của SVM kernel RBF: gamma nhỏ gần thẳng, gamma vừa ôm theo hai vầng trăng, gamma lớn khoanh từng điểm](../figures/phu-luc/kernel-rbf-gamma.png)

$\gamma$ lớn nghĩa là mỗi điểm chỉ ảnh hưởng quanh nó, mô hình học thuộc dữ liệu.

## 3. Ví dụ tính tay

**Ví dụ 1 (đối ngẫu).** Cực tiểu $x^2$ với $1 - x \le 0$. $L = x^2 + \alpha(1 - x)$, đáy tại $x = \alpha/2$, nên $q(\alpha) = \alpha - \alpha^2/4$. Cực đại tại $\alpha = 2$: $q = 1 = p^\star$, và $x = 1$.

**Ví dụ 2 (SVM hai điểm).** $\mathbf{x}_ 1 = (1, 1)$ nhãn $+1$, $\mathbf{x}_ 2 = (-1, -1)$ nhãn $-1$. Ràng buộc cho $\alpha_1 = \alpha_2 = a$. Mọi tích $y_i y_j \mathbf{x}_ i^\top\mathbf{x}_ j$ đều bằng 2, nên mục tiêu là $2a - 4a^2$, cực đại tại $a = 0.25$.

$\mathbf{w} = 0.25(1, 1) + 0.25(1, 1) = (0.5, 0.5)$, $b = 0$. Lề $2/\lVert \mathbf{w} \rVert = 2\sqrt{2}$, đúng bằng khoảng cách hai điểm. Giá trị gốc $\frac{1}{2} \times 0.5 = 0.25$, bằng giá trị đối ngẫu $0.5 - 0.25$.

**Ví dụ 3 (kernel).** $k(\mathbf{x}, \mathbf{z}) = (\mathbf{x}^\top\mathbf{z})^2$ ứng với $\phi(\mathbf{x}) = (x_1^2, \sqrt{2}x_1x_2, x_2^2)$. Với $\mathbf{x} = (1, 2)$, $\mathbf{z} = (3, 1)$: $k = 5^2 = 25$, và $\phi(\mathbf{x})^\top\phi(\mathbf{z}) = 9 + 12 + 4 = 25$.

## 4. Ứng dụng trong ML và Data Mining

- **Phân lớp dữ liệu vừa và nhỏ.** SVM kernel cần ma trận Gram $n \times n$ nên khó mở rộng khi $n$ tới hàng trăm nghìn.
- **Dữ liệu không phải vector.** Chỉ cần kernel giữa hai chuỗi hay hai đồ thị là chạy được SVM.
- **Kernel ridge.** Dự đoán bằng $\mathbf{k}(\mathbf{x})^\top(\mathbf{K} + \lambda\mathbf{I})^{-1}\mathbf{y}$, cũng là trung bình hậu nghiệm của Gaussian process.
- **Kernel k-means, kernel PCA.** Khoảng cách trong không gian mới tính được từ $k$ (Bài 3).

## 5. Code NumPy

Để chỉ còn ràng buộc $0 \le \alpha_i \le C$, đoạn code cộng 1 vào kernel: hệ số chặn trở thành một trọng số và cũng bị phạt nhẹ. Đây là biến thể của SVM chuẩn, không giống hệt.

```python
import numpy as np

x, z = np.array([1., 2.]), np.array([3., 1.])
phi = lambda v: np.array([v[0]**2, np.sqrt(2) * v[0] * v[1], v[1]**2])
print("kernel:", (x @ z)**2, " qua phi:", round(float(phi(x) @ phi(z)), 6))

def rbf(A, B, g=1.0):
    return np.exp(-g * ((A[:, None] - B)**2).sum(-1))

def svm(K, y, C=5.0, iters=300):
    Q, a = (K + 1) * np.outer(y, y), np.zeros(len(y))
    for _ in range(iters):
        for i in range(len(y)):                    # tối ưu từng alpha, giữ nguyên phần còn lại
            a[i] = np.clip(a[i] + (1 - Q[i] @ a) / Q[i, i], 0, C)
    return a

P, t = np.array([[1., 1.], [-1., -1.]]), np.array([1, -1])
a = svm(P @ P.T, t)
print("alpha:", a.round(4), " w:", ((a * t) @ P).round(4))

rng = np.random.default_rng(0)                     # hai vòng tròn mô phỏng
def rings(n):
    y = np.where(np.arange(n) < n // 2, 1, -1)
    r, th = np.where(y > 0, 0.6, 1.6) + rng.normal(0, 0.12, n), rng.uniform(0, 2 * np.pi, n)
    return np.c_[r * np.cos(th), r * np.sin(th)], y
(X, y), (Xt, yt) = rings(120), rings(400)
for name, k in (("tuyến tính", lambda A, B: A @ B.T), ("RBF", rbf)):
    a = svm(k(X, X), y)
    acc = (np.sign((k(Xt, X) + 1) @ (a * y)) == yt).mean()
    print(f"{name}: đúng {acc:.1%} trên tập test, {(a > 1e-6).sum()} vector hỗ trợ")

print("trị riêng Gram của RBF không âm:", bool(np.linalg.eigvalsh(rbf(X, X)).min() > -1e-9))
D = -((X[:3, None] - X[:3])**2).sum(-1)
print("trị riêng nhỏ nhất của -||x-z||^2 âm:", bool(np.linalg.eigvalsh(D).min() < 0))
```

```text
kernel: 25.0  qua phi: 25.0
alpha: [0.25 0.25]  w: [0.5 0.5]
tuyến tính: đúng 68.0% trên tập test, 119 vector hỗ trợ
RBF: đúng 100.0% trên tập test, 15 vector hỗ trợ
trị riêng Gram của RBF không âm: True
trị riêng nhỏ nhất của -||x-z||^2 âm: True
```

## 6. Lỗi thường gặp

- Không chuẩn hoá đặc trưng trước khi dùng RBF: khoảng cách bị một cột chi phối.
- Chỉnh $C$ và $\gamma$ riêng lẻ. Hai tham số ảnh hưởng lẫn nhau, cần tìm cùng lúc trên validation.
- Coi mọi "độ tương tự" là kernel. Hàm $\tanh(a \mathbf{x}^\top\mathbf{z} + c)$ nói chung không nửa xác định dương.
- Tưởng đối ngẫu luôn cho đúng giá trị gốc. Bài toán không lồi có thể có khoảng cách đối ngẫu dương.
- Đọc giá trị $f(\mathbf{x})$ của SVM như xác suất. Muốn xác suất phải hiệu chỉnh thêm.

## 7. Bài tập

**Bài 1.** Lập đối ngẫu của bài toán cực tiểu $\frac{1}{2}x^2$ với $x \ge 3$.

<details>
<summary>Lời giải</summary>

$L = \frac{1}{2}x^2 + \alpha(3 - x)$, đáy tại $x = \alpha$. $q(\alpha) = 3\alpha - \alpha^2/2$, cực đại tại $\alpha = 3$, giá trị $4.5$, đúng bằng $\frac{1}{2} \times 9$.

</details>

**Bài 2.** Dùng hai điểm 0 và 1 để chỉ ra $k(x, z) = -(x - z)^2$ không phải kernel.

<details>
<summary>Lời giải</summary>

Ma trận Gram có đường chéo 0 và ngoài đường chéo $-1$, trị riêng $1$ và $-1$. Có trị riêng âm nên không hợp lệ.

</details>

**Bài 3.** Viết $\lVert \phi(\mathbf{x}) - \phi(\mathbf{z}) \rVert^2$ theo $k$. Với RBF, giá trị lớn nhất có thể là bao nhiêu?

<details>
<summary>Lời giải</summary>

$k(\mathbf{x}, \mathbf{x}) - 2k(\mathbf{x}, \mathbf{z}) + k(\mathbf{z}, \mathbf{z})$. Với RBF thành $2 - 2k(\mathbf{x}, \mathbf{z})$, luôn nhỏ hơn 2.

</details>

**Bài 4.** Vì sao bỏ một điểm có $\alpha_i = 0$ thì nghiệm SVM không đổi?

<details>
<summary>Lời giải</summary>

Bộ $(\mathbf{w}, b, \boldsymbol{\alpha})$ sau khi bỏ $\alpha_i$ vẫn thoả mọi điều kiện KKT của bài toán mới, vì số hạng $i$ đóng góp 0. Bài toán lồi nên KKT là đủ để tối ưu.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| Đối ngẫu yếu | $q(\boldsymbol{\alpha}) \le p^\star$ | $\boldsymbol{\alpha} \ge \mathbf{0}$ |
| Đối ngẫu mạnh | $\max q = p^\star$ | lồi và Slater |
| Bề rộng lề | $2/\lVert \mathbf{w} \rVert$ | điểm gần nhất có $y f = 1$ |
| Nghiệm SVM | $\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_ i$ | $0 \le \alpha_i \le C$ |
| Kernel hợp lệ | Gram nửa xác định dương | mọi tập điểm hữu hạn |

## 9. Đọc thêm

- [SVM95](https://doi.org/10.1007/BF00994018): Cortes, Vapnik, SVM lề mềm.
- [CVX](https://web.stanford.edu/~boyd/cvxbook/): chương về đối ngẫu.
- [MML](https://mml-book.github.io/), chương 12: SVM.

---

[Lộ trình](../lo-trinh.md) · [Bảng công thức](bang-cong-thuc.md) · Liên quan: [Khoảng cách và số chiều](khoang-cach-va-so-chieu.md), [Ngày 28](../tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md)
