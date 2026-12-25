# Ngày 12: Jacobian, Hessian và Taylor nhiều biến

> **Học xong bạn làm được:** tính Jacobian của hàm vector (kể cả softmax), dùng trị riêng của Hessian để phân loại điểm dừng, và đọc được độ cong của mặt mất mát.
> **Cần học trước:** [ngày 11](ngay-11-dao-ham-rieng-gradient.md), và trị riêng ở [ngày 06](../tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md).

## 1. Trực giác

Gradient trả lời: đi hướng nào thì mất mát giảm. Còn hai câu hỏi nữa.

1. **Một lớp mạng có nhiều đầu ra. Mỗi đầu ra đổi thế nào khi từng đầu vào đổi?** Cần cả một bảng số, đó là **Jacobian**.
2. **Đứng ở chỗ gradient bằng 0, đây là đáy, là đỉnh, hay là yên ngựa?** Cần biết mặt cong thế nào, đó là **Hessian**.

![Ba mặt 3D có gradient bằng 0 tại gốc: cực tiểu với hai trị riêng dương, cực đại với hai trị riêng âm, điểm yên ngựa với một dương một âm](../figures/tuan-2/ngay-12-diem-dung-3d.png)

Ở yên ngựa, đi theo đường liền thì lên, đi theo đường đứt thì xuống.

```mermaid
flowchart LR
  F["Hàm f"]:::a --> S["Đầu ra là một số"]:::b
  F --> V["Đầu ra là vector m chiều"]:::b
  S --> G["Đạo hàm bậc 1<br/>Gradient: d x 1"]:::c
  V --> J["Đạo hàm bậc 1<br/>Jacobian: m x d"]:::c
  G -->|"lấy Jacobian của gradient"| H["Đạo hàm bậc 2<br/>Hessian: d x d"]:::d
  classDef a fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef b fill:#f3f3f3,color:#191919,stroke:#9a9a9a
  classDef c fill:#f47230,color:#191919,stroke:#b8480f
  classDef d fill:#00b894,color:#191919,stroke:#00705a
```

## 2. Khái niệm

### Jacobian

Cho $\mathbf{f}: \mathbb{R}^d \to \mathbb{R}^m$ có các thành phần $f_1, \dots, f_m$. Jacobian là ma trận $m \times d$, **hàng theo đầu ra, cột theo đầu vào**:

```math
J_{ij} = \frac{\partial f_i}{\partial x_j}, \qquad \mathbf{J} = \begin{pmatrix} \nabla f_1^\top \\ \vdots \\ \nabla f_m^\top \end{pmatrix} \in \mathbb{R}^{m \times d}
```

Khi $m = 1$, Jacobian là vector hàng $\nabla f^\top$. Nếu $\mathbf{f}$ khả vi:

```math
\mathbf{f}(\mathbf{x} + \mathbf{h}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}(\mathbf{x})\,\mathbf{h}, \qquad (m \times 1) = (m \times d)(d \times 1)
```

Nói cách khác, nhìn đủ gần thì mọi hàm khả vi đều là một phép biến đổi tuyến tính (cộng tịnh tiến), và $\mathbf{J}$ là ma trận của phép biến đổi đó.

![Lưới vuông ở đầu vào bị hàm phi tuyến uốn cong; ô vuông nhỏ gần trở thành hình bình hành có hai cạnh là hai cột của Jacobian](../figures/tuan-2/ngay-12-jacobian-luoi.png)

Khi $m = d$, $\lvert \det \mathbf{J} \rvert$ là tỉ lệ phóng diện tích hoặc thể tích ngay quanh điểm đang xét. Toạ độ cực có $\det \mathbf{J} = r$, chính là thừa số $r$ ở ngày 10.

### Hessian

Với $f: \mathbb{R}^d \to \mathbb{R}$ có đạo hàm bậc hai:

```math
H_{ij} = \frac{\partial^2 f}{\partial x_i\,\partial x_j}, \qquad \mathbf{H} \in \mathbb{R}^{d \times d}
```

Nếu các đạo hàm riêng bậc hai **liên tục** (hàm lớp $C^2$) thì thứ tự lấy đạo hàm không quan trọng (định lý Schwarz), nên $\mathbf{H}$ **đối xứng**. Nhờ đó áp dụng được định lý phổ của ngày 06: trị riêng thực, vector riêng trực giao.

### Taylor bậc hai nhiều biến

Với $f$ thuộc lớp $C^2$ và $\mathbf{h} \in \mathbb{R}^{d}$ nhỏ:

```math
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \underbrace{\nabla f(\mathbf{x})^\top \mathbf{h}}_{(1 \times d)(d \times 1)} + \frac12 \underbrace{\mathbf{h}^\top \mathbf{H}(\mathbf{x})\,\mathbf{h}}_{(1 \times d)(d \times d)(d \times 1)}
```

Sai số nhỏ hơn hẳn $\lVert \mathbf{h} \rVert^2$ khi $\mathbf{h} \to \mathbf{0}$.

### Độ cong theo hướng

Đi theo vector đơn vị $\mathbf{u}$, đạo hàm bậc hai của $t \mapsto f(\mathbf{x} + t\mathbf{u})$ tại $t = 0$ là $\mathbf{u}^\top \mathbf{H} \mathbf{u}$. Nếu $\mathbf{u}$ là vector riêng ứng với trị riêng $\lambda$, độ cong đúng bằng $\lambda$. Với mọi hướng khác:

```math
\lambda_{\min} \le \mathbf{u}^\top \mathbf{H}\mathbf{u} \le \lambda_{\max}
```

Khi mọi trị riêng dương, đường mức $\frac12 \mathbf{x}^\top\mathbf{H}\mathbf{x} = c$ là elip có trục theo các vector riêng, bán trục dài $\sqrt{2c/\lambda_i}$.

![Ba elip đường mức với trị riêng (1, 1), (4, 1), (16, 1): trị riêng càng lớn thì bán trục tương ứng càng ngắn](../figures/tuan-2/ngay-12-elip-do-cong.png)

Tỉ số $\kappa = \lambda_{\max}/\lambda_{\min}$ là số điều kiện. $\kappa$ lớn thì elip dẹt, gradient descent đi zíc zắc.

### Phân loại điểm dừng

Cho $f$ lớp $C^2$ quanh $\mathbf{x}^\ast$ và $\nabla f(\mathbf{x}^\ast) = \mathbf{0}$. Khi đó $f(\mathbf{x}^\ast + \mathbf{h}) - f(\mathbf{x}^\ast) \approx \frac12 \mathbf{h}^\top\mathbf{H}\mathbf{h}$, nên dấu của các trị riêng quyết định:

| Trị riêng của $\mathbf{H}(\mathbf{x}^\ast)$ | Kết luận |
|---|---|
| Tất cả $\gt 0$ (xác định dương) | Cực tiểu địa phương chặt |
| Tất cả $\lt 0$ (xác định âm) | Cực đại địa phương chặt |
| Có cả âm lẫn dương | Điểm yên ngựa |
| Có trị riêng 0, các trị riêng khác 0 (nếu có) cùng dấu | **Chưa kết luận được** (Hessian suy biến) |

Dòng cuối cần nhấn mạnh. Ba hàm $x^2 + y^4$, $x^2 - y^4$, $x^2 + y^3$ có cùng Hessian $\mathrm{diag}(2, 0)$ tại gốc. Hàm đầu có cực tiểu, hai hàm sau thì không.

**Chiều ngược lại (điều kiện cần):** nếu $\mathbf{x}^\ast$ là cực tiểu địa phương thì mọi trị riêng $\ge 0$, chứ không nhất thiết $\gt 0$.

**Trường hợp hai biến** dùng định thức $D = f_{xx}f_{yy} - f_{xy}^2$ (tích hai trị riêng):
$D \gt 0$ và $f_{xx} \gt 0$ là cực tiểu; $D \gt 0$ và $f_{xx} \lt 0$ là cực đại; $D \lt 0$ là yên ngựa; $D = 0$ thì chưa rõ.

**Tính lồi.** $f$ lớp $C^2$ trên tập lồi mở là hàm lồi khi và chỉ khi $\mathbf{H}(\mathbf{x})$ nửa xác định dương tại *mọi* điểm. Khi đó điểm dừng nào cũng là cực tiểu toàn cục.

## 3. Ví dụ tính tay

**Ví dụ 1: Jacobian.** $\mathbf{f}(x, y) = (x^2 y,\ x + 3y)^\top$ tại $(1, 2)$:

```math
\mathbf{J} = \begin{pmatrix} 2xy & x^2 \\ 1 & 3 \end{pmatrix} = \begin{pmatrix} 4 & 1 \\ 1 & 3 \end{pmatrix}
```

Dời đầu vào $\mathbf{h} = (0.01;\ 0)^\top$ thì đầu ra dời khoảng $(0.04;\ 0.01)^\top$, tức $0.01$ lần cột đầu.

**Ví dụ 2: phân loại.** $f(x, y) = x^3 - 3x + y^2$.

1. $\nabla f = (3x^2 - 3,\ 2y)^\top = \mathbf{0}$ cho hai điểm $(1, 0)$ và $(-1, 0)$.
2. $\mathbf{H} = \mathrm{diag}(6x, 2)$.
3. Tại $(1, 0)$: trị riêng 6 và 2, cực tiểu địa phương, $f = -2$.
4. Tại $(-1, 0)$: trị riêng $-6$ và 2, điểm yên ngựa.
5. Cực tiểu này không toàn cục, vì $f \to -\infty$ khi $x \to -\infty$.

**Ví dụ 3: Hessian không chéo.** $f(x,y) = x^2 + xy + y^2$ có

```math
\mathbf{H} = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}
```

Trị riêng 3 theo hướng $(1,1)/\sqrt2$ và 1 theo hướng $(1,-1)/\sqrt2$. Cực tiểu tại gốc, cong gấp 3 lần theo đường chéo chính.

## 4. Ứng dụng trong ML

### Jacobian của softmax

Softmax biến vector điểm số $\mathbf{z} \in \mathbb{R}^K$ thành xác suất $p_i = e^{z_i}/S$ với $S = \sum_k e^{z_k}$. Dùng quy tắc thương:

- $i = j$: $\frac{\partial p_i}{\partial z_i} = \frac{e^{z_i}S - e^{z_i}e^{z_i}}{S^2} = p_i(1 - p_i)$.
- $i \neq j$: $\frac{\partial p_i}{\partial z_j} = -\frac{e^{z_i}e^{z_j}}{S^2} = -p_i p_j$.

```math
\mathbf{J} = \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top \in \mathbb{R}^{K \times K}
```

Mỗi hàng và mỗi cột có tổng bằng 0: tổng xác suất luôn là 1, lớp này tăng thì lớp khác phải giảm. Vì vậy $\mathbf{J}$ không khả nghịch: cộng cùng một số vào mọi $z_i$ không làm $\mathbf{p}$ đổi.

Với $\mathbf{p} = (\frac16, \frac13, \frac12)^\top$:

```math
\mathbf{J} = \begin{pmatrix} 5/36 & -1/18 & -1/12 \\ -1/18 & 2/9 & -1/6 \\ -1/12 & -1/6 & 1/4 \end{pmatrix}
```

### Độ cong của mặt mất mát

- **MSE của hồi quy tuyến tính**: $\mathbf{H} = \frac2n \mathbf{X}^\top\mathbf{X}$, cỡ $(d \times n)(n \times d) = d \times d$, không phụ thuộc $\mathbf{w}$. Vì $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \lVert\mathbf{X}\mathbf{v}\rVert^2 \ge 0$ nên MSE lồi.
- **Tốc độ học tối đa.** Với hàm bậc hai có $\mathbf{H}$ xác định dương, gradient descent hội tụ từ mọi điểm xuất phát khi và chỉ khi $0 \lt \eta \lt 2/\lambda_{\max}$. Hướng cong nhất quyết định bước, hướng phẳng nhất quyết định thời gian chờ.
- **Chuẩn hoá đặc trưng** thường làm $\kappa$ của $\mathbf{X}^\top\mathbf{X}$ nhỏ lại, nên huấn luyện nhanh hơn.
- **Newton nhiều biến**: giải $\mathbf{H}\mathbf{h} = -\nabla f$ rồi đặt $\mathbf{x} \leftarrow \mathbf{x} + \mathbf{h}$. Mạng có $d$ tham số thì $\mathbf{H}$ có $d^2$ phần tử, nên deep learning hiếm khi tính cả Hessian.
- **Điểm yên ngựa** có thể rất nhiều trong mạng sâu. Chỉ cần một trị riêng âm là có đường đi xuống.

## 5. Code NumPy

```python
import numpy as np

def num_jac(f, x, h=1e-5):
    """Jacobian m x d bằng sai phân trung tâm."""
    cols = [(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(x.size)]
    return np.stack(cols, axis=1)

def softmax(z):
    e = np.exp(z - z.max())                    # trừ max để không tràn số
    return e / e.sum()

z = np.log([1.0, 2.0, 3.0])
p = softmax(z)
J = np.diag(p) - np.outer(p, p)
print("p =", p.round(4))
print(J.round(4))
print("khớp sai phân:", np.allclose(J, num_jac(softmax, z)), " tổng hàng:", np.abs(J.sum(1)).max() < 1e-12)

# Hessian là Jacobian của gradient
grad = lambda v: np.array([3 * v[0] ** 2 - 3, 2 * v[1]])
for pt in ([1.0, 0.0], [-1.0, 0.0]):
    lam = np.linalg.eigvalsh(num_jac(grad, np.array(pt)))
    kind = "cực tiểu" if lam.min() > 1e-8 else "cực đại" if lam.max() < -1e-8 \
        else "yên ngựa" if lam.min() < -1e-8 and lam.max() > 1e-8 else "chưa kết luận"
    print(pt, "trị riêng", lam.round(3), "->", kind)

# Ngưỡng tốc độ học 2 / lambda_max trên hàm bậc hai
H = np.array([[2.0, 1.0], [1.0, 2.0]])
lmax = np.linalg.eigvalsh(H).max()
for eta in [0.95 * 2 / lmax, 1.05 * 2 / lmax]:
    x = np.array([1.0, 0.5])
    for _ in range(100):
        x = x - eta * H @ x
    print(f"eta = {eta:.3f}: |x| sau 100 bước = {np.linalg.norm(x):.1e}")
```

```text
p = [0.1667 0.3333 0.5   ]
[[ 0.1389 -0.0556 -0.0833]
 [-0.0556  0.2222 -0.1667]
 [-0.0833 -0.1667  0.25  ]]
khớp sai phân: True  tổng hàng: True
[1.0, 0.0] trị riêng [2. 6.] -> cực tiểu
[-1.0, 0.0] trị riêng [-6.  2.] -> yên ngựa
eta = 0.633: |x| sau 100 bước = 2.8e-05
eta = 0.700: |x| sau 100 bước = 1.5e+04
```

## 6. Lỗi thường gặp

- **Lẫn hàng và cột của Jacobian.** Khoá này: hàng là đầu ra, cột là đầu vào. Hãy kiểm tra bằng cỡ $m \times d$.
- **Gradient bằng 0 nên kết luận là cực tiểu.** Còn cực đại, yên ngựa và trường hợp suy biến.
- **Trị riêng nhỏ nhất bằng 0 mà vẫn kết luận cực tiểu.** Đó mới chỉ là điều kiện cần.
- **Chỉ nhìn đường chéo Hessian.** $f = x^2 + 4xy + y^2$ có đường chéo $2, 2$ dương, nhưng trị riêng là 6 và $-2$: yên ngựa.
- **Quên hệ số 1/2** trong Taylor bậc hai.

## 7. Bài tập

**Bài 1.** Tính Jacobian của $\mathbf{f}(r, \theta) = (r\cos\theta, r\sin\theta)^\top$ và định thức của nó.

<details><summary>Lời giải</summary>

```math
\mathbf{J} = \begin{pmatrix} \cos\theta & -r\sin\theta \\ \sin\theta & r\cos\theta \end{pmatrix}, \qquad \det\mathbf{J} = r\cos^2\theta + r\sin^2\theta = r
```

</details>

**Bài 2.** Tìm và phân loại mọi điểm dừng của $f(x, y) = x^4 + y^4 - 4xy$.

<details><summary>Lời giải</summary>

$\nabla f = (4x^3 - 4y,\ 4y^3 - 4x)^\top = \mathbf{0}$ cho $y = x^3$, $x = y^3 = x^9$, nên $x \in \lbrace 0, 1, -1 \rbrace$. Các điểm: $(0,0), (1,1), (-1,-1)$.

$\mathbf{H}$ có đường chéo $12x^2, 12y^2$ và phần ngoài đường chéo $-4$. Tại gốc: $D = 0 - 16 \lt 0$, yên ngựa. Tại $\pm(1,1)$: $D = 144 - 16 = 128 \gt 0$, $f_{xx} = 12 \gt 0$, cực tiểu với $f = -2$.

</details>

**Bài 3.** Chứng minh Jacobian của softmax nửa xác định dương.

<details><summary>Lời giải</summary>

Với $\mathbf{v}$ bất kỳ: $\mathbf{v}^\top\mathbf{J}\mathbf{v} = \sum_i p_i v_i^2 - (\sum_i p_i v_i)^2$. Đây là phương sai của biến ngẫu nhiên nhận giá trị $v_i$ với xác suất $p_i$, nên $\ge 0$. Bằng 0 khi mọi $v_i$ bằng nhau.

</details>

**Bài 4.** Với cross-entropy $\ell = -\log p_c$ ($c$ là lớp đúng), dùng Jacobian softmax chứng minh $\nabla_{\mathbf{z}} \ell = \mathbf{p} - \mathbf{y}$, trong đó $\mathbf{y}$ là vector one-hot.

<details><summary>Lời giải</summary>

$\frac{\partial \ell}{\partial z_j} = -\frac{1}{p_c}\frac{\partial p_c}{\partial z_j}$. Nếu $j = c$: $-\frac{p_c(1-p_c)}{p_c} = p_c - 1$. Nếu $j \neq c$: $-\frac{-p_c p_j}{p_c} = p_j$. Cả hai gộp thành $p_j - y_j$.

</details>

**Bài 5.** Hàm $f(x,y) = x^2 - y^4$ có $\mathbf{H}(0,0) = \mathrm{diag}(2, 0)$. Chứng minh trực tiếp gốc không phải cực trị.

<details><summary>Lời giải</summary>

Đi theo trục $x$: $f(t, 0) = t^2 \gt 0$. Đi theo trục $y$: $f(0, t) = -t^4 \lt 0$. Gần gốc tuỳ ý đều có điểm lớn hơn và điểm nhỏ hơn $f(0,0) = 0$, nên không phải cực trị. Phép thử Hessian không thấy được vì nó chỉ nhìn đến bậc hai.

</details>

**Bài 6.** Hồi quy có $\frac2n\mathbf{X}^\top\mathbf{X} = \mathrm{diag}(100, 1)$. Tìm ngưỡng tốc độ học. Với $\eta = 0.01$, sau bao nhiêu bước sai số theo trục thứ hai giảm 10 lần?

<details><summary>Lời giải</summary>

Ngưỡng $2/100 = 0.02$. Theo trục thứ hai, mỗi bước nhân sai số với $1 - 0.01 \cdot 1 = 0.99$. Cần $0.99^k \le 0.1$, tức $k \ge \frac{\log 0.1}{\log 0.99} \approx 229.1$, nên 230 bước. Theo trục thứ nhất chỉ cần 1 bước. Chuẩn hoá đặc trưng xoá sự chênh lệch này.

</details>

## 8. Tóm tắt

| Nội dung | Công thức | Kích thước |
|---|---|---|
| Jacobian | $J_{ij} = \partial f_i/\partial x_j$ | $m \times d$ |
| Hessian | $H_{ij} = \partial^2 f/\partial x_i\partial x_j$ | $d \times d$, đối xứng nếu $C^2$ |
| Taylor bậc 2 | $f + \nabla f^\top\mathbf{h} + \frac12\mathbf{h}^\top\mathbf{H}\mathbf{h}$ | số |
| Độ cong theo $\mathbf{u}$ | $\mathbf{u}^\top\mathbf{H}\mathbf{u}$ | số |
| Softmax | $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | $K \times K$ |
| MSE | $\mathbf{H} = \frac2n\mathbf{X}^\top\mathbf{X}$ | $d \times d$ |

## 9. Đọc thêm

- MML, chương 5 (Jacobian, Hessian, Taylor nhiều biến): [mml-book.github.io](https://mml-book.github.io/).
- DL, chương 4 (Jacobian, Hessian và độ cong): [deeplearningbook.org](https://www.deeplearningbook.org/).
- [MIT 18.02SC](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/): phép thử đạo hàm bậc hai.

---

Bài trước: [Ngày 11: Đạo hàm riêng, gradient và đạo hàm theo hướng](ngay-11-dao-ham-rieng-gradient.md) · Bài sau: [Ngày 13: Đạo hàm ma trận và quy tắc chuỗi](ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md)
