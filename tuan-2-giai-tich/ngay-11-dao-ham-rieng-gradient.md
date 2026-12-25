# Ngày 11: Đạo hàm riêng, gradient và đạo hàm theo hướng

> **Học xong bạn làm được:** tính gradient của hàm nhiều biến, giải thích vì sao nó chỉ hướng tăng nhanh nhất và vuông góc với đường mức, suy ra gradient của MSE.
> **Cần học trước:** [ngày 08](ngay-08-ham-so-gioi-han-dao-ham.md), và tích vô hướng ở [ngày 02](../tuan-1-dai-so-tuyen-tinh/ngay-02-tich-vo-huong-chuan.md).

## 1. Trực giác

Bạn đứng trên sườn núi trong sương mù và muốn xuống thung lũng. Bạn chỉ cảm nhận được độ dốc dưới chân. Một biến thì chỉ có hai lựa chọn: trái hoặc phải. Hai biến trở lên thì có vô số hướng, và mỗi hướng có một độ dốc riêng.

Tin tốt: với hàm khả vi (định nghĩa ở mục 2), chỉ cần biết độ dốc theo từng trục toạ độ, ta suy ra được độ dốc theo *mọi* hướng. Vector gom các độ dốc theo trục gọi là **gradient**. Nó chỉ về phía dốc lên nhanh nhất. Muốn xuống núi, hãy đi ngược lại.

![Đường mức của f = x²/2 + y² với bốn vector gradient, mỗi vector vuông góc với tiếp tuyến của đường mức và hướng ra phía giá trị lớn](../figures/tuan-2/ngay-11-gradient-duong-muc.png)

## 2. Khái niệm

### Hàm nhiều biến và đường mức

Hàm $f: \mathbb{R}^d \to \mathbb{R}$ nhận vector $\mathbf{x} = (x_1, \dots, x_d)^\top$ và trả về một số. **Tập mức** (level set) ở mức $c$ là tập các $\mathbf{x}$ có $f(\mathbf{x}) = c$. Với $d = 2$ đó là đường mức, giống đường đồng mức trên bản đồ; với $d = 3$ đó là mặt mức.

### Đạo hàm riêng

Đạo hàm riêng (partial derivative) theo $x_i$: giữ mọi biến khác đứng yên, chỉ cho $x_i$ thay đổi.

```math
\frac{\partial f}{\partial x_i}(\mathbf{x}) = \lim_{h \to 0} \frac{f(\mathbf{x} + h\mathbf{e}_i) - f(\mathbf{x})}{h}
```

$\mathbf{e}_ i$ là vector đơn vị theo trục $i$: thành phần $i$ bằng 1, còn lại bằng 0. Khi tính tay, coi các biến khác là hằng số và dùng mọi quy tắc của ngày 08.

### Gradient

```math
\nabla f(\mathbf{x}) = \begin{pmatrix} \partial f/\partial x_1 \\ \vdots \\ \partial f/\partial x_d \end{pmatrix} \in \mathbb{R}^{d}
```

Trong khoá này gradient là vector **cột**, cùng cỡ với $\mathbf{x}$, nên phép trừ $\mathbf{x} - \eta \nabla f(\mathbf{x})$ luôn hợp lệ.

### Khả vi và mặt phẳng tiếp xúc

$f$ **khả vi** tại $\mathbf{x}$ nếu gần $\mathbf{x}$ nó xấp xỉ được bằng một hàm tuyến tính, với sai số nhỏ hơn hẳn độ dời:

```math
f(\mathbf{x} + \mathbf{h}) = f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h} + r(\mathbf{h}), \qquad \lim_{\mathbf{h} \to \mathbf{0}} \frac{r(\mathbf{h})}{\lVert \mathbf{h} \rVert} = 0
```

Kích thước: $(1 \times d)(d \times 1)$ cho ra một số. Với hai biến, phần tuyến tính là **mặt phẳng tiếp xúc** tại $(a, b)$:

```math
z = f(a,b) + \frac{\partial f}{\partial x}(a,b)\,(x-a) + \frac{\partial f}{\partial y}(a,b)\,(y-b)
```

![Trái: mặt f = x²/2 + y² và mặt phẳng tiếp xúc tại (1, −1). Phải: hai lát cắt theo trục x và trục y có tiếp tuyến dốc 1 và −2](../figures/tuan-2/ngay-11-mat-phang-tiep-xuc.png)

**Có đạo hàm riêng chưa chắc đã khả vi.** Đây là điểm khác hẳn trường hợp một biến. Xét $f(x,y) = \frac{xy}{x^2+y^2}$ với $(x,y) \neq (0,0)$ và $f(0,0) = 0$. Trên hai trục $f = 0$, nên cả hai đạo hàm riêng tại gốc tồn tại và bằng 0. Nhưng trên đường $y = x$ thì $f = 1/2$: hàm còn không liên tục tại gốc.

**Điều kiện đủ hay dùng:** nếu mọi đạo hàm riêng tồn tại quanh $\mathbf{x}$ và liên tục tại $\mathbf{x}$ thì $f$ khả vi tại $\mathbf{x}$. Hàm có mọi đạo hàm riêng liên tục gọi là hàm lớp $C^1$.

| Quan hệ | Đúng hay sai |
|---|---|
| Đạo hàm riêng liên tục, suy ra khả vi | Đúng |
| Khả vi, suy ra liên tục và có mọi đạo hàm riêng | Đúng |
| Có mọi đạo hàm riêng, suy ra khả vi | Sai |

### Đạo hàm theo hướng

Cho $\mathbf{u}$ là vector đơn vị, $\lVert \mathbf{u} \rVert = 1$. Đạo hàm theo hướng (directional derivative) là tốc độ thay đổi khi đi từ $\mathbf{x}$ theo $\mathbf{u}$:

```math
D_{\mathbf{u}} f(\mathbf{x}) = \lim_{t \to 0} \frac{f(\mathbf{x} + t\mathbf{u}) - f(\mathbf{x})}{t}
```

Nếu $f$ khả vi, thay $\mathbf{h} = t\mathbf{u}$ vào công thức trên, ta được ngay:

```math
D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \lVert \nabla f(\mathbf{x}) \rVert \cos\theta
```

với $\theta$ là góc giữa $\mathbf{u}$ và gradient. Từ đây suy ra ba kết luận, giả sử $\nabla f(\mathbf{x}) \neq \mathbf{0}$:

1. $\theta = 0$: $f$ **tăng nhanh nhất** theo hướng gradient, tốc độ $\lVert \nabla f \rVert$.
2. $\theta = 180^\circ$: $f$ **giảm nhanh nhất** theo hướng $-\nabla f$, tốc độ $-\lVert \nabla f \rVert$.
3. $\theta = 90^\circ$: tốc độ bằng 0.

![Đạo hàm theo hướng của x² + 2y² tại (2, 1) là đường cosin theo góc: lớn nhất tại 45 độ, bằng 0 tại 135 độ, nhỏ nhất tại 225 độ](../figures/tuan-2/ngay-11-dao-ham-theo-huong.png)

**Gradient vuông góc đường mức.** Cho $\mathbf{r}(t)$ là một đường cong trơn nằm trong tập mức, tức $f(\mathbf{r}(t)) = c$. Lấy đạo hàm hai vế theo $t$: $\nabla f(\mathbf{r}(t))^\top \mathbf{r}'(t) = 0$. Vector $\mathbf{r}'(t)$ tiếp xúc với tập mức, nên gradient vuông góc với nó.

"Nhanh nhất" ở đây hiểu theo khoảng cách Euclid, và chỉ đúng *ngay tại* điểm đang đứng. Hướng $-\nabla f$ thường không chỉ thẳng về cực tiểu, trừ khi đường mức là đường tròn.

### Điều kiện cần của cực trị

Nếu $\mathbf{x}^\ast$ là cực trị địa phương ở bên trong miền và $f$ khả vi tại đó thì $\nabla f(\mathbf{x}^\ast) = \mathbf{0}$. Chiều ngược lại sai: có điểm yên ngựa, xem [ngày 12](ngay-12-jacobian-hessian.md).

## 3. Ví dụ tính tay

**Ví dụ 1.** $f(x, y) = x^2 + 2y^2$ tại điểm $(2, 1)$.

1. $\frac{\partial f}{\partial x} = 2x = 4$, $\frac{\partial f}{\partial y} = 4y = 4$. Vậy $\nabla f = (4, 4)^\top$, độ dài $\sqrt{32} \approx 5.66$.
2. Đi theo hướng $(3, 4)$. Phải chuẩn hoá trước: $\mathbf{u} = (0.6;\ 0.8)^\top$. $D_{\mathbf{u}} f = 4 \cdot 0.6 + 4 \cdot 0.8 = 5.6$.
3. Mặt phẳng tiếp xúc: $f(2,1) = 6$, nên $z = 6 + 4(x-2) + 4(y-1)$.
4. Dự báo tại $(2.1;\ 0.9)$: $6 + 0.4 - 0.4 = 6$. Giá trị thật: $4.41 + 1.62 = 6.03$. Sai 0.03, cỡ bình phương của độ dời.

**Ví dụ 2: gradient của MSE.** Dữ liệu ba điểm $(1; 1), (2; 2), (3; 2)$, mô hình $\hat{y} = b + wx$. Bắt đầu với $b = w = 0$, phần dư $\hat{y}_ i - y_i$ là $-1, -2, -2$.

- $L = (1 + 4 + 4)/3 = 3$.
- $\frac{\partial L}{\partial b} = \frac23(-1 - 2 - 2) = -\frac{10}{3}$.
- $\frac{\partial L}{\partial w} = \frac23(-1 \cdot 1 - 2 \cdot 2 - 2 \cdot 3) = -\frac{22}{3}$.

Cả hai âm nên nâng cả hệ số chặn lẫn hệ số góc đều làm mất mát giảm.

## 4. Ứng dụng trong ML

**Gradient của MSE cho hồi quy tuyến tính.** Dữ liệu $\mathbf{X} \in \mathbb{R}^{n \times d}$, nhãn $\mathbf{y} \in \mathbb{R}^{n}$, tham số $\mathbf{w} \in \mathbb{R}^{d}$. Phần dư của mẫu $i$ là $r_i = \sum_j X_{ij} w_j - y_i$.

```math
L(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^n r_i^2
\quad\Rightarrow\quad \frac{\partial L}{\partial w_k} = \frac{2}{n}\sum_{i=1}^n r_i X_{ik}
```

Tổng theo $i$ của $X_{ik} r_i$ chính là thành phần thứ $k$ của $\mathbf{X}^\top \mathbf{r}$. Gom lại:

```math
\nabla L(\mathbf{w}) = \frac{2}{n}\,\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}), \qquad (d \times 1) = (d \times n)(n \times 1)
```

Cách đọc: mỗi thành phần gradient đo mức tương quan giữa một đặc trưng và phần dư. Khi phần dư trực giao với mọi đặc trưng thì gradient bằng 0. Đó chính là phương trình chuẩn của ngày 05.

![Trái: mặt mất mát MSE của ví dụ 2 với đường đi gradient descent tiến về nghiệm. Phải: các đường thẳng tương ứng sau 0, 1, 5 và 60 bước](../figures/tuan-2/ngay-11-mat-mat-mse.png)

Đường đi gấp khúc rồi mới bò dọc thung lũng, vì đường mức là elip dẹt. Ngày 12 và ngày 27 giải thích hiện tượng này bằng trị riêng.

Các chỗ khác dùng gradient: lấy gradient theo *ảnh đầu vào* để tạo ví dụ đối kháng hoặc bản đồ nổi bật (saliency); cắt gradient (gradient clipping) theo $\lVert \nabla L \rVert$ để tránh bước quá dài.

## 5. Code NumPy

```python
import numpy as np

def num_grad(f, x, h=1e-5):
    """Gradient bằng sai phân trung tâm, cùng cỡ với x."""
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g

# 1. Hướng nào tăng nhanh nhất? Thử 360 hướng.
f = lambda v: v[0] ** 2 + 2 * v[1] ** 2
p = np.array([2.0, 1.0])
deg = np.arange(360)
U = np.c_[np.cos(np.radians(deg)), np.sin(np.radians(deg))]
gain = np.array([f(p + 1e-4 * u) - f(p) for u in U])
g = num_grad(f, p)
print("gradient:", np.round(g, 6))
print("hướng tốt nhất:", deg[gain.argmax()], "độ; hướng gradient:",
      round(np.degrees(np.arctan2(g[1], g[0]))), "độ")

# 2. Gradient của MSE và gradient descent
X = np.array([[1, 1], [1, 2], [1, 3.0]])       # cột đầu là hệ số chặn
y = np.array([1, 2, 2.0])
mse = lambda w: np.mean((X @ w - y) ** 2)
grad = lambda w: 2 / len(y) * X.T @ (X @ w - y)
w = np.zeros(2)
print("công thức:", grad(w).round(4), " sai phân:", num_grad(mse, w).round(4))
for step in range(301):
    if step in (0, 1, 10, 300):
        print(f"bước {step:3d}: w = {w.round(4)}, MSE = {mse(w):.4f}")
    w = w - 0.15 * grad(w)
```

```text
gradient: [4. 4.]
hướng tốt nhất: 45 độ; hướng gradient: 45 độ
công thức: [-3.3333 -7.3333]  sai phân: [-3.3333 -7.3333]
bước   0: w = [0. 0.], MSE = 3.0000
bước   1: w = [0.5 1.1], MSE = 1.3633
bước  10: w = [0.4026 0.603 ], MSE = 0.0660
bước 300: w = [0.6667 0.5   ], MSE = 0.0556
```

## 6. Lỗi thường gặp

- **Quên chuẩn hoá hướng $\mathbf{u}$.** Nếu $\lVert \mathbf{u} \rVert \neq 1$, kết quả bị nhân theo độ dài.
- **Nhầm không gian.** Gradient nằm trong không gian *tham số* (mặt phẳng $xy$), không phải mũi tên bám trên mặt 3D.
- **Cho rằng gradient chỉ thẳng tới cực tiểu.** Nó chỉ cho biết hướng tốt nhất ngay tại chỗ.
- **Cập nhật từng tham số rồi dùng ngay giá trị mới** để tính đạo hàm riêng tiếp theo. Gradient descent phải tính cả vector trước rồi mới cập nhật.
- **Sai cỡ mảng.** Nếu `y` có cỡ `(n, 1)` còn `X @ w` có cỡ `(n,)`, NumPy sẽ broadcast phép trừ thành ma trận `(n, n)` mà không báo lỗi.

## 7. Bài tập

**Bài 1.** Tính gradient của $f(x, y) = x^2 y + e^{xy}$ tại $(1, 0)$.

<details><summary>Lời giải</summary>

$\partial_x f = 2xy + y e^{xy} = 0$; $\partial_y f = x^2 + x e^{xy} = 1 + 1 = 2$. Vậy $\nabla f(1, 0) = (0, 2)^\top$.

</details>

**Bài 2.** Nhiệt độ $T(x, y) = 100 - x^2 - 4y^2$. Đứng tại $(3, 1)$, đi hướng nào thì mát nhanh nhất, tốc độ bao nhiêu? Hướng nào nhiệt độ không đổi (bậc 1)?

<details><summary>Lời giải</summary>

$\nabla T = (-2x, -8y)^\top = (-6, -8)^\top$, độ dài 10. Mát nhanh nhất theo $-\nabla T/10 = (0.6;\ 0.8)^\top$, tốc độ $-10$ độ trên một đơn vị dài. Không đổi theo hướng vuông góc: $\pm(0.8;\ -0.6)^\top$.

</details>

**Bài 3.** Chứng minh $\nabla \lVert \mathbf{x} \rVert_2 = \mathbf{x}/\lVert \mathbf{x} \rVert_2$ với $\mathbf{x} \neq \mathbf{0}$. Tại $\mathbf{0}$ thì sao?

<details><summary>Lời giải</summary>

$\lVert \mathbf{x} \rVert = (\sum_j x_j^2)^{1/2}$, nên $\partial_i = \frac12 (\sum_j x_j^2)^{-1/2} \cdot 2x_i = x_i/\lVert \mathbf{x} \rVert$. Tại $\mathbf{0}$ hàm không khả vi: dọc mỗi trục nó là $\lvert t \rvert$. Còn $\lVert \mathbf{x} \rVert^2$ khả vi khắp nơi với gradient $2\mathbf{x}$, nên L2 regularization dùng dạng bình phương.

</details>

**Bài 4.** Ridge: $L(\mathbf{w}) = \frac1n \lVert \mathbf{X}\mathbf{w} - \mathbf{y} \rVert^2 + \lambda \lVert \mathbf{w} \rVert^2$. Viết gradient kèm kích thước, rồi viết bước cập nhật và chỉ ra "weight decay" ở đâu.

<details><summary>Lời giải</summary>

$\nabla L = \frac2n \mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + 2\lambda\mathbf{w}$, cỡ $d \times 1$. Cập nhật: $\mathbf{w} \leftarrow (1 - 2\eta\lambda)\mathbf{w} - \frac{2\eta}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$. Thừa số $(1 - 2\eta\lambda)$ co trọng số ở mỗi bước, đó là weight decay.

</details>

**Bài 5.** Cho $f(x,y) = \frac{x^2 y}{x^2+y^2}$, $f(0,0) = 0$. Tính mọi đạo hàm theo hướng tại gốc và chứng minh $f$ không khả vi tại đó.

<details><summary>Lời giải</summary>

Với $\mathbf{u} = (\cos\alpha, \sin\alpha)^\top$: $f(t\mathbf{u}) = t\cos^2\alpha\sin\alpha$, nên $D_{\mathbf{u}} f = \cos^2\alpha\sin\alpha$, luôn tồn tại. Hai đạo hàm riêng (góc 0° và 90°) đều bằng 0, tức $\nabla f = \mathbf{0}$. Nếu $f$ khả vi thì mọi $D_{\mathbf{u}} f$ phải bằng 0, nhưng tại $\alpha = 45^\circ$ giá trị là $\frac{\sqrt2}{4} \approx 0.354$. Mâu thuẫn.

</details>

## 8. Tóm tắt

| Nội dung | Công thức |
|---|---|
| Gradient | cột các $\partial f/\partial x_i$, cỡ $d \times 1$ |
| Xấp xỉ bậc 1 | $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top\mathbf{h}$ |
| Đạo hàm theo hướng | $D_{\mathbf{u}} f = \nabla f^\top\mathbf{u}$, cần $\lVert\mathbf{u}\rVert = 1$ và $f$ khả vi |
| Giảm nhanh nhất | hướng $-\nabla f$ |
| Đường mức | $\nabla f$ vuông góc với tập mức |
| MSE | $\nabla L = \frac2n\mathbf{X}^\top(\mathbf{X}\mathbf{w}-\mathbf{y})$ |

## 9. Đọc thêm

- MML, chương 5 (đạo hàm riêng và gradient): [mml-book.github.io](https://mml-book.github.io/). Lưu ý sách này viết gradient dạng vector **hàng**, ngược với khoá này.
- [MIT 18.02SC](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/): phần đạo hàm riêng, gradient, đạo hàm theo hướng.
- DL, chương 4 (tối ưu dựa trên gradient): [deeplearningbook.org](https://www.deeplearningbook.org/).

---

Bài trước: [Ngày 10: Tích phân và ứng dụng](ngay-10-tich-phan.md) · Bài sau: [Ngày 12: Jacobian, Hessian và Taylor nhiều biến](ngay-12-jacobian-hessian.md)
