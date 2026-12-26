# Ngày 06: Trị riêng, vector riêng và chéo hoá

> **Học xong bạn làm được:** tính trị riêng và vector riêng, chéo hoá ma trận, nhận biết ma trận xác định dương, tự viết power iteration.
>
> **Cần học trước:** [Ngày 03](ngay-03-ma-tran-bien-doi-tuyen-tinh.md), [Ngày 04](ngay-04-he-phuong-trinh-hang.md).

## 1. Trực giác

Nhân với ma trận thường làm vector vừa đổi hướng vừa đổi độ dài. Nhưng có những phương đặc biệt mà ma trận **chỉ kéo dài hoặc co lại, không xoay**. Đó là các phương riêng. Biết chúng, ta hiểu ma trận bằng vài con số thay vì cả bảng.

![Nhân với A làm các vector xám đổi hướng, còn v1 chỉ dài gấp ba và v2 giữ nguyên](../figures/tuan-1/ngay-06-vector-rieng-giu-huong.png)

Khái niệm này trả lời trực tiếp các câu hỏi như: trang web nào quan trọng nhất, dữ liệu trải theo hướng nào nhiều nhất, mặt mất mát dốc theo hướng nào.

## 2. Khái niệm

### Định nghĩa

Cho $\mathbf{A} \in \mathbb{R}^{d \times d}$ (**vuông**). Nếu có vector $\mathbf{v} \neq \mathbf{0}$ và số $\lambda$ sao cho

```math
\mathbf{A}\mathbf{v} = \lambda\mathbf{v}
```

thì $\lambda$ là **trị riêng** (eigenvalue), $\mathbf{v}$ là **vector riêng** (eigenvector). Mọi bội khác 0 của $\mathbf{v}$ cũng là vector riêng, nên ta thường chọn độ dài 1. Nếu $\lambda \lt 0$, vector bị quay ngược chiều nhưng vẫn cùng phương.

### Đa thức đặc trưng

Viết lại thành $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$. Cần nghiệm khác $\mathbf{0}$, tức $\mathbf{A} - \lambda\mathbf{I}$ không khả nghịch:

```math
\det(\mathbf{A} - \lambda\mathbf{I}) = 0
```

Vế trái là **đa thức đặc trưng** (characteristic polynomial) bậc $d$ theo $\lambda$, có đúng $d$ nghiệm phức tính cả bội. Với ma trận $2 \times 2$:

```math
\lambda^2 - \mathrm{tr}(\mathbf{A})\,\lambda + \det\mathbf{A} = 0
```

trong đó **vết** (trace) $\mathrm{tr}(\mathbf{A})$ là tổng đường chéo. Hai phép kiểm tra nhanh, đúng với mọi cỡ: tổng các trị riêng bằng vết, tích các trị riêng bằng định thức (tính cả bội).

Ma trận thực có thể có trị riêng phức. Phép quay 90 độ là ví dụ: mọi vector thực đều đổi hướng.

### Chéo hoá

Nếu $\mathbf{A}$ có $d$ vector riêng **độc lập tuyến tính**, xếp chúng thành cột của $\mathbf{V}$ và trị riêng tương ứng lên đường chéo của $\boldsymbol{\Lambda}$. Từ $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$ suy ra

```math
\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}
```

Đọc từ phải sang trái: đổi sang hệ toạ độ riêng, co giãn từng trục, đổi về. Luỹ thừa trở nên đơn giản vì các cặp $\mathbf{V}^{-1}\mathbf{V}$ ở giữa triệt tiêu:

```math
\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}
```

Có $d$ trị riêng **phân biệt** thì chắc chắn chéo hoá được. Trị riêng trùng nhau thì có thể được, có thể không (Bài 3).

### Định lý phổ

Nếu $\mathbf{A}$ thực và **đối xứng**, mọi chuyện đẹp nhất có thể: mọi trị riêng đều thực, và có một cơ sở trực chuẩn gồm các vector riêng. Do đó

```math
\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top = \sum_{i=1}^{d} \lambda_i\,\mathbf{q}_i\mathbf{q}_i^\top, \qquad \mathbf{Q}^\top\mathbf{Q} = \mathbf{I}
```

**Vì sao vuông góc?** Chứng minh cho trường hợp $\lambda_1 \neq \lambda_2$. Tính $\mathbf{q}_ 1^\top\mathbf{A}\mathbf{q}_ 2$ theo hai cách. Cho $\mathbf{A}$ tác động sang phải: $\lambda_2\mathbf{q}_ 1^\top\mathbf{q}_ 2$. Cho tác động sang trái, nhờ $\mathbf{A}^\top = \mathbf{A}$: $\lambda_1\mathbf{q}_ 1^\top\mathbf{q}_ 2$. Vậy $(\lambda_1 - \lambda_2)\mathbf{q}_ 1^\top\mathbf{q}_ 2 = 0$, nên $\mathbf{q}_ 1^\top\mathbf{q}_ 2 = 0$.

### Ma trận xác định dương

Với $\mathbf{A}$ **đối xứng**, xét hàm $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$, gọi là **dạng toàn phương** (quadratic form). Trong hệ toạ độ riêng $\mathbf{c} = \mathbf{Q}^\top\mathbf{x}$, nó chỉ là tổng bình phương có trọng số:

```math
\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_{i=1}^{d} \lambda_i c_i^2
```

Vì thế dấu của trị riêng quyết định tất cả:

| Loại | Điều kiện với mọi $\mathbf{x} \neq \mathbf{0}$ | Trị riêng |
|---|---|---|
| Xác định dương (positive definite) | $\mathbf{x}^\top\mathbf{A}\mathbf{x} \gt 0$ | mọi $\lambda_i \gt 0$ |
| Nửa xác định dương (positive semidefinite) | $\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0$ | mọi $\lambda_i \ge 0$ |
| Không xác định (indefinite) | có cả giá trị dương và âm | có cả hai dấu |

![Bản đồ màu của ba dạng toàn phương: cái bát, cái máng và yên ngựa](../figures/tuan-1/ngay-06-dang-toan-phuong.png)

Với mọi $\mathbf{X}$, ma trận $\mathbf{X}^\top\mathbf{X}$ luôn nửa xác định dương, vì $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \lVert\mathbf{X}\mathbf{v}\rVert_2^2 \ge 0$.

### Power iteration

Muốn tìm trị riêng có trị tuyệt đối lớn nhất của ma trận khổng lồ, ta không giải đa thức. Chỉ cần nhân lặp lại rồi chuẩn hoá:

```math
\mathbf{x}_{k+1} = \frac{\mathbf{A}\mathbf{x}_k}{\lVert\mathbf{A}\mathbf{x}_k\rVert_2}
```

**Vì sao chạy được?** Giả sử $\mathbf{A}$ chéo hoá được với $\lvert\lambda_1\rvert \gt \lvert\lambda_2\rvert \ge \dots$, và $\mathbf{x}_ 0 = \sum_i c_i\mathbf{v}_ i$ có $c_1 \neq 0$. Khi đó

```math
\mathbf{A}^k\mathbf{x}_0 = \lambda_1^k\left(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\left(\frac{\lambda_i}{\lambda_1}\right)^k\mathbf{v}_i\right)
```

Các tỉ số có trị tuyệt đối nhỏ hơn 1 nên tắt dần. **Phương** của $\mathbf{x}_ k$ hội tụ về phương của $\mathbf{v}_ 1$; nếu $\lambda_1 \lt 0$ thì dấu đổi qua lại mỗi bước. Trị riêng ước lượng bằng thương Rayleigh $\mathbf{x}_ k^\top\mathbf{A}\mathbf{x}_ k$ khi $\lVert\mathbf{x}_ k\rVert_2 = 1$.

![Bên trái, vector lặp xoay dần về phương riêng trội; bên phải, tỉ số hai trị riêng càng gần 1 thì sai số giảm càng chậm](../figures/tuan-1/ngay-06-power-iteration.png)

## 3. Ví dụ tính tay

```math
\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
```

**Trị riêng.** Vết bằng 4, định thức bằng 3: $\lambda^2 - 4\lambda + 3 = 0$, nên $\lambda_1 = 3$, $\lambda_2 = 1$.

**Vector riêng cho** $\lambda_1 = 3$. $(\mathbf{A} - 3\mathbf{I})\mathbf{v} = \mathbf{0}$ cho $-v_1 + v_2 = 0$, chọn $\mathbf{q}_ 1 = (1, 1)^\top/\sqrt{2}$.

**Vector riêng cho** $\lambda_2 = 1$. $v_1 + v_2 = 0$, chọn $\mathbf{q}_ 2 = (1, -1)^\top/\sqrt{2}$.

**Kiểm tra.** $\mathbf{q}_ 1^\top\mathbf{q}_ 2 = 0$, đúng với định lý phổ. Hai trị riêng dương nên $\mathbf{A}$ xác định dương.

**Tính** $\mathbf{A}^{10}$ mà không nhân 10 lần:

```math
\mathbf{A}^{10} = 3^{10}\mathbf{q}_1\mathbf{q}_1^\top + 1^{10}\mathbf{q}_2\mathbf{q}_2^\top
= \frac{1}{2}\begin{bmatrix} 3^{10} + 1 & 3^{10} - 1 \\ 3^{10} - 1 & 3^{10} + 1 \end{bmatrix}
= \begin{bmatrix} 29525 & 29524 \\ 29524 & 29525 \end{bmatrix}
```

## 4. Ứng dụng trong ML

**PageRank.** Có $N$ trang web. Ma trận $\mathbf{M}$ có $M_{ij}$ là xác suất người đọc ở trang $j$ bấm sang trang $i$, nên mỗi **cột** có tổng bằng 1 (giả sử trang nào cũng có ít nhất một link ra). Với xác suất $1 - \alpha$, người đọc nhảy đến một trang ngẫu nhiên:

```math
\mathbf{G} = \alpha\mathbf{M} + \frac{1 - \alpha}{N}\mathbf{1}\mathbf{1}^\top, \qquad \mathbf{G}\mathbf{r} = \mathbf{r}
```

Với $0 \lt \alpha \lt 1$ (thường lấy $\alpha = 0.85$), mọi phần tử của $\mathbf{G}$ đều dương. Khi đó trị riêng lớn nhất là 1 và có duy nhất vector riêng dương $\mathbf{r}$ có tổng bằng 1. Đó là điểm quan trọng của các trang, tìm bằng power iteration.

**Hình dạng mặt mất mát.** Gần một điểm cực tiểu, hàm mất mát xấp xỉ một dạng toàn phương với ma trận Hessian $\mathbf{H}$ (Ngày 12). Trị riêng của $\mathbf{H}$ là độ cong theo từng phương riêng. Trị riêng lớn là vách dốc, trị riêng nhỏ là thung lũng thoải. Nếu $\mathbf{H}$ xác định dương, tỉ số $\lambda_{\max}/\lambda_{\min}$ lớn khiến gradient descent đi zigzag. Trên hàm bậc hai $\tfrac{1}{2}\mathbf{w}^\top\mathbf{H}\mathbf{w}$, mỗi bước nhân sai số theo phương $i$ với $1 - \eta\lambda_i$, nên hội tụ cần $0 \lt \eta \lt 2/\lambda_{\max}$ (Ngày 27).

**PCA.** Các hướng chính của dữ liệu là vector riêng của ma trận hiệp phương sai ([Ngày 07](ngay-07-svd-pca.md)).

## 5. Code NumPy

```python
import numpy as np

A = np.array([[2., 1.], [1., 2.]])
lam, Q = np.linalg.eigh(A)          # eigh: cho ma trận đối xứng, trị riêng tăng dần
print("trị riêng:", lam.round(6))
print("Q Lambda Q^T = A:", np.allclose(Q @ np.diag(lam) @ Q.T, A))
print("A^10 =", np.linalg.matrix_power(A.astype(int), 10).tolist())

def power_iteration(A, x, steps):
    for _ in range(steps):
        x = A @ x
        x = x / np.linalg.norm(x)
    return x @ A @ x, x

for k in (1, 3, 6, 10):
    l, _ = power_iteration(A, np.array([1., 0.]), k)
    print("sau %2d bước: lambda ~ %.6f" % (k, l))

# PageRank với 4 trang: 0->1,2   1->2   2->0   3->0,2
links = {0: [1, 2], 1: [2], 2: [0], 3: [0, 2]}
N, alpha = 4, 0.85
M = np.zeros((N, N))
for j, outs in links.items():
    M[outs, j] = 1 / len(outs)
G = alpha * M + (1 - alpha) / N
r = np.full(N, 1 / N)
for _ in range(100):
    r = G @ r                       # tổng luôn bằng 1, không cần chuẩn hoá
print("PageRank:", r.round(4), " G r = r:", np.allclose(G @ r, r))

# Kiểm tra xác định dương bằng trị riêng nhỏ nhất
for B in ([[2, 1], [1, 2]], [[1, 1], [1, 1]], [[1, 2], [2, 1]]):
    print(B, "trị riêng:", np.linalg.eigvalsh(B).round(6) + 0.0)
```

```text
trị riêng: [1. 3.]
Q Lambda Q^T = A: True
A^10 = [[29525, 29524], [29524, 29525]]
sau  1 bước: lambda ~ 2.800000
sau  3 bước: lambda ~ 2.997260
sau  6 bước: lambda ~ 2.999996
sau 10 bước: lambda ~ 3.000000
PageRank: [0.3797 0.1989 0.3839 0.0375]  G r = r: True
[[2, 1], [1, 2]] trị riêng: [1. 3.]
[[1, 1], [1, 1]] trị riêng: [0. 2.]
[[1, 2], [2, 1]] trị riêng: [-1.  3.]
```

Trang 3 không có ai trỏ tới nên điểm thấp nhất, chỉ còn phần nhảy ngẫu nhiên $0.15/4 = 0.0375$.

## 6. Lỗi thường gặp

- **Nói "vector riêng không đổi khi nhân".** Nó giữ **phương**; độ dài và chiều có thể đổi.
- **Nhận** $\mathbf{v} = \mathbf{0}$ **làm vector riêng.** Bị loại theo định nghĩa. Ngược lại, trị riêng bằng 0 thì hoàn toàn hợp lệ, và cho biết ma trận suy biến.
- **Viết** $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ **cho ma trận không đối xứng.** Dạng tổng quát phải dùng $\mathbf{V}^{-1}$, và cần chéo hoá được.
- **Dùng `np.linalg.eig` cho ma trận đối xứng.** Dùng `eigh`: nhanh hơn, kết quả thực, vector trực chuẩn, trị riêng sắp xếp tăng dần. `eig` không đảm bảo thứ tự.
- **So sánh vector riêng giữa hai thư viện rồi thấy khác dấu.** $\mathbf{v}$ và $-\mathbf{v}$ đều đúng.
- **Chỉ nhìn đường chéo dương để kết luận xác định dương.** Ma trận có hai hàng $(1, 2)$, $(2, 1)$ có đường chéo dương nhưng trị riêng là 3 và $-1$.

## 7. Bài tập

**Bài 1.** Tìm trị riêng và vector riêng của ma trận có hai hàng $(4, 1)$ và $(2, 3)$.

<details>
<summary>Lời giải</summary>

Vết 7, định thức 10: $\lambda^2 - 7\lambda + 10 = 0$, nên $\lambda = 5$ hoặc $\lambda = 2$.

Với $\lambda = 5$: $-v_1 + v_2 = 0$, vector $(1, 1)^\top$. Với $\lambda = 2$: $2v_1 + v_2 = 0$, vector $(1, -2)^\top$. Ma trận không đối xứng nên hai vector riêng không cần vuông góc: tích vô hướng bằng $-1$.

</details>

**Bài 2.** $\mathbf{A}$ khả nghịch có trị riêng $\lambda$ với vector riêng $\mathbf{v}$. Tìm trị riêng của $\mathbf{A}^{-1}$, $\mathbf{A}^2$ và $\mathbf{A} + c\mathbf{I}$ ứng với $\mathbf{v}$.

<details>
<summary>Lời giải</summary>

Từ $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$: nhân trái với $\mathbf{A}^{-1}$ được $\mathbf{A}^{-1}\mathbf{v} = \mathbf{v}/\lambda$ ($\lambda \neq 0$ vì $\mathbf{A}$ khả nghịch). $\mathbf{A}^2\mathbf{v} = \lambda^2\mathbf{v}$. $(\mathbf{A} + c\mathbf{I})\mathbf{v} = (\lambda + c)\mathbf{v}$.

Ý cuối giải thích ridge: cộng $\lambda_{\mathrm{ridge}}\mathbf{I}$ nâng mọi trị riêng của $\mathbf{X}^\top\mathbf{X}$ lên khỏi 0.

</details>

**Bài 3.** Chứng tỏ ma trận có hai hàng $(1, 1)$ và $(0, 1)$ không chéo hoá được.

<details>
<summary>Lời giải</summary>

Đa thức đặc trưng là $(1 - \lambda)^2$, chỉ có $\lambda = 1$ bội 2. Giải $(\mathbf{A} - \mathbf{I})\mathbf{v} = \mathbf{0}$ được $v_2 = 0$, nên mọi vector riêng là bội của $(1, 0)^\top$. Không đủ 2 vector riêng độc lập nên không chéo hoá được. Đây là phép trượt ở Ngày 03.

</details>

**Bài 4.** Ba trang web: trang 1 trỏ tới 2 và 3; trang 2 trỏ tới 3; trang 3 trỏ tới 1. Bỏ qua phần nhảy ngẫu nhiên ($\alpha = 1$), tìm $\mathbf{r}$ có tổng bằng 1 thoả $\mathbf{M}\mathbf{r} = \mathbf{r}$.

<details>
<summary>Lời giải</summary>

Các phương trình: $r_1 = r_3$, $r_2 = r_1/2$, $r_3 = r_1/2 + r_2$. Đặt $r_1 = t$: $r_2 = t/2$, $r_3 = t$ (phương trình ba thoả). Tổng $2.5t = 1$ nên $t = 0.4$ và $\mathbf{r} = (0.4; 0.2; 0.4)^\top$.

</details>

**Bài 5.** Cho $\mathbf{A}$ đối xứng với trị riêng lớn nhất $\lambda_{\max}$. Chứng minh $\mathbf{x}^\top\mathbf{A}\mathbf{x} \le \lambda_{\max}$ với mọi $\mathbf{x}$ dài 1, và chỉ ra khi nào đạt dấu bằng.

<details>
<summary>Lời giải</summary>

Đặt $\mathbf{c} = \mathbf{Q}^\top\mathbf{x}$. Vì $\mathbf{Q}$ trực giao, $\sum_i c_i^2 = \lVert\mathbf{x}\rVert_2^2 = 1$. Do đó

$\displaystyle \mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i c_i^2 \le \lambda_{\max}\sum_i c_i^2 = \lambda_{\max}$

Dấu bằng khi $\mathbf{x}$ là vector riêng ứng với $\lambda_{\max}$. PCA dùng đúng kết quả này để tìm hướng có phương sai lớn nhất.

</details>

## 8. Tóm tắt

| Ý | Công thức | Điều kiện |
|---|---|---|
| Trị riêng | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ | $\mathbf{A}$ vuông, $\mathbf{v} \neq \mathbf{0}$ |
| Đa thức đặc trưng | $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | $\mathbf{A}$ vuông |
| Chéo hoá | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ | đủ $d$ vector riêng độc lập |
| Định lý phổ | $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ | $\mathbf{A}$ thực, đối xứng |
| Xác định dương | $\mathbf{x}^\top\mathbf{A}\mathbf{x} \gt 0$, tương đương mọi $\lambda_i \gt 0$ | $\mathbf{A}$ đối xứng |
| Power iteration | nhân rồi chuẩn hoá, sai số co theo $\lvert\lambda_2/\lambda_1\rvert$ | $\lvert\lambda_1\rvert \gt \lvert\lambda_2\rvert$, $c_1 \neq 0$ |

## 9. Đọc thêm

- MML, chương 4 (phân rã ma trận): [Mathematics for Machine Learning](https://mml-book.github.io/).
- 18.06: [MIT 18.06SC Linear Algebra](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/), phần trị riêng và ma trận xác định dương.
- 3B1B: [Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra), xem video về vector riêng và trị riêng.
- Học tiếp ở phụ lục: [Xích Markov, MCMC và phân cụm phổ](../phu-luc/xich-markov-va-do-thi.md).

---

Bài trước: [Ngày 05: Hình chiếu trực giao và bình phương tối thiểu](ngay-05-hinh-chieu-binh-phuong-toi-thieu.md) · Bài sau: [Ngày 07: SVD và PCA](ngay-07-svd-pca.md)
