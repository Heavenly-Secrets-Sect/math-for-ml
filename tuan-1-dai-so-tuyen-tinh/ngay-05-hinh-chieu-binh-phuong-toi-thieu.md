# Ngày 05: Hình chiếu trực giao và bình phương tối thiểu

> **Học xong bạn làm được:** tự dẫn ra công thức hồi quy tuyến tính từ hình học, giải nó bằng QR, và hiểu ridge sửa được lỗi gì.
>
> **Cần học trước:** [Ngày 02](ngay-02-tich-vo-huong-chuan.md), [Ngày 04](ngay-04-he-phuong-trinh-hang.md).

## 1. Trực giác

Có 100 căn nhà và 3 đặc trưng. Ta muốn $\mathbf{X}\mathbf{w} = \mathbf{y}$, tức 100 phương trình cho 3 ẩn. Dữ liệu thật có nhiễu nên gần như chắc chắn vô nghiệm. Thay vì bỏ cuộc, ta hỏi: **trong mọi dự đoán mà mô hình tạo ra được, dự đoán nào gần $\mathbf{y}$ nhất?**

Mọi dự đoán $\mathbf{X}\mathbf{w}$ nằm trong không gian cột của $\mathbf{X}$. Hãy tưởng tượng nó là mặt sàn, còn $\mathbf{y}$ là bóng đèn treo phía trên. Điểm trên sàn gần đèn nhất nằm ngay dưới đèn, và đoạn nối vuông góc với sàn.

![Vector y nằm ngoài mặt phẳng không gian cột; hình chiếu ŷ nằm trong mặt phẳng và phần dư r vuông góc với mặt phẳng](../figures/tuan-1/ngay-05-hinh-chieu-khong-gian-cot.png)

Toàn bộ bài học nằm trong một câu: **phần dư phải vuông góc với mọi cột của** $\mathbf{X}$.

## 2. Khái niệm

### Chiếu lên một đường thẳng

Cho $\mathbf{a} \neq \mathbf{0}$. Hình chiếu của $\mathbf{y}$ lên phương $\mathbf{a}$ có dạng $\mathbf{p} = t\mathbf{a}$. Phần còn lại vuông góc với $\mathbf{a}$: $\mathbf{a}^\top(\mathbf{y} - t\mathbf{a}) = 0$. Giải ra

```math
\mathbf{p} = \frac{\mathbf{a}^\top\mathbf{y}}{\mathbf{a}^\top\mathbf{a}}\,\mathbf{a}
```

### Bình phương tối thiểu và phương trình chuẩn

Cho $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{y} \in \mathbb{R}^n$. Bài toán **bình phương tối thiểu** (least squares) là tìm $\mathbf{w}$ làm nhỏ nhất $\lVert\mathbf{y} - \mathbf{X}\mathbf{w}\rVert_2^2$.

Phần dư $\mathbf{r} = \mathbf{y} - \mathbf{X}\mathbf{w}$ vuông góc với mọi cột của $\mathbf{X}$, viết gọn là $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$. Thay vào, ta được **phương trình chuẩn** (normal equations):

```math
\mathbf{X}^\top\mathbf{X}\,\mathbf{w} = \mathbf{X}^\top\mathbf{y}
```

**Vì sao vuông góc thì gần nhất?** Gọi $\hat{\mathbf{w}}$ thoả phương trình chuẩn và $\mathbf{w}$ bất kỳ. Tách $\mathbf{y} - \mathbf{X}\mathbf{w} = \mathbf{r} + \mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})$. Hai số hạng vuông góc, nên theo Pythagoras

```math
\lVert\mathbf{y} - \mathbf{X}\mathbf{w}\rVert_2^2 = \lVert\mathbf{r}\rVert_2^2 + \lVert\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\rVert_2^2 \ge \lVert\mathbf{r}\rVert_2^2
```

Phương trình chuẩn luôn có nghiệm, vì hình chiếu của $\mathbf{y}$ lên không gian cột luôn tồn tại. Nghiệm **duy nhất** khi và chỉ khi các cột của $\mathbf{X}$ độc lập, tức $\mathrm{rank}(\mathbf{X}) = d$ (cần $n \ge d$). Khi đó

```math
\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}
```

Nếu các cột phụ thuộc, có vô số $\hat{\mathbf{w}}$, nhưng dự đoán $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$ vẫn duy nhất: sàn nhà chỉ có một điểm ngay dưới đèn.

### Ma trận chiếu

Khi $\mathrm{rank}(\mathbf{X}) = d$, ta có $\hat{\mathbf{y}} = \mathbf{P}\mathbf{y}$ với

```math
\mathbf{P} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top
```

Hai tính chất đặc trưng cho mọi phép chiếu trực giao:

- $\mathbf{P}^2 = \mathbf{P}$: chiếu lần hai không thay đổi gì.
- $\mathbf{P}^\top = \mathbf{P}$: phương chiếu vuông góc với mặt sàn.

Ngoài ra $\mathbf{I} - \mathbf{P}$ cũng là phép chiếu, cho ra phần dư. Trong thống kê, $\mathbf{P}$ còn gọi là **hat matrix**.

### Gram–Schmidt và phân rã QR

Nếu $\mathbf{X}$ có cột trực chuẩn thì $\mathbf{X}^\top\mathbf{X} = \mathbf{I}$ và mọi thứ trở nên dễ dàng. **Gram–Schmidt** biến một nhóm vector độc lập thành nhóm trực chuẩn có cùng span: với từng vector, trừ đi bóng của nó trên các vector đã xong, rồi chia cho độ dài.

![Ba bước Gram–Schmidt: hai vector ban đầu, trừ phần bóng, chuẩn hoá về độ dài 1](../figures/tuan-1/ngay-05-gram-schmidt.png)

Với các cột $\mathbf{a}_ 1, \dots, \mathbf{a}_ d$ của $\mathbf{X}$:

```math
\mathbf{u}_j = \mathbf{a}_j - \sum_{i \lt j} (\mathbf{q}_i^\top\mathbf{a}_j)\,\mathbf{q}_i, \qquad \mathbf{q}_j = \frac{\mathbf{u}_j}{\lVert\mathbf{u}_j\rVert_2}
```

Ghi lại các hệ số, ta được **phân rã QR** (dạng rút gọn): $\mathbf{X} = \mathbf{Q}\mathbf{R}$. Ma trận $\mathbf{Q} \in \mathbb{R}^{n \times d}$ có cột trực chuẩn; $\mathbf{R} \in \mathbb{R}^{d \times d}$ tam giác trên, với $R_{ij} = \mathbf{q}_ i^\top\mathbf{a}_ j$ và $R_{jj} = \lVert\mathbf{u}_ j\rVert_2$.

Thay vào phương trình chuẩn: $\mathbf{R}^\top\mathbf{R}\mathbf{w} = \mathbf{R}^\top\mathbf{Q}^\top\mathbf{y}$. Vì $\mathbf{R}$ khả nghịch, còn lại

```math
\mathbf{R}\mathbf{w} = \mathbf{Q}^\top\mathbf{y}
```

Hệ tam giác này giải bằng thế ngược. Lợi ích thực tế: lập $\mathbf{X}^\top\mathbf{X}$ làm số điều kiện bị **bình phương**, còn QR thì không.

### Ridge

**Hồi quy ridge** thêm phạt L2 với $\lambda \gt 0$: làm nhỏ nhất $\lVert\mathbf{y} - \mathbf{X}\mathbf{w}\rVert_2^2 + \lambda\lVert\mathbf{w}\rVert_2^2$. Nghiệm là

```math
\hat{\mathbf{w}}_\lambda = (\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}
```

Nghịch đảo này **luôn tồn tại**, kể cả khi $\mathbf{X}$ thiếu hạng. Với $\mathbf{v} \neq \mathbf{0}$:

```math
\mathbf{v}^\top(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})\mathbf{v} = \lVert\mathbf{X}\mathbf{v}\rVert_2^2 + \lambda\lVert\mathbf{v}\rVert_2^2 \gt 0
```

nên ma trận không thể đưa $\mathbf{v}$ về $\mathbf{0}$.

Công thức suy ra từ chính bình phương tối thiểu: thêm $d$ "mẫu giả" là các hàng của $\sqrt{\lambda}\mathbf{I}$, nhãn bằng 0. Phương trình chuẩn của dữ liệu mở rộng chính là công thức trên.

```mermaid
flowchart TD
  S["Cần giải bình phương tối thiểu"]:::start --> Q1{"Các cột của X độc lập ?"}:::ask
  Q1 -- "không" --> R["Ridge với lambda > 0<br/>hoặc nghiệm chuẩn nhỏ nhất qua SVD"]:::ridge
  Q1 -- "có" --> Q2{"Số điều kiện lớn ?"}:::ask
  Q2 -- "có" --> QR["QR hoặc SVD<br/>cân nhắc thêm ridge"]:::qr
  Q2 -- "không" --> NE["Phương trình chuẩn hoặc QR<br/>đều dùng được"]:::ne
  classDef start fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef ask fill:#f3f3f3,color:#191919,stroke:#9a9a9a
  classDef ridge fill:#f47230,color:#191919,stroke:#b8480f
  classDef qr fill:#00b894,color:#191919,stroke:#00705a
  classDef ne fill:#f2a600,color:#191919,stroke:#9a6900
```

## 3. Ví dụ tính tay

Ba điểm $(x, y)$: $(0, 1)$, $(1, 2)$, $(2, 4)$. Tìm đường $y = w_0 + w_1 x$. Cột đầu toàn số 1 ứng với hệ số chặn $w_0$:

```math
\mathbf{X} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}, \quad
\mathbf{y} = \begin{bmatrix} 1 \\ 2 \\ 4 \end{bmatrix}, \quad
\mathbf{X}^\top\mathbf{X} = \begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix}, \quad
\mathbf{X}^\top\mathbf{y} = \begin{bmatrix} 7 \\ 10 \end{bmatrix}
```

**Phương trình chuẩn.** $\det(\mathbf{X}^\top\mathbf{X}) = 15 - 9 = 6$, nên

```math
\hat{\mathbf{w}} = \frac{1}{6}\begin{bmatrix} 5 & -3 \\ -3 & 3 \end{bmatrix}\begin{bmatrix} 7 \\ 10 \end{bmatrix} = \begin{bmatrix} 5/6 \\ 3/2 \end{bmatrix}
```

**Phần dư.** Dự đoán là $(5/6, 7/3, 23/6)^\top$, phần dư $\mathbf{r} = (1/6, -1/3, 1/6)^\top$. Kiểm tra vuông góc: tổng các thành phần bằng 0; và $0 \cdot \tfrac{1}{6} - \tfrac{1}{3} + 2 \cdot \tfrac{1}{6} = 0$. Đúng.

**Bằng QR.** $\mathbf{q}_ 1 = (1, 1, 1)^\top/\sqrt{3}$. Cột 2 là $(0, 1, 2)^\top$, bóng trên $\mathbf{q}_ 1$ là $(1, 1, 1)^\top$, nên $\mathbf{u}_ 2 = (-1, 0, 1)^\top$ và $\mathbf{q}_ 2 = \mathbf{u}_ 2/\sqrt{2}$. Vậy

```math
\mathbf{R} = \begin{bmatrix} \sqrt{3} & \sqrt{3} \\ 0 & \sqrt{2} \end{bmatrix}, \qquad
\mathbf{Q}^\top\mathbf{y} = \begin{bmatrix} 7/\sqrt{3} \\ 3/\sqrt{2} \end{bmatrix}
```

Thế ngược: $w_1 = 3/2$, rồi $w_0 = 7/3 - 3/2 = 5/6$. Trùng kết quả trên.

![Đường bình phương tối thiểu có tổng bình phương phần dư 0.167, nhỏ hơn đường y = 1 + x có tổng bằng 1](../figures/tuan-1/ngay-05-hoi-quy-phan-du.png)

Lưu ý: phần dư trong hình là đoạn **thẳng đứng**. Tính vuông góc nằm trong không gian $\mathbb{R}^n$ của hình đầu bài, không phải trong mặt phẳng $(x, y)$.

## 4. Ứng dụng trong ML

**Hồi quy tuyến tính.** Hàm mất mát MSE là $\frac{1}{n}\lVert\mathbf{y} - \mathbf{X}\mathbf{w}\rVert_2^2$. Chia cho $n$ không đổi điểm cực tiểu, nên $\hat{\mathbf{w}}$ ở trên cũng là nghiệm MSE.

**Ridge** chính là L2 regularization ở Ngày 02. Khi hai đặc trưng gần trùng nhau, trọng số bình phương tối thiểu có thể thành một số dương lớn và một số âm lớn; ridge kéo chúng về giá trị vừa phải. Thực tế thường không phạt hệ số chặn: trừ trung bình khỏi $\mathbf{X}$ và $\mathbf{y}$ trước, hoặc bỏ ô tương ứng trong $\lambda\mathbf{I}$. Nếu hàm mất mát dùng MSE, $\lambda$ trong công thức đổi thành $n\lambda$.

**Diễn giải mô hình.** Phần dư vuông góc với cột hệ số chặn nên tổng phần dư bằng 0. Ngày 26 dùng tính chất này để xây dựng $R^2$.

## 5. Code NumPy

```python
import numpy as np

X = np.array([[1., 0.], [1., 1.], [1., 2.]])
y = np.array([1., 2., 4.])

w = np.linalg.solve(X.T @ X, X.T @ y)
print("phương trình chuẩn:", w.round(4))
r = y - X @ w
print("X^T r gần 0:", np.allclose(X.T @ r, 0))

def gram_schmidt(X):
    n, d = X.shape
    Q, R = np.zeros((n, d)), np.zeros((d, d))
    for j in range(d):
        u = X[:, j].copy()
        for i in range(j):           # bản "modified": trừ dần trên u
            R[i, j] = Q[:, i] @ u
            u -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(u)
        Q[:, j] = u / R[j, j]
    return Q, R

Q, R = gram_schmidt(X)
print("R =", R.round(4).tolist())
print("QR:", np.linalg.solve(R, Q.T @ y).round(4))
P = Q @ Q.T
print("P^2 = P:", np.allclose(P @ P, P), " 6P =", (6 * P).round().astype(int).tolist())

# Dữ liệu mô phỏng: hai đặc trưng gần trùng nhau, trọng số thật là (1, 1)
rng = np.random.default_rng(0)
x1 = rng.normal(size=50)
Z = np.column_stack([x1, x1 + 0.001 * rng.normal(size=50)])
t = Z @ [1., 1.] + 0.1 * rng.normal(size=50)
print("cond(Z) = %.0f, cond(Z^T Z) = %.1e" % (np.linalg.cond(Z), np.linalg.cond(Z.T @ Z)))
print("bình phương tối thiểu:", np.linalg.lstsq(Z, t, rcond=None)[0].round(2))
print("ridge, lambda = 0.1:", np.linalg.solve(Z.T @ Z + 0.1 * np.eye(2), Z.T @ t).round(2))
```

```text
phương trình chuẩn: [0.8333 1.5   ]
X^T r gần 0: True
R = [[1.7321, 1.7321], [0.0, 1.4142]]
QR: [0.8333 1.5   ]
P^2 = P: True  6P = [[5, 2, -1], [2, 2, 2], [-1, 2, 5]]
cond(Z) = 1834, cond(Z^T Z) = 3.4e+06
bình phương tối thiểu: [-11.38  13.38]
ridge, lambda = 0.1: [1. 1.]
```

## 6. Lỗi thường gặp

- **Dùng công thức nghịch đảo khi** $\mathbf{X}$ **thiếu hạng.** $\mathbf{X}^\top\mathbf{X}$ khi đó suy biến. Dùng `np.linalg.lstsq` hoặc ridge.
- **Quên cột toàn số 1.** Mô hình bị ép đi qua gốc toạ độ.
- **Rút gọn** $(\mathbf{X}^\top\mathbf{X})^{-1} = \mathbf{X}^{-1}(\mathbf{X}^\top)^{-1}$. Chỉ hợp lệ khi $\mathbf{X}$ vuông và khả nghịch.
- **Dùng ridge mà không chuẩn hoá thang đo.** Đổi đơn vị một đặc trưng làm đổi mức phạt trên trọng số của nó.
- **Tự viết Gram–Schmidt để dùng thật.** Bản cổ điển mất tính vuông góc do làm tròn. Hãy dùng `np.linalg.qr`; code trên chỉ để học.
- **Cho rằng** $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$ khi $\mathbf{Q}$ cỡ $n \times d$ với $n \gt d$. Thực ra $\mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$.

## 7. Bài tập

**Bài 1.** Chiếu $\mathbf{y} = (3, 4)^\top$ lên phương $\mathbf{a} = (1, 1)^\top$. Kiểm tra phần dư vuông góc.

<details>
<summary>Lời giải</summary>

$t = (3 + 4)/(1 + 1) = 3.5$, nên $\mathbf{p} = (3.5; 3.5)^\top$. Phần dư $(-0.5; 0.5)^\top$ có tích vô hướng với $\mathbf{a}$ bằng 0.

</details>

**Bài 2.** Mô hình chỉ có hệ số chặn: $\mathbf{X} = (1, \dots, 1)^\top$. Nghiệm bình phương tối thiểu là gì?

<details>
<summary>Lời giải</summary>

$\mathbf{X}^\top\mathbf{X} = n$ và $\mathbf{X}^\top\mathbf{y} = \sum_i y_i$, nên $\hat{w} = \frac{1}{n}\sum_i y_i$: trung bình cộng. Trung bình chính là hằng số gần dữ liệu nhất theo bình phương sai số.

</details>

**Bài 3.** Chứng minh $\mathbf{P}^2 = \mathbf{P}$ từ công thức của $\mathbf{P}$, giả sử $\mathrm{rank}(\mathbf{X}) = d$.

<details>
<summary>Lời giải</summary>

```math
\mathbf{P}^2 = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\,\mathbf{X}^\top\mathbf{X}\,(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top = \mathbf{P}
```

</details>

**Bài 4.** Tính nghiệm ridge với $\lambda = 1$ cho ví dụ ở mục 3 (phạt cả hệ số chặn). So sánh độ dài của hai nghiệm.

<details>
<summary>Lời giải</summary>

$\mathbf{X}^\top\mathbf{X} + \mathbf{I}$ có hai hàng $(4, 3)$ và $(3, 6)$, định thức $24 - 9 = 15$. Suy ra $w_0 = (6 \cdot 7 - 3 \cdot 10)/15 = 12/15 = 0.8$ và $w_1 = (4 \cdot 10 - 3 \cdot 7)/15 = 19/15 \approx 1.267$.

Độ dài nghiệm ridge khoảng $1.498$; nghiệm bình phương tối thiểu khoảng $1.716$. Ridge làm trọng số co lại.

</details>

**Bài 5.** Các cột của $\mathbf{X}$ đôi một trực giao và khác không. Chứng minh mỗi trọng số tính được riêng: $\hat{w}_ j = \mathbf{a}_ j^\top\mathbf{y}/\mathbf{a}_ j^\top\mathbf{a}_ j$. Điều này nói gì về việc thêm hay bớt đặc trưng?

<details>
<summary>Lời giải</summary>

$\mathbf{X}^\top\mathbf{X}$ là ma trận đường chéo với phần tử $\mathbf{a}_ j^\top\mathbf{a}_ j$. Phương trình chuẩn tách thành $d$ phương trình rời: $(\mathbf{a}_ j^\top\mathbf{a}_ j)w_j = \mathbf{a}_ j^\top\mathbf{y}$.

Với đặc trưng trực giao, thêm hay bớt một đặc trưng không đổi trọng số của các đặc trưng khác. Khi đặc trưng tương quan, điều này không còn đúng, nên cần thận trọng lúc diễn giải.

</details>

## 8. Tóm tắt

| Ý | Công thức | Điều kiện |
|---|---|---|
| Chiếu lên $\mathbf{a}$ | $\frac{\mathbf{a}^\top\mathbf{y}}{\mathbf{a}^\top\mathbf{a}}\mathbf{a}$ | $\mathbf{a} \neq \mathbf{0}$ |
| Phương trình chuẩn | $\mathbf{X}^\top\mathbf{X}\mathbf{w} = \mathbf{X}^\top\mathbf{y}$ | luôn có nghiệm |
| Nghiệm duy nhất | $(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$ | $\mathrm{rank}(\mathbf{X}) = d$ |
| Ma trận chiếu | $\mathbf{P}^2 = \mathbf{P} = \mathbf{P}^\top$ | phép chiếu trực giao |
| QR | $\mathbf{X} = \mathbf{Q}\mathbf{R}$, giải $\mathbf{R}\mathbf{w} = \mathbf{Q}^\top\mathbf{y}$ | $\mathrm{rank}(\mathbf{X}) = d$ |
| Ridge | $(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$ | $\lambda \gt 0$, mọi $\mathbf{X}$ |

## 9. Đọc thêm

- MML, chương 3 (hình chiếu, Gram–Schmidt) và chương 9 (hồi quy tuyến tính): [Mathematics for Machine Learning](https://mml-book.github.io/).
- VMLS, phần bình phương tối thiểu: [Introduction to Applied Linear Algebra](https://web.stanford.edu/~boyd/vmls/).
- 18.06: [MIT 18.06SC Linear Algebra](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/), phần hình chiếu và Gram–Schmidt.

---

Bài trước: [Ngày 04: Hệ phương trình tuyến tính, hạng, nghịch đảo](ngay-04-he-phuong-trinh-hang.md) · Bài sau: [Ngày 06: Trị riêng, vector riêng và chéo hoá](ngay-06-tri-rieng-vector-rieng.md)
