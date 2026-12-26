# Ngày 04: Hệ phương trình tuyến tính, hạng, nghịch đảo

> **Học xong bạn làm được:** giải hệ bằng khử Gauss, biết trước hệ có bao nhiêu nghiệm nhờ hạng, nhận ra khi nào nghiệm tính trên máy không đáng tin.
>
> **Cần học trước:** [Ngày 01](ngay-01-vector.md), [Ngày 03](ngay-03-ma-tran-bien-doi-tuyen-tinh.md).

## 1. Trực giác

Ngày 03 cho đầu vào $\mathbf{x}$ và hỏi đầu ra. Hôm nay hỏi ngược: **biết đầu ra $\mathbf{b}$, tìm đầu vào $\mathbf{x}$** sao cho $\mathbf{A}\mathbf{x} = \mathbf{b}$. "Huấn luyện" mô hình tuyến tính cũng là câu hỏi này: biết dữ liệu và nhãn, tìm trọng số.

Với hai ẩn, mỗi phương trình là một đường thẳng, nghiệm là điểm chung. Chỉ có ba khả năng:

![Hai đường thẳng cắt nhau tại một điểm, song song, hoặc trùng nhau, tương ứng một nghiệm, vô nghiệm, vô số nghiệm](../figures/tuan-1/ngay-04-ba-truong-hop-nghiem.png)

Cùng bài toán theo góc nhìn cột: $\mathbf{A}\mathbf{x}$ là tổ hợp các cột của $\mathbf{A}$. Hệ có nghiệm khi và chỉ khi $\mathbf{b}$ nằm trong span của các cột. Nghiệm duy nhất khi các cột không có cột thừa.

## 2. Khái niệm

### Khử Gauss

Viết hệ thành ma trận mở rộng $[\mathbf{A} \mid \mathbf{b}]$. Ba phép biến đổi hàng sau **không làm thay đổi tập nghiệm**:

1. Đổi chỗ hai hàng.
2. Nhân một hàng với số khác 0.
3. Cộng vào một hàng bội của hàng khác.

**Khử Gauss** (Gaussian elimination) dùng chúng để đưa ma trận về **dạng bậc thang** (row echelon form): số khác 0 đầu tiên của mỗi hàng, gọi là **trụ** (pivot), nằm bên phải trụ của hàng trên; các hàng toàn 0 nằm dưới cùng. Sau đó tính ẩn từ dưới lên, gọi là **thế ngược** (back substitution).

### Hạng

**Hạng** (rank) của $\mathbf{A} \in \mathbb{R}^{m \times d}$ là số trụ sau khi khử. Nó bằng số cột độc lập tuyến tính tối đa, và cũng bằng số hàng độc lập tuyến tính tối đa. Do đó $\mathrm{rank}(\mathbf{A}) \le \min(m, d)$. Khi đạt dấu bằng, ta nói $\mathbf{A}$ có **hạng đầy đủ** (full rank).

Đặt $r = \mathrm{rank}(\mathbf{A})$, với $d$ là số ẩn. So sánh $r$ với hạng của ma trận mở rộng cho biết số nghiệm:

```mermaid
flowchart TD
  A["Hệ Ax = b, d ẩn"]:::start --> Q1{"hạng A = hạng của A ghép b ?"}:::ask
  Q1 -- "không" --> N["Vô nghiệm<br/>tìm nghiệm gần đúng: Ngày 05"]:::bad
  Q1 -- "có" --> Q2{"hạng A = d ?"}:::ask
  Q2 -- "có" --> U["Đúng một nghiệm"]:::good
  Q2 -- "không" --> I["Vô số nghiệm<br/>còn d trừ hạng ẩn tự do"]:::many
  classDef start fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef ask fill:#f3f3f3,color:#191919,stroke:#9a9a9a
  classDef good fill:#00b894,color:#191919,stroke:#00705a
  classDef bad fill:#f47230,color:#191919,stroke:#b8480f
  classDef many fill:#f2a600,color:#191919,stroke:#9a6900
```

### Bốn không gian con

Mỗi ma trận $\mathbf{A} \in \mathbb{R}^{m \times d}$ hạng $r$ đi kèm bốn không gian con:

| Không gian | Định nghĩa | Nằm trong | Số chiều |
|---|---|---|---|
| Cột (column space) | mọi $\mathbf{A}\mathbf{x}$ | $\mathbb{R}^m$ | $r$ |
| Null (null space) | mọi $\mathbf{x}$ có $\mathbf{A}\mathbf{x} = \mathbf{0}$ | $\mathbb{R}^d$ | $d - r$ |
| Hàng (row space) | mọi $\mathbf{A}^\top\mathbf{y}$ | $\mathbb{R}^d$ | $r$ |
| Null trái (left null space) | mọi $\mathbf{y}$ có $\mathbf{A}^\top\mathbf{y} = \mathbf{0}$ | $\mathbb{R}^m$ | $m - r$ |

Không gian hàng vuông góc với không gian null: $\mathbf{A}\mathbf{x} = \mathbf{0}$ nghĩa là $\mathbf{x}$ có tích vô hướng bằng 0 với từng hàng. Tương tự, không gian cột vuông góc với không gian null trái.

![Phía đầu vào có không gian hàng vuông góc không gian null; phía đầu ra có không gian cột vuông góc không gian null trái](../figures/tuan-1/ngay-04-bon-khong-gian-con.png)

Ở hình trái, mọi điểm trên đường xanh lá nét đứt cho cùng một $\mathbf{A}\mathbf{x}$, vì chúng chỉ hơn kém nhau một vector trong không gian null. Tổng quát: nếu $\mathbf{x}_ 0$ là một nghiệm thì **mọi** nghiệm có dạng $\mathbf{x}_ 0 + \mathbf{n}$ với $\mathbf{n}$ thuộc không gian null.

### Ma trận nghịch đảo

Ma trận **vuông** $\mathbf{A}$ cỡ $d$ là **khả nghịch** (invertible) nếu có $\mathbf{A}^{-1}$ sao cho $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$. Các điều sau tương đương:

- $\mathbf{A}$ khả nghịch.
- $\mathrm{rank}(\mathbf{A}) = d$.
- $\det\mathbf{A} \neq 0$.
- Không gian null chỉ có $\mathbf{0}$.
- $\mathbf{A}\mathbf{x} = \mathbf{b}$ có đúng một nghiệm với mọi $\mathbf{b}$.

Khi đó $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$. Với ma trận $2 \times 2$ có $ad - bc \neq 0$:

```math
\begin{bmatrix} a & b \\ c & d \end{bmatrix}^{-1} = \frac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}
```

Nếu $\mathbf{A}, \mathbf{B}$ cùng cỡ và khả nghịch thì $(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$: đi tất trước giày sau, nên cởi giày trước tất sau.

### Số điều kiện

Gọi $\lVert\mathbf{A}\rVert_2$ là mức kéo dài lớn nhất mà $\mathbf{A}$ gây ra cho một vector dài 1. Với $\mathbf{A}$ khả nghịch, **số điều kiện** (condition number) là

```math
\kappa(\mathbf{A}) = \lVert\mathbf{A}\rVert_2\,\lVert\mathbf{A}^{-1}\rVert_2 \ge 1
```

Với ma trận chữ nhật có các cột độc lập, định nghĩa mở rộng là $\kappa(\mathbf{A}) = \sigma_{\max}/\sigma_{\min}$, tỉ số giữa mức kéo dài lớn nhất và nhỏ nhất trên các vector dài 1 (xem giá trị kỳ dị ở ngày 07).

Số điều kiện giới hạn mức khuếch đại sai số khi giải hệ vuông. Nếu $\mathbf{b}$ lệch đi $\delta\mathbf{b}$ thì nghiệm lệch $\delta\mathbf{x}$, và với $\mathbf{b} \neq \mathbf{0}$:

```math
\frac{\lVert\delta\mathbf{x}\rVert_2}{\lVert\mathbf{x}\rVert_2} \le \kappa(\mathbf{A})\, \frac{\lVert\delta\mathbf{b}\rVert_2}{\lVert\mathbf{b}\rVert_2}
```

**Chứng minh.** $\delta\mathbf{x} = \mathbf{A}^{-1}\delta\mathbf{b}$ nên $\lVert\delta\mathbf{x}\rVert_2 \le \lVert\mathbf{A}^{-1}\rVert_2\lVert\delta\mathbf{b}\rVert_2$. Lại có $\lVert\mathbf{b}\rVert_2 = \lVert\mathbf{A}\mathbf{x}\rVert_2 \le \lVert\mathbf{A}\rVert_2\lVert\mathbf{x}\rVert_2$. Nhân hai bất đẳng thức rồi chia vế.

![Cùng dịch một phương trình 0.2 đơn vị: hệ có số điều kiện 1 thì nghiệm nhích nhẹ, hệ có số điều kiện 42 thì nghiệm nhảy từ (1; 1) sang (−1; 3)](../figures/tuan-1/ngay-04-so-dieu-kien.png)

## 3. Ví dụ tính tay

Giải hệ

```math
\begin{aligned}
x + y + z &= 6 \\
2x + 3y + z &= 11 \\
x - y + 2z &= 5
\end{aligned}
```

**Khử cột 1.** Hàng 2 trừ 2 lần hàng 1; hàng 3 trừ hàng 1:

```math
\left[\begin{array}{ccc|c} 1 & 1 & 1 & 6 \\ 2 & 3 & 1 & 11 \\ 1 & -1 & 2 & 5 \end{array}\right]
\to
\left[\begin{array}{ccc|c} 1 & 1 & 1 & 6 \\ 0 & 1 & -1 & -1 \\ 0 & -2 & 1 & -1 \end{array}\right]
```

**Khử cột 2.** Hàng 3 cộng 2 lần hàng 2:

```math
\left[\begin{array}{ccc|c} 1 & 1 & 1 & 6 \\ 0 & 1 & -1 & -1 \\ 0 & 0 & -1 & -3 \end{array}\right]
```

Có ba trụ $1, 1, -1$, nên hạng bằng 3 và nghiệm duy nhất. Ta chỉ dùng phép cộng hàng, không đổi định thức, nên $\det\mathbf{A} = 1 \cdot 1 \cdot (-1) = -1$.

**Thế ngược.** $z = 3$. Từ hàng 2: $y = -1 + 3 = 2$. Từ hàng 1: $x = 6 - 2 - 3 = 1$.

**Thử lại** phương trình 3: $1 - 2 + 6 = 5$. Đúng.

## 4. Ứng dụng trong ML

**Đa cộng tuyến** (multicollinearity). Xét mô hình $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$, với cột 2 đúng bằng 2 lần cột 1. Khi đó $(2, -1)^\top$ thuộc không gian null của $\mathbf{X}$, nên

```math
\mathbf{X}\left(\mathbf{w} + t\begin{bmatrix} 2 \\ -1 \end{bmatrix}\right) = \mathbf{X}\mathbf{w}, \qquad t \in \mathbb{R}
```

Vô số bộ trọng số cho cùng dự đoán. Dự đoán trên dữ liệu cùng cấu trúc vẫn dùng được, nhưng **diễn giải từng trọng số thì vô nghĩa**.

**Bẫy biến giả** (dummy variable trap). Mã hoá one-hot đủ mọi nhóm và giữ thêm cột hệ số chặn toàn số 1: tổng các cột one-hot bằng đúng cột 1, nên $\mathbf{X}$ thiếu hạng. Cách xử lý: bỏ một nhóm, bỏ hệ số chặn, hoặc dùng ridge.

**Nhiều tham số hơn mẫu.** Nếu $d \gt n$ thì $\mathrm{rank}(\mathbf{X}) \le n \lt d$, không gian null luôn khác $\lbrace\mathbf{0}\rbrace$. Đã có một nghiệm khớp dữ liệu thì có vô số nghiệm như thế; thuật toán huấn luyện và regularization quyết định ta nhận nghiệm nào.

**Gần cộng tuyến.** Hai đặc trưng gần trùng nhau làm số điều kiện lớn. Nhãn nhiễu một chút, trọng số nhảy mạnh.

## 5. Code NumPy

```python
import numpy as np

A = np.array([[1., 1., 1.], [2., 3., 1.], [1., -1., 2.]])
b = np.array([6., 11., 5.])
print("nghiệm:", np.round(np.linalg.solve(A, b), 6))
print("hạng: %d, det: %.1f" % (np.linalg.matrix_rank(A), np.linalg.det(A)))

# Phân loại số nghiệm bằng hạng
def so_nghiem(A, b):
    r = np.linalg.matrix_rank(A)
    r_mo_rong = np.linalg.matrix_rank(np.column_stack([A, b]))
    if r < r_mo_rong:
        return "vô nghiệm"
    return "một nghiệm" if r == A.shape[1] else "vô số nghiệm"

print(so_nghiem(np.array([[1., 1.], [1., -1.]]), np.array([3., 1.])))
print(so_nghiem(np.array([[1., 1.], [2., 2.]]), np.array([3., 2.])))
print(so_nghiem(np.array([[1., 1.], [2., 2.]]), np.array([3., 6.])))

# Đa cộng tuyến: hai bộ trọng số rất khác nhau, dự đoán giống hệt
x1 = np.array([1., 2., 3.])
X = np.column_stack([x1, 2 * x1])
w = np.array([1., 1.])
w_khac = w + 10 * np.array([2., -1.])
print("w khác:", w_khac, "-> dự đoán:", X @ w, X @ w_khac)

# Số điều kiện lớn: đổi b một chút, nghiệm đổi nhiều
M = np.array([[1., 1.], [1., 1.1]])
print("kappa = %.1f" % np.linalg.cond(M))
print("b = (2, 2.1):", np.round(np.linalg.solve(M, [2., 2.1]), 4))
print("b = (2, 2.3):", np.round(np.linalg.solve(M, [2., 2.3]), 4))
```

```text
nghiệm: [1. 2. 3.]
hạng: 3, det: -1.0
một nghiệm
vô nghiệm
vô số nghiệm
w khác: [21. -9.] -> dự đoán: [3. 6. 9.] [3. 6. 9.]
kappa = 42.1
b = (2, 2.1): [1. 1.]
b = (2, 2.3): [-1.  3.]
```

## 6. Lỗi thường gặp

- **Tính `inv(A) @ b` để giải hệ.** Dùng `np.linalg.solve(A, b)`: ít phép tính hơn và thường chính xác hơn.
- **Kiểm tra `det(A) == 0` trên máy.** Sai số làm tròn khiến định thức hiếm khi bằng đúng 0, và độ lớn định thức phụ thuộc thang đo. Hãy xem hạng số hoặc số điều kiện.
- **Nghĩ rằng số phương trình bằng số ẩn là đủ có một nghiệm.** Cần thêm điều kiện hạng đầy đủ.
- **Nói "nghịch đảo" cho ma trận không vuông.** Ma trận chữ nhật chỉ có giả nghịch đảo (Ngày 07).
- **Viết** $(\mathbf{A} + \mathbf{B})^{-1} = \mathbf{A}^{-1} + \mathbf{B}^{-1}$. Sai, thử ngay với $\mathbf{A} = \mathbf{B} = \mathbf{I}$.

## 7. Bài tập

**Bài 1.** Tìm nghịch đảo của $\mathbf{A}$ có hai hàng $(2, -1)$ và $(1, 1)$, rồi giải $\mathbf{A}\mathbf{x} = (0, 3)^\top$.

<details>
<summary>Lời giải</summary>

$\det\mathbf{A} = 3$, nên $\mathbf{A}^{-1}$ bằng $\frac{1}{3}$ nhân ma trận có hai hàng $(1, 1)$ và $(-1, 2)$. Vậy $\mathbf{x} = \frac{1}{3}(0 + 3,\ 0 + 6)^\top = (1, 2)^\top$.

Đây là vector ban đầu trong ví dụ Ngày 03.

</details>

**Bài 2.** Với giá trị nào của $k$, hệ $x + 2y = 3$ và $2x + ky = 6$ có vô số nghiệm? Có $k$ nào làm hệ vô nghiệm không?

<details>
<summary>Lời giải</summary>

Hàng 2 trừ 2 lần hàng 1: $(k - 4)y = 0$. Nếu $k = 4$, phương trình thành $0 = 0$: vô số nghiệm. Nếu $k \neq 4$: $y = 0$, $x = 3$, một nghiệm. Không có $k$ nào làm hệ vô nghiệm.

</details>

**Bài 3.** Tìm hạng và một cơ sở của không gian null của $\mathbf{A}$ có hai hàng $(1, 2, 1)$ và $(2, 4, 3)$.

<details>
<summary>Lời giải</summary>

Hàng 2 trừ 2 lần hàng 1 được $(0, 0, 1)$. Có hai trụ (cột 1 và cột 3), hạng 2. Từ $\mathbf{A}\mathbf{x} = \mathbf{0}$: $x_3 = 0$ và $x_1 = -2x_2$. Cơ sở của không gian null là $(-2, 1, 0)^\top$, số chiều $3 - 2 = 1$.

</details>

**Bài 4.** $\mathbf{X}$ có 100 mẫu, 5 đặc trưng, hạng 4. Cho biết số chiều của bốn không gian con. Trọng số khớp nhất có duy nhất không?

<details>
<summary>Lời giải</summary>

Không gian cột: 4, trong $\mathbb{R}^{100}$. Không gian hàng: 4, trong $\mathbb{R}^5$. Không gian null: $5 - 4 = 1$. Không gian null trái: $100 - 4 = 96$. Trọng số không duy nhất: cộng thêm bất kỳ vector nào trong không gian null, dự đoán không đổi.

</details>

**Bài 5.** Chứng minh $\mathbf{X}^\top\mathbf{X}$ và $\mathbf{X}$ có cùng không gian null. Suy ra khi nào $\mathbf{X}^\top\mathbf{X}$ khả nghịch.

<details>
<summary>Lời giải</summary>

Nếu $\mathbf{X}\mathbf{v} = \mathbf{0}$ thì hiển nhiên $\mathbf{X}^\top\mathbf{X}\mathbf{v} = \mathbf{0}$. Ngược lại, nếu $\mathbf{X}^\top\mathbf{X}\mathbf{v} = \mathbf{0}$, nhân trái với $\mathbf{v}^\top$: $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \lVert\mathbf{X}\mathbf{v}\rVert_2^2 = 0$, nên $\mathbf{X}\mathbf{v} = \mathbf{0}$.

$\mathbf{X}^\top\mathbf{X}$ vuông cỡ $d$, khả nghịch khi và chỉ khi không gian null chỉ có $\mathbf{0}$, tức các cột của $\mathbf{X}$ độc lập ($\mathrm{rank}(\mathbf{X}) = d$). Kết quả này là nền của Ngày 05.

</details>

## 8. Tóm tắt

| Ý | Điều kiện hoặc công thức |
|---|---|
| Có nghiệm | $\mathbf{b}$ thuộc không gian cột của $\mathbf{A}$ |
| Nghiệm duy nhất (nếu có) | $\mathrm{rank}(\mathbf{A}) = d$ |
| Hạng và null | $\mathrm{rank}(\mathbf{A}) + \dim(\mathrm{null}\ \mathbf{A}) = d$ |
| Khả nghịch | vuông và hạng đầy đủ, tương đương $\det\mathbf{A} \neq 0$ |
| Nghịch đảo của tích | $(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$ |
| Số điều kiện | $\kappa(\mathbf{A}) = \lVert\mathbf{A}\rVert_2\lVert\mathbf{A}^{-1}\rVert_2$ |

## 9. Đọc thêm

- MML, chương 2 (hệ phương trình, hạng): [Mathematics for Machine Learning](https://mml-book.github.io/).
- 18.06: [MIT 18.06SC Linear Algebra](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/), phần khử Gauss và bốn không gian con.
- DL, chương 4 (tính toán số, số điều kiện): [Deep Learning](https://www.deeplearningbook.org/).
- Học tiếp ở phụ lục: [Ổn định số](../phu-luc/on-dinh-so.md).

---

Bài trước: [Ngày 03: Ma trận và phép biến đổi tuyến tính](ngay-03-ma-tran-bien-doi-tuyen-tinh.md) · Bài sau: [Ngày 05: Hình chiếu trực giao và bình phương tối thiểu](ngay-05-hinh-chieu-binh-phuong-toi-thieu.md)
