# Ngày 03: Ma trận và phép biến đổi tuyến tính

> **Học xong bạn làm được:** nhìn một ma trận và hình dung nó làm gì với không gian; nhân ma trận theo nhiều cách; đọc đúng kích thước trong một lớp linear.
>
> **Cần học trước:** [Ngày 01](ngay-01-vector.md), [Ngày 02](ngay-02-tich-vo-huong-chuan.md).

## 1. Trực giác

Đừng nghĩ ma trận là bảng số. Hãy nghĩ nó là **một cỗ máy**: đưa vector vào, nhận vector ra. Lớp linear của mạng nơ-ron chính là cỗ máy này, có thêm một phép cộng.

Cỗ máy "tuyến tính" có một đặc điểm: nó biến lưới ô vuông thành lưới các hình bình hành bằng nhau. Đường thẳng vẫn thẳng, các đường song song vẫn song song, gốc toạ độ đứng yên. (Trường hợp suy biến, lưới bị ép bẹp.)

![Lưới vuông trước và sau khi nhân với A; ô vuông đơn vị diện tích 1 thành hình bình hành diện tích 3](../figures/tuan-1/ngay-03-luoi-bien-dang.png)

Nhìn hình phải: chỉ cần biết hai mũi tên xanh và cam đi đâu là biết mọi điểm khác đi đâu. Toạ độ của hai mũi tên đó chính là **hai cột của ma trận**:

```math
\mathbf{A} = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}
```

## 2. Khái niệm

### Biến đổi tuyến tính

Hàm $T: \mathbb{R}^d \to \mathbb{R}^m$ là **tuyến tính** (linear) nếu với mọi $\mathbf{x}, \mathbf{y}$ và mọi số $a$:

```math
T(\mathbf{x} + \mathbf{y}) = T(\mathbf{x}) + T(\mathbf{y}), \qquad T(a\mathbf{x}) = a\,T(\mathbf{x})
```

Mọi biến đổi tuyến tính đều viết được thành $T(\mathbf{x}) = \mathbf{A}\mathbf{x}$ với đúng một ma trận $\mathbf{A} \in \mathbb{R}^{m \times d}$. Lý do: $\mathbf{x} = \sum_j x_j \mathbf{e}_ j$, nên

```math
T(\mathbf{x}) = \sum_{j=1}^{d} x_j\, T(\mathbf{e}_j)
```

Đặt $T(\mathbf{e}_ j)$ làm cột thứ $j$ của $\mathbf{A}$ là xong. Hãy nhớ câu này: **cột thứ $j$ cho biết $\mathbf{e}_ j$ đi về đâu.**

### Nhân ma trận với vector: hai cách nhìn

Với $\mathbf{A} \in \mathbb{R}^{m \times d}$ và $\mathbf{x} \in \mathbb{R}^d$:

- **Theo cột:** $\mathbf{A}\mathbf{x}$ là tổ hợp tuyến tính các cột của $\mathbf{A}$, hệ số là $x_j$.
- **Theo hàng:** thành phần thứ $i$ của $\mathbf{A}\mathbf{x}$ là tích vô hướng của hàng $i$ với $\mathbf{x}$.

### Nhân hai ma trận là nối hai cỗ máy

Với $\mathbf{A} \in \mathbb{R}^{m \times k}$ và $\mathbf{B} \in \mathbb{R}^{k \times d}$, tích $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times d}$ có

```math
C_{ij} = \sum_{l=1}^{k} A_{il} B_{lj}
```

Công thức này không tuỳ tiện: nó được chọn để $(\mathbf{A}\mathbf{B})\mathbf{x} = \mathbf{A}(\mathbf{B}\mathbf{x})$. Máy $\mathbf{B}$ chạy **trước**, máy $\mathbf{A}$ chạy sau; đọc từ phải sang trái. Số cột của $\mathbf{A}$ phải bằng số hàng của $\mathbf{B}$.

![Chữ F quay rồi trượt cho kết quả khác với trượt rồi quay](../figures/tuan-1/ngay-03-thu-tu-nhan.png)

Các quy tắc:

- Kết hợp: $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$.
- Phân phối: $\mathbf{A}(\mathbf{B} + \mathbf{C}) = \mathbf{A}\mathbf{B} + \mathbf{A}\mathbf{C}$.
- **Không** giao hoán: nói chung $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$.
- Chuyển vị (transpose) đổi hàng thành cột và đảo thứ tự: $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$.

### Định thức

**Định thức** (determinant) chỉ có với ma trận **vuông**. Với ma trận $2 \times 2$:

```math
\det \begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc
```

Ý nghĩa: $\lvert\det\mathbf{A}\rvert$ là hệ số phóng diện tích (hoặc thể tích trong 3 chiều trở lên). Dấu âm nghĩa là không gian bị lật như soi gương.

![Ba ma trận có định thức 3, âm 3 và 0: phóng to, phóng to kèm lật, và ép bẹp thành đường thẳng](../figures/tuan-1/ngay-03-dinh-thuc.png)

Tính chất, với $\mathbf{A}, \mathbf{B}$ vuông cỡ $d$:

- $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A} \cdot \det\mathbf{B}$: phóng 3 lần rồi 2 lần là 6 lần.
- $\det(\mathbf{A}^\top) = \det\mathbf{A}$.
- $\det(c\mathbf{A}) = c^d \det\mathbf{A}$, không phải $c\det\mathbf{A}$.
- $\det\mathbf{A} = 0$ khi và chỉ khi các cột phụ thuộc tuyến tính. Khi đó không thể khôi phục $\mathbf{x}$ từ $\mathbf{A}\mathbf{x}$.

### Các ma trận đặc biệt

| Loại | Điều kiện | Tác dụng |
|---|---|---|
| Đơn vị $\mathbf{I}$ | đường chéo bằng 1, còn lại 0 | Giữ nguyên mọi vector |
| Đường chéo | $A_{ij} = 0$ khi $i \neq j$ | Co giãn riêng từng trục |
| Đối xứng | $\mathbf{A}^\top = \mathbf{A}$ | Có hệ phương riêng vuông góc (Ngày 06) |
| Tam giác trên | $A_{ij} = 0$ khi $i \gt j$ | Giải hệ nhanh bằng thế ngược |
| Trực giao | vuông, $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ | Xoay hoặc lật, giữ độ dài và góc |

Vì sao ma trận trực giao giữ độ dài? Vì $\lVert\mathbf{Q}\mathbf{x}\rVert_2^2 = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{x} = \mathbf{x}^\top\mathbf{x} = \lVert\mathbf{x}\rVert_2^2$. Phép quay góc $\theta$ ngược chiều kim đồng hồ là ví dụ:

```math
\mathbf{R}_\theta = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
```

## 3. Ví dụ tính tay

**Nhân với vector, theo cột.** Với $\mathbf{A}$ ở mục 1 và $\mathbf{x} = (1, 2)^\top$:

```math
\mathbf{A}\mathbf{x} = 1\begin{bmatrix} 2 \\ 1 \end{bmatrix} + 2\begin{bmatrix} -1 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 3 \end{bmatrix}
```

**Định thức.** $\det\mathbf{A} = 2 \cdot 1 - (-1) \cdot 1 = 3$, đúng với diện tích trong hình.

**Đổi thứ tự nhân.** Quay 90 độ $\mathbf{R}$ và trượt ngang $\mathbf{S}$:

```math
\mathbf{R} = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}, \quad
\mathbf{S} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \quad
\mathbf{S}\mathbf{R} = \begin{bmatrix} 1 & -1 \\ 1 & 0 \end{bmatrix}, \quad
\mathbf{R}\mathbf{S} = \begin{bmatrix} 0 & -1 \\ 1 & 1 \end{bmatrix}
```

Tính một ô mẫu: ô hàng 1 cột 1 của $\mathbf{S}\mathbf{R}$ là $1 \cdot 0 + 1 \cdot 1 = 1$. Hai tích khác nhau, nhưng định thức đều bằng $\det\mathbf{S}\cdot\det\mathbf{R} = 1$.

## 4. Ứng dụng trong ML

**Lớp linear.** Với một mẫu $\mathbf{x} \in \mathbb{R}^d$, lớp có $m$ đầu ra tính

```math
\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}, \qquad \mathbf{W} \in \mathbb{R}^{m \times d},\ \mathbf{b} \in \mathbb{R}^m
```

Nói chặt chẽ, vì có $\mathbf{b}$ nên đây là phép **affine**, chỉ tuyến tính khi $\mathbf{b} = \mathbf{0}$.

**Xử lý theo batch.** Dữ liệu $\mathbf{X} \in \mathbb{R}^{n \times d}$ có mẫu nằm theo **hàng**. Chuyển vị công thức trên cho từng hàng, ta được

```math
\mathbf{Z} = \mathbf{X}\mathbf{W}^\top + \mathbf{1}\mathbf{b}^\top, \qquad \mathbf{Z} \in \mathbb{R}^{n \times m}
```

trong đó $\mathbf{1} \in \mathbb{R}^n$ là vector toàn số 1, có nhiệm vụ cộng $\mathbf{b}^\top$ vào mọi hàng.

```mermaid
flowchart LR
  X["X<br/>n × d<br/>mẫu theo hàng"]:::data --> M["nhân với W chuyển vị<br/>d × m"]:::op
  M --> Z["Z<br/>n × m"]:::data
  B["b<br/>m số, cộng vào mọi hàng"]:::param --> Z
  Z --> R["hàm kích hoạt phi tuyến"]:::act
  R --> N["lớp tiếp theo"]:::data
  classDef data fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef op fill:#f47230,color:#191919,stroke:#b8480f
  classDef param fill:#f2a600,color:#191919,stroke:#9a6900
  classDef act fill:#00b894,color:#191919,stroke:#00705a
```

**Vì sao cần hàm kích hoạt?** Hai lớp linear liên tiếp, không có gì ở giữa, là $\mathbf{W}_ 2(\mathbf{W}_ 1\mathbf{x}) = (\mathbf{W}_ 2\mathbf{W}_ 1)\mathbf{x}$, tức chỉ bằng một lớp. Hàm phi tuyến phá sự gộp này.

**Attention** cũng là nhân ma trận: $\mathbf{Q}\mathbf{K}^\top$ tính mọi tích vô hướng giữa query và key trong một lần (nguồn: Attn). Ở đây $\mathbf{Q}$ là ma trận query, không phải ma trận trực giao.

## 5. Code NumPy

```python
import numpy as np

A = np.array([[2., -1.], [1., 1.]])
x = np.array([1., 2.])
print("A x =", A @ x)
print("tổ hợp các cột =", x[0] * A[:, 0] + x[1] * A[:, 1])
print("det A = %.1f" % np.linalg.det(A))

R = np.array([[0, -1], [1, 0]])
S = np.array([[1, 1], [0, 1]])
print("SR =", (S @ R).tolist(), " RS =", (R @ S).tolist())

# Lớp linear: tính từng mẫu và tính cả batch phải khớp nhau
rng = np.random.default_rng(0)
n, d, m = 5, 3, 2
X = rng.normal(size=(n, d))
W = rng.normal(size=(m, d))
b = rng.normal(size=m)
tung_mau = np.stack([W @ X[i] + b for i in range(n)])
ca_batch = X @ W.T + b
print("cỡ đầu ra:", ca_batch.shape, " khớp:", np.allclose(tung_mau, ca_batch))

# Hai lớp linear liên tiếp gộp được thành một
W2 = rng.normal(size=(4, m))
print("gộp hai lớp:", np.allclose(W2 @ (W @ X[0]), (W2 @ W) @ X[0]))

# Ma trận quay giữ độ dài
t = np.radians(30)
Q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
print("trước %.4f, sau %.4f" % (np.linalg.norm(x), np.linalg.norm(Q @ x)))
```

```text
A x = [0. 3.]
tổ hợp các cột = [0. 3.]
det A = 3.0
SR = [[1, -1], [1, 0]]  RS = [[0, -1], [1, 1]]
cỡ đầu ra: (5, 2)  khớp: True
gộp hai lớp: True
trước 2.2361, sau 2.2361
```

## 6. Lỗi thường gặp

- **Đọc tích từ trái sang phải.** Trong $\mathbf{A}\mathbf{B}\mathbf{x}$, $\mathbf{B}$ tác động trước.
- **Dùng `*` thay cho `@`.** Với mảng NumPy, `A * B` nhân từng phần tử.
- **Nhầm kích thước của trọng số.** Bài này viết $\mathbf{W}$ cỡ (đầu ra, đầu vào). Nhiều tài liệu viết ngược lại, $\mathbf{Z} = \mathbf{X}\mathbf{W}$ với $\mathbf{W}$ cỡ (đầu vào, đầu ra). Luôn ghi kích thước ra giấy.
- **Tính định thức của ma trận không vuông.** Không có định nghĩa.
- **Cho rằng** $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ **luôn kéo theo** $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$. Chỉ đúng khi $\mathbf{Q}$ vuông.
- **Dùng định thức nhỏ để kết luận "gần suy biến".** $0.1\mathbf{I}$ cỡ $10 \times 10$ có định thức $10^{-10}$ nhưng hoàn toàn dễ nghịch đảo. Thước đo đúng là số điều kiện ở Ngày 04.

## 7. Bài tập

**Bài 1.** $\mathbf{A}$ cỡ $3 \times 4$, $\mathbf{B}$ cỡ $4 \times 2$, $\mathbf{C}$ cỡ $2 \times 3$. Những tích nào có nghĩa: $\mathbf{A}\mathbf{B}$, $\mathbf{B}\mathbf{A}$, $\mathbf{A}\mathbf{B}\mathbf{C}$, $\mathbf{C}\mathbf{A}$?

<details>
<summary>Lời giải</summary>

$\mathbf{A}\mathbf{B}$ cỡ $3 \times 2$. $\mathbf{B}\mathbf{A}$ không có nghĩa vì $2 \neq 3$. $\mathbf{A}\mathbf{B}\mathbf{C}$ cỡ $3 \times 3$. $\mathbf{C}\mathbf{A}$ cỡ $2 \times 4$.

</details>

**Bài 2.** Viết ma trận của phép lật qua trục hoành trong $\mathbb{R}^2$ và tính định thức.

<details>
<summary>Lời giải</summary>

$\mathbf{e}_ 1$ đứng yên, $\mathbf{e}_ 2$ thành $(0, -1)^\top$. Ghép làm cột:

$\displaystyle \begin{bmatrix} 1 & 0 \cr 0 & -1 \end{bmatrix}, \qquad \det = -1$

Diện tích giữ nguyên, hướng bị lật.

</details>

**Bài 3.** Hàm $T(\mathbf{x}) = \mathbf{x} + (1, 0)^\top$ có tuyến tính không?

<details>
<summary>Lời giải</summary>

Không. Hàm tuyến tính phải có $T(\mathbf{0}) = \mathbf{0}$ (lấy $a = 0$ trong định nghĩa), còn ở đây $T(\mathbf{0}) = (1, 0)^\top$. Đây là phép tịnh tiến, thuộc loại affine.

</details>

**Bài 4.** Lớp linear nhận 784 đầu vào, cho 128 đầu ra, có bias. Có bao nhiêu tham số? Với batch 32 mẫu, $\mathbf{Z}$ cỡ bao nhiêu?

<details>
<summary>Lời giải</summary>

$128 \cdot 784 + 128 = 100352 + 128 = 100480$ tham số. $\mathbf{Z}$ cỡ $32 \times 128$. Số tham số không phụ thuộc cỡ batch.

</details>

**Bài 5.** $\mathbf{A}, \mathbf{B}$ cỡ $1000 \times 1000$ và $\mathbf{x} \in \mathbb{R}^{1000}$. So sánh số phép nhân khi tính $(\mathbf{A}\mathbf{B})\mathbf{x}$ và $\mathbf{A}(\mathbf{B}\mathbf{x})$ theo định nghĩa.

<details>
<summary>Lời giải</summary>

Cách 1: $\mathbf{A}\mathbf{B}$ cần $1000^3 = 10^9$ phép nhân, thêm $10^6$ để nhân với $\mathbf{x}$. Cách 2: hai lần nhân ma trận với vector, $2 \cdot 10^6$ phép nhân. Cách 2 ít hơn khoảng 500 lần mà kết quả giống nhau về mặt toán học, nhờ tính kết hợp. Backpropagation ở Ngày 14 tận dụng đúng ý này.

</details>

## 8. Tóm tắt

| Ý | Công thức |
|---|---|
| Cột thứ $j$ của $\mathbf{A}$ | $\mathbf{A}\mathbf{e}_ j$ |
| Hợp biến đổi | $(\mathbf{A}\mathbf{B})\mathbf{x} = \mathbf{A}(\mathbf{B}\mathbf{x})$ |
| Chuyển vị của tích | $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$ |
| Định thức $2 \times 2$ | $ad - bc$, trị tuyệt đối là hệ số diện tích |
| Định thức của tích | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$, cả hai vuông |
| Lớp linear theo batch | $\mathbf{Z} = \mathbf{X}\mathbf{W}^\top + \mathbf{1}\mathbf{b}^\top$ |

## 9. Đọc thêm

- MML, chương 2 (ánh xạ tuyến tính) và chương 4 (định thức): [Mathematics for Machine Learning](https://mml-book.github.io/).
- 3B1B: [Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra), xem các video về biến đổi tuyến tính, nhân ma trận và định thức.
- Attn: [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

---

Bài trước: [Ngày 02: Tích vô hướng, chuẩn, góc và khoảng cách](ngay-02-tich-vo-huong-chuan.md) · Bài sau: [Ngày 04: Hệ phương trình tuyến tính, hạng, nghịch đảo](ngay-04-he-phuong-trinh-hang.md)
