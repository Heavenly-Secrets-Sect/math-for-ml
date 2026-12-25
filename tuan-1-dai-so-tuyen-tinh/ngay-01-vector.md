# Ngày 01: Vector và không gian vector

> **Học xong bạn làm được:** viết dữ liệu thành vector, kiểm tra một nhóm vector có thừa thông tin hay không, tìm cơ sở, số chiều và toạ độ.
>
> **Cần học trước:** giải hệ hai phương trình hai ẩn ở phổ thông.

## 1. Trực giác

Máy tính không hiểu "một căn hộ". Nó chỉ nhận các con số: diện tích 70 m², 2 phòng ngủ, cách trung tâm 5 km. Xếp ba số đó theo thứ tự cố định, ta được **vector** (vector) $(70, 2, 5)^\top$. Dấu $\top$ nghĩa là "dựng đứng lên": trong khoá này mọi vector đều là vector cột.

Có hai cách nhìn vector, dùng cách nào cũng được:

- **Danh sách số:** mỗi số là một đặc trưng (feature).
- **Mũi tên từ gốc toạ độ:** có hướng và độ dài. Cách này giúp ta vẽ hình.

Với mũi tên, chỉ có hai phép toán cơ bản: kéo dài hoặc rút ngắn (nhân với một số) và nối đuôi nhau (cộng). Làm cả hai cùng lúc gọi là lấy **tổ hợp tuyến tính** (linear combination).

![Vector 2u + v dựng bằng cách đi hai lần vector u rồi đi thêm vector v, tới điểm (3, 3)](../figures/tuan-1/ngay-01-to-hop-tuyen-tinh.png)

Trong hình, lưới nghiêng là "hệ thống đường phố" do $\mathbf{u}$ và $\mathbf{v}$ tạo ra. Muốn tới $(3, 3)$, đi 2 bước theo $\mathbf{u}$ rồi 1 bước theo $\mathbf{v}$.

Câu hỏi trung tâm của bài: **với một nhóm vector cho trước, ta đi tới được những đâu, và có vector nào thừa không?** Trong ML, "vector thừa" chính là đặc trưng không mang thêm thông tin.

## 2. Khái niệm

### Vector và hai phép toán

$\mathbb{R}^d$ là tập mọi vector có $d$ thành phần thực. Với $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ và số thực $a$:

```math
\mathbf{x} + \mathbf{y} = \begin{bmatrix} x_1 + y_1 \\ \vdots \\ x_d + y_d \end{bmatrix}, \qquad
a\mathbf{x} = \begin{bmatrix} a x_1 \\ \vdots \\ a x_d \end{bmatrix}
```

Hai vector chỉ cộng được khi cùng số thành phần.

### Không gian vector và không gian con

**Không gian vector** (vector space) là một tập có phép cộng và phép nhân với số thực, kết quả vẫn nằm trong tập, và hai phép này tuân theo các quy tắc quen thuộc: giao hoán, kết hợp, phân phối, có vector không, có vector đối. $\mathbb{R}^d$ là ví dụ chính của khoá học.

**Không gian con** (subspace) của $\mathbb{R}^d$ là tập $S$ thoả ba điều kiện:

1. $\mathbf{0} \in S$.
2. Nếu $\mathbf{x}, \mathbf{y} \in S$ thì $\mathbf{x} + \mathbf{y} \in S$.
3. Nếu $\mathbf{x} \in S$ và $a \in \mathbb{R}$ thì $a\mathbf{x} \in S$.

Trong $\mathbb{R}^2$, không gian con chỉ có ba loại: điểm gốc, đường thẳng qua gốc, cả mặt phẳng. Đường thẳng không qua gốc **không** phải không gian con vì thiếu $\mathbf{0}$.

### Tổ hợp tuyến tính và span

Cho các vector $\mathbf{v}_ 1, \dots, \mathbf{v}_ k$ và các số $c_1, \dots, c_k$. Vector

```math
c_1 \mathbf{v}_1 + c_2 \mathbf{v}_2 + \dots + c_k \mathbf{v}_k
```

là một tổ hợp tuyến tính của chúng. Tập **tất cả** tổ hợp tuyến tính gọi là **span** (bao tuyến tính), ký hiệu $\mathrm{span}(\mathbf{v}_ 1, \dots, \mathbf{v}_ k)$. Span luôn là một không gian con: cộng hai tổ hợp hay nhân tổ hợp với một số vẫn cho một tổ hợp.

![Ba trường hợp: span của một vector là đường thẳng; thêm vector cùng phương vẫn là đường thẳng; thêm vector khác phương thì phủ cả mặt phẳng](../figures/tuan-1/ngay-01-span.png)

Hình giữa đáng chú ý nhất: có hai vector nhưng span không lớn hơn. Vector thứ hai thừa.

### Độc lập tuyến tính

Các vector $\mathbf{v}_ 1, \dots, \mathbf{v}_ k$ **độc lập tuyến tính** (linearly independent) nếu phương trình

```math
c_1 \mathbf{v}_1 + \dots + c_k \mathbf{v}_k = \mathbf{0}
```

chỉ có nghiệm $c_1 = \dots = c_k = 0$. Ngược lại, chúng **phụ thuộc tuyến tính** (linearly dependent).

Vì sao định nghĩa này đúng với ý "không có vector thừa"? Giả sử có nghiệm với $c_1 \neq 0$. Chuyển vế và chia cho $c_1$:

```math
\mathbf{v}_1 = -\frac{c_2}{c_1}\mathbf{v}_2 - \dots - \frac{c_k}{c_1}\mathbf{v}_k
```

Vậy $\mathbf{v}_ 1$ dựng được từ các vector còn lại, bỏ nó đi span không đổi.

Hai hệ quả hay dùng:

- Nhóm chứa $\mathbf{0}$ luôn phụ thuộc.
- Trong $\mathbb{R}^d$, nhiều hơn $d$ vector thì chắc chắn phụ thuộc.

### Cơ sở, số chiều, toạ độ

**Cơ sở** (basis) của không gian $S$ là nhóm vector vừa độc lập tuyến tính vừa có span bằng $S$: đủ để đi khắp nơi và không thừa. Một không gian có nhiều cơ sở, nhưng mọi cơ sở đều có cùng số vector. Số đó là **số chiều** (dimension), ký hiệu $\dim S$.

Cơ sở quen thuộc nhất của $\mathbb{R}^2$ là cơ sở chuẩn $\mathbf{e}_ 1 = (1, 0)^\top$, $\mathbf{e}_ 2 = (0, 1)^\top$.

Khi đã chọn cơ sở, mỗi vector có **đúng một** bộ hệ số, gọi là **toạ độ**. Chứng minh: nếu $\mathbf{x} = \sum_i a_i \mathbf{v}_ i = \sum_i b_i \mathbf{v}_ i$ thì $\sum_i (a_i - b_i)\mathbf{v}_ i = \mathbf{0}$. Do độc lập, $a_i = b_i$ với mọi $i$.

![Cùng vector x có toạ độ (3, 3) trong cơ sở chuẩn và toạ độ (2, 1) trong cơ sở gồm u và v](../figures/tuan-1/ngay-01-co-so-toa-do.png)

Vector không đổi, chỉ cách mô tả thay đổi. PCA ở [Ngày 07](ngay-07-svd-pca.md) chính là đi tìm một cơ sở mô tả dữ liệu gọn hơn.

## 3. Ví dụ tính tay

**Bài toán.** Cho $\mathbf{u} = (2, 1)^\top$ và $\mathbf{v} = (-1, 1)^\top$.

**Bước 1: chúng có độc lập không?** Giải $c_1\mathbf{u} + c_2\mathbf{v} = \mathbf{0}$:

```math
\begin{aligned}
2c_1 - c_2 &= 0 \\
c_1 + c_2 &= 0
\end{aligned}
```

Cộng hai phương trình: $3c_1 = 0$, nên $c_1 = 0$ rồi $c_2 = 0$. Vậy $\mathbf{u}, \mathbf{v}$ độc lập. Có hai vector độc lập trong $\mathbb{R}^2$ nên chúng là một cơ sở.

**Bước 2: tìm toạ độ của** $\mathbf{x} = (3, 3)^\top$. Giải $a\mathbf{u} + b\mathbf{v} = \mathbf{x}$:

```math
\begin{aligned}
2a - b &= 3 \\
a + b &= 3
\end{aligned}
```

Cộng lại: $3a = 6$, nên $a = 2$, $b = 1$.

**Bước 3: thử lại.** $2(2, 1)^\top + 1(-1, 1)^\top = (4 - 1, 2 + 1)^\top = (3, 3)^\top$. Đúng.

## 4. Ứng dụng trong ML

**Dữ liệu dạng bảng.** Xếp $n$ mẫu thành ma trận $\mathbf{X} \in \mathbb{R}^{n \times d}$. Mỗi hàng là một mẫu, mỗi cột là một đặc trưng. Có hai góc nhìn: $n$ điểm trong $\mathbb{R}^d$, hoặc $d$ cột trong $\mathbb{R}^n$.

**Dự đoán tuyến tính là tổ hợp tuyến tính của các cột.** Gọi $\mathbf{a}_ j \in \mathbb{R}^n$ là cột thứ $j$ của $\mathbf{X}$ và $w_j$ là trọng số của đặc trưng $j$. Khi đó

```math
\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} = w_1 \mathbf{a}_1 + \dots + w_d \mathbf{a}_d
```

Mô hình tuyến tính không có hệ số chặn chỉ dự đoán được những $\hat{\mathbf{y}}$ nằm trong span của các cột đặc trưng.

**Đặc trưng thừa.** Nếu có cả cột "chiều cao tính bằng cm" và "chiều cao tính bằng m", hai cột phụ thuộc tuyến tính. Mô hình không giàu thêm, còn trọng số thì không xác định duy nhất ([Ngày 04](ngay-04-he-phuong-trinh-hang.md)).

**Embedding.** Mô hình ngôn ngữ gán cho mỗi token một vector trong $\mathbb{R}^d$. Trong embedding, từng thành phần riêng lẻ thường không có tên gọi; ý nghĩa nằm ở hướng và vị trí tương đối giữa các vector.

## 5. Code NumPy

Hàm `matrix_rank` đếm số cột độc lập tuyến tính. Khái niệm hạng sẽ học kỹ ở Ngày 04.

```python
import numpy as np

u = np.array([2., 1.])
v = np.array([-1., 1.])
x = np.array([3., 3.])

print("2u + v =", 2 * u + v)

# Đặt u, v làm hai cột rồi giải B c = x để tìm toạ độ
B = np.column_stack([u, v])
c = np.linalg.solve(B, x)
print("toạ độ của x:", np.round(c, 6))

# Kiểm tra độc lập: hạng có bằng số vector không?
def doc_lap(*vectors):
    M = np.column_stack(vectors)
    return bool(np.linalg.matrix_rank(M) == M.shape[1])

print("u, v độc lập:", doc_lap(u, v))
print("u, -1.5u độc lập:", doc_lap(u, -1.5 * u))

# Cột cm và cột m mang cùng thông tin
cao_cm = np.array([150., 162., 175., 181.])
nang = np.array([50., 55., 72., 70.])
X = np.column_stack([cao_cm, cao_cm / 100, nang])
print("X có", X.shape[1], "cột, số cột độc lập:", np.linalg.matrix_rank(X))
```

```text
2u + v = [3. 3.]
toạ độ của x: [2. 1.]
u, v độc lập: True
u, -1.5u độc lập: False
X có 3 cột, số cột độc lập: 2
```

## 6. Lỗi thường gặp

- **Đếm vector thay vì đếm chiều.** Ba vector không đồng nghĩa với 3 chiều. Phải kiểm tra độc lập.
- **Chỉ kiểm tra từng cặp.** $(1, 0)^\top$, $(0, 1)^\top$, $(1, 1)^\top$ đôi một khác phương nhưng cả ba vẫn phụ thuộc, vì vector thứ ba là tổng của hai vector đầu.
- **Coi đường thẳng không qua gốc là không gian con.** Tập này thiếu $\mathbf{0}$. Nó là không gian con đã bị dịch chỗ, gọi là không gian affine.
- **Nhầm "phụ thuộc tuyến tính" với "có liên quan".** Cột $x$ và cột $x^2$ liên quan chặt chẽ nhưng nói chung vẫn độc lập tuyến tính.
- **Cộng vector khác cỡ trong NumPy.** Broadcasting có thể cho chạy mà không báo lỗi, ví dụ cộng mảng cỡ `(3,)` với mảng cỡ `(3, 1)` ra ma trận `(3, 3)`.

## 7. Bài tập

**Bài 1.** Cho $\mathbf{a} = (1, 2, 0)^\top$, $\mathbf{b} = (0, 1, -1)^\top$. Tính $3\mathbf{a} - 2\mathbf{b}$.

<details>
<summary>Lời giải</summary>

$3\mathbf{a} = (3, 6, 0)^\top$ và $2\mathbf{b} = (0, 2, -2)^\top$. Hiệu là $(3, 4, 2)^\top$.

</details>

**Bài 2.** Hai vector $(1, 3)^\top$ và $(-2, -6)^\top$ có độc lập không? Span của chúng là gì?

<details>
<summary>Lời giải</summary>

Vector thứ hai bằng $-2$ lần vector thứ nhất, nên chúng phụ thuộc. Span là đường thẳng qua gốc theo phương $(1, 3)^\top$, số chiều 1.

</details>

**Bài 3.** Tìm toạ độ của $\mathbf{x} = (5, 1)^\top$ trong cơ sở $\mathbf{p} = (1, 1)^\top$, $\mathbf{q} = (1, -1)^\top$.

<details>
<summary>Lời giải</summary>

Giải $a + b = 5$ và $a - b = 1$. Cộng lại $2a = 6$, nên $a = 3$, $b = 2$. Thử lại: $3(1, 1)^\top + 2(1, -1)^\top = (5, 1)^\top$.

</details>

**Bài 4.** Các vector $(1, 0, 1)^\top$, $(0, 1, 1)^\top$, $(1, 1, 2)^\top$ có là cơ sở của $\mathbb{R}^3$ không? Nếu không, tìm một cơ sở cho span của chúng.

<details>
<summary>Lời giải</summary>

Vector thứ ba bằng tổng hai vector đầu, nên nhóm phụ thuộc và không là cơ sở của $\mathbb{R}^3$. Bỏ vector thứ ba, còn $(1, 0, 1)^\top$ và $(0, 1, 1)^\top$. Hai vector này khác phương nên độc lập. Chúng là cơ sở của span, là một mặt phẳng 2 chiều trong $\mathbb{R}^3$.

</details>

**Bài 5.** Tập $S$ gồm mọi vector $(x_1, x_2, x_3)^\top$ có $x_1 + x_2 + x_3 = 0$. Chứng minh $S$ là không gian con và tìm số chiều.

<details>
<summary>Lời giải</summary>

Vector $\mathbf{0}$ có tổng thành phần bằng 0 nên thuộc $S$. Cộng hai vector có tổng bằng 0 được vector có tổng bằng 0. Nhân với $a$ thì tổng là $a \cdot 0 = 0$. Vậy $S$ là không gian con.

Từ điều kiện, $x_3 = -x_1 - x_2$, nên

$\displaystyle \mathbf{x} = x_1 \begin{bmatrix} 1 \cr 0 \cr -1 \end{bmatrix} + x_2 \begin{bmatrix} 0 \cr 1 \cr -1 \end{bmatrix}$

Hai vector này độc lập và sinh ra $S$, nên $\dim S = 2$. Khi trừ trung bình khỏi một vector 3 thành phần, kết quả luôn rơi vào $S$; đó là lý do chỉ còn 2 "bậc tự do".

</details>

## 8. Tóm tắt

| Khái niệm | Công thức hoặc điều kiện |
|---|---|
| Tổ hợp tuyến tính | $c_1\mathbf{v}_ 1 + \dots + c_k\mathbf{v}_ k$ |
| Span | Tập mọi tổ hợp tuyến tính, luôn là không gian con |
| Độc lập tuyến tính | Tổ hợp bằng $\mathbf{0}$ chỉ khi mọi hệ số bằng 0 |
| Cơ sở | Độc lập và sinh ra cả không gian |
| Số chiều | Số vector trong một cơ sở bất kỳ |
| Toạ độ | Giải $\mathbf{B}\mathbf{c} = \mathbf{x}$, các cột của $\mathbf{B}$ là cơ sở |

## 9. Đọc thêm

- MML, chương 2: [Mathematics for Machine Learning](https://mml-book.github.io/).
- VMLS: [Introduction to Applied Linear Algebra](https://web.stanford.edu/~boyd/vmls/), các chương đầu về vector.
- 3B1B: [Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra), xem các video về tổ hợp tuyến tính, span và cơ sở.

---

Bài trước: [Lộ trình 30 ngày](../lo-trinh.md) · Bài sau: [Ngày 02: Tích vô hướng, chuẩn, góc và khoảng cách](ngay-02-tich-vo-huong-chuan.md)
