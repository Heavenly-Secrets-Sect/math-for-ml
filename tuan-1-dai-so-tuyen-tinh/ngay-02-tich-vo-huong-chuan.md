# Ngày 02: Tích vô hướng, chuẩn, góc và khoảng cách

> **Học xong bạn làm được:** đo độ dài, khoảng cách và góc giữa hai vector; chọn đúng thước đo cho k-NN, tìm kiếm embedding và regularization.
>
> **Cần học trước:** [Ngày 01](ngay-01-vector.md).

## 1. Trực giác

Rất nhiều bài toán ML quy về một câu hỏi: **hai đối tượng này giống nhau đến mức nào?** Khi đối tượng đã là vector, có hai cách trả lời:

- Chúng **cách nhau** bao xa? Ta đo khoảng cách.
- Chúng **cùng hướng** đến mức nào? Ta đo góc.

Cả hai đều dựng từ một phép tính: **tích vô hướng** (dot product). Hãy tưởng tượng chiếu đèn vuông góc xuống phương của $\mathbf{a}$. Vector $\mathbf{b}$ để lại một cái bóng. Tích vô hướng bằng độ dài của $\mathbf{a}$ nhân với độ dài **có dấu** của bóng.

![Ba trường hợp góc nhọn, vuông và tù: bóng của b trên a lần lượt cùng chiều, bằng không và ngược chiều, nên tích vô hướng dương, bằng 0 và âm](../figures/tuan-1/ngay-02-tich-vo-huong-goc.png)

Dấu của tích vô hướng cho biết ngay hai vector cùng phía, vuông góc hay ngược phía.

## 2. Khái niệm

### Tích vô hướng

Với $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$:

```math
\mathbf{a}^\top \mathbf{b} = \sum_{i=1}^{d} a_i b_i
```

Kết quả là **một số**. Phép này đối xứng, $\mathbf{a}^\top\mathbf{b} = \mathbf{b}^\top\mathbf{a}$, và tuyến tính theo từng vector.

### Chuẩn

**Chuẩn** (norm) là cách đo độ lớn của vector. Một hàm $\lVert \cdot \rVert$ là chuẩn nếu thoả ba điều kiện:

1. $\lVert \mathbf{x} \rVert \ge 0$, và chỉ bằng 0 khi $\mathbf{x} = \mathbf{0}$.
2. $\lVert a\mathbf{x} \rVert = \lvert a \rvert \lVert \mathbf{x} \rVert$ với mọi số thực $a$.
3. Bất đẳng thức tam giác: $\lVert \mathbf{x} + \mathbf{y} \rVert \le \lVert \mathbf{x} \rVert + \lVert \mathbf{y} \rVert$.

Ba chuẩn thông dụng:

| Chuẩn | Công thức | Cách hình dung |
|---|---|---|
| L1 | $\lVert \mathbf{x} \rVert_1 = \sum_i \lvert x_i \rvert$ | Đi taxi theo các ô phố |
| L2 | $\lVert \mathbf{x} \rVert_2 = \sqrt{\sum_i x_i^2} = \sqrt{\mathbf{x}^\top \mathbf{x}}$ | Đường chim bay |
| L∞ | $\lVert \mathbf{x} \rVert_\infty = \max_i \lvert x_i \rvert$ | Chỉ tính thành phần lớn nhất |

![Quả cầu đơn vị trong mặt phẳng: L1 là hình thoi, L2 là hình tròn, L∞ là hình vuông](../figures/tuan-1/ngay-02-qua-cau-don-vi.png)

Hình trên vẽ mọi điểm có chuẩn bằng 1. Theo đường chéo, chuẩn L1 "tốn" nhất nên biên của nó gần gốc nhất. Với mọi $\mathbf{x} \in \mathbb{R}^d$:

```math
\lVert \mathbf{x} \rVert_\infty \le \lVert \mathbf{x} \rVert_2 \le \lVert \mathbf{x} \rVert_1 \le \sqrt{d}\, \lVert \mathbf{x} \rVert_2
```

### Khoảng cách

Mỗi chuẩn sinh ra một khoảng cách: $\mathrm{dist}(\mathbf{x}, \mathbf{y}) = \lVert \mathbf{x} - \mathbf{y} \rVert$. Với chuẩn L2, khai triển bình phương cho một công thức rất hay dùng:

```math
\lVert \mathbf{x} - \mathbf{y} \rVert_2^2 = \lVert \mathbf{x} \rVert_2^2 + \lVert \mathbf{y} \rVert_2^2 - 2\mathbf{x}^\top\mathbf{y}
```

### Bất đẳng thức Cauchy–Schwarz

Với mọi $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$:

```math
\lvert \mathbf{a}^\top \mathbf{b} \rvert \le \lVert \mathbf{a} \rVert_2 \lVert \mathbf{b} \rVert_2
```

Dấu bằng xảy ra khi và chỉ khi hai vector phụ thuộc tuyến tính.

**Chứng minh.** Nếu $\mathbf{b} = \mathbf{0}$, hai vế đều bằng 0. Nếu $\mathbf{b} \neq \mathbf{0}$, xét vector $\mathbf{a} - t\mathbf{b}$ với $t = \mathbf{a}^\top\mathbf{b} / \lVert \mathbf{b} \rVert_2^2$. Bình phương độ dài của nó không âm:

```math
0 \le \lVert \mathbf{a} - t\mathbf{b} \rVert_2^2 = \lVert \mathbf{a} \rVert_2^2 - \frac{(\mathbf{a}^\top\mathbf{b})^2}{\lVert \mathbf{b} \rVert_2^2}
```

Chuyển vế rồi lấy căn là xong. Dấu bằng cần $\mathbf{a} = t\mathbf{b}$.

### Góc và cosine similarity

Nhờ Cauchy–Schwarz, tỉ số dưới đây luôn nằm trong đoạn từ $-1$ đến $1$. Vì vậy ta được phép định nghĩa góc $\theta$ giữa hai vector **khác không**:

```math
\cos\theta = \frac{\mathbf{a}^\top\mathbf{b}}{\lVert \mathbf{a} \rVert_2 \lVert \mathbf{b} \rVert_2}
```

Đại lượng này gọi là **độ tương tự cosine** (cosine similarity). Nó bỏ qua độ dài: nhân $\mathbf{a}$ với số dương bất kỳ, cosine không đổi.

Nếu cả hai vector đã được chuẩn hoá về độ dài 1 thì

```math
\lVert \mathbf{a} - \mathbf{b} \rVert_2^2 = 2 - 2\cos\theta
```

Khi đó xếp hạng theo cosine giảm dần và theo khoảng cách L2 tăng dần cho **cùng thứ tự**.

### Trực giao

Hai vector **trực giao** (orthogonal) nếu $\mathbf{a}^\top\mathbf{b} = 0$. Khi đó công thức khoảng cách rút gọn thành định lý Pythagoras: $\lVert \mathbf{a} + \mathbf{b} \rVert_2^2 = \lVert \mathbf{a} \rVert_2^2 + \lVert \mathbf{b} \rVert_2^2$.

Nhóm vector đôi một trực giao và mỗi vector dài 1 gọi là **trực chuẩn** (orthonormal). Các vector khác không đôi một trực giao thì luôn độc lập: lấy tích vô hướng của $\sum_j c_j \mathbf{v}_ j = \mathbf{0}$ với $\mathbf{v}_ i$, chỉ còn $c_i \lVert \mathbf{v}_ i \rVert_2^2 = 0$, nên $c_i = 0$.

## 3. Ví dụ tính tay

Cho $\mathbf{a} = (1, 2, 2)^\top$ và $\mathbf{b} = (2, 0, 1)^\top$.

**Tích vô hướng.** $1 \cdot 2 + 2 \cdot 0 + 2 \cdot 1 = 4$.

**Độ dài.** $\lVert \mathbf{a} \rVert_2 = \sqrt{1 + 4 + 4} = 3$ và $\lVert \mathbf{b} \rVert_2 = \sqrt{4 + 0 + 1} = \sqrt{5} \approx 2.236$.

**Góc.** $\cos\theta = 4 / (3\sqrt{5}) \approx 0.596$, nên $\theta \approx 53.4$ độ.

**Khoảng cách.** $\mathbf{a} - \mathbf{b} = (-1, 2, 1)^\top$:

- L1: $1 + 2 + 1 = 4$.
- L2: $\sqrt{1 + 4 + 1} = \sqrt{6} \approx 2.449$.
- L∞: $\max(1, 2, 1) = 2$.

**Kiểm tra bằng công thức khai triển.** $9 + 5 - 2 \cdot 4 = 6$, khớp với bình phương khoảng cách L2.

## 4. Ứng dụng trong ML

**k-NN** (k-nearest neighbors). Muốn dự đoán nhãn cho $\mathbf{x}$, tìm $k$ mẫu huấn luyện gần nhất rồi bỏ phiếu. Toàn bộ mô hình nằm ở khoảng cách $\lVert \mathbf{x} - \mathbf{x}_ i \rVert$. Nếu một đặc trưng tính bằng đồng (hàng triệu) và một đặc trưng tính bằng năm (hàng chục), đặc trưng tiền sẽ quyết định gần như tất cả. Vì vậy cần chuẩn hoá thang đo trước.

**Tìm kiếm theo nghĩa.** Hệ thống truy hồi văn bản mã hoá câu hỏi và tài liệu thành embedding rồi xếp hạng theo cosine.

**Attention.** Trong Transformer, mức chú ý giữa query $\mathbf{q}$ và key $\mathbf{k}$ dựa trên $\mathbf{q}^\top\mathbf{k} / \sqrt{d_k}$, với $d_k$ là số chiều của key. Phép chia giữ cho tích vô hướng không lớn dần theo số chiều (nguồn: Attn).

**L1 và L2 regularization.** Để trọng số không quá lớn, ta cộng thêm $\lambda\lVert\mathbf{w}\rVert_1$ hoặc $\lambda\lVert\mathbf{w}\rVert_2^2$ vào hàm mất mát, với $\lambda \gt 0$ là mức phạt. Một cách nhìn tương đương cho hàm mất mát lồi là giới hạn $\mathbf{w}$ trong một quả cầu.

![Đường mức của hàm mất mát chạm hình thoi L1 tại góc nên w1 bằng 0, còn chạm hình tròn L2 tại điểm có cả hai trọng số khác 0](../figures/tuan-1/ngay-02-l1-l2-regularization.png)

Hình thoi L1 có góc nhọn nằm trên trục. Đường mức thường chạm góc trước, làm một số trọng số bằng đúng 0. Đây là lý do L1 có xu hướng **chọn đặc trưng**. Hình tròn L2 không có góc nên trọng số co nhỏ lại nhưng hiếm khi bằng đúng 0. "Thường" không có nghĩa là "luôn": nghiệm L1 cũng có thể rơi vào cạnh.

## 5. Code NumPy

```python
import numpy as np

a = np.array([1., 2., 2.])
b = np.array([2., 0., 1.])
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print("tích vô hướng:", a @ b)
print("cosine: %.4f, góc: %.1f độ" % (cos, np.degrees(np.arccos(cos))))
for ten, p in [("L1", 1), ("L2", 2), ("Linf", np.inf)]:
    print("khoảng cách %-4s = %.4f" % (ten, np.linalg.norm(a - b, ord=p)))

# Hai thước đo, hai "hàng xóm gần nhất" khác nhau
q = np.array([1., 1.])
D = np.array([[4., 4.],    # cùng hướng, ở xa
              [1., 0.]])   # khác hướng, ở gần
l2 = np.linalg.norm(D - q, axis=1)
cs = D @ q / (np.linalg.norm(D, axis=1) * np.linalg.norm(q))
print("L2:", l2.round(3), "-> chọn hàng", l2.argmin())
print("cosine:", cs.round(3), "-> chọn hàng", cs.argmax())

# Khoảng cách của mọi cặp, không dùng vòng lặp
X = np.array([[0., 0.], [3., 4.], [6., 8.]])
sq = (X**2).sum(axis=1)
D2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
print(np.sqrt(np.maximum(D2, 0)))
```

```text
tích vô hướng: 4.0
cosine: 0.5963, góc: 53.4 độ
khoảng cách L1   = 4.0000
khoảng cách L2   = 2.4495
khoảng cách Linf = 2.0000
L2: [4.243 1.   ] -> chọn hàng 1
cosine: [1.    0.707] -> chọn hàng 0
[[ 0.  5. 10.]
 [ 5.  0.  5.]
 [10.  5.  0.]]
```

`np.maximum(D2, 0)` chặn các số âm rất nhỏ do sai số làm tròn trước khi lấy căn.

## 6. Lỗi thường gặp

- **Nhầm hai phép nhân.** Trong NumPy, `a * b` nhân từng thành phần và trả về vector, còn `a @ b` là tích vô hướng.
- **Dùng tích vô hướng thô như độ tương tự.** Vector dài sẽ thắng dù lệch hướng. Hãy chuẩn hoá nếu chỉ quan tâm hướng.
- **Tính cosine với vector không.** Mẫu số bằng 0, góc không xác định. Cần xử lý riêng.
- **Gọi "1 trừ cosine" là một metric.** Đại lượng này không thoả bất đẳng thức tam giác nói chung, nên không dùng trực tiếp cho thuật toán đòi hỏi metric.
- **Quên bình phương.** Phạt L2 thường dùng $\lVert\mathbf{w}\rVert_2^2$, không phải $\lVert\mathbf{w}\rVert_2$.
- **Chuẩn hoá thang đo bằng cả tập dữ liệu.** Trung bình và độ lệch chuẩn phải tính trên tập huấn luyện rồi áp dụng cho tập kiểm tra.

## 7. Bài tập

**Bài 1.** Tính ba chuẩn L1, L2, L∞ của $\mathbf{x} = (3, -4, 0)^\top$.

<details>
<summary>Lời giải</summary>

L1: $3 + 4 + 0 = 7$. L2: $\sqrt{9 + 16} = 5$. L∞: $4$. Đúng thứ tự $4 \le 5 \le 7$.

</details>

**Bài 2.** Tìm $t$ để $(1, t, 2)^\top$ và $(4, -1, 3)^\top$ trực giao.

<details>
<summary>Lời giải</summary>

Tích vô hướng: $4 - t + 6 = 0$, nên $t = 10$.

</details>

**Bài 3.** Cho $\lVert\mathbf{a}\rVert_2 = 2$, $\lVert\mathbf{b}\rVert_2 = 3$ và góc giữa chúng là 60 độ. Tính $\lVert\mathbf{a} + \mathbf{b}\rVert_2$.

<details>
<summary>Lời giải</summary>

$\mathbf{a}^\top\mathbf{b} = 2 \cdot 3 \cdot 0.5 = 3$. Do đó $\lVert\mathbf{a} + \mathbf{b}\rVert_2^2 = 4 + 9 + 2 \cdot 3 = 19$ và độ dài là $\sqrt{19} \approx 4.359$.

</details>

**Bài 4.** Chứng minh $\lVert \mathbf{x} \rVert_1 \le \sqrt{d}\lVert \mathbf{x} \rVert_2$ bằng Cauchy–Schwarz.

<details>
<summary>Lời giải</summary>

Đặt $\mathbf{a}$ có thành phần $a_i = \lvert x_i \rvert$ và $\mathbf{b} = (1, \dots, 1)^\top$. Khi đó $\mathbf{a}^\top\mathbf{b} = \lVert\mathbf{x}\rVert_1$, $\lVert\mathbf{a}\rVert_2 = \lVert\mathbf{x}\rVert_2$ và $\lVert\mathbf{b}\rVert_2 = \sqrt{d}$. Áp dụng Cauchy–Schwarz được điều cần chứng minh. Dấu bằng khi mọi $\lvert x_i \rvert$ bằng nhau.

</details>

**Bài 5.** Người dùng A và B có vector (tuổi, thu nhập tính bằng nghìn đồng): $(25, 10000)^\top$ và $(60, 10050)^\top$. Người C là $(26, 10500)^\top$. Theo L2, ai gần A hơn? Kết quả này có hợp lý không, và sửa thế nào?

<details>
<summary>Lời giải</summary>

A đến B: $\sqrt{35^2 + 50^2} = \sqrt{3725} \approx 61.0$. A đến C: $\sqrt{1^2 + 500^2} \approx 500.0$. L2 cho rằng B gần A hơn, dù B hơn A tới 35 tuổi còn thu nhập của C chỉ lệch A 5%.

Lý do là đơn vị của thu nhập làm chênh lệch số học lớn hơn. Cách sửa: chuẩn hoá mỗi cột bằng cách trừ trung bình rồi chia cho độ lệch chuẩn của tập huấn luyện. Sau đó mức quan trọng tương đối phụ thuộc vào độ phân tán thật của từng đặc trưng, không phụ thuộc đơn vị đo.

</details>

## 8. Tóm tắt

| Đại lượng | Công thức | Lưu ý |
|---|---|---|
| Tích vô hướng | $\mathbf{a}^\top\mathbf{b} = \lVert\mathbf{a}\rVert_2\lVert\mathbf{b}\rVert_2\cos\theta$ | Ra một số |
| Chuẩn L1, L2, L∞ | tổng trị tuyệt đối, căn tổng bình phương, trị tuyệt đối lớn nhất | $\lVert\mathbf{x}\rVert_\infty \le \lVert\mathbf{x}\rVert_2 \le \lVert\mathbf{x}\rVert_1$ |
| Cauchy–Schwarz | $\lvert\mathbf{a}^\top\mathbf{b}\rvert \le \lVert\mathbf{a}\rVert_2\lVert\mathbf{b}\rVert_2$ | Dấu bằng khi phụ thuộc tuyến tính |
| Khoảng cách bình phương | $\lVert\mathbf{x}\rVert_2^2 + \lVert\mathbf{y}\rVert_2^2 - 2\mathbf{x}^\top\mathbf{y}$ | Tính nhanh cho mọi cặp |
| Trực giao | $\mathbf{a}^\top\mathbf{b} = 0$ | Kéo theo Pythagoras |

## 9. Đọc thêm

- MML, chương 3 (hình học giải tích): [Mathematics for Machine Learning](https://mml-book.github.io/).
- VMLS, phần về chuẩn và khoảng cách: [Introduction to Applied Linear Algebra](https://web.stanford.edu/~boyd/vmls/).
- Attn: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), phần scaled dot-product attention.
- Học tiếp ở phụ lục: [Khoảng cách và số chiều](../phu-luc/khoang-cach-va-so-chieu.md).

---

Bài trước: [Ngày 01: Vector và không gian vector](ngay-01-vector.md) · Bài sau: [Ngày 03: Ma trận và phép biến đổi tuyến tính](ngay-03-ma-tran-bien-doi-tuyen-tinh.md)
