# Phụ lục: Khoảng cách, độ tương tự và số chiều

> **Học xong bài này bạn làm được:** chọn độ đo hợp với kiểu dữ liệu, tính khoảng cách Mahalanobis, giải thích vì sao khoảng cách mất tác dụng khi số chiều lớn, dùng phép chiếu ngẫu nhiên để giảm chiều.
>
> **Cần học trước:** [Ngày 02](../tuan-1-dai-so-tuyen-tinh/ngay-02-tich-vo-huong-chuan.md) (chuẩn, cosine), [Ngày 06](../tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md) (xác định dương), [Ngày 19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md) (hiệp phương sai).

## 1. Trực giác

k-NN, k-means và DBSCAN đều hỏi cùng một câu: hai đối tượng có gần nhau không? Đổi định nghĩa "gần" thì kết quả đổi theo, dù thuật toán giữ nguyên.

![Ba mặt cầu đơn vị trong 3D: bát diện với p bằng 1, quả cầu với p bằng 2, khối lập phương với p bằng vô cùng](../figures/phu-luc/khoang-cach-qua-cau-3d.png)

Mỗi hình gồm các điểm cách gốc đúng 1 đơn vị. Cùng con số 1 nhưng ba hình khác hẳn nhau.

## 2. Khái niệm

### 2.1. Metric

Hàm $d$ là một **metric** nếu với mọi $\mathbf{x}, \mathbf{y}, \mathbf{z}$:

1. $d(\mathbf{x}, \mathbf{y}) \ge 0$, và bằng 0 khi và chỉ khi $\mathbf{x} = \mathbf{y}$.
2. $d(\mathbf{x}, \mathbf{y}) = d(\mathbf{y}, \mathbf{x})$.
3. $d(\mathbf{x}, \mathbf{z}) \le d(\mathbf{x}, \mathbf{y}) + d(\mathbf{y}, \mathbf{z})$ (bất đẳng thức tam giác).

Tính chất 3 cho phép cây tìm kiếm như ball tree bỏ qua cả một vùng mà không cần tính từng điểm.

### 2.2. Họ Minkowski

```math
d_p(\mathbf{x}, \mathbf{y}) = \left(\sum_{i=1}^{d} \lvert x_i - y_i \rvert^p\right)^{1/p}, \qquad p \ge 1
```

$p = 1$ là Manhattan, $p = 2$ là Euclid, $p \to \infty$ cho $\max_i \lvert x_i - y_i \rvert$. Với $p \lt 1$ đây không còn là metric (Bài 2).

### 2.3. Chọn độ đo theo kiểu dữ liệu

| Dữ liệu | Độ đo | Công thức | Metric? |
|---|---|---|---|
| Số, cùng thang đo | Euclid, Manhattan | $d_2$, $d_1$ | Có |
| Số, có tương quan | Mahalanobis | mục 2.4 | Có |
| Văn bản, embedding | Khoảng cách cosine | $1 - \cos\theta$ | Không |
| Tập hợp, giỏ hàng | Khoảng cách Jaccard | $1 - \lvert A \cap B \rvert / \lvert A \cup B \rvert$ | Có |
| Chuỗi cùng độ dài, mã nhị phân | Hamming | số vị trí khác nhau | Có |

Với vector đã chuẩn hoá về độ dài 1:

```math
\lVert \mathbf{x} - \mathbf{y} \rVert^2 = \lVert \mathbf{x} \rVert^2 + \lVert \mathbf{y} \rVert^2 - 2\mathbf{x}^\top\mathbf{y} = 2(1 - \cos\theta)
```

Vì vậy, xếp hạng theo cosine và xếp hạng theo Euclid trên vector đã chuẩn hoá cho cùng thứ tự.

### 2.4. Mahalanobis

Với $\boldsymbol{\Sigma}$ xác định dương:

```math
d_M(\mathbf{x}, \boldsymbol{\mu}) = \sqrt{(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})}
```

Viết $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ thì $d_M = \lVert \mathbf{L}^{-1}(\mathbf{x} - \boldsymbol{\mu}) \rVert$. Nói cách khác, Mahalanobis là Euclid sau khi **làm trắng** dữ liệu (khử tương quan, đưa mọi phương sai về 1).

![Hai điểm A và B cách tâm bằng nhau theo Euclid, nhưng theo Mahalanobis điểm B nằm ngược hướng tương quan nên xa gấp 3 lần](../figures/phu-luc/khoang-cach-mahalanobis.png)

Nếu dữ liệu là Gauss $d$ chiều với $\boldsymbol{\mu}, \boldsymbol{\Sigma}$ đã biết thì $d_M^2$ có phân phối $\chi^2_d$. Đây là cách đặt ngưỡng ngoại lai nhiều chiều.

### 2.5. Lời nguyền số chiều

Lấy $\mathbf{x}, \mathbf{y}$ có toạ độ độc lập, đều trên $[0, 1]$. Mỗi số hạng $(x_i - y_i)^2$ có kỳ vọng $1/6$ và phương sai $7/180$. Tổng $d$ số hạng độc lập:

```math
\frac{\text{sd}(D^2)}{\mathbb{E}[D^2]} = \frac{\sqrt{7d/180}}{d/6} \approx \frac{1.18}{\sqrt{d}} \longrightarrow 0
```

Khoảng cách dồn quanh một giá trị, nên "gần nhất" và "xa nhất" không còn khác nhau nhiều.

![Bên trái: phân phối khoảng cách hẹp dần khi số chiều tăng từ 2 lên 1000. Bên phải: tỉ số gần nhất trên xa nhất tăng dần về 1](../figures/phu-luc/khoang-cach-so-chieu.png)

Kết luận này cần giả định các chiều đóng góp nhiễu gần độc lập. Dữ liệu thật thường nằm gần một mặt có số chiều nhỏ hơn nhiều, nên k-NN vẫn có thể dùng tốt trên embedding hàng trăm chiều.

### 2.6. Phép chiếu ngẫu nhiên

**Bổ đề Johnson–Lindenstrauss.** Cho $n$ điểm và $0 \lt \epsilon \lt 1$. Nếu

```math
k \ge \frac{4 \ln n}{\epsilon^2/2 - \epsilon^3/3}
```

thì tồn tại ánh xạ $f$ xuống $k$ chiều sao cho với mọi cặp điểm:

```math
(1 - \epsilon)\lVert \mathbf{x} - \mathbf{y} \rVert^2 \le \lVert f(\mathbf{x}) - f(\mathbf{y}) \rVert^2 \le (1 + \epsilon)\lVert \mathbf{x} - \mathbf{y} \rVert^2
```

Cách dựng: $f(\mathbf{x}) = \mathbf{R}\mathbf{x}/\sqrt{k}$ với các phần tử của $\mathbf{R}$ độc lập, $\mathcal{N}(0, 1)$. Điều bất ngờ là $k$ **không phụ thuộc số chiều gốc**.

## 3. Ví dụ tính tay

**Ví dụ 1.** $\mathbf{x} = (1, 2, 3)$, $\mathbf{y} = (4, 0, 3)$. Hiệu là $(-3, 2, 0)$, nên $d_1 = 5$, $d_2 = \sqrt{13} \approx 3.606$, $d_\infty = 3$.

**Ví dụ 2.** Giỏ A gồm sữa, bánh, trứng. Giỏ B gồm sữa, bánh, bia, tã. Giao có 2 món, hợp có 5 món: độ tương tự Jaccard $2/5 = 0.4$, khoảng cách $0.6$.

**Ví dụ 3.** Hai phương sai bằng 1, tương quan 0.8, tâm ở gốc. Ma trận nghịch đảo có đường chéo $1/0.36$ và ngoài đường chéo $-0.8/0.36$.

- A $= (1.5, 1.5)$: $d_M^2 = 2.25(2 - 1.6)/0.36 = 2.5$, $d_M \approx 1.581$.
- B $= (1.5, -1.5)$: $d_M^2 = 2.25(2 + 1.6)/0.36 = 22.5$, $d_M \approx 4.743$, gấp 3 lần A.

## 4. Ứng dụng trong ML và Data Mining

- **Tiền xử lý.** Euclid bị cột có thang lớn chi phối, nên cần chuẩn hoá trước. Xem [phụ lục biến đổi dữ liệu](bien-doi-du-lieu-va-phan-phoi.md).
- **Giỏ hàng.** Hai khách cùng *không mua* một món thì gần như không nói lên điều gì. Jaccard bỏ qua các cặp 0–0, còn Hamming thì tính chúng là giống nhau.
- **Ngoại lai.** Mahalanobis bắt được điểm có từng cột bình thường nhưng tổ hợp bất thường, như điểm B.
- **Nhiều chiều.** Giảm chiều bằng [PCA](../tuan-1-dai-so-tuyen-tinh/ngay-07-svd-pca.md) hoặc chọn đặc trưng trước khi phân cụm. Chiếu ngẫu nhiên nhanh hơn PCA vì không nhìn dữ liệu.

Các bước tiền xử lý tương ứng nằm trong [ghi chú môn Data Mining](https://github.com/Heavenly-Secrets-Sect/CS2207).

## 5. Code NumPy

```python
import numpy as np

x, y = np.array([1., 2, 3]), np.array([4., 0, 3])
print("L1, L2, Linf:", *(round(float(np.linalg.norm(x - y, p)), 3) for p in (1, 2, np.inf)))
A, B = {"sữa", "bánh", "trứng"}, {"sữa", "bánh", "bia", "tã"}
print("Jaccard:", len(A & B) / len(A | B))

L = np.linalg.cholesky(np.array([[1, 0.8], [0.8, 1]]))
for name, p in (("A", [1.5, 1.5]), ("B", [1.5, -1.5])):
    print("Mahalanobis", name, round(float(np.linalg.norm(np.linalg.solve(L, p))), 3))

rng = np.random.default_rng(0)
for d in (2, 20, 1000):
    D2 = ((rng.random((20000, d)) - rng.random((20000, d))) ** 2).sum(1)
    print(f"d={d}: sd/mean = {D2.std() / D2.mean():.3f}, công thức {np.sqrt(7 / 5 / d):.3f}")

# Chiếu 200 điểm từ 5000 xuống 500 chiều
X = rng.normal(size=(200, 5000))
Z = X @ rng.normal(size=(5000, 500)) / np.sqrt(500)
def sq(M):
    s = (M**2).sum(1)
    return (s[:, None] + s - 2 * M @ M.T)[np.triu_indices(len(M), 1)]
r = sq(Z) / sq(X)
print(f"tỉ số bình phương khoảng cách: {r.min():.2f} đến {r.max():.2f}")
```

```text
L1, L2, Linf: 5.0 3.606 3.0
Jaccard: 0.4
Mahalanobis A 1.581
Mahalanobis B 4.743
d=2: sd/mean = 0.832, công thức 0.837
d=20: sd/mean = 0.263, công thức 0.265
d=1000: sd/mean = 0.037, công thức 0.037
tỉ số bình phương khoảng cách: 0.76 đến 1.28
```

## 6. Lỗi thường gặp

- Dùng Euclid khi các cột khác đơn vị: cột có số lớn quyết định tất cả.
- Mã hoá nhãn thành 1, 2, 3 rồi tính khoảng cách: vô tình nói rằng nhãn 1 gần nhãn 2 hơn nhãn 3.
- Đưa khoảng cách cosine vào cấu trúc chỉ đúng với metric. Hãy chuẩn hoá vector rồi dùng Euclid.
- Ước lượng $\boldsymbol{\Sigma}$ khi số mẫu không lớn hơn số chiều: ma trận suy biến, không nghịch đảo được.
- Tính $\boldsymbol{\Sigma}$ từ dữ liệu có ngoại lai: chính ngoại lai làm elip phình ra và tự che mình.

## 7. Bài tập

**Bài 1.** Tính khoảng cách Hamming giữa 10110 và 11100.

<details>
<summary>Lời giải</summary>

Khác nhau ở vị trí 2 và 4, nên khoảng cách là 2.

</details>

**Bài 2.** Với $p = 0.5$, dùng ba điểm $(1, 0)$, $(0, 0)$, $(0, 1)$ để chỉ ra bất đẳng thức tam giác sai.

<details>
<summary>Lời giải</summary>

Đi qua gốc: $1 + 1 = 2$. Đi thẳng: $(1^{0.5} + 1^{0.5})^2 = 4 \gt 2$. Đường thẳng lại dài hơn đường vòng, nên không phải metric.

</details>

**Bài 3.** Chỉ ra khoảng cách cosine vi phạm bất đẳng thức tam giác với ba vector ở góc 0°, 45°, 90°.

<details>
<summary>Lời giải</summary>

Từ 0° tới 90°: $1 - 0 = 1$. Đi qua 45°: $2(1 - 0.7071) \approx 0.586 \lt 1$.

</details>

**Bài 4.** Cần bao nhiêu chiều để giữ khoảng cách bình phương của 1000 điểm trong sai số 20%? Nếu có 1 triệu điểm thì sao?

<details>
<summary>Lời giải</summary>

Mẫu số: $0.02 - 0.00267 = 0.01733$. Với $n = 1000$: $4 \times 6.908/0.01733 \approx 1594.1$, lấy 1595. Với $n = 10^6$, $\ln n$ gấp đôi nên cần khoảng 3189. Đây là chặn đủ, thực tế thường cần ít hơn.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| Minkowski | $(\sum_i \lvert x_i - y_i \rvert^p)^{1/p}$ | $p \ge 1$ |
| Cosine và Euclid | $\lVert \mathbf{x} - \mathbf{y} \rVert^2 = 2(1 - \cos\theta)$ | hai vector độ dài 1 |
| Jaccard | $1 - \lvert A \cap B \rvert/\lvert A \cup B \rvert$ | $A \cup B$ khác rỗng |
| Mahalanobis | $\lVert \mathbf{L}^{-1}(\mathbf{x} - \boldsymbol{\mu}) \rVert$ | $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ xác định dương |
| Độ tập trung | $\approx 1.18/\sqrt{d}$ | toạ độ độc lập, đều |

## 9. Đọc thêm

- [Beyer99](https://doi.org/10.1007/3-540-49257-7_15): khi nào "láng giềng gần nhất" còn ý nghĩa.
- [DG03](https://doi.org/10.1002/rsa.10073): chứng minh sơ cấp của bổ đề Johnson–Lindenstrauss.
- [MML](https://mml-book.github.io/), chương 3: tích trong, độ dài, khoảng cách.

---

[Lộ trình](../lo-trinh.md) · [Bảng công thức](bang-cong-thuc.md) · Liên quan: [Kernel và SVM](kernel-doi-ngau-svm.md), [EM và mô hình trộn](em-mo-hinh-tron.md)
