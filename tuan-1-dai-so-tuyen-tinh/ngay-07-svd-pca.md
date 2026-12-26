# Ngày 07: SVD và PCA

> **Học xong bạn làm được:** đọc một ma trận bất kỳ qua SVD, xấp xỉ nó bằng ma trận hạng thấp, tự cài PCA và giải thích từng bước.
>
> **Cần học trước:** [Ngày 05](ngay-05-hinh-chieu-binh-phuong-toi-thieu.md), [Ngày 06](ngay-06-tri-rieng-vector-rieng.md).

## 1. Trực giác

Trị riêng chỉ dành cho ma trận vuông, và không phải ma trận vuông nào cũng chéo hoá đẹp. Dữ liệu $\mathbf{X}$ lại thường là ma trận chữ nhật. **SVD** (singular value decomposition, phân rã giá trị kỳ dị) dùng được cho **mọi** ma trận, và nói một điều đơn giản: mọi biến đổi tuyến tính đều là xoay, co giãn theo trục, rồi xoay ("xoay" ở đây có thể kèm lật).

![Hình tròn đơn vị lần lượt qua ba bước xoay, co giãn, xoay và trở thành elip nghiêng](../figures/tuan-1/ngay-07-svd-xoay-co-gian.png)

Hình tròn biến thành elip. Các bán trục của elip cho biết ma trận kéo mạnh nhất theo hướng nào và mạnh bao nhiêu. Hướng nào bị kéo rất yếu thì có thể bỏ. Đó là ý tưởng chung của nén ảnh, giảm chiều và LoRA.

## 2. Khái niệm

### Phân rã SVD

Mọi $\mathbf{A} \in \mathbb{R}^{m \times d}$ đều viết được thành

```math
\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top
```

- $\mathbf{U} \in \mathbb{R}^{m \times m}$ trực giao, các cột $\mathbf{u}_ i$ là **vector kỳ dị trái**.
- $\mathbf{V} \in \mathbb{R}^{d \times d}$ trực giao, các cột $\mathbf{v}_ i$ là **vector kỳ dị phải**.
- $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times d}$ chỉ khác 0 trên đường chéo, chứa các **giá trị kỳ dị** (singular value) $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$.

Trong bài này $\boldsymbol{\Sigma}$ là ma trận giá trị kỳ dị. Để tránh nhầm, ma trận hiệp phương sai sẽ được viết là $\mathbf{C}$.

Viết theo từng cột: $\mathbf{A}\mathbf{v}_ i = \sigma_i\mathbf{u}_ i$ với $i \le \min(m, d)$. Số giá trị kỳ dị dương bằng đúng hạng $r$ của $\mathbf{A}$. Bỏ các phần bằng 0, ta có dạng tổng của các ma trận hạng 1:

```math
\mathbf{A} = \sum_{i=1}^{r} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top
```

### Liên hệ với trị riêng

```math
\mathbf{A}^\top\mathbf{A} = \mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma})\mathbf{V}^\top
```

Đây là phân rã phổ của ma trận đối xứng $\mathbf{A}^\top\mathbf{A}$. Vậy $\mathbf{v}_ i$ là vector riêng của $\mathbf{A}^\top\mathbf{A}$, và $\sigma_i^2$ là trị riêng tương ứng. Cách tính tay: tìm $\mathbf{v}_ i$, $\sigma_i$ từ $\mathbf{A}^\top\mathbf{A}$, rồi $\mathbf{u}_ i = \mathbf{A}\mathbf{v}_ i/\sigma_i$ khi $\sigma_i \gt 0$.

SVD cũng hoàn chỉnh các khái niệm cũ:

- Mức kéo dài lớn nhất: $\lVert\mathbf{A}\rVert_2 = \sigma_1$.
- Số điều kiện của ma trận có $d$ cột độc lập (gồm cả ma trận khả nghịch cỡ $d$): $\kappa(\mathbf{A}) = \sigma_1/\sigma_d$.
- **Giả nghịch đảo** (pseudoinverse) $\mathbf{A}^{+} = \sum_{i=1}^{r} \sigma_i^{-1}\mathbf{v}_ i\mathbf{u}_ i^\top$. Trong bình phương tối thiểu, $\mathbf{X}^{+}\mathbf{y}$ là nghiệm có chuẩn nhỏ nhất, kể cả khi $\mathbf{X}$ thiếu hạng.

### Xấp xỉ hạng thấp và định lý Eckart–Young

Giữ $k$ số hạng đầu, với $k \lt r$:

```math
\mathbf{A}_k = \sum_{i=1}^{k} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top
```

Đo sai số bằng **chuẩn Frobenius** $\lVert\mathbf{A}\rVert_F = \sqrt{\sum_{i,j} A_{ij}^2} = \sqrt{\sum_i \sigma_i^2}$. **Định lý Eckart–Young**: trong mọi ma trận $\mathbf{B}$ có hạng không quá $k$, $\mathbf{A}_ k$ gần $\mathbf{A}$ nhất, và

```math
\min_{\mathrm{rank}(\mathbf{B}) \le k} \lVert\mathbf{A} - \mathbf{B}\rVert_F = \lVert\mathbf{A} - \mathbf{A}_k\rVert_F = \sqrt{\sigma_{k+1}^2 + \dots + \sigma_r^2}
```

Theo chuẩn $\lVert\cdot\rVert_2$, $\mathbf{A}_ k$ cũng tối ưu và sai số là $\sigma_{k+1}$. Như vậy cắt SVD là cách nén hạng thấp tốt nhất theo hai chuẩn này.

![Ảnh tự sinh khôi phục với hạng 1, 5, 20 và ảnh gốc; hạng 20 dùng 31% số lượng số mà sai số còn 7.8%](../figures/tuan-1/ngay-07-nen-anh.png)

Lưu ảnh cỡ $m \times d$ ở hạng $k$ chỉ cần $k(m + d + 1)$ số thay vì $md$. Có lợi hay không tuỳ thuộc giá trị kỳ dị giảm nhanh đến đâu.

![Giá trị kỳ dị của ảnh giảm nhanh ở các chỉ số đầu, sai số còn lại giảm theo số thành phần giữ lại](../figures/tuan-1/ngay-07-pho-gia-tri-ky-di.png)

### PCA

**PCA** (principal component analysis, phân tích thành phần chính) tìm hướng mà dữ liệu trải rộng nhất. Cho $\mathbf{X} \in \mathbb{R}^{n \times d}$, mẫu theo hàng. Gọi $\bar{\mathbf{x}} \in \mathbb{R}^d$ là vector trung bình từng cột. **Dữ liệu đã trừ trung bình** và ma trận hiệp phương sai mẫu là

```math
\mathbf{X}_c = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top, \qquad \mathbf{C} = \frac{1}{n-1}\mathbf{X}_c^\top\mathbf{X}_c \in \mathbb{R}^{d \times d}
```

Chiếu dữ liệu lên hướng $\mathbf{v}$ dài 1 được $n$ số trong $\mathbf{X}_ c\mathbf{v}$. Phương sai của chúng là

```math
\frac{1}{n-1}\lVert\mathbf{X}_c\mathbf{v}\rVert_2^2 = \mathbf{v}^\top\mathbf{C}\mathbf{v}
```

Theo Bài 5 Ngày 06, giá trị lớn nhất là trị riêng lớn nhất của $\mathbf{C}$, đạt tại vector riêng tương ứng. Các hướng tiếp theo là các vector riêng còn lại, vuông góc với những hướng trước.

**PCA qua SVD.** Lấy SVD rút gọn $\mathbf{X}_ c = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. Khi đó:

- Hướng chính là các cột của $\mathbf{V}$.
- Phương sai theo hướng $i$ là $\lambda_i = \sigma_i^2/(n-1)$.
- Toạ độ mới (score) khi giữ $k$ hướng: $\mathbf{Z} = \mathbf{X}_ c\mathbf{V}_ k \in \mathbb{R}^{n \times k}$, với $\mathbf{V}_ k$ là $k$ cột đầu của $\mathbf{V}$.
- Khôi phục gần đúng: $\hat{\mathbf{X}} = \mathbf{Z}\mathbf{V}_ k^\top + \mathbf{1}\bar{\mathbf{x}}^\top$.
- Tỉ lệ phương sai giữ lại: $\sum_{i \le k}\sigma_i^2 / \sum_i \sigma_i^2$.

Không cần lập $\mathbf{C}$, nên tránh được việc bình phương số điều kiện. Eckart–Young cho góc nhìn thứ hai: **hướng giữ phương sai lớn nhất cũng là hướng có sai số khôi phục nhỏ nhất**.

![Dữ liệu mô phỏng hai chiều với hướng PC1, PC2 và hình chiếu vuông góc của từng điểm lên PC1](../figures/tuan-1/ngay-07-pca.png)

```mermaid
flowchart LR
  A["Tập huấn luyện X<br/>n × d"]:::data --> B["Trừ trung bình<br/>chia độ lệch chuẩn nếu khác đơn vị"]:::step
  B --> C["SVD"]:::step
  C --> D["Chọn k theo<br/>tỉ lệ phương sai hoặc validation"]:::pick
  D --> E["Z = dữ liệu nhân k hướng đầu<br/>n × k"]:::data
  E --> F["Mô hình phía sau"]:::out
  G["Tập kiểm tra"]:::data -. "dùng lại trung bình, độ lệch chuẩn<br/>và hướng của tập huấn luyện" .-> E
  classDef data fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef step fill:#00b894,color:#191919,stroke:#00705a
  classDef pick fill:#f2a600,color:#191919,stroke:#9a6900
  classDef out fill:#f47230,color:#191919,stroke:#b8480f
```

## 3. Ví dụ tính tay

### SVD của ma trận cỡ 2

```math
\mathbf{A} = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}, \qquad
\mathbf{A}^\top\mathbf{A} = \begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}
```

**Giá trị kỳ dị.** Trị riêng của $\mathbf{A}^\top\mathbf{A}$ là $25 \pm 20$, tức 45 và 5. Vậy $\sigma_1 = 3\sqrt{5} \approx 6.708$ và $\sigma_2 = \sqrt{5} \approx 2.236$. Kiểm tra: $\sigma_1\sigma_2 = 15 = \lvert\det\mathbf{A}\rvert$.

**Vector phải.** $\mathbf{v}_ 1 = (1, 1)^\top/\sqrt{2}$, $\mathbf{v}_ 2 = (-1, 1)^\top/\sqrt{2}$.

**Vector trái.** $\mathbf{A}\mathbf{v}_ 1 = (3, 9)^\top/\sqrt{2}$, chia cho $3\sqrt{5}$ được $\mathbf{u}_ 1 = (1, 3)^\top/\sqrt{10}$. $\mathbf{A}\mathbf{v}_ 2 = (-3, 1)^\top/\sqrt{2}$, chia cho $\sqrt{5}$ được $\mathbf{u}_ 2 = (-3, 1)^\top/\sqrt{10}$.

**Xấp xỉ hạng 1.**

```math
\mathbf{A}_1 = \sigma_1\mathbf{u}_1\mathbf{v}_1^\top = \begin{bmatrix} 1.5 & 1.5 \\ 4.5 & 4.5 \end{bmatrix}, \qquad
\mathbf{A} - \mathbf{A}_1 = \begin{bmatrix} 1.5 & -1.5 \\ -0.5 & 0.5 \end{bmatrix}
```

Sai số Frobenius: $\sqrt{2.25 + 2.25 + 0.25 + 0.25} = \sqrt{5} = \sigma_2$, đúng như định lý.

### PCA trên 4 điểm

Dữ liệu: $(5, 4)$, $(4, 5)$, $(2, 1)$, $(1, 2)$. Trung bình là $(3, 3)$. Sau khi trừ:

```math
\mathbf{X}_c = \begin{bmatrix} 2 & 1 \\ 1 & 2 \\ -1 & -2 \\ -2 & -1 \end{bmatrix}, \qquad
\mathbf{X}_c^\top\mathbf{X}_c = \begin{bmatrix} 10 & 8 \\ 8 & 10 \end{bmatrix}
```

Trị riêng là 18 và 2, vector riêng đầu là $(1, 1)^\top/\sqrt{2}$. Chia cho $n - 1 = 3$: phương sai theo PC1 là 6, theo PC2 là $2/3$. PC1 giữ $18/20 = 0.9$, tức 90% phương sai. Toạ độ trên PC1 lần lượt là $3/\sqrt{2}$, $3/\sqrt{2}$, $-3/\sqrt{2}$, $-3/\sqrt{2}$.

## 4. Ứng dụng trong ML

**Giảm chiều.** Đưa $\mathbf{Z}$ thay cho $\mathbf{X}$ vào mô hình sau, hoặc lấy $k = 2$ để vẽ dữ liệu. PCA không nhìn nhãn: hướng có phương sai lớn chưa chắc hữu ích cho phân loại.

**Nén và khử nhiễu.** Giữ các $\sigma_i$ lớn, bỏ phần đuôi.

**LoRA** (low-rank adaptation). Khi tinh chỉnh mô hình lớn, giữ nguyên trọng số $\mathbf{W} \in \mathbb{R}^{m \times d}$ và chỉ học phần thay đổi hạng thấp:

```math
\mathbf{W}' = \mathbf{W} + \mathbf{B}\mathbf{A}, \qquad \mathbf{B} \in \mathbb{R}^{m \times r},\ \mathbf{A} \in \mathbb{R}^{r \times d}
```

(bỏ qua hệ số tỉ lệ). Hạng của phần thay đổi không quá $r$, số tham số học giảm từ $md$ xuống $r(m + d)$. Với $m = d = 4096$, $r = 8$: từ 16 777 216 xuống 65 536, ít hơn 256 lần. LoRA học $\mathbf{A}, \mathbf{B}$ bằng gradient, **không** tính SVD; hai bên chỉ chung ý tưởng hạng thấp.

## 5. Code NumPy

```python
import numpy as np

A = np.array([[3., 0.], [4., 5.]])
U, s, Vt = np.linalg.svd(A)
print("sigma:", s.round(4))
A1 = s[0] * np.outer(U[:, 0], Vt[0])
print("A1 =", A1.round(4).tolist())
print("sai số Frobenius: %.4f" % np.linalg.norm(A - A1))

def pca(X, k):
    mu = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k].T, s**2 / (len(X) - 1)

X = np.array([[5., 4.], [4., 5.], [2., 1.], [1., 2.]])
mu, V1, var = pca(X, 1)
print("phương sai:", var.round(4), " tỉ lệ:", (var / var.sum()).round(2))
print("hướng PC1 (bỏ dấu):", np.abs(V1[:, 0]).round(4))

# Dữ liệu mô phỏng: 200 điểm trong 10 chiều, thực chất gần một mặt phẳng 2 chiều
rng = np.random.default_rng(0)
Y = rng.normal(size=(200, 2)) @ rng.normal(size=(2, 10)) + 0.05 * rng.normal(size=(200, 10))
mu, V, var = pca(Y, 2)
print("2 hướng đầu giữ %.1f%% phương sai" % (100 * var[:2].sum() / var.sum()))
Z = (Y - mu) @ V
Y_hat = Z @ V.T + mu
loi = ((Y - Y_hat) ** 2).sum() / (len(Y) - 1)
print("cỡ Z:", Z.shape, " lỗi khôi phục = phương sai bị bỏ:", np.isclose(loi, var[2:].sum()))

# Qua hiệp phương sai cũng ra cùng kết quả
lam = np.linalg.eigvalsh(np.cov(Y, rowvar=False))[::-1]
print("khớp với trị riêng của C:", np.allclose(lam, var))
```

```text
sigma: [6.7082 2.2361]
A1 = [[1.5, 1.5], [4.5, 4.5]]
sai số Frobenius: 2.2361
phương sai: [6.     0.6667]  tỉ lệ: [0.9 0.1]
hướng PC1 (bỏ dấu): [0.7071 0.7071]
2 hướng đầu giữ 99.9% phương sai
cỡ Z: (200, 2)  lỗi khôi phục = phương sai bị bỏ: True
khớp với trị riêng của C: True
```

## 6. Lỗi thường gặp

- **Quên trừ trung bình.** Hướng đầu tiên khi đó thường chỉ vào trung bình của dữ liệu thay vì hướng biến thiên.
- **Không xử lý đơn vị đo.** Đặc trưng có số lớn chiếm hết phương sai. Nếu các đơn vị khác nhau, thường chia thêm cho độ lệch chuẩn.
- **Nhầm `Vt` với `V`.** NumPy trả về $\mathbf{V}^\top$; hướng chính nằm ở các **hàng** của `Vt`.
- **Nhầm** $\sigma_i$ **với phương sai.** Phải bình phương rồi chia cho $n - 1$.
- **Fit PCA trên cả tập kiểm tra.** Đây là rò rỉ dữ liệu. Chỉ tính trung bình và hướng trên tập huấn luyện.
- **Hoảng khi thành phần đổi dấu.** $\mathbf{u}_ i$ và $\mathbf{v}_ i$ có thể cùng đổi dấu, kết quả vẫn đúng.
- **Coi giá trị kỳ dị là trị riêng.** Chúng trùng nhau khi ma trận đối xứng nửa xác định dương, còn nói chung thì khác.

## 7. Bài tập

**Bài 1.** Tìm giá trị kỳ dị của ma trận đường chéo có đường chéo $(3, -2)$. Trị riêng của nó là gì?

<details>
<summary>Lời giải</summary>

$\mathbf{A}^\top\mathbf{A}$ có đường chéo $(9, 4)$, nên $\sigma_1 = 3$, $\sigma_2 = 2$. Trị riêng là 3 và $-2$. Giá trị kỳ dị không bao giờ âm; dấu trừ được chuyển vào $\mathbf{u}_ 2$ hoặc $\mathbf{v}_ 2$.

</details>

**Bài 2.** Một ma trận có giá trị kỳ dị 10, 5, 1, 1. Xấp xỉ hạng 2 có sai số Frobenius tương đối bao nhiêu?

<details>
<summary>Lời giải</summary>

Tổng bình phương $100 + 25 + 1 + 1 = 127$. Phần bỏ đi: 2. Sai số tương đối $\sqrt{2/127} \approx 0.125$, tức khoảng 12.5%.

</details>

**Bài 3.** Ảnh xám cỡ $1000 \times 800$. Lưu SVD hạng $k$ có lợi hơn lưu ảnh gốc khi nào (tính theo số lượng số)?

<details>
<summary>Lời giải</summary>

Cần $k(1000 + 800 + 1) \lt 800000$, tức $k \lt 444.2$. Vậy $k \le 444$.

</details>

**Bài 4.** PCA trên $n = 101$ mẫu cho giá trị kỳ dị của $\mathbf{X}_ c$ là 20, 10, 5. Tính phương sai theo từng hướng. Cần bao nhiêu hướng để giữ ít nhất 90% phương sai?

<details>
<summary>Lời giải</summary>

Chia bình phương cho 100: phương sai 4; 1; 0.25. Tổng 5.25. Một hướng giữ $4/5.25 \approx 0.762$. Hai hướng giữ $5/5.25 \approx 0.952$. Cần 2 hướng.

</details>

**Bài 5.** Dùng SVD rút gọn $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ với $\mathrm{rank}(\mathbf{X}) = d$, chứng minh nghiệm ridge ở Ngày 05 là

```math
\hat{\mathbf{w}}_\lambda = \sum_{i=1}^{d} \frac{\sigma_i}{\sigma_i^2 + \lambda}\,(\mathbf{u}_i^\top\mathbf{y})\,\mathbf{v}_i
```

Ridge tác động mạnh nhất lên hướng nào?

<details>
<summary>Lời giải</summary>

$\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I} = \mathbf{V}(\boldsymbol{\Sigma}^2 + \lambda\mathbf{I})\mathbf{V}^\top$, nên nghịch đảo của nó là $\mathbf{V}(\boldsymbol{\Sigma}^2 + \lambda\mathbf{I})^{-1}\mathbf{V}^\top$. Nhân với $\mathbf{X}^\top\mathbf{y} = \mathbf{V}\boldsymbol{\Sigma}\mathbf{U}^\top\mathbf{y}$ và dùng $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$:

$\displaystyle \hat{\mathbf{w}}_ \lambda = \mathbf{V}(\boldsymbol{\Sigma}^2 + \lambda\mathbf{I})^{-1}\boldsymbol{\Sigma}\mathbf{U}^\top\mathbf{y}$

Viết theo từng cột là công thức cần chứng minh. So với bình phương tối thiểu (hệ số $1/\sigma_i$), ridge nhân thêm $\sigma_i^2/(\sigma_i^2 + \lambda)$. Hệ số này gần 1 khi $\sigma_i$ lớn và gần 0 khi $\sigma_i$ nhỏ. Ridge ép mạnh nhất các hướng mà dữ liệu ít biến thiên, đúng nơi trọng số kém ổn định.

</details>

## 8. Tóm tắt

| Ý | Công thức |
|---|---|
| SVD, mọi ma trận | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i \le r}\sigma_i\mathbf{u}_ i\mathbf{v}_ i^\top$ |
| Liên hệ trị riêng | $\sigma_i^2$ là trị riêng của $\mathbf{A}^\top\mathbf{A}$ |
| Eckart–Young | sai số Frobenius hạng $k$: $\sqrt{\sum_{i \gt k}\sigma_i^2}$ |
| Hiệp phương sai mẫu | $\mathbf{C} = \mathbf{X}_ c^\top\mathbf{X}_ c/(n-1)$ |
| Phương sai theo hướng $i$ | $\lambda_i = \sigma_i^2/(n-1)$, với $\sigma_i$ của $\mathbf{X}_ c$ |
| Giảm chiều và khôi phục | $\mathbf{Z} = \mathbf{X}_ c\mathbf{V}_ k$, $\hat{\mathbf{X}} = \mathbf{Z}\mathbf{V}_ k^\top + \mathbf{1}\bar{\mathbf{x}}^\top$ |

## 9. Đọc thêm

- MML, chương 4 (SVD) và chương 10 (PCA): [Mathematics for Machine Learning](https://mml-book.github.io/).
- 18.065: [MIT 18.065 Matrix Methods in Data Analysis](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/), phần SVD và Eckart–Young.
- CS229: [Stanford CS229](https://cs229.stanford.edu/), phần PCA.
- LoRA: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Học tiếp ở phụ lục: [Ổn định số](../phu-luc/on-dinh-so.md).

---

Bài trước: [Ngày 06: Trị riêng, vector riêng và chéo hoá](ngay-06-tri-rieng-vector-rieng.md) · Bài sau: [Ngày 08: Hàm số, giới hạn, liên tục và đạo hàm](../tuan-2-giai-tich/ngay-08-ham-so-gioi-han-dao-ham.md)
