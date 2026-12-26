# Phụ lục: Ổn định số

> **Học xong bài này bạn làm được:** giải thích vì sao code đúng công thức vẫn ra NaN, viết softmax và log-likelihood không tràn số, chọn QR, Cholesky hay giả nghịch đảo thay cho nghịch đảo.
>
> **Cần học trước:** [Ngày 04](../tuan-1-dai-so-tuyen-tinh/ngay-04-he-phuong-trinh-hang.md) (số điều kiện), [Ngày 05](../tuan-1-dai-so-tuyen-tinh/ngay-05-hinh-chieu-binh-phuong-toi-thieu.md) (QR), [Ngày 07](../tuan-1-dai-so-tuyen-tinh/ngay-07-svd-pca.md) (SVD), [Ngày 21](../tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md) (softmax).

## 1. Trực giác

Máy tính chỉ lưu được hữu hạn số thực, giống cây thước có vạch: gần 0 vạch rất dày, càng xa vạch càng thưa. Mọi kết quả bị làm tròn về vạch gần nhất.

![Bên trái: khoảng cách giữa hai số liền nhau tăng theo độ lớn, float16 thưa nhất. Bên phải: sai số đạo hàm số giảm rồi tăng lại khi bước h quá nhỏ](../figures/phu-luc/on-dinh-so-dau-phay-dong.png)

Hình phải cho thấy hệ quả: giảm $h$ mãi không làm đạo hàm số chính xác hơn. Với float64, sai phân tiến tốt nhất quanh $h \approx 10^{-8}$, sai phân trung tâm quanh $10^{-5}$.

## 2. Khái niệm

### 2.1. Số dấu phẩy động

Trong khoảng biểu diễn bình thường, số được lưu thoả:

```math
\mathrm{fl}(x) = x(1 + \delta), \qquad \lvert \delta \rvert \le \epsilon/2
```

| Kiểu | $\epsilon$ (epsilon máy) | Số lớn nhất | $e^x$ tràn khi |
|---|---|---|---|
| float16 | $9.8 \times 10^{-4}$ | 65504 | $x \gt 11.09$ |
| float32 | $1.2 \times 10^{-7}$ | $3.4 \times 10^{38}$ | $x \gt 88.72$ |
| float64 | $2.2 \times 10^{-16}$ | $1.8 \times 10^{308}$ | $x \gt 709.78$ |

### 2.2. Ba kiểu hỏng

- **Tràn trên** (overflow): kết quả thành `inf`, rồi `inf/inf` thành `nan`.
- **Tràn dưới** (underflow): tích của nhiều xác suất nhỏ về 0, rồi $\log 0 = -\infty$.
- **Triệt tiêu** (cancellation): trừ hai số gần bằng nhau, các chữ số đúng mất, chỉ còn phần nhiễu.

### 2.3. Log-sum-exp

```math
\mathrm{LSE}(\mathbf{z}) = \log\sum_{i=1}^{K} e^{z_i} = m + \log\sum_{i=1}^{K} e^{z_i - m}, \qquad m = \max_i z_i
```

Đẳng thức đúng vì rút $e^m$ ra ngoài tổng. Sau khi rút, mọi số mũ không dương nên không tràn trên, và có ít nhất một số hạng bằng 1 nên tổng không về 0.

LSE là bản trơn của hàm max: $\max_i z_i \le \mathrm{LSE}(\mathbf{z}) \le \max_i z_i + \log K$. Gradient của nó chính là softmax.

![Ba mặt 3D: hàm max có nếp gấp, log-sum-exp trơn, hiệu của chúng là một gờ cao ln 2 dọc đường a bằng b](../figures/phu-luc/on-dinh-so-log-sum-exp-3d.png)

### 2.4. Đừng nghịch đảo ma trận

Phương trình chuẩn dùng $\mathbf{A}^\top\mathbf{A}$, mà các giá trị suy biến của nó là $\sigma_i^2$. Do đó:

```math
\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2
```

Số chữ số mất gấp đôi. QR làm việc thẳng trên $\mathbf{A}$ nên tránh được.

![Sai số nghiệm theo số điều kiện: phương trình chuẩn sai 100% khi số điều kiện vượt 10 mũ 8, QR vẫn đúng khoảng 5 chữ số ở 10 mũ 12](../figures/phu-luc/on-dinh-so-qr.png)

| Bài toán | Nên dùng |
|---|---|
| $\mathbf{A}\mathbf{x} = \mathbf{b}$, vuông | `np.linalg.solve(A, b)` |
| $\mathbf{A}$ đối xứng xác định dương | Cholesky $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$ rồi giải hai hệ tam giác |
| Bình phương tối thiểu, đủ hạng | QR |
| Thiếu hạng hoặc gần thiếu hạng | SVD, giả nghịch đảo, hoặc thêm ridge |

### 2.5. Cholesky và log-định thức

Với $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$, $\mathbf{L}$ tam giác dưới có đường chéo dương:

```math
\log\det\mathbf{A} = 2\sum_i \log L_{ii}
```

Log-likelihood của Gauss nhiều chiều cần đúng đại lượng này. Tính $\det$ trước rồi lấy log thì dễ tràn khi số chiều lớn.

### 2.6. Giả nghịch đảo

Với SVD rút gọn $\mathbf{A} = \mathbf{U}_ r\boldsymbol{\Sigma}_ r\mathbf{V}_ r^\top$ (chỉ giữ $\sigma_i \gt 0$):

```math
\mathbf{A}^{+} = \mathbf{V}_ r\boldsymbol{\Sigma}_ r^{-1}\mathbf{U}_ r^\top
```

$\mathbf{A}^{+}\mathbf{b}$ là nghiệm bình phương tối thiểu có **chuẩn nhỏ nhất**. Khi tính số, các $\sigma_i$ rất nhỏ phải bị coi là 0, nếu không $1/\sigma_i$ khuếch đại nhiễu.

## 3. Ví dụ tính tay

**Ví dụ 1.** $\mathbf{z} = (1000, 1001)$. Tính trực tiếp thì $e^{1000}$ tràn. Rút $m = 1001$: $\mathrm{LSE} = 1001 + \ln(1 + e^{-1}) \approx 1001.3133$.

**Ví dụ 2.** Phân tích Cholesky ma trận $\mathbf{A}$ có $A_{11} = 4$, $A_{12} = A_{21} = 2$, $A_{22} = 3$.

- $L_{11} = \sqrt{4} = 2$; $L_{21} = 2/2 = 1$; $L_{22} = \sqrt{3 - 1^2} = \sqrt{2}$.
- $\log\det\mathbf{A} = 2(\ln 2 + \ln\sqrt{2}) = \ln 8 \approx 2.079$. Kiểm tra: $\det = 12 - 4 = 8$.

**Ví dụ 3.** Một phương trình hai ẩn $x_1 + 2x_2 = 5$. Hàng $\mathbf{a} = (1, 2)$ có $\lVert \mathbf{a} \rVert^2 = 5$, nên nghiệm chuẩn nhỏ nhất là $5\mathbf{a}/5 = (1, 2)$. Nghiệm $(5, 0)$ cũng đúng nhưng dài hơn.

## 4. Ứng dụng trong ML và Data Mining

- **Cross-entropy từ logit.** Thư viện nhận logit thay vì xác suất để dùng log-sum-exp bên trong.
- **Naive Bayes, GMM.** Cộng log xác suất thay vì nhân. Văn bản 1000 từ với xác suất $10^{-4}$ mỗi từ cho tích $10^{-4000}$, float64 không lưu được.
- **Huấn luyện float16.** Gradient nhỏ về 0, nên người ta nhân loss với một hệ số trước khi backprop rồi chia lại (loss scaling).
- **Phương sai trên dữ liệu lớn.** Công thức $\overline{x^2} - \bar{x}^2$ bị triệt tiêu khi trung bình lớn. Cần trừ trung bình trước, hoặc dùng thuật toán Welford khi đọc luồng.

## 5. Code NumPy

```python
import numpy as np

print("0.1 + 0.2 == 0.3:", 0.1 + 0.2 == 0.3)
print("float32, 2^24 + 1 =", int(np.float32(2**24) + np.float32(1)))

def lse(z):
    m = z.max()
    return m + np.log(np.exp(z - m).sum())

z = np.array([1000., 1001.])
with np.errstate(over="ignore"):
    print("trực tiếp:", np.log(np.exp(z).sum()), " log-sum-exp:", round(float(lse(z)), 4))

p = np.full(1000, 1e-4)
print("tích:", p.prod(), " tổng log:", round(float(np.log(p).sum()), 1))

x = 1e9 + np.array([4., 7., 13., 16.])
print("phương sai: bị triệt tiêu", float((x**2).mean() - x.mean() ** 2), " đúng", x.var())

A = np.array([[4., 2.], [2., 3.]])
L = np.linalg.cholesky(A)
print("L =", L.round(4).tolist(), " logdet =", round(float(2 * np.log(np.diag(L)).sum()), 4))
S = np.eye(400) * 0.1
print("det 400 chiều:", np.linalg.det(S), " logdet:", round(float(np.linalg.slogdet(S)[1]), 2))
print("nghiệm chuẩn nhỏ nhất:", (np.linalg.pinv(np.array([[1., 2.]])) @ [5.]).round(6))
```

```text
0.1 + 0.2 == 0.3: False
float32, 2^24 + 1 = 16777216
trực tiếp: inf  log-sum-exp: 1001.3133
tích: 0.0  tổng log: -9210.3
phương sai: bị triệt tiêu -128.0  đúng 22.5
L = [[2.0, 0.0], [1.0, 1.4142]]  logdet = 2.0794
det 400 chiều: 0.0  logdet: -921.03
nghiệm chuẩn nhỏ nhất: [1. 2.]
```

## 6. Lỗi thường gặp

- So sánh số thực bằng `==`. Dùng `np.isclose`.
- Thêm `1e-8` vào trong log ở float16: số này nhỏ hơn mức biểu diễn được nên bằng 0, không có tác dụng.
- Viết `inv(A) @ b`. `solve` nhanh hơn và thường chính xác hơn.
- Thấy nghiệm vô lý rồi tăng độ chính xác, trong khi gốc rễ là đa cộng tuyến. Hãy xem số điều kiện trước.
- Tưởng định thức gần 0 nghĩa là gần suy biến. $0.1 \mathbf{I}$ ở 400 chiều có định thức về 0 nhưng số điều kiện bằng 1.

## 7. Bài tập

**Bài 1.** Trừ cùng một hằng số $c$ khỏi mọi logit thì softmax đổi thế nào?

<details>
<summary>Lời giải</summary>

Không đổi: tử và mẫu cùng nhân với $e^{-c}$. Vì thế có thể trừ max trước khi tính.

</details>

**Bài 2.** Chứng minh $\mathrm{LSE}(\mathbf{z}) \le \max_i z_i + \log K$. Khi nào dấu bằng xảy ra?

<details>
<summary>Lời giải</summary>

Mỗi số hạng $e^{z_i - m} \le 1$ nên tổng không quá $K$. Dấu bằng khi mọi $z_i$ bằng nhau.

</details>

**Bài 3.** Tính nghiệm nhỏ của $x^2 - 10^8 x + 1 = 0$ sao cho không bị triệt tiêu.

<details>
<summary>Lời giải</summary>

Công thức quen thuộc lấy $10^8 - \sqrt{10^{16} - 4}$, hai số gần bằng nhau. Thay vào đó tính nghiệm lớn $x_1 \approx 10^8$, rồi dùng Viète $x_1 x_2 = 1$ để có $x_2 \approx 10^{-8}$.

</details>

**Bài 4.** $\kappa(\mathbf{A}) = 10^6$, dùng float64. Ước lượng số chữ số đúng khi giải bằng QR và bằng phương trình chuẩn.

<details>
<summary>Lời giải</summary>

Sai số tương đối cỡ $\kappa\epsilon$. QR (phần dư nhỏ): $10^6 \times 10^{-16} = 10^{-10}$, khoảng 10 chữ số. Phương trình chuẩn: $10^{12} \times 10^{-16} = 10^{-4}$, khoảng 4 chữ số.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| Làm tròn | $\mathrm{fl}(x) = x(1 + \delta)$, $\lvert \delta \rvert \le \epsilon/2$ | không tràn |
| Log-sum-exp | $m + \log\sum_i e^{z_i - m}$ | $m = \max_i z_i$ |
| Phương trình chuẩn | $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ | đủ hạng cột |
| Log-định thức | $2\sum_i \log L_{ii}$ | $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$ |
| Giả nghịch đảo | $\mathbf{V}_ r\boldsymbol{\Sigma}_ r^{-1}\mathbf{U}_ r^\top$ | cho nghiệm chuẩn nhỏ nhất |

## 9. Đọc thêm

- [Goldberg91](https://doi.org/10.1145/103162.103163): bài tổng quan kinh điển về số dấu phẩy động.
- [DL](https://www.deeplearningbook.org/), chương 4: tính toán số.
- [VMLS](https://web.stanford.edu/~boyd/vmls/): QR và bình phương tối thiểu.

---

[Lộ trình](../lo-trinh.md) · [Bảng công thức](bang-cong-thuc.md) · Liên quan: [EM và mô hình trộn](em-mo-hinh-tron.md), [Ngày 29](ngay-29-du-an-tong-hop.md)
