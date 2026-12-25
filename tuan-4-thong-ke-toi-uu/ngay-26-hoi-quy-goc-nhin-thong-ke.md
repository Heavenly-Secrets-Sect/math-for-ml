# Ngày 26: Hồi quy tuyến tính và logistic dưới góc nhìn thống kê

> **Học xong bài này bạn sẽ:** gắn được độ bất định vào từng hệ số hồi quy, đọc được $R^2$ và đồ thị phần dư, diễn giải được hệ số logistic bằng odds ratio.
>
> **Cần học trước:** ngày 5 (bình phương tối thiểu), ngày 19 (Gauss nhiều chiều), ngày 23 (MLE), ngày 24 và 25 (khoảng tin cậy, t-test).

## 1. Trực giác

Ngày 5 cho ta hệ số $\hat{\mathbf{w}}$ khớp dữ liệu tốt nhất. Nhưng nếu thu thập một bộ dữ liệu khác, hệ số sẽ khác. Một hệ số bằng 0.6 có thể là 0.6 ± 0.05 hoặc 0.6 ± 0.9, và hai trường hợp dẫn đến hai kết luận khác nhau.

![Đám mây 1500 ước lượng của hai hệ số, tròn gọn khi đặc trưng gần như không tương quan và kéo dài khi tương quan 0.94](../figures/tuan-4/ngay-26-phan-phoi-he-so.png)

Hình phải là chuyện xảy ra khi hai đặc trưng gần như trùng nhau (**đa cộng tuyến**). Tổng $w_1 + w_2$ vẫn được xác định rõ, nhưng dữ liệu không cho biết phải chia cho hai bên thế nào.

## 2. Khái niệm

### 2.1. Mô hình và giả định

```math
\mathbf{y} = \mathbf{X}\mathbf{w} + \boldsymbol{\varepsilon}, \qquad \mathbf{X} \in \mathbb{R}^{n \times p}
```

$\mathbf{X}$ gồm cả cột toàn số 1 cho hệ số chặn, nên $p$ là tổng số hệ số. (Sách thống kê thường viết $\boldsymbol{\beta}$ thay cho $\mathbf{w}$.)

| Giả định | Nội dung | Cần cho việc gì |
|---|---|---|
| Hạng đủ | Các cột độc lập tuyến tính | Nghiệm duy nhất |
| Kỳ vọng nhiễu bằng 0 | $\mathbb{E}[\boldsymbol{\varepsilon} \mid \mathbf{X}] = \mathbf{0}$, tức dạng tuyến tính đúng | $\hat{\mathbf{w}}$ không chệch |
| Phương sai đều, không tương quan | $\mathrm{Cov}(\boldsymbol{\varepsilon} \mid \mathbf{X}) = \sigma^2\mathbf{I}$ | Công thức sai số chuẩn |
| Nhiễu chuẩn | $\boldsymbol{\varepsilon} \mid \mathbf{X} \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ | Khoảng t, kiểm định t chính xác khi $n$ nhỏ |

Giả định chuẩn áp cho **nhiễu**, không phải cho $\mathbf{X}$ hay phân phối chung của $y$. Nếu chỉ để dự đoán, bạn cần ít giả định hơn nhiều so với khi diễn giải hệ số.

### 2.2. Phân phối của hệ số

Thay $\mathbf{y}$ vào nghiệm bình phương tối thiểu:

```math
\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y} = \mathbf{w} + (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\boldsymbol{\varepsilon}
```

Lấy kỳ vọng thì số hạng sau mất, nên $\hat{\mathbf{w}}$ không chệch. Đặt $\mathbf{A} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$, hiệp phương sai là $\mathbf{A}(\sigma^2\mathbf{I})\mathbf{A}^\top$. Rút gọn, với nhiễu chuẩn:

```math
\hat{\mathbf{w}} \mid \mathbf{X} \sim \mathcal{N}\big(\mathbf{w},\; \sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}\big)
```

$\sigma^2$ chưa biết nên ước lượng từ tổng bình phương phần dư (RSS). Ta đã dùng $p$ bậc tự do cho hệ số nên chia cho $n - p$:

```math
\hat{\sigma}^2 = \frac{\mathrm{RSS}}{n-p}, \qquad
\mathrm{SE}(\hat{w}_j) = \hat{\sigma}\sqrt{\big[(\mathbf{X}^\top\mathbf{X})^{-1}\big]_{jj}}, \qquad
\frac{\hat{w}_j - w_j}{\mathrm{SE}(\hat{w}_j)} \sim t_{n-p}
```

Khoảng tin cậy là $\hat{w}_ j \pm t^\star \mathrm{SE}(\hat{w}_ j)$. Kiểm định $H_0: w_j = 0$ dùng $t = \hat{w}_ j/\mathrm{SE}(\hat{w}_ j)$, với ý nghĩa: đặc trưng $j$ có thêm thông tin gì **khi các đặc trưng khác đã có trong mô hình** hay không.

**Đa cộng tuyến.** Với mô hình có hệ số chặn, đặt $R_j^2$ là $R^2$ khi hồi quy đặc trưng $j$ theo các đặc trưng còn lại. Phương sai của $\hat{w}_ j$ bị nhân với hệ số phóng đại $\mathrm{VIF}_ j = 1/(1 - R_j^2)$ so với khi đặc trưng $j$ không tương quan với các đặc trưng kia.

### 2.3. R² và phần dư

Phần dư $e_i = y_i - \hat{y}_ i$. Tổng bình phương toàn phần $\mathrm{TSS} = \sum(y_i - \bar{y})^2$:

```math
R^2 = 1 - \frac{\mathrm{RSS}}{\mathrm{TSS}}, \qquad
R^2_{\mathrm{adj}} = 1 - \frac{\mathrm{RSS}/(n-p)}{\mathrm{TSS}/(n-1)}
```

Trên tập train với hệ số chặn, $R^2$ nằm trong $[0, 1]$ và là tỉ lệ biến thiên của $y$ được mô hình giải thích. Trên tập test nó có thể **âm**: mô hình kém hơn việc luôn đoán trung bình. Thêm đặc trưng bất kỳ không bao giờ làm $R^2$ train giảm, nên dùng $R^2_{\mathrm{adj}}$ hoặc $R^2$ trên validation để so mô hình.

![Bốn đồ thị phần dư: ổn, cong, hình phễu và có điểm ngoại lai](../figures/tuan-4/ngay-26-phan-du.png)

| Dạng thấy được | Vấn đề | Hướng xử lý |
|---|---|---|
| Cong | Thiếu số hạng phi tuyến | Thêm $x^2$, tương tác, hoặc đổi mô hình |
| Hình phễu | Phương sai không đều | Lấy log $y$, trọng số, sai số chuẩn bền vững |
| Điểm ngoại lai | Một điểm có thể kéo cả đường | Kiểm tra dữ liệu, báo cáo kết quả có và không có điểm đó |

### 2.4. Hồi quy logistic: odds và odds ratio

**Odds** của biến cố có xác suất $p$ là $p/(1-p)$. Xác suất 0.8 ứng với odds 4 (hay "4 ăn 1"). Hồi quy logistic giả sử log-odds là hàm tuyến tính:

```math
\log\frac{p}{1-p} = \mathbf{w}^\top\mathbf{x} + b
\quad\Longleftrightarrow\quad
p = \sigma(\mathbf{w}^\top\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top\mathbf{x} + b)}}
```

(Ở đây $\sigma(\cdot)$ là hàm sigmoid.) Tăng $x_j$ thêm 1, giữ nguyên các đặc trưng khác, log-odds cộng thêm $w_j$, tức odds **nhân** với **odds ratio** $e^{w_j}$.

![Log-odds tăng đều 0.70 cho mỗi đơn vị x, còn xác suất tăng 0.13, 0.17 hoặc 0.03 tuỳ vị trí](../figures/tuan-4/ngay-26-log-odds.png)

Hệ số ước lượng bằng MLE, không có công thức đóng. Gradient và Hessian của **tổng** cross-entropy (gộp $b$ vào $\mathbf{w}$ bằng cột số 1):

```math
\nabla = \mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y}), \qquad
\mathbf{H} = \mathbf{X}^\top\mathbf{S}\mathbf{X}, \qquad
\mathbf{S} = \mathrm{diag}\big(\hat{p}_i(1 - \hat{p}_i)\big)
```

Khi $n$ lớn và mô hình đúng, $\hat{\mathbf{w}}$ gần chuẩn với hiệp phương sai xấp xỉ $\mathbf{H}^{-1}$. Khoảng 95% cho odds ratio là $\exp(\hat{w}_ j \pm 1.96 \mathrm{SE}_ j)$.

## 3. Ví dụ tính tay

**Ví dụ 1.** $x = (1, 2, 3, 4, 5)$, $y = (2, 4, 5, 4, 5)$.

1. $\bar{x} = 3$, $\bar{y} = 4$. $S_{xx} = \sum(x_i - \bar{x})^2 = 10$, $S_{xy} = \sum(x_i - \bar{x})(y_i - \bar{y}) = 6$.
2. Hệ số góc $6/10 = 0.6$. Hệ số chặn $4 - 0.6 \times 3 = 2.2$.
3. Dự đoán: 2.8, 3.4, 4.0, 4.6, 5.2. Phần dư: $-0.8, 0.6, 1.0, -0.6, -0.2$, tổng bằng 0.
4. $\mathrm{RSS} = 0.64 + 0.36 + 1 + 0.36 + 0.04 = 2.4$. $\mathrm{TSS} = 6$. $R^2 = 0.6$.
5. $\hat{\sigma}^2 = 2.4/(5 - 2) = 0.8$. $\mathrm{SE} = \sqrt{0.8/10} \approx 0.283$.
6. $t = 0.6/0.283 \approx 2.12$. Ngưỡng với 3 bậc tự do là 3.182. Khoảng 95%: $0.6 \pm 0.900 = [-0.30, 1.50]$.

$R^2 = 0.6$ nghe có vẻ tốt, nhưng với 5 điểm ta chưa loại trừ được hệ số góc bằng 0.

**Ví dụ 2: odds ratio.** Nhóm dùng thuốc: 30 khỏi, 70 không. Nhóm chứng: 10 khỏi, 90 không.

- Odds: $30/70 \approx 0.429$ và $10/90 \approx 0.111$. Odds ratio: $0.429/0.111 \approx 3.86$.
- Tỉ số xác suất (risk ratio): $0.3/0.1 = 3$. Hai con số này khác nhau.
- Hồi quy logistic với một biến 0/1 cho $\hat{w} = \log 3.857 \approx 1.35$.

## 4. Ứng dụng trong ML

- **Mô hình tín dụng, y tế:** hồi quy logistic được dùng vì từng hệ số đọc được bằng odds ratio kèm khoảng tin cậy.
- **Lớp cuối của mạng phân loại** là hồi quy logistic (hoặc softmax) trên đặc trưng do mạng học. Đầu ra trước sigmoid gọi là logit, chính là log-odds.
- **Ridge khi đa cộng tuyến:** cộng $\lambda\mathbf{I}$ vào $\mathbf{X}^\top\mathbf{X}$ làm nghịch đảo ổn định, chấp nhận thêm một ít bias để giảm nhiều variance.
- **Chẩn đoán phần dư** áp dụng được cho mọi mô hình hồi quy, kể cả mạng nơ-ron: vẽ phần dư theo dự đoán, theo thời gian, theo từng nhóm.
- **Hệ số không phải tác động nhân quả.** Nếu biến gây nhiễu không có trong mô hình, hệ số gộp cả ảnh hưởng của nó.

## 5. Code NumPy

```python
import numpy as np

x = np.array([1., 2, 3, 4, 5]); y = np.array([2., 4, 5, 4, 5])
X = np.c_[np.ones(5), x]
n, p = X.shape
w = np.linalg.solve(X.T @ X, X.T @ y)
e = y - X @ w
s2 = e @ e / (n - p)
se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
print("hệ số", w.round(3), " SE", se.round(3), " t", (w / se).round(3))
print("R2 =", round(1 - e @ e / np.sum((y - y.mean()) ** 2), 3))

# SE của công thức có khớp độ dao động thật khi lấy lại nhiễu không?
rng = np.random.default_rng(0)
Y = 2.2 + 0.6 * x + rng.normal(0, 1, size=(100_000, 5))
goc = np.linalg.solve(X.T @ X, X.T @ Y.T)[1]
print("độ lệch chuẩn mô phỏng", goc.std().round(3), " lý thuyết", round(1 / np.sqrt(10), 3))
```

```text
hệ số [2.2 0.6]  SE [0.938 0.283]  t [2.345 2.121]
R2 = 0.6
độ lệch chuẩn mô phỏng 0.317  lý thuyết 0.316
```

Hồi quy logistic bằng phương pháp Newton, kèm khoảng tin cậy cho odds ratio:

```python
import numpy as np

# 100 người dùng thuốc (30 khỏi), 100 người nhóm chứng (10 khỏi)
thuoc = np.r_[np.ones(100), np.zeros(100)]
khoi = np.r_[np.ones(30), np.zeros(70), np.ones(10), np.zeros(90)]
X = np.c_[np.ones(200), thuoc]
w = np.zeros(2)
for _ in range(10):
    p = 1 / (1 + np.exp(-X @ w))
    H = X.T @ (X * (p * (1 - p))[:, None])
    w -= np.linalg.solve(H, X.T @ (p - khoi))
se = np.sqrt(np.diag(np.linalg.inv(H)))
lo, hi = np.exp(w[1] - 1.96 * se[1]), np.exp(w[1] + 1.96 * se[1])
print("w =", w.round(3), " SE =", se.round(3))
print(f"odds ratio = {np.exp(w[1]):.2f}, khoảng 95% [{lo:.2f}, {hi:.2f}]")
```

```text
w = [-2.197  1.35 ]  SE = [0.333 0.398]
odds ratio = 3.86, khoảng 95% [1.77, 8.42]
```

## 6. Lỗi thường gặp

- **Đọc odds ratio như tỉ số xác suất.** OR bằng 3.86 không có nghĩa "khả năng khỏi cao gấp 3.86 lần". Hai số gần nhau khi biến cố hiếm ở cả hai nhóm.
- **So độ lớn hệ số để xếp hạng quan trọng khi đặc trưng khác đơn vị.** Đổi mét sang centimét làm hệ số giảm 100 lần mà mô hình không đổi.
- **$R^2$ cao nên mô hình đúng.** Đồ thị phần dư cong vẫn có thể đi kèm $R^2 = 0.95$.
- **Bỏ một đặc trưng chỉ vì $p \gt 0.05$.** Khi có đa cộng tuyến, hai đặc trưng cùng có p lớn nhưng bỏ cả hai thì mô hình tệ hẳn.
- **Dữ liệu tách được hoàn toàn trong hồi quy logistic.** MLE không tồn tại, trọng số chạy ra vô cùng. Thêm L2 để có nghiệm hữu hạn.
- **Tính khoảng tin cậy trên chính dữ liệu đã dùng để chọn đặc trưng.** Khoảng sẽ quá hẹp.

## 7. Bài tập

**Bài 1.** Hệ số logistic của số lần đăng nhập mỗi tuần là $-0.4$ (nhãn 1 là rời bỏ dịch vụ). Diễn giải cho 1 lần và 3 lần đăng nhập thêm.

<details><summary>Lời giải</summary>

Mỗi lần thêm nhân odds rời bỏ với $e^{-0.4} \approx 0.67$, tức giảm khoảng 33% odds. Ba lần: $e^{-1.2} \approx 0.30$, giảm khoảng 70%. Đây là liên hệ khi giữ các đặc trưng khác không đổi, chưa phải quan hệ nhân quả.

</details>

**Bài 2.** Hệ số hồi quy 1.8, sai số chuẩn 0.5, $n - p = 20$ (ngưỡng t là 2.086). Tính khoảng 95% và thống kê t cho $H_0: w = 0$.

<details><summary>Lời giải</summary>

$1.8 \pm 2.086 \times 0.5 = [0.757, 2.843]$. $t = 3.6 \gt 2.086$ nên bác bỏ. Hai cách luôn nhất quán: khoảng 95% không chứa 0 đúng khi kiểm định hai phía mức 5% bác bỏ.

</details>

**Bài 3.** Mô hình có 10 đặc trưng và hệ số chặn, $n = 50$, $R^2 = 0.4$. Tính $R^2$ hiệu chỉnh.

<details><summary>Lời giải</summary>

$p = 11$. $R^2_{\mathrm{adj}} = 1 - 0.6 \times 49/39 \approx 0.246$. Thấp hơn nhiều vì dùng 10 đặc trưng cho 50 điểm.

</details>

**Bài 4.** Hồi quy đặc trưng "diện tích" theo các đặc trưng khác cho $R_j^2 = 0.9$. Sai số chuẩn của hệ số diện tích bị phóng đại bao nhiêu lần?

<details><summary>Lời giải</summary>

$\mathrm{VIF} = 1/(1 - 0.9) = 10$. Sai số chuẩn tăng $\sqrt{10} \approx 3.16$ lần so với khi đặc trưng này không tương quan với các đặc trưng khác (cùng $\sigma$ và cùng độ phân tán).

</details>

**Bài 5.** Đổi đơn vị $x$ từ mét sang centimét. Hệ số, sai số chuẩn, thống kê t và $R^2$ thay đổi ra sao?

<details><summary>Lời giải</summary>

$x' = 100x$ nên hệ số và sai số chuẩn cùng chia cho 100. Thống kê t, p-value, dự đoán và $R^2$ giữ nguyên. Điều này không còn đúng nếu có L2 regularization.

</details>

**Bài 6.** Dẫn ra gradient $\mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y})$ của tổng cross-entropy.

<details><summary>Lời giải</summary>

Với một mẫu, $z = \mathbf{w}^\top\mathbf{x}$ và mất mát là $-yz + \log(1 + e^z)$. Đạo hàm theo $z$: $-y + \sigma(z) = \hat{p} - y$. Theo quy tắc chuỗi, gradient theo $\mathbf{w}$ là $(\hat{p} - y)\mathbf{x}$. Cộng mọi mẫu cho $\sum_i(\hat{p}_ i - y_i)\mathbf{x}_ i = \mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y})$.

</details>

## 8. Tóm tắt

| Đại lượng | Công thức |
|---|---|
| Phân phối hệ số | $\hat{\mathbf{w}} \sim \mathcal{N}(\mathbf{w}, \sigma^2(\mathbf{X}^\top\mathbf{X})^{-1})$ |
| Phương sai nhiễu | $\hat{\sigma}^2 = \mathrm{RSS}/(n-p)$ |
| Khoảng tin cậy | $\hat{w}_ j \pm t^\star\mathrm{SE}(\hat{w}_ j)$, $n - p$ bậc tự do |
| $R^2$ | $1 - \mathrm{RSS}/\mathrm{TSS}$ |
| VIF | $1/(1 - R_j^2)$ |
| Odds ratio | $e^{w_j}$ |
| Hiệp phương sai logistic | xấp xỉ $(\mathbf{X}^\top\mathbf{S}\mathbf{X})^{-1}$ |

## 9. Đọc thêm

- **ISL**: [An Introduction to Statistical Learning](https://www.statlearning.com/), phần hồi quy tuyến tính và phân loại.
- **MML**: [Mathematics for Machine Learning](https://mml-book.github.io/), chương 9 về hồi quy tuyến tính.
- **CS229**: [CS229: Machine Learning](https://cs229.stanford.edu/), phần hồi quy tuyến tính và logistic.

---

Bài trước: [Ngày 25: Kiểm định giả thuyết](ngay-25-kiem-dinh-gia-thuyet.md) · [Trang tuần 4](README.md) · Bài sau: [Ngày 27: Tối ưu lồi và gradient descent](ngay-27-toi-uu-loi-gradient-descent.md)
