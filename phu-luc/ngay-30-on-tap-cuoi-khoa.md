# Ngày 30: Ôn tập cuối khoá

> **Mục tiêu:** nối các chủ đề thành một bức tranh chung, rồi tự kiểm tra bằng 20 câu trong 120 phút.
> **Cách làm:** dùng giấy, bút và máy tính bỏ túi. Được mở [bảng công thức](bang-cong-thuc.md), không mở bài học. Viết lời giải xong mới mở đáp án.

## 1. Bản đồ kiến thức

Mũi tên đọc là "dùng để xây". Số trong ngoặc là ngày học.

```mermaid
flowchart TD
  V["Vector, chuẩn (01, 02)"]:::la --> MT["Ma trận, hạng (03, 04)"]:::la
  MT --> HC["Hình chiếu, OLS (05)"]:::la
  MT --> TR["Trị riêng, SVD, PCA (06, 07)"]:::la
  DH["Đạo hàm, Taylor (08, 09)"]:::gt --> GR["Gradient, Hessian (11, 12)"]:::gt
  V --> GR
  GR --> BP["Quy tắc chuỗi, backprop (13, 14)"]:::gt
  MT --> BP
  TP["Tích phân (10)"]:::gt --> PP["Phân phối, kỳ vọng (17, 18)"]:::xs
  BC["Biến cố, Bayes (15, 16)"]:::xs --> PP
  PP --> GA["Gauss nhiều chiều (19)"]:::xs
  TR --> GA
  PP --> CL["LLN, CLT (20)"]:::xs
  PP --> CE["Entropy, cross-entropy (21)"]:::xs
  CL --> TK["Khoảng tin cậy, kiểm định (24, 25)"]:::tk
  PP --> ML["Ước lượng, MLE, MAP (22, 23)"]:::tk
  CE --> ML
  HC --> HQ["Hồi quy thống kê (26)"]:::tk
  ML --> HQ
  GR --> GD["GD, SGD, Adam, KKT (27, 28)"]:::tu
  TR --> GD
  BP --> DA["Dự án MLP (29)"]:::ml
  ML --> DA
  GD --> DA
  TK --> DA
  classDef la fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef gt fill:#f47230,color:#191919,stroke:#b8480f
  classDef xs fill:#00b894,color:#191919,stroke:#00705a
  classDef tk fill:#6a4ce2,color:#ffffff,stroke:#3f2a96
  classDef tu fill:#f2a600,color:#191919,stroke:#9a6900
  classDef ml fill:#f3f3f3,color:#191919,stroke:#9a9a9a
```

Màu: xanh dương là đại số tuyến tính, cam là giải tích, xanh lục là xác suất, tím là thống kê, vàng là tối ưu, xám là dự án.

## 2. Đề tự kiểm tra

Mỗi câu 5 điểm, tổng 100. Nhãn: **[T]** tính toán, **[K]** khái niệm, **[U]** ứng dụng ML.

### Phần A. Đại số tuyến tính

**Câu 1 [T].** Cho $\mathbf{x} = (1, 2, 2)^\top$, $\mathbf{y} = (2, 0, 1)^\top$. Tính chuẩn L1, L2, L∞ của $\mathbf{x}$, cosine giữa hai vector, và hình chiếu của $\mathbf{x}$ lên $\mathbf{y}$.

<details><summary>Lời giải</summary>

$\lVert \mathbf{x} \rVert_1 = 5$, $\lVert \mathbf{x} \rVert_2 = \sqrt{1 + 4 + 4} = 3$, $\lVert \mathbf{x} \rVert_\infty = 2$.

$\mathbf{x}^\top\mathbf{y} = 2 + 0 + 2 = 4$ và $\lVert \mathbf{y} \rVert_2 = \sqrt{5}$, nên $\cos\theta = 4/(3\sqrt{5}) \approx 0.596$.

Hình chiếu: $\frac{\mathbf{x}^\top\mathbf{y}}{\mathbf{y}^\top\mathbf{y}}\mathbf{y} = \frac{4}{5}(2, 0, 1)^\top = (1.6,\ 0,\ 0.8)^\top$.

Kiểm lại: phần dư $(-0.6,\ 2,\ 1.2)^\top$ nhân vô hướng với $\mathbf{y}$ được $-1.2 + 1.2 = 0$.

**Ôn nếu sai:** ngày [02](../tuan-1-dai-so-tuyen-tinh/ngay-02-tich-vo-huong-chuan.md), [05](../tuan-1-dai-so-tuyen-tinh/ngay-05-hinh-chieu-binh-phuong-toi-thieu.md).

</details>

**Câu 2 [T].** Tìm đường thẳng $y = b + wx$ khớp nhất theo bình phương tối thiểu với ba điểm $(0, 1), (1, 2), (2, 4)$.

<details><summary>Lời giải</summary>

Ma trận thiết kế có cột đầu toàn số 1, cột hai là $x$. Phương trình chuẩn:

$\displaystyle \begin{bmatrix} 3 & 3 \cr 3 & 5 \end{bmatrix} \begin{bmatrix} b \cr w \end{bmatrix} = \begin{bmatrix} 7 \cr 10 \end{bmatrix}$

Định thức bằng $15 - 9 = 6 \ne 0$ nên nghiệm duy nhất: $b = (7 \cdot 5 - 3 \cdot 10)/6 = 5/6$, $w = (3 \cdot 10 - 3 \cdot 7)/6 = 3/2$.

Phần dư $(1/6,\ -1/3,\ 1/6)$ có tổng bằng 0 và trực giao với $(0, 1, 2)$: $-1/3 + 2/6 = 0$.

**Ôn nếu sai:** ngày [04](../tuan-1-dai-so-tuyen-tinh/ngay-04-he-phuong-trinh-hang.md), [05](../tuan-1-dai-so-tuyen-tinh/ngay-05-hinh-chieu-binh-phuong-toi-thieu.md).

</details>

**Câu 3 [T].** Cho $\mathbf{A}$ dưới đây. Tính định thức, trị riêng, vector riêng đơn vị. $\mathbf{A}$ có xác định dương không?

```math
\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
```

<details><summary>Lời giải</summary>

$\det(\mathbf{A} - \lambda\mathbf{I}) = (2 - \lambda)^2 - 1 = 0$ cho $\lambda_1 = 3$, $\lambda_2 = 1$.

$\lambda_1 = 3$: $-v_1 + v_2 = 0$, lấy $\frac{1}{\sqrt{2}}(1, 1)^\top$. $\lambda_2 = 1$: $v_1 + v_2 = 0$, lấy $\frac{1}{\sqrt{2}}(1, -1)^\top$. Hai vector trực giao, đúng với định lý phổ.

$\det\mathbf{A} = 4 - 1 = 3 = \lambda_1\lambda_2$: phép biến đổi phóng diện tích gấp 3.

$\mathbf{A}$ đối xứng và mọi trị riêng dương, nên xác định dương.

**Ôn nếu sai:** ngày [03](../tuan-1-dai-so-tuyen-tinh/ngay-03-ma-tran-bien-doi-tuyen-tinh.md), [06](../tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md).

</details>

**Câu 4 [K].** Chứng minh $\mathbf{X}^\top\mathbf{X}$ khả nghịch khi và chỉ khi các cột của $\mathbf{X}$ độc lập tuyến tính. Vì sao ridge với $\lambda \gt 0$ luôn có nghiệm duy nhất?

<details><summary>Lời giải</summary>

Ta chứng minh $\mathbf{X}^\top\mathbf{X}$ và $\mathbf{X}$ có cùng không gian null.

- Nếu $\mathbf{X}\mathbf{v} = \mathbf{0}$ thì $\mathbf{X}^\top\mathbf{X}\mathbf{v} = \mathbf{0}$.
- Nếu $\mathbf{X}^\top\mathbf{X}\mathbf{v} = \mathbf{0}$ thì $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \lVert \mathbf{X}\mathbf{v} \rVert^2 = 0$, suy ra $\mathbf{X}\mathbf{v} = \mathbf{0}$.

$\mathbf{X}^\top\mathbf{X}$ vuông nên khả nghịch khi và chỉ khi nhân chỉ có $\mathbf{0}$, tức là $\mathbf{X}\mathbf{v} = \mathbf{0}$ chỉ khi $\mathbf{v} = \mathbf{0}$. Đó là định nghĩa các cột độc lập tuyến tính.

Ridge dùng $\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I}$. Với $\mathbf{v} \ne \mathbf{0}$: $\mathbf{v}^\top(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})\mathbf{v} = \lVert \mathbf{X}\mathbf{v} \rVert^2 + \lambda\lVert \mathbf{v} \rVert^2 \gt 0$. Ma trận xác định dương nên khả nghịch, kể cả khi các cột phụ thuộc.

**Ôn nếu sai:** ngày [01](../tuan-1-dai-so-tuyen-tinh/ngay-01-vector.md), [04](../tuan-1-dai-so-tuyen-tinh/ngay-04-he-phuong-trinh-hang.md), [05](../tuan-1-dai-so-tuyen-tinh/ngay-05-hinh-chieu-binh-phuong-toi-thieu.md).

</details>

**Câu 5 [U].** Dữ liệu 101 mẫu, 3 đặc trưng, đã trừ trung bình cột. Ma trận $\mathbf{X}$ có giá trị kỳ dị 20, 10, 5. Tính phương sai của từng thành phần chính. Cần mấy thành phần để giữ ít nhất 95% phương sai? Sai số Frobenius khi tái tạo là bao nhiêu?

<details><summary>Lời giải</summary>

Phương sai thành phần thứ $i$ là $\sigma_i^2/(n-1)$: $400/100 = 4$, $100/100 = 1$, $25/100 = 0.25$. Tổng $5.25$.

Một thành phần giữ $4/5.25 = 76.2\%$. Hai thành phần giữ $5/5.25 = 95.2\%$. Vậy cần 2.

Theo Eckart–Young, sai số Frobenius là $\sqrt{5^2} = 5$.

**Ôn nếu sai:** ngày [07](../tuan-1-dai-so-tuyen-tinh/ngay-07-svd-pca.md).

</details>

### Phần B. Giải tích

**Câu 6 [T].** Cho $f(z) = \log(1 + e^z)$. Tính $f'$, $f''$, viết khai triển Taylor bậc 2 quanh 0 và ước lượng $f(0.4)$. $f$ có lồi không?

<details><summary>Lời giải</summary>

$f'(z) = \frac{e^z}{1 + e^z} = \sigma(z)$ và $f''(z) = \sigma(z)(1 - \sigma(z))$.

Tại 0: $f = \log 2$, $f' = 1/2$, $f'' = 1/4$. Vậy $f(z) \approx \log 2 + \frac{z}{2} + \frac{z^2}{8}$.

$f(0.4) \approx 0.69315 + 0.2 + 0.02 = 0.91315$. Giá trị đúng là $0.91302$.

$0 \lt \sigma \lt 1$ nên $f'' \gt 0$ với mọi $z$: $f$ lồi chặt.

**Ôn nếu sai:** ngày [08](../tuan-2-giai-tich/ngay-08-ham-so-gioi-han-dao-ham.md), [09](../tuan-2-giai-tich/ngay-09-chuoi-taylor-cuc-tri.md).

</details>

**Câu 7 [T].** Cho $f(x, y) = x^2y + y^2$. Tại $(1, 2)$, tính gradient, đạo hàm theo hướng của vector $(3, 4)$ và tốc độ tăng lớn nhất.

<details><summary>Lời giải</summary>

$\nabla f = (2xy,\ x^2 + 2y)^\top = (4,\ 5)^\top$.

Chuẩn hoá hướng: $\mathbf{u} = (0.6,\ 0.8)^\top$. $D_{\mathbf{u}}f = 4 \cdot 0.6 + 5 \cdot 0.8 = 6.4$.

Tốc độ tăng lớn nhất là $\lVert \nabla f \rVert = \sqrt{41} \approx 6.403$, theo hướng $(4, 5)^\top/\sqrt{41}$.

Quên chuẩn hoá $(3, 4)$ sẽ ra 32, là đáp án sai.

**Ôn nếu sai:** ngày [11](../tuan-2-giai-tich/ngay-11-dao-ham-rieng-gradient.md).

</details>

**Câu 8 [T].** Tìm và phân loại các điểm dừng của $f(x, y) = x^3 - 3x + y^2$. Cực tiểu tìm được có phải toàn cục không?

<details><summary>Lời giải</summary>

$\nabla f = (3x^2 - 3,\ 2y)^\top = \mathbf{0}$ cho $(1, 0)$ và $(-1, 0)$.

Hessian là ma trận đường chéo với $6x$ và $2$.

- $(1, 0)$: trị riêng $6, 2$ đều dương, cực tiểu địa phương, $f = -2$.
- $(-1, 0)$: trị riêng $-6, 2$ trái dấu, điểm yên ngựa.

Không phải toàn cục: $f(x, 0) \to -\infty$ khi $x \to -\infty$.

**Ôn nếu sai:** ngày [12](../tuan-2-giai-tich/ngay-12-jacobian-hessian.md).

</details>

**Câu 9 [K].** Cho $L(\mathbf{w}) = \frac{1}{n}\lVert \mathbf{X}\mathbf{w} - \mathbf{y} \rVert^2 + \lambda\lVert \mathbf{w} \rVert^2$ với $\lambda \gt 0$. Suy ra gradient, Hessian và nghiệm tối ưu. Kiểm tra cỡ của từng đại lượng.

<details><summary>Lời giải</summary>

Đặt $\mathbf{e} = \mathbf{X}\mathbf{w} - \mathbf{y}$, có Jacobian theo $\mathbf{w}$ là $\mathbf{X}$. Quy tắc chuỗi cho $\nabla \lVert \mathbf{e} \rVert^2 = \mathbf{X}^\top(2\mathbf{e})$. Vậy

$\displaystyle \nabla L = \frac{2}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + 2\lambda\mathbf{w}, \qquad \mathbf{H} = \frac{2}{n}\mathbf{X}^\top\mathbf{X} + 2\lambda\mathbf{I}$

$\mathbf{H}$ xác định dương nên $L$ lồi chặt, điểm dừng là cực tiểu toàn cục duy nhất. Cho $\nabla L = \mathbf{0}$:

$\displaystyle \hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$

Cỡ: $\mathbf{X}^\top$ là $d \times n$, $\mathbf{e}$ là $n \times 1$, nên gradient là $d \times 1$, cùng cỡ $\mathbf{w}$. Hệ số $n\lambda$ xuất hiện vì loss lấy trung bình.

**Ôn nếu sai:** ngày [13](../tuan-2-giai-tich/ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md).

</details>

**Câu 10 [U].** Mạng $a = \mathrm{ReLU}(w_1x + b_1)$, $\hat{y} = w_2a$, $L = (\hat{y} - y)^2$ với $x = 2$, $y = 1$, $w_1 = 1$, $w_2 = 3$.
(a) Với $b_1 = -1$, tính mọi gradient. (b) Với $b_1 = -3$, gradient theo $w_1$ là bao nhiêu và điều đó nói gì?

<details><summary>Lời giải</summary>

(a) Forward: $u = 2 - 1 = 1$, $a = 1$, $\hat{y} = 3$, $L = 4$.

Backward: $\partial L/\partial\hat{y} = 2(3 - 1) = 4$; $\partial L/\partial w_2 = 4a = 4$; $\partial L/\partial a = 4w_2 = 12$; $u \gt 0$ nên $\partial L/\partial u = 12$; $\partial L/\partial w_1 = 12x = 24$; $\partial L/\partial b_1 = 12$.

(b) $u = -1$, $a = 0$, $\hat{y} = 0$, $L = 1$. Đạo hàm ReLU tại $u \lt 0$ bằng 0, nên $\partial L/\partial w_1 = \partial L/\partial b_1 = 0$, dù $L \gt 0$. Mẫu này không cập nhật được nơ-ron. Nếu mọi mẫu đều rơi vào vùng đó, nơ-ron "chết" (dying ReLU).

**Ôn nếu sai:** ngày [08](../tuan-2-giai-tich/ngay-08-ham-so-gioi-han-dao-ham.md), [14](../tuan-2-giai-tich/ngay-14-lan-truyen-nguoc.md).

</details>

### Phần C. Xác suất

**Câu 11 [U].** Mô hình sàng lọc bệnh có độ nhạy 95%, độ đặc hiệu 90%, tỉ lệ mắc 1%. (a) Tính xác suất mắc bệnh khi kết quả dương tính. (b) Làm hai lần đều dương tính, giả sử hai lần độc lập có điều kiện theo tình trạng bệnh. Xác suất mắc bệnh là bao nhiêu?

<details><summary>Lời giải</summary>

(a) Theo Bayes, với $D$ là mắc bệnh:

$\displaystyle P(D \mid +) = \frac{0.95 \cdot 0.01}{0.95 \cdot 0.01 + 0.10 \cdot 0.99} = \frac{0.0095}{0.1085} \approx 0.088$

(b) Độc lập có điều kiện cho $P(++ \mid D) = 0.95^2 = 0.9025$ và $P(++ \mid \bar{D}) = 0.1^2 = 0.01$:

$\displaystyle P(D \mid ++) = \frac{0.9025 \cdot 0.01}{0.9025 \cdot 0.01 + 0.01 \cdot 0.99} = \frac{0.009025}{0.018925} \approx 0.477$

Tỉ lệ mắc thấp nên phần lớn ca dương tính là dương tính giả. Trong thực tế hai lần xét nghiệm thường không độc lập có điều kiện, nên (b) có thể lạc quan.

**Ôn nếu sai:** ngày [15](../tuan-3-xac-suat/ngay-15-bien-co-xac-suat.md), [16](../tuan-3-xac-suat/ngay-16-xac-suat-co-dieu-kien-bayes.md).

</details>

**Câu 12 [T].** Biến $X$ có mật độ $p(x) = cx$ trên $[0, 1]$, bằng 0 ở ngoài. Tìm $c$, $\mathbb{E}[X]$, $\mathrm{Var}(X)$ và $P(X \gt 0.5)$.

<details><summary>Lời giải</summary>

$\int_0^1 cx dx = c/2 = 1$ nên $c = 2$.

$\mathbb{E}[X] = \int_0^1 2x^2 dx = 2/3$. $\mathbb{E}[X^2] = \int_0^1 2x^3 dx = 1/2$. $\mathrm{Var}(X) = 1/2 - 4/9 = 1/18 \approx 0.0556$.

$P(X \gt 0.5) = \int_{0.5}^1 2x dx = 1 - 0.25 = 0.75$.

Lưu ý $p(1) = 2 \gt 1$: mật độ không phải xác suất.

**Ôn nếu sai:** ngày [10](../tuan-2-giai-tich/ngay-10-tich-phan.md), [17](../tuan-3-xac-suat/ngay-17-bien-ngau-nhien-phan-phoi.md), [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md).

</details>

**Câu 13 [K].** Hiệp phương sai bằng 0 có kéo theo độc lập không? Chứng minh hoặc cho phản ví dụ. Khi nào thì có?

<details><summary>Lời giải</summary>

Không. Lấy $X \sim \mathcal{N}(0, 1)$, $Y = X^2$. Khi đó $\mathrm{Cov}(X, Y) = \mathbb{E}[X^3] - \mathbb{E}[X]\mathbb{E}[X^2] = 0 - 0 = 0$ vì mật độ đối xứng. Nhưng $Y$ được xác định hoàn toàn bởi $X$, nên hai biến phụ thuộc.

Chiều ngược lại đúng: độc lập và có moment bậc hai hữu hạn thì hiệp phương sai bằng 0.

Nếu $(X, Y)$ có phân phối **đồng thời** Gauss thì hiệp phương sai bằng 0 kéo theo độc lập. Từng biến có phân phối chuẩn thôi chưa đủ.

**Ôn nếu sai:** ngày [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md), [19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md).

</details>

**Câu 14 [U].** Mô hình có xác suất đúng thật là 0.9. Tính sai số chuẩn của accuracy trên 400 mẫu test độc lập. Muốn sai số chuẩn còn 0.005 thì cần bao nhiêu mẫu?

<details><summary>Lời giải</summary>

Mỗi mẫu là Bernoulli, phương sai $0.9 \cdot 0.1 = 0.09$. Sai số chuẩn $\sqrt{0.09/400} = 0.015$.

Cần $\sqrt{0.09/n} = 0.005$, tức $n = 0.09/0.000025 = 3600$.

Giảm sai số 3 lần cần gấp 9 lần dữ liệu, vì sai số tỉ lệ với $1/\sqrt{n}$.

**Ôn nếu sai:** ngày [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md), [20](../tuan-3-xac-suat/ngay-20-luat-so-lon-gioi-han-trung-tam.md).

</details>

**Câu 15 [K].** Cho $p = (0.5, 0.25, 0.25)$ và $q$ đều trên ba lớp. Tính $H(p)$, $H(p, q)$, $D_{KL}(p \Vert q)$ theo bit. Vì sao khi huấn luyện, cực tiểu cross-entropy cũng là cực tiểu KL?

<details><summary>Lời giải</summary>

$H(p) = 0.5 \cdot 1 + 2 \cdot 0.25 \cdot 2 = 1.5$ bit.

$H(p, q) = \log_2 3 \approx 1.585$ bit, vì $-\log_2 q$ bằng nhau ở mọi lớp.

$D_{KL}(p \Vert q) = 1.585 - 1.5 = 0.085$ bit, không âm.

$H(p, q) = H(p) + D_{KL}(p \Vert q)$. Phân phối nhãn $p$ không phụ thuộc tham số mô hình, nên $H(p)$ là hằng số khi tối ưu $q$. Với nhãn one-hot, $H(p) = 0$ và hai đại lượng bằng nhau.

**Ôn nếu sai:** ngày [21](../tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md).

</details>

### Phần D. Thống kê và tối ưu

**Câu 16 [T].** Mẫu độc lập $1, 2, 3, 6$ từ phân phối mũ $p(x) = \lambda e^{-\lambda x}$, $x \ge 0$. Tìm MLE của $\lambda$. Tính thêm phương sai mẫu không chệch.

<details><summary>Lời giải</summary>

Log-likelihood $\ell(\lambda) = n\log\lambda - \lambda\sum_i x_i$. Đạo hàm $n/\lambda - \sum_i x_i = 0$ cho $\hat{\lambda} = 1/\bar{x}$.

$\bar{x} = 12/4 = 3$ nên $\hat{\lambda} = 1/3$. $\ell''(\lambda) = -n/\lambda^2 \lt 0$ nên đây là cực đại toàn cục.

$s^2 = \frac{4 + 1 + 0 + 9}{4 - 1} = 14/3 \approx 4.67$.

**Ôn nếu sai:** ngày [22](../tuan-4-thong-ke-toi-uu/ngay-22-thong-ke-mo-ta-uoc-luong.md), [23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md).

</details>

**Câu 17 [K].** (a) Mô hình $y_i = \mathbf{x}_ i^\top\mathbf{w} + \varepsilon_i$, nhiễu độc lập $\mathcal{N}(0, \sigma^2)$, prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$. Chứng minh MAP tương đương ridge và tìm hệ số phạt. (b) Trong hồi quy logistic, hệ số của một đặc trưng là 0.7. Diễn giải con số này.

<details><summary>Lời giải</summary>

(a) Bỏ các hằng số, âm log-posterior là

$\displaystyle \frac{1}{2\sigma^2}\lVert \mathbf{y} - \mathbf{X}\mathbf{w} \rVert^2 + \frac{1}{2\tau^2}\lVert \mathbf{w} \rVert^2$

Nhân với $2\sigma^2 \gt 0$ không đổi nghiệm: $\lVert \mathbf{y} - \mathbf{X}\mathbf{w} \rVert^2 + \frac{\sigma^2}{\tau^2}\lVert \mathbf{w} \rVert^2$. Đây là ridge với hệ số phạt $\sigma^2/\tau^2$. Prior càng hẹp thì phạt càng mạnh. Nếu loss lấy trung bình như câu 9, hệ số là $\sigma^2/(n\tau^2)$.

(b) Khi đặc trưng tăng 1 đơn vị và giữ nguyên các đặc trưng khác, odds của lớp 1 nhân với $e^{0.7} \approx 2.01$. Đó không phải là xác suất tăng gấp đôi: từ xác suất 0.5 (odds 1), xác suất mới là $2.01/3.01 \approx 0.67$.

**Ôn nếu sai:** ngày [23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md), [26](../tuan-4-thong-ke-toi-uu/ngay-26-hoi-quy-goc-nhin-thong-ke.md).

</details>

**Câu 18 [U].** Hai mô hình chấm trên cùng tập test. Có 12 mẫu chỉ B đúng, 3 mẫu chỉ A đúng. (a) Tính p-value McNemar chính xác hai phía. (b) Đây là một trong 4 phép so sánh đã làm. Theo Bonferroni với mức 5% thì kết luận gì? (c) p-value này có phải là xác suất hai mô hình tốt như nhau không?

<details><summary>Lời giải</summary>

(a) Dưới $H_0$, số mẫu nghiêng về A theo $\mathrm{Bin}(15, 1/2)$:

$\displaystyle p = 2 \cdot \frac{\binom{15}{0} + \binom{15}{1} + \binom{15}{2} + \binom{15}{3}}{2^{15}} = 2 \cdot \frac{1 + 15 + 105 + 455}{32768} \approx 0.035$

(b) Ngưỡng là $0.05/4 = 0.0125$. $0.035 \gt 0.0125$ nên chưa bác bỏ $H_0$. Điều đó không chứng minh hai mô hình bằng nhau; nó chỉ nói bằng chứng chưa đủ.

(c) Không. p-value là xác suất thu được kết quả lệch ít nhất như đã thấy, **nếu** $H_0$ đúng. Nó không phải $P(H_0 \mid \mathrm{data})$.

**Ôn nếu sai:** ngày [24](../tuan-4-thong-ke-toi-uu/ngay-24-khoang-tin-cay-bootstrap.md), [25](../tuan-4-thong-ke-toi-uu/ngay-25-kiem-dinh-gia-thuyet.md).

</details>

**Câu 19 [T].** Chạy gradient descent trên $f(\mathbf{w}) = \frac{1}{2}(w_1^2 + 9w_2^2)$. (a) $\eta$ nào làm thuật toán hội tụ từ mọi điểm đầu? (b) $\eta$ nào cho hệ số co xấu nhất nhỏ nhất? (c) Đi một bước từ $(1, 1)$ với $\eta$ đó.

<details><summary>Lời giải</summary>

(a) Mỗi bước: $w_1 \leftarrow (1 - \eta)w_1$, $w_2 \leftarrow (1 - 9\eta)w_2$. Hội tụ khi và chỉ khi $\lvert 1 - \eta \rvert \lt 1$ và $\lvert 1 - 9\eta \rvert \lt 1$, tức $0 \lt \eta \lt 2/9$.

(b) Cực tiểu $\max(\lvert 1 - \eta \rvert, \lvert 1 - 9\eta \rvert)$: cân bằng $1 - \eta = 9\eta - 1$, được $\eta = 2/(1 + 9) = 0.2$, hệ số co $0.8 = (\kappa - 1)/(\kappa + 1)$ với số điều kiện $\kappa = 9$.

(c) $\nabla f = (1, 9)^\top$, điểm mới $(1 - 0.2,\ 1 - 1.8)^\top = (0.8,\ -0.8)^\top$. $w_2$ đổi dấu: đây là dạng đi zigzag trong [hình tổng quan](../README.md).

**Ôn nếu sai:** ngày [06](../tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md), [27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md).

</details>

**Câu 20 [T].** Tìm cực tiểu của $f(x, y) = x^2 + 2y^2$ với ràng buộc $x + y = 3$ bằng nhân tử Lagrange. Vì sao đây là cực tiểu toàn cục?

<details><summary>Lời giải</summary>

Đặt $g(x, y) = x + y - 3$. $\nabla f = \lambda\nabla g$ cho $2x = \lambda$ và $4y = \lambda$, suy ra $x = 2y$.

Thay vào ràng buộc: $3y = 3$, nên $y = 1$, $x = 2$, $\lambda = 4$, $f = 4 + 2 = 6$.

$f$ lồi chặt (Hessian đường chéo $2, 4$) và tập ràng buộc là đường thẳng, một tập lồi. Với bài toán lồi, điểm thoả điều kiện Lagrange là cực tiểu toàn cục, và lồi chặt cho tính duy nhất.

Kiểm lại: điểm $(1.9,\ 1.1)$ cho $3.61 + 2.42 = 6.03 \gt 6$.

**Ôn nếu sai:** ngày [27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md), [28](../tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md).

</details>

## 3. Kiểm lại đáp án bằng NumPy

```python
from math import comb
import numpy as np

w, *_ = np.linalg.lstsq(np.c_[np.ones(3), [0, 1, 2]], np.array([1, 2, 4]), rcond=None)
print("Câu 2:", w.round(4))
print("Câu 3:", np.linalg.eigvalsh([[2, 1], [1, 2]]).round(4))
var = np.array([20, 10, 5])**2 / 100
print("Câu 5:", (var.cumsum() / var.sum()).round(3))
print("Câu 6:", round(np.log(2) + 0.2 + 0.02, 5), round(np.logaddexp(0, 0.4), 5))
print("Câu 11:", round(0.0095 / 0.1085, 3), round(0.009025 / 0.018925, 3))
print("Câu 18:", round(2 * sum(comb(15, i) for i in range(4)) / 2**15, 4))
```

```text
Câu 2: [0.8333 1.5   ]
Câu 3: [1. 3.]
Câu 5: [0.762 0.952 1.   ]
Câu 6: 0.91315 0.91302
Câu 11: 0.088 0.477
Câu 18: 0.0352
```

## 4. Thang tự chấm

Mỗi câu 5 điểm: 2 điểm kết quả đúng, 2 điểm lập luận đủ bước, 1 điểm nêu đúng điều kiện hoặc diễn giải. Sai số học nhưng lập luận đúng thì chỉ mất 2 điểm kết quả.

| Điểm | Ý nghĩa | Việc tiếp theo |
|---|---|---|
| 85–100 | Nắm chắc | Mở rộng [dự án ngày 29](ngay-29-du-an-tong-hop.md): thêm lớp ẩn, mini-batch, weight decay |
| 70–84 | Khá | Ôn các ngày ghi ở câu sai, làm lại câu đó sau 3 ngày |
| 50–69 | Còn lỗ hổng | Học lại phần có điểm thấp nhất trước, làm lại bài tập của tuần đó |
| Dưới 50 | Cần học lại nền | Bắt đầu từ phần A rồi B, vì C và D dựa vào chúng |

Xem điểm từng phần, mỗi phần tối đa 25. Phần nào dưới 15 thì ôn theo bảng:

| Phần yếu | Ôn trước | Rồi đến |
|---|---|---|
| A. Đại số tuyến tính | [02](../tuan-1-dai-so-tuyen-tinh/ngay-02-tich-vo-huong-chuan.md), [04](../tuan-1-dai-so-tuyen-tinh/ngay-04-he-phuong-trinh-hang.md), [05](../tuan-1-dai-so-tuyen-tinh/ngay-05-hinh-chieu-binh-phuong-toi-thieu.md) | [06](../tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md), [07](../tuan-1-dai-so-tuyen-tinh/ngay-07-svd-pca.md) |
| B. Giải tích | [08](../tuan-2-giai-tich/ngay-08-ham-so-gioi-han-dao-ham.md), [11](../tuan-2-giai-tich/ngay-11-dao-ham-rieng-gradient.md) | [12](../tuan-2-giai-tich/ngay-12-jacobian-hessian.md), [13](../tuan-2-giai-tich/ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md), [14](../tuan-2-giai-tich/ngay-14-lan-truyen-nguoc.md) |
| C. Xác suất | [16](../tuan-3-xac-suat/ngay-16-xac-suat-co-dieu-kien-bayes.md), [17](../tuan-3-xac-suat/ngay-17-bien-ngau-nhien-phan-phoi.md), [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md) | [19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md), [20](../tuan-3-xac-suat/ngay-20-luat-so-lon-gioi-han-trung-tam.md), [21](../tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md) |
| D. Thống kê và tối ưu | [22](../tuan-4-thong-ke-toi-uu/ngay-22-thong-ke-mo-ta-uoc-luong.md), [23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md), [27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md) | [24](../tuan-4-thong-ke-toi-uu/ngay-24-khoang-tin-cay-bootstrap.md), [25](../tuan-4-thong-ke-toi-uu/ngay-25-kiem-dinh-gia-thuyet.md), [26](../tuan-4-thong-ke-toi-uu/ngay-26-hoi-quy-goc-nhin-thong-ke.md), [28](../tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md) |

Nếu chủ yếu sai câu **[K]**, hãy tập giải thích lại định nghĩa bằng lời. Nếu chủ yếu sai câu **[T]**, hãy tính lại các ví dụ tay. Nếu chủ yếu sai câu **[U]**, hãy đọc lại mục "Ứng dụng trong ML" của các ngày liên quan.

---

Bài trước: [Ngày 29, dự án tổng hợp](ngay-29-du-an-tong-hop.md) · [Lộ trình](../lo-trinh.md) · [Trang chủ](../README.md)
