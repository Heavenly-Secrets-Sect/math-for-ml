# Bảng công thức

Ký hiệu theo [ky-hieu.md](ky-hieu.md): $\mathbf{X}$ có $n$ hàng mẫu và $d$ cột đặc trưng, vector là vector cột, gradient cùng cỡ với tham số. Cột cuối là ngày học.

## Đại số tuyến tính

| Khái niệm | Công thức | Điều kiện, ghi chú | Ngày |
|---|---|---|---|
| Độc lập tuyến tính | $\sum_i c_i \mathbf{v}_ i = \mathbf{0} \Rightarrow$ mọi $c_i = 0$ | | [01](../tuan-1-dai-so-tuyen-tinh/ngay-01-vector.md) |
| Chuẩn | $\lVert \mathbf{x} \rVert_1 = \sum_i \lvert x_i \rvert$, $\lVert \mathbf{x} \rVert_2 = \sqrt{\mathbf{x}^\top \mathbf{x}}$, $\lVert \mathbf{x} \rVert_\infty = \max_i \lvert x_i \rvert$ | | [02](../tuan-1-dai-so-tuyen-tinh/ngay-02-tich-vo-huong-chuan.md) |
| Cosine | $\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\lVert \mathbf{x} \rVert \lVert \mathbf{y} \rVert}$ | Hai vector khác $\mathbf{0}$ | [02](../tuan-1-dai-so-tuyen-tinh/ngay-02-tich-vo-huong-chuan.md) |
| Cauchy–Schwarz | $\lvert \mathbf{x}^\top \mathbf{y} \rvert \le \lVert \mathbf{x} \rVert \lVert \mathbf{y} \rVert$ | Dấu bằng khi phụ thuộc tuyến tính | [02](../tuan-1-dai-so-tuyen-tinh/ngay-02-tich-vo-huong-chuan.md) |
| Chuyển vị, nghịch đảo của tích | $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top \mathbf{A}^\top$, $(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$ | Công thức sau cần $\mathbf{A}, \mathbf{B}$ khả nghịch | [03](../tuan-1-dai-so-tuyen-tinh/ngay-03-ma-tran-bien-doi-tuyen-tinh.md), [04](../tuan-1-dai-so-tuyen-tinh/ngay-04-he-phuong-trinh-hang.md) |
| Định thức | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A} \det\mathbf{B}$ | Ma trận vuông | [03](../tuan-1-dai-so-tuyen-tinh/ngay-03-ma-tran-bien-doi-tuyen-tinh.md) |
| Hạng và số chiều nhân | $\mathrm{rank}(\mathbf{A}) + \dim \mathrm{Null}(\mathbf{A}) = d$ | $\mathbf{A}$ có $d$ cột | [04](../tuan-1-dai-so-tuyen-tinh/ngay-04-he-phuong-trinh-hang.md) |
| Bình phương tối thiểu | $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$ | Nghiệm duy nhất khi $\mathrm{rank}(\mathbf{X}) = d$ | [05](../tuan-1-dai-so-tuyen-tinh/ngay-05-hinh-chieu-binh-phuong-toi-thieu.md) |
| Ma trận chiếu | $\mathbf{P} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$ | $\mathbf{P}^2 = \mathbf{P} = \mathbf{P}^\top$ | [05](../tuan-1-dai-so-tuyen-tinh/ngay-05-hinh-chieu-binh-phuong-toi-thieu.md) |
| Định lý phổ | $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ | $\mathbf{A}$ thực, đối xứng; $\mathbf{Q}$ trực giao | [06](../tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md) |
| SVD | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, $\sigma_i^2$ là trị riêng của $\mathbf{A}^\top\mathbf{A}$ | Mọi ma trận | [07](../tuan-1-dai-so-tuyen-tinh/ngay-07-svd-pca.md) |
| Eckart–Young | $\lVert \mathbf{A} - \mathbf{A}_ k \rVert_F^2 = \sum_{i \gt k} \sigma_i^2$ | $\mathbf{A}_ k$ giữ $k$ giá trị kỳ dị lớn nhất | [07](../tuan-1-dai-so-tuyen-tinh/ngay-07-svd-pca.md) |
| PCA | Phương sai thành phần $i$ là $\sigma_i^2/(n-1)$ | $\mathbf{X}$ đã trừ trung bình cột | [07](../tuan-1-dai-so-tuyen-tinh/ngay-07-svd-pca.md) |

Trong ba dòng cuối, $\boldsymbol{\Sigma}$ và $\sigma_i$ là giá trị kỳ dị, không phải hiệp phương sai hay độ lệch chuẩn.

## Giải tích

| Khái niệm | Công thức | Điều kiện, ghi chú | Ngày |
|---|---|---|---|
| Đạo hàm | $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ | Khi giới hạn tồn tại | [08](../tuan-2-giai-tich/ngay-08-ham-so-gioi-han-dao-ham.md) |
| Hàm kích hoạt | $\sigma' = \sigma(1 - \sigma)$, $\tanh' = 1 - \tanh^2$ | ReLU không khả vi tại 0 | [08](../tuan-2-giai-tich/ngay-08-ham-so-gioi-han-dao-ham.md) |
| Taylor bậc 2 | $f(x+h) \approx f(x) + f'(x)h + \frac{1}{2}f''(x)h^2$ | $h$ nhỏ, $f$ khả vi hai lần tại $x$ | [09](../tuan-2-giai-tich/ngay-09-chuoi-taylor-cuc-tri.md) |
| Bước Newton | $x \leftarrow x - f'(x)/f''(x)$ | Tìm cực tiểu, $f''(x) \gt 0$ | [09](../tuan-2-giai-tich/ngay-09-chuoi-taylor-cuc-tri.md) |
| Định lý cơ bản | $\int_a^b f(x) dx = F(b) - F(a)$ | $f$ liên tục, $F' = f$ | [10](../tuan-2-giai-tich/ngay-10-tich-phan.md) |
| Tích phân Gauss | $\int_{-\infty}^{\infty} e^{-x^2/2} dx = \sqrt{2\pi}$ | | [10](../tuan-2-giai-tich/ngay-10-tich-phan.md) |
| Đạo hàm theo hướng | $D_{\mathbf{u}}f = \nabla f^\top \mathbf{u}$ | $f$ khả vi, $\lVert \mathbf{u} \rVert = 1$ | [11](../tuan-2-giai-tich/ngay-11-dao-ham-rieng-gradient.md) |
| Taylor nhiều biến | $f(\mathbf{x}+\mathbf{h}) \approx f + \nabla f^\top\mathbf{h} + \frac{1}{2}\mathbf{h}^\top\mathbf{H}\mathbf{h}$ | $f$ có đạo hàm riêng bậc 2 liên tục | [12](../tuan-2-giai-tich/ngay-12-jacobian-hessian.md) |
| Điểm dừng | $\mathbf{H}$ xác định dương: cực tiểu chặt; có trị riêng trái dấu: yên ngựa | $\nabla f = \mathbf{0}$; $\mathbf{H}$ suy biến có thể không kết luận được | [12](../tuan-2-giai-tich/ngay-12-jacobian-hessian.md) |
| Dạng tuyến tính, toàn phương | $\nabla(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$, $\nabla(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | | [13](../tuan-2-giai-tich/ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md) |
| Gradient MSE | $\frac{2}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | $L = \frac{1}{n}\lVert \mathbf{X}\mathbf{w} - \mathbf{y} \rVert^2$ | [13](../tuan-2-giai-tich/ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md) |
| Gradient logistic | $\frac{1}{n}\mathbf{X}^\top(\sigma(\mathbf{X}\mathbf{w}) - \mathbf{y})$ | Cross-entropy trung bình, $y_i \in \lbrace 0, 1 \rbrace$ | [13](../tuan-2-giai-tich/ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md) |
| Quy tắc chuỗi | $\nabla_{\mathbf{x}} L = \mathbf{J}^\top \nabla_{\mathbf{y}} L$ | $\mathbf{y} = g(\mathbf{x})$, $\mathbf{J} = \partial\mathbf{y}/\partial\mathbf{x}$ | [13](../tuan-2-giai-tich/ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md), [14](../tuan-2-giai-tich/ngay-14-lan-truyen-nguoc.md) |
| Backprop lớp linear | $\nabla_{\mathbf{W}} L = \mathbf{H}^\top\mathbf{D}$, $\nabla_{\mathbf{H}} L = \mathbf{D}\mathbf{W}^\top$ | $\mathbf{A} = \mathbf{H}\mathbf{W}$, $\mathbf{D} = \partial L/\partial\mathbf{A}$, mỗi hàng một mẫu | [14](../tuan-2-giai-tich/ngay-14-lan-truyen-nguoc.md) |

## Xác suất

| Khái niệm | Công thức | Điều kiện, ghi chú | Ngày |
|---|---|---|---|
| Hợp hai biến cố | $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ | | [15](../tuan-3-xac-suat/ngay-15-bien-co-xac-suat.md) |
| Độc lập | $P(A \cap B) = P(A)P(B)$ | Khác với xung khắc | [15](../tuan-3-xac-suat/ngay-15-bien-co-xac-suat.md) |
| Bayes | $P(A \mid B) = \frac{P(B \mid A)P(A)}{P(B)}$ | $P(B) \gt 0$ | [16](../tuan-3-xac-suat/ngay-16-xac-suat-co-dieu-kien-bayes.md) |
| Xác suất toàn phần | $P(B) = \sum_i P(B \mid A_i)P(A_i)$ | $A_i$ là phân hoạch, $P(A_i) \gt 0$ | [16](../tuan-3-xac-suat/ngay-16-xac-suat-co-dieu-kien-bayes.md) |
| Bernoulli, nhị thức | $\mathbb{E} = p$, $\mathrm{Var} = p(1-p)$; $\mathbb{E} = np$, $\mathrm{Var} = np(1-p)$ | | [17](../tuan-3-xac-suat/ngay-17-bien-ngau-nhien-phan-phoi.md), [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md) |
| Poisson, mũ | $\mathbb{E} = \mathrm{Var} = \lambda$; $\mathbb{E} = 1/\lambda$, $\mathrm{Var} = 1/\lambda^2$ | $\lambda$ của phân phối mũ là tốc độ | [17](../tuan-3-xac-suat/ngay-17-bien-ngau-nhien-phan-phoi.md), [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md) |
| Mật độ chuẩn | $\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ | $\sigma \gt 0$ | [17](../tuan-3-xac-suat/ngay-17-bien-ngau-nhien-phan-phoi.md) |
| Kỳ vọng tuyến tính | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ | Không cần độc lập | [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md) |
| Phương sai | $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mathbb{E}[X]^2$ | Moment bậc hai hữu hạn | [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md) |
| Phương sai của tổng | $\mathrm{Var}(X+Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\mathrm{Cov}(X,Y)$ | | [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md), [19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md) |
| Jensen | $f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$ | $f$ lồi | [18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md) |
| Biến đổi tuyến tính | $\mathrm{Cov}(\mathbf{A}\mathbf{x}) = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top$ | $\mathbf{A}$ không ngẫu nhiên | [19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md) |
| Khoảng cách Mahalanobis | $\sqrt{(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})}$ | $\boldsymbol{\Sigma}$ xác định dương | [19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md) |
| Chebyshev | $P(\lvert X - \mu \rvert \ge k\sigma) \le 1/k^2$ | $0 \lt \sigma \lt \infty$, $k \gt 0$ | [20](../tuan-3-xac-suat/ngay-20-luat-so-lon-gioi-han-trung-tam.md) |
| Giới hạn trung tâm | $\sqrt{n}(\bar{X}_ n - \mu)/\sigma \to \mathcal{N}(0, 1)$ theo phân phối | i.i.d., $0 \lt \sigma^2 \lt \infty$ | [20](../tuan-3-xac-suat/ngay-20-luat-so-lon-gioi-han-trung-tam.md) |
| Entropy, cross-entropy | $H(p) = -\sum_x p\log p$, $H(p,q) = -\sum_x p\log q$ | Rời rạc | [21](../tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md) |
| KL | $D_{KL}(p \Vert q) = H(p,q) - H(p) \ge 0$ | Hữu hạn khi $q \gt 0$ ở mọi nơi $p \gt 0$ | [21](../tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md) |
| Softmax | $s_i = e^{z_i}/\sum_j e^{z_j}$ | Không đổi khi cộng hằng số vào mọi $z_i$ | [12](../tuan-2-giai-tich/ngay-12-jacobian-hessian.md), [21](../tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md) |

## Thống kê và tối ưu

| Khái niệm | Công thức | Điều kiện, ghi chú | Ngày |
|---|---|---|---|
| Phương sai mẫu | $s^2 = \frac{1}{n-1}\sum_i (x_i - \bar{x})^2$ | Không chệch khi i.i.d., $n \ge 2$ | [22](../tuan-4-thong-ke-toi-uu/ngay-22-thong-ke-mo-ta-uoc-luong.md) |
| Bias–variance | $\mathrm{MSE}(\hat{\theta}) = \mathrm{Bias}(\hat{\theta})^2 + \mathrm{Var}(\hat{\theta})$ | | [22](../tuan-4-thong-ke-toi-uu/ngay-22-thong-ke-mo-ta-uoc-luong.md) |
| MLE | $\hat{\theta} = \arg\max_\theta \sum_i \log p(x_i \mid \theta)$ | Mẫu độc lập | [23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md) |
| MAP | $\hat{\theta} = \arg\max_\theta [\sum_i \log p(x_i \mid \theta) + \log p(\theta)]$ | Prior Gauss cho phạt L2 | [23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md) |
| Khoảng t | $\bar{x} \pm t_{n-1, 1-\alpha/2}  s/\sqrt{n}$ | Mẫu i.i.d. chuẩn, hoặc xấp xỉ khi $n$ lớn | [24](../tuan-4-thong-ke-toi-uu/ngay-24-khoang-tin-cay-bootstrap.md) |
| Khoảng Wilson | $\left(\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}\right) / \left(1 + \frac{z^2}{n}\right)$ | Tỉ lệ, $z = 1.96$ cho 95% | [24](../tuan-4-thong-ke-toi-uu/ngay-24-khoang-tin-cay-bootstrap.md) |
| t-test cặp | $t = \bar{d}/(s_d/\sqrt{n})$, bậc tự do $n - 1$ | Hiệu $d_i$ độc lập, xấp xỉ chuẩn | [25](../tuan-4-thong-ke-toi-uu/ngay-25-kiem-dinh-gia-thuyet.md) |
| McNemar | $b \sim \mathrm{Bin}(b + c, 1/2)$ dưới $H_0$ | $b, c$: số mẫu chỉ một trong hai mô hình đúng; cố định $b + c$, cùng tập test | [25](../tuan-4-thong-ke-toi-uu/ngay-25-kiem-dinh-gia-thuyet.md) |
| Bonferroni | So từng p-value với $\alpha/m$ | $m$ kiểm định | [25](../tuan-4-thong-ke-toi-uu/ngay-25-kiem-dinh-gia-thuyet.md) |
| Hệ số hồi quy | $\mathrm{Var}(\hat{\mathbf{w}}) = \sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}$ | $\mathbf{X}$ cố định, đủ hạng cột; nhiễu không tương quan, phương sai $\sigma^2$ | [26](../tuan-4-thong-ke-toi-uu/ngay-26-hoi-quy-goc-nhin-thong-ke.md) |
| Odds ratio | $e^{w_j}$ khi $x_j$ tăng 1 | Logistic, giữ nguyên đặc trưng khác | [26](../tuan-4-thong-ke-toi-uu/ngay-26-hoi-quy-goc-nhin-thong-ke.md) |
| Hàm lồi | $f(t\mathbf{x} + (1-t)\mathbf{y}) \le t f(\mathbf{x}) + (1-t)f(\mathbf{y})$ | $0 \le t \le 1$, miền lồi | [27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md) |
| Gradient descent | $\mathbf{w} \leftarrow \mathbf{w} - \eta\nabla f(\mathbf{w})$ | $f$ là $L$-smooth, $0 \lt \eta \lt 2/L$ thì $f$ không tăng | [27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md) |
| Tốc độ hội tụ | $f(\mathbf{w}_ k) - f^\ast \le (1 - \mu/L)^k (f(\mathbf{w}_ 0) - f^\ast)$ | $f$ lồi mạnh $\mu$, $L$-smooth, $\eta = 1/L$ | [27](../tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md) |
| Momentum | $\mathbf{v} \leftarrow \beta\mathbf{v} + \mathbf{g}$, $\mathbf{w} \leftarrow \mathbf{w} - \eta\mathbf{v}$ | $0 \le \beta \lt 1$ | [28](../tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md) |
| Adam | $\mathbf{m} \leftarrow \beta_1\mathbf{m} + (1-\beta_1)\mathbf{g}$, $\mathbf{s} \leftarrow \beta_2\mathbf{s} + (1-\beta_2)\mathbf{g}^2$, $\mathbf{w} \leftarrow \mathbf{w} - \eta\hat{\mathbf{m}}/(\sqrt{\hat{\mathbf{s}}} + \epsilon)$ | $\mathbf{g} = \nabla f(\mathbf{w})$; $\hat{\mathbf{m}} = \mathbf{m}/(1-\beta_1^t)$, $\hat{\mathbf{s}} = \mathbf{s}/(1-\beta_2^t)$; bình phương, căn và chia theo từng thành phần | [28](../tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md) |
| Lagrange | $\nabla f + \nu\nabla h = \mathbf{0}$, $h = 0$ | Ràng buộc đẳng thức, $\nabla h \ne \mathbf{0}$; điều kiện cần | [28](../tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md) |

## Phụ lục

| Tên | Công thức | Điều kiện | Bài |
|---|---|---|---|
| Log-sum-exp | $m + \log\sum_i e^{z_i - m}$ | $m = \max_i z_i$ | [Bài](on-dinh-so.md) |
| Giả nghịch đảo | $\mathbf{A}^{+} = \mathbf{V}_ r\boldsymbol{\Sigma}_ r^{-1}\mathbf{U}_ r^\top$ | SVD rút gọn, chỉ giữ giá trị suy biến dương | [Bài](on-dinh-so.md) |
| Mahalanobis | $\sqrt{(\mathbf{x} - \boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})}$ | $\boldsymbol{\Sigma}$ xác định dương | [Bài](khoang-cach-va-so-chieu.md) |
| Khoảng cách Jaccard | $1 - \lvert A \cap B \rvert/\lvert A \cup B \rvert$ | $A \cup B$ khác rỗng | [Bài](khoang-cach-va-so-chieu.md) |
| ELBO | $\log p(\mathbf{x}) = \mathrm{ELBO} + \mathrm{KL}(q \Vert p(z \mid \mathbf{x}))$ | $q$ là phân phối của biến ẩn $z$ | [Bài](em-mo-hinh-tron.md) |
| Trách nhiệm GMM | $r_{ik} \propto \pi_k \mathcal{N}(\mathbf{x}_ i; \boldsymbol{\mu}_ k, \boldsymbol{\Sigma}_ k)$ | Chuẩn hoá để $\sum_k r_{ik} = 1$ | [Bài](em-mo-hinh-tron.md) |
| Cramér–Rao | $\mathrm{Var}(\hat{\theta}) \ge 1/(n I(\theta))$ | Ước lượng không chệch, điều kiện chính quy | [Bài](thong-tin-fisher-spearman-anova.md) |
| ANOVA | $F = (SS_B/(k-1))/(SS_W/(n-k))$ | Mẫu độc lập, chuẩn, cùng phương sai | [Bài](thong-tin-fisher-spearman-anova.md) |
| Ngưỡng mềm | $S(z, \lambda) = \mathrm{sign}(z)\max(\lvert z \rvert - \lambda, 0)$ | $\lambda \ge 0$ | [Bài](lasso-duoi-gradient.md) |
| Đối ngẫu yếu | $\inf_{\mathbf{x}} L(\mathbf{x}, \boldsymbol{\alpha}) \le p^\star$ | $\boldsymbol{\alpha} \ge \mathbf{0}$; bằng nhau tại cực đại nếu lồi và Slater | [Bài](kernel-doi-ngau-svm.md) |
| Kernel hợp lệ | $\mathbf{c}^\top\mathbf{K}\mathbf{c} \ge 0$ với mọi $\mathbf{c}$ | Đối xứng, mọi tập điểm hữu hạn | [Bài](kernel-doi-ngau-svm.md) |
| Phân phối dừng | $\boldsymbol{\pi}^\top\mathbf{P} = \boldsymbol{\pi}^\top$ | $\mathbf{P}$ có tổng hàng bằng 1 | [Bài](xich-markov-va-do-thi.md) |
| Laplacian | $\mathbf{x}^\top\mathbf{L}\mathbf{x} = \frac{1}{2}\sum_{i,j} W_{ij}(x_i - x_j)^2$ | $\mathbf{L} = \mathbf{D} - \mathbf{W}$, $\mathbf{W}$ đối xứng | [Bài](xich-markov-va-do-thi.md) |

---

[Trang chủ](../README.md) · [Lộ trình](../lo-trinh.md) · [Đề ôn cuối khoá](ngay-30-on-tap-cuoi-khoa.md)
