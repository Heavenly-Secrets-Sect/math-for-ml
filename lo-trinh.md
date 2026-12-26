# Lộ trình 30 ngày

Mỗi ngày một bài, dự kiến 1.5 đến 2 giờ: khoảng 45 phút đọc và xem hình, 30 phút tự tính ví dụ và chạy code, phần còn lại làm bài tập. Bận một ngày thì dời lịch, không nên bỏ bài vì bài sau dùng lại bài trước.

## Các chủ đề nối với nhau thế nào

```mermaid
flowchart TD
  A["Tuần 1<br/>Đại số tuyến tính"]:::la --> B["Tuần 2<br/>Giải tích"]:::gt
  A --> C["Tuần 3<br/>Xác suất"]:::xs
  B --> C
  C --> D["Tuần 4<br/>Thống kê"]:::tk
  B --> E["Tuần 4<br/>Tối ưu"]:::tu
  D --> E
  A --> P["PCA, hồi quy, embedding"]:::ml
  B --> N["Backpropagation"]:::ml
  C --> L["Cross-entropy, Naive Bayes, GMM"]:::ml
  D --> M["So sánh mô hình, khoảng tin cậy"]:::ml
  E --> T["Huấn luyện bằng SGD, Adam"]:::ml
  classDef la fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef gt fill:#f47230,color:#191919,stroke:#b8480f
  classDef xs fill:#00b894,color:#191919,stroke:#00705a
  classDef tk fill:#6a4ce2,color:#ffffff,stroke:#3f2a96
  classDef tu fill:#f2a600,color:#191919,stroke:#9a6900
  classDef ml fill:#f3f3f3,color:#191919,stroke:#9a9a9a
```

## Tuần 1: Đại số tuyến tính

| Ngày | Bài học | Nội dung | Dùng trong ML |
|---|---|---|---|
| 01 | [Vector và không gian vector](tuan-1-dai-so-tuyen-tinh/ngay-01-vector.md) | Tổ hợp tuyến tính, span, độc lập tuyến tính, cơ sở, số chiều | Biểu diễn dữ liệu, embedding |
| 02 | [Tích vô hướng, chuẩn, góc và khoảng cách](tuan-1-dai-so-tuyen-tinh/ngay-02-tich-vo-huong-chuan.md) | Chuẩn L1, L2, L∞, Cauchy–Schwarz, cosine, trực giao | k-NN, cosine similarity, L1 và L2 regularization |
| 03 | [Ma trận và phép biến đổi tuyến tính](tuan-1-dai-so-tuyen-tinh/ngay-03-ma-tran-bien-doi-tuyen-tinh.md) | Nhân ma trận, hợp biến đổi, định thức, ma trận đặc biệt | Lớp linear của mạng nơ-ron, xử lý theo batch |
| 04 | [Hệ phương trình tuyến tính, hạng, nghịch đảo](tuan-1-dai-so-tuyen-tinh/ngay-04-he-phuong-trinh-hang.md) | Khử Gauss, hạng, bốn không gian con, số điều kiện | Đa cộng tuyến, nghiệm không duy nhất |
| 05 | [Hình chiếu trực giao và bình phương tối thiểu](tuan-1-dai-so-tuyen-tinh/ngay-05-hinh-chieu-binh-phuong-toi-thieu.md) | Phương trình chuẩn, ma trận chiếu, Gram–Schmidt, QR | Hồi quy tuyến tính, ridge |
| 06 | [Trị riêng, vector riêng và chéo hoá](tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md) | Đa thức đặc trưng, định lý phổ, ma trận xác định dương, power iteration | PageRank, hình dạng mặt mất mát |
| 07 | [SVD và PCA](tuan-1-dai-so-tuyen-tinh/ngay-07-svd-pca.md) | SVD, xấp xỉ hạng thấp, Eckart–Young, PCA qua SVD | Giảm chiều, nén ảnh, LoRA |

Ôn tập và tự kiểm tra: [trang tuần 1](tuan-1-dai-so-tuyen-tinh/README.md).

## Tuần 2: Giải tích

| Ngày | Bài học | Nội dung | Dùng trong ML |
|---|---|---|---|
| 08 | [Hàm số, giới hạn, liên tục và đạo hàm](tuan-2-giai-tich/ngay-08-ham-so-gioi-han-dao-ham.md) | Định nghĩa đạo hàm, quy tắc tính, đạo hàm của hàm kích hoạt, sai phân số | Sigmoid, tanh, ReLU |
| 09 | [Khai triển Taylor và cực trị một biến](tuan-2-giai-tich/ngay-09-chuoi-taylor-cuc-tri.md) | Xấp xỉ bậc 1 và bậc 2, điều kiện cực trị, tính lồi một biến, Newton | Vì sao bước gradient làm giảm hàm mất mát |
| 10 | [Tích phân và ứng dụng](tuan-2-giai-tich/ngay-10-tich-phan.md) | Tổng Riemann, định lý cơ bản, đổi biến, từng phần, tích phân suy rộng và Gauss, tích phân bội | Diện tích dưới mật độ, AUC, Monte Carlo |
| 11 | [Đạo hàm riêng, gradient và đạo hàm theo hướng](tuan-2-giai-tich/ngay-11-dao-ham-rieng-gradient.md) | Mặt mức, hướng tăng nhanh nhất, mặt phẳng tiếp xúc, khả vi | Mặt mất mát, gradient của MSE |
| 12 | [Jacobian, Hessian và Taylor nhiều biến](tuan-2-giai-tich/ngay-12-jacobian-hessian.md) | Phân loại điểm dừng, điểm yên ngựa, độ cong | Softmax Jacobian, độ cong mặt mất mát |
| 13 | [Đạo hàm ma trận và quy tắc chuỗi](tuan-2-giai-tich/ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md) | Quy ước layout, các công thức thông dụng, quy tắc chuỗi nhiều biến, gradient check | Gradient của hồi quy tuyến tính và logistic |
| 14 | [Lan truyền ngược và đồ thị tính toán](tuan-2-giai-tich/ngay-14-lan-truyen-nguoc.md) | Forward và reverse mode, VJP, backprop cho MLP 2 lớp, vanishing gradient | Autograd, huấn luyện mạng nơ-ron |

Ôn tập và tự kiểm tra: [trang tuần 2](tuan-2-giai-tich/README.md).

## Tuần 3: Xác suất

| Ngày | Bài học | Nội dung | Dùng trong ML |
|---|---|---|---|
| 15 | [Biến cố, tiên đề xác suất và đếm](tuan-3-xac-suat/ngay-15-bien-co-xac-suat.md) | Không gian mẫu, tiên đề Kolmogorov, tổ hợp, độc lập | Sự kiện hiếm, chia tập dữ liệu |
| 16 | [Xác suất có điều kiện và định lý Bayes](tuan-3-xac-suat/ngay-16-xac-suat-co-dieu-kien-bayes.md) | Quy tắc nhân, xác suất toàn phần, Bayes, độc lập có điều kiện | Naive Bayes, xét nghiệm y khoa, base rate |
| 17 | [Biến ngẫu nhiên và các phân phối thông dụng](tuan-3-xac-suat/ngay-17-bien-ngau-nhien-phan-phoi.md) | PMF, PDF, CDF; Bernoulli, nhị thức, Poisson, đều, mũ, chuẩn | Chọn hàm mất mát theo phân phối của nhãn |
| 18 | [Kỳ vọng, phương sai và biến đổi biến ngẫu nhiên](tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md) | Tuyến tính của kỳ vọng, LOTUS, phương sai, Jensen, đổi biến | Khởi tạo trọng số, chuẩn hoá, dropout |
| 19 | [Phân phối đồng thời, hiệp phương sai và Gauss nhiều chiều](tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md) | Phân phối biên, có điều kiện, hiệp phương sai, tương quan, Mahalanobis | GMM, phát hiện bất thường, liên hệ PCA |
| 20 | [Luật số lớn, định lý giới hạn trung tâm và Monte Carlo](tuan-3-xac-suat/ngay-20-luat-so-lon-gioi-han-trung-tam.md) | Markov, Chebyshev, LLN, CLT, sai số chuẩn | Mini-batch gradient, độ tin cậy của accuracy |
| 21 | [Lý thuyết thông tin](tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md) | Entropy, cross-entropy, KL, thông tin tương hỗ, softmax | Hàm mất mát phân loại, cây quyết định, VAE |

Ôn tập và tự kiểm tra: [trang tuần 3](tuan-3-xac-suat/README.md).

## Tuần 4: Thống kê và tối ưu

| Ngày | Bài học | Nội dung | Dùng trong ML |
|---|---|---|---|
| 22 | [Thống kê mô tả và ước lượng điểm](tuan-4-thong-ke-toi-uu/ngay-22-thong-ke-mo-ta-uoc-luong.md) | Mẫu và tổng thể, trung bình, phương sai mẫu n−1, bias, variance, MSE | Bias–variance trade-off, khám phá dữ liệu |
| 23 | [Ước lượng hợp lý cực đại và MAP](tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md) | Likelihood, MLE cho Bernoulli và Gauss, prior liên hợp, MAP | MSE và cross-entropy từ MLE, weight decay từ MAP |
| 24 | [Khoảng tin cậy và bootstrap](tuan-4-thong-ke-toi-uu/ngay-24-khoang-tin-cay-bootstrap.md) | Phân phối t, diễn giải khoảng tin cậy, Wilson, bootstrap | Báo cáo metric kèm độ bất định |
| 25 | [Kiểm định giả thuyết](tuan-4-thong-ke-toi-uu/ngay-25-kiem-dinh-gia-thuyet.md) | p-value, sai lầm loại I và II, power, t-test cặp, hoán vị, McNemar, hiệu chỉnh đa kiểm định | So sánh hai mô hình, A/B test |
| 26 | [Hồi quy tuyến tính và logistic dưới góc nhìn thống kê](tuan-4-thong-ke-toi-uu/ngay-26-hoi-quy-goc-nhin-thong-ke.md) | Giả định, phân phối của hệ số, R², phần dư, odds ratio | Diễn giải mô hình, chẩn đoán |
| 27 | [Tối ưu lồi và gradient descent](tuan-4-thong-ke-toi-uu/ngay-27-toi-uu-loi-gradient-descent.md) | Tập lồi, hàm lồi, L-smooth, tốc độ hội tụ, tốc độ học, số điều kiện | Chọn learning rate, chuẩn hoá đặc trưng |
| 28 | [SGD, momentum, Adam và tối ưu có ràng buộc](tuan-4-thong-ke-toi-uu/ngay-28-sgd-momentum-adam-rang-buoc.md) | SGD, momentum, RMSProp, Adam, Lagrange, KKT | Huấn luyện mạng nơ-ron, SVM |

Ôn tập và tự kiểm tra: [trang tuần 4](tuan-4-thong-ke-toi-uu/README.md).

## Ngày 29 và 30: tổng kết

| Ngày | Bài học | Nội dung |
|---|---|---|
| 29 | [Dự án: hồi quy logistic và MLP từ con số không](phu-luc/ngay-29-du-an-tong-hop.md) | Ghép cả bốn tuần thành một pipeline NumPy hoàn chỉnh |
| 30 | [Đề ôn tập cuối khoá](phu-luc/ngay-30-on-tap-cuoi-khoa.md) | Đề tự kiểm tra có lời giải, bản đồ kiến thức |

## Phụ lục đọc thêm

| Bài | Nội dung | Dùng trong |
|---|---|---|
| [Biến đổi dữ liệu và phân phối](phu-luc/bien-doi-du-lieu-va-phan-phoi.md) | Độ lệch, log-normal, Box-Cox, Q–Q plot, Gamma, Beta, Dirichlet, χ² | Tiền xử lý, phân cụm, ngoại lai; môn Data Mining. Đọc sau ngày 23 |
| [Ổn định số](phu-luc/on-dinh-so.md) | Dấu phẩy động, log-sum-exp, QR, Cholesky, giả nghịch đảo | Cross-entropy, Naive Bayes, tránh NaN. Đọc sau ngày 21 |
| [Khoảng cách và số chiều](phu-luc/khoang-cach-va-so-chieu.md) | Minkowski, Jaccard, Hamming, Mahalanobis, lời nguyền số chiều, Johnson–Lindenstrauss | k-NN, phân cụm, ngoại lai. Đọc sau ngày 19 |
| [EM và mô hình trộn Gauss](phu-luc/em-mo-hinh-tron.md) | Biến ẩn, ELBO, GMM, k-means là giới hạn, BIC | Phân cụm mềm, dữ liệu thiếu, VAE. Đọc sau ngày 23 |
| [Thông tin Fisher, Spearman, ANOVA](phu-luc/thong-tin-fisher-spearman-anova.md) | Cramér–Rao, sai số chuẩn của MLE, tương quan hạng, so nhiều nhóm | Khám phá dữ liệu, chọn đặc trưng. Đọc sau ngày 25 |
| [Lasso và tối ưu không trơn](phu-luc/lasso-duoi-gradient.md) | Dưới gradient, ngưỡng mềm, ISTA, elastic net | Chọn đặc trưng. Đọc sau ngày 27 |
| [Đối ngẫu, kernel và SVM](phu-luc/kernel-doi-ngau-svm.md) | Đối ngẫu Lagrange, vector hỗ trợ, ma trận Gram, RBF | Phân lớp phi tuyến. Đọc sau ngày 28 |
| [Xích Markov, MCMC và phân cụm phổ](phu-luc/xich-markov-va-do-thi.md) | Phân phối dừng, Metropolis, lấy mẫu theo tầm quan trọng, Laplacian đồ thị | PageRank, suy luận Bayes, khai thác đồ thị. Đọc sau ngày 20 |

## Tự đánh giá

Học xong một bài khi bạn làm được cả ba việc: giải thích khái niệm bằng lời không nhìn tài liệu, tính lại ví dụ trên giấy, và chỉ ra nó nằm ở đâu trong một mô hình ML.
