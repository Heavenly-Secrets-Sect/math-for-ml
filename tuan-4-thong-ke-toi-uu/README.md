# Tuần 4: Thống kê và tối ưu

Ba tuần trước cho bạn công cụ: ma trận, đạo hàm, xác suất. Tuần này ghép chúng lại để trả lời hai câu hỏi của mọi dự án ML: **làm sao tìm được tham số tốt**, và **làm sao biết kết quả đáng tin**.

## Mục tiêu

Sau tuần này bạn có thể:

- Tách sai số của mô hình thành bias, variance và nhiễu.
- Dẫn ra MSE, cross-entropy và L2 từ likelihood và prior.
- Báo cáo metric kèm khoảng tin cậy và diễn giải đúng.
- Chọn kiểm định phù hợp để so sánh hai mô hình, tránh bẫy fold CV và đa kiểm định.
- Đọc hệ số hồi quy kèm sai số chuẩn, odds ratio và đồ thị phần dư.
- Chọn learning rate có cơ sở, giải thích được momentum, Adam và AdamW.
- Giải bài toán có ràng buộc bằng Lagrange và KKT.

## Các bài nối với nhau thế nào

```mermaid
flowchart TD
  N22["Ngày 22<br/>Ước lượng, bias, variance"]:::tk --> N23["Ngày 23<br/>MLE và MAP"]:::tk
  N22 --> N24["Ngày 24<br/>Khoảng tin cậy, bootstrap"]:::tk
  N24 --> N25["Ngày 25<br/>Kiểm định giả thuyết"]:::tk
  N23 --> N26["Ngày 26<br/>Hồi quy góc nhìn thống kê"]:::tk
  N25 --> N26
  N23 -- "hàm mất mát cần tối ưu" --> N27["Ngày 27<br/>Hàm lồi, gradient descent"]:::tu
  N27 --> N28["Ngày 28<br/>SGD, Adam, KKT"]:::tu
  N23 -- "L2 và weight decay" --> N28
  N26 --> DA["Ngày 29<br/>Dự án tổng hợp"]:::ml
  N28 --> DA
  classDef tk fill:#6a4ce2,color:#ffffff,stroke:#3f2a96
  classDef tu fill:#f2a600,color:#191919,stroke:#9a6900
  classDef ml fill:#f3f3f3,color:#191919,stroke:#9a9a9a
```

## Bài học

| Ngày | Bài | Câu hỏi chính |
|---|---|---|
| 22 | [Thống kê mô tả và ước lượng điểm](ngay-22-thong-ke-mo-ta-uoc-luong.md) | Con số tính từ mẫu lệch và dao động ra sao? |
| 23 | [Ước lượng hợp lý cực đại và MAP](ngay-23-mle-map.md) | Hàm mất mát từ đâu mà có? |
| 24 | [Khoảng tin cậy và bootstrap](ngay-24-khoang-tin-cay-bootstrap.md) | Accuracy 90% chính xác tới mức nào? |
| 25 | [Kiểm định giả thuyết](ngay-25-kiem-dinh-gia-thuyet.md) | A hơn B thật hay do may? |
| 26 | [Hồi quy dưới góc nhìn thống kê](ngay-26-hoi-quy-goc-nhin-thong-ke.md) | Tin được hệ số nào? |
| 27 | [Tối ưu lồi và gradient descent](ngay-27-toi-uu-loi-gradient-descent.md) | Bước dài bao nhiêu, đi bao lâu? |
| 28 | [SGD, momentum, Adam và ràng buộc](ngay-28-sgd-momentum-adam-rang-buoc.md) | Các optimizer khác nhau ở đâu? |

Vẽ lại toàn bộ hình của tuần: `python scripts/figures/tuan_4.py`.

## Tự kiểm tra

Làm trên giấy trước khi mở lời giải. Đúng từ 8 câu trở lên thì sang ngày 29.

**Câu 1.** Mẫu 4, 8, 6, 2. Tính trung bình, phương sai mẫu và sai số chuẩn của trung bình.

<details><summary>Lời giải</summary>

Trung bình 5. Tổng bình phương độ lệch: $1 + 9 + 1 + 9 = 20$. $s^2 = 20/3 \approx 6.67$, $s \approx 2.58$. Sai số chuẩn: $2.58/2 \approx 1.29$. (Ngày 22)

</details>

**Câu 2.** Mô hình có lỗi train 2%, lỗi validation 15%. Đây là dấu hiệu của bias cao hay variance cao? Nêu hai cách xử lý.

<details><summary>Lời giải</summary>

Variance cao (overfitting). Có thể thêm dữ liệu, tăng regularization, giảm độ phức tạp hoặc lấy trung bình nhiều mô hình. Cũng nên kiểm tra xem hai tập có cùng phân phối không. (Ngày 22)

</details>

**Câu 3.** Với prior $\mathrm{Beta}(3, 3)$ và 8 lần đúng trong 10 lần, tính MLE, MAP và trung bình posterior.

<details><summary>Lời giải</summary>

MLE 0.8. Posterior $\mathrm{Beta}(11, 5)$. MAP $= 10/14 \approx 0.714$. Trung bình posterior $= 11/16 = 0.6875$. (Ngày 23)

</details>

**Câu 4.** Hàm mất mát là **tổng** bình phương sai số cộng $\lambda\lVert\mathbf{w}\rVert^2$. Nhiễu có $\sigma = 2$, prior của mỗi trọng số có $\tau = 0.5$. Tính $\lambda$. Nếu đổi tổng thành trung bình trên $n = 1000$ mẫu thì sao?

<details><summary>Lời giải</summary>

$\lambda = \sigma^2/\tau^2 = 4/0.25 = 16$. Với trung bình: $16/1000 = 0.016$. (Ngày 23)

</details>

**Câu 5.** Khoảng tin cậy 95% của accuracy là $[0.82, 0.90]$. Viết một câu diễn giải đúng và một câu diễn giải sai hay gặp.

<details><summary>Lời giải</summary>

Đúng: "Khoảng này được dựng bằng một quy trình mà nếu lặp lại với nhiều tập test, khoảng 95% số khoảng thu được sẽ chứa accuracy thật." Sai: "Có 95% xác suất accuracy thật nằm trong $[0.82, 0.90]$." (Ngày 24)

</details>

**Câu 6.** Hai mô hình chạy trên cùng 2000 câu hỏi. A đúng B sai: 40 câu. A sai B đúng: 22 câu. Dùng McNemar xấp xỉ $\chi^2$ (ngưỡng 3.841 ở mức 5%). Kết luận?

<details><summary>Lời giải</summary>

$\chi^2 = (40 - 22)^2/62 = 324/62 \approx 5.23 \gt 3.841$. Bác bỏ giả thuyết hai mô hình có cùng tỉ lệ lỗi. Chênh lệch accuracy là $18/2000 = 0.9$ điểm phần trăm, nên vẫn phải hỏi mức đó có đáng kể trong thực tế không. (Ngày 25)

</details>

**Câu 7.** Một nhóm thử 40 biến thể, mỗi biến thể so với baseline ở mức 0.05, thấy 2 biến thể "có ý nghĩa". Có nên mừng không?

<details><summary>Lời giải</summary>

Chưa. Nếu không biến thể nào tốt hơn, kỳ vọng vẫn có $40 \times 0.05 = 2$ kết quả "có ý nghĩa". Cần hiệu chỉnh Holm hoặc Benjamini–Hochberg và kiểm lại trên dữ liệu mới. (Ngày 25)

</details>

**Câu 8.** Hệ số logistic của biến "có hút thuốc" là 1.1, sai số chuẩn 0.3. Tính odds ratio và khoảng 95%.

<details><summary>Lời giải</summary>

$e^{1.1} \approx 3.00$. Khoảng log-odds: $1.1 \pm 0.588 = [0.512, 1.688]$. Lấy mũ: $[1.67, 5.41]$. Odds, không phải xác suất, tăng khoảng 3 lần khi các biến khác không đổi. (Ngày 26)

</details>

**Câu 9.** Hessian của hàm mất mát bậc hai có trị riêng 0.5 và 20. Learning rate nào chắc chắn phân kỳ? Số điều kiện là bao nhiêu và chuẩn hoá đặc trưng nhằm làm gì?

<details><summary>Lời giải</summary>

$L = 20$, ngưỡng $2/L = 0.1$. Với $\eta \gt 0.1$, thành phần theo hướng trị riêng 20 bị nhân với số có trị tuyệt đối lớn hơn 1 nên phân kỳ (trừ khi điểm xuất phát không có thành phần đó). $\kappa = 40$. Chuẩn hoá đưa các trị riêng lại gần nhau để dùng được một learning rate cho mọi hướng. (Ngày 27)

</details>

**Câu 10.** Vì sao "Adam cộng L2" khác AdamW, trong khi với SGD thường thì L2 và weight decay là một? Và điều kiện KKT khi nào đủ để kết luận tối ưu?

<details><summary>Lời giải</summary>

Trong Adam, $\lambda\mathbf{w}$ của L2 bị chia cho $\sqrt{\hat{\mathbf{s}}}$, nên trọng số có gradient lớn bị co ít. AdamW trừ $\eta\lambda\mathbf{w}$ riêng, mọi trọng số co cùng tỉ lệ. SGD không chia gì nên hai cách trùng nhau.

KKT đủ khi bài toán lồi: hàm mục tiêu và các ràng buộc bất đẳng thức lồi, ràng buộc đẳng thức affine. (Ngày 28)

</details>

---

Tuần trước: [Tuần 3: Xác suất](../tuan-3-xac-suat/README.md) · [Lộ trình](../lo-trinh.md) · Tiếp theo: [Ngày 29: Dự án tổng hợp](../phu-luc/ngay-29-du-an-tong-hop.md)
