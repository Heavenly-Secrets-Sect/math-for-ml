# Tuần 3: Xác suất

Dữ liệu có nhiễu, nhãn có sai, mô hình không bao giờ chắc chắn tuyệt đối. Xác suất là ngôn ngữ để nói chính xác về sự không chắc chắn đó. Tuần này đi từ phép đếm đến hàm mất mát cross-entropy.

## Mục tiêu

Hết tuần, bạn có thể:

- mô tả một tình huống ngẫu nhiên bằng biến cố hoặc biến ngẫu nhiên, và chọn phân phối phù hợp
- dùng Bayes để cập nhật niềm tin, không bỏ quên base rate
- phân biệt xác suất với mật độ, độc lập với không tương quan, độ lệch chuẩn với sai số chuẩn
- đọc ma trận hiệp phương sai như một elip
- nói được mỗi kết quả (Markov, Chebyshev, LLN, CLT) cần điều kiện gì
- giải thích vì sao tối thiểu cross-entropy là đưa mô hình lại gần dữ liệu

## Bản đồ tuần

```mermaid
flowchart TD
  N15["Ngày 15<br/>Biến cố và đếm"]:::nen --> N16["Ngày 16<br/>Có điều kiện, Bayes"]:::nen
  N15 --> N17["Ngày 17<br/>Biến ngẫu nhiên, phân phối"]:::pp
  N17 --> N18["Ngày 18<br/>Kỳ vọng, phương sai"]:::pp
  N16 --> N19["Ngày 19<br/>Đồng thời, Gauss nhiều chiều"]:::pp
  N18 --> N19
  N18 --> N20["Ngày 20<br/>LLN, CLT, Monte Carlo"]:::gh
  N18 -->|"Jensen"| N21["Ngày 21<br/>Lý thuyết thông tin"]:::tt
  N17 --> N21
  N16 --> M1["Naive Bayes, precision"]:::ml
  N19 --> M2["PCA, GMM, bất thường"]:::ml
  N20 --> M3["Mini-batch, sai số của metric"]:::ml
  N21 --> M4["Cross-entropy, VAE, cây quyết định"]:::ml
  classDef nen fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef pp fill:#f47230,color:#191919,stroke:#b8480f
  classDef gh fill:#00b894,color:#191919,stroke:#00705a
  classDef tt fill:#f2a600,color:#191919,stroke:#9a6900
  classDef ml fill:#f3f3f3,color:#191919,stroke:#9a9a9a
```

## Bài học

| Ngày | Bài | Câu hỏi chính |
|---|---|---|
| 15 | [Biến cố, tiên đề xác suất và đếm](ngay-15-bien-co-xac-suat.md) | Tập kiểm tra có thể thiếu hẳn lớp hiếm không? |
| 16 | [Xác suất có điều kiện và định lý Bayes](ngay-16-xac-suat-co-dieu-kien-bayes.md) | Dương tính thì khả năng có bệnh là bao nhiêu? |
| 17 | [Biến ngẫu nhiên và các phân phối thông dụng](ngay-17-bien-ngau-nhien-phan-phoi.md) | Nhãn kiểu này thì dùng hàm mất mát nào? |
| 18 | [Kỳ vọng, phương sai và biến đổi biến ngẫu nhiên](ngay-18-ky-vong-phuong-sai.md) | Vì sao khởi tạo He dùng phương sai 2/n? |
| 19 | [Phân phối đồng thời, hiệp phương sai và Gauss nhiều chiều](ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md) | Điểm nào mới thật sự bất thường? |
| 20 | [Luật số lớn, định lý giới hạn trung tâm và Monte Carlo](ngay-20-luat-so-lon-gioi-han-trung-tam.md) | Accuracy này đáng tin tới đâu? |
| 21 | [Lý thuyết thông tin](ngay-21-ly-thuyet-thong-tin.md) | Cross-entropy đo cái gì? |

Hình của tuần được vẽ bằng [`scripts/figures/tuan_3.py`](../scripts/figures/tuan_3.py).

## Tự kiểm tra

Làm hết 10 câu rồi mới mở lời giải. Đúng từ 8 câu trở lên thì sang tuần 4. Sai câu nào, đọc lại bài ghi trong ngoặc.

**Câu 1 (Ngày 15).** Mỗi lần gọi API lỗi với xác suất 0.01, độc lập. Một tác vụ gọi 50 lần và chỉ thành công nếu cả 50 lần thành công. Xác suất tác vụ hỏng?

<details>
<summary>Lời giải</summary>

$1 - 0.99^{50} \approx 0.395$. Union bound cho chặn trên $0.5$.

</details>

**Câu 2 (Ngày 16).** Bộ phát hiện gian lận có độ nhạy 0.95, tỉ lệ báo nhầm 0.02. Gian lận chiếm 0.5% giao dịch. Trong các cảnh báo, bao nhiêu phần là gian lận thật?

<details>
<summary>Lời giải</summary>

```math
\frac{0.95 \cdot 0.005}{0.95 \cdot 0.005 + 0.02 \cdot 0.995} = \frac{0.00475}{0.00475 + 0.0199} \approx 0.193
```

Khoảng 19%, cứ năm cảnh báo thì khoảng bốn là báo nhầm.

</details>

**Câu 3 (Ngày 17).** Mật độ của $X$ là 3 tại $x = 0.1$. Ai đó nói "xác suất $X = 0.1$ là 3, vô lý, vậy mật độ sai". Sai ở đâu?

<details>
<summary>Lời giải</summary>

Mật độ không phải xác suất. $P(X = 0.1) = 0$ với biến liên tục. Con số 3 nghĩa là một đoạn ngắn rộng $\Delta$ quanh 0.1 có xác suất xấp xỉ $3\Delta$. Chỉ tích phân trên toàn trục mới phải bằng 1.

</details>

**Câu 4 (Ngày 17).** Bạn dự đoán số bình luận của một bài viết (0, 1, 2, ...). Chọn phân phối và hàm mất mát khởi điểm. Khi nào lựa chọn đó không ổn?

<details>
<summary>Lời giải</summary>

Poisson với mất mát $\hat{y} - y\log\hat{y}$. Không ổn khi phương sai của số đếm (với cùng đầu vào) lớn hơn hẳn trung bình, vì Poisson buộc hai đại lượng bằng nhau. Bài viết lan truyền mạnh thường gây ra điều này.

</details>

**Câu 5 (Ngày 18).** $X, Y$ độc lập, $\mathrm{Var}(X) = 4$, $\mathrm{Var}(Y) = 9$. Tính $\mathrm{Var}(2X - Y + 7)$.

<details>
<summary>Lời giải</summary>

$2^2 \cdot 4 + (-1)^2 \cdot 9 = 16 + 9 = 25$. Hằng số 7 không ảnh hưởng, dấu trừ bị bình phương.

</details>

**Câu 6 (Ngày 18).** So sánh $\mathbb{E}[1/X]$ với $1/\mathbb{E}[X]$ khi $X \gt 0$. Kiểm tra với $X$ bằng 1 hoặc 4, xác suất $1/2$ mỗi giá trị.

<details>
<summary>Lời giải</summary>

$1/x$ lồi trên $x \gt 0$, nên Jensen cho $\mathbb{E}[1/X] \ge 1/\mathbb{E}[X]$. Kiểm tra: $\frac{1}{2}(1 + 0.25) = 0.625$, còn $1/2.5 = 0.4$. Đúng chiều.

</details>

**Câu 7 (Ngày 19).** Một ma trận hiệp phương sai $2 \times 2$ có trị riêng 9 với vector riêng $(1, 1)/\sqrt{2}$ và trị riêng 1 với vector riêng $(1, -1)/\sqrt{2}$. Mô tả đường mức và tính tương quan $\rho$.

<details>
<summary>Lời giải</summary>

Elip nghiêng 45 độ, trục dài gấp $\sqrt{9}/\sqrt{1} = 3$ lần trục ngắn. Dựng lại ma trận: đường chéo $(9 + 1)/2 = 5$, ngoài đường chéo $(9 - 1)/2 = 4$. Vậy $\rho = 4/5 = 0.8$.

</details>

**Câu 8 (Ngày 19).** Đúng hay sai: "Hai đặc trưng có tương quan 0 nên bỏ một cái không ảnh hưởng tới cái kia, chúng độc lập".

<details>
<summary>Lời giải</summary>

Sai. Tương quan 0 chỉ loại trừ quan hệ tuyến tính. Ví dụ $Y = X^2$ với $X$ đối xứng quanh 0. Không tương quan chỉ suy ra độc lập trong trường hợp đặc biệt, quan trọng nhất là khi hai biến Gauss đồng thời. Thông tin tương hỗ bằng 0 mới tương đương với độc lập.

</details>

**Câu 9 (Ngày 20).** Mô hình A đạt 91%, B đạt 90%, mỗi mô hình đo trên một tập 500 mẫu **riêng, độc lập**. Dùng sai số chuẩn, chênh lệch này có đáng tin không?

<details>
<summary>Lời giải</summary>

Phương sai của hiệu bằng tổng hai phương sai:

```math
\mathrm{SE} = \sqrt{\frac{0.91 \cdot 0.09}{500} + \frac{0.90 \cdot 0.10}{500}} \approx 0.0185
```

Chênh lệch 0.01 chỉ bằng khoảng 0.54 sai số chuẩn, hoàn toàn có thể do ngẫu nhiên. Nếu hai mô hình đo trên **cùng** một tập thì phải dùng kiểm định theo cặp (Ngày 25).

</details>

**Câu 10 (Ngày 21).** Bộ phân loại 100 lớp, dữ liệu cân bằng, mất mát ở bước đầu tiên là 4.6 nat. Bình thường không? Sau huấn luyện mất mát kiểm tra là 0.7 nat, đổi ra bit. KL giữa phân phối nhãn thật và mô hình bằng đúng 0.7 phải không?

<details>
<summary>Lời giải</summary>

Bình thường: phân phối đều cho $\log 100 \approx 4.605$ nat. Đổi đơn vị: $0.7 / \log 2 \approx 1.01$ bit.

KL trung bình bằng cross-entropy trừ entropy của nhãn. Nó bằng 0.7 chỉ khi nhãn hoàn toàn xác định theo đầu vào (entropy có điều kiện bằng 0). Nếu nhãn có nhiễu thì KL nhỏ hơn 0.7.

</details>

---

Tuần trước: [Tuần 2: Giải tích](../tuan-2-giai-tich/README.md) | Tuần sau: [Tuần 4: Thống kê và tối ưu](../tuan-4-thong-ke-toi-uu/README.md) | [Lộ trình 30 ngày](../lo-trinh.md)
