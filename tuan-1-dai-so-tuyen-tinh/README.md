# Tuần 1: Đại số tuyến tính

Đại số tuyến tính là ngôn ngữ của dữ liệu và mô hình. Một tập dữ liệu là ma trận, một lớp mạng là phép nhân ma trận, huấn luyện hồi quy là phép chiếu, giảm chiều là SVD.

## Mục tiêu tuần

Hết tuần, bạn có thể:

- Biểu diễn dữ liệu bằng vector và nhận ra đặc trưng thừa.
- Chọn chuẩn và độ tương tự phù hợp với bài toán.
- Nhìn ma trận như một biến đổi, kiểm soát kích thước khi tính theo batch.
- Biết khi nào hệ có một nghiệm, vô nghiệm hay vô số nghiệm.
- Dẫn ra công thức hồi quy tuyến tính và ridge từ hình học.
- Tính trị riêng, SVD và tự cài PCA bằng NumPy.

## Bản đồ các bài

```mermaid
flowchart TD
  D1["Ngày 01<br/>Vector, span, cơ sở"]:::nen --> D2["Ngày 02<br/>Tích vô hướng, chuẩn, góc"]:::nen
  D1 --> D3["Ngày 03<br/>Ma trận là biến đổi"]:::bien
  D3 --> D4["Ngày 04<br/>Hệ phương trình, hạng"]:::bien
  D2 -- "vuông góc" --> D5["Ngày 05<br/>Hình chiếu, bình phương tối thiểu"]:::hinh
  D4 -- "vô nghiệm thì tìm gần đúng" --> D5
  D3 -- "phương không bị xoay" --> D6["Ngày 06<br/>Trị riêng, vector riêng"]:::phan
  D4 -- "nghiệm khác không" --> D6
  D5 --> D7["Ngày 07<br/>SVD và PCA"]:::phan
  D6 --> D7
  D2 --> K["k-NN, tìm kiếm embedding"]:::ml
  D5 --> H["Hồi quy tuyến tính, ridge"]:::ml
  D7 --> P["Giảm chiều, nén, LoRA"]:::ml
  classDef nen fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef bien fill:#f47230,color:#191919,stroke:#b8480f
  classDef hinh fill:#00b894,color:#191919,stroke:#00705a
  classDef phan fill:#f2a600,color:#191919,stroke:#9a6900
  classDef ml fill:#f3f3f3,color:#191919,stroke:#9a9a9a
```

## Các bài học

| Ngày | Bài | Câu hỏi chính |
|---|---|---|
| 01 | [Vector và không gian vector](ngay-01-vector.md) | Từ vài vector, ta đi tới được đâu? Vector nào thừa? |
| 02 | [Tích vô hướng, chuẩn, góc và khoảng cách](ngay-02-tich-vo-huong-chuan.md) | Hai đối tượng giống nhau đến mức nào? |
| 03 | [Ma trận và phép biến đổi tuyến tính](ngay-03-ma-tran-bien-doi-tuyen-tinh.md) | Ma trận làm gì với không gian? |
| 04 | [Hệ phương trình tuyến tính, hạng, nghịch đảo](ngay-04-he-phuong-trinh-hang.md) | Biết đầu ra, có tìm lại được đầu vào không? |
| 05 | [Hình chiếu trực giao và bình phương tối thiểu](ngay-05-hinh-chieu-binh-phuong-toi-thieu.md) | Không có nghiệm đúng thì nghiệm nào gần nhất? |
| 06 | [Trị riêng, vector riêng và chéo hoá](ngay-06-tri-rieng-vector-rieng.md) | Phương nào không bị ma trận xoay? |
| 07 | [SVD và PCA](ngay-07-svd-pca.md) | Phần nào của dữ liệu đáng giữ lại? |

Hình trong tuần vẽ bằng [`scripts/figures/tuan_1.py`](../scripts/figures/tuan_1.py). Ký hiệu xem ở [bảng ký hiệu](../phu-luc/ky-hieu.md).

## Tự kiểm tra

Làm ra giấy trước khi mở lời giải. Đúng từ 8 câu trở lên thì sang tuần 2. Sai câu nào, đọc lại bài ghi trong ngoặc.

**Câu 1 (Ngày 01).** Ba vector $(1, 2, 3)^\top$, $(0, 1, 1)^\top$, $(1, 0, 1)^\top$ có độc lập tuyến tính không?

<details>
<summary>Lời giải</summary>

Không. $(1, 2, 3)^\top - 2(0, 1, 1)^\top = (1, 0, 1)^\top$, đúng bằng vector thứ ba. Span của chúng có số chiều 2.

</details>

**Câu 2 (Ngày 02).** Cho $\mathbf{a} = (3, 4)^\top$ và $\mathbf{b} = (4, 3)^\top$. Tính cosine similarity và khoảng cách L1, L2, L∞.

<details>
<summary>Lời giải</summary>

$\cos\theta = (12 + 12)/(5 \cdot 5) = 0.96$. Hiệu là $(-1, 1)^\top$: L1 bằng 2, L2 bằng $\sqrt{2} \approx 1.414$, L∞ bằng 1.

</details>

**Câu 3 (Ngày 02).** Vì sao L1 regularization thường cho trọng số bằng đúng 0 còn L2 thì hiếm khi?

<details>
<summary>Lời giải</summary>

Vùng ràng buộc L1 có góc nhọn nằm trên các trục toạ độ, nơi một số trọng số bằng 0. Đường mức của hàm mất mát thường chạm vùng này tại góc. Vùng L2 tròn, không có điểm nào trên trục được ưu tiên, nên nghiệm hiếm khi rơi đúng vào trục.

</details>

**Câu 4 (Ngày 03).** Ma trận $\mathbf{A}$ có hai cột $(1, 1)^\top$ và $(-1, 1)^\top$. Tính $\mathbf{A}(2, 3)^\top$ và $\det\mathbf{A}$. Mô tả biến đổi bằng lời.

<details>
<summary>Lời giải</summary>

$2(1, 1)^\top + 3(-1, 1)^\top = (-1, 5)^\top$. $\det\mathbf{A} = 1 \cdot 1 - (-1) \cdot 1 = 2$. Hai cột vuông góc, cùng độ dài $\sqrt{2}$, và $\mathbf{e}_ 1$ quay tới góc 45 độ: đây là phép quay 45 độ ngược chiều kim đồng hồ kèm phóng to $\sqrt{2}$ lần. Diện tích tăng 2 lần.

</details>

**Câu 5 (Ngày 03).** Batch $\mathbf{X}$ cỡ $64 \times 10$ đi qua lớp linear $\mathbf{Z} = \mathbf{X}\mathbf{W}^\top + \mathbf{1}\mathbf{b}^\top$ có 5 đầu ra. Cho biết cỡ của $\mathbf{W}$, $\mathbf{b}$, $\mathbf{Z}$ và số tham số.

<details>
<summary>Lời giải</summary>

$\mathbf{W}$ cỡ $5 \times 10$, $\mathbf{b} \in \mathbb{R}^5$, $\mathbf{Z}$ cỡ $64 \times 5$. Số tham số: $50 + 5 = 55$.

</details>

**Câu 6 (Ngày 04).** $\mathbf{A}$ cỡ $4 \times 6$ có hạng 3. Hệ $\mathbf{A}\mathbf{x} = \mathbf{b}$ có thể có đúng một nghiệm không? Có luôn có nghiệm với mọi $\mathbf{b}$ không?

<details>
<summary>Lời giải</summary>

Không thể có đúng một nghiệm: không gian null có số chiều $6 - 3 = 3$, nên nếu có nghiệm thì có vô số. Không phải $\mathbf{b}$ nào cũng cho nghiệm: không gian cột chỉ có 3 chiều trong $\mathbb{R}^4$.

</details>

**Câu 7 (Ngày 05).** Tìm $w$ làm nhỏ nhất $\lVert\mathbf{y} - w\mathbf{a}\rVert_2^2$ với $\mathbf{a} = (1, 2, 2)^\top$, $\mathbf{y} = (3, 0, 3)^\top$. Kiểm tra phần dư.

<details>
<summary>Lời giải</summary>

$w = \mathbf{a}^\top\mathbf{y}/\mathbf{a}^\top\mathbf{a} = (3 + 0 + 6)/9 = 1$. Phần dư $(2, -2, 1)^\top$, tích vô hướng với $\mathbf{a}$ là $2 - 4 + 2 = 0$. Đúng.

</details>

**Câu 8 (Ngày 05).** $\mathbf{X}$ có hai cột giống hệt nhau. Vì sao công thức $(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$ hỏng mà ridge vẫn chạy?

<details>
<summary>Lời giải</summary>

Vector $\mathbf{v}$ lấy 1 ở cột thứ nhất, $-1$ ở cột thứ hai và 0 ở các vị trí khác thoả $\mathbf{X}\mathbf{v} = \mathbf{0}$, nên $\mathbf{X}^\top\mathbf{X}$ không khả nghịch. Với $\lambda \gt 0$, $\mathbf{v}^\top(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})\mathbf{v} = \lambda\lVert\mathbf{v}\rVert_2^2 \gt 0$. Lập luận này đúng cho mọi vector khác không, vì số hạng $\lVert\mathbf{X}\mathbf{v}\rVert_2^2$ không âm. Do đó ma trận của ridge luôn khả nghịch.

</details>

**Câu 9 (Ngày 06).** Tìm trị riêng của ma trận đối xứng có hai hàng $(5, 2)$ và $(2, 2)$. Nó có xác định dương không? Power iteration hội tụ nhanh hay chậm?

<details>
<summary>Lời giải</summary>

Vết 7, định thức 6: $\lambda^2 - 7\lambda + 6 = 0$, nên $\lambda = 6$ và $\lambda = 1$. Cả hai dương, ma trận đối xứng, nên xác định dương. Tỉ số $1/6$ nhỏ: mỗi bước, tan của góc lệch giảm 6 lần, hội tụ nhanh.

</details>

**Câu 10 (Ngày 07).** Dữ liệu đã trừ trung bình có $n = 51$ mẫu, giá trị kỳ dị là 30, 10, 0. Tính phương sai theo từng hướng, tỉ lệ phương sai của PC1, và cho biết dữ liệu thực chất nằm trong mấy chiều.

<details>
<summary>Lời giải</summary>

$\lambda_i = \sigma_i^2/50$: 18; 2; 0. PC1 giữ $18/20 = 0.9$, tức 90%. Chỉ có hai giá trị kỳ dị dương nên hạng bằng 2: dữ liệu nằm gọn trong một mặt phẳng 2 chiều đi qua điểm trung bình. Giữ 2 thành phần là khôi phục chính xác.

</details>

---

[Lộ trình 30 ngày](../lo-trinh.md) · Bắt đầu: [Ngày 01](ngay-01-vector.md) · Tuần sau: [Tuần 2: Giải tích](../tuan-2-giai-tich/README.md)
