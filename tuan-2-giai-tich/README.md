# Tuần 2: Giải tích

Tuần này trả lời một câu hỏi: *chỉnh tham số thế nào để hàm mất mát giảm?* Ta bắt đầu từ đạo hàm một biến và kết thúc bằng việc tự viết lan truyền ngược cho một mạng nơ-ron.

## Mục tiêu

Sau tuần này bạn có thể:

- tính đạo hàm, gradient, Jacobian, Hessian và nói được ý nghĩa hình học của từng thứ;
- giải thích bằng Taylor vì sao bước gradient làm giảm mất mát, và khi nào thì không;
- phân biệt cực tiểu, cực đại, điểm yên ngựa, và biết khi nào chưa kết luận được;
- suy ra gradient của MSE, hồi quy logistic và MLP 2 lớp với đúng kích thước;
- kiểm tra mọi gradient bằng sai phân số.

## Các bài nối với nhau thế nào

```mermaid
flowchart TD
  D8["Ngày 08<br/>Đạo hàm một biến"]:::m --> D9["Ngày 09<br/>Taylor và cực trị"]:::m
  D8 --> D10["Ngày 10<br/>Tích phân"]:::t
  D8 --> D11["Ngày 11<br/>Gradient"]:::n
  D9 --> D12["Ngày 12<br/>Jacobian và Hessian"]:::n
  D11 --> D12
  D11 --> D13["Ngày 13<br/>Đạo hàm ma trận"]:::q
  D12 --> D13
  D13 --> D14["Ngày 14<br/>Lan truyền ngược"]:::q
  L1["Tuần 1<br/>Ma trận, trị riêng"]:::x --> D12
  L1 --> D13
  D10 --> X3["Tuần 3<br/>Xác suất"]:::x
  D14 --> T4["Tuần 4<br/>Tối ưu"]:::x
  classDef m fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef t fill:#00b894,color:#191919,stroke:#00705a
  classDef n fill:#f47230,color:#191919,stroke:#b8480f
  classDef q fill:#f2a600,color:#191919,stroke:#9a6900
  classDef x fill:#f3f3f3,color:#191919,stroke:#9a9a9a
```

Xanh dương là giải tích một biến, xanh lá là tích phân, cam là nhiều biến, vàng là phần dùng trực tiếp để huấn luyện mô hình, xám là các tuần khác.

## Danh sách bài

| Ngày | Bài | Câu hỏi chính |
|---|---|---|
| 08 | [Hàm số, giới hạn, liên tục và đạo hàm](ngay-08-ham-so-gioi-han-dao-ham.md) | Tăng tham số một chút thì mất mát đổi bao nhiêu? |
| 09 | [Khai triển Taylor và cực trị một biến](ngay-09-chuoi-taylor-cuc-tri.md) | Bước dài bao nhiêu thì còn an toàn? |
| 10 | [Tích phân và ứng dụng](ngay-10-tich-phan.md) | Cộng dồn một đại lượng liên tục thế nào? |
| 11 | [Đạo hàm riêng, gradient và đạo hàm theo hướng](ngay-11-dao-ham-rieng-gradient.md) | Trong vô số hướng, đi hướng nào? |
| 12 | [Jacobian, Hessian và Taylor nhiều biến](ngay-12-jacobian-hessian.md) | Mặt mất mát cong ra sao? |
| 13 | [Đạo hàm ma trận và quy tắc chuỗi](ngay-13-dao-ham-ma-tran-quy-tac-chuoi.md) | Viết gradient của cả ma trận tham số thế nào? |
| 14 | [Lan truyền ngược và đồ thị tính toán](ngay-14-lan-truyen-nguoc.md) | Tính triệu đạo hàm trong một lượt bằng cách nào? |

Nếu ít thời gian, ưu tiên ngày 08, 11, 13, 14. Ngày 10 có thể đọc lại ngay trước tuần 3. Hình vẽ của tuần được sinh bởi [`scripts/figures/tuan_2.py`](../scripts/figures/tuan_2.py).

## Tự kiểm tra tổng hợp

Tự làm trên giấy trước khi mở lời giải. Đúng từ 8 câu trở lên thì sang tuần 3.

**Câu 1.** Hàm $f(x) = \lvert x \rvert + x^2$ có liên tục tại 0 không, có khả vi tại 0 không, và có cực tiểu tại 0 không?

<details><summary>Lời giải</summary>

Liên tục. Không khả vi: độ dốc bên phải là 1, bên trái là $-1$. Vẫn có cực tiểu toàn cục tại 0 vì $f(x) \ge 0 = f(0)$. Cực trị có thể nằm ở điểm không khả vi (ngày 08, 09).

</details>

**Câu 2.** Tính đạo hàm của $f(w) = \log(1 + e^{-yxw})$ theo $w$, với $x, y$ là hằng số.

<details><summary>Lời giải</summary>

Đặt $m = yxw$. $\frac{df}{dm} = \frac{-e^{-m}}{1+e^{-m}} = -\sigma(-m)$, $\frac{dm}{dw} = yx$. Vậy $f'(w) = -yx \sigma(-yxw)$. Đây là mất mát logistic với nhãn $y = \pm 1$.

</details>

**Câu 3.** Một hàm có $\lvert f''(x) \rvert \le 10$ ở mọi nơi. Đang ở điểm có $f' = 4$. Chọn $\eta = 0.1$ thì $f$ chắc chắn giảm ít nhất bao nhiêu?

<details><summary>Lời giải</summary>

$L = 10$, $\eta = 1/L$. Lượng giảm ít nhất $\eta(1 - L\eta/2)(f')^2 = 0.1 \cdot 0.5 \cdot 16 = 0.8$ (ngày 09).

</details>

**Câu 4.** Tính $\int_0^\infty x e^{-x^2/2}dx$. Vì sao tích phân này dễ hơn $\int_0^\infty e^{-x^2/2}dx$?

<details><summary>Lời giải</summary>

Đặt $u = x^2/2$, $du = x dx$: $\int_0^\infty e^{-u}du = 1$. Thừa số $x$ chính là đạo hàm của phần trong. Tích phân kia không có thừa số đó, phải dùng toạ độ cực, kết quả $\sqrt{\pi/2}$ (ngày 10).

</details>

**Câu 5.** Ở điểm $\mathbf{x}$, $\nabla f = (3, -4)^\top$. Tính tốc độ thay đổi theo hướng $(1, 0)$, tốc độ giảm lớn nhất, và một hướng có tốc độ bằng 0.

<details><summary>Lời giải</summary>

Theo $(1,0)$: 3. Giảm nhanh nhất theo $(-0.6;\ 0.8)^\top$, tốc độ $-5$. Tốc độ 0 theo $(0.8;\ 0.6)^\top$ vì $3 \cdot 0.8 - 4 \cdot 0.6 = 0$ (ngày 11).

</details>

**Câu 6.** Phân loại gốc toạ độ cho: (a) $x^2 + 4xy + y^2$; (b) $x^2 + xy + y^2$; (c) $x^4 + y^4$; (d) $x^4 - y^4$.

<details><summary>Lời giải</summary>

(a) $D = 2 \cdot 2 - 4^2 = -12 \lt 0$: yên ngựa. (b) $D = 4 - 1 = 3 \gt 0$, $f_{xx} = 2 \gt 0$: cực tiểu. (c) và (d) có Hessian bằng ma trận 0 nên phép thử không kết luận được. Xét trực tiếp: (c) là cực tiểu vì $x^4 + y^4 \ge 0$; (d) không phải cực trị vì đổi dấu quanh gốc (ngày 12).

</details>

**Câu 7.** Mạng $\mathbb{R}^{784} \to \mathbb{R}^{128} \to \mathbb{R}^{10}$. Jacobian của từng tầng và của cả mạng (đầu ra theo đầu vào) có cỡ bao nhiêu?

<details><summary>Lời giải</summary>

Tầng một: $128 \times 784$. Tầng hai: $10 \times 128$. Cả mạng: $(10 \times 128)(128 \times 784) = 10 \times 784$ (ngày 12, 13).

</details>

**Câu 8.** Cho $L(\mathbf{w}) = \frac1n\lVert\mathbf{X}\mathbf{w}-\mathbf{y}\rVert^2$, $\mathbf{X} \in \mathbb{R}^{n \times d}$. Bạn của bạn viết $\nabla L = \frac2n(\mathbf{X}\mathbf{w}-\mathbf{y})\mathbf{X}^\top$. Sai ở đâu, và khi nào thì $\nabla L = \mathbf{0}$ có nghiệm duy nhất?

<details><summary>Lời giải</summary>

$(n \times 1)(d \times n)$ không nhân được nói chung. Đúng là $\frac2n\mathbf{X}^\top(\mathbf{X}\mathbf{w}-\mathbf{y})$, cỡ $(d \times n)(n \times 1) = d \times 1$. Nghiệm duy nhất khi và chỉ khi $\mathbf{X}^\top\mathbf{X}$ khả nghịch, tức $\mathbf{X}$ có hạng $d$ (ngày 13 và ngày 04, 05).

</details>

**Câu 9.** Mạng có $10^6$ tham số, một lượt forward mất 10 ms. Ước lượng thời gian tính toàn bộ gradient bằng sai phân trung tâm. Backprop thì cỡ bao nhiêu?

<details><summary>Lời giải</summary>

Sai phân trung tâm cần 2 lượt cho mỗi tham số: $2 \cdot 10^6 \cdot 10$ ms $= 20000$ s, khoảng 5.6 giờ. Backprop tốn cỡ vài lượt forward, tức vài chục ms. Vì vậy sai phân số chỉ dùng để *kiểm tra* trên mạng nhỏ (ngày 14).

</details>

**Câu 10.** Mạng sigmoid 20 lớp, mọi ma trận trọng số có $\lVert\mathbf{W}\rVert_2 \le 2$. Chặn trên tỉ lệ giữa gradient ở lớp đầu và lớp cuối khi đi ngược qua 20 lớp. Nêu hai cách sửa.

<details><summary>Lời giải</summary>

Mỗi lớp nhân không quá $2 \cdot \frac14 = \frac12$, nên tỉ lệ không quá $2^{-20} \approx 9.5 \cdot 10^{-7}$. Cách sửa: dùng ReLU với khởi tạo He, thêm kết nối tắt, thêm lớp chuẩn hoá (ngày 14).

</details>

---

Tuần trước: [Tuần 1: Đại số tuyến tính](../tuan-1-dai-so-tuyen-tinh/README.md) · Tuần sau: [Tuần 3: Xác suất](../tuan-3-xac-suat/README.md) · [Lộ trình](../lo-trinh.md)
