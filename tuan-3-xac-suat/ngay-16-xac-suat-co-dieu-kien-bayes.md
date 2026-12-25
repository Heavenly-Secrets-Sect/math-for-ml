# Ngày 16: Xác suất có điều kiện và định lý Bayes

> **Học xong bài này bạn làm được:** tính xác suất khi đã biết thêm thông tin, đảo chiều điều kiện bằng định lý Bayes, giải thích vì sao xét nghiệm "chính xác 95%" vẫn báo nhầm nhiều, tự tính một bộ phân loại Naive Bayes nhỏ.
>
> **Cần học trước:** [Ngày 15](ngay-15-bien-co-xac-suat.md) (biến cố, giao, độc lập).

## 1. Trực giác

Một xét nghiệm phát hiện 90% người có bệnh và chỉ báo nhầm 5% người khoẻ. Bạn xét nghiệm dương tính. Xác suất bạn có bệnh là bao nhiêu? Nhiều người trả lời khoảng 90%. Nếu chỉ 2% dân số mắc bệnh, đáp số đúng là khoảng **27%**.

Hãy đếm trên 1000 người điển hình:

![Lưới 1000 người: 18 dương tính thật, 2 bỏ sót, 49 báo nhầm, 931 âm tính đúng](../figures/tuan-3/ngay-16-luoi-1000-nguoi.png)

Người khoẻ đông tới 980. Chỉ 5% của nhóm đông này đã là 49 người, nhiều hơn 18 người bệnh được phát hiện. Khi biết "dương tính", ta bỏ hết các chấm xám và vàng, chỉ còn 67 người. Trong đó 18 người có bệnh.

Ý chính của cả bài: **biết thêm thông tin nghĩa là thu hẹp không gian mẫu, rồi tính lại tỉ lệ trong phần còn lại.**

## 2. Khái niệm

### 2.1. Xác suất có điều kiện

Với $P(B) \gt 0$, **xác suất có điều kiện** (conditional probability) của $A$ khi biết $B$ là

```math
P(A \mid B) = \frac{P(A \cap B)}{P(B)}
```

Tử số là phần của $A$ còn lại bên trong $B$. Chia cho $P(B)$ để tổng xác suất trong "thế giới mới" $B$ lại bằng 1. Khi cố định $B$, hàm $P(\cdot \mid B)$ thoả đủ ba tiên đề Kolmogorov.

![Hình vuông đơn vị chia cột theo B và phần bù của B, chiều cao mỗi phần đậm là xác suất có điều kiện của A](../figures/tuan-3/ngay-16-thu-hep.png)

Trong hình bên trái, vạch ngang ở hai cột có độ cao khác nhau: biết $B$ hay không làm xác suất của $A$ đổi từ 0.2 sang 0.75. Hình bên phải hai vạch bằng nhau: $A$ và $B$ độc lập. Khi $P(B) \gt 0$:

```math
A, B \; \mathrm{independent} \iff P(A \mid B) = P(A)
```

### 2.2. Quy tắc nhân

Chuyển mẫu số sang vế kia, với $P(A) \gt 0$ và $P(B) \gt 0$:

```math
P(A \cap B) = P(A \mid B)\,P(B) = P(B \mid A)\,P(A)
```

Áp dụng nhiều lần cho **quy tắc chuỗi xác suất** (khác quy tắc chuỗi của đạo hàm):

```math
P(A_1 \cap A_2 \cap A_3) = P(A_1)\,P(A_2 \mid A_1)\,P(A_3 \mid A_1 \cap A_2)
```

### 2.3. Xác suất toàn phần

Chia $\Omega$ thành các phần $B_1, \dots, B_k$ đôi một xung khắc, phủ kín $\Omega$, mỗi phần có xác suất dương. Khi đó

```math
P(A) = \sum_{i=1}^{k} P(A \mid B_i)\,P(B_i)
```

Đây là trung bình có trọng số của các xác suất có điều kiện. Trong hình vuông ở trên, đó là tổng diện tích các ô đậm.

### 2.4. Định lý Bayes

Hai cách viết $P(A \cap B)$ ở mục 2.2 bằng nhau. Chia cho $P(B)$:

```math
P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}
```

Trong học máy ta thường viết với giả thuyết $H$ và dữ liệu $D$:

```math
\underbrace{P(H \mid D)}_{\mathrm{posterior}} = \frac{\overbrace{P(D \mid H)}^{\mathrm{likelihood}}\;\overbrace{P(H)}^{\mathrm{prior}}}{\underbrace{P(D)}_{\mathrm{evidence}}}
```

- **Tiên nghiệm** (prior): tin tưởng trước khi thấy dữ liệu. Với bệnh, đó là tỉ lệ mắc, còn gọi là base rate.
- **Hợp lý** (likelihood): nếu $H$ đúng, dữ liệu này dễ xảy ra tới mức nào.
- **Bằng chứng** (evidence): xác suất của dữ liệu tính chung mọi giả thuyết, lấy từ công thức toàn phần.
- **Hậu nghiệm** (posterior): tin tưởng sau khi thấy dữ liệu.

Cây sau mô tả bài toán xét nghiệm. Đi dọc một nhánh thì **nhân**, gộp các lá thì **cộng**.

```mermaid
flowchart LR
  R["Một người<br/>ngẫu nhiên"]:::goc -->|"0.02"| B["Có bệnh"]:::benh
  R -->|"0.98"| K["Khoẻ"]:::khoe
  B -->|"độ nhạy 0.90"| BP["Dương tính<br/>0.02 × 0.90 = 0.018"]:::duong
  B -->|"0.10"| BN["Âm tính<br/>0.002"]:::am
  K -->|"báo nhầm 0.05"| KP["Dương tính<br/>0.98 × 0.05 = 0.049"]:::duong
  K -->|"độ đặc hiệu 0.95"| KN["Âm tính<br/>0.931"]:::am
  BP --> S["Trong các ca dương tính<br/>0.018 / (0.018 + 0.049) ≈ 0.27"]:::kq
  KP --> S
  classDef goc fill:#f3f3f3,color:#191919,stroke:#9a9a9a
  classDef benh fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef khoe fill:#00b894,color:#191919,stroke:#00705a
  classDef duong fill:#f47230,color:#191919,stroke:#b8480f
  classDef am fill:#f3f3f3,color:#191919,stroke:#9a9a9a
  classDef kq fill:#f2a600,color:#191919,stroke:#9a6900
```

### 2.5. Dạng tỉ số cược

**Cược** (odds) của $H$ là $P(H)/P(H^c)$. Lấy Bayes của $H$ chia cho Bayes của $H^c$, mẫu số $P(D)$ triệt tiêu:

```math
\frac{P(H \mid D)}{P(H^c \mid D)} = \frac{P(H)}{P(H^c)} \times \frac{P(D \mid H)}{P(D \mid H^c)}
```

Đọc là: cược sau bằng cược trước nhân **tỉ số hợp lý** (likelihood ratio). Xét nghiệm ở trên có tỉ số $0.90/0.05 = 18$: mỗi kết quả dương tính nhân cược lên 18 lần. Cược ban đầu $2/98$ quá nhỏ nên nhân 18 vẫn chưa tới 1.

### 2.6. Độc lập có điều kiện

$A$ và $B$ **độc lập có điều kiện** (conditionally independent) khi biết $C$ nếu

```math
P(A \cap B \mid C) = P(A \mid C)\,P(B \mid C)
```

Khái niệm này **không suy ra** độc lập thông thường, và ngược lại:

- *Độc lập có điều kiện nhưng phụ thuộc.* Hai xét nghiệm độc lập khi đã biết tình trạng bệnh. Nhưng nếu chưa biết tình trạng, lần 1 dương tính làm ta nghi có bệnh, nên lần 2 cũng dễ dương tính hơn.
- *Độc lập nhưng phụ thuộc có điều kiện.* Tung hai đồng xu độc lập. Nếu biết "hai đồng khác nhau" thì đồng 1 ngửa buộc đồng 2 sấp.

## 3. Ví dụ tính tay

**Ví dụ 1. Xét nghiệm hai lần.** Tỉ lệ bệnh 0.02, độ nhạy 0.90, độ đặc hiệu 0.95.

Lần 1 dương tính (ký hiệu $+$):

```math
P(+) = 0.90 \cdot 0.02 + 0.05 \cdot 0.98 = 0.018 + 0.049 = 0.067
```

```math
P(\mathrm{D} \mid +) = \frac{0.018}{0.067} \approx 0.269
```

ở đây $\mathrm{D}$ là biến cố "có bệnh". Lần 2 cũng dương tính, giả sử hai lần độc lập có điều kiện theo tình trạng bệnh. Dùng 0.269 làm prior mới, hoặc dùng cược: $\frac{2}{98} \cdot 18 \cdot 18 \approx 6.61$, suy ra xác suất $\frac{6.61}{7.61} \approx 0.869$.

**Ví dụ 2. Naive Bayes lọc thư rác.** Prior: 40% thư là rác. Xác suất từ xuất hiện trong thư:

| | thư rác | thư thường |
|---|---|---|
| có từ "miễn phí" | 0.50 | 0.05 |
| có từ "họp" | 0.10 | 0.40 |

Thư mới **có** "miễn phí", **không có** "họp". Giả thiết naive: các từ độc lập có điều kiện khi biết lớp.

- Điểm rác: $0.4 \cdot 0.50 \cdot (1 - 0.10) = 0.18$.
- Điểm thường: $0.6 \cdot 0.05 \cdot (1 - 0.40) = 0.018$.
- Xác suất rác: $0.18 / (0.18 + 0.018) \approx 0.909$.

## 4. Ứng dụng trong ML

**Naive Bayes.** Với vector đặc trưng gồm $x_1, \dots, x_d$ và lớp $y$:

```math
P(y \mid x_1, \dots, x_d) \propto P(y) \prod_{j=1}^{d} P(x_j \mid y)
```

Dấu $\propto$ nghĩa là "tỉ lệ với": bỏ mẫu số vì nó giống nhau với mọi lớp. Trong code ta cộng log để tránh tràn số.

```mermaid
flowchart TD
  Y["Lớp y<br/>(rác hay thường)"]:::lop --> X1["từ 'miễn phí'"]:::dt
  Y --> X2["từ 'họp'"]:::dt
  Y --> X3["từ thứ d"]:::dt
  N["Không có mũi tên giữa các từ:<br/>độc lập khi đã biết y"]:::ghi
  classDef lop fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef dt fill:#00b894,color:#191919,stroke:#00705a
  classDef ghi fill:#ffffff,color:#191919,stroke:#9a9a9a,stroke-dasharray:4
```

**Precision phụ thuộc base rate.** Precision chính là $P(y=1 \mid \hat{y}=1)$, còn recall là $P(\hat{y}=1 \mid y=1)$. Mô hình đo trên tập cân bằng 50/50 sẽ có precision tụt mạnh khi triển khai ở nơi bệnh hiếm, dù độ nhạy và độ đặc hiệu không đổi.

![Xác suất có bệnh khi dương tính theo tỉ lệ bệnh, với ba mức độ đặc hiệu](../figures/tuan-3/ngay-16-ppv-theo-ty-le.png)

**Sửa đầu ra khi tỉ lệ lớp thay đổi.** Nếu chỉ prior đổi còn $p(x \mid y)$ giữ nguyên, nhân cược của mô hình với tỉ số giữa cược mới và cược lúc huấn luyện. Xem bài tập 5.

**Mô hình ngôn ngữ** dùng quy tắc chuỗi: xác suất của câu bằng tích các xác suất từ kế tiếp khi biết các từ trước.

## 5. Code NumPy

```python
import numpy as np

rng = np.random.default_rng(16)

# Mô phỏng 1 triệu người, xét nghiệm hai lần
n = 1_000_000
sick = rng.random(n) < 0.02
p_pos = np.where(sick, 0.90, 0.05)
t1, t2 = rng.random(n) < p_pos, rng.random(n) < p_pos

def bayes(prior, sens=0.90, fpr=0.05):
    return sens * prior / (sens * prior + fpr * (1 - prior))

post1 = bayes(0.02)
post2 = bayes(post1)
print(f"P(bệnh | +)  : Bayes {post1:.3f}, mô phỏng {sick[t1].mean():.3f}")
print(f"P(bệnh | ++) : Bayes {post2:.3f}, mô phỏng {sick[t1 & t2].mean():.3f}")
print(f"P(T2+) = {t2.mean():.3f}, P(T2+ | T1+) = {t2[t1].mean():.3f}  -> phụ thuộc")

# Naive Bayes trong không gian log
log_prior = np.log([0.4, 0.6])                       # rác, thường
theta = np.array([[0.50, 0.10], [0.05, 0.40]])       # P(từ có mặt | lớp)
x = np.array([1, 0])                                 # có "miễn phí", không "họp"
score = log_prior + (x * np.log(theta) + (1 - x) * np.log(1 - theta)).sum(axis=1)
prob = np.exp(score - score.max())
print("P(lớp | thư) =", np.round(prob / prob.sum(), 3))
```

```text
P(bệnh | +)  : Bayes 0.269, mô phỏng 0.268
P(bệnh | ++) : Bayes 0.869, mô phỏng 0.866
P(T2+) = 0.067, P(T2+ | T1+) = 0.278  -> phụ thuộc
P(lớp | thư) = [0.909 0.091]
```

## 6. Lỗi thường gặp

- **Đảo điều kiện.** $P(+ \mid \mathrm{D}) = 0.90$ không có nghĩa $P(\mathrm{D} \mid +) = 0.90$. Tương tự, p-value không phải xác suất để giả thuyết không ($H_0$) là đúng (Ngày 25).
- **Bỏ quên base rate.** Luôn hỏi: trong quần thể này, lớp dương chiếm bao nhiêu phần?
- **Nhân bằng chứng phụ thuộc như thể độc lập.** Chạy lại cùng một máy bị lệch không cho bằng chứng mới. Naive Bayes đếm trùng các từ hay đi đôi nên xác suất đầu ra thường quá tự tin.
- **Xác suất bằng 0.** Một từ chưa gặp ở lớp rác khiến cả tích bằng 0. Cách chữa: làm trơn Laplace, cộng 1 vào mỗi số đếm (và tăng mẫu số tương ứng để tổng xác suất vẫn bằng 1).
- **Chia cho $P(B) = 0$.** Công thức chỉ có nghĩa khi $P(B) \gt 0$. Với biến liên tục, ta dùng mật độ có điều kiện (Ngày 19).

## 7. Bài tập

**Bài 1.** Tung một xúc xắc. Biết kết quả là số chẵn, tính xác suất kết quả lớn hơn 3.

<details>
<summary>Lời giải</summary>

$B = \lbrace 2, 4, 6 \rbrace$, $A \cap B = \lbrace 4, 6 \rbrace$. Vậy $P(A \mid B) = (2/6)/(3/6) = 2/3$.

</details>

**Bài 2.** Ba nguồn dữ liệu đóng góp 50%, 30%, 20% số mẫu, với tỉ lệ nhãn sai 1%, 5%, 10%. Tính tỉ lệ nhãn sai chung. Gặp một nhãn sai, xác suất nó đến từ nguồn 3 là bao nhiêu?

<details>
<summary>Lời giải</summary>

Toàn phần: $0.5 \cdot 0.01 + 0.3 \cdot 0.05 + 0.2 \cdot 0.10 = 0.005 + 0.015 + 0.020 = 0.040$.

Bayes: $0.020 / 0.040 = 0.5$. Nguồn 3 chỉ chiếm 20% dữ liệu nhưng gây ra một nửa số nhãn sai.

</details>

**Bài 3.** Với xét nghiệm trong bài, một người **âm tính**. Tính xác suất người đó vẫn có bệnh.

<details>
<summary>Lời giải</summary>

$P(-) = 0.002 + 0.931 = 0.933$. Vậy $P(\mathrm{D} \mid -) = 0.002 / 0.933 \approx 0.0021$. Kết quả âm tính rất đáng tin ở quần thể này, dù kết quả dương tính thì không.

</details>

**Bài 4.** Monty Hall: ba cửa, một cửa có xe. Bạn chọn cửa 1. Người dẫn chương trình **biết** xe ở đâu, luôn mở một cửa khác không có xe (nếu được chọn thì chọn đều). Ông mở cửa 3. Có nên đổi sang cửa 2 không?

<details>
<summary>Lời giải</summary>

Gọi $C_i$ là "xe ở cửa $i$", prior mỗi cái $1/3$. Gọi $M$ là "mở cửa 3".

- $P(M \mid C_1) = 1/2$ (chọn đều giữa cửa 2 và 3).
- $P(M \mid C_2) = 1$ (bắt buộc mở cửa 3).
- $P(M \mid C_3) = 0$.

$P(M) = \frac{1}{3}(1/2 + 1 + 0) = 1/2$. Suy ra $P(C_2 \mid M) = \frac{1/3}{1/2} = 2/3$ và $P(C_1 \mid M) = 1/3$. Nên đổi. Nếu người dẫn mở cửa ngẫu nhiên và tình cờ không trúng xe thì $P(M \mid C_1) = P(M \mid C_2) = 1/2$, đổi hay không cũng như nhau. Cách dữ liệu được sinh ra quyết định likelihood.

</details>

**Bài 5.** Bộ phân loại huấn luyện trên dữ liệu cân bằng (50% dương), xác suất đầu ra được hiệu chỉnh tốt trên phân phối đó. Nơi triển khai chỉ có 2% dương, còn $p(x \mid y)$ không đổi. Mô hình cho 0.9 với một mẫu. Xác suất đúng ở nơi triển khai là bao nhiêu?

<details>
<summary>Lời giải</summary>

Cược của mô hình: $0.9/0.1 = 9$. Cược prior lúc huấn luyện là 1, nên 9 cũng là tỉ số hợp lý. Cược prior mới: $0.02/0.98 \approx 0.0204$. Cược sau: $9 \cdot 0.0204 \approx 0.184$. Xác suất: $0.184/1.184 \approx 0.155$.

</details>

## 8. Tóm tắt

| Tên | Công thức | Ghi nhớ |
|---|---|---|
| Có điều kiện | $P(A \mid B) = P(A \cap B) / P(B)$ | cần $P(B) \gt 0$ |
| Quy tắc nhân | $P(A \cap B) = P(A \mid B)P(B)$ | đi dọc nhánh cây thì nhân |
| Toàn phần | $P(A) = \sum_i P(A \mid B_i)P(B_i)$ | $B_i$ là một phân hoạch |
| Bayes | $P(H \mid D) = P(D \mid H)P(H) / P(D)$ | posterior tỉ lệ likelihood × prior |
| Cược | cược sau = cược trước × tỉ số hợp lý | tiện khi có nhiều bằng chứng |
| Độc lập có điều kiện | $P(A \cap B \mid C) = P(A \mid C)P(B \mid C)$ | giả thiết của Naive Bayes |

## 9. Đọc thêm

- [MML](https://mml-book.github.io/), chương 6: quy tắc tổng, quy tắc tích và Bayes.
- Murphy, [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html): Bayes và Naive Bayes.
- [Harvard Stat 110](https://projects.iq.harvard.edu/stat110): xác suất có điều kiện, Monty Hall.
- [CS229](https://cs229.stanford.edu/): mô hình sinh và Naive Bayes.

---

Bài trước: [Ngày 15: Biến cố, tiên đề xác suất và đếm](ngay-15-bien-co-xac-suat.md) | Bài sau: [Ngày 17: Biến ngẫu nhiên và các phân phối thông dụng](ngay-17-bien-ngau-nhien-phan-phoi.md)
