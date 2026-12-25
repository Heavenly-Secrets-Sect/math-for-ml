# Ngày 15: Biến cố, tiên đề xác suất và đếm

> **Học xong bài này bạn làm được:** mô tả một thí nghiệm ngẫu nhiên bằng không gian mẫu và biến cố, dùng ba tiên đề để suy ra các quy tắc tính, đếm bằng hoán vị và tổ hợp, kiểm tra hai biến cố có độc lập không.
>
> **Cần học trước:** tập hợp ở mức phổ thông. Bài này mở đầu tuần 3, không cần kết quả riêng nào của tuần 2.

## 1. Trực giác

Bạn có 1000 ảnh X-quang, trong đó 20 ảnh có bệnh. Bạn rút ngẫu nhiên 100 ảnh làm tập kiểm tra. Có thể nào tập kiểm tra **không có ảnh bệnh nào** không? Có thể, và xác suất đó tính được. Muốn tính, ta cần trả lời ba câu:

1. Những kết quả nào có thể xảy ra?
2. Ta quan tâm tới nhóm kết quả nào?
3. Nhóm đó chiếm bao nhiêu phần khả năng?

Ba câu ứng với ba đối tượng: **không gian mẫu**, **biến cố** và **xác suất**. Có thể hình dung xác suất như diện tích: cả hình chữ nhật có diện tích 1, mỗi biến cố là một vùng bên trong.

![Bốn sơ đồ Venn: hợp, giao, phần bù và hai biến cố xung khắc trong không gian mẫu](../figures/tuan-3/ngay-15-venn.png)

Nhìn sơ đồ thứ nhất: nếu cộng diện tích A với diện tích B thì phần giao bị tính hai lần. Vì thế công thức của hợp phải trừ đi phần giao một lần.

## 2. Khái niệm

### 2.1. Không gian mẫu và biến cố

- **Không gian mẫu** (sample space) $\Omega$ là tập mọi kết quả có thể của thí nghiệm. Tung một xúc xắc: $\Omega = \lbrace 1, 2, 3, 4, 5, 6 \rbrace$.
- **Biến cố** (event) là một tập con của $\Omega$. "Ra số chẵn" là $A = \lbrace 2, 4, 6 \rbrace$. Biến cố $A$ xảy ra khi kết quả thực tế thuộc $A$.

| Lời nói | Ký hiệu |
|---|---|
| $A$ hoặc $B$ (kể cả hai cùng xảy ra) | $A \cup B$ |
| $A$ và $B$ | $A \cap B$ |
| không phải $A$ | $A^c$ |
| $A$ và $B$ xung khắc (disjoint) | $A \cap B = \emptyset$ |

Khi $\Omega$ vô hạn không đếm được (ví dụ một đoạn số thực), không phải mọi tập con đều gán được xác suất một cách nhất quán. Lý thuyết độ đo xử lý việc này bằng cách chọn sẵn một họ tập con gọi là sigma-đại số. Mọi tập bạn gặp trong khoá này đều nằm trong họ đó.

### 2.2. Ba tiên đề Kolmogorov

**Xác suất** $P$ là hàm gán cho mỗi biến cố một số thực, thoả mãn:

1. **Không âm:** $P(A) \ge 0$ với mọi $A$.
2. **Chuẩn hoá:** $P(\Omega) = 1$.
3. **Cộng tính đếm được:** nếu $A_1, A_2, \dots$ đôi một xung khắc thì

```math
P\left(\bigcup_{i} A_i\right) = \sum_{i} P(A_i)
```

Mọi quy tắc khác đều suy ra từ ba điều này.

**Phần bù.** $A$ và $A^c$ xung khắc, hợp lại thành $\Omega$, nên $P(A) + P(A^c) = 1$, tức là

```math
P(A^c) = 1 - P(A)
```

**Đơn điệu.** Nếu $A \subseteq B$ thì $B$ gồm $A$ và phần còn lại $B \cap A^c$, hai phần xung khắc. Do đó $P(B) = P(A) + P(B \cap A^c) \ge P(A)$.

**Cộng tổng quát.** Tách $A \cup B$ thành $A$ và $B \cap A^c$. Mặt khác $P(B) = P(A \cap B) + P(B \cap A^c)$. Suy ra

```math
P(A \cup B) = P(A) + P(B) - P(A \cap B)
```

**Chặn hợp (union bound).** Bỏ phần trừ đi thì vế phải không giảm, nên $P(A \cup B) \le P(A) + P(B)$. Lặp lại cho $n$ biến cố bất kỳ, không cần độc lập:

```math
P\left(\bigcup_{i=1}^{n} A_i\right) \le \sum_{i=1}^{n} P(A_i)
```

### 2.3. Kết quả đồng khả năng: xác suất trở thành phép đếm

Nếu $\Omega$ hữu hạn và **mọi kết quả có cùng xác suất**, thì

```math
P(A) = \frac{\lvert A \rvert}{\lvert \Omega \rvert}
```

với $\lvert A \rvert$ là số phần tử của $A$. Điều kiện "đồng khả năng" là bắt buộc. Tổng hai xúc xắc có 11 giá trị (từ 2 đến 12), nhưng xác suất ra 7 không phải $1/11$, vì 11 giá trị đó không đồng khả năng. Phải đếm trên 36 cặp.

![Lưới 36 kết quả của hai xúc xắc và biểu đồ cột xác suất của tổng](../figures/tuan-3/ngay-15-hai-xuc-xac.png)

### 2.4. Ba cách đếm cơ bản

- **Quy tắc nhân:** việc gồm nhiều bước, bước $i$ luôn có $n_i$ cách, thì có $n_1 n_2 \cdots n_k$ cách.
- **Chỉnh hợp:** chọn $k$ phần tử khác nhau trong $n$, **có** thứ tự: $n(n-1)\cdots(n-k+1) = \frac{n!}{(n-k)!}$. Khi $k = n$ ta có $n!$ hoán vị.
- **Tổ hợp:** chọn $k$ phần tử khác nhau trong $n$, **không** kể thứ tự:

```math
\binom{n}{k} = \frac{n!}{k!\,(n-k)!}
```

Vì sao chia cho $k!$? Mỗi nhóm $k$ phần tử xuất hiện đúng $k!$ lần khi đếm có thứ tự.

Nếu chọn **có hoàn lại** và có thứ tự thì có $n^k$ cách.

### 2.5. Độc lập

Hai biến cố **độc lập** (independent) khi

```math
P(A \cap B) = P(A)\,P(B)
```

Ý nghĩa: biết $B$ xảy ra không làm thay đổi xác suất của $A$. Ngày 16 sẽ viết ý này bằng xác suất có điều kiện.

Với nhiều biến cố, **độc lập toàn thể** đòi hỏi đẳng thức tích đúng cho **mọi** nhóm con, không chỉ từng cặp. Bài tập 5 có ví dụ độc lập từng cặp mà không độc lập toàn thể.

**Độc lập khác xung khắc.** Nếu $A, B$ xung khắc và đều có xác suất dương thì $P(A \cap B) = 0 \neq P(A)P(B)$. Vậy chúng phụ thuộc rất mạnh: $A$ xảy ra thì $B$ chắc chắn không xảy ra.

### 2.6. "Ít nhất một lần"

Một sự kiện có xác suất $p$ ở mỗi lần thử, thử $n$ lần độc lập. Tính trực tiếp "ít nhất một lần" phải cộng nhiều trường hợp. Lấy phần bù thì chỉ còn một:

```math
P(A_1 \cup \dots \cup A_n) = 1 - (1-p)^n
```

![Xác suất xảy ra ít nhất một lần theo số lần thử, và bài toán ngày sinh](../figures/tuan-3/ngay-15-su-kien-hiem.png)

Với $n = 1/p$ lần thử, xác suất này xấp xỉ $1 - e^{-1} \approx 0.632$ khi $p$ nhỏ, chứ không phải 1. Xấp xỉ dựa trên $(1-p)^n \approx e^{-np}$.

## 3. Ví dụ tính tay

**Ví dụ 1. Hai xúc xắc.** Gọi $A$ là "xúc xắc 1 ra 6", $B$ là "tổng bằng 7".

- $P(A) = 6/36 = 1/6$ và $P(B) = 6/36 = 1/6$.
- $A \cap B$ chỉ gồm $(6, 1)$ nên $P(A \cap B) = 1/36 = P(A)P(B)$. Hai biến cố **độc lập**.
- $P(A \cup B) = 1/6 + 1/6 - 1/36 = 11/36 \approx 0.306$.

Đổi $B$ thành "tổng bằng 10", tức là $\lbrace (4,6), (5,5), (6,4) \rbrace$. Khi đó $P(B) = 3/36$, $P(A \cap B) = 1/36$, còn $P(A)P(B) = 3/216 = 1/72$. Hai biến cố **phụ thuộc**.

**Ví dụ 2. Tập kiểm tra thiếu lớp hiếm.** Có 10 mẫu, 2 mẫu thuộc lớp hiếm. Rút 3 mẫu không hoàn lại.

- Số cách chọn: $\binom{10}{3} = \frac{10 \cdot 9 \cdot 8}{6} = 120$.
- Số cách chỉ chọn trong 8 mẫu thường: $\binom{8}{3} = \frac{8 \cdot 7 \cdot 6}{6} = 56$.
- Xác suất tập kiểm tra không có mẫu hiếm: $56/120 \approx 0.467$.

Gần một nửa số lần chia ngẫu nhiên sẽ cho tập kiểm tra vô dụng với lớp hiếm.

## 4. Ứng dụng trong ML

- **Chia phân tầng (stratified split).** Ví dụ 2 là lý do ta chia riêng từng lớp rồi ghép lại, thay vì chia ngẫu nhiên cả tập, khi có lớp hiếm.
- **Bootstrap và random forest.** Rút $n$ mẫu có hoàn lại từ $n$ mẫu. Một mẫu cụ thể không được rút với xác suất $(1 - 1/n)^n \approx e^{-1} \approx 0.368$. Đây là nguồn gốc của khoảng 37% mẫu "out-of-bag".
- **Sự kiện hiếm ở quy mô lớn.** Mô hình trả lời độc hại với xác suất $10^{-5}$ mỗi lượt. Với 1 triệu lượt độc lập, xác suất có ít nhất một lần là $1 - (1 - 10^{-5})^{10^6} \approx 0.99995$.
- **Kiểm định nhiều lần.** Thử 20 siêu tham số vô dụng, mỗi lần có 5% khả năng "tốt lên" do may rủi. Nếu các lần thử độc lập, xác suất có ít nhất một kết quả tốt giả là $1 - 0.95^{20} \approx 0.64$. Ngày 25 dùng union bound để hiệu chỉnh việc này (Bonferroni).
- **Độc lập biến tích thành tổng.** Nếu các mẫu độc lập, xác suất cả tập dữ liệu là tích các xác suất. Lấy log ra tổng, chính là dạng của hàm mất mát trên cả tập.

## 5. Code NumPy

```python
import math
import numpy as np

rng = np.random.default_rng(15)

# Hai xúc xắc: liệt kê đủ 36 kết quả
d1, d2 = np.meshgrid(np.arange(1, 7), np.arange(1, 7), indexing="ij")
A, B = d1 == 6, d1 + d2 == 7
print("P(A)P(B) =", round(A.mean() * B.mean(), 4), " P(A giao B) =", round((A & B).mean(), 4))
print("P(A hợp B) =", round((A | B).mean(), 4))

# 1000 ảnh, 20 ảnh bệnh, rút 100 ảnh: xác suất không có ảnh bệnh nào
exact = math.comb(980, 100) / math.comb(1000, 100)
sick = rng.hypergeometric(20, 980, 100, size=200_000)
print(f"thiếu lớp hiếm: đúng {exact:.4f}, mô phỏng {(sick == 0).mean():.4f}")

# Bootstrap: tỉ lệ mẫu không được rút lần nào
n = 1000
miss = np.mean([1 - np.unique(rng.integers(0, n, n)).size / n for _ in range(500)])
print(f"out-of-bag: công thức {(1 - 1 / n) ** n:.4f}, mô phỏng {miss:.4f}")
```

```text
P(A)P(B) = 0.0278  P(A giao B) = 0.0278
P(A hợp B) = 0.3056
thiếu lớp hiếm: đúng 0.1190, mô phỏng 0.1182
out-of-bag: công thức 0.3677, mô phỏng 0.3677
```

Vậy câu hỏi đầu bài có đáp số: khoảng 12% số lần chia, tập kiểm tra 100 ảnh không chứa ảnh bệnh nào.

## 6. Lỗi thường gặp

- **Cộng xác suất khi hai biến cố không xung khắc.** Phải trừ phần giao. Dấu hiệu: ra kết quả lớn hơn 1.
- **Nhân xác suất khi chưa kiểm tra độc lập.** Hai ảnh của cùng một bệnh nhân không độc lập. Coi chúng độc lập khiến ta tự tin quá mức.
- **Coi mọi kết quả là đồng khả năng.** "Hoặc trúng hoặc không, vậy 50%" là sai lầm loại này.
- **Nhầm xung khắc với độc lập.** Xung khắc: không thể cùng xảy ra. Độc lập: không cho thông tin về nhau.
- **Ngụy biện con bạc.** Đồng xu cân đối ra ngửa 5 lần liên tiếp, lần sau vẫn là $1/2$ vì các lần tung độc lập.
- **Nhân hàng nghìn xác suất nhỏ trong máy tính.** Kết quả tràn dưới về 0. Hãy cộng log.

## 7. Bài tập

**Bài 1.** $P(A) = 0.5$, $P(B) = 0.4$, $P(A \cap B) = 0.2$. Tính $P(A \cup B)$, $P(A^c \cap B^c)$. $A$ và $B$ có độc lập không?

<details>
<summary>Lời giải</summary>

$P(A \cup B) = 0.5 + 0.4 - 0.2 = 0.7$. "Không A và không B" là phần bù của hợp: $1 - 0.7 = 0.3$. Vì $P(A)P(B) = 0.2 = P(A \cap B)$ nên độc lập.

</details>

**Bài 2.** Một lưới siêu tham số có 4 giá trị learning rate, 3 giá trị batch size, 5 giá trị dropout. Có bao nhiêu cấu hình? Chọn ngẫu nhiên 2 cấu hình khác nhau thì có bao nhiêu cách (không kể thứ tự)?

<details>
<summary>Lời giải</summary>

Quy tắc nhân: $4 \cdot 3 \cdot 5 = 60$ cấu hình. Số cặp: $\binom{60}{2} = \frac{60 \cdot 59}{2} = 1770$.

</details>

**Bài 3.** Một GPU hỏng trong một ngày với xác suất 0.001. Cụm có 512 GPU, giả sử hỏng độc lập. Tính xác suất có ít nhất một GPU hỏng trong một ngày. So với union bound.

<details>
<summary>Lời giải</summary>

$1 - 0.999^{512} \approx 0.401$. Union bound cho $512 \cdot 0.001 = 0.512$. Đây là chặn trên đúng nhưng lỏng, vì nó không trừ các trường hợp nhiều GPU cùng hỏng.

</details>

**Bài 4.** Bài toán ngày sinh: 23 người, 365 ngày đồng khả năng, độc lập. Chứng tỏ xác suất có hai người trùng ngày sinh lớn hơn $1/2$.

<details>
<summary>Lời giải</summary>

Phần bù là "tất cả khác nhau":

$\displaystyle P = \frac{365 \cdot 364 \cdots 343}{365^{23}} \approx 0.4927$

Vậy xác suất trùng khoảng $0.5073$. Có $\binom{23}{2} = 253$ cặp người nên cơ hội trùng nhiều hơn cảm giác ban đầu. Va chạm khoá băm (hash collision) tuân theo cùng phép tính này.

</details>

**Bài 5.** Tung hai đồng xu cân đối. $A$: đồng 1 ngửa. $B$: đồng 2 ngửa. $C$: hai đồng ra **khác** nhau. Chứng minh ba biến cố độc lập từng cặp nhưng không độc lập toàn thể.

<details>
<summary>Lời giải</summary>

Không gian mẫu gồm NN, NS, SN, SS, mỗi kết quả $1/4$. Ta có $P(A) = P(B) = P(C) = 1/2$. Mỗi giao đôi có đúng một kết quả: $A \cap B$ là NN, $A \cap C$ là NS, $B \cap C$ là SN. Vậy mỗi giao đôi có xác suất $1/4 = 1/2 \cdot 1/2$: độc lập từng cặp.

Nhưng $A \cap B \cap C = \emptyset$ nên xác suất bằng 0, khác $1/8$. Không độc lập toàn thể. Chú ý $C$ chính là phép XOR: nhìn riêng từng đồng xu không biết gì về $C$, nhìn cả hai thì biết chắc.

</details>

**Bài 6.** Dùng tiên đề, chứng minh $P(A \cap B) \ge P(A) + P(B) - 1$. Áp dụng: hai bộ phân loại lần lượt đúng ít nhất 90% và 85% số mẫu của cùng một tập. Ít nhất bao nhiêu phần trăm mẫu cả hai cùng đúng?

<details>
<summary>Lời giải</summary>

Từ $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ và $P(A \cup B) \le 1$ (đơn điệu, vì $A \cup B \subseteq \Omega$), chuyển vế được điều cần chứng minh. Áp dụng: ít nhất $0.90 + 0.85 - 1 = 0.75$, tức 75% số mẫu. Không cần giả thiết độc lập.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| Phần bù | $P(A^c) = 1 - P(A)$ | luôn đúng |
| Cộng tổng quát | $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ | luôn đúng |
| Union bound | $P(\cup_i A_i) \le \sum_i P(A_i)$ | luôn đúng |
| Đếm | $P(A) = \lvert A \rvert / \lvert \Omega \rvert$ | hữu hạn, đồng khả năng |
| Tổ hợp | $\binom{n}{k} = n! / (k!(n-k)!)$ | không hoàn lại, không thứ tự |
| Độc lập | $P(A \cap B) = P(A)P(B)$ | là định nghĩa |
| Ít nhất một lần | $1 - (1-p)^n$ | $n$ lần thử độc lập, cùng $p$ |

## 9. Đọc thêm

- [MML](https://mml-book.github.io/), chương 6: xây dựng không gian xác suất.
- Wasserman, [All of Statistics](https://doi.org/10.1007/978-0-387-21736-9): phần mở đầu về xác suất.
- [Harvard Stat 110](https://projects.iq.harvard.edu/stat110): các bài giảng đầu về đếm và bài toán ngày sinh.
- [Seeing Theory](https://seeing-theory.brown.edu/): mô phỏng tương tác.

---

Bài trước: [Ngày 14: Lan truyền ngược và đồ thị tính toán](../tuan-2-giai-tich/ngay-14-lan-truyen-nguoc.md) | Bài sau: [Ngày 16: Xác suất có điều kiện và định lý Bayes](ngay-16-xac-suat-co-dieu-kien-bayes.md)
