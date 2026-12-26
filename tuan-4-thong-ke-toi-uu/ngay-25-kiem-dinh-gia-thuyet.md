# Ngày 25: Kiểm định giả thuyết

> **Học xong bài này bạn sẽ:** nói được p-value là gì và không phải là gì, chọn được kiểm định để so sánh hai mô hình, và tránh được hai bẫy lớn: thử quá nhiều lần và coi các fold cross-validation là độc lập.
>
> **Cần học trước:** ngày 20 (định lý giới hạn trung tâm), ngày 24 (phân phối t, khoảng tin cậy).

## 1. Trực giác

Mô hình A hơn mô hình B 2 điểm trung bình trên 6 bộ dữ liệu. A giỏi hơn thật, hay A gặp may?

Kiểm định trả lời gián tiếp. Ta tạm giả sử **không có khác biệt nào** và hỏi: trong thế giới đó, chênh lệch cỡ này có thường xảy ra không? Nếu rất hiếm, ta nghi ngờ giả sử ban đầu.

Cách dễ hình dung nhất là **hoán vị**. Nếu A và B không khác nhau thì nhãn "A" và "B" gắn vào kết quả nào cũng được. Xáo nhãn hàng nghìn lần, ta thấy được may rủi tạo ra chênh lệch lớn cỡ nào. Hình dưới minh hoạ với hai nhóm độc lập, mỗi nhóm 15 kết quả. Với dữ liệu cặp như 6 bộ dữ liệu ở trên, chỉ được đổi nhãn trong từng cặp (mục 2.3).

![Phân phối hiệu trung bình khi xáo nhãn, hiệu quan sát 0.041 nằm ở vùng đuôi, p bằng 0.0135](../figures/tuan-4/ngay-25-hoan-vi.png)

## 2. Khái niệm

### 2.1. Các bước và p-value

1. **Giả thuyết không** $H_0$: thường là "không khác biệt". **Đối thuyết** $H_1$: có khác biệt.
2. Chọn **thống kê kiểm định** $T$, càng lớn (về trị tuyệt đối) càng trái với $H_0$.
3. Chọn **mức ý nghĩa** $\alpha$ trước khi xem kết quả, thường là 0.05.
4. Tính **p-value**: xác suất, **với điều kiện $H_0$ và các giả định của mô hình đều đúng**, nhận được thống kê ít nhất cực đoan bằng cái đã quan sát.

```math
p = P\big(\lvert T \rvert \ge \lvert t_{\mathrm{obs}} \rvert \mid H_0\big) \quad (\mathrm{two\ sided})
```

5. Bác bỏ $H_0$ nếu $p \le \alpha$. Nếu không thì **chưa đủ bằng chứng để bác bỏ**.

![Phân phối t với 5 bậc tự do, hai vùng đuôi ngoài 3.46 tô đỏ có tổng diện tích 0.018](../figures/tuan-4/ngay-25-p-value.png)

| Cách hiểu $p = 0.018$ | Đúng hay sai |
|---|---|
| "Nếu $H_0$ đúng, kết quả cực đoan cỡ này trở lên xảy ra 1.8% số lần." | Đúng |
| "Xác suất $H_0$ đúng là 1.8%." | Sai: đó là $P(H_0 \mid \mathrm{data})$, cần định lý Bayes và một prior |
| "Xác suất kết quả do may rủi là 1.8%." | Sai: cùng lỗi trên, nói bằng lời khác |
| "Khác biệt lớn và quan trọng." | Sai: $n$ đủ lớn thì khác biệt tí hon cũng cho $p$ nhỏ |
| Cho rằng $p = 0.3$ chứng minh hai mô hình như nhau | Sai: có thể chỉ là thiếu dữ liệu |

### 2.2. Hai loại sai lầm và power

| | $H_0$ đúng | $H_0$ sai |
|---|---|---|
| Bác bỏ $H_0$ | **Sai lầm loại I**, xác suất $\alpha$ | Đúng, xác suất $1 - \beta$ gọi là **power** |
| Không bác bỏ | Đúng | **Sai lầm loại II**, xác suất $\beta$ |

![Phân phối của z khi H0 đúng và khi H1 đúng với n bằng 10 và 32, tô vùng sai lầm loại I, loại II và power](../figures/tuan-4/ngay-25-sai-lam-power.png)

Power tăng khi khác biệt thật $\delta$ lớn, nhiễu $\sigma$ nhỏ, $n$ lớn, hoặc $\alpha$ lớn. Với kiểm định cặp hai phía, cỡ mẫu gần đúng để đạt power $1 - \beta$ là

```math
n \approx \left(\frac{(z_{1-\alpha/2} + z_{1-\beta})\,\sigma_d}{\delta}\right)^2
```

Ở đây $\sigma_d$ là độ lệch chuẩn của hiệu từng cặp. Với $\alpha = 0.05$ và power 80%, tổng hai phân vị là $1.96 + 0.842 = 2.802$.

### 2.3. Bốn kiểm định cần biết

**t-test cặp.** Có $n$ cặp, hiệu $d_i = a_i - b_i$, trung bình $\bar{d}$, độ lệch chuẩn mẫu $s_d$:

```math
t = \frac{\bar{d}}{s_d/\sqrt{n}}, \qquad n - 1 \; \mathrm{df}
```

Giả định: các $d_i$ **độc lập với nhau**, gần chuẩn hoặc $n$ lớn. Ghép cặp loại bỏ phần biến động chung (bộ dữ liệu khó thì khó cho cả hai).

**Hoán vị.** Hai nhóm độc lập: xáo nhãn nhóm. Dữ liệu cặp: đổi dấu ngẫu nhiên từng $d_i$. p-value là tỉ lệ lần xáo có thống kê ít nhất cực đoan bằng quan sát. Không cần dạng chuẩn, nhưng cần nhãn hoán đổi được khi $H_0$ đúng. Khi xáo ngẫu nhiên $B$ lần, dùng $(c + 1)/(B + 1)$ với $c$ là số lần cực đoan, để không bao giờ ra $p = 0$.

**McNemar.** Hai mô hình phân loại trên **cùng một tập test**. Chỉ các ca hai mô hình bất đồng mới mang thông tin:

| | B đúng | B sai |
|---|---|---|
| A đúng | $n_{11}$ | $b$ |
| A sai | $c$ | $n_{00}$ |

Nếu hai mô hình có cùng tỉ lệ lỗi thì mỗi ca bất đồng nghiêng về bên nào cũng như tung đồng xu. Vậy khi cố định tổng $b + c$, $b \sim \mathrm{Binomial}(b + c, 0.5)$, cho kiểm định chính xác. Khi $b + c$ đủ lớn (thường lấy từ 25), dùng $\chi^2 = (b-c)^2/(b+c)$ với 1 bậc tự do.

**Hai nhóm độc lập.** Dùng t-test Welch (không giả sử hai phương sai bằng nhau), hoặc hoán vị.

```mermaid
flowchart TD
  Q1{"Dữ liệu so sánh<br/>có dạng gì?"}:::q
  Q1 -- "đúng/sai trên<br/>cùng tập test" --> M["McNemar"]:::t
  Q1 -- "F1, AUC, BLEU trên<br/>cùng tập test" --> P["Hoán vị theo cặp<br/>hoặc bootstrap cặp"]:::t
  Q1 -- "điểm trên nhiều bộ<br/>dữ liệu độc lập" --> Q2{"Hiệu gần chuẩn<br/>hoặc n lớn?"}:::q
  Q2 -- "có" --> T["t-test cặp"]:::t
  Q2 -- "không" --> S["Đổi dấu ngẫu nhiên"]:::t
  Q1 -- "điểm từng fold CV" --> C["Fold không độc lập:<br/>t-test có hiệu chỉnh"]:::w
  Q1 -- "hai nhóm người dùng<br/>khác nhau, A/B test" --> W["t-test Welch<br/>hoặc hoán vị nhãn"]:::t
  M --> H
  P --> H
  T --> H
  S --> H
  C --> H
  W --> H["Nhiều phép so sánh?<br/>Holm hoặc Benjamini–Hochberg"]:::h
  classDef q fill:#6a4ce2,color:#ffffff,stroke:#3f2a96
  classDef t fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef w fill:#f47230,color:#191919,stroke:#b8480f
  classDef h fill:#00b894,color:#191919,stroke:#00705a
```

### 2.4. Đa kiểm định

Chạy $m$ kiểm định độc lập, mọi $H_0$ đều đúng, mỗi cái ở mức $\alpha$. Xác suất có ít nhất một phát hiện giả là $1 - (1-\alpha)^m$. Với $m = 20$ và $\alpha = 0.05$ là khoảng 64%.

![Xác suất có ít nhất một phát hiện giả tăng nhanh theo số kiểm định, Bonferroni giữ ở dưới 0.05](../figures/tuan-4/ngay-25-da-kiem-dinh.png)

Sắp p-value tăng dần $p_{(1)} \le \dots \le p_{(m)}$.

- **Bonferroni**: bác bỏ khi $p \le \alpha/m$. Kiểm soát xác suất có ít nhất một phát hiện giả (FWER), kể cả khi các kiểm định phụ thuộc nhau.
- **Holm**: đi từ $i = 1$, so $p_{(i)}$ với $\alpha/(m - i + 1)$, dừng ở lần đầu không đạt. Cũng kiểm soát FWER và không bao giờ kém Bonferroni.
- **Benjamini–Hochberg (BH)**: tìm $i$ lớn nhất có $p_{(i)} \le \frac{i}{m}\alpha$, bác bỏ mọi giả thuyết từ 1 đến $i$. Kiểm soát tỉ lệ phát hiện giả kỳ vọng (FDR) khi các kiểm định độc lập hoặc phụ thuộc dương theo một nghĩa nhất định.

### 2.5. Bẫy: t-test trên các fold cross-validation

Trong 10-fold CV, hai tập train bất kỳ dùng chung $8/9$ dữ liệu của nhau. Điểm số các fold vì thế tương quan, trong khi t-test cặp đòi hỏi độc lập. Hệ quả: $s_d^2/k$ thường **đánh giá thấp** phương sai thật của $\bar{d}$, $t$ bị thổi phồng, sai lầm loại I vượt xa 5%.

Một cách sửa hay dùng là hiệu chỉnh Nadeau–Bengio, tăng phương sai theo tỉ lệ kích thước test trên train:

```math
t_{\mathrm{corr}} = \frac{\bar{d}}{\sqrt{\left(\dfrac{1}{k} + \dfrac{n_{\mathrm{test}}}{n_{\mathrm{train}}}\right)s_d^2}}, \qquad k - 1 \; \mathrm{df}
```

Đây là phép hiệu chỉnh gần đúng, dựa trên giả định về mức tương quan chứ không phải kết quả chính xác. Tăng số lần lặp CV mà giữ công thức cũ làm mọi thứ tệ hơn: $k$ tăng giả tạo, $t$ lớn tuỳ ý.

## 3. Ví dụ tính tay

**Ví dụ 1: t-test cặp.** Hiệu A − B (điểm phần trăm) trên 6 bộ dữ liệu độc lập: 2, 1, 3, 0, 2, 4.

1. $\bar{d} = 12/6 = 2$. Độ lệch: $0, -1, 1, -2, 0, 2$, tổng bình phương 10.
2. $s_d^2 = 10/5 = 2$. $\mathrm{SE} = \sqrt{2/6} \approx 0.577$.
3. $t = 2/0.577 \approx 3.464$ với 5 bậc tự do. Ngưỡng 5% là 2.571, nên bác bỏ $H_0$. p-value khoảng 0.018.
4. Khoảng 95% cho hiệu: $2 \pm 2.571 \times 0.577 = [0.52, 3.48]$. Nên báo cáo khoảng này cùng p-value.

**Ví dụ 2: đổi dấu trên cùng dữ liệu.** Có $2^6 = 64$ cách gán dấu. Tổng quan sát là 12, cũng là lớn nhất có thể. Trị tuyệt đối của tổng đạt 12 chỉ khi năm hiệu khác 0 cùng dấu: 2 cách, nhân 2 vì dấu của số 0 không ảnh hưởng, được 4. Vậy $p = 4/64 = 0.0625$.

Hai kết quả nằm hai bên mốc 0.05. t-test dùng thêm giả định chuẩn; hoán vị không dùng, và với 6 cặp nó không thể cho p nhỏ hơn $2/64$. Bằng chứng ở đây chỉ vừa phải, dù chọn kiểm định nào. Phải chọn kiểm định trước khi xem kết quả.

**Ví dụ 3: McNemar.** 1000 ảnh test, A đúng B sai: $b = 25$. A sai B đúng: $c = 10$. $\chi^2 = 15^2/35 \approx 6.43$, vượt ngưỡng 3.841. Kiểm định chính xác cho $p \approx 0.017$. Số 965 ảnh còn lại không ảnh hưởng đến kết luận.

## 4. Ứng dụng trong ML

- **So sánh hai mô hình phân loại trên cùng tập test:** McNemar. Lưu ý nó so sánh hai mô hình **đã huấn luyện xong**, không nói về việc thuật toán A tốt hơn thuật toán B khi huấn luyện lại.
- **So sánh hai thuật toán:** cần nhiều lần huấn luyện độc lập (nhiều seed, nhiều bộ dữ liệu).
- **A/B test:** tính cỡ mẫu trước. Xem p-value mỗi ngày rồi dừng ngay khi $p \lt 0.05$ sẽ đẩy sai lầm loại I lên cao.
- **Tìm siêu tham số:** thử 100 cấu hình rồi chọn cái tốt nhất trên validation cũng là đa kiểm định. Báo cáo kết quả trên tập test chưa dùng lần nào.

## 5. Code NumPy

```python
import itertools, math
import numpy as np

def p_t_hai_phia(t, df, m=200_001):
    """p-value hai phía của phân phối t, tích phân số từ 0 đến |t|."""
    x = np.linspace(0, abs(t), m)
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    y = c * (1 + x**2 / df) ** (-(df + 1) / 2)
    return 1 - 2 * np.sum((y[1:] + y[:-1]) / 2) * (x[1] - x[0])

d = np.array([2, 1, 3, 0, 2, 4])
t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
print(f"t = {t:.3f}  p (t-test cặp) = {p_t_hai_phia(t, len(d) - 1):.4f}")

dau = np.array(list(itertools.product([1, -1], repeat=len(d))))
print("p (đổi dấu, liệt kê hết) =", np.mean(np.abs(dau @ d) >= abs(d.sum())))

def mcnemar(b, c):
    n = b + c
    duoi = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * duoi), math.erfc(math.sqrt((b - c) ** 2 / n / 2))

print("McNemar: chính xác %.4f, xấp xỉ chi bình phương %.4f" % mcnemar(25, 10))
```

```text
t = 3.464  p (t-test cặp) = 0.0180
p (đổi dấu, liệt kê hết) = 0.0625
McNemar: chính xác 0.0167, xấp xỉ chi bình phương 0.0112
```

Mô phỏng sai lầm loại I khi các fold tương quan. Hai mô hình ngang nhau hoàn toàn, tương quan giữa các hiệu bằng 0.1:

```python
import numpy as np

rng = np.random.default_rng(0)
k, rho, lan = 10, 0.1, 100_000
chung = rng.normal(size=(lan, 1))
d = np.sqrt(rho) * chung + np.sqrt(1 - rho) * rng.normal(size=(lan, k))
tb, s2 = d.mean(axis=1), d.var(axis=1, ddof=1)
nguong = 2.262                                      # t, 9 bậc tự do, 95%
thuong = tb / np.sqrt(s2 / k)
hieu_chinh = tb / np.sqrt((1 / k + 1 / 9) * s2)     # test/train = 10%/90%
print(f"t-test thường: bác bỏ sai {np.mean(np.abs(thuong) > nguong):.1%}")
print(f"có hiệu chỉnh: bác bỏ sai {np.mean(np.abs(hieu_chinh) > nguong):.1%}")
```

```text
t-test thường: bác bỏ sai 15.3%
có hiệu chỉnh: bác bỏ sai 4.9%
```

Hiệu chỉnh đưa về đúng 5% ở đây vì ta chọn tương quan đúng bằng mức mà công thức giả định. Dữ liệu thật có thể lệch khỏi mức đó.

## 6. Lỗi thường gặp

- **"Không có ý nghĩa thống kê" thành "không khác nhau".** Xem khoảng tin cậy: $[-0.1, 0.2]$ và $[-8, 9]$ đều chứa 0, nhưng nói hai chuyện khác hẳn.
- **Chỉ báo p-value.** Luôn kèm độ lớn khác biệt và khoảng tin cậy.
- **Chọn kiểm định, chọn metric hoặc bỏ dữ liệu sau khi đã xem p.** Khi đó p không còn đúng nghĩa.
- **Dùng t-test hai mẫu độc lập cho dữ liệu cặp.** Mất power vì không loại được biến động chung.
- **Đếm mỗi ảnh là một quan sát độc lập khi nhiều ảnh thuộc một bệnh nhân.**

## 7. Bài tập

**Bài 1.** Một bài báo viết: $p = 0.03$, vậy có 97% khả năng phương pháp của chúng tôi tốt hơn. Sửa lại câu này.

<details><summary>Lời giải</summary>

"Nếu hai phương pháp thật ra ngang nhau và các giả định của kiểm định đúng, chênh lệch cực đoan như vậy trở lên xảy ra khoảng 3% số lần." Con số 97% là xác suất của giả thuyết, p-value không cho biết điều đó.

</details>

**Bài 2.** Hiệu trên 5 bộ dữ liệu: 0.5, 1.0, −0.2, 0.8, 0.4. Làm t-test cặp mức 5%.

<details><summary>Lời giải</summary>

$\bar{d} = 0.5$. Tổng bình phương độ lệch: $0 + 0.25 + 0.49 + 0.09 + 0.01 = 0.84$. $s_d^2 = 0.21$, $\mathrm{SE} = \sqrt{0.21/5} \approx 0.205$, $t \approx 2.44$. Ngưỡng với 4 bậc tự do là 2.776. Chưa bác bỏ. Khoảng 95%: $[-0.07, 1.07]$, vẫn rộng, nên chưa thể nói hai bên như nhau.

</details>

**Bài 3.** Trên cùng tập test, $b = 14$, $c = 4$. Vì sao nên dùng kiểm định chính xác? Tính p.

<details><summary>Lời giải</summary>

$b + c = 18 \lt 25$ nên xấp xỉ $\chi^2$ kém tin cậy. $p = 2\sum_{i=0}^{4}\binom{18}{i}/2^{18} = 2 \times 4048/262144 \approx 0.031$. Bác bỏ ở mức 5%.

</details>

**Bài 4.** Bốn p-value: 0.004, 0.012, 0.030, 0.040. Với $\alpha = 0.05$, mỗi phương pháp Bonferroni, Holm, BH bác bỏ bao nhiêu giả thuyết?

<details><summary>Lời giải</summary>

- Bonferroni: ngưỡng 0.0125, bác bỏ 2 (0.004 và 0.012).
- Holm: $0.004 \le 0.0125$ đạt; $0.012 \le 0.0167$ đạt; $0.030 \gt 0.025$ dừng. Bác bỏ 2.
- BH: ngưỡng 0.0125, 0.025, 0.0375, 0.05. Cả bốn đều đạt, bác bỏ 4. BH bác bỏ nhiều hơn vì nó kiểm soát một đại lượng dễ tính hơn (FDR).

</details>

**Bài 5.** Muốn phát hiện khác biệt $\delta = 0.2\sigma_d$ với power 80%, mức 5% hai phía. Cần bao nhiêu cặp?

<details><summary>Lời giải</summary>

$n \approx (2.802/0.2)^2 \approx 196.3$, làm tròn lên 197 cặp. Khác biệt nhỏ đi một nửa thì cần gấp bốn lần dữ liệu.

</details>

**Bài 6.** 10-fold CV cho $\bar{d} = 0.8$, $s_d = 1.0$. So sánh kết luận của t-test thường và bản hiệu chỉnh.

<details><summary>Lời giải</summary>

Thường: $t = 0.8/\sqrt{0.1} \approx 2.53 \gt 2.262$, bác bỏ. Hiệu chỉnh: $\sqrt{1/10 + 1/9} \approx 0.459$, $t \approx 1.74 \lt 2.262$, chưa bác bỏ. Kết luận "có ý nghĩa" ban đầu chỉ đứng được nhờ giả định độc lập sai.

</details>

## 8. Tóm tắt

| Khái niệm | Cần nhớ |
|---|---|
| p-value | $P(\lvert T \rvert \ge \lvert t_{\mathrm{obs}} \rvert \mid H_0)$, không phải $P(H_0 \mid \mathrm{data})$ |
| Loại I, loại II | $\alpha$: báo động giả; $\beta$: bỏ sót |
| Power | $1 - \beta$, tăng theo $n$ và $\delta/\sigma$ |
| t-test cặp | $t = \bar{d}/(s_d/\sqrt{n})$, cần các cặp độc lập |
| McNemar | Chỉ dùng $b$ và $c$ |
| Bonferroni | So từng p với $\alpha/m$ |
| CV | Fold không độc lập, phải hiệu chỉnh |

## 9. Đọc thêm

- **AoS**: Wasserman, [All of Statistics](https://doi.org/10.1007/978-0-387-21736-9), phần kiểm định giả thuyết và p-value.
- **ISL**: [An Introduction to Statistical Learning](https://www.statlearning.com/), phần đa kiểm định.
- **ST**: [Seeing Theory](https://seeing-theory.brown.edu/), phần suy luận tần suất.
- Học tiếp ở phụ lục: [Thông tin Fisher, Spearman, ANOVA](../phu-luc/thong-tin-fisher-spearman-anova.md).

---

Bài trước: [Ngày 24: Khoảng tin cậy và bootstrap](ngay-24-khoang-tin-cay-bootstrap.md) · [Trang tuần 4](README.md) · Bài sau: [Ngày 26: Hồi quy dưới góc nhìn thống kê](ngay-26-hoi-quy-goc-nhin-thong-ke.md)
