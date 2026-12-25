# Ngày 24: Khoảng tin cậy và bootstrap

> **Học xong bài này bạn sẽ:** tính được khoảng tin cậy cho trung bình và cho accuracy, diễn giải nó đúng nghĩa, và dùng bootstrap cho những metric không có công thức sẵn.
>
> **Cần học trước:** ngày 20 (định lý giới hạn trung tâm), ngày 22 (sai số chuẩn).

## 1. Trực giác

Bạn báo cáo accuracy 90%. Trên 100 ảnh test hay trên 10 000 ảnh? Hai trường hợp đáng tin rất khác nhau, nhưng con số 90% không nói ra điều đó. **Khoảng tin cậy** (confidence interval, CI) bổ sung phần còn thiếu: một dải giá trị kèm theo quy trình có tỉ lệ thành công biết trước.

Hình sau là cách hiểu quan trọng nhất của cả bài. Ta lấy 100 mẫu khác nhau từ cùng một tổng thể và dựng 100 khoảng 95%.

![100 khoảng tin cậy dựng từ 100 mẫu, 95 khoảng chứa trung bình thật 50, 5 khoảng màu đỏ trượt](../figures/tuan-4/ngay-24-100-khoang-tin-cay.png)

Đường đen (giá trị thật) đứng yên. Các khoảng mới là thứ nhảy lung tung. Về lâu dài, khoảng 95% số khoảng dựng theo cách này chứa giá trị thật. Trong thực tế bạn chỉ có **một** khoảng, và không biết nó xanh hay đỏ.

## 2. Khái niệm

### 2.1. Định nghĩa và diễn giải

Khoảng tin cậy mức $1 - \alpha$ cho tham số $\theta$ là một cặp thống kê $(A, B)$ thoả

```math
P(A \le \theta \le B) \ge 1 - \alpha, \qquad \forall\, \theta
```

Xác suất ở đây tính theo sự ngẫu nhiên của mẫu, tức của $A$ và $B$, không phải của $\theta$.

| Câu nói về khoảng 95% là $[0.83, 0.95]$ | Đúng hay sai |
|---|---|
| "Quy trình tạo ra khoảng này chứa giá trị thật trong 95% số lần lặp lại việc lấy mẫu." | Đúng |
| "Xác suất giá trị thật nằm trong $[0.83, 0.95]$ là 95%." | Sai theo nghĩa tần suất: hai đầu đã là số cụ thể, giá trị thật cố định, nên hoặc chứa hoặc không |
| "95% dữ liệu nằm trong khoảng này." | Sai: khoảng này nói về tham số, không nói về từng quan sát |
| "Lặp lại thí nghiệm, 95% kết quả mới rơi vào khoảng này." | Sai: kết quả mới cũng dao động quanh giá trị thật, không quanh khoảng cũ |

Muốn nói "xác suất tham số nằm trong khoảng là 95%", bạn cần **khoảng khả tín** (credible interval) của Bayes, và cần một prior.

### 2.2. Khoảng cho trung bình: phân phối t

Nếu dữ liệu i.i.d. chuẩn và biết $\sigma$ thì $(\bar{X} - \mu)/(\sigma/\sqrt{n})$ có phân phối chuẩn tắc. Thực tế ta phải thay $\sigma$ bằng $s$, mà $s$ cũng dao động. Đại lượng

```math
T = \frac{\bar{X} - \mu}{s/\sqrt{n}}
```

theo **phân phối t** với $n-1$ bậc tự do, khi dữ liệu là i.i.d. chuẩn. Phân phối t đối xứng quanh 0, đuôi dày hơn chuẩn, và tiến về chuẩn khi $n$ lớn.

![Mật độ phân phối t với 2, 4 và 30 bậc tự do so với phân phối chuẩn, đuôi dày hơn khi ít bậc tự do](../figures/tuan-4/ngay-24-phan-phoi-t.png)

Từ đó có khoảng tin cậy, với $t^\star$ là phân vị $1 - \alpha/2$ của phân phối t:

```math
\bar{x} \pm t^\star \cdot \frac{s}{\sqrt{n}}
```

| Bậc tự do | 2 | 4 | 5 | 9 | 15 | 19 | 30 | Rất lớn |
|---|---|---|---|---|---|---|---|---|
| $t^\star$ cho 95% | 4.303 | 2.776 | 2.571 | 2.262 | 2.131 | 2.093 | 2.042 | 1.960 |

Dữ liệu không chuẩn thì khoảng này chỉ gần đúng. Nó dùng tốt khi $n$ lớn nhờ định lý giới hạn trung tâm, và kém khi $n$ nhỏ mà dữ liệu lệch mạnh.

Độ rộng khoảng tỉ lệ với $1/\sqrt{n}$: muốn hẹp đi một nửa phải có gấp bốn lần dữ liệu.

### 2.3. Khoảng cho tỉ lệ: Wald và Wilson

Accuracy là tỉ lệ $\hat{p} = k/n$. Cách đơn giản nhất là **khoảng Wald**:

```math
\hat{p} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}, \qquad z = 1.96
```

Nó hỏng khi $n$ nhỏ hoặc $\hat{p}$ gần 0 hay 1. Đúng 20/20 thì khoảng thành $[1, 1]$, như thể mô hình hoàn hảo.

**Khoảng Wilson** lấy tập mọi $p$ thoả $\lvert\hat{p} - p\rvert \le z\sqrt{p(1-p)/n}$, tức dùng sai số chuẩn tại $p$ thay vì tại $\hat{p}$. Giải bất phương trình bậc hai theo $p$:

```math
\frac{1}{1 + z^2/n}\left[\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}\right]
```

![Tỉ lệ bao phủ của khoảng Wald tụt xa dưới 95 phần trăm khi p gần 1, khoảng Wilson bám quanh 95 phần trăm](../figures/tuan-4/ngay-24-wald-wilson.png)

Đường răng cưa là do $k$ chỉ nhận giá trị nguyên. Wilson không bao giờ vượt ra ngoài $[0, 1]$.

### 2.4. Bootstrap

F1, AUC, trung vị, BLEU không có công thức sai số chuẩn gọn. **Bootstrap** thay việc lấy mẫu mới từ tổng thể bằng việc lấy mẫu lại **có hoàn lại** từ chính dữ liệu đang có.

```mermaid
flowchart TD
  A["Mẫu gốc gồm n quan sát"]:::d --> B["Rút n quan sát<br/>có hoàn lại"]:::s
  B --> C["Tính metric trên mẫu vừa rút"]:::s
  C --> D{"Đủ B lần?<br/>ví dụ B = 10 000"}:::q
  D -- "chưa" --> B
  D -- "đủ" --> E["B giá trị metric<br/>= phân phối bootstrap"]:::r
  E --> F["Độ lệch chuẩn<br/>= sai số chuẩn ước lượng"]:::r
  E --> G["Phân vị 2.5% và 97.5%<br/>= khoảng tin cậy 95%"]:::r
  classDef d fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef s fill:#f2a600,color:#191919,stroke:#9a6900
  classDef q fill:#6a4ce2,color:#ffffff,stroke:#3f2a96
  classDef r fill:#00b894,color:#191919,stroke:#00705a
```

![Mẫu gốc 60 độ trễ và phân phối của 10 000 trung vị bootstrap với khoảng phân vị 95 phần trăm](../figures/tuan-4/ngay-24-bootstrap.png)

Phân phối bootstrap của trung vị lởm chởm, vì trung vị của mẫu lại chỉ rơi vào các giá trị có sẵn (hoặc trung bình của hai giá trị đó).

**Khi nào dùng được.** Mẫu phải đại diện cho tổng thể, các đơn vị được rút phải độc lập, và metric phải đủ trơn theo dữ liệu. Bootstrap phân vị kém chính xác khi $n$ rất nhỏ, và hỏng với các thống kê cực trị như giá trị lớn nhất.

## 3. Ví dụ tính tay

**Ví dụ 1: khoảng t.** Huấn luyện cùng một mô hình với 5 seed, accuracy lần lượt 0.80, 0.82, 0.79, 0.83, 0.81.

1. $\bar{x} = 0.81$. Độ lệch: $-0.01, 0.01, -0.02, 0.02, 0$.
2. $s^2 = (1 + 1 + 4 + 4 + 0)\times 10^{-4}/4 = 2.5 \times 10^{-4}$, $s \approx 0.0158$.
3. $\mathrm{SE} = 0.0158/\sqrt{5} \approx 0.00707$.
4. Bậc tự do 4 nên $t^\star = 2.776$. Nửa độ rộng: $2.776 \times 0.00707 \approx 0.0196$.
5. Khoảng 95%: $[0.790, 0.830]$.

Khoảng này chỉ đo dao động do seed, với tập train và tập test cố định. Nó không bao gồm sai số do tập test hữu hạn.

**Ví dụ 2: Wilson.** Đúng 90 trên 100 ảnh, $z^2 = 3.8416$.

1. Mẫu số: $1 + 0.038416 = 1.038416$.
2. Tâm: $(0.9 + 0.019208)/1.038416 \approx 0.8852$.
3. Trong căn: $0.0009 + 3.8416/40000 \approx 0.000996$, căn bằng $0.03156$.
4. Nửa độ rộng: $1.96 \times 0.03156/1.038416 \approx 0.0596$.
5. Khoảng: $[0.826, 0.945]$. Khoảng Wald là $[0.841, 0.959]$.

## 4. Ứng dụng trong ML

- **Báo cáo metric trên tập test.** Accuracy dùng Wilson; F1, AUC, mAP dùng bootstrap trên các mẫu test. Luôn ghi rõ $n$ và nguồn biến động mà khoảng đó đo.
- **So sánh hai mô hình trên cùng tập test.** Bootstrap **theo cặp**: mỗi lần rút một bộ chỉ số, tính metric của cả hai mô hình trên đúng bộ đó, rồi lấy hiệu. Cách này giữ được tương quan giữa hai mô hình; tương quan thường dương nên khoảng của hiệu hẹp hơn.
- **Dữ liệu có nhóm.** Một bệnh nhân có nhiều ảnh thì phải rút lại theo bệnh nhân, không theo ảnh. Nếu không, khoảng sẽ hẹp giả tạo.
- **Bagging.** Random forest huấn luyện mỗi cây trên một mẫu bootstrap. Khoảng 36.8% dữ liệu không được rút ở mỗi lần và dùng để đánh giá (out-of-bag).

## 5. Code NumPy

```python
import numpy as np

def wald(k, n, z=1.96):
    p = k / n
    h = z * np.sqrt(p * (1 - p) / n)
    return p - h, p + h

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z**2 / n
    tam = (p + z**2 / (2 * n)) / d
    h = z / d * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return tam - h, tam + h

for k, n in [(90, 100), (20, 20)]:
    print(f"{k}/{n}  Wald [{wald(k, n)[0]:.3f}, {wald(k, n)[1]:.3f}]"
          f"  Wilson [{wilson(k, n)[0]:.3f}, {wilson(k, n)[1]:.3f}]")

rng = np.random.default_rng(0)                      # đo tỉ lệ bao phủ, p thật = 0.95, n = 50
k = rng.binomial(50, 0.95, size=100_000)
for ten, ham in [("Wald", wald), ("Wilson", wilson)]:
    lo, hi = ham(k, 50)
    print(f"{ten:6s} chứa p thật trong {np.mean((lo <= 0.95) & (0.95 <= hi)):.1%} số lần")
```

```text
90/100  Wald [0.841, 0.959]  Wilson [0.826, 0.945]
20/20  Wald [1.000, 1.000]  Wilson [0.839, 1.000]
Wald   chứa p thật trong 91.9% số lần
Wilson chứa p thật trong 96.3% số lần
```

Bootstrap theo cặp cho hiệu accuracy của hai mô hình:

```python
import numpy as np

rng = np.random.default_rng(1)
n = 500
kho = rng.random(n)                                 # độ khó của từng câu, dùng chung cho hai mô hình
A = (kho + rng.normal(0, 0.1, n) < 0.85).astype(float)   # 1 = đúng
B = (kho + rng.normal(0, 0.1, n) < 0.80).astype(float)
print(f"A = {A.mean():.3f}  B = {B.mean():.3f}  hiệu = {(A - B).mean():.3f}")

i = rng.integers(0, n, size=(10_000, n))            # cùng bộ chỉ số cho A và B
cap = A[i].mean(axis=1) - B[i].mean(axis=1)
j = rng.integers(0, n, size=(10_000, n))            # sai: rút riêng cho B
rieng = A[i].mean(axis=1) - B[j].mean(axis=1)
for ten, d in [("theo cặp", cap), ("rút riêng", rieng)]:
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{ten:9s}: SE = {d.std():.4f}  khoảng 95% [{lo:+.3f}, {hi:+.3f}]")
```

```text
A = 0.862  B = 0.830  hiệu = 0.032
theo cặp : SE = 0.0138  khoảng 95% [+0.004, +0.058]
rút riêng: SE = 0.0226  khoảng 95% [-0.012, +0.076]
```

Hai mô hình cùng sai ở câu khó, nên rút theo cặp cho sai số chuẩn nhỏ hơn. Ở đây khoảng theo cặp không chứa 0, còn khoảng rút riêng thì chứa: cùng dữ liệu, nhưng phân tích sai làm mất tín hiệu.

## 6. Lỗi thường gặp

- **Nói "95% khả năng tham số nằm trong khoảng này".** Con số 95% thuộc về quy trình, không thuộc về khoảng cụ thể.
- **Hai khoảng chồng nhau nên kết luận "không khác nhau".** Hai khoảng 95% riêng lẻ có thể chồng lên nhau mà hiệu vẫn khác 0 rõ rệt. Hãy dựng khoảng cho **hiệu**.
- **Ghi "0.81 ± 0.02" mà không nói ±0.02 là gì.** Có thể là độ lệch chuẩn, sai số chuẩn hay nửa khoảng 95%.
- **Dùng 1.96 khi chỉ có 3 đến 5 lần chạy.** Với 5 lần chạy phải dùng 2.776.
- **Bootstrap không hoàn lại.** Rút $n$ phần tử không hoàn lại từ $n$ phần tử luôn cho lại mẫu gốc.
- **Tin rằng bootstrap tạo thêm thông tin.** Nó chỉ đo độ bất định. Mẫu lệch thì mọi mẫu bootstrap cũng lệch.

## 7. Bài tập

**Bài 1.** Mẫu 16 giá trị có trung bình 72 và độ lệch chuẩn mẫu 8. Tính khoảng tin cậy 95% cho trung bình.

<details><summary>Lời giải</summary>

$\mathrm{SE} = 8/4 = 2$. Bậc tự do 15, $t^\star = 2.131$. Khoảng: $72 \pm 4.262 = [67.74, 76.26]$.

</details>

**Bài 2.** Đúng hay sai: "Khoảng 99% dựng từ cùng dữ liệu luôn hẹp hơn khoảng 95%, vì nó chính xác hơn."

<details><summary>Lời giải</summary>

Sai. Muốn quy trình trúng nhiều lần hơn thì lưới phải rộng hơn. Với $n$ lớn, hệ số tăng từ 1.96 lên 2.576.

</details>

**Bài 3.** Mô hình đúng 47 trên 50 ca. Tính khoảng Wald và Wilson 95%. Có gì bất thường ở khoảng Wald?

<details><summary>Lời giải</summary>

$\hat{p} = 0.94$. Wald: $0.94 \pm 1.96\sqrt{0.94 \times 0.06/50} = 0.94 \pm 0.066$, tức $[0.874, 1.006]$. Đầu trên vượt quá 1, vô nghĩa với một tỉ lệ. Wilson: $[0.838, 0.979]$.

</details>

**Bài 4.** Accuracy dự kiến khoảng 0.9. Cần bao nhiêu mẫu test để nửa độ rộng khoảng Wald 95% không quá 0.01?

<details><summary>Lời giải</summary>

$1.96\sqrt{0.09/n} \le 0.01$ suy ra $n \ge 1.96^2 \times 0.09/0.0001 = 3457.4$. Cần ít nhất 3458 mẫu.

</details>

**Bài 5.** Chứng minh khi $n$ lớn, xác suất một quan sát cụ thể không xuất hiện trong một mẫu bootstrap tiến về $e^{-1} \approx 0.368$.

<details><summary>Lời giải</summary>

Mỗi lượt rút bỏ qua nó với xác suất $1 - 1/n$. Các lượt độc lập nên xác suất bỏ qua cả $n$ lượt là $(1 - 1/n)^n$. Lấy log: $n\log(1 - 1/n) = n(-1/n - \frac{1}{2n^2} - \dots) \to -1$. Vậy giới hạn là $e^{-1}$.

</details>

**Bài 6.** Tập test có 2000 ảnh của 80 bệnh nhân. Mô tả cách bootstrap AUC cho đúng.

<details><summary>Lời giải</summary>

Rút 80 bệnh nhân có hoàn lại. Lấy **toàn bộ** ảnh của các bệnh nhân được rút (bệnh nhân rút hai lần thì ảnh xuất hiện hai lần), tính AUC. Lặp 10 000 lần, bỏ hoặc xử lý riêng những lần chỉ có một lớp, rồi lấy phân vị 2.5% và 97.5%. Cỡ mẫu hiệu dụng gần 80 hơn là 2000 nếu các ảnh của cùng bệnh nhân giống nhau.

</details>

## 8. Tóm tắt

| Tình huống | Khoảng 95% | Điều kiện |
|---|---|---|
| Trung bình | $\bar{x} \pm t^\star s/\sqrt{n}$ | i.i.d. và gần chuẩn, hoặc $n$ lớn |
| Tỉ lệ, đơn giản | $\hat{p} \pm 1.96\sqrt{\hat{p}(1-\hat{p})/n}$ | $n$ lớn, $\hat{p}$ xa 0 và 1 |
| Tỉ lệ, nên dùng | Wilson | Ổn định hơn Wald nhiều khi $\hat{p}$ gần 0 hoặc 1 |
| Metric bất kỳ | Phân vị bootstrap 2.5% và 97.5% | Các đơn vị rút độc lập, $n$ không quá nhỏ |

Diễn giải: 95% là tỉ lệ thành công dài hạn của quy trình.

## 9. Đọc thêm

- **AoS**: Wasserman, [All of Statistics](https://doi.org/10.1007/978-0-387-21736-9), phần khoảng tin cậy và bootstrap.
- **ISL**: [An Introduction to Statistical Learning](https://www.statlearning.com/), phần các phương pháp lấy mẫu lại.
- **ST**: [Seeing Theory](https://seeing-theory.brown.edu/), hoạt hình khoảng tin cậy và bootstrap.

---

Bài trước: [Ngày 23: MLE và MAP](ngay-23-mle-map.md) · [Trang tuần 4](README.md) · Bài sau: [Ngày 25: Kiểm định giả thuyết](ngay-25-kiem-dinh-gia-thuyet.md)
