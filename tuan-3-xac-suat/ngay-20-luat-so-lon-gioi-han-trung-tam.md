# Ngày 20: Luật số lớn, định lý giới hạn trung tâm và Monte Carlo

> **Học xong bài này bạn làm được:** chặn xác suất lệch xa bằng Markov và Chebyshev, phân biệt luật số lớn với định lý giới hạn trung tâm, tính sai số chuẩn của accuracy, ước lượng một tích phân bằng Monte Carlo kèm sai số.
>
> **Cần học trước:** [Ngày 18](ngay-18-ky-vong-phuong-sai.md) (kỳ vọng, phương sai của trung bình), [Ngày 17](ngay-17-bien-ngau-nhien-phan-phoi.md) (phân phối chuẩn).

## 1. Trực giác

Bạn đo accuracy 90% trên 100 ảnh. Đồng nghiệp đo 90% trên 10000 ảnh. Hai con số giống nhau, mức đáng tin khác nhau. Khác bao nhiêu?

Hai định lý trả lời hai phần của câu hỏi:

- **Luật số lớn (LLN):** trung bình mẫu tiến về kỳ vọng thật. Nó nói *đi tới đâu*.
- **Định lý giới hạn trung tâm (CLT):** độ lệch quanh kỳ vọng có dạng Gauss, độ rộng tỉ lệ với $1/\sqrt{n}$. Nó nói *còn cách bao xa*.

![Bốn đường trung bình mẫu Bernoulli dao động mạnh lúc đầu rồi dồn về 0.3](../figures/tuan-3/ngay-20-luat-so-lon.png)

Bốn lần chạy bắt đầu rất khác nhau rồi cùng dồn về 0.3. Dải xám là $\pm 2$ sai số chuẩn tại từng $n$. Thỉnh thoảng một đường ra ngoài dải là bình thường, vì tại mỗi $n$ dải chỉ chứa khoảng 95% khả năng.

## 2. Khái niệm

Trong cả bài, $X_1, \dots, X_n$ là các biến **i.i.d.** (độc lập, cùng phân phối) có kỳ vọng $\mu$, và **trung bình mẫu** là

```math
\bar{X}_n = \frac{1}{n}\sum_{i=1}^{n} X_i
```

### 2.1. Bất đẳng thức Markov

Nếu $X \ge 0$ và $a \gt 0$ thì

```math
P(X \ge a) \le \frac{\mathbb{E}[X]}{a}
```

**Chứng minh.** Gọi $\mathbf{1}[X \ge a]$ là biến bằng 1 khi $X \ge a$, bằng 0 khi không. Vì $X \ge 0$, luôn có $X \ge a \cdot \mathbf{1}[X \ge a]$. Lấy kỳ vọng hai vế rồi chia cho $a$.

Điều kiện **không âm** là bắt buộc. Nếu $X$ có thể âm, các giá trị âm kéo kỳ vọng xuống và chặn trên sai.

### 2.2. Bất đẳng thức Chebyshev

Nếu $X$ có phương sai hữu hạn $\sigma^2 \gt 0$, với mọi $k \gt 0$:

```math
P(\lvert X - \mu \rvert \ge k\sigma) \le \frac{1}{k^2}
```

**Chứng minh.** Áp dụng Markov cho biến không âm $(X-\mu)^2$ với $a = k^2\sigma^2$.

![Chặn Chebyshev so với xác suất thật của phân phối mũ và phân phối chuẩn, trục tung thang log](../figures/tuan-3/ngay-20-chebyshev.png)

Chebyshev không cần biết dạng phân phối, đổi lại nó lỏng. Tại $k = 3$ chặn là 0.111, trong khi Gauss chỉ có 0.0027.

### 2.3. Luật số lớn

**Dạng yếu.** Với mọi $\epsilon \gt 0$, khi $n \to \infty$:

```math
P(\lvert \bar{X}_n - \mu \rvert \ge \epsilon) \to 0
```

**Chứng minh khi phương sai hữu hạn.** Từ Ngày 18, $\mathbb{E}[\bar{X}_ n] = \mu$ và $\mathrm{Var}(\bar{X}_ n) = \sigma^2/n$. Chebyshev cho

```math
P(\lvert \bar{X}_n - \mu \rvert \ge \epsilon) \le \frac{\sigma^2}{n\epsilon^2} \to 0
```

Định lý vẫn đúng khi chỉ có $\mathbb{E}[\lvert X \rvert] \lt \infty$, nhưng chứng minh dài hơn. **Dạng mạnh** nói rằng, cũng với điều kiện đó, dãy $\bar{X}_ n$ hội tụ về $\mu$ với xác suất 1.

LLN **không** nói rằng chuỗi thua sẽ được bù bằng chuỗi thắng. Độ lệch ban đầu không bị bù trừ, nó chỉ bị pha loãng bởi $n$ ngày càng lớn.

### 2.4. Định lý giới hạn trung tâm

Nếu $X_i$ **i.i.d.** với **phương sai hữu hạn** $\sigma^2 \gt 0$, thì

```math
\frac{\sqrt{n}\,(\bar{X}_n - \mu)}{\sigma} \;\xrightarrow{d}\; \mathcal{N}(0, 1)
```

Mũi tên có chữ $d$ là **hội tụ theo phân phối**: CDF vế trái tiến về CDF $\Phi$ của $\mathcal{N}(0,1)$ tại mọi điểm. Dùng thực tế: khi $n$ đủ lớn,

```math
\bar{X}_n \approx \mathcal{N}\left(\mu, \frac{\sigma^2}{n}\right)
```

![Histogram trung bình mẫu của phân phối mũ với n bằng 1, 5, 30, 200, dần khớp với đường Gauss](../figures/tuan-3/ngay-20-clt.png)

Ba điều cần chú ý:

1. CLT nói về phân phối của **trung bình mẫu**, không nói dữ liệu gốc trở thành Gauss. Thu thập thêm dữ liệu mũ thì histogram dữ liệu vẫn là mũ.
2. Quy tắc $n \ge 30$ là đủ chỉ là thói quen. Trong hình, $n = 30$ vẫn còn lệch nhẹ. Phân phối càng lệch, đuôi càng dày thì cần $n$ càng lớn.
3. Phương sai vô hạn thì CLT dạng này không áp dụng. Với phân phối Cauchy, đến kỳ vọng cũng không có, và trung bình của $n$ mẫu Cauchy lại có đúng phân phối Cauchy ban đầu.

### 2.5. Sai số chuẩn

**Sai số chuẩn** (standard error) là độ lệch chuẩn của trung bình mẫu:

```math
\mathrm{SE} = \frac{\sigma}{\sqrt{n}}
```

Phân biệt: $\sigma$ mô tả độ tản mát của **từng mẫu**, không giảm khi thêm dữ liệu. $\mathrm{SE}$ mô tả độ bất định của **trung bình**, giảm theo $1/\sqrt{n}$. Muốn sai số nhỏ đi 10 lần phải cần gấp 100 lần dữ liệu.

Theo CLT, với xác suất khoảng 95%, $\bar{X}_ n$ nằm trong $\mu \pm 1.96 \mathrm{SE}$. Khi chưa biết $\sigma$, thay bằng độ lệch chuẩn mẫu (Ngày 24 bàn kỹ hơn).

### 2.6. Chặn mạnh hơn cho biến bị chặn

Nếu $X_i$ độc lập, cùng kỳ vọng $\mu$ và luôn nằm trong $[0, 1]$, **bất đẳng thức Hoeffding** cho, với mọi $n$ và $\epsilon \gt 0$:

```math
P(\lvert \bar{X}_n - \mu \rvert \ge \epsilon) \le 2e^{-2n\epsilon^2}
```

Đây là chặn đúng với $n$ hữu hạn, không phải xấp xỉ như CLT, và giảm theo hàm mũ. Lý thuyết học thống kê dùng nó để chặn khoảng cách giữa lỗi trên tập kiểm tra và lỗi thật.

### 2.7. Monte Carlo

Nhiều đại lượng là kỳ vọng $I = \mathbb{E}[g(X)]$ mà tích phân không tính được bằng tay. **Monte Carlo** lấy mẫu $x_i$ i.i.d. từ $p$ rồi tính trung bình:

```math
\hat{I}_n = \frac{1}{n}\sum_{i=1}^{n} g(x_i)
```

LLN bảo đảm $\hat{I}_ n$ hội tụ về $I$. Nếu $g(X)$ có phương sai hữu hạn, sai số điển hình là $\mathrm{sd}(g(X))/\sqrt{n}$ với $\mathrm{sd}$ là độ lệch chuẩn. Tốc độ $1/\sqrt{n}$ **không phụ thuộc số chiều**, trong khi chia lưới trong $d$ chiều cần số điểm tăng theo hàm mũ của $d$. Hằng số độ lệch chuẩn thì vẫn có thể lớn khi chiều cao.

![Điểm ngẫu nhiên trong hình vuông để ước lượng số pi, và sai số giảm theo một trên căn n](../figures/tuan-3/ngay-20-monte-carlo.png)

## 3. Ví dụ tính tay

**Ví dụ 1. Độ tin cậy của accuracy.** Mỗi dự đoán đúng hay sai là Bernoulli $(p)$, $\sigma^2 = p(1-p)$. Với accuracy 0.9:

| $n$ | $\mathrm{SE} = \sqrt{0.09/n}$ | khoảng $\pm 1.96 \mathrm{SE}$ |
|---|---|---|
| 100 | 0.0300 | $\pm 0.059$ |
| 1000 | 0.0095 | $\pm 0.019$ |
| 10000 | 0.0030 | $\pm 0.006$ |

Trên 1000 ảnh, nếu hai mô hình được đo trên hai tập test riêng thì chênh lệch 90.0% và 90.5% nằm gọn trong nhiễu. Nếu đo trên cùng một tập, nên so theo cặp (McNemar, ngày 25).

**Ví dụ 2. 100 xúc xắc.** $\mu = 3.5$, $\sigma^2 = 35/12$. $\mathrm{SE} = \sqrt{2.9167/100} \approx 0.1708$. Xác suất trung bình lớn hơn 3.8:

```math
P(\bar{X} > 3.8) \approx P\left(Z > \frac{0.3}{0.1708}\right) = P(Z > 1.757) \approx 0.039
```

Chebyshev cho $P(\lvert \bar{X} - 3.5 \rvert \ge 0.3) \le \frac{0.02917}{0.09} \approx 0.324$. Đúng, nhưng rộng hơn nhiều.

**Ví dụ 3. Markov.** Độ trễ trung bình 200 ms, không âm. Tỉ lệ yêu cầu từ 1000 ms trở lên không vượt quá $200/1000 = 0.2$, bất kể dạng phân phối.

## 4. Ứng dụng trong ML

**Mini-batch gradient.** Gradient trên cả tập là trung bình các gradient từng mẫu. Gradient trên batch $B$ mẫu là ước lượng Monte Carlo của nó:

```math
\mathbb{E}[\hat{\mathbf{g}}_B] = \nabla L(\mathbf{w}), \qquad \mathrm{Var}(\hat{g}_{B,j}) = \frac{\sigma_j^2}{B}
```

Trong đó $\hat{g}_ {B,j}$ là toạ độ thứ $j$, $\sigma_j^2$ là phương sai của toạ độ đó giữa các mẫu, và batch được rút ngẫu nhiên có hoàn lại. Rút không hoàn lại thì phương sai còn nhỏ hơn một chút. Tăng batch từ 32 lên 128 tốn gấp 4 lần tính toán mà nhiễu (độ lệch chuẩn) chỉ giảm một nửa.

**Đánh giá mô hình.** Luôn báo accuracy kèm $n$ hoặc khoảng tin cậy. Muốn khoảng $\pm 1$ điểm phần trăm ở mức 90% cần $n \approx (1.96/0.01)^2 \cdot 0.09 \approx 3458$ mẫu.

**Rủi ro thực nghiệm.** Trung bình mất mát trên tập huấn luyện xấp xỉ mất mát kỳ vọng nhờ LLN, với một mô hình **cố định trước**. Khi mô hình được chọn dựa vào chính dữ liệu đó, các mất mát không còn là mẫu độc lập với mô hình nữa. Đó là lý do cần tập kiểm tra riêng.

**Các chỗ dùng Monte Carlo:** ELBO trong VAE, policy gradient trong học tăng cường, MC dropout, MCMC (mẫu phụ thuộc nên cần phiên bản khác của LLN).

## 5. Code NumPy

```python
import math
import numpy as np

rng = np.random.default_rng(20)

# 100 xúc xắc: so CLT với mô phỏng và Chebyshev
means = rng.integers(1, 7, size=(200_000, 100)).mean(axis=1)
se = math.sqrt(35 / 12 / 100)
z = 0.3 / se
clt = 0.5 * (1 - math.erf(z / math.sqrt(2)))
print(f"SE: lý thuyết {se:.4f}, mô phỏng {means.std():.4f}")
print(f"P(TB > 3.8): CLT {clt:.4f}, mô phỏng {(means > 3.8 + 1e-9).mean():.4f}")
print(f"Chebyshev hai phía: <= {se**2 / 0.3**2:.3f}")

# Sai số chuẩn của accuracy khi p = 0.9
for n in (100, 1000, 10_000):
    acc = rng.binomial(n, 0.9, 100_000) / n
    print(f"n = {n:>5}: SE công thức {math.sqrt(0.09 / n):.4f}, mô phỏng {acc.std():.4f}")

# Monte Carlo: tích phân exp(-x^2) trên [0, 1], kèm sai số chuẩn
g = np.exp(-rng.random(100_000) ** 2)
true = math.sqrt(math.pi) / 2 * math.erf(1)
print(f"tích phân: {g.mean():.4f} +- {g.std(ddof=1) / math.sqrt(g.size):.4f}, đúng {true:.4f}")

# Cauchy: tứ phân vị của trung bình mẫu không hề co lại
for n in (1, 100, 1000):
    m = np.array([rng.standard_cauchy(n).mean() for _ in range(20_000)])
    q1, q3 = np.quantile(m, [0.25, 0.75])
    print(f"Cauchy n = {n:>4}: khoảng tứ phân vị {q3 - q1:.1f}")
```

```text
SE: lý thuyết 0.1708, mô phỏng 0.1711
P(TB > 3.8): CLT 0.0395, mô phỏng 0.0374
Chebyshev hai phía: <= 0.324
n =   100: SE công thức 0.0300, mô phỏng 0.0301
n =  1000: SE công thức 0.0095, mô phỏng 0.0095
n = 10000: SE công thức 0.0030, mô phỏng 0.0030
tích phân: 0.7473 +- 0.0006, đúng 0.7468
Cauchy n =    1: khoảng tứ phân vị 2.0
Cauchy n =  100: khoảng tứ phân vị 2.0
Cauchy n = 1000: khoảng tứ phân vị 2.0
```

Kết quả CLT và mô phỏng của xúc xắc hơi lệch vì tổng xúc xắc là số nguyên. Hiệu chỉnh liên tục (tính từ tổng 380.5 thay vì 380) cho 0.0371, sát hơn.

## 6. Lỗi thường gặp

- **Nói "dữ liệu nhiều thì thành Gauss".** Chỉ trung bình (hoặc tổng) mới gần Gauss.
- **Dùng CLT cho mẫu phụ thuộc.** 1000 khung hình của 10 video không phải 1000 mẫu độc lập. SE tính như vậy quá nhỏ.
- **Nhầm độ lệch chuẩn với sai số chuẩn** khi vẽ thanh sai số. Hãy ghi rõ thanh đó là gì.
- **Áp dụng Markov cho biến có thể âm.**
- **Quên điều kiện phương sai hữu hạn.** Dữ liệu đuôi rất dày làm trung bình bị một vài giá trị khổng lồ chi phối.
- **Báo kết quả Monte Carlo không kèm sai số chuẩn.** Một con số lẻ không cho biết đã đủ mẫu hay chưa.

## 7. Bài tập

**Bài 1.** $X \ge 0$, $\mathbb{E}[X] = 5$, $\mathrm{Var}(X) = 4$. Chặn $P(X \ge 15)$ bằng Markov và bằng Chebyshev.

<details>
<summary>Lời giải</summary>

Markov: $5/15 \approx 0.333$. Chebyshev: $X \ge 15$ kéo theo $\lvert X - 5 \rvert \ge 10 = 5\sigma$, nên xác suất $\le 1/25 = 0.04$. Biết thêm phương sai cho chặn tốt hơn.

</details>

**Bài 2.** Accuracy 80% trên 400 mẫu độc lập. Tính SE và khoảng $\pm 1.96 \mathrm{SE}$. Cần bao nhiêu mẫu để SE còn một phần tư?

<details>
<summary>Lời giải</summary>

$\mathrm{SE} = \sqrt{0.8 \cdot 0.2/400} = 0.02$. Khoảng: $0.8 \pm 0.039$. Giảm SE 4 lần cần gấp $4^2 = 16$ lần mẫu, tức 6400.

</details>

**Bài 3.** Tung đồng xu cân đối 1000 lần. Dùng CLT ước lượng xác suất tỉ lệ ngửa lệch khỏi 0.5 từ 0.03 trở lên. So với chặn Hoeffding.

<details>
<summary>Lời giải</summary>

$\mathrm{SE} = \sqrt{0.25/1000} \approx 0.01581$. $z = 0.03/0.01581 \approx 1.897$. Xác suất hai phía: $2(1 - \Phi(1.897)) \approx 0.058$. Hoeffding: $2e^{-2 \cdot 1000 \cdot 0.0009} = 2e^{-1.8} \approx 0.331$. Hoeffding lỏng hơn nhưng là chặn đúng chắc chắn.

</details>

**Bài 4.** Dùng Monte Carlo với $n$ điểm đều trong hình vuông đơn vị để ước lượng $\pi$ (bốn lần tỉ lệ điểm rơi vào phần tư hình tròn). Tính độ lệch chuẩn của ước lượng và số điểm cần để sai số chuẩn là 0.001.

<details>
<summary>Lời giải</summary>

Mỗi điểm rơi vào trong với xác suất $q = \pi/4 \approx 0.7854$. Ước lượng là $4\hat{q}$, độ lệch chuẩn $4\sqrt{q(1-q)/n} \approx 1.642/\sqrt{n}$. Đặt bằng 0.001: $n \approx 1642^2 \approx 2.7$ triệu. Monte Carlo rất chậm nếu cần nhiều chữ số.

</details>

**Bài 5.** Hai mẫu bất kỳ trong $n$ mẫu có tương quan $\rho \gt 0$, mỗi mẫu phương sai $\sigma^2$. Tính $\mathrm{Var}(\bar{X}_ n)$ và giới hạn khi $n \to \infty$. Điều này nói gì về việc thêm ảnh của cùng một bệnh nhân?

<details>
<summary>Lời giải</summary>

Có $n$ phương sai và $n(n-1)$ hiệp phương sai $\rho\sigma^2$:

$\displaystyle \mathrm{Var}(\bar{X}_ n) = \frac{n\sigma^2 + n(n-1)\rho\sigma^2}{n^2} = \sigma^2\left(\rho + \frac{1-\rho}{n}\right) \to \rho\sigma^2$

Phương sai không về 0. Thêm bao nhiêu ảnh của cùng một bệnh nhân cũng không thay được bệnh nhân mới. Công thức này cũng giải thích vì sao random forest cần làm các cây bớt tương quan.

</details>

## 8. Tóm tắt

| Tên | Phát biểu | Điều kiện |
|---|---|---|
| Markov | $P(X \ge a) \le \mathbb{E}[X]/a$ | $X \ge 0$, $a \gt 0$ |
| Chebyshev | $P(\lvert X-\mu \rvert \ge k\sigma) \le 1/k^2$ | phương sai hữu hạn |
| Hoeffding | $\le 2e^{-2n\epsilon^2}$ | độc lập, giá trị trong $[0,1]$ |
| LLN | $\bar{X}_ n \to \mu$ | i.i.d., kỳ vọng hữu hạn |
| CLT | $\sqrt{n}(\bar{X}_ n - \mu)/\sigma \to \mathcal{N}(0,1)$ | i.i.d., $0 \lt \sigma^2 \lt \infty$ |
| Sai số chuẩn | $\sigma/\sqrt{n}$ | mẫu không tương quan |
| SE của accuracy | $\sqrt{p(1-p)/n}$ | mẫu độc lập |
| Monte Carlo | $\mathbb{E}[g(X)] \approx \frac{1}{n}\sum_i g(x_i)$ | $x_i$ lấy từ $p$ |

## 9. Đọc thêm

- Wasserman, [All of Statistics](https://doi.org/10.1007/978-0-387-21736-9): bất đẳng thức và sự hội tụ của biến ngẫu nhiên.
- [Harvard Stat 110](https://projects.iq.harvard.edu/stat110): luật số lớn và CLT.
- [Seeing Theory](https://seeing-theory.brown.edu/): mô phỏng CLT, đổi phân phối gốc và xem kết quả.
- Goodfellow và cộng sự, [Deep Learning](https://www.deeplearningbook.org/), chương 8: mini-batch và nhiễu của gradient.
- Học tiếp ở phụ lục: [Xích Markov, MCMC và phân cụm phổ](../phu-luc/xich-markov-va-do-thi.md).

---

Bài trước: [Ngày 19: Phân phối đồng thời, hiệp phương sai và Gauss nhiều chiều](ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md) | Bài sau: [Ngày 21: Lý thuyết thông tin](ngay-21-ly-thuyet-thong-tin.md)
