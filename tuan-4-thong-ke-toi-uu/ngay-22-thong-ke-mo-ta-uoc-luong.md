# Ngày 22: Thống kê mô tả và ước lượng điểm

> **Học xong bài này bạn sẽ:** tóm tắt được một tập số liệu, giải thích được vì sao phương sai mẫu chia cho $n-1$, và tách được sai số của một mô hình thành bias, variance và nhiễu.
>
> **Cần học trước:** ngày 18 (kỳ vọng, phương sai) và ngày 20 (luật số lớn, sai số chuẩn).

## 1. Trực giác

Tuần trước ta biết phân phối rồi suy ra dữ liệu sẽ trông thế nào. Tuần này làm ngược lại: có dữ liệu trong tay, ta đoán phân phối đã sinh ra nó.

Lần đoán nào cũng dựa trên một mẫu hữu hạn. Lấy mẫu khác thì con số đoán được cũng khác. Vì vậy câu hỏi đúng không phải là "con số này có đúng không", mà là: **nếu lặp lại việc lấy mẫu nhiều lần, các con số đoán được sẽ rải quanh giá trị thật như thế nào?**

Hãy tưởng tượng mỗi lần lấy mẫu là một phát bắn vào bia, tâm bia là giá trị thật.

![Bốn tấm bia ứng với bốn tổ hợp bias thấp hoặc cao và variance thấp hoặc cao, chấm cam là từng ước lượng, hình thoi tím là trung bình các ước lượng](../figures/tuan-4/ngay-22-bia-ban.png)

- **Bias** (độ chệch): khoảng cách từ tâm của đám đạn (hình thoi tím) đến tâm bia.
- **Variance** (phương sai): độ toả ra của đám đạn.

Trong thực tế bạn chỉ được bắn một phát. Bạn không nhìn thấy cả đám đạn, nên phải dùng toán để biết đám đạn đó rộng cỡ nào.

## 2. Khái niệm

### 2.1. Tổng thể và mẫu

- **Tổng thể** (population): phân phối sinh ra dữ liệu. Các đại lượng của nó như trung bình $\mu$, phương sai $\sigma^2$ gọi là **tham số**. Chúng cố định nhưng ta không biết.
- **Mẫu** (sample): $n$ quan sát $X_1, \dots, X_n$. Trong bài này ta giả sử chúng **i.i.d.** (độc lập và cùng phân phối).
- **Thống kê** (statistic): một hàm chỉ phụ thuộc vào mẫu, ví dụ trung bình mẫu. Vì mẫu ngẫu nhiên nên thống kê cũng là biến ngẫu nhiên.

### 2.2. Thống kê mô tả

| Đại lượng | Cách tính | Đặc điểm |
|---|---|---|
| Trung bình mẫu $\bar{x}$ | tổng chia cho $n$ | Dùng mọi giá trị, bị điểm ngoại lai kéo lệch |
| Trung vị (median) | giá trị đứng giữa sau khi sắp xếp; $n$ chẵn thì lấy trung bình hai giá trị giữa | Bền với điểm ngoại lai |
| Phân vị (quantile) mức $q$ | giá trị mà khoảng một phần $q$ dữ liệu nằm dưới | $Q_1, Q_3$ là phân vị 0.25 và 0.75 |
| IQR | $Q_3 - Q_1$ | Độ rộng của nửa dữ liệu ở giữa |
| Phương sai mẫu $s^2$ | công thức ở mục 2.4 | Đơn vị bị bình phương |
| Độ lệch chuẩn mẫu $s$ | $\sqrt{s^2}$ | Cùng đơn vị với dữ liệu |

![Biểu đồ tần suất độ trễ lệch phải cùng biểu đồ hộp, trung bình nằm bên phải trung vị](../figures/tuan-4/ngay-22-trung-binh-trung-vi.png)

Dữ liệu có đuôi dài như độ trễ, thu nhập, số lượt xem thì nên báo cáo trung vị và phân vị 95 bên cạnh trung bình.

### 2.3. Ước lượng, bias, variance, MSE

Gọi $\theta$ là tham số cần biết. **Ước lượng** (estimator) $\hat{\theta}$ là quy tắc biến mẫu thành một con số đoán $\theta$. Kỳ vọng dưới đây lấy trên mọi mẫu có thể xảy ra:

```math
\mathrm{Bias}(\hat{\theta}) = \mathbb{E}[\hat{\theta}] - \theta,
\qquad
\mathrm{Var}(\hat{\theta}) = \mathbb{E}\big[(\hat{\theta} - \mathbb{E}[\hat{\theta}])^2\big],
\qquad
\mathrm{MSE}(\hat{\theta}) = \mathbb{E}\big[(\hat{\theta} - \theta)^2\big]
```

Ước lượng có bias bằng 0 gọi là **không chệch** (unbiased). Ba đại lượng liên hệ với nhau qua

```math
\mathrm{MSE}(\hat{\theta}) = \mathrm{Bias}(\hat{\theta})^2 + \mathrm{Var}(\hat{\theta})
```

**Chứng minh.** Đặt $m = \mathbb{E}[\hat{\theta}]$. Viết $\hat{\theta} - \theta = (\hat{\theta} - m) + (m - \theta)$ rồi bình phương và lấy kỳ vọng. Số hạng chéo là $2(m - \theta) \mathbb{E}[\hat{\theta} - m] = 0$. Còn lại đúng hai số hạng trên.

Hệ quả: một ước lượng hơi chệch nhưng ít dao động có thể tốt hơn ước lượng không chệch. Regularization khai thác đúng điều này.

Một ước lượng gọi là **nhất quán** (consistent) nếu nó hội tụ theo xác suất về $\theta$ khi $n \to \infty$. Nếu cả bias và variance cùng tiến về 0 thì ước lượng nhất quán.

### 2.4. Trung bình mẫu và phương sai mẫu

Trung bình mẫu $\bar{X}$ không chệch, và phương sai của nó giảm theo $n$:

```math
\mathbb{E}[\bar{X}] = \mu, \qquad \mathrm{Var}(\bar{X}) = \frac{\sigma^2}{n}, \qquad \mathrm{SE}(\bar{X}) = \frac{\sigma}{\sqrt{n}}
```

Phương sai mẫu:

```math
s^2 = \frac{1}{n-1} \sum_{i=1}^{n} (X_i - \bar{X})^2
```

**Vì sao chia cho n − 1?** Ta đo độ lệch so với $\bar{X}$, mà $\bar{X}$ được tính từ chính dữ liệu nên nằm gần dữ liệu hơn $\mu$. Tổng bình phương vì thế bị nhỏ đi. Tính cụ thể, bắt đầu từ đồng nhất thức

```math
\sum_{i=1}^{n} (X_i - \bar{X})^2 = \sum_{i=1}^{n} (X_i - \mu)^2 - n(\bar{X} - \mu)^2
```

Lấy kỳ vọng hai vế:

```math
\mathbb{E}\Big[\sum_{i=1}^{n} (X_i - \bar{X})^2\Big] = n\sigma^2 - n \cdot \frac{\sigma^2}{n} = (n-1)\sigma^2
```

Chia cho $n-1$ thì kỳ vọng đúng bằng $\sigma^2$. Chia cho $n$ thì kỳ vọng là $\frac{n-1}{n}\sigma^2$, luôn thấp hơn. Cách nói khác: $n$ độ lệch $X_i - \bar{X}$ có tổng bằng 0, nên chỉ còn $n-1$ **bậc tự do** (degrees of freedom).

![Phân phối của phương sai ước lượng khi chia n có trung bình 3.19, khi chia n trừ 1 có trung bình 3.99, giá trị thật là 4](../figures/tuan-4/ngay-22-n-tru-1.png)

Không chệch không có nghĩa là tốt nhất theo MSE. Với dữ liệu chuẩn và $n = 5$, chia cho $n$ cho MSE bằng $0.36\sigma^4$, còn chia cho $n-1$ cho $0.5\sigma^4$.

### 2.5. Bias–variance của một mô hình dự đoán

Giả sử $y = f(x) + \varepsilon$, nhiễu $\varepsilon$ có trung bình 0, phương sai $\sigma^2$. Mô hình $\hat{f}$ được huấn luyện trên một tập ngẫu nhiên, và nhiễu ở điểm kiểm tra độc lập với tập đó. Tại một điểm $x$ cố định:

```math
\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2 + \mathrm{Var}(\hat{f}(x)) + \sigma^2
```

Ba số hạng lần lượt là bias bình phương, variance và nhiễu không thể khử.

![Đa thức bậc 1 lệch xa hàm thật, đa thức bậc 14 dao động mạnh, tổng sai số nhỏ nhất ở bậc 3](../figures/tuan-4/ngay-22-bias-variance.png)

## 3. Ví dụ tính tay

**Ví dụ 1.** Độ trễ của 5 yêu cầu (ms): 12, 15, 14, 10, 19.

1. Trung bình: $\bar{x} = 70/5 = 14$.
2. Độ lệch: $-2, 1, 0, -4, 5$. Tổng bằng 0, đúng như phải thế.
3. Tổng bình phương: $4 + 1 + 0 + 16 + 25 = 46$.
4. Phương sai mẫu: $s^2 = 46/4 = 11.5$. Nếu chia cho 5 thì được 9.2.
5. Độ lệch chuẩn: $s = \sqrt{11.5} \approx 3.391$.
6. Sai số chuẩn của trung bình: $s/\sqrt{5} \approx 1.517$.

Đổi giá trị 19 thành 90: trung bình nhảy lên 28.2, trung vị vẫn là 14.

**Ví dụ 2: co lại thì tốt hơn.** Cho $\mu = 2$ và $\mathrm{Var}(\bar{X}) = 1$. So sánh $\bar{X}$ với ước lượng co $0.8\bar{X}$.

- $\bar{X}$: bias 0, variance 1, MSE bằng 1.
- $0.8\bar{X}$: bias $1.6 - 2 = -0.4$; variance $0.64 \times 1 = 0.64$; MSE $0.16 + 0.64 = 0.80$.

Ước lượng chệch thắng. Nhưng hệ số co tốt nhất phụ thuộc vào $\mu$ chưa biết, nên trong thực tế ta chọn mức co bằng tập validation.

## 4. Ứng dụng trong ML

- **Underfitting và overfitting.** Bias cao: lỗi train và lỗi validation đều cao, hai số gần nhau. Variance cao: lỗi train thấp, lỗi validation cao hơn hẳn.
- **Tác động của từng thao tác.** Thêm dữ liệu chủ yếu giảm variance. Regularization mạnh hơn thường giảm variance và tăng bias. Bagging lấy trung bình nhiều mô hình để giảm variance.
- **Mạng rất lớn.** Phép tách ở mục 2.5 luôn đúng với sai số bình phương. Còn hình chữ U theo độ phức tạp chỉ là dạng hay gặp, không phải định lý: mạng thừa tham số có thể giảm lỗi trở lại.
- **Chuẩn hoá đặc trưng.** `StandardScaler` trừ trung bình mẫu rồi chia độ lệch chuẩn (bản chia cho $n$, không phải $n-1$). Chỉ được tính hai số này trên tập train.
- **Batch normalization.** Thống kê của mini-batch là ước lượng. Batch càng nhỏ, ước lượng càng dao động.

## 5. Code NumPy

```python
import numpy as np

x = np.array([12, 15, 14, 10, 19])
print("trung bình", x.mean(), "trung vị", np.median(x))
print("chia n:", round(x.var(), 3), " chia n-1:", round(x.var(ddof=1), 3))

rng = np.random.default_rng(0)
mau = rng.normal(0, 2, size=(200_000, 5))        # phương sai thật bằng 4
for ddof in (0, 1):
    v = mau.var(axis=1, ddof=ddof)
    print(f"ddof={ddof}: bias={v.mean() - 4:+.2f}  variance={v.var():.1f}  MSE={np.mean((v - 4)**2):.1f}")
```

```text
trung bình 14.0 trung vị 14.0
chia n: 9.2  chia n-1: 11.5
ddof=0: bias=-0.79  variance=5.2  MSE=5.8
ddof=1: bias=+0.01  variance=8.1  MSE=8.1
```

Lưu ý `np.var` và `np.std` mặc định chia cho $n$. Muốn chia cho $n-1$ phải ghi `ddof=1`. Hai giá trị MSE xấp xỉ lý thuyết: $0.36 \times 16 = 5.76$ và $0.5 \times 16 = 8$.

Đo bias và variance của đa thức bậc 1, 3, 14:

```python
import numpy as np

rng = np.random.default_rng(0)
f = lambda x: np.sin(2 * np.pi * x)
x, g = np.linspace(0, 1, 25), np.linspace(0, 1, 200)
co_so = np.polynomial.legendre.legvander
for bac in (1, 3, 14):
    A, G = co_so(2 * x - 1, bac), co_so(2 * g - 1, bac)
    Y = f(x) + rng.normal(0, 0.3, size=(500, 25))        # 500 tập huấn luyện
    du_doan = G @ np.linalg.lstsq(A, Y.T, rcond=None)[0]
    bias2 = np.mean((du_doan.mean(axis=1) - f(g)) ** 2)
    var = np.mean(du_doan.var(axis=1))
    print(f"bậc {bac:2d}: bias^2={bias2:.3f}  variance={var:.3f}  tổng={bias2 + var + 0.09:.3f}")
```

```text
bậc  1: bias^2=0.203  variance=0.007  tổng=0.301
bậc  3: bias^2=0.005  variance=0.012  tổng=0.107
bậc 14: bias^2=0.000  variance=0.074  tổng=0.164
```

## 6. Lỗi thường gặp

- **Nhầm độ lệch chuẩn với sai số chuẩn.** $s$ nói dữ liệu phân tán ra sao, gần như không đổi khi thêm dữ liệu. $s/\sqrt{n}$ nói trung bình mẫu chính xác tới đâu, giảm dần khi $n$ tăng.
- **Nghĩ rằng "không chệch" nghĩa là lần này đoán đúng.** Không chệch là tính chất của trung bình qua nhiều mẫu, không bảo đảm gì cho một mẫu cụ thể.
- **Nghĩ rằng $s$ cũng không chệch vì $s^2$ không chệch.** Căn bậc hai là hàm lõm nên $\mathbb{E}[s] \le \sigma$ (bất đẳng thức Jensen).
- **Cho rằng nhiều dữ liệu sẽ xoá được bias do chọn mẫu.** Nếu dữ liệu chỉ đến từ một bệnh viện, thêm một triệu ca của bệnh viện đó cũng không đại diện cho cả nước.
- **Tính thống kê chuẩn hoá trên cả tập test.** Đây là rò rỉ dữ liệu.

## 7. Bài tập

**Bài 1.** Cho dữ liệu 3, 7, 7, 2, 11. Tính trung bình, trung vị, phương sai mẫu.

<details><summary>Lời giải</summary>

Trung bình $30/5 = 6$. Sắp xếp: 2, 3, 7, 7, 11 nên trung vị là 7. Tổng bình phương độ lệch: $9 + 1 + 1 + 16 + 25 = 52$, nên $s^2 = 52/4 = 13$.

</details>

**Bài 2.** Để ước lượng $\mu$, một bạn chỉ dùng quan sát đầu tiên $X_1$ và bỏ phần còn lại. Ước lượng này có chệch không? So sánh MSE với $\bar{X}$.

<details><summary>Lời giải</summary>

$\mathbb{E}[X_1] = \mu$ nên không chệch. MSE của nó là $\sigma^2$, lớn gấp $n$ lần MSE $\sigma^2/n$ của $\bar{X}$. Nó cũng không nhất quán vì variance không giảm khi có thêm dữ liệu.

</details>

**Bài 3.** Mô hình A có bias 0.3 và variance 0.01. Mô hình B có bias 0.05 và variance 0.12. Nhiễu $\sigma^2 = 0.04$. Mô hình nào có sai số kỳ vọng nhỏ hơn? Nếu lấy trung bình 10 bản B có sai số độc lập với nhau thì sao?

<details><summary>Lời giải</summary>

A: $0.09 + 0.01 + 0.04 = 0.14$. B: $0.0025 + 0.12 + 0.04 = 0.1625$. A tốt hơn.

Trung bình 10 bản B: bias giữ nguyên, variance còn $0.012$, tổng $0.0025 + 0.012 + 0.04 = 0.0545$. Thực tế các bản có tương quan dương nên mức giảm ít hơn.

</details>

**Bài 4.** Tìm $c$ làm $c\bar{X}$ có MSE nhỏ nhất. Kiểm tra lại với ví dụ 2.

<details><summary>Lời giải</summary>

Đặt $v = \sigma^2/n$. $\mathrm{MSE}(c) = (c-1)^2\mu^2 + c^2 v$. Đạo hàm: $2(c-1)\mu^2 + 2cv = 0$, suy ra $c = \mu^2/(\mu^2 + v)$. Với $\mu = 2$, $v = 1$ ta có $c = 4/5 = 0.8$, đúng hệ số trong ví dụ 2.

</details>

**Bài 5.** Mười mô hình có cùng variance $v$ và tương quan từng đôi bằng $\rho$. Tính variance của trung bình. Vì sao random forest phải chọn ngẫu nhiên đặc trưng ở mỗi nút?

<details><summary>Lời giải</summary>

Với $M$ mô hình: $\frac{1}{M^2}\big(Mv + M(M-1)\rho v\big) = \rho v + \frac{1-\rho}{M}v$. Tăng $M$ chỉ làm mất số hạng thứ hai, còn $\rho v$ ở lại. Chọn ngẫu nhiên đặc trưng làm các cây khác nhau hơn, tức là giảm $\rho$. Ví dụ $v = 0.12$, $\rho = 0.5$, $M = 10$ cho $0.06 + 0.006 = 0.066$.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Ý nghĩa |
|---|---|---|
| Phương sai mẫu | $s^2 = \frac{1}{n-1}\sum (x_i - \bar{x})^2$ | Không chệch cho $\sigma^2$ khi mẫu i.i.d. |
| Sai số chuẩn | $s/\sqrt{n}$ | Độ dao động của trung bình mẫu |
| Bias | $\mathbb{E}[\hat{\theta}] - \theta$ | Lệch có hệ thống |
| MSE | $\mathrm{Bias}^2 + \mathrm{Var}$ | Sai số tổng của ước lượng |
| Sai số dự đoán | $\mathrm{Bias}^2 + \mathrm{Var} + \sigma^2$ | Nhiễu $\sigma^2$ không khử được |

## 9. Đọc thêm

- **ISL**: James và cộng sự, [An Introduction to Statistical Learning](https://www.statlearning.com/), phần bias–variance trade-off.
- **AoS**: Wasserman, [All of Statistics](https://doi.org/10.1007/978-0-387-21736-9), phần ước lượng điểm.
- **ST**: [Seeing Theory](https://seeing-theory.brown.edu/), hoạt hình về ước lượng điểm.

---

Bài trước: [Ngày 21: Lý thuyết thông tin](../tuan-3-xac-suat/ngay-21-ly-thuyet-thong-tin.md) · [Trang tuần 4](README.md) · Bài sau: [Ngày 23: MLE và MAP](ngay-23-mle-map.md)
