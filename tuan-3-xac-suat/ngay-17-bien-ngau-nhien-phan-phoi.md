# Ngày 17: Biến ngẫu nhiên và các phân phối thông dụng

> **Học xong bài này bạn làm được:** phân biệt PMF, PDF và CDF, nói đúng vì sao mật độ không phải xác suất, nhận ra khi nào dùng Bernoulli, nhị thức, Poisson, đều, mũ hay chuẩn, nối mỗi kiểu nhãn với một hàm mất mát.
>
> **Cần học trước:** [Ngày 15](ngay-15-bien-co-xac-suat.md), [Ngày 10](../tuan-2-giai-tich/ngay-10-tich-phan.md) (diện tích dưới đường cong).

## 1. Trực giác

Kết quả của thí nghiệm có thể là "NSNNS" khi tung xu, hay một tấm ảnh. Để tính toán, ta cần **số**. Biến ngẫu nhiên là quy tắc đổi kết quả thành số, ví dụ "số lần ngửa".

Sau đó ta hỏi: các con số ấy rơi vào đâu, thường xuyên tới mức nào? Có hai tình huống.

- **Rời rạc:** giá trị đếm được (0, 1, 2, ...). Mỗi giá trị mang một cục xác suất.
- **Liên tục:** giá trị chạy trên cả một đoạn (chiều cao, thời gian). Mỗi điểm riêng lẻ có xác suất 0. Chỉ **khoảng** mới có xác suất dương, giống như một điểm trên thanh kim loại không có khối lượng, nhưng một đoạn thì có.

![Hình trái: phân phối đều trên đoạn rộng 0.2 có mật độ bằng 5 nhưng diện tích bằng 1. Hình phải: nhị thức so với Gauss và Poisson](../figures/tuan-3/ngay-17-mat-do-va-xap-xi.png)

Hình bên trái là điều hay bị hiểu sai nhất: mật độ bằng 5 hoàn toàn hợp lệ. Mật độ giống "kilôgam trên mét": nó phải nhân với chiều dài mới ra khối lượng.

## 2. Khái niệm

### 2.1. Biến ngẫu nhiên

**Biến ngẫu nhiên** (random variable) $X$ là một hàm từ không gian mẫu $\Omega$ vào $\mathbb{R}$. Chữ hoa $X$ là biến, chữ thường $x$ là một giá trị cụ thể. Viết $P(X = x)$ là viết gọn xác suất của biến cố gồm mọi kết quả $\omega$ có $X(\omega) = x$.

Ký hiệu $X \sim \mathcal{D}$ đọc là: $X$ tuân theo phân phối $\mathcal{D}$". **i.i.d.** nghĩa là độc lập và cùng phân phối (independent and identically distributed).

### 2.2. PMF: cho biến rời rạc

**Hàm khối xác suất** (probability mass function): $p(x) = P(X = x)$, với

```math
p(x) \ge 0, \qquad \sum_x p(x) = 1
```

Vì $p(x)$ là xác suất nên $p(x) \le 1$.

### 2.3. PDF: cho biến liên tục

**Hàm mật độ** (probability density function) $p(x)$ cho xác suất qua tích phân:

```math
P(a \le X \le b) = \int_a^b p(x)\,dx, \qquad p(x) \ge 0, \qquad \int_{-\infty}^{\infty} p(x)\,dx = 1
```

Hệ quả:

- $P(X = a) = 0$, do đó dùng $\le$ hay $\lt$ không khác nhau.
- $p(x)$ **có thể lớn hơn 1**. Với đoạn rất ngắn $\Delta$ và mật độ liên tục tại $x$, $P(x \le X \le x + \Delta) \approx p(x)\Delta$.
- $p(x)$ có đơn vị (nghịch đảo đơn vị của $x$). Đổi mét sang centimét thì mật độ đổi, xác suất không đổi.

### 2.4. CDF: dùng cho mọi loại

**Hàm phân phối tích luỹ** (cumulative distribution function): $F(x) = P(X \le x)$. Nó không giảm, liên tục phải, đi từ 0 lên 1, và

```math
P(a < X \le b) = F(b) - F(a)
```

Với biến rời rạc, $F$ là hàm bậc thang. Với biến liên tục có mật độ, $F'(x) = p(x)$ tại những điểm $p$ liên tục. Đây là định lý cơ bản của giải tích ở Ngày 10.

**Phân vị** mức $q$ là giá trị $x$ có $F(x) = q$ (khi $F$ tăng ngặt và liên tục). Trung vị là phân vị mức 0.5.

### 2.5. Ba phân phối rời rạc

![PMF và CDF của Bernoulli, nhị thức và Poisson](../figures/tuan-3/ngay-17-roi-rac.png)

**Bernoulli(p):** một lần thử có hai kết quả. $P(X = 1) = p$, $P(X = 0) = 1 - p$. Viết gọn một dòng:

```math
p(x) = p^x (1-p)^{1-x}, \qquad x \in \lbrace 0, 1 \rbrace
```

**Nhị thức(n, p)** (binomial): số lần thành công trong $n$ lần thử Bernoulli **độc lập, cùng $p$**.

```math
P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}, \qquad k = 0, 1, \dots, n
```

Mỗi dãy cụ thể có $k$ lần thành công mang xác suất $p^k(1-p)^{n-k}$, và có $\binom{n}{k}$ dãy như vậy.

**Poisson(λ):** số sự kiện trong một khoảng cố định, khi sự kiện đến độc lập với tốc độ không đổi. $\lambda$ là số sự kiện **trung bình trong cả khoảng đó**.

```math
P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}, \qquad k = 0, 1, 2, \dots
```

Nhị thức $(n, p)$ xấp xỉ Poisson $(np)$ khi $n$ lớn và $p$ **nhỏ**. Ở hình đầu bài $p = 0.3$ không nhỏ nên Poisson quá bè.

### 2.6. Ba phân phối liên tục

![PDF và CDF của phân phối đều, mũ và chuẩn, vùng tô là xác suất của một khoảng](../figures/tuan-3/ngay-17-lien-tuc.png)

**Đều U(a, b):** $p(x) = \frac{1}{b-a}$ trên đoạn $[a, b]$, bằng 0 bên ngoài.

**Mũ Exp(λ)** (exponential): thời gian chờ đến sự kiện tiếp theo của quá trình Poisson. Ở đây $\lambda$ là **tốc độ**: số sự kiện trung bình trên một đơn vị thời gian. Trong khoảng dài $t$, số sự kiện tuân theo Poisson($\lambda t$).

```math
p(x) = \lambda e^{-\lambda x}, \qquad F(x) = 1 - e^{-\lambda x}, \qquad x \ge 0
```

Nó **không có trí nhớ**: $P(X \gt s + t \mid X \gt s) = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(X \gt t)$.

**Chuẩn $\mathcal{N}(\mu, \sigma^2)$** (normal, Gauss):

```math
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
```

Tham số thứ hai là **phương sai** $\sigma^2$, còn $\sigma$ là độ lệch chuẩn. Đặt $Z = (X - \mu)/\sigma$ thì $Z \sim \mathcal{N}(0, 1)$. CDF của $Z$ ký hiệu $\Phi$, không có công thức sơ cấp nhưng tính được qua hàm `erf`:

```math
\Phi(z) = \frac{1}{2}\left(1 + \mathrm{erf}\left(\frac{z}{\sqrt{2}}\right)\right)
```

Khoảng cách tâm 1, 2, 3 độ lệch chuẩn chứa khoảng 68.3%, 95.4%, 99.7% xác suất.

| Phân phối | Kỳ vọng | Phương sai |
|---|---|---|
| Bernoulli(p) | $p$ | $p(1-p)$ |
| Nhị thức(n, p) | $np$ | $np(1-p)$ |
| Poisson(λ) | $\lambda$ | $\lambda$ |
| Đều U(a, b) | $(a+b)/2$ | $(b-a)^2/12$ |
| Mũ Exp(λ) | $1/\lambda$ | $1/\lambda^2$ |
| Chuẩn | $\mu$ | $\sigma^2$ |

Hai cột cuối sẽ được định nghĩa ở Ngày 18. Tạm hiểu là "giá trị trung bình" và "độ phân tán".

### 2.7. Chọn phân phối nào

```mermaid
flowchart TD
  Q["Đại lượng của bạn là gì?"]:::hoi --> R["Rời rạc"]:::rr
  Q --> L["Liên tục"]:::lt
  R -->|"có hoặc không, một lần"| B["Bernoulli"]:::kq
  R -->|"một trong K lớp"| C["Categorical"]:::kq
  R -->|"số lần đúng trong n lần thử"| N["Nhị thức"]:::kq
  R -->|"số sự kiện, không có chặn trên"| P["Poisson"]:::kq
  L -->|"chỉ biết đoạn, không thiên vị"| U["Đều"]:::kq
  L -->|"thời gian chờ, tốc độ không đổi"| E["Mũ"]:::kq
  L -->|"tổng của nhiều nhiễu nhỏ"| G["Chuẩn"]:::kq
  classDef hoi fill:#f3f3f3,color:#191919,stroke:#9a9a9a
  classDef rr fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef lt fill:#f47230,color:#191919,stroke:#b8480f
  classDef kq fill:#00b894,color:#191919,stroke:#00705a
```

**Categorical** mở rộng Bernoulli cho $K$ lớp với xác suất $p_1, \dots, p_K$ có tổng bằng 1. Đây là phân phối ở đầu ra softmax.

## 3. Ví dụ tính tay

**Ví dụ 1. Nhị thức.** Mô hình đúng 70% số câu, vậy sai $p = 0.3$. Với 10 câu độc lập, xác suất sai đúng 3 câu:

```math
\binom{10}{3} \cdot 0.3^3 \cdot 0.7^7 = 120 \cdot 0.027 \cdot 0.0823543 \approx 0.2668
```

**Ví dụ 2. Poisson.** Một API trung bình có 3 lỗi mỗi giờ. Xác suất không có lỗi nào trong một giờ: $e^{-3} \approx 0.0498$. Xác suất có ít nhất hai lỗi: $1 - e^{-3} - 3e^{-3} = 1 - 4e^{-3} \approx 0.8009$.

**Ví dụ 3. Chuẩn.** Độ trễ $X \sim \mathcal{N}(100, 225)$ (mili giây). Vì $225$ là phương sai nên $\sigma = 15$.

```math
P(X > 130) = P\left(Z > \frac{130 - 100}{15}\right) = P(Z > 2) = 1 - \Phi(2) \approx 0.0228
```

Nếu nhầm 225 là độ lệch chuẩn, bạn sẽ ra $P(Z \gt 0.133) \approx 0.447$, sai hoàn toàn.

## 4. Ứng dụng trong ML

**Hàm mất mát là âm log của một phân phối.** Giả sử nhãn $y$ sinh ra từ một phân phối có tham số do mô hình dự đoán. Huấn luyện bằng cách làm cho nhãn quan sát được có xác suất (hoặc mật độ) cao nhất, tức là tối thiểu $-\log p(y)$. Ngày 23 sẽ chứng minh kỹ. Dưới đây $\hat{y}$ là đầu ra của mô hình.

| Kiểu nhãn | Phân phối giả định | $-\log p(y)$, bỏ hằng số | Tên hàm mất mát |
|---|---|---|---|
| Số thực, nhiễu cân đối | $\mathcal{N}(\hat{y}, \sigma^2)$, $\sigma$ cố định | $(y - \hat{y})^2 / (2\sigma^2)$ | MSE |
| Số thực, có ngoại lai | Laplace tâm $\hat{y}$, độ rộng cố định | tỉ lệ với $\lvert y - \hat{y} \rvert$ | MAE |
| 0 hoặc 1 | Bernoulli $(\hat{y})$ | $-y\log\hat{y} - (1-y)\log(1-\hat{y})$ | binary cross-entropy |
| Một trong $K$ lớp | Categorical $(\hat{y}_ 1, \dots, \hat{y}_ K)$ | $-\log \hat{y}_ c$, $c$ là lớp đúng | cross-entropy |
| Số đếm | Poisson $(\hat{y})$ | $\hat{y} - y\log\hat{y}$ | Poisson loss |

Dòng đầu suy ra ngay: $-\log p(y) = \frac{(y-\hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(2\pi\sigma^2)$, số hạng sau không phụ thuộc $\hat{y}$. Vì mật độ có thể lớn hơn 1, giá trị mất mát này **có thể âm**, không phải lỗi.

**Lấy mẫu.** Nếu $U \sim U(0, 1)$ và $F$ khả nghịch thì $F^{-1}(U)$ có CDF là $F$, vì $P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x)$. Với phân phối mũ: $X = -\log(1-U)/\lambda$.

## 5. Code NumPy

```python
import math
import numpy as np

rng = np.random.default_rng(17)
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))

# Nhị thức: công thức so với mô phỏng
k3 = math.comb(10, 3) * 0.3**3 * 0.7**7
print(f"P(sai 3/10)   = {k3:.4f}, mô phỏng {(rng.binomial(10, 0.3, 400_000) == 3).mean():.4f}")

# NumPy nhận độ lệch chuẩn (scale), không nhận phương sai
x = rng.normal(loc=100, scale=math.sqrt(225), size=400_000)
print(f"P(X > 130)    = {1 - Phi(2):.4f}, mô phỏng {(x > 130).mean():.4f}")

# Mật độ lớn hơn 1, xác suất vẫn nhỏ hơn 1
s = 0.1
print(f"N(0, 0.01): mật độ tại 0 = {1 / (s * math.sqrt(2 * math.pi)):.3f}, "
      f"P(|X| < 0.1) = {Phi(1) - Phi(-1):.3f}")

# Lấy mẫu phân phối mũ (lambda = 2) bằng CDF ngược
e = -np.log(1 - rng.random(400_000)) / 2
print(f"Mũ(2): trung bình {e.mean():.3f}, P(X > 1) = {(e > 1).mean():.4f}, đúng {math.exp(-2):.4f}")

# n lớn, p nhỏ: nhị thức gần Poisson
binom = [math.comb(1000, k) * 0.003**k * 0.997 ** (1000 - k) for k in range(4)]
poiss = [math.exp(-3) * 3**k / math.factorial(k) for k in range(4)]
print("nhị thức:", np.round(binom, 4))
print("Poisson :", np.round(poiss, 4))
```

```text
P(sai 3/10)   = 0.2668, mô phỏng 0.2671
P(X > 130)    = 0.0228, mô phỏng 0.0229
N(0, 0.01): mật độ tại 0 = 3.989, P(|X| < 0.1) = 0.683
Mũ(2): trung bình 0.500, P(X > 1) = 0.1353, đúng 0.1353
nhị thức: [0.0496 0.1491 0.2242 0.2244]
Poisson : [0.0498 0.1494 0.224  0.224 ]
```

## 6. Lỗi thường gặp

- **Đọc $p(x)$ của biến liên tục là "xác suất của x".** Nó là mật độ. Chỉ so sánh mật độ với nhau, hoặc tích phân nó.
- **Nhầm $\sigma$ với $\sigma^2$.** Trong bài viết $\mathcal{N}(\mu, \sigma^2)$ là phương sai. `rng.normal` nhận `scale` là $\sigma$.
- **Nhầm tham số của phân phối mũ.** NumPy dùng `scale` bằng $1/\lambda$.
- **Dùng nhị thức khi các lần thử không độc lập** hoặc $p$ thay đổi, ví dụ nhiều câu hỏi cùng một đoạn văn.
- **Dùng Poisson khi phương sai lớn hơn hẳn trung bình** (overdispersion). Poisson buộc hai đại lượng bằng nhau.
- **Mặc định dữ liệu nào cũng Gauss.** Thu nhập, độ trễ, số lượt xem thường lệch phải.

## 7. Bài tập

**Bài 1.** Cho $p(x) = cx$ trên $[0, 2]$, bằng 0 bên ngoài. Tìm $c$, tính $F(x)$ và $P(X \gt 1)$.

<details>
<summary>Lời giải</summary>

$\int_0^2 cx dx = 2c = 1$ nên $c = 1/2$. Trên $[0, 2]$: $F(x) = x^2/4$. Vậy $P(X \gt 1) = 1 - 1/4 = 3/4$.

</details>

**Bài 2.** Tập kiểm tra 20 câu, mô hình đoán bừa giữa 4 đáp án. Tính xác suất đúng ít nhất một câu và xác suất đúng đúng 5 câu.

<details>
<summary>Lời giải</summary>

$X$ có phân phối nhị thức với $n = 20$, $p = 0.25$. Ít nhất một câu: $1 - 0.75^{20} \approx 0.9968$. Đúng 5 câu: $\binom{20}{5} 0.25^5 0.75^{15} = 15504 \cdot 0.25^5 \cdot 0.75^{15} \approx 0.2023$.

</details>

**Bài 3.** Thời gian giữa hai yêu cầu tới máy chủ có phân phối mũ, trung bình 0.5 giây. Tính $\lambda$ và xác suất chờ hơn 1 giây. Đã chờ 2 giây chưa có yêu cầu nào, xác suất phải chờ thêm hơn 1 giây nữa là bao nhiêu?

<details>
<summary>Lời giải</summary>

$\lambda = 1/0.5 = 2$ (mỗi giây). $P(X \gt 1) = e^{-2} \approx 0.1353$. Do tính không trí nhớ, xác suất chờ thêm hơn 1 giây vẫn là $0.1353$.

</details>

**Bài 4.** Trường hợp nào sau đây có PDF nhận giá trị lớn hơn 1: $U(0, 3)$, $\mathcal{N}(0, 0.01)$, Exp(5), $\mathcal{N}(0, 1)$?

<details>
<summary>Lời giải</summary>

- $U(0,3)$: mật độ $1/3$, không.
- $\mathcal{N}(0, 0.01)$: $\sigma = 0.1$, đỉnh $\frac{1}{0.1\sqrt{2\pi}} \approx 3.99$, có.
- Exp(5): tại $x = 0$ mật độ bằng 5, có.
- $\mathcal{N}(0, 1)$: đỉnh $\approx 0.399$, không.

</details>

**Bài 5.** Mô hình dự đoán số lượt đặt xe mỗi giờ. Nhãn $y = 4$. Tính Poisson loss $\hat{y} - y\log\hat{y}$ tại $\hat{y} = 2, 4, 8$ và chứng minh cực tiểu nằm tại $\hat{y} = y$.

<details>
<summary>Lời giải</summary>

- $\hat{y} = 2$: $2 - 4\log 2 \approx -0.773$.
- $\hat{y} = 4$: $4 - 4\log 4 \approx -1.545$.
- $\hat{y} = 8$: $8 - 4\log 8 \approx -0.318$.

Đạo hàm theo $\hat{y}$ là $1 - y/\hat{y}$, bằng 0 khi $\hat{y} = y$. Đạo hàm bậc hai $y/\hat{y}^2 \gt 0$ nên đó là cực tiểu. Giá trị âm vì ta đã bỏ hằng số $\log(y!)$.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Ghi nhớ |
|---|---|---|
| PMF | $p(x) = P(X = x)$, tổng bằng 1 | là xác suất, không quá 1 |
| PDF | $P(a \le X \le b) = \int_a^b p(x)dx$ | là mật độ, có thể lớn hơn 1 |
| CDF | $F(x) = P(X \le x)$ | dùng cho cả hai loại |
| Nhị thức | $\binom{n}{k}p^k(1-p)^{n-k}$ | $n$ lần độc lập, cùng $p$ |
| Poisson | $\lambda^k e^{-\lambda}/k!$ | trung bình bằng phương sai |
| Mũ | $\lambda e^{-\lambda x}$, $x \ge 0$ | không có trí nhớ |
| Chuẩn hoá | $Z = (X-\mu)/\sigma \sim \mathcal{N}(0,1)$ | khi $X$ là Gauss |
| Mất mát | $-\log p(y)$ | Gauss cho MSE, Bernoulli cho BCE |

## 9. Đọc thêm

- [MML](https://mml-book.github.io/), chương 6: xác suất rời rạc và liên tục.
- Goodfellow và cộng sự, [Deep Learning](https://www.deeplearningbook.org/), chương 3: các phân phối thông dụng.
- [Seeing Theory](https://seeing-theory.brown.edu/): kéo tham số và xem phân phối thay đổi.
- [Harvard Stat 110](https://projects.iq.harvard.edu/stat110): câu chuyện phía sau từng phân phối.

---

Bài trước: [Ngày 16: Xác suất có điều kiện và định lý Bayes](ngay-16-xac-suat-co-dieu-kien-bayes.md) | Bài sau: [Ngày 18: Kỳ vọng, phương sai và biến đổi biến ngẫu nhiên](ngay-18-ky-vong-phuong-sai.md)
