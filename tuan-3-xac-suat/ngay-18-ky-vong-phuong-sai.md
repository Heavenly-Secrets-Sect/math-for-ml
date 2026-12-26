# Ngày 18: Kỳ vọng, phương sai và biến đổi biến ngẫu nhiên

> **Học xong bài này bạn làm được:** tính kỳ vọng và phương sai của một biến và của hàm theo biến đó, dùng tính tuyến tính đúng điều kiện, áp dụng bất đẳng thức Jensen, đổi biến cho mật độ, giải thích công thức khởi tạo He và hệ số chia trong dropout.
>
> **Cần học trước:** [Ngày 17](ngay-17-bien-ngau-nhien-phan-phoi.md) (PMF, PDF), [Ngày 9](../tuan-2-giai-tich/ngay-09-chuoi-taylor-cuc-tri.md) (hàm lồi), [Ngày 10](../tuan-2-giai-tich/ngay-10-tich-phan.md) (tích phân, đổi biến).

## 1. Trực giác

Một phân phối chứa rất nhiều thông tin. Thường ta chỉ cần hai con số tóm tắt:

- **Kỳ vọng**: nếu lặp thí nghiệm rất nhiều lần, trung bình các kết quả tiến về đâu? Đó cũng là điểm đặt ngón tay để khối xác suất cân bằng.
- **Phương sai**: các giá trị nằm xa điểm cân bằng tới mức nào?

![Bên trái: các cột xác suất cân bằng tại kỳ vọng 1.9. Bên phải: ba phân phối cùng tâm nhưng độ rộng khác nhau](../figures/tuan-3/ngay-18-can-bang.png)

Hình trái có một cột ở $x = 6$. Nó chỉ mang 0.2 xác suất nhưng ở xa, nên kéo điểm cân bằng lệch phải. Kỳ vọng nhạy với giá trị xa.

Trong ML, hai con số này quyết định mạng sâu có học được không. Nếu phương sai của tín hiệu giảm một nửa sau mỗi lớp thì sau 20 lớp chỉ còn khoảng một phần triệu.

## 2. Khái niệm

### 2.1. Kỳ vọng

**Kỳ vọng** (expectation) của $X$:

```math
\mathbb{E}[X] = \sum_x x\,p(x) \quad \mathrm{(discrete)}, \qquad \mathbb{E}[X] = \int_{-\infty}^{\infty} x\,p(x)\,dx \quad \mathrm{(continuous)}
```

Kỳ vọng hữu hạn khi $\mathbb{E}[\lvert X \rvert] \lt \infty$. Không phải phân phối nào cũng thoả: phân phối Cauchy $p(x) = \frac{1}{\pi(1+x^2)}$ không có kỳ vọng, dù nhìn đối xứng quanh 0.

Kỳ vọng không nhất thiết là giá trị có thể xảy ra. Một xúc xắc có $\mathbb{E}[X] = 3.5$.

### 2.2. LOTUS: kỳ vọng của một hàm

Muốn tính $\mathbb{E}[g(X)]$, không cần tìm phân phối của $g(X)$:

```math
\mathbb{E}[g(X)] = \sum_x g(x)\,p(x) \qquad \mathrm{or} \qquad \int g(x)\,p(x)\,dx
```

Quy tắc này gọi là LOTUS (law of the unconscious statistician). Mọi "expected loss" đều tính theo cách này.

### 2.3. Tính tuyến tính

Với mọi biến $X, Y$ có kỳ vọng hữu hạn và mọi số $a, b, c$:

```math
\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c
```

**Không cần độc lập.** Với biến rời rạc, chứng minh chỉ là đổi thứ tự cộng: $\sum_{x,y}(x + y)p(x,y) = \sum_x x p(x) + \sum_y y p(y)$.

Kỳ vọng của **tích** thì khác: $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$ đúng khi $X, Y$ độc lập, nói chung không đúng.

### 2.4. Phương sai

Đặt $\mu = \mathbb{E}[X]$. **Phương sai** (variance) là kỳ vọng của bình phương độ lệch:

```math
\mathrm{Var}(X) = \mathbb{E}\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - \mu^2
```

Chứng minh vế sau: khai triển $(X-\mu)^2 = X^2 - 2\mu X + \mu^2$, lấy kỳ vọng từng phần được $\mathbb{E}[X^2] - 2\mu^2 + \mu^2$.

**Độ lệch chuẩn** (standard deviation) $\sigma = \sqrt{\mathrm{Var}(X)}$ có cùng đơn vị với $X$. Các tính chất:

```math
\mathrm{Var}(aX + c) = a^2\,\mathrm{Var}(X)
```

```math
\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y)
```

Trong đó **hiệp phương sai** $\mathrm{Cov}(X, Y) = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)]$ sẽ học kỹ ở Ngày 19. Nếu $X, Y$ độc lập (hoặc chỉ cần không tương quan) thì số hạng này bằng 0 và phương sai cộng được. Với $n$ biến i.i.d. phương sai $\sigma^2$:

```math
\mathrm{Var}\left(\frac{1}{n}\sum_{i=1}^{n} X_i\right) = \frac{\sigma^2}{n}
```

### 2.5. Chuẩn hoá

Nếu $\sigma$ dương và hữu hạn, $Z = (X - \mu)/\sigma$ có kỳ vọng 0 và phương sai 1. **Hình dạng** phân phối không đổi: dữ liệu lệch vẫn lệch. Chuẩn hoá không biến dữ liệu thành Gauss.

### 2.6. Bất đẳng thức Jensen

Nếu $f$ **lồi** và các kỳ vọng tồn tại:

```math
f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]
```

Nếu $f$ **lõm** thì dấu đảo lại. Với $f$ lồi ngặt, dấu bằng chỉ xảy ra khi $X$ là hằng số (với xác suất 1).

![Hàm lồi có dây cung nằm trên đồ thị, hàm log lõm có dây cung nằm dưới đồ thị](../figures/tuan-3/ngay-18-jensen.png)

Cách nhớ, khi $X$ chỉ nhận hai giá trị như trong hình: tại hoành độ $\mathbb{E}[X]$, **dây cung** có độ cao $\mathbb{E}[f(X)]$, còn **đồ thị** có độ cao $f(\mathbb{E}[X])$. Hàm lồi có dây cung nằm phía trên đồ thị.

**Chứng minh (khi $f$ khả vi).** Tiếp tuyến tại $\mu$ nằm dưới hàm lồi: $f(x) \ge f(\mu) + f'(\mu)(x - \mu)$. Thay $x$ bằng $X$ rồi lấy kỳ vọng, số hạng bậc nhất biến mất vì $\mathbb{E}[X - \mu] = 0$.

Hai hệ quả hay dùng: $\mathbb{E}[X^2] \ge (\mathbb{E}[X])^2$, tức phương sai không âm. Và $\mathbb{E}[\log X] \le \log \mathbb{E}[X]$ với $X \gt 0$.

### 2.7. Đổi biến cho mật độ

Cho $Y = g(X)$ với $g$ khả vi và đơn điệu ngặt, có hàm ngược khả vi $x = g^{-1}(y)$. Khi đó

```math
p_Y(y) = p_X\left(g^{-1}(y)\right) \left\lvert \frac{d}{dy} g^{-1}(y) \right\rvert
```

Lý do: khối xác suất trong một đoạn nhỏ được **bảo toàn**, $p_Y(y)\lvert dy \rvert = p_X(x)\lvert dx \rvert$. Đoạn bị giãn dài thì mật độ phải giảm.

![Đổi biến Y bằng exp của X: hai vùng cùng xác suất 0.15 biến thành vùng hẹp cao và vùng rộng thấp](../figures/tuan-3/ngay-18-doi-bien.png)

Ứng dụng cho log-normal và Box-Cox: [phụ lục biến đổi dữ liệu](../phu-luc/bien-doi-du-lieu-va-phan-phoi.md).

**Trường hợp tuyến tính.** $Y = aX + b$, $a \neq 0$: $p_Y(y) = \frac{1}{\lvert a \rvert} p_X\left(\frac{y-b}{a}\right)$. Từ đó nếu $X \sim \mathcal{N}(\mu, \sigma^2)$ thì $Y \sim \mathcal{N}(a\mu + b, a^2\sigma^2)$.

Với vector và phép biến đổi khả nghịch, thừa số trở thành $\lvert \det \mathbf{J} \rvert$, trong đó $\mathbf{J}$ là Jacobian của phép biến đổi **ngược**. Nếu $g$ không đơn điệu (như $x^2$), phải cộng đóng góp của mọi nghiệm $x$.

## 3. Ví dụ tính tay

**Ví dụ 1.** Lấy phân phối trong hình đầu bài: $X$ nhận 0, 1, 2, 6 với xác suất 0.3, 0.3, 0.2, 0.2.

- $\mathbb{E}[X] = 0 + 0.3 + 0.4 + 1.2 = 1.9$.
- LOTUS: $\mathbb{E}[X^2] = 0 + 0.3 + 0.2 \cdot 4 + 0.2 \cdot 36 = 8.3$.
- $\mathrm{Var}(X) = 8.3 - 1.9^2 = 8.3 - 3.61 = 4.69$, nên $\sigma \approx 2.166$.
- Đặt $Y = 10X - 3$: $\mathbb{E}[Y] = 16$, $\mathrm{Var}(Y) = 100 \cdot 4.69 = 469$. Số $-3$ không ảnh hưởng tới phương sai.

**Ví dụ 2. Phân phối mũ, $\lambda = 1$.** Tích phân từng phần:

```math
\mathbb{E}[X] = \int_0^\infty x e^{-x}\,dx = \left[-xe^{-x}\right]_0^\infty + \int_0^\infty e^{-x}\,dx = 0 + 1 = 1
```

Tương tự $\mathbb{E}[X^2] = 2$, nên $\mathrm{Var}(X) = 2 - 1 = 1$.

**Ví dụ 3. Đổi biến.** $X \sim U(0, 1)$, $Y = X^2$. Trên $(0, 1)$ hàm $x^2$ đơn điệu, $x = \sqrt{y}$, đạo hàm $\frac{1}{2\sqrt{y}}$. Vậy $p_Y(y) = \frac{1}{2\sqrt{y}}$ với $0 \lt y \lt 1$. Kiểm tra: $\int_0^1 \frac{dy}{2\sqrt{y}} = 1$. Mật độ tiến ra vô cùng khi $y \to 0$ mà diện tích vẫn bằng 1.

## 4. Ứng dụng trong ML

### Khởi tạo trọng số

Xét một nơ-ron $z = \sum_{i=1}^{n} w_i h_i$. Giả sử các $w_i$ i.i.d. kỳ vọng 0, độc lập với các $h_i$. Khi $i \ne j$, $\mathbb{E}[w_i h_i w_j h_j] = \mathbb{E}[w_i]\mathbb{E}[w_j]\mathbb{E}[h_i h_j] = 0$, nên các số hạng chéo mất đi:

```math
\mathrm{Var}(z) = n\,\mathrm{Var}(w)\,\mathbb{E}[h^2]
```

ở đây các $h_i$ được giả sử có cùng $\mathbb{E}[h^2]$. Với $h = \mathrm{ReLU}(z')$ của lớp trước, $z'$ đối xứng quanh 0 thì đúng một nửa của $\mathbb{E}[z'^2]$ bị cắt: $\mathbb{E}[h^2] = \frac{1}{2}\mathrm{Var}(z')$. Vậy

```math
\mathrm{Var}(z) = \frac{n\,\mathrm{Var}(w)}{2}\,\mathrm{Var}(z')
```

Muốn hệ số bằng 1 thì $\mathrm{Var}(w) = 2/n$. Đó là khởi tạo He.

![Mô phỏng trung bình bình phương tín hiệu qua 20 lớp ReLU với ba mức phương sai khởi tạo](../figures/tuan-3/ngay-18-khoi-tao.png)

Đường màu cam dao động nhẹ chứ không phẳng tuyệt đối, vì công thức nói về kỳ vọng trên mọi lần khởi tạo, còn hình là một lần khởi tạo cụ thể.

### Dropout

Mỗi đầu ra $h$ bị xoá với xác suất $q$. Khi huấn luyện dùng $\tilde{h} = \frac{m}{1-q}h$ với $m \sim$ Bernoulli $(1-q)$. Coi $h$ cố định:

```math
\mathbb{E}[\tilde{h}] = \frac{1-q}{1-q}\,h = h, \qquad \mathrm{Var}(\tilde{h}) = \frac{q(1-q)}{(1-q)^2}h^2 = \frac{q}{1-q}h^2
```

Chia cho $1-q$ giữ kỳ vọng không đổi, nên lúc suy luận tắt dropout mà không phải chỉnh thang.

### Các chỗ khác

- **BatchNorm, LayerNorm** trừ trung bình rồi chia độ lệch chuẩn, sau đó học lại thang và độ dời.
- **Rủi ro kỳ vọng.** Mục tiêu thật là $\mathbb{E}[\ell(X, Y)]$. Ta thay nó bằng trung bình trên tập huấn luyện (Ngày 20).
- **Jensen trong VAE và EM** cho chặn dưới của $\log p(x)$ (ELBO).
- **Đổi biến** là nền của normalizing flow. Reparameterization trick viết $x = \mu + \sigma\epsilon$ với $\epsilon \sim \mathcal{N}(0,1)$.

## 5. Code NumPy

```python
import numpy as np

rng = np.random.default_rng(18)

# Ví dụ 1: kỳ vọng, LOTUS, phương sai
x, p = np.array([0, 1, 2, 6]), np.array([0.3, 0.3, 0.2, 0.2])
mu = (x * p).sum()
var = (x**2 * p).sum() - mu**2
s = rng.choice(x, size=1_000_000, p=p)
print(f"E[X] = {mu:.2f} (mô phỏng {s.mean():.2f}), Var = {var:.2f} (mô phỏng {s.var():.2f})")

# Tuyến tính không cần độc lập; phương sai của tổng thì cần hiệp phương sai
y = -s + rng.normal(0, 1, s.size)
print(f"E[X+Y] = {(s + y).mean():.2f}; Var(X+Y) = {(s + y).var():.2f}, "
      f"Var(X)+Var(Y) = {s.var() + y.var():.2f}")

# Jensen với log
v = rng.choice([1.0, 8.0], size=1_000_000)
print(f"E[log V] = {np.log(v).mean():.2f} <= log E[V] = {np.log(v.mean()):.2f}")

# Đổi biến: Y = X^2, X đều trên (0, 1); P(0.25 < Y < 0.49) = 0.7 - 0.5
u2 = rng.random(1_000_000) ** 2
print(f"P(0.25 < Y < 0.49) = {((u2 > 0.25) & (u2 < 0.49)).mean():.3f}")

# Dropout q = 0.4, h = 5: kỳ vọng giữ nguyên, phương sai q/(1-q) h^2
h = 5 * (rng.random(1_000_000) < 0.6) / 0.6
print(f"dropout: E = {h.mean():.2f}, Var = {h.var():.2f}, công thức {0.4 / 0.6 * 25:.2f}")
```

```text
E[X] = 1.90 (mô phỏng 1.90), Var = 4.69 (mô phỏng 4.69)
E[X+Y] = 0.00; Var(X+Y) = 1.00, Var(X)+Var(Y) = 10.37
E[log V] = 1.04 <= log E[V] = 1.51
P(0.25 < Y < 0.49) = 0.200
dropout: E = 5.00, Var = 16.66, công thức 16.67
```

Dòng thứ hai: $Y$ phụ thuộc mạnh vào $X$, kỳ vọng vẫn cộng được, còn tổng hai phương sai sai xa so với phương sai thật.

## 6. Lỗi thường gặp

- **Cho rằng $\mathbb{E}[g(X)] = g(\mathbb{E}[X])$.** Chỉ đúng khi $g$ tuyến tính (affine) hoặc trường hợp đặc biệt. Trung bình của các tỉ lệ khác tỉ lệ của các trung bình.
- **Cộng phương sai khi các biến tương quan.** Phải thêm $2\mathrm{Cov}(X, Y)$.
- **Cộng độ lệch chuẩn.** Phương sai cộng được, độ lệch chuẩn thì không: hai nhiễu độc lập $\sigma = 3$ và $\sigma = 4$ cho tổng $\sigma = 5$.
- **Viết $\mathrm{Var}(X - Y) = \mathrm{Var}(X) - \mathrm{Var}(Y)$.** Khi độc lập, nó bằng **tổng** hai phương sai.
- **Đổi biến mà quên thừa số Jacobian.** Mật độ mới sẽ không có tích phân bằng 1.
- **Tin rằng chuẩn hoá xoá được ngoại lai.** Giá trị xa vẫn xa.

## 7. Bài tập

**Bài 1.** Tung một xúc xắc cân đối. Tính $\mathbb{E}[X]$ và $\mathrm{Var}(X)$.

<details>
<summary>Lời giải</summary>

$\mathbb{E}[X] = 21/6 = 3.5$. $\mathbb{E}[X^2] = 91/6$. $\mathrm{Var}(X) = 91/6 - 49/4 = 35/12 \approx 2.917$.

</details>

**Bài 2.** Chứng minh Nhị thức $(n, p)$ có kỳ vọng $np$ và phương sai $np(1-p)$, không dùng tổng tổ hợp.

<details>
<summary>Lời giải</summary>

Viết $X = B_1 + \dots + B_n$ với $B_i$ là Bernoulli $(p)$ độc lập. $\mathbb{E}[B_i] = p$. Vì $B_i^2 = B_i$ nên $\mathrm{Var}(B_i) = p - p^2 = p(1-p)$. Kỳ vọng cộng được nhờ tuyến tính, phương sai cộng được nhờ độc lập.

</details>

**Bài 3.** Hai mô hình có sai số $E_1, E_2$, cùng kỳ vọng 0, cùng phương sai $\sigma^2$, hiệp phương sai $c$. Tính phương sai sai số của trung bình hai mô hình. Khi nào ensemble không giúp gì?

<details>
<summary>Lời giải</summary>

$\displaystyle \mathrm{Var}\left(\frac{E_1 + E_2}{2}\right) = \frac{\sigma^2 + \sigma^2 + 2c}{4} = \frac{\sigma^2 + c}{2}$

Nếu $c = 0$, phương sai giảm một nửa. Nếu $c = \sigma^2$ (hai mô hình sai giống hệt nhau), phương sai vẫn là $\sigma^2$, không lợi gì. Vì vậy ensemble cần các mô hình đa dạng.

</details>

**Bài 4.** $X \sim \mathcal{N}(0, 1)$, $Y = e^X$. Tìm mật độ của $Y$. So sánh $\mathbb{E}[Y]$ với $e^{\mathbb{E}[X]}$, biết $\mathbb{E}[e^X] = e^{1/2}$.

<details>
<summary>Lời giải</summary>

$x = \log y$, đạo hàm $1/y$. Vậy với $y \gt 0$:

$\displaystyle p_Y(y) = \frac{1}{y\sqrt{2\pi}} \exp\left(-\frac{(\log y)^2}{2}\right)$

$\mathbb{E}[Y] = e^{1/2} \approx 1.649 \gt e^0 = 1$, đúng chiều Jensen vì $e^x$ lồi. Hệ quả thực tế: huấn luyện hồi quy trên $\log y$ rồi lấy `exp` của dự đoán trung bình sẽ ước lượng **thấp** trung bình của $y$.

</details>

**Bài 5.** Lớp tuyến tính (không có hàm kích hoạt) với $n = 256$ đầu vào, $w_i \sim \mathcal{N}(0, 0.01)$. Phương sai tín hiệu nhân với bao nhiêu sau một lớp, và sau 10 lớp cùng cỡ? Chọn $\mathrm{Var}(w)$ nào để giữ nguyên?

<details>
<summary>Lời giải</summary>

Hệ số mỗi lớp: $n\mathrm{Var}(w) = 256 \cdot 0.01 = 2.56$. Sau 10 lớp: $2.56^{10} \approx 1.21 \times 10^4$. Muốn giữ nguyên: $\mathrm{Var}(w) = 1/256$, tức độ lệch chuẩn $1/16$. Với ReLU thì cần $2/256$.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| LOTUS | $\mathbb{E}[g(X)] = \sum_x g(x)p(x)$ | kỳ vọng tồn tại |
| Tuyến tính | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ | không cần độc lập |
| Kỳ vọng tích | $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$ | đủ: độc lập |
| Phương sai | $\mathbb{E}[X^2] - (\mathbb{E}[X])^2$ | $\mathbb{E}[X^2]$ hữu hạn |
| Co giãn | $\mathrm{Var}(aX + c) = a^2\mathrm{Var}(X)$ | |
| Phương sai tổng | $\mathrm{Var}(X) + \mathrm{Var}(Y)$ | không tương quan |
| Jensen | $f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$ | $f$ lồi |
| Đổi biến | $p_Y(y) = p_X(x)\lvert dx/dy \rvert$ | $g$ đơn điệu, khả vi |
| Khởi tạo He | $\mathrm{Var}(w) = 2/n$ | ReLU, $w$ kỳ vọng 0, độc lập |

## 9. Đọc thêm

- [MML](https://mml-book.github.io/), chương 6: thống kê tóm tắt và đổi biến.
- Goodfellow và cộng sự, [Deep Learning](https://www.deeplearningbook.org/), chương 3 (kỳ vọng, phương sai) và chương 8 (khởi tạo tham số).
- Wasserman, [All of Statistics](https://doi.org/10.1007/978-0-387-21736-9): kỳ vọng và các bất đẳng thức.

---

Bài trước: [Ngày 17: Biến ngẫu nhiên và các phân phối thông dụng](ngay-17-bien-ngau-nhien-phan-phoi.md) | Bài sau: [Ngày 19: Phân phối đồng thời, hiệp phương sai và Gauss nhiều chiều](ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md)
