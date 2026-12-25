# Ngày 10: Tích phân và ứng dụng

> **Học xong bạn làm được:** hiểu tích phân như một tổng, tính tích phân bằng đổi biến và từng phần, chứng minh hằng số chuẩn hoá của phân phối Gauss, tính AUC và ước lượng tích phân bằng Monte Carlo.
> **Cần học trước:** [ngày 08](ngay-08-ham-so-gioi-han-dao-ham.md), [ngày 09](ngay-09-chuoi-taylor-cuc-tri.md).

## 1. Trực giác

Đạo hàm hỏi "ngay lúc này thay đổi nhanh cỡ nào". Tích phân (integral) hỏi ngược lại: "cộng dồn mọi thay đổi nhỏ thì được bao nhiêu".

Trong ML, tích phân xuất hiện mỗi khi phải cộng trên một đại lượng *liên tục*: xác suất để chiều cao nằm giữa 1.6 m và 1.7 m, giá trị trung bình của hàm mất mát trên mọi dữ liệu có thể gặp, diện tích dưới đường ROC.

Cách tính thô nhất: cắt miền thành các dải hẹp, coi mỗi dải là hình chữ nhật, rồi cộng diện tích.

![Tổng Riemann trái của x² trên đoạn 0 đến 2 với 4, 10 và 40 dải; tổng 1.750 rồi 2.280 rồi 2.568 tiến về 8/3](../figures/tuan-2/ngay-10-tong-riemann.png)

## 2. Khái niệm

### Tổng Riemann và tích phân xác định

Chia đoạn $[a, b]$ thành $n$ phần bằng nhau, mỗi phần rộng $\Delta x = (b-a)/n$. Trong phần thứ $i$ chọn một điểm $x_i^\ast$. Tổng Riemann là $\sum_{i=1}^{n} f(x_i^\ast)\Delta x$. Nếu $f$ liên tục trên $[a, b]$ thì khi $n \to \infty$, tổng này tiến về cùng một số, bất kể chọn $x_i^\ast$ thế nào:

```math
\int_a^b f(x)\,dx = \lim_{n \to \infty} \sum_{i=1}^{n} f(x_i^\ast)\,\Delta x
```

Ký hiệu $\int$ là chữ S kéo dài (sum), $dx$ là bề rộng dải. Phần diện tích nằm **dưới** trục hoành mang dấu âm.

Tính chất hay dùng: tích phân là tuyến tính, $\int (cf + g) = c\int f + \int g$; cộng được theo đoạn, $\int_a^c = \int_a^b + \int_b^c$; và nếu $f \le g$ trên $[a,b]$ thì $\int_a^b f \le \int_a^b g$.

### Định lý cơ bản của giải tích

Cho $f$ liên tục trên $[a, b]$.

**Phần 1.** Hàm diện tích tích luỹ $F(x) = \int_a^x f(t)dt$ có $F'(x) = f(x)$ với $x \in (a, b)$.

**Phần 2.** Nếu $G$ là một nguyên hàm (antiderivative) của $f$, tức $G' = f$, thì $\int_a^b f(x)dx = G(b) - G(a)$.

*Vì sao phần 1 đúng:* khi $x$ tăng thêm $h$, diện tích tăng thêm một dải rộng $h$, cao xấp xỉ $f(x)$. Vậy $(F(x+h) - F(x))/h \approx f(x)$, và dấu xấp xỉ thành dấu bằng khi $h \to 0$ vì $f$ liên tục.

![Trái: dải diện tích mới thêm vào xấp xỉ f(x) nhân h. Phải: đồ thị diện tích tích luỹ F có tiếp tuyến dốc đúng bằng f(2.5) = 1.60](../figures/tuan-2/ngay-10-dinh-ly-co-ban.png)

### Đổi biến

Đây là quy tắc chuỗi đọc ngược. Nếu $u = g(x)$, với $g'$ liên tục và $f$ liên tục trên miền giá trị của $g$:

```math
\int_a^b f(g(x))\,g'(x)\,dx = \int_{g(a)}^{g(b)} f(u)\,du
```

Có ba thứ phải đổi cùng lúc: hàm, vi phân $du = g'(x)dx$, và **cận**.

### Tích phân từng phần

Đây là quy tắc tích đọc ngược. Với $u, v$ có đạo hàm liên tục:

```math
\int_a^b u\,v'\,dx = \Big[u\,v\Big]_a^b - \int_a^b u'\,v\,dx
```

Dùng khi một thừa số trở nên đơn giản hơn sau khi lấy đạo hàm, như $x$ trong $x e^{-x}$.

### Tích phân suy rộng

Khi cận là vô cực, ta định nghĩa bằng giới hạn: $\int_a^\infty f(x)dx = \lim_{B \to \infty} \int_a^B f(x)dx$. Giới hạn hữu hạn thì nói tích phân **hội tụ**, ngược lại là **phân kỳ**. Với $\int_{-\infty}^{\infty}$, phải tách thành hai nửa và *cả hai* đều hội tụ.

Ví dụ cần nhớ: $\int_1^\infty x^{-p}dx$ hội tụ khi và chỉ khi $p \gt 1$. Hàm tiến về 0 là chưa đủ, nó phải tiến về 0 đủ nhanh.

### Tích phân bội

Với hàm hai biến, $\iint_D f(x,y) dA$ là thể tích có dấu giữa mặt $z = f(x,y)$ và miền $D$. **Định lý Fubini** cho phép tính từng biến một và đổi thứ tự, khi $f$ liên tục trên hình chữ nhật đóng, hoặc tổng quát hơn khi $\iint \lvert f \rvert$ hữu hạn:

```math
\iint_{[a,b]\times[c,d]} f\,dA = \int_a^b \left(\int_c^d f(x,y)\,dy\right)dx = \int_c^d \left(\int_a^b f(x,y)\,dx\right)dy
```

Trong toạ độ cực $x = r\cos\theta$, $y = r\sin\theta$, phần tử diện tích là $dA = r dr d\theta$. Thừa số $r$ có mặt vì vành ở xa tâm dài hơn vành ở gần tâm.

### Tích phân Gauss

Hàm $e^{-x^2}$ không có nguyên hàm sơ cấp, nhưng tích phân trên cả trục số lại tính được. Gọi $I = \int_{-\infty}^{\infty} e^{-x^2}dx$. Mẹo: tính $I^2$, tức chuyển sang hai chiều, nơi hàm có đối xứng tròn.

```math
I^2 = \iint_{\mathbb{R}^2} e^{-(x^2+y^2)}\,dx\,dy = \int_0^{2\pi}\int_0^\infty e^{-r^2}\,r\,dr\,d\theta = 2\pi \cdot \frac{1}{2} = \pi
```

Vậy $I = \sqrt{\pi}$. Chính thừa số $r$ làm tích phân tính được: đặt $u = r^2$ thì $r dr = du/2$.

![Trái: diện tích dưới exp(−x²) bằng căn π. Phải: hàm hai chiều nhìn từ trên, một vành tròn bán kính r có diện tích 2πr dr](../figures/tuan-2/ngay-10-tich-phan-gauss.png)

Đặt $u = (x-\mu)/(\sigma\sqrt{2})$ với $\sigma \gt 0$, ta có $dx = \sigma\sqrt{2} du$, suy ra hằng số của phân phối chuẩn:

```math
\int_{-\infty}^{\infty} e^{-\frac{(x-\mu)^2}{2\sigma^2}}dx = \sigma\sqrt{2\pi}
\quad\Rightarrow\quad p(x) = \frac{1}{\sigma\sqrt{2\pi}}\,e^{-\frac{(x-\mu)^2}{2\sigma^2}}
```

Chia cho $\sigma\sqrt{2\pi}$ thì tổng diện tích dưới $p(x)$ đúng bằng 1.

## 3. Ví dụ tính tay

**Ví dụ 1: tổng Riemann.** $\int_0^2 x^2 dx$ với $n = 4$, $\Delta x = 0.5$.

- Điểm trái: $0.5 \cdot (0 + 0.25 + 1 + 2.25) = 1.75$.
- Điểm phải: $0.5 \cdot (0.25 + 1 + 2.25 + 4) = 3.75$.
- Điểm giữa: $0.5 \cdot (0.0625 + 0.5625 + 1.5625 + 3.0625) = 2.625$.
- Chính xác: $[x^3/3]_ 0^2 = 8/3 \approx 2.667$. Điểm giữa tốt hơn hẳn.

**Ví dụ 2: đổi biến.** $\int_0^1 x e^{-x^2}dx$. Đặt $u = x^2$, $du = 2x dx$; cận $0 \to 0$, $1 \to 1$. Kết quả $\frac12 \int_0^1 e^{-u}du = \frac12(1 - e^{-1}) \approx 0.3161$.

**Ví dụ 3: từng phần và suy rộng.** Mật độ của phân phối mũ là $\lambda e^{-\lambda x}$ với $x \ge 0$, $\lambda \gt 0$. Giá trị trung bình của nó: chọn $u = x$, $v' = \lambda e^{-\lambda x}$, $v = -e^{-\lambda x}$:

```math
\int_0^\infty x\,\lambda e^{-\lambda x}dx = \Big[-x e^{-\lambda x}\Big]_0^\infty + \int_0^\infty e^{-\lambda x}dx = 0 + \frac{1}{\lambda}
```

**Ví dụ 4: AUC.** Bốn mẫu: hai mẫu dương có điểm 0.9 và 0.4; hai mẫu âm có điểm 0.6 và 0.2. Hạ ngưỡng dần, đường ROC đi qua các điểm (FPR, TPR): $(0,0), (0, \frac12), (\frac12, \frac12), (\frac12, 1), (1, 1)$. Diện tích là $\frac12 \cdot \frac12 + \frac12 \cdot 1 = 0.75$.

Đếm cặp cũng ra số đó: trong 4 cặp (dương, âm), có 3 cặp mẫu dương được điểm cao hơn, $3/4 = 0.75$.

## 4. Ứng dụng trong ML

- **Xác suất là diện tích dưới mật độ.** $P(a \le X \le b) = \int_a^b p(x)dx$. Mật độ $p(x)$ có thể lớn hơn 1, còn diện tích thì không.
- **Kỳ vọng.** $\mathbb{E}[g(X)] = \int g(x)p(x)dx$. Rủi ro (risk) của mô hình là kỳ vọng của hàm mất mát, và trung bình trên tập train là ước lượng của tích phân đó.
- **AUC.** Diện tích dưới đường ROC bằng xác suất một mẫu dương ngẫu nhiên được điểm cao hơn một mẫu âm ngẫu nhiên (điểm bằng nhau tính nửa).
- **Monte Carlo.** Lấy $x_1, \dots, x_n$ độc lập từ $p$ rồi tính trung bình:

```math
\int g(x)\,p(x)\,dx \approx \frac{1}{n}\sum_{i=1}^{n} g(x_i), \qquad \text{error} \sim \frac{\sigma_g}{\sqrt{n}}
```

trong đó $\sigma_g$ là độ lệch chuẩn của $g(X)$, giả sử hữu hạn. Tốc độ $1/\sqrt{n}$ không phụ thuộc số chiều. Lưới đều thì khác: 10 điểm mỗi trục trong 10 chiều cần $10^{10}$ điểm. Vì vậy một chiều nên dùng lưới, nhiều chiều nên dùng Monte Carlo.

![Sai số theo số lần tính hàm: Monte Carlo giảm theo 1/căn n, quy tắc hình thang giảm theo 1/n bình phương trong bài toán một chiều](../figures/tuan-2/ngay-10-monte-carlo.png)

## 5. Code NumPy

```python
import numpy as np

# 1. Ba quy tắc tính tích phân x^2 trên [0, 2], giá trị đúng 8/3
f = lambda x: x**2
for n in [4, 40, 400]:
    x = np.linspace(0, 2, n + 1)
    h = 2 / n
    left = h * f(x[:-1]).sum()
    mid = h * f((x[:-1] + x[1:]) / 2).sum()
    trap = h * (f(x[:-1]) + f(x[1:])).sum() / 2
    print(f"n={n:3d}  sai số trái {left - 8/3:+.1e}  giữa {mid - 8/3:+.1e}  thang {trap - 8/3:+.1e}")

# 2. AUC: diện tích dưới ROC và đếm cặp
s = np.array([0.9, 0.6, 0.4, 0.2])            # điểm, đã xếp giảm dần, không trùng
y = np.array([1, 0, 1, 0])
tpr = np.r_[0, np.cumsum(y) / y.sum()]
fpr = np.r_[0, np.cumsum(1 - y) / (1 - y).sum()]
auc = (np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2).sum()
pairs = (s[y == 1][:, None] > s[y == 0]).mean()
print("AUC:", auc, pairs)

# 3. Monte Carlo trong 10 chiều: tích phân exp(-|x|^2) trên hình hộp [0, 1]^10
rng = np.random.default_rng(1)
exact = 0.7468241328 ** 10
for n in [100, 10_000, 1_000_000]:
    g = np.exp(-(rng.random((n, 10)) ** 2).sum(1))
    print(f"n={n:7d}  {g.mean():.5f} ± {g.std() / np.sqrt(n):.5f}  (đúng {exact:.5f})")
```

```text
n=  4  sai số trái -9.2e-01  giữa -4.2e-02  thang +8.3e-02
n= 40  sai số trái -9.9e-02  giữa -4.2e-04  thang +8.3e-04
n=400  sai số trái -1.0e-02  giữa -4.2e-06  thang +8.3e-06
AUC: 0.75 0.75
n=    100  0.05229 ± 0.00496  (đúng 0.05397)
n=  10000  0.05435 ± 0.00055  (đúng 0.05397)
n=1000000  0.05398 ± 0.00005  (đúng 0.05397)
```

Tăng $n$ lên 10 lần thì sai số điểm trái giảm 10 lần, còn điểm giữa và hình thang giảm 100 lần. Với Monte Carlo, tăng 100 lần số mẫu mới giảm sai số 10 lần.

## 6. Lỗi thường gặp

- **Đổi biến mà quên đổi cận** hoặc quên thừa số $dx/du$.
- **Quên thừa số $r$** khi chuyển sang toạ độ cực.
- **Cho rằng $f(x) \to 0$ thì tích phân hội tụ.** $\int_1^\infty \frac{1}{x}dx = \infty$.
- **Đọc mật độ như xác suất.** Với biến liên tục, $P(X = x) = 0$ dù $p(x) \gt 0$.
- **Báo cáo số Monte Carlo mà không kèm sai số chuẩn.** Đổi seed là số đổi.
- **Tính AUC khi có điểm trùng nhau** mà xử lý từng mẫu một. Các mẫu cùng điểm phải được gộp vào một bước của đường ROC.

## 7. Bài tập

**Bài 1.** Tính $\int_0^1 (3x^2 - 2x + 1)dx$.

<details><summary>Lời giải</summary>

Nguyên hàm $x^3 - x^2 + x$. Kết quả $1 - 1 + 1 = 1$.

</details>

**Bài 2.** Tính đạo hàm của $F(x) = \int_0^{x^2} e^{-t^2}dt$.

<details><summary>Lời giải</summary>

Đặt $G(u) = \int_0^u e^{-t^2}dt$, $G'(u) = e^{-u^2}$. $F(x) = G(x^2)$ nên theo quy tắc chuỗi $F'(x) = 2x e^{-x^4}$.

</details>

**Bài 3.** Tìm $c$ để $p(x) = c x(1-x)$ trên $[0, 1]$ (bằng 0 ở ngoài) là mật độ xác suất. Tính $P(X \le 1/4)$.

<details><summary>Lời giải</summary>

$\int_0^1 (x - x^2)dx = \frac12 - \frac13 = \frac16$ nên $c = 6$, và $p \ge 0$ trên $[0,1]$. $P(X \le \frac14) = [3x^2 - 2x^3]_ 0^{1/4} = \frac{3}{16} - \frac{2}{64} = \frac{5}{32} \approx 0.156$.

</details>

**Bài 4.** Dùng tích phân từng phần, chứng minh $\int_{-\infty}^\infty x^2 e^{-x^2/2}dx = \sqrt{2\pi}$. Kết quả nói gì về $\mathcal{N}(0, 1)$?

<details><summary>Lời giải</summary>

Chọn $u = x$, $v' = x e^{-x^2/2}$, $v = -e^{-x^2/2}$. Số hạng biên bằng 0 ở hai đầu, còn lại $\int e^{-x^2/2}dx = \sqrt{2\pi}$. Chia cho $\sqrt{2\pi}$ được $\mathbb{E}[X^2] = 1$. Vì trung bình bằng 0 nên phương sai của $\mathcal{N}(0,1)$ là 1.

</details>

**Bài 5.** Tính $\iint_D (x + y)dA$ với $D$ là tam giác $0 \le y \le x \le 1$.

<details><summary>Lời giải</summary>

Với mỗi $x$, $y$ chạy từ 0 đến $x$: $\int_0^x (x+y)dy = x^2 + x^2/2 = \frac32 x^2$. Lấy tiếp $\int_0^1 \frac32 x^2 dx = \frac12$. Cận trong phụ thuộc biến ngoài, nên muốn đổi thứ tự phải viết lại cận: $x$ từ $y$ đến 1, $y$ từ 0 đến 1.

</details>

**Bài 6.** Ước lượng Monte Carlo có sai số chuẩn 0.02 với $n = 1000$. Cần bao nhiêu mẫu để còn 0.005?

<details><summary>Lời giải</summary>

Sai số tỉ lệ $1/\sqrt{n}$. Giảm 4 lần thì cần gấp $4^2 = 16$ lần số mẫu: 16 000.

</details>

## 8. Tóm tắt

| Nội dung | Công thức |
|---|---|
| Tích phân | $\int_a^b f dx = \lim \sum_i f(x_i^\ast)\Delta x$ |
| Định lý cơ bản | $\int_a^b f dx = G(b) - G(a)$ với $G' = f$ |
| Đổi biến | $\int f(g(x))g'(x)dx = \int f(u)du$, nhớ đổi cận |
| Từng phần | $\int uv' = uv - \int u'v$ |
| Gauss | $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt{\pi}$ |
| Toạ độ cực | $dA = r dr d\theta$ |
| Monte Carlo | $\frac1n \sum_i g(x_i)$, sai số cỡ $\sigma_g/\sqrt{n}$ |

## 9. Đọc thêm

- 3Blue1Brown, chuỗi [Calculus](https://www.3blue1brown.com/topics/calculus): tích phân và định lý cơ bản.
- [MIT 18.02SC](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/): phần tích phân bội và toạ độ cực.
- MML, chương 6 (xác suất): cách tích phân được dùng cho mật độ, [mml-book.github.io](https://mml-book.github.io/).

---

Bài trước: [Ngày 09: Khai triển Taylor và cực trị một biến](ngay-09-chuoi-taylor-cuc-tri.md) · Bài sau: [Ngày 11: Đạo hàm riêng, gradient và đạo hàm theo hướng](ngay-11-dao-ham-rieng-gradient.md)
