# Ngày 08: Hàm số, giới hạn, liên tục và đạo hàm

> **Học xong bạn làm được:** tính đạo hàm bằng định nghĩa và bằng quy tắc, tự suy ra đạo hàm của sigmoid, tanh, ReLU, và kiểm tra kết quả bằng sai phân số.
> **Cần học trước:** đại số phổ thông. Tuần 1 chưa cần cho bài này, nhưng sẽ cần từ [ngày 11](ngay-11-dao-ham-rieng-gradient.md).

## 1. Trực giác

Huấn luyện mô hình là chỉnh tham số để hàm mất mát nhỏ đi. Mỗi lần chỉnh, ta phải trả lời một câu hỏi: *nếu tăng tham số này một chút thì mất mát tăng hay giảm, nhanh hay chậm?* Đạo hàm (derivative) trả lời đúng câu hỏi đó.

Lấy hai điểm trên đồ thị rồi kẻ đường thẳng qua chúng, ta được một cát tuyến. Độ dốc của nó là tốc độ thay đổi *trung bình* giữa hai điểm. Kéo điểm thứ hai về sát điểm thứ nhất, cát tuyến xoay dần thành tiếp tuyến. Độ dốc của tiếp tuyến là tốc độ thay đổi *tức thời*.

![Ba cát tuyến của f(x) = x² qua điểm x = 1 với h = 1.5; 0.75; 0.2 có độ dốc 3.5; 2.75; 2.2 tiến dần về tiếp tuyến dốc 2](../figures/tuan-2/ngay-08-cat-tuyen.png)

Trong hình, độ dốc cát tuyến là 3.5 rồi 2.75 rồi 2.2. Con số mà dãy này tiến tới là 2.

## 2. Khái niệm

### Hàm số

Hàm số (function) $f: D \to \mathbb{R}$ gán cho mỗi $x$ trong tập xác định $D$ đúng một số $f(x)$. Khi viết $g(f(x))$ ta có **hàm hợp**: đưa $x$ qua $f$ trước, rồi đưa kết quả qua $g$. Mạng nơ-ron là một hàm hợp rất dài.

### Giới hạn

Ta viết $\lim_{x \to a} f(x) = L$ khi $f(x)$ gần $L$ tuỳ ý, miễn là $x$ đủ gần $a$ và $x \neq a$. Phát biểu chính xác:

```math
\forall \varepsilon > 0,\ \exists \delta > 0:\quad 0 < \lvert x - a \rvert < \delta \ \Rightarrow\ \lvert f(x) - L \rvert < \varepsilon
```

Đọc là: bạn đòi sai số $\varepsilon$ nhỏ cỡ nào, tôi cũng tìm được khoảng cách $\delta$ để đáp ứng. Giá trị $f(a)$ không tham gia vào định nghĩa, thậm chí có thể không tồn tại.

Giới hạn tồn tại khi và chỉ khi giới hạn trái và giới hạn phải cùng tồn tại và bằng nhau.

### Liên tục

Hàm $f$ liên tục (continuous) tại $a$ nếu $\lim_{x \to a} f(x) = f(a)$. Công thức ngắn này gồm ba điều kiện: $f(a)$ tồn tại, giới hạn tồn tại, và hai số đó bằng nhau.

### Đạo hàm

```math
f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}
```

Nếu giới hạn này tồn tại và hữu hạn, ta nói $f$ khả vi (differentiable) tại $x$. Ký hiệu khác của $f'(x)$ là $\frac{df}{dx}$. Ở đây $h$ được phép âm hoặc dương, nên độ dốc nhìn từ hai phía phải khớp nhau.

Viết lại định nghĩa, ta được cách hiểu hữu ích nhất cho ML:

```math
f(x+h) = f(x) + f'(x)\,h + r(h), \qquad \lim_{h \to 0} \frac{r(h)}{h} = 0
```

Nghĩa là quanh $x$, hàm gần như một đường thẳng, và phần dư $r(h)$ nhỏ hơn hẳn $h$.

**Khả vi thì liên tục.** Từ công thức trên, cho $h \to 0$ thì $f(x+h) \to f(x)$. Chiều ngược lại sai: ReLU liên tục tại 0 nhưng không khả vi tại đó.

![Ba hàm: bậc thang không liên tục tại 0, ReLU liên tục nhưng gãy tại 0, softplus trơn có tiếp tuyến dốc 0.5 tại 0](../figures/tuan-2/ngay-08-lien-tuc-kha-vi.png)

### Quy tắc tính

Giả sử $f$ và $g$ khả vi tại các điểm liên quan, $c$ là hằng số.

| Quy tắc | Công thức | Ghi chú |
|---|---|---|
| Tuyến tính | $(cf + g)' = cf' + g'$ | |
| Tích | $(fg)' = f'g + fg'$ | |
| Thương | $(f/g)' = (f'g - fg')/g^2$ | cần $g \neq 0$ |
| Chuỗi | $(g(f(x)))' = g'(f(x)) f'(x)$ | nền tảng của backprop |

| $f(x)$ | $f'(x)$ | Điều kiện |
|---|---|---|
| $x^n$ | $n x^{n-1}$ | $n$ nguyên dương |
| $e^x$ | $e^x$ | |
| $\log x$ | $1/x$ | $x \gt 0$ |
| $\sin x$ | $\cos x$ | $x$ tính bằng radian |
| $\cos x$ | $-\sin x$ | $x$ tính bằng radian |

Quy tắc chuỗi (chain rule) có cách nhớ đơn giản: tốc độ nhân với nhau. Nếu $u$ thay đổi nhanh gấp 3 lần $x$, và $y$ thay đổi nhanh gấp 2 lần $u$, thì $y$ thay đổi nhanh gấp 6 lần $x$.

### Đạo hàm của hàm kích hoạt

**Sigmoid.** $\sigma(z) = 1/(1 + e^{-z}) = (1 + e^{-z})^{-1}$. Dùng quy tắc chuỗi:

```math
\sigma'(z) = -(1+e^{-z})^{-2} \cdot (-e^{-z}) = \frac{1}{1+e^{-z}} \cdot \frac{e^{-z}}{1+e^{-z}} = \sigma(z)\,(1 - \sigma(z))
```

Bước cuối dùng $1 - \sigma(z) = e^{-z}/(1+e^{-z})$. Tích $\sigma(1-\sigma)$ lớn nhất khi $\sigma = 1/2$, nên $\sigma'(z) \le 1/4$.

**Tanh.** $\tanh z = \sinh z / \cosh z$. Dùng quy tắc thương và $\cosh^2 z - \sinh^2 z = 1$, ta được $\tanh' z = 1 - \tanh^2 z$, lớn nhất bằng 1 tại $z = 0$.

**ReLU.** $\mathrm{ReLU}(z) = \max(0, z)$ có đạo hàm 0 khi $z \lt 0$ và 1 khi $z \gt 0$. Tại $z = 0$ đạo hàm **không tồn tại**. Các thư viện quy ước dùng một giá trị trong đoạn $[0, 1]$, thường là 0.

![Bên trái là sigmoid, tanh, ReLU; bên phải là đạo hàm của chúng, đạo hàm sigmoid có đỉnh 0.25 còn tanh có đỉnh 1](../figures/tuan-2/ngay-08-ham-kich-hoat.png)

### Sai phân số

Khi không chắc công thức đạo hàm, ta tính xấp xỉ bằng máy (finite difference):

```math
\text{forward: } \frac{f(x+h) - f(x)}{h}, \qquad \text{central: } \frac{f(x+h) - f(x-h)}{2h}
```

Có hai nguồn sai số kéo ngược chiều nhau:

- **Lỗi cắt cụt** (truncation error) do $h$ chưa bằng 0. Nếu $f$ đủ trơn, lỗi này cỡ $\frac{h}{2} \lvert f'' \rvert$ với sai phân tiến và $\frac{h^2}{6} \lvert f''' \rvert$ với sai phân trung tâm. Bài [ngày 09](ngay-09-chuoi-taylor-cuc-tri.md) chứng minh điều này.
- **Lỗi làm tròn** (round-off error) do máy chỉ lưu khoảng 16 chữ số. Lỗi này cỡ $\varepsilon \lvert f \rvert / h$ với $\varepsilon \approx 10^{-16}$, nên *tăng* khi $h$ giảm.

![Đồ thị log-log sai số đạo hàm số theo h: bên trái lỗi làm tròn giảm theo 1/h, bên phải lỗi cắt cụt tăng theo h hoặc h bình phương](../figures/tuan-2/ngay-08-sai-phan-so.png)

Cân bằng hai lỗi, ta nên chọn $h \approx 10^{-8}$ cho sai phân tiến và $h \approx 10^{-5}$ cho sai phân trung tâm (số thực 64 bit, $x$ và $f$ cỡ 1). Sai phân trung tâm chính xác hơn nhiều nên là lựa chọn mặc định.

## 3. Ví dụ tính tay

**Ví dụ 1: dùng định nghĩa.** Với $f(x) = x^2$ tại $x = 1$:

```math
\frac{(1+h)^2 - 1}{h} = \frac{2h + h^2}{h} = 2 + h \ \xrightarrow{h \to 0}\ 2
```

Thay $h = 1.5;\ 0.75;\ 0.2$ ta có đúng các độ dốc 3.5; 2.75; 2.2 ở hình đầu bài.

**Ví dụ 2: một nơ-ron.** Mô hình $a = \sigma(z)$, $z = wx + b$, mất mát $\ell = (a - y)^2$. Cho $x = 1$, $y = 1$, $w = 2$, $b = -2$.

1. Tính xuôi: $z = 2 \cdot 1 - 2 = 0$, $a = \sigma(0) = 0.5$, $\ell = (0.5 - 1)^2 = 0.25$.
2. Từng tốc độ: $\frac{d\ell}{da} = 2(a - y) = -1$; $\frac{da}{dz} = a(1-a) = 0.25$; $\frac{dz}{dw} = x = 1$.
3. Nhân lại: $\frac{d\ell}{dw} = -1 \cdot 0.25 \cdot 1 = -0.25$.

Đạo hàm âm nên tăng $w$ thì mất mát giảm. Hợp lý: ta đang muốn $a$ tiến lên 1.

## 4. Ứng dụng trong ML

- **Cập nhật tham số.** Quy tắc $w \leftarrow w - \eta \frac{d\ell}{dw}$, với $\eta$ là tốc độ học, đi ngược dấu của đạo hàm. Đây là gradient descent một biến.
- **Hồi quy logistic và mạng nơ-ron.** Mỗi lớp cần cả giá trị hàm kích hoạt lẫn đạo hàm. Với sigmoid, giá trị $a$ đã tính ở bước xuôi được dùng lại: $\sigma' = a(1-a)$.
- **Bão hoà.** Khi $\lvert z \rvert$ lớn, $\sigma'(z)$ gần 0, tham số gần như không được cập nhật. [Ngày 14](ngay-14-lan-truyen-nguoc.md) phân tích hiện tượng này qua nhiều lớp.
- **Accuracy không dùng làm hàm mất mát được.** Nó là hàm bậc thang theo tham số: đạo hàm bằng 0 ở hầu hết mọi nơi. Vì vậy ta huấn luyện bằng cross-entropy.

## 5. Code NumPy

```python
import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))
relu = lambda z: np.maximum(0, z)

funcs = {
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (relu, lambda z: (z > 0).astype(float)),
}
z = np.array([-2.0, -0.5, 0.5, 2.0])          # tránh z = 0 vì ReLU gãy ở đó
h = 1e-5
for name, (f, df) in funcs.items():
    num = (f(z + h) - f(z - h)) / (2 * h)
    print(f"{name:8s}", np.round(df(z), 4), "khớp:", np.allclose(df(z), num, atol=1e-8))

print("Sai số tại x = 1 của (sin x)'")
for h in [1e-1, 1e-5, 1e-8, 1e-13]:
    fwd = (np.sin(1 + h) - np.sin(1)) / h
    cen = (np.sin(1 + h) - np.sin(1 - h)) / (2 * h)
    e = [abs(v - np.cos(1)) for v in (fwd, cen)]
    for name, err in zip(["tiến", "trung tâm"], e):
        print(f"h={h:.0e} {name:10s} dưới 1e-5: {err < 1e-5!s:5s}  dưới 1e-9: {err < 1e-9}")
```

```text
sigmoid  [0.105 0.235 0.235 0.105] khớp: True
tanh     [0.0707 0.7864 0.7864 0.0707] khớp: True
relu     [0. 0. 1. 1.] khớp: True
Sai số tại x = 1 của (sin x)'
h=1e-01 tiến       dưới 1e-5: False  dưới 1e-9: False
h=1e-01 trung tâm  dưới 1e-5: False  dưới 1e-9: False
h=1e-05 tiến       dưới 1e-5: True   dưới 1e-9: False
h=1e-05 trung tâm  dưới 1e-5: True   dưới 1e-9: True
h=1e-08 tiến       dưới 1e-5: True   dưới 1e-9: False
h=1e-08 trung tâm  dưới 1e-5: True   dưới 1e-9: False
h=1e-13 tiến       dưới 1e-5: False  dưới 1e-9: False
h=1e-13 trung tâm  dưới 1e-5: False  dưới 1e-9: False
```

Chỉ sai phân trung tâm với $h = 10^{-5}$ đạt sai số dưới $10^{-9}$. Hai dòng cuối cho thấy $h = 10^{-13}$ tệ hơn $h = 10^{-5}$ rất nhiều: sai số không xuống nổi dưới $10^{-5}$. Ta in điều kiện đúng/sai vì ở vùng lỗi làm tròn, con số cụ thể có thể khác nhau giữa các máy.

## 6. Lỗi thường gặp

- **Nghĩ rằng liên tục thì khả vi.** Phản ví dụ: $\lvert x \rvert$ và ReLU tại 0.
- **Quên nhân đạo hàm bên trong.** $(e^{-x^2})' = -2x e^{-x^2}$, không phải $e^{-x^2}$.
- **Chọn $h$ càng nhỏ càng tốt.** Lỗi làm tròn sẽ nuốt mất kết quả.
- **Kiểm tra sai phân ngay tại điểm gãy.** Với ReLU tại 0, sai phân trung tâm cho 0.5, trong khi đạo hàm không tồn tại.
- **Tính $\sigma(z)$ với $z$ rất âm bằng công thức thẳng.** $e^{-z}$ bị tràn số. Khi $z \lt 0$ hãy dùng dạng tương đương $e^z/(1+e^z)$.

## 7. Bài tập

**Bài 1.** Dùng định nghĩa, tính đạo hàm của $f(x) = 1/x$ tại $x \neq 0$.

<details><summary>Lời giải</summary>

```math
\frac{1}{h}\left(\frac{1}{x+h} - \frac{1}{x}\right) = \frac{1}{h} \cdot \frac{-h}{x(x+h)} = \frac{-1}{x(x+h)} \to -\frac{1}{x^2}
```

</details>

**Bài 2.** Tính đạo hàm của $f(x) = x^2 e^{-3x}$ và tìm các điểm có $f'(x) = 0$.

<details><summary>Lời giải</summary>

Quy tắc tích và quy tắc chuỗi: $f'(x) = 2x e^{-3x} - 3x^2 e^{-3x} = x(2 - 3x)e^{-3x}$. Vì $e^{-3x} \gt 0$ nên $f'(x) = 0$ khi $x = 0$ hoặc $x = 2/3$.

</details>

**Bài 3.** Softplus là $s(z) = \log(1 + e^z)$. Chứng minh $s'(z) = \sigma(z)$.

<details><summary>Lời giải</summary>

Quy tắc chuỗi: $s'(z) = \frac{1}{1+e^z} \cdot e^z$. Chia cả tử và mẫu cho $e^z$ được $\frac{1}{e^{-z}+1} = \sigma(z)$. Vậy softplus là bản làm trơn của ReLU, và đạo hàm của nó là bản làm trơn của hàm bậc thang.

</details>

**Bài 4.** Tìm $a, b$ để hàm sau khả vi tại $x = 1$: $f(x) = x^2$ khi $x \le 1$, $f(x) = ax + b$ khi $x \gt 1$.

<details><summary>Lời giải</summary>

Trước hết phải liên tục: $1 = a + b$. Độ dốc hai phía phải bằng nhau: $2 = a$. Vậy $a = 2$, $b = -1$. Nửa phải chính là tiếp tuyến của $x^2$ tại 1. Huber loss được ghép theo đúng ý này.

</details>

**Bài 5.** Với một nơ-ron và cross-entropy $\ell = -y \log a - (1-y)\log(1-a)$, $a = \sigma(z)$, chứng minh $\frac{d\ell}{dz} = a - y$. So sánh với MSE khi mô hình sai nặng.

<details><summary>Lời giải</summary>

$\frac{d\ell}{da} = -\frac{y}{a} + \frac{1-y}{1-a} = \frac{a-y}{a(1-a)}$. Nhân với $\frac{da}{dz} = a(1-a)$ được $a - y$.

Khi $y = 1$ mà $a \approx 0$, cross-entropy cho đạo hàm khoảng $-1$. MSE cho $2(a-y)a(1-a) \approx 0$: sai nặng mà gần như không học được. Đây là lý do phân loại dùng cross-entropy.

</details>

**Bài 6.** Sai số tổng của sai phân trung tâm xấp xỉ $E(h) = \frac{M h^2}{6} + \frac{\varepsilon}{h}$ với $M, \varepsilon \gt 0$. Tìm $h$ tốt nhất khi $M = 1$, $\varepsilon = 10^{-16}$.

<details><summary>Lời giải</summary>

$E'(h) = \frac{Mh}{3} - \frac{\varepsilon}{h^2} = 0$ cho $h^3 = 3\varepsilon/M$, nên $h = (3 \cdot 10^{-16})^{1/3} \approx 6.7 \cdot 10^{-6}$. Vì $E''(h) = M/3 + 2\varepsilon/h^3 \gt 0$ nên đây là cực tiểu. Con số này khớp với đáy của đường cam trong hình log-log.

</details>

## 8. Tóm tắt

| Nội dung | Công thức |
|---|---|
| Đạo hàm | $f'(x) = \lim_{h \to 0} (f(x+h) - f(x))/h$ |
| Xấp xỉ tuyến tính | $f(x+h) \approx f(x) + f'(x)h$ |
| Quy tắc chuỗi | $(g(f(x)))' = g'(f(x)) f'(x)$ |
| Sigmoid | $\sigma' = \sigma(1-\sigma) \le 1/4$ |
| Tanh | $\tanh' = 1 - \tanh^2 \le 1$ |
| ReLU | 0 nếu $z \lt 0$, 1 nếu $z \gt 0$, không khả vi tại 0 |
| Sai phân trung tâm | $(f(x+h) - f(x-h))/(2h)$, chọn $h \approx 10^{-5}$ |

## 9. Đọc thêm

- MML, chương 5 (giải tích vector): [mml-book.github.io](https://mml-book.github.io/).
- 3Blue1Brown, chuỗi [Calculus](https://www.3blue1brown.com/topics/calculus): hình động về đạo hàm và quy tắc chuỗi.
- DL, chương 4 (tính toán số) và chương 6 (hàm kích hoạt): [deeplearningbook.org](https://www.deeplearningbook.org/).

---

Bài trước: [Ngày 07: SVD và PCA](../tuan-1-dai-so-tuyen-tinh/ngay-07-svd-pca.md) · Bài sau: [Ngày 09: Khai triển Taylor và cực trị một biến](ngay-09-chuoi-taylor-cuc-tri.md)
