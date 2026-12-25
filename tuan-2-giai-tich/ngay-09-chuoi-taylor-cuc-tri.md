# Ngày 09: Khai triển Taylor và cực trị một biến

> **Học xong bạn làm được:** xấp xỉ một hàm bằng đa thức và ước lượng sai số, phân loại điểm dừng, nhận biết hàm lồi, và giải thích vì sao một bước gradient làm mất mát giảm.
> **Cần học trước:** [ngày 08](ngay-08-ham-so-gioi-han-dao-ham.md).

## 1. Trực giác

Hàm mất mát của mô hình thật quá phức tạp để nhìn toàn cảnh. Tại điểm đang đứng, ta chỉ tính được vài con số: giá trị, đạo hàm, có thể thêm đạo hàm bậc hai. Khai triển Taylor biến vài con số đó thành một *bản đồ địa phương*.

- Bậc 0: biết độ cao tại chỗ đứng.
- Bậc 1: biết thêm độ dốc, vẽ được tiếp tuyến.
- Bậc 2: biết thêm độ cong, vẽ được parabol ôm sát đồ thị.

![Đa thức Taylor bậc 1, 3, 5, 7 của sin x quanh 0; bậc càng cao thì bám đồ thị sin x trên khoảng càng rộng](../figures/tuan-2/ngay-09-taylor-cac-bac.png)

Bản đồ chỉ đúng ở gần. Ra xa điểm khai triển, mọi đa thức trong hình đều chạy khỏi $\sin x$. Gradient descent cũng vậy: bước dài quá thì bản đồ hết đúng.

## 2. Khái niệm

### Công thức Taylor

Gọi $f^{(k)}$ là đạo hàm bậc $k$, tức lấy đạo hàm $k$ lần. Giả sử $f$ có đạo hàm đến bậc $n+1$ trên một khoảng mở chứa $a$ và $x$. Khi đó:

```math
f(x) = \sum_{k=0}^{n} \frac{f^{(k)}(a)}{k!}(x-a)^k + R_n(x), \qquad
R_n(x) = \frac{f^{(n+1)}(c)}{(n+1)!}(x-a)^{n+1}
```

trong đó $c$ là một điểm nào đó nằm giữa $a$ và $x$. $R_n$ là **phần dư Lagrange**. Ta thường không biết $c$, nhưng nếu biết $\lvert f^{(n+1)} \rvert \le M$ trên đoạn đang xét thì có ngay chặn sai số:

```math
\lvert R_n(x) \rvert \le \frac{M}{(n+1)!}\lvert x-a \rvert^{n+1}
```

**Vì sao có $k!$?** Lấy đạo hàm $k$ lần của $(x-a)^k$ được $k!$. Chia cho $k!$ để đa thức và $f$ có cùng đạo hàm bậc $k$ tại $a$.

Hai xấp xỉ dùng nhiều nhất, với $h = x - a$ nhỏ:

```math
f(a+h) \approx f(a) + f'(a)h, \qquad f(a+h) \approx f(a) + f'(a)h + \tfrac{1}{2} f''(a)h^2
```

Sai số lần lượt cỡ $h^2$ và $h^3$ (khi đạo hàm bậc kế tiếp bị chặn).

| Hàm | Khai triển quanh 0 | Chuỗi hội tụ về hàm khi |
|---|---|---|
| $e^x$ | $1 + x + x^2/2 + x^3/6 + \dots$ | mọi $x$ |
| $\sin x$ | $x - x^3/6 + x^5/120 - \dots$ | mọi $x$ |
| $\cos x$ | $1 - x^2/2 + x^4/24 - \dots$ | mọi $x$ |
| $\log(1+x)$ | $x - x^2/2 + x^3/3 - \dots$ | $-1 \lt x \le 1$ |
| $1/(1-x)$ | $1 + x + x^2 + \dots$ | $\lvert x \rvert \lt 1$ |

Cẩn thận: có đạo hàm mọi bậc chưa đủ để chuỗi Taylor vô hạn bằng hàm. Phải có thêm $R_n(x) \to 0$ khi $n \to \infty$.

**Áp dụng: sai số của sai phân trung tâm.** Khai triển $f(x+h)$ và $f(x-h)$ rồi trừ nhau, các số hạng bậc chẵn triệt tiêu:

```math
\frac{f(x+h) - f(x-h)}{2h} = f'(x) + \frac{h^2}{6}f'''(x) + \dots
```

Đó là lý do lỗi cắt cụt của nó cỡ $h^2$, như đã thấy ở ngày 08.

### Cực trị

$x^\ast$ là **cực tiểu địa phương** (local minimum) nếu $f(x^\ast) \le f(x)$ với mọi $x$ đủ gần $x^\ast$. Nó là **cực tiểu toàn cục** nếu bất đẳng thức đúng với mọi $x$ trong tập xác định. Điểm có $f'(x) = 0$ gọi là **điểm dừng** (stationary point).

**Điều kiện cần (bậc 1).** Nếu $x^\ast$ là cực trị địa phương, nằm *bên trong* tập xác định, và $f$ khả vi tại đó, thì $f'(x^\ast) = 0$.

*Lý do:* nếu $f'(x^\ast) \neq 0$ thì theo xấp xỉ bậc 1, đi một phía làm $f$ tăng, đi phía kia làm $f$ giảm.

**Điều kiện đủ (bậc 2).** Giả sử $f'(x^\ast) = 0$ và $f''(x^\ast)$ tồn tại.

- $f''(x^\ast) \gt 0$: cực tiểu địa phương.
- $f''(x^\ast) \lt 0$: cực đại địa phương.
- $f''(x^\ast) = 0$: **chưa kết luận được**, phải xét tiếp.

![Bốn đồ thị có đạo hàm bằng 0 tại gốc: x² cực tiểu, trừ x² cực đại, x⁴ cực tiểu dù đạo hàm bậc hai bằng 0, x³ không phải cực trị](../figures/tuan-2/ngay-09-dieu-kien-cuc-tri.png)

Hai hình bên phải giải thích trường hợp thứ ba: $x^4$ và $x^3$ đều có $f''(0) = 0$, nhưng một bên là cực tiểu, một bên không phải cực trị.

Cực trị còn có thể nằm ở **biên** hoặc ở **điểm không khả vi**. Ví dụ $\lvert x \rvert$ nhỏ nhất tại 0, nơi đạo hàm không tồn tại.

### Hàm lồi một biến

Hàm $f$ lồi (convex) trên một khoảng nếu dây cung nối hai điểm bất kỳ không bao giờ nằm dưới đồ thị:

```math
f(t x + (1-t) y) \le t f(x) + (1-t) f(y), \qquad \forall x, y,\ \forall t \in [0,1]
```

![Hàm lồi có dây cung nằm trên đồ thị; hàm không lồi có đoạn dây cung nằm dưới đồ thị](../figures/tuan-2/ngay-09-ham-loi.png)

- Nếu $f$ khả vi hai lần trên khoảng mở: $f$ lồi khi và chỉ khi $f''(x) \ge 0$ với mọi $x$.
- Nếu $f$ khả vi: $f$ lồi khi và chỉ khi đồ thị không nằm dưới tiếp tuyến nào, tức $f(y) \ge f(x) + f'(x)(y-x)$.

Từ ý thứ hai suy ra điều ta cần: **với hàm lồi khả vi, điểm dừng nào cũng là cực tiểu toàn cục**. Thay $f'(x) = 0$ vào là thấy $f(y) \ge f(x)$ với mọi $y$. Lưu ý hàm lồi có thể không có điểm dừng, như $e^x$.

### Vì sao bước gradient làm giảm hàm mất mát

Đi một bước $x_1 = x_0 - \eta f'(x_0)$ với tốc độ học $\eta \gt 0$. Theo Taylor bậc 1:

```math
f(x_1) \approx f(x_0) - \eta\, f'(x_0)^2
```

Số hạng trừ đi luôn không âm, nên $f$ giảm khi $\eta$ đủ nhỏ và $f'(x_0) \neq 0$. "Đủ nhỏ" là bao nhiêu? Giả sử $\lvert f''(x) \rvert \le L$ ở mọi nơi. Phần dư Lagrange bậc 2 cho chặn trên chắc chắn:

```math
f(x_1) \le f(x_0) - \eta\left(1 - \frac{L\eta}{2}\right) f'(x_0)^2
```

Vậy khi $f'(x_0) \neq 0$, $f$ **chắc chắn giảm nếu $0 \lt \eta \lt 2/L$**, và chặn trên thấp nhất khi $\eta = 1/L$. Đây là điều kiện đủ: bước dài hơn có thể vẫn giảm, nhưng không còn bảo đảm.

![Trái: parabol chặn trên tiếp xúc với hàm tại điểm đang đứng, đáy của nó cho điểm mới thấp hơn. Phải: giá trị sau một bước theo tốc độ học, mức bảo đảm kết thúc tại 2/L](../figures/tuan-2/ngay-09-buoc-gradient.png)

### Phương pháp Newton

Thay vì chỉ dùng độ dốc, Newton dựng parabol Taylor bậc 2 rồi nhảy thẳng tới đỉnh của nó. Đặt đạo hàm của $f(x_k) + f'(x_k)h + \frac12 f''(x_k)h^2$ theo $h$ bằng 0:

```math
x_{k+1} = x_k - \frac{f'(x_k)}{f''(x_k)}
```

- Đây là gradient descent với tốc độ học tự chỉnh $1/f''(x_k)$.
- Gần cực tiểu có $f'' \gt 0$ và $f$ đủ trơn, sai số hội tụ bậc hai: số chữ số đúng tăng gần gấp đôi mỗi bước.
- Xuất phát xa có thể phân kỳ. Nếu $f''(x_k) \lt 0$, Newton chạy về phía *cực đại*.

## 3. Ví dụ tính tay

**Ví dụ 1: tính $e^{0.1}$ không cần máy.** Taylor bậc 2 quanh 0: $1 + 0.1 + 0.005 = 1.105$. Trên đoạn $[0;\ 0.1]$ đạo hàm bậc 3 là $e^c \le e^{0.1} \lt 1.2$, nên sai số không quá $1.2 \cdot 0.001/6 = 0.0002$. Giá trị thật là 1.10517.

**Ví dụ 2: phân loại điểm dừng.** $f(x) = x^3 - 3x$.

1. $f'(x) = 3x^2 - 3 = 0$ cho $x = \pm 1$.
2. $f''(x) = 6x$. Tại $x = 1$: $f'' = 6 \gt 0$, cực tiểu địa phương, $f(1) = -2$.
3. Tại $x = -1$: $f'' = -6 \lt 0$, cực đại địa phương, $f(-1) = 2$.
4. Không điểm nào là cực trị toàn cục, vì $f \to \pm\infty$ khi $x \to \pm\infty$.

**Ví dụ 3: một bước gradient.** $f(x) = x^2$, $x_0 = 3$, $\eta = 0.1$. Ta có $f'(3) = 6$, $x_1 = 3 - 0.6 = 2.4$, $f(x_1) = 5.76$. Công thức chặn với $L = 2$ cho $9 - 0.1 \cdot (1 - 0.1) \cdot 36 = 5.76$. Bằng đúng, vì $x^2$ có độ cong không đổi. Với $\eta = 1 = 2/L$ thì $x_1 = -3$: nhảy qua lại, không giảm.

## 4. Ứng dụng trong ML

- **Chọn tốc độ học.** Ngưỡng $2/L$ giải thích vì sao mất mát bỗng tăng vọt khi learning rate quá lớn: nơi cong nhiều thì $L$ lớn, bước an toàn phải ngắn.
- **Hồi quy logistic là bài toán lồi.** Mất mát của mẫu có $y=1$ là $\log(1+e^{-z})$, đạo hàm bậc hai là $\sigma(z)(1-\sigma(z)) \gt 0$. Không có cực tiểu địa phương xấu. Mạng nơ-ron nhiều lớp thì nói chung không lồi.
- **Phương pháp bậc hai.** XGBoost dùng Taylor bậc 2 của hàm mất mát để tính giá trị lá. Newton nhiều biến dùng Hessian, xem [ngày 12](ngay-12-jacobian-hessian.md).
- **Xấp xỉ trong code số.** Với $x$ rất nhỏ, $\log(1+x)$ tính thẳng sẽ mất chữ số; `np.log1p` tránh được lỗi này.

## 5. Code NumPy

```python
import numpy as np

# 1. Newton cho f(x) = x - log x, cực tiểu tại x = 1
df = lambda x: 1 - 1 / x
d2f = lambda x: 1 / x**2
x = 0.5
print("Newton: ", end="")
for _ in range(5):
    x = x - df(x) / d2f(x)
    print(f"{abs(x - 1):.1e}", end="  ")

# 2. Gradient descent trên cùng hàm, eta = 0.2
x = 0.5
print("\nGD:     ", end="")
for _ in range(5):
    x = x - 0.2 * df(x)
    print(f"{abs(x - 1):.1e}", end="  ")

# 3. Ngưỡng 2/L với f(x) = x^2, L = 2 nên ngưỡng là 1
print()
for eta in [0.1, 0.5, 0.9, 1.0, 1.1]:
    x = 3.0
    for _ in range(20):
        x -= eta * 2 * x
    print(f"eta={eta}: |x| sau 20 bước = {abs(x):.2e}")
```

```text
Newton: 2.5e-01  6.2e-02  3.9e-03  1.5e-05  2.3e-10  
GD:     3.0e-01  2.1e-01  1.6e-01  1.2e-01  9.4e-02  
eta=0.1: |x| sau 20 bước = 3.46e-02
eta=0.5: |x| sau 20 bước = 0.00e+00
eta=0.9: |x| sau 20 bước = 3.46e-02
eta=1.0: |x| sau 20 bước = 3.00e+00
eta=1.1: |x| sau 20 bước = 1.15e+02
```

Sai số Newton được bình phương sau mỗi bước. Với gradient descent, $\eta = 0.5 = 1/L$ tới đích ngay, $\eta = 1$ dao động mãi, $\eta = 1.1$ phân kỳ.

## 6. Lỗi thường gặp

- **Coi $f'(x) = 0$ là đã có cực trị.** Đó chỉ là điều kiện cần. Phản ví dụ: $x^3$ tại 0.
- **Kết luận từ $f''(x) = 0$.** Không kết luận được gì. Hãy xét dấu của $f'$ ở hai phía.
- **Quên biên và điểm gãy.** Trên $[0, 1]$, hàm $f(x) = x$ nhỏ nhất tại 0 dù $f'(0) = 1$.
- **Dùng Taylor ở xa điểm khai triển.** Chuỗi của $\log(1+x)$ phân kỳ khi $x \gt 1$.
- **Tin Newton luôn hội tụ.** Nó cần điểm xuất phát đủ gần và $f'' \gt 0$ (bài 4 cho ví dụ hỏng).

## 7. Bài tập

**Bài 1.** Viết Taylor bậc 2 của $\sqrt{x}$ quanh $a = 4$ và tính xấp xỉ $\sqrt{4.1}$.

<details><summary>Lời giải</summary>

$f(4) = 2$; $f'(x) = \frac{1}{2\sqrt{x}}$ nên $f'(4) = 1/4$; $f''(x) = -\frac14 x^{-3/2}$ nên $f''(4) = -1/32$. Với $h = 0.1$: $2 + 0.025 - \frac{1}{64} \cdot 0.01 = 2.02484375$. Giá trị thật 2.0248457.

</details>

**Bài 2.** Tìm và phân loại điểm dừng của $f(x) = x^4 - 2x^2$. Đâu là cực tiểu toàn cục?

<details><summary>Lời giải</summary>

$f' = 4x^3 - 4x = 4x(x-1)(x+1)$, điểm dừng $0, \pm 1$. $f'' = 12x^2 - 4$: tại 0 bằng $-4$, cực đại địa phương; tại $\pm 1$ bằng 8, cực tiểu với $f = -1$. Vì $f(x) = (x^2-1)^2 - 1 \ge -1$ nên cả hai điểm $\pm 1$ đều là cực tiểu toàn cục.

</details>

**Bài 3.** Chứng minh $\ell(z) = \log(1 + e^{-z})$ lồi và tìm $L$ nhỏ nhất sao cho $\ell''(z) \le L$ với mọi $z$.

<details><summary>Lời giải</summary>

$\ell'(z) = \frac{-e^{-z}}{1+e^{-z}} = \sigma(z) - 1$. $\ell''(z) = \sigma(z)(1-\sigma(z)) \gt 0$ nên $\ell$ lồi. Giá trị lớn nhất là $1/4$ tại $z = 0$, vậy $L = 1/4$. Theo biến $z$, mọi $0 \lt \eta \lt 8$ đều bảo đảm giảm.

</details>

**Bài 4.** Với $f(x) = x - \log x$, chứng minh bước Newton là $x_{k+1} = 2x_k - x_k^2$ và sai số $e_k = 1 - x_k$ thoả $e_{k+1} = e_k^2$. Điều gì xảy ra khi $x_0 = 2.5$?

<details><summary>Lời giải</summary>

$x - \frac{1 - 1/x}{1/x^2} = x - (x^2 - x) = 2x - x^2$. Khi đó $1 - 2x + x^2 = (1-x)^2$, tức $e_{k+1} = e_k^2$. Newton hội tụ khi $\lvert e_0 \rvert \lt 1$, tức $0 \lt x_0 \lt 2$. Với $x_0 = 2.5$: $x_1 = 5 - 6.25 = -1.25$, rơi ra ngoài tập xác định của $\log$, thuật toán hỏng.

</details>

**Bài 5.** Dùng tiếp tuyến của $\log x$ tại 1, chứng minh $\log x \le x - 1$ với mọi $x \gt 0$.

<details><summary>Lời giải</summary>

Đặt $g(x) = x - 1 - \log x$. $g''(x) = 1/x^2 \gt 0$ nên $g$ lồi trên $(0, \infty)$. $g'(x) = 1 - 1/x = 0$ tại $x = 1$, nên 1 là cực tiểu toàn cục, $g(1) = 0$. Vậy $g(x) \ge 0$. Bất đẳng thức này sẽ được dùng để chứng minh KL divergence không âm ở ngày 21.

</details>

## 8. Tóm tắt

| Nội dung | Công thức hoặc kết luận |
|---|---|
| Taylor bậc 2 | $f(a+h) \approx f(a) + f'(a)h + \frac12 f''(a)h^2$ |
| Chặn phần dư | $\lvert R_n \rvert \le M \lvert h \rvert^{n+1}/(n+1)!$ |
| Điều kiện cần | cực trị trong miền và khả vi thì $f' = 0$ |
| Điều kiện đủ | $f' = 0$, $f'' \gt 0$: cực tiểu; $f'' \lt 0$: cực đại; $f'' = 0$: chưa rõ |
| Lồi | $f'' \ge 0$ trên cả khoảng; điểm dừng là cực tiểu toàn cục |
| Bước gradient | giảm chắc chắn khi $0 \lt \eta \lt 2/L$ |
| Newton | $x \leftarrow x - f'(x)/f''(x)$ |

## 9. Đọc thêm

- MML, chương 5 (chuỗi Taylor) và chương 7 (tối ưu, hàm lồi): [mml-book.github.io](https://mml-book.github.io/).
- 3Blue1Brown, chuỗi [Calculus](https://www.3blue1brown.com/topics/calculus): video về chuỗi Taylor.
- CVX, phần hàm lồi: [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), đọc trước nếu muốn chuẩn bị cho ngày 27.

---

Bài trước: [Ngày 08: Hàm số, giới hạn, liên tục và đạo hàm](ngay-08-ham-so-gioi-han-dao-ham.md) · Bài sau: [Ngày 10: Tích phân và ứng dụng](ngay-10-tich-phan.md)
