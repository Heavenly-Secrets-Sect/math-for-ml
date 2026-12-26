# Ngày 27: Tối ưu lồi và gradient descent

> **Học xong bài này bạn sẽ:** nhận ra một hàm lồi, biết learning rate tối đa đến từ đâu, và giải thích được vì sao chuẩn hoá đặc trưng làm gradient descent nhanh hẳn lên.
>
> **Cần học trước:** ngày 6 (trị riêng), ngày 9 và 12 (Taylor, Hessian), ngày 11 (gradient).

## 1. Trực giác

Huấn luyện mô hình là đi xuống đáy một mặt cong trong sương mù: bạn chỉ biết độ dốc ngay dưới chân. **Gradient descent** (GD) lặp lại một việc duy nhất, bước ngược hướng gradient:

```math
\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\,\nabla f(\mathbf{w}_k)
```

Mọi khó khăn nằm ở $\eta$, độ dài bước (learning rate).

![GD trên parabol với bốn learning rate: 0.1 đi chậm, 1 tới đích ngay, 1.8 dao động rồi hội tụ, 2.1 văng ra xa](../figures/tuan-4/ngay-27-learning-rate.png)

Bài này trả lời ba câu: khi nào đi xuống dốc chắc chắn tới đáy (tính lồi), bước dài tối đa bao nhiêu (độ trơn), và mất bao nhiêu bước (số điều kiện).

## 2. Khái niệm

### 2.1. Tập lồi và hàm lồi

Tập $C$ là **lồi** nếu đoạn thẳng nối hai điểm bất kỳ của $C$ nằm trọn trong $C$. Hàm $f$ trên tập lồi là **lồi** nếu dây cung không bao giờ nằm dưới đồ thị:

```math
f\big(\theta\mathbf{x} + (1-\theta)\mathbf{y}\big) \le \theta f(\mathbf{x}) + (1-\theta)f(\mathbf{y}), \qquad 0 \le \theta \le 1
```

![Tập lồi và không lồi, hàm lồi có dây cung nằm trên đồ thị, hàm không lồi có dây cung nằm dưới](../figures/tuan-4/ngay-27-tap-loi-ham-loi.png)

Hai cách kiểm tra tương đương khi $f$ đủ trơn:

- **Bậc nhất:** $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$ với mọi $\mathbf{x}, \mathbf{y}$. Đồ thị nằm trên mọi tiếp tuyến.
- **Bậc hai:** Hessian nửa xác định dương ở mọi điểm. Với hàm một biến: $f'' \ge 0$.

**Vì sao tính lồi quý.** Nếu $f$ lồi, khả vi và $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, thay vào điều kiện bậc nhất được $f(\mathbf{y}) \ge f(\mathbf{x}^\star)$ với mọi $\mathbf{y}$. Điểm dừng nào cũng là cực tiểu **toàn cục**.

Phép giữ tính lồi: cộng với hệ số không âm, lấy max, hợp với hàm affine $f(\mathbf{A}\mathbf{x} + \mathbf{b})$. Nhờ đó MSE của hồi quy tuyến tính, cross-entropy của hồi quy logistic, hinge loss, chuẩn L1 và L2 đều lồi theo trọng số. Mất mát của mạng nơ-ron có lớp ẩn nói chung không lồi.

### 2.2. L-smooth và lồi mạnh

$f$ là **L-smooth** nếu gradient không đổi quá nhanh: $\lVert\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\rVert \le L\lVert\mathbf{x} - \mathbf{y}\rVert$. $f$ là **μ-lồi mạnh** ($\mu \gt 0$) nếu $f(\mathbf{x}) - \frac{\mu}{2}\lVert\mathbf{x}\rVert^2$ vẫn lồi. Với $f$ lồi và khả vi hai lần, hai điều kiện nói rằng mọi trị riêng của Hessian nằm trong $[\mu, L]$. (Ở bài này $L$ là hằng số trơn, không phải hàm mất mát.)

Hệ quả là $f$ bị kẹp giữa hai parabol:

```math
\frac{\mu}{2}\lVert\mathbf{y} - \mathbf{x}\rVert^2 \;\le\; f(\mathbf{y}) - f(\mathbf{x}) - \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) \;\le\; \frac{L}{2}\lVert\mathbf{y} - \mathbf{x}\rVert^2
```

![Hàm f nằm giữa parabol cận trên L bằng 0.6 và cận dưới mu bằng 0.1, bước 1 trên L đi tới đáy cận trên](../figures/tuan-4/ngay-27-l-smooth.png)

### 2.3. Learning rate tối đa: vì sao là 2/L

Thay $\mathbf{y} = \mathbf{x} - \eta\nabla f(\mathbf{x})$ vào cận trên:

```math
f(\mathbf{x} - \eta\nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta\Big(1 - \frac{\eta L}{2}\Big)\lVert\nabla f(\mathbf{x})\rVert^2
```

Khi $0 \lt \eta \lt 2/L$, ngoặc tròn dương nên **mỗi bước chắc chắn giảm** $f$ (trừ khi đã ở điểm dừng). Chứng minh này không cần $f$ lồi. Mức giảm được bảo đảm lớn nhất tại $\eta = 1/L$, bằng $\frac{1}{2L}\lVert\nabla f\rVert^2$.

Với hàm bậc hai $f = \frac{1}{2}\mathbf{w}^\top\mathbf{Q}\mathbf{w}$, thành phần theo vector riêng ứng với trị riêng $\lambda_i \gt 0$ bị nhân $(1 - \eta\lambda_i)$ mỗi bước. Nó co lại đúng khi $0 \lt \eta \lt 2/\lambda_i$. Vậy mọi thành phần co lại khi và chỉ khi $\eta \lt 2/\lambda_{\max} = 2/L$.

### 2.4. Tốc độ hội tụ

Gọi $f^\star$ là giá trị nhỏ nhất, đạt tại $\mathbf{w}^\star$, dùng $\eta = 1/L$ cho mọi dòng:

| Giả thiết về $f$ (L-smooth) | Bảo đảm sau $k$ bước | Tên gọi |
|---|---|---|
| Không lồi, bị chặn dưới bởi $f_{\inf}$ | $\min_{i \lt k}\lVert\nabla f(\mathbf{w}_ i)\rVert^2 \le \frac{2L(f(\mathbf{w}_ 0) - f_{\inf})}{k}$ | chỉ tới gần điểm dừng |
| Lồi | $f(\mathbf{w}_ k) - f^\star \le \frac{L\lVert\mathbf{w}_ 0 - \mathbf{w}^\star\rVert^2}{2k}$ | dưới tuyến tính, $O(1/k)$ |
| μ-lồi mạnh | $f(\mathbf{w}_ k) - f^\star \le \big(1 - \frac{\mu}{L}\big)^k(f(\mathbf{w}_ 0) - f^\star)$ | **tuyến tính** (giảm theo cấp số nhân) |

Muốn thêm một chữ số thập phân chính xác: tốc độ $1/k$ cần gấp 10 lần số bước, tốc độ tuyến tính chỉ cần thêm một số bước cố định.

![Hai đường hội tụ của GD trên trục log và trục thường: 1/k và tuyến tính cùng các cận lý thuyết](../figures/tuan-4/ngay-27-toc-do-hoi-tu.png)

### 2.5. Số điều kiện và zig-zag

**Số điều kiện** $\kappa = L/\mu \ge 1$. $\kappa$ lớn nghĩa là mặt mất mát dốc đứng ở hướng này, gần phẳng ở hướng kia. Learning rate bị hướng dốc giới hạn, nên hướng thoải bò rất chậm. Trong khi đó, nếu $\eta \gt 1/L$ thì hướng dốc nhảy qua nhảy lại.

![GD trên hai hàm bậc hai: số điều kiện 1.5 cần 3 bước, số điều kiện 20 đi zig-zag 47 bước](../figures/tuan-4/ngay-27-zigzag.png)

Với hàm bậc hai, learning rate cố định tốt nhất là $\eta = 2/(L + \mu)$, và mỗi bước khoảng cách tới đích nhân với tối đa $\frac{\kappa - 1}{\kappa + 1}$.

## 3. Ví dụ tính tay

$f(w_1, w_2) = \frac{1}{2}(w_1^2 + 10w_2^2)$, xuất phát tại $(10, 1)$.

1. Gradient $(w_1, 10w_2)$, Hessian $\mathrm{diag}(1, 10)$. Vậy $\mu = 1$, $L = 10$, $\kappa = 10$.
2. Learning rate phải nhỏ hơn $2/L = 0.2$.
3. Chọn $\eta = 2/(L + \mu) = 2/11$. Hệ số nhân: $1 - \frac{2}{11} = \frac{9}{11}$ cho $w_1$, và $1 - \frac{20}{11} = -\frac{9}{11}$ cho $w_2$.
4. Bước 1: $(8.182, -0.818)$. Bước 2: $(6.694, 0.669)$. $w_2$ đổi dấu liên tục, đó là zig-zag.
5. Chọn $\eta = 1/L = 0.1$: hệ số $0.9$ và $0$. Bước 1: $(9, 0)$, hết zig-zag nhưng $w_1$ co chậm hơn.
6. Chọn $\eta = 0.21$: $w_2$ nhân với $1 - 2.1 = -1.1$ mỗi bước, phân kỳ.

## 4. Ứng dụng trong ML

**Chuẩn hoá đặc trưng.** Với mất mát MSE $\frac{1}{n}\lVert\mathbf{y} - \mathbf{X}\mathbf{w}\rVert^2$, Hessian là $\frac{2}{n}\mathbf{X}^\top\mathbf{X}$. Đặc trưng "diện tích" cỡ 100 bên cạnh "số phòng" cỡ 3 cho hai trị riêng chênh nhau hàng trăm đến hàng nghìn lần. Đưa mọi đặc trưng về trung bình 0, độ lệch chuẩn 1 kéo $\kappa$ xuống. Nếu các đặc trưng tương quan mạnh thì $\kappa$ vẫn có thể lớn sau khi chuẩn hoá.

**Hồi quy logistic.** Hessian của cross-entropy trung bình là $\frac{1}{n}\mathbf{X}^\top\mathbf{S}\mathbf{X}$, và $\hat{p}(1-\hat{p}) \le \frac{1}{4}$. Vậy có thể lấy $L = \frac{1}{4n}\lambda_{\max}(\mathbf{X}^\top\mathbf{X})$.

**L2 regularization.** Thêm $\frac{\lambda}{2}\lVert\mathbf{w}\rVert^2$ cộng $\lambda$ vào mọi trị riêng. Hàm lồi trở thành lồi mạnh, số điều kiện giảm còn tối đa $(L + \lambda)/(\mu + \lambda)$.

**Mạng nơ-ron.** Không lồi và $L$ thay đổi theo vị trí, nên không tính trước được $2/L$. Quy tắc thực hành vẫn theo cùng logic: mất mát tăng vọt hoặc ra NaN thì giảm $\eta$; mất mát giảm đều nhưng rất chậm thì thử tăng $\eta$.

## 5. Code NumPy

```python
import numpy as np

rng = np.random.default_rng(0)
n = 200
dien_tich = rng.normal(80, 25, n)                   # mét vuông
so_phong = rng.normal(3, 1, n)
gia = 0.05 * dien_tich + 0.4 * so_phong + rng.normal(0, 0.3, n)

def so_buoc(X, y, toi_da=100_000, eps=1e-6):
    X, y = X - X.mean(axis=0), y - y.mean()         # bỏ hệ số chặn
    H = 2 / n * X.T @ X
    mu, L = np.linalg.eigvalsh(H)[[0, -1]]
    w_sao = np.linalg.solve(X.T @ X, X.T @ y)
    f = lambda w: np.mean((y - X @ w) ** 2)
    w, dau = np.zeros(2), f(np.zeros(2)) - f(w_sao)
    for k in range(1, toi_da + 1):
        w = w - 1 / L * H @ (w - w_sao)             # H(w - w*) chính là gradient
        if f(w) - f(w_sao) < eps * dau:
            break
    return L / mu, k

X = np.c_[dien_tich, so_phong]
for ten, D in [("thô", X), ("chuẩn hoá", X / X.std(axis=0))]:
    kappa, k = so_buoc(D, gia)
    print(f"{ten:9s}: số điều kiện = {kappa:7.1f}, số bước = {k}")
```

```text
thô      : số điều kiện =   551.6, số bước = 3209
chuẩn hoá: số điều kiện =     1.1, số bước = 4
```

Ngưỡng $2/L$ kiểm chứng trực tiếp trên ví dụ tính tay:

```python
import numpy as np

h = np.array([1.0, 10.0])                           # Hessian đường chéo, L = 10
for eta in (0.05, 0.1, 2 / 11, 0.199, 0.201):
    w = np.array([10.0, 1.0])
    for _ in range(1000):
        w = w - eta * h * w
    f = 0.5 * np.sum(h * w**2)
    print(f"eta = {eta:.3f}  f sau 1000 bước = {f:.1e}")
```

```text
eta = 0.050  f sau 1000 bước = 1.4e-43
eta = 0.100  f sau 1000 bước = 1.5e-90
eta = 0.182  f sau 1000 bước = 2.8e-173
eta = 0.199  f sau 1000 bước = 9.3e-09
eta = 0.201  f sau 1000 bước = 2.2e+09
```

Ngay sát ngưỡng, 0.199 hội tụ còn 0.201 phân kỳ.

## 6. Lỗi thường gặp

- **"Gradient bằng 0 nên đã tới cực tiểu."** Chỉ đúng với hàm lồi. Hàm không lồi còn có cực đại và điểm yên ngựa.
- **"Hàm lồi thì luôn có cực tiểu."** $e^{-x}$ lồi nhưng không đạt giá trị nhỏ nhất. Lồi mạnh (và liên tục trên toàn không gian) mới bảo đảm có đúng một cực tiểu.
- **Hiểu "hội tụ tuyến tính" là chậm.** Tên gọi này chỉ đường thẳng trên trục log của sai số, tức sai số giảm theo cấp số nhân.
- **Coi $\eta \lt 2/L$ là learning rate tốt nhất.** Đó là ngưỡng an toàn, không phải lời khuyên. Sát ngưỡng thì dao động mạnh.
- **Dùng thống kê chuẩn hoá của tập test.** Phải dùng trung bình và độ lệch chuẩn của tập train cho mọi tập.

## 7. Bài tập

**Bài 1.** Hàm nào lồi trên miền ghi kèm: $x^4$ trên $\mathbb{R}$; $-\log x$ trên $x \gt 0$; $\sin x$ trên $\mathbb{R}$; $\max(0, 1 - x)$ trên $\mathbb{R}$; $x^3$ trên $\mathbb{R}$?

<details><summary>Lời giải</summary>

$x^4$: $f'' = 12x^2 \ge 0$, lồi. $-\log x$: $f'' = 1/x^2 \gt 0$, lồi. $\sin x$: không lồi, $f''$ đổi dấu. $\max(0, 1-x)$: max của hai hàm affine, lồi dù không khả vi tại 1. $x^3$: $f'' = 6x$ âm khi $x \lt 0$, không lồi trên $\mathbb{R}$.

</details>

**Bài 2.** $f(w) = 3w^2 - 12w$. Tìm $L$, khoảng learning rate hội tụ, và learning rate tới đích trong một bước.

<details><summary>Lời giải</summary>

$f'' = 6$ nên $L = 6$, cần $0 \lt \eta \lt 1/3$. Với $\eta = 1/6$: $w - \frac{1}{6}(6w - 12) = 2$ từ mọi điểm xuất phát, và $w^\star = 2$.

</details>

**Bài 3.** Hàm bậc hai có trị riêng Hessian 2 và 50. Tính $\kappa$, ngưỡng learning rate, learning rate cố định tốt nhất, và số bước để khoảng cách tới đích giảm 1000 lần.

<details><summary>Lời giải</summary>

$\kappa = 25$. Ngưỡng $2/50 = 0.04$. Tốt nhất $2/52 \approx 0.0385$. Hệ số co $24/26 \approx 0.923$. Cần $k \ge \ln 1000/\ln(26/24) \approx 86.3$, tức 87 bước.

</details>

**Bài 4.** Chứng minh: với hàm lồi (không cần khả vi), mọi cực tiểu địa phương đều là cực tiểu toàn cục.

<details><summary>Lời giải</summary>

Giả sử $\mathbf{x}$ là cực tiểu địa phương nhưng có $\mathbf{y}$ với $f(\mathbf{y}) \lt f(\mathbf{x})$. Với $\theta \in (0, 1]$, điểm $\mathbf{z} = (1-\theta)\mathbf{x} + \theta\mathbf{y}$ thoả $f(\mathbf{z}) \le (1-\theta)f(\mathbf{x}) + \theta f(\mathbf{y}) \lt f(\mathbf{x})$. Cho $\theta \to 0$ thì $\mathbf{z}$ gần $\mathbf{x}$ tuỳ ý mà vẫn thấp hơn, mâu thuẫn.

</details>

**Bài 5.** Vì sao hồi quy logistic không regularization trên dữ liệu tách được tuyến tính không có nghiệm tối ưu hữu hạn, dù mất mát lồi?

<details><summary>Lời giải</summary>

Nếu $\mathbf{w}$ phân đúng mọi điểm thì mọi lề $y_i\mathbf{w}^\top\mathbf{x}_ i$ (nhãn ±1) đều dương. Nhân $\mathbf{w}$ với $c \gt 1$ làm mọi lề lớn hơn và mất mát nhỏ hơn. Mất mát tiến về 0 khi $c \to \infty$ nhưng không bao giờ đạt. Hàm lồi mà không lồi mạnh thì chuyện này có thể xảy ra; thêm L2 là đủ để sửa.

</details>

**Bài 6.** Với $L = 1$, $\lVert\mathbf{w}_ 0 - \mathbf{w}^\star\rVert = 1$, $f(\mathbf{w}_ 0) - f^\star = 0.5$, cận lý thuyết đòi hỏi bao nhiêu bước để sai số không quá $10^{-6}$: khi chỉ lồi, và khi lồi mạnh với $\kappa = 100$?

<details><summary>Lời giải</summary>

Chỉ lồi: $1/(2k) \le 10^{-6}$ cho $k \ge 500000$. Lồi mạnh: $0.5 \times 0.99^k \le 10^{-6}$ cho $k \ge \ln(5 \times 10^5)/(-\ln 0.99) \approx 1305.7$, tức 1306 bước.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Ý nghĩa |
|---|---|---|
| Lồi | Hessian nửa xác định dương | Điểm dừng là cực tiểu toàn cục |
| L-smooth, μ-lồi mạnh | trị riêng Hessian trong $[\mu, L]$ | Độ cong bị chặn hai phía |
| Ngưỡng learning rate | $0 \lt \eta \lt 2/L$ | Mỗi bước chắc chắn giảm |
| Lồi, $\eta = 1/L$ | $O(1/k)$ | Chậm |
| Lồi mạnh, $\eta = 1/L$ | $(1 - \mu/L)^k$ | Nhanh, tuyến tính |
| Số điều kiện | $\kappa = L/\mu$ | Lớn thì zig-zag; chuẩn hoá giúp giảm |

## 9. Đọc thêm

- **CVX**: Boyd, Vandenberghe, [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), phần tập lồi, hàm lồi và phương pháp gradient.
- **MML**: [Mathematics for Machine Learning](https://mml-book.github.io/), chương 7 về tối ưu.
- **Goh17**: Goh, [Why Momentum Really Works](https://distill.pub/2017/momentum/), phần đầu phân tích GD trên hàm bậc hai.
- Học tiếp ở phụ lục: [Lasso và tối ưu không trơn](../phu-luc/lasso-duoi-gradient.md).

---

Bài trước: [Ngày 26: Hồi quy dưới góc nhìn thống kê](ngay-26-hoi-quy-goc-nhin-thong-ke.md) · [Trang tuần 4](README.md) · Bài sau: [Ngày 28: SGD, momentum, Adam và ràng buộc](ngay-28-sgd-momentum-adam-rang-buoc.md)
