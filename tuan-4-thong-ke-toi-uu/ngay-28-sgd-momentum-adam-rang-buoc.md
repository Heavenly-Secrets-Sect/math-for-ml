# Ngày 28: SGD, momentum, Adam và tối ưu có ràng buộc

> **Học xong bài này bạn sẽ:** viết được SGD, momentum, RMSProp, Adam từ công thức, phân biệt được L2 với weight decay, và giải được bài toán có ràng buộc bằng Lagrange và KKT.
>
> **Cần học trước:** ngày 11 (gradient vuông góc với đường mức), ngày 20 (phương sai của trung bình), ngày 27 (gradient descent).

## 1. Trực giác

GD của ngày 27 có hai điểm yếu. Một: mỗi bước phải đi qua toàn bộ dữ liệu. Hai: nó bò zig-zag trong thung lũng hẹp. Các optimizer hiện đại sửa từng điểm một:

```mermaid
flowchart LR
  GD["GD<br/>gradient toàn bộ dữ liệu"]:::g -- "lấy mini-batch" --> SGD["SGD"]:::s
  SGD -- "cộng dồn hướng đi" --> MOM["Momentum"]:::m
  SGD -- "chia theo độ lớn<br/>gradient từng toạ độ" --> RMS["RMSProp"]:::r
  MOM --> ADAM["Adam<br/>+ hiệu chỉnh lệch"]:::a
  RMS --> ADAM
  ADAM -- "tách weight decay<br/>khỏi gradient" --> AW["AdamW"]:::a
  classDef g fill:#f3f3f3,color:#191919,stroke:#9a9a9a
  classDef s fill:#257de0,color:#ffffff,stroke:#0d3f7a
  classDef m fill:#f47230,color:#191919,stroke:#b8480f
  classDef r fill:#00b894,color:#191919,stroke:#00705a
  classDef a fill:#6a4ce2,color:#ffffff,stroke:#3f2a96
```

![Quỹ đạo của GD, momentum và Adam trên thung lũng hẹp, cùng đường giá trị mất mát theo số bước](../figures/tuan-4/ngay-28-so-sanh-optimizer.png)

GD (xanh) nảy giữa hai vách. Momentum (cam) lấy đà theo trục thoải. Adam (tím) chia lại tỉ lệ từng trục nên những bước đầu đi gần như chéo thẳng, sau đó vượt quá đáy rồi lượn lại. Trên bài toán này với các learning rate này momentum thắng; bài toán khác thứ hạng có thể khác.

Nửa sau của bài là câu hỏi khác: tối ưu khi nghiệm bị **ràng buộc** trong một miền.

## 2. Khái niệm

### 2.1. SGD

Mất mát là trung bình trên $n$ mẫu: $f(\mathbf{w}) = \frac{1}{n}\sum_i \ell_i(\mathbf{w})$. Rút ngẫu nhiên đều một mini-batch $\mathcal{B}$ gồm $b$ mẫu và dùng

```math
\mathbf{g}_t = \frac{1}{b}\sum_{i \in \mathcal{B}} \nabla \ell_i(\mathbf{w}_t), \qquad \mathbf{w}_{t+1} = \mathbf{w}_t - \eta_t\,\mathbf{g}_t
```

Tại $\mathbf{w}_ t$ cố định, $\mathbb{E}[\mathbf{g}_ t] = \nabla f(\mathbf{w}_ t)$: gradient mini-batch **không chệch**. Rút có hoàn lại thì hiệp phương sai của nó giảm theo $1/b$. Batch gấp 4 thì độ lệch chuẩn của nhiễu giảm một nửa, còn chi phí tăng gấp 4.

**Learning rate cố định:** SGD tiến nhanh rồi lang thang quanh đáy, với mức nhiễu cỡ tỉ lệ với $\eta$ và $1/b$. **Learning rate giảm dần:** điều kiện cổ điển $\sum_t \eta_t = \infty$ (đủ sức đi xa) và $\sum_t \eta_t^2 \lt \infty$ (nhiễu tắt dần), cùng các giả thiết về độ trơn và phương sai, cho phép hội tụ. Ví dụ $\eta_t = c/t$.

![SGD batch 4 và batch 64 với learning rate cố định dừng ở hai mức nhiễu khác nhau, learning rate giảm dần tiếp tục giảm sai số](../figures/tuan-4/ngay-28-nhieu-sgd.png)

### 2.2. Momentum

```math
\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{w}_{t+1} = \mathbf{w}_t - \eta\,\mathbf{v}_t, \qquad 0 \le \beta < 1
```

$\mathbf{v}_ t$ là tổng các gradient cũ với trọng số giảm theo luỹ thừa của $\beta$. Hướng dốc đổi dấu liên tục nên triệt tiêu, hướng thoải cùng dấu nên cộng dồn. Nếu gradient không đổi, $\mathbf{v}$ tiến tới $\mathbf{g}/(1 - \beta)$: với $\beta = 0.9$, bước đi dài gấp 10. Vì vậy khi thêm momentum thường phải giảm $\eta$.

Trên hàm bậc hai lồi mạnh, chọn tham số tối ưu, hệ số co mỗi bước cải thiện từ $\frac{\kappa-1}{\kappa+1}$ thành $\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ (về tiệm cận).

### 2.3. RMSProp và Adam

**RMSProp** chia mỗi toạ độ cho độ lớn gần đây của gradient ở toạ độ đó. Mọi phép bình phương, căn, chia dưới đây làm theo từng phần tử:

```math
\mathbf{s}_t = \beta_2\mathbf{s}_{t-1} + (1-\beta_2)\mathbf{g}_t^2, \qquad \mathbf{w}_{t+1} = \mathbf{w}_t - \eta\,\frac{\mathbf{g}_t}{\sqrt{\mathbf{s}_t} + \epsilon}
```

**Adam** thêm trung bình trượt của gradient và hiệu chỉnh lệch, bắt đầu từ $\mathbf{m}_ 0 = \mathbf{s}_ 0 = \mathbf{0}$:

```math
\begin{aligned}
\mathbf{m}_t &= \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, & \hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1-\beta_1^t} \\
\mathbf{s}_t &= \beta_2\mathbf{s}_{t-1} + (1-\beta_2)\mathbf{g}_t^2, & \hat{\mathbf{s}}_t &= \frac{\mathbf{s}_t}{1-\beta_2^t} \\
\mathbf{w}_{t+1} &= \mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}
\end{aligned}
```

Giá trị mặc định trong bài báo: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\eta = 0.001$.

**Vì sao chia cho $1 - \beta^t$?** Khai triển: $\mathbf{m}_ t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}\mathbf{g}_ i$. Nếu $\mathbb{E}[\mathbf{g}_ i]$ không đổi và bằng $\mathbf{g}$ thì $\mathbb{E}[\mathbf{m}_ t] = \mathbf{g} (1-\beta_1)\sum_i\beta_1^{t-i} = \mathbf{g} (1 - \beta_1^t)$. Khởi tạo bằng 0 làm ước lượng bị kéo về 0 ở những bước đầu; phép chia bù lại đúng phần đó.

### 2.4. L2 khác weight decay

- **L2**: thêm $\frac{\lambda}{2}\lVert\mathbf{w}\rVert^2$ vào mất mát, nên gradient thành $\mathbf{g} + \lambda\mathbf{w}$.
- **Weight decay tách rời**: trừ thẳng $\eta\lambda\mathbf{w}$ khỏi trọng số, ngoài phần tính gradient.

Với **SGD thường** hai cách trùng nhau:

```math
\mathbf{w} - \eta(\mathbf{g} + \lambda\mathbf{w}) = (1 - \eta\lambda)\mathbf{w} - \eta\mathbf{g}
```

Với **Adam** thì không. Số hạng $\lambda\mathbf{w}$ của L2 đi vào $\mathbf{m}$ và $\mathbf{s}$ rồi bị chia cho $\sqrt{\hat{\mathbf{s}}}$. Trọng số có gradient lớn sẽ bị co **ít hơn** trọng số có gradient nhỏ. **AdamW** giữ phần co riêng:

```math
\mathbf{w}_{t+1} = (1 - \eta\lambda)\mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}
```

Ở đây $\mathbf{m}$ và $\mathbf{s}$ chỉ tính từ gradient của mất mát gốc. Vì vậy diễn giải "MAP với prior Gauss" của ngày 23 đúng cho L2, không tự động đúng cho AdamW.

### 2.5. Ràng buộc đẳng thức: nhân tử Lagrange

Cực tiểu $f(\mathbf{x})$ với $h(\mathbf{x}) = 0$. Tại nghiệm, đi dọc theo ràng buộc không giảm $f$ được nữa, nên $\nabla f$ phải vuông góc với đường ràng buộc, tức cùng phương với $\nabla h$. Đặt $\mathcal{L}(\mathbf{x}, \nu) = f(\mathbf{x}) + \nu h(\mathbf{x})$ và giải

```math
\nabla f(\mathbf{x}) + \nu\nabla h(\mathbf{x}) = \mathbf{0}, \qquad h(\mathbf{x}) = 0
```

Điều kiện này cần khi $\nabla h \ne \mathbf{0}$ tại nghiệm. Nó cho các ứng viên, chưa phân biệt cực tiểu với cực đại.

### 2.6. Ràng buộc bất đẳng thức: điều kiện KKT

Bài toán: cực tiểu $f(\mathbf{x})$ với $g_i(\mathbf{x}) \le 0$ và $h_j(\mathbf{x}) = 0$. Nhân tử $\alpha_i$ cho bất đẳng thức, $\nu_j$ cho đẳng thức. (Ở đây $\alpha$ không liên quan tới mức ý nghĩa.) **Điều kiện KKT** tại $\mathbf{x}^\star$:

1. **Dừng**: $\nabla f(\mathbf{x}^\star) + \sum_i\alpha_i\nabla g_i(\mathbf{x}^\star) + \sum_j\nu_j\nabla h_j(\mathbf{x}^\star) = \mathbf{0}$.
2. **Khả thi gốc**: $g_i(\mathbf{x}^\star) \le 0$ và $h_j(\mathbf{x}^\star) = 0$.
3. **Khả thi đối ngẫu**: $\alpha_i \ge 0$.
4. **Bù trừ** (complementary slackness): $\alpha_i g_i(\mathbf{x}^\star) = 0$. Ràng buộc không chạm biên thì nhân tử bằng 0.

![Hai trường hợp KKT: nghiệm nằm trên biên với nhân tử bằng 2 và nghiệm nằm bên trong với nhân tử bằng 0](../figures/tuan-4/ngay-28-kkt.png)

**Cần hay đủ?** (giả sử các hàm khả vi)

- **Cần**: nếu $\mathbf{x}^\star$ là cực tiểu địa phương **và** ràng buộc thoả một điều kiện chính quy (constraint qualification), thì tồn tại nhân tử thoả KKT. Với bài toán lồi, điều kiện Slater là đủ: có một điểm thoả đẳng thức và thoả nghiêm ngặt mọi $g_i \lt 0$.
- **Đủ**: nếu $f$ và mọi $g_i$ lồi, mọi $h_j$ affine, thì điểm nào thoả KKT cũng là cực tiểu toàn cục. Chiều này không cần Slater.
- **Bài toán không lồi**: thoả KKT chưa chắc là cực tiểu.

Ví dụ thiếu điều kiện chính quy: cực tiểu $x$ với $x^2 \le 0$. Nghiệm duy nhất là $x = 0$, nhưng điều kiện dừng đòi $1 + \alpha \cdot 2 \cdot 0 = 0$, vô lý.

## 3. Ví dụ tính tay

**Ví dụ 1: bước đầu của Adam.** $\eta = 0.01$, $\mathbf{g}_ 1 = (100, 0.001)$. $\mathbf{m}_ 1 = 0.1\mathbf{g}_ 1$ nên $\hat{\mathbf{m}}_ 1 = \mathbf{g}_ 1$. Tương tự $\hat{\mathbf{s}}_ 1 = \mathbf{g}_ 1^2$. Bước đi là $-\eta \mathbf{g}_ 1/\lvert\mathbf{g}_ 1\rvert \approx (-0.01, -0.01)$. Hai gradient chênh nhau 100 000 lần nhưng hai bước dài như nhau. SGD cùng $\eta$ sẽ bước $(-1, -0.00001)$.

**Ví dụ 2: KKT.** Cực tiểu $(x-2)^2 + (y-1)^2$ với $x + y \le b$.

- $b = 1$: thử $\alpha = 0$ thì nghiệm là $(2, 1)$, vi phạm vì $3 \gt 1$. Vậy ràng buộc chặt: $x + y = 1$. Điều kiện dừng $2(x-2) + \alpha = 0$ và $2(y-1) + \alpha = 0$ cho $x - 2 = y - 1$. Giải ra $(1, 0)$, $\alpha = 2 \ge 0$. Bài toán lồi nên đây là cực tiểu toàn cục.
- $b = 4$: $(2, 1)$ khả thi, $\alpha = 0$.

**Ví dụ 3: SVM hai điểm.** $\mathbf{x}_ 1 = (1, 1)$ nhãn $+1$, $\mathbf{x}_ 2 = (-1, -1)$ nhãn $-1$. Cực tiểu $\frac{1}{2}\lVert\mathbf{w}\rVert^2$ với $1 - y_i(\mathbf{w}^\top\mathbf{x}_ i + b) \le 0$.

1. Điều kiện dừng: $\mathbf{w} = \sum_i\alpha_iy_i\mathbf{x}_ i$ và $\sum_i\alpha_iy_i = 0$, nên $\alpha_1 = \alpha_2 = \alpha$.
2. $\mathbf{w} = \alpha(1,1) + \alpha(1,1) = (2\alpha, 2\alpha)$.
3. Hai ràng buộc chặt: $4\alpha + b = 1$ và $4\alpha - b = 1$, cho $b = 0$, $\alpha = 1/4$.
4. $\mathbf{w} = (0.5, 0.5)$, bề rộng lề $2/\lVert\mathbf{w}\rVert = 2\sqrt{2}$, đúng bằng khoảng cách hai điểm.

## 4. Ứng dụng trong ML

**SVM lề cứng.** Bù trừ nói rằng $\alpha_i \gt 0$ chỉ khi điểm $i$ nằm đúng trên lề. Đó là các **support vector**. Các điểm khác có $\alpha_i = 0$, bỏ đi cũng không đổi nghiệm.

**L1 cho nghiệm thưa.** Với mất mát lồi, phạt $\lambda\lVert\mathbf{w}\rVert$ tương ứng với ràng buộc chuẩn không quá một bán kính nào đó. Miền L1 có góc nằm trên trục toạ độ, đường mức hay chạm vào góc, và tại góc có trọng số đúng bằng 0.

![Đường mức của hàm mất mát chạm hình thoi L1 tại góc nên w2 bằng 0, chạm hình tròn L2 tại điểm có w2 khác 0](../figures/tuan-4/ngay-28-l1-l2.png)

**Chọn optimizer.** AdamW là điểm xuất phát thông dụng cho transformer. SGD có momentum vẫn mạnh cho mạng tích chập, nhưng cần dò learning rate kỹ hơn. Khi so sánh hai optimizer, phải dò learning rate cho từng cái.

**Lịch learning rate.** Warmup tăng dần $\eta$ ở những bước đầu, sau đó giảm theo cosine hoặc bậc thang để hạ mức nhiễu ở mục 2.1.

## 5. Code NumPy

```python
import numpy as np

H = np.array([1.0, 30.0])                           # f = 1/2 (w1^2 + 30 w2^2)
f = lambda w: 0.5 * np.sum(H * w**2)

def chay(ten, eta, T=100, beta=0.8, b1=0.9, b2=0.999, eps=1e-8):
    w, m, s = np.array([-9.0, 2.2]), np.zeros(2), np.zeros(2)
    for t in range(1, T + 1):
        g = H * w
        if ten == "GD":
            w = w - eta * g
        elif ten == "momentum":
            m = beta * m + g
            w = w - eta * m
        elif ten == "RMSProp":
            s = 0.9 * s + 0.1 * g**2
            w = w - eta * g / (np.sqrt(s) + eps)
        else:
            m, s = b1 * m + (1 - b1) * g, b2 * s + (1 - b2) * g**2
            w = w - eta * (m / (1 - b1**t)) / (np.sqrt(s / (1 - b2**t)) + eps)
    return f(w)

for ten, eta in [("GD", 0.06), ("momentum", 0.03), ("RMSProp", 0.1), ("Adam", 0.4)]:
    print(f"{ten:9s} eta={eta:<5} f sau 100 bước = {chay(ten, eta):.1e}")
```

```text
GD        eta=0.06  f sau 100 bước = 1.7e-04
momentum  eta=0.03  f sau 100 bước = 3.9e-09
RMSProp   eta=0.1   f sau 100 bước = 6.4e-02
Adam      eta=0.4   f sau 100 bước = 1.1e-03
```

RMSProp với $\eta$ cố định dao động quanh đáy vì bước đi luôn cỡ $\eta$ dù gradient đã rất nhỏ. Nó cần giảm $\eta$ theo thời gian.

L2 và weight decay trong Adam. Gradient của mất mát chỉ là nhiễu trung bình 0, một toạ độ nhiễu lớn, một toạ độ nhiễu nhỏ:

```python
import numpy as np

def co_trong_so(tach_roi, T=2000, eta=1e-3, lam=0.1):
    rng = np.random.default_rng(0)
    nhieu = np.array([10.0, 0.1])
    w = np.ones((2000, 2)); m = np.zeros_like(w); s = np.zeros_like(w)   # 2000 lần lặp song song
    for t in range(1, T + 1):
        g = nhieu * rng.normal(size=w.shape)
        if not tach_roi:
            g = g + lam * w                         # L2: cộng vào gradient
        m, s = 0.9 * m + 0.1 * g, 0.999 * s + 0.001 * g**2
        buoc = eta * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
        w = w - buoc - (eta * lam * w if tach_roi else 0)
    return w.mean(axis=0)

print("trọng số trung bình, xuất phát từ 1  [nhiễu lớn, nhiễu nhỏ]")
print("Adam + L2 :", co_trong_so(False).round(2))
print("AdamW     :", co_trong_so(True).round(2))
print("lý thuyết AdamW:", round((1 - 1e-4) ** 2000, 2))
```

```text
trọng số trung bình, xuất phát từ 1  [nhiễu lớn, nhiễu nhỏ]
Adam + L2 : [0.98 0.19]
AdamW     : [0.82 0.82]
lý thuyết AdamW: 0.82
```

L2 trong Adam hầu như không co trọng số có gradient lớn. AdamW co cả hai như nhau.

## 6. Lỗi thường gặp

- **Dùng `Adam(weight_decay=...)` mà tưởng là AdamW.** Trong nhiều thư viện, tham số đó ở Adam là L2 cộng vào gradient. Hãy đọc tài liệu.
- **Giữ nguyên learning rate khi đổi optimizer.** $\eta = 0.001$ hợp với Adam thường quá nhỏ cho SGD.
- **Quên hiệu chỉnh lệch hoặc đếm $t$ từ 0.** $1 - \beta^0 = 0$ gây chia cho 0.
- **Nghĩ rằng Adam luôn hội tụ.** Có những bài toán lồi đơn giản mà Adam gốc không hội tụ.
- **Sai dấu trong KKT.** $\alpha_i \ge 0$ chỉ đúng khi bài toán viết ở dạng cực tiểu và $g_i \le 0$. Ràng buộc $x \ge 2$ phải viết thành $2 - x \le 0$.
- **Kết luận nghiệm tối ưu chỉ vì thoả KKT khi bài toán không lồi.**

## 7. Bài tập

**Bài 1.** Gradient luôn bằng 1, $\eta = 0.01$, $\beta = 0.9$, $v_0 = 0$. Tính bước đi ở lần 1, 2, 3 và khi $t \to \infty$ của momentum.

<details><summary>Lời giải</summary>

$v_1 = 1$, $v_2 = 1.9$, $v_3 = 2.71$, giới hạn $1/(1-0.9) = 10$. Bước đi: 0.01, 0.019, 0.0271, tiến tới 0.1.

</details>

**Bài 2.** Không hiệu chỉnh lệch, bước đầu tiên của Adam dài bao nhiêu so với khi có hiệu chỉnh?

<details><summary>Lời giải</summary>

$m_1 = 0.1g$, $\sqrt{s_1} = \sqrt{0.001}\lvert g \rvert \approx 0.0316\lvert g \rvert$. Tỉ số khoảng 3.16. Bước đầu dài gấp 3.16 lần, vì $s$ bị kéo về 0 mạnh hơn $m$.

</details>

**Bài 3.** Cực tiểu $x^2 + y^2$ với $x + y \ge 2$ bằng KKT.

<details><summary>Lời giải</summary>

Viết $g = 2 - x - y \le 0$. Dừng: $2x - \alpha = 0$, $2y - \alpha = 0$ nên $x = y = \alpha/2$. Nếu $\alpha = 0$ thì $(0,0)$ không khả thi. Vậy $x + y = 2$, nghiệm $(1, 1)$, $\alpha = 2 \ge 0$. Bài toán lồi nên là cực tiểu toàn cục, giá trị 2.

</details>

**Bài 4.** Dùng Lagrange tìm phân phối $(p_1, \dots, p_K)$ cực đại $\sum_i c_i\log p_i$ với $\sum_i p_i = 1$, trong đó $c_i \gt 0$ là số lần thấy lớp $i$.

<details><summary>Lời giải</summary>

Cực tiểu $-\sum c_i\log p_i + \nu(\sum p_i - 1)$. Đạo hàm: $-c_i/p_i + \nu = 0$ nên $p_i = c_i/\nu$. Tổng bằng 1 cho $\nu = \sum_j c_j = n$. Vậy $p_i = c_i/n$: MLE của phân phối phân loại chính là tần suất. Mục tiêu lồi, ràng buộc affine nên đây là nghiệm toàn cục.

</details>

**Bài 5.** Cực tiểu $\frac{1}{2}(w - a)^2 + \lambda\lvert w \rvert$ với $\lambda = 1$, lần lượt $a = 3$, $a = -0.5$, $a = 1.2$. So với phạt L2 $\frac{\lambda}{2}w^2$.

<details><summary>Lời giải</summary>

Xét $w \gt 0$: $w = a - \lambda$, hợp lệ khi $a \gt \lambda$. Đối xứng cho $w \lt 0$. Còn lại $w = 0$ khi $\lvert a \rvert \le \lambda$ (đạo hàm trái và phải tại 0 có dấu ngăn việc rời đi). Kết quả L1: 2, 0, 0.2. L2: $w = a/(1+\lambda)$ cho 1.5, −0.25, 0.6. L1 trừ một lượng cố định nên đưa hẳn về 0, L2 chỉ chia nhỏ.

</details>

**Bài 6.** Một điểm có $\alpha_i \gt 0$ trong SVM lề cứng. Khoảng cách từ nó tới mặt phân cách là bao nhiêu? Vì sao?

<details><summary>Lời giải</summary>

Bù trừ: $\alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_ i + b)\big) = 0$ và $\alpha_i \gt 0$ nên $y_i(\mathbf{w}^\top\mathbf{x}_ i + b) = 1$. Khoảng cách tới mặt phẳng là $\lvert\mathbf{w}^\top\mathbf{x}_ i + b\rvert/\lVert\mathbf{w}\rVert = 1/\lVert\mathbf{w}\rVert$.

</details>

## 8. Tóm tắt

| Phương pháp | Cập nhật | Ghi nhớ |
|---|---|---|
| SGD | $\mathbf{w} - \eta\mathbf{g}$ | Không chệch, nhiễu giảm theo $1/b$ |
| Momentum | $\mathbf{v} = \beta\mathbf{v} + \mathbf{g}$; $\mathbf{w} - \eta\mathbf{v}$ | Bước hiệu dụng tới $\eta/(1-\beta)$ |
| RMSProp | $\mathbf{w} - \eta\mathbf{g}/(\sqrt{\mathbf{s}} + \epsilon)$ | Chia tỉ lệ theo từng toạ độ |
| Adam | $\mathbf{w} - \eta\hat{\mathbf{m}}/(\sqrt{\hat{\mathbf{s}}} + \epsilon)$ | Momentum + RMSProp + hiệu chỉnh lệch |
| AdamW | thêm $-\eta\lambda\mathbf{w}$ bên ngoài | Khác L2 trong Adam |
| Lagrange | $\nabla f + \nu\nabla h = \mathbf{0}$ | Ràng buộc đẳng thức |
| KKT | dừng, khả thi, $\alpha \ge 0$, $\alpha g = 0$ | Cần khi có điều kiện chính quy; đủ khi bài toán lồi |

## 9. Đọc thêm

- **Adam**: Kingma, Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
- **Goh17**: Goh, [Why Momentum Really Works](https://distill.pub/2017/momentum/), có hình tương tác.
- **DL**: [Deep Learning](https://www.deeplearningbook.org/), chương 8 về tối ưu.
- **CVX**: [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/), phần đối ngẫu và điều kiện KKT.
- **MML**: [Mathematics for Machine Learning](https://mml-book.github.io/), chương 7 về tối ưu, chương 12 về SVM.
- Học tiếp ở phụ lục: [Đối ngẫu, kernel và SVM](../phu-luc/kernel-doi-ngau-svm.md).

---

Bài trước: [Ngày 27: Tối ưu lồi và gradient descent](ngay-27-toi-uu-loi-gradient-descent.md) · [Trang tuần 4](README.md) · Bài sau: [Ngày 29: Dự án tổng hợp](../phu-luc/ngay-29-du-an-tong-hop.md)
