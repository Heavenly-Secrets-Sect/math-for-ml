# Phụ lục: Biến đổi dữ liệu và phân phối

> **Học xong bài này bạn làm được:** chứng minh vì sao z-score không sửa được dữ liệu lệch, suy ra phân phối log-normal bằng đổi biến, chọn tham số Box-Cox bằng hợp lý cực đại, đọc Q–Q plot, nhận ra Gamma, Beta, Dirichlet, χ² và chỗ chúng xuất hiện trong Data Mining.
>
> **Cần học trước:** [Ngày 17](../tuan-3-xac-suat/ngay-17-bien-ngau-nhien-phan-phoi.md) (phân phối), [Ngày 18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md) (đổi biến), [Ngày 23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md) (MLE, prior liên hợp).

Bài này là phần đọc thêm, không nằm trong lộ trình 30 ngày. Nó trả lời câu hỏi "vì sao". Phần "dùng thế nào" ở [note 7 của môn Data Mining (CS2207)](https://github.com/Heavenly-Secrets-Sect/CS2207/blob/main/notes/buoi-01/07-phep-bien-doi-va-phan-phoi-chuan.md).

## 1. Trực giác

Thu nhập, chi tiêu, lượt xem, thời gian chờ thường có rất nhiều giá trị nhỏ và vài giá trị cực lớn. Các thuật toán dựa trên khoảng cách bị những giá trị lớn đó chi phối. Trừ trung bình rồi chia độ lệch chuẩn có giải quyết được không?

![Ba biểu đồ tần suất của cùng dữ liệu mô phỏng: gốc lệch 2.65, sau z-score vẫn lệch 2.65, sau log gần đối xứng](../figures/phu-luc/bien-doi-hinh-dang.png)

Không. Hai hình đầu giống hệt nhau, chỉ khác số ghi trên trục. Muốn đổi **hình dạng**, phép biến đổi phải co giãn không đều: kéo giãn vùng nhỏ và nén vùng lớn. Hàm log làm đúng việc đó.

Nhìn hai biến cùng lúc càng rõ. Trước log, khối xác suất dồn vào một góc. Sau log, nó thành quả đồi Gauss của [Ngày 19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md).

![Mặt mật độ 3D của chi tiêu và số lần mua: trước log là một đỉnh nhọn sát góc, sau log là quả đồi Gauss nghiêng theo tương quan 0.6](../figures/phu-luc/bien-doi-mat-do-3d.png)

## 2. Khái niệm

### 2.1. Độ lệch và độ nhọn

Với $Z = (X - \mu)/\sigma$:

```math
\mathrm{skew}(X) = \mathbb{E}[Z^3], \qquad \mathrm{exkurt}(X) = \mathbb{E}[Z^4] - 3
```

- **Độ lệch** (skewness): 0 nếu đối xứng, dương nếu đuôi phải dài. Chiều ngược lại không đúng: độ lệch bằng 0 chưa chắc đối xứng.
- **Độ nhọn dư** (excess kurtosis): 0 với phân phối chuẩn, dương khi đuôi dày hơn chuẩn.

**Mệnh đề.** Với $a \gt 0$, $\mathrm{skew}(aX + b) = \mathrm{skew}(X)$, và độ nhọn cũng không đổi.

*Chứng minh.* $aX + b$ có trung bình $a\mu + b$ và độ lệch chuẩn $a\sigma$. Khi chuẩn hoá, $(aX + b - a\mu - b)/(a\sigma) = Z$. Hai biến có cùng $Z$ nên có cùng mọi mô-men của $Z$. $\blacksquare$

Min-max, z-score và robust scaling đều có dạng $aX + b$ với $a \gt 0$, nên **không phép nào sửa được độ lệch**.

### 2.2. Log-normal: đổi biến của phân phối chuẩn

$Y$ có phân phối **log-normal** nếu $X = \ln Y \sim \mathcal{N}(\mu, \sigma^2)$. Dùng công thức đổi biến của Ngày 18 với $x = \ln y$, $dx/dy = 1/y$:

```math
p_Y(y) = \frac{1}{y\,\sigma\sqrt{2\pi}} \exp\left(-\frac{(\ln y - \mu)^2}{2\sigma^2}\right), \qquad y \gt 0
```

![Đường cong x bằng ln y nối mật độ chuẩn ở trục đứng với mật độ log-normal ở trục ngang; hai vùng tô có cùng xác suất ở cả hai trục](../figures/phu-luc/bien-doi-doi-bien.png)

Cách đọc hình: lấy một dải trên trục đứng, đi ngang tới đường cong rồi hạ xuống trục ngang. Dải dưới (gạch chéo) rơi vào chỗ đường cong dốc nên bị nén hẹp, mật độ phải cao lên. Dải trên (chấm) rơi vào chỗ thoải nên bị kéo rộng, mật độ thấp xuống. Diện tích không đổi. Thừa số $1/y$ chính là tỉ lệ co giãn đó.

| Đại lượng | Công thức | $\mu = 0$, $\sigma = 1$ |
|---|---|---|
| Mode | $e^{\mu - \sigma^2}$ | 0.368 |
| Trung vị | $e^{\mu}$ | 1 |
| Trung bình | $e^{\mu + \sigma^2/2}$ | 1.649 |
| Độ lệch | $(e^{\sigma^2} + 2)\sqrt{e^{\sigma^2} - 1}$ | 6.185 |

Trung bình lớn hơn trung vị là hệ quả của Jensen vì $e^x$ lồi.

**Vì sao log-normal hay gặp?** Nếu một đại lượng là **tích** của nhiều yếu tố ngẫu nhiên dương, độc lập, thì log của nó là **tổng**. Với các điều kiện của định lý giới hạn trung tâm ([Ngày 20](../tuan-3-xac-suat/ngay-20-luat-so-lon-gioi-han-trung-tam.md)), tổng đó gần chuẩn.

### 2.3. Chọn phép biến đổi theo phương sai

Khai triển Taylor bậc một quanh $\mu$ (phương pháp delta):

```math
\mathrm{Var}(g(X)) \approx g'(\mu)^2\,\mathrm{Var}(X)
```

Muốn phương sai không phụ thuộc $\mu$, chọn $g'(\mu) \propto 1/\sqrt{\mathrm{Var}(X)}$:

| Dữ liệu | Phương sai theo $\mu$ | $g'(\mu)$ | Phép biến đổi |
|---|---|---|---|
| Số đếm kiểu Poisson | $\propto \mu$ | $\mu^{-1/2}$ | $\sqrt{x}$ |
| Sai số theo tỉ lệ phần trăm | $\propto \mu^2$ | $\mu^{-1}$ | $\ln x$ |

Đây là lý do có kinh nghiệm "dữ liệu đếm thì lấy căn, tiền thì lấy log".

### 2.4. Box-Cox

**Box-Cox** gom các phép trên vào một họ, với $x \gt 0$:

```math
g_\lambda(x) = \begin{cases} (x^\lambda - 1)/\lambda & \lambda \neq 0 \\ \ln x & \lambda = 0 \end{cases}
```

Trường hợp $\lambda = 0$ không phải quy ước tuỳ tiện: $x^\lambda = e^{\lambda \ln x} = 1 + \lambda \ln x + O(\lambda^2)$, nên $(x^\lambda - 1)/\lambda \to \ln x$.

![Bên trái: mặt 3D của Box-Cox theo x và lambda, đường ln x màu cam nằm liền mạch giữa mặt. Bên phải: log-likelihood theo lambda đạt cực đại tại 0.06](../figures/phu-luc/bien-doi-box-cox-3d.png)

**Chọn $\lambda$ bằng MLE.** Giả sử tồn tại $\lambda$ để $g_\lambda(X)$ gần chuẩn. Mật độ của $x$ gồm mật độ chuẩn nhân thừa số đổi biến $g_\lambda'(x) = x^{\lambda - 1}$. Thế MLE của $\mu$ và $\sigma^2$ vào, bỏ hằng số:

```math
\ell(\lambda) = -\frac{n}{2} \ln \hat{\sigma}^2_\lambda + (\lambda - 1) \sum_{i=1}^n \ln x_i
```

trong đó $\hat{\sigma}^2_\lambda$ là phương sai (chia $n$) của $g_\lambda(x_i)$. Số hạng thứ hai đến từ đổi biến. Bỏ nó đi thì $\lambda$ nào thu nhỏ dữ liệu nhiều nhất cũng thắng, dù không làm dữ liệu chuẩn hơn.

**Yeo-Johnson** mở rộng ý này cho số 0 và số âm: dùng Box-Cox trên $x + 1$ khi $x \ge 0$, và một nhánh đối xứng với tham số $2 - \lambda$ khi $x \lt 0$.

### 2.5. Q–Q plot

Sắp xếp mẫu tăng dần, vẽ giá trị thứ $i$ theo phân vị $\Phi^{-1}((i - 0.5)/n)$ của phân phối chuẩn. Nếu mẫu đến từ phân phối chuẩn, các điểm gần thẳng hàng.

![Q-Q plot của 300 mẫu mô phỏng: dữ liệu gốc cong lên khỏi đường chéo ở đuôi phải, sau log bám sát đường chéo](../figures/phu-luc/bien-doi-qq.png)

- Cong lên ở đuôi phải: đuôi phải dài hơn chuẩn.
- Hình chữ S, hai đầu lệch xa: hai đuôi dày hoặc mỏng hơn chuẩn.
- Vài điểm lẻ tách khỏi đường: có thể là ngoại lai.

### 2.6. Bốn phân phối bổ sung

![Mật độ của log-normal, Gamma, Beta và chi bình phương với ba bộ tham số mỗi loại](../figures/phu-luc/bien-doi-ho-phan-phoi.png)

| Phân phối | Miền | Kỳ vọng | Phương sai | Mô tả |
|---|---|---|---|---|
| Gamma $(k, \theta)$ | $x \gt 0$ | $k\theta$ | $k\theta^2$ | Tổng thời gian chờ của $k$ sự kiện (khi $k$ nguyên) |
| χ² với $\nu$ bậc | $x \gt 0$ | $\nu$ | $2\nu$ | Tổng bình phương $\nu$ biến $\mathcal{N}(0,1)$ độc lập |
| Beta $(a, b)$ | $(0, 1)$ | $\frac{a}{a+b}$ | $\frac{ab}{(a+b)^2(a+b+1)}$ | Bất định về một tỉ lệ |
| Dirichlet $(\boldsymbol{\alpha})$ | Vector tỉ lệ, tổng 1 | $\alpha_i/\alpha_0$ | $\frac{\alpha_i(\alpha_0 - \alpha_i)}{\alpha_0^2(\alpha_0 + 1)}$ | Bất định về nhiều tỉ lệ, $\alpha_0 = \sum_i \alpha_i$ |

Chúng là họ hàng:

- Mũ với tốc độ $1/\theta$ là Gamma $(1, \theta)$. χ² với $\nu$ bậc là Gamma $(\nu/2, 2)$.
- $G_1 \sim$ Gamma $(a, \theta)$ và $G_2 \sim$ Gamma $(b, \theta)$ độc lập thì $G_1/(G_1 + G_2) \sim$ Beta $(a, b)$. Chuẩn hoá nhiều Gamma như vậy được Dirichlet.

**Dirichlet nhìn trong 3D.** Mỗi điểm của tam giác là một bộ ba tỉ lệ $(p_A, p_B, p_C)$ có tổng bằng 1. Đỉnh A nghĩa là 100% A, tâm nghĩa là chia đều. Độ cao là mật độ.

![Mật độ Dirichlet trên tam giác: alpha bằng 1 là mặt phẳng, alpha bằng 6 là đồi ở tâm, alpha bằng 0.7 dâng cao ở ba đỉnh](../figures/phu-luc/bien-doi-dirichlet-3d.png)

## 3. Ví dụ tính tay

**Ví dụ 1. Độ lệch trước và sau log.** Dữ liệu 1, 2, 4, 8, 16.

- Trung bình 6.2. Độ lệch khỏi trung bình: $-5.2, -4.2, -2.2, 1.8, 9.8$.
- Phương sai $148.8/5 = 29.76$, $\sigma \approx 5.455$. Trung bình lập phương $721.68/5 = 144.336$. Độ lệch $144.336/5.455^3 \approx 0.889$.
- Lấy $\log_2$: 0, 1, 2, 3, 4. Đối xứng quanh 2 nên độ lệch bằng 0.

**Ví dụ 2. Box-Cox chọn log hay giữ nguyên?** Cùng dữ liệu, $n = 5$, $\sum \ln x_i = 10 \ln 2 \approx 6.931$.

- $\lambda = 1$: phương sai 29.76, $\ell(1) = -2.5 \ln 29.76 + 0 \approx -8.483$.
- $\lambda = 0$: phương sai của $\ln x$ là $2(\ln 2)^2 \approx 0.961$, $\ell(0) = -2.5 \ln 0.961 - 6.931 \approx -6.832$.

$\ell(0) \gt \ell(1)$, nên log hợp hơn.

**Ví dụ 3. Báo cáo ở thang gốc.** Giả sử chi tiêu là log-normal với $\mu = 3$, $\sigma = 1$. Khách "điển hình" (trung vị) chi $e^3 \approx 20.1$, nhưng trung bình là $e^{3.5} \approx 33.1$. Lấy $e^3$ nhân số khách để ước tính tổng doanh thu sẽ hụt khoảng 39%.

## 4. Ứng dụng trong ML và Data Mining

Bảng nối từng phần của bài với môn [Khai thác dữ liệu và ứng dụng (CS2207)](https://github.com/Heavenly-Secrets-Sect/CS2207):

| Bước hoặc bài toán Data Mining | Toán trong bài này | Note CS2207 |
|---|---|---|
| Data transformation trong quy trình KDD | 2.1–2.4 | [Quy trình khám phá tri thức](https://github.com/Heavenly-Secrets-Sect/CS2207/blob/main/docs/03-quy-trinh-kham-pha-tri-thuc.md) |
| Phân cụm (k-means) | Log biến tỉ lệ thành khoảng cách | [Note 5](https://github.com/Heavenly-Secrets-Sect/CS2207/blob/main/notes/buoi-01/05-cac-bai-toan-khai-thac.md) |
| Phát hiện ngoại lai | z-score, đuôi phân phối | [Note 4](https://github.com/Heavenly-Secrets-Sect/CS2207/blob/main/notes/buoi-01/04-ky-thuat-tien-xu-ly.md) |
| Kiểm tra thuộc tính dư thừa | χ² | [Note 4](https://github.com/Heavenly-Secrets-Sect/CS2207/blob/main/notes/buoi-01/04-ky-thuat-tien-xu-ly.md) |
| Tỉ lệ nhấp, tỉ lệ chuyển đổi | Beta | [Ngày 23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md) |
| Khai thác chủ đề văn bản | Dirichlet | |

### Phân cụm: k-means nhìn thấy gì?

k-means dùng khoảng cách Euclid. Trên thang gốc, khách chi 100 và 200 cách nhau 100, còn khách chi 10000 và 10100 cũng cách nhau 100. Trên thang log:

```math
\lvert \ln a - \ln b \rvert = \left\lvert \ln \frac{a}{b} \right\rvert
```

nên khoảng cách đo **tỉ lệ**: 100 so với 200 xa bằng 10000 so với 20000. Với hành vi mua sắm, đó thường là điều ta muốn so sánh.

![K-means trên dữ liệu mô phỏng: trên thang gốc xếp đúng 95.5% khách, trên thang log xếp đúng 99.7%](../figures/phu-luc/bien-doi-phan-cum.png)

Trên dữ liệu bán lẻ thật, khác biệt lớn hơn nhiều. Với 4338 khách và $k = 2$, không log thì k-means tách 26 khách rất lớn khỏi 4312 khách còn lại; có log thì được hai nhóm 1666 và 2672. Hình 3D ở [note 7](https://github.com/Heavenly-Secrets-Sect/CS2207/blob/main/notes/buoi-01/07-phep-bien-doi-va-phan-phoi-chuan.md).

### Ngoại lai: phụ thuộc thang đo

Quy tắc $\lvert z \rvert \gt 3$ dựa vào việc phân phối chuẩn chỉ để 0.27% ngoài $\pm 3\sigma$. Với log-normal $\sigma = 1$, xác suất vượt trung bình cộng 3 độ lệch chuẩn là khoảng 1.8%, gấp hơn 13 lần đuôi phải của phân phối chuẩn (0.135%). Phần lớn "ngoại lai" khi đó chỉ là đuôi bình thường của dữ liệu lệch.

### Kiểm định χ² giữa hai thuộc tính

Với bảng tần số $r \times c$, nếu hai thuộc tính độc lập và tần số kỳ vọng đủ lớn thì

```math
\sum_{i,j} \frac{(O_{ij} - E_{ij})^2}{E_{ij}} \approx \chi^2_{(r-1)(c-1)}
```

Mỗi số hạng gần giống bình phương một biến chuẩn, nên tổng tuân theo χ². Chỉ có $(r-1)(c-1)$ bậc tự do vì tổng hàng và tổng cột đã cố định. Bảng $2 \times 2$ có 1 bậc.

### Beta và Dirichlet: khi dữ liệu ít

Quảng cáo A có 1 nhấp trên 2 lượt xem, B có 30 trên 200. Tỉ lệ thô nói A (50%) hơn B (15%). Với prior Beta(2, 8), posterior của A là Beta(3, 9), trung bình 0.25; của B là Beta(32, 178), trung bình 0.152. A bị kéo mạnh về prior vì gần như chưa có dữ liệu.

Mô hình chủ đề LDA dùng Dirichlet làm prior cho tỉ lệ chủ đề của mỗi văn bản. $\alpha \lt 1$ thể hiện giả định "mỗi văn bản nói về ít chủ đề", đúng như hình phải ở mục 2.6.

## 5. Code NumPy

```python
from statistics import NormalDist

import numpy as np


def skew(v):
    z = (v - v.mean()) / v.std()
    return (z**3).mean()


def box_cox(v, lam):
    return np.log(v) if abs(lam) < 1e-12 else (v**lam - 1) / lam


def loglik(v, lam):
    return -0.5 * len(v) * np.log(box_cox(v, lam).var()) + (lam - 1) * np.log(v).sum()


# Ví dụ 1 và 2
x = np.array([1.0, 2, 4, 8, 16])
print(f"độ lệch: gốc {skew(x):.3f}, z-score {skew((x - x.mean()) / x.std()):.3f}, log {abs(skew(np.log2(x))):.3f}")
print(f"log-likelihood: lambda=1 {loglik(x, 1):.3f}, lambda=0 {loglik(x, 0):.3f}")

# Log-normal(0, 1): công thức so với mô phỏng
rng = np.random.default_rng(0)
y = np.exp(rng.normal(size=1_000_000))
print(f"trung bình {y.mean():.3f} (công thức {np.exp(0.5):.3f}), trung vị {np.median(y):.3f} (1)")
cut = np.exp(0.5) + 3 * np.sqrt((np.e - 1) * np.e)
print(f"P(vượt mean + 3 sd) = {1 - NormalDist().cdf(np.log(cut)):.4f}, chuẩn: {1 - NormalDist().cdf(3):.5f}")

# Poisson: phương sai của căn bậc hai gần 1/4 với mọi lambda
for lam in (5, 20, 80):
    c = rng.poisson(lam, 200_000)
    print(f"Poisson({lam}): Var(X) = {c.var():.2f}, Var(sqrt X) = {np.sqrt(c).var():.3f}")

# Beta từ hai Gamma, chi bình phương từ bình phương của biến chuẩn
g1, g2 = rng.gamma(2, size=200_000), rng.gamma(5, size=200_000)
print(f"Beta(2, 5): trung bình {(g1 / (g1 + g2)).mean():.3f} (công thức {2 / 7:.3f})")
q = (rng.normal(size=(200_000, 4)) ** 2).sum(1)
print(f"chi2(4): trung bình {q.mean():.2f}, phương sai {q.var():.2f} (công thức 4, 8)")
```

```text
độ lệch: gốc 0.889, z-score 0.889, log 0.000
log-likelihood: lambda=1 -8.483, lambda=0 -6.832
trung bình 1.651 (công thức 1.649), trung vị 1.001 (1)
P(vượt mean + 3 sd) = 0.0180, chuẩn: 0.00135
Poisson(5): Var(X) = 5.01, Var(sqrt X) = 0.286
Poisson(20): Var(X) = 19.92, Var(sqrt X) = 0.254
Poisson(80): Var(X) = 79.90, Var(sqrt X) = 0.251
Beta(2, 5): trung bình 0.286 (công thức 0.286)
chi2(4): trung bình 4.00, phương sai 7.99 (công thức 4, 8)
```

## 6. Lỗi thường gặp

- **Tin rằng z-score làm dữ liệu thành chuẩn.** Nó chỉ cho trung bình 0 và độ lệch chuẩn 1.
- **Lấy log số 0 hoặc số âm.** Dùng `np.log1p` cho số đếm có 0, Yeo-Johnson khi có số âm.
- **So log-likelihood giữa các phép biến đổi mà quên thừa số Jacobian.** Kết quả sẽ thiên về phép làm dữ liệu nhỏ lại.
- **Lấy mũ của trung bình log rồi gọi là trung bình.** Đó là trung bình nhân, luôn không lớn hơn trung bình cộng.
- **Ước lượng $\lambda$, $\mu$, $\sigma$ trên cả tập test.** Đây là rò rỉ dữ liệu.
- **Ép dữ liệu hai đỉnh thành chuẩn.** Hai đỉnh thường là hai nhóm; hãy tách nhóm hoặc dùng mô hình trộn.
- **Biến đổi cho mô hình cây.** Phép đơn điệu trên biến đầu vào giữ nguyên thứ tự, nên hầu như không đổi các cách chia.

## 7. Bài tập

**Bài 1.** Chứng minh nếu $a \lt 0$ thì $\mathrm{skew}(aX + b) = -\mathrm{skew}(X)$.

<details>
<summary>Lời giải</summary>

Độ lệch chuẩn của $aX + b$ là $-a\sigma$ (số dương). Biến chuẩn hoá là $a(X - \mu)/(-a\sigma) = -Z$. Vậy độ lệch là $\mathbb{E}[(-Z)^3] = -\mathbb{E}[Z^3]$.

</details>

**Bài 2.** Chi tiêu $Y$ là log-normal với $\mu = 3$, $\sigma = 1$. Tính $P(Y \gt 100)$.

<details>
<summary>Lời giải</summary>

$P(Y \gt 100) = P(\ln Y \gt \ln 100) = P(Z \gt 4.605 - 3) = P(Z \gt 1.605) \approx 0.054$.

</details>

**Bài 3.** $X \sim$ Poisson $(\lambda)$. Dùng phương pháp delta, chứng minh $\mathrm{Var}(\sqrt{X}) \approx 1/4$.

<details>
<summary>Lời giải</summary>

$g(x) = \sqrt{x}$ có $g'(\lambda) = \frac{1}{2\sqrt{\lambda}}$. Vậy $\mathrm{Var}(\sqrt{X}) \approx \frac{1}{4\lambda} \cdot \lambda = \frac{1}{4}$. Xấp xỉ tốt khi $\lambda$ lớn; code ở mục 5 cho thấy $\lambda = 5$ còn lệch.

</details>

**Bài 4.** Mô hình dự đoán log giá nhà, cho kết quả $5$ với sai số chuẩn $0.4$ (sai số gần chuẩn trên thang log). Dự đoán giá trung vị và giá trung bình ở thang gốc.

<details>
<summary>Lời giải</summary>

Trung vị: $e^5 \approx 148.4$. Trung bình: $e^{5 + 0.4^2/2} = e^{5.08} \approx 160.8$. Lấy mũ trực tiếp cho trung vị, không phải trung bình.

</details>

**Bài 5.** Hai khách chi 50 và 200, hai khách khác chi 5000 và 5150. Cặp nào gần nhau hơn trên thang gốc và trên thang log?

<details>
<summary>Lời giải</summary>

Thang gốc: cả hai cặp cách nhau 150. Thang log: $\ln(200/50) \approx 1.386$ và $\ln(5150/5000) \approx 0.030$. Trên thang log, cặp thứ hai gần hơn nhiều. k-means trên thang gốc coi hai cặp như nhau.

</details>

**Bài 6.** Vì sao phải có số hạng $(\lambda - 1)\sum \ln x_i$ trong log-likelihood của Box-Cox? Thử với dữ liệu 10, 20, 40 và so $\lambda = 1$ với $\lambda = -1$ khi bỏ số hạng này.

<details>
<summary>Lời giải</summary>

Với $\lambda = 1$, phương sai là $155.6$. Với $\lambda = -1$, dữ liệu thành $1 - 1/x$: 0.9, 0.95, 0.975, phương sai khoảng $0.00097$. Bỏ số hạng Jacobian thì $\lambda = -1$ thắng áp đảo chỉ vì nó co dữ liệu lại. Số hạng này bù đúng phần co giãn đó, để hai giá trị $\lambda$ được so trên cùng mật độ của $x$.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| Độ lệch bất biến | $\mathrm{skew}(aX + b) = \mathrm{skew}(X)$ | $a \gt 0$ |
| Log-normal | $\ln Y \sim \mathcal{N}(\mu, \sigma^2)$ | $Y \gt 0$ |
| Trung bình log-normal | $e^{\mu + \sigma^2/2}$ | |
| Phương pháp delta | $\mathrm{Var}(g(X)) \approx g'(\mu)^2\mathrm{Var}(X)$ | $g$ khả vi, $X$ tập trung quanh $\mu$ |
| Box-Cox | $(x^\lambda - 1)/\lambda$, giới hạn $\ln x$ | $x \gt 0$ |
| Khoảng cách trên thang log | $\lvert \ln(a/b) \rvert$ | $a, b \gt 0$ |
| χ² từ biến chuẩn | $\sum_{i=1}^{\nu} Z_i^2$ | $Z_i$ độc lập, $\mathcal{N}(0,1)$ |
| Beta từ Gamma | $G_1/(G_1 + G_2)$ | độc lập, cùng $\theta$ |

## 9. Đọc thêm

- [BC64](https://doi.org/10.1111/j.2517-6161.1964.tb00553.x): Box, Cox, bài gốc của phép biến đổi.
- [YJ00](https://doi.org/10.1093/biomet/87.4.954): Yeo, Johnson, mở rộng cho số âm.
- [LDA](https://www.jmlr.org/papers/v3/blei03a.html): Blei, Ng, Jordan, Dirichlet trong khai thác chủ đề.
- Wasserman, [All of Statistics](https://doi.org/10.1007/978-0-387-21736-9): phương pháp delta, Gamma, Beta, χ².
- [CS2207](https://github.com/Heavenly-Secrets-Sect/CS2207): ghi chú môn Khai thác dữ liệu và ứng dụng.

---

[Lộ trình](../lo-trinh.md) · [Bảng công thức](bang-cong-thuc.md) · Liên quan: [Ngày 18](../tuan-3-xac-suat/ngay-18-ky-vong-phuong-sai.md), [Ngày 19](../tuan-3-xac-suat/ngay-19-phan-phoi-dong-thoi-gauss-nhieu-chieu.md), [Ngày 23](../tuan-4-thong-ke-toi-uu/ngay-23-mle-map.md)
