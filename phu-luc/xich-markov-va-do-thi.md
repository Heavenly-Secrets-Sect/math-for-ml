# Phụ lục: Xích Markov, MCMC và phân cụm phổ

> **Học xong bài này bạn làm được:** tìm phân phối dừng, giải thích tốc độ hội tụ qua trị riêng thứ hai, lấy mẫu bằng Metropolis, dùng Laplacian của đồ thị để phân cụm dữ liệu có hình dạng cong.
>
> **Cần học trước:** [Ngày 06](../tuan-1-dai-so-tuyen-tinh/ngay-06-tri-rieng-vector-rieng.md) (trị riêng, PageRank), [Ngày 16](../tuan-3-xac-suat/ngay-16-xac-suat-co-dieu-kien-bayes.md) (xác suất có điều kiện), [Ngày 20](../tuan-3-xac-suat/ngay-20-luat-so-lon-gioi-han-trung-tam.md) (Monte Carlo).

## 1. Trực giác

Một người đi lang thang trên bản đồ, mỗi bước chỉ nhìn chỗ đang đứng để chọn chỗ kế tiếp. Đi đủ lâu, tỉ lệ thời gian ở mỗi nơi ổn định và không phụ thuộc điểm xuất phát.

![Bên trái: khoảng cách tới phân phối dừng giảm theo cấp số nhân. Bên phải: ba quỹ đạo từ ba đỉnh tam giác cùng về một điểm](../figures/phu-luc/markov-hoi-tu.png)

Ý này dùng theo hai chiều. PageRank **có sẵn** luật đi và tìm tỉ lệ ổn định. MCMC **có sẵn** tỉ lệ mong muốn và thiết kế luật đi.

## 2. Khái niệm

### 2.1. Xích Markov

Trạng thái kế tiếp chỉ phụ thuộc trạng thái hiện tại. Ma trận chuyển $\mathbf{P}$ có $P_{ij}$ là xác suất đi từ $i$ sang $j$, mỗi **hàng** có tổng 1. Phân phối sau một bước: $\mathbf{p}_ {t+1}^\top = \mathbf{p}_ t^\top\mathbf{P}$. Ngày 06 dùng quy ước cột, tức là $\mathbf{P}^\top$.

**Phân phối dừng** thoả $\boldsymbol{\pi}^\top\mathbf{P} = \boldsymbol{\pi}^\top$, tức $\boldsymbol{\pi}$ là vector riêng của $\mathbf{P}^\top$ với trị riêng 1.

**Định lý.** Xích hữu hạn trạng thái, **bất khả quy** (đi được từ mọi nơi tới mọi nơi) và **không tuần hoàn** thì có đúng một phân phối dừng, và mọi điểm xuất phát đều hội tụ về nó.

Tốc độ do trị riêng có độ lớn thứ hai quyết định: sai số giảm cỡ $\lvert \lambda_2 \rvert^t$ khi $\mathbf{P}$ chéo hoá được. Ở hình trên $\lambda_2 \approx 0.63$. Với PageRank, $\lvert \lambda_2 \rvert \le \alpha$, $\alpha$ là xác suất đi theo link.

### 2.2. Cân bằng chi tiết

```math
\pi_i P_{ij} = \pi_j P_{ji} \quad \text{for all } i, j
```

Lấy tổng theo $i$: $\sum_i \pi_i P_{ij} = \pi_j\sum_i P_{ji} = \pi_j$. Vậy cân bằng chi tiết **đủ** để $\boldsymbol{\pi}$ là phân phối dừng (không phải điều kiện cần).

### 2.3. Metropolis

Cần lấy mẫu từ $p(\mathbf{x}) = \tilde{p}(\mathbf{x})/Z$ mà không biết $Z$, ví dụ hậu nghiệm Bayes.

1. Từ $\mathbf{x}$, đề xuất $\mathbf{y}$ theo luật đối xứng, ví dụ $\mathbf{y} = \mathbf{x} + \mathcal{N}(\mathbf{0}, s^2\mathbf{I})$.
2. Nhận với xác suất $\min(1, \tilde{p}(\mathbf{y})/\tilde{p}(\mathbf{x}))$. Không nhận thì **đứng yên và ghi lại $\mathbf{x}$ thêm lần nữa**.

$Z$ bị triệt tiêu trong tỉ số. Cân bằng chi tiết đúng vì $p(\mathbf{x})\min(1, p(\mathbf{y})/p(\mathbf{x})) = \min(p(\mathbf{x}), p(\mathbf{y}))$ đối xứng theo hai điểm.

![Mật độ đích hai đỉnh, 150 bước đầu của Metropolis đi từ vùng xác suất thấp vào hai đỉnh, và biểu đồ 3D của 19000 mẫu sau trông giống mật độ đích](../figures/phu-luc/markov-mcmc-3d.png)

### 2.4. Lấy mẫu theo tầm quan trọng

Muốn $\mathbb{E}_ p[f]$ nhưng chỉ lấy mẫu được từ $q$:

```math
\mathbb{E}_ p[f(X)] = \mathbb{E}_ q\left[f(X)\frac{p(X)}{q(X)}\right], \qquad q(x) \gt 0 \text{ where } p(x)f(x) \ne 0
```

Rất hiệu quả cho biến cố hiếm. Nguy hiểm khi $q$ có đuôi mỏng hơn $p$: vài trọng số khổng lồ quyết định cả kết quả.

### 2.5. Laplacian của đồ thị

Đồ thị vô hướng có trọng số $W_{ij} \ge 0$, bậc $d_i = \sum_j W_{ij}$. **Laplacian** là $\mathbf{L} = \mathbf{D} - \mathbf{W}$:

```math
\mathbf{x}^\top\mathbf{L}\mathbf{x} = \frac{1}{2}\sum_{i,j} W_{ij}(x_i - x_j)^2 \ge 0
```

Đại lượng này nhỏ khi hai đỉnh nối nhau có giá trị gần nhau. Hệ quả:

- $\mathbf{L}$ nửa xác định dương, và vector toàn 1 ứng với trị riêng 0.
- Số lần lặp của trị riêng 0 bằng số thành phần liên thông.
- Vector riêng thứ hai (vector Fiedler) biến thiên chậm nhất trên đồ thị, nên dấu của nó gợi ý cách cắt đồ thị ở chỗ ít cạnh.

**Phân cụm phổ**: nối mỗi điểm với các láng giềng gần nhất, lấy $K$ vector riêng nhỏ nhất của $\mathbf{L}$, chạy k-means trên các hàng.

![k-means cắt sai hai vầng trăng, đúng 77%; vector riêng thứ hai tách thành hai độ cao và cho kết quả đúng 93%](../figures/phu-luc/markov-phan-cum-pho-3d.png)

Phần sai còn lại nằm ở chỗ hai vầng trăng chạm nhau do nhiễu, đồ thị nối chúng lại.

Bước ngẫu nhiên trên đồ thị có $\mathbf{P} = \mathbf{D}^{-1}\mathbf{W}$, và phân phối dừng tỉ lệ với bậc: $\pi_i = d_i/\sum_j d_j$ (đồ thị liên thông).

## 3. Ví dụ tính tay

**Ví dụ 1.** Hai trạng thái: khách *hoạt động* ở lại với xác suất 0.9, rời đi 0.1. Khách *ngủ đông* quay lại 0.5, ở nguyên 0.5.

- Cân bằng: $0.1\pi_1 = 0.5\pi_2$ và $\pi_1 + \pi_2 = 1$, nên $\boldsymbol{\pi} = (5/6, 1/6)$.
- Vết là 1.4, một trị riêng bằng 1, nên $\lambda_2 = 0.4$.
- Từ khách hoạt động: $(1, 0) \to (0.9, 0.1) \to (0.86, 0.14)$. Sai số ở trạng thái 1: $0.1667 \to 0.0667 \to 0.0267$, mỗi bước nhân 0.4.

**Ví dụ 2.** Đồ thị đường thẳng 1–2–3. Bậc $(1, 2, 1)$. Trị riêng của $\mathbf{L}$ là $0, 1, 3$. Vector riêng thứ hai $(1, 0, -1)/\sqrt{2}$: hai đầu khác dấu, đỉnh giữa bằng 0. Kiểm tra với $\mathbf{x} = (1, 0, -1)$: $\mathbf{x}^\top\mathbf{L}\mathbf{x} = 1 + 1 = 2$, chia $\lVert \mathbf{x} \rVert^2 = 2$ được 1.

## 4. Ứng dụng trong ML và Data Mining

- **Khai thác Web và mạng xã hội.** PageRank xếp hạng trang. Phân cụm phổ tìm cộng đồng.
- **Phân cụm phi lồi.** Khi cụm cong hoặc lồng nhau, k-means sai còn phân cụm phổ và DBSCAN có thể đúng.
- **Suy luận Bayes.** MCMC lấy mẫu hậu nghiệm khi không có dạng đóng. Gibbs sampling là cách thường gặp để huấn luyện LDA.
- **Mạng nơ-ron đồ thị.** Lớp GCN trung bình hoá đặc trưng theo láng giềng bằng một dạng chuẩn hoá của $\mathbf{W}$.

## 5. Code NumPy

```python
import numpy as np

P = np.array([[0.9, 0.1], [0.5, 0.5]])
p = np.array([1., 0.])
for _ in range(50):
    p = p @ P
print("phân phối dừng:", p.round(4), " trị riêng:", np.sort(np.linalg.eigvals(P).real).round(4))

rng = np.random.default_rng(0)
# Metropolis cho mật độ tỉ lệ với exp(-|x|): Laplace, phương sai thật bằng 2
x, S = 0.0, []
for _ in range(200000):
    y = x + rng.normal(0, 2)
    if rng.random() < np.exp(abs(x) - abs(y)):
        x = y
    S.append(x)
S = np.array(S[1000:])
print(f"Metropolis: trung bình {S.mean():.2f}, phương sai {S.var():.2f}")

# P(Z > 4), giá trị đúng 3.167e-05
z = rng.normal(size=100000)
q = rng.normal(4, 1, 100000)
w = np.exp(-q**2 / 2 + (q - 4)**2 / 2)
print(f"trực tiếp {np.mean(z > 4):.1e}, tầm quan trọng {np.mean((q > 4) * w):.3e}")

W = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
print("trị riêng Laplacian 1-2-3:", np.linalg.eigvalsh(np.diag(W.sum(1)) - W).round(4) + 0.0)

# Hai tam giác nối bằng một cạnh
W = np.zeros((6, 6))
for i, j in ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)):
    W[i, j] = W[j, i] = 1
v = np.linalg.eigh(np.diag(W.sum(1)) - W)[1][:, 1]
print("vector Fiedler:", (v * np.sign(v[0])).round(2))
```

```text
phân phối dừng: [0.8333 0.1667]  trị riêng: [0.4 1. ]
Metropolis: trung bình 0.01, phương sai 1.98
trực tiếp 5.0e-05, tầm quan trọng 3.178e-05
trị riêng Laplacian 1-2-3: [0. 1. 3.]
vector Fiedler: [ 0.46  0.46  0.26 -0.26 -0.46 -0.46]
```

Dấu của vector Fiedler tách đúng hai tam giác.

## 6. Lỗi thường gặp

- Lẫn quy ước hàng và cột. Kiểm tra tổng hàng hay tổng cột bằng 1.
- Bỏ qua các bước bị từ chối trong Metropolis: mẫu sẽ sai phân phối.
- Tính sai số chuẩn của MCMC như mẫu độc lập. Mẫu liên tiếp tương quan nên cỡ mẫu hiệu dụng nhỏ hơn nhiều.
- Tin rằng xích đã hội tụ vì đồ thị trông ổn. Xích có thể kẹt ở một đỉnh, nên chạy nhiều xích từ nhiều điểm.
- Phân cụm phổ với đồ thị rời thành nhiều mảnh: trị riêng 0 lặp lại nên vector riêng thứ hai không xác định duy nhất. Lúc đó dùng luôn các thành phần liên thông hoặc tăng số láng giềng.

## 7. Bài tập

**Bài 1.** Xích hai trạng thái luôn đổi chỗ ($P_{12} = P_{21} = 1$). Có phân phối dừng không? Có hội tụ không?

<details>
<summary>Lời giải</summary>

Phân phối dừng là $(0.5, 0.5)$. Từ $(1, 0)$ xích nhảy qua lại mãi, không hội tụ, vì nó có chu kỳ 2 và $\lambda_2 = -1$.

</details>

**Bài 2.** Metropolis đang ở điểm có $\tilde{p} = 0.4$, đề xuất điểm có $\tilde{p} = 0.1$. Xác suất nhận? Còn chiều ngược lại?

<details>
<summary>Lời giải</summary>

$0.1/0.4 = 0.25$. Chiều ngược lại tỉ số bằng 4 nên luôn nhận.

</details>

**Bài 3.** Chứng minh $\mathbf{x}^\top\mathbf{L}\mathbf{x} = \frac{1}{2}\sum_{i,j} W_{ij}(x_i - x_j)^2$.

<details>
<summary>Lời giải</summary>

Khai triển vế phải: $\frac{1}{2}\sum_{i,j} W_{ij}(x_i^2 + x_j^2) - \sum_{i,j} W_{ij}x_ix_j$. Vì $\mathbf{W}$ đối xứng, số hạng đầu bằng $\sum_i d_i x_i^2$. Kết quả là $\mathbf{x}^\top\mathbf{D}\mathbf{x} - \mathbf{x}^\top\mathbf{W}\mathbf{x}$.

</details>

**Bài 4.** Bước ngẫu nhiên trên đồ thị 1–2–3. Tìm phân phối dừng và kiểm tra cân bằng chi tiết giữa đỉnh 1 và 2.

<details>
<summary>Lời giải</summary>

Bậc $(1, 2, 1)$ nên $\boldsymbol{\pi} = (0.25, 0.5, 0.25)$. $\pi_1P_{12} = 0.25 \times 1$ và $\pi_2P_{21} = 0.5 \times 0.5$, bằng nhau. Lưu ý xích này có chu kỳ 2 nên không hội tụ nếu không thêm xác suất đứng yên.

</details>

## 8. Tóm tắt

| Khái niệm | Công thức | Điều kiện |
|---|---|---|
| Phân phối dừng | $\boldsymbol{\pi}^\top\mathbf{P} = \boldsymbol{\pi}^\top$ | duy nhất nếu bất khả quy, hữu hạn |
| Tốc độ hội tụ | $\sim \lvert \lambda_2 \rvert^t$ | thêm không tuần hoàn, chéo hoá được |
| Cân bằng chi tiết | $\pi_iP_{ij} = \pi_jP_{ji}$ | đủ, không cần |
| Metropolis | $\min(1, \tilde{p}(\mathbf{y})/\tilde{p}(\mathbf{x}))$ | đề xuất đối xứng |
| Laplacian | $\mathbf{x}^\top\mathbf{L}\mathbf{x} = \frac{1}{2}\sum_{i,j} W_{ij}(x_i - x_j)^2$ | $\mathbf{W}$ đối xứng, không âm |

## 9. Đọc thêm

- [PageRank](http://ilpubs.stanford.edu:8090/422/): Page, Brin, Motwani, Winograd.
- [Hastings70](https://doi.org/10.1093/biomet/57.1.97): dạng tổng quát của Metropolis.
- [vonLuxburg07](https://arxiv.org/abs/0711.0189): hướng dẫn về phân cụm phổ.

---

[Lộ trình](../lo-trinh.md) · [Bảng công thức](bang-cong-thuc.md) · Liên quan: [Khoảng cách và số chiều](khoang-cach-va-so-chieu.md), [EM và mô hình trộn](em-mo-hinh-tron.md)
