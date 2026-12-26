# Toán cho Machine Learning trong 30 ngày

Khoá tự học bằng tiếng Việt về đại số tuyến tính, giải tích, xác suất, thống kê và tối ưu. Mỗi ngày một bài: trực giác bằng hình, định nghĩa chính xác, ví dụ tính tay, code NumPy, bài tập có lời giải. Khái niệm nào cũng được chỉ rõ nằm ở đâu trong mô hình ML.

**Dành cho:** học viên cao học ngành CNTT và người đã biết lập trình Python cơ bản, từng học toán đại học nhưng cần học lại có hệ thống.

![Bốn ô: ma trận biến lưới vuông thành lưới bình hành; gradient vuông góc với đường mức; phân phối chuẩn với vùng 68.3% và 95.4%; hai quỹ đạo gradient descent với tốc độ học khác nhau](figures/chung/tong-quan-khoa-hoc.png)

## Nội dung

| Phần | Ngày | Chủ đề | Kết quả |
|---|---|---|---|
| [Tuần 1](tuan-1-dai-so-tuyen-tinh/README.md) | 01–07 | Đại số tuyến tính | Hiểu hồi quy tuyến tính, SVD và PCA |
| [Tuần 2](tuan-2-giai-tich/README.md) | 08–14 | Giải tích | Tự viết được backpropagation |
| [Tuần 3](tuan-3-xac-suat/README.md) | 15–21 | Xác suất | Hiểu Bayes, Gauss nhiều chiều, cross-entropy |
| [Tuần 4](tuan-4-thong-ke-toi-uu/README.md) | 22–28 | Thống kê và tối ưu | So sánh mô hình đúng cách, hiểu SGD và Adam |
| Tổng kết | 29–30 | [Dự án NumPy](phu-luc/ngay-29-du-an-tong-hop.md), [đề ôn cuối khoá](phu-luc/ngay-30-on-tap-cuoi-khoa.md) | Ghép cả bốn tuần thành một pipeline |

Đọc thêm: 8 bài phụ lục nối toán với môn Data Mining, có hình 2D và 3D: [biến đổi dữ liệu và phân phối](phu-luc/bien-doi-du-lieu-va-phan-phoi.md), [ổn định số](phu-luc/on-dinh-so.md), [khoảng cách và số chiều](phu-luc/khoang-cach-va-so-chieu.md), [EM và mô hình trộn Gauss](phu-luc/em-mo-hinh-tron.md), [thông tin Fisher, Spearman, ANOVA](phu-luc/thong-tin-fisher-spearman-anova.md), [Lasso và tối ưu không trơn](phu-luc/lasso-duoi-gradient.md), [đối ngẫu, kernel và SVM](phu-luc/kernel-doi-ngau-svm.md), [xích Markov, MCMC và phân cụm phổ](phu-luc/xich-markov-va-do-thi.md). Nên đọc bài nào sau ngày nào: xem [lộ trình](lo-trinh.md#phụ-lục-đọc-thêm).

Danh sách từng bài: [lộ trình 30 ngày](lo-trinh.md). Tra cứu: [bảng công thức](phu-luc/bang-cong-thuc.md), [ký hiệu](phu-luc/ky-hieu.md), [tài liệu tham khảo](phu-luc/tai-lieu-tham-khao.md).

## Cách học

1. Dành 1.5 đến 2 giờ mỗi ngày, học theo thứ tự vì bài sau dùng lại bài trước.
2. Đọc phần trực giác và xem hình, rồi tự tính lại ví dụ trên giấy.
3. Chạy đoạn code, đổi một con số và đoán kết quả trước khi chạy lại.
4. Làm bài tập trước khi mở lời giải. Cuối tuần làm phần tự kiểm tra ở trang của tuần.

Chưa chắc nên bắt đầu từ đâu? Làm thử [đề ngày 30](phu-luc/ngay-30-on-tap-cuoi-khoa.md): mỗi câu ghi rõ ngày cần ôn nếu sai.

## Cài đặt

Cần Python 3.10 trở lên. Chạy lệnh từ thư mục gốc của repo.

Dùng [uv](https://docs.astral.sh/uv/):

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Hoặc dùng venv có sẵn trong Python:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Trên Windows, kích hoạt môi trường bằng `.venv\Scripts\activate`.

Vẽ lại hình, chạy dự án và kiểm tra tài liệu:

```bash
python scripts/figures/tuan_1.py     # tương tự với tuan_2, tuan_3, tuan_4
python scripts/figures/phu_luc.py    # hình phụ lục biến đổi dữ liệu
python scripts/figures/phu_luc_mo_rong.py    # hình bảy phụ lục còn lại
python scripts/figures/chung.py      # hình tổng quan và hình dự án
python scripts/du_an_ngay_29.py      # dự án ngày 29
python scripts/check_docs.py --run   # link, công thức, output của code
```

## Cấu trúc thư mục

```text
math-for-ml/
├── lo-trinh.md                    lộ trình 30 ngày
├── tuan-1-dai-so-tuyen-tinh/      ngày 01–07
├── tuan-2-giai-tich/              ngày 08–14
├── tuan-3-xac-suat/               ngày 15–21
├── tuan-4-thong-ke-toi-uu/        ngày 22–28
├── phu-luc/                       ngày 29–30, công thức, ký hiệu, tài liệu
├── figures/                       hình PNG do script sinh ra
├── scripts/                       dự án ngày 29, kiểm tra tài liệu
│   └── figures/                   script vẽ hình
└── CONTRIBUTING.md                quy ước viết bài
```

Muốn sửa hoặc thêm bài, đọc [CONTRIBUTING.md](CONTRIBUTING.md) trước.
