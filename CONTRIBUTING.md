# Quy ước viết bài

## Cấu trúc một bài học (`ngay-NN-*.md`)

Tiêu đề `# Ngày NN: ...`, một khối trích dẫn ngắn (học xong làm được gì, cần học trước bài nào), rồi lần lượt các mục:

1. `## 1. Trực giác`: vấn đề ML nào cần khái niệm này, giải thích bằng hình.
2. `## 2. Khái niệm`: định nghĩa chính xác, điều kiện áp dụng, tính chất kèm chứng minh ngắn khi chứng minh giúp hiểu bài.
3. `## 3. Ví dụ tính tay`: số nhỏ, đủ từng bước.
4. `## 4. Ứng dụng trong ML`: chỉ rõ công thức nằm ở đâu trong mô hình thật.
5. `## 5. Code NumPy`: đoạn code tự chạy được, kết quả đặt trong khối `text` ngay sau.
6. `## 6. Lỗi thường gặp`
7. `## 7. Bài tập`: 4 đến 6 bài, từ dễ đến khó, lời giải trong `<details>`.
8. `## 8. Tóm tắt`: bảng công thức cần nhớ.
9. `## 9. Đọc thêm`: chỉ dùng nguồn có trong [`phu-luc/tai-lieu-tham-khao.md`](phu-luc/tai-lieu-tham-khao.md).

Cuối bài có link sang bài trước và bài sau.

## Ngôn ngữ và ký hiệu

- Tiếng Việt, thuật ngữ tiếng Anh trong ngoặc ở lần xuất hiện đầu tiên. Câu ngắn, giải thích ký hiệu trước khi dùng.
- Số thập phân dùng dấu chấm (0.95), giống output của code.
- Ký hiệu theo [`phu-luc/ky-hieu.md`](phu-luc/ky-hieu.md).

## Công thức (để GitHub hiển thị đúng)

- Trong dòng: `$...$`, không để khoảng trắng sát dấu `$`, có khoảng trắng hoặc dấu câu ở hai bên.
- Riêng một dòng: khối code có nhãn `math`, không dùng `$$`.
- Dùng `\lVert x \rVert`, `\lvert x \rvert`, `\mid` thay cho ký tự `|`.
- Không đặt tiếng Việt trong `\text{}`. Không dùng `\operatorname`, `\bm`, `\newcommand`; dùng `\mathrm`, `\mathbf`.
- Trong dòng, dùng `\lt`, `\gt` thay cho `<`, `>`. Không dùng `\begin{...}`, `\\` hay `\%`: đưa ma trận ra khối riêng, hoặc viết theo hàng.
- Trong dòng, chỉ số dưới đặt sau dấu ngoặc phải có khoảng trắng: `\mathbf{a}_ j`, nếu không GitHub hiểu `_` là in nghiêng.
- Không để chữ hoặc dấu nháy dính ngay trước `$`: viết `Poisson $(\lambda)$`.
- Trong `<details>` có công thức trong dòng thì không dùng khối math (GitHub không render). Viết `$\displaystyle ...$` thành một đoạn riêng.
- Trong dòng, viết `\lbrace \rbrace` thay cho `\{ \}`.

## Hình

- Biểu đồ và hình học: vẽ bằng matplotlib trong `scripts/figures/tuan_N.py`, import `style.py`, xuất `figures/tuan-N/ngay-NN-ten.png`. Ít nhất 2 hình mỗi bài, có alt text mô tả nội dung.
- Sơ đồ quy trình hoặc quan hệ khái niệm: Mermaid, nhãn đặt trong ngoặc kép, không viết LaTeX trong nhãn, có `classDef` tô màu.
- Dữ liệu mô phỏng phải ghi "mô phỏng" ngay trên hình và cố định seed.

## Kiểm tra trước khi commit

```bash
python scripts/check_docs.py --run
```
