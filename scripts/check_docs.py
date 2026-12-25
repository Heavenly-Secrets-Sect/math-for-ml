"""Kiểm tra bài học: link nội bộ, hình, công thức, cấu trúc.

python scripts/check_docs.py [--run] [đường dẫn .md hoặc thư mục ...]
--run: chạy thêm mọi khối ```python và so với khối ```text ngay sau nó.
"""
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ["Trực giác", "Khái niệm", "Ví dụ tính tay", "Ứng dụng trong ML",
            "Code NumPy", "Lỗi thường gặp", "Bài tập", "Tóm tắt", "Đọc thêm"]


def check(path, run):
    errs, text = [], path.read_text(encoding="utf-8")
    if len(re.findall(r"^\s*```", text, re.M)) % 2:
        errs.append("số dấu ``` lẻ")
    prose = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
    prose = re.sub(r"`[^`\n]*`", "", prose)
    if "$$" in prose:
        errs.append("dùng khối ```math thay cho $$")
    for n, line in enumerate(prose.splitlines(), 1):
        if line.count("$") % 2:
            errs.append(f"số dấu $ lẻ: {line[:80]}")
        for m in re.findall(r"\$([^$]+)\$", line):
            if line.lstrip().startswith("|") and "|" in m:
                errs.append(f"ký tự | trong công thức nằm trong bảng: {m}")
            if m != m.strip():
                errs.append(f"thừa khoảng trắng sát dấu $: {m!r}")
            if re.search(r"[<>]|\\\\|\\begin|\\%|[}\])]_(?! )", m):
                errs.append(f"GitHub hiển thị sai (xem CONTRIBUTING.md): {m[:80]}")
        for m in re.finditer(r"\$[^$]+\$", line):
            if m.start() and re.match(r"[\w\"“]", line[m.start() - 1]):
                errs.append(f"ký tự dính trước dấu $: {line[max(0, m.start() - 15):m.end()]}")
    for d in re.findall(r"<details>.*?</details>", text, re.S):
        rest = re.sub(r"`[^`\n]*`", "", re.sub(r"^```.*?^```", "", d, flags=re.M | re.S))
        if "```math" in d and "$" in rest:
            errs.append(f"khối math trong <details> có công thức trong dòng: {d[40:110]!r}")
    for target in re.findall(r"\]\(([^)\s]+)\)", prose):
        if not re.match(r"https?:|mailto:|#", target):
            if not (path.parent / target.split("#")[0]).exists():
                errs.append(f"link hỏng: {target}")
    if path.name.startswith("ngay-") and "on-tap" not in path.name:
        heads = re.findall(r"^## (.+)$", prose, re.M)
        errs += [f"thiếu mục: {s}" for s in SECTIONS if not any(s in h for h in heads)]
        if "![" not in prose:
            errs.append("chưa có hình")
    if run:
        for code, _, want in re.findall(
                r"^```python\n(.*?)^```\n(\s*^```text\n(.*?)^```)?", text, re.M | re.S):
            with tempfile.TemporaryDirectory() as d:
                r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                                   text=True, cwd=d, timeout=60)
            if r.returncode:
                errs.append("code lỗi: " + r.stderr.strip().splitlines()[-1])
            elif want and r.stdout.split() != want.split():
                errs.append(f"output khác tài liệu, thực tế là:\n{r.stdout}")
    return errs


def main():
    run = "--run" in sys.argv
    args = [Path(a).resolve() for a in sys.argv[1:] if a != "--run"] or [ROOT]
    files = [f for a in args for f in ([a] if a.is_file() else sorted(a.rglob("*.md")))
             if ".venv" not in f.parts]
    bad = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda f: check(f, run), files))
    for f, errs in zip(files, results):
        for e in errs:
            bad += 1
            print(f"{f.relative_to(ROOT)}: {e}")
    print(f"{len(files)} file, {bad} lỗi")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
