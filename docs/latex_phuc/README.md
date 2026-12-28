# Chương 1 và Chương 5 — Đỗ Hồng Phúc

Bản viết ngày 24/12/2026, dùng số liệu và phạm vi của hồ sơ bàn giao 19/12/2026. Không có thí nghiệm mới được chạy để tạo hai chương này.

## Các file

- `main.tex`: tài liệu độc lập gồm bìa, mục lục, Chương 1, Chương 5 và tài liệu tham khảo.
- `chuong_1_mo_dau.tex`: phần Mở đầu đã viết thành nội dung báo cáo.
- `chuong_5_ket_luan.tex`: phần Kết luận và hướng phát triển, có bảng tổng kết kết quả.
- `tai_lieu_tham_khao.tex`: ba tài liệu nghiên cứu và các nguồn bằng chứng nội bộ, dùng `thebibliography`.

## Mở trên Overleaf

1. Tạo project mới bằng Upload Project, chọn ZIP đi kèm.
2. Đặt Main document là `main.tex`.
3. Trong Settings, chọn Compiler **XeLaTeX**.
4. Biên dịch; nếu mục lục hoặc trích dẫn chưa hiện đủ, biên dịch lại.

Biên dịch local khi đã cài TeX Live/MiKTeX:

```bash
cd docs/latex_phuc
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

Máy soạn hiện chưa có XeLaTeX/LuaLaTeX/latexmk/Tectonic, nên chưa biên dịch và kiểm tra bố cục PDF. Không có PDF đi kèm. Bộ nguồn dùng tiếng Việt Unicode và chọn Times New Roman nếu sẵn có; nếu không sẽ dùng TeX Gyre Termes.

## Ghép vào báo cáo nhóm

- Copy hai file chương, dùng `\input{chuong_1_mo_dau}` và `\input{chuong_5_ket_luan}` đúng vị trí.
- Để Chương 2–4 của nhóm ở giữa. Khi có đủ chương, bỏ lệnh `\setcounter{chapter}{4}` trong file chính.
- Giữ các package cần thiết: `fontspec`, `amsmath`, `amssymb`, `booktabs`, `tabularx`, `array`, `enumitem`, `xurl`, `hyperref`. Nên dùng XeLaTeX cho toàn bộ báo cáo.
- Hợp nhất các mục `\bibitem` vào một danh mục tham khảo chung; không chèn thêm một môi trường bibliography nếu báo cáo nhóm đã có. Nếu dùng BibTeX/Biber, chuyển các mục sang `.bib` và giữ hoặc ánh xạ các citation key.
- Các liên hệ với Chương 3–4 là theo đề cương nhóm; cần soát lại khi nội dung của các thành viên hoàn tất. Hai bảng tóm tắt ở Chương 5 có thể rút gọn nếu trùng quá nhiều với Chương 4.
- Định dạng hiện tại là mẫu để đọc/ghép, chưa được xác nhận là template chính thức của khoa. Điều chỉnh bìa, lề, font, giãn dòng và kiểu trích dẫn theo mẫu được cấp.

## Lưu ý về nội dung và số liệu

- Số liệu thuộc snapshot/bản bàn giao 19/12, không tự đổi thành số liệu thu đến ngày 24/12.
- HCM-Sim là mô phỏng; TomTom observed và đầu vào bù lịch sử được phân biệt.
- Các giá trị bù không được dùng làm nhãn đánh giá gốc.
- Các bảng tổng kết lấy từ RESULTS.md, không dùng lượt demo hai epoch.
- Các giới hạn về dữ liệu pilot, nguồn, graph, Zone-Aware GNN và FL được giữ đúng phạm vi triển khai.
