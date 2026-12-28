# PHÂN CÔNG VIẾT BÁO CÁO ĐỒ ÁN CHUYÊN NGÀNH

Project: Zone-Aware_GNN — Nền tảng dữ liệu giao thông đa nguồn và benchmark Non-IID phục vụ Node-Agent

Ngày lập: 20/12/2026 | Nhóm: 4 thành viên | Thời gian thực hiện: 7 ngày kể từ ngày nhóm thống nhất bắt đầu.

## 1. Mục tiêu và bố cục báo cáo

Hoàn thiện báo cáo theo cấu trúc năm chương được yêu cầu, mô tả đúng phần đã triển khai và sử dụng kết quả có bằng chứng trong project. Tên thành viên được phân công theo danh sách trong hồ sơ; nhóm có thể điều chỉnh người phụ trách nhưng cần giữ rõ đầu việc và người chốt từng mục.

- Chương 1: Mở đầu.
- Chương 2: Cơ sở lý thuyết.
- Chương 3: Phương pháp nghiên cứu.
- Chương 4: Kết quả và thảo luận.
- Chương 5: Kết luận và hướng phát triển đề tài.
- Tài liệu tham khảo và phụ lục.

Mỗi mục có một người chịu trách nhiệm hoàn thiện. Thành viên phối hợp cung cấp số liệu, hình ảnh hoặc phản biện; người phụ trách chính chịu trách nhiệm chốt nội dung.

## 2. Bảng phân công tổng thể

| Thành viên | Phụ trách chính | Phần phối hợp | Sản phẩm bàn giao |
| --- | --- | --- | --- |
| Đỗ Hồng Phúc | Chương 1, Chương 5 và tổng biên tập | Kiến trúc tổng thể ở Chương 3 | Hai chương, bản báo cáo hợp nhất và ma trận mục tiêu–kết quả |
| Nguyễn Ngọc Tôn | Chương 2 và tài liệu tham khảo | Soát thuật ngữ, công thức và trích dẫn các chương | Chương lý thuyết, bảng ký hiệu, danh mục tài liệu |
| Phan Gia Bảo | Chương 3 | Cung cấp phần chất lượng dữ liệu cho Chương 4 | Phương pháp, sơ đồ pipeline, schema và cấu hình |
| Phạm Nguyễn Đăng Khoa | Chương 4 | Cung cấp kết quả và hạn chế cho Chương 5 | Bảng kết quả, biểu đồ, thảo luận và bằng chứng thực nghiệm |

## 3. Đỗ Hồng Phúc — Chương 1, Chương 5 và tổng biên tập

### 3.1. Chương 1: Mở đầu

- 1.1. Đặt vấn đề: nhu cầu dữ liệu giao thông cho dự báo; khó khăn do nhiều nguồn, dữ liệu thiếu và phân bố không đồng nhất.
- 1.2. Tổng quan nghiên cứu: các hướng về dữ liệu giao thông, dự báo không gian–thời gian, Non-IID và nền tảng phục vụ Node-Agent.
- 1.3. Khoảng trống và bài toán: nhu cầu schema thống nhất, đánh giá chất lượng và benchmark có thể tái lập.
- 1.4. Mục đích và mục tiêu: chuẩn hóa dữ liệu; cung cấp giao diện Node; đánh giá chất lượng; sinh kịch bản Non-IID; so sánh baseline.
- 1.5. Đối tượng và phạm vi: dữ liệu Node–thời gian; HCM-Sim và pilot TomTom; giới hạn triển khai và thực nghiệm.
- 1.6. Đóng góp và bố cục: liệt kê đóng góp có bằng chứng, giới thiệu các chương.

Phối hợp với Tôn để thống nhất tài liệu: Chương 1 tổng hợp nghiên cứu và dẫn tới bài toán; Chương 2 giải thích nền tảng kỹ thuật và công thức.

### 3.2. Chương 5: Kết luận và hướng phát triển

- 5.1. Kết quả đạt được: đối chiếu từng mục tiêu ở mục 1.4 với kết quả Chương 4.
- 5.2. Hạn chế: coverage và độ thưa nhãn của dữ liệu thực, thông tin khu vực, phạm vi đánh giá và quyền chia sẻ dữ liệu.
- 5.3. Hướng phát triển: tăng quan sát thực; bổ sung nguồn phù hợp; thực nghiệm Zone-Aware GNN; triển khai Node-Agent/FL.
- 5.4. Khả năng ứng dụng: nền tảng dữ liệu và benchmark cho nghiên cứu tiếp theo.

### 3.3. Tổng biên tập và tiêu chí hoàn thành

- Ghép đủ năm chương; thống nhất tên đề tài, thuật ngữ, định dạng và đánh số.
- Lập bảng mục tiêu → phương pháp → kết quả → kết luận để kiểm tra tính liên kết.
- Mỗi tuyên bố về kết quả có số liệu hoặc đường dẫn bằng chứng.
- Tổng hợp phụ lục đối chiếu yêu cầu và xuất bản DOCX/PDF cuối cùng.

Nguồn đọc: đề xuất ĐACN gốc; docs/release_20261219/requirements_matrix.json; ACCEPTANCE.md; SUBMISSION_REPORT.md trong cùng thư mục.

## 4. Nguyễn Ngọc Tôn — Chương 2 và tài liệu tham khảo

### 4.1. Chương 2: Cơ sở lý thuyết

- 2.1. Dữ liệu giao thông không gian–thời gian: Node, timestamp, đặc trưng, chuỗi thời gian và graph.
- 2.2. Nguồn dữ liệu: vai trò và giới hạn của TomTom, OSRM, OSM.
- 2.3. Chất lượng và dữ liệu thiếu: completeness, validity, consistency, freshness, reliability; quan sát và bù dữ liệu.
- 2.4. Non-IID: quantity skew, feature skew, temporal shift, concept drift và input masking.
- 2.5. Baseline: mean-by-node, persistence, Ridge, GRU, GCN-GRU và LSTM.
- 2.6. Đánh giá chuỗi thời gian: chronological split, purge gap, data leakage và chuẩn hóa chỉ trên train.
- 2.7. Chỉ số và thống kê: MAE, RMSE, WAPE, trung bình, độ lệch chuẩn và khoảng tin cậy.
- 2.8. Bối cảnh Node-Agent và Zone-Aware GNN: liên hệ với định hướng đề tài và phần đã triển khai.

### 4.2. Sản phẩm và tiêu chí hoàn thành

- Có định nghĩa congestion_ratio, đơn vị đặc trưng và bảng ký hiệu dùng chung.
- Công thức metric nêu rõ chỉ tính trên nhãn hợp lệ; giải thích nguy cơ rò rỉ do cửa sổ chồng lấn.
- Trình bày vai trò của graph trong GCN-GRU và sự khác nhau giữa các baseline.
- Tài liệu tham khảo phải được đọc và xác minh; dùng nguồn gốc của mô hình, phương pháp và dữ liệu.
- Thống nhất một kiểu trích dẫn theo mẫu khoa; soát công thức và thuật ngữ Chương 3–4.

Nguồn hiểu triển khai: benchmark/release_data.py; benchmark/release_experiments.py; docs/release_20261219/DATA_CARDS.md và SOURCE_REGISTER.md. Lý thuyết cần trích dẫn tài liệu gốc tương ứng.

## 5. Phan Gia Bảo — Chương 3 và chất lượng dữ liệu

### 5.1. Chương 3: Phương pháp nghiên cứu

- 3.1. Thiết kế nghiên cứu: câu hỏi nghiên cứu, biến thay đổi và tiêu chí đánh giá.
- 3.2. Kiến trúc hệ thống: từ nguồn dữ liệu đến artifact; trách nhiệm từng module.
- 3.3. Thu thập và quản lý nguồn: định danh Node/OpenLR, timestamp, nguồn gốc, quyền sử dụng và giới hạn chia sẻ.
- 3.4. Chuẩn hóa và chất lượng: schema, đơn vị, lưới thời gian, quy tắc hợp lệ và năm nhóm tiêu chí.
- 3.5. Dữ liệu thiếu: cách chọn tham chiếu lịch sử và các mask observed, input_imputed, input_available, target_valid.
- 3.6. Biểu diễn và giao diện: Series, NPZ/JSON, dữ liệu tĩnh, graph và NodeDataInterface.
- 3.7. Sinh kịch bản Non-IID: thuật toán, mức độ, tập bị tác động và target support.
- 3.8. Thiết lập thực nghiệm: dataset, cửa sổ, split, scaler, model, seed, epoch và early stopping.
- 3.9. Tái lập và hiệu năng: config, protocol, kiểm tra nguồn gốc, test, resume và workload đo.

### 5.2. Ba câu hỏi nghiên cứu đề xuất

- RQ1: Pipeline có chuẩn hóa và cung cấp dữ liệu theo Node với nguồn gốc, chất lượng và trạng thái thiếu rõ ràng không?
- RQ2: Các dạng Non-IID ảnh hưởng thế nào đến sai số của các baseline?
- RQ3: Bù đầu vào bằng lịch sử ảnh hưởng thế nào đến dự báo trên nhãn TomTom quan sát được?

### 5.3. Sản phẩm và tiêu chí hoàn thành

- Một sơ đồ kiến trúc tổng thể và một sơ đồ xử lý dữ liệu thiếu/mask.
- Các bảng: schema; quy mô dữ liệu; kịch bản Non-IID và mức độ; cấu hình thực nghiệm.
- Mô tả đủ để người khác hiểu cách chạy lại; khớp code/config thực tế.
- Cung cấp bảng chất lượng và cách tính cho Khoa đưa vào Chương 4.

Nguồn đọc: benchmark/release_data.py; benchmark/node_interface.py; scripts/build_dacn_node_bundle.py; scripts/audit_dacn_nodes.py; configs/dacn_release.json; các protocol.json đã lưu.

## 6. Phạm Nguyễn Đăng Khoa — Chương 4 và kết quả thực nghiệm

### 6.1. Chương 4: Kết quả và thảo luận

- 4.1. Kết quả triển khai: pipeline, dữ liệu chuẩn hóa, giao diện Node, artifact và test.
- 4.2. Đặc điểm và chất lượng: quy mô, coverage theo Node/thời gian, tỷ lệ thiếu và bù.
- 4.3. Baseline HCM-Sim: so sánh sáu mô hình ở control.
- 4.4. Non-IID: so sánh theo kịch bản, mức độ và mô hình.
- 4.5. TomTom: so sánh bật/tắt bù lịch sử trên cùng tập nhãn đánh giá.
- 4.6. Phân tích Node và horizon: Node khó dự báo, khoảng dự báo và số nhãn hợp lệ.
- 4.7. Hiệu năng và tái lập: thời gian, bộ nhớ, kiểm tra protocol và tối ưu cửa sổ.
- 4.8. Thảo luận: trả lời RQ1–RQ3, giải thích kết quả và giới hạn suy rộng.

### 6.2. Sản phẩm và tiêu chí hoàn thành

- Bảng thống kê dữ liệu; biểu đồ coverage theo Node.
- Bảng MAE/RMSE/WAPE control; biểu đồ theo mức Non-IID.
- Bảng bật/tắt bù lịch sử; biểu đồ theo Node hoặc horizon.
- Bảng hiệu năng/bộ nhớ; bảng câu hỏi nghiên cứu → kết quả → giới hạn.
- Mỗi bảng/hình có nguồn, đơn vị, cấu hình liên quan và đoạn phân tích: kết quả chính, độ chênh, cách giải thích và giới hạn.
- Chỉ dùng bộ kết quả đầy đủ cho kết luận nghiên cứu. Mẫu 400 mốc và lượt demo hai epoch phục vụ minh họa chạy lại.

Nguồn đọc trong docs/release_20261219/: RESULTS.md; summary.csv; paired_comparisons.csv; metrics_by_node_horizon.csv; các báo cáo chất lượng; performance.json; window_optimization.json.

## 7. Lịch hoàn thành trong 7 ngày

| Mốc | Phúc | Tôn | Bảo | Khoa |
| --- | --- | --- | --- | --- |
| Ngày 1 | Chốt mục tiêu, phạm vi, mẫu | Chốt thuật ngữ và nguồn trích dẫn | Chốt kiến trúc, schema, config | Chốt bộ kết quả sử dụng |
| Ngày 2–3 | Viết Chương 1 | Viết Chương 2 | Viết Chương 3, hình/bảng | Viết Chương 4, biểu đồ |
| Ngày 4 | Nháp Chương 5 | Soát công thức, trích dẫn | Chốt phương pháp, chất lượng | Chốt thảo luận, hạn chế |
| Ngày 5 | Ghép báo cáo đầy đủ | Phản biện Chương 3 | Phản biện Chương 4 | Phản biện Chương 1 và 5 |
| Ngày 6 | Chốt nội dung, định dạng | Chốt tài liệu tham khảo | Soát mô tả với code/config | Soát số liệu với artifact |
| Ngày 7 | Xuất DOCX/PDF cuối | Kiểm tra trích dẫn | Kiểm tra phụ lục, demo | Kiểm tra hình/bảng, tập bảo vệ |

Mốc bắt buộc: hết Ngày 4 phải có bản nháp đủ năm chương. Ngày 5–6 ưu tiên sửa nội dung và kiểm tra tính nhất quán. Ngày 7 cả nhóm tập demo và bảo vệ.

## 8. Quy ước chung khi viết và bàn giao

- Phạm vi: nền tảng dữ liệu giao thông đa nguồn và benchmark Non-IID phục vụ Node-Agent.
- Phân biệt HCM-Sim, TomTom quan sát được và dữ liệu bù lịch sử. Giá trị bù chỉ là đầu vào, không biến thành nhãn quan sát của ngày đích.
- Mỗi bảng kết quả ghi rõ dataset, cấu hình, đơn vị và số nhãn được chấm khi phù hợp; đối chiếu artifact trước khi đưa vào báo cáo.
- Các baseline trong bộ thực nghiệm được mô tả đúng. Chỉ kết luận về Zone-Aware GNN khi có thực nghiệm tương ứng.
- Giao diện Node hiện phục vụ đọc dữ liệu; FL phân tán và camera thuộc hướng phát triển nếu chưa được triển khai.
- Provider confidence không thay thế ground truth ngoài thực địa. Nội dung chưa đánh giá phải nêu rõ.
- Dùng Heading của Word, đánh số hình/bảng nhất quán, có chú thích và dẫn nguồn. Chốt quy cách trình bày theo mẫu khoa ngay Ngày 1.
- Khi bàn giao mỗi chương, gửi nội dung chỉnh sửa được, hình gốc, bảng số liệu nguồn, danh sách trích dẫn và các điểm còn cần xác nhận.

## 9. Phụ lục và kiểm tra trước khi nộp

- Bảo: schema, config, hướng dẫn chạy và demo.
- Khoa: bảng kết quả chi tiết, số nhãn hợp lệ, biểu đồ và bằng chứng thực nghiệm.
- Tôn: bảng ký hiệu và tài liệu tham khảo.
- Phúc: ma trận đáp ứng yêu cầu và bản hợp nhất cuối.

Checklist chung: đủ năm chương; mục tiêu khớp kết quả/kết luận; số liệu có nguồn; dữ liệu bù được ghi đúng; hình/bảng đọc được; trích dẫn đầy đủ; phụ lục mở được; DOCX/PDF nhất quán; mọi giới hạn được trình bày rõ.

Ưu tiên ngày đầu: chốt mục tiêu Chương 1 và bộ số liệu Chương 4 để cả bốn người viết cùng một phạm vi.
