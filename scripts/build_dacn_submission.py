#!/usr/bin/env python3
"""Assemble the exact proposal requirements and a traceable DACN submission report."""
from pathlib import Path
import argparse
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
from benchmark.release_data import digest,write_json


def requirements(proposal):
    root=ET.fromstring(zipfile.ZipFile(proposal).read('word/document.xml'))
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    lines=[''.join(t.text or '' for t in p.findall('.//w:t',ns)).strip()
           for p in root.findall('.//w:p',ns)]
    phase=None;groups={1:[],2:[]}
    for line in lines:
        if line.startswith('ĐỀ TÀI 2'):break
        if line.startswith('NHIỆM VỤ GĐ1'):phase=1;continue
        if line.startswith('NHIỆM VỤ GĐ2'):phase=2;continue
        if line.startswith('TÀI LIỆU THAM KHẢO'):phase=None
        if phase and line.startswith(('Khảo sát','Xác định','Thiết kế','Xây dựng','Cài đặt','Đánh giá','Đóng gói')):
            groups[phase].append(line)
    if (len(groups[1]),len(groups[2]))!=(5,6):raise ValueError('Unexpected proposal structure')
    return [(f'G{phase}.{i+1}',s) for phase in (1,2) for i,s in enumerate(groups[phase])]


def build(args):
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    documents={
      'G1.1':['SOURCE_REGISTER.md','DATA_CARDS.md'],
      'G1.2':['README.md','multisource_join.json','node_interface_demo.json'],
      'G1.3':['README.md','node_quality_five_criteria.json'],
      'G1.4':['README.md','heterogeneity_measured.csv'],
      'G1.5':['partition_reproduction.json','protocols'],
      'G2.1':['multisource_join.json','node_interface_observed_check.json'],
      'G2.2':['node_quality_five_criteria.json','quality_by_static_source.json','quality_by_source.csv','observed_quality.json'],
      'G2.3':['partition_reproduction.json','heterogeneity_measured.csv','summary.csv'],
      'G2.4':['DATA_CARDS.md','validation.json','protocols'],
      'G2.5':['performance.json','window_optimization.json','node_quality_five_criteria.json','node_interface_demo.json'],
      'G2.6':['README.md','reproduction_check.json','archive_check.json','node_interface_demo.json']}
    notes={
      'G1.1':'Có khảo sát camera/sensor/API/bản đồ và hồ sơ nguồn; quyền lịch sử/phát hành TomTom chưa có văn bản trong repo.',
      'G1.2':'Schema versioned; Node/OpenLR/time/source/mask được kiểm tra; OSM zone mới chưa thu thành công.',
      'G1.3':'Giữ UTC grid, mask missing/imputed, manifest và phiên bản; không phục hồi phép đo đã mất.',
      'G1.4':'Có bốn cơ chế yêu cầu và input masking; đây là các trường hợp controlled, không bao phủ mọi loại non-IID.',
      'G1.5':'130 protocol tái sinh, split/mask/scaler/hash khớp; mọi model cùng target support.',
      'G2.1':'NodeDataInterface đọc theo Node và thời gian; bundle routing nối 17 Node với 272 OD; model observed vẫn là pilot.',
      'G2.2':'Đủ năm nhóm tiêu chí theo Node; proxy nguồn được định nghĩa; cross-source traffic accuracy chưa có phép đo độc lập.',
      'G2.3':'Đã chạy hai mức mỗi scenario và 10 seed; 740 lượt model, có measured heterogeneity.',
      'G2.4':'Fixed splits, data cards, metadata và test có trong artifact; raw/CSV TomTom giữ riêng.',
      'G2.5':'Đo batch latency/throughput/RSS/scale, tỷ lệ thiếu/hợp lệ, continuity và identity consistency; không đo network API latency.',
      'G2.6':'Gói demo synthetic độc lập, Node interface, code/config/seed, test giải nén; dependency mới chưa được cài lại từ đầu.'}
    entries=[]
    for ident,text in requirements(args.proposal):
        evidence=documents[ident]
        missing=[p for p in evidence if not (out/p).exists()]
        if missing:raise ValueError(f'{ident}: missing evidence {missing}')
        entries.append({'id':ident,'requirement':text,'technical_status':'implemented_with_declared_limits',
                        'evidence':evidence,'limits':notes[ident]})
    checks={
      'proposal_has_11_requirements':len(entries)==11,
      '740_experiments_complete':json.loads((out/'completion.json').read_text())['runs']==740,
      '130_protocols_regenerated':json.loads((out/'partition_reproduction.json').read_text())['protocols']==130,
      'five_quality_groups_for_17_nodes':len(json.loads((out/'node_quality_five_criteria.json').read_text())['nodes'])==17,
      'node_interface_synthetic_demo':json.loads((out/'node_interface_demo.json').read_text())['status']=='passed',
      'node_interface_observed_check':json.loads((out/'node_interface_observed_check.json').read_text())['status']=='passed',
      'archive_smoke':json.loads((out/'archive_check.json').read_text())['status']=='passed'}
    if not all(checks.values()):raise ValueError(checks)
    write_json(out/'requirements_matrix.json',{'proposal':args.proposal.name,'proposal_sha256':digest(args.proposal),
      'scope':'Đề tài 1, 5 nhiệm vụ GĐ1 + 6 nhiệm vụ GĐ2','requirements':entries,
      'technical_checks':checks,'submission_decision':'requires_instructor_review_of_declared_scope_and_limits',
      'external_open_items':['TomTom account-specific rights','approval of selected source scope','official team size and supervisor acceptance'],
      'not_required_by_this_topic':['FL algorithm training','CityFlow simulation','Q3 journal acceptance']})
    summary=pd.read_csv(out/'summary.csv')
    quality=json.loads((out/'node_quality_five_criteria.json').read_text())
    lines=['# Báo cáo hoàn thiện Đồ án chuyên ngành — Đề tài 1','',
      '**Xây dựng nền tảng dữ liệu giao thông đa nguồn và bộ chuẩn đánh giá non-IID cho kiến trúc Node-Agent**','',
      'Ngày lập: 19/12/2026. Nhóm: Đỗ Hồng Phúc, Nguyễn Ngọc Tôn, Phan Gia Bảo, Phạm Nguyễn Đăng Khoa.',
      'Đây là hồ sơ bàn giao kỹ thuật; giảng viên quyết định nghiệm thu theo phạm vi và các giới hạn được công bố.','',
      '## 1. Mục tiêu và phạm vi','',
      'Xây dựng lớp dữ liệu versioned dùng chung, chuẩn hóa thời gian/Node/nguồn/chất lượng, cung cấp giao diện đọc dữ liệu cho Node-Agent và benchmark non-IID có thể tái lập. Không cần huấn luyện FL hoặc xây hệ điều khiển đèn tín hiệu để đáp ứng phạm vi Đề tài 1.','',
      '## 2. Dữ liệu và tích hợp','',
      'HCM-Sim có 28 ngày, 2.688 snapshot, 17 Node; phần traffic là synthetic. OSM/OSRM cung cấp static artifacts. HCM-Real là pilot TomTom; snapshot tham khảo có 6.698 ô Node–giờ, trong đó 2.666 quan sát thật, 3.244 ô input có thể điền từ lịch sử, 788 ô còn lại không có giá trị tham khảo hoặc là closure.',
      'Giá trị điền khuyết ghép cùng OpenLR/thứ/giờ, chỉ dùng cho input và giữ cờ provenance. Target được chấm chỉ là quan sát thật. Tỷ lệ quan sát thực là 39,8%; không đổi tỷ lệ này bằng imputation.',
      'Node bundle kiểm tra registry hash và OpenLR ở hai đầu 272 cặp OD. NodeDataInterface đọc theo Node và khoảng UTC, trả input_available/input_imputed/target_valid. OSM zone mới chưa thu được do lỗi dịch vụ; static zone legacy chỉ dùng ở synthetic, không gán giả cho observed.','',
      '## 3. Protocol và các kịch bản','',
      'Split chronological, purge gap đủ loại mọi raw timestamp chồng lấn; scaler chỉ fit train. Có quantity skew, feature calibration skew, temporal shift, incident/concept drift và input masking; mỗi cơ chế hai mức, 10 seed. Đã tái sinh 130 protocol với exact split/scaler/mask/hash khớp.',
      'Baseline gồm mean-by-node, persistence có fallback train-only, ridge và GRU; synthetic thêm GCN-GRU/LSTM. 740 lượt model đã hoàn tất. Feature calibration skew có thể bị giảm tác động bởi chuẩn hóa và feature trùng; incident drift chỉ đại diện một cơ chế controlled.','',
      '## 4. Đo chất lượng và hiệu năng','',
      'Báo cáo đủ năm nhóm completeness, validity, consistency, freshness, source reliability theo từng Node. Từng phép đo có mẫu số; không gộp điểm của các nguồn/dataset khác nhau để suy ra độ chính xác traffic. Provider confidence và retrieval success proxy không thay thế kiểm chứng độc lập.',
      f'Đọc CSV canonical, kiểm tra và sinh báo cáo năm nhóm cho 17 Node mất {quality["batch_processing_seconds"]:.3f} giây ở lượt đo lưu trong JSON. Đây là thời gian xử lý batch nội bộ, không phải độ trễ API.',
      'Scale test có 5 cấu hình, 3 lần lặp mỗi cấu hình, tăng thời gian dữ liệu lên 4 lần hoặc tăng từ 17 lên 68 Node bằng synthetic replication. Có wall-clock, throughput và peak RSS; dữ liệu replication không được gọi là quan sát mới.',
      'Consumer cửa sổ tối ưu đã kiểm tra X/Y/mask/scaler tương đương; bảng tốc độ/RSS chi tiết nằm trong window_optimization.json.','',
      '## 5. Kết quả thực nghiệm','',
      '| Dataset | Input lịch sử | Baseline | MAE trung bình | Độ lệch chuẩn seed |',
      '|---|---|---|---:|---:|']
    for r in summary[summary.scenario.eq('iid')].itertuples():
        lines.append(f'| {r.dataset} | {r.use_reference} | {r.model} | {r.MAE_mean:.5f} | {r.MAE_std:.5f} |')
    lines+=['','Kết quả HCM-Real có validation ít target và một Node không có test target. Đây là pilot; input lịch sử không giúp mọi baseline. Các baseline deterministic lặp seed có Std=0 nhưng không làm tăng dữ liệu độc lập.','',
      '## 6. Đối chiếu đủ 11 nhiệm vụ','']
    for e in entries:
        lines += [f'### {e["id"]}', '', e['requirement'], '',
                  'Đã triển khai: '+', '.join(e['evidence'])+'.', '', 'Giới hạn: '+e['limits'], '']
    lines+=['## 7. Tái lập và demo','',
      'Từ repo hoặc ZIP đã giải nén: `python scripts/reproduce_dacn_sample.py`, sau đó `python scripts/demo_dacn_node.py`. Suite toàn repo dùng `python -m pytest -q`; trong ZIP tối giản chạy hai file test_dacn_release.py và test_dacn_submission.py.',
      'Với dữ liệu riêng, chạy audit_dacn_nodes.py, build_dacn_node_bundle.py rồi verify_dacn_partitions.py theo hướng dẫn README. Cấu hình, seed, source hashes, fixed splits và kết quả đều được giữ trong artifact.','',
      '## 8. Những quyết định cần xác nhận ngoài code','',
      '- Quyền dùng/lưu lịch sử/phát hành dữ liệu TomTom theo tài khoản/hợp đồng; phần raw/CSV observed không nằm trong ZIP.',
      '- Giảng viên duyệt lựa chọn nguồn và phạm vi pilot; chưa có camera hay phép đo traffic độc lập cùng đoạn đường/thời điểm.',
      '- Hồ sơ đề xuất ghi 3 sinh viên nhưng liệt kê 4 người; cần thống nhất số lượng chính thức.',
      '- Dữ liệu observed dài hơn, external validation và lựa chọn tạp chí là bước nghiên cứu tiếp theo; việc nhận bài Q3 không là tiêu chí nghiệm thu tự động của release này.','',
      'Tất cả các giới hạn trên được giữ trong hồ sơ bàn giao; không thay phép đo đã thiếu bằng nhãn observed giả.','']
    (out/'SUBMISSION_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Built report and traceability matrix for 11 proposal requirements')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proposal',type=Path,default=next(ROOT.glob('3.*docx')))
    p.add_argument('--out',type=Path,default=ROOT/'docs/release_20261219')
    build(p.parse_args())
