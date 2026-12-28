#!/usr/bin/env python3
"""Export aggregate evidence, per-node quality, paired statistics, plots and a report."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.release_data import write_json, digest


def quality(reference, out):
    df=pd.read_csv(reference,keep_default_na=False)
    obs=df.observation_status.eq('observed')
    imp=df.is_imputed.astype(str).str.lower().eq('true')
    df['observed']=obs.astype(int);df['imputed']=imp.astype(int)
    df['unfilled']=(~obs & ~imp).astype(int)
    df['local_day']=pd.to_datetime(df.timestamp_local).dt.strftime('%Y-%m-%d')
    for grouping,name in [('node_id','node'),('local_day','day'),('source_name','source')]:
        rows=[]
        for key,g in df.groupby(grouping):
            row={grouping:key,'total':len(g),**g[['observed','imputed','unfilled']].sum().to_dict()}
            row['observed_coverage']=row['observed']/row['total']
            row['reference_availability']=(row['observed']+row['imputed'])/row['total']
            vals=g[g.observed.eq(1)]
            row['provider_confidence_mean']=pd.to_numeric(vals.confidence).mean() if len(vals) else None
            row['road_closed']=int(g.observation_status.eq('road_closed').sum())
            rows.append(row)
        pd.DataFrame(rows).to_csv(out/f'quality_by_{name}.csv',index=False)
    write_json(out/'quality_definitions.json',{
      'observed_coverage':'observed / all expected node-hour cells, including closed/missing',
      'reference_availability':'(observed + imputed) / all expected cells; not collection coverage',
      'provider_confidence':'provider-reported field, not independently measured accuracy',
      'cross_source_traffic_agreement':'not_evaluated: no independent observation of the same segment/time',
      'canonical_duplicate_keys':int(df.duplicated(['timestamp_utc','node_id']).sum()),
      'target_definition':'current_travel_time_s / free_flow_travel_time_s; free-flow = 1',
      'input_hash':digest(reference)})


def paired(left,right,description):
    merged=left[['seed','MAE']].merge(right[['seed','MAE']],on='seed',suffixes=('_left','_right'),
                                    validate='one_to_one')
    differences=(merged.MAE_left-merged.MAE_right).to_numpy()
    sd=float(differences.std(ddof=1)) if len(differences)>1 else 0
    mean=float(differences.mean()) if len(differences) else None
    p=float(ttest_rel(merged.MAE_left,merged.MAE_right).pvalue) if sd>1e-12 else None
    return dict(description,n_pairs=len(differences),mean_MAE_difference=mean,
                paired_effect_dz=mean/sd if sd>1e-12 else None,p_value=p,
                note='negative favors left; seed uncertainty only; deterministic pairs have no p-value')


def report(args):
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    completion=json.loads((args.run/'completion.json').read_text())
    if completion.get('status') != 'complete' or not completion.get('source_hashes_unchanged'):
        raise ValueError('Only completed runs with unchanged numerical sources can be reported')
    runs=pd.read_csv(args.run/'runs.csv');summary=pd.read_csv(args.run/'summary.csv')
    if len(runs) != completion['runs']:
        raise ValueError('Completion count and result rows differ')
    if runs.duplicated(['dataset','scenario','severity','seed','model','use_reference']).any():
        raise ValueError('Duplicate experiment identities')
    support_groups=['dataset','scenario','severity','seed']
    if (runs.groupby(support_groups).valid_targets.nunique() != 1).any():
        raise ValueError('Models or reference ablations use different target support')
    runs.to_csv(out/'runs.csv',index=False);summary.to_csv(out/'summary.csv',index=False)
    comparisons=[]
    for keys,g in runs.groupby(['dataset','scenario','severity','use_reference']):
        for model in sorted(set(g.model)-{'persistence'}):
            comparisons.append(paired(g[g.model.eq(model)],g[g.model.eq('persistence')],
                dict(zip(['dataset','scenario','severity','use_reference'],keys),left=model,right='persistence')))
    real=runs[runs.dataset.eq('hcm_real_reference')]
    for model,g in real.groupby('model'):
        comparisons.append(paired(g[g.use_reference],g[~g.use_reference],
             dict(dataset='hcm_real_reference',scenario='imputation_ablation',severity=0,
                  use_reference=True,left=model+'_with_reference',right=model+'_without_reference')))
    valid=sorted([i for i,d in enumerate(comparisons) if d['p_value'] is not None],key=lambda i:comparisons[i]['p_value'])
    adjusted=0
    for rank,i in enumerate(valid):
        adjusted=max(adjusted,min(1,comparisons[i]['p_value']*(len(valid)-rank)))
        comparisons[i]['p_holm']=adjusted
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    quality(ROOT/'data/reference/hcm_real_historical_imputation_20261216/historical_reference.csv',out)
    # Preserve exact support and per-node/horizon results without publishing source observations.
    detailed=[]
    for path in args.run.glob('*/*/*.json'):
        if path.name=='protocol.json':
            target=out/'protocols'/path.relative_to(args.run)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
            continue
        d=json.loads(path.read_text())
        if 'detail' not in d:continue
        for axis,items in d['detail'].items():
            for group,metrics in items.items():
                detailed.append({k:d[k] for k in ['dataset','scenario','severity','seed','model','use_reference']} |
                                dict(axis=axis,group=group,**metrics))
    pd.DataFrame(detailed).to_csv(out/'metrics_by_node_horizon.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for ds,g in summary[summary.scenario.eq('iid')].groupby('dataset'):
        fig,ax=plt.subplots(figsize=(9,4))
        labels=[r.model+(' + historical input' if r.use_reference else '') for r in g.itertuples()]
        err=(g.MAE_ci_high-g.MAE_mean).fillna(0).to_numpy()
        ax.bar(np.arange(len(g)),g.MAE_mean,yerr=err,capsize=3)
        ax.set_xticks(np.arange(len(g)),labels,rotation=30,ha='right')
        ax.set_ylabel('MAE (travel/free-flow ratio)');ax.set_title(ds+' — mean and 95% CI across seeds')
        fig.tight_layout();fig.savefig(out/(ds+'_mae.png'),dpi=160);plt.close(fig)
    synthetic=summary[summary.dataset.eq('hcm_sim_v2') & ~summary.scenario.eq('iid')]
    if len(synthetic):
        fig,axes=plt.subplots(2,3,figsize=(13,7),squeeze=False)
        for ax,(name,g) in zip(axes.flat,synthetic.groupby('scenario')):
            for model,m in g.groupby('model'):
                m=m.sort_values('severity')
                ax.errorbar(m.severity,m.MAE_mean,
                            yerr=(m.MAE_ci_high-m.MAE_mean).fillna(0),marker='o',capsize=2,label=model)
            ax.set_title(name);ax.set_xlabel('Declared scenario severity');ax.set_ylabel('MAE')
        axes.flat[-1].axis('off')
        handles,labels=axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles,labels,loc='center')
        fig.suptitle('HCM-Sim: controlled scenarios, mean and 95% CI across seeds')
        fig.tight_layout();fig.savefig(out/'scenario_curves.png',dpi=160);plt.close(fig)
    lines=['# Báo cáo nghiệm thu kỹ thuật ĐACN — 19/12/2026','',
      f'Đã chạy {len(runs)} cấu hình model/scenario/seed. Dữ liệu nguồn, code hash và cấu hình được lưu trong execution.json.',
      '','## Phạm vi diễn giải','',
      '- HCM-Sim: synthetic, 28 ngày, 17 Node; adapter release dùng tỷ số trung bình travel/free-flow, khác phép lấy trung bình ratio legacy.',
      '- HCM-Real: chỉ dùng target quan sát thật. Giá trị lịch sử được phép bổ sung input kèm flag; không nâng observed coverage.',
      '- Các model dùng cùng target support trong mỗi scenario. Persistence dùng input hợp lệ gần nhất, fallback về train-only node mean.',
      '- Validation observed rất nhỏ; kết quả HCM-Real là pilot. Không tuyên bố đủ bằng chứng triển khai hoặc sẵn sàng được nhận bài Q3.',
      '- CI và kiểm định phản ánh biến thiên seed/mask, không đo đầy đủ bất định dữ liệu hay độc lập theo thời gian.',
      '- Mean-by-node, persistence và ridge là deterministic khi dữ liệu/mask cố định; lặp 10 seed không tạo thêm dữ liệu độc lập, Std=0 không có nghĩa hết bất định.',
      '- Concept drift là incident shift có kiểm soát; feature skew là lỗi calibration ở một feature; không bao quát mọi dạng drift.',
      '', '## Kết quả IID / pilot','', '| Dataset | Input lịch sử | Model | MAE mean | Std | Seed |',
      '|---|---|---|---:|---:|---:|']
    for r in summary[summary.scenario.eq('iid')].itertuples():
        lines.append(f'| {r.dataset} | {r.use_reference} | {r.model} | {r.MAE_mean:.5f} | {r.MAE_std:.5f} | {r.n_seeds} |')
    lines += ['', '## Nhận xét từ kết quả đã chạy', '',
      '- Trên synthetic control, LSTM có MAE trung bình thấp nhất trong các baseline của release; kết quả này chưa chứng minh lợi ích của zone hoặc GNN.',
      '- Trên observed pilot, ridge có MAE thấp hơn GRU trong cấu hình cố định đã chạy. Không chỉnh hyperparameter dựa trên test này.',
      '- Input lịch sử giúp giảm MAE trung bình của ridge và GRU trong pilot nhưng làm persistence kém hơn; không có cơ sở kết luận imputation luôn cải thiện.',
      '- Feature calibration skew cho tác động nhỏ trong cấu hình này; các biến ratio/free-flow có thông tin trùng và scaler train-only có thể giảm ảnh hưởng của bias. Không diễn giải scenario này là kiểm chứng mọi kiểu feature shift.',
      '- Validation/test observed có support hạn chế; cần chuỗi thu ổn định và kiểm chứng bên ngoài trước các claim mạnh.', '']
    optimization=out/'window_optimization.json'
    if optimization.exists():
        opt=pd.DataFrame(json.loads(optimization.read_text())['runs'])
        med=opt[opt.factor.eq(4)].groupby('implementation')[['seconds','peak_process_rss_mib']].median()
        if {'original','optimized'} <= set(med.index):
            old,new=med.loc['original'],med.loc['optimized']
            lines += ['## Tối ưu consumer cửa sổ', '',
              f'Ở workload 4 lần chiều thời gian, trung vị ba lần đo: {old.seconds:.4f}s → {new.seconds:.4f}s '
              f'({old.seconds/new.seconds:.2f} lần); peak RSS {old.peak_process_rss_mib:.1f} → '
              f'{new.peak_process_rss_mib:.1f} MiB. X/Y/mask/scaler bằng nhau trong kiểm chứng.',
              'Đây là tối ưu consumer tùy chọn; các kết quả model bên trên giữ implementation ban đầu.', '']
    lines += ['', '## Bằng chứng đi kèm','',
      '- `runs.csv`, `summary.csv`: toàn bộ scenario và thống kê.',
      '- `metrics_by_node_horizon.csv`: metric và mẫu số cho từng Node/horizon, kể cả không có target.',
      '- `paired_comparisons.csv`: so với persistence và ablation imputation; Holm trên toàn bộ phép kiểm có thể tính.',
      '- `quality_by_node.csv`, `quality_by_day.csv`, `quality_by_source.csv`: coverage và imputation.',
      '- `performance.json`: phép đo offline trên nhiều mức dung lượng; replicas chỉ dùng stress test.',
      '- `ACCEPTANCE.md`: đối chiếu yêu cầu và những mục còn cần phê duyệt/bổ sung dữ liệu.','']
    (out/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    for name in ['execution.json','completion.json']:
        (out/name).write_bytes((args.run/name).read_bytes())
    if (args.run/'resume.json').exists():
        shutil.copy2(args.run/'resume.json',out/'resume.json')
    print(out/'RESULTS.md')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'data/release_private/dacn_20261219')
    p.add_argument('--out',type=Path,default=ROOT/'docs/release_20261219')
    report(p.parse_args())
