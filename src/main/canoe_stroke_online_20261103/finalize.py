"""Numerical checks and canonical experiment records for the first causal prototype."""
from pathlib import Path
import csv,json,hashlib,shutil,importlib.metadata
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];ID='20261103_canoe_stroke_online_v1';RUN=ROOT/'runs'/ID
p=pd.read_csv(RUN/'predictions/comparison_all.csv');m=pd.read_csv(RUN/'metrics.csv');meta=json.loads((RUN/'metrics.json').read_text())
checks=[]
for wid in ['w1','w2','w3','pooled']:
    s=p[p.eligible] if wid=='pooled' else p[(p.watch==wid)&p.eligible]
    for method in ['stroke_raw','stroke_median3','causal12','offline12']:
        v=s[s[method].notna()];r=m[(m.watch==wid)&(m.method==method)].iloc[0]
        assert len(s)==r.n_eligible and len(v)==r.n_valid
        assert np.isclose((v[method]-v.nk_nearest_spm).abs().mean(),r.mae_spm)
    if wid!='pooled':
        old=pd.read_csv(ROOT/f'runs/20261103_canoe_window_comparison_v1/predictions/{wid}_windows.csv')
        old=old[old.window_s==12];new=p[p.watch==wid]
        assert np.allclose(old.imu_spm,new.offline12,equal_nan=True,atol=1e-10)
        assert np.array_equal(old.eligible,new.eligible)
    checks.append(dict(watch=wid,metrics_recomputed=True,baseline_and_eligibility_unchanged=True))
events=[];half=[]
for wid in ['w1','w2','w3']:
    e=pd.read_csv(RUN/f'predictions/{wid}_events.csv');u=pd.read_csv(RUN/f'predictions/{wid}_updates.csv')
    assert (e.publish_s>=e.confirmation_sample_s-1e-9).all()
    assert u.candidate_id.is_unique
    assert np.allclose(u.raw_spm,60/u.interval_s)
    e['watch']=wid;events.append(e)
    s=p[(p.watch==wid)&p.eligible&p.stroke_median3.notna()].copy()
    ratio=s.stroke_median3/s.nk_nearest_spm
    q=s[ratio.between(.45,.60)].copy()
    q['ratio']=ratio[ratio.between(.45,.60)]
    if len(q):
        for _,g in q.groupby((q.watch_time_s.diff().fillna(99)!=2).cumsum()):
            half.append(dict(watch=wid,start_s=float(g.watch_time_s.min()),end_s=float(g.watch_time_s.max()),
                update_points=len(g),span_s=float(g.watch_time_s.max()-g.watch_time_s.min()),
                median_rate_ratio=float(g.ratio.median()),description='IMU/NK rate ratio 0.45-0.60, diagnostic not independently labelled missed strokes'))
pd.DataFrame(half).to_csv(RUN/'predictions/half_rate_diagnostics.csv',index=False)
events=pd.concat(events)
timing=[]
for wid in ['w1','w2','w3']:
    s=events[(events.watch==wid)&(events.status=='stroke')]
    timing.append(dict(watch=wid,n_accepted=len(s),median_peak_confirmation_s=s.confirm_after_peak_s.median(),
        p95_peak_confirmation_s=s.confirm_after_peak_s.quantile(.95),median_packet_wait_s=s.packet_wait_s.median(),
        median_filtered_peak_to_publication_s=(s.publish_s-s.peak_sample_s).median()))
pd.DataFrame(timing).to_csv(RUN/'timing_summary.csv',index=False)
verify=json.loads((RUN/'verification.json').read_text());verify['numerical_checks']=checks
verify['figure_sets_checked']=4
for name in ['01_online_comparison','02_real_stroke_curves','03_synthetic_response','04_event_confirmation']:
    for ext in ['png','pdf','svg']:assert (RUN/f'figures/{name}.{ext}').stat().st_size>1000
(RUN/'verification.json').write_text(json.dumps(verify,ensure_ascii=False,indent=2))
for f in [Path(__file__),ROOT/'scripts/plot/plot_canoe_stroke_online_20261103.py']:
    shutil.copy2(f,RUN/'artifacts'/f.name)
shutil.copy2('/tmp/canoe_stroke_online_20261103.log',RUN/'train.log')
with (RUN/'environment.txt').open('a') as f:f.write('\nPyTorch package '+importlib.metadata.version('torch')+' (not used by DSP)\n')
with (RUN/'command.txt').open('a') as f:
    for path in ['scripts/plot/plot_canoe_stroke_online_20261103.py','src/main/canoe_stroke_online_20261103/finalize.py']:
        f.write('LD_LIBRARY_PATH=/mnt/kayak-lab/conda_envs/kayak/lib /mnt/kayak-lab/conda_envs/kayak/bin/python '+path+'\n')
labels={'stroke_raw':'逐桨原值','stroke_median3':'逐桨＋3间隔平滑','causal12':'因果12秒窗口','offline12':'原离线12秒窗口'}
table=['| 方法 | 有效输出比例 | MAE（桨/分钟） | 共同有效时刻MAE |','| --- | --- | --- | --- |']
for _,r in m[m.watch=='pooled'].iterrows():table.append(f'| {labels[r.method]} | {r.coverage_pct:.2f}% | {r.mae_spm:.3f} | {r.common_all_mae_spm:.3f} |')
body='\n'.join(['# 连续逐桨桨频首版实验','',f'日期：2026-11-03。run_id：`{ID}`。','',
    '## 实现与协议','',
    '100 Hz三轴角速度，过去5点中值＋单向Butterworth 0.2–2 Hz滤波。过去12秒信号每2秒提供轴和周期参考，连续状态机检测负向复位、正峰和峰后幅度下降；每接受一个完整间隔输出60/间隔，并同时给出最多最近3个有效间隔的中位数平滑结果。冷启动先建立12秒周期参考，再等待足够事件。',
    '三人使用同一套预先固定参数，没有按NK误差搜索参数。输入采用冻结重采样值，但逐样本可用时间追溯到插值右端原始样本所在包的到达时刻；结果按确认后可用时刻发布，不倒填。算法前段截断回放的滤波、事件及更新结果逐项完全一致。',
    '先冻结三人预测，再读NK评价。沿用阶段065的1,799个共同可对照时刻、GPS对齐及最近NK参考。比较逐桨原值、逐桨平滑、相同因果滤波的12秒尾窗和原离线居中12秒窗；后者仅作离线参照。误差条件为各自有输出，另有1,752个共同有效时刻比较。','',
    '## 实测结果','',*table,'',
    '逐桨平滑在W1/W2/W3上的MAE分别为1.877/0.747/2.013桨/分钟。整体与因果12秒窗口MAE相当。原始逐桨值更易跳动，平滑后减少尖峰。',
    '关键失败：W1在684–720秒共19个连续评价时刻，逐桨平滑桨频约为NK的一半；此为半频锁定诊断。当前跟踪器接受较长间隔后用近期间隔继续维持周期，缺少针对可靠窗口参考与当前事件周期持续分歧的纠正逻辑。该段已保留在实测图中。首版不能直接替代现有算法。',
    '按30秒完整对照片段保存事件计数差，仅用于诊断。腕部峰和NK计数的相位不同且缺少独立逐桨标注，未计算实测漏桨/重复计数的precision、recall或F1。','',
    '## 响应与时间','',
    '实测接受事件的滤波峰后确认等待中位数W1/W2/W3为0.18/0.13/0.15秒；随后数据包等待中位数约0.50秒。该等待不含滤波相位偏移及相对真实入水动作的偏移，不能称为完整端到端动作延迟。',
    '另用确定性正弦模拟信号测试：60秒由25改为40桨/分钟，100秒停止，无数据包等待。进入40±2并连续保持5秒的起始延迟：逐桨原值2.08秒、逐桨平滑3.58秒、因果12秒窗7.99秒。停桨后约2.59秒清除逐桨旧值，12秒窗约7.99秒清除。这是单一模拟条件下的响应，不是运动员实测响应。','',
    '## 产物与下一步','',
    '预测、逐桨事件、发布时间、计数诊断、因果滤波数组、4组PNG/PDF/SVG、绘图CSV、输入/代码哈希、环境和验证保存在run目录。代码src/main/canoe_stroke_online_20261103；绘图scripts/plot/plot_canoe_stroke_online_20261103.py。无飞书修改、模型训练、随机种子或checkpoint；CPU float64确定性信号处理。GPU状态和依赖已记录。',
    '本次是工程原型验证，可作为后续消融起点，尚不作为逐桨检测准确率结论。下一步优先增加倍/半频纠错及事件周期与参考周期分歧后的重新捕获，再用独立逐桨标注验证；不因本轮NK结果直接重新搜索参数。'])+'\n'
(RUN/'summary.md').write_text(body)
stage=ROOT/'step/066-2026-11-03-canoe-causal-stroke-replay.md';assert not stage.exists();stage.write_text(body.replace('# 连续逐桨桨频首版实验','# 第066阶段：连续逐桨桨频首版实验',1))
brief='\n\n### 2026-11-03 阶段066：连续逐桨因果回放\n\n'+f'完成{ID}：单向滤波＋12秒周期引导＋连续峰确认，实测逐桨平滑覆盖98.61%、MAE1.595桨/分钟，因果12秒窗MAE1.595。模拟25→40响应3.58秒对7.99秒；实测W1存在684–720秒半频锁定，保留失败段，下一步优先倍/半频纠错。保存4组图、逐事件日志和前段因果一致性验证；无训练/checkpoint，未改飞书。\n'
for path in [ROOT/'overall.md',ROOT/'experiments/README.md']:
    with path.open('a') as f:f.write(brief)
with (ROOT/'experiments/experiment_registry.csv').open('a',newline='') as f:
    csv.writer(f).writerow([ID,'2026-11-03','causal_stroke_tracking_prototype','canoe_20261030','causal_DSP_peak_state_machine','NA','NO_COMMIT','completed_with_half_rate_failure','','smooth_MAE=1.594561;coverage=98.610339;causal12_MAE=1.594746','','W1 half-rate 684-720s; synthetic response smooth3.58s vs7.99s; no event ground truth; no training/checkpoint; prefix causality verified; no Feishu edits'])
out=ROOT/'paper/results/20261103_canoe_stroke_online';out.mkdir(exist_ok=False)
shutil.copy2(RUN/'metrics.csv',out/'online_cadence_comparison.csv')
hashes={str(f.relative_to(RUN)):hashlib.sha256(f.read_bytes()).hexdigest() for f in RUN.rglob('*') if f.is_file()}
(RUN/'artifact_hashes.json').write_text(json.dumps(hashes,indent=2))
print('Verified causal timing, numerical metrics, baseline equivalence, failure segments and 4 figure sets; stage066 recorded.')
