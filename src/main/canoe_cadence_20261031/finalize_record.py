"""Save provenance and append this analysis to the canonical project records."""
from pathlib import Path
import csv,hashlib,json,shutil,subprocess,datetime,sys

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'runs/20261031_canoe_cadence_v1'
META=ROOT/'experiments/canoe_cadence_20261031'
REPORT=ROOT/'paper/results/20261031_canoe_cadence'
STAGE='060-2026-10-31-canoe-cadence-nk-comparison.md'
S=json.loads((RUN/'metrics.json').read_text())
checks=json.loads((RUN/'verification.json').read_text())
assert checks['all_passed']
META.mkdir(exist_ok=True,parents=True)
snapshot=RUN/'artifacts/source_snapshot';snapshot.mkdir(parents=True,exist_ok=True)
source=list((ROOT/'src/main/canoe_cadence_20261031').glob('*.py'))+[ROOT/'scripts/plot/plot_canoe_cadence_20261031.py']
for n in ['build_workbook.mjs','qa_web.mjs']:
 p=META/n
 if p.exists():source.append(p)
source+=list((META/'references').glob('*.py'))
hashes={}
for p in source:
 rel=p.relative_to(ROOT);dest=snapshot/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
 hashes[str(rel)]=hashlib.sha256(p.read_bytes()).hexdigest()
(RUN/'source_hashes.json').write_text(json.dumps(hashes,indent=2,ensure_ascii=False))
raw=json.loads((RUN/'raw_manifest.json').read_text());local=json.loads((META/'source_hashes_local.json').read_text())
rawcheck={'files':len(raw),'local_remote_hashes_equal':all(local[r['path']]==r['sha256'] for r in raw),'preserved_raw_files':True}
assert rawcheck['local_remote_hashes_equal']
for r in raw:
 p=ROOT/'data/raw/canoe_20261030'/r['path']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],p
(RUN/'raw_integrity.json').write_text(json.dumps(rawcheck,indent=2))
config=json.loads((RUN/'detector_config.json').read_text())
config.update(task='single-paddle canoe cadence',data_date='2026-10-30',analysis_date='2026-10-31',run_id=RUN.name,
 sampling={'packet_samples':'uniform between previous and current packet timestamps','resample_hz':100,'sensor_used':'gyro_xyz','speed_source':'watch GPS'},
 spectral={'nfft':8192,'peaks_per_axis':5,'acf_lag_fraction':[.88,1.12],'concentration_half_width_hz':.08,'minimum_intervals':3,'valid_interval_period_fraction':[.6,1.6]},
 alignment={'input':'GPS coordinates only','nk_gap_split_s':6,'offset_grid_s':1,'offset_non_decrease_tolerance_s':2,'distance_cap_m':100,'max_block_weight':20,'offset_change_penalty':.05,'refinement_half_width_s':1.5,'method':'ordered dynamic programming; constant offset per block'},
 evaluation={'active_watch_speed_mps':1.5,'primary_window_s':20,'primary_overlap':False,'block_max_p90_gps_distance_m':15,'minimum_block_rows':5,'minimum_window_nk_rows':4,'nk_reducer':'median exported stroke rate in same window','detector_uses_nk':False},
 seed=None,checkpoint=None,training=False,execution='offline centered windows and zero-phase filter',
 participants=[{k:s[k] for k in ['watch','color','side','wrist','nk']} for s in S])
(RUN/'config.yaml').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
cmd='''# Executed analysis stages (4080, conda kayak); final GPS alignment replaces constant-offset diagnostic.
cd /mnt/kayak-lab/SLIP/kayak
export LD_LIBRARY_PATH=/mnt/kayak-lab/conda_envs/kayak/lib
/mnt/kayak-lab/conda_envs/kayak/bin/python src/main/canoe_cadence_20261031/prepare.py --input data/raw/canoe_20261030 --output runs/20261031_canoe_cadence_v1
/mnt/kayak-lab/conda_envs/kayak/bin/python src/main/canoe_cadence_20261031/detect.py --input runs/20261031_canoe_cadence_v1
/mnt/kayak-lab/conda_envs/kayak/bin/python src/main/canoe_cadence_20261031/align_blocks.py --input runs/20261031_canoe_cadence_v1
/mnt/kayak-lab/conda_envs/kayak/bin/python src/main/canoe_cadence_20261031/evaluate.py --input runs/20261031_canoe_cadence_v1
/mnt/kayak-lab/conda_envs/kayak/bin/python scripts/plot/plot_canoe_cadence_20261031.py --run runs/20261031_canoe_cadence_v1 --output runs/20261031_canoe_cadence_v1/figures
/mnt/kayak-lab/conda_envs/kayak/bin/python src/main/canoe_cadence_20261031/verify.py runs/20261031_canoe_cadence_v1
# Local report and spreadsheet authoring:
# python3 src/main/canoe_cadence_20261031/build_report.py
# bundled Node: outputs/canoe_cadence_20261031/build_workbook.mjs
# bundled Node: outputs/canoe_cadence_20261031/qa_web.mjs
'''
(RUN/'command.txt').write_text(cmd)
branch=subprocess.run(['git','branch','--show-current'],cwd=ROOT,capture_output=True,text=True)
head=subprocess.run(['git','rev-parse','--verify','HEAD'],cwd=ROOT,capture_output=True,text=True)
status=subprocess.run(['git','status','--porcelain'],cwd=ROOT,capture_output=True,text=True)
(RUN/'git_commit.txt').write_text('branch='+branch.stdout.strip()+'\ncommit='+(head.stdout.strip() if head.returncode==0 else 'NO_COMMIT (unborn HEAD)')+'\nworking_tree_dirty='+str(bool(status.stdout.strip()))+'\nsource_sha256=source_hashes.json\n')
(RUN/'git_status.txt').write_text(status.stdout)
shutil.copy2(RUN/'summary.csv',RUN/'metrics.csv')
rowtext='\n'.join(f'| {s["watch"].upper()} | {s["imu_mean_spm"]:.2f} | {s["nk_mean_spm"]:.2f} | {s["mae_spm"]:.2f} | {s["n_windows"]} | {s["active_coverage_pct"]:.1f}% |' for s in S)
summary=f'''# 2026-10-30 划艇单表桨频计算

分析日期：2026-10-31。run_id：`{RUN.name}`。计算和本地图表完成；阿里云发布等待可用SSH登录配置。

| 手表 | IMU共同均值 | NK共同均值 | MAE | 20秒窗口数 | 全程划行输出覆盖 |
| --- | --- | --- | --- | --- | --- |
{rowtext}

桨频和差值单位为次/分。W1左划右腕上手，对应橙色NK；W2右划左腕上手，对应黄色NK；W3右划左腕上手，对应黑色NK。

使用三轴陀螺仪的频谱、自相关和峰间隔估计单桨周期；20秒居中窗口，每2秒更新。三人使用共同参数。与旧皮艇脚本的主要变化是按单桨完整周期换算60/T，不使用双桨乘2。NK仅在GPS时间对应和结果评价阶段读取。全部数据用于这次测量比较，没有模型拟合、训练/验证划分、随机种子或checkpoint。

主对比为不重叠20秒窗口；GPS块对应和速度条件详见config.yaml。共182个可比较窗口，另有W3一个符合匹配及速度条件的主窗口未输出IMU桨频。全程输出覆盖分母为所有速度达到阈值的2秒更新点，记录头尾不满20秒窗口不估计。

原始25文件已核对SHA256；W2额外4段早期记录留在清单，主分析采用下午连续主训练记录。W3日历异常按用户确认采集日及相对时间计算。最初常数偏移无法解释NK累计时间与GPS轨迹，诊断文件保留；分段GPS实现的初版尾部范围约束修正后重新对齐，初版日志保留于align_blocks_initial.log。检测器没有按NK误差重新选参数。文件回传曾超时，重试后完成。

计算环境：4080机器、conda kayak，scipy CPU float64确定性信号处理，无神经模型批量推理；执行前GPU状态保存于environment.txt。20/25/40/60/90次/分合成周期测试、静止无输出测试、主表MAE/RMSE复算、窗口不重叠及时间单调检查通过，见verification.json。源码与环境见artifacts/source_snapshot、source_hashes.json和environment.txt。

输出：summary.csv、comparison_all.csv、minute_summary_all.csv、alignment_blocks_all.csv、各表IMU与NK逐行记录、10组PNG/SVG。完整重采样及滤波NPZ保存在4080 run各手表目录。图表网页和Excel位于paper/results/20261031_canoe_cadence。

本次结果支持上手佩戴时的20秒桨频测量。论文可用数字为本次三人的窗口级NK一致性；下一次测量可在同人同段增加上下手同时佩戴和独立逐桨时间标记，直接比较佩戴位置及动态变化。
'''
(RUN/'summary.md').write_text(summary)
stage=f'''# 第060阶段：2026-10-30单桨划艇手表桨频与NK对比

日期：2026-10-31（Asia/Shanghai）。用户最终确认项目名称为划艇（Canoe，单桨）。

{summary.split('分析日期：',1)[1].split('| 手表',1)[0]}

## 结果

| 手表 | IMU共同均值 | NK共同均值 | MAE | 20秒窗口数 | 全程输出覆盖 |
| --- | --- | --- | --- | --- | --- |
{rowtext}

单位：次/分；共同窗口互不重叠。W1左划右腕上手；W2、W3右划左腕上手。使用三表同一IMU-only参数；周期换算60/T。GPS分块独立完成时间对应，NK导出桨频只用于结果比较。

## 执行与产物

- 原始数据：本机`数据/20261030`，4080只读副本`data/raw/canoe_20261030`；25文件哈希一致。
- 源码：`src/main/canoe_cadence_20261031`；绘图：`scripts/plot/plot_canoe_cadence_20261031.py`。
- run：`runs/20261031_canoe_cadence_v1`；参数、执行命令、环境、原始/源码哈希、逐窗口输出、时间匹配、复核结果及快照完整保存。
- 10组PNG/SVG、3表Excel、全部CSV及打包下载：[图文报告](../paper/results/20261031_canoe_cadence/report.md)，[网页](../paper/results/20261031_canoe_cadence/index.html)。
- 数值复核和浏览器电脑/手机显示检查通过。此阶段是离线信号处理，没有训练、checkpoint或随机模型推理。
- 初始常数对齐及初版分段尾部约束诊断保留；最后使用GPS分段结果，检测参数保持相同。W2的NK覆盖后半程；W3设备日历无效，使用相对时间。

## 下一步

阿里云`47.101.210.43`现有报告站可访问；本机默认密钥登录失败，已请求可用SSH别名或私钥路径。发布内容已完成，待取得访问后沿用原报告站登录保护。后续采集可做同人上下手同时佩戴对照。
'''
backup=ROOT/'experiments/document_maintenance/2026-10-31-stage060'
backup.mkdir(parents=True,exist_ok=True)
for rel in ['overall.md','experiments/README.md','experiments/experiment_registry.csv']:
 p=ROOT/rel;b=backup/p.name
 if not b.exists():shutil.copy2(p,b)
stagepath=ROOT/'step'/STAGE
if stagepath.exists() and '单桨划艇手表桨频' not in stagepath.read_text():raise RuntimeError('Stage060 already assigned elsewhere')
stagepath.write_text(stage)
headline='第 060 阶段：单桨划艇手表桨频与NK对比'
entry=f'''## 2026-10-31 {headline}

W1/W2/W3在共同20秒窗口内的MAE为0.55/0.34/0.56次/分，75/50/57窗；全程划行输出覆盖95.2%/93.8%/88.7%。使用陀螺仪周期检测、GPS分段时间对应，10组图、Excel及CSV已完成；代码与复核保存。阿里云发布等待可用SSH配置。[阶段060](../step/{STAGE}) · [报告](../paper/results/20261031_canoe_cadence/report.md)。

'''
p=ROOT/'experiments/README.md';txt=p.read_text()
if headline not in txt:txt=txt.replace('# Experiment registry\n','# Experiment registry\n\n'+entry,1);p.write_text(txt)
p=ROOT/'overall.md';txt=p.read_text()
if headline not in txt:
 txt+='\n\n'+entry.replace('../step/','step/').replace('../paper/','paper/')+'本次完成单桨上手桨频测量及NK一致性评价，记录时间问题已通过GPS分段处理。下一步先完成原站点发布，再按研究需求采集上下手同步对照；本阶段结果独立保存。\n'
 txt=txt.replace('更新日期：2026-10-30（Asia/Shanghai；第 059 阶段，输出概率修正完成并独立审计；稿件仍为 v11）','更新日期：2026-10-31（Asia/Shanghai；第060阶段划艇桨频计算与报告完成，阿里云发布待SSH配置；稿件仍为v11）')
 p.write_text(txt)
p=ROOT/'experiments/experiment_registry.csv'
with p.open(newline='') as f: reader=csv.DictReader(f);fields=reader.fieldnames;found=any(r['run_id']==RUN.name for r in reader)
if not found:
 with p.open('a',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writerow(dict(run_id=RUN.name,date='2026-10-31',experiment='canoe_cadence_nk_comparison',dataset='canoe_20261030',model='IMU periodicity imu-canoe-v1',seed='NA',git_commit='NO_COMMIT',status='analysis_completed',best_val_metric='',test_metric='MAE w1=0.552715;w2=0.342620;w3=0.558057 spm',checkpoint='',notes='Offline CPU float64 signal processing; GPS-only piecewise alignment; n=75/50/57 nonoverlapping20s; no model training; web prepared, Aliyun pending SSH'))
print(json.dumps({'stage':STAGE,'raw':rawcheck,'source_files':len(hashes),'registry_existing':found},ensure_ascii=False))
