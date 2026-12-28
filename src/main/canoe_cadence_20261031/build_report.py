"""Build the published report from frozen CSV/JSON results."""
from pathlib import Path
import csv,json,html,shutil,zipfile

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'runs/20261031_canoe_cadence_v1'
OUT=ROOT/'paper/results/20261031_canoe_cadence'
OUT.mkdir(parents=True,exist_ok=True)
for d in ['figures','downloads','details']: (OUT/d).mkdir(exist_ok=True)
S=json.loads((RUN/'metrics.json').read_text());A=json.loads((RUN/'audit.json').read_text())

def num(x):return f'{float(x):.2f}'
def dur(x):return f'{int(float(x))//60}分{int(float(x))%60:02d}秒'
def table(headers,rows):
 return '<div class="table-wrap"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def fig(name,caption):return f'<figure><a href="figures/{name}.svg" target="_blank"><img src="figures/{name}.png" alt="{html.escape(caption)}" loading="lazy"></a><figcaption>{caption} · 点击查看矢量图</figcaption></figure>'
def mdtable(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)

for p in (RUN/'figures').glob('*'):
 if p.suffix in ['.png','.svg']:shutil.copy2(p,OUT/'figures'/p.name)
for name in ['summary.csv','comparison_all.csv','minute_summary_all.csv','alignment_blocks_all.csv','metrics.json','detector_config.json']:
 shutil.copy2(RUN/name,OUT/'downloads'/name)
for s in S:
 w=s['watch']
 for name in ['comparison_2s.csv','minute_summary.csv','nk_gps_matched.csv','imu_cadence_2s.csv','waveform_figure_data.csv']:
  shutil.copy2(RUN/w/name,OUT/'downloads'/f'{w}_{name}')

mapping=[[s['watch'].upper(),s['color'],s['side']+'侧',s['wrist']+'手腕 · 上手',s['nk'],dur(s['duration_s'])] for s in S]
head=['运动员','共同窗口 IMU','共同窗口 NK','平均绝对差','平均偏差','20秒窗口数','差值≤2次/分']
rows=[[s['watch'].upper(),num(s['imu_mean_spm']),num(s['nk_mean_spm']),num(s['mae_spm']),f"{s['bias_spm']:+.2f}",s['n_windows'],f"{s['within_2_spm_pct']:.1f}%"] for s in S]
fullhead=['运动员','划行时间','桨频输出时间','输出覆盖','全程平均桨频','桨频中位数','中间80%范围']
fullrows=[[s['watch'].upper(),dur(s['active_duration_s']),dur(s['imu_periodic_duration_s']),f"{s['active_coverage_pct']:.1f}%",num(s['full_active_imu_mean_spm']),num(s['full_active_imu_median_spm']),f"{s['full_active_imu_p10_spm']:.2f}–{s['full_active_imu_p90_spm']:.2f}"] for s in S]
alignrows=[]
for s in S:
 a=A[s['watch']]['piecewise_alignment']
 alignrows.append([s['watch'].upper(),s['nk_raw_rows'],a['blocks'],f"{a['watch_start_s']/60:.2f}",num(a['gps_median_m']),num(a['gps_p90_m']),num(s['actual_gyro_hz'])])

lead='三名运动员均采用上手佩戴。共同20秒窗口内，IMU与NK的平均绝对差分别为0.55、0.34、0.56次/分；全程划行中的桨频输出覆盖分别为95.2%、93.8%、88.7%。'
method=[
 '一桨定义为单桨完成一次入水、推进、出水与恢复。桨频＝60÷相邻同相位周期峰的时间间隔，单位为次/分。',
 '先按相邻数据包时间戳，将包内IMU样本均匀分配到对应时间区间，再重采样到100 Hz。三块表的样本数/记录时长约为101.46–101.88 Hz，采用数据包计时避免累计时间漂移。',
 '对三轴陀螺仪做5点中值滤波和三阶0.20–2.00 Hz零相位带通。本次为离线计算，以时间点为中心取前后各10秒、每2秒更新，综合频谱集中度、自相关和周期峰间隔一致性选轴；搜索范围15–105次/分。',
 '陀螺仪标准差达到0.12 rad/s且自相关达到0.45时输出周期估计；窗口桨频由有效峰间隔中位数换算。三人共用同一套参数，检测程序只读取IMU，不读取NK桨频。',
 '沿用此前报告的速度筛选思路，以窗口内手表GPS中位速度≥1.5 m/s标记划行。覆盖时间按每2秒更新计时，首尾不足20秒的窗口不估计。完整时间轴保留；恢复和无周期输出区间显示为空段。',
 'NK相邻导出记录间隔达到6秒时分块，每块仅利用GPS轨迹拟合一个时间偏移，并保持时间顺序。NK累计时间与手表连续时间的差异由这些分段偏移表示。',
 '主对比采用互不重叠的20秒窗口：窗口完整位于同一GPS匹配块、匹配块GPS距离90分位≤15 m、窗口内至少4条NK记录且达到划行速度。NK取同窗导出桨频中位数；IMU取独立算出的窗口桨频。MAE为这些窗口的平均绝对差。',
 '主表描述20秒尺度的桨频一致性。逐桨NK原始值、全部2秒输出、无输出标记和分钟汇总均保存在下载数据中。'
]
refs=[
 ('Liu 等，2020：Canoeing Motion Tracking and Analysis via Multi-Sensors Fusion','https://www.mdpi.com/1424-8220/20/7/2110','参考划艇惯性时序与周期分析思路。'),
 ('Croft 与 Ribeiro，2013：Developing and Applying a Tri-axial Accelerometer Sensor for Measuring Real Time Kayak Cadence','https://doi.org/10.1016/j.proeng.2013.07.038','参考重复动作事件检测与周期到桨频的换算思路。'),
 ('NK SpeedCoach GPS/SUP/OC 官方说明','https://nksports.com/support/speedcoach-gps-sup-oc/','参考CSV逐桨记录与设备输出字段。'),
]
sections=[]
sections.append('<section id="results"><h2>桨频结果</h2><p>下表桨频和差值单位均为次/分，比较同一时段的手表IMU与NK输出。</p>'+table(head,rows)+fig('summary','三名运动员的桨频对比与全程输出覆盖')+'</section>')
sections.append('<section id="sessions"><h2>全程训练记录</h2>'+table(['编号','手表颜色','划桨侧','佩戴位置','NK颜色','记录时长'],mapping)+table(fullhead,fullrows)+'<p>全程桨频使用各自划行区间；共同窗口均值使用NK实际记录覆盖的区间。例如W2全程平均为28.33次/分，共同窗口为24.09次/分，两项结果对应不同时间范围。</p></section>')
for s in S:
 w=s['watch'];av=A[w]['piecewise_alignment'];eligible=s['matched_window_candidates'];valid=s['n_windows']
 sections.append(f'<section id="{w}"><h2>{w.upper()} · {s["color"]}手表 / {s["nk"]}NK</h2><p>{s["side"]}侧划桨，{s["wrist"]}腕上手佩戴。全程划行桨频中位数为<strong>{s["full_active_imu_median_spm"]:.2f}次/分</strong>；共同窗口IMU均值为{s["imu_mean_spm"]:.2f}次/分，NK为{s["nk_mean_spm"]:.2f}次/分，平均绝对差为<strong>{s["mae_spm"]:.2f}次/分</strong>。满足时间与速度条件的{eligible}个主比较窗口中，{valid}个获得IMU桨频。</p>'+fig(f'{w}_dashboard',f'{w.upper()} 全程桨频、差值、速度及共同窗口对照')+fig(f'{w}_waveform',f'{w.upper()} 同相位峰间隔与桨频换算示例')+f'<p class="downloads"><a href="downloads/{w}_comparison_2s.csv" download>下载{w.upper()}完整2秒结果</a><a href="downloads/{w}_minute_summary.csv" download>下载{w.upper()}分钟汇总</a></p></section>')
extra=ROOT/'paper/results/20261101_canoe_methods_hr'
if (extra/'heart_rate_section.html').exists():sections.append((extra/'heart_rate_section.html').read_text())
if (extra/'method_section.html').exists():sections.append((extra/'method_section.html').read_text())
else:sections.append('<section id="method"><h2>计算方法</h2><ol>'+''.join(f'<li>{x}</li>' for x in method)+'</ol><p>4080历史代码参考：<code>other/src/data_simple_anylysis/analyze_w1_kayak.py</code>。本次采用单桨周期定义，保存为独立的<code>imu-canoe-v1</code>检测器。</p></section>')
sections.append('<section id="timing"><h2>记录与时间对应</h2>'+table(['编号','NK逐桨行数','GPS匹配块数','NK开始对应手表分钟','GPS距离中位数（m）','GPS距离90分位（m）','样本数/时长（Hz）'],alignrows)+'<p>W1、W2使用各自2026年10月30日下午的主训练记录。W2目录另有4段早期调试记录，时长为23、2502、549、146秒，留在原始清单中。W3设备日历显示1970年，采集日期按用户确认记为2026年10月30日，计算使用相对时间及GPS轨迹。超出手表结束时间的NK尾部记录保留在数据表中，以<code>inside_watch_record</code>区分。</p>'+''.join(fig(f'{s["watch"]}_alignment',f'{s["watch"].upper()} 航迹与分段时间偏移') for s in S)+'</section>')
sections.append('<section id="files"><h2>数据与图表下载</h2><div class="downloads"><a href="downloads/canoe_cadence_20261030.xlsx" download>Excel结果表</a><a href="downloads/summary.csv" download>汇总CSV</a><a href="downloads/comparison_all.csv" download>全部2秒对比</a><a href="downloads/minute_summary_all.csv" download>全部分钟汇总</a><a href="downloads/alignment_blocks_all.csv" download>GPS分段对应</a><a href="downloads/canoe_cadence_package.zip" download>完整图表与数据包</a></div></section>')
sections.append('<section id="references"><h2>方法参考</h2><ul>'+''.join(f'<li><a href="{url}" target="_blank" rel="noreferrer">{title}</a>。{note}</li>' for title,url,note in refs)+'</ul></section>')
nav='<nav aria-label="报告导航"><a href="#results">结果</a><a href="#sessions">记录</a><a href="#w1">W1</a><a href="#w2">W2</a><a href="#w3">W3</a><a href="#heart-rate">心率</a><a href="#method">算法详解</a><a href="#files">下载</a></nav>'
page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>2026-10-30 划艇单表桨频与NK对比</title><link rel="stylesheet" href="style.css"></head><body>'+nav+'<main><header><p class="eyebrow">2026年10月30日水上测试 · Canoe</p><h1>划艇单表桨频与 NK 对比</h1><p class="lead">'+lead+'</p><p class="meta">白色W1、红色W2、蓝色W3 · Huawei Watch 5 · 分析日期：2026年10月31日</p></header>'+''.join(sections)+'<footer>实验记录：20261031_canoe_cadence_v1 · 桨频单位：次/分 · 时间轴：各手表记录开始后的相对时间</footer></main></body></html>'
(OUT/'index.html').write_text(page)
(OUT/'style.css').write_text('''*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:80px}body{margin:0;background:#f4f6f8;color:#172b42;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-size:16px;line-height:1.75}nav{position:sticky;top:0;z-index:5;display:flex;justify-content:center;gap:26px;padding:14px 20px;background:#fff;border-bottom:1px solid #dbe3eb;overflow:auto}a{color:#2459a6;text-decoration:none}a:hover{text-decoration:underline}nav a{white-space:nowrap}main{max-width:1200px;margin:auto;padding:28px 26px 60px}header{padding:30px 10px 22px}h1{font-size:36px;line-height:1.3;letter-spacing:-.5px;margin:8px 0 24px}h2{font-size:24px;margin:0 0 18px}p{margin:12px 0}.eyebrow,.meta{color:#64748b;font-size:14px}.lead{font-size:20px;max-width:1000px}.table-wrap{overflow-x:auto;margin:18px 0 26px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}th{background:#243b53;color:#fff;font-weight:600;padding:12px;text-align:right}td{padding:12px;text-align:right;border-bottom:1px solid #e3e9ef}th:first-child,td:first-child{text-align:left}tr:nth-child(even)td{background:#f7f9fc}section{background:#fff;margin:24px 0;padding:28px;border:1px solid #e1e7ee;border-radius:9px}figure{margin:25px 0 30px}img{display:block;width:100%;height:auto}figcaption{font-size:13px;color:#607080;text-align:center;margin:10px 0}ol,ul{padding-left:25px}li{margin:11px 0}.downloads{display:flex;flex-wrap:wrap;gap:12px}.downloads a{border:1px solid #cbd8e6;padding:9px 15px;border-radius:5px;background:#f8fafc;font-size:14px}code{font-family:ui-monospace,monospace;font-size:13px;overflow-wrap:anywhere;background:#f1f5f9;padding:2px 4px}footer{color:#64748b;font-size:12px;text-align:center;padding:20px}strong{color:#173f71}@media(max-width:700px){body{font-size:15px}main{padding:14px 10px 32px}header{padding:22px 10px}h1{font-size:28px}.lead{font-size:17px}h2{font-size:21px}section{padding:18px 12px}nav{justify-content:flex-start;gap:23px;font-size:14px}table{font-size:13px}td,th{padding:10px}figure{margin:20px -6px}}@media print{body{background:#fff}nav{display:none}main{max-width:none;padding:0}section{break-inside:avoid;border:0;padding:12px 0}a{color:inherit}.downloads{display:none}}''')
md='# 2026-10-30 划艇单表桨频与NK对比\n\n'+lead+'\n\n## 桨频结果\n\n单位：次/分。共同窗口为互不重叠的20秒划行窗口。\n\n'+mdtable(head,rows)+'\n![三人对比](figures/summary.png)\n\n## 佩戴与全程结果\n\n'+mdtable(['编号','手表颜色','划桨侧','佩戴位置','NK颜色','记录时长'],mapping)+'\n'+mdtable(fullhead,fullrows)
for s in S:
 w=s['watch'];md+=f'\n## {w.upper()} {s["color"]}手表\n\n共同窗口IMU均值{num(s["imu_mean_spm"])}次/分，NK均值{num(s["nk_mean_spm"])}次/分，MAE {num(s["mae_spm"])}次/分。\n\n![{w}对比](figures/{w}_dashboard.png)\n\n![{w}周期](figures/{w}_waveform.png)\n'
md+='\n## 计算方法\n\n'+'\n'.join(f'{i+1}. {x}' for i,x in enumerate(method))+'\n\n## 时间对应\n\n'+mdtable(['编号','NK行数','分块数','对应手表起点（分）','GPS中位距离m','GPS90分位距离m','样本数/时长Hz'],alignrows)+'\n\n## 方法参考\n\n'+'\n'.join(f'- [{title}]({url})：{note}' for title,url,note in refs)+'\n'
if (extra/'report_additions.md').exists():md+=(extra/'report_additions.md').read_text()
(OUT/'report.md').write_text(md)
with (OUT/'style.css').open('a') as f:f.write('\n.algorithm-flow{padding:18px;background:#eef5fc;border-left:4px solid #2459a6;line-height:2;font-weight:600}.code-block{overflow:auto;background:#f1f5f9;padding:18px;border-radius:6px;font-size:13px;line-height:1.7}.formula{padding:16px;background:#f0f8f5;font-size:20px;text-align:center}h3{font-size:19px;margin-top:28px}')
# Spreadsheet data has numeric values, with missing values represented by null.
def csvrows(path):
 out=[]
 for row in csv.DictReader(path.open()):
  clean={}
  for k,v in row.items():
   if v in ['True','False']:clean[k]=v=='True'
   elif not v:clean[k]=None
   else:
    try:clean[k]=float(v)
    except ValueError:clean[k]=v
  out.append(clean)
 return out
inputs=dict(summary=S,comparison=[r for r in csvrows(RUN/'comparison_all.csv') if r['primary']],minutes=csvrows(RUN/'minute_summary_all.csv'))
(RUN/'workbook_inputs.json').write_text(json.dumps(inputs,ensure_ascii=False,allow_nan=False))
print(OUT)
