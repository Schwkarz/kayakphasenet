"""Format the audited 076 results as Markdown. Only append once to the registered stage."""
from pathlib import Path
import csv,hashlib,json

DOC=Path("step/076-2026-12-21-oxford-pretrained-comparison.md")
DIR=Path("paper/results/20261221_oxford")
MARK="## 5. 三种子正式对照"
NAMES={"E0":"原始六轴 TCN","APRETRAIN":"SLIP 末层随机冻结","E2":"SLIP 末层预训练",
       "S4":"SLIP 第 4 块","S8":"SLIP 第 8 块","S12":"SLIP 第 12 块",
       "L0":"20 Hz 六轴直通","L4":"LIMU-BERT 随机冻结","L3":"LIMU-BERT 预训练",
       "H0":"30 Hz 三轴直通","H2":"Oxford 随机冻结","H1":"Oxford 预训练"}
CONTRASTS=[("H1","H2"),("L3","L4"),("E2","APRETRAIN"),("H1","H0"),("L3","L0"),
           ("H1","E0"),("L3","E0"),("S12","E0"),("H1","S12"),("L3","S12")]

def render(p=DIR):
    audit=json.loads((p/"audit.json").read_text())
    assert audit['status']=='passed'
    expected=dict(outer_runs=144,new_runs=60,audited_071_076_fits=432,matched_points_per_seed=68797)
    assert all(audit['checks'][k]==v for k,v in expected.items())
    def rows(name):
        f=p/name
        assert hashlib.sha256(f.read_bytes()).hexdigest()==audit["output_sha256"][name]
        with f.open(encoding="utf-8-sig",newline="") as src:
            return list(csv.DictReader(src))
    data={r['experiment']:r for r in rows('summary.csv')}
    effects={(r['left'],r['right']):r for r in rows('contrasts_pp.csv')}
    assert set(data)==set(NAMES)
    def value(k,m,sd=True):
        r=data[k]
        return f"{float(r[m+'_mean']):.2f}"+(f" ± {float(r[m+'_sd']):.2f}" if sd else '')
    def delta(pair,m):
        return f"{float(effects[pair][m+'_pp']):+.2f}"
    lines=[MARK,"","表中数值为百分数。每组使用相同的四折与三个种子，每种子计 68,797 个有效评分点。各折等权，误差表示种子间样本标准差。","",
           "|阶段|方法|点级 Macro-F1|准确率|段级 F1@25|边界 F1@200 ms|",
           "|---|---|---:|---:|---:|---:|"]
    for code,name in NAMES.items():
        lines.append(f"|{data[code]['stage']}|{name}（{code}）|"+'|'.join(value(code,k) for k in ('macro','accuracy','seg25','boundary200'))+'|')
    lines.extend(["","### 配对差值","","正值表示前一组更高，单位为百分点。前三行衡量同结构的权重收益，其他行比较整套方案。","",
                  "|比较|Macro-F1 差值 ± 标准差|正差种子数|段级差值|边界差值|",
                  "|---|---:|---:|---:|---:|"])
    for pair in CONTRASTS:
        r=effects[pair]
        lines.append(f"|{' − '.join(pair)}|{delta(pair,'macro')} ± {float(r['macro_sd_pp']):.2f}|{r['positive_macro_seeds']}/3|{delta(pair,'seg25')}|{delta(pair,'boundary200')}|")
    lines.extend(["","### 按相位检查","","|模型|入水|拉桨|出水|回桨|","|---|---:|---:|---:|---:|"])
    for code in NAMES:
        r=data[code]
        if r.get('entry_catch_mean'):
            lines.append(f"|{code}|"+'|'.join(value(code,k,False) for k in ('entry_catch','pull_drive','exit_release','recovery'))+'|')
    lines += ["","### 审计与追溯","",
              "076 新增 60 个外层运行。071 和 076 合计 108 次外层评分、432 次拟合通过窗口与标签、训练折类权重、选轮、检查点和打开顺序核验。另纳入 028 全标签历史结果 36 次，段级与边界沿用当时的汇总，不计入 071 和 076 的独立复算。",
              "", "所有外层结果使用各自的三人重训检查点，不挑单一最优种子。见[逐次运行与哈希](../paper/results/20261221_oxford/per_run_results.csv)、[逐次拟合](../paper/results/20261221_oxford/fits.csv)、[配对差值](../paper/results/20261221_oxford/contrasts_pp.csv)和[复核记录](../paper/results/20261221_oxford/audit.json)。"]
    return '\n'.join(lines)+'\n'

def write_tables():
    text=render()
    if MARK not in DOC.read_text():
        with DOC.open('a') as f:f.write('\n'+text)
    assert text in DOC.read_text()

if __name__=="__main__":
    write_tables()
