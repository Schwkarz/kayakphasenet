"""Report the source-frozen combined selection and retain the initial pilot.

Reads saved experiment results only.  The primary method is taken from
combined_selection.json, never chosen by comparing outer-test scores.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SPEC = importlib.util.spec_from_file_location(
    "full_label_report_helpers", Path(__file__).with_name("plot_kayakphase_full_improve_20261030.py"))
H = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(H)
NAMES = dict(H.NAMES, detail_plain="细节支路，保留原学习率")
EN_NAMES = dict(H.EN_NAMES, detail_plain="Raw detail, original learning rate")
DEFAULT_ROOT = Path("/mnt/kayak-lab/SLIP/kayak")


def resolved(root, path):
    value = Path(path)
    if not value.is_absolute():
        return root / value
    # Permit inspection of a faithful local mirror without changing provenance.
    try:
        return root / value.relative_to(DEFAULT_ROOT)
    except ValueError:
        return value


def read_runs(root, exp, summary, sources):
    assert summary["status"] == "completed"
    assert summary["all_final_models_frozen_before_test"]
    frozen_path = exp / "all_final_models_frozen.json"
    frozen = H.load(frozen_path)
    sources.append(frozen_path)
    records = []
    for row in summary["results"]:
        path = root / "runs" / row["run_id"] / "metrics.json"
        record = H.load(path)
        for key in ["run_id", "candidate", "seed", "role"]:
            assert record[key] == row[key], (path, key)
        assert record["status"] == "completed" and record["label_fraction"] == 1.0
        assert record["checkpoint_roundtrip_exact"]
        assert abs(record["macro_f1"] - row["macro_f1"]) < 1e-12
        checkpoint = root / "runs" / row["run_id"] / "checkpoints/last.pt"
        original_run_path = str(Path(record["checkpoint"]).parent.parent)
        assert H.digest(checkpoint) == frozen["final_checkpoints"][original_run_path]
        records.append(record)
        sources.append(path)
    return records


def compact_record(record):
    return dict(run_id=record["run_id"], role=record["role"], candidate=record["candidate"], seed=record["seed"],
        macro_f1=record["macro_f1"], balanced_accuracy=record["balanced_accuracy"], accuracy=record["accuracy"],
        segment_f1_at_25=record["temporal"]["segmental"]["f1_at_25"]["f1"],
        epochs=record["refit"]["epochs_ran"], updates=record["refit"]["steps"],
        trainable_parameters=record["trainable_parameters"], refit_seconds=record["refit"]["elapsed_seconds"],
        peak_allocated_mib=record["refit"]["peak_allocated_mib"], checkpoint=record["checkpoint"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage-file", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    selection_path = args.selection or root / "experiments/kayakphase_full_improve/20261030_setup/combined_selection.json"
    combined = H.load(selection_path)
    assert combined["current_outer_labels_unread"] is True
    chosen = combined["primary"]
    winner = chosen["candidate"]
    final_exp = resolved(root, chosen["final_experiment_dir"])
    pilot_exp = resolved(root, combined["original_pilot_experiment_dir"])
    extension_path = resolved(root, combined["extension_source_summary_path"])
    plan_path = resolved(root, combined["extension_plan_path"])
    source = combined["source_candidates"]
    assert len(source) == 7 and len({r["candidate"] for r in source}) == 7
    eligible = [r for r in source if r["candidate"] != "original"]
    assert max(eligible, key=lambda r: r["score"])["candidate"] == winner
    winner_source = next(r for r in source if r["candidate"] == winner)
    original_source = next(r for r in source if r["candidate"] == "original")
    source_delta = winner_source["score"] - original_source["score"]
    assert winner_source["run_id"] == chosen["source_run_id"]
    assert winner_source["refit_epochs"] == chosen["refit_epochs"]
    assert abs(winner_source["score"] - chosen["source_score"]) < 1e-12
    sources = [selection_path, extension_path, plan_path]
    for path, expected in combined["evidence_sha256"].items():
        p = resolved(root, path)
        assert H.digest(p) == expected, p
        sources.append(p)
    extension = H.load(extension_path)
    assert extension["status"] == "completed_source_only" and not extension["current_outer_labels_parsed"]
    assert extension["result"] == next(r for r in source if r["candidate"] == "detail_plain")
    plan = H.load(plan_path)
    assert plan["current_outer_labels_unread"] and plan["added_candidate"]["name"] == "detail_plain"
    pilot_source = H.load(pilot_exp / "source_candidates.json")
    assert pilot_source == [r for r in source if r["candidate"] != "detail_plain"]
    pilot = H.load(pilot_exp / "summary.json")
    primary = H.load(final_exp / "summary.json")
    sources.extend([pilot_exp / "summary.json", pilot_exp / "source_candidates.json", final_exp / "summary.json"])
    # Timestamp assertions supplement the saved pre-test source-selection flags.
    frozen_time = dt.datetime.fromisoformat(combined["frozen_at"])
    for exp in dict.fromkeys([pilot_exp, final_exp]):
        access_path = exp / "outer_access.json"
        access = H.load(access_path)
        assert dt.datetime.fromisoformat(access["accessed_at"]) > frozen_time, access_path
        sources.append(access_path)
    pilot_records = read_runs(root, pilot_exp, pilot, sources)
    primary_records = pilot_records if final_exp == pilot_exp else read_runs(root, final_exp, primary, sources)
    seeds = sorted(pilot["protocol"]["confirmation_seeds"])
    roles = [r for r in ["matched_original", "selected", "matched_supervised_ablation"]
             if any(x["role"] == r for x in primary_records)]
    groups = {role: sorted([r for r in primary_records if r["role"] == role], key=lambda r: r["seed"])
              for role in roles}
    assert set(roles) >= {"selected", "matched_original"}
    for role, rr in groups.items():
        assert [r["seed"] for r in rr] == seeds
        assert all(r["refit"]["epochs_ran"] == chosen["refit_epochs"] for r in rr)
    assert all(r["candidate"] == winner for r in groups["selected"])
    protocol = pilot["protocol"]
    historical_path = root / "runs" / protocol["historical_full_label_run"] / "metrics.json"
    historical = H.load(historical_path)
    assert historical["label_fraction"] == 1.0 and historical["test_athlete"] == "甲"
    historical_score = historical["macro_f1"]
    preflight_path = root / "runs" / (protocol["run_prefix"] + "_preflight_seed42") / "metrics.json"
    preflight = H.load(preflight_path)
    assert preflight["status"] == "passed"
    sources.extend([historical_path, preflight_path])
    dest = args.output or root / "paper/results/20261030_kayakphase_full_combined"
    dest.mkdir(parents=True, exist_ok=True)
    figs = dest / "figures"
    data_dir = figs / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    main_rows = [compact_record(r) for r in primary_records]
    pilot_rows = [compact_record(r) for r in pilot_records]
    H.write_csv(dest / "primary_per_run_results.csv", main_rows)
    H.write_csv(dest / "all_initial_pilot_results.csv", pilot_rows)
    H.dump(dest / "combined_selection.json", combined)
    aggregate = []
    for role in roles:
        rr = [r for r in main_rows if r["role"] == role]
        row = dict(role=role, candidate=rr[0]["candidate"], n_seeds=len(rr), seeds=";".join(map(str, seeds)))
        for field in ["macro_f1", "balanced_accuracy", "accuracy", "segment_f1_at_25", "refit_seconds", "peak_allocated_mib"]:
            row[field + "_mean"], row[field + "_std"] = H.stats([r[field] for r in rr])
        row.update(epochs=rr[0]["epochs"], updates=rr[0]["updates"], trainable_parameters=rr[0]["trainable_parameters"],
                   refit_seconds_total=sum(x["refit_seconds"] for x in rr),
                   peak_allocated_mib_max=max(x["peak_allocated_mib"] for x in rr))
        aggregate.append(row)
    H.write_csv(dest / "aggregate_results.csv", aggregate)
    agg = {r["role"]: r for r in aggregate}
    paired = []
    for other in [r for r in roles if r != "selected"]:
        for new, old in zip(groups["selected"], groups[other]):
            assert new["seed"] == old["seed"] and new["refit"]["steps"] == old["refit"]["steps"]
            paired.append(dict(comparison="selected_vs_" + other, seed=new["seed"],
                selected_run=new["run_id"], control_run=old["run_id"],
                selected_macro_f1=new["macro_f1"], control_macro_f1=old["macro_f1"],
                delta_macro_f1_pp=100 * (new["macro_f1"] - old["macro_f1"]),
                delta_segment_f1_at_25=new["temporal"]["segmental"]["f1_at_25"]["f1"] - old["temporal"]["segmental"]["f1_at_25"]["f1"],
                selected_updates=new["refit"]["steps"], control_updates=old["refit"]["steps"]))
    H.write_csv(dest / "paired_results.csv", paired)
    ranked = [dict(rank=i + 1, candidate=r["candidate"], source_mean_best_macro_f1=r["score"],
        chen_macro_f1=r["per_person"]["乙"], hu_macro_f1=r["per_person"]["丙"], li_macro_f1=r["per_person"]["丁"],
        inner_best_epochs=";".join(map(str, r["inner_best_epochs"])), refit_epochs=r["refit_epochs"],
        source_run_id=r["run_id"], primary=r["candidate"] == winner,
        extension=r["candidate"] == "detail_plain") for i, r in enumerate(sorted(source, key=lambda r: -r["score"]))]
    H.write_csv(dest / "all_seven_source_candidates.csv", ranked)
    H.write_csv(data_dir / "source_selection.csv", ranked)
    H.write_csv(data_dir / "paired_seed_f1.csv", [r for r in main_rows if r["role"] in roles])
    phases = []
    for role in roles:
        for phase in H.PHASES:
            mean, std = H.stats([r["per_class"][phase]["f1"] for r in groups[role]])
            phases.append(dict(role=role, candidate=groups[role][0]["candidate"], phase=phase, mean_f1=mean,
                std_f1=std, n_seeds=len(seeds),
                **{"f1_seed_" + str(r["seed"]): r["per_class"][phase]["f1"] for r in groups[role]}))
    H.write_csv(data_dir / "per_class_f1.csv", phases)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10.5, 5.3))
    bars = ax.barh(np.arange(len(ranked)), [r["source_mean_best_macro_f1"] * 100 for r in ranked],
        color=["#0D9488" if r["primary"] else "#64748B" if r["candidate"] == "original" else "#A8B8C7" for r in ranked])
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set_yticks(range(len(ranked)), [EN_NAMES[r["candidate"]] + (" [primary]" if r["primary"] else "") for r in ranked])
    ax.invert_yaxis()
    ax.set_xlim(0, 103)
    ax.set_xlabel("Mean best validation Macro-F1 across Chen, Hu, Li (%)")
    ax.set_title("Seven source candidates | seed 42 | all source labels | Liu excluded", pad=14)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    H.save_figure(fig, figs / "source_selection")

    width = .23
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for j, role in enumerate(roles):
        bars = ax.bar(np.arange(len(seeds)) + (j - (len(roles) - 1) / 2) * width,
            [r["macro_f1"] * 100 for r in groups[role]], width * .94, color=H.COLORS[role], label=H.ROLE_EN[role])
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.axhline(historical_score * 100, color="#A8556A", ls="--", lw=1.4,
        label=f"Historical full-label original, seed 42: {historical_score:.2%}")
    ax.set_xticks(range(len(seeds)), ["Seed " + str(s) for s in seeds])
    ax.set_ylim(0, 104)
    ax.set_ylabel("Liu test Macro-F1 (%)")
    ax.set_title(f"Source-selected primary | {chosen['refit_epochs']} epochs | matched final updates", pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncol=2, fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    H.save_figure(fig, figs / "paired_seed_f1")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for j, role in enumerate(roles):
        rr = [r for r in phases if r["role"] == role]
        bars = ax.bar(np.arange(4) + (j - (len(roles) - 1) / 2) * width,
            [r["mean_f1"] * 100 for r in rr], width * .94, yerr=[r["std_f1"] * 100 for r in rr],
            capsize=3, color=H.COLORS[role], label=H.ROLE_EN[role])
        for bar, row in zip(bars, rr):
            ax.text(bar.get_x() + bar.get_width() / 2, (row["mean_f1"] + row["std_f1"]) * 100 + 1.2,
                f"{row['mean_f1'] * 100:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(4), H.PHASE_EN)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Liu test per-class F1 (%)")
    ax.set_title("Primary comparison | mean and sample SD across all three seeds", pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=len(roles), fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    H.save_figure(fig, figs / "per_class_f1")

    selected, control = agg["selected"], agg["matched_original"]
    s42 = next(r for r in groups["selected"] if r["seed"] == 42)
    delta = selected["macro_f1_mean"] - control["macro_f1_mean"]
    wins = sum(r["delta_macro_f1_pp"] > 1e-10 for r in paired if r["comparison"] == "selected_vs_matched_original")
    historical_wins = sum(r["macro_f1"] > historical_score for r in groups["selected"])
    conclusion = (f"源验证选定“{NAMES[winner]}”：三种子平均Macro-F1为{selected['macro_f1_mean']:.2%}，"
        f"比同更新预算原模型{H.comparison_text(delta)}，{wins}/{len(seeds)}个种子高于对应对照。")
    if s42["macro_f1"] > historical_score and delta > 0:
        target_text = "本轮达到：seed42超过历史全标签基线，三种子平均也超过同更新预算原模型。"
    elif s42["macro_f1"] > historical_score:
        target_text = "seed42超过历史全标签基线，但三种子平均没有超过同更新预算原模型。"
    elif delta > 0:
        target_text = "三种子平均超过同更新预算原模型，seed42尚未超过历史全标签基线。"
    else:
        target_text = "本轮仍未达到超过历史全标签基线和同更新预算原模型的目标。"
    source_statement = (
        f"“{NAMES[winner]}”是源验证得分最高的**新方案**，得分{winner_source['score']:.2%}；"
        f"原模型源验证为{original_source['score']:.2%}，新方案比原模型{H.comparison_text(source_delta)}。"
        + ("源验证本身尚未显示提升，下面另外报告固定方案在甲上的结果。" if source_delta <= 0
           else "源验证显示提升，下面另外报告固定方案在甲上的结果。"))
    lines = ["# KayakPhaseNet：全标签改进实验的合并报告", "", "**" + conclusion + "**", "", target_text, "",
        source_statement, "",
        "## 主结果", "",
        f"目标是历史GPU全标签原模型的**{historical_score:.2%} Macro-F1（seed42）**。乙、丙、丁的全部现有标签用于训练和内部验证；甲留作测试。", "",
        "| 方法 | seed42 | seed43 | seed44 | 平均 ± 标准差 |", "|---|---:|---:|---:|---:|"]
    for role in roles:
        a = agg[role]
        lines.append("| " + H.ROLE_NAMES[role] + " | " + " | ".join(f"{r['macro_f1']:.2%}" for r in groups[role])
            + f" | {a['macro_f1_mean'] * 100:.2f}% ± {a['macro_f1_std'] * 100:.2f}个百分点 |")
    lines += ["", f"主选seed42为{s42['macro_f1']:.2%}，比历史{H.comparison_text(s42['macro_f1'] - historical_score)}。"
        f"三种子均值比同一历史参考{H.comparison_text(selected['macro_f1_mean'] - historical_score)}；"
        f"{historical_wins}/{len(seeds)}个种子超过该参考值。", "", "![主选方案的全部种子](figures/paired_seed_f1.png)", ""]
    if "matched_supervised_ablation" in agg:
        ssl_delta = selected["macro_f1_mean"] - agg["matched_supervised_ablation"]["macro_f1_mean"]
        lines += ["保持结构、学习率、EMA及最终更新次数相同，加入未标注数据后的平均Macro-F1"
                  + H.comparison_text(ssl_delta) + "。", ""]
    else:
        lines += ["主选方案使用纯监督训练。庚、辛的186个八月未标注窗口只用于半监督候选；主结果来自模型结构或训练策略的变化。", ""]
    lines += ["![四个相位的平均效果](figures/per_class_f1.png)", "",
        "| 相位 | 同预算原模型F1 | 主选方案F1 | 变化 |", "|---|---:|---:|---:|"]
    for phase, name in zip(H.PHASES, H.PHASE_CN):
        new = next(r for r in phases if r["role"] == "selected" and r["phase"] == phase)
        old = next(r for r in phases if r["role"] == "matched_original" and r["phase"] == phase)
        lines.append(f"| {name} | {old['mean_f1']:.2%} | {new['mean_f1']:.2%} | {(new['mean_f1'] - old['mean_f1']) * 100:+.2f}个百分点 |")
    lines += ["", "## 为什么选这个方案", "",
        "先试原模型、降低学习率、EMA平均模型、软标签Mean Teacher、细节支路＋EMA和细节支路＋Mean Teacher，共6组。"
        "在前三组的源内部验证中，降低学习率和EMA没有优于原模型，于是预先追加唯一一组：保留原学习率，只增加细节支路。",
        "细节支路直接读取400个原始采样点，用来补充SLIP的50个时间位置；EMA希望降低训练波动；Mean Teacher用平均老师模型提供软标签。"
        "这些是本项目的改进候选。", "",
        "乙、丙、丁轮流留一人验证，每折最多30轮、连续10轮未提高便停止。合并选择按三折最佳Macro-F1的平均值，从6个改进候选中选主方案；原模型独立列作参考。"
        "下面的选择在两组实验读取甲之前冻结，最终测试成绩没有改变主选。", "",
        "| 排名 | 源验证候选 | 平均Macro-F1 | 三折最佳轮数 | 选定拟合轮数 |", "|---:|---|---:|---|---:|"]
    for r in ranked:
        name = NAMES[r["candidate"]] + ("（主选）" if r["primary"] else "") + ("（追加）" if r["extension"] else "")
        lines.append(f"| {r['rank']} | {name} | {r['source_mean_best_macro_f1']:.2%} | {r['inner_best_epochs']} | {r['refit_epochs']} |")
    lines += ["", "![七个源验证候选](figures/source_selection.png)", "",
        "## 初始六候选实验：完整保留", "",
        ("初始实验的源验证赢家也是合并后的主选；下表保留它的全部最终运行。" if final_exp == pilot_exp else
         "初始实验仍按其原冻结流程完成。下表保留它的全部最终运行；合并报告的主选由前述源验证决定。"), "",
        "| 候选 / 角色 | seed | Macro-F1 | 段级F1@25 | 最终轮数 |", "|---|---:|---:|---:|---:|"]
    for r in pilot_rows:
        lines.append(f"| {NAMES[r['candidate']]} / {H.ROLE_NAMES.get(r['role'], r['role'])} | {r['seed']} | {r['macro_f1']:.2%} | {r['segment_f1_at_25']:.2f} | {r['epochs']} |")
    lines += ["", "[初始实验完整报告](../20261030_kayakphase_full_improve/report.md) · [全部初始最终运行](all_initial_pilot_results.csv)", "",
        "## 资源与保存位置", "",
        "| 主比较方法 | 最终轮数 / 更新数 | 可训练参数 | 每次拟合平均耗时 | 拟合峰值显存最大值 |", "|---|---:|---:|---:|---:|"]
    for role in roles:
        r = agg[role]
        lines.append(f"| {H.ROLE_NAMES[role]} | {r['epochs']} / {r['updates']} | {r['trainable_parameters']:,} | {r['refit_seconds_mean']:.1f}秒 | {r['peak_allocated_mib_max']:.1f} MiB |")
    cache = preflight["u_cache"]
    lines += ["", f"上表是使用缓存特征后的头部训练实测。冻结编码器有{protocol['frozen_encoder_parameters']:,}个参数；"
        f"为半监督候选提取庚、辛的原始视图及4个增强视图，另耗时{cache['elapsed_seconds']:.1f}秒，峰值分配显存{cache['peak_allocated_mib']:.1f} MiB。",
        "匹配的是最终训练的更新次数，各方案的前向计算、候选搜索和总计算量不同。显存是PyTorch分配峰值；所有训练使用GPU FP32，关闭AMP/TF32。"
        "戊、己排除；七月不用；其他人的佩戴侧保留未知。", ""]
    repro = pilot.get("historical_reproduction", {})
    if repro.get("weights_exact") and repro.get("probabilities_exact"):
        lines.append(f"历史原模型复现通过：权重及逐点测试概率完全相同，Macro-F1 {repro['current_macro_f1']:.2%}。")
    elif "weights_exact" in repro:
        lines.append(f"历史原模型复跑Macro-F1 {repro['current_macro_f1']:.2%}；参数逐位一致={repro['weights_exact']}，概率逐位一致={repro['probabilities_exact']}。")
    else:
        lines.append("历史参考与本轮同预算对照分别保留，未把不同预算的运行称为逐位复现。")
    lines += ["", "主选方案的三个最终模型：", ""]
    for r in groups["selected"]:
        checkpoint = root / "runs" / r["run_id"] / "checkpoints/last.pt"
        lines.append(f"- [seed{r['seed']}：last.pt]({H.link(checkpoint, dest)})")
    lines += ["", "last.pt保存最终评估权重以及学生、EMA（适用时）、优化器、调度器和随机状态；best_val.pt是源内部验证模型。"
        "冻结SLIP按检查点保存的路径与SHA256恢复。", "",
        "本轮是一位测试运动员上的探索性结果，三个种子反映训练波动。下一步应固定方案，扩大留人测试。",
        "[Mean Teacher](https://arxiv.org/abs/1703.01780)是平均老师模型的来源；原始信号细节支路是本项目工程提案，本轮不称为原版ACS-HAR。", ""]
    stage_files = sorted((root / "step").glob("058-*.md"))
    stage = args.stage_file or (stage_files[0] if len(stage_files) == 1 else None)
    audit_links = []
    for audit in dict.fromkeys([selection_path.parent / "combined_audit.json", final_exp / "audit.json", pilot_exp / "audit.json"]):
        if audit.exists():
            value = H.load(audit)
            audit_links.append(f"[核验 {value.get('status', 'unknown')}]({H.link(audit, dest)})")
            sources.append(audit)
    stage_text = f"[阶段058]({H.link(stage, dest)})" if stage else "阶段058（项目step阶段记录）"
    lines += [stage_text + (" · " + " · ".join(audit_links) if audit_links else " · 独立核验记录待生成")
        + " · [主比较逐运行](primary_per_run_results.csv) · [三种子汇总](aggregate_results.csv) · [配对差值](paired_results.csv)", ""]
    (dest / "report.md").write_text("\n".join(lines))
    conclusions = dict(primary_candidate=winner, primary_final_experiment=str(final_exp),
        combined_selection_sha256=H.digest(selection_path), primary_chosen_before_current_test=True,
        primary_source_score=winner_source["score"], original_source_score=original_source["score"],
        source_delta_pp=source_delta * 100, primary_source_score_exceeds_original=source_delta > 0,
        selected_mean_macro_f1=selected["macro_f1_mean"], matched_original_mean_macro_f1=control["macro_f1_mean"],
        mean_delta_pp=delta * 100, positive_paired_seeds=wins, all_seeds=seeds,
        selected_seed42_macro_f1=s42["macro_f1"], historical_reference_macro_f1=historical_score,
        seed42_exceeds_historical=s42["macro_f1"] > historical_score,
        selected_mean_exceeds_historical=selected["macro_f1_mean"] > historical_score,
        selected_mean_exceeds_matched_original=delta > 0, all_seven_source_candidates_reported=True,
        all_initial_pilot_final_runs_reported=len(pilot_rows), initial_pilot_and_primary_identical=final_exp == pilot_exp)
    H.dump(dest / "conclusions.json", conclusions)
    H.dump(dest / "analysis_sources.json", {str(p): H.digest(p) for p in dict.fromkeys(sources)})
    print(json.dumps(dict(report=str(dest / "report.md"), **conclusions), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
