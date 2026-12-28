"""Build the full-label improvement report from saved results, without inference.

All reported values come from run metrics/checkpoints metadata.  This script does
not select another model, choose a favorable seed, or modify experiment inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
PHASES = ["entry_catch", "pull_drive", "exit_release", "recovery"]
PHASE_EN = ["Entry", "Pull", "Exit", "Recovery"]
PHASE_CN = ["入水", "拉桨", "出水", "回桨"]
NAMES = {
    "original": "原模型", "low_lr": "降低学习率", "ema": "降低学习率＋EMA",
    "mean_teacher": "软标签 Mean Teacher", "detail_ema": "细节支路＋EMA",
    "detail_teacher": "细节支路＋Mean Teacher",
}
EN_NAMES = {
    "original": "Original", "low_lr": "Lower learning rate", "ema": "Lower LR + EMA",
    "mean_teacher": "Mean Teacher", "detail_ema": "Raw detail + EMA",
    "detail_teacher": "Raw detail + Mean Teacher",
}
ROLE_NAMES = {
    "selected": "选定改进方案", "matched_original": "同更新预算原模型",
    "matched_supervised_ablation": "同结构纯监督消融",
    "historical_reproduction": "原模型按自身验证轮数复跑",
}
ROLE_EN = {
    "selected": "Selected method", "matched_original": "Matched original",
    "matched_supervised_ablation": "Matched supervised ablation",
}
COLORS = {"selected": "#0D9488", "matched_original": "#64748B",
          "matched_supervised_ablation": "#D48A43"}


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    assert rows, path
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    a = np.asarray(values, dtype=float)
    assert a.size and np.isfinite(a).all()
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def save_figure(fig, path):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(str(path) + "." + ext, dpi=180, bbox_inches="tight")
    plt.close(fig)


def comparison_text(delta):
    if delta > 1e-12:
        return f"高 {delta * 100:.2f} 个百分点"
    if delta < -1e-12:
        return f"低 {-delta * 100:.2f} 个百分点"
    return "相同"


def link(path, dest):
    return os.path.relpath(path, dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage-file", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    exp = args.experiment or root / "experiments/kayakphase_full_improve/20261030_full_label"
    dest = args.output or root / "paper/results/20261030_kayakphase_full_improve"
    summary = load(exp / "summary.json")
    assert summary["status"] == "completed"
    assert summary["source_only_model_selection"] and summary["all_final_models_frozen_before_test"]
    protocol = summary["protocol"]
    assert protocol["label_fraction"] == 1.0 and protocol["outer_test"] == "甲"
    assert protocol["july_used"] is False
    selection = load(exp / "selection_frozen_before_test.json")
    assert selection == summary["selection"]
    source = load(exp / "source_candidates.json")
    assert source == selection["source_candidates"] and len(source) == len(protocol["candidates"])
    assert selection["source_only_selection"] and not selection["current_outer_labels_parsed"]
    winner = selection["winner"]["candidate"]
    assert winner == max(source[1:], key=lambda r: r["score"])["candidate"]
    preflight_path = root / "runs" / (protocol["run_prefix"] + "_preflight_seed42") / "metrics.json"
    preflight = load(preflight_path)
    assert preflight["status"] == "passed"
    final_freeze_path = exp / "all_final_models_frozen.json"
    frozen = load(final_freeze_path)
    assert frozen["selection_sha256"] == digest(exp / "selection_frozen_before_test.json")
    files = [exp / "summary.json", exp / "source_candidates.json", exp / "selection_frozen_before_test.json",
             final_freeze_path, preflight_path, exp / "outer_access.json"]
    records = []
    for row in summary["results"]:
        path = root / "runs" / row["run_id"] / "metrics.json"
        record = load(path)
        assert record["status"] == "completed" and record["run_id"] == row["run_id"]
        assert record["seed"] == row["seed"] and record["role"] == row["role"]
        assert record["candidate"] == row["candidate"]
        assert abs(record["macro_f1"] - row["macro_f1"]) < 1e-12
        assert record["label_fraction"] == 1.0 and record["checkpoint_roundtrip_exact"]
        checkpoint = root / "runs" / row["run_id"] / "checkpoints/last.pt"
        # The freeze stores canonical run paths, even if this report is mirrored.
        canonical_run = str(Path(record["checkpoint"]).parent.parent)
        assert digest(checkpoint) == frozen["final_checkpoints"][canonical_run]
        records.append(record)
        files.append(path)
    main_roles = [r for r in ["matched_original", "selected", "matched_supervised_ablation"]
                  if any(x["role"] == r for x in records)]
    seeds = protocol["confirmation_seeds"]
    groups = {role: sorted([r for r in records if r["role"] == role], key=lambda r: r["seed"])
              for role in main_roles}
    assert set(main_roles) >= {"selected", "matched_original"}
    for role in main_roles:
        assert [r["seed"] for r in groups[role]] == sorted(seeds)
        for r in groups[role]:
            assert r["refit"]["epochs_ran"] == selection["winner"]["refit_epochs"]
    assert all(r["candidate"] == winner for r in groups["selected"])
    historical_path = root / "runs" / protocol["historical_full_label_run"] / "metrics.json"
    historical = load(historical_path)
    historical_score = float(historical["macro_f1"])
    assert historical["label_fraction"] == 1.0 and historical["test_athlete"] == "甲"
    files.append(historical_path)
    dest.mkdir(parents=True, exist_ok=True)
    figs = dest / "figures"
    data_dir = figs / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    per_run = []
    for r in records:
        per_run.append(dict(run_id=r["run_id"], role=r["role"], candidate=r["candidate"], seed=r["seed"],
            macro_f1=r["macro_f1"], balanced_accuracy=r["balanced_accuracy"], accuracy=r["accuracy"],
            segment_f1_at_25=r["temporal"]["segmental"]["f1_at_25"]["f1"],
            epochs=r["refit"]["epochs_ran"], updates=r["refit"]["steps"],
            trainable_parameters=r["trainable_parameters"], refit_seconds=r["refit"]["elapsed_seconds"],
            peak_allocated_mib=r["refit"]["peak_allocated_mib"], checkpoint=r["checkpoint"]))
    write_csv(dest / "per_run_results.csv", per_run)
    aggregates = []
    for role in main_roles:
        rr = [r for r in per_run if r["role"] == role]
        row = dict(role=role, candidate=rr[0]["candidate"], n_seeds=len(rr), seeds=";".join(str(x["seed"]) for x in rr))
        for field in ["macro_f1", "balanced_accuracy", "accuracy", "segment_f1_at_25", "refit_seconds", "peak_allocated_mib"]:
            row[field + "_mean"], row[field + "_std"] = stats([r[field] for r in rr])
        row.update(epochs=rr[0]["epochs"], updates=rr[0]["updates"], trainable_parameters=rr[0]["trainable_parameters"],
                   refit_seconds_total=sum(x["refit_seconds"] for x in rr),
                   peak_allocated_mib_max=max(x["peak_allocated_mib"] for x in rr))
        aggregates.append(row)
    write_csv(dest / "aggregate_results.csv", aggregates)
    agg = {r["role"]: r for r in aggregates}
    pairs = []
    for other in [r for r in main_roles if r != "selected"]:
        for new, old in zip(groups["selected"], groups[other]):
            assert new["seed"] == old["seed"]
            assert new["refit"]["steps"] == old["refit"]["steps"]
            pairs.append(dict(comparison="selected_vs_" + other, seed=new["seed"],
                selected_run=new["run_id"], control_run=old["run_id"], selected_macro_f1=new["macro_f1"],
                control_macro_f1=old["macro_f1"], delta_macro_f1_pp=100 * (new["macro_f1"] - old["macro_f1"]),
                delta_segment_f1_at_25=new["temporal"]["segmental"]["f1_at_25"]["f1"] - old["temporal"]["segmental"]["f1_at_25"]["f1"],
                selected_updates=new["refit"]["steps"], control_updates=old["refit"]["steps"]))
    write_csv(dest / "paired_results.csv", pairs)
    source_sorted = sorted(source, key=lambda r: -r["score"])
    source_rows = [dict(rank=i + 1, candidate=r["candidate"], source_mean_best_macro_f1=r["score"],
        chen_macro_f1=r["per_person"]["乙"], hu_macro_f1=r["per_person"]["丙"], li_macro_f1=r["per_person"]["丁"],
        inner_best_epochs=";".join(map(str, r["inner_best_epochs"])), refit_epochs=r["refit_epochs"],
        selected=r["candidate"] == winner, source_run_id=r["run_id"]) for i, r in enumerate(source_sorted)]
    write_csv(dest / "source_candidates_ranked.csv", source_rows)
    write_csv(data_dir / "source_selection.csv", source_rows)
    write_csv(data_dir / "paired_seed_f1.csv", [r for r in per_run if r["role"] in main_roles])
    phase_rows = []
    for role in main_roles:
        for phase in PHASES:
            values = [r["per_class"][phase]["f1"] for r in groups[role]]
            mean, std = stats(values)
            phase_rows.append(dict(role=role, candidate=groups[role][0]["candidate"], phase=phase,
                mean_f1=mean, std_f1=std, n_seeds=len(values),
                **{"f1_seed_" + str(r["seed"]): r["per_class"][phase]["f1"] for r in groups[role]}))
    write_csv(data_dir / "per_class_f1.csv", phase_rows)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10, 4.8))
    positions = np.arange(len(source_rows))
    bars = ax.barh(positions, [100 * r["source_mean_best_macro_f1"] for r in source_rows],
        color=["#0D9488" if r["selected"] else "#64748B" if r["candidate"] == "original" else "#A8B8C7" for r in source_rows])
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set_yticks(positions, [EN_NAMES[r["candidate"]] + ("  [selected]" if r["selected"] else "") for r in source_rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 103)
    ax.set_xlabel("Mean best validation Macro-F1 across Chen, Hu, Li (%)")
    ax.set_title("Source-only selection | seed 42 | all source labels | Liu excluded", pad=14)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, figs / "source_selection")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = .23
    for j, role in enumerate(main_roles):
        values = [100 * r["macro_f1"] for r in groups[role]]
        bars = ax.bar(np.arange(len(seeds)) + (j - (len(main_roles) - 1) / 2) * width,
                      values, width * .94, color=COLORS[role], label=ROLE_EN[role])
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.axhline(historical_score * 100, color="#A8556A", ls="--", lw=1.4,
               label=f"Historical full-label original, seed 42: {historical_score:.2%}")
    ax.set_xticks(range(len(seeds)), ["Seed " + str(s) for s in sorted(seeds)])
    ax.set_ylim(0, 104)
    ax.set_ylabel("Liu test Macro-F1 (%)")
    ax.set_title(f"All confirmation seeds | {selection['winner']['refit_epochs']} epochs | matched final updates", pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncol=2, fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, figs / "paired_seed_f1")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for j, role in enumerate(main_roles):
        rr = [r for r in phase_rows if r["role"] == role]
        bars = ax.bar(np.arange(4) + (j - (len(main_roles) - 1) / 2) * width,
            [r["mean_f1"] * 100 for r in rr], width * .94,
            yerr=[r["std_f1"] * 100 for r in rr], capsize=3, color=COLORS[role], label=ROLE_EN[role])
        for bar, row in zip(bars, rr):
            ax.text(bar.get_x() + bar.get_width() / 2, (row["mean_f1"] + row["std_f1"]) * 100 + 1.2,
                    f"{row['mean_f1'] * 100:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(4), PHASE_EN)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Liu test per-class F1 (%)")
    ax.set_title("Phase recognition | mean and sample SD across all three seeds", pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=len(main_roles), fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, figs / "per_class_f1")

    selected = agg["selected"]
    control = agg["matched_original"]
    selected42 = next(r for r in groups["selected"] if r["seed"] == 42)
    mean_delta = selected["macro_f1_mean"] - control["macro_f1_mean"]
    positive = sum(r["delta_macro_f1_pp"] > 1e-10 for r in pairs if r["comparison"] == "selected_vs_matched_original")
    historical_seed_wins = sum(r["macro_f1"] > historical_score for r in groups["selected"])
    conclusion = (f"选定方案“{NAMES[winner]}”的三种子平均 Macro-F1 为 {selected['macro_f1_mean']:.2%}，"
                  f"比同更新预算原模型{comparison_text(mean_delta)}；{positive}/{len(seeds)} 个种子高于对应对照。")
    if mean_delta > 0 and selected42["macro_f1"] > historical_score:
        outcome = "本轮同时实现：三种子均值超过同更新预算原模型，seed42超过历史全标签基线。"
    elif mean_delta > 0:
        outcome = "本轮三种子均值超过同更新预算原模型；seed42尚未超过历史全标签基线。"
    elif selected42["macro_f1"] > historical_score:
        outcome = "seed42超过历史全标签基线，但三种子均值没有超过同更新预算原模型。"
    else:
        outcome = "本轮尚未实现同时超过历史全标签基线和同更新预算原模型的目标。"
    lines = ["# KayakPhaseNet：全部标签下的小范围改进", "", "**" + conclusion + "**", "", outcome, "",
        "## 这次怎么改", "",
        "乙、丙、丁的现有标签全部用于训练和内部验证，甲留作测试。先比较6个方案，再固定一个改进方案，用42、43、44三个种子验证。每个种子都有相同最终更新次数的原模型对照。",
        "这6个方案依次尝试降低学习率、把多步模型权重取平滑平均（EMA）、用老师模型给未标注信号提供软答案，以及增加一条直接读取原始信号的细节支路。细节支路补充SLIP的50个时间位置，直接处理400个采样点。",
        "半监督候选只使用庚、辛的186个八月未标注窗口；戊、己排除，七月不用，其他人的佩戴侧记录为未知。全部最终模型冻结后，统一评估甲。", "",
        "## 结果：全部种子都列出", "",
        f"历史参考是**100%标签的GPU原模型，seed42 Macro-F1 {historical_score:.2%}**。本次也使用100%源标签。", "",
        "| 方法 | seed42 | seed43 | seed44 | 平均 ± 标准差 |", "|---|---:|---:|---:|---:|"]
    for role in main_roles:
        r = agg[role]
        values = [next(x for x in groups[role] if x["seed"] == seed)["macro_f1"] for seed in seeds]
        lines.append("| " + ROLE_NAMES[role] + " | " + " | ".join(f"{v:.2%}" for v in values)
                     + f" | {r['macro_f1_mean'] * 100:.2f}% ± {r['macro_f1_std'] * 100:.2f}个百分点 |")
    lines += ["", f"选定方案seed42为{selected42['macro_f1']:.2%}，比历史{historical_score:.2%}{comparison_text(selected42['macro_f1'] - historical_score)}。"
              f"三种子均值比这一历史参考{comparison_text(selected['macro_f1_mean'] - historical_score)}；{historical_seed_wins}/{len(seeds)}个种子超过该参考值。", "",
              "![全部种子的配对结果](figures/paired_seed_f1.png)", ""]
    if "matched_supervised_ablation" in agg:
        ab = agg["matched_supervised_ablation"]
        delta = selected["macro_f1_mean"] - ab["macro_f1_mean"]
        lines += [f"**未标注数据本身的贡献：**保持结构、学习率、EMA及最终更新次数相同，加入半监督后的平均Macro-F1{comparison_text(delta)}。"
                  + ("本轮支持未标注数据带来额外帮助。" if delta > 0 else "本轮未显示未标注数据带来额外提升。"), ""]
    else:
        lines += ["这次选中的方案是纯监督改进，未使用未标注数据；庚、辛只参与了候选中的半监督方案。", ""]
    lines += ["![四个相位的识别效果](figures/per_class_f1.png)", "",
              "| 相位 | 原模型平均F1 | 改进方案平均F1 | 变化 |", "|---|---:|---:|---:|"]
    differences = []
    for phase, name in zip(PHASES, PHASE_CN):
        a = next(r for r in phase_rows if r["role"] == "selected" and r["phase"] == phase)
        b = next(r for r in phase_rows if r["role"] == "matched_original" and r["phase"] == phase)
        differences.append((a["mean_f1"] - b["mean_f1"], name))
        lines.append(f"| {name} | {b['mean_f1']:.2%} | {a['mean_f1']:.2%} | {(a['mean_f1'] - b['mean_f1']) * 100:+.2f}个百分点 |")
    largest = max(differences)
    lowest = min(differences)
    lines += ["", f"相位变化中，{largest[1]}变化最大（{largest[0] * 100:+.2f}个百分点），{lowest[1]}变化最小（{lowest[0] * 100:+.2f}个百分点）。"
              "EMA希望减少每一步训练的波动；细节支路希望保留更细的时间信息。上表显示实际变化，具体机制仍需通过单独消融判断。", "",
              "## 方案怎么选出来", "",
              "只在乙、丙、丁之间轮流留出一人验证。每折最多30轮，连续10轮未改善便停止；按三折各自最佳Macro-F1的平均值排序。改进方案从预先规定的5个新候选中选出，原模型单独列为参考。", "",
              "| 排名 | 候选方案 | 源验证平均Macro-F1 | 三折最佳轮数 | 最终拟合轮数 |", "|---:|---|---:|---|---:|"]
    for row in source_rows:
        name = NAMES[row["candidate"]] + ("（选定）" if row["selected"] else "")
        lines.append(f"| {row['rank']} | {name} | {row['source_mean_best_macro_f1']:.2%} | {row['inner_best_epochs']} | {row['refit_epochs']} |")
    lines += ["", "![源内部选择结果](figures/source_selection.png)", "",
              "## 算力与模型记录", "",
              "| 方法 | 最终轮数 / 更新数 | 可训练参数 | 每次拟合平均耗时 | 拟合峰值显存最大值 |", "|---|---:|---:|---:|---:|"]
    for role in main_roles:
        r = agg[role]
        lines.append(f"| {ROLE_NAMES[role]} | {r['epochs']} / {r['updates']} | {r['trainable_parameters']:,} | {r['refit_seconds_mean']:.1f}秒 | {r['peak_allocated_mib_max']:.1f} MiB |")
    cache = preflight["u_cache"]
    lines += ["", f"以上是**读取已缓存特征后训练头部**的实测开销。预先用冻结SLIP提取庚、辛的原始视图和4个增强视图，另耗时{cache['elapsed_seconds']:.1f}秒，"
              f"该阶段峰值分配显存{cache['peak_allocated_mib']:.1f} MiB。冻结编码器有{protocol['frozen_encoder_parameters']:,}个参数。",
              "各组匹配最终更新次数；候选搜索、EMA、细节支路和未标注前向的总计算量不同。显存为PyTorch分配峰值，不含其他进程与完整驱动开销。GPU FP32，AMP/TF32关闭。", ""]
    repro = summary["historical_reproduction"]
    if "weights_exact" in repro:
        if repro["weights_exact"] and repro["probabilities_exact"]:
            lines.append(f"历史基线复现通过：原模型参数和甲的逐点预测概率与历史记录完全相同，Macro-F1 {repro['current_macro_f1']:.2%}。")
        else:
            lines.append(f"历史基线未达到逐位复现：参数一致={repro['weights_exact']}，概率一致={repro['probabilities_exact']}；"
                         f"复跑Macro-F1 {repro['current_macro_f1']:.2%}，历史{repro['historical_macro_f1']:.2%}。")
    else:
        lines.append("原模型本次按内部验证选出的轮数与历史不同，历史参考与本轮同预算对照分别报告。")
    lines += ["", "选定方案的最终检查点（全部种子均保留，seed42不是按测试成绩挑出的）：", ""]
    for r in groups["selected"]:
        checkpoint = root / "runs" / r["run_id"] / "checkpoints/last.pt"
        lines.append(f"- [seed{r['seed']}：last.pt]({link(checkpoint, dest)})")
    lines += ["", "last.pt保存评估权重，并分别保留学生权重、EMA、优化器、调度器和随机状态。冻结SLIP按检查点记录的路径与SHA256恢复；best_val.pt是源内部验证模型。", "",
              "这是一位测试运动员上的探索性结果，三个种子衡量训练波动。历史甲结果已见，本轮未按甲的新结果更换方案或种子。"
              "若要作为泛化结论，下一步应固定本方案，扩大留人测试。", "",
              "[Mean Teacher方法](https://arxiv.org/abs/1703.01780)提供平均老师模型的思路；原始信号细节支路是本项目工程提案，本轮方法不称为原版ACS-HAR。", ""]
    stage_files = sorted((root / "step").glob("058-*.md"))
    stage_path = args.stage_file or (stage_files[0] if len(stage_files) == 1 else None)
    stage_text = f"[阶段058]({link(stage_path, dest)})" if stage_path else "阶段058（项目step阶段记录）"
    audit_path = exp / "audit.json"
    if audit_path.exists():
        audit = load(audit_path)
        files.append(audit_path)
        dump(dest / "audit.json", audit)
        audit_text = " · [独立核验：" + str(audit.get("status", "unknown")) + "](audit.json)"
    else:
        audit_text = " · 独立核验记录待生成"
    lines += [stage_text + audit_text + " · [全部运行](per_run_results.csv) · [三种子汇总](aggregate_results.csv) · [逐种子配对](paired_results.csv)", ""]
    (dest / "report.md").write_text("\n".join(lines))
    conclusions = dict(selected_candidate=winner, selected_mean_macro_f1=selected["macro_f1_mean"],
        matched_original_mean_macro_f1=control["macro_f1_mean"], mean_delta_pp=mean_delta * 100,
        positive_paired_seeds=positive, seeds=seeds, selected_seed42_macro_f1=selected42["macro_f1"],
        historical_reference_macro_f1=historical_score, seed42_exceeds_historical=selected42["macro_f1"] > historical_score,
        selected_mean_exceeds_historical=selected["macro_f1_mean"] > historical_score,
        selected_mean_exceeds_matched_original=mean_delta > 0,
        all_confirmation_seeds_reported=True, method_selection_changed_by_report=False)
    dump(dest / "conclusions.json", conclusions)
    dump(dest / "analysis_sources.json", {str(p): digest(p) for p in dict.fromkeys(files)})
    print(json.dumps(dict(report=str(dest / "report.md"), **conclusions), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
