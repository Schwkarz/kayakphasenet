#!/usr/bin/env python3
"""Freeze the four-athlete cohort manifest and audit the deterministic-SLIP gate."""
import argparse,hashlib,json,platform,subprocess,sys
from datetime import datetime,timedelta,timezone
from pathlib import Path

ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
SOURCE=ROOT/'data/manifests/kayak_phase_v2/frozen_manifest.json'
DEST=ROOT/'data/manifests/kayak_phase_v2_four_20260912/frozen_manifest.json'
INCLUDED=['甲','乙','丙','丁'];EXCLUDED=['戊','己'];TZ=timezone(timedelta(hours=8))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    source=json.loads(SOURCE.read_text());rows={r['athlete_id']:r for r in source['sessions']}
    assert list(rows)==['甲','乙','戊','丙','己','丁'] and not (set(INCLUDED)&set(EXCLUDED))
    cohort=dict(source)
    cohort.update(dataset_version='kayak_phase_v2_four_20260912',created_at=datetime.now(TZ).isoformat(),
        source_manifest=str(SOURCE),source_manifest_sha256=sha(SOURCE),included_athletes=INCLUDED,excluded_athletes=EXCLUDED,
        cohort_policy='User-directed post-hoc exclusion of suspected right-wrist athletes Mao and Qian; no source NPZ, labels, axes, or synchronization changed.',
        sessions=[rows[p] for p in INCLUDED])
    DEST.parent.mkdir(parents=True,exist_ok=True)
    if DEST.exists():
        assert json.loads(DEST.read_text())==cohort,'existing cohort manifest differs'
    else:dump(DEST,cohort)
    attention=ROOT.parent/'SLIP/model_factory/ts_transformer.py';text=attention.read_text()
    assert text.count('dropout_p=self.attention_dropout if self.training else 0.0')==2
    assert text.count('dropout_p=self.attn_dropout if self.training else 0.0')==1
    checkpoint=ROOT.parent/'SLIP/ckpt/SLIP_gemma270.pth'
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total','--format=csv,noheader'],text=True).splitlines()
    result=dict(status='passed',created_at=datetime.now(TZ).isoformat(),objective='four-athlete deterministic SLIP E1/E2 controlled comparison',
        source_manifest=str(SOURCE),source_manifest_sha256=sha(SOURCE),cohort_manifest=str(DEST),cohort_manifest_sha256=sha(DEST),
        included_athletes=INCLUDED,excluded_athletes=EXCLUDED,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        attention_source=str(attention),attention_source_sha256=sha(attention),eval_attention_dropout_guard_count=3,
        controls=['aligned NPZ','labels','sync offsets','400-sample windows','train/eval strides','no augmentation','E1/E2 architecture and head budgets'],
        protocol='4 outer LOSO x 3 inner LOSO; final refit three',python=sys.version,platform=platform.platform(),gpus=gpus)
    dump(args.output,result);print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
