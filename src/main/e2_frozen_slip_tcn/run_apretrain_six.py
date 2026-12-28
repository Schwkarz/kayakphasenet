"""A-PRETRAIN: complete-six E2 head on a paired-seed random frozen SLIP encoder."""
import argparse, json, os, shutil, sys
from pathlib import Path
import yaml

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'common_six_random_frozen'))
import common_random as random_common
sys.path.insert(0,str(HERE.parent/'e2_frozen_slip_tcn'))
import run_six as base

for name in ['ROOT','MANIFEST','CACHE','CKPT_HASH','NAMES','INCLUDED','EXCLUDED','sha','dump','module','manifest','seed','data_for','metrics','gap_test']:
    setattr(base,name,getattr(random_common,name))

original_setup=base.setup
def setup(args):
    out,cfg=original_setup(args);cm=json.loads((random_common.CACHE/'manifest.json').read_text())
    assert cm['encoder_seed']==args.seed and cm['encoder_type']=='random_initialized_frozen'
    cfg.update(experiment='APRETRAIN',dataset='kayak_phase_v2_six_random_frozen_20260913',
        protocol='6 outer LOSO x 5 inner LOSO; final refit five; paired random-frozen SLIP encoder control',
        pretraining=False,encoder_initialization='random_initialized_same_architecture_frozen',random_encoder_seed=args.seed,
        random_encoder_state_sha256=cm['encoder']['state_sha256'],checkpoint_sha256=None,feature_cache=str(random_common.CACHE),
        feature_cache_manifest_sha256=random_common.sha(random_common.CACHE/'manifest.json'),
        control_statement='Only the frozen encoder initialization/checkpoint differs from deterministic pretrained E2 of the paired seed.')
    for path in [Path(__file__),HERE.parent/'common_six_random_frozen/common_random.py']:
        shutil.copy2(path,out/'artifacts/code_snapshot'/path.name)
    base.dump(out/'artifacts/code_hashes.json',{str(p):base.sha(p) for p in (out/'artifacts/code_snapshot').iterdir()})
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    return out,cfg

base.setup=setup

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',choices=['APRETRAIN'],required=True);ap.add_argument('--test',choices=random_common.INCLUDED,required=True)
    ap.add_argument('--seed',type=int,required=True);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--output',required=True);args=ap.parse_args()
    assert int(os.environ.get('KAYAK_RANDOM_ENCODER_SEED','-1'))==args.seed
    original_command=sys.executable+' '+' '.join(sys.argv)+'\n'
    sys.argv=[sys.argv[0],'--experiment','E2','--test',args.test,'--seed',str(args.seed),'--device',args.device,'--output',args.output]
    base.main()
    out=Path(args.output);m=json.loads((out/'metrics.json').read_text());m.update(experiment='APRETRAIN',pretraining=False,
        random_encoder_seed=args.seed,random_encoder_state_sha256=json.loads((random_common.CACHE/'manifest.json').read_text())['encoder']['state_sha256'])
    base.dump(out/'metrics.json',m)
    (out/'command.txt').write_text(original_command)
    (out/'summary.md').write_text(f"# {out.name}\n\n- Status: completed; A-PRETRAIN complete-six causal control.\n- Model head: identical FrozenTokenTCN budget to E2; seed {args.seed}.\n- Frozen encoder: same SLIP architecture, random initialization seed {args.seed}; no pretrained checkpoint loaded.\n- Test: {args.test}; outer train: {m['outer_train']}; five inner subjects, then five-person refit.\n- Macro-F1: {m['macro_f1']:.6f}; Balanced accuracy: {m['balanced_accuracy']:.6f}.\n- Inner mean score: {m['best_val_macro_f1']:.6f}; refit epoch: {m['selected_epoch']}.\n- Encoder state SHA256: {m['random_encoder_state_sha256']}.\n- Checkpoint: {m['checkpoint']}; all three paired seeds must be retained regardless of result.\n- This isolates pretrained versus random frozen representation; it does not compare end-to-end training from scratch.\n")

if __name__=='__main__':main()
