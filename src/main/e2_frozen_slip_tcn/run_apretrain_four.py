"""A-PRETRAIN: curated-four E2 head on a paired-seed random frozen SLIP encoder."""
import argparse,json,os,shutil,sys
from pathlib import Path
import numpy as np
import torch,yaml

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'common_four_random_frozen'))
import common_random as random_common
sys.path.insert(0,str(HERE.parent/'e2_frozen_slip_tcn'))
import run_four as base

for name in ['ROOT','MANIFEST','CACHE','CKPT_HASH','NAMES','INCLUDED','EXCLUDED','sha','dump','module','manifest','seed','data_for','metrics','gap_test']:
    setattr(base,name,getattr(random_common,name))

original_setup=base.setup
def setup(args):
    out,cfg=original_setup(args);(out/'artifacts/inner_predictions').mkdir();cm=json.loads((random_common.CACHE/'manifest.json').read_text())
    assert cm['encoder_seed']==args.seed and cm['encoder_type']=='random_initialized_frozen'
    cfg.update(experiment='APRETRAIN',dataset='kayak_phase_v2_four_random_frozen_20260913',
        protocol='4 outer LOSO x 3 inner LOSO; final refit three; curated gold-standard cohort; paired random-frozen SLIP encoder control',
        cohort_role='primary curated gold-standard cohort per user-provided data-quality metadata',pretraining=False,
        encoder_initialization='random_initialized_same_architecture_frozen',random_encoder_seed=args.seed,
        random_encoder_state_sha256=cm['encoder']['state_sha256'],checkpoint_sha256=None,feature_cache=str(random_common.CACHE),
        feature_cache_manifest_sha256=random_common.sha(random_common.CACHE/'manifest.json'),
        control_statement='Only the frozen encoder initialization/checkpoint differs from deterministic pretrained four-person E2 of the paired seed.')
    for path in [Path(__file__),HERE.parent/'common_four_random_frozen/common_random.py']:
        shutil.copy2(path,out/'artifacts/code_snapshot'/path.name)
    base.dump(out/'artifacts/code_hashes.json',{str(p):base.sha(p) for p in (out/'artifacts/code_snapshot').iterdir()})
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False));return out,cfg

original_fit=base.fit_neural
def fit_neural(exp,train,val,sets,rows,cfg,out,history,stage,epochs,select=True):
    model,state=original_fit(exp,train,val,sets,rows,cfg,out,history,stage,epochs,select)
    if val is not None and stage=='inner_validation':
        d=sets['eval'][val];norm=state['normalization'];x=torch.as_tensor((d['x']-norm['mean'])/norm['std'],device=base.DEVICE)
        prob=base.pred_neural(model,x)
        np.savez_compressed(out/'artifacts/inner_predictions'/f'{val}.npz',labels=d['y'],predictions=prob.argmax(-1),
            probabilities=prob.astype('float32'),timestamp_ms=d['t'],start=d['start'])
    return model,state

base.setup=setup;base.fit_neural=fit_neural

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',choices=['APRETRAIN'],required=True);ap.add_argument('--test',choices=random_common.INCLUDED,required=True)
    ap.add_argument('--seed',type=int,required=True);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--output',required=True);args=ap.parse_args()
    assert int(os.environ.get('KAYAK_RANDOM_ENCODER_SEED','-1'))==args.seed
    command=sys.executable+' '+' '.join(sys.argv)+'\n';sys.argv=[sys.argv[0],'--experiment','E2','--test',args.test,'--seed',str(args.seed),'--device',args.device,'--output',args.output]
    base.main();out=Path(args.output);m=json.loads((out/'metrics.json').read_text());cm=json.loads((random_common.CACHE/'manifest.json').read_text())
    m.update(experiment='APRETRAIN',pretraining=False,cohort_role='primary_curated_gold_standard',random_encoder_seed=args.seed,random_encoder_state_sha256=cm['encoder']['state_sha256'])
    base.dump(out/'metrics.json',m);(out/'command.txt').write_text(command)
    (out/'summary.md').write_text(f"# {out.name}\n\n- Status: completed; curated-four A-PRETRAIN causal control.\n- Same 1,778,436-parameter E2 temporal head; random frozen SLIP seed {args.seed}.\n- Test: {args.test}; outer train: {m['outer_train']}; three inner subjects, then three-person refit.\n- Macro-F1: {m['macro_f1']:.6f}; Balanced accuracy: {m['balanced_accuracy']:.6f}.\n- Encoder state SHA256: {m['random_encoder_state_sha256']}.\n- Cohort is the user-confirmed high-quality four-person gold-standard set; excluded Mao/Qian are retained in the separate six-person robustness analysis.\n")

if __name__=='__main__':main()
