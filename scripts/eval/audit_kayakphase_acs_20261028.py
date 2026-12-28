"""Independent saved-prediction audit and automatic report; no model inference."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import numpy as np
import torch
ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
sys.path.insert(0,str(ROOT/'src/main/common_four_deterministic'))
import common_four as common
TEMPORAL=common.module(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py','independent_kayak_acs_temporal')
NAMES=common.NAMES
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def csv_write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True);args=ap.parse_args()
    exp=args.experiment;summary=json.loads((exp/'summary.json').read_text());assert summary['status']=='completed'
    records={a:json.loads((ROOT/'runs'/name/'metrics.json').read_text()) for a,name in summary['runs'].items()}
    selection=json.loads((exp/'model_selection_frozen_before_test.json').read_text())
    frozen=json.loads((exp/'both_final_models_frozen_before_test.json').read_text())
    access=json.loads((exp/'outer_access.json').read_text())
    assert frozen['frozen_at']<=access['accessed_at'];assert frozen['source_selection_sha256']==common.sha(exp/'model_selection_frozen_before_test.json')
    assert access['final_freeze_sha256']==common.sha(exp/'both_final_models_frozen_before_test.json')
    chosen=[];per_run={};supports={};sources_verified=0
    for sel in selection['selection']:
        val=sel['validation_person'];idx=summary['protocol']['source_people'].index(val)
        curves=[records[a]['inner'][idx]['curves'] for a in ['supervised','ssl']]
        scores=np.mean([[x['val_macro_f1'] for x in curve] for curve in curves],0)
        assert int(np.argmax(scores))+1==sel['epoch'];assert np.array_equal(scores,np.array(sel['all_paired_means']))
        chosen.append(sel['epoch'])
    assert int(np.median(chosen))==selection['common_refit_epochs']
    for arm,record in records.items():
        out=ROOT/'runs'/record['run_id'];snap=json.loads((out/'artifacts/source_hashes.json').read_text())
        for source,info in snap.items():
            assert common.sha(Path(info['snapshot']))==info['sha256']
            assert common.sha(Path(source))==info['sha256'];sources_verified+=1
        d=np.load(out/'predictions/test_predictions.npz');metric=common.metrics(d['y_true'],d['y_pred'])
        contract=json.loads((out/'artifacts/data_contract.json').read_text())
        assert set(contract)=={'乙','丙','丁'}
        for person,source in contract.items():
            assert '202608' in source['source'] and common.sha(Path(source['source']))==source['source_sha256']
            with np.load(source['source']) as raw:
                imu=raw['imu'].astype('float32');t=raw['timestamp_ms'];seg=raw['continuous_segment_id']
                valid=raw['valid_supervision']&(raw['phase_id']>0)
                ids=np.flatnonzero(valid);count=int(np.floor(len(ids)*.25));lo=(len(ids)-count)//2
                visible=np.zeros(len(imu),bool);visible[ids[lo:lo+count]]=True
                all_windows=common.windows(imu,np.zeros(len(imu),dtype='int64'),t,seg,200)
                keep=~visible[all_windows['start'][:,None]+np.arange(400)].any(1)
                ux=all_windows['x'][keep]
            assert len(ux)==source['unlabeled_windows'] and hashlib.sha256(ux.tobytes()).hexdigest()==source['unlabeled_x_sha256']
        for key in ['macro_f1','balanced_accuracy','accuracy','micro_f1','weighted_f1','support']:
            assert abs(metric[key]-record[key])<1e-12,(arm,key)
        assert metric['confusion_matrix']==record['confusion_matrix']
        assert np.array_equal(d['probabilities'].argmax(-1),d['y_pred'])
        temporal=TEMPORAL.evaluate(d['y_true'],d['y_pred'],d['timestamps_ms'])
        assert abs(temporal['segmental']['f1_at_25']['f1']-record['temporal']['segmental']['f1_at_25']['f1'])<1e-12
        assert np.unique(d['timestamps_ms']).size==d['timestamps_ms'].size
        supports[arm]={k:d[k].copy() for k in ['sample_ids','timestamps_ms','y_true']}
        final=out/'checkpoints/last.pt';assert common.sha(final)==frozen['checkpoints'][arm]['sha256']
        checkpoint=torch.load(final,map_location='cpu',weights_only=False)
        for field in ['model_state_dict','optimizer_state_dict','scheduler_state_dict','rng_state','confidence_state','encoder','encoder_parameter_sha256']:
            assert field in checkpoint
        assert checkpoint['global_step']==record['optimizer_steps'] and checkpoint['epoch']==record['outer_refit_epochs']
        assert checkpoint['encoder']['checkpoint_sha256']==summary['protocol']['encoder_checkpoint_sha256']
        assert checkpoint['train_people']==['乙','丙','丁'] and checkpoint['validation_person'] is None and not checkpoint['july_used']
        inner_best=torch.load(out/'checkpoints/best_val.pt',map_location='cpu',weights_only=False)
        assert inner_best['checkpoint_role']=='inner_validation_selection' and inner_best['validation_person'] in ['乙','丙','丁']
        for fit in record['inner']+[record['refit']]:
            assert '甲' not in fit['train_people'] and fit['validation_person'] not in fit['train_people']
            assert all(x in ['乙','丙','丁'] for x in fit['train_people']) and not fit['july_used']
        curves=list(csv.DictReader((out/'metrics.csv').open(encoding='utf-8-sig')))
        inner_rows=[x for x in curves if x['stage']=='inner'];refit_rows=[x for x in curves if x['stage']=='outer_refit']
        assert len(inner_rows)==60
        assert all(x['val_loss']!='' and np.isfinite(float(x['val_loss'])) for x in inner_rows)
        assert all(x['val_loss']=='' and x['val_macro_f1']=='' for x in refit_rows)
        if arm=='ssl':assert sum(int(x['unlabeled_views_encoded']) for x in curves)>0 and max(float(x['pseudo_acceptance']) for x in curves)>0
        del checkpoint,inner_best
        per_run[arm]={'run_id':record['run_id'],'prediction_metrics_recomputed':True,'temporal_recomputed':True,'checkpoint_and_rng_complete':True,
          'source_snapshots_verified':True,'inner_real_val_loss':True,'refit_blank_val_loss':True,'person_isolation':True,'july_used':False}
    for key in ['sample_ids','timestamps_ms','y_true']:assert np.array_equal(supports['supervised'][key],supports['ssl'][key])
    for a,b in zip(records['supervised']['inner']+[records['supervised']['refit']],records['ssl']['inner']+[records['ssl']['refit']]):
        for key in ['initial_state_sha256','paired_labeled_input_sha256','paired_labeled_feature_sha256','class_counts','class_weights','steps','epochs_ran','exposures_per_epoch']:
            assert a[key]==b[key],key
    assert common.sha(Path(summary['protocol']['encoder_checkpoint']))==summary['protocol']['encoder_checkpoint_sha256']
    audit={'status':'passed','runs':per_run,'saved_predictions_recomputed':True,'matched_test_support':True,'matched_initialization_labeled_inputs_features_and_updates':True,
      'source_selection_recomputed':True,'selection_and_both_refits_before_current_test':True,'encoder_reference_sha256_verified':True,
      'source_files_verified':sources_verified,'phase_labels_used_only_as_declared':True,'july_used':False,'test_points':int((supports['ssl']['y_true']>=0).sum())}
    dump(exp/'audit.json',audit)
    dest=ROOT/'paper/results/20261028_kayakphase_acs_august';dest.mkdir(parents=True,exist_ok=False)
    (dest/'figures/data').mkdir(parents=True)
    csv_write(dest/'main_results.csv',summary['comparison']);dump(dest/'audit.json',audit);dump(dest/'source_selection.json',selection)
    phases=[]
    for arm,r in records.items():
        for phase,m in r['per_class'].items():phases.append({'arm':arm,'run_id':r['run_id'],'phase':phase,**m})
    csv_write(dest/'figures/data/per_phase_metrics.csv',phases)
    curve_data=[]
    for arm,r in records.items():
        with (ROOT/'runs'/r['run_id']/'metrics.csv').open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):curve_data.append({'arm':arm,**row})
    csv_write(dest/'figures/data/training_curves.csv',curve_data)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'supervised':'#526D8B','ssl':'#0D9488'}
    fig,ax=plt.subplots(1,2,figsize=(12,4.6))
    for i,(arm,r) in enumerate(records.items()):
        ax[0].bar(np.arange(3)+(i-.5)*.34,[r['macro_f1']*100,r['balanced_accuracy']*100,r['temporal']['segmental']['f1_at_25']['f1']],.34,label=arm,color=colors[arm])
        ax[1].bar(np.arange(4)+(i-.5)*.34,[r['per_class'][p]['f1']*100 for p in NAMES],.34,label=arm,color=colors[arm])
    ax[0].set_xticks(range(3),['Macro-F1','Balanced accuracy','Segment F1@25']);ax[1].set_xticks(range(4),['Entry','Pull','Exit','Recovery'])
    for a in ax:a.set_ylim(0,100);a.set_ylabel('Score (%)');a.legend();a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
    fig.suptitle('KayakPhaseNet | August only | 25% labels | Liu held out | seed 42');fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(dest/'figures'/('paired_comparison.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    d=np.load(ROOT/'runs'/records['supervised']['run_id']/'predictions/test_predictions.npz');e=np.load(ROOT/'runs'/records['ssl']['run_id']/'predictions/test_predictions.npz')
    tt=(d['timestamps_ms'].reshape(-1)-d['timestamps_ms'].reshape(-1)[0])/1000;keep=tt<12
    truth=d['y_true'].reshape(-1)[keep];a=d['y_pred'].reshape(-1)[keep];b=e['y_pred'].reshape(-1)[keep]
    csv_write(dest/'figures/data/prediction_first12_seconds.csv',[{'seconds':float(t),'truth':int(y),'supervised':int(p),'ssl':int(q)} for t,y,p,q in zip(tt[keep],truth,a,b)])
    fig,axes=plt.subplots(3,1,figsize=(12,6),sharex=True)
    for axis,label,pred,col in zip(axes,['Ground truth','Supervised','Semi-supervised'],[truth,a,b],['#343E4B',colors['supervised'],colors['ssl']]):
        axis.step(tt[keep],pred,where='post',color=col);axis.set_yticks(range(4),['Entry','Pull','Exit','Recovery']);axis.set_ylabel(label);axis.grid(alpha=.2)
    axes[-1].set_xlabel('Seconds from first scoring window');fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(dest/'figures'/('prediction_timeline.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for axis,(stage,val) in zip(axes.flat,[('inner','乙'),('inner','丙'),('inner','丁'),('outer_refit','')]):
        for arm in ['supervised','ssl']:
            rr=[r for r in curve_data if r['arm']==arm and r['stage']==stage and r['inner_val']==val]
            key='val_macro_f1' if stage=='inner' else 'train_loss'
            axis.plot([int(x['epoch']) for x in rr],[float(x[key]) for x in rr],label=arm,color=colors[arm])
        axis.set_title('Source validation '+{'乙':'Chen','丙':'Hu','丁':'Li'}[val] if val else 'Final refit training loss');axis.set_xlabel('Epoch');axis.set_ylabel('Macro-F1' if val else 'Loss');axis.legend();axis.grid(alpha=.2)
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(dest/'figures'/('training_curves.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    sup,ssl=records['supervised'],records['ssl'];delta=100*(ssl['macro_f1']-sup['macro_f1'])
    lines=['# KayakPhaseNet接入ACS-HAR：仅八月小测试','',
      f'**同样{ssl["outer_refit_epochs"]}轮、{ssl["optimizer_steps"]}次更新，监督Macro-F1为{sup["macro_f1"]:.2%}，半监督为{ssl["macro_f1"]:.2%}，变化{delta:+.2f}个百分点。**','',
      '甲整个人留出测试，乙、丙、丁用于训练和三内折验证；每人只开放25%居中连续标签，剩余八月信号用于半监督。七月不使用，戊、己不纳入。','',
      '## 做了什么','',
      '保留实际预训练SLIP与原TCN结构；SLIP冻结、仅训练TCN。先逐窗归一化，再做弱缩放/强增强；时间扭曲同步移动伪标签概率。半监督采用动态阈值、Lu=1与代码形式focal权重0.05。原KayakPhaseNet当前权重验证惯例保留，不另加模型权重EMA。','',
      '两组共享初始化、标签顺序、增强输入、编码特征、标签dropout种子与类别权重，独立优化；AdamW lr=1e-3、weight decay=1e-4，batch8/U16，FP32，encoder micro2。三个源验证对完整20轮，按两组共同验证规则选同一最终轮数，再冻结双方refit模型后测试。','',
      '## 结果','', '| 方法 | 轮数/更新 | Macro-F1 | Balanced Accuracy | F1@25 |','|---|---|---:|---:|---:|']
    for arm,r in records.items():lines.append(f'| {arm} | {r["outer_refit_epochs"]}/{r["optimizer_steps"]} | {r["macro_f1"]:.2%} | {r["balanced_accuracy"]:.2%} | {r["temporal"]["segmental"]["f1_at_25"]["f1"]:.2f} |')
    lines+=['','![总体与逐相位](figures/paired_comparison.png)','','| 相位 | 监督F1 | 半监督F1 | 变化（百分点） |','|---|---:|---:|---:|']
    for p,name in zip(NAMES,['入水','拉桨','出水','回桨']):
        a=sup['per_class'][p]['f1'];b=ssl['per_class'][p]['f1'];lines.append(f'| {name} | {a:.2%} | {b:.2%} | {100*(b-a):+.2f} |')
    lines+=['','![同一前12秒预测](figures/prediction_timeline.png)','','![真实训练与源验证曲线](figures/training_curves.png)','','## 核验和模型','',
      f'统一评分{audit["test_points"]}个点。保存预测重算、相同评分支持、源选择规则、配对输入/初始化/更新、真实验证损失、检查点/RNG、源码与冻结编码器SHA256全部通过。',
      '每组最终模型为对应run的checkpoints/last.pt，读取model_state_dict；冻结SLIP由checkpoint内外部路径和SHA256恢复。best_val.pt仅是源内层真实最佳。',
      f'配对训练进程峰值显存{sup["peak_gpu_memory_mib_paired_process"]:.2f} MiB；两组共享标签编码，累计峰值不代表各组独立显存或耗时。',
      '本轮是甲留出、seed42的小测试，历史甲结果已见；不按本轮测试分数追加搜索，下一步固定规则再验证其他留出人和种子。','',
      '完整结果、配置、日志、预测、嵌入和优化器状态：']
    for r in records.values():lines.append('- `'+r['run_id']+'`')
    (dest/'report.md').write_text('\n'.join(lines)+'\n')
    dump(dest/'analysis_sources.json',{str(exp/'summary.json'):common.sha(exp/'summary.json'),**{str(ROOT/'runs'/r['run_id']/'metrics.json'):common.sha(ROOT/'runs'/r['run_id']/'metrics.json') for r in records.values()}})
    print(json.dumps({'audit':'passed','report':str(dest/'report.md'),'macro_f1_delta_pp':delta,'comparison':summary['comparison']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
