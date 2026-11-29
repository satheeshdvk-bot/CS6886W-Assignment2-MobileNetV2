"""Generate final report tables and figures from completed experiment records."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(root):
    results = root / 'results'
    out = results / 'phase9'
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(results / 'tables/final_compression_results.csv')
    baseline = json.loads((results / 'baseline_evaluation.json').read_text())
    gpu = json.loads((results / 'baseline_gpu_memory.json').read_text())
    selection = json.loads((results / 'final_model_selection.json').read_text())
    sync = json.loads((results / 'wandb_final_sync.json').read_text())
    metrics = ['test_accuracy','model_compression_ratio','weight_compression_ratio','activation_compression_ratio','gpu_peak_inference_mb']
    assert len(df) == df.experiment.nunique() == 18
    assert (df.test_samples == 10000).all()
    assert np.isfinite(df[metrics].to_numpy()).all()
    assert (df.profile_batch_size == gpu['profile_batch_size']).all()
    df['id'] = df.experiment.str.extract(r'exp-(\d+)')[0].map(lambda x: 'E'+x)
    df['gpu_peak_reduction_pct'] = 100*(1-df.gpu_peak_inference_mb/gpu['gpu_peak_inference_mb'])
    df['activation_metadata_bytes'] = df.activation_scale_bytes + df.activation_zero_point_bytes
    df['activation_payload_ratio'] = df.original_activation_bytes/df.packed_activation_bytes
    df['activation_ratio_verified'] = df.original_activation_bytes/(df.packed_activation_bytes+df.activation_metadata_bytes)
    assert np.allclose(df.activation_ratio_verified,df.activation_compression_ratio)
    assert np.allclose(df.original_weight_bytes/df.compressed_weight_bytes,df.weight_compression_ratio)
    assert np.allclose(baseline['model_bytes']/df.model_bytes,df.model_compression_ratio)
    df.to_csv(out/'70_final_experiments.csv',index=False)
    df[['experiment','original_weight_bytes','compressed_weight_bytes','weight_compression_ratio','original_activation_bytes','packed_activation_bytes','activation_metadata_bytes','activation_ratio_verified']].to_csv(out/'71_compression_ratios.csv',index=False)
    df[['experiment','packed_weight_bytes','weight_scale_bytes','activation_scale_bytes','activation_zero_point_bytes','metadata_bytes_estimated','total_overhead_bytes','overhead_pct','total_tensor_bytes','model_bytes','model_size_mb']].to_csv(out/'72_storage_overhead.csv',index=False)
    memcols=['gpu_model_resident_mb','gpu_input_mb','gpu_peak_inference_mb','gpu_temporary_inference_mb']
    pd.concat([pd.DataFrame([{'experiment':'FP32',**gpu,'gpu_peak_reduction_pct':0}]),df],ignore_index=True)[['experiment','profile_batch_size',*memcols,'gpu_peak_reduction_pct']].to_csv(out/'73_gpu_memory.csv',index=False)
    selected=df.set_index('experiment').loc[selection['selected_experiments']].reset_index()
    cols=['experiment','test_accuracy','accuracy_drop_pp','model_size_mb','model_compression_ratio','weight_compression_ratio','activation_compression_ratio','gpu_peak_inference_mb']
    selected[cols].to_csv(out/'74_selected_models.csv',index=False)
    # Non-dominance in validation accuracy and persistent model compression only.
    vals=df[['validation_accuracy','model_compression_ratio']].to_numpy()
    keep=[not np.any(np.all(vals>=v,axis=1)&np.any(vals>v,axis=1)) for v in vals]
    df.loc[keep].sort_values('model_compression_ratio').to_csv(out/'76_pareto_validation.csv',index=False)
    df[df.id.isin(['E17','E18'])][cols+['validation_accuracy']].to_csv(out/'77_qat_comparison.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/name,dpi=300,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.6)); colors=['#254f77' if x in selection['selected_experiments'] else '#a6b8c8' for x in df.experiment]
    ax.bar(df.id,df.test_accuracy,color=colors); ax.axhline(baseline['test_accuracy'],ls='--',color='#333333',label='FP32 baseline'); ax.set(ylabel='Test top-1 accuracy (%)',ylim=(0,105),xlabel='Experiment'); ax.legend(); save(fig,'74_test_accuracy.png')
    fig,ax=plt.subplots(figsize=(8,5));
    for label,mask,color,marker in [('Uniform',df.id.str[1:].astype(int)<=8,'#8497a5','o'),('Mixed / adaptive / QAT',df.id.str[1:].astype(int)>8,'#206b88','D')]:
        ax.scatter(df.loc[mask,'model_compression_ratio'],df.loc[mask,'test_accuracy'],label=label,c=color,marker=marker)
    ax.scatter(1,baseline['test_accuracy'],marker='*',s=140,c='#222222',label='FP32');
    for _,r in selected.iterrows():
        offset={'E03':(7,-16),'E11':(-35,12),'E18':(8,10)}.get(r.id,(5,6)); ax.annotate(r.id,(r.model_compression_ratio,r.test_accuracy),xytext=offset,textcoords='offset points')
    ax.set(xlabel='Model compression ratio (×)',ylabel='Test top-1 accuracy (%)',ylim=(0,105));ax.legend(loc='center right'); ax.grid(alpha=.15);save(fig,'75_accuracy_compression.png')
    fig,ax=plt.subplots(figsize=(8,4.8)); p=pd.concat([pd.DataFrame([{'id':'FP32',**gpu}]),selected]); x=np.arange(len(p)); ax.bar(x-.18,p.gpu_model_resident_mb,.36,label='Model resident');ax.bar(x+.18,p.gpu_peak_inference_mb,.36,label='Peak inference');ax.set(xticks=x,xticklabels=p.id,ylabel='Incremental allocated GPU memory (MB)');ax.legend();save(fig,'73_gpu_memory.png')
    fig,ax=plt.subplots(figsize=(8,4.8));ax.scatter(df.model_compression_ratio,df.validation_accuracy,c='#a6b8c8'); front=df.loc[keep].sort_values('model_compression_ratio');ax.plot(front.model_compression_ratio,front.validation_accuracy,'o--',color='#206b88',label='Non-dominated');ax.set(xlabel='Model compression ratio (×)',ylabel='Validation accuracy (%)',ylim=(0,105));ax.legend();save(fig,'76_pareto.png')
    qat=df[df.id.isin(['E17','E18'])];fig,ax=plt.subplots(figsize=(6,4));x=np.arange(len(qat));ax.bar(x-.18,qat.validation_accuracy,.36,label='Validation');ax.bar(x+.18,qat.test_accuracy,.36,label='Test');ax.set(xticks=x,xticklabels=['Before QAT','After QAT'],ylabel='Accuracy (%)',ylim=(0,100));ax.legend();save(fig,'77_qat_recovery.png')
    # Export concise report metrics and verification status.
    summary={'baseline_test_accuracy':baseline['test_accuracy'],'experiments':len(df),'wandb_sync':sync,'selected_models':selected[cols].to_dict('records'),'maxima':{m:df.loc[df[m].idxmax(),['experiment',m,'test_accuracy']].to_dict() for m in ['model_compression_ratio','weight_compression_ratio','activation_compression_ratio']},'pareto_experiments':front.experiment.tolist()}
    (out/'80_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    print('Phase 9 numerical analysis complete. W&B chart capture remains separate.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir',type=Path,default=Path.cwd())
    main(parser.parse_args().project_dir)
