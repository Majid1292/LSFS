"""LSFS-only benchmark and optional sensitivity analysis; never runs baseline methods."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, precision_score, recall_score
from lsfs import load_dataset_csv, lsfs_select_indices

DEFAULT = dict(k=100,b=25,r=4,top_m=50,corr_thresh=.90,seed=42,
    min_candidates=10,min_features=5,ensure_k_final=True,k_final=50,
    drop_constant=True,adaptive_lsh=True,use_lsh_score=True,alpha=.35,
    lsh_score_mode='row')

def configs(sensitivity):
    yield 'default','default',DEFAULT.copy()
    if not sensitivity: return
    groups={
      'k':[(v,{'k':v,'b':v//4,'r':4}) for v in (40,100,200,400)],
      'band_config':[(f'({b},{r})',{'k':100,'b':b,'r':r}) for b,r in ((50,2),(25,4),(20,5),(10,10))],
      'alpha':[(v,{'alpha':v}) for v in (0,.25,.35,.5,.75,1)],
      'rho':[(v,{'corr_thresh':v}) for v in (.7,.8,.9,.95)],
      'tau':[(v,{'min_candidates':v}) for v in (5,10,20,50)]}
    for name, options in groups.items():
        for value,changes in options:
            cfg=DEFAULT.copy(); cfg.update(changes)
            yield name,str(value),cfg

def classifier(name):
    if name=='LR':return LogisticRegression(max_iter=3000)
    if name=='RF':return RandomForestClassifier(n_estimators=500,random_state=42)
    return SVC(probability=True,random_state=42)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='DBS',help='Folder containing benchmark CSV files')
    parser.add_argument('--output',default='results_lsfs')
    parser.add_argument('--sensitivity',action='store_true',help='Also rerun Table 15 LSFS sensitivity grid')
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--datasets',nargs='*',help='Optional dataset stems')
    args=parser.parse_args()
    paths=sorted(Path(args.data).glob('*.csv'))
    if args.datasets: paths=[p for p in paths if p.stem in args.datasets]
    if not paths: parser.error('No dataset CSV files found. Place CSVs in DBS/ or use --data.')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    config_list=list(configs(args.sensitivity))
    pd.DataFrame([dict(parameter=p,value=v,**cfg) for p,v,cfg in config_list]).to_csv(output/'configurations.csv',index=False)
    perf=[]; diagnostics=[]; selections=[]
    for path in paths:
        X,y,_,_=load_dataset_csv(str(path))
        splits=list(StratifiedKFold(n_splits=args.folds,shuffle=True,random_state=42).split(X,y))
        print(f'\nDataset {path.stem}: n={len(y)}, p={X.shape[1]}',flush=True)
        # Cache identical configs: the default must be exactly the same across all table groups.
        cache={}
        for parameter,value,cfg in config_list:
            key=json.dumps(cfg,sort_keys=True)
            if key not in cache:
                results=[]
                for fold,(tr,te) in enumerate(splits,1):
                    fold_cfg=dict(cfg);fold_cfg['k_final']=min(50,X.shape[1])
                    try:
                        selected,diag=lsfs_select_indices(X[tr],y[tr],return_diagnostics=True,**fold_cfg)
                        if not selected: raise ValueError('No features selected')
                        metrics={}
                        for clf in ('LR','RF','SVM'):
                            model=classifier(clf)
                            model.fit(X[tr][:,selected],y[tr])
                            pred=model.predict(X[te][:,selected]); prob=model.predict_proba(X[te][:,selected])[:,1]
                            metrics[clf]=dict(f1=f1_score(y[te],pred,zero_division=0),
                                accuracy=accuracy_score(y[te],pred),
                                precision=precision_score(y[te],pred,zero_division=0),
                                recall=recall_score(y[te],pred,zero_division=0),
                                auc=roc_auc_score(y[te],prob) if len(set(y[te]))==2 else np.nan)
                        results.append((fold,selected,diag,metrics))
                    except Exception as exc:
                        print(f'FAILED: {path.stem} {parameter}={value} fold {fold}: {exc}',flush=True)
                        raise
                cache[key]=results
            for fold,selected,diag,metrics in cache[key]:
                diagnostics.append(dict(dataset=path.stem,parameter=parameter,value=value,fold=fold,**diag))
                selections.append(dict(dataset=path.stem,parameter=parameter,value=value,fold=fold,
                    selected_features=' '.join(map(str,selected))))
                for clf,score in metrics.items():
                    perf.append(dict(dataset=path.stem,parameter=parameter,value=value,fold=fold,
                        classifier=clf,features=len(selected),**score))
        # Save checkpoints after each completed dataset.
        pd.DataFrame(perf).to_csv(output/'performance_by_fold.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(output/'diagnostics_by_fold.csv',index=False)
        pd.DataFrame(selections).to_csv(output/'selected_features_by_fold.csv',index=False)
        print(f'Completed {path.stem}; saved checkpoint',flush=True)
    df=pd.DataFrame(perf)
    dataset_means=df.groupby(['dataset','parameter','value','classifier'],as_index=False).agg(
        f1=('f1','mean'),auc=('auc','mean'),accuracy=('accuracy','mean'))
    dataset_means.to_csv(output/'performance_by_dataset.csv',index=False)
    # Mean of dataset-level means, matching the table's equal-dataset averaging.
    summary=dataset_means.groupby(['parameter','value','classifier'],as_index=False).agg(
        mean_f1=('f1','mean'),sd_across_datasets=('f1','std'),mean_auc=('auc','mean'),datasets=('dataset','nunique'))
    summary.to_csv(output/'table15_sensitivity_summary.csv',index=False)
    main=summary[summary.parameter=='default']
    print('\nDefault LSFS (Table 8 comparison):\n',main.to_string(index=False))
    if args.sensitivity:
        print('\nSensitivity results saved to',output/'table15_sensitivity_summary.csv')
    print('\nNOTE: These are NEW LSFS results, not automatically the same as the old manuscript values.')

if __name__=='__main__':main()
