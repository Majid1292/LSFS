"""Cross-validated LSFS vs. baseline feature selection; uses lsfs.py as the sole LSFS implementation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE, SelectFromModel
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from lsfs import load_dataset_csv, lsfs_select_indices

LSFS_CONFIG = dict(k=100,b=25,r=4,top_m=50,corr_thresh=.90,seed=42,
    min_candidates=10,min_features=5,ensure_k_final=True,k_final=50,
    drop_constant=True,adaptive_lsh=True,use_lsh_score=True,alpha=.35,
    lsh_score_mode='row')
METHODS = ('LSFS','MI','RF-Imp','ANOVA','mRMR','ReliefF','RFE','L1-LogReg','L1-LinSVC','HSICLasso')

def select(method, X, y, budget):
    budget = min(budget, X.shape[1])
    if method == 'LSFS':
        cfg = dict(LSFS_CONFIG,k_final=budget)
        return lsfs_select_indices(X,y,**cfg)
    if method == 'MI':
        return np.argsort(-mutual_info_classif(X,y,random_state=42))[:budget].tolist()
    if method == 'RF-Imp':
        m=RandomForestClassifier(n_estimators=500,random_state=42).fit(X,y)
        return np.argsort(-m.feature_importances_)[:budget].tolist()
    if method == 'ANOVA':
        m=SelectKBest(f_classif,k=budget).fit(X,y)
        return np.flatnonzero(m.get_support()).tolist()
    if method == 'mRMR':
        from mrmr import mrmr_classif
        names=mrmr_classif(X=pd.DataFrame(X,columns=[f'f{i}' for i in range(X.shape[1])]),y=pd.Series(y),K=budget)
        return [int(name[1:]) for name in names]
    if method == 'ReliefF':
        from skrebate import ReliefF
        m=ReliefF(n_features_to_select=budget).fit(X,y)
        return np.asarray(m.top_features_[:budget],dtype=int).tolist()
    if method == 'RFE':
        m=RFE(LogisticRegression(solver='liblinear',max_iter=5000,random_state=42),n_features_to_select=budget,step=.1)
        return np.flatnonzero(m.fit(StandardScaler().fit_transform(X),y).get_support()).tolist()
    if method in ('L1-LogReg','L1-LinSVC'):
        est=(LogisticRegression(penalty='l1',solver='liblinear',max_iter=5000,random_state=42)
             if method=='L1-LogReg' else LinearSVC(penalty='l1',dual=False,max_iter=10000,random_state=42))
        m=SelectFromModel(est,max_features=budget).fit(StandardScaler().fit_transform(X),y)
        return np.flatnonzero(m.get_support()).tolist()[:budget]
    if method == 'HSICLasso':
        import pyHSICLasso
        cls=getattr(pyHSICLasso,'HSICLasso',None) or getattr(pyHSICLasso,'HSICLassoClassifier',None)
        if cls is None: raise ImportError('pyHSICLasso has no compatible HSICLasso class')
        keep=np.flatnonzero(X.std(axis=0)>=1e-12)
        if len(keep)==0:return []
        m=cls();m.input(StandardScaler().fit_transform(X[:,keep]).astype(np.float64),np.where(y==max(np.unique(y)),1.,-1.))
        m.classification(min(budget,len(keep)))
        inds=m.get_index() if hasattr(m,'get_index') else m.index
        return keep[np.asarray(inds,dtype=int)[:budget]].tolist()
    raise ValueError(method)

def classifier(name):
    if name=='LR':return LogisticRegression(max_iter=3000)
    if name=='RF':return RandomForestClassifier(n_estimators=500,random_state=42)
    return SVC(probability=True,random_state=42)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='DBS');p.add_argument('--output',default='results_benchmark')
    p.add_argument('--folds',type=int,default=5);p.add_argument('--datasets',nargs='*')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    args=p.parse_args();paths=sorted(Path(args.data).glob('*.csv'))
    if args.datasets:paths=[x for x in paths if x.stem in args.datasets]
    if not paths:p.error('No CSV datasets found')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=[];diagnostics=[];selections=[]
    for path in paths:
        X,y,_,_=load_dataset_csv(str(path))
        for fold,(tr,te) in enumerate(StratifiedKFold(n_splits=args.folds,shuffle=True,random_state=42).split(X,y),1):
            for method in args.methods:
                try:
                    if method=='LSFS':
                        cfg=dict(LSFS_CONFIG,k_final=min(50,X.shape[1]))
                        sel,diag=lsfs_select_indices(X[tr],y[tr],return_diagnostics=True,**cfg)
                        diagnostics.append(dict(dataset=path.stem,fold=fold,**diag))
                    else:sel=select(method,X[tr],y[tr],min(50,X.shape[1]))
                    sel=list(dict.fromkeys(int(j) for j in sel if 0<=int(j)<X.shape[1]))
                    selections.append(dict(dataset=path.stem,fold=fold,method=method,selected_features=' '.join(map(str,sel))))
                    if not sel:raise ValueError('No features selected')
                    for clf in ('LR','RF','SVM'):
                        m=classifier(clf);m.fit(X[tr][:,sel],y[tr]);pred=m.predict(X[te][:,sel]);prob=m.predict_proba(X[te][:,sel])[:,1]
                        rows.append(dict(dataset=path.stem,fold=fold,method=method,classifier=clf,features=len(sel),
                            accuracy=accuracy_score(y[te],pred),f1=f1_score(y[te],pred,zero_division=0),
                            auc=roc_auc_score(y[te],prob) if len(set(y[te]))==2 else np.nan))
                except Exception as exc:
                    print(f'WARNING {path.stem} fold={fold} {method}: {exc}',flush=True)
        pd.DataFrame(rows).to_csv(out/'performance_by_fold.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(out/'lsfs_diagnostics_by_fold.csv',index=False)
        pd.DataFrame(selections).to_csv(out/'selected_features_by_fold.csv',index=False)
        print(f'Finished {path.stem}',flush=True)
    if rows:
        summary=pd.DataFrame(rows).groupby(['dataset','method','classifier'],as_index=False).agg(
            mean_f1=('f1','mean'),mean_auc=('auc','mean'),mean_accuracy=('accuracy','mean'),folds_completed=('fold','nunique'))
        summary.to_csv(out/'performance_by_dataset.csv',index=False)

if __name__=='__main__':main()
