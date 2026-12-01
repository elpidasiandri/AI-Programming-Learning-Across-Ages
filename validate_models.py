#!/usr/bin/env python3
"""Training-only 5-fold stratified cross-validation and held-out bootstrap
stability checks for the ICONEST 2027 predictive models.

Input: official 2026 Stack Overflow public respondent CSV.
Output: aggregate CSV files (no respondent-level data).

The original held-out 20% is never used for selecting model or parameters;
all reported cross-validation folds are entirely within the fixed 80% train split.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score

AGE=['18-24 years old','25-34 years old','35-44 years old','45-54 years old','55-64 years old','65 years or older']
CODE='I create code as a primary part of my job'
BASE=['Age','WorkExp','Employment','Role']
WITH_AI=['Age','WorkExp','LearnAI','Employment','Role']
SEED=42

def make_model(features, algorithm):
    cat=[f for f in features if f!='WorkExp']
    num=['WorkExp']
    prep=ColumnTransformer([
        ('cat', Pipeline([('imp',SimpleImputer(strategy='most_frequent')),
                          ('onehot',OneHotEncoder(handle_unknown='ignore',min_frequency=30))]),cat),
        ('num', Pipeline([('imp',SimpleImputer(strategy='median')),
                          ('scale',StandardScaler())]),num)
    ])
    if algorithm == 'Majority baseline':
        return DummyClassifier(strategy='most_frequent')
    if algorithm == 'Logistic regression':
        clf=LogisticRegression(max_iter=800)
    else:
        clf=RandomForestClassifier(n_estimators=140,min_samples_leaf=12,
            max_features='sqrt',n_jobs=1,random_state=SEED)
    return Pipeline([('prep',prep),('clf',clf)])

def main(csv_path,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(csv_path,
        usecols=['Age','LearnCode','LearnCodeHow','LearnAI','WorkExp','CodeMain','Employment','Role'],
        low_memory=False)
    data=data[(data.CodeMain==CODE)&(data.Age.isin(AGE)) &
              (data.LearnCode=='Yes')&data.LearnCodeHow.notna()].copy()
    data['WorkExp']=pd.to_numeric(data.WorkExp,errors='coerce')
    y=data.LearnCodeHow.str.contains('AI codegen tools or AI-enabled apps',regex=False,na=False).astype(int).to_numpy()
    if len(data)!=10718:
        raise ValueError(f'Unexpected analytical sample: {len(data)}')
    train,test=train_test_split(np.arange(len(data)),test_size=.2,random_state=SEED,stratify=y)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    rows=[]; bootstrap_rows=[]; trained={}
    scoring={'macro_f1':'f1_macro','roc_auc':'roc_auc','balanced_accuracy':'balanced_accuracy'}
    candidates=[('Majority baseline',BASE),('Logistic regression',BASE),('Logistic regression',WITH_AI),
                ('Random forest',BASE),('Random forest',WITH_AI)]
    for alg,features in candidates:
        label='Background + LearnAI' if 'LearnAI' in features else 'Background only'
        model=make_model(features,alg)
        X=data.iloc[train][features]; yt=y[train]
        scores=cross_validate(model,X,yt,scoring=scoring,cv=cv,n_jobs=1,error_score='raise')
        row={'feature_set':label,'model':alg,'training_n':len(train),'cv_folds':5,
             'macro_f1_mean':float(scores['test_macro_f1'].mean()),
             'macro_f1_sd':float(scores['test_macro_f1'].std(ddof=1)),
             'roc_auc_mean':float(scores['test_roc_auc'].mean()),
             'roc_auc_sd':float(scores['test_roc_auc'].std(ddof=1)),
             'balanced_accuracy_mean':float(scores['test_balanced_accuracy'].mean()),
             'balanced_accuracy_sd':float(scores['test_balanced_accuracy'].std(ddof=1))}
        rows.append(row)
        model.fit(X,yt)
        predictions=model.predict(data.iloc[test][features]); probs=model.predict_proba(data.iloc[test][features])[:,1]
        trained[(alg,label)]=(predictions,probs)
        print(alg,label,'training CV macro-F1=',round(row['macro_f1_mean'],4),'+/-',round(row['macro_f1_sd'],4), flush=True)
    pd.DataFrame(rows).to_csv(out/'Table_10_Training_5Fold_Cross_Validation.csv',index=False)

    # Paired, stratified-by-index bootstrap on the untouched test partition.
    # These are descriptive sampling intervals, not a population-wide guarantee.
    rng=np.random.default_rng(SEED);yt=y[test]
    boot=1000
    indices=rng.integers(0,len(test),(boot,len(test)))
    for key,(pred,prob) in trained.items():
        alg,label=key
        vals=np.array([f1_score(yt[ii],pred[ii],average='macro') for ii in indices])
        bootstrap_rows.append({'model':alg,'feature_set':label,'test_n':len(test),
            'heldout_macro_f1':float(f1_score(yt,pred,average='macro')),
            'macro_f1_ci_2p5':float(np.quantile(vals,.025)),
            'macro_f1_ci_97p5':float(np.quantile(vals,.975)),
            'bootstrap_resamples':boot})
    pd.DataFrame(bootstrap_rows).to_csv(out/'Table_11_Heldout_MacroF1_Bootstrap_CI.csv',index=False)
    # Pair-resampled difference (with LearnAI minus without) for each algorithm
    diffs=[]
    for alg in ('Logistic regression','Random forest'):
        a=trained[(alg,'Background + LearnAI')][0]; b=trained[(alg,'Background only')][0]
        vals=np.array([f1_score(yt[ii],a[ii],average='macro')-f1_score(yt[ii],b[ii],average='macro') for ii in indices])
        diffs.append({'model':alg,'macro_f1_gain_with_learnai':float(f1_score(yt,a,average='macro')-f1_score(yt,b,average='macro')),
                      'gain_ci_2p5':float(np.quantile(vals,.025)),
                      'gain_ci_97p5':float(np.quantile(vals,.975))})
    pd.DataFrame(diffs).to_csv(out/'Table_12_LearnAI_Paired_Bootstrap_Gain.csv',index=False)
    print('sample',len(data),'train',len(train),'test',len(test))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(bootstrap_rows).to_string(index=False))
    print(pd.DataFrame(diffs).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--output',default='results');a=p.parse_args();main(a.source,a.output)
