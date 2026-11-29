import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, roc_auc_score
AGE=['18-24 years old','25-34 years old','35-44 years old','45-54 years old','55-64 years old','65 years or older']
CODE='I create code as a primary part of my job'
parser=argparse.ArgumentParser();parser.add_argument('input_csv');parser.add_argument('--output',default='ICONEST_Sensitivity_Without_LearnAI.csv');args=parser.parse_args()
d=pd.read_csv(args.input_csv,usecols=['Age','LearnCode','LearnCodeHow','LearnAI','WorkExp','CodeMain','Employment','Role'],low_memory=False)
d=d[(d.CodeMain==CODE)&(d.Age.isin(AGE))&(d.LearnCode=='Yes')&d.LearnCodeHow.notna()].copy()
d['target']=d.LearnCodeHow.str.contains('AI codegen tools or AI-enabled apps',regex=False,na=False).astype(int)
d['WorkExp']=pd.to_numeric(d.WorkExp,errors='coerce')
y=d.target
train,test=train_test_split(np.arange(len(d)),test_size=.2,random_state=42,stratify=y)
rows=[]
for label,features in [('Background only',['Age','WorkExp','Employment','Role']),('Background + LearnAI',['Age','WorkExp','LearnAI','Employment','Role'])]:
 cats=[f for f in features if f!='WorkExp']
 prep=ColumnTransformer([('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',min_frequency=30))]),cats),('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),['WorkExp'])])
 models={'Logistic regression':LogisticRegression(max_iter=800),'Random forest':RandomForestClassifier(n_estimators=140,min_samples_leaf=12,max_features='sqrt',n_jobs=-1,random_state=42)}
 for name,est in models.items():
  model=Pipeline([('prep',prep),('clf',est)])
  model.fit(d.iloc[train][features],y.iloc[train]);pred=model.predict(d.iloc[test][features]);prob=model.predict_proba(d.iloc[test][features])[:,1]
  rows.append({'feature_set':label,'model':name,'train_n':len(train),'test_n':len(test),'macro_f1':f1_score(y.iloc[test],pred,average='macro'),'balanced_accuracy':balanced_accuracy_score(y.iloc[test],pred),'accuracy':accuracy_score(y.iloc[test],pred),'roc_auc':roc_auc_score(y.iloc[test],prob)})
res=pd.DataFrame(rows);res.to_csv(args.output,index=False);print(res.to_string(index=False))
