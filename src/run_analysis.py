#!/usr/bin/env python3
"""Reproducible age-group survey analysis for ICONEST manuscript, Stack Overflow 2026.
Self-selected cross-sectional respondents; no direct learning outcome is measured.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score, accuracy_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

AGE=['18-24 years old','25-34 years old','35-44 years old','45-54 years old','55-64 years old','65 years or older']
SHORT=['18–24','25–34','35–44','45–54','55–64','65+']
CODE='I create code as a primary part of my job'
METHODS={'AI':'AI codegen tools or AI-enabled apps','Documentation':'Technical documentation (is generated for/by the tool or system)','Online courses':'Online courses or certification','Online resources':'Other online resources','Colleagues':'Colleague or on-the-job training','Videos':'Videos (not associated with specific online course or certification)','Stack Overflow':'Stack Overflow or Stack Exchange','Books':'Books / physical media','School':'School (i.e., university, college, etc)','Coding challenges':'Games or coding challenges','Blogs':'Blogs or podcasts'}

def main(source, dest):
 out=Path(dest);out.mkdir(parents=True,exist_ok=True)
 cols=['Age','LearnCode','LearnCodeHow','LearnAI','WorkExp','CodeMain','AISelect','Employment','Role','AIDaily']
 d=pd.read_csv(source,usecols=cols,low_memory=False)
 total=len(d)
 d=d[(d.CodeMain==CODE)&(d.Age.isin(AGE))].copy(); adult_code=len(d)
 d['age']=pd.Categorical(d.Age, categories=AGE,ordered=True)
 study=d[d.LearnCode.isin(['Yes','No'])].copy()
 activity=study.groupby('age',observed=False)['LearnCode'].agg(total='count',learners=lambda x:(x=='Yes').sum()).reset_index();activity['pct']=100*activity.learners/activity.total
 learners=d[(d.LearnCode=='Yes')&d.LearnCodeHow.notna()].copy(); n_learning=len(learners)
 def methodflag(series,pattern):return series.str.contains(pattern,regex=False,na=False).astype(int)
 for key,frag in METHODS.items():learners[key]=methodflag(learners.LearnCodeHow,frag)
 learners['count_methods']=learners[list(METHODS)].sum(axis=1)
 learners['AI_only']=((learners.AI==1)&(learners.count_methods==1)).astype(int)
 rates=learners.groupby('age',observed=False).agg(n=('AI','count'),ai=('AI','sum'),ai_only=('AI_only','sum'),avg_methods=('count_methods','mean'))
 rates['ai_pct']=100*rates.ai/rates.n;rates['ai_only_pct']=100*rates.ai_only/rates.n
 tab=learners.groupby('age',observed=False)[list(METHODS)].mean()*100
 activity['age']=SHORT;rates.index=SHORT;tab.index=SHORT
 activity.to_csv(out/'Table_1_Learning_Activity_By_Age.csv',index=False)
 rates.to_csv(out/'Table_2_AI_Learning_By_Age.csv')
 tab.to_csv(out/'Table_3_Resources_By_Age.csv')
 ct=pd.crosstab(learners['age'],learners.AI)
 chi,p,dof,_=chi2_contingency(ct)
 cram=np.sqrt(chi/(ct.values.sum()*min(ct.shape[0]-1,ct.shape[1]-1)))
 # adjust association for experience: complete-case logistic regression with Age and numeric WorkExp
 from statsmodels.formula.api import logit
 reg=learners.copy();reg['WorkExp']=pd.to_numeric(reg.WorkExp,errors='coerce');reg=reg.dropna(subset=['WorkExp'])
 import statsmodels.api as sm
 reg['age_lbl']=reg['age'].astype(str)
 model=logit('AI ~ C(age_lbl, Treatment(reference="18-24 years old")) + WorkExp',data=reg).fit(disp=False,maxiter=100)
 conf=model.conf_int()
 odds=pd.DataFrame({'term':model.params.index,'odds_ratio':np.exp(model.params.values),'lower':np.exp(conf[0].values),'upper':np.exp(conf[1].values),'p':model.pvalues.values})
 odds.to_csv(out/'Table_4_Age_Adjusted_Logistic_Odds_Ratios.csv',index=False)
 # profiles from binary matrix; exploratory, not causal or psychological profiles
 X=learners[list(METHODS)].to_numpy(dtype=float)
 profile=KMeans(n_clusters=4,n_init=10,random_state=42,max_iter=200).fit_predict(X)
 learners['profile']=profile
 center=learners.groupby('profile')[list(METHODS)].mean()*100
 counts=learners.profile.value_counts().sort_index()
 center.insert(0,'n',counts)
 center.to_csv(out/'Table_5_Exploratory_Learning_Profiles.csv')
 profile_by_age=pd.crosstab(learners.age,learners.profile,normalize='index')*100;profile_by_age.index=SHORT
 profile_by_age.to_csv(out/'Table_6_Profiles_By_Age.csv')
 # supervised model uses pre-choice attributes, not any other responses in LearnCodeHow
 ml=learners.copy();ml['WorkExp']=pd.to_numeric(ml.WorkExp,errors='coerce')
 features=['Age','WorkExp','LearnAI','Employment','Role'];target=ml.AI.astype(int)
 train,test=train_test_split(np.arange(len(ml)),test_size=.2,random_state=42,stratify=target)
 cat=['Age','LearnAI','Employment','Role'];num=['WorkExp']
 pre=ColumnTransformer([('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',min_frequency=30))]),cat),('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num)])
 models={'Majority baseline':DummyClassifier(strategy='most_frequent'),'Logistic regression':Pipeline([('prep',pre),('clf',LogisticRegression(max_iter=800))]),'Random forest':Pipeline([('prep',pre),('clf',RandomForestClassifier(n_estimators=140,min_samples_leaf=12,max_features='sqrt',n_jobs=-1,random_state=42))])}
 results=[]
 for name,mod in models.items():
  mod.fit(ml.iloc[train][features],target.iloc[train]);pred=mod.predict(ml.iloc[test][features]);prob=mod.predict_proba(ml.iloc[test][features])[:,1]
  results.append({'model':name,'train_n':len(train),'test_n':len(test),'positive_prevalence':target.iloc[test].mean(),'accuracy':accuracy_score(target.iloc[test],pred),'balanced_accuracy':balanced_accuracy_score(target.iloc[test],pred),'macro_f1':f1_score(target.iloc[test],pred,average='macro'),'roc_auc':roc_auc_score(target.iloc[test],prob) if name!='Majority baseline' else .5})
 pd.DataFrame(results).to_csv(out/'Table_7_Heldout_Model_Comparison.csv',index=False)
 with open(out/'Analysis_Metadata.json','w') as f:json.dump({'source_records':total,'eligible_adult_code_primary':adult_code,'learning_answer_n':len(study),'learning_resource_n':n_learning,'age_ai_chi2':float(chi),'age_ai_p':float(p),'age_ai_cramers_v':float(cram),'age_ai_chi2_dof':int(dof),'adjusted_complete_case_n':len(reg),'models':results,'method_list':METHODS,'limitation':'AI selected as learning method; not skill improvement or dependency; missing methods excluded; age is bands; self selected cross sectional'},f,indent=2)
 plt.rcParams.update({'font.size':9,'figure.dpi':170})
 fig,ax=plt.subplots(figsize=(8,4.2));ax.bar(SHORT,activity.pct,color='#466c82');ax.set_ylim(0,100);ax.set_ylabel('Reported learning new coding skill (%)');ax.set_xlabel('Age band');ax.set_title('Learning activity among code-primary respondents');
 for i,v in enumerate(activity.pct):ax.text(i,v+1.5,f'{v:.1f}%',ha='center',fontsize=9)
 fig.tight_layout();fig.savefig(out/'Figure_1_Learning_Activity_By_Age.png',dpi=220);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4.7));import seaborn as sns
 sns.heatmap(tab[['AI','Documentation','Online courses','Online resources','Colleagues','Videos','Stack Overflow']],annot=True,fmt='.1f',cmap='Blues',vmin=0,vmax=75,ax=ax,cbar_kws={'label':'Selected resource (%)'});ax.set_xlabel('Learning resource');ax.set_ylabel('Age band');ax.set_title('Programming-learning resources by age');fig.tight_layout();fig.savefig(out/'Figure_2_Resources_Heatmap.png',dpi=220);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4.6));sns.heatmap(center.drop(columns='n')[['AI','Documentation','Online courses','Online resources','Colleagues','Videos','Stack Overflow']],annot=True,fmt='.0f',cmap='Blues',vmin=0,vmax=100,ax=ax);ax.set_ylabel('Exploratory cluster ID');ax.set_title('Resource-selection profiles (K-means, k=4; descriptive only)');fig.tight_layout();fig.savefig(out/'Figure_3_Learning_Profiles.png',dpi=220);plt.close(fig)
 metrics=pd.DataFrame(results);fig,ax=plt.subplots(figsize=(7,4));xx=np.arange(len(metrics));ax.bar(xx-.18,metrics.macro_f1,width=.36,label='Macro-F1',color='#466c82');ax.bar(xx+.18,metrics.balanced_accuracy,width=.36,label='Balanced accuracy',color='#9aaeb5');ax.set_xticks(xx,metrics.model);ax.set_ylim(0,.85);ax.legend();ax.set_title('Held-out prediction: AI selected for programming learning');fig.tight_layout();fig.savefig(out/'Figure_4_Classification_Results.png',dpi=220);plt.close(fig)
 print('records',total,'code primary adults',adult_code,'activity',len(study),'learners complete methods',n_learning)
 print('activity\n',activity.to_string(index=False));print('AI rates\n',rates.to_string());print('chi2',chi,'p',p,'V',cram);print('ML\n',metrics.to_string(index=False));print('OR\n',odds.to_string(index=False));print('clusters\n',center.to_string())

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('--output',default='iconest_results');args=ap.parse_args();main(args.source,args.output)
