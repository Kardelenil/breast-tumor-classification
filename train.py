from pathlib import Path
import numpy as np,pandas as pd, matplotlib.pyplot as plt, joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest,f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import *
from sklearn.base import clone
ROOT=Path(__file__).resolve().parent

def main():
 d=load_breast_cancer(as_frame=True); X=d.data; y=1-d.target
 out=ROOT/'results'; out.mkdir(exist_ok=True)
 X.assign(malignant=y).to_csv(ROOT/'breast_cancer.csv',index=False)
 tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
 tr,va=train_test_split(tr,test_size=.25,stratify=y.iloc[tr],random_state=42)
 models={'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)), 'Random forest':RandomForestClassifier(n_estimators=200,random_state=42), 'SVM':make_pipeline(StandardScaler(),SVC(probability=True,random_state=42)), 'KNN':make_pipeline(StandardScaler(),KNeighborsClassifier()), 'Decision tree':DecisionTreeClassifier(random_state=42), 'Reduced logistic':make_pipeline(StandardScaler(),SelectKBest(f_classif,k=10),LogisticRegression(max_iter=2000))}
 rows=[]; probs={}; fitted={}
 for name,m in models.items():
  m.fit(X.iloc[tr],y.iloc[tr]); fitted[name]=m; probs[name]=m.predict_proba(X.iloc[te])[:,1]
 m=fitted['Reduced logistic']; pv=m.predict_proba(X.iloc[va])[:,1]; candidates=np.arange(.05,.51,.05); eligible=[t for t in candidates if recall_score(y.iloc[va],pv>=t)>=.95]; threshold=max(eligible,key=lambda t:(precision_score(y.iloc[va],pv>=t,zero_division=0),t)) if eligible else .05
 probs['Reduced + threshold']=probs['Reduced logistic']; thresholds={n:(threshold if n=='Reduced + threshold' else .5) for n in probs}
 for n,p in probs.items():
  pred=p>=thresholds[n]; tn,fp,fn,tp=confusion_matrix(y.iloc[te],pred).ravel(); rows.append(dict(model=n,threshold=thresholds[n],accuracy=accuracy_score(y.iloc[te],pred),precision=precision_score(y.iloc[te],pred),recall=recall_score(y.iloc[te],pred),specificity=tn/(tn+fp),f1=f1_score(y.iloc[te],pred),auc=roc_auc_score(y.iloc[te],p),tn=tn,fp=fp,fn=fn,tp=tp))
 df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False); print(df.to_string(index=False)); print('splits',[(len(i),int(y.iloc[i].sum())) for i in [tr,va,te]],'validation',recall_score(y.iloc[va],pv>=threshold)); print('selected',list(X.columns[m.named_steps['selectkbest'].get_support()])); joblib.dump((m,float(threshold),list(X.columns)),ROOT/'model.joblib')
 pd.DataFrame({'row':te,'actual':y.iloc[te].values,**probs}).to_csv(out/'predictions.csv',index=False)
 fig,ax=plt.subplots(figsize=(7,4)); df.set_index('model')[['recall','specificity','f1']].plot.barh(ax=ax); ax.set_xlim(0,1.05); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=160); plt.close(fig)
 fig,ax=plt.subplots(figsize=(6,4));
 for n,p in probs.items():
  if n!='Reduced + threshold': RocCurveDisplay.from_predictions(y.iloc[te],p,name=n,ax=ax)
 ax.plot([0,1],[0,1],'--',color='gray'); fig.tight_layout(); fig.savefig(out/'roc.png',dpi=160); plt.close(fig)
 fig,ax=plt.subplots(figsize=(4,3)); ConfusionMatrixDisplay.from_predictions(y.iloc[te],probs['Reduced + threshold']>=threshold,display_labels=['Benign','Malignant'],ax=ax,colorbar=False); fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=160); plt.close(fig)
 scores=pd.Series(m.named_steps['selectkbest'].scores_,index=X.columns).sort_values(ascending=False); scores.to_csv(out/'feature_scores.csv'); fig,ax=plt.subplots(figsize=(6,4)); scores.head(10).sort_values().plot.barh(ax=ax); ax.set_xlabel('Training ANOVA F score'); fig.tight_layout(); fig.savefig(out/'features.png',dpi=160); plt.close(fig)
if __name__=='__main__': main()
