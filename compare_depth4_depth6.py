"""Reproduce depth-4/depth-6 comparison without tuning on the test set."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, PrecisionRecallDisplay,
                             precision_score, recall_score, f1_score)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
cv = pd.read_csv(OUT / 'cv_results.csv').set_index('model')
test = pd.read_csv(OUT / 'test_results.csv').set_index('model')
colors = ['#2878A5', '#DB8744']
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=200, bbox_inches='tight')
    plt.close()

# CV evidence for identifying the two candidates, not a test-set selection rule.
depths = [2,3,4,5,6,8,None]
vals = [cv.loc[f'CART depth={d}', 'cv_f1_mean'] for d in depths]
std = [cv.loc[f'CART depth={d}', 'cv_f1_std'] for d in depths]
fig,ax=plt.subplots(figsize=(9,4.8))
ax.errorbar(range(7), vals, yerr=std, marker='o', capsize=4, color='#768493')
for idx, label, color in [(2,'Depth 4: simpler candidate',colors[0]),(4,'Depth 6: highest mean CV F1',colors[1])]:
    ax.scatter(idx,vals[idx],s=100,color=color,zorder=4)
    ax.annotate(f'{label}\nF1 = {vals[idx]:.3f}', (idx,vals[idx]),
                xytext=(idx-.9, vals[idx]+.065),fontsize=10,color=color,
                arrowprops={'arrowstyle':'->','color':color})
ax.set_xticks(range(7),['2','3','4','5','6','8','Unrestricted'])
ax.set(xlabel='Maximum tree depth',ylabel='Cross-validation failure-class F1',ylim=(.18,.58),
       title='Depth 4 and depth 6 are candidates for comparison')
fig.text(.5,.01,'Training-set five-fold CV; error bars show fold SD, not confidence intervals.',ha='center',fontsize=9)
fig.subplots_adjust(bottom=.18)
save('depth4_depth6_cv_selection.png')

# Reconstruct the same split and fit the unchanged tree configurations.
df=pd.read_csv(ROOT/'data/predictive_maintenance.csv')
num=['Air temperature [K]','Process temperature [K]','Rotational speed [rpm]','Torque [Nm]','Tool wear [min]']
X=pd.get_dummies(df[num+['Type']],columns=['Type'],dtype=float)
y=df.Target
assert not X.isna().any().any(), 'This supplemental script expects the original complete dataset.'
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
models={}
for d in [4,6]:
    tree=DecisionTreeClassifier(max_depth=d,min_samples_leaf=20,class_weight='balanced',random_state=42)
    tree.fit(Xtr,ytr); models[d]=tree
    pred=tree.predict(Xte)
    expected=test.loc[f'CART depth={d}']
    assert np.array_equal(confusion_matrix(yte,pred).ravel(),expected[['TN','FP','FN','TP']].to_numpy(dtype=int))
    assert np.isclose(f1_score(yte,pred),expected.f1)
    fig,ax=plt.subplots(figsize=(5.7,4.8))
    ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=['Normal','Failure'],
        colorbar=False,cmap='Blues',ax=ax)
    ax.set_title(f'CART depth {d}: held-out test set')
    save(f'depth{d}_confusion_matrix.png')
    (OUT/f'depth{d}_tree_rules.txt').write_text(export_text(tree,feature_names=X.columns.tolist(),decimals=4))
    plt.figure(figsize=(36 if d==6 else 24,16 if d==6 else 10))
    plot_tree(tree,feature_names=X.columns.tolist(),class_names=['Normal','Failure'],
              filled=True,rounded=True,fontsize=5 if d==6 else 7,precision=2)
    save(f'depth{d}_tree.png')

fig,axes=plt.subplots(1,2,figsize=(10,4.7))
for ax,d in zip(axes,[4,6]):
    ConfusionMatrixDisplay.from_estimator(models[d],Xte,yte,display_labels=['Normal','Failure'],
        colorbar=False,cmap='Blues',ax=ax)
    ax.set_title(f'CART depth {d}')
save('depth4_depth6_confusion_matrices.png')

metrics=['precision','recall','f1']; x=np.arange(3)
fig,ax=plt.subplots(figsize=(8,4.8))
for i,d in enumerate([4,6]):
    values=test.loc[f'CART depth={d}',metrics].to_numpy(dtype=float)
    bars=ax.bar(x+(i-.5)*.32,values,.32,label=f'Depth {d}',color=colors[i])
    ax.bar_label(bars,labels=[f'{v:.3f}' for v in values],padding=4)
ax.set_xticks(x,['Precision','Recall','F1']);ax.set_ylim(0,1.08)
ax.set_title('Depth 4 vs. depth 6: held-out test performance');ax.set_ylabel('Score');ax.legend()
save('depth4_depth6_metrics.png')

fig,ax=plt.subplots(figsize=(7.5,5))
for d in [4,6]:
    PrecisionRecallDisplay.from_estimator(models[d],Xte,yte,ax=ax,name=f'CART depth {d}')
ax.axhline(yte.mean(),color='gray',linestyle='--',label='Failure prevalence')
ax.set_title('Precision–recall curves: depth 4 vs. depth 6');ax.legend()
save('depth4_depth6_precision_recall.png')

summary=[]
for d in [4,6]:
    row=test.loc[f'CART depth={d}'].to_dict()
    row.update(model=f'CART depth={d}',cv_f1=cv.loc[f'CART depth={d}','cv_f1_mean'],
               cv_f1_fold_sd=cv.loc[f'CART depth={d}','cv_f1_std'],
               actual_depth=models[d].get_depth(),leaf_count=models[d].get_n_leaves())
    summary.append(row)
pd.DataFrame(summary).to_csv(OUT/'depth4_depth6_summary.csv',index=False)
print('Verified both confusion matrices and F1 scores against existing results. Charts saved:',OUT)
