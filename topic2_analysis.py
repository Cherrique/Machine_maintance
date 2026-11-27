# %% [markdown]
# Topic 2 可解释的设备故障分类
# 研究问题：浅层 CART 能否接近随机森林的识别效果？哪些运行条件驱动树的判断？
# 原创实现。仅预测当前记录的故障标签，不表示提前预警或因果推断。
# %%
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import matplotlib
import sys
if 'ipykernel' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, PrecisionRecallDisplay)

SEED = 42
# 可修改为下载的 CSV 路径；Kaggle 环境自动寻找输入文件。
DATA_PATH = os.environ.get('TOPIC2_DATA', '')
candidates = ([Path(DATA_PATH)] if DATA_PATH else []) + [
    Path('predictive_maintenance.csv'), Path('data/predictive_maintenance.csv'),
    Path('project/final/topic2/data/predictive_maintenance.csv')]
if Path('/kaggle/input').exists():
    candidates += list(Path('/kaggle/input').rglob('predictive_maintenance.csv'))
path = next((p for p in candidates if p.is_file()), None)
if path is None:
    raise FileNotFoundError('请将 predictive_maintenance.csv 放在当前目录，或设置 TOPIC2_DATA。')
OUT = Path(os.environ.get('TOPIC2_OUTPUT', 'topic2_outputs'))
OUT.mkdir(parents=True, exist_ok=True)

def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=180, bbox_inches='tight')
    plt.show()
    plt.close()

# %% [markdown]
# 1 数据审核与防止标签泄漏
# 白名单只包含六个输入变量；Target、Failure Type 和各种故障指示列不能进入输入。
# 不自动裁剪异常值：极端工况可能正是故障信号。缺失值填补仅在训练折拟合。
# %%
NUM = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]',
       'Torque [Nm]', 'Tool wear [min]']
FEATURES = NUM + ['Type']
df = pd.read_csv(path)
required = FEATURES + ['Target']
if not set(required).issubset(df.columns):
    raise ValueError(f'缺少列：{set(required) - set(df.columns)}。请使用指定的 Kaggle 版本。')
if df['Target'].isna().any() or set(df['Target'].unique()) != {0, 1}:
    raise ValueError('Target 必须为无缺失的二分类 0/1。')
X, y = df[FEATURES].copy(), df['Target'].astype(int)
X[NUM] = X[NUM].apply(pd.to_numeric, errors='raise')
print('Data shape:', df.shape, '\nClass counts:\n', y.value_counts())
print('Missing values:\n', X.isna().sum())
print('Duplicate complete rows:', df.duplicated().sum())
print('Excluded columns:', sorted(set(df.columns) - set(FEATURES)))
if 'Failure Type' in df:
    print('Target/Failure Type consistency audit:\n', pd.crosstab(y, df['Failure Type']))
# 固定的 80/20 分层划分；测试集只用于最终评价与描述性解释，不能用于调参。
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.2, stratify=y, random_state=SEED)
pd.DataFrame({'row_index': X.index, 'split': np.where(X.index.isin(X_test.index),
    'test', 'train')}).to_csv(OUT / 'split_membership.csv', index=False)

# %% [markdown]
# 2 只在训练集内选择树深度
# 所有树使用同样的 balanced 权重和 min_samples_leaf=20，避免混淆比较因素。
# 预先约定：浅层树最大深度为 2–4；CV 平均 F1 最好的为主解释模型。
# 更深的树为复杂度参照，随机森林为性能参照，不保证一定更好。
# CV 标准差描述不同折的波动，并非置信区间。
# %%
def make_pipe(model):
    pre = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), NUM),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                         ('encode', OneHotEncoder(handle_unknown='ignore',
                                                  sparse_output=False))]), ['Type'])
    ], verbose_feature_names_out=False)
    return Pipeline([('pre', pre), ('model', model)])

models = {'Always normal': make_pipe(DummyClassifier(strategy='constant', constant=0))}
for depth in [2, 3, 4, 5, 6, 8, None]:
    name = f'CART depth={depth}'
    models[name] = make_pipe(DecisionTreeClassifier(
        max_depth=depth, min_samples_leaf=20, class_weight='balanced', random_state=SEED))
models['Random Forest'] = make_pipe(RandomForestClassifier(
    n_estimators=200, min_samples_leaf=5, class_weight='balanced',
    random_state=SEED, n_jobs=1))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {'f1': 'f1', 'recall': 'recall', 'precision': 'precision',
           'ap': 'average_precision'}
rows = []
for name, pipe in models.items():
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring,
                            return_train_score=True, n_jobs=1)
    row = {'model': name}
    for metric in scoring:
        row[f'cv_{metric}_mean'] = scores[f'test_{metric}'].mean()
        row[f'cv_{metric}_std'] = scores[f'test_{metric}'].std(ddof=1)
    row['train_f1_mean'] = scores['train_f1'].mean()
    rows.append(row)
cv_results = pd.DataFrame(rows)
cv_results.to_csv(OUT / 'cv_results.csv', index=False)
print(cv_results.round(4).to_string(index=False))
shallow = cv_results[cv_results['model'].isin([f'CART depth={d}' for d in [2,3,4]])]
selected_name = shallow.sort_values('cv_f1_mean', ascending=False, kind='stable').iloc[0]['model']
print('Selected shallow tree:', selected_name)
curve = cv_results[cv_results.model.str.startswith('CART')].copy()
plt.figure(figsize=(9,4))
plt.errorbar(range(len(curve)), curve.cv_f1_mean, yerr=curve.cv_f1_std,
             marker='o', capsize=3, label='Validation F1 ± fold SD')
plt.plot(range(len(curve)), curve.train_f1_mean, marker='o', label='Training F1')
plt.xticks(range(len(curve)), ['2','3','4','5','6','8','Unlimited'])
plt.xlabel('Maximum tree depth'); plt.ylabel('Failure-class F1'); plt.legend()
savefig('depth_vs_performance.png')

# %% [markdown]
# 3 最终测试集评价
# 所有候选模型作为预先定义的比较一次报告；不据此重新挑选或调参。
# AP 为 average precision，是 PR 汇总指标，不等同于梯形积分的 PR-AUC。
# 默认 predict 使用类别加权模型自己的判别规则；分数不是校准后的真实故障概率。
# %%
results = []
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    score = pipe.predict_proba(X_test)[:, list(pipe.classes_).index(1)]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0,1]).ravel()
    model = pipe.named_steps['model']
    results.append(dict(model=name, accuracy=accuracy_score(y_test,pred),
        precision=precision_score(y_test,pred,zero_division=0),
        recall=recall_score(y_test,pred), f1=f1_score(y_test,pred),
        AP=average_precision_score(y_test,score), ROC_AUC=roc_auc_score(y_test,score),
        TN=tn, FP=fp, FN=fn, TP=tp,
        depth=model.get_depth() if hasattr(model,'get_depth') else np.nan,
        leaves=model.get_n_leaves() if hasattr(model,'get_n_leaves') else np.nan))
results = pd.DataFrame(results)
results.to_csv(OUT / 'test_results.csv', index=False)
print(results.round(4).to_string(index=False))
selected = models[selected_name]
fig, axes = plt.subplots(1,2,figsize=(10,4))
for ax, name in zip(axes, [selected_name, 'Random Forest']):
    ConfusionMatrixDisplay.from_estimator(models[name], X_test, y_test, ax=ax,
        display_labels=['Normal','Failure'], colorbar=False)
    ax.set_title(name)
savefig('confusion_matrices.png')
fig, ax = plt.subplots(figsize=(7,5))
for name in [selected_name, 'Random Forest']:
    PrecisionRecallDisplay.from_estimator(models[name], X_test, y_test, ax=ax, name=name)
ax.axhline(y_test.mean(), linestyle='--', color='gray', label='Failure prevalence')
ax.legend(); savefig('precision_recall.png')

# %% [markdown]
# 4 整体解释：完整浅层树及其文字规则
# 图中 value/class 受类别权重影响；它们不是未经加权的故障比例。
# 下一节使用原始记录重新统计各叶节点的实际故障率。
# %%
pre, tree = selected.named_steps['pre'], selected.named_steps['model']
names = pre.get_feature_names_out()
A_train, A_test = pre.transform(X_train), pre.transform(X_test)
plt.figure(figsize=(22,10))
plot_tree(tree, feature_names=names.tolist(), class_names=['Normal','Failure'],
          filled=True, rounded=True, fontsize=8, precision=2)
savefig('interpretable_tree.png')
text_rules = export_text(tree, feature_names=names.tolist(), decimals=4)
(OUT / 'tree_rules.txt').write_text(text_rules, encoding='utf-8')
print(text_rules)

# %% [markdown]
# 5 规则覆盖率与原始故障比例
# 每个叶节点就是一条互斥的完整规则。训练集按原始故障率排序，测试集仅验证。
# 测试支持数为 0 时保留空值；小样本规则不能被当成可靠维修标准。
# %%
paths = {}
def visit(node, conditions):
    left, right = tree.tree_.children_left[node], tree.tree_.children_right[node]
    if left == right:
        paths[node] = ' AND '.join(conditions) or 'ALL'
        return
    feature = names[tree.tree_.feature[node]]
    threshold = tree.tree_.threshold[node]
    visit(left, conditions + [f'{feature} <= {threshold:.6g}'])
    visit(right, conditions + [f'{feature} > {threshold:.6g}'])
visit(0, [])
train_leaf, test_leaf = tree.apply(A_train), tree.apply(A_test)
rule_rows = []
for leaf, rule in paths.items():
    tr, te = train_leaf == leaf, test_leaf == leaf
    train_rate = float(y_train.to_numpy()[tr].mean()) if tr.any() else np.nan
    test_rate = float(y_test.to_numpy()[te].mean()) if te.any() else np.nan
    rule_rows.append(dict(leaf=leaf, rule=rule, train_n=int(tr.sum()),
        train_failures=int(y_train.to_numpy()[tr].sum()), train_failure_rate=train_rate,
        train_lift=train_rate/y_train.mean(), test_n=int(te.sum()),
        test_failures=int(y_test.to_numpy()[te].sum()), test_failure_rate=test_rate,
        test_coverage=float(te.mean())))
rules = pd.DataFrame(rule_rows).sort_values('train_failure_rate', ascending=False)
rules.to_csv(OUT / 'leaf_rules.csv', index=False)
print(rules.to_string(index=False))

# %% [markdown]
# 6 局部解释：每种预测结果选一条记录，输出真实决策路径
# 选择方法固定为 TP、FN、FP、TN 各第一条，而非只挑预测正确的案例。
# %%
pred = selected.predict(X_test)
score = selected.predict_proba(X_test)[:,1]
examples = []
for label, truth, guess in [('TP',1,1),('FN',1,0),('FP',0,1),('TN',0,0)]:
    indices = np.flatnonzero((y_test.to_numpy()==truth) & (pred==guess))
    if not len(indices):
        continue
    i = indices[0]
    leaf = int(test_leaf[i])
    examples.append(dict(case=label, row_index=int(X_test.index[i]),
        actual=int(truth), predicted=int(guess), weighted_model_score=float(score[i]),
        decision_path=paths[leaf], inputs=X_test.iloc[i].to_dict()))
(OUT / 'case_explanations.json').write_text(json.dumps(examples, ensure_ascii=False,
    indent=2, default=str), encoding='utf-8')
print(json.dumps(examples, ensure_ascii=False, indent=2, default=str))

# %% [markdown]
# 7 随机森林的整体解释：置换重要性
# 在最终测试集上逐一打乱原始输入列，观察 AP 下降。仅用于解释，不用于重新选特征。
# 重要性反映模型依赖，不代表因果效应；相关变量可能互相替代而低估重要性。
# %%
importance = permutation_importance(models['Random Forest'], X_test, y_test,
    scoring='average_precision', n_repeats=10, random_state=SEED, n_jobs=1)
imp = pd.DataFrame({'feature':FEATURES, 'AP_drop_mean':importance.importances_mean,
                    'AP_drop_std':importance.importances_std}).sort_values('AP_drop_mean')
imp.to_csv(OUT / 'rf_permutation_importance.csv', index=False)
plt.figure(figsize=(8,4))
plt.barh(imp.feature, imp.AP_drop_mean, xerr=imp.AP_drop_std)
plt.xlabel('Decrease in test AP after permutation'); savefig('rf_importance.png')
print('Outputs:', OUT.resolve())
# %% [markdown]
# 8 报告讨论问题
# 1. 浅层树和随机森林的 F1、Recall、AP 差多少？不要预设随机森林一定更好。
# 2. 深度增加是否改善验证效果？训练和验证之间的差距怎样变化？
# 3. 高故障比例的规则覆盖多少样本？在测试集上是否仍成立？
# 4. 哪些案例被漏报？为什么现有树规则没能识别它们？
# 局限：合成数据、单次随机划分、少数故障样本有限、树规则可能不稳定。
# 随机划分评价同分布分类，不代表未来时段或新设备泛化；无提前量与真实维修成本。
