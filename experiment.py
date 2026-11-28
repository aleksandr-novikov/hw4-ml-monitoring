"""Reproducible synthetic monitoring experiment; never used for lending decisions."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
os.environ.setdefault('DO_NOT_TRACK', '1')
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parent
SEED = 42

def fairness(y, pred, sex):
    result = {}
    for group in ('female', 'male'):
        mask = np.asarray(sex) == group
        actual, predicted = np.asarray(y)[mask], np.asarray(pred)[mask]
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        result[group] = dict(n=int(mask.sum()), positives=int(tp+fn), negatives=int(tn+fp),
            selection_rate=float(predicted.mean()) if len(predicted) else None,
            tpr=float(tp/(tp+fn)) if tp+fn else None,
            fpr=float(fp/(fp+tn)) if fp+tn else None,
            f1=float(f1_score(actual, predicted, zero_division=0)) if len(actual) else None)
    def gap(key):
        a,b = result['female'][key], result['male'][key]
        return abs(a-b) if a is not None and b is not None else None
    result['demographic_parity_difference'] = gap('selection_rate')
    result['equal_opportunity_difference'] = gap('tpr')
    gaps=[gap('tpr'),gap('fpr')]
    result['equalized_odds_difference'] = max(gaps) if None not in gaps else None
    return result

def evaluate(frame, model, features):
    probability = model.predict_proba(frame[features])[:,1]
    pred = (probability >= .5).astype(int)
    y = frame.target.to_numpy()
    return dict(n=len(frame), positive_rate=float(y.mean()),
        f1=float(f1_score(y, pred, zero_division=0)), roc_auc=float(roc_auc_score(y, probability)),
        fairness=fairness(y, pred, frame.sex)), pred

def write_json(path, value):
    temp = path.with_name(path.name + '.writing')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)

def archive_reports():
    """Do not mix evidence from different experiments, including failed reruns."""
    out = ROOT / 'reports'
    files = [p for p in out.iterdir() if p.is_file() and p.name != '.gitkeep']
    if files:
        archive = ROOT / 'runtime' / f'experiment-{time.time_ns()}'
        archive.mkdir(parents=True)
        for path in files:
            path.rename(archive / path.name)

def run():
    out=ROOT/'reports'; out.mkdir(exist_ok=True)
    archive_reports()
    data=ROOT/'data'; data.mkdir(exist_ok=True)
    credit=fetch_openml(data_id=31, as_frame=True, data_home=str(data/'openml'))
    frame=credit.data.copy()
    frame['sex']=frame.personal_status.astype(str).str.split().str[0]
    if not set(frame.sex.unique()) <= {'male','female'}:
        raise ValueError('Unknown personal_status: inspect sex mapping')
    frame['target']=(credit.target.astype(str)=='good').astype(int)
    # Neither protected sex nor the combined status field is given to the classifier.
    features=[c for c in credit.data.columns if c!='personal_status']
    cats=[c for c in features if not pd.api.types.is_numeric_dtype(frame[c])]
    for c in cats: frame[c]=frame[c].astype(str)
    # Stratify by outcome AND group to keep group denominators useful in a small demo.
    strata=frame.target.astype(str)+'_'+frame.sex
    train, holdout=train_test_split(frame,test_size=.4,random_state=SEED,stratify=strata)
    reference, current=train_test_split(holdout,test_size=.5,random_state=SEED,
        stratify=holdout.target.astype(str)+'_'+holdout.sex)
    assert not (set(train.index)&set(reference.index) or set(train.index)&set(current.index) or set(reference.index)&set(current.index))
    model=CatBoostClassifier(iterations=200,depth=4,learning_rate=.05,random_seed=SEED,
        verbose=False,thread_count=2,allow_writing_files=False)
    model.fit(train[features],train.target,cat_features=cats)
    model.save_model(str(out/'model.cbm'))
    shifted=current.copy(); shifted['age']+=15
    # Explicit artificial concept/label stress: good outcomes become bad for 90% of
    # female positives. This is a controlled failure injection, not real evidence.
    candidates=shifted.index[(shifted.sex=='female') & (shifted.target==1)]
    chosen=np.random.default_rng(SEED).choice(candidates,size=int(.9*len(candidates)),replace=False)
    stressed=shifted.copy(); stressed.loc[chosen,'target']=0
    scenarios={'reference':reference,'baseline':current,'age_shift':shifted,'stress':stressed}
    summary={'seed':SEED,'dataset':'OpenML credit-g data_id=31','split':{'train':len(train),'reference':len(reference),'current':len(current)},
        'features':features,'excluded_features':['personal_status','sex'],
        'stress_definition':{'age_shift_years':15,'female_good_labels_flipped':len(chosen)},'scenarios':{}}
    definition=DataDefinition(numerical_columns=[c for c in features if c not in cats],categorical_columns=cats+['sex','target','prediction'])
    ref_metrics,ref_pred=evaluate(reference,model,features)
    ref_report=reference[features+['sex','target']].copy(); ref_report['prediction']=ref_pred
    ref_ds=Dataset.from_pandas(ref_report,data_definition=definition)
    for name, batch in scenarios.items():
        metrics,pred=evaluate(batch,model,features)
        summary['scenarios'][name]=metrics
        batch.to_csv(out/f'{name}.csv',index_label='source_row_id')
        if name=='reference': continue
        report_frame=batch[features+['sex','target']].copy(); report_frame['prediction']=pred
        report=Report([DataDriftPreset(num_method='ks',num_threshold=.05,cat_method='chisquare',cat_threshold=.05)],include_tests=True)
        snapshot=report.run(Dataset.from_pandas(report_frame,data_definition=definition),ref_ds)
        snapshot.save_html(str(out/f'evidently_{name}.html'))
        snapshot.save_json(str(out/f'evidently_{name}.json'))
    # Demonstration threshold fixed before inspecting stress results.
    summary['alert_policy']={'f1_threshold':.70,'for_seconds':15,'positive_class':'good',
        'scope':'educational threshold, not a validated production SLA'}
    write_json(out/'summary.json',summary)
    write_json(out/'active.json',{'scenario':'baseline',**summary['scenarios']['baseline']})
    write_json(out/'split_ids.json',{k:list(map(int,v.index)) for k,v in {'train':train,**scenarios}.items()})
    raw=frame.to_csv(index=True).encode()
    write_json(out/'provenance.json',{'openml_id':31,'sha256_normalized_csv':hashlib.sha256(raw).hexdigest(),'seed':SEED})
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--activate',choices=['baseline','age_shift','stress'])
    args=parser.parse_args()
    if args.activate:
        summary=json.loads((ROOT/'reports/summary.json').read_text())
        target=ROOT/'reports/active.json'; temp=target.with_suffix('.tmp')
        write_json(temp,{'scenario':args.activate,**summary['scenarios'][args.activate]}); temp.replace(target)
        print('Activated',args.activate)
    else: run()
