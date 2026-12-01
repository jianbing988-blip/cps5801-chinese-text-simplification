"""Recompute the formal tables from anonymized labels and ordinal ratings."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'development/src'))
from dev_evaluation import CONDITIONS, SCALES, paired_preservation_interval


def recompute(data):
    a,b = ({(x['source_id'],x['condition']):x for x in data['raters'][role]} for role in ('A','B'))
    expected = [{(sid,cond) for sid in data[f'{role}_source_ids'] for cond in CONDITIONS[1:]}
                for role in ('A','B')]
    if (set(a)!=expected[0] or set(b)!=expected[1] or not b.keys()<=a.keys()
            or len(a)!=len(data['raters']['A']) or len(b)!=len(data['raters']['B'])):
        raise ValueError('Rating coverage does not match the preselected pairs')
    groups=[]
    scopes=[('full','A',a),('full','B',b)] if a.keys()==b.keys() else [
        ('full','A',a),('overlap','A',a),('overlap','B',b)]
    for group,role,ratings in scopes:
        for condition in CONDITIONS[1:]:
            selected=[x for k,x in ratings.items() if k[1]==condition and (group=='full' or k in b)]
            labels=Counter(v for x in selected for v in x['fact_labels'])
            groups.append({'group':group,'role':role,'condition':condition,'outputs':len(selected),
                           'source_fact_units':sum(labels.values()),'facts':{v:labels[v] for v in 'POA'},
                           'unsupported_outputs':sum(x['has_unsupported_addition'] for x in selected),
                           'mean_scores':{s:mean(x['scores'][s] for x in selected) for s in SCALES}})
    deltas=[]
    for source in data['A_source_ids']:
        plain=a[source,'plain']['fact_labels']; aware=a[source,'fact_aware']['fact_labels']
        if len(plain)!=len(aware):
            raise ValueError(f'Unequal fact counts across prompts: {source}')
        deltas.append((len(plain),aware.count('P')-plain.count('P')))
    effect=paired_preservation_interval(deltas,**data['paired_bootstrap'])
    overlap=sorted(b)
    pairs=[(p,q) for k in overlap for p,q in zip(a[k]['fact_labels'],b[k]['fact_labels'],strict=True)]
    label_kappa=cohen_kappa_score(*zip(*pairs),labels=['P','O','A'])
    agreement={'fact_labels':{'agreed':sum(x==y for x,y in pairs),'total':len(pairs),
                              'cohen_kappa':None if np.isnan(label_kappa) else float(label_kappa)}}
    for dimension in SCALES:
        left,right=([r[k]['scores'][dimension] for k in overlap] for r in (a,b))
        kappa=cohen_kappa_score(left,right,weights='quadratic',labels=[1,2,3,4,5])
        agreement[dimension]={'agreed':sum(x==y for x,y in zip(left,right)),'total':len(overlap),
                              'quadratic_weighted_kappa':None if np.isnan(kappa) else float(kappa)}
    return {'primary_effect':effect,'agreement':agreement,'groups':groups}


if __name__ == '__main__':
    data=json.loads((ROOT/'results/anonymous_human_ratings.json').read_text(encoding='utf-8'))
    print(json.dumps(recompute(data),ensure_ascii=False,indent=2))
