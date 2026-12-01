"""Verify and summarize the formal 50/25-source human audit."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from statistics import mean

import numpy as np
from sklearn.metrics import cohen_kappa_score

import dev_evaluation as evaluation
import dev_pilot as pilot
from human_results_view import table


def analyze(package, b_download=None):
    package = Path(package)
    a_path = package/'original_submissions/rating_A_formal_test.json'
    b_archive = package/'original_submissions/rating_B_formal_test.json'
    b_path = Path(b_download) if b_download is not None else b_archive
    read = lambda path: json.loads(path.read_text(encoding='utf-8-sig'))
    a,b = read(a_path),read(b_path)
    inventory = read(package/'confirmed_inventory.json')
    if any(s['facts'] != inventory['facts'] or s['facts_sha256'] != inventory['facts_sha256']
           or s['review_round'] != 'formal_test' for s in (a,b)):
        raise ValueError('Need both submissions for this confirmed formal inventory')
    if b_archive.exists() and pilot.sha256(b_archive) != pilot.sha256(b_path):
        raise ValueError('The selected B file differs from the archived formal submission')
    result = evaluation.import_human_ratings(package, a_path, b_path)
    if not b_archive.exists():
        shutil.copyfile(b_path, b_archive)
    assert pilot.sha256(b_archive) == pilot.sha256(b_path)

    mapping = read(package/'private_condition_mapping.json')
    bundle = read(package/'rating_bundle.json')
    by_item = {x['item_id']:x for x in bundle['items']}
    left, right = ({x['item_id']:x for x in sub['ratings']} for sub in (a,b))
    overlap = sorted(left.keys() & right.keys())
    facts = inventory['facts']
    overlap_sources = {mapping[k]['source_id'] for k in overlap}
    assert len(facts) == 50 and len(left) == 100 and len(right) == 50 and len(overlap_sources) == 25
    assert set(right).issubset(left)

    paired_labels = [(x,y) for k in overlap for x,y in zip(left[k]['fact_labels'], right[k]['fact_labels'])]
    fact_agreed = sum(x == y for x,y in paired_labels)
    fact_kappa = float(cohen_kappa_score(*zip(*paired_labels),labels=['P','O','A']))
    expected_fact_kappa = result['agreement']['fact_labels']['cohen_kappa']
    assert np.isnan(fact_kappa) if expected_fact_kappa is None else np.isclose(fact_kappa,expected_fact_kappa)
    agreement = {'fact_labels': {'agreed':fact_agreed, 'total':len(paired_labels),
                  'cohen_kappa':expected_fact_kappa}}
    assert np.isclose(fact_agreed/len(paired_labels),result['agreement']['fact_labels']['exact_agreement'])
    for dimension in evaluation.SCALES:
        xs,ys = ([src[k][dimension] for k in overlap] for src in (left,right))
        kappa = float(cohen_kappa_score(xs,ys,labels=[1,2,3,4,5],weights='quadratic'))
        expected = result['agreement'][dimension]['quadratic_weighted_kappa']
        assert np.isnan(kappa) if expected is None else np.isclose(kappa,expected)
        count = sum(x == y for x,y in zip(xs,ys))
        assert np.isclose(result['agreement'][dimension]['exact_agreement'],count/len(overlap))
        agreement[dimension] = {'agreed':count,'total':len(overlap),'quadratic_weighted_kappa':expected}

    group_summaries = []
    for group,role,answers in [('full','A',left),('overlap','A',left),('overlap','B',right)]:
        for condition in pilot.CONDITIONS:
            ids = [k for k in answers if mapping[k]['condition']==condition and (group=='full' or k in overlap)]
            selected = [answers[k] for k in ids]
            counts = Counter(label for row in selected for label in row['fact_labels'])
            group_summaries.append({'group':group,'role':role,'condition':condition,'outputs':len(ids),
                'source_fact_units':sum(counts.values()),'facts':{k:counts[k] for k in 'POA'},
                'unsupported_outputs':sum(bool(r['unsupported'].strip()) for r in selected),
                'mean_scores':{k:mean(r[k] for r in selected) for k in evaluation.SCALES}})

    primary = result['primary_effect']
    denominators = [len(v) for v in a['facts'].values()]
    numbers = {(mapping[key]['source_id'],mapping[key]['condition']):value['fact_labels'].count('P')
               for key,value in left.items()}
    deltas = [numbers[sid,'fact_aware']-numbers[sid,'plain'] for sid in a['facts']]
    assert np.isclose(primary['estimate'], 100*sum(deltas)/sum(denominators))
    indexes = np.random.default_rng(primary['seed']).integers(len(deltas),size=(primary['replicates'],len(deltas)))
    per_draw = [100*sum(deltas[i] for i in sample)/sum(denominators[i] for i in sample) for sample in indexes.tolist()]
    assert np.allclose(primary['percentile_95_interval'],np.percentile(per_draw,[2.5,97.5]))

    differences = []
    for k in overlap:
        x,y = left[k],right[k]
        labels = [{'unit':i+1,'fact':fact,'A':p,'B':q} for i,(fact,p,q) in
                  enumerate(zip(facts[mapping[k]['source_id']],x['fact_labels'],y['fact_labels'])) if p!=q]
        scales = {s:{'A':x[s],'B':y[s]} for s in evaluation.SCALES if x[s]!=y[s]}
        if labels or scales or x['unsupported']!=y['unsupported']:
            differences.append({'item_id':k,**mapping[k],'source':by_item[k]['source'],'output':by_item[k]['output'],
                'fact_disagreements':labels,'ordinal_disagreements':scales,
                'unsupported_A':x['unsupported'],'unsupported_B':y['unsupported'],
                'notes_A':x.get('notes',''),'notes_B':y.get('notes','')})
    pilot.write_json(package/'rating_disagreements.json',differences)
    evidence = {'run':package.name,'submissions':{'A':pilot.sha256(a_path),'B':pilot.sha256(b_archive)},
                'inventory_sha256':inventory['facts_sha256'],'overlap_sources':len(overlap_sources),
                'primary_effect':primary,'agreement':agreement,'groups':group_summaries,
                'outputs_with_any_disagreement':len(differences),'fact_label_disagreements':len(paired_labels)-fact_agreed,
                'scores_changed_or_adjudicated':False}
    pilot.write_json(package/'formal_audit_verification.json',evidence)
    return evidence


def show_review(evidence):
    primary = evidence['primary_effect']
    lower,upper = primary['percentile_95_interval']
    for zh in (True,False):
        names = ('普通提示词','事实感知提示词') if zh else ('Plain','Fact-aware')
        fact_rows,scale_rows = [],[]
        for item in evidence['groups']:
            names_for_group = ('全部样本','重叠样本') if zh else ('Full','Overlap')
            outputs,n = item['outputs'],item['source_fact_units']
            p,o,a = (item['facts'][k] for k in 'POA')
            keys = [names_for_group[item['group']=='overlap'],item['role'],names[item['condition']=='fact_aware']]
            fact_rows.append([*keys,outputs,f'{p}/{n} ({p/n:.1%})',o,a,item['unsupported_outputs']])
            scale_rows.append([*keys,*[f'{item["mean_scores"][k]:.2f}' for k in evaluation.SCALES]])
        shared = ['范围','评定者','条件'] if zh else ['Scope','Rater','Prompt']
        fact_headers = shared+(['输出数','正确保留','遗漏','改变','含无依据新增的输出'] if zh else
                   ['Outputs','Preserved','Omitted','Altered','Outputs with unsupported additions'])
        scale_headers = shared+(['完整性','忠实性','简洁性','可读性'] if zh else
                   ['Completeness','Faithfulness','Simplicity','Readability'])
        title = (f'主效果（事实感知减普通）{primary["estimate"]:+.2f} 个百分点，95% 配对区间 [{lower:.2f}, {upper:.2f}]。' if zh else
                 f'Primary contrast (fact-aware minus plain): {primary["estimate"]:+.2f} pp; paired 95% interval [{lower:.2f}, {upper:.2f}].')
        labels = ['事实标签','完整性','忠实性','简洁性','可读性'] if zh else ['Fact labels','Completeness','Faithfulness','Simplicity','Readability']
        concordance = []
        for name,item in zip(labels,evidence['agreement'].values()):
            kappa = item.get('cohen_kappa',item.get('quadratic_weighted_kappa'))
            concordance.append([name,f'{item["agreed"]}/{item["total"]}',f'{item["agreed"]/item["total"]:.1%}',
                                'N/A' if kappa is None else f'{kappa:.3f}'])
        body = '<p>'+title+'</p>'+table(fact_headers,fact_rows)+'<br>'+table(scale_headers,scale_rows)+'<br>'+table(
            ['维度','一致数','精确一致率','κ'] if zh else ['Measure','Agreements','Exact agreement','Kappa'],concordance)
        if zh:
            chinese = body
        else:
            pilot.show_blocks('正式人工评定结果',chinese,'Formal human evaluation results',body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('--b-download', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.package,args.b_download),ensure_ascii=False,indent=2))
