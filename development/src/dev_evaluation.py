"""Shared automatic metrics and independently completed development ratings."""
from __future__ import annotations

from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import random
import re
import unicodedata

import sacrebleu
from sacrebleu.metrics import BLEU
import dev_pilot as pilot
from third_party import easse_sari_numeric as sari

VERSION = '0.1.0'
CONDITIONS = ('source', *pilot.CONDITIONS)
SCALES = ('completeness', 'faithfulness', 'simplicity', 'readability')


def extend_run(root, config, samples, previous):
    """Copy unchanged, compatible prior outputs into a NEW run; never edit the prior run."""
    root, previous = Path(root), Path(previous)
    meta = json.loads((previous/'run_metadata.json').read_text(encoding='utf-8'))
    old = pilot.read_results(previous)
    comparable = lambda c: {k:v for k,v in c.items() if k != 'sample_count'}
    expected = {(r['id'],c) for r in meta['selected_sources'] for c in pilot.CONDITIONS}
    allowed = {r['id']:r['source'] for r in samples}
    if (meta['status'] != 'complete' or comparable(config) != comparable(meta['config'])
            or pilot.sha256(previous/'model_outputs.jsonl') != meta['output_sha256']
            or len(old) != len(expected) or {(r['source_id'],r['condition']) for r in old} != expected
            or any(allowed.get(r['source_id']) != r['source'] or r['empty_output'] or r['hit_token_limit'] for r in old)
            or any(r['messages'] != pilot.build_messages(config, {'split':'dev','source':r['source']}, r['condition']) for r in old)):
        raise ValueError('Prior outputs are incomplete, incompatible or outside this development selection')
    folder = pilot.start_run(root, config, samples)
    pilot.atomic_text(folder/'model_outputs.jsonl', ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in old))
    newmeta = json.loads((folder/'run_metadata.json').read_text(encoding='utf-8'))
    newmeta.update(generation_records=len(old), status='partial', reuse={
        'source_run':previous.relative_to(root).as_posix(), 'records':len(old),
        'source_output_sha256':meta['output_sha256'], 'source_code_sha256':meta['code_sha256'],
        'source_runtime':meta['runtime'], 'keys':[[r['source_id'],r['condition']] for r in old]})
    pilot.write_json(folder/'run_metadata.json', newmeta)
    return folder


def character_tokens(text):
    # Metric view only: no lowercase, Unicode normalization or rewriting of saved text.
    return ' '.join(c for c in text if not c.isspace())


def sari_scores(sources, outputs, references):
    stats = sari.compute_ngram_stats(
        [character_tokens(s) for s in sources], [character_tokens(s) for s in outputs],
        [[character_tokens(r[i]) for r in references] for i in range(5)])
    scores = [100*x for x in sari.compute_macro_sari(*stats, use_f1_for_deletion=True)]
    return dict(zip(('sari_add','sari_keep','sari_delete'), scores)) | {'sari':sum(scores)/3}


def numeric_values(text):
    """Surface-number diagnostic, not semantic factuality evaluation."""
    text = unicodedata.normalize('NFKC', text)
    digits = dict(zip('零〇一二两三四五六七八九',[0,0,1,2,2,3,4,5,6,7,8,9]))
    units = {'十':10,'百':100,'千':1000,'万':10000,'亿':100000000}
    found=[]
    for m in re.finditer(r'(百分之)?([0-9零〇一二两三四五六七八九十百千万亿]+(?:\.[0-9]+)?)([%]?)', text):
        prefix, token, suffix = m.groups()
        # Ignore lexical 一/三 in e.g. 一项 or 三是: numerical diagnostics remain heuristic.
        if token in digits and not re.match(r'[年月日岁天人条个届%]',text[m.end():]):
            continue
        if not any(c in units for c in token):
            normalized = ''.join(str(digits[c]) if c in digits else c for c in token)
            number = float(normalized)
        else:
            total=section=number=0
            for part in re.findall(r'\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿]',token):
                if part in digits: number=digits[part]
                elif part in units:
                    unit=units[part]
                    if unit<10000: section+=(number or 1)*unit
                    else:
                        section=(section+number)*unit
                        if unit==100000000: total+=section;section=0
                    number=0
                else: number=float(part)
            number=total+section+number
        found.append(f'{number:g}' + ('%' if prefix or suffix else ''))
    return sorted(set(found))


def evaluate(root, folder, samples, *, formal=False):
    """Validate the run once at this boundary, then score the same rows in three conditions."""
    root, folder = Path(root), Path(folder)
    meta=json.loads((folder/'run_metadata.json').read_text(encoding='utf-8'))
    records=pilot.read_results(folder)
    split='test' if formal else 'dev'
    by_id={r['id']:r for r in samples}
    expected={(r['id'],c) for r in samples for c in pilot.CONDITIONS}
    if (meta['status']!='complete' or meta['config']['split']!=split
            or (formal and (meta['config']['stage']!=pilot.TEST_STAGE or len(samples)!=357))
            or len(records)!=len(expected) or {(r['source_id'],r['condition']) for r in records}!=expected
            or pilot.sha256(folder/'model_outputs.jsonl')!=meta['output_sha256']
            or any(r['split']!=split or len(r['references'])!=5 for r in samples)
            or any(r.get('split',split)!=split or r['source']!=by_id[r['source_id']]['source'] for r in records)):
        raise ValueError('Evaluation requires a complete run aligned to the expected split')
    by_key={(r['source_id'],r['condition']):r for r in records}
    refs=[r['references'] for r in samples];sources=[r['source'] for r in samples]
    bleu=BLEU(tokenize='none', lowercase=False, smooth_method='exp', effective_order=False)
    summaries=[];detail=[]
    for condition in CONDITIONS:
        outputs=[r['source'] if condition=='source' else by_key[r['id'],condition]['output'] for r in samples]
        b=bleu.corpus_score([character_tokens(t) for t in outputs],
                            [[character_tokens(r[i]) for r in refs] for i in range(5)])
        sm=sari_scores(sources,outputs,refs)
        missing_count=0
        for r,out in zip(samples,outputs):
            missing=sorted(set(numeric_values(r['source']))-set(numeric_values(out)))
            missing_count+=bool(missing)
            detail.append({'source_id':r['id'],'condition':condition,
                'source':r['source'],'output':out,'source_numeric_surfaces':numeric_values(r['source']),
                'output_numeric_surfaces':numeric_values(out),'missing_numeric_surfaces':missing,
                'character_ratio':len(out)/len(r['source'])})
        summaries.append({'condition':condition,'sources':len(samples),**sm,'bleu':b.score,
            'mean_character_ratio':sum(len(o)/len(s) for o,s in zip(outputs,sources))/len(samples),
            'empty_outputs':sum(not o.strip() for o in outputs),
            'numeric_surface_warning_outputs':missing_count,
            'token_limit_flags':0 if condition=='source' else sum(by_key[r['id'],condition]['hit_token_limit'] for r in samples)})
    result={'version':VERSION,'stage':pilot.TEST_STAGE if formal else 'development_preliminary_not_final_test',
        'run':folder.relative_to(root).as_posix(),
        'source_selection':'all 357 test rows in official order' if formal else f'first {len(samples)} dev rows in original order',
        'output_sha256':meta['output_sha256'], 'metric_code_sha256':pilot.sha256(__file__),
        'easse_numeric_sha256':pilot.sha256(Path(sari.__file__)),
        'tokenization':'one non-whitespace Unicode code point per token; original text unchanged; no lowercase or normalization',
        'sari_variant':'EASSE corpus macro n-gram aggregation, 1-4 grams, five references, deletion F1, 0-100',
        'bleu_signature':str(bleu.get_signature()),'sacrebleu_version':sacrebleu.__version__,
        'human_ratings':'pending_real_independent_annotators','formal_test_evaluated':formal,
        'warnings':['SARI/BLEU measure reference overlap and edits, not readability or factuality.',
                    'Length reduction and numeric surface warnings are diagnostics, not quality/error rates.'],
        'summary':summaries,'details':detail}
    if not formal:
        result['warnings'].append('No statistical superiority or generalization claim is supported by this small development prefix.')
    pilot.write_json(folder/('test_scores.json' if formal else 'development_scores.json'),result)
    draw_scores(folder,summaries,formal=formal)
    if formal:
        meta['formal_metrics_computed']=True
        pilot.write_json(folder/'run_metadata.json',meta)
    return result


def draw_scores(folder, summaries, *, formal=False):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    labels=['Unchanged source','Plain prompt','Fact-aware prompt']
    for ax,key,title in zip(axes,['sari','bleu'],['Character-tokenized SARI','Character-tokenized BLEU']):
        values=[r[key] for r in summaries]
        ax.bar(labels,values,color=['#98a7ad','#4e7c96','#2b6970'])
        ax.set_ylim(0,100);ax.set_title(title);ax.set_ylabel('Score (0-100)')
        ax.tick_params(axis='x',labelsize=8)
        for i,v in enumerate(values):ax.text(i,v+1,f'{v:.2f}',ha='center',fontsize=9)
    n=summaries[0]['sources']
    fig.suptitle(f'{n} MCTS test sources' if formal else f'{n} development sources - preliminary',fontsize=10)
    fig.tight_layout();fig.savefig(Path(folder)/('test_scores.png' if formal else 'development_scores.png'),dpi=140);plt.close(fig)


def score_table(result, chinese=True):
    labels=['条件','源句数','字符SARI','字符BLEU','平均长度比','数字表面警示数'] if chinese else ['Condition','Sources','Char SARI','Char BLEU','Mean length ratio','Number-surface warnings']
    rows=['<tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in labels)+'</tr>']
    names={'source':'原句参考基线','plain':'普通提示词','fact_aware':'事实感知提示词'}
    for r in result['summary']:
        values=[names[r['condition']] if chinese else r['condition'],r['sources'],f"{r['sari']:.3f}",f"{r['bleu']:.3f}",f"{r['mean_character_ratio']:.3f}",r['numeric_surface_warning_outputs']]
        rows.append('<tr>'+''.join('<td style="padding:8px;border:1px solid #ddd">'+html.escape(str(x))+'</td>' for x in values)+'</tr>')
    return '<table style="border-collapse:collapse;text-align:left">'+''.join(rows)+'</table>'


def prepare_human_package(root, folder, samples, drafts, *, audit_plan=None):
    from human_rating_ui import review_page, rating_page
    root,folder=Path(root),Path(folder)
    records=pilot.read_results(folder)
    formal=audit_plan is not None
    if formal:
        meta=json.loads((folder/'run_metadata.json').read_text(encoding='utf-8'))
        a_ids,b_ids=(audit_plan[f'{role}_source_ids'] for role in ['A','B'])
        a_set,b_set=set(a_ids),set(b_ids)
        source_by_id={r['id']:r for r in samples}
        if (meta['status']!='complete' or meta['stage']!=pilot.TEST_STAGE
                or meta['config']['data_sha256']!=audit_plan['test_data_sha256']
                or meta['output_sha256']!=pilot.sha256(folder/'model_outputs.jsonl')
                or len(records)!=714 or len(a_set)!=50 or len(a_ids)!=50
                or len(b_set)!=25 or len(b_ids)!=25 or not b_set.issubset(a_set)
                or not a_set.issubset(source_by_id) or set(drafts)!=a_set):
            raise ValueError('Formal rating requires a complete test run and the preselected 50/25 source IDs')
        samples=[source_by_id[i] for i in a_ids]
        records=[r for r in records if r['source_id'] in a_set]
        expected={(i,c) for i in a_ids for c in pilot.CONDITIONS}
        if (len(records)!=len(expected) or {(r['source_id'],r['condition']) for r in records}!=expected
                or any(r['source']!=source_by_id[r['source_id']]['source'] for r in records)):
            raise ValueError('Sampled outputs do not form complete pairs for the expected sources')
    a_seed=audit_plan['display_seeds']['A'] if formal else 20261101
    shuffled=list(records);random.Random(a_seed).shuffle(shuffled)
    items=[{'item_id':f'R{i:03d}','source_id':r['source_id'],'source':r['source'],'output':r['output']} for i,r in enumerate(shuffled,1)]
    mapping={item['item_id']:{'source_id':r['source_id'],'condition':r['condition']} for item,r in zip(items,shuffled)}
    bundle={'schema':'formal-human-v1' if formal else 'dev-human-v1','bundle_id':folder.name,'items':items,
            'sources':[{'source_id':r['id'],'source':r['source'],'facts':drafts[r['id']]} for r in samples]}
    # Bind packages to exact source/output content without exposing prompt conditions to raters.
    bundle['content_sha256']=hashlib.sha256(json.dumps(items,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if formal:
        double_items=[item for item in items if item['source_id'] in b_set]
        random.Random(audit_plan['display_seeds']['B']).shuffle(double_items)
        bundle['inventory_schema']='formal-facts-v1'
        bundle['review_round']='formal_test'
        bundle['role_item_ids']={'A':[x['item_id'] for x in items],'B':[x['item_id'] for x in double_items]}
        bundle['paired_bootstrap']=audit_plan['paired_bootstrap']
    destination=root/'data/annotations'/folder.name
    destination.mkdir(parents=True,exist_ok=False)
    pilot.write_json(destination/'private_condition_mapping.json',mapping)
    pilot.write_json(destination/'rating_bundle.json',bundle)
    # The inventory reviewer sees source sentences only.
    pilot.atomic_text(destination/'confirm_facts.html',review_page(dict(bundle,items=[])))
    for who in ['A','B']:
        visible=double_items if formal and who=='B' else items
        form_bundle={k:v for k,v in bundle.items() if k not in ('role_item_ids','paired_bootstrap')}
        pilot.atomic_text(destination/f'rating_{who}.html',rating_page(dict(form_bundle,items=visible),who))
    return destination


def import_human_ratings(package, a_path, b_path):
    """No score exists until two complete, compatible real-human files are supplied."""
    package=Path(package)
    bundle=json.loads((package/'rating_bundle.json').read_text(encoding='utf-8'))
    schema=bundle.get('schema','dev-human-v1')
    mapping=json.loads((package/'private_condition_mapping.json').read_text(encoding='utf-8'))
    submissions=[json.loads(Path(p).read_text(encoding='utf-8-sig')) for p in [a_path,b_path]]
    full_set={r['item_id'] for r in bundle['items']}
    expected_by_role={role:set(ids) for role,ids in bundle.get('role_item_ids',{'A':full_set,'B':full_set}).items()}
    for role,s in zip(['A','B'],submissions):
        expected=expected_by_role[role]
        if (s['schema']!=schema or s['bundle_id']!=bundle['bundle_id']
                or s['content_sha256']!=bundle['content_sha256'] or s['role']!=role
                or not s['name'].strip() or s.get('independent_human') is not True
                or not s.get('facts_confirmed_by') or len(s['ratings'])!=len(expected)
                or {x['item_id'] for x in s['ratings']}!=expected):
            raise ValueError('Need two complete independent-human files for this exact package')
        facts=s['facts']
        source_ids={r['source_id'] for r in bundle['sources']}
        if (set(facts)!=source_ids or any(not fs or any(not isinstance(f,str) or not f.strip() for f in fs) for fs in facts.values())
                or hashlib.sha256(json.dumps(facts,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=s['facts_sha256']):
            raise ValueError('Missing or changed confirmed fact inventory')
        for r in s['ratings']:
            source_id=mapping[r['item_id']]['source_id']
            if (any(type(r[k]) is not int or not 1<=r[k]<=5 for k in SCALES)
                    or len(r['fact_labels'])!=len(facts[source_id])
                    or any(v not in ['P','O','A'] for v in r['fact_labels'])
                    or not isinstance(r['unsupported'],str)):
                raise ValueError('Incomplete or invalid rating values')
    if (submissions[0]['name'].strip().casefold()==submissions[1]['name'].strip().casefold()
            or submissions[0]['facts']!=submissions[1]['facts']):
        raise ValueError('Two different humans must use the same confirmed inventory')
    from statistics import mean
    formal=schema=='formal-human-v1'
    results={'bundle_id':bundle['bundle_id'],'stage':'formal_human_ratings' if formal else 'development_human_ratings',
             'raters':[s['name'] for s in submissions],'summary':[],'agreement':{}}
    for condition in pilot.CONDITIONS:
        ids={k for k,v in mapping.items() if v['condition']==condition}
        for s in submissions:
            rs=[r for r in s['ratings'] if r['item_id'] in ids]
            counts=Counter(v for r in rs for v in r['fact_labels']);n=sum(counts.values())
            results['summary'].append({'condition':condition,'rater':s['role'],'outputs':len(rs),
                **{k:mean(r[k] for r in rs) for k in SCALES},'source_fact_units':n,
                'coverage_fraction':(counts['P']+counts['A'])/n,'correct_preservation_fraction':counts['P']/n,
                'omission_fraction':counts['O']/n,'alteration_fraction':counts['A']/n,
                'unsupported_output_fraction':sum(bool(r['unsupported'].strip()) for r in rs)/len(rs)})
    left={r['item_id']:r for r in submissions[0]['ratings']};right={r['item_id']:r for r in submissions[1]['ratings']}
    overlap=sorted(expected_by_role['A'] & expected_by_role['B'])
    for key in SCALES:
        xs=[left[i][key] for i in overlap];ys=[right[i][key] for i in overlap]
        observed=mean((a-b)**2 for a,b in zip(xs,ys))
        chance=sum((a-b)**2*xs.count(a)*ys.count(b) for a in range(1,6) for b in range(1,6))/len(xs)**2
        results['agreement'][key]={'exact_agreement':mean(a==b for a,b in zip(xs,ys)),
            'quadratic_weighted_kappa':1-observed/chance if chance else None}
    lx=[v for i in overlap for v in left[i]['fact_labels']];ly=[v for i in overlap for v in right[i]['fact_labels']]
    po=mean(a==b for a,b in zip(lx,ly));pe=sum(lx.count(v)*ly.count(v) for v in ['P','O','A'])/len(lx)**2
    results['agreement']['fact_labels']={'exact_agreement':po,'cohen_kappa':(po-pe)/(1-pe) if pe<1 else None}
    if formal:
        results['agreement_sample']={'sources':len({mapping[i]['source_id'] for i in overlap}),
                                     'outputs':len(overlap),'fact_labels':len(lx)}
        by_pair={(mapping[i]['source_id'],mapping[i]['condition']):r['fact_labels'] for i,r in left.items()}
        rows=[(len(facts),by_pair[sid,'fact_aware'].count('P')-by_pair[sid,'plain'].count('P'))
              for sid,facts in submissions[0]['facts'].items()]
        results['primary_effect']=paired_preservation_interval(rows, **bundle['paired_bootstrap'])
    pilot.write_json(package/'human_ratings_summary.json',results)
    return results


def paired_preservation_interval(rows, *, replicates, seed):
    """Resample whole source pairs for the micro-averaged preservation-rate difference."""
    import numpy as np

    counts,deltas=np.asarray(rows,dtype=np.int64).T
    indexes=np.random.default_rng(seed).integers(len(rows),size=(replicates,len(rows)))
    sampled=100*deltas[indexes].sum(axis=1)/counts[indexes].sum(axis=1)
    bounds=np.percentile(sampled,[2.5,97.5])
    return {'rater':'A','contrast':'fact_aware_minus_plain','unit':'percentage_points',
            'resampling_unit':'paired_source','sources':len(rows),'source_fact_units':int(counts.sum()),
            'estimate':float(100*deltas.sum()/counts.sum()),'percentile_95_interval':bounds.tolist(),
            'replicates':replicates,'seed':seed,'numpy_version':np.__version__}
