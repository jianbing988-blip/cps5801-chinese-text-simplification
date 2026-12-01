"""Display validated human results without changing any rating or adjudicating disagreements."""
import html
import json
from pathlib import Path

import dev_pilot as pilot

SCALES=('completeness','faithfulness','simplicity','readability')


def table(headers, rows):
    header='<tr>'+''.join('<th style="padding:6px">'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'
    body=''.join('<tr>'+''.join('<td style="border:1px solid #ddd;padding:6px">'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)
    return '<table style="border-collapse:collapse;text-align:left">'+header+body+'</table>'


def show_results(package, result):
    """Call after import_human_ratings has validated both original submissions."""
    from IPython.display import Image, display
    package=Path(package)
    submissions={role:json.loads((package/f'rating_{role}.json').read_text(encoding='utf-8-sig')) for role in ['A','B']}
    bundle=json.loads((package/'rating_bundle.json').read_text(encoding='utf-8'))
    facts=json.loads((package/'confirmed_inventory.json').read_text(encoding='utf-8-sig'))['facts']
    mapping=json.loads((package/'private_condition_mapping.json').read_text(encoding='utf-8'))
    by_role={role:{r['item_id']:r for r in sub['ratings']} for role,sub in submissions.items()}
    sources={r['item_id']:r for r in bundle['items']}
    n_sources=len(bundle['sources']);n_outputs=len(bundle['items'])
    n_fact_pairs=sum(len(facts[mapping[item]['source_id']]) for item in sources)
    per_condition=result['summary'][0]
    differences=[]
    for item in sorted(sources):
        a,b=by_role['A'][item],by_role['B'][item]
        source_id=mapping[item]['source_id']
        units=[{'unit':i+1,'fact':fact,'A':x,'B':y} for i,(fact,x,y) in enumerate(zip(facts[source_id],a['fact_labels'],b['fact_labels'])) if x!=y]
        scales={k:{'A':a[k],'B':b[k]} for k in SCALES if a[k]!=b[k]}
        if units or scales or a['unsupported']!=b['unsupported']:
            differences.append({'item_id':item,**mapping[item],'source':sources[item]['source'],
                'output':sources[item]['output'],'fact_disagreements':units,'ordinal_disagreements':scales,
                'unsupported_A':a['unsupported'],'unsupported_B':b['unsupported'],'notes_A':a.get('notes',''),'notes_B':b.get('notes','')})
    pilot.write_json(package/'rating_disagreements.json',differences)
    provenance={'stage':'development_human_evaluation_not_final_test','sources':n_sources,'generated_outputs':n_outputs,
        'raters':2,'fact_label_pairs':n_fact_pairs,'ordinal_pairs_per_dimension':n_outputs,'old_B_excluded':True,
        'accepted_files':{role:{'name':s['name'],'sha256':pilot.sha256(package/f'rating_{role}.json'),
            'review_round':s.get('review_round'),'independent_human':s['independent_human']} for role,s in submissions.items()},
        'inventory_sha256':submissions['A']['facts_sha256'],'aggregation_code_sha256':pilot.sha256(Path(__file__).with_name('dev_evaluation.py')),
        'display_code_sha256':pilot.sha256(__file__),'outputs_with_any_disagreement':len(differences),
        'fact_label_disagreements':sum(len(d['fact_disagreements']) for d in differences),
        'scores_changed_or_adjudicated':False}
    pilot.write_json(package/'summary_provenance.json',provenance)
    labels={'plain':'普通提示词','fact_aware':'事实感知提示词'}
    for cn in [True,False]:
        score_rows=[];fact_rows=[]
        for row in result['summary']:
            name=labels[row['condition']] if cn else row['condition']
            score_rows.append([name,row['rater'],row['outputs'],*[f'{row[k]:.3f}' for k in SCALES]])
            fact_rows.append([name,row['rater'],row['source_fact_units'],
                *[f'{100*row[k]:.1f}%' for k in ['correct_preservation_fraction','omission_fraction','alteration_fraction','unsupported_output_fraction']]])
        agreement_rows=[]
        dims={'completeness':'完整性','faithfulness':'忠实性','simplicity':'简洁性','readability':'可读性','fact_labels':'P/O/A事实标签'}
        for dimension,row in result['agreement'].items():
            n=n_fact_pairs if dimension=='fact_labels' else n_outputs
            kappa=row.get('cohen_kappa',row.get('quadratic_weighted_kappa'))
            agreement_rows.append([dims[dimension] if cn else dimension,f"{round(row['exact_agreement']*n)}/{n}",
                f"{100*row['exact_agreement']:.1f}%",'N/A' if kappa is None else f'{kappa:.4f}',
                'Cohen kappa' if dimension=='fact_labels' else 'Quadratic weighted kappa'])
        score_headers=['条件','评定者','输出数','完整性','忠实性','简洁性','可读性'] if cn else ['Condition','Rater','Outputs','Completeness','Faithfulness','Simplicity','Readability']
        fact_headers=['条件','评定者','事实单元数','正确保留','遗漏','改变','含新增的输出比例'] if cn else ['Condition','Rater','Fact units','Correct','Omitted','Altered','Unsupported-output fraction']
        agreement_headers=['维度','一致/配对数','精确一致率','Kappa','类型'] if cn else ['Dimension','Agreed/pairs','Exact agreement','Kappa','Type']
        body=table(score_headers,score_rows)+'<br>'+table(fact_headers,fact_rows)+'<br>'+table(agreement_headers,agreement_rows)
        if cn:
            body+=f'<p>每种条件每人{per_condition["outputs"]}条输出、{per_condition["source_fact_units"]}个事实单元。事实比例按源事实单元计算；新增比例按输出计算。四项量表为1–5分。上述为开发集诊断，不是最终测试集结果。</p>'
            body+=f'<p>{n_outputs}条输出中，{len(differences)}条至少有一处标签、量表或新增判断分歧。原始分歧已单独保存，没有自动改分或强行统一。</p>'
            chinese=body
        else:
            body+=f'<p>Each condition has {per_condition["outputs"]} outputs and {per_condition["source_fact_units"]} source fact units per rater. Fact fractions and unsupported-output fractions have different denominators. Ordinal ratings use 1–5 scales. Results describe development data, not final test performance. Raters and outputs are not extra independent source samples.</p>'
            body+=f'<p>{len(differences)} of {n_outputs} outputs have at least one disagreement. Raw disagreements are retained without adjudication or score changes.</p>'
            pilot.show_blocks('双人人工评定：真实结果',chinese,'Two independent human raters: actual results',body)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    keyed={(r['condition'],r['rater']):r for r in result['summary']}
    groups=[('plain','A'),('fact_aware','A'),('plain','B'),('fact_aware','B')]
    colors=['#49728c','#226d67','#87a9c2','#79aaa0']
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for j,key in enumerate(groups):
        row=keyed[key]
        axes[0].bar([i+(j-1.5)*.19 for i in range(4)],[row[k] for k in SCALES],width=.18,
                    label=f'{key[1]}: {key[0]}',color=colors[j])
    axes[0].set_xticks(range(4),['Completeness','Faithfulness','Simplicity','Readability'],fontsize=8)
    axes[0].set_ylim(0,5.1);axes[0].set_ylabel('Mean rating (1–5)');axes[0].set_title('Keep the two raters separate');axes[0].legend(fontsize=7)
    bottom=[0.0]*4
    for field,label,color in [('correct_preservation_fraction','Correct','#3d8b76'),('omission_fraction','Omitted','#bdc6cd'),('alteration_fraction','Altered','#d7a253')]:
        values=[100*keyed[key][field] for key in groups]
        axes[1].bar(range(4),values,bottom=bottom,label=label,color=color)
        bottom=[a+b for a,b in zip(bottom,values)]
    axes[1].set_xticks(range(4),['A plain','A fact-aware','B plain','B fact-aware'],fontsize=8)
    axes[1].set_ylim(0,100);axes[1].set_ylabel('Source fact units (%)');axes[1].set_title(f'{per_condition["source_fact_units"]} source facts per condition/rater');axes[1].legend(fontsize=7)
    fig.suptitle(f'{n_sources} development sources - human results; no scores changed',fontsize=11)
    fig.tight_layout();png=package/'human_ratings_comparison.png';fig.savefig(png,dpi=110);plt.close(fig)
    display(Image(filename=str(png)))
    return provenance
