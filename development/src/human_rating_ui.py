"""Offline forms: real humans confirm facts, label outputs, and download their own JSON."""
import json


def start_review_server(root, port=8891):
    """Read-only loopback viewer for generated forms, outside Jupyter's HTML sandbox."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path
    from threading import Thread
    from urllib.parse import unquote, urlsplit
    root=Path(root).resolve()
    allowed={'confirm_facts.html','rating_A.html','rating_B.html'}

    class FormHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            target=(root/unquote(urlsplit(self.path).path).lstrip('/')).resolve()
            if not target.is_relative_to(root) or target.name not in allowed or not target.is_file():
                self.send_error(404)
                return
            body=target.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server=ThreadingHTTPServer(('127.0.0.1',port),FormHandler)
    Thread(target=server.serve_forever,daemon=True).start()
    return server

STYLE = '''body{font:16px/1.65 Arial,"Microsoft YaHei",sans-serif;max-width:1060px;margin:25px auto;padding:0 20px;color:#183644}h1,h2{color:#165e74}section,.card{border:1px solid #ccdce2;padding:18px;margin:14px 0;border-radius:8px}textarea{width:98%;min-height:80px;font:inherit}input,select,button{font:inherit;padding:8px;margin:5px}button{cursor:pointer;background:#175e73;color:white;border:0;border-radius:4px}.source{background:#edf5f7;padding:14px}.output{background:#fff4d9;padding:14px}.muted{font-size:14px;color:#526977}#status{white-space:pre-wrap;color:#9c4514}label{display:block;margin:10px 0}select{max-width:95%}.facts label{padding:5px;border-bottom:1px solid #ddd}nav{position:sticky;top:0;background:white;padding:10px 0;border-bottom:1px solid #ccc}progress{width:100%}strong{color:#124b60}'''


def shell(title, bundle, body, script):
    data=json.dumps(bundle,ensure_ascii=False).replace('<','\\u003c')
    return f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>{title}</title><style>{STYLE}</style>
<h1>{title}</h1>{body}<script>const B={data};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
function download(name,value){{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{{type:'application/json;charset=utf-8'}}));a.download=name;a.click();URL.revokeObjectURL(a.href);}}
async function hashFacts(facts){{const sorted=Object.fromEntries(Object.keys(facts).sort().map(k=>[k,facts[k]]));const bytes=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(JSON.stringify(sorted)));return [...new Uint8Array(bytes)].map(x=>x.toString(16).padStart(2,'0')).join('');}}
{script}</script></html>'''


def review_page(bundle):
    body='''<section><h2>先完成这一步，再独立评定</h2><p>下面是20个源句的事实拆分草案，不是已经通过人工确认的答案。请只对照原句，修正或补充，每行一个可核查的事实单位。保留时间、范围、否定、条件、因果、归属和“可能”等限定；不要引入外部知识。删除一项事实前，应确认它不是研究需要保护的信息。</p><p>同一个事实清单供两位评定者使用。确认后再评分；两位评定者分别打分，不讨论模型输出谁好谁坏。若以后修改清单，应使用新清单重新完成受影响的评定，不能混合版本。</p><h2>Confirm the shared fact inventory first</h2><p>These are draft fact units for 20 source sentences, not validated human labels. Check and revise them against the source only, one unit per line. Preserve scope, dates, attribution, modality, negation, conditions and causal relations. Both raters must use the same confirmed inventory and rate independently.</p></section>
<label>确认人姓名 / Reviewer name <input id="name"></label><div id="sources"></div>
<label><input type="checkbox" id="confirm">我已逐句核对上述事实，不把草案当作已核实答案。<br>I have checked every fact against its source.</label>
<button id="export">核对完成，生成确认文件（由助手整理） / Confirm; the assistant will handle the file</button><p id="status"></p>'''
    script='''const key='facts-'+B.bundle_id;const saved=JSON.parse(localStorage.getItem(key)||'{}');
document.getElementById('name').value=saved.name||'';
document.getElementById('sources').innerHTML=B.sources.map(r=>`<section><h2>${esc(r.source_id)}</h2><p class="source">${esc(r.source)}</p><textarea data-id="${esc(r.source_id)}">${esc((saved.facts?.[r.source_id]||r.facts).join('\\n'))}</textarea></section>`).join('');
function collect(){return Object.fromEntries([...document.querySelectorAll('textarea')].map(t=>[t.dataset.id,t.value.split('\\n').map(s=>s.trim()).filter(Boolean)]));}
function save(){localStorage.setItem(key,JSON.stringify({name:document.getElementById('name').value,facts:collect()}));}
document.addEventListener('input',save);
document.getElementById('export').onclick=async()=>{const name=document.getElementById('name').value.trim(),facts=collect();
if(!name||!document.getElementById('confirm').checked||Object.values(facts).some(f=>!f.length)){document.getElementById('status').innerText='请填写姓名，检查每句事实并勾选确认。 / Name, facts and confirmation are required.';return;}
const value={schema:B.inventory_schema||'dev-facts-v1',bundle_id:B.bundle_id,content_sha256:B.content_sha256,confirmed_by:name,confirmed_at:new Date().toISOString(),approved:true,facts,facts_sha256:await hashFacts(facts)};
download('confirmed_inventory.json',value);document.getElementById('status').innerText='已生成确认文件。告诉助手“事实核对好了”，后续导入和文件整理由助手处理。 / Tell the assistant that fact checking is complete; it will handle imports and files.';};'''
    count=len(bundle['sources'])
    body=body.replace('20个源句',f'{count}个源句').replace('20 source sentences',f'{count} source sentences')
    return shell('事实清单确认 | Shared Fact Inventory',bundle,body,script)


def rating_page(bundle, role):
    # Different display order per role; opaque IDs map to conditions only in a separate internal file.
    body='''<nav><button id="lang">English / 中文</button><strong id="counter"></strong><progress id="progress" value="0" max="40"></progress></nav>
<section id="guide"></section><section>
<details><summary>助手操作区（你无需操作） / Assistant setup area</summary><label id="inventoryLabel"></label><input type="file" id="inventory" accept=".json"></details>
<label id="nameLabel"></label><input id="name" autocomplete="name">
<p class="muted" id="inventoryStatus"></p></section>
<select id="jump"></select><button id="prev">←</button><button id="next">→</button>
<div id="item"></div><section><label><input type="checkbox" id="attest"><span id="attestText"></span></label><button id="export"></button><p id="status"></p></section>'''
    script='''const ROLE=__ROLE__;let lang='zh',index=0;
const key='ratings-'+B.bundle_id+'-'+ROLE+(B.review_round?'-'+B.review_round:'');let state=JSON.parse(localStorage.getItem(key)||'{}');state.ratings=state.ratings||{};
if(!state.inventory&&B.confirmed_inventory){state.inventory=B.confirmed_inventory;localStorage.setItem(key,JSON.stringify(state));}
const schema=B.schema||'dev-human-v1';
const items=ROLE==='B'&&schema==='dev-human-v1'?[...B.items].reverse():B.items;
const L={zh:{inventory:'导入已确认事实清单（两人用同一份）',name:'评定者真实姓名',pending:'你只需先完成事实核对。助手准备好清单后，这里会显示待评分内容；不用你导入文件。',source:'原句',output:'待评定的简化输出',facts:'每项事实：P正确保留；O遗漏；A改变（含限定条件改变）',unsupported:'如有原文不支持的新增事实，请逐条填写；没有则留空。',notes:'备注（可选）',export:'评定完成，生成结果文件（由助手整理）',attest:'我是真人，已独立完成每条评定，未由工具代填，也未与另一位评定者协商答案。',scales:['完整性','忠实性','简洁性（相对原句）','可读性'],guide:'<h2>独立人工评定</h2><p>只比较原句、已确认事实和候选输出，不使用人工参考答案，不查模型条件。数字写法变化（十六→16、２７→27）如果数值和语义相同，不判改变；日期、单位、范围、否定、条件、因果、归属和可能性改变则要检查。判断不了时请保留备注，导出前与项目负责人澄清规则，而不是猜测。</p><p><b>事实标签：</b>P=事实及必要限定正确保留；O=未表达该事实；A=表达了相关内容但改错了事实或限定。每个事实只能选一种；一处错误影响多个拆分事实时应逐项标注，不重复拆分同一命题。</p><p><b>完整性：</b>5无关键遗漏；4仅有轻微非核心遗漏；3部分关键事实遗漏；2多数关键事实遗漏；1几乎无有用事实。<b>忠实性：</b>5无改变/无依据新增；4仅轻微非核心问题；3存在一个明显关键问题；2多个关键问题；1整体严重失真。<b>简洁性：</b>1明显更复杂，2稍复杂，3相近，4较简单，5明显更简单；只评词语与结构，不因漏事实扣此项。<b>可读性：</b>1很难读，2较难读，3基本清楚，4清楚，5非常流畅清楚；内容错误另评忠实性。</p><p>该任务是开发集诊断，不是最终测试集结果。每人40条输出，完成度只统计已填满项目。草稿自动保存在当前浏览器；换设备前下载/保留文件，清理浏览器数据可能丢失草稿。</p>'},
en:{inventory:'Load the confirmed fact inventory (identical for both raters)',name:'Real rater name',pending:'The assistant will load the confirmed inventory. You only need to make the human judgments.',source:'Source',output:'Candidate simplification',facts:'For each fact: P=correctly preserved; O=omitted; A=altered, including qualifiers',unsupported:'List any unsupported added propositions, one per line. Leave blank if none.',notes:'Notes (optional)',export:'Finish ratings; the assistant will handle the file',attest:'I am a real human and independently completed every rating, without automated filling or discussion of answers with the other rater.',scales:['Completeness','Faithfulness','Simplicity relative to source','Readability'],guide:'<h2>Independent human evaluation</h2><p>Use only the source, confirmed facts and candidate. Do not inspect prompt conditions or human reference rewrites. Equivalent numeric formatting is not an alteration; changed dates, units, scope, negation, conditions, causality, attribution or modality may be errors. Leave notes for uncertainty and clarify rules before completing the task.</p><p><b>Facts:</b> P=correctly retained including necessary qualifiers; O=not expressed; A=expressed but changed. Assign one label per fixed fact unit. Do not duplicate the same proposition.</p><p><b>Completeness:</b> 5=no important omissions; 4=minor non-core omissions; 3=some important omissions; 2=most important facts omitted; 1=almost no useful facts. <b>Faithfulness:</b> 5=no alteration/addition; 4=minor non-core issue; 3=one clear important issue; 2=multiple important issues; 1=severely misleading. <b>Simplicity:</b> 1=much harder, 2=harder, 3=similar, 4=simpler, 5=much simpler; assess vocabulary/structure separately from omitted facts. <b>Readability:</b> 1=very difficult, 2=difficult, 3=adequate, 4=clear, 5=very clear and fluent.</p><p>This is development-only diagnosis, not final test evaluation. Each rater assesses 40 outputs. Browser drafts are saved locally; clearing browser data can remove them. Export your file before changing devices.</p>'}};
function save(){state.name=document.getElementById('name').value;localStorage.setItem(key,JSON.stringify(state));}
function full(r,id){return r&&['completeness','faithfulness','simplicity','readability'].every(k=>Number.isInteger(r[k])&&r[k]>=1&&r[k]<=5)&&r.fact_labels?.length===state.inventory?.facts[items.find(i=>i.item_id===id).source_id]?.length&&r.fact_labels.every(x=>['P','O','A'].includes(x));}
function render(){const t=L[lang],item=items[index];
document.getElementById('guide').innerHTML=t.guide;document.getElementById('inventoryLabel').innerText=t.inventory;document.getElementById('nameLabel').innerText=t.name;document.getElementById('attestText').innerText=t.attest;document.getElementById('export').innerText=t.export;
const completed=items.filter(x=>full(state.ratings[x.item_id],x.item_id)).length;document.getElementById('counter').innerText=` ${ROLE}: ${completed}/${items.length} | ${index+1}/${items.length}`;document.getElementById('progress').max=items.length;document.getElementById('progress').value=completed;
document.getElementById('jump').innerHTML=items.map((x,i)=>`<option value="${i}" ${i===index?'selected':''}>${i+1}. ${x.item_id} ${full(state.ratings[x.item_id],x.item_id)?'✓':''}</option>`).join('');
if(!state.inventory){document.getElementById('item').innerText=t.pending;return;}
document.getElementById('inventoryStatus').innerText=state.inventory.confirmed_by+' | '+state.inventory.facts_sha256.slice(0,12);
const r=state.ratings[item.item_id]||{fact_labels:[]};
const opts=(v)=>'<option value="">--</option>'+[1,2,3,4,5].map(n=>`<option value="${n}" ${v===n?'selected':''}>${n}</option>`).join('');
document.getElementById('item').innerHTML=`<section><h2>${esc(item.item_id)}</h2><h3>${t.source}</h3><p class="source">${esc(item.source)}</p><h3>${t.output}</h3><p class="output">${esc(item.output)}</p><h3>${t.facts}</h3><div class="facts">${state.inventory.facts[item.source_id].map((f,i)=>`<label>${i+1}. ${esc(f)} <select data-fact="${i}"><option value="">--</option>${['P','O','A'].map(v=>`<option ${r.fact_labels[i]===v?'selected':''}>${v}</option>`).join('')}</select></label>`).join('')}</div>${['completeness','faithfulness','simplicity','readability'].map((k,i)=>`<label>${t.scales[i]} <select data-scale="${k}">${opts(r[k])}</select></label>`).join('')}<label>${t.unsupported}<textarea id="unsupported">${esc(r.unsupported||'')}</textarea></label><label>${t.notes}<textarea id="notes">${esc(r.notes||'')}</textarea></label></section>`;
document.getElementById('item').onchange=()=>{const value={item_id:item.item_id,fact_labels:[...document.querySelectorAll('[data-fact]')].map(e=>e.value),unsupported:document.getElementById('unsupported').value,notes:document.getElementById('notes').value};document.querySelectorAll('[data-scale]').forEach(e=>value[e.dataset.scale]=e.value?Number(e.value):null);state.ratings[item.item_id]=value;save();render();};}
document.getElementById('name').value=state.name||'';document.getElementById('name').oninput=save;
document.getElementById('lang').onclick=()=>{lang=lang==='zh'?'en':'zh';render();};
document.getElementById('jump').onchange=e=>{index=Number(e.target.value);render();};
document.getElementById('prev').onclick=()=>{index=Math.max(0,index-1);render();};document.getElementById('next').onclick=()=>{index=Math.min(items.length-1,index+1);render();};
document.getElementById('inventory').onchange=async e=>{const value=JSON.parse(await e.target.files[0].text());
const valid=value.schema===(B.inventory_schema||'dev-facts-v1')&&value.bundle_id===B.bundle_id&&value.content_sha256===B.content_sha256&&value.approved===true&&value.confirmed_by?.trim()&&Object.keys(value.facts).length===B.sources.length&&B.sources.every(s=>Array.isArray(value.facts[s.source_id])&&value.facts[s.source_id].length&&value.facts[s.source_id].every(f=>typeof f==='string'&&f.trim()))&&await hashFacts(value.facts)===value.facts_sha256;
if(!valid){document.getElementById('status').innerText='事实清单与任务不匹配 / Inventory mismatch';return;}
if(Object.keys(state.ratings).length&&state.inventory?.facts_sha256!==value.facts_sha256){document.getElementById('status').innerText='已有评定使用另一份清单，请先导出旧记录并联系负责人，不混用版本。 / Existing ratings use a different inventory.';return;}
state.inventory=value;save();render();};
document.getElementById('export').onclick=()=>{save();const missing=items.filter(i=>!full(state.ratings[i.item_id],i.item_id));
if(!state.name.trim()||!document.getElementById('attest').checked||missing.length){document.getElementById('status').innerText='尚不能导出完整评定：请填写真实姓名、独立完成声明及全部项目。 / Complete name, declaration and all items. '+missing.map(i=>i.item_id).join(', ');return;}
download('rating_'+ROLE+(B.review_round?'_'+B.review_round:'')+'.json',{schema:schema,bundle_id:B.bundle_id,content_sha256:B.content_sha256,role:ROLE,review_round:B.review_round||null,name:state.name.trim(),independent_human:true,facts_confirmed_by:state.inventory.confirmed_by,facts_sha256:state.inventory.facts_sha256,facts:state.inventory.facts,finished_at:new Date().toISOString(),ratings:items.map(i=>state.ratings[i.item_id])});document.getElementById('status').innerText='已生成结果文件。告诉助手“评定完成了”，助手负责归档、导入和汇总。 / Tell the assistant you have finished; it will organize and import the file.';};render();'''.replace('__ROLE__',json.dumps(role))
    if bundle.get('schema')=='formal-human-v1':
        count=len(bundle['items'])
        script=script.replace('该任务是开发集诊断，不是最终测试集结果。每人40条输出',f'本表为正式测试集人工评定，共{count}条输出')
        script=script.replace('This is development-only diagnosis, not final test evaluation. Each rater assesses 40 outputs.',f'This form contains {count} outputs from the formal test audit.')
    return shell(f'独立人工评定 {role} | Independent Human Ratings',bundle,body,script)
