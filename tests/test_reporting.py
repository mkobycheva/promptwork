"""Local HTML report joins and 3D UI use invented data only, no model calls."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import pytest
from promptwork.reporting import report_data, summarize, write_turns, sha256_file


def make_run(folder):
    folder.mkdir()
    messages=[{'role':role,'content':content} for role,content in
              [('user','Invented </script><img src=x onerror=alert(1)>'),('assistant','A'),
               ('user','Invented correction'),('assistant','B'),('user','Invented thanks'),('assistant','C')]]
    messages[2]['labels']={'source_label':True}
    record={'conversation_hash':'invented','source':'fixture','language':'English','turns':messages,
            'meta':{'scenario_id':'case','followup_type':'correction'}}
    original=folder/'input.jsonl';original.write_text(json.dumps(record)+'\n')
    selected={k:v for k,v in record.items() if k!='meta'}
    (folder/'selected_dialogues.jsonl').write_text(json.dumps(selected)+'\n')
    manifest={'status':'completed','axes':['information-gain','forward','hindsight'],
              'input':{'path':str(original),'sha256':sha256_file(original)},
              'parameters':{'seed':42},'models':{'language_model':{'snapshot_path':'synthetic-model'}}}
    (folder/'run_manifest.json').write_text(json.dumps(manifest))
    rows=[]
    for user_no,(ig,fw,hs) in enumerate([(2,None,None),(1,.5,-.25),(3,None,.75)],1):
        rows.append({'conversation_id':'invented','source':'fixture','language':'English',
            'msg_index':(user_no-1)*2,'user_turn_no':user_no,'config':'default',
            'information_gain_bits':ig,'forward_bits_per_token':fw,
            'hindsight_bits_per_token':hs,
            'forward_skip_reason':'response_limit' if user_no==3 else 'initial_user_turn' if user_no==1 else None})
    write_turns(folder,rows)
    return messages


def payload(path):
    return json.loads(re.search(r'id="report-data">(.*?)</script>',path.read_text(),re.S).group(1))


def test_report_joins_full_text_metadata_indices_and_partial_sums(tmp_path,capsys):
    run=tmp_path/'run';messages=make_run(run)
    data=report_data(run);g=data['dialogues'][0]
    assert g['messages']==messages and g['meta']['followup_type']=='correction'
    assert g['totals']['information_gain_bits']=={'sum':6.,'n':3,'expected':3}
    assert g['totals']['forward_bits_per_token']=={'sum':.5,'n':1,'expected':2}
    assert g['totals']['hindsight_bits_per_token']=={'sum':.5,'n':2,'expected':2}
    assert set(g['totals'])=={'information_gain_bits','forward_bits_per_token','hindsight_bits_per_token'}
    assert g['rows'][2]['forward_bits_per_token'] is None
    (run/'SUMMARY.md').write_text('Historical summary')
    before=(run/'turns.csv').read_bytes()
    summarize(run)
    html=(run/'report.html').read_text()
    assert payload(run/'report.html')['runs'][0]['dialogues'][0]['messages']==messages
    assert '</script><img' not in html and r'\u003c/script\u003e' in html
    assert 'id="chart-note"' not in html and 'const corners=' not in html
    assert 'type="checkbox">Show dialogue labels' in html
    assert html.index('id="overview"') < html.index('<h2>Visualization</h2>')
    assert 'innerHTML' not in html and 'fetch(' not in html and '<script src=' not in html
    assert "connect-src 'none'" in html and 'Visualization' in html
    assert (run/'SUMMARY.md').read_text()=='Historical summary' and (run/'turns.csv').read_bytes()==before
    assert messages[0]['content'] not in capsys.readouterr().out


def test_unavailable_text_or_metadata_never_fabricates_values(tmp_path):
    run=tmp_path/'run';make_run(run)
    (run/'input.jsonl').write_text('{}\n')
    result=report_data(run)
    assert result['notices'] and result['dialogues'][0]['meta']=={}
    (run/'selected_dialogues.jsonl').unlink()
    result=report_data(run)
    assert result['dialogues'][0]['messages']==[]
    assert result['dialogues'][0]['totals']['forward_bits_per_token']['n']==1


def test_bad_join_and_duplicate_rows_are_rejected(tmp_path):
    run=tmp_path/'run';make_run(run)
    path=run/'turns.csv';content=path.read_text()
    path.write_text(content+content.splitlines()[1]+'\n')
    with pytest.raises(ValueError,match='Duplicate'):report_data(run)
    path.write_text(content.replace(',2,2,default,',',1,2,default,'))
    with pytest.raises(ValueError,match='user message'):report_data(run)


def test_report_filters_configs_without_pooling_and_all_missing_stays_none(tmp_path):
    run=tmp_path/'run';make_run(run)
    import csv
    with (run/'turns.csv').open() as stream:rows=list(csv.DictReader(stream))
    alt=[{**r,'config':'alternative','forward_bits_per_token':None} for r in rows]
    write_turns(run,[*rows,*alt])
    groups=report_data(run)['dialogues']
    assert len(groups)==2
    assert groups[0]['totals']['information_gain_bits']['sum']==groups[1]['totals']['information_gain_bits']['sum']==6
    assert groups[1]['totals']['forward_bits_per_token']['sum'] is None


def test_report_3d_navigation_and_text_rendering_without_network(tmp_path):
    node=shutil.which('node')
    if node is None:pytest.skip('Optional Node runtime unavailable')
    run=tmp_path/'run';make_run(run);summarize(run)
    data=payload(run/'report.html')
    data['runs'][0]['dialogues'][0]['contributions']={'2':True,'4':False}
    second=json.loads(json.dumps(data['runs'][0]['dialogues'][0]));second['id']='invented-two'
    second['totals']['information_gain_bits']['sum']=10.
    second['totals']['forward_bits_per_token']['sum']=-.8
    second['totals']['hindsight_bits_per_token']['sum']=-1.2
    data['runs'][0]['dialogues'].append(second)
    zero=json.loads(json.dumps(second));zero['id']='invented-zero'
    for total in zero['totals'].values():total['sum']=0.
    data['runs'][0]['dialogues'].append(zero)
    script=(run/'report.html').read_text().split('<script>',1)[1].split('</script>',1)[0]
    harness=r'''
const assert=require('node:assert/strict');
const drawn=[];
const context=new Proxy({fillText:(...a)=>drawn.push(a[0])},{get:(o,k)=>k in o?o[k]:(()=>{})});
class Element {
 constructor(tag='div'){this.style={};this.tag=tag;this.children=[];this.value='';this.checked=true;this.listeners={};this.clientWidth=800;this.clientHeight=440;this._text='';}
 set textContent(v){this._text=String(v);this.children=[];}
 get textContent(){return this._text+this.children.map(c=>c.textContent).join(' ');}
 appendChild(c){this.children.push(c);if(this.tag==='select'&&this.children.length===1)this.value=c.value;return c;}
 replaceChildren(){this.children=[];this._text='';if(this.tag==='select')this.value='';}
 getContext(){return context;}
 addEventListener(name,fn){this.listeners[name]=fn;}
 setPointerCapture(){}
 scrollIntoView(){this.scrolled=true;}
 getBoundingClientRect(){return {left:0,top:0};}
}
const elements={};
for(const id of ['run','config','mode'])elements[id]=new Element('select');
for(const id of ['overview','notices','runtime','detail','dialogues','search','plot','chart-note','tooltip','reset','labels','report-data'])elements[id]=new Element();
elements.labels.checked=false;elements['report-data'].textContent=PAYLOAD;
global.document={getElementById:id=>elements[id],createElement:tag=>new Element(tag)};
global.window={devicePixelRatio:1,addEventListener(){}};
'''.replace('PAYLOAD',json.dumps(json.dumps(data)))
    assertions=r'''
assert.equal(state.points.length,3);
assert.equal(state.active.id,'invented');
assert(elements.detail.textContent.includes('Invented </script><img'));
assert(elements.detail.textContent.includes('Source labels'));
for(const value of ['Yes','No','Not annotated'])assert(elements.detail.textContent.includes('Manual contribution: '+value));
assert(elements.detail.textContent.includes('Response exceeds the token limit.'));
assert(!drawn.includes('invented'));
elements.labels.checked=true;elements.labels.onchange();
assert(drawn.includes('invented')&&drawn.includes('invented-two'));
const first=state.points.find(p=>p.g.id==='invented');assert.equal(first.partial,true);assert.equal(first.values[2],0.5);
const negative=state.points.find(p=>p.g.id==='invented-two');
assert.deepEqual(negative.values,[10,-0.8,-1.2]);
assert(drawn.includes('-0.8')&&drawn.includes('-1.2'));
const zero=state.points.find(p=>p.g.id==='invented-zero');
assert.equal(zero.x,state.origin[0]);assert.equal(zero.y,state.origin[1]);assert(drawn.includes('0'));
assert.equal(elements.overview.children.length,2);
assert(!elements.detail.textContent.includes('msg_index'));assert(!elements.detail.textContent.includes('user_turn_no'));
assert(elements.detail.textContent.includes('Forward and Hindsight are not calculated for the initial turns'));
const descendants=el=>[el,...el.children.flatMap(descendants)];
const tables=descendants(elements.detail).filter(el=>el.className==='turn-metrics');
assert.equal(tables.length,3);
assert.equal(tables[0].children[1].children[2].textContent,'—');
assert.equal(tables[1].children[1].children[2].textContent,'-1');
assert(tables[1].children[1].children[2].className.includes('down'));
assert.equal(tables[2].children[1].children[2].textContent,'+2');
assert(tables[2].children[1].children[2].className.includes('up'));
assert(tables[1].children[1].children[1].className.includes('metric-value'));
assert.equal(tables[1].children[2].children[2].textContent,'—');
assert.equal(tables[2].children[3].children[2].textContent,'+1');

canvas.onpointermove({clientX:first.x,clientY:first.y});
assert.equal(elements.tooltip.textContent,'Dialogue ID: invented\nIG = 6\nHindsight = 0.5\nForward = 0.5');
const other=state.points.find(p=>p.g.id==='invented-two');
const event={clientX:other.x,clientY:other.y,pointerId:1};
canvas.onpointerdown(event);canvas.onpointerup(event);assert.equal(state.active.id,'invented-two');assert.equal(elements.detail.scrolled,true);
const yaw=state.yaw;canvas.onpointerdown(event);
canvas.onpointermove({...event,clientX:event.clientX+20,clientY:event.clientY+15});canvas.onpointerup(event);assert.notEqual(state.yaw,yaw);
const zoom=state.zoom;canvas.listeners.wheel({deltaY:-100,preventDefault(){}});assert(state.zoom>zoom);
elements.search.value='no-match';elements.search.oninput();assert.equal(elements.dialogues.children.length,0);
elements.labels.checked=false;drawn.length=0;draw();assert(!drawn.includes('invented'));
console.log('Report UI checks passed');
'''
    result=subprocess.run([node,'-e',harness+script+assertions],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    assert result.stdout.strip()=='Report UI checks passed'


def test_manual_contributions_preserve_false_and_missing_and_validate_join(tmp_path):
    run=tmp_path/'run';make_run(run)
    annotations=tmp_path/'annotations.json'
    saved={'version':1,'task':'user_contribution','records':[
        {'conversation_id':'invented','msg_index':2,'user_turn_no':2,'contribution':True},
        {'conversation_id':'invented','msg_index':4,'user_turn_no':3,'contribution':False}]}
    annotations.write_text(json.dumps(saved))
    before=(run/'turns.csv').read_bytes()
    summarize(run,annotations)
    g=payload(run/'report.html')['runs'][0]['dialogues'][0]
    assert g['contributions']=={'2':True,'4':False} and '0' not in g['contributions']
    assert (run/'turns.csv').read_bytes()==before
    saved['records'][0]['msg_index']=1
    annotations.write_text(json.dumps(saved))
    with pytest.raises(ValueError,match='user message'):summarize(run,annotations)
