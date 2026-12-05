"""Offline tests for the self-contained viewer; invented data, no real dataset."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

HTML = Path(__file__).resolve().parents[1] / 'examples/review_dialogues.html'


def test_self_contained_and_text_rendering():
    text = HTML.read_text()
    assert "connect-src 'none'" in text
    assert '<script src=' not in text and '<link ' not in text
    assert 'innerHTML' not in text and 'fetch(' not in text
    assert 'text.textContent=turn.content' in text
    assert 'file.slice(offset, offset+chunkSize).arrayBuffer()' in text
    assert 'records:Array.from(records.values())' in text


def test_stream_index_unicode_order_and_restore(tmp_path):
    node = shutil.which('node')
    if node is None:
        pytest.skip('Optional Node runtime absent; viewer itself needs only a browser')
    script = HTML.read_text().split('<script>', 1)[1].split('</script>', 1)[0]
    pure = script.split('// Everything below is UI;', 1)[0]
    code = "const assert = require('node:assert/strict');\n" + pure + r'''
(async()=>{
  const a={conversation_hash:'a',language:'Ukrainian',turns:[
    {role:'user',content:'Вигаданий приклад 🌱'},
    {role:'assistant',content:'A'},
    {role:'user',content:'More'},
    {role:'assistant',content:'B'}]};
  const b={...a,conversation_hash:'b',turns:[
    {role:'user',content:'invented'}, {role:'assistant',content:'same'},
    {role:'assistant',content:'same'}]};
  const text='\uFEFF'+JSON.stringify(a)+'\r\n \r\n'+JSON.stringify(b);
  const file=new File([text],'invented.jsonl');
  let progress=0;
  const {lines,source}=await indexFile(file,n=>{assert(n>=progress);progress=n;},7);
  assert.equal(progress,file.size);
  assert.equal(lines.length,2);
  assert.deepEqual(lines.map(l=>l.line),[1,3]);
  const first=await readDialogue(file,lines[0]);
  assert.equal(first.turns[0].content,a.turns[0].content);
  assert.equal(first.observerEligible,true);
  assert.equal((await readDialogue(file,lines[1])).observerEligible,false);
  const known=await indexFile(new File(['123456789'],'crc.jsonl'));
  assert.equal(known.source.crc32,'cbf43926');
  const empty=await indexFile(new File([' \n\t\r\n'],'empty.jsonl'));
  assert.equal(empty.lines.length,0);
  const repeated=await indexFile(file,()=>{},1);
  assert.deepEqual(repeated,{lines,source});
  const shuffled=makeOrder(100,'random',42);
  assert.equal(new Set(shuffled).size,100);
  assert.deepEqual(shuffled,makeOrder(100,'random',42));
  assert.notDeepEqual(shuffled,makeOrder(100,'random',43));
  assert.deepEqual(makeOrder(3,'file',42),[0,1,2]);
  const record={id:'a',language:'Ukrainian',row_index:0,line_number:1,
    decision:'include',notes:'invented note',updated_at:'2026-11-05T10:00:00Z'};
  const saved={version:1,source,order:{mode:'random',seed:42},position:1,records:[record]};
  assert.equal(validateSession(saved,source,2),saved);
  assert.equal(validateSession(saved,{...source,name:'renamed.jsonl'},2),saved);
  assert.throws(()=>validateSession(saved,{...source,crc32:'00000000'},2));
  assert.throws(()=>validateSession({...saved,records:[record,record]},source,2));
  assert.throws(()=>validateSession({...saved,position:2},source,2));
  assert.throws(()=>validateSession({...saved,records:[{...record,decision:'unknown'}]},source,2));
  const newer={...record,decision:'pending',updated_at:'2026-11-05T11:00:00Z'};
  const merged=mergeRecords(new Map([['a',newer]]),[record]);
  assert.equal(merged.get('a').decision,'pending');
  assert.equal(mergeRecords(new Map([['a',record]]),[newer]).get('a').decision,'pending');
  const broken=new File(['not json\n'],'broken.jsonl');
  const indexed=await indexFile(broken);
  await assert.rejects(()=>readDialogue(broken,indexed.lines[0]),error=>
    error.message.includes('рядку 1') && !error.message.includes('not json'));
  const invalid=new File([JSON.stringify({...a,turns:[{role:'tool',content:'invented'}]})],'invalid.jsonl');
  const invalidIndex=await indexFile(invalid);
  await assert.rejects(()=>readDialogue(invalid,invalidIndex.lines[0]));
  console.log('viewer logic: passed');
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
    path = tmp_path / 'viewer_test.cjs'
    path.write_text(code)
    result = subprocess.run([node, str(path)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'viewer logic: passed'


def test_ui_decisions_exports_and_resume_without_browser_dependencies(tmp_path):
    node = shutil.which('node')
    if node is None:
        pytest.skip('Optional Node runtime absent')
    script = HTML.read_text().split('<script>', 1)[1].split('</script>', 1)[0]
    stub = r'''
const assert=require('node:assert/strict');
class Element {
  constructor(){this.value='';this.disabled=false;this.children=[];this.listeners={};
    this.classList={toggle(){},add(){},remove(){}};this.textContent='';}
  addEventListener(name,handler){this.listeners[name]=handler;}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(){this.children=[];}
  scrollIntoView(){}
  remove(){}
  click(){this.clicked=true;if(this.download)downloads.push({name:this.download,blob:blobs.get(this.href)});}
}
const elements=new Map(),downloads=[],blobs=new Map(),saved=new Map();
const document={getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},
  createElement(){return new Element();},body:new Element()};
const localStorage={setItem(k,v){saved.set(k,v);},getItem(k){return saved.get(k)||null;}};
const URL={createObjectURL(blob){const key='blob:'+blobs.size;blobs.set(key,blob);return key;},revokeObjectURL(){}};
'''
    checks = r'''
(async()=>{
  elements.get('restore').listeners.click();
  assert(elements.get('status').textContent.includes('Спочатку'));
  assert(!elements.get('decisions-file').clicked);
  const dialogue=(id,text)=>({conversation_hash:id,language:'English',turns:[
    {role:'user',content:text},{role:'assistant',content:'invented answer'},
    {role:'user',content:'invented follow-up'},{role:'assistant',content:'second invented answer'}]});
  const a=dialogue('a','invented private message <script>not executed</script> 🌱');
  const b=dialogue('b','another invented message');
  const file=new File([JSON.stringify(a)+'\n'+JSON.stringify(b)],'invented.jsonl');
  const input=elements.get('dataset-file');input.files=[file];
  await input.listeners.change({target:input});
  assert.equal(entries.length,2);assert(current);assert.equal(busy,false);
  mode='file';order=makeOrder(2,mode,42);cursor=0;await show();
  assert.equal(current.id,'a');assert.equal(elements.get('prev').disabled,true);
  assert.equal(elements.get('chat').children[0].children[1].textContent,a.turns[0].content);
  elements.get('notes').value='invented note';elements.get('notes').listeners.input();
  const notedAt=records.get('a').updated_at;
  await elements.get('include').listeners.click();
  assert.equal(current.id,'b');assert.equal(records.get('a').decision,'include');
  assert.equal(records.get('a').notes,'invented note');
  assert(Date.parse(records.get('a').updated_at)>Date.parse(notedAt));
  assert.equal(elements.get('next').disabled,true);
  await elements.get('later').listeners.click();
  elements.get('export').listeners.click();
  const exported=JSON.parse(await downloads[0].blob.text());
  assert.equal(exported.records.length,2);
  assert(!JSON.stringify(exported).includes(a.turns[0].content));
  assert(!JSON.stringify(exported).includes('invented answer'));
  elements.get('hashes').listeners.click();
  assert.equal(await downloads[1].blob.text(),'a\tEnglish\n');
  assert(saved.size>0);
  records=new Map();cursor=0;applySaved(exported);await show();
  assert.equal(current.id,'b');assert.equal(records.get('a').decision,'include');
  cursor=0;await show();elements.get('clear').listeners.click();
  assert.equal(records.get('a').decision,'pending');
  applySaved(exported);assert.equal(records.get('a').decision,'pending');
  const importInput=elements.get('decisions-file');
  elements.get('restore').listeners.click();assert.equal(importInput.clicked,true);
  records=new Map();
  importInput.files=[new File([JSON.stringify(exported)],'decisions.json')];
  await importInput.listeners.change({target:importInput});
  assert.equal(records.get('a').decision,'include');
  assert.equal(current.id,'b');
  assert.equal(importInput.value,'');
  cursor=0;await show();elements.get('clear').listeners.click();
  importInput.files=[new File([JSON.stringify({...exported,source:{...source,crc32:'wrong'}})],'bad.json')];
  await importInput.listeners.change({target:importInput});
  assert(elements.get('status').textContent.includes('іншому файлу'));
  assert.equal(records.get('a').decision,'pending');
  localStorage.setItem=()=>{throw new Error('unavailable');};save();
  assert(elements.get('storage-status').textContent.includes('недоступне'));
  input.files=[new File([JSON.stringify(a)+'\n'+JSON.stringify(a)],'duplicate.jsonl')];
  await input.listeners.change({target:input});
  mode='file';order=makeOrder(2,mode,42);cursor=0;await show();
  await elements.get('include').listeners.click();
  assert.equal(current,null);
  assert.equal(elements.get('include').disabled,true);
  assert(elements.get('status').textContent.includes('Повторений'));
  console.log('viewer UI: passed');
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
    path = tmp_path / 'viewer_ui_test.cjs'
    path.write_text(stub + script + checks)
    result = subprocess.run([node, str(path)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'viewer UI: passed'
