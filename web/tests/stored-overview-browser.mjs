#!/usr/bin/env node
// Stored acquisition quality and contrast fallback in the actual app, no npm.
// Node 22+: node web/tests/stored-overview-browser.mjs source.h5oina
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { openBrowser, root } from "./browser.mjs";
const acquisition = process.argv[2] && resolve(process.argv[2]);
assert.ok(acquisition && existsSync(acquisition), "Pass the original P6 Oxford acquisition path");
const { sessionId, send, evaluate, navigate, close } = await openBrowser({ name: "Stored overview", seconds: 180 });
try {
  await navigate("/web/app/");
  console.error("preview: app loaded");
  await evaluate(`
    for(let i=0;i<600 && !window.ze;i++) await new Promise(r=>setTimeout(r,100));
    if(!window.ze) throw new Error('Application did not initialize WebGPU');
    window.previewCalls = {contrast:0,stored:[],maps:[],open:[],patterns:[],patternStarts:[],indexStarts:[]};
    const ze = window.ze, native = ze.x.ze_scan_overview;
    if(typeof native !== 'function') throw new Error('Served WASM lacks ze_scan_overview');
    ze.x.ze_scan_overview = async (...args) => {
      const before = ze.state.io.bytes, n = await native(...args);
      previewCalls.stored.push({query:args[1]===0,n:Number(n),bytes:ze.state.io.bytes-before});return n;
    };
    for (const [name,records] of [['ze_open_scan',previewCalls.open],['ze_pattern',previewCalls.patterns]]) {
      const original=ze.x[name];ze.x[name]=async(...args)=>{
        if(name==='ze_pattern') previewCalls.patternStarts.push({legend:document.getElementById('map-legend').textContent});
        const before=ze.state.io.bytes,value=await original(...args);
        records.push({bytes:ze.state.io.bytes-before,...(name==='ze_pattern'?{stage:args[2]}:{})});return value;
      };
    }
    const indexCells = ze.indexCells.bind(ze);
    ze.indexCells = async (...args) => {
      const record={legend:document.getElementById('map-legend').textContent,bandwidth:args[1]?.bandwidth,completed:false};
      previewCalls.indexStarts.push(record);
      const result=await indexCells(...args);record.completed=true;record.records=result.length/8;return result;
    };
    const stored = ze.storedOverview.bind(ze), contrast = ze.patternStats.bind(ze);
    ze.storedOverview = async (...args) => {
      const result = await stored(...args);
      previewCalls.maps.push(result && {kind:result.kind,label:result.label,length:result.values.length,samples:[result.values[0],result.values[83377],result.values.at(-1)]});
      if(window.holdStored) {window.holdStored=false;await new Promise(r=>window.releaseStored=r);}
      return result;
    };
    ze.patternStats = async (...args) => {
      previewCalls.contrast++;
      const result = await contrast(...args);
      if(window.holdContrast) {window.holdContrast=false;await new Promise(r=>window.releaseContrast=r);}
      return result;
    };
    window.waitPreview = async (predicate) => {for(let i=0;i<300 && !predicate();i++) await new Promise(r=>setTimeout(r,50));if(!predicate())throw new Error('Preview condition timed out');};
  `);
  const pickers = await evaluate(`
    const calls=[],fallback=[];
    const saved=window.showOpenFilePicker;
    for(const kind of ['scan','phase']) document.getElementById('file-'+kind).click=()=>fallback.push(kind);
    window.showOpenFilePicker=async options=>{calls.push(options);throw new DOMException('cancelled','AbortError');};
    const before=document.getElementById('status').textContent;
    for(const id of ['btn-open','btn-phase','btn-open']) {document.getElementById(id).click();await new Promise(r=>setTimeout(r,0));}
    const unchanged=document.getElementById('status').textContent===before;
    window.showOpenFilePicker=undefined;
    document.getElementById('btn-open').click();document.getElementById('btn-phase').click();
    window.showOpenFilePicker=async()=>{throw new DOMException('blocked','SecurityError');};
    document.getElementById('btn-open').click();await new Promise(r=>setTimeout(r,0));
    window.showOpenFilePicker=saved;
    return {calls,fallback,unchanged,background:ze.settings.static_background};
  `);
  assert.deepEqual(pickers.calls.map(c=>c.id),['zebsdsolve-scan','zebsdsolve-master','zebsdsolve-scan']);
  assert.ok(pickers.calls.every(c=>c.multiple),'Both pickers retain multi-file selection');
  assert.equal(pickers.calls[0].types,undefined,'Scan picker remains unrestricted for acquisition side files and projects');
  assert.deepEqual(pickers.calls[1].types[0].accept['application/octet-stream'],['.npz','.h5','.hdf5']);
  assert.deepEqual(pickers.fallback,['scan','phase','scan']);assert.ok(pickers.unchanged,'Cancellation leaves status unchanged');
  assert.equal(pickers.background,'none','Default preprocessing must not average the scan');
  async function openSource(usePicker = false) {
    const { root: documentRoot } = await send("DOM.getDocument", {}, sessionId);
    const { nodeId } = await send("DOM.querySelector", { nodeId:documentRoot.nodeId,selector:'#file-scan'},sessionId);
    await send('DOM.setFileInputFiles',{nodeId,files:[acquisition]},sessionId);
    await evaluate(usePicker ? `
      const files=[...document.getElementById('file-scan').files];
      window.showOpenFilePicker=async options=>{window.sourcePicker=options;return files.map(file=>({getFile:async()=>file}));};
      document.getElementById('btn-open').click();
    ` : `document.getElementById('file-scan').dispatchEvent(new Event('change'));`);
  }
  await evaluate(`window.holdStored=true;`);
  await openSource(true);
  const held = await evaluate(`
    await waitPreview(()=>!!window.releaseStored && document.getElementById('app').dataset.busy==='0');
    // busy's completion redraw and explicit cell selection must both wait.
    document.getElementById('pat-live').dispatchEvent(new Event('change'));
    await new Promise(r=>setTimeout(r,100));
    const result={patterns:previewCalls.patternStarts.length,indexes:previewCalls.indexStarts.length,live:document.getElementById('pat-live').checked};
    releaseStored();return result;
  `);
  assert.deepEqual(held,{patterns:0,indexes:0,live:true},'No preview or on-spot work may precede stored overview delivery');
  console.error("preview: P6 opening, awaiting stored quality");
  const first = await evaluate(`
    await waitPreview(()=>document.getElementById('map-legend').textContent==='Band contrast' && !document.querySelector('#map-kind [data-kind=contrast]').disabled && previewCalls.patterns.length>0);
    await ze._queue;
    const before = ze.stats();await new Promise(r=>setTimeout(r,250));const idle=ze.stats();
    return {calls:previewCalls,initialBytes:before.fileBytes,idleBytes:idle.fileBytes,live:document.getElementById('pat-live').checked,stage:document.getElementById('pat-stage').value};
  `);
  console.error("preview: P6 stored quality loaded",JSON.stringify(first));
  assert.equal(first.calls.contrast,0);assert.equal(first.idleBytes,0);
  assert.ok(first.initialBytes<16*1024*1024,`Opening exceeded bounded metadata traffic: ${first.initialBytes}`);
  assert.ok(first.calls.patterns.length<=2 && first.calls.patterns.every(p=>p.stage===1), "Opening may display the selected filtered pattern only");
  assert.equal(first.live,true);assert.equal(first.stage,'filtered');
  assert.ok(first.calls.patternStarts.every(p=>p.legend==='Band contrast'),'The stored overview must be drawn before the first pattern request');
  const controls = await evaluate(`
    const select=document.querySelector('#map-kind [data-kind=quality]'), button=document.querySelector('#map-kind [data-kind=contrast]');
    const visible=el=>{const r=el.getBoundingClientRect();return !el.hidden && r.width>0 && r.height>0 && r.left>=0 && r.right<=innerWidth && r.top>=0 && r.bottom<=document.getElementById('map-well').getBoundingClientRect().top;};
    return {choices:[select.textContent,button.textContent],visible:visible(select)&&visible(button)};
  `);
  assert.deepEqual(controls.choices,['band contrast','contrast']);assert.ok(controls.visible,'Contrast controls must be visible above the map before calculation');
  assert.equal(first.calls.maps[0].kind,1);assert.equal(first.calls.maps[0].length,415*293);
  assert.equal(first.calls.stored[0].query,true);assert.equal(first.calls.stored[0].bytes,0);
  assert.ok(first.calls.stored[1].bytes>0 && first.calls.stored[1].bytes<=415*293*4+65536);
  // A real master added through the retained input path must still trigger the
  // default on-spot preview. Use the app's bandwidth control to bound the search.
  await evaluate(`
    const control=document.querySelector('.field[data-key="fit_bandwidth"] input');
    control.value='32';control.dispatchEvent(new Event('change'));
    await ze._queue;
    window.phaseIndexBefore=previewCalls.indexStarts.length;
  `);
  const { root: phaseDocument } = await send('DOM.getDocument',{},sessionId);
  const { nodeId: phaseInput } = await send('DOM.querySelector',{nodeId:phaseDocument.nodeId,selector:'#file-phase'},sessionId);
  await send('DOM.setFileInputFiles',{nodeId:phaseInput,files:[resolve(root,'testdata/nickel/Ni_master_20kV.npz')]},sessionId);
  await evaluate(`document.getElementById('file-phase').dispatchEvent(new Event('change'));`);
  const onSpot = await evaluate(`
    await waitPreview(()=>previewCalls.indexStarts.length>phaseIndexBefore);
    await ze._queue;
    await waitPreview(()=>document.getElementById('pat-facts').textContent.includes('on the spot'));
    return {live:document.getElementById('pat-live').checked,phaseCount:ze.phases.length,index:previewCalls.indexStarts[phaseIndexBefore]};
  `);
  assert.equal(onSpot.live,true);assert.equal(onSpot.phaseCount,1);
  assert.equal(onSpot.index.legend,'Band contrast');assert.equal(onSpot.index.bandwidth,32);
  assert.equal(onSpot.index.completed,true);assert.equal(onSpot.index.records,1);
  // An explicitly selected average is calculated on first use and retained for
  // a different filtered cell, rather than reread for every preview.
  const average = await evaluate(`
    const logs=[];const off=ze.onEvent(ev=>{if(ev.kind==='log' && ev.text.startsWith('static background: the average'))logs.push(ev.text);});
    const saved=ze.settings;
    try {
      ze.configure({static_background:'average',static_patterns:16});
      const first=await ze.pattern(0,'filtered'), afterFirst=logs.length;
      const second=await ze.pattern(1,'filtered');
      return {afterFirst,afterSecond:logs.length,sameShape:first.length===second.length,finite:first.every(Number.isFinite)&&second.every(Number.isFinite),logs};
    } finally {off();ze.configure({static_background:'none',static_patterns:saved.static_patterns});}
  `);
  assert.equal(average.afterFirst,1,'The first filtered preview prepares the selected average');
  assert.equal(average.afterSecond,1,'The next filtered cell reuses the average');
  assert.ok(average.sameShape && average.finite);
  console.error('preview: real master on-spot and cached explicit average passed',JSON.stringify({onSpot,average}));
  // Delay a real contrast result, then replace the source. Its callback must not
  // paint the new map or schedule another batch against the new acquisition.
  console.error("preview: checking explicit contrast and source replacement");
  const cancelled = await evaluate(`
    window.holdContrast=true;const picker=document.querySelector('#map-kind [data-kind=contrast]');picker.click();
    await waitPreview(()=>!!window.releaseContrast);
    const started = previewCalls.contrast, selector=document.querySelector('#map-kind [data-kind=quality]');
    const choices=[selector.textContent, picker.textContent];
    selector.click();
    const selected=document.getElementById('map-legend').textContent;
    document.getElementById('btn-example').click();
    await waitPreview(()=>ze.scan.rows===55 && previewCalls.contrast>started && document.querySelector('#map-kind [data-kind=contrast]').dataset.busy==='0');
    const finished = previewCalls.contrast;
    releaseContrast();await new Promise(r=>setTimeout(r,300));
    return {started,finished,after:previewCalls.contrast,choices,selected,source:document.querySelector('#map-kind [aria-pressed=true]').dataset.kind};
  `);
  assert.equal(cancelled.started,1);assert.ok(cancelled.finished>cancelled.started);assert.equal(cancelled.after,cancelled.finished);
  assert.deepEqual(cancelled.choices,['band contrast','contrast']);assert.equal(cancelled.selected,'Band contrast');
  assert.equal(cancelled.source,'contrast');
  console.error("preview: contrast replacement guard passed");
  // A late stored scalar result must also be discarded after a new source opens.
  await evaluate(`window.holdStored=true;window.releaseStored=null;document.getElementById('pat-live').checked=false;`);
  await openSource();
  console.error("preview: checking late stored result and Stop");
  const stale = await evaluate(`
    await waitPreview(()=>!!window.releaseStored && document.getElementById('app').dataset.busy==='0');
    window.holdContrast=true;window.releaseContrast=null;
    document.getElementById('btn-example').click();
    await waitPreview(()=>ze.scan.rows===55 && !!window.releaseContrast);
    releaseStored();await new Promise(r=>setTimeout(r,100));
    const source=document.querySelector('#map-kind [aria-pressed=true]').dataset.kind;
    const before=previewCalls.contrast;document.querySelector('#map-kind [data-kind=contrast]').click();releaseContrast();await new Promise(r=>setTimeout(r,300));
    return {source,before,after:previewCalls.contrast,busy:document.querySelector('#map-kind [data-kind=contrast]').dataset.busy,live:document.getElementById('pat-live').checked};
  `);
  assert.equal(stale.source,'contrast');assert.equal(stale.after,stale.before);assert.equal(stale.busy,'0');
  assert.equal(stale.live,false,'An explicit on-spot opt-out persists across scan changes');
  console.log(JSON.stringify({first,onSpot,average,cancelled,stale}));
  console.log('Stored overview browser checks passed: bounded scalar IO for stored quality, automatic fallback, explicit calculation, source switching, stop and stale callback guards.');
} finally {
  await close();
}
