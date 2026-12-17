#!/usr/bin/env node
// A refused master in the actual app: the others load and are listed, the reason is shown, and a
// project does not hide it. Also: no setting changes while indexing.
// Node 22+: node web/tests/refused-master-browser.mjs
import assert from "node:assert/strict";
import { openBrowser } from "./browser.mjs";
const { evaluate, navigate, close } = await openBrowser({ name: "Refused master", seconds: 180 });
try {
  await navigate("/web/app/");
  await evaluate(`
    for(let i=0;i<600&&!window.ze;i++)await new Promise(r=>setTimeout(r,50));
    if(!window.ze)throw Error('No engine');
    window.el=id=>document.getElementById(id);
    window.pause=ms=>new Promise(r=>setTimeout(r,ms));
    window.idle=async()=>{await pause(150);for(let i=0;i<1200;i++){if(el('app').dataset.busy==='0')return;await pause(50);}throw Error('Timeout: '+el('status').textContent);};
    window.state=()=>({status:el('status').textContent,error:el('status').classList.contains('err'),listed:document.querySelectorAll('#phases li .nm').length,phases:ze.phases.length});
    window.give=files=>{const t=new DataTransfer();files.forEach(f=>t.items.add(f));el('file-phase').files=t.files;el('file-phase').dispatchEvent(new Event('change'));};
    window.drop=files=>{const t=new DataTransfer();files.forEach(f=>t.items.add(f));window.dispatchEvent(new DragEvent('drop',{dataTransfer:t,bubbles:true,cancelable:true}));};
    window.bad=()=>new File(['not a master pattern'],'bad_master.npz');
    el('pat-live').checked=false;el('btn-example').click();await idle();await ze.idle;
  `);
  const added = await evaluate(`
    const gan=new File([await(await fetch('/testdata/gan/GaN_master_20kV.npz')).blob()],'GaN_master_20kV.npz');
    give([bad(),gan]);await idle();return state();`);
  assert.deepEqual([added.listed, added.phases, added.error], [2, 2, true], "The accepted master must be loaded and listed");
  assert.match(added.status, /^bad_master\.npz: /);

  const project = await evaluate(`
    const json=new File([JSON.stringify({settings:{refine_iters:3}})],'p.json');
    drop([json,bad()]);await idle();return {...state(),iters:ze.settings.refine_iters};`);
  assert.equal(project.iters, 3);
  assert.ok(project.error && /^bad_master\.npz: /.test(project.status), `A project hid the refused master: ${project.status}`);

  const during = await evaluate(`
    const set=(key,value)=>{const e=document.querySelector('.field[data-key='+key+']').querySelector('input,select');e.value=value;e.dispatchEvent(new Event('change'));return e;};
    set('method','spherical');await ze.idle;const input=set('bandwidth','48');set('refine_iters','8');await ze.idle;
    el('btn-index').click();await pause(200);const was=ze.settings.bandwidth;
    const busy=el('app').dataset.busy;input.value='32';input.dispatchEvent(new Event('change'));
    const now=ze.settings.bandwidth,shown=input.value;drop([bad()]);await pause(50);
    const logged=el('log').textContent,still=el('app').dataset.busy;
    el('btn-stop').click();await idle();return {busy,still,was,now,shown,logged,ang:ze.exportText('ang').length};`);
  assert.deepEqual([during.busy, during.still], ["1", "1"], "Indexing must be running");
  assert.equal(during.now, during.was, "A setting changed while indexing");
  assert.equal(+during.shown, during.was);
  assert.match(during.logged, /busy, not opened: bad_master\.npz/);
  assert.ok(during.ang > 100);
  console.log("Refused master browser passed: partial loading, named reason, project status, locked settings and reported drops while indexing.");
} finally {
  await close();
}
