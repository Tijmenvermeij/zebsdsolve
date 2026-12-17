#!/usr/bin/env node
// Downloads mode in the actual app. Node22+: node web/tests/batch-downloads-browser.mjs [P6.h5oina Ti-master.h5]
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { openBrowser } from "./browser.mjs";
const acquisition=process.argv[2]&&resolve(process.argv[2]),master=process.argv[3]&&resolve(process.argv[3]);
assert.ok(!acquisition||master,"Pass the titanium master after the P6 acquisition");
const downloads=mkdtempSync(join(tmpdir(),"zebsdsolve-downloads-browser-"));
writeFileSync("/tmp/zebsdsolve-downloads-browser-path.txt",downloads);
const { sessionId, send, evaluate, navigate, inputFiles, close } = await openBrowser({ name: "Downloads", seconds: 300 });
try {
  await navigate("/web/app/");



  await send('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:downloads,eventsEnabled:true});
  const waitDownloads=async count=>{for(let i=0;i<1200;i++){const names=readdirSync(downloads);if(names.filter(name=>name.endsWith('.zip')).length>=count&&!names.some(name=>name.endsWith('.crdownload')))return;await new Promise(resolve=>setTimeout(resolve,50));}throw Error('Browser downloads timed out');};
  await evaluate(`
    for(let i=0;i<600&&!window.ze;i++)await new Promise(resolve=>setTimeout(resolve,50));
    if(!window.ze)throw Error('No engine');
    window.pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
    window.waitFor=async predicate=>{for(let i=0;i<2400;i++){if(predicate())return;await pause(50);}throw Error('Timeout: '+document.getElementById('status').textContent);};
    window.require=(ok,message)=>{if(!ok)throw Error(message);};
    // A ZIP owns copied chunks, so a slow reader survives OPFS deletion and URL revocation.
    const {createStoreZip}=await import('/web/app/js/zip-store.js');
    const privateRoot=await navigator.storage.getDirectory(),probe=await privateRoot.getDirectoryHandle('zip-snapshot-probe',{create:true});
    const probeHandle=await probe.getFileHandle('member.bin',{create:true}),probeWriter=await probeHandle.createWritable();
    await probeWriter.write(Uint8Array.from({length:2*1024*1024+17},(_,index)=>index%251));await probeWriter.close();
    const ownedZip=await createStoreZip([{name:'probe/member.bin',blob:await probeHandle.getFile()}]);
    const expectedZip=new Uint8Array(await ownedZip.arrayBuffer()),probeURL=URL.createObjectURL(ownedZip),response=await fetch(probeURL),reader=response.body.getReader();
    await probe.removeEntry('member.bin');URL.revokeObjectURL(probeURL);let offset=0;
    for(;;){const chunk=await reader.read();if(chunk.done)break;require(chunk.value.every((value,index)=>value===expectedZip[offset+index]),'Deleted backing file/revoked URL corrupted opened ZIP stream');offset+=chunk.value.length;await pause(1);}
    require(offset===expectedZip.length,'Opened ZIP stream was truncated');
    require(!document.getElementById('batch-downloads').checked,'Downloads default is on');
    document.getElementById('pat-live').checked=false;document.getElementById('btn-example').click();
    await waitFor(()=>ze.scan.rows===55&&ze.phases.length===1&&document.getElementById('app').dataset.busy==='0');await ze.idle;
    window.exampleSource=ze.state.files.find(file=>file?.name==='patterns_v2.h5');
    for(const [index,bandwidth] of [16,24].entries()){
      ze.configure({method:'spherical',bandwidth,fit_bandwidth:16,refine_iters:1,roi_x:10,roi_y:10,roi_w:1,roi_h:1});document.getElementById('btn-batch-current').click();await waitFor(()=>document.querySelectorAll('#batch-jobs tr').length===index+1);
    }
    document.getElementById('batch-downloads').checked=true;document.getElementById('batch-downloads').dispatchEvent(new Event('change'));
    require([...document.querySelectorAll('#batch-jobs tr')].every(row=>row.children[1].textContent==='Downloads'),'After-queue mode toggle did not apply');
    require(document.getElementById('btn-batch-folder').disabled,'External folder action still enabled');
    window.showDirectoryPicker=async()=>{throw Error('Downloads requested external directory write access');};
    const click=HTMLAnchorElement.prototype.click;window.autoDownloads=0;
    HTMLAnchorElement.prototype.click=function(){if(this.download?.endsWith('.zip')){autoDownloads++;return;}return click.call(this);};
    const Engine=ze.constructor,create=Engine.create;window.restoreCreate=()=>{Engine.create=create;};
    Engine.create=async function(...args){const engine=await create.apply(this,args);let begins=0,held=false;const begin=engine.indexBegin.bind(engine),step=engine.indexStep.bind(engine);
      engine.indexBegin=async(...args)=>{begins++;return begin(...args);};engine.indexStep=async(...args)=>{if(begins===2&&!held){held=true;await new Promise(resolve=>window.releaseSecondStep=resolve);}return step(...args);};return engine;};
    document.getElementById('btn-batch-run').click();await waitFor(()=>document.querySelectorAll('#batch-jobs tr[data-status=complete]').length===1&&!!window.releaseSecondStep);
    window.firstArchiveLink=document.querySelector('a.batch-download');require(!!firstArchiveLink,'Missing manual archive link');
    // A running batch shows the Index tab; its links are on the Batch tab.
    document.getElementById('tab-batch').click();firstArchiveLink.focus();require(document.activeElement===firstArchiveLink,'Manual ZIP link cannot take focus');
    releaseSecondStep();await waitFor(()=>document.querySelectorAll('#batch-jobs tr[data-status=complete]').length===2&&document.getElementById('app').dataset.batchRunning==='0');restoreCreate();
    require(firstArchiveLink.isConnected&&firstArchiveLink===document.querySelector('a.batch-download')&&document.activeElement===firstArchiveLink,'Progress destroyed/focused manual ZIP link');
    require(autoDownloads===2,'Automatic archive dispatch not attempted once per scan');
    require([...document.querySelectorAll('#batch-jobs .batch-status')].every(cell=>cell.textContent==='Download ready'),'UI claims disk saving was confirmed');
    require(!document.getElementById('batch-folder-dialog'),'Unexpected folder permission dialog');
  `);
  assert.equal(readdirSync(downloads).filter(name=>name.endsWith('.zip')).length,0,'Simulated blocked auto-download was not blocked');
  // A trusted Enter activates the focused persistent anchor, bypassing the simulated auto block.
  await send('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',code:'Enter',windowsVirtualKeyCode:13},sessionId);await send('Input.dispatchKeyEvent',{type:'keyUp',key:'Enter',code:'Enter',windowsVirtualKeyCode:13},sessionId);
  await waitDownloads(1);
  async function clickArchive(index){const point=await evaluate(`document.getElementById('tab-batch').click();const element=document.querySelectorAll('a.batch-download')[${index}];element.scrollIntoView({block:'nearest'});const rect=element.getBoundingClientRect();require(rect.width>0&&rect.height>0,'Manual ZIP link is hidden');return {x:rect.x+rect.width/2,y:rect.y+rect.height/2};`);await send('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...point},sessionId);await send('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,...point},sessionId);}
  await clickArchive(1);await waitDownloads(2);
  await evaluate(`
    // Individual file opening and Downloads do not request directory access.
    const fs=await navigator.storage.getDirectory(),directory=await fs.getDirectoryHandle('downloads-source-'+Date.now(),{create:true});
    const input=await directory.getFileHandle('readonly.h5',{create:true}),stream=await input.createWritable();await stream.write(exampleSource);await stream.close();
    window.showDirectoryPicker=async()=>{throw Error('Downloads requested directory access');};
    window.showOpenFilePicker=async()=>[input];
    const generation=ze._scanGeneration;document.getElementById('btn-open').click();await waitFor(()=>ze._scanGeneration>generation&&document.getElementById('app').dataset.busy==='0');
    require(document.getElementById('btn-batch-setup').disabled,'Downloads enabled output setup');
    ze.configure({method:'spherical',bandwidth:16,fit_bandwidth:16,refine_iters:1,roi_x:10,roi_y:10,roi_w:1,roi_h:1});document.getElementById('btn-batch-current').click();await waitFor(()=>document.querySelectorAll('#batch-jobs tr').length===3);
    window.showDirectoryPicker=async()=>{throw Error('Batch tried to upgrade a read-only source grant');};document.getElementById('btn-batch-run').click();await waitFor(()=>document.querySelectorAll('#batch-jobs tr[data-status=complete]').length===3&&document.getElementById('app').dataset.batchRunning==='0');
    require(autoDownloads===3,'Read-only source archive not prepared');
  `);
  await clickArchive(2);await waitDownloads(3);
  if(acquisition){
    await evaluate(`document.querySelector('#phases button').click();await waitFor(()=>ze.phases.length===0&&document.getElementById('app').dataset.busy==='0');`);
    await inputFiles('#file-scan',[acquisition]);
    await evaluate(`await waitFor(()=>ze.scan.rows===415&&document.getElementById('app').dataset.busy==='0');`);
    await inputFiles('#file-phase',[master]);
    const reference=await evaluate(`
      await waitFor(()=>ze.phases.length===1&&document.getElementById('app').dataset.busy==='0');
      ze.configure({method:'spherical',bandwidth:16,fit_bandwidth:16,refine_iters:1,roi_x:165,roi_y:284,roi_w:1,roi_h:1,static_background:'none',dynamic_background:'subtract'});
      ze.frame={axes:[2,-1,3],active:false,crystal:'x_astar_z_c'};
      await ze.index();const bytes=await ze.exportH5oina(),cell=284*293+165;
      const h=await import('/web/app/js/vendor/h5wasm/hdf5_hl.js');await h.ready;h.FS.writeFile('/p6-reference.h5oina',bytes);const out=new h.File('/p6-reference.h5oina','r');
      const group=out.keys().find(key=>out.get(key) instanceof h.Group && out.get(key).keys().includes('EBSD'));
      const euler=Array.from(out.get(group+'/EBSD/Data/Euler').value.slice(cell*3,cell*3+3)),phase=out.get(group+'/EBSD/Data/Phase').value[cell],convention=out.get('zebsdsolve/Convention').value;out.close();h.FS.unlink('/p6-reference.h5oina');
      document.getElementById('btn-batch-current').click();await waitFor(()=>document.querySelectorAll('#batch-jobs tr').length===4);
      document.getElementById('btn-batch-run').click();await waitFor(()=>document.querySelectorAll('#batch-jobs tr[data-status=complete]').length===4&&document.getElementById('app').dataset.batchRunning==='0');
      return {cell,euler,phase,convention};
    `);
    writeFileSync(join(downloads,'p6-reference.json'),JSON.stringify(reference));
    const readyScreen=await send('Page.captureScreenshot',{format:'png'},sessionId);writeFileSync('/tmp/zebsdsolve-downloads-ready.png',Buffer.from(readyScreen.data,'base64'));
    await clickArchive(3);
    // Clear immediately after a real download starts; its immutable ZIP must stay readable.
    await evaluate(`document.getElementById('btn-batch-clear').click();await waitFor(()=>document.querySelectorAll('#batch-jobs tr').length===0);`);
    await waitDownloads(4);
  }
  const screenshot=await send('Page.captureScreenshot',{format:'png'},sessionId);writeFileSync('/tmp/zebsdsolve-downloads-option.png',Buffer.from(screenshot.data,'base64'));
  console.log(JSON.stringify({downloads,archives:readdirSync(downloads).filter(name=>name.endsWith('.zip'))}));
  console.log('Downloads browser passed: default off, after-queue toggle, no external write grants, blocked automatic/manual download, persistent focused links, read-only source folder and real browser ZIP files.');
} finally {
  await close();
}
