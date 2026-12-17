#!/usr/bin/env node
// UP1/UP2 + ANG in the real app: picker, stored IQ, project guards and batch replay.
// Node 22+: node web/tests/up-ang-browser.mjs
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openBrowser, root } from "./browser.mjs";
const fixtures = mkdtempSync(join(tmpdir(), "up-ang-fixtures-"));
function makeUP(name, sixteen=false) {
 const header=Buffer.alloc(16);header.writeUInt32LE(1,0);header.writeUInt32LE(32,4);header.writeUInt32LE(16,8);header.writeUInt32LE(16,12);
 const pixels=Buffer.alloc(6*512*(sixteen?2:1));for(let cell=0;cell<6;cell++)for(let p=0;p<512;p++) {const index=cell*512+p;if(sixteen)pixels.writeUInt16LE(1000+index,index*2);else pixels[index]=10+index;}
 const path=join(fixtures,name);writeFileSync(path,Buffer.concat([header,pixels]));return path;
}
const up1=makeUP("map.up1"),up2=makeUP("map.up2",true),ang=join(fixtures,"map.ang"),bad=join(fixtures,"wrong.ang");
const angHeader="# HEADER: Start\n# VERSION 7\n# x-star 0.43\n# y-star 0.72\n# z-star 0.61\n# CameraElevationAngle 10\n# GRID: SqrGrid\n# XSTEP: 0.025\n# YSTEP: 0.05\n# NCOLS_ODD: 3\n# NCOLS_EVEN: 3\n# NROWS: 2\n";
const points=Array.from({length:6},(_,i)=>`0 0 0 ${(i%3)*.025} ${Math.floor(i/3)*.05} ${(i+1)*10} .8 1 1 .2`).join("\n")+"\n";
writeFileSync(ang,angHeader+points);writeFileSync(bad,angHeader.replace("NROWS: 2","NROWS: 3")+points);
const firstScan=join(fixtures,'first.h5oina'),secondScan=join(fixtures,'second.h5oina');
writeFileSync(firstScan,'');writeFileSync(secondScan,'');
const { sessionId, send, evaluate, navigate, inputFiles, close } = await openBrowser({ name: "UP/ANG", seconds: 300 });
try {
  await navigate("/web/app/");

  await evaluate(`
    for(let i=0;i<600 && !window.ze;i++)await new Promise(r=>setTimeout(r,50));
    if(!window.ze)throw Error('No engine');
    document.getElementById('pat-live').checked=false;
    window.pause=ms=>new Promise(r=>setTimeout(r,ms));
    window.waitFor=async predicate=>{for(let i=0;i<600;i++){if(predicate())return;await pause(50);}throw Error('Timeout: '+document.getElementById('status').textContent);};
    window.require=(ok,message)=>{if(!ok)throw Error(message);};
    window.angPickerCalls=0;
    window.showOpenFilePicker=async()=>{window.angPickerCalls++;throw new DOMException('Use standard input fallback','SecurityError');};
  `);
  await send('Page.setInterceptFileChooserDialog',{enabled:true},sessionId);
  await inputFiles('#file-scan',[up1]);
  await evaluate(`await waitFor(()=>document.querySelector('#scan-info-dialog')?.open);await pause(150);require(angPickerCalls===0,'ANG picker hid prompt automatically');require(document.getElementById('scan-info-title').textContent==='Select the ANG scan file for map.up1','ANG prompt is unclear');`);
  const prompt=await send('Page.captureScreenshot',{format:'png'},sessionId);
  writeFileSync('/tmp/zebsdsolve-up-ang-prompt.png',Buffer.from(prompt.data,'base64'));
  await evaluate(`document.querySelector('#scan-info-dialog .primary').click();await pause(50);require(angPickerCalls===1,'Choose ANG did not open picker');`);
  await inputFiles('#file-scan-info',[ang]);
  await evaluate(`
    await waitFor(()=>document.getElementById('app').dataset.busy==='0' && ze.scan.rows===2 && ze.scan.cols===3);
    require(!document.getElementById('scan-info-dialog'),'Picker did not close');
    const stored=await ze.storedOverview();require(stored.label==='Image quality','Stored map kind');
    require(JSON.stringify(Array.from(stored.values))==='[10,20,30,40,50,60]','IQ changed');
    require(ze.geometry.stepXUm===.025 && ze.geometry.stepYUm===.05,'ANG scan steps missing');
    require(ze.scan.hasPc,'ANG PC was not imported');
    require(ze.geometry.pc.every((v,i)=>Math.abs(v-[.43,.28,.61][i])<1e-12),'EDAX ANG PC convention was wrong on rectangular detector');
    const pcFact=[...document.querySelectorAll('#scan-facts dt')].find(el=>el.textContent==='PC');require(pcFact?.nextElementSibling.textContent.trim().split(/\\s+/).join()==='0.4300,0.2800,0.6100','Imported PC not reported in GUI');
    await waitFor(()=>document.querySelector('#map-kind [data-kind=quality]').textContent.toLowerCase().includes('image quality'));
  `);
  console.error('UP1 + ANG: second chooser, grid, scan steps and stored IQ passed');
  await evaluate(`ze.configure({roi_x:1,roi_y:1,roi_w:1,roi_h:1});`);
  await inputFiles('#file-scan',[up2]);
  await evaluate(`await waitFor(()=>document.querySelector('#scan-info-dialog')?.open);[...document.querySelectorAll('#scan-info-dialog button')].find(b=>b.textContent==='Cancel').click();await pause(50);require(ze.scan.dtype==='uint8' && ze.scan.rows===2,'Cancel replaced scan');require(ze.settings.roi_w===1 && ze.settings.roi_x===1,'Cancel changed prior ROI');`);
  await evaluate(`window.scanBeforeRejectedSelection=ze._scanGeneration;`);
  await inputFiles('#file-scan',[firstScan,secondScan]);
  await evaluate(`await waitFor(()=>document.getElementById('status').textContent.includes('Multiple independent scans'));require(ze._scanGeneration===scanBeforeRejectedSelection,'Multiple scans replaced the open scan');require(ze.settings.roi_x===1 && ze.settings.roi_w===1,'Multiple scans changed the ROI');require(!document.querySelector('#scan-info-dialog'),'Multiple scans opened a companion prompt');`);
  await inputFiles('#file-scan',[bad,up2]);
  await evaluate(`await waitFor(()=>document.getElementById('status').classList.contains('err'));require(!document.querySelector('#scan-info-dialog'),'Already-paired selection prompted');require(ze.settings.roi_w===1,'Rejected scan changed prior ROI');`);
  await inputFiles('#file-scan',[ang,up2]);
  await evaluate(`
    await waitFor(()=>document.getElementById('app').dataset.busy==='0' && ze.scan.dtype==='uint16');
    require(['roi_x','roi_y','roi_w','roi_h'].every(key=>ze.settings[key]===0),'New scan retained previous ROI');
    require(document.getElementById('roi-text').textContent==='region','Full-map ROI controls stale');
    const values=await ze.pattern(5,'stored',true);require(values[0]===3560 && values[511]===4071,'UP2 pattern-to-ANG pixel order changed');
    const stored=await ze.storedOverview();require(stored.values[5]===60,'UP2 stored IQ missing');
  `);
  const savedProject=await evaluate(`
    ze.configure({roi_x:1,roi_y:1,roi_w:1,roi_h:1});
    const makeURL=URL.createObjectURL;let captured;
    URL.createObjectURL=blob=>{captured=blob;return makeURL.call(URL,blob);};
    try { document.getElementById('btn-json').click(); }
    finally { URL.createObjectURL=makeURL; }
    const project=JSON.parse(await captured.text());
    require(project.source_files.length===2 && project.source_files[0].name==='map.up2' && project.source_files[1].name==='map.ang','Saved project lost source pair');
    return project;
  `);
  const projectPath=join(fixtures,'up-project.json');
  writeFileSync(projectPath,JSON.stringify({...savedProject,settings:{...savedProject.settings,bandwidth:42},geometry:{...savedProject.geometry,pc:[.2,.3,.4]}}));
  console.error('UP2 + ANG: cancel, mismatch rejection, reverse selection and pattern order passed');
  // Queue/reload proves the companion is retained with the pattern source.
  await inputFiles('#file-phase',[join(root,'testdata/nickel/Ni_master_20kV.npz')]);
  await evaluate(`await waitFor(()=>document.getElementById('app').dataset.busy==='0' && ze.phases.length===1);document.getElementById('btn-batch-current').click();await waitFor(()=>document.querySelectorAll('#batch-jobs tr').length===1);`);
  await inputFiles('#file-scan',[up1,ang]);
  await evaluate(`
    await waitFor(()=>document.getElementById('app').dataset.busy==='0' && ze.scan.dtype==='uint8');
  `);
  await inputFiles('#file-scan',[projectPath]);
  await evaluate(`await waitFor(()=>document.getElementById('status').textContent.includes('project requires'));require(ze.settings.bandwidth===88,'Wrong project changed settings');require(ze.geometry.pc[0]!==.2,'Wrong project changed geometry');`);
  await inputFiles('#file-scan',[projectPath,join(root,'testdata/nickel/patterns_v2.h5')]);
  await evaluate(`await waitFor(()=>document.getElementById('status').textContent.includes('project requires'));require(ze.scan.dtype==='uint8' && ze.scan.cols===3 && ze.settings.bandwidth===88,'Wrong selected source bypassed project validation');`);
  await evaluate(`
    const row=document.querySelector('#batch-jobs tr');[...row.querySelectorAll('button')].find(b=>b.textContent==='Load').click();
    await waitFor(()=>document.getElementById('app').dataset.busy==='0' && ze.scan.dtype==='uint16');
    require((await ze.storedOverview()).values[0]===10,'Batch replay lost ANG');
    require(ze.settings.roi_x===1 && ze.settings.roi_y===1 && ze.settings.roi_w===1 && ze.settings.roi_h===1,'Batch Load lost saved ROI');
  `);
  const validProjectPath=join(fixtures,'valid-project.json');writeFileSync(validProjectPath,JSON.stringify(savedProject));
  await evaluate(`window.projectGeneration=ze._scanGeneration;ze.configure({roi_x:0,roi_y:0,roi_w:0,roi_h:0});`);
  await inputFiles('#file-scan',[up2,ang,validProjectPath]);
  await evaluate(`await waitFor(()=>ze._scanGeneration>projectGeneration && document.getElementById('app').dataset.busy==='0');require(ze.settings.roi_x===1 && ze.settings.roi_w===1,'Project open lost saved ROI');`);
  const badHintsPath=join(fixtures,'bad-hints-project.json');
  writeFileSync(badHintsPath,JSON.stringify({...savedProject,settings:{...savedProject.settings,bandwidth:42,mask:false,roi_x:1,roi_y:1,roi_w:1,roi_h:1,static_background:'average',dynamic_background:'divide'},opening_hints:{map_rows:3,map_cols:3,pattern_height:0,pattern_width:0}}));
  await evaluate(`window.beforeRejectedOpen={settings:JSON.stringify(ze.settings),geometry:JSON.stringify(ze.geometry),generation:ze._scanGeneration};`);
  await inputFiles('#file-scan',[up2,ang,badHintsPath]);
  await evaluate(`
    await waitFor(()=>document.getElementById('app').dataset.busy==='0' && document.getElementById('status').classList.contains('err'));
    require(JSON.stringify(ze.settings)===beforeRejectedOpen.settings,'Rejected native open changed settings');
    require(JSON.stringify(ze.geometry)===beforeRejectedOpen.geometry,'Rejected native open changed geometry');
    require(ze._scanGeneration===beforeRejectedOpen.generation,'Rejected open changed the scan generation');
    require(ze.scan.dtype==='uint16' && (await ze.storedOverview()).values[5]===60,'Rejected native open replaced source');
    require(document.querySelector('#map-kind [data-kind=quality]').textContent.toLowerCase().includes('image quality'),'Rejected open lost old map');
  `);
  const screenshot=await send('Page.captureScreenshot',{format:'png'},sessionId);
  writeFileSync('/tmp/zebsdsolve-up-ang-map.png',Buffer.from(screenshot.data,'base64'));
  console.log('UP/ANG browser checks passed: prompt, cancel, malformed pair, map/steps/IQ/PC, UP1/UP2 pixel order, project transactions and batch replay.');
} finally {
  await close();
  rmSync(fixtures, { recursive: true, force: true });
}
