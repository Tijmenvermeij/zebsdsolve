#!/usr/bin/env node
// Individual scan loading and batch source-folder setup. Node22+: node web/tests/scan-folder-browser.mjs
import assert from "node:assert/strict";
import { resolve } from "node:path";
import { openBrowser } from "./browser.mjs";
const { evaluate, navigate, close } = await openBrowser({ name: "Scan folder", seconds: 300 });
try {
  await navigate("/web/app/");



  await evaluate(`
    for(let i=0;i<600&&!window.ze;i++)await new Promise(resolve=>setTimeout(resolve,50));
    if(!window.ze)throw Error('No engine');
    window.pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
    window.waitFor=async predicate=>{for(let i=0;i<2400;i++){if(predicate())return;await pause(50);}throw Error('Timeout: '+document.getElementById('status').textContent);};
    window.require=(ok,message)=>{if(!ok)throw Error(message);};
    require(!document.getElementById('btn-open-folder'),'Folder-first action remains');
    document.getElementById('pat-live').checked=false;document.getElementById('btn-example').click();
    await waitFor(()=>ze.scan.rows===55&&ze.phases.length===1&&document.getElementById('app').dataset.busy==='0');await ze._queue;
    const source=ze.state.files.find(file=>file?.name==='patterns_v2.h5');
    const fs=await navigator.storage.getDirectory(),folder=await fs.getDirectoryHandle('batch-setup-'+Date.now(),{create:true});
    Object.defineProperties(folder,{queryPermission:{value:async()=> 'granted'},requestPermission:{value:async()=> 'granted'}});
    const handles=[];for(const name of ['first.h5','second.h5']){const handle=await folder.getFileHandle(name,{create:true}),stream=await handle.createWritable();await stream.write(source);await stream.close();handles.push(handle);}
    let index=0;window.showOpenFilePicker=async()=>[handles[index++]];
    window.pickerCalls=0;window.showDirectoryPicker=async options=>{require(options.mode==='readwrite','Wrong folder permission');pickerCalls++;return folder;};
    for(let n=1;n<=2;n++){
      const generation=ze._scanGeneration;document.getElementById('btn-open').click();
      await waitFor(()=>ze._scanGeneration>generation&&document.getElementById('app').dataset.busy==='0');await ze._queue;
      ze.configure({bandwidth:16,fit_bandwidth:16,refine_iters:1,roi_x:10,roi_y:10,roi_w:1,roi_h:1});
      document.getElementById('btn-batch-current').click();await waitFor(()=>document.querySelectorAll('#batch-jobs tr').length===n);
    }
    require(pickerCalls===0,'Opening individual scans requested a folder');
    const before={generation:ze._scanGeneration,geometry:JSON.stringify(ze.geometry),roi:JSON.stringify([ze.settings.roi_x,ze.settings.roi_y,ze.settings.roi_w,ze.settings.roi_h])};
    document.getElementById('btn-batch-setup').click();await waitFor(()=>document.getElementById('batch-folder-dialog'));
    require(document.getElementById('btn-batch-setup').disabled,'Setup did not guard picking');
    require([...document.querySelectorAll('#batch-jobs button')].every(button=>button.disabled),'Row actions remained enabled during setup');
    [...document.querySelectorAll('#batch-folder-dialog button')].find(b=>b.textContent==='Cancel').click();
    await waitFor(()=>!document.getElementById('btn-batch-setup').disabled);
    require(ze._scanGeneration===before.generation&&JSON.stringify(ze.geometry)===before.geometry&&JSON.stringify([ze.settings.roi_x,ze.settings.roi_y,ze.settings.roi_w,ze.settings.roi_h])===before.roi,'Cancellation changed scan state');
    document.getElementById('btn-batch-setup').click();await waitFor(()=>document.getElementById('batch-folder-dialog'));
    document.querySelector('#batch-folder-dialog .primary').click();await waitFor(()=>!document.getElementById('batch-folder-dialog')&&!document.getElementById('btn-batch-setup').disabled);
    require(pickerCalls===1,'Shared source folder was not reused: '+pickerCalls);
    require([...document.querySelectorAll('#batch-jobs tr')].every(row=>row.children[1].textContent===folder.name),'Jobs did not receive the source folder');
    require(ze._scanGeneration===before.generation&&JSON.stringify(ze.geometry)===before.geometry&&JSON.stringify([ze.settings.roi_x,ze.settings.roi_y,ze.settings.roi_w,ze.settings.roi_h])===before.roi,'Setup changed scan state');
    document.getElementById('batch-downloads').click();
    require(document.getElementById('btn-batch-setup').disabled&&document.getElementById('btn-batch-folder').disabled,'Downloads did not disable folder actions');
  `);
  console.log('Batch setup browser passed: individual file picker, shared-folder reuse, cancellation and scan/ROI preservation, Downloads controls.');

} finally {
  await close();
}
