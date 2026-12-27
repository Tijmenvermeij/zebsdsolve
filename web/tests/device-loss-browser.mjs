#!/usr/bin/env node
// Inject real WebGPU loss while indexing; completed CPU results remain exportable.
// Node 22+: node web/tests/device-loss-browser.mjs [active|between]
import assert from "node:assert/strict";
import { openBrowser } from "./browser.mjs";
const mode = process.argv[2] || "active";
assert.ok(["active", "between"].includes(mode));
const { evaluate, navigate, close } = await openBrowser({ name: "Device-loss", seconds: 180 });
try {
  await navigate("/web/app/");
  console.error("device loss: app loaded");
  await evaluate(`
    for(let i=0;i<600 && !window.ze;i++) await new Promise(r=>setTimeout(r,100));
    if(!window.ze) throw Error('No WebGPU engine');
    document.getElementById('pat-live').checked=false;
    window.waitFor=async(p)=>{for(let i=0;i<1200&&!p();i++) await new Promise(r=>setTimeout(r,50));if(!p())throw Error('Condition timed out: '+document.getElementById('status').textContent);};
    document.getElementById('btn-example').click();
    await waitFor(()=>ze.phases.length===1&&document.getElementById('app').dataset.busy==='0');
    await ze.idle;
    ze.configure({method:'spherical',static_background:'none',dynamic_background:'none',bandwidth:8,fit_bandwidth:8,master_smooth:0,refine_iters:1,batch:2,roi_x:0,roi_y:0,roi_w:12,roi_h:8});
    const {FIELDS}=await import('/web/app/js/fields.js');
    const i=FIELDS.indexmore.findIndex(f=>f.key==='batch');
    if(i<0)throw Error('Missing batch field');
    const field=document.querySelectorAll('.fields[data-group="indexmore"] .field')[i].querySelector('input');
    field.value='2';field.dispatchEvent(new Event('change'));
    await ze.idle;
    window.probe={steps:0,nativePatternCalls:0,nativeShapeCalls:0,mappings:0};
    const nativePattern=ze.x.ze_pattern,nativeShape=ze.x.ze_pattern_shape;
    ze.x.ze_pattern=(...args)=>{probe.nativePatternCalls++;return nativePattern(...args);};
    ze.x.ze_pattern_shape=(...args)=>{probe.nativeShapeCalls++;return nativeShape(...args);};
    ze.onEvent(ev=>{if(ev.kind==='deviceLost')probe.atLoss={patterns:probe.nativePatternCalls,shapes:probe.nativeShapeCalls};});
    const create=ze.device.createBuffer.bind(ze.device);
    ze.device.createBuffer=(descriptor)=>{
      const buffer=create(descriptor);
      if(descriptor.usage&GPUBufferUsage.MAP_READ){
        const map=buffer.mapAsync.bind(buffer);
        buffer.mapAsync=(...args)=>{
          probe.mappings++;
          const result=map(...args);
          if(window.killOnMapping){window.killOnMapping=false;ze.device.destroy();window.queuedPreview=ze.pattern(0,'stored').then(()=>{probe.preview='ran';},e=>{probe.preview=e.name;});}
          return result;
        };
      }
      return buffer;
    };
    const step=ze.indexStep.bind(ze);
    ze.indexStep=async()=>{
      if(++probe.steps===3){
        const r=ze.results();window.committed=Object.fromEntries(Object.entries(r).map(([k,v])=>[k,Array.from(v)]));
        if('${mode}'==='active')window.killOnMapping=true;
        else {ze.device.destroy();await ze.device.lost;await Promise.resolve();}
      }
      return step();
    };
    document.getElementById('btn-index').click();
    await waitFor(()=>!!ze.deviceLost&&document.getElementById('app').dataset.busy==='0');
    if(window.queuedPreview)await queuedPreview;
  `);
  console.error(`device loss: ${mode} operation settled`);
  const result=await evaluate(`
    const actual=ze.results();
    const same=Object.entries(committed).every(([key,value])=>value.every((v,i)=>Object.is(v,actual[key][i])));
    const snapshot=ze.exportSnapshot(), ang=ze.exportText('ang');
    const {exportH5}=await import('/web/app/js/hdf5-export.js');
    const bytes=await exportH5(snapshot);
    const h=await import('/web/app/js/vendor/h5wasm/hdf5_hl.js');await h.ready;
    h.FS.writeFile('/after-loss.h5',bytes);const f=new h.File('/after-loss.h5');
    const exported=Array.from(f.get('Scan 1/EBSD/Data/Phase').value).filter(v=>v!==255).length;
    f.close();h.FS.unlink('/after-loss.h5');
    await new Promise(r=>setTimeout(r,250));
    return {same,total:12*8,committed:committed.phase.filter(p=>p>=0).length,retained:actual.phase.filter(p=>p>=0).length,exported,ang:ang.length,h5:bytes.length,
      probe,loss:ze.deviceLost,status:document.getElementById('status').textContent,
      readout:document.getElementById('index-readout').textContent,
      indexDisabled:['btn-index','btn-roi','btn-mask-region'].every(id=>document.getElementById(id).disabled),
      exportEnabled:!document.getElementById('btn-ang').disabled&&!document.getElementById('btn-h5').disabled,
      done:document.getElementById('tab-index').dataset.done,barHidden:document.getElementById('index-progress').hidden};
  `);
  assert.ok(result.same,'Every committed result field must survive loss unchanged');
  // The loss falls between the first committed batches and the end of the region.
  assert.ok(result.committed>0&&result.committed<result.total,`Loss must interrupt a partly indexed region: ${result.committed} of ${result.total}`);
  assert.equal(result.retained,result.committed);assert.equal(result.exported,result.committed);
  assert.ok(result.ang>100&&result.h5>1000&&result.exportEnabled);
  assert.ok(result.indexDisabled&&result.barHidden);assert.notEqual(result.done,'1');
  assert.match(result.status,new RegExp(`GPU device lost.*(?<!\\d)${result.committed} indexed results retained`));
  assert.match(result.readout,new RegExp(`Interrupted.*(?<!\\d)${result.committed} indexed results retained`));
  assert.doesNotMatch(result.status,/pattern_shape/);
  assert.equal(result.probe.nativePatternCalls,result.probe.atLoss.patterns);
  assert.equal(result.probe.nativeShapeCalls,result.probe.atLoss.shapes);
  if(mode==='active')assert.equal(result.probe.preview,'GPUDeviceLost');
  console.log(JSON.stringify(result));
  console.log(`Real WebGPU ${mode} loss: committed results unchanged, CPU H5/ANG export works, no subsequent GPU preview, original failure retained.`);
} finally {
  await close();
}
