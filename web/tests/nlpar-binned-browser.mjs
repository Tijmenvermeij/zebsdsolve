#!/usr/bin/env node
// Binned NLPAR on large stored patterns: spread-out cells (chance's sample, a fit's) and the
// batches of a run must fit in wasm memory. The scan's file is made up as it is read.
// Node 22+: node web/tests/nlpar-binned-browser.mjs
import assert from "node:assert/strict";
import { join } from "node:path";
import { openBrowser, root } from "./browser.mjs";

const { evaluate, navigate, inputFiles, close } = await openBrowser({ name: "Binned NLPAR", seconds: 600 });
try {
  // plainly, then with the heap past 2 GiB, where the module's pointers are negative numbers
  const runs = [];
  for (const fill of [0, 5]) {
  await navigate("/web/app/");
  await evaluate(`for(let i=0;i<600 && !window.ze;i++)await new Promise(r=>setTimeout(r,50));if(!window.ze)throw Error('No engine');document.getElementById('pat-live').checked=false;`);
  await inputFiles("#file-phase", [join(root, "testdata/nickel/Ni_master_20kV.npz")]);
  const peak = await evaluate(`
    for(let i=0;i<600 && !ze.phases.length;i++)await new Promise(r=>setTimeout(r,50));
    const side=512,rows=80,cols=80;
    const head=new DataView(new ArrayBuffer(16));[1,side,side,16].forEach((v,i)=>head.setUint32(4*i,v,true));
    const kinds=[];
    for(let k=0;k<4;k++){const px=new Uint16Array(side*side);let s=12345+k;
      for(let y=0;y<side;y++)for(let x=0;x<side;x++){s=(s*1103515245+12345)&0x7fffffff;px[y*side+x]=20000+6000*Math.sin((x+2*y+90*k)/23)+(s>>16)%4000;}
      kinds.push(new Uint8Array(px.buffer));}
    // a file made as it is read: a pattern is one of the four
    const pb=side*side*2;
    class Made extends File{
      get size(){return 16+rows*cols*pb;}
      slice(from,to=this.size){
        to=Math.min(to,this.size);const out=new Uint8Array(to-from);
        for(let at=from;at<to;){
          if(at<16){const n=Math.min(16,to)-at;out.set(new Uint8Array(head.buffer,at,n),at-from);at+=n;continue;}
          const c=Math.floor((at-16)/pb),o=(at-16)%pb,n=Math.min(pb-o,to-at);
          out.set(kinds[(c*7+(c>>3))%4].subarray(o,o+n),at-from);at+=n;
        }
        return {arrayBuffer:async()=>out.buffer};
      }
    }
    for(let k=0;k<${fill};k++)if(!ze.x.ze_alloc(500<<20))throw Error('heap not filled');
    ze.configure({map_rows:rows,map_cols:cols});
    await ze.openScan([new Made([],'big.up2')]);
    ze.configure({binning:4,nlpar:true,fit_bandwidth:32,bandwidth:32,refine_iters:1,fit_grid:8});
    const recs=await ze.indexCells([rows*cols/2],{method:'spherical',bandwidth:32});
    if(!(recs[4]>-1&&Number.isFinite(recs[5])))throw Error('no record: '+recs);
    const spot=ze.mem.byteLength;
    const start=performance.now();await ze.index();const first=ze.results();
    const run=ze.mem.byteLength,R=ze.results();
    return {spot:spot/2**20,run:run/2**20,ms:performance.now()-start,nmi:Array.from(R.nmi)};
  `);
  runs.push(peak);
  }
  const [plain, filled] = runs;
  console.log("wasm memory, MiB:", plain.spot, plain.run, "filled:", filled.run);
  assert.ok(plain.run < 2048, "binned NLPAR took too much wasm memory");
  assert.ok(filled.run > 2048 && plain.nmi.every((v, i) => Math.abs(v - filled.nmi[i]) < 1e-5), "other results past 2 GiB");
} finally { await close(); }
