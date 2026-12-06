#!/usr/bin/env node
// Example-specific background settings in the actual app, no npm.
// Node 22+: node web/tests/example-background-browser.mjs
import assert from "node:assert/strict";
import { openBrowser } from "./browser.mjs";

const { evaluate, navigate, close } = await openBrowser({ name: "Example background", seconds: 180 });
try {
  await navigate("/web/app/");

  await evaluate(`for(let i=0;i<600 && !window.ze;i++) await new Promise(r=>setTimeout(r,50));if(!window.ze)throw new Error('No engine');await ze._queue;`);
  const result = await evaluate(`
    const pause = ms => new Promise(r => setTimeout(r, ms));
    const wait = async predicate => { for (let i=0; i<2400; i++) { if (predicate()) return; await pause(50); } throw Error('timed out: '+document.querySelector('#status').textContent); };
    const bg = () => [ze.settings.static_background, ze.settings.dynamic_background];
    const check = (actual, expected, context) => { if (JSON.stringify(actual)!==JSON.stringify(expected)) throw Error(context+': '+JSON.stringify(actual)); };
    const clickExample = async () => { document.querySelector('#btn-example').click(); await wait(() => document.querySelector('#app').dataset.busy === '1'); await wait(() => document.querySelector('#app').dataset.busy === '0'); };
    const drop = async files => { const dt = new DataTransfer(); files.forEach(f => dt.items.add(f)); window.dispatchEvent(new DragEvent('drop', {dataTransfer: dt})); await pause(100); await wait(() => document.querySelector('#app').dataset.busy !== '1'); };
    const scan = new File([await (await fetch('./presets/nickel/patterns_v2.h5')).blob()], 'other.h5');
    ze.configure({static_background:'average', dynamic_background:'divide'});
    await clickExample(); check(bg(), ['file','subtract'], 'example');
    const selects = [...document.querySelectorAll('label.field')];
    const value = name => selects.find(e => e.querySelector('span')?.textContent === name)?.querySelector('select')?.value;
    check([value('static background'), value('dynamic background')], ['file','subtract'], 'controls');
    const result = await ze.indexCells([0], {method:'spherical', bandwidth:8});
    if (!result || !result.length) throw Error('indexing returned no result');
    await clickExample(); check(bg(), ['file','subtract'], 'repeat');
    const originalFetch = window.fetch;
    window.fetch = async (...args) => String(args[0]).includes('Ni_master_20kV.npz') ? new Response('', {status:404}) : originalFetch(...args);
    await clickExample(); window.fetch = originalFetch;
    check(bg(), ['file','subtract'], 'failed example fetch');
    ze.configure({static_background:'none', dynamic_background:'none', fit_bandwidth: 16});
    await drop([new File(['invalid'],'bad.h5')]); check(bg(), ['none','none'], 'failed scan');
    await drop([scan]); check(bg(), ['average','divide'], 'restore');
    if (ze.settings.fit_bandwidth !== 16) throw Error('unrelated setting lost');
    await clickExample();
    const project = new File([JSON.stringify({settings:{static_background:'none',dynamic_background:'subtract',sweeps:2,ipf_colors:'hue'}})], 'settings.json');
    await drop([scan, project]); check(bg(), ['none','subtract'], 'project precedence');
    if (!document.querySelector('#sweep-readout').textContent.includes('→')) throw Error('project sweep readout was not refreshed');
    if (ze.settings.ipf_colors !== 'hue') throw Error('project IPF colors were not applied');
    await clickExample();
    await drop([new File([JSON.stringify({settings:{static_background:'file', dynamic_background:'divide'}})],'only.json')]);
    await drop([scan]); check(bg(), ['none','subtract'], 'project only baseline');
    await clickExample();
    ze.configure({toy_rows:1, toy_cols:1, toy_width:16, toy_height:16, toy_grains:1});
    document.querySelector('#btn-toy').click(); await wait(() => document.querySelector('#app').dataset.busy === '1'); await wait(() => document.querySelector('#app').dataset.busy === '0');
    check(bg(), ['none','subtract'], 'toy restore');
    if (!document.querySelector('#scan-meta').textContent.includes('toy scan')) throw Error('toy scan failed');
    return 'example preset, controls, indexing, repeat, failed scan, restore, unrelated settings, project precedence, project-only edits and toy passed';
  `);
  console.log(result);
} finally {
  await close();
}
