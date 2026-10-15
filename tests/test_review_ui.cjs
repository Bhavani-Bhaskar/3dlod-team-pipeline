// Test review application logic without a browser or network connection.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const script = fs.readFileSync(path.join(__dirname, '../auto_labeling/review.html'), 'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
class Element {
  constructor() { this.options=[]; this.value=''; this.textContent=''; this.handlers={}; }
  set id(value) { elements.set(value,this); }
  addEventListener(event,fn) { this.handlers[event]=fn; }
  append() {}
  replaceChildren(...children) { this.options=children; }
  getBoundingClientRect() { return {width:1000,height:700,left:0,top:0}; }
  getContext() { return {fillRect(){},beginPath(){},moveTo(){},lineTo(){},stroke(){},fillText(){}}; }
}
const elements=new Map();
const el=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id)};
const proposal={frame:'000000',source_index:0,sensor_frame:'laser_link',pose_available:true,review_complete:false,
  stats:{ground_plane:[0,0,1,2]},objects:[{id:'box-0000',center:[4,1,-1],dimensions:[2,1,1.5],yaw:0,class:'unknown',status:'pending',flags:[],num_points:100,quality:.8}]};
let saved=null;
const clone=x=>JSON.parse(JSON.stringify(x));
const sandbox={document:{getElementById:el,createElement:()=>new Element()},
  window:{addEventListener(){}},Option:function(text,value){this.textContent=text;this.value=value},
  Float32Array,Math,Number,Date,console,confirm:()=>true,
  fetch:async(url,options)=>{
    if(url==='/api/manifest')return {json:async()=>({source:'/test.mcap',config:{classes:['Car'],calibration_confirmed:false},frames:[{frame:'000000'}]})};
    if(url.startsWith('/api/points/'))return {ok:true,arrayBuffer:async()=>new Float32Array([1,2,3]).buffer};
    if(options){saved=JSON.parse(options.body);return {ok:true,json:async()=>({saved:true,review_complete:saved.review_complete})};}
    return {ok:true,json:async()=>clone(saved||proposal)};
  }};
vm.createContext(sandbox);
vm.runInContext(script,sandbox);
const run=s=>vm.runInContext(s,sandbox);
(async()=>{
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(run('record.objects.length'),1);
  assert.equal(el('complete').disabled,true);
  el('accept').onclick();
  assert.equal(run('record.objects[0].status'),'pending','Unknown class must not be accepted');
  el('class').value='Car';el('class').onchange();el('accept').onclick();
  assert.equal(run('record.objects[0].status'),'accepted');
  assert.equal(run('dirty'),true);
  assert.equal(el('complete').disabled,false);
  await run('save(true)');
  assert.equal(saved.review_complete,true);
  assert.equal(saved.objects[0].class,'Car');
  assert.equal(run('dirty'),false);
  el('add').onclick();
  assert.equal(run('record.objects.length'),2);
  assert.equal(run('record.review_complete'),false);
  el('reject').onclick();
  await run('save()');
  assert.equal(saved.objects[1].status,'rejected');
  await run('load(0)');
  assert.equal(run('record.objects.length'),2,'Saved corrections must survive reload');
  run('selected=0;renderEditor()');
  el('field-length').value='-4';el('field-length').handlers.change();
  assert.equal(run('record.objects[0].dimensions[0]'),2,'Negative dimensions must not change the box');
  console.log('Review UI logic: class gate, correction, acceptance, save, add, rejection, reload and dimension validation passed.');
})().catch(error=>{console.error(error);process.exitCode=1});
