// Exercise the actual HTML handlers using a small DOM and browser API test fixture.
const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const source = fs.readFileSync('scripts/person_annotation.html', 'utf8').split('<script>')[1].split('</script>')[0];
function browser(storage = new Map(), expanded = false) {
  const noop = () => {};
  const elements = new Map();
  const listeners = new Map();
  const make = () => ({textContent:'',style:{},children:[],classList:{toggle:noop},
    replaceChildren(){this.children=[]},append(x){this.children.push(x)},click(){this.onclick?.()},
    setPointerCapture:noop, setAttribute:noop, addEventListener:noop,getBoundingClientRect:()=>({left:0,top:0,width:400,height:200}),
    getContext:()=>new Proxy({}, {get:()=>noop})});
  const pkg = {provenance:{output_size:[400,200]},team_provenance:{},package_id:expanded?'expanded':'pilot',frames:[
    {output_frame:5,frame_key:'5',image:'one.jpg',timestamp_ms:1000,predictions:[{detection_row:2,box:[10,10,40,60],suggested_category:'unknown',role:'player',confidence:.9}]},
    {output_frame:9,frame_key:'9',image:'two.jpg',timestamp_ms:2000,predictions:[]},
    ...(expanded?[{output_frame:15,frame_key:'15',image:'three.jpg',timestamp_ms:3000,predictions:[]}]:[])
  ]};
  const document={getElementById(id){if(!elements.has(id))elements.set(id,make());return elements.get(id)},createElement:make};
  document.getElementById('package').textContent=JSON.stringify(pkg);
  let download;
  const context=vm.createContext({document,window:{devicePixelRatio:1,addEventListener:(name,fn)=>listeners.set(name,fn)},
    ResizeObserver:class{observe(){}},Image:class{set src(s){this.onload?.()}},structuredClone,confirm:()=>true,
    localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
    Blob:class{constructor(parts){this.text=parts.join('')}},URL:{createObjectURL:b=>(download=b.text,'blob:test'),revokeObjectURL:noop},setTimeout:noop});
  vm.runInContext(source,context);
  const key=(key,mods={})=>listeners.get('keydown')({key,target:{matches:()=>false},preventDefault:noop,...mods});
  return {get:id=>document.getElementById(id),run:s=>vm.runInContext(s,context),exported:()=>JSON.parse(download),storage,key};
}
const point=(x,y)=>({clientX:x,clientY:y,button:0,pointerId:1});
test('relabel, draw, move, resize, delete and undo/redo',()=>{
  const b=browser(),c=b.get('canvas');
  c.onpointerdown(point(20,20)); c.onpointerup(point(20,20)); b.get('categories').children[0].click();
  assert.equal(b.run('box().category'),'team_1_player');
  c.onpointerdown(point(20,20)); c.onpointermove(point(30,30)); c.onpointerup(point(30,30));
  assert.equal(b.run('box().box[0]'),20);
  c.onpointerdown(point(50,70)); c.onpointermove(point(60,80)); c.onpointerup(point(60,80));
  assert.equal(b.run('box().box[2]'),60);
  b.get('draw').click(); c.onpointerdown(point(90,90)); c.onpointermove(point(110,130)); c.onpointerup(point(110,130));
  assert.equal(b.run('frame().annotations.length'),2); assert.equal(b.run('box().source_detection_row'),null);
  b.get('delete').click(); assert.equal(b.run('frame().annotations.length'),1);
  b.get('undo').click(); assert.equal(b.run('frame().annotations.length'),2);
  b.get('redo').click(); assert.equal(b.run('frame().annotations.length'),1);
  b.get('visibility').click(); assert.equal(b.run('showBoxes'),false);
  b.get('plus').click(); assert(b.run('view.scale > view.fit')); b.get('pan').click();
  const x=b.run('view.x');c.onpointerdown(point(100,100));c.onpointermove(point(120,100));c.onpointerup(point(120,100));assert.equal(b.run('view.x'),x+20);
});
test('complete, autosave, export, import to expanded package and reject mismatches',async()=>{
  const b=browser();b.get('complete').click();b.get('next').click();b.get('exportBtn').click();
  const saved=b.exported();assert.equal(saved.frames[0].complete,true);assert.equal(saved.frames[1].complete,false);
  assert.equal(browser(b.storage).run('frame().complete'),true);
  const bigger=browser(new Map(),true),input=bigger.get('importFile');input.files=[{text:async()=>JSON.stringify(saved)}];await input.onchange();
  assert.equal(bigger.run('state.frames.length'),3);assert.equal(bigger.run('frame().complete'),true);
  const bad=structuredClone(saved);bad.frames[0].frame_key='mismatch';input.files=[{text:async()=>JSON.stringify(bad)}];await input.onchange();
  assert.match(bigger.get('status').textContent,/Import rejected/);assert.equal(bigger.run('frame().complete'),true);
});

test('bulk shortcuts preserve existing autosave and undo each operation in one step',()=>{
  const old=browser();old.get('exportBtn').click();const saved=old.exported();
  saved.frames[0].annotations.push(
    {id:'manual-1',source_detection_row:null,category:'referee',box:[70,10,90,60]},
    {id:'manual-2',source_detection_row:null,category:'team_1_goalkeeper',box:[150,10,170,60]});
  saved.frames.forEach(f=>f.complete=true);
  const storage=new Map([['soccer-person-annotations:pilot',JSON.stringify(saved)]]);
  const b=browser(storage),c=b.get('canvas');
  const click=(x,y,shiftKey=false)=>{const e={...point(x,y),shiftKey};c.onpointerdown(e);c.onpointerup(e)};
  click(20,30);click(80,30,true);
  assert.equal(b.get('selection').children[0].textContent,'2 selected');
  click(20,30,true);assert.equal(b.run('selected.size'),1);
  click(80,30,true);assert.equal(b.run('selected.size'),0);
  b.get('plus').click();
  const at=(x,y)=>({...point(b.run('view.x')+x*b.run('view.scale'),b.run('view.y')+y*b.run('view.scale')),shiftKey:true});
  c.onpointerdown(at(5,5));c.onpointermove(at(100,70));c.onpointerup(at(100,70));
  assert.equal(b.run('selected.size'),2);
  assert.equal(storage.get('soccer-person-annotations:pilot'),JSON.stringify(saved));
  b.key('2');
  assert.equal(b.run('frame().annotations.map(a=>a.category).join()'),'team_2_player,team_2_player,team_1_goalkeeper');
  assert.equal(b.run('frame().complete'),false);
  b.key('z',{metaKey:true});
  assert.equal(b.run('frame().annotations.map(a=>a.category).join()'),'unknown,referee,team_1_goalkeeper');
  assert.equal(b.run('frame().complete'),true);
  c.onpointerdown(at(5,5));c.onpointerup(at(100,70));b.key('Delete');
  assert.equal(b.run('frame().annotations.length'),1);
  b.get('undo').click();assert.equal(b.run('frame().annotations.length'),3);
  assert.equal(b.run('frame().complete'),true);
  b.get('redo').click();
  const reopened=browser(storage);
  assert.equal(reopened.run('frame().annotations.length'),1);
  assert.equal(reopened.run('state.frames[1].complete'),true);
  reopened.get('exportBtn').click();assert.equal('selected' in reopened.exported().frames[0],false);
  b.get('undo').click();b.get('fit').click();
  click(20,30,true);click(80,30,true);b.key('Escape');assert.equal(b.run('selected.size'),0);
  click(20,30,true);click(80,30,true);click(160,30);assert.equal(b.run('box().id'),'manual-2');
});
