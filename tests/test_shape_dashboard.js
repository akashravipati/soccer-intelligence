// Smoke test the published single-file dashboard with Node and a minimal canvas stub.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const html = fs.readFileSync(process.argv[2] || 'outputs/extended-shape/dashboard.html', 'utf8');
const ids = new Map([...html.matchAll(/ id="([^"]+)"/g)].map(([,id])=>[id,{
  clientWidth:850, clientHeight:220, setAttribute(k,v){this[k]=v},
  getContext(){return new Proxy({}, {get:()=>()=>{}})}
}]));
const get = id => ids.get(id);
get('data').textContent = html.split('type="application/json">')[1].split('</script>')[0];
get('metric').value = 'assigned';
const data = JSON.parse(get('data').textContent);
const context = {document:{getElementById:get},window:{},clearInterval(){},setInterval(fn){context.tick=fn;return 1}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],context);
assert.equal(data.points.flat().length,data.summary.overall.tracked_total);
assert.equal(data.points.length,data.summary.overall.frames);
assert.match(get('frame').textContent,/Frame 1395 /);
assert.match(get('stats').innerHTML,/Frames with a hull/);
get('instant').onclick();
assert.equal(get('instant')['aria-pressed'],true);
get('scrub').oninput({target:{value:0}});
assert.match(get('frame').textContent,/Frame 0 /);
get('play').onclick();context.tick();get('play').onclick();
assert.match(get('frame').textContent,/Frame 1 /);
get('prev').onclick();get('jump').onclick();
assert(data.points[get('scrub').value].some(p=>p[4]==='g'));
for(const [,metric] of html.matchAll(/<option value="([^"]+)"/g)){
  get('metric').value=metric;
  for(const mode of ['instant','smooth']){
    get(mode).onclick();
    get('metric').onchange();
    assert.doesNotMatch(get('values').innerHTML+get('stats').innerHTML,/undefined|NaN|Infinity/);
  }
}
get('scrub').oninput({target:{value:3537}});
get('next').onclick();
assert.equal(get('scrub').value,3537);
assert.match(get('scope').textContent,/56 samples/);
console.log('Dashboard payload, controls, all metrics, both modes and boundaries passed');
