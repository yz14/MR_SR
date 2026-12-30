// Offline page regressions. Run from the repository root with node --test tests/flow-pages.test.cjs.
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const docs = path.resolve(__dirname, '../docs');
const scripts = [
  'flow/catalog', 'flow/experiment', 'flow/pipeline', 'flow/plans',
  'flow/controls', 'models/IP-001/relay'
].map(file => readFileSync(path.join(docs,file + '.js'), 'utf8'));
const {FlowExperiment: experiment, FlowPlans: plans, InPlaneFlow: flow, RelayView: relay,
  FlowCatalog: catalog, FlowControls: controls} = vm.runInNewContext(
  scripts.join('\n') + '\n;({FlowExperiment, FlowPlans, InPlaneFlow, RelayView, FlowCatalog, FlowControls})',
  {URLSearchParams}
);
const preset = name => experiment.preset(name,plans);
const baseline = preset('baseline');
function view(overrides = {}, initial = baseline) {
  const values = experiment.validate({...initial,...overrides});
  const plan = plans.find(p => p.id === values.model);
  return {
    flow:flow.describe(plan,values),
    model:plan.architecture && relay.describe(plan,values)
  };
}

test('shipped presets use the same rules as local overlays and resolved JSON', async () => {
  for (const [name,source] of Object.entries(catalog)) {
    const file = {name:name + '.json',size:100,text:async () => JSON.stringify(source)};
    const direct = await experiment.importFiles([file],plans);
    assert.equal(JSON.stringify(direct),JSON.stringify(preset(name)));
    assert.equal(view({},direct).flow.plan.id,direct.model);
  }
  const parent = {name:'custom.json', size:100, text:async () => JSON.stringify({
    ...catalog.baseline, model:{name:'adaptive', params:{width:12}},
    scheduler:{name:'StepLR',step_size:2}
  })};
  const child = {name:'variant.json', size:100, text:async () => JSON.stringify({
    extends:'custom.json',model:{params:{depth:7}},scheduler:{name:'none'}
  })};
  const v = await experiment.importFiles([parent,child],plans);
  assert.equal(v.width,12);
  assert.equal(v.depth,7);
  assert.equal(v.scheduler,'none');
  assert.equal(v.model,'adaptive');
  await assert.rejects(experiment.importFiles([child],plans),/config_resolved/);
  assert.throws(() => experiment.project({...catalog.baseline,augmentation:{flop_x:1}},plans),/flop_x/);
  assert.throws(() => view({patch:'17'}),/对齐/);
  assert.throws(() => view({scales:[2,4],swap:true}),/swap_axes/);
  assert.throws(() => view({kernel:4}),/奇数/);
  assert.throws(() => view({pairs:65}),/input_pairs/);
});

test('preserve the exact exclusive FFT edge, recompute for patch projection', () => {
  assert.equal(flow.cutoff(200,2,0.14),6);
  assert.equal(flow.cutoff(258,2),64);
  assert.equal(view().flow.band,'−63～+63');
  assert.match(view().model.projection,/−15～\+15/);
  const {flow:f,model} = view({cutoff:0.75});
  assert.equal(f.band,'−47～+47');
  assert.match(f.lift[1].short,/−47～\+47/);
  assert.match(model.projection,/−11～\+11/);
  assert.equal(model.baseShape,'[N, 1, 64, 64]');
});

test('one shared geometry and cutoff draw for x/y/xy, fixed grid for inference', () => {
  const example = {...preset('input_preview'),height:320,columns:256,scale:'2x4',rotate:1};
  const views = ['x','y','xy'].map(task => view({task},example));
  const {flow:f,model} = views[2];
  assert.ok(views.every(v => v.flow.c === f.c && v.flow.flips.join() === 'true,false,true'));
  assert.ok(f.c >= 0.8 && f.c <= 1);
  assert.notEqual(view({draw:1},example).flow.c,f.c);
  assert.equal(f.hrSize,'256 × 320');
  assert.equal(f.spacing.join(),'0.8,0.5');
  assert.equal(views.map(v => v.flow.lrSize).join(),'256 × 160,64 × 320,64 × 160');
  assert.equal(model.inferInput,'LR 80 × 128');
  assert.equal(model.inferOutput,'SR 320 × 256');
  assert.match(model.inferSummary,/100%/);
  assert.match(f.debugText,/6 对/);
  assert.match(f.degrade.at(-1).summary,/50%/);
  assert.equal(model.network.depth,1);
  assert.equal(model.network.width,4);
});

test('per-case GPU processing, per-batch transfer and CPU k-space stay distinct', () => {
  const v = {...preset('input_preview'),device:'gpu',chunk:3,batch:5,prefetch:true};
  const f = view({},v).flow;
  assert.equal(f.prepDevice,'GPU');
  assert.match(f.transfer,/整例/);
  assert.match(f.readMode,/预读/);
  assert.match(f.degradeNotes.flat().join(),/3 层/);
  assert.match(f.batchNotes.flat().join(),/N ≤ 5/);
  assert.match(view({device:'batch'},v).flow.transfer,/单批/);
  const {flow:k,model} = view({source:'K',patch:'64'},v);
  assert.equal(k.prepDevice,'CPU');
  assert.equal(k.modelDevice,'GPU');
  assert.ok(!k.flips.some(Boolean));
  assert.equal(k.degrade.map(op => op.name).join(),'中心截频,带外置零,逆变换,RSS 合成,校正幅值,高斯加噪');
  assert.match(k.referenceTitle,/合成/);
  assert.match(k.transfer,/单批/);
  assert.doesNotMatch(k.cropText,/辅助/);
  assert.equal(model.aux,false);
  assert.ok(!view({source:'K'}).flow.degrade.some(op => op.name === '带外置零'));
});

test('B skips cutoff, auxiliary and noise switches are independent', () => {
  const b = view({source:'B',range:[0.8,1],noiseP:0}).flow;
  assert.equal(b.degrade.map(s => s.name).join(),'分块平均,降采样');
  assert.equal(b.lift.map(s => s.name).join(),'纵向复制,横向复制');
  assert.equal(b.c,1);
  assert.ok(!b.randomCut);
  assert.equal(view({},preset('no_noise')).flow.noise,false);
  assert.equal(view({},preset('no_auxiliary')).model.aux,false);
  assert.equal(view({height:64,columns:64}).flow.cropText.includes('…'),false);
});

test('network, gate, task graph and optimizer react to real parameters', () => {
  const {model:m,flow:f} = view({model:'adaptive',dualOnly:true},preset('adamw_cosine'));
  assert.equal(m.network.head.k,5);
  assert.equal(m.network.tail.p,2);
  assert.equal(m.network.scaleFactor,0.2);
  assert.equal(m.network.gateLayers[0].k,3);
  assert.equal(m.network.gateLayers[0].output,16);
  assert.equal(m.network.gateLayers[2].k,1);
  assert.equal(m.train.length,1);
  assert.equal(m.total,4);
  assert.equal(view().model.total,6);
  assert.match(m.trainingNote,/CosineAnnealingLR/);
  assert.match(f.update,/AdamW/);
  assert.match(m.inferSummary,/90%/);
});

test('registered plans cover all legacy control combinations with matching input shapes', () => {
  for (const plan of plans) for (const source of ['F','B','K']) for (const task of ['x','y','xy'])
    for (const scale of ['2','4']) for (const patch of ['0','64']) {
      const {flow:f,model} = view({model:plan.id,source,task,scale,patch});
      assert.equal(f.outputShape,f.targetShape);
      assert.ok(f.degrade.length && f.lift.length);
      if (model) {
        assert.equal(f.outputShape,model.baseShape);
        assert.equal(model.calls.length,task === 'xy' ? plan.cornerTerms+2 : 1);
        assert.equal(model.aux,source !== 'K');
      }
    }
});

test('cross-family links retain settings without source paths or preview records', () => {
  const base = experiment.project({...catalog.baseline,
    data:{datasets:['secret-folder'],datasets_root:'D:/secret-root'},
    checkpoint:{resume_from:'sensitive.pt'},model:{name:'direct'},loss:{auxiliary:0}},plans);
  const plan = plans.find(p => p.id === 'ip001');
  const link = controls.url(plan.architecture,plan,
    {...base,model:'ip001',origin:base,key:'local',draw:8,device:'gpu'});
  assert.doesNotMatch(link,/secret|sensitive|preview/);
  const url = new URL(link,'file:///docs/');
  const config = JSON.parse(url.searchParams.get('config'));
  assert.equal(config.model,'ip001');
  assert.equal(config.aux,0);
  assert.equal(JSON.parse(url.searchParams.get('demo')).draw,8);
});
