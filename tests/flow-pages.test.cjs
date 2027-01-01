// Offline page regressions. Run from the repository root with node --test tests/flow-pages.test.cjs.
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function MapStorage() {
  const items = new Map();
  this.setItem = (key,value) => items.set(key,value);
  this.getItem = key => items.get(key) ?? null;
  this.removeItem = key => items.delete(key);
}

const docs = path.resolve(__dirname, '../docs');
const scripts = [
  'flow/catalog', 'flow/config', 'flow/grid', 'flow/experiment', 'flow/pipeline', 'flow/plans',
  'flow/controls', 'flow/consistency', 'flow/records', 'flow/summary', 'models/IP-001/relay'
].map(file => readFileSync(path.join(docs,file + '.js'), 'utf8'));
const {FlowExperiment: experiment, FlowPlans: plans, InPlaneFlow: flow, RelayView: relay,
  FlowCatalog: catalog, FlowControls: controls, FlowGrid: grid, FlowConfig: config, FlowRecords: records,
  FlowSummary: summary, FlowAudit: audit} = vm.runInNewContext(
  scripts.join('\n') + '\n;({FlowExperiment, FlowPlans, InPlaneFlow, RelayView, FlowCatalog, FlowControls, FlowGrid, FlowConfig, FlowRecords, FlowSummary, FlowAudit})',
  {URLSearchParams,URL,sessionStorage:new MapStorage(),crypto:{randomUUID:()=>'token'}}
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

test('B14 switches are validated and audited without exposing the head location', async () => {
  const name = 'b14.json';
  const text = readFileSync(path.join(docs,'../configs/IP-001',name),'utf8');
  const v = await experiment.importFiles([{name,size:text.length,text:async()=>text}],plans);
  const opts = JSON.parse(text).inference;
  assert.equal(v.source,'K');
  assert.equal(v.meta.inference.length,5);
  assert.equal(v.meta.smoothHash,opts.smooth_sha256);
  assert.doesNotMatch(JSON.stringify(v.meta),/s2000\.pt/);
  assert.throws(()=>config.complete({...catalog.baseline,inference:{d100:true}}),/D100/);
  assert.throws(()=>config.complete({...catalog.baseline,inference:{b6_5:true}}),/smooth/);
  const snapshot = audit.snapshot({...trainingDetails(),inference:opts});
  assert.doesNotMatch(JSON.stringify(snapshot),/s2000\.pt/);
  const {inference,smoothHash} = snapshot.run;
  assert.equal(audit.history(v,{inference,smoothHash}).length,0);
  assert.equal(audit.history(v,{inference:[]})[0].key,'inference');
  assert.equal(audit.history(v,{smoothHash:'a'.repeat(64)})[0].key,'smoothHash');
});

test('shipped presets use the same rules as local overlays and resolved JSON', async () => {
  for (const [name,source] of Object.entries(catalog)) {
    const file = {name:name + '.json',size:100,text:async () => JSON.stringify(source)};
    const direct = await experiment.importFiles([file],plans);
    const expected = preset(name);
    assert.ok(direct.meta.source);
    assert.deepEqual({...direct.meta,source:null},{...expected.meta,source:null});
    assert.deepEqual({...direct,meta:null},{...expected,meta:null});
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

test('debug sections accept the training overlay and reject unusable outputs', async () => {
  const name = 'training_debug.json';
  const raw = readFileSync(path.join(docs,'../configs/smoke',name),'utf8');
  const v = await experiment.importFiles([{name,size:raw.length,text:async()=>raw}],plans);
  assert.equal(v.pairs,6);
  assert.equal(v.epochs,3);
  const check = options => config.complete({...catalog.baseline,debug:{prediction_preview:{enabled:true,...options}}});
  assert.throws(()=>check({train_samples:0,val_samples:0}),/样本/);
  assert.throws(()=>check({save_png:false,save_html:false}),/PNG/);
  assert.throws(()=>check({interval_epochs:0}),/interval_epochs/);
  assert.equal(check({val_samples:0}).debug.prediction_preview.fixed_samples,true);
  assert.throws(()=>config.complete({...catalog.baseline,debug:{model_probes:{samples:0}}}),/samples/);
});

test('do not project an overfit-only experiment as a validation workflow', async () => {
  const name = 'overfit.json';
  const raw = readFileSync(path.join(docs,'../configs/smoke',name),'utf8');
  await assert.rejects(experiment.importFiles([{name,size:raw.length,text:async()=>raw}],plans),/overfit\/summary/);
});

test('standard diagnostics overlay keeps the baseline model and training geometry', async () => {
  const name = 'standard.json';
  const raw = readFileSync(path.join(docs,'../configs/IP-001',name),'utf8');
  const v = await experiment.importFiles([{name,size:raw.length,text:async()=>raw}],plans);
  for (const key of ['model','width','depth','scale','patch','batch','epochs'])
    assert.equal(v[key],baseline[key]);
  assert.throws(()=>config.complete({...catalog.baseline,debug:{train_eval:{patients:0}}}),/patients/);
  assert.throws(()=>config.complete({...catalog.baseline,debug:{evaluation:{baseline:1}}}),/baseline/);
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

test('invalid matrices never silently resize, explicit alignment covers every training draw and validation', () => {
  const v = {...baseline,height:255,columns:257};
  assert.throws(() => experiment.validate(v),/255 × 257/);
  assert.equal(v.height,255);
  assert.equal(v.columns,257);
  assert.deepEqual({...grid.suggest(v)},{height:256,columns:258});
  assert.throws(() => view({patch:'512'}),/超出/);
  assert.throws(() => view({patch:'0',height:10}),/SSIM/);
  const rot = {...baseline,scale:'2x4',rotate:0.5,columns:258};
  assert.throws(() => view(rot),/旋转/);
  assert.equal(grid.suggest(rot).columns,260);
  assert.equal(view({...rot,source:'K'}).flow.lrSize,'64 × 129');
  assert.throws(() => view({...rot,rotate:0,swap:true}),/宽度/);
  assert.throws(() => view({scale:'4',scales:[2],height:258}),/验证/);
  assert.throws(() => view({scale:'3',patch:'0',height:255,columns:255,model:'haar'}),/Haar/);
  const v2 = {...v,patch:'0',scales:[3,4]};
  assert.deepEqual({...grid.suggest(v2)},{height:264,columns:264});
  assert.equal(view({...v2,...grid.suggest(v2)}).flow.hrSize,'264 × 264');
});

test('training axis and random scale differ from fixed dual validation and selectable inference', () => {
  const v = {task:'x',scale:'2x4',scales:[2,4],range:[0.75,0.9]};
  const {flow:f,model:m} = view(v);
  assert.match(f.taskLabel,/×[24] \/ ×1$/);
  assert.match(f.evaluation,/双轴 ×2 \/ ×4/);
  assert.equal(f.degrade[0].kind,'沿用本例参数');
  assert.equal(f.degrade[1].kind,'沿用本例倍率');
  assert.equal(f.liftKind,'沿用本例参数');
  assert.equal(m.inferInput,'LR 64 × 128');
  assert.match(m.inferCalls,/Rθ × 4/);
  assert.equal(m.calls.length,1);
  const y = view({...v,inferAxis:'y'}).model;
  assert.equal(y.inferInput,'LR 64 × 256');
  assert.match(y.inferCalls,/Rθ × 1/);
  assert.match(y.inferNote,/验证仍用双轴/);
  assert.match(view({...v,source:'B'}).flow.liftKind,/本例倍率/);
  assert.throws(() => view({inferAxis:'z'}));
});

test('same rejection cases as ExperimentConfig, including explicit null, scheduler and initialization', () => {
  for (const bad of [
    {model:{name:'ip001',init_checkpoint:'old.pt'}},
    {model:{name:'adaptive',init_checkpoint:'old.pt'},checkpoint:{resume_from:'other.pt'}},
    {scheduler:{name:'CosineAnnealingLR'}}, {optimizer:{name:'SGD',nesterov:true}},
    {data:{datasets:['IXI','ixi']}}, {runtime:{mixed_precision:'fp32'}},
    {training:{batch_size:null}}, {augmentation:{noise_probability:null}},
    {degradation:{random_scales:null}}, {model:{params:{depth:null}}},
    {training:{tasks:['xy','y','x']}}, {training:{unknown_key:true}},
    {optimizer:{lr:0.001},scheduler:{name:'CosineAnnealingLR',t_max:5,eta_min:0.01}},
    {optimizer:{name:'Adam',momentum:0.5}}, {experiment:{name:'COM1',group:'test'}}
  ]) assert.throws(() => experiment.project({...catalog.baseline,...bad},plans),JSON.stringify(bad));
  assert.throws(() => config.parse('{"x":1,"\\u0078":2}'),/重复/);
  const v = experiment.project({experiment:{name:'test',group:'test'},data:{manifest:'demo.csv'}},plans);
  assert.equal(v.noiseMax,0);
  assert.equal(v.meta.seed,'28');
  assert.equal(v.meta.csvRoot,'data/raw');
  assert.equal(v.meta.optimizer.betas.join(), '0.9,0.999');
  assert.equal(v.meta.best,true);
  assert.equal(v.meta.last,true);
});

test('PyTorch parameter counts include each bias, shared weights once, and the optional gate', () => {
  for (const model of ['ip001','adaptive','xy','yx']) {
    for (const [width,depth,kernel,expected,withGate] of
      [[32,4,3,75745,76354],[4,1,3,517,670],[12,7,5,52381,52838]]) {
      const m = view({model,width,depth,kernel,task:'x'}).model;
      const count = relay.parameters(m.network,model === 'adaptive');
      assert.equal(count.shared,BigInt(expected));
      assert.equal(count.total,BigInt(model === 'adaptive' ? withGate : expected));
      assert.ok(m.parameterLabel.includes(count.total.toLocaleString('en-US')));
    }
  }
});

test('loss terms and full image / patch grids follow forward, including raw and single-path variants', () => {
  const m = view().model;
  assert.equal(m.grids.map(([,size]) => size).join(),'256 × 256,256 × 256,64 × 64,256 × 256');
  assert.match(m.grids[2][2],/−15/);
  assert.match(m.grids[3][2],/−63.*同窗/);
  assert.match(m.equations[2][1],/L\(c₁\).*L\(c₂\).*\/ 4/);
  assert.match(m.equations[3][1],/\/ 3/);
  for (const model of ['xy','yx']) {
    const single = view({model,dualOnly:true}).model;
    assert.match(single.equations[0][1],model === 'xy' ? /c₁.*\/ 3/ : /c₂.*\/ 3/);
    assert.equal(single.equations[1][1],'Lxy');
  }
  for (const v of [{source:'K'},{aux:0}]) {
    const noAux = view(v).model;
    assert.equal(noAux.grids[3][1],'关闭');
    assert.ok(noAux.equations.slice(0,3).every(([,loss]) => loss === 'Lrec'));
  }
});

const sample = {
  case_number:1, slice:7, step:2, task:'x', source:'image', family:'F', geometry:['flip_x','rotate90'],
  spacing_xy:[0.85,0.42], scale_xy:[2,1], scale_mode:'fixed', random_cutoff:true, cutoff:0.875,
  noise_relative:0.0012, noise_sigma:0.024, normalization:20.0051, lr_hw:[320,128], input_hw:[64,64],
  crop_xy:[12,24], degradation_device:'cpu'
};
const report = {epoch:1,seen:9,final:true,pairs:[sample]};
const file = (name,data) => ({name,size:100,text:async () => typeof data === 'string' ? data : JSON.stringify(data)});

test('real slice replay supersedes illustrative geometry, direction, spacing, noise and crop', () => {
  const p = records.readRecords(JSON.stringify(report)).pairs[0];
  const {flow:f,model:m} = view({record:p});
  assert.equal(f.axis,'x');
  assert.equal(f.hrSize,'320 × 256');
  assert.equal(f.sourceShape,'[S, 1, 256, 320]');
  assert.equal(f.band,'−55～+55');
  assert.equal(f.spacing.join(),'0.85,0.42');
  assert.match(f.cropText,/y = 24.*x = 12/);
  assert.match(f.normalization,/20.0051.*第 2 批/);
  assert.match(f.degrade.at(-1).summary,/0.024/);
  assert.equal(m.calls.length,1);
  assert.equal(m.inferInput,'LR 128 × 128');
  assert.equal(m.randomized,false);
  assert.ok(!records.compatible(p,baseline));
  assert.ok(records.compatible(p,{...baseline,flipX:1,rotate:0.5,range:[0.8,1]}));
  for (const changes of [{crop_xy:[1,3]},{crop_xy:null},{task:'xy'},{spacing_xy:[0,1]},
    {source:'kspace'},{geometry:['rotate90','flip_x']},{normalization:0}])
    assert.throws(() => records.validate({...sample,...changes}));
});

test('Windows reports and JSON must agree per column, progress and epoch', async () => {
  const png = '<img alt="test" src="data:image/png;base64,iVBORw0KGgoA">';
  const html = [
    '训练输入核对 · 第 1 轮 本轮抽样完成 已看过 9 对',
    '<th><strong>x · ×2 / ×1 · 固定倍率</strong>例 1 · 层 7',
    '  <p>左右翻转 · 逆时针 90°<br>F · 随机截止 87.50%<br>加噪 σ 0.120% × LR 峰值<br>裁块 x=12, y=24 · 64 × 64</p>',
    '  <small>归一化 s = 20.005 · cpu</small></th>',
    png,png,png,'<script>throw new Error()</script><img src="https://invalid/">'
  ].join('\r\n');
  const loaded = await records.load([file('input_preview.html',html),file('input_preview.json',report),
    file('config_resolved.json',catalog.baseline)],plans);
  assert.equal(loaded.report.labels.length,1);
  assert.equal(loaded.report.images.length,3);
  assert.equal(loaded.config.meta.source,'运行时配置');
  const settings = {...baseline,flipX:1,rotate:0.5,range:[0.8,1],pairs:3};
  assert.ok(records.fitsReport(loaded.report,settings));
  assert.ok(!records.fitsReport(loaded.report,{...settings,pairs:0}));
  const resumed = {...settings,meta:{...settings.meta,resume:true,resumed:3}};
  assert.ok(!records.fitsReport(loaded.report,resumed));
  assert.ok(records.fitsReport({...loaded.report,epoch:4},resumed));
  for (const bad of ['第 1 轮','已看过 9 对','层 7','87.50','0.120','x=12','20.005','左右翻转']) {
    assert.throws(() => records.combine(report,records.readReport(html.replace(bad,'不一致'))));
  }
  assert.throws(() => records.readReport('<script>throw 1</script>'));
  const experimentFile = file('input_preview.json',catalog.input_preview);
  assert.equal((await records.load([experimentFile],plans)).config.name,'input_preview');
});

test('joint load checks run settings and resume epoch, links omit paths, images and identifiers', async () => {
  const cfg = {...catalog.baseline,checkpoint:{resume_from:'private/last.pt'},training:{epochs:6}};
  const history = {model:{name:'ip001',width:32,depth:4},resumed_epoch:3,sampling:{family:'F',sx:2,sy:2},
    train:{seed:28,epochs:6,batch_size:1,lr:0.0001,patch:64,dual_only:false}};
  const load = details => records.load([file('training.json',{details,epochs:[]}),file('config_resolved.json',cfg)],plans);
  const {config:v} = await load(history);
  assert.equal(v.meta.resumed,3);
  await assert.rejects(load({...history,resumed_epoch:6}));
  const mismatch = await load({...history,train:{...history.train,batch_size:99}});
  assert.equal(audit.history(mismatch.config)[0].key,'batch');
  assert.equal(mismatch.config.meta.resumed,undefined);
  const link = {href:'file:///docs/model.html'};
  summary.transfer(link,{...v.meta,root:'private/location',csvRoot:'private/data'},
    {...sample,display_range:[0,1],image:'pixels'});
  assert.doesNotMatch(link.href,/private|pixels|spacing|normalization|case_number/);
  const query = new URL(link.href).searchParams;
  const data = summary.receive(query);
  assert.equal(data.record.step,2);
  assert.equal(data.meta.resumed,3);
  assert.doesNotMatch(JSON.stringify(data),/private|case_number|slice|pixels|display_range/);
  assert.equal(summary.receive(query),null);
});

test('K-space replay uses CPU degradation, block replay omits frequency and both retain the selected device path', () => {
  const raw = {...sample,source:'kspace',geometry:[],random_cutoff:false,cutoff:1};
  const k = view({record:records.validate(raw),device:'gpu'});
  assert.equal(k.flow.source,'K');
  assert.equal(k.flow.prepDevice,'CPU');
  assert.equal(k.flow.modelDevice,'GPU');
  assert.equal(k.model.aux,false);
  assert.match(k.model.grids[0][2],/中心矩形/);
  const block = {...sample,family:'B',random_cutoff:false,cutoff:null,degradation_device:'cuda:0'};
  const b = view({record:records.validate(block),device:'gpu'});
  assert.equal(b.flow.prepDevice,'GPU');
  assert.equal(b.flow.degrade[0].name,'分块平均');
  assert.ok(b.model.grids.every(([,size,band]) => size && band.includes('块均值')));
  assert.match(b.flow.evaluation,/截止 100%/); // the current experiment still validates with F
});

test('raw JSON distinguishes strict integer fields from float fields, even in arrays and overlays', async () => {
  for (const [group,raw] of [
    ['training','"batch_size": 1.0'],['degradation','"scale":[2.0,4]'],
    ['scheduler','"name":"StepLR","step_size": 2e0'],['model','"params":{"depth":3.0}'],
    ['preprocessing','"patch_size":64.0'],['debug','"input_pairs":1e1'],
    ['checkpoint','"save_interval":5.0'],['data','"central_slices":3.0']
  ]) {
    const rawFile = '{"extends":"baseline.json","' + group + '":{' + raw + '}}';
    await assert.rejects(experiment.importFiles([file('test.json',rawFile)],plans),new RegExp(group + '.*整数'));
  }
  assert.equal(config.parse('{"training":{"gradient_clip":1e0},"optimizer":{"lr":1e-4}}').optimizer.lr,1e-4);
  assert.equal(config.parse('{"training":{"batch_size":1},"description":"\\\"1.0\\\" { }"}').training.batch_size,1);
  assert.equal(config.parse('{"training":{"batch_size":1.0}}',false).training.batch_size,1);
});

test('mixed_precision true follows device changes while explicit precision remains explicit', () => {
  const make = (device,mixed_precision) => experiment.project({...catalog.baseline,runtime:{device,mixed_precision}},plans);
  const cpu = make('cpu',true);
  assert.equal(cpu.precision,'bf16');
  for (const next of ['gpu','batch']) {
    const gpu = experiment.execution(cpu,next);
    assert.equal(gpu.precision,'fp16');
    assert.equal(gpu.modelPolicy,next === 'gpu');
    assert.equal(experiment.execution(gpu,'cpu').precision,'bf16');
    assert.equal(experiment.execution(make('cpu','bf16'),next).precision,'bf16');
    assert.equal(experiment.execution(make('cpu',false),next).precision,'fp32');
  }
  assert.throws(() => experiment.execution(make('cuda:0','fp16'),'cpu'),/FP16/);
  const explicit = experiment.execution(cpu,'cpu','bf16');
  assert.equal(explicit.autoPrecision,false);
  assert.equal(experiment.execution(explicit,'gpu').precision,'bf16');
});

test('cutoff presentation preserves a one-bin distinction in full and model grids', () => {
  const a = view({cutoff:0.875});
  const b = view({cutoff:0.8750001});
  assert.equal(a.flow.band,'−55～+55');
  assert.equal(b.flow.band,'−56～+56');
  assert.match(a.model.projection,/−13～\+13/);
  assert.match(b.model.projection,/−14～\+14/);
  assert.match(b.model.boundary,/0\.8750001/);
  assert.match(b.flow.cutoffText,/87\.50001%/);
  assert.match(b.model.inferSummary,/87\.50001%/);
  assert.equal(flow.cutoffLabel(0.9),'90%');
  assert.equal(flow.cutoffLabel(1e-8,[[256,2]]),'0.000001%');
  assert.match(view({range:[0.8750001,0.8750001]}).model.projection,/87\.50001%/);
});

test('fixed, swapped and isotropic random case operators constrain both crop axes even for x only', () => {
  const v = {...baseline,scale:'2x4',flipX:1,rotate:1,range:[0.8,1]};
  const bad = {...sample,crop_xy:[4,2]};
  assert.equal(records.validate(bad).task,'x');
  assert.ok(!records.compatible(bad,v));
  assert.equal(audit.pair(bad,v)[0].key,'offset');
  assert.ok(records.compatible({...bad,crop_xy:[4,4]},v));
  assert.equal(grid.caseScale({...v,swap:true,scale:'4x2'},{...bad,scale_mode:'swapped'}).join(),'2,4');
  const swapped = {...bad,scale_mode:'swapped'};
  assert.ok(!records.compatible(swapped,{...v,swap:true,scale:'4x2'}));
  const random = {...bad,scale_mode:'random',scale_xy:[4,1],lr_hw:[320,64]};
  assert.ok(!records.compatible(random,{...v,scales:[2,4]}));
  const f = view({record:sample},v).flow;
  assert.equal(f.caseScale.join(),'2,4');
  assert.match(f.cropNotes.flat().join(),/2, 4.*2, 1.*0, 4, …, 256/);
  assert.match(f.degrade.at(-1).detail,/归一化前.*σ \/ s/);
  assert.match(view({record:sample},v).model.augmentationNote,/归一化前/);
});

function trainingDetails() {
  return {
    train_patients:['private-id'],val_patients:['private-scan'],
    datasets:['IXI'],modalities:['T1'],device:'cpu',
    model:{name:'ip001',width:4,depth:1},sampling:{family:'F',sx:2,sy:2,phase:0},
    train:{seed:28,epochs:1,batch_size:1,lr:0.0001,patch:null,dual_only:false,auxiliary:0.1,
      central:3,noise_max:0.01,train_scales:[],swap_axes:false,noise_probability:0.5,
      random_cutoff:[0.8,1],online:{flip_x:1,flip_y:0,rotate90:0.5,device:'cpu',chunk_slices:8}}
  };
}
test('training audit reports exact expected/recorded differences even when all preview draws are possible', async () => {
  const details = trainingDetails();
  const {config:v} = await records.load([file('training.json',{details,epochs:[]}),
    file('input_preview.json',catalog.input_preview)],plans);
  assert.equal(audit.history(v).length,0);
  assert.doesNotMatch(JSON.stringify(v.meta),/private|patients/);
  const changed = {...v,central:1,noiseP:1,aux:0,range:[0.8,0.999],device:'batch'};
  const diffs = audit.history(changed);
  assert.equal(diffs.map(x=>x.key).sort().join(),'aux,central,device,noiseP,range');
  assert.equal(diffs.find(x=>x.key==='central').expected,'1');
  assert.equal(diffs.find(x=>x.key==='central').actual,'3');
  assert.ok(diffs.every(x=>x.from==='training.json'));
  const altered = {...v,scale:'2x4',scales:[2,4],cutoff:0.9,flipX:0,flipY:1,rotate:0,
    noiseMin:0.002,noiseMax:0.02,modelPolicy:true,chunk:2,dualOnly:true,kernel:5,residual:0.3,
    meta:{...v.meta,datasets:['Other'],modality:'T2'}};
  assert.equal(audit.history(altered).map(x=>x.key).sort().join(),
    'chunk,cutoff,datasets,dualOnly,flipX,flipY,kernel,modality,noiseMax,noiseMin,policy,residual,rotate,scale,scales');
  assert.equal(audit.history({...v,source:'K',meta:{...v.meta,modality:null}}).length,0);
  const link = {href:'file:///docs/flow.html'};
  summary.transfer(link,v.meta,null);
  const next = summary.receive(new URL(link.href).searchParams);
  assert.equal(audit.history({...changed,meta:next.meta}).length,5);
  assert.doesNotMatch(link.href,/IXI|noise|private|T1/);
});

test('missing optional run fields use the serialized defaults, custom runtime paths do not leak', () => {
  const details = trainingDetails();
  for (const k of ['online','noise_min','noise_probability','random_cutoff']) delete details.train[k];
  const v = {...preset('input_preview'),range:null,noiseP:1,rotate:0,flipX:0};
  v.meta = {...v.meta,...audit.snapshot(details)};
  assert.equal(audit.history(v).length,0);
  assert.equal(audit.history({...v,rotate:0.3}).at(0).key,'rotate');
  assert.throws(() => audit.snapshot({train:{}}));
  assert.throws(() => audit.snapshot({...details,train:{...details.train,lr:null}}));
  const {run} = audit.snapshot({...details,model:{name:'ip001'}});
  assert.equal(run.width,32);
  assert.equal(run.depth,4);
  const rendered = view({meta:{...baseline.meta,root:'custom/path'}}).flow;
  assert.match(rendered.setupNotes[0][1],/custom\/path\/数据集名/);
  assert.match(rendered.setupNotes[0][1],/每轮.*打乱/);
  assert.match(rendered.batchNotes.flat().join(),/共享本批切片索引/);
});

test('replay mismatch reports include per-column provenance and batch window checks', () => {
  const data = {...report,labels:['a','b'],pairs:[sample,{...sample,crop_xy:[16,24]}]};
  const v = {...baseline,flipX:1,rotate:1,range:[0.8,1],pairs:2};
  const diffs = audit.preview(data,v);
  assert.equal(diffs.length,1);
  assert.equal(diffs[0].key,'shared');
  assert.match(diffs[0].from,/第 2 列/);
  const off = audit.preview(data,{...v,noiseP:0});
  assert.equal(off.find(x=>x.key==='noise').columns.join(),'1,2');
  assert.equal(view({source:'B'}).model.jointTarget,'双向残差');
  assert.match(view({source:'B'}).model.targetNote,/双向残差/);
  assert.match(view().model.inferNote,/FP32.*--spacing/);
});
