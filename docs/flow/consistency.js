// Only compare fields actually recorded by prepare_training() or InputPreview.
// Keep each source distinct. A matching subset cannot identify a run.
const FlowAudit = (() => {
  'use strict';
  const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
  const names = {
    inference:'整例推理',smoothHash:'低频权重摘要',
    model:'模型',width:'主干宽度',depth:'残差块数',kernel:'卷积核边长',residual:'残差缩放',
    datasets:'数据集',modality:'模态',central:'中央切片数',seed:'种子',epochs:'总轮数',
    batch:'每批层数',patch:'裁块边长',aux:'辅助损失权重',dualOnly:'仅训练 xy',lr:'初始学习率',
    family:'退化方式',scale:'固定倍率',scales:'随机倍率列表',swap:'倍率换轴',cutoff:'固定截止比例',
    range:'随机截止区间',noiseP:'加噪概率',noiseMin:'噪声下限',noiseMax:'噪声上限',
    flipX:'左右翻转概率',flipY:'上下翻转概率',rotate:'90° 旋转概率',device:'训练设备',
    policy:'退化设备策略',chunk:'分层退化上限',resume:'续训',warm:'权重初始化',
    pairs:'预览对数上限',epoch:'预览轮次',task:'训练方向',grid:'整图对齐',offset:'裁块起点 (x, y)',
    activeScale:'当前任务倍率',mode:'倍率抽取方式',actualCut:'训练截止比例',noise:'单层噪声比例',
    prep:'实际退化设备',alignment:'裁块对齐',shared:'批内裁块窗口',geometry:'例内几何变换',
    caseGrid:'例内整图网格',caseCut:'例内截止比例',caseSpacing:'例内 spacing',caseScale:'例内倍率'
  };
  const text = value => Array.isArray(value) ? value.join('、') || '无' :
    typeof value === 'boolean' ? (value ? '开启' : '关闭') : value == null ? '未设置' : String(value);
  const namesOnly = values => values.map(s=>s.split(/[\\/]/).at(-1)).sort();
  const join = values => values.join(' × ');
  const row = (key,expected,actual,from) =>
    ({key,label:names[key],expected:text(expected),actual:text(actual),from});
  const deviceMatches = (a,b) => a === b || (a.split(':')[0] === b.split(':')[0] &&
    (!a.includes(':') || !b.includes(':')));

  // Normalize historical omissions exactly as src/experiment.py does when
  // serializing default options. Never keep patient IDs, paths or epoch logs.
  function snapshot(details) {
    const {model:m,train:t,sampling:s} = details;
    if (typeof m?.name !== 'string' || !m.name || !t || t.seed == null || !['F','B'].includes(s?.family) ||
        ![s.sx,s.sy,t.epochs,t.batch_size].every(n=>Number.isSafeInteger(n) && n>0) ||
        !Number.isFinite(t.lr) || t.lr <= 0 || typeof t.dual_only !== 'boolean' ||
        (details.device !== undefined && typeof details.device !== 'string') ||
        [details.datasets,details.modalities].some(a=>a !== undefined &&
          (!Array.isArray(a) || a.some(name=>typeof name !== 'string'))))
      throw Error('training.json 缺少模型、训练参数或采样记录。');
    const op = t.online || {};
    const resumed = details.resumed_epoch;
    if (resumed != null && (!Number.isSafeInteger(resumed) || resumed < 1 || resumed >= t.epochs))
      throw Error('training.json 的续训轮次超出记录中的训练预算。');
    const run = {
      inference:FlowConfig.inference(details.inference),
      smoothHash:details.inference?.smooth ? details.inference.smooth_sha256 : null,
      model:m.name,width:m.width ?? 32,depth:m.depth ?? 4,kernel:m.kernel_size ?? 3,residual:m.residual_scale ?? 0.1,
      seed:String(t.seed),epochs:t.epochs,batch:t.batch_size,patch:t.patch ?? null,lr:t.lr,
      aux:t.auxiliary,dualOnly:t.dual_only,central:t.central,noiseMax:t.noise_max,noiseMin:t.noise_min ?? 0,
      noiseP:t.noise_probability ?? 1,range:t.random_cutoff?.length ? t.random_cutoff : null,
      scales:t.train_scales,swap:t.swap_axes,family:s.family,scale:[s.sx,s.sy],cutoff:s.cutoff ?? 1,
      flipX:op.flip_x ?? 0,flipY:op.flip_y ?? 0,rotate:op.rotate90 ?? 0,
      policy:op.device ?? 'cpu',chunk:op.chunk_slices ?? 8,device:details.device,
      datasets:details.datasets && namesOnly(details.datasets),modality:details.modalities,
      resume:resumed != null,warm:resumed == null ? !!details.parent : undefined
    };
    for (const [key,value] of Object.entries(run)) {
      if (value === undefined) delete run[key];
      else if (!(Array.isArray(value) ? value : [value]).every(x=>x == null ||
        typeof x === 'boolean' || Number.isFinite(x) || typeof x === 'string' &&
          (key === 'modality' || !/[\\/]/.test(x))))
        throw Error('training.json 中的记录格式无效。');
    }
    return {run,resumed};
  }
  function device(v) {
    const type = v.device === 'cpu' ? 'cpu' : 'cuda';
    return v.meta.device?.split(':')[0] === type ? v.meta.device : type;
  }
  function history(v,run=v.meta.run) {
    const m = v.meta;
    if (!run) return [];
    const expected = {...v,seed:m.seed,datasets:v.csv ? [] : namesOnly(m.datasets),modality:[m.modality],
      inference:m.inference ?? [],smoothHash:m.smoothHash ?? null,
      family:v.source === 'B' ? 'B':'F',scale:FlowExperiment.scalePair(v.scale),patch:+v.patch || null,
      device:device(v),policy:v.modelPolicy ? 'model':'cpu',resume:m.resume,warm:m.warm};
    const rows = [];
    for (const [k,actual] of Object.entries(run)) {
      if (k === 'modality' && !m.modality) continue; // no modality filter
      if (k === 'device' && deviceMatches(expected.device,actual)) continue;
      if (expected.family === 'B' && ['cutoff','range'].includes(k)) continue;
      if (!same(expected[k],actual)) rows.push(row(k,expected[k],actual,'training.json'));
    }
    return rows;
  }

  function pair(p,v) {
    const rows = [];
    const conflict = (k,expected,actual) => rows.push(row(k,expected,actual,'预览'));
    const raw = p.source === 'kspace';
    if (p.family !== (v.source === 'B' ? 'B':'F') || v.source === 'K' && !raw)
      conflict('family',v.source,raw ? 'K' : p.family);
    if (v.dualOnly && p.task !== 'xy') conflict('task','xy',p.task);
    if (+v.patch !== (p.crop_xy ? p.input_hw[0] : 0)) conflict('patch',+v.patch || '整图',p.crop_xy ? p.input_hw[0] : '整图');
    const [sx,sy] = FlowGrid.caseScale(v,p);
    const [x,y] = p.scale_xy;
    if (p.scale_mode === 'swapped' && (!v.swap || sx === sy) || (p.scale_mode === 'random') !== !!v.scales.length)
      conflict('mode',v.scales.length ? '随机' : v.swap ? '可换轴' : '固定',p.scale_mode);
    if (v.scales.length && !v.scales.includes(Math.max(x,y))) conflict('scales',v.scales,Math.max(x,y));
    const selected = [p.task.includes('x') ? sx : 1,p.task.includes('y') ? sy : 1];
    if (!same(selected,p.scale_xy)) conflict('activeScale',join(selected),join(p.scale_xy));
    const H = p.lr_hw[0]*y, W = p.lr_hw[1]*x;
    if (W%sx || H%sy) conflict('grid','高宽分别为 ' + join([sy,sx]) + ' 的倍数',join([H,W]));
    if (p.crop_xy) {
      if (p.input_hw[0]%sy || p.input_hw[1]%sx)
        conflict('alignment','高宽分别为 ' + join([sy,sx]) + ' 的倍数',join(p.input_hw));
      if (p.crop_xy[0]%sx || p.crop_xy[1]%sy)
        conflict('offset','x 按 ' + sx + '、y 按 ' + sy + ' 对齐',p.crop_xy);
    }
    if (p.family === 'F' && v.source !== 'B' && (p.random_cutoff !== !!v.range ||
        (v.range ? p.cutoff < v.range[0] || p.cutoff > v.range[1] : p.cutoff !== v.cutoff)))
      conflict('actualCut',v.range ? '随机 ' + v.range.join('～') : '固定 ' + v.cutoff,
        (p.random_cutoff ? '随机 ' : '固定 ') + p.cutoff);
    if (!raw) for (const [key,op] of [['flipX','flip_x'],['flipY','flip_y'],['rotate','rotate90']]) {
      const applied = p.geometry.includes(op);
      if (v[key] === 0 && applied || v[key] === 1 && !applied)
        conflict(key,v[key] ? '100%' : '0%',applied ? '已应用' : '未应用');
    }
    const prep = !raw && v.device === 'gpu' ? device(v) : 'cpu';
    if (!deviceMatches(prep,p.degradation_device)) conflict('prep',prep,p.degradation_device);
    // Relative levels are stored as float32. A zero peak may yield zero sigma
    // even with nonzero noise; compare the sampled coefficient itself.
    const tol = Math.max(v.noiseMax,p.noise_relative)*2e-7;
    if (p.noise_relative > 0 && (!v.noiseP || p.noise_relative < v.noiseMin-tol ||
        p.noise_relative > v.noiseMax+tol) || p.noise_relative === 0 && v.noiseP === 1 && v.noiseMin > 0)
      conflict('noise',!v.noiseP ? '关闭' : v.noiseMin + '～' + v.noiseMax,p.noise_relative);
    return rows;
  }
  function preview(report,v) {
    const rows = [];
    const first = v.meta.resume ? (v.meta.resumed == null ? null : v.meta.resumed + 1) : 1;
    if (first && report.epoch !== first) rows.push(row('epoch',first,report.epoch,'预览'));
    if (report.labels.length > v.pairs) rows.push(row('pairs',v.pairs,report.labels.length,'预览'));
    const groups = new Map(), batches = new Map(), cases = new Map();
    const caseFields = p => ({
      geometry:p.geometry,caseCut:p.cutoff,caseSpacing:p.spacing_xy,
      caseScale:[p.scale_mode,...FlowGrid.caseScale(v,p)],
      caseGrid:[p.lr_hw[0]*p.scale_xy[1],p.lr_hw[1]*p.scale_xy[0]]
    });
    for (const [i,p] of (report.pairs || []).entries()) {
      const issues = pair(p,v);
      const earlier = batches.get(p.step);
      if (earlier && !same(earlier.crop_xy,p.crop_xy))
        issues.push(row('shared',earlier.crop_xy || '整图',p.crop_xy || '整图','预览'));
      if (!earlier) batches.set(p.step,p);
      const previous = cases.get(p.case_number);
      const fields = caseFields(p);
      if (!previous) cases.set(p.case_number,fields);
      else for (const key of Object.keys(fields))
        if (!same(previous[key],fields[key])) issues.push(row(key,previous[key],fields[key],'预览'));
      for (const item of issues) {
        const key = JSON.stringify(item);
        if (!groups.has(key)) groups.set(key,{...item,columns:[]});
        groups.get(key).columns.push(i+1);
      }
    }
    for (const item of groups.values()) {
      item.from = '预览第 ' + item.columns.join('、') + ' 列';
      rows.push(item);
    }
    return rows;
  }
  return {snapshot,history,pair,preview};
})();
