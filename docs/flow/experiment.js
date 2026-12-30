// Offline, model-independent view settings. Keep paths and patient data out of links.
const FlowExperiment = (() => {
  'use strict';
  const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
  const requireValue = (ok, message) => { if (!ok) throw new Error(message); };
  const invalid = key => '请检查 ' + key + ' 的值。';
  const scaleKey = ([x,y]) => x === y ? String(x) : x + 'x' + y;
  const scalePair = key => {
    const [x, y = x] = String(key).split('x').map(Number);
    return [x,y];
  };
  const showScale = key => '×' + String(key).replace('x', ' / ×');
  const positive = n => Number.isSafeInteger(n) && n > 0;
  const factor = n => positive(n) && n >= 2;
  const validName = value => typeof value === 'string' && /^[\p{L}\p{N}_][\p{L}\p{N}_.-]{0,63}$/u.test(value);
  const probability = n => Number.isFinite(n) && n >= 0 && n <= 1;
  const schedulerNames = ['none','StepLR','CosineAnnealingLR','ReduceLROnPlateau'];
  const merge = (base, child) => {
    const output = {...base};
    for (const [k,v] of Object.entries(child)) {
      requireValue(!['__proto__','prototype','constructor'].includes(k), '配置包含无效字段。');
      output[k] = isObject(v) && isObject(base[k]) &&
        !(k === 'scheduler' && v.name && v.name !== base[k].name) ? merge(base[k],v) : v;
    }
    return output;
  };

  function validate(v) {
    requireValue(validName(v.name), invalid('experiment.name'));
    for (const key of ['flipX','flipY','rotate','noiseP','cutoff'])
      requireValue(probability(v[key]), invalid(key));
    requireValue(v.cutoff > 0, invalid('frequency_cutoff'));
    requireValue(v.range === null || (Array.isArray(v.range) && v.range.length === 2 &&
      v.range.every(c => probability(c) && c > 0) && v.range[0] <= v.range[1]), invalid('random_cutoff'));
    for (const key of ['noiseMin','noiseMax','aux','residual','lr'])
      requireValue(Number.isFinite(v[key]) && v[key] >= 0, invalid(key));
    requireValue(v.lr > 0 && (v.clip === null || (Number.isFinite(v.clip) && v.clip > 0)), invalid('lr / gradient_clip'));
    requireValue(v.noiseMin <= v.noiseMax, '噪声下限不能超过上限。');
    for (const key of ['chunk','batch','epochs','depth','width','kernel','height','columns'])
      requireValue(positive(v[key]), invalid(key));
    requireValue(v.kernel % 2 === 1, '卷积核边长需为正奇数。');
    requireValue(v.central === null || positive(v.central), invalid('central_slices'));
    requireValue(Number.isInteger(v.pairs) && v.pairs >= 0 && v.pairs <= 64, invalid('input_pairs'));
    requireValue(['cpu','batch','gpu'].includes(v.device) && ['fp32','fp16','bf16'].includes(v.precision)
      && !(v.device === 'cpu' && v.precision === 'fp16'), invalid('设备与精度'));
    requireValue(['Adam','AdamW','SGD'].includes(v.optimizer) && schedulerNames.includes(v.scheduler), invalid('优化器或调度器'));
    for (const key of ['prefetch','dualOnly','swap','csv','modelPolicy'])
      requireValue(typeof v[key] === 'boolean', invalid(key));
    requireValue(['F','B','K'].includes(v.source) && ['x','y','xy'].includes(v.task), invalid('任务'));
    requireValue(!v.dualOnly || v.task === 'xy', '当前配置只训练 xy。');
    requireValue(typeof v.scale === 'string' && /^\d+(x\d+)?$/.test(v.scale) &&
      scalePair(v.scale).every(factor), invalid('scale'));
    requireValue(Array.isArray(v.scales) && v.scales.every(factor) &&
      !(v.scales.length && v.swap), invalid('random_scales / swap_axes'));
    requireValue(typeof v.patch === 'string' && /^(0|[1-9]\d*)$/.test(v.patch) && Number.isSafeInteger(+v.patch), invalid('patch_size'));
    requireValue(Number.isSafeInteger(v.draw) && v.draw >= 0, invalid('示例编号'));
    const patch = +v.patch;
    const scales = v.scales.length ? v.scales : scalePair(v.scale);
    requireValue(!patch || scales.every(s => patch % s === 0), '裁块边长必须与所有训练倍率对齐。');
    requireValue(!patch || v.model !== 'haar' || patch % 2 === 0, 'Haar 要求偶数边长。');
    return v;
  }

  // Catch misspelled settings instead of silently drawing their defaults.
  // The full training validator (including paths and optimizer specifics) remains in Python.
  function checkKeys(input, template, prefix = '') {
    requireValue(isObject(input), invalid(prefix));
    for (const [key,value] of Object.entries(input)) {
      if (!prefix && ['$schema','extends'].includes(key)) continue;
      requireValue(Object.hasOwn(template,key), '未知配置项 ' + prefix + key);
      if (!isObject(template[key])) continue;
      if (key === 'scheduler') requireValue(isObject(value), invalid(key));
      else checkKeys(value,template[key],prefix + key + '.');
    }
  }

  function project(cfg, available) {
    requireValue(isObject(cfg) && isObject(cfg.experiment) && isObject(cfg.data),
      '请选择完整实验 JSON、config_resolved.json 或单层继承配置。');
    checkKeys(cfg,FlowCatalog.baseline);
    const {data, runtime:r={}, model:m={}, training:t={}, degradation:d={}, preprocessing:p={},
      augmentation:a={}, loss={}, optimizer={}, scheduler={}, debug={}} = cfg;
    const name = cfg.experiment.name;
    const model = m.name ?? 'ip001';
    requireValue(validName(cfg.experiment.group), invalid('experiment.group'));
    requireValue(available.some(plan => plan.id === model), '此页未注册该模型。请在训练流程页载入对应方案。');
    const csv = Boolean(data.manifest);
    requireValue((Array.isArray(data.datasets) && !!data.datasets.length) !== csv, '请选择数据集或 CSV 清单。');
    const {width=32, depth=4, kernel_size:kernel=3, residual_scale:residual=0.1} = m.params ?? {};
    const {device='cpu', mixed_precision:amp=false} = r;
    const policy = p.degradation_device ?? 'cpu';
    requireValue(['cpu','model'].includes(policy) && typeof device === 'string' &&
      /^(cpu|cuda)(:\d+)?$/.test(device), '当前图示支持 CPU 和 CUDA 设备。');
    const cuda = device.startsWith('cuda');
    const {family='F', scale=[2,2], frequency_cutoff:c='auto'} = d;
    requireValue(['F','B'].includes(family) && (family !== 'B' || (c === 'auto' && !d.random_cutoff)),
      'B 使用分块平均，不能指定截止比例。');
    requireValue(Array.isArray(scale) && scale.length === 2 && scale.every(factor), invalid('scale'));
    requireValue(p.patch_size == null || positive(p.patch_size), invalid('patch_size'));
    const tasks = t.tasks ?? ['x','y','xy'];
    requireValue(Array.isArray(tasks) && ['["xy"]','["x","y","xy"]'].includes(JSON.stringify(tasks)), invalid('training.tasks'));
    return validate({
      name, model, width, depth, kernel, residual, csv, central:data.central_slices ?? null,
      prefetch:data.prefetch ?? false, batch:t.batch_size ?? 1, epochs:t.epochs ?? 1,
      device: cuda ? (policy === 'model' ? 'gpu' : 'batch') : 'cpu', modelPolicy:policy === 'model',
      precision:amp === true ? (cuda ? 'fp16' : 'bf16') : amp === false ? 'fp32' : amp,
      chunk:p.chunk_slices ?? 8, source:family, scale:scaleKey(scale), scales:d.random_scales ?? [],
      swap:d.swap_axes ?? false, cutoff:c === 'auto' ? 1 : c, range:d.random_cutoff ?? null,
      patch:String(p.patch_size ?? 0), task:'xy', dualOnly:tasks.length === 1,
      flipX:a.flip_x_probability ?? 0, flipY:a.flip_y_probability ?? 0, rotate:a.rotate90_probability ?? 0,
      noiseP:a.noise_probability ?? 1, noiseMin:a.noise_min ?? 0, noiseMax:a.noise_max ?? (csv ? 0 : 0.01),
      aux:loss.auxiliary ?? 0.1, optimizer:optimizer.name ?? 'Adam', lr:optimizer.lr ?? 0.0001,
      scheduler:scheduler.name ?? 'none', clip:t.gradient_clip ?? null, pairs:debug.input_pairs ?? 0,
      height:256, columns:256, draw:0
    });
  }

  function resolve(child, parent) {
    if (!Object.hasOwn(child,'extends')) return child;
    requireValue(typeof child.extends === 'string' && child.extends.trim(), invalid('extends'));
    if (!parent && /^(\.\/|\.\.\/IP-001\/)?baseline\.json$/i.test(child.extends.replaceAll('\\','/'))) parent = FlowCatalog.baseline;
    requireValue(isObject(parent) && !Object.hasOwn(parent,'extends'), '请同时选择子配置与完整父配置，或直接载入 config_resolved.json。');
    return merge(parent, child);
  }

  function preset(key, available) {
    return project(resolve(FlowCatalog[key]), available);
  }

  async function importFiles(files, available) {
    requireValue(files.length && files.length <= 2, '请选一份配置，或同时选择一份子配置及其父配置。');
    const entries = await Promise.all(Array.from(files, async file => {
      requireValue(file.size <= 2e6, '配置文件过大。');
      let config;
      try { config = JSON.parse((await file.text()).replace(/^\uFEFF/,'')); }
      catch { throw Error('无法解析 JSON，请检查文件格式与编码。'); }
      requireValue(isObject(config), '配置必须为 JSON 对象。');
      return {file, config};
    }));
    const child = entries.find(item => item.config.extends) || entries[0];
    const parent = entries.find(item => item !== child);
    if (parent) requireValue(child.config.extends && [String(child.config.extends).split(/[\\/]/).pop(),
      'config_base.json'].includes(parent.file.name), '所选文件不构成一组父子配置。');
    return project(resolve(child.config, parent?.config), available);
  }

  // Only use a private illustrative draw, never claim to replay a training RNG.
  function sample(v) {
    let z = (v.draw + 1) * 98765;
    const random = () => {
      z = (Math.imul(z, 1664525) + 1013904223) >>> 0;
      return z / 4294967296;
    };
    const raw = v.source === 'K';
    const flips = [v.flipX,v.flipY,v.rotate].map(p => !raw && random() < p);
    const [baseX,baseY] = scalePair(v.scale);
    const swapped = v.swap && baseX !== baseY && random() < 0.5;
    const picked = v.scales[Math.floor(random() * v.scales.length)];
    const x = picked || (swapped ? baseY : baseX);
    const y = picked || (swapped ? baseX : baseY);
    const vary = v.source !== 'B' && v.range;
    const c = vary ? v.range[0] + (v.range[1] - v.range[0]) * random() : v.cutoff;
    // The config does not contain an image matrix. Round the example up only
    // when necessary to support a new imported scale or patch.
    const align = (n, ratio) => {
      const step = v.model === 'haar' && ratio % 2 ? ratio * 2 : ratio;
      return step * Math.ceil(Math.max(n, +v.patch) / step);
    };
    const H = align(flips[2] ? v.columns : v.height, y);
    const W = align(flips[2] ? v.height : v.columns, x);
    const variableScale = new Set(v.scales).size > 1 || (v.swap && baseX !== baseY);
    const variableRotation = !raw && [v.flipX,v.flipY,v.rotate].some(p => p > 0 && p < 1);
    return {flips, swapped, x, y, H, W, baseX, baseY, cutoff:v.source === 'B' ? 1 : c,
      randomized:variableScale || variableRotation || !!(vary && vary[0] < vary[1])};
  }

  return {validate, project, resolve, preset, importFiles, scaleKey, scalePair, showScale, sample};
})();
