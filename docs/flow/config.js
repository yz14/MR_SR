// Validate the merged training document against the subset of JSON Schema used
// by src/config/schema.py. Python still owns path, hardware and dataset checks.
const FlowConfig = (() => {
  'use strict';
  function check(ok, message) { if (!ok) throw Error(message); }
  const object = v => v && typeof v === 'object' && !Array.isArray(v);
  const definition = ref => FlowSchema.$defs[ref.split('/').pop()];
  const variants = FlowSchema.then.properties.scheduler.oneOf;

  // JSON.parse turns 2, 2.0 and 2e0 into the same number. Preserve the
  // spelling for strict integer fields without rejecting decimals in float fields.
  function numberSpec(path) {
    let spec = FlowSchema;
    for (const key of path) {
      if (!spec) return;
      if (spec.$ref) spec = definition(spec.$ref);
      if (key === '[]') spec = (spec.anyOf?.find(x=>x.type === 'array') || spec).items;
      else if (spec === FlowSchema.properties.scheduler)
        spec = variants.map(x=>definition(x.$ref).properties[key]).find(Boolean);
      else spec = spec.properties?.[key];
    }
    return spec?.type === 'integer' || spec?.anyOf?.some(x=>x.type === 'integer');
  }
  function parse(text,experiment=true) {
    let data;
    try {
      data = JSON.parse(text.replace(/^\uFEFF/,''), (key,value,source) => {
        if (typeof value === 'number' && source?.source && /^-?\d+$/.test(source.source) &&
            !Number.isSafeInteger(value)) return BigInt(source.source);
        return value;
      });
    } catch { throw Error('无法解析 JSON，请检查文件格式与编码。'); }
    // JSON.parse otherwise silently accepts the last occurrence of each key.
    const stack = [];
    for (const [token] of text.matchAll(/"(?:\\.|[^"\\])*"\s*:?|[{}\[\]]|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g)) {
      const parent = stack.at(-1);
      if (token === '{' || token === '[') {
        stack.push({keys:new Set(),key:token === '[' ? '[]' : null});
      } else if (token === '}' || token === ']') stack.pop();
      else if (token.endsWith(':')) {
        const key = JSON.parse(token.slice(0,-1));
        check(!parent.keys.has(key), 'JSON 存在重复字段 ' + key);
        parent.keys.add(key);
        parent.key = key;
      } else if (experiment && token[0] !== '"' && /[.eE]/.test(token)) {
        const path = stack.map(frame=>frame.key);
        check(!numberSpec(path),path.join('.').replaceAll('.[]','[]') +
          ' 要求整数，当前填写 ' + token + '。请使用不含小数点或指数的整数。');
      }
    }
    return data;
  }

  function field(value, spec, key) {
    const invalid = '请检查 ' + key + ' 的类型、范围或可选值。';
    if (spec.$ref) return section(value,definition(spec.$ref),key);
    if (spec.anyOf) {
      const branch = spec.anyOf.find(s => kind(value) === s.type || (s.type === 'integer' && Number.isInteger(value)));
      check(branch,invalid);
      return field(value,branch,key);
    }
    if (key === 'experiment.seed' && typeof value === 'bigint') {
      check(value >= 0n && value <= 18446744073709551615n,invalid);
      return value;
    }
    check(spec.type === 'integer' ? Number.isSafeInteger(value) : kind(value) === spec.type,invalid);
    if (typeof value === 'number') {
      check(Number.isFinite(value) && !(value < spec.minimum || value > spec.maximum ||
        value <= spec.exclusiveMinimum || value >= spec.exclusiveMaximum),invalid);
    }
    if (spec.enum) check(spec.enum.some(e => JSON.stringify(e) === JSON.stringify(value)),invalid);
    if (Object.hasOwn(spec,'const')) check(value === spec.const,invalid);
    if (typeof value === 'string') {
      check(!(value.length < spec.minLength),invalid);
      if (spec.pattern) {
        const folder = key === 'experiment.name' || key === 'experiment.group';
        check(folder ? /^[\p{L}\p{N}_][\p{L}\p{N}_.-]{0,63}$/u.test(value) &&
          !/\.$|^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)/i.test(value) :
          new RegExp(spec.pattern).test(value),invalid);
      }
    }
    if (Array.isArray(value)) {
      check(!(value.length < spec.minItems || value.length > spec.maxItems),invalid);
      value.forEach((item,i) => field(item,spec.items,key + '[' + i + ']'));
    }
    return value;
  }
  function kind(value) {
    return value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value;
  }
  function section(input,schema,name,required=[]) {
    check(object(input), name + ' 应为 JSON 对象。');
    const out = {};
    for (const k of Object.keys(input))
      check(Object.hasOwn(schema.properties,k), '未知配置项 ' + name + '.' + k);
    for (const k of required) check(Object.hasOwn(input,k), '缺少 ' + name + '.' + k);
    for (const [key,spec] of Object.entries(schema.properties)) {
      const full = name + '.' + key;
      if (Object.hasOwn(input,key)) out[key] = field(input[key],spec,full);
      else if (spec.$ref) out[key] = section({},definition(spec.$ref),full);
      else if (Object.hasOwn(spec,'default')) out[key] = spec.default;
      else if (spec.type === 'array') out[key] = [];
    }
    return out;
  }
  function complete(cfg) {
    check(object(cfg),'请选择实验 JSON 或 config_resolved.json。');
    for (const k of Object.keys(cfg))
      check(k === '$schema' || Object.hasOwn(FlowSchema.properties,k),'未知配置项 ' + k);
    check(!Object.hasOwn(cfg,'$schema') || typeof cfg.$schema === 'string','请检查 $schema。');
    for (const k of FlowSchema.then.required) check(Object.hasOwn(cfg,k),'缺少配置组 ' + k);
    const out = {};
    for (const [k,spec] of Object.entries(FlowSchema.properties)) {
      if (!spec.$ref) continue;
      out[k] = section(Object.hasOwn(cfg,k) ? cfg[k] : {},definition(spec.$ref),k,
        FlowSchema.then.properties[k]?.required);
    }
    const s = Object.hasOwn(cfg,'scheduler') ? cfg.scheduler : {name:'none'};
    const variant = variants.find(item => definition(item.$ref).properties.name.const === s?.name);
    check(variant,'缺少或不支持 scheduler.name。');
    out.scheduler = section(s,definition(variant.$ref),'scheduler',variant.required);
    const {data,model,checkpoint,optimizer:o,scheduler:lr} = out;
    const p = out.inference, d = out.degradation;
    check(!p.smooth || p.smooth_checkpoint && p.smooth_sha256,'smooth 需要权重路径和 SHA-256。');
    check(p.smooth || !(p.b6_5 || p.directional_windows),'B6-5 和分方向限幅需要开启 smooth。');
    check(!p.d100 || p.directional_windows,'D100 需要开启分方向限幅。');
    if (p.s6 || p.smooth)
      check(model.name === 'ip001' && out.experiment.mode === 'train' && data.central_slices == null &&
        d.family === 'F' && d.scale.join() === '2,2' && ['auto',1].includes(d.frequency_cutoff),
        'IP-001 整例推理要求 train 模式、完整序列、F 双轴 ×2 和完整截止比例。');
    const preview = out.debug.prediction_preview;
    if (preview.enabled) {
      check(preview.train_samples || preview.val_samples,'轮末预测至少需要一组训练或验证样本。');
      check(preview.save_png || preview.save_html,'轮末预测至少需要保存 PNG 或 HTML。');
    }
    check(!!data.datasets.length !== !!data.manifest,'请选择数据集或 CSV 清单。');
    check(new Set(data.datasets.map(d=>d.toLowerCase())).size === data.datasets.length,'data.datasets 有重复的数据集名称。');
    check(!model.init_checkpoint || model.name === 'adaptive','仅 Adaptive 可指定 model.init_checkpoint。');
    check(!model.init_checkpoint || !checkpoint.resume_from,'初始化权重与续训不能同时开启。');
    if (o.name === 'SGD') {
      check(o.eps === 1e-8 && o.betas.join() === '0.9,0.999','SGD 不能使用自定义 betas 或 eps。');
      check(!o.nesterov || o.momentum > 0,'Nesterov 需要正的 momentum。');
    } else check(!o.momentum && !o.nesterov,'仅 SGD 支持 momentum 和 nesterov。');
    check((lr.eta_min ?? lr.min_lr ?? 0) <= o.lr,'最低学习率不能超过初始学习率。');
    return out;
  }
  // Keep the effective switches and fingerprint, never the local checkpoint path.
  function inference(p = {}) {
    return [p.s6 && 'S6', p.smooth && 'smooth', p.b6_5 && 'B6-5',
      p.directional_windows && 'xy 中窗、x 与 y 宽窗', p.d100 && 'xy D100'].filter(Boolean);
  }
  function metadata(cfg,source) {
    const {data,experiment:e,runtime:r,checkpoint:c,model:m} = cfg;
    return {
      source, initialModel:m.name, group:e.group,seed:String(e.seed),threads:r.threads,deterministic:r.deterministic,
      datasets:data.datasets,modality:data.modality,root:data.manifest || data.datasets_root,
      csvRoot:data.manifest ? data.root : null,
      device:r.device,amp:r.mixed_precision,optimizer:cfg.optimizer,scheduler:cfg.scheduler,
      inference:inference(cfg.inference), smoothHash:cfg.inference.smooth ? cfg.inference.smooth_sha256 : null,
      warm:!!m.init_checkpoint,resume:!!c.resume_from,best:c.save_best,last:c.save_last,interval:c.save_interval
    };
  }
  return {complete,parse,metadata,inference};
})();
