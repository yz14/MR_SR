// Read-only snapshots from src/input_preview.py. Never parse uploaded HTML as a document.
const FlowRecords = (() => {
  'use strict';
  const ops = ['flip_x','flip_y','rotate90'];
  const names = ['左右翻转','上下翻转','逆时针 90°'];
  const number = x => Number.isFinite(x) && x >= 0;
  const integer = x => Number.isSafeInteger(x) && x >= 0;
  const positive = x => integer(x) && x > 0;
  const pair = (arr,check) => Array.isArray(arr) && arr.length === 2 && arr.every(check);
  const assert = (ok,message) => { if (!ok) throw Error(message || '预览格式无效，请选择训练生成的完整文件。'); };

  function validate(p) {
    assert(p && ['x','y','xy'].includes(p.task) && ['F','B'].includes(p.family));
    assert(['image','kspace'].includes(p.source) && ['fixed','random','swapped'].includes(p.scale_mode));
    assert(positive(p.case_number) && integer(p.slice) && positive(p.step));
    assert(pair(p.spacing_xy,n => number(n) && n > 0) && pair(p.scale_xy,positive) &&
      pair(p.lr_hw,positive) && pair(p.input_hw,positive));
    assert(Array.isArray(p.geometry) && p.geometry.every(k => ops.includes(k)) &&
      p.geometry.join() === ops.filter(k => p.geometry.includes(k)).join());
    assert(typeof p.random_cutoff === 'boolean' && (p.family === 'B' ? p.cutoff === null && !p.random_cutoff :
      number(p.cutoff) && p.cutoff > 0 && p.cutoff <= 1));
    assert(typeof p.degradation_device === 'string' && /^(cuda(:\d+)?|cpu)$/.test(p.degradation_device));
    assert(p.source !== 'kspace' || (!p.geometry.length && p.family === 'F' && p.degradation_device === 'cpu'));
    assert(number(p.normalization) && p.normalization > 0 && number(p.noise_relative) && number(p.noise_sigma));
    const [sx,sy] = p.scale_xy;
    assert(p.task === ((sx>1 ? 'x':'') + (sy>1 ? 'y':'')));
    const H = sy*p.lr_hw[0], W = sx*p.lr_hw[1];
    const [h,w] = p.input_hw;
    assert(positive(H) && positive(W));
    if (p.crop_xy === null) assert(h === H && w === W,'预览中整图输入与 LR 网格不一致。');
    else assert(pair(p.crop_xy,integer) && h === w && h%sy === 0 && w%sx === 0 &&
      p.crop_xy[0] + w <= W && p.crop_xy[1] + h <= H && p.crop_xy[0]%sx === 0 && p.crop_xy[1]%sy === 0,
      '预览中的裁块坐标或尺寸不合法。');
    return p;
  }
  function readReport(html) {
    const images = Array.from(html.matchAll(/<img alt="[^"]*" src="data:image\/png;base64,(iVBORw0KGgo[A-Za-z0-9+/=]+)">/g),
      m => 'data:image/png;base64,' + m[1]);
    const labels = Array.from(html.matchAll(/<th><strong>([\s\S]*?)<\/th>/g), m =>
      m[1].replace(/\r\n?/g,'\n').replace(/\n\s+/g,'\n').replace(/<br>|<\/strong>|<\/p>/g,'\n').replace(/<[^>]+>/g,'').replace(/\n+/g,'\n').trim());
    const epoch = Number(html.match(/训练输入核对 · 第 (\d+) 轮/)?.[1]);
    const seen = Number(html.match(/已看过 (\d+) 对/)?.[1]);
    assert(labels.length && labels.length <= 64 && positive(epoch) && seen >= labels.length &&
      [labels.length*2,labels.length*3].includes(images.length));
    return {labels,images,epoch,seen,final:html.includes('本轮抽样完成')};
  }
  function readRecords(raw) {
    const {pairs,epoch,seen,final} = JSON.parse(raw);
    assert(Array.isArray(pairs) && pairs.length && pairs.length<=64 && positive(epoch) &&
      integer(seen) && seen >= pairs.length && typeof final === 'boolean');
    pairs.forEach(validate);
    return {pairs,epoch,seen,final};
  }

  function caption(p) {
    const mode = {fixed:'固定倍率',swapped:'倍率换轴',random:'随机倍率'}[p.scale_mode];
    const {pct} = InPlaneFlow;
    return [
      p.task + ' · ×' + p.scale_xy.join(' / ×') + ' · ' + mode,
      (p.case_number ? '例 ' + p.case_number + ' · 层 ' + p.slice + ' · ' : '') +
        '第 ' + p.step + ' 批 · ' + p.degradation_device,
      p.geometry.map(k => names[ops.indexOf(k)]).join(' → ') || '无几何变换',
      (p.source === 'kspace' ? '复数 K → RSS' : p.family) +
        (p.cutoff === null ? '' : (p.random_cutoff ? ' · 随机截止 ' : ' · 截止 ') + pct(p.cutoff)),
      p.noise_sigma ? 'σ ' + pct(p.noise_relative) + ' × 峰值' : '未加噪',
      'LR ' + p.lr_hw.join(' × ') + ' → ' + p.input_hw.join(' × '),
      p.crop_xy ? '裁块 (x, y) = ' + p.crop_xy.join(', ') : '整图',
      'HR spacing (x, y) = ' + p.spacing_xy.join(', '),
      's = ' + p.normalization.toPrecision(6)
    ].join('\n');
  }
  // Captions and JSON share no run UUID. Check all shared identifiers and
  // rounded numeric values before associating any pixel column with a record.
  function matches(label,p) {
    const header = caption(p).split('\n')[0];
    const window = (p.crop_xy ? '裁块 x=' + p.crop_xy[0] + ', y=' + p.crop_xy[1] : '整图') +
      ' · ' + p.input_hw.join(' × ');
    const geometry = p.geometry.map(k => names[ops.indexOf(k)]).join(' · ') || '无几何变换';
    const s = Number(label.match(/归一化 s = (\S+)/)?.[1]);
    const cutoff = Number(label.match(/截止 ([\d.]+)%/)?.[1]);
    const noise = Number(label.match(/加噪 σ ([\d.]+)%/)?.[1]);
    return label.startsWith(header + '\n例 ' + p.case_number + ' · 层 ' + p.slice + '\n') &&
      label.includes(window) && label.includes('\n' + geometry + '\n') && label.endsWith(' · ' + p.degradation_device) &&
      Math.abs(s - p.normalization) <= 0.000051 * p.normalization &&
      (p.cutoff === null ? label.includes('\nB\n') : Math.abs(cutoff-100*p.cutoff) <= 0.005001) &&
      (p.noise_sigma ? Math.abs(noise-100*p.noise_relative) <= 0.000501 : label.includes('未加噪')) &&
      label.includes('复数 K') === (p.source === 'kspace') &&
      label.includes('随机截止') === p.random_cutoff;
  }
  function combine(json,html) {
    if (!json) return html;
    if (html) assert(html.epoch === json.epoch && html.final === json.final && html.seen === json.seen &&
      html.labels.length === json.pairs.length && html.labels.every((label,i) => matches(label,json.pairs[i])),
      '图像、列标注或抽样进度与 JSON 不一致。请重新选择同一次运行、同一时刻的两份预览。');
    return {...json,images:html?.images || [],labels:json.pairs.map(caption)};
  }

  async function load(files,available,requirePreview=false) {
    const configs = [];
    let html,json,history;
    assert(files.length > 0 && files.length <= 5,'请选择一份配置或一组父子配置，可同时附带两份预览及 training.json。');
    for (const file of files) {
      assert(file.size <= 64*1024*1024,'单个预览文件不能超过 64 MB。');
      if (/\.html?$/i.test(file.name)) {
        assert(!html);
        html = readReport(await file.text());
      } else if (/^training\.json$/i.test(file.name)) {
        const data = FlowConfig.parse(await file.text());
        if (data.details && Array.isArray(data.epochs)) history = data.details;
        else configs.push(file);
      } else if (/^input_preview\.json$/i.test(file.name) || requirePreview) {
        const raw = await file.text();
        const data = JSON.parse(raw.replace(/^\uFEFF/,''));
        if (data.pairs) { assert(!json); json = readRecords(raw.trim()); }
        else configs.push(file); // configs/smoke/input_preview.json is an experiment.
      } else configs.push(file);
    }
    const report = combine(json,html);
    if (requirePreview) assert(report,'请选择 input_preview.html 或含实际抽样参数的 input_preview.json。');
    const config = configs.length ? await FlowExperiment.importFiles(configs,available) : null;
    if (history) {
      const {model:m,train:t,sampling:s} = history;
      assert(config && m?.name === config.model && m.width === config.width && m.depth === config.depth &&
        (m.kernel_size ?? 3) === config.kernel && (m.residual_scale ?? 0.1) === config.residual &&
        t?.seed?.toString() === config.meta.seed && t.epochs === config.epochs && t.batch_size === config.batch &&
        (t.patch ?? 0) === +config.patch && t.dual_only === config.dualOnly && t.lr === config.lr &&
        s?.family === config.source && FlowExperiment.scaleKey([s.sx,s.sy]) === config.scale &&
        (s.cutoff ?? 1) === config.cutoff,
        '请同时选择同一运行的 config_resolved.json 和 training.json。');
      if (history.resumed_epoch != null) {
        assert(config.meta.resume && integer(history.resumed_epoch) && history.resumed_epoch < config.epochs);
        config.meta.resumed = history.resumed_epoch;
      }
    }
    assert(config || report);
    return {config,report};
  }
  function view(v) {
    const p = v.record;
    return {...v, source:p.source === 'kspace' ? 'K' : p.family, task:p.task,
      patch:p.crop_xy ? String(p.input_hw[0]) : '0',
      device:p.degradation_device.startsWith('cuda') ? 'gpu' : v.device === 'cpu' ? 'cpu' : 'batch'};
  }
  function sample(v) {
    const p = v.record;
    const [x,y] = p.scale_xy;
    const [baseX,baseY] = FlowExperiment.scalePair(v.scale);
    return {x,y,H:p.lr_hw[0]*y,W:p.lr_hw[1]*x,baseX,baseY,flips:ops.map(k=>p.geometry.includes(k)),
      swapped:p.scale_mode === 'swapped',variableScale:p.scale_mode !== 'fixed',randomized:false,cutoff:p.cutoff ?? 1};
  }
  function compatible(p,v) {
    const [x,y] = FlowExperiment.scalePair(v.scale);
    const factors = p.scale_mode === 'swapped' ? [y,x] : [x,y];
    const scales = p.scale_xy.filter(n=>n>1);
    if (p.family !== (v.source === 'B' ? 'B':'F') || v.source === 'K' && p.source !== 'kspace' ||
        v.dualOnly && p.task !== 'xy' ||
        +v.patch !== (p.crop_xy ? p.input_hw[0] : 0)) return false;
    if (v.scales.length ? !scales.every(n => v.scales.includes(n)) || new Set(scales).size>1 :
        p.scale_xy.some((n,i)=>n>1 && n!==factors[i])) return false;
    if (p.scale_mode === 'swapped' && !v.swap || (p.scale_mode === 'random') !== !!v.scales.length) return false;
    if (p.family === 'F' && (p.random_cutoff !== !!v.range ||
        (v.range ? p.cutoff < v.range[0] || p.cutoff > v.range[1] : p.cutoff !== v.cutoff))) return false;
    if (p.source !== 'kspace' && [v.flipX,v.flipY,v.rotate].some((prob,i) =>
        prob === 0 && p.geometry.includes(ops[i]) || prob === 1 && !p.geometry.includes(ops[i]))) return false;
    if ((v.device === 'gpu' && p.source !== 'kspace') !== p.degradation_device.startsWith('cuda')) return false;
    return !(p.noise_sigma > 0 && (!v.noiseP || p.noise_relative < v.noiseMin - 1e-7 ||
      p.noise_relative > v.noiseMax + 1e-7));
  }
  function fitsReport(report,v) {
    const first = v.meta.resume ? (v.meta.resumed == null ? null : v.meta.resumed + 1) : 1;
    return (!first || report.epoch === first) && report.labels.length <= v.pairs &&
      (!report.pairs || report.pairs.every(p => compatible(p,v)));
  }
  return {readRecords,readReport,load,combine,validate,view,sample,compatible,fitsReport,caption};
})();
