// Shared by the training flow and offline model pages. Only accept registered values.
const FlowControls = (() => {
  'use strict';

  function element(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function planPicker(plans, available) {
    const groups = new Map();
    for (const plan of available) {
      if (!groups.has(plan.group)) {
        const group = element('optgroup');
        group.label = plan.group;
        groups.set(plan.group, group);
        plans.append(group);
      }
      groups.get(plan.group).append(new Option(`${plan.name} · ${plan.label}`, plan.id));
    }
  }

  function picker(key, spec, value) {
    const label = element('label', 'picker', spec.label);
    const menu = element('select');
    menu.id = menu.name = key;
    for (const [id, title] of spec.options) menu.add(new Option(title, id));
    menu.value = value;
    label.append(menu);
    return label;
  }

  function segment(key, spec, value) {
    const group = element('div', 'choice');
    group.id = key;
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-label', spec.label);
    const buttons = element('div', 'segments');
    for (const [id, title] of spec.options) {
      const label = element('label');
      const input = element('input');
      input.type = 'radio';
      input.name = key;
      input.value = id;
      input.checked = id === value;
      label.append(input, element('span', '', title));
      buttons.append(label);
    }
    group.append(element('span', 'caption', spec.label), buttons);
    return group;
  }

  const byId = id => document.getElementById(id);
  const experiments = {
    baseline:'默认基线', input_preview:'输入预览', adamw_cosine:'AdamW · 余弦退火',
    no_noise:'关闭加噪', no_auxiliary:'关闭辅助监督', scale4:'四倍超分', smoke:'轻量验证', direct:'Direct 对照'
  };
  // Navigation stores a whitelisted view, never the uploaded config or preview.
  function restore(values, defaultState, available) {
    const next = {...defaultState};
    for (const key of Object.keys(next)) if (key !== 'meta' && Object.hasOwn(values,key)) next[key] = values[key];
    if (!available.some(p => p.id === next.model) || typeof next.name !== 'string' || next.name.length > 64)
      throw Error('当前链接的方案不可用。');
    return FlowExperiment.validate(next);
  }

  function bind(available, render) {
    const plans = byId('plan'), controls = byId('controls');
    const query = new URLSearchParams(location.search);
    const {preset,validate,showScale} = FlowExperiment;
    planPicker(plans, available);
    const mast = document.querySelector('.mast');
    const options = Object.keys(FlowCatalog)
      .filter(key => available.some(p => p.id === FlowExperiment.resolve(FlowCatalog[key]).model?.name))
      .map(key => [key,experiments[key] || key]);
    // New architecture pages can reuse the editor before they have their own presets.
    if (!options.length) options.push(['template','通用示例']);
    const getPreset = id => id === 'template' ?
      {...preset('baseline',FlowPlans),model:available[0].id,name:'template'} : preset(id,available);
    const presets = picker('experiment',{label:'实验', options},options[0][0]);
    const menu = presets.querySelector('select');
    const open = element('button','load-config','载入 JSON');
    open.title = '推荐 config_resolved.json。可多选父子配置，或附带 input_preview.json 和 input_preview.html。';
    const file = element('input');
    file.type = 'file';
    file.id = 'config-files';
    file.accept = '.json,.html,application/json';
    file.multiple = true;
    file.hidden = true;
    open.onclick = () => file.click();
    const profile = element('div','profile');
    const summary = element('button','summary-button','实验摘要');
    summary.id = 'summary-button';
    profile.append(presets,summary,open,file);
    mast.append(profile);
    const settings = element('button','settings','演示参数');
    settings.id = 'settings';
    const reset = element('button','revert','还原');
    reset.id = 'revert';
    const actions = element('div','toolbar-actions');
    const expand = byId('expand');
    expand.replaceWith(actions);
    actions.append(reset, settings, expand);
    const message = element('div','import-message');
    message.setAttribute('role','alert');
    message.hidden = true;
    document.querySelector('.top .wrap').append(message);
    const warn = error => { message.hidden = false; message.textContent = error.message || '无法载入配置。'; };
    let key = options[0][0], origin = getPreset(key), v = origin;
    let custom;
    let record = null;
    const info = FlowSummary.create(summary);
    const infer = byId('infer-axis');
    const sourceNote = element('div','source-note');
    sourceNote.hidden = true;
    message.before(sourceNote);
    const edit = FlowPanel.create(next => draw(next));
    function draw(next,pair=null) {
      validate(next);
      const plan = available.find(p => p.id === next.model);
      const shown = pair ? {...FlowRecords.view({...next,record:pair}),
        scale:FlowExperiment.scaleKey(pair.scale_xy),scales:[],swap:false} : next;
      const choices = {...plan.choices};
      const addOption = (name, title) => {
        const spec = choices[name];
        if (!spec.options.some(([id]) => id === shown[name])) choices[name] = {...spec,
          options: [...spec.options,[shown[name],title]], type:'select'};
      };
      addOption('patch', shown.patch + ' × ' + shown.patch);
      addOption('scale', showScale(shown.scale));
      if (next.dualOnly) choices.task = {...choices.task, options:[['xy','双轴 xy']]};
      if (shown.scales.length || shown.swap) {
        choices.scale = {label:'倍率',type:'select', options:[
          [next.scale, next.swap ? '随机换轴' : '随机 ' + next.scales.join('/')],
          ['fixed2','固定 ×2'],['fixed4','固定 ×4']
        ]};
      }
      const modes = [['cpu','CPU 训练'],['batch','GPU · 按批传输'],['gpu','GPU · 整例退化']];
      if (shown.source === 'K') modes[2][1] = 'GPU · K 在 CPU';
      choices.device = {label:'执行',type:'select',options:modes};
      const nodes = Object.entries(choices).map(([k,spec]) =>
        (spec.type === 'select' ? picker : segment)(k,spec,shown[k]));
      const changed = Object.keys(origin).some(k => !['task','draw'].includes(k) &&
        JSON.stringify(next[k]) !== JSON.stringify(origin[k]));
      reset.hidden = !pair && !changed && next.draw === 0 && next.task === origin.task;
      reset.title = '还原当前实验的配置与示例';
      settings.classList.toggle('changed',changed);
      settings.title = changed ? '图示已调整，未修改实验文件' : '调整当前图示，不修改实验文件';
      plans.value = next.model;
      menu.value = key;
      const focus = document.activeElement;
      controls.replaceChildren(...nodes);
      for (const n of controls.elements) n.disabled = !!pair;
      for (const n of document.querySelectorAll('[data-edit],#settings,#plan')) n.disabled = !!pair;
      if (infer) infer.value = next.inferAxis;
      if (focus?.name) Array.from(controls.elements).find(n => n.name === focus.name &&
        (n.tagName === 'SELECT' || n.checked))?.focus({preventScroll:true});
      v = next;
      record = pair;
      const selection = {...next, origin, key, changed,record};
      render(plan,selection);
      info.update(plan,selection,shown);
      const notices = [];
      if (next.meta.source.includes('内置 IP-001')) notices.push('子配置沿用内置 IP-001 基线。若父文件已调整，请同时选取父子文件，或载入 config_resolved.json。');
      if (next.meta.source === '链接参数') notices.push('链接仅含绘图参数。请重新载入本地文件以核对实验摘要或回放记录。');
      if (origin.height !== 256 || origin.columns !== 256) notices.push('配置未提供影像尺寸，初始兼容示例为 ' + origin.height + ' × ' + origin.columns + '。');
      sourceNote.textContent = notices.join(' ');
      sourceNote.hidden = !notices.length;
      message.hidden = true;
    }

    function switchProfile(id, value) {
      key = id;
      origin = value;
      if (id === 'local') {
        custom = value;
        menu.querySelector('[value="local"]')?.remove();
        menu.add(new Option('载入 · ' + value.name, 'local'));
      }
      draw(origin);
    }
    async function load(files,requirePreview=false) {
      const {config,report} = await FlowRecords.load(files,available,requirePreview);
      if (config) switchProfile('local', config);
      else draw(v);
      if (report) {
        FlowPreview.attach(report,!!config);
        if (!requirePreview) byId('view-preview').click();
      }
    }
    FlowPreview.connect({load,current:() => v,play:p => draw(v,p)});
    file.onchange = async () => {
      if (!file.files.length) return;
      try {
        await load([...file.files]);
      } catch (err) { warn(err); }
      file.value = '';
    };
    menu.onchange = () => switchProfile(menu.value, menu.value === 'local' ? custom : getPreset(menu.value));
    plans.onchange = controls.onchange = event => {
      const {name,value} = event.target;
      const next = {...v,[event.target === plans ? 'model' : name]:value};
      if (name === 'device') {
        next.modelPolicy = value === 'gpu';
        if (value === 'cpu' && next.precision === 'fp16') next.precision = 'fp32';
      }
      if (name === 'scale' && value.startsWith('fixed')) {
        next.scales = []; next.swap = false; next.scale = value.slice(5);
      }
      try { draw(next); } catch (err) { draw(v); warn(err); }
    };
    controls.onsubmit = event => event.preventDefault();
    if (infer) infer.onchange = () => draw({...v,inferAxis:infer.value},record);
    settings.onclick = () => edit(v);
    reset.onclick = () => draw(origin);
    for (const btn of document.querySelectorAll('[data-edit]')) btn.onclick = () => edit(v,btn.dataset.edit);
    for (const btn of document.querySelectorAll('[data-draw]')) btn.onclick = () => draw({...v,draw:v.draw+1});

    const context = FlowSummary.receive(query);
    document.querySelector('#model-link,#return')?.addEventListener('click',event => {
      const link = event.currentTarget;
      if (link.hasAttribute('href') && (record || key === 'local' || v.model !== origin.model))
        FlowSummary.transfer(link,v.meta,record,FlowPreview.changed());
    });
    try {
      const id = query.get('experiment');
      if (id === 'local' && query.has('config')) {
        const local = restore(JSON.parse(query.get('config')),origin,available);
        local.meta = context?.meta || {source:'链接参数',datasets:[]};
        switchProfile(id,local);
      } else if (id && options.some(([k]) => k === id)) switchProfile(id,getPreset(id));
      const initial = JSON.parse(query.get('demo') || '{}');
      if (available.some(p => p.id === query.get('plan'))) initial.model = query.get('plan');
      for (const k of ['source','task','scale','patch']) if (query.has(k)) initial[k] = query.get(k);
      draw(restore(initial,origin,available),context?.record);
      if (query.has('playback') && !context?.record) warn(Error('回放参数未随链接传递，请在核对窗口重新打开预览。'));
    } catch (err) { draw(origin); warn(err); }
  }

  function url(page, plan, selection) {
    const {origin,key,source,task,scale,patch} = selection;
    // If a comparison preset was switched to another model family, the destination
    // may not offer that preset. Carry its settings with a valid reset model.
    const crossing = plan.architecture !== FlowPlans.find(p => p.id === origin.model)?.architecture;
    const experiment = crossing || key === 'template' ? 'local' : key;
    const params = new URLSearchParams({plan:plan.id,source,task,scale,patch,experiment});
    if (experiment === 'local') {
      const {meta, ...safe} = origin;
      params.set('config',JSON.stringify(crossing ? {...safe,model:plan.id} : safe));
    }
    const diff = {};
    for (const k of Object.keys(origin)) {
      if (['model','source','task','scale','patch','meta'].includes(k)) continue;
      if (JSON.stringify(origin[k]) !== JSON.stringify(selection[k])) diff[k] = selection[k];
    }
    if (Object.keys(diff).length) params.set('demo',JSON.stringify(diff));
    return page + '?' + params;
  }

  function disclosures(container, button) {
    const items = [...container.querySelectorAll('details')];
    const allOpen = () => items.every(el => el.open);
    function update() {
      button.querySelector('span').textContent = allOpen() ? '收起全部细节' : '展开全部细节';
      button.classList.toggle('close', allOpen());
    }
    button.addEventListener('click', () => {
      const open = !allOpen();
      for (const item of items) item.open = open;
      update();
    });
    for (const item of items) item.addEventListener('toggle', update);
    update();
  }

  return {bind, url, disclosures, element};
})();
