// Treat a local report as data only. Never navigate to or execute imported HTML.
const FlowPreview = (() => {
  'use strict';
  const id = key => document.getElementById(key);
  const {element} = FlowControls;
  let view, local;
  let api, differences = [];
  function signature(v) {
    const {task,draw,inferAxis, ...settings} = v;
    return JSON.stringify(settings);
  }
  function changed() {
    return differences.length > 0 || !!local && local.signature !== signature(api.current());
  }
  function renderChecks(target,v) {
    target.replaceChildren();
    const hasRun = !!(v.meta.run || local?.run);
    if (!differences.length && !hasRun && !local) return;
    if (differences.length) {
      const panel = element('details','audit-issues');
      panel.open = true;
      const title = element('summary','', '核对发现 ' + differences.length + ' 项差异');
      const viewport = element('div','audit-scroll');
      const table = element('table');
      const head = table.createTHead().insertRow();
      for (const label of ['核对项','配置 / 预期','记录值','来源']) head.append(element('th','',label));
      const body = table.createTBody();
      for (const item of differences) {
        const tr = body.insertRow();
        tr.dataset.field = item.key;
        for (const value of [item.label,item.expected,item.actual,item.from]) tr.append(element('td','',value));
      }
      viewport.append(table);
      panel.append(title,viewport);
      target.append(panel);
    }
    const message = differences.length ? (local?.pairs || view.v.record ?
      '回放使用记录中的输入，模型与训练设置沿用当前配置。' : '当前展示沿用配置。请核对所选训练记录。') :
      changed() ? '载入预览后已切换配置或调整演示，建议重新选择对应文件。' :
      hasRun ? 'training.json 的可比字段与当前设置相符。' :
      local?.pairs ? '已核对预览可见的处理参数。' : '仅凭 HTML 无法核对完整处理参数。';
    target.append(element('p','audit-note',message + (hasRun ?
      '记录未涵盖所有优化器、调度器和精度设置。' : '可同时选择配置和 training.json 加强核对。') +
      (hasRun && local && !local.pairs ? '仅凭 HTML 无法核对完整处理参数。' : '') +
      '文件缺少统一运行标识，无法据此确认同源。'));
  }
  function checkSources(data) {
    const v = api.current();
    differences = FlowAudit.history(v);
    if (local?.run && local.run !== v.meta.run)
      differences.push(...FlowAudit.history(v,local.run).map(item => ({...item,from:'原预览的 training.json'})));
    if (local) differences.push(...FlowAudit.preview(local,v));
    else if (data.v.record) differences.push(...FlowAudit.pair(data.v.record,v));
    const alert = id('audit-alert');
    alert.hidden = !differences.length;
    alert.textContent = '发现 ' + differences.length + ' 项记录差异 · 查看详情';
    renderChecks(id('summary-checks'),v);
    renderChecks(id('preview-checks'),v);
  }
  function state() {
    if (!local && view.v.record) return '回放参数 · 未载入图像';
    if (!local) return '仿体示意';
    if (changed()) return '记录与当前配置可能不一致';
    return local.withConfig ? '本地训练记录 · 同次载入配置' : '本地训练记录 · 来源未关联';
  }
  function replay(i) {
    const p = local.pairs[i];
    if (p.task !== 'xy' && api.current().dualOnly) {
      id('preview-error').textContent = '当前实验仅训练 xy。请同时选择与该切片对应的实验配置。';
      return;
    }
    api.play(p);
    id('preview-dialog').close();
    window.scrollTo(0,0);
  }

  function mockup() {
    const {v,x,y,raw,block} = view;
    const tasks = v.dualOnly ? ['xy'] : ['x','y','xy'].slice(0,v.pairs || 3);
    return {
      labels:tasks.map(t => t + ' · ' + (raw ? 'K' : block ? 'B' : 'F') +
        ' · ×' + (t.includes('x') ? x : 1) + ' / ×' + (t.includes('y') ? y : 1)),
      images:[...tasks.map(t => ModelDrawing.phantom('thumb-' + t,
        t.includes('x') ? (x-1)*1.25 : 0,t.includes('y') ? (y-1)*1.25 : 0,view.flips)),
        ...tasks.map(() => ModelDrawing.phantom('sharp',0,0,view.flips))]
    };
  }

  function display() {
    const linked = !local && view.v.record;
    const {labels,images,epoch,final} = local || (linked ?
      {labels:[FlowRecords.caption(linked)],images:[]} : mockup());
    const size = labels.length;
    const diff = images.length === 3*size;
    id('delta-toggle').hidden = !diff;
    id('actual-toggle').hidden = !local || !images.length;
    id('clear-preview').hidden = !local;
    id('preview-error').textContent = '';
    id('preview-status').classList.toggle('mismatch',!!changed());
    id('preview-status').textContent = local ? state() + ' · 已看过 ' + local.seen + ' 对，展示 ' + size + ' 对' +
      (epoch ? ' · 第 ' + epoch + ' 轮' + (final ? ' · 已完成' : ' · 采样中') : '') :
      linked ? state() : '合成仿体示意 · ' + InPlaneFlow.grid(view.nh,view.nw) + ' · ' +
      (InPlaneFlow.transforms.filter((_,i) => view.flips[i]).join(' → ') || '无几何变换');
    const table = element('table');
    table.className = local ? 'recorded' : 'illustration';
    table.classList.toggle('actual-size',id('actual').checked);
    const header = table.createTHead().insertRow();
    header.append(element('th','','任务与处理'));
    labels.forEach((label,i) => {
      const cell = element('th');
      if (local?.pairs) {
        const button = element('button','replay-pair','回放第 ' + (i+1) + ' 列');
        button.onclick = () => replay(i);
        cell.append(button);
      }
      cell.append(label);
      header.append(cell);
    });
    const body = table.createTBody();
    for (const [row,title] of ['模型输入','HR 真值','绝对差 ×4'].entries()) {
      if (row*size >= images.length || (row === 2 && !id('delta').checked)) break;
      const tr = body.insertRow();
      tr.append(element('th','',title));
      for (let i=0;i<size;i++) {
        const image = images[row*size+i];
        const cell = tr.insertCell();
        if (local?.pairs) {
          cell.className = 'click-pair';
          cell.onclick = () => replay(i);
        }
        if (typeof image !== 'string') cell.append(image);
        else {
          const img = element('img');
          img.src = image;
          img.alt = title + ' ' + (i+1);
          cell.append(img);
        }
      }
    }
    id('preview-scroll').replaceChildren(table);
    id('preview-note').textContent = local ?
      (images.length ? '每列共用灰度范围。差图为 |输入底图 − HR| × 4。' :
        'JSON 仅保存实际抽样参数。查看对应像素请打开同一运行目录的 input_preview.html。') +
      (local.pairs ? ' 点击列头回放该切片。' : ' 同时选择对应的 JSON 可逐列回放。') +
      ' 倍率按横 / 纵排列，层号与裁块坐标从 0 开始。' :
      linked ? '跨页仅传递所选列的处理参数。查看图像请在本页打开同一次运行的预览文件。' :
      (view.v.pairs ? '当前配置最多抽取 ' + view.v.pairs + ' 对。' : '设置 debug.input_pairs 大于 0 可开启训练预览。') +
      '仿体仅示意方向和配对关系。训练时，三任务且名额至少 3 对时按任务均分，余数随机分配。';
  }

  function update(data) {
    view = data;
    checkSources(data);
    const active = !!data.v.pairs;
    const badge = id('record-status');
    badge.textContent = state();
    badge.className = 'record-state' + (local || data.v.record ? changed() ? ' mismatch' : ' loaded' : '');
    const banner = id('replay-strip');
    const p = data.v.record;
    banner.hidden = !p;
    if (p) {
      const i = local?.pairs?.indexOf(p) ?? -1;
      const info = element('span','',p.task + ' · ×' + p.scale_xy.join(' / ×') + ' · ' +
        'spacing ' + p.spacing_xy.join(' / ') + '（单位未记录）' + ' · ' + p.degradation_device + ' · s = ' + Number(p.normalization.toPrecision(6)));
      const leave = element('button','','退出回放');
      leave.id = 'exit-replay';
      leave.onclick = () => api.play(null);
      banner.replaceChildren(element('strong','','切片回放' + (i >= 0 ? ' · 第 ' + (i+1) + ' 列' : '')),info);
      if (i >= 0 && local.images.length) {
        for (const [index,title] of [[i,'输入'],[i+local.pairs.length,'HR']]) {
          const image = element('img');
          image.src = local.images[index];
          image.alt = title;
          banner.append(title,image);
        }
      }
      banner.append(element('small','', (p.warning || changed() || !FlowRecords.compatible(p,api.current()) ? '配置可能不一致 · ' : '') +
        '输入来自记录，模型与训练设置沿用当前配置'),leave);
    }
    id('debug-step')?.classList.toggle('enabled',active);
    const mini = id('debug-mini');
    mini?.replaceChildren();
    if (mini && active && !local && !p) {
      const n = data.v.dualOnly ? 1 : Math.min(data.v.pairs,3);
      for (let i=0;i<n*2;i++) mini.append(ModelDrawing.phantom('mini-'+i,i<n?2:0,i<n?2:0,data.flips));
      mini.style.setProperty('--count',n);
      mini.title = '上下配对示意';
    }
    id('view-preview').textContent = local ? '查看本地记录' : p ? '查看回放参数' :
      (data.debugAction || (active ? '训练输入核对 · ' + data.v.pairs + ' 对' : '训练输入核对 · 关闭'));
  }

  function mount() {
    const badge = element('span','record-state');
    badge.id = 'record-status';
    id('view-preview').before(badge);
    const banner = element('div','replay-strip');
    banner.id = 'replay-strip';
    banner.hidden = true;
    const alert = element('button','audit-alert');
    alert.id = 'audit-alert';
    alert.hidden = true;
    alert.onclick = () => id('summary-button').click();
    document.querySelector('.top .wrap').append(alert,banner);
    const dialog = element('dialog');
    dialog.id = 'preview-dialog';
    dialog.setAttribute('aria-labelledby','preview-title');
    // Static structure only. Report data is inserted as text and PNG images.
    dialog.innerHTML = `
    <div class="preview-head">
      <h2 id="preview-title">训练输入核对 · Debug</h2>
      <button type="button" id="import-preview">打开本地预览</button>
      <input type="file" hidden multiple accept=".json,.html" id="preview-files">
      <button type="button" id="close-preview" aria-label="关闭预览">关闭</button>
    </div>
    <p class="preview-guide">选择 input_preview.html 看图，选择 input_preview.json 回放实际参数。同时选中 config_resolved.json 和 training.json 可核对实验配置。文件仅在本地读取。</p>
    <div id="preview-error" role="alert"></div>
    <div class="preview-head">
      <strong id="preview-status"></strong>
      <label id="actual-toggle"><input type="checkbox" id="actual"> 原始像素大小</label>
      <label id="delta-toggle"><input type="checkbox" id="delta"> 绝对差 ×4</label>
      <button type="button" id="clear-preview" hidden>移除本地记录</button>
    </div>
    <div id="preview-checks"></div>
    <div id="preview-scroll"></div>
    <p id="preview-note"></p>
    <p class="preview-guide">采样点位于模型前向之前。首个实际训练轮次内独立抽样，首批可查看，轮末定稿。只复制入选的图像对到 CPU，不改变训练随机序列。</p>`;
    document.body.append(dialog);
    const file = id('preview-files');
    id('view-preview').onclick = () => { display(); dialog.showModal(); };
    id('close-preview').onclick = () => dialog.close();
    id('import-preview').onclick = () => file.click();
    id('delta').onchange = display;
    id('actual').onchange = () => id('preview-scroll').firstChild.classList.toggle('actual-size',id('actual').checked);
    id('clear-preview').onclick = () => { local = null; id('actual').checked = false; api.play(null); display(); };
    file.onchange = async () => {
      if (!file.files.length) return;
      try {
        await api.load([...file.files],true);
        display();
      } catch (err) { id('preview-error').textContent = err instanceof SyntaxError ? '无法解析预览 JSON。' : err.message; }
      file.value = '';
    };
  }
  function attach(report,withConfig) {
    local = {...report,signature:signature(api.current()),withConfig,run:withConfig ? api.current().meta.run : null};
    id('delta').checked = id('actual').checked = false;
    update(view);
  }
  return {mount,update,attach,changed,connect:handlers=>{api=handlers;}};

})();
