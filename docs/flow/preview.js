// Treat a local report as data only. Never navigate to or execute imported HTML.
const FlowPreview = (() => {
  'use strict';
  const id = key => document.getElementById(key);
  const {element} = FlowControls;
  let view, local;
  const problem = () => { throw Error('请选取训练生成的 input_preview.html 或 input_preview.json。'); };

  function readReport(html) {
    const images = Array.from(html.matchAll(/<img alt="[^"]*" src="data:image\/png;base64,(iVBORw0KGgo[A-Za-z0-9+/=]+)">/g),
      m => 'data:image/png;base64,' + m[1]);
    const labels = Array.from(html.matchAll(/<th><strong>([\s\S]*?)<\/th>/g), m =>
      m[1].replace(/\n\s+/g,'\n').replace(/<br>|<\/strong>|<\/p>/g,'\n').replace(/<[^>]+>/g,'').replace(/\n+/g,'\n').trim());
    if (!labels.length || labels.length > 64 || ![labels.length*2,labels.length*3].includes(images.length)) problem();
    const epoch = Number(html.match(/训练输入核对 · 第 (\d+) 轮/)?.[1]);
    return {images,labels,epoch,final:html.includes('本轮抽样完成')};
  }

  function readRecords(raw) {
    const record = JSON.parse(raw);
    const {pairs,epoch} = record;
    if (!Array.isArray(pairs) || !pairs.length || pairs.length > 64 || !Number.isInteger(epoch)) problem();
    const labels = pairs.map(p => {
      const names = {flip_x:'左右翻转', flip_y:'上下翻转', rotate90:'逆时针 90°'};
      if (!['x','y','xy'].includes(p.task) || !Array.isArray(p.scale_xy) ||
          !Array.isArray(p.geometry) || !Array.isArray(p.input_hw) || !Array.isArray(p.spacing_xy) ||
          !Array.isArray(p.lr_hw) || !Number.isFinite(p.normalization)) problem();
      return [
        p.task + ' · ×' + p.scale_xy.join(' / ×') + ' · ' + ({fixed:'固定倍率',swapped:'倍率换轴',random:'随机倍率'}[p.scale_mode] || ''),
        '例 ' + p.case_number + ' · 层 ' + p.slice + ' · 第 ' + p.step + ' 批 · ' + p.degradation_device,
        p.geometry.map(key => names[key]).join(' → ') || '无几何变换',
        (p.source === 'kspace' ? '复数 K → RSS' : p.family) +
          (p.cutoff == null ? '' : (p.random_cutoff ? ' · 随机截止 ' : ' · 截止 ') + InPlaneFlow.pct(p.cutoff)),
        p.noise_sigma ? 'σ ' + InPlaneFlow.pct(p.noise_relative) + ' × 峰值' : '未加噪',
        'LR ' + p.lr_hw.join(' × ') + ' → ' + p.input_hw.join(' × '),
        p.crop_xy ? '裁块起点 (x, y) = ' + p.crop_xy.join(', ') : '整图',
        'HR spacing (x, y) = ' + p.spacing_xy.join(', '),
        's = ' + p.normalization.toPrecision(6)
      ].join('\n');
    });
    return {labels, images:[],epoch, final:record.final};
  }

  async function load(files) {
    if (files.length !== 1 || files[0].size > 64*1024*1024) problem();
    const text = (await files[0].text()).trim();
    return text.startsWith('{') ? readRecords(text) : readReport(text);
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
    const {labels,images,epoch,final} = local || mockup();
    const size = labels.length;
    const diff = images.length === 3*size;
    id('delta-toggle').hidden = !diff;
    id('actual-toggle').hidden = !local || !images.length;
    id('clear-preview').hidden = !local;
    id('preview-error').textContent = '';
    id('preview-status').textContent = local ? '本地训练记录 · ' + size + ' 对' +
      (epoch ? ' · 第 ' + epoch + ' 轮' + (final ? ' · 已完成' : ' · 采样中') : '') :
      '合成仿体示意 · ' + InPlaneFlow.grid(view.nh,view.nw) + ' · ' +
      (InPlaneFlow.transforms.filter((_,i) => view.flips[i]).join(' → ') || '无几何变换');
    const table = element('table');
    table.className = local ? 'recorded' : 'illustration';
    table.classList.toggle('actual-size',id('actual').checked);
    const header = table.createTHead().insertRow();
    header.append(element('th','','任务与处理'));
    for (const label of labels) header.append(element('th','',label));
    const body = table.createTBody();
    for (const [row,title] of ['模型输入','HR 真值','绝对差 ×4'].entries()) {
      if (row*size >= images.length || (row === 2 && !id('delta').checked)) break;
      const tr = body.insertRow();
      tr.append(element('th','',title));
      for (let i=0;i<size;i++) {
        const image = images[row*size+i];
        const cell = tr.insertCell();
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
      ' 本地记录独立于演示参数。倍率按横 / 纵排列，层号与裁块坐标从 0 开始。' :
      (view.v.pairs ? '当前配置最多抽取 ' + view.v.pairs + ' 对。' : '设置 debug.input_pairs 大于 0 可开启训练预览。') +
      '仿体仅示意方向和配对关系。训练时，三任务且名额至少 3 对时按任务均分，余数随机分配。';
  }

  function update(data) {
    view = data;
    const active = !!data.v.pairs;
    id('debug-step')?.classList.toggle('enabled',active);
    const mini = id('debug-mini');
    mini?.replaceChildren();
    if (mini && active) {
      const n = data.v.dualOnly ? 1 : Math.min(data.v.pairs,3);
      for (let i=0;i<n*2;i++) mini.append(ModelDrawing.phantom('mini-'+i,i<n?2:0,i<n?2:0,data.flips));
      mini.style.setProperty('--count',n);
      mini.title = '上下配对示意';
    }
    id('view-preview').textContent = local ? '查看本地记录' :
      (data.debugAction || (active ? '训练输入核对 · ' + data.v.pairs + ' 对' : '训练输入核对 · 关闭'));
  }

  function mount() {
    const dialog = element('dialog');
    dialog.id = 'preview-dialog';
    dialog.setAttribute('aria-labelledby','preview-title');
    // Static structure only. Report data is inserted as text and PNG images.
    dialog.innerHTML = `
    <div class="preview-head">
      <h2 id="preview-title">训练输入核对 · Debug</h2>
      <button type="button" id="import-preview">打开本地预览</button>
      <input type="file" hidden accept=".json,.html" id="preview-files">
      <button type="button" id="close-preview" aria-label="关闭预览">关闭</button>
    </div>
    <p class="preview-guide">在运行目录选择 input_preview.html 查看真实图像，或选择 input_preview.json 查看实际参数。文件仅在本页读取。</p>
    <div id="preview-error" role="alert"></div>
    <div class="preview-head">
      <strong id="preview-status"></strong>
      <label id="actual-toggle"><input type="checkbox" id="actual"> 原始像素大小</label>
      <label id="delta-toggle"><input type="checkbox" id="delta"> 绝对差 ×4</label>
      <button type="button" id="clear-preview" hidden>移除本地记录</button>
    </div>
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
    id('clear-preview').onclick = () => { local = null; id('actual').checked = false; update(view); display(); };
    file.onchange = async () => {
      if (!file.files.length) return;
      try {
        local = await load(file.files);
        id('actual').checked = id('delta').checked = false;
        update(view);
        display();
      } catch { id('preview-error').textContent = '未能读取预览。请检查文件是否为完整的 input_preview.html 或 input_preview.json，且不超过 64 MB。'; }
      file.value = '';
    };
  }
  return {mount,update};
})();
