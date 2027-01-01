// Shared experiment details and short-lived, same-tab navigation context.
const FlowSummary = (() => {
  'use strict';
  const {element} = FlowControls;
  const key = 'mr-sr:flow:next';
  // One hand-off per tab. Never put paths, records or dataset names in the URL.
  // No HTML/image bytes, case/slice identifiers or file paths go into storage.
  function transfer(link,meta,p,warning=false) {
    const dest = new URL(link.href);
    const {root,csvRoot,...info} = meta;
    info.datasets = meta.datasets.map(name => name.split(/[\\/]/).at(-1));
    if (p) dest.searchParams.set('playback','1');
    try {
      const token = crypto.randomUUID();
      let record = null;
      if (p) {
        record = {warning:!!(warning || p.warning)};
        for (const name of ['task','source','geometry','spacing_xy','family','scale_xy','scale_mode',
          'random_cutoff','cutoff','noise_relative','noise_sigma','normalization','lr_hw','input_hw',
          'crop_xy','degradation_device','step']) record[name] = p[name];
      }
      sessionStorage.setItem(key,JSON.stringify({token,meta:info,record,created:Date.now()}));
      dest.searchParams.set('context',token);
    } catch { /* Offline policies can disable storage. The normal parameter link still works. */ }
    link.href = dest.href;
  }
  function receive(query) {
    const token = query.get('context');
    if (!token) return null;
    try {
      const item = JSON.parse(sessionStorage.getItem(key));
      if (item?.token !== token) return null;
      sessionStorage.removeItem(key);
      if (!Number.isFinite(item.created) || Date.now()-item.created > 60000) return null;
      if (!Array.isArray(item.meta?.datasets) || typeof item.meta?.source !== 'string') return null;
      if (item.record) FlowRecords.validate({...item.record,case_number:1,slice:0});
      return item;
    } catch { return null; }
  }

  function devices(v) {
    const train = v.device === 'cpu' ? 'CPU' : 'GPU';
    const prep = v.device === 'gpu' && v.source !== 'K' ? 'GPU' : 'CPU';
    return [train,prep];
  }
  function deviceTable(v) {
    const main = element('div','device-matrix');
    const table = element('table');
    const [train,prep] = devices(v);
    const profiles = [
      ['CPU 训练','CPU','CPU'],['按批传输','GPU','CPU'],['整例退化','GPU','GPU'],['K + GPU','GPU','CPU']
    ];
    const active = train === 'CPU' ? 0 : v.source === 'K' ? 3 : prep === 'GPU' ? 2 : 1;
    const rows = [['阶段',...profiles.map(p=>p[0])],['文件读取',...profiles.map(()=>'CPU')],
      ['几何增强',...profiles.map((p,i) => i===3 || i===active && v.source==='K' ? '跳过' : p[2])],
      ['退化、加噪、归一化',...profiles.map(p=>p[2])],
      ['升网格、裁块',...profiles.map(p=>p[1])],['模型、损失',...profiles.map(p=>p[1])]];
    rows.forEach((r,i) => {
      const row = table.insertRow();
      r.forEach((word,j) => row.append(element(i && j ? 'td':'th',j === active+1 ? 'selected':'',word)));
    });
    main.append(table);
    return main;
  }

  const yes = v => v ? '开启':'关闭';
  const fmt = v => Array.isArray(v) ? v.join(' / ') || '未设置' : v == null ? '关闭' :
    typeof v === 'boolean' ? yes(v) : String(v);
  const labels = {
    model:'方案',task:'展示任务',inferAxis:'独立推理',source:'数据分支',width:'宽度',depth:'深度',kernel:'卷积核',
    residual:'残差缩放',device:'执行路径',precision:'精度',patch:'裁块边长',scale:'配置倍率',height:'示例高',
    columns:'示例宽',flipX:'左右翻转',flipY:'上下翻转',rotate:'90° 旋转',scales:'随机倍率',swap:'倍率换轴',
    range:'随机截止',cutoff:'固定截止',noiseP:'加噪概率',noiseMin:'噪声下限',noiseMax:'噪声上限',pairs:'核对对数',
    central:'中央切片',epochs:'总轮数',batch:'每批层数',prefetch:'预读',chunk:'退化层数',aux:'辅助权重',
    lr:'学习率',optimizer:'优化器',scheduler:'调度器',clip:'梯度裁剪',dualOnly:'仅训练 xy'
  };
  function describe(plan,v,shown) {
    const m = v.meta, o = m.optimizer, schedule = m.scheduler;
    const [train,prep] = devices(shown);
    const delta = Object.keys(labels).filter(k => JSON.stringify(v.origin[k]) !== JSON.stringify(v[k]))
      .map(k => [labels[k],fmt(v.origin[k]) + ' → ' + fmt(v[k])]);
    const structural = ['model','width','depth','kernel','residual'].some(k => v[k] !== v.origin[k]) ||
      !!m.initialModel && m.initialModel !== v.model;
    const init = !m.group ? '未随链接传递' : m.resume ? '从训练快照续训' :
      m.warm ? '用 IP-001 权重初始化 Adaptive' : '从头训练';
    const snapshotChanged = (m.warm || m.resume) && structural;
    const resumeChanged = m.resume && (snapshotChanged || FlowAudit.history(v).length ||
      Object.keys(labels).some(k => !['task','inferAxis','height','columns','pairs','prefetch','epochs'].includes(k) &&
        JSON.stringify(v[k]) !== JSON.stringify(v.origin[k])) || m.resumed >= v.epochs);
    const start = m.resume ? (m.resumed != null && !resumeChanged ? '第 ' + (m.resumed+1) + ' 轮起' :
      '起点待核对') : m.group ? '第 1 轮起' : '起点未知';
    const pct = InPlaneFlow.pct;
    const network = plan.architecture ? plan.name + ' · ' + plan.label : plan.name;
    const sameOptimizer = o?.name === v.optimizer;
    const optDetails = !o ? '未随链接传递' : !sameOptimizer ? '演示切换仅改变优化器名称' :
      (o.name === 'SGD' ? 'momentum ' + o.momentum + ' · Nesterov ' + yes(o.nesterov) :
        'β ' + o.betas.join(' / ') + ' · ε ' + o.eps) + ' · weight_decay ' + o.weight_decay;
    const scheduleDetails = v.scheduler === 'none' ? '固定学习率' : schedule?.name === v.scheduler ?
      v.scheduler + ' · ' + Object.entries(schedule).filter(([k]) => k !== 'name')
        .map(([k,x]) => k + ' ' + x).join(' · ') : v.scheduler + ' · 仅演示调度类型';
    const groups = [
      ['数据与采样',[
        ['数据来源',v.csv ? 'CSV 清单' : m.datasets.join(' + ') || '本地数据'],
        ['模态',m.modality || (m.group ? '全部' : '未随链接传递')],
        ...(m.root ? [[v.csv ? '清单路径' : '数据集目录',m.root]] : []),
        ...(m.csvRoot ? [['数据根目录',m.csvRoot]] : []),
        ['切片范围',(v.central ? '中央 ≤ ' + v.central + ' 层' : '全部切片') + ' · 预读' + yes(v.prefetch)],
        ['示例高 × 宽',v.height + ' × ' + v.columns + ' · 旋转前'],
        ['配置倍率',FlowExperiment.showScale(v.scale) + ' · ' + (v.scales.length ?
          '逐例抽取 ' + v.scales.join('、') : v.swap ? '50% 换轴' : '固定')],
        ['截止比例',v.source === 'B' ? '不使用' : '固定 ' + v.cutoff + (v.range ? ' · 训练 ' + v.range.join('～') : '')],
        ['几何概率',shown.source === 'K' ? '原始 K 空间跳过' :
          '左右 ' + pct(v.flipX) + ' · 上下 ' + pct(v.flipY) + ' · 旋转 ' + pct(v.rotate)],
        ['逐层噪声',!v.noiseP || !v.noiseMax ? '关闭' :
          '概率 ' + pct(v.noiseP) + ' · 峰值 × ' + pct(v.noiseMin) + '～' + pct(v.noiseMax)],
        ['窗口',v.patch === '0' ? '整图' : v.patch + ' × ' + v.patch + ' · 同批共用']
      ]],
      ['运行与复现',[
        ['实验',(m.group ? m.group + ' / ' : '') + v.name],
        ['随机种子',m.seed ?? '未知'],
        ['运行设置',m.threads ? 'CPU 线程 ' + m.threads + ' · 确定性算法' + yes(m.deterministic) : '未随链接传递'],
        ['原配置策略',m.device ? m.device + ' · 退化 ' + (v.origin.modelPolicy ? 'model' : 'cpu') : '未随链接传递'],
        ['当前设备','训练 ' + train + ' · 退化 ' + prep + ' · ' + (v.autoPrecision ? '自动 → ' : '') + v.precision.toUpperCase()],
        ['分层退化',prep === 'GPU' ? '每次 ≤ ' + v.chunk + ' 层' : '当前不分层'],
        ['人工核对',v.pairs ? '首个实际训练轮次，至多 ' + v.pairs + ' 对' : '关闭']
      ]],
      ['模型与优化',[
        ['模型',network],['主干','宽 ' + v.width + ' · 深 ' + v.depth + ' · 核 ' + v.kernel + ' · 缩放 ' + v.residual],
        ['任务', (v.dualOnly ? '仅 xy' : 'x / y / xy 等权') + ' · 每批 ≤ ' + v.batch + ' 层'],
        ['辅助权重',shown.source === 'K' || !plan.cornerTerms ? '当前分支关闭' : v.aux],
        ['优化器',v.optimizer + ' · 初始 LR ' + v.lr],['优化参数',optDetails],
        ['梯度裁剪',fmt(v.clip)],['调度器',scheduleDetails]
      ]],
      ['训练与选模',[
        [m.warm || m.resume ? '原配置初始化' : '初始化',init],
        ...(snapshotChanged || resumeChanged ? [['兼容性',snapshotChanged ?
          '当前演示结构与原配置不同，未验证权重兼容性。' : '续训设置存在差异，请重新预检快照兼容性。']] : []),
        ['训练轮次',start + ' · 总计 ' + v.epochs + ' 轮'],
        ...(m.inference?.length ? [['原配置整例推理',m.inference.join(' · ')],
          ['适用范围','真实 K 空间 · 18 层 · 256 × 256 · 仅评估与推理']] : []),
        ['选模指标','验证集患者平均前景 NRMSE 最低'],
        ['保存策略',m.group ? 'best.pt ' + yes(m.best) + ' · last.pt ' + yes(m.last) +
          (m.interval ? ' · 每 ' + m.interval + ' 轮存档' : '') : '未随链接传递'],
        ...(m.resume && !m.run ? [['续训起点','同时载入该运行的 training.json 可查看实际起点。']] : [])
      ]]
    ];
    if (v.autoPrecision !== v.origin.autoPrecision) delta.push(['自动混合精度',yes(v.origin.autoPrecision) + ' → ' + yes(v.autoPrecision)]);
    if (delta.length) groups.unshift(['演示改动 · ' + delta.length + ' 项',delta]);
    return groups;
  }

  function create(open) {
    const dialog = element('dialog','experiment-summary');
    dialog.id = 'experiment-summary';
    dialog.setAttribute('aria-labelledby','summary-title');
    const heading = element('div','preview-head');
    const title = element('h2','','实验摘要');
    title.id = 'summary-title';
    const close = element('button','','关闭');
    close.onclick = () => dialog.close();
    const source = element('strong','source-badge');
    heading.append(title,source,close);
    const content = element('div','summary-cards');
    const deviceBox = element('div');
    const note = element('p');
    const checks = element('div');
    checks.id = 'summary-checks';
    dialog.append(heading,note,checks,content,deviceBox);
    document.body.append(dialog);
    open.onclick = () => { dialog.showModal(); dialog.scrollTop=0; };
    return {update(plan,v,shown) {
      source.textContent = v.meta.source;
      note.textContent = (v.record ? '回放中。下方为当前实验设置，实际输入参数见核对窗口。' :
        '摘要显示当前配置和临时调整。图示抽样独立于训练种子。') + '设备与真实数据仍需运行 --check 预检。';
      const groups = describe(plan,v,shown);
      content.replaceChildren(...groups.map(([heading,rows]) => {
        const card = element('section',heading.startsWith('演示') ? 'differences':'');
        const list = element('dl');
        rows.forEach(([k,text]) => list.append(element('dt','',k),element('dd','',text)));
        card.append(element('h3','',heading),list);
        return card;
      }));
      deviceBox.replaceChildren(element('h3','','设备流转 · 高亮为当前路径'),deviceTable(shown),
        element('p','','CPU 后台预读与退化设备独立。GPU 分层只减少中间张量，整例 HR 和各任务 LR 仍驻留显存。真实 K 在 CPU 退化并跳过几何增强。'));
      document.getElementById('device-reference')?.replaceChildren(deviceTable(shown));
    }};
  }
  return {create,transfer,receive};
})();
