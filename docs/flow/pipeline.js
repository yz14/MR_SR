// Pure view data. All plans use the same sampling grid and device decisions.
const InPlaneFlow = (() => {
  'use strict';
  const grid = (h, w) => h + ' × ' + w;
  const shape = (n, h, w, channels = 1) => '[' + [n,channels,h,w].join(', ') + ']';
  const pct = value => Number((value * 100).toFixed(4)) + '%';
  // Keep compact percentages readable. Whenever rounding would change the
  // actual Fourier support, show the precise decimal percentage instead.
  function cutoffLabel(c,grids=[]) {
    const short = pct(c);
    const rounded = Number.parseFloat(short)/100;
    if (rounded === c) return short;
    if (rounded > 0 && !grids.some(([n,k]) => k>1 && cutoff(n,k,c) !== cutoff(n,k,rounded)))
      return '≈ ' + short;
    const [digits,e=0] = String(c).split('e');
    const [whole,frac=''] = digits.split('.');
    const raw = whole + frac, point = whole.length + Number(e) + 2;
    return (point <= 0 ? '0.' + '0'.repeat(-point) + raw :
      point >= raw.length ? raw.padEnd(point,'0') : raw.slice(0,point) + '.' + raw.slice(point))
      .replace(/^0+(?=\d)/,'') + '%';
  }
  const transforms = ['左右翻转','上下翻转','逆时针 90°'];
  // First excluded bin is ceil(LR_size * c / 2). Keep exact decimal edges
  // such as 0.14 × 100 / 2 out of the passband, just like frequency_limit().
  function cutoff(length, scale, c=1) {
    const [digits, exponent] = String(c).split('e');
    const places = (digits.split('.')[1]?.length || 0) - Number(exponent || 0);
    const numerator = BigInt(length) * BigInt(digits.replace('.',''));
    return Number((numerator - 1n) / (BigInt(2*scale) * 10n ** BigInt(places)));
  }
  const range = limit => limit ? '−' + limit + '～+' + limit : '仅 0';
  function bands(height,width,sx,sy,c) {
    const x = sx > 1 ? range(cutoff(width,sx,c)) : '';
    const y = sy > 1 ? range(cutoff(height,sy,c)) : '';
    return x && y && x !== y ? '横 ' + x + ' · 纵 ' + y : x || y;
  }
  const choices = {
    source: { label: '数据与退化', type: 'select', options: [
      ['F', 'F　幅度图频域截断'], ['B', 'B　幅度图分块平均'], ['K', 'K　真实复数频谱截断']
    ] },
    task: { label: '方向', options: [['xy', '双轴 xy'], ['x', '横向 x'], ['y', '纵向 y']] },
    scale: { label: '倍率', options: [['2', '×2'], ['4', '×4']] },
    patch: { label: '裁块', options: [['0', '整图'], ['64', '64 × 64']] }
  };

  function geometry(plan, selection) {
    const v = selection.record ? FlowRecords.view(selection) : selection;
    const {source,task:axis} = v;
    const sample = v.record ? FlowRecords.sample(v) : FlowExperiment.sample(v);
    const {x,y,H,W,cutoff:c,flips} = sample;
    const raw = source === 'K', block = source === 'B';
    const patch = Number(v.patch);
    const sx = axis.includes('x') ? x : 1;
    const sy = axis.includes('y') ? y : 1;
    const h = H/sy, w = W/sx;
    const nh = patch || H, nw = patch || W;
    const beforeH = flips[2] ? W : H, beforeW = flips[2] ? H : W;
    const onGPU = v.device === 'gpu' && !raw;
    const modelDevice = v.device === 'cpu' ? 'CPU' : 'GPU';
    const noise = v.record ? v.record.noise_sigma > 0 : v.noiseMax > 0 && v.noiseP > 0;
    const randomCut = !block && (v.record ? v.record.random_cutoff : !!v.range && v.range[0] !== v.range[1]);
    const caseScale = v.record && axis !== 'xy' ? FlowGrid.caseScale(v,v.record) : [x,y];
    const passbandGrids = [[W,sx],[H,sy],[nw,sx],[nh,sy]];
    const axes = {xy:'横 → 纵', x:'横向', y:'纵向'}[axis];
    return {
      ...sample, plan, selection, v, raw, block, axis, source, patch, sx, sy, h, w, nh, nw,
      beforeH,beforeW,c,caseScale,axes,noise,randomCut,cutoffLabel:cutoffLabel(c,passbandGrids),scale:FlowExperiment.scaleKey([sx,sy]),
      scaleTag:sample.variableScale ? '沿用本例倍率' : '',
      filterTag:randomCut ? (sample.variableScale ? '沿用本例参数' : '沿用本例截止') :
        sample.variableScale ? '沿用本例倍率' : '',
      onGPU, modelDevice, prepDevice:onGPU ? 'GPU' : 'CPU',
      transfer:onGPU ? '整例 HR → GPU' : modelDevice === 'GPU' ? '单批 LR、HR → GPU' : '',
      hrSize:grid(H,W), lrSize:grid(h,w), lrBatch:shape('N',h,w), hrBatch:shape('N',H,W),
      baseShape:shape('N',nh,nw), band:bands(H,W,sx,sy,c),
      order:{xy:'先横向、再纵向',x:'仅横向',y:'仅纵向'}[axis],
      steps:'行步长 ' + sy + '，列步长 ' + sx,
      precision:v.precision.toUpperCase(),
      taskMode:v.dualOnly ? '仅 xy' : '三任务等权',
      geometryActive: !raw && !!(v.record ? flips.some(Boolean) : v.flipX || v.flipY || v.rotate),
      spacing:v.record?.spacing_xy || (flips[2] ? [0.8,0.5] : [0.5,0.8])
    };
  }

  function setup(g) {
    const {v,raw,axis,hrSize,lrSize,beforeH,beforeW,flips} = g;
    const root = v.meta.root?.replace(/[\\/]+$/,'') || 'datasets_root';
    const list = [root,'数据集名','splits','train.txt'].join(root.includes('\\') ? '\\' : '/');
    const direction = {xy:'双轴 xy',x:'横向 x',y:'纵向 y'}[axis];
    const dims = grid(beforeH,beforeW);
    const rotate = flips[2] ? ' · 交换 H/W 与 dx/dy' : '';
    const mode = v.record ? ({random:'记录 · 随机倍率',swapped:'记录 · 换轴',fixed:'记录 · 固定倍率'}[v.record.scale_mode]) :
      g.variableScale ? (v.swap ? (g.swapped ? '每例随机 · 已换轴' : '每例随机 · 原轴') : '每例随机') : '';
    const applied = transforms.filter((_,i) => flips[i]).join(' → ');
    return {
      input:raw ? '原始复数 K 空间' : '高清幅度图 HR',
      dataset: (v.csv ? 'CSV' : v.meta.datasets.join(' + ') || '本地数据') + ' · ' + (v.meta.modality || '全部模态'),
      gridLabel:v.record ? '记录' : '示例',
      sourceShape:shape('S',beforeH,beforeW,raw ? 'C' : 1),
      readMode:'每轮打乱序列 · ' + (v.csv ? '清单读取' : raw ? 'HR 缓存优先' : '切片缓存优先') + (v.central ? ' · 中央 ≤ ' + v.central + ' 层' : ' · 全部切片') +
        (v.prefetch ? ' · 预读下一例' : ''),
      taskLabel:direction + ' · ' + (axis === 'xy' ? FlowExperiment.showScale(g.scale) :
        '×' + g.sx + ' / ×' + g.sy),
      scaleMode:mode,
      reduction:hrSize + ' → ' + lrSize,
      geometryLabel:raw ? '原始 K 空间 · 跳过' : g.geometryActive ?
        (applied || '本例未触发') + rotate : v.record ? '本例无变换' : '未开启',
      transforms:transforms.map((name,index) => ({name,prob:[v.flipX,v.flipY,v.rotate][index],active:flips[index]})),
      setupNotes:[
        ['读取路径', (v.csv ? '按 CSV 清单读取选中序列。' : '按 ' + list + ' 读取一例。' +
          (raw ? '从 kspace/*.h5 或复数 .npy 读取频谱，C 为线圈数，可为 1。命中 HR 缓存后仍需原始频谱生成 LR。' :
            '优先读取有效切片缓存，否则从 imgs/*.nii.gz 读取高清幅度图与像素间距。同名 K 空间优先。') +
          '分割标签暂不参与重建损失。') + '每轮先随机打乱训练序列的读取顺序。' +
          (v.prefetch ? '多例时 CPU 后台最多预读下一例，采样顺序不变。' : '当前同步读取。')],
        ['张量维度','按 [层数, 通道数, 高, 宽] 标注。S 为' +
          (v.central ? '选中的中央切片数，最多 ' + v.central + ' 层' : '整例层数') +
          '，N 为当前批实际层数。' + (v.record ? '从 LR 和采样倍率还原原图网格 ' : '示例矩阵 ') + dims +
          '。训练保留原网格，尺寸不兼容时预检报错。'],
        ['几何增强',raw ? '不翻转、不旋转。保留原采集方向与间距。独立 K 空间缺少物理间距时使用单位网格 (1, 1)。' :
          '整例依次独立抽取左右翻转、上下翻转、逆时针 90° 旋转。所有切片和任务共享变换，标签同步。旋转交换高宽和 dx、dy。' +
          (v.record ? '记录中的变换后 spacing (' + g.spacing.join(', ') + ')，预览未记录单位。' :
            '示例间距 (0.5, 0.8) → (' + g.spacing.join(', ') + ') mm。')],
        ['退化任务',(v.dualOnly ? '仅训练 xy。' : '每例为同组切片生成 x、y、xy 三组 LR，此处展示其中一组。') +
          (v.record ? '此处使用所选切片的实际倍率。' : v.scales.length ? '每例从 ' + v.scales.join('、') + ' 倍中抽一个等向倍率。' :
            v.swap ? '每例以 50% 概率交换两轴倍率，图像方向不变。' : '使用固定横纵倍率。') +
          '当前 [sx, sy] = [' + g.sx + ', ' + g.sy + ']，未退化轴保持原样。'],
        ['设备路径',g.onGPU ? 'CPU 读取干净影像，每例一次传到 GPU。几何增强、退化、加噪、配对归一化与训练都在 GPU。' :
          (raw ? '复数频谱截取、RSS 合成和加噪保留在 CPU。' : 'CPU 处理整例退化、加噪和配对归一化。') +
          (g.modelDevice === 'GPU' ? '按批传到 GPU，再升网格、裁块、前向和更新。' : '模型也在 CPU 上运行。')],
        ['预读与显存','CPU 预读和退化设备独立。GPU 分层仅限制临时张量，整例 HR 与各任务 LR 仍驻留显存。']
      ]
    };
  }

  function filter(g) {
    return {name:'低通滤波',
      summary:g.axes + ' · FFT → 保留 ' + g.band + ' → IFFT 取实部',
      short:'低通 ' + g.band, kind:g.filterTag,
      detail:g.order + '，沿每个退化轴做 FFT，保留 ' + g.band + '，其余置零。IFFT 取实部，保留正负号，仍为 ' + g.hrSize + '。'};
  }

  function magnitudeSteps(g) {
    const block = grid(g.sy, g.sx);
    const project = g.block ? {
      name: '分块平均', summary: `${block} 非重叠块 · 按均值回填`,
      detail: `每块为 ${block}（高 × 宽）。${g.order}，逐轴求均值并填回原位置，保留 ${g.hrSize} 网格。`
    } : filter(g);
    return [{...project,kind:project.kind || g.scaleTag}, {
      kind:g.scaleTag,
      name: '降采样', summary: `起点 (0, 0) · ${g.steps}`,
      detail: `从完整网格的第 0 行、第 0 列开始抽取，${g.steps}。${g.hrSize} → ${g.lrSize}。`
    }];
  }

  function kspaceSteps(g) {
    // Unlike F, truncate() directly slices an h-by-w rectangle of complex samples.
    const range = (length,side) => {
      const first = Math.floor(side / 2) - Math.floor(length / 2);
      return `${first}～${first + length - 1}`;
    };
    const divisor = Math.sqrt(g.sx * g.sy);
    const factor = Number.isInteger(divisor) ? `= ${divisor}` : `≈ ${divisor.toFixed(4)}`;
    return [
      { name: '中心截频', kind:g.scaleTag, summary: `各线圈同步截取 · ${g.hrSize} → ${g.lrSize}`,
        detail: `索引从 0 开始。保留行索引 ${range(g.h,g.H)}、列索引 ${range(g.w,g.W)} 的中心矩形，输出 ${shape('S', g.h, g.w, 'C')}。` },
      ...(g.c < 1 ? [{name:'带外置零',summary:'仅退化轴 · 保留 ' + g.band,
        kind:g.filterTag,detail:'在截取后的复数矩阵内按当前比例收窄通带，保持 LR 网格与视野。'}] : []),
      { name: '逆变换', summary: '逐线圈 · 中心化二维 IFFT',
        detail: '先将零频移至原点，执行正交归一化的二维 IFFT，再将图像中心移回。' },
      { name: 'RSS 合成', summary: '线圈幅度平方和开方 · C 通道 → 1 通道',
        detail: '在每个位置对各线圈的复数图像取幅度，平方求和后开方，合成单通道幅度图。' },
      { name: '校正幅值', kind:g.scaleTag, summary: `除数 √(${g.sx} × ${g.sy}) ${factor}`,
        detail: `合成图的每个像素都除以横、纵倍率乘积的平方根，除数为 √(${g.sx} × ${g.sy}) ${factor}。` }
    ];
  }

  function gaussianNoise({v}) {
    if (v.record) return {name:'高斯加噪',kind:'本层记录',
      summary:v.record.noise_sigma ? 'σ = ' + Number(v.record.noise_sigma.toPrecision(6)) +
        '（归一化前） · 峰值 × ' + pct(v.record.noise_relative) : '本层未加噪',
      detail:'归一化前 σ = ' + v.record.noise_sigma + '，相对干净 LR 单层峰值比例为 ' + v.record.noise_relative +
        '。归一化 LR 的 σ / s = ' + Number((v.record.noise_sigma / v.record.normalization).toPrecision(7)) +
        '。升网格会改变噪声的空间分布。'};
    const limits = v.noiseMin === v.noiseMax ? pct(v.noiseMax) : pct(v.noiseMin) + '～' + pct(v.noiseMax);
    return {
      name:'高斯加噪', kind:'每层随机',
      summary:'概率 ' + pct(v.noiseP) + ' · σ = 干净 LR 单层峰值 × ' + limits,
      detail:'每个任务、每张切片独立决定是否加噪。触发概率 ' + pct(v.noiseP) +
        '。σ 为该层干净 LR 最大绝对值乘以' + (v.noiseMin === v.noiseMax ? '固定比例 ' : '均匀抽取的比例 ') +
        limits + '。只对 LR 叠加零均值高斯噪声。'
    };
  }

  function observation(g) {
    const {plan,raw,block,v,H,W} = g;
    const degrade = [...plan.degrade(g), ...plan.augment(g)];
    const cutoffText = block ? '分块平均，无截频' : v.record ? (g.randomCut ? '随机截止 ' : '固定截止 ') + g.cutoffLabel : g.randomCut ?
      '每例随机截止 ' + v.range.map(pct).join('～') + ' · 示例 ' + g.cutoffLabel :
      '截止 ' + (g.c === 1 ? 'auto' : g.cutoffLabel);
    const refNote = raw ? '完整频谱 → IFFT → RSS' : '不做退化，不叠加噪声';
    return {
      lrVolume:shape('S',g.h,g.w), hrVolume:shape('S',H,W),
      referenceTitle:raw ? '合成高清图 HR' : '保留高清图 HR',
      refAction:raw ? '沿用完整频带' : g.geometryActive ? '与 LR 共用几何变换' : '沿用原始幅度图',
      refNote, degrade, cutoffText,
      degradeNotes:[
        ...degrade.map(op => [op.name,op.detail]),
        ...(!g.noise && !v.record ? [['高斯加噪','概率或强度上限为 0，当前关闭。']] : []),
        ...(!block ? [['截止比例',cutoffText + '。本例计算使用 c = ' + g.c + '。' + (g.randomCut ?
          '区间内均匀抽一次，同例所有任务共用。' : '') + '收窄频带不改变 LR 尺寸。未退化轴不滤波。']] : []),
        ...(g.onGPU ? [['分层处理','每次至多 ' + v.chunk + ' 层执行退化和加噪，沿 S 轴合并后再计算整例尺度。分层只减少临时张量，HR 和全部任务的 LR 仍驻留 GPU。']] : []),
        ['高清参考',raw ? '读取时复用有效缓存的干净 HR，未命中时用完整频谱做中心化二维 IFFT，再 RSS 合成。3B 展示真值来源。' :
          '保留分流前的 HR，同层配对，使用同一几何变换后的 spacing。']
      ]
    };
  }

  function batch(g) {
    const observed = g.noise || g.v.record ? '加噪处理后的整例 LR' : '整例 LR';
    return {
      normalization:g.v.record ? '整例尺度 s = ' + g.v.record.normalization.toPrecision(7) +
        ' → 第 ' + g.v.record.step + ' 批 → 配对归一化' : '按任务用' + observed + ' 计算尺度 → 例内打乱分批 → 配对归一化',
      batchNotes:[
        ['强度尺度',g.v.dualOnly ? '仅对 xy 计算。' : 'x、y、xy 各自计算一次。','s_' + g.axis + ' = max(' + observed + ' 的最大绝对值, 10⁻⁸)'],
        ['配对分批', '每例内部打乱切片，' + (g.v.dualOnly ? '' : '三个任务共享本批切片索引。') + '同层 LR 与 HR 分别除以该任务的尺度。N ≤ ' +
          g.v.batch + '，最后一批可能不足。' + (g.onGPU ? '训练批量与 GPU 退化层数独立。' : '')],
        ['窗口顺序',g.patch ? '每批先抽一组窗口坐标，按双轴倍率对齐，所有任务和切片共用。完整切片升网格后再应用该窗口。' : '使用整图，无需抽取窗口。']
      ]
    };
  }

  function liftSteps(g) {
    if (g.block) {
      const afterRows = grid(g.H, g.w);
      const ops = [];
      if (g.sy > 1) ops.push({name: '纵向复制', short: `纵向复制 ${g.sy} 次`,
        detail: `每行连续重复 ${g.sy} 次，${g.lrSize} → ${afterRows}。`});
      if (g.sx > 1) ops.push({name: '横向复制', short: `横向复制 ${g.sx} 次`,
        detail: `每列连续重复 ${g.sx} 次，${afterRows} → ${g.hrSize}。`});
      return ops;
    }
    return [
      { name: '插零升采样', short: '插零升采样',
        detail: `从 (0, 0) 开始，按${g.steps}填入归一化的 LR${g.raw ? ' 幅度图' : ''}，其余位置补零。${g.lrSize} → ${g.hrSize}。` },
      filter(g),
      { name: '校正幅值', short: `幅值 ×${g.sx * g.sy}`,
        detail: `每个像素乘以两轴倍率之积 ${g.sx} × ${g.sy} = ${g.sx * g.sy}，得到完整底图 ${g.hrBatch}。` }
    ];
  }

  function prepare(g) {
    const lift = g.plan.lift(g);
    return {
      lift, liftTitle: '升回目标网格', liftKind: g.filterTag || '固定',
      liftSize: `${g.lrSize} → ${g.hrSize}`,
      target: '归一化 HR 已在目标网格，无需插值',
      liftNotes: [
        ...lift.map(op => [op.name, op.detail]),
        ['成对处理', '底图和监督目标均为 ' + g.hrBatch + '。' +
          (g.patch ? '先在完整切片上升网格，之后才按窗口裁块。' : '当前使用完整切片。')]
      ]
    };
  }

  function crop(g) {
    function starts(length, step) {
      const last = length - g.patch;
      return last > 2 * step ? '0, ' + step + ', …, ' + last :
        Array.from({length: last / step + 1}, (_,i) => i * step).join(', ');
    }
    const coord = g.v.record?.crop_xy;
    const [cx,cy] = g.caseScale;
    const label = g.v.record && g.axis !== 'xy' ? '本例推定倍率' : '本例倍率';
    const aligned = g.H%cy === 0 && g.W%cx === 0 && !(g.patch%cx || g.patch%cy);
    const x = aligned && g.patch ? starts(g.W,cx) : '', y = aligned && g.patch ? starts(g.H,cy) : '';
    return {
      cropNotes:[
        ['倍率与方向',label + ' [横, 纵] = [' + cx + ', ' + cy + ']，当前 ' + g.axis + ' 任务使用 [' +
          g.sx + ', ' + g.sy + ']。' + (g.v.record && g.axis !== 'xy' ? '单轴记录只给出任务倍率，另一轴按配置和抽样方式推定。' : '')],
        ['窗口范围',!g.patch ? '整图直通，不抽取坐标。' : aligned ?
          '按本例双轴倍率对齐。行起点 y ∈ {' + y + '}，列起点 x ∈ {' + x + '}。同批所有任务和切片共用一次抽取的窗口。' :
          '记录与当前配置的网格不兼容，请核对实验文件。']
      ],
      cropKind:coord ? '本批记录' : g.patch === g.H && g.patch === g.W ? '唯一起点' : '逐批随机',
      cropText:g.patch ? '裁成 ' + grid(g.patch,g.patch) + '。' +
        (coord ? '行起点 y = ' + coord[1] + '，列起点 x = ' + coord[0] :
          '行起点按 ' + cy + '、列起点按 ' + cx + ' 对齐') + '。底图与 HR 共用窗口。' :
        '当前直通，未裁块。底图与 HR 均保留 ' + g.hrSize + ' 整图。'
    };
  }

  function predict(g) {
    return {
      model:g.plan.name, modelLabel:g.plan.label,
      baseLabel:'输入底图', conditions:'附采样条件与目标像素间距',
      outputShape:g.baseShape, targetShape:g.baseShape,
      debugText:g.v.record ? '第 ' + g.v.record.step + ' 批 · 模型前向前的输入与 HR' :
        g.v.pairs ? '首个实际训练轮次 · 随机保留至多 ' + g.v.pairs + ' 对输入与 HR' : '未开启 · 仅在训练时取样',
      debugAction:g.v.pairs ? '查看预览' : '预览说明'
    };
  }

  function objective({plan, raw, axis, v, taskMode}) {
    const weight = v.aux;
    const aux = !raw && plan.cornerTerms > 0 && weight > 0;
    const terms = axis === 'xy' ? 2 + plan.cornerTerms : 1;
    const reason = raw ? '真实 K 空间使用非线性 RSS 合成，关闭分量辅助监督。' :
      plan.cornerTerms ? '当前方案关闭了分量辅助监督。' : '当前对照模型仅输出重建图，不计算分量损失。';
    return {
      loss: aux ? '重建 L1 + ' + weight + ' × 分量 L1' : raw ? '仅重建 L1 · K 空间关闭辅助监督' : '仅重建 L1',
      updateTitle:'更新参数', update:taskMode + ' · ' + v.optimizer + ' · 初始 LR ' + v.lr +
        (v.clip ? ' · 裁剪 ' + v.clip : ''),
      lossNotes:[
        ['重建损失','对本批 N 张图的所有像素绝对差取平均，得到一个标量。','L_rec = mean(|SR − HR|)'],
        ['单任务损失',aux ? '当前 ' + axis + ' 任务共 ' + terms + ' 项辅助 L1，取均值。模型前向后从完整归一化 HR 提取目标' +
          (+v.patch ? '，再裁同一窗口。' : '。') :
          reason, aux ? 'L = L_rec + ' + weight + ' × L_aux' : 'L = L_rec'],
        ['反向传播',(v.dualOnly ? '只反传 xy 的完整损失。' : 'x、y、xy 的损失各除以 3，依次反传并累积。') +
          (v.precision === 'fp16' ? '使用动态损失缩放，先反缩放梯度。' : '') +
          (v.clip ? '全局梯度范数上限为 ' + v.clip + '。' : '') + '每批调用一次 ' + v.optimizer + ' 更新。'],
        ['训练预算',v.epochs + ' 轮 · ' + v.precision.toUpperCase() + ' · ' +
          (v.scheduler === 'none' ? '固定学习率' : '验证后调度 ' + v.scheduler) + '。混合精度下低精度张量做 FFT 前提升至 FP32。']
      ]
    };
  }

  function reference({plan,v,raw,selection}) {
    const [sx,sy] = FlowExperiment.scalePair(v.scale);
    const fixedCut = cutoffLabel(v.cutoff,[[selection.columns,sx],[selection.height,sy]]);
    return {
      evaluation:'默认双轴 ' + FlowExperiment.showScale(v.scale) + (selection.source === 'B' ? ' · 分块平均' : ' · 截止 ' + fixedCut) +
        '，关闭训练增强、加噪和裁块，FP32 整图分批预测。按患者汇总，以验证集平均前景 NRMSE 最低的轮次选模。',
      parameters:[
        ['评测与选模','按同一 LR 尺度归一化 SR 与 HR。整例 |HR| > 5% × max(|HR|) 为前景。计算前景 NRMSE、全图与前景 PSNR 以及全图 SSIM。先平均同一患者的序列，再对患者等权平均。' +
          (raw ? 'RSS 不做线性误差分解。' : '线性任务另算 known_rmse 和 corner_rmse，混合队列仅汇总共有指标。') +
          '评测不更新参数。只有 LR 时推理输出 SR 后结束。'],
        ['训练入口','main.py --config 实验.json。旧入口 --datasets 与 --model ' + plan.id +
          ' 仍可用。图示不改动训练文件。K 表示真实复数数据，配置使用 family F。'],
        ['截频规则','F 逐轴保留 2 × 倍率 × |k| < 轴长 × c，auto 对应 c = 1。K 先截中心矩形，c < 1 时通带外置零，升网格时对 RSS 幅度图使用 F 低通。B 不使用截止比例。'],
        ['倍率设置','固定倍率对应 --scale 2 2 等参数。random_scales（--train-scales 2 4）每例随机选择一个等向倍率，swap_axes（--swap-axes）以 50% 概率交换两轴倍率。两项互斥。'],
        ['增强与监督','--noise-max 0 关闭噪声，--auxiliary 0 关闭分量辅助监督。--patch 64 开启同窗裁块，窗口按本例选中的双轴倍率对齐。--dual-only 只训练 xy。'],
        ['序列与批次','--central 可限定中央层数。--batch-size 限定每批层数。' +
          (raw ? '原始复数观测使用 CPU。' : 'GPU 分层处理由 preprocessing.chunk_slices 控制。')],
        ['页面示例','配置给出随机分布，换一例仅演示一种可能结果。实际抽样与图像需查看运行目录的 input_preview.json 和 input_preview.html。']
      ],
      links:[
        ['图示使用说明','flow/README.md'],['实验配置','../configs/README.md'],['参数定义','../src/config/settings.py'],['旧命令行','../scripts/sr.py'],
        ['数据与强度尺度','../src/data/volumes.py'],['在线增强与预读','../src/data/online.py'],
        ['退化与升网格','../src/operators.py'],['复数 K 空间','../src/data/kspace.py'],
        ['人工预览','../src/input_preview.py'],['训练与损失','../src/training.py'],['当前模型',plan.file],['评测','../src/evaluation.py']
      ]
    };
  }

  const defaults = {
    choices, geometry,
    degrade: g => g.raw ? kspaceSteps(g) : magnitudeSteps(g),
    augment: g => g.noise || g.v.record ? [gaussianNoise(g)] : [],
    lift: liftSteps,
    stages: {setup, observation, batch, prepare, crop, predict, objective, reference}
  };

  function describe(plan, selection) {
    const context = plan.geometry(plan, selection);
    const stages = Object.values(plan.stages).map(stage => stage(context));
    return Object.assign({}, context, ...stages);
  }

  return {defaults, describe, shape, grid, cutoff, cutoffLabel, bands, pct, gaussianNoise, transforms};
})();
