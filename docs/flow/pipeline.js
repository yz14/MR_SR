// Pure view data for the current --datasets training path. No DOM or I/O.
const InPlaneFlow = (() => {
  'use strict';

  const grid = (h, w) => `${h} × ${w}`;
  const shape = (n, h, w, channels = 1) => `[${n}, ${channels}, ${h}, ${w}]`;
  // Sampling._project keeps 2 * scale * |k| < length, evaluated on the active grid.
  const cutoff = (length, scale) => Math.ceil(length / (2 * scale)) - 1;
  const choices = {
    source: { label: '数据与退化', type: 'select', options: [
      ['F', 'F　幅度图频域截断'], ['B', 'B　幅度图方块平均'], ['K', 'K　真实复数频谱截断']
    ] },
    task: { label: '方向', options: [['xy', '双轴 xy'], ['x', '横向 x'], ['y', '纵向 y']] },
    scale: { label: '倍率', options: [['2', '×2'], ['4', '×4']] },
    patch: { label: '裁块', options: [['0', '整图'], ['64', '64 × 64']] }
  };

  function geometry(plan, selection) {
    const {source, task: axis} = selection;
    const side = plan.side;
    const scale = Number(selection.scale);
    const patch = Number(selection.patch);
    const sx = axis.includes('x') ? scale : 1;
    const sy = axis.includes('y') ? scale : 1;
    const h = side / sy, w = side / sx;
    const limit = cutoff(side, scale);
    return {
      plan, selection, source, axis, scale, patch, side, sx, sy, h, w,
      raw: source === 'K', block: source === 'B',
      hrSize: grid(side, side), lrSize: grid(h, w),
      lrBatch: shape('N', h, w), hrBatch: shape('N', side, side),
      baseShape: shape('N', patch || side, patch || side),
      band: `−${limit}～+${limit}`,
      order: {xy: '先横向、再纵向', x: '仅横向', y: '仅纵向'}[axis],
      steps: `行步长 ${sy}，列步长 ${sx}`
    };
  }

  function setup({raw, side, axis, scale, hrSize, lrSize}) {
    const direction = {xy: '双轴 xy', x: '横向 x', y: '纵向 y'}[axis];
    const change = {xy: '宽、高各', x: '宽度', y: '高度'}[axis];
    return {
      input: raw ? 'train.txt → 复数频谱' : 'train.txt → 高清幅度图',
      sourceShape: shape('S', side, side, raw ? 'C' : 1),
      taskLabel: `${direction} · 固定 ×${scale}`,
      reduction: `${hrSize} → ${lrSize}`,
      setupNotes: [
        ['读取路径', '按 datasets/数据集名/splits/train.txt 读取一例。' + (raw
          ? '从 kspace/*.h5 或复数 .npy 读取频谱，C 是线圈数。'
          : '从 imgs/*.nii.gz 读取高清幅度图和像素间距。') + '同名 K 空间优先，分割标签暂不参与训练。'],
        ['张量维度', '按 [层数, 通道数, 高, 宽] 标注。S 是本次读取的切片总数，N 是当前批次的切片数。网格图示意同一视野下的相对采样密度。'],
        ['退化任务', `默认每例都生成 x、y、xy 三组 LR。图中展示${direction} 任务，${change}缩小至原来的 1/${scale}，切片数不变。`]
      ]
    };
  }

  // Both reduction and lifting use this low-pass operation, independently per axis.
  function filter(g) {
    const axes = {xy: '横 → 纵', x: '横向', y: '纵向'}[g.axis];
    return {
      name: '低通滤波', summary: `${axes} · FFT → 保留 ${g.band} → IFFT 取实部`,
      short: `低通 ${g.band}`,
      detail: `${g.order}，每个退化轴分别做 FFT，将频率索引 ${g.band} 以外的分量置零，再做 IFFT 取实部。保留正负号，尺寸仍为 ${g.hrSize}。`
    };
  }

  function magnitudeSteps(g) {
    const block = grid(g.sy, g.sx);
    const project = g.block ? {
      name: '分块平均', summary: `${block} 非重叠块 · 按均值回填`,
      detail: `每块为 ${block}（高 × 宽）。${g.order}，逐轴求均值并填回原位置，保留 ${g.hrSize} 网格。`
    } : filter(g);
    return [project, {
      name: '降采样', summary: `起点 (0, 0) · ${g.steps}`,
      detail: `从完整网格的第 0 行、第 0 列开始抽取，${g.steps}。${g.hrSize} → ${g.lrSize}。`
    }];
  }

  function kspaceSteps(g) {
    // Unlike F, truncate() directly slices an h-by-w rectangle of complex samples.
    const range = length => {
      const first = Math.floor(g.side / 2) - Math.floor(length / 2);
      return `${first}～${first + length - 1}`;
    };
    const divisor = Math.sqrt(g.sx * g.sy);
    const factor = Number.isInteger(divisor) ? `= ${divisor}` : `≈ ${divisor.toFixed(4)}`;
    return [
      { name: '中心截频', summary: `各线圈同步截取 · ${g.hrSize} → ${g.lrSize}`,
        detail: `索引从 0 开始。保留行索引 ${range(g.h)}、列索引 ${range(g.w)} 的中心矩形，输出 ${shape('S', g.h, g.w, 'C')}。` },
      { name: '逆变换', summary: '逐线圈 · 中心化二维 IFFT',
        detail: '先将零频移至原点，执行正交归一化的二维 IFFT，再将图像中心移回。' },
      { name: 'RSS 合成', summary: '线圈幅度平方和开方 · C 通道 → 1 通道',
        detail: '在每个位置对各线圈的复数图像取幅度，平方求和后开方，合成单通道幅度图。' },
      { name: '校正幅值', summary: `除数 √(${g.sx} × ${g.sy}) ${factor}`,
        detail: `合成图的每个像素都除以横、纵倍率乘积的平方根，除数为 √(${g.sx} × ${g.sy}) ${factor}。` }
    ];
  }

  function gaussianNoise({plan}) {
    const range = `0～${plan.noiseMax * 100}%`;
    return {
      name: '高斯加噪', kind: '逐层随机',
      summary: `σ 为单层干净 LR 绝对峰值的 ${range}`,
      detail: `噪声均值为 0。每个任务的每层切片独立从 ${range} 均匀抽取比例 u，标准差 σ = u × 该层干净 LR 的最大绝对值。仅向 LR 加噪。`
    };
  }

  function observation(g) {
    const {plan, raw, side} = g;
    const degrade = [...plan.degrade(g), ...plan.augment(g)];
    const refNote = raw ? '逐线圈 IFFT → RSS 合成' : '不做退化或加噪';
    return {
      lrVolume: shape('S', g.h, g.w), hrVolume: shape('S', side, side),
      referenceTitle: raw ? '合成高清图 HR' : '保留高清图 HR',
      refAction: raw ? '使用完整频谱' : '沿用原始幅度图', refNote, degrade,
      degradeNotes: [
        ...degrade.map(op => [op.name, op.detail]),
        ['高清参考', raw ? '对各线圈的完整频谱做中心化二维 IFFT，再通过 RSS 合成 HR。此路径不截频、不加噪。' : '保留原始网格和像素值。同一层的 HR 和 LR 始终配对。']
      ]
    };
  }

  function batch(g) {
    const observed = g.plan.noiseMax ? '加噪后的整例 LR' : '整例 LR';
    return {
      normalization: `按任务用${observed} 计算尺度 → 打乱分批 → 配对归一化`,
      batchNotes: [
        ['强度尺度', 'x、y、xy 三个任务各自计算一次。', `s_${g.axis} = max(${observed} 的最大绝对值, 10⁻⁸)`],
        ['配对分批', '仅在当前序列内随机打乱切片索引。按同一组索引取出 LR 和 HR，再同时除以该任务的尺度。最后一批的实际层数 N 可能小于批量上限。']
      ]
    };
  }

  function liftSteps(g) {
    if (g.block) {
      const afterRows = grid(g.side, g.w);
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
      lift, liftTitle: '升回目标网格', liftKind: '固定',
      liftSize: `${g.lrSize} → ${g.hrSize}`,
      target: '归一化 HR 已在目标网格，无需插值',
      liftNotes: [
        ...lift.map(op => [op.name, op.detail]),
        ['成对处理', `底图和监督目标均为 ${g.hrBatch}。先在完整切片上升网格，之后才按窗口裁块。`]
      ]
    };
  }

  function crop(g) {
    // crop_window receives the original two-axis operator even for an x- or y-only task.
    return {
      cropText: g.patch
        ? `裁成 ${grid(g.patch, g.patch)}。行、列起点各从 0, ${g.scale}, …, ${g.side - g.patch} 抽取。底图、HR 与可用的辅助目标共用窗口。`
        : `当前直通，未裁块。底图与 HR 均保留 ${g.hrSize} 整图。`
    };
  }

  function predict(g) {
    return {
      model: g.plan.name, modelLabel: g.plan.label,
      baseLabel: '输入底图', conditions: '附采样条件与目标像素间距',
      outputShape: g.baseShape, targetShape: g.baseShape
    };
  }

  function objective({plan, raw, axis}) {
    const weight = plan.auxWeight;
    const aux = !raw && plan.cornerTerms > 0 && weight > 0;
    const terms = axis === 'xy' ? 2 + plan.cornerTerms : 1;
    const reason = raw ? '真实 K 空间采用非线性 RSS 合成，训练时关闭分量辅助监督。'
      : plan.cornerTerms ? '当前方案关闭了分量辅助监督。' : '当前对照模型仅输出重建图，不计算分量损失。';
    return {
      loss: aux ? `重建 L1 + ${weight} × 分量 L1` : raw ? '仅重建 L1 · K 空间关闭辅助监督' : '仅重建 L1',
      updateTitle: '更新参数', update: '三任务等权 · 每批一次 Adam',
      lossNotes: [
        ['重建损失', '对本批 N 张图中所有像素的绝对差取平均，得到一个标量。', 'L_rec = mean(|SR − HR|)'],
        ['单任务损失', aux
          ? `辅助损失为当前 ${axis} 任务可监督的 ${terms} 项分量 L1 的平均值。目标从完整的归一化 HR 提取，再取同一窗口。`
          : reason, aux ? `L = L_rec + ${weight} × L_aux` : 'L = L_rec'],
        ['反向传播', '将 x、y、xy 的损失各除以 3，依次反向传播并累积梯度，每批使用 Adam 更新一次参数。']
      ]
    };
  }

  function reference({plan}) {
    return {
      evaluation: '固定方向与倍率，关闭随机加噪和训练裁块。整图预测后与同尺度 HR 计算 NRMSE、PSNR 和 SSIM，按患者汇总，不更新参数。只有 LR 时，推理在输出 SR 后结束。',
      parameters: [
        ['训练入口', `示例对应 --datasets 和 --model ${plan.id}。默认 --scale 2 2，控件只切换展示。--dual-only 仅训练双轴任务，直接用该任务的损失更新。`],
        ['截频规则', 'F 按轴保留满足 2 × 倍率 × |频率索引| < 轴长 的频率。截止位置不随机浮动，倍率为 1 的轴不滤波。K 先截取中心矩形，升网格时对合成幅度图使用 F 的低通滤波。'],
        ['随机倍率', '--train-scales 2 4 每例随机选择 ×2 或 ×4。--swap-axes 以 50% 概率交换两轴的不等倍率。两项互斥。'],
        ['增强与监督', '--noise-max 0 关闭噪声，--auxiliary 0 关闭分量辅助监督。--patch 64 开启裁块，三个任务共用按双轴倍率对齐的窗口。'],
        ['序列与批次', '默认读取完整序列。使用 --central 时，S 只统计实际读取的中心层。--batch-size 指定每批最多取多少层。']
      ],
      links: [
        ['训练参数', '../scripts/sr.py'], ['数据读取与强度尺度', '../src/data/volumes.py'],
        ['退化与升网格', '../src/operators.py'], ['复数 K 空间', '../src/data/kspace.py'],
        ['训练与损失', '../src/training.py'], ['当前模型', plan.file], ['评测', '../src/evaluation.py']
      ]
    };
  }

  const defaults = {
    side: 256, noiseMax: 0.01, auxWeight: 0.1, choices, geometry,
    degrade: g => g.raw ? kspaceSteps(g) : magnitudeSteps(g),
    augment: g => g.plan.noiseMax ? [gaussianNoise(g)] : [],
    lift: liftSteps,
    stages: {setup, observation, batch, prepare, crop, predict, objective, reference}
  };

  function describe(plan, selection) {
    const context = plan.geometry(plan, selection);
    const stages = Object.values(plan.stages).map(stage => stage(context));
    return Object.assign({}, context, ...stages);
  }

  return {defaults, describe, shape, grid, cutoff, gaussianNoise};
})();
