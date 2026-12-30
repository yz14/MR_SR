// The forward graph follows src/models/ip001.py. Row order is the data dependency,
// while the array order below is the actual order of calls to the same Restorer.
const RelayView = (() => {
  'use strict';
  const paths = {
    ip001: ['c1', 'c2'], adaptive: ['c1', 'c2'], xy: ['c1'], yx: ['c2']
  };

  // Display the default build_model configuration. Repeated blocks have the
  // same layout, but only separate calls to the whole Restorer share weights.
  const width = 32, depth = 4, scaleFactor = 0.1;
  const conv = (input, output, k = 3, p = 1) => ({kind: 'conv', input, output, k, s: 1, p});
  const relu = {kind: 'act', label: '激活', value: 'ReLU'};
  const restorer = {
    width, depth, scaleFactor,
    head: conv(5, width), tail: conv(width, 1),
    block: [conv(width, width), relu, conv(width, width), {kind: 'scale', label: '缩放', value: '× ' + scaleFactor}]
  };
  const gateWidth = Math.min(width, 16);
  const gateLayers = [conv(4, gateWidth), relu, conv(gateWidth, 1, 1, 0), {kind: 'act', label: '激活', value: 'Sigmoid'}];

  function forward(model, axis) {
    const calls = [];
    function add(key, name, direction, from, result) {
      const band = key[0];
      const transpose = direction === 'y';
      const project = 'Π' + band;
      const route = transpose ? 'T → Rθ → r → T⁻¹' : 'Rθ → r';
      const input = from === 'base' ? 'b' : 'b + ' + from;
      calls.push({key, band, name, from, input, result, transpose,
        number: calls.length + 1, route: route + ' → ' + project,
        projected: result + ' = ' + project + (transpose ? '(T⁻¹r)' : '(r)')});
    }
    if (axis.includes('x')) add('u', '横向恢复', 'x', 'base', 'u');
    if (axis.includes('y')) add('v', '纵向恢复', 'y', 'base', 'v');
    if (axis === 'xy') {
      if (paths[model].includes('c1')) add('c1', '纵向接力', 'y', 'u', 'c₁');
      if (paths[model].includes('c2')) add('c2', '横向接力', 'x', 'v', 'c₂');
    }
    return calls;
  }

  function fusion(id, dual) {
    if (!dual) return {
      label: '单轴直出', weights: '', expression: '', note: '只恢复当前方向，其余残差分量为零。'
    };
    if (id === 'adaptive') return {
      label: '自适应融合', weights: 'w 与 1 − w', expression: 'Πc(w c₁ + (1−w) c₂)',
      note: '门控头逐像素计算 w。加权后再投影，去除混入的其他分量。'
    };
    if (id === 'ip001') return {
      label: '等权融合', weights: '50% + 50%', expression: 'Πc((c₁ + c₂) / 2)',
      note: '各取 50% 后再投影一次，权重固定，无门控。'
    };
    const chosen = id === 'xy' ? 'c₁' : 'c₂';
    return {label: '单路取值', weights: 'c = ' + chosen, expression: chosen,
      note: chosen + ' 已完成投影，直接作为 c。重建仍保留 u 和 v。'};
  }

  function describe(plan, selection) {
    const g = plan.geometry(plan, selection);
    const {block, raw, axis, scale, sx, sy, side, patch} = g;
    const dual = axis === 'xy';
    const calls = forward(plan.id, axis);
    const merge = fusion(plan.id, dual);
    const n = patch || side;
    const limit = InPlaneFlow.cutoff(n, scale);
    const range = '−' + limit + '～+' + limit;
    const train = ['x', 'y', 'xy'].map(task => {
      const route = forward(plan.id, task);
      return {task, count: route.length, supervised: route.map(op => op.result)};
    });
    const total = train.reduce((sum, task) => sum + task.count, 0);
    const bands = dual ? ['b', 'u', 'v', 'c'] : ['b', calls[0].key];
    const joint = block ? '双向' : '角区';
    const projection = block
      ? '按轴取块均值并回填。' + sy + ' × ' + sx + ' 块内的残差示例中，深色为正，浅色为负。'
      : (raw ? 'RSS 合成后，在幅度图上使用 F 投影。' : '') +
        (patch ? '窗口内按 ' + n + ' 点计算，' : '') +
        (dual ? '横纵两轴' : axis === 'x' ? '仅横轴' : '仅纵轴') + '的低通范围为 ' + range + '。';
    const aux = !raw && plan.auxWeight > 0;
    const loss = aux ? '重建 L1 + ' + plan.auxWeight + ' × 分量 L1 均值'
      : raw ? '仅重建 L1 · RSS 合成关闭分量监督' : '仅重建 L1';
    return {
      ...g, n, dual, calls, bands, train, merge, aux, loss, projection, total, joint,
      gate: dual && plan.id === 'adaptive',
      model: plan.name,
      summary: '模型前向 1 次 · 共享网络调用 ' + calls.length + ' 次',
      domain: block ? '块内分量示意' : raw ? '幅度图投影示意' : '频域投影示意',
      shapeTitle: patch ? '训练窗口' : '整图',
      inputShape: InPlaneFlow.shape('N', n, n, restorer.head.input),
      result: 'SR = ' + bands.join(' + '),
      context: dual ? 'b + u + v' : 'b',
      mergeNote: merge.note,
      boundary: block ? 'Pₓ 在每一行内按相邻列分组，Pᵧ 在每一列内按相邻行分组。求均值后回填到组内每个像素。'
        : 'Pₓ、Pᵧ 沿对应轴做 FFT → 保留 2 × 倍率 × |k| < 轴长 的频点 → IFFT 取实部。',
      targetNote: aux
        ? '分量目标来自 HR。双轴任务中，' + (paths[plan.id].length === 2
          ? 'c₁、c₂ 分别对同一个' + joint + '目标计算 L1。' : joint + '分量只监督保留的候选。') +
          (patch ? '辅助目标先在完整 HR 上投影，再同窗裁块。' : '')
        : (raw ? '多线圈 RSS 合成是非线性的，训练只比较最终 SR 和 HR。' : '当前辅助权重为 0。'),
      trainSize: patch ? n + ' × ' + n + ' 同窗裁块' : '整图 ' + g.hrSize,
      inferInput: 'LR ' + g.lrSize,
      inferOutput: 'SR ' + g.hrSize,
      trainSummary: '每批前向 3 次 · 共享网络调用 ' + total + ' 次',
      inferSummary: axis + ' 任务 · 共享网络调用 ' + calls.length + ' 次'
    };
  }

  return {describe, restorer, gateLayers};
})();
