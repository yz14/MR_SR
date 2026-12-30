// The forward graph follows src/models/ip001.py. Row order is the data dependency,
// while the array order below is the actual order of calls to the same Restorer.
const RelayView = (() => {
  'use strict';
  const paths = {
    ip001: ['c1', 'c2'], adaptive: ['c1', 'c2'], xy: ['c1'], yx: ['c2']
  };

  function backbone({width,depth,kernel,residual}) {
    const conv = (input,output,k=kernel) => ({kind:'conv',input,output,k,s:1,p:(k-1)/2});
    const relu = {kind:'act',label:'激活',value:'ReLU'};
    const gateWidth = Math.min(width,16);
    return {
      width, depth, scaleFactor:residual,
      head:conv(5,width), tail:conv(width,1),
      block:[conv(width,width),relu,conv(width,width),{kind:'scale',label:'缩放',value:'× ' + residual}],
      // Gate kernels are independent of the configurable Restorer.
      gateLayers:[conv(4,gateWidth,3),relu,conv(gateWidth,1,1),{kind:'act',label:'激活',value:'Sigmoid'}]
    };
  }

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

  function parameters(network,adaptive) {
    const count = op => op.kind === 'conv' ? (BigInt(op.input)*BigInt(op.k)**2n + 1n)*BigInt(op.output) : 0n;
    const chain = ops => ops.reduce((sum,op) => sum + count(op),0n);
    const shared = count(network.head) + count(network.tail) + BigInt(network.depth)*chain(network.block);
    const gate = adaptive ? chain(network.gateLayers) : 0n;
    return {shared,gate,total:shared + gate};
  }

  function equations(train,aux,weight) {
    const rows = train.map(({task,supervised}) => {
      const terms = supervised.map(name => 'L(' + name + ')');
      const mean = terms.length === 1 ? terms[0] : '(' + terms.join(' + ') + ') / ' + terms.length;
      return [task,'Lrec' + (aux ? ' + ' + weight + ' × ' + mean : '')];
    });
    rows.push(['合计',train.length === 1 ? 'Lxy' : '(Lx + Ly + Lxy) / 3']);
    return rows;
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
    const {block, raw, axis, sx, sy, patch, nh, nw, c, v} = g;
    const dual = axis === 'xy';
    const network = backbone(v);
    const calls = forward(plan.id, axis);
    const merge = fusion(plan.id, dual);
    const range = InPlaneFlow.bands(nh,nw,sx,sy,c);
    const train = (v.dualOnly ? ['xy'] : ['x','y','xy']).map(task => {
      const route = forward(plan.id, task);
      return {task, count:route.length, supervised:route.map(op => op.result)};
    });
    const total = train.reduce((sum, task) => sum + task.count, 0);
    const bands = dual ? ['b','u','v','c'] : ['b',calls[0].key];
    const joint = block ? '双向' : '角区';
    const jointTarget = block ? '双向残差' : '角区';
    const projection = block
      ? '按轴取块均值并回填。' + sy + ' × ' + sx + ' 块内的残差示例中，深色为正，浅色为负。'
      : (raw ? 'RSS 合成后使用 F 投影。' : '') +
        (patch ? '窗口 ' + patch + ' · ' : '') + (v.record ? '实际截止 ' : g.randomCut ? '示例截止 ' : '截止 ') + g.cutoffLabel +
        ' · ' + (dual ? '双轴' : axis === 'x' ? '横轴' : '纵轴') + '低通 ' + range;
    const aux = !raw && v.aux > 0;
    const loss = aux ? '重建 L1 + ' + v.aux + ' × 分量 L1 均值'
      : raw ? '仅重建 L1 · RSS 合成关闭分量监督' : '仅重建 L1';
    const inferX = v.inferAxis.includes('x') ? g.baseX : 1;
    const inferY = v.inferAxis.includes('y') ? g.baseY : 1;
    const inferenceCalls = forward(plan.id,v.inferAxis).length;
    const {height:fullH,columns:fullW} = selection;
    const count = parameters(network,plan.id === 'adaptive');
    const passband = block ? '块均值 ' + sy + ' × ' + sx : g.band;
    const grids = [
      ['3A · 退化前整图',g.hrSize,raw ? '中心矩形 ' + g.lrSize + (c < 1 ? ' · ' + passband : '') : passband],
      ['5A · 升网格后',g.hrSize,passband],
      ['7 · 模型内投影',InPlaneFlow.grid(nh,nw),block ? passband : range],
      ['8 · 分量真值',aux ? g.hrSize : '关闭',aux ? passband + (patch ? ' → 同窗裁块' : '') : '仅监督重建图']
    ];
    const applied = InPlaneFlow.transforms.filter((_,i) => g.flips[i]).join(' → ');
    const geometry = raw ? 'K 空间跳过几何增强' :
      applied || (g.geometryActive ? '本例未触发几何增强' : '无几何增强');
    return {
      ...g, network, dual, calls, bands, train, merge, aux, loss, projection, total, joint, jointTarget,
      grids, equations:equations(train,aux,v.aux),
      parameterLabel:'参数 ' + count.total.toLocaleString('en-US') + ' · 深度 ' + v.depth,
      parameterNote:'共享主干 ' + count.shared.toLocaleString('en-US') + ' 个参数' +
        (count.gate ? '，门控头 ' + count.gate.toLocaleString('en-US') + ' 个参数' : '') + '。含偏置，共享层只计一次。',
      gate:dual && plan.id === 'adaptive',
      model:plan.name,
      summary:'模型前向 1 次 · 共享网络调用 ' + calls.length + ' 次',
      domain:block ? '块内分量示意' : raw ? '幅度图投影示意' : '频域投影示意',
      shapeTitle:(v.record ? '记录' : '示例') + (patch ? '窗口' : '整图'),
      inputShape:InPlaneFlow.shape('N',nh,nw,network.head.input),
      result:'SR = ' + bands.join(' + '),
      context:dual ? 'b + u + v' : 'b',
      mergeNote:merge.note,
      boundary:block ? 'Pₓ 在每一行内按相邻列分组，Pᵧ 在每一列内按相邻行分组。求均值后回填到组内每个像素。'
        : 'Pₓ、Pᵧ 沿对应轴做 FFT → 保留 2 × 倍率 × |k| < 轴长 × ' + c + ' 的频点 → IFFT 取实部。' +
          (patch ? '整图升网格使用 ' + g.band + '，模型内部投影按裁块网格重算。' : ''),
      targetNote:aux
        ? '分量目标来自 HR。' + (v.dualOnly ? '当前双轴任务中，' : '双轴任务中，') +
          (paths[plan.id].length === 2 ? 'c₁、c₂ 分别对同一个' + jointTarget + '目标计算 L1。' :
            jointTarget + '只监督保留的候选。') +
          (patch ? '前向后在完整归一化 HR 上投影，再同窗裁块。' : '')
        : (raw ? 'RSS 合成是非线性的，训练只比较最终 SR 和 HR。' : '当前辅助权重为 0。'),
      trainSize:patch ? patch + ' × ' + patch + ' 同窗裁块' : '整图 ' + g.hrSize,
      inferInput:'LR ' + InPlaneFlow.grid(fullH/inferY,fullW/inferX),
      inferOutput:'SR ' + InPlaneFlow.grid(fullH,fullW),
      trainSummary:'每批前向 ' + train.length + ' 次 · 共享网络调用 ' + total + ' 次',
      updateRule:v.dualOnly ? '仅 xy 反传' : '等权累积梯度',
      optimizerLabel:v.optimizer + ' 更新 1 次',
      trainingNote:(v.dualOnly ? '仅反传 xy 的完整任务损失。' : '同批依次运行 x、y、xy，各任务损失除以 3 后反传。') +
        (v.clip ? '梯度范数上限 ' + v.clip + '。' : '') + '初始 LR ' + v.lr +
        (v.scheduler === 'none' ? '，固定学习率。' : '，每轮验证后执行 ' + v.scheduler + '。') +
        '旧命令行 --dual-only 只运行 xy，--auxiliary 0 关闭分量监督。',
      inferSummary:FlowExperiment.showScale(FlowExperiment.scaleKey([inferX,inferY])) +
        (selection.source === 'B' ? ' · 分块平均' : ' · 截止 ' +
          InPlaneFlow.cutoffLabel(v.cutoff,[[fullW,inferX],[fullH,inferY]])),
      inferCalls:'每批前向 1 次 · Rθ × ' + inferenceCalls,
      inferNote:(v.record ? '推理尺寸沿用配置示例。' : '') + (v.inferAxis === 'xy' ? '默认按配置双轴验证与推理。' :
        '单轴仅用于独立推理演示，验证仍用双轴 ' + FlowExperiment.showScale(v.scale) + '。') +
        '验证与推理使用 FP32。仅输入 LR 与采样条件，独立推理的 --spacing 填目标 HR 的横、纵间距。关闭增强、随机退化和裁块，整例归一化后分批整图预测，回 CPU 拼接并恢复原强度。',
      augmentationNote:geometry + ' · ' + (v.record ? (g.noise ? 'LR 加噪 σ = ' + Number(v.record.noise_sigma.toPrecision(6)) + '（归一化前）' : '本层未加噪') :
        g.noise ? '逐层加噪概率 ' + InPlaneFlow.pct(v.noiseP) : '未加噪'),
      inputNote: axis + ' · ×' + sx + ' / ×' + sy + ' · ' + g.modelDevice + ' · ' + g.precision + ' 训练 · ' +
        (g.onGPU ? '整例传入 GPU' : g.modelDevice === 'GPU' ? 'CPU 退化后按批传输' : 'CPU 退化')
    };
  }
  return {describe, backbone, parameters};
})();
