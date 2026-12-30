// Relay-specific presentation. Selection changes only the explanation, never the forward pass.
(() => {
  'use strict';
  const {id, element} = ModelPage;
  const {wire, phantom, blockPattern, spectrum, operation, operationChain, residualBlock} = ModelDrawing;

  const graph = id('graph');
  const description = {
    b: ['底图', 'LR 升网格'],
    u: ['横向条带', 'Πu = Qₓ Pᵧ'],
    v: ['纵向条带', 'Πv = Pₓ Qᵧ'],
    c: ['角区', 'Πc = Qₓ Qᵧ']
  };

  function tile(view, band) {
    const {nh, nw, sx, sy, c} = view;
    return view.block ? blockPattern(band, sx, sy) : spectrum(band, nh, sx, sy, c, nw);
  }

  // Cap the miniature only. The labels and expanded layer always use the full configuration.
  let blocks;
  const restorer = () => ModelDrawing.layers(['conv', ...blocks, 'conv']);
  const symbols = {
    restorer,
    blocks: () => ModelDrawing.layers(blocks),
    conditions: () => ModelDrawing.channels(['conv', 'act', 'conv', 'act']),
    features: () => ModelDrawing.channels(['image', 'conv', 'act', 'conv', 'act']),
    residual: ModelDrawing.residualMap
  };

  function drawNetwork(network) {
    blocks = Array(Math.min(10, network.depth)).fill("block");
    const {width, depth, scaleFactor, head, tail, block, gateLayers} = network;
    for (const slot of document.querySelectorAll('[data-symbol]')) slot.replaceChildren(symbols[slot.dataset.symbol]());
    id('network-label').textContent = 'Rθ 内 · 宽度 ' + width + ' · 深度 ' + depth + ' · 空间尺寸不变';
    id('head-conv').replaceChildren(operation(head));
    id('tail-conv').replaceChildren(operation(tail));
    id('block-count').textContent = '残差块 × ' + depth;
    id('residual-block').replaceChildren(residualBlock({input: 'z', output: 'z′', width}, block));
    id('block-formula').textContent = 'z′ = z + ' + scaleFactor + ' × Conv₂(ReLU(Conv₁(z)))';
    id('gate-layers').replaceChildren(operationChain(gateLayers));
  }

  // The call picker and the overview inspect the same forward pass. The raw
  // output r is still in the network's coordinate system at this boundary.
  function showBoundary(view, call) {
    for (const button of id('call-picker').children) {
      button.setAttribute('aria-pressed', String(button.dataset.call === call.key));
    }
    id('input-call').textContent = '第 ' + call.number + ' 次 · ' + call.name;
    id('network-input').textContent = call.input + (call.transpose ? ' · 转置 T' : ' · 原方向');
    id('current-image').textContent = call.input;
    const [h,w] = call.transpose ? [view.nw,view.nh] : [view.nh,view.nw];
    id('network-input').nextElementSibling.textContent = InPlaneFlow.shape('N',h,w,5);
    id('residual-shape').textContent = InPlaneFlow.shape('N',h,w);
    id('sample').replaceChildren(phantom('feature-blur',
      call.from === 'u' ? 0 : (view.sx - 1) * 1.25,
      call.from === 'v' ? 0 : (view.sy - 1) * 1.25, view.flips));
    const map = id('project-map');
    map.parentElement.dataset.band = call.band;
    map.replaceChildren(tile(view, call.band));
    id('project-name').textContent = (call.transpose ? '转回 → ' : '') + bandName(view, call.band);
    id('project-formula').textContent = call.projected;
  }

  // Keep the selected semantic call (u, v, c1 or c2) across independent controls.
  let selectedCall;
  function inspect(view, call) {
    selectedCall = call?.key;
    for (const item of graph.querySelectorAll('.call')) {
      item.setAttribute('aria-pressed', String(item.dataset.node === call?.key));
      item.classList.toggle('related', item.dataset.node === call?.from);
    }
    showBoundary(view, call || view.calls[0]);
    id('reset-call').hidden = !call;
    if (!call) {
      id('explain-title').textContent = view.dual ? '接力规则' : '单轴任务';
      const rule = view.dual
        ? '第二步用 b + u 或 b + v，四个采样条件不变。'
        : view.merge.note;
      id('explain').textContent = rule + '按编号查看每次调用，点击 Rθ 展开内部结构。';
      return;
    }
    id('explain-title').textContent = '第 ' + call.number + ' 次 · ' + call.name;
    id('explain').textContent = '图像通道 ' + call.input + (call.transpose ? '，转置并交换方向条件，输出转回后' : '，按原方向') +
      '投影得到' + bandName(view, call.band) + ' ' + call.result + '。';
    id('explain').append(element('span', 'notation', call.route));
  }

  function bandName(view, key) {
    return view.block ? {b: '块均值底图', u: '横向残差', v: '纵向残差', c: '双向残差'}[key] : description[key][0];
  }

  function callButton(view, call) {
    const site = element('div', 'call-site');
    site.style.gridArea = view.dual ? call.key : 'call';
    site.dataset.band = call.band;
    const link = element('a', 'network-link');
    link.href = '#backbone';
    link.setAttribute('aria-label', '查看第 ' + call.number + ' 次调用的 Rθ 输入和内部结构');
    link.append(restorer(), 'Rθ');
    link.addEventListener('click', () => inspect(view, call));

    const item = element('button', 'call');
    item.type = 'button';
    item.dataset.node = call.key;
    item.setAttribute('aria-controls', 'explain');
    const title = element('strong');
    title.append(element('b', '', call.number), call.name + ' ' + call.result);
    const body = element('span', 'call-body');
    const route = element('span', 'route', (call.transpose ? '转置复用' : '直接调用') + ' · ' +
      (call.band === 'c' ? view.joint : call.band === 'u' ? '横向' : '纵向') + '投影');
    route.append(element('span', 'sr-only', call.route));
    body.append(title, route);
    item.append(body, tile(view, call.band));
    item.addEventListener('click', () =>
      inspect(view, item.getAttribute('aria-pressed') === 'true' ? null : call));
    site.append(link, item);
    return site;
  }

  function diagram(view) {
    const {dual, calls, merge, sx, sy} = view;
    for (const el of graph.querySelectorAll('.call-site, .pass, .wire')) el.remove();
    graph.classList.toggle('one-axis', !dual);
    id('direction-link').textContent = calls.some(op => op.transpose) ? '转置与投影' : '方向与投影';
    id('band-intro').textContent = dual
      ? (view.block ? 'c 表示块内横纵两轴共同缺失的残差。' : '角区 c 表示频域四角中横纵两轴共同缺失的细节。')
      : '本次只保留' + bandName(view, calls[0].band) + ' ' + calls[0].result + '，与底图 b 相加。';
    id('base-image').replaceChildren(phantom('soften', (sx - 1) * 1.25, (sy - 1) * 1.25, view.flips));
    id('output-image').replaceChildren(phantom('sharp',0,0,view.flips));
    id('merge').hidden = !dual;
    id('merge-name').textContent = merge.label;
    id('weights').textContent = merge.weights;
    id('reproject').hidden = calls.length !== 4;
    id('reproject').textContent = view.joint + '再投影 → c';

    graph.append(wire('feed', dual ? 'fork' : 'straight'), wire('residual'), wire('out'));
    for (const call of calls) graph.insertBefore(callButton(view, call), id('merge'));
    if (dual) {
      for (const [key, from] of [['c1', 'u'], ['c2', 'v']]) {
        const candidate = calls.find(call => call.key === key);
        graph.append(wire('after-' + from, 'straight', candidate?.input));
        if (!candidate) {
          const pass = element('span', 'pass', from + ' 直接参与叠加');
          pass.dataset.node = key;
          graph.insertBefore(pass, id('merge'));
        }
      }
      graph.append(wire('collect', calls.length === 4 ? 'join' : calls[2].key === 'c1' ? 'upper' : 'lower'));
    }
    id('reset-call').onclick = () => inspect(view, null);
    inspect(view,calls.find(call => call.key === selectedCall));
  }

  // HR spacing after augmentation comes from either the example or the selected record.
  const maskSize = 8;

  function spacingChannel(axis, stride, distance, unit) {
    const map = element('span', 'map spacing-' + axis);
    map.append(element('b', '', Number((distance * stride).toPrecision(5))), element('span', '', unit || '记录值'));
    map.title = 'LR spacing = ' + distance * stride + unit;
    return [axis === 'x' ? 'LR 横向间距' : 'LR 纵向间距', distance + ' × ' + stride, map];
  }

  function maskChannel(axis, stride) {
    const isX = axis === 'x';
    const unit = isX ? '列' : '行';
    const indices = [];
    const bits = Array.from({length: maskSize}, (_, index) => {
      if (index % stride) return 0;
      indices.push(index);
      return 1;
    });
    const name = unit + '掩膜';
    const map = ModelDrawing.samplingMask(axis, stride, maskSize);
    const rule = unit + '号 % ' + stride + ' = 0 时整' + unit + '填 1';
    const positions = stride === 1 ? '每' + unit : '第 ' + indices.join('、') + ' ' + unit;
    return [name, (isX ? '→ ' : '↓ ') + bits.join(''), map, rule + '，图中为' + positions];
  }

  function inputs(view) {
    const {sx, sy} = view;
    id('relay-note').hidden = !view.dual;
    id('call-picker').hidden = !view.dual;
    id('call-picker').replaceChildren(...view.calls.map(call => {
      const button = element('button', '', call.number + ' · ' + call.result);
      button.type = 'button';
      button.dataset.call = call.key;
      button.dataset.band = call.band;
      button.setAttribute('aria-label', '第 ' + call.number + ' 次 · ' + call.name + ' ' + call.result);
      button.setAttribute('aria-controls', 'channels input-call network-input project-formula');
      button.addEventListener('click', () => inspect(view, call));
      return button;
    }));
    const unit = view.v.record ? '' : ' mm';
    const maps = [
      ['当前图像', '', element('span', 'map')],
      spacingChannel('x', sx, view.spacing[0],unit), spacingChannel('y', sy, view.spacing[1],unit),
      maskChannel('x', sx), maskChannel('y', sy)
    ];
    id('channels').replaceChildren(...maps.map(([name, value, map, hint], index) => {
      const channel = element('span');
      const text = element('small', '', value);
      if (hint) {
        channel.title = hint;
        text.className = 'bits';
        text.append(element('span', 'sr-only', hint));
      }
      if (index === 0) {
        map.id = 'sample';
        text.id = 'current-image';
      }
      channel.append(map, element('strong', '', name), text);
      return channel;
    }));
    id('spacing-source').textContent = view.v.record ? '记录值（单位未知）为 ' : '示例值为 ';
    id('spacing-x').textContent = view.spacing[0] + unit;
    id('spacing-y').textContent = view.spacing[1] + unit;
    let meaning = 'HR 先做低通滤波，再在两张掩膜都为 1 的位置取样，得到 LR。';
    if (view.block) meaning = '两张掩膜都为 1 的点是各块的左上角。LR 像素取整块均值，对应块中心。';
    if (view.raw) meaning = 'LR 由中心 K 空间重建。升网格时，LR 像素填入两张掩膜都为 1 的位置。';
    id('mask-rule').textContent = meaning;
  }

  function directions(view) {
    const rows = [];
    for (const turned of [false, true]) {
      const calls = view.calls.filter(op => op.transpose === turned);
      if (!calls.length) continue;
      const row = element('div', 'chain orientation');
      const label = element('span', 'unit');
      label.append(element('strong', '', turned ? '纵向恢复' : '横向恢复'),
        element('small', '', '第 ' + calls.map(op => op.number).join('、') + ' 次'));
      const channels = element('span', 'order');
      const data = turned
        ? [['图像ᵀ', ''], ['纵间距', 'y'], ['横间距', 'x'], ['行掩膜ᵀ', 'y'], ['列掩膜ᵀ', 'x']]
        : [['图像', ''], ['横间距', 'x'], ['纵间距', 'y'], ['列掩膜', 'x'], ['行掩膜', 'y']];
      for (const [name, axis] of data) channels.append(element('span', axis, name));
      const network = element('span', 'mini-network');
      network.append(restorer(), 'Rθ');
      const result = element('span', 'unit');
      result.append(element('strong', '', turned ? '转回原方向' : '保持原方向'),
        element('small', '', (calls.length > 1 ? '分别投影得 ' : '投影得到 ') + calls.map(op => op.result).join('、')));
      row.append(label, element('i'), channels, element('i'), network, element('i'), result);
      rows.push(row);
    }
    id('routes').replaceChildren(...rows);
    id('transpose').textContent = view.calls.some(op => op.transpose)
      ? '转置把纵向恢复变成横向恢复。间距图和掩膜也要跟着换轴，才能让 Rθ 读到与图像方向一致的采样条件。'
      : '横向恢复与 Rθ 的输入方向一致，无需换轴。';
  }

  function components(view) {
    const {bands, dual, block, raw, patch, merge} = view;
    const items = [];
    for (const key of bands) {
      const part = element('span', 'component');
      part.dataset.band = key;
      const label = element('span');
      const name = bandName(view, key);
      label.append(element('strong', '', key + ' · ' + name),
        element('small', '', description[key][1]));
      part.append(tile(view, key), label);
      if (items.length) items.push(element('span', 'operator', '+'));
      items.push(part);
    }
    items.push(element('span', 'operator', '='), element('strong', 'sr', '预测 SR'));
    id('bands').replaceChildren(...items);
    id('projection-title').textContent = block ? '非重叠分块投影' : '逐轴低通与补集';
    id('base-note').textContent = '归一化 LR 升网格得到底图 b。重建时将投影后的分量加到 b 上。' +
      (raw ? '此处是幅度图上的线性投影，不能视作原始多线圈频谱的精确分解。' : '') +
      (patch ? (block ? '训练窗口与块边界对齐。' : '先升整图再裁块，窗口内的底图频谱可能超出局部低通区。') : '');
    id('fusion-title').textContent = merge.label;
    id('fusion-formula').textContent = dual ? 'c = ' + merge.expression : view.result;
    id('gate-note').hidden = !view.gate;
  }

  function comparison(view) {
    id('parameters-count').title = view.parameterNote;
    id('grid-compare').replaceChildren(...view.grids.map(([label,size,band],i) => {
      const item = element('div',i === 2 ? 'window-grid' : '');
      item.append(element('span','',label),element('strong','',size),element('small','',band));
      return item;
    }));
    id('loss-equations').replaceChildren(...view.equations.map(([task,value]) => {
      const row = element('div');
      const symbol = element('b','','L');
      symbol.append(element('sub','',task === '合计' ? 'total' : task));
      row.append(symbol,' = ');
      for (const token of value.split(/(Lrec|Lxy|Lx|Ly)/))
        if (/^L[a-z]+$/.test(token)) row.append('L',element('sub','',token.slice(1)));
        else row.append(token);
      return row;
    }));
    id('loss-legend').textContent = 'Lrec 为各任务自身的重建 L1。' + (view.aux ?
      'L(分量) 为分量 L1。' + (view.train.at(-1).count === 4 ? 'c₁ 与 c₂ 监督同一' + view.jointTarget + '真值，融合后的 c 通过重建损失参与训练。' :
        '仅监督保留的' + view.jointTarget + '候选。') : '本次无分量损失。');
    document.querySelector('.bracket').hidden = view.v.dualOnly;
    id('tasks').replaceChildren(...view.train.map(row => {
      const task = element('div', 'task');
      task.classList.toggle('current', row.task === view.axis);
      const loss = view.aux ? 'L1 + 辅助 ' + row.supervised.join('、') : '重建 L1';
      task.append(element('strong', '', row.task), element('i'),
        element('span', 'box', view.model + ' · Rθ × ' + row.count),
        element('i'), element('span', '', loss));
      return task;
    }));
  }

  FlowPreview.mount();
  ModelPage.mount('ip001', RelayView.describe, view => {
    FlowPreview.update(view);
    drawNetwork(view.network);
    id('transform-info').textContent = (view.flips[2] ? '本例已旋转 90°，dₓ、dᵧ 已交换。' : '') +
      (view.raw || view.v.csv ? '缺失物理间距时可能使用单位网格 (1, 1)，请以原始元数据为准。' : '');
    document.querySelector('[data-text="projection"]').title = view.block ? '' : '计算使用的完整截止比例 c = ' + view.c;
    inputs(view);
    directions(view);
    components(view);
    comparison(view);
    diagram(view);
  });
})();
