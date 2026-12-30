// Small SVG primitives shared by model diagrams. No network or patient data.
const ModelDrawing = (() => {
  'use strict';
  function svg(tag, attrs = {}) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attrs)) el.setAttribute(name, value);
    return el;
  }

  // Wires occupy named grid areas between nodes. Percentage coordinates also follow
  // the print layout. Swap axes in CSS when the grid switches to top-to-bottom flow.
  function wire(slot, kind = 'straight', label = '') {
    const routes = {
      straight: 'M0 50H100',
      fork: 'M0 50H50M100 0H50V100H100',
      join: 'M0 0H50V100H0M50 50H100',
      upper: 'M0 0H50V50H100',
      lower: 'M0 100H50V50H100'
    };
    const box = document.createElement('span');
    box.className = 'wire ' + kind;
    box.style.gridArea = slot;
    const image = svg('svg', {viewBox: '0 0 100 100', preserveAspectRatio: 'none', 'aria-hidden': true});
    image.append(svg('path', {d: routes[kind], 'vector-effect': 'non-scaling-stroke'}));
    box.append(image);
    if (label) {
      const caption = document.createElement('span');
      caption.textContent = label;
      box.append(caption);
    }
    return box;
  }

  // Stylized, synthetic MR phantom for distinguishing input and prediction.
  function phantom(id, blurX = 0, blurY = 0, [flipX,flipY,rotate] = []) {
    const image = svg('svg', {viewBox: '0 0 100 100', class: 'phantom', 'aria-hidden': true});
    // Apply geometry before simulating directional blur on the final axes.
    const layer = svg('g');
    const group = svg('g',{transform:'translate(50 50) rotate(' + (rotate ? -90 : 0) +
      ') scale(' + (flipX ? -1 : 1) + ' ' + (flipY ? -1 : 1) + ') translate(-50 -50)'});
    if (blurX || blurY) {
      const filter = svg('filter', {id, x: '-20%', y: '-20%', width: '140%', height: '140%'});
      filter.append(svg('feGaussianBlur', {stdDeviation: Math.min(blurX,9) + ' ' + Math.min(blurY,9)}));
      image.append(filter);
      layer.setAttribute('filter', 'url(#' + id + ')');
    }
    layer.append(group);
    image.append(layer);
    const ellipse = (x, y, rx, ry, fill, angle = 0) =>
      group.append(svg('ellipse', {cx: x, cy: y, rx, ry, fill, transform: 'rotate(' + angle + ' ' + x + ' ' + y + ')'}));
    ellipse(50, 50, 35, 44, '#e0e7f3');
    ellipse(50, 51, 32.7, 41.9, '#636f85');
    ellipse(50, 49, 30.8, 39, '#9daabd');
    for (const sign of [-1, 1]) {
      ellipse(50 + sign * 13, 49, 7.5, 18, '#3e495f', sign * -16);
      ellipse(50 + sign * 19, 29, 2, 4, '#c1cbd9', sign * 32);
      ellipse(50 + sign * 10, 72, 3, 2, '#64738b', sign * -30);
    }
    ellipse(50, 27, 7, 10, '#ccd5e3');
    ellipse(50, 48, 3.5, 4, '#d8e2ec');
    ellipse(50, 62, 4, 4, '#bac6d6');
    for (const [x,r] of [[43,3],[51,2],[58,1.5]]) ellipse(x, 80, r, 2, '#f0f5fc');
    return image;
  }

  // A center-shifted projection mask. An untouched axis has no outer strips.
  function spectrum(band, height, sx, sy, cutoff = 1, width = height) {
    const tile = svg('svg', {viewBox: '0 0 100 100', class: 'tile', 'aria-hidden': true});
    function intervals(s, size) {
      if (s === 1) return [[0,100,false]];
      const radius = InPlaneFlow.cutoff(size, s, cutoff), step = 100 / size;
      const a = (Math.floor(size / 2) - radius) * step, b = (Math.floor(size / 2) + radius + 1) * step;
      return [[0,a,true], [a,b-a,false], [b,100-b,true]];
    }
    for (const [x,w,hx] of intervals(sx,width)) {
      for (const [y,h,hy] of intervals(sy,height)) {
        const key = hy ? (hx ? 'c' : 'v') : (hx ? 'u' : 'b');
        tile.append(svg('rect', {x,y,width:w,height:h,fill: key === band ? 'currentColor' : 'var(--blank)'}));
      }
    }
    return tile;
  }

  // Example of a constant, x-only, y-only or separable zero-mean block pattern.
  function blockPattern(band, sx, sy) {
    const tile = svg('svg', {viewBox: '0 0 100 100', class: 'tile', 'aria-hidden': true});
    // Patterns are signs, not measured pixels. Cap the illustrative SVG density.
    sx = Math.min(sx, 16);
    sy = Math.min(sy, 16);
    const step = 100 / Math.max(sx, sy);
    for (let i = 0; i < sy; ++i) {
      for (let j = 0; j < sx; ++j) {
        const dx = j < sx / 2 ? 1 : -1, dy = i < sy / 2 ? 1 : -1;
        const positive = {b: 1, u: dx, v: dy, c: dx * dy}[band] > 0;
        tile.append(svg('rect', {x: 50 + (j - sx/2)*step, y: 50 + (i - sy/2)*step,
          width: step, height: step, fill: positive ? 'currentColor' : 'var(--pale)'}));
      }
    }
    return tile;
  }

  // Equal-height slices depict operations at constant spatial resolution.
  // Use the same sequence for the small network icon and its expanded stages.
  function layers(types) {
    const width = 8 * types.length;
    const image = svg('svg', {viewBox: '0 0 ' + width + ' 32', class: 'layers', 'aria-hidden': true});
    types.forEach((type, i) => image.append(svg('rect', {
      x: 1 + 8*i, y: 1, width: 6, height: 30, rx: 1.5, class: 'op-' + type
    })));
    return image;
  }

  function channels(colors) {
    const offset = colors.length - 1;
    const image = svg('svg', {viewBox: [0, 0, 36 + offset*5, 36 + offset*3].join(' '),
      class: 'channel-stack', 'aria-hidden': true});
    colors.forEach((color, i) => image.append(svg('rect', {
      x: 1 + i*5, y: 1 + (offset - i)*3, width: 34, height: 34, rx: 4, class: 'op-' + color
    })));
    return image;
  }

  function residualMap() {
    const image = svg('svg', {viewBox: '0 0 44 44', class: 'residual-map', 'aria-hidden': true});
    image.append(svg('rect', {x: 1, y: 1, width: 42, height: 42, rx: 5}),
      svg('path', {d: 'M6 23h5l3-10 5 19 4-12 4 4 4-9 3 8h4'}));
    return image;
  }

  // The origin is zero. With unit stride the whole map is marked.
  function samplingMask(axis, stride, size = 8) {
    const image = svg('svg', {viewBox: '0 0 ' + size + ' ' + size, class: 'mask mask-' + axis, 'aria-hidden': true});
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        const start = (axis === 'x' ? col : row) % stride === 0;
        image.append(svg('rect', {x: col, y: row, width: 1, height: 1, class: start ? 'on' : 'off'}));
      }
    }
    return image;
  }

  // Keep parameter names and their values together even on narrow screens.
  function operation({kind, label, value, input, output, k, s, p}) {
    const {element} = FlowControls;
    const node = element('span', 'layer op-' + kind);
    if (kind === 'conv') {
      const param = (key, number) => {
        const span = element('span');
        span.append(element('span', 'param', key + '='), number);
        return span;
      };
      const geometry = element('small', 'geometry');
      geometry.append(param('s', s), param('p', p));
      const kernel = element('small'), channels = element('small');
      kernel.append(param('k', k + '×' + k));
      channels.append(param('ch', input + '→' + output));
      node.append(element('strong', '', label || '卷积'), kernel, geometry, channels);
    } else {
      node.append(element('strong', '', label), element('small', '', value));
    }
    return node;
  }

  function operationChain(operations) {
    const {element} = FlowControls;
    const row = element('div', 'chain operations');
    for (const op of operations) {
      if (row.childElementCount) row.append(element('i'));
      row.append(operation(op));
    }
    return row;
  }

  // The shortcut bypasses the entire branch, including its last scale factor.
  function residualBlock({input, output, width}, operations) {
    const {element} = FlowControls;
    const block = element('div', 'skip');
    const row = operationChain(operations);
    function feature(symbol, result = '') {
      const node = element('span', 'feature');
      const caption = element('small');
      if (result) caption.append(element('span', '', result));
      caption.append(element('span', '', width + ' ch'));
      node.append(symbol, caption);
      return node;
    }
    const sum = element('span', 'sum');
    sum.setAttribute('aria-label', '与输入 ' + input + ' 相加');
    row.prepend(element('span', 'shortcut', '跳跃连接 · ' + input),
      feature(element('strong', '', input)), element('i'));
    row.append(element('i'), feature(sum, output));
    block.append(row);
    return block;
  }

  return {wire, phantom, spectrum, blockPattern, layers, channels, residualMap, samplingMask,
    operation, operationChain, residualBlock};
})();
