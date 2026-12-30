// H/W are the unrotated example matrix. Only suggest() may change them.
const FlowGrid = (() => {
  'use strict';
  function requirements(v) {
    const [x,y] = FlowExperiment.scalePair(v.scale);
    const train = v.scales.length ? [...new Set(v.scales)].map(s => [s,s]) : [[x,y]];
    if (v.swap && x !== y) train.push([y,x]);
    const rotate = v.source === 'K' ? 0 : v.rotate;
    const list = [];
    for (const [sx,sy] of train) {
      if (rotate < 1) list.push(['训练原方向',sy,sx]);
      if (rotate > 0) list.push(['训练旋转 90° 后',sx,sy]);
    }
    list.push(['固定双轴验证',y,x]);
    if (v.model === 'haar') list.push(['Haar 整图验证',2,2]);
    return list;
  }
  function verify(v) {
    const {height:h,columns:w} = v;
    const dims = h + ' × ' + w;
    if (+v.patch > Math.min(h,w)) throw Error('裁块 ' + v.patch + ' 超出当前图像 ' + dims + '。');
    if (Math.min(h,w) < 11) throw Error('同尺寸验证的 SSIM 要求高宽均不小于 11。');
    for (const [label,dh,dw] of requirements(v)) {
      if (h % dh || w % dw) throw Error(label + '不兼容 ' + dims + '。原图' +
        (h % dh ? '高度应为 ' + dh : '宽度应为 ' + dw) + ' 的倍数。');
    }
  }
  const gcd = (a,b) => b ? gcd(b,a%b) : a;
  function suggest(v) {
    let h = 1, w = 1;
    for (const [,dh,dw] of requirements(v)) {
      h = h / gcd(h,dh) * dh;
      w = w / gcd(w,dw) * dw;
    }
    const fit = (size,k) => Math.ceil(Math.max(11,+v.patch,size) / k) * k;
    const height = fit(v.height,h), columns = fit(v.columns,w);
    if (![height,columns].every(Number.isSafeInteger)) throw Error('无法生成兼容网格，请检查倍率和裁块。');
    return {height,columns};
  }
  // A single-axis preview has a 1 for the untouched axis. crop_window() is
  // called with the case operator before it is split into x, y and xy tasks.
  function caseScale(v,p) {
    if (p.scale_mode === 'random') {
      const n = Math.max(...p.scale_xy);
      return [n,n];
    }
    const pair = FlowExperiment.scalePair(v.scale);
    return p.scale_mode === 'swapped' ? pair.reverse() : pair;
  }
  return {verify,suggest,caseScale};
})();
