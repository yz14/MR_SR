// 模型名称与 --model 取值对应 src/models/__init__.py。只登记已有实现。
// 类似模型新增一条记录即可。cornerTerms 表示双轴任务监督的角区项数，0 表示仅重建。
// 若某方案有不同的流程，追加 overrides。可覆盖 choices、geometry、degrade、augment、
// lift 或 stages 中的单个阶段。其余阶段沿用公共实现，页面无需按模型 ID 分支。
// 例：限定双轴任务、关闭加噪时，最后一个参数可写成
// {noiseMax: 0, choices: {task: {label: '方向', options: [['xy', '双轴 xy']]}}}。
// 如训练本身仅运行一个任务，还要覆盖 stages.setup、batch、objective 和 reference 的说明。
// 额外增强按实际执行顺序返回数组，每项提供 name、summary、detail，随机步骤再给出 kind。
// 多输入或非迭代方案可替换 stages.predict、stages.objective 等，返回相同的展示字段。
const FlowPlans = (() => {
  'use strict';
  const shared = InPlaneFlow.defaults;

  // 架构页路径相对于流程.html。同一系列共用一页，没有该字段时第 7 步保持静态。
  const relay = {group: '研究方案', file: '../src/models/ip001.py', architecture: 'models/IP-001/index.html'};
  const variants = {...relay, group: 'IP-001 变体'};
  const controls = {group: '对照模型', file: '../src/models/controls.py'};

  function plan(family, id, name, label, cornerTerms, overrides = {}) {
    return {
      ...shared, ...family,
      id, name, label, cornerTerms,
      ...overrides,
      choices: {...shared.choices, ...overrides.choices},
      stages: {...shared.stages, ...overrides.stages}
    };
  }

  return [
    plan(relay, 'ip001', 'IP-001', '横纵双路径接力', 2),
    plan(variants, 'adaptive', 'Adaptive', '自适应融合', 2),
    plan(variants, 'xy', 'XY', '先横后纵', 1),
    plan(variants, 'yx', 'YX', '先纵后横', 1),
    plan(controls, 'direct', 'Direct', '直接预测', 0),
    plan(controls, 'plain', 'Plain', '单次残差预测', 0),
    plan(controls, 'three', 'Three', '三头预测', 1),
    plan(controls, 'haar', 'Haar', '小波残差', 0),
    plan(controls, 'progressive', 'Progressive', '渐进残差细化', 0)
  ];
})();
