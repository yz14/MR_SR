// Training-flow bindings. Each plan may link to a separate architecture page.
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const workflow = byId('workflow');
  const {element} = FlowControls;

  function operation(op) {
    const item = element('span', 'operation');
    item.setAttribute('role', 'listitem');
    const description = element('span', 'description');
    // Keep a grid size or frequency range together when an operation wraps.
    const parts = op.summary.split(/(\d+～\d+%|\d+ × \d+|−\d+～\+\d+)/);
    parts.forEach((part, i) => description.append(i % 2 ? element('span', 'unit', part) : part));
    item.append(
      element('strong', '', op.name),
      description,
      element('span', op.kind ? (op.kind.startsWith('沿用') ? 'tag reused' : 'tag random') : 'tag', op.kind || '固定')
    );
    return item;
  }

  function linkStep(op) {
    const item = element('span', 'operation-mini', op.short);
    item.setAttribute('role', 'listitem');
    return item;
  }

  // A note may include an equation. Render subscripts as text nodes, never as HTML.
  function note([name, text, equation]) {
    const body = element('dd');
    if (equation) {
      const expression = element('span', 'equation');
      for (const part of equation.split(/(_[a-z]+)/)) {
        expression.append(part.startsWith('_') ? element('sub', '', part.slice(1)) : part);
      }
      body.append(expression, '。');
    }
    body.append(text);
    return [element('dt', '', name), body];
  }

  function update(plan, selection) {
    const data = InPlaneFlow.describe(plan, selection);
    const model = byId('model-link');
    if (plan.architecture) {
      model.href = FlowControls.url(plan.architecture, plan, selection);
      model.title = '查看 ' + plan.name + ' 模型架构';
      model.setAttribute('aria-label', '第 7 步，查看 ' + plan.name + ' 模型架构');
    } else {
      for (const key of ['href', 'title', 'aria-label']) model.removeAttribute(key);
    }
    for (const el of workflow.querySelectorAll('[data-text]')) el.textContent = data[el.dataset.text];
    for (const el of workflow.querySelectorAll('[data-notes]')) {
      el.replaceChildren(...data[el.dataset.notes].flatMap(note));
    }
    byId('degrade').replaceChildren(...data.degrade.map(operation));
    byId('lift').replaceChildren(...data.lift.map(linkStep));
    byId('lr-grid').style.setProperty('--sx', data.sx);
    byId('lr-grid').style.setProperty('--sy', data.sy);
    for (const el of workflow.querySelectorAll('.device')) el.classList.toggle('gpu',el.textContent === 'GPU');
    byId('whole-transfer').textContent = data.onGPU ? data.transfer : '';
    byId('batch-transfer').textContent = !data.onGPU ? data.transfer : '';
    byId('chunks').textContent = data.onGPU ? '每次 ≤ ' + selection.chunk + ' 层' : '';
    byId('batch-count').textContent = '整例 S 层 → 单批 N ≤ ' + selection.batch;
    byId('cutoff-summary').classList.toggle('random', !!data.randomCut);
    byId('cutoff-summary').title = data.block ? '' : '计算使用的完整截止比例 c = ' + data.c;
    byId('lift-kind').classList.toggle('reused', !!data.filterTag);
    byId('transform').classList.toggle('disabled', !data.geometryActive);
    byId('adjust-geo').hidden = data.raw;
    byId('geo-steps').hidden = data.raw;
    byId('geo-steps').replaceChildren(...data.transforms.map((step,i) => {
      const item = element('span','geo-item' + (step.active ? ' applied' : step.prob ? '' : ' idle'));
      const icon = element('span','geo-icon');
      const token = ['flip-x','flip-y','rotate-90'][i];
      icon.classList.add(token);
      icon.setAttribute('aria-hidden','true');
      item.append(icon, element('span','',step.name),element('b','', selection.record ?
        (step.active ? '已应用' : '未应用') : InPlaneFlow.pct(step.prob)));
      if (step.active) item.append(element('span','sr-only','本例已应用'));
      return item;
    }));
    workflow.querySelector('[data-draw]').hidden = !data.randomized;
    byId('dataset-badge').title = data.dataset;
    byId('scale-mode').hidden = !data.scaleMode;
    FlowPreview.update(data);
    byId('crop-step').classList.toggle('active', Boolean(data.patch));
    byId('crop-random').hidden = !data.patch;
    byId('links').replaceChildren(...data.links.map(([title, path]) => {
      const link = element('a', '', title);
      link.href = path;
      return link;
    }));
    byId('status').textContent = `${plan.name}，${data.source}，${data.taskLabel}，低清图 ${data.lrSize}，模型输入 ${data.baseShape}，${data.loss}`;
  }

  FlowPreview.mount();
  FlowControls.bind(FlowPlans, update);
  FlowControls.disclosures(workflow, byId('expand'));
  workflow.hidden = false;
})();
