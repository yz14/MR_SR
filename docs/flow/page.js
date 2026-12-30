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
      element('span', op.kind ? 'tag random' : 'tag', op.kind || '固定')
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
    byId('crop-step').classList.toggle('active', Boolean(data.patch));
    byId('crop-random').hidden = !data.patch;
    byId('links').replaceChildren(...data.links.map(([title, path]) => {
      const link = element('a', '', title);
      link.href = path;
      return link;
    }));
    byId('status').textContent = `${plan.name}，${data.source}，${data.taskLabel}，低清图 ${data.lrSize}，模型输入 ${data.baseShape}，${data.loss}`;
  }

  FlowControls.bind(FlowPlans, update);
  FlowControls.disclosures(workflow, byId('expand'));
  workflow.hidden = false;
})();
