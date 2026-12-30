// Contract for a model family: build immutable view data, then draw its own diagrams.
// Use classic scripts and relative links so pages can run directly from file://.
const ModelPage = (() => {
  'use strict';
  const id = key => document.getElementById(key);

  function mount(defaultId, describe, draw) {
    const family = FlowPlans.find(plan => plan.id === defaultId).architecture;
    const available = FlowPlans.filter(plan => plan.architecture === family);
    const content = id('architecture');
    if (available.length === 1) id('plan').closest('label').hidden = true;
    FlowControls.bind(available, (plan, selection) => {
      const view = describe(plan, selection);
      for (const btn of content.querySelectorAll('[data-draw]')) btn.hidden = !view.randomized;
      document.title = plan.name + ' · ' + plan.label + ' | 模型架构';
      id('model-title').textContent = plan.name;
      id('model-subtitle').textContent = plan.label;
      id('return').href = FlowControls.url('../../流程.html', plan, selection) + '#prediction';
      for (const el of content.querySelectorAll('[data-text]')) {
        el.textContent = view[el.dataset.text];
      }
      content.hidden = false;
      draw(view);
      id('status').textContent = [plan.name, view.source, view.axis, '倍率 ' + view.scale,
        '输入 ' + view.baseShape, view.summary].join('，');
    });
    FlowControls.disclosures(content, id('expand'));
    // Expand before the browser scrolls to the anchor, including on a direct file link.
    function reveal(hash) {
      const section = id(hash.slice(1));
      if (section?.matches('details') && content.contains(section)) section.open = true;
    }
    content.addEventListener('click', event => {
      const link = event.target.closest('a[href^="#"]');
      if (link && !event.ctrlKey && !event.metaKey && !event.shiftKey) reveal(link.hash);
    });
    window.addEventListener('hashchange', () => reveal(location.hash));
    reveal(location.hash);
    id('load-warning').hidden = true;
  }

  return {mount, id, element: FlowControls.element};
})();
