// Shared by the training flow and offline model pages. Only accept registered values.
const FlowControls = (() => {
  'use strict';

  function element(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function planPicker(plans, available) {
    const groups = new Map();
    for (const plan of available) {
      if (!groups.has(plan.group)) {
        const group = element('optgroup');
        group.label = plan.group;
        groups.set(plan.group, group);
        plans.append(group);
      }
      groups.get(plan.group).append(new Option(`${plan.name} · ${plan.label}`, plan.id));
    }
  }

  function picker(key, spec, value) {
    const label = element('label', 'picker', spec.label);
    const menu = element('select');
    menu.id = menu.name = key;
    for (const [id, title] of spec.options) menu.add(new Option(title, id));
    menu.value = value;
    label.append(menu);
    return label;
  }

  function segment(key, spec, value) {
    const group = element('div', 'choice');
    group.id = key;
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-label', spec.label);
    const buttons = element('div', 'segments');
    for (const [id, title] of spec.options) {
      const label = element('label');
      const input = element('input');
      input.type = 'radio';
      input.name = key;
      input.value = id;
      input.checked = id === value;
      label.append(input, element('span', '', title));
      buttons.append(label);
    }
    group.append(element('span', 'caption', spec.label), buttons);
    return group;
  }

  function bind(available, render) {
    const plans = document.getElementById('plan');
    const controls = document.getElementById('controls');
    const query = new URLSearchParams(location.search);
    planPicker(plans, available);
    if (available.some(p => p.id === query.get('plan'))) plans.value = query.get('plan');

    const current = () => available.find(p => p.id === plans.value);
    const update = () => render(current(), Object.fromEntries(new FormData(controls)));
    function sync(previous) {
      const nodes = Object.entries(current().choices).map(([key, spec]) => {
        const value = spec.options.some(([id]) => id === previous.get(key))
          ? previous.get(key) : spec.options[0][0];
        return (spec.type === 'select' ? picker : segment)(key, spec, value);
      });
      controls.replaceChildren(...nodes);
      update();
    }

    plans.addEventListener('change', () => sync(new FormData(controls)));
    controls.addEventListener('change', update);
    controls.addEventListener('submit', event => event.preventDefault());
    sync(query);
  }

  function url(page, plan, selection) {
    return page + '?' + new URLSearchParams({plan: plan.id, ...selection});
  }

  function disclosures(container, button) {
    const items = [...container.querySelectorAll('details')];
    const allOpen = () => items.every(el => el.open);
    function update() {
      button.querySelector('span').textContent = allOpen() ? '收起全部细节' : '展开全部细节';
      button.classList.toggle('close', allOpen());
    }
    button.addEventListener('click', () => {
      const open = !allOpen();
      for (const item of items) item.open = open;
      update();
    });
    for (const item of items) item.addEventListener('toggle', update);
    update();
  }

  return {bind, url, disclosures, element};
})();
