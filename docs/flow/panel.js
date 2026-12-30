// One editor for all offline figures. Form values are illustrations only.
const FlowPanel = (() => {
  'use strict';
  const configKey = {
    height:'示例尺寸，实际取自影像',columns:'示例尺寸，实际取自影像',
    scale:'degradation.scale',patch:'preprocessing.patch_size',scales:'degradation.random_scales',
    swap:'degradation.swap_axes',cutoff:'degradation.frequency_cutoff',range:'degradation.random_cutoff',
    flipX:'augmentation.flip_x_probability',flipY:'augmentation.flip_y_probability',rotate:'augmentation.rotate90_probability',
    noiseP:'augmentation.noise_probability',noiseMin:'augmentation.noise_min',noiseMax:'augmentation.noise_max',
    device:'runtime.device + preprocessing.degradation_device',chunk:'preprocessing.chunk_slices',
    batch:'training.batch_size',prefetch:'data.prefetch',pairs:'debug.input_pairs',precision:'runtime.mixed_precision',
    width:'model.params.width',depth:'model.params.depth',kernel:'model.params.kernel_size',residual:'model.params.residual_scale',
    dualOnly:'training.tasks',aux:'loss.auxiliary',optimizer:'optimizer.name',lr:'optimizer.lr',
    clip:'training.gradient_clip',scheduler:'scheduler.name',epochs:'training.epochs',central:'data.central_slices'
  };
  const fields = [
    ['输入与退化', [
      ['height','示例高 H'],['columns','示例宽 W'],['scale','固定倍率 X / Y','text','如 2x4'],
      ['patch','裁块边长 · 0 为整图'],['scales','随机倍率','text','如 2,4 或留空'],
      ['swap','倍率换轴', ['关闭','50% 概率']],['cutoff','固定截止比例','decimal'],
      ['range','随机截止区间','text','如 0.8,1 或留空']
    ]],
    ['几何与噪声', [
      ['flipX','左右翻转概率 %','percent'],['flipY','上下翻转概率 %','percent'],
      ['rotate','逆时针 90° 概率 %','percent'],['noiseP','逐层加噪概率 %','percent'],
      ['noiseMin','σ 下限 / 峰值 %','percent'],['noiseMax','σ 上限 / 峰值 %','percent']
    ]],
    ['执行与预览', [
      ['device','训练 / 退化设备',{cpu:'CPU / CPU',batch:'GPU / CPU',gpu:'GPU / GPU'}],
      ['chunk','GPU 每次退化层数'],['batch','每批层数 N'],['prefetch','CPU 预读下一例',['关闭','开启']],
      ['pairs','Debug 对数 · 0 关闭'],['precision','训练精度',{fp32:'FP32',auto:'自动混合精度',fp16:'FP16',bf16:'BF16'}],
      ['central','中央层数','optional','留空取整例'],['epochs','训练轮数']
    ]],
    ['主干与训练', [
      ['width','通道宽度'],['depth','残差块数'],['kernel','奇数卷积核边长'],['residual','残差缩放','decimal'],
      ['dualOnly','训练任务',['x + y + xy','仅 xy']],['aux','分量监督权重','decimal'],
      ['optimizer','优化器',{Adam:'Adam',AdamW:'AdamW',SGD:'SGD'}],['lr','初始学习率','decimal'],
      ['clip','梯度裁剪','optional','留空关闭'],['scheduler','学习率调度',{none:'固定',StepLR:'StepLR',
        CosineAnnealingLR:'余弦退火',ReduceLROnPlateau:'平台衰减'}]
    ]]
  ];

  function create(commit) {
    const {element} = FlowControls;
    const dialog = element('dialog','settings-dialog');
    dialog.setAttribute('aria-labelledby','settings-title');
    const title = element('h2','','演示参数');
    title.id = 'settings-title';
    const clear = element('button','','取消');
    clear.type = 'button';
    clear.onclick = () => dialog.close();
    const hint = element('p');
    const form = element('form','settings-form');
    const groups = element('div','setting-groups');
    const error = element('span','form-error');
    const path = element('code','config-key');
    error.setAttribute('role','alert');
    const controls = [];
    for (const [heading, items] of fields) {
      const fieldset = element('fieldset');
      fieldset.append(element('legend','',heading));
      for (const [key, title, kind, placeholder] of items) {
        const label = element('label','field',title);
        const choice = typeof kind === 'object';
        const input = element(choice ? 'select' : 'input');
        input.name = key;
        label.title = configKey[key];
        input.onfocus = () => { path.textContent = configKey[key]; };
        if (choice) {
          for (const [value, name] of Object.entries(kind)) input.add(new Option(name,value));
        } else {
          input.type = kind === 'text' ? 'text' : 'number';
          input.required = !placeholder || key === 'scale';
          if (placeholder) input.placeholder = placeholder;
          if (input.type === 'number') {
            input.min = 0;
            input.step = kind ? 'any' : '1';
            if (kind === 'percent' && !['noiseMin','noiseMax'].includes(key)) input.max = 100;
            if (key === 'cutoff') input.max = 1;
            if (key === 'pairs') input.max = 64;
          }
        }
        controls.push({input,key,kind});
        label.append(input);
        fieldset.append(label);
      }
      groups.append(fieldset);
    }
    const apply = element('button','primary','应用到图示');
    const align = element('button','','对齐尺寸');
    align.id = 'align-grid';
    align.type = 'button';
    align.title = '向上调整示例高宽，兼容所有训练方向、倍率、窗口与同尺寸验证';
    const actions = element('div','settings-actions');
    actions.append(path,error,align,clear,apply);
    form.append(groups,actions);
    dialog.append(title,hint,form);
    document.body.append(dialog);
    let current;
    const deviceInput = form.elements.namedItem('device');
    const precisionInput = form.elements.namedItem('precision');
    function showAutomatic() {
      precisionInput.querySelector('option[value="auto"]').textContent = '自动 → ' +
        (deviceInput.value === 'cpu' ? 'BF16' : 'FP16');
    }
    deviceInput.onchange = showAutomatic;
    function read() {
      const v = {...current};
      for (const {key,input,kind} of controls) {
        if (input.disabled) continue;
        const s = input.value.trim();
        if (key === 'scale') v.scale = s.replace(/\s*[×,，/Xx]\s*/g,'x');
        else if (key === 'patch') v.patch = s;
        else if (key === 'scales' || key === 'range')
          v[key] = s ? s.split(/[,，]/).map(Number) : key === 'scales' ? [] : null;
        else if (kind === 'percent') v[key] = Number(s) / 100;
        else if (kind === 'optional') v[key] = s ? Number(s) : null;
        else if (Array.isArray(kind)) v[key] = s === '1';
        else v[key] = typeof kind === 'object' ? s : Number(s);
      }
      if (v.dualOnly) v.task = 'xy';
      return FlowExperiment.execution({...v,device:current.device},v.device,v.precision);
    }
    align.onclick = () => {
      try {
        const v = FlowExperiment.validate(read(),false);
        const {height,columns} = FlowGrid.suggest(v);
        form.elements.namedItem('height').value = height;
        form.elements.namedItem('columns').value = columns;
        groups.scrollTop = 0;
        error.textContent = '';
        path.textContent = '兼容示例 ' + height + ' × ' + columns + '，应用后生效';
      } catch (err) { error.textContent = err.message; }
    };
    form.onsubmit = event => {
      event.preventDefault();
      try {
        const v = read();
        FlowExperiment.validate(v);
        commit(v);
        dialog.close();
      } catch (err) { error.textContent = err.message; }
    };
    return (v, focus) => {
      current = v;
      error.textContent = '';
      path.textContent = '选中参数查看对应的 JSON 字段';
      hint.textContent = '仅调整图示。尺寸需兼容所有可能的训练方向与同尺寸验证。随机倍率与换轴互斥，截止比例取 (0, 1]。' +
        (v.source === 'K' ? '真实 K 空间跳过几何增强，退化固定在 CPU。' :
         v.source === 'B' ? '分块平均无需设置截止频率。' : '');
      for (const {input,key,kind} of controls) {
        input.value = Array.isArray(kind) ? Number(v[key]) : kind === 'percent' ?
          Number((v[key] * 100).toPrecision(12)) : v[key] ?? '';
        if (key === 'device') input.options[2].text = v.source === 'K' ? 'GPU / CPU（K）' : 'GPU / GPU';
        input.disabled = (v.source === 'K' && ['flipX','flipY','rotate','chunk'].includes(key)) ||
          (v.source === 'B' && ['cutoff','range'].includes(key));
      }
      if (v.autoPrecision) precisionInput.value = 'auto';
      showAutomatic();
      dialog.showModal();
      groups.scrollTop = 0;
      if (focus) form.elements.namedItem(focus)?.focus();
    };
  }
  return {create};
})();
