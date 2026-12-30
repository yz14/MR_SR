// Run with node docs/flow/build-catalog.cjs after editing shipped configs.
// file:// pages cannot reliably fetch adjacent JSON files.
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(__dirname, '../../configs');
const catalog = {};
for (const file of ['IP-001/baseline', 'IP-001/no_noise', 'IP-001/no_auxiliary',
  'IP-001/scale4', 'IP-001/adamw_cosine', 'smoke/input_preview', 'smoke/ip001', 'baselines/direct']) {
  const cfg = JSON.parse(fs.readFileSync(path.join(root, file + '.json'), 'utf8'));
  delete cfg.$schema;
  catalog[cfg.experiment.name] = cfg;
}
const source = '// Generated from configs by build-catalog.cjs.\nconst FlowCatalog = ' +
  JSON.stringify(catalog, null, 2) + ';\n';
const output = path.join(__dirname, 'catalog.js');
if (process.argv.includes('--check')) {
  if (fs.readFileSync(output, 'utf8').replaceAll('\r\n','\n') !== source)
    throw Error('Refresh presets with node docs/flow/build-catalog.cjs');
} else fs.writeFileSync(output, source);
