const { chromium } = require('/opt/node-tools/node_modules/playwright');
(async () => {
  const [,, inp, outp] = process.argv;
  const b = await chromium.launch({ executablePath: '/opt/pw-browsers/chromium', args: ['--no-sandbox'] });
  const pg = await b.newPage();
  await pg.goto('file://' + inp, { waitUntil: 'load' });
  await pg.pdf({ path: outp, format: 'Letter', margin: { top: '0.6in', bottom: '0.6in', left: '0.7in', right: '0.7in' }, printBackground: true });
  await b.close();
})();
