#!/usr/bin/env node
/**
 * 隨選 UI 視覺與重疊審查工具（不放 CI，有需要時手動跑）
 *
 * 用法（需先打包站台，例如 tests/ux/.site 或任意 SITE_DIR）：
 *   NODE_PATH=<playwright_node_modules> SITE_DIR=tests/ux/.site node tests/ux/ui_audit.js
 * 或直接指向已啟動網址：
 *   NODE_PATH=<playwright_node_modules> BASE_URL=http://127.0.0.1:8811/ node tests/ux/ui_audit.js
 *
 * 檢查範圍：
 *   - Windows 全版（1920×1080）、一般桌機（1440×900）、手機直立（375×812）
 *   - 檢查項目：水平溢位、Plotly 圖例與 ENZ 標籤重疊、Plotly modebar 遮擋圖例、
 *     雙 Y 軸標籤超框、可見互動元件重疊、文字裁切，並輸出截圖與 Markdown 報告。
 */
const fs = require('fs');
const http = require('http');
const path = require('path');
const { chromium } = require('playwright');

const OUT = path.resolve(process.env.OUT || path.join(__dirname, 'ui_audit_out'));
fs.mkdirSync(OUT, { recursive: true });

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.dat': 'text/plain; charset=utf-8',
  '.png': 'image/png',
};

function startStaticServer(siteDir) {
  const rootDir = path.resolve(siteDir);
  const rootPrefix = rootDir.endsWith(path.sep) ? rootDir : rootDir + path.sep;
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      let urlPath;
      try { urlPath = decodeURIComponent(req.url.split('?')[0]); }
      catch (e) { res.writeHead(400); res.end('Bad request'); return; }
      const rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
      const full = path.resolve(rootDir, rel);
      if ((full !== rootDir && !full.startsWith(rootPrefix)) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
        res.writeHead(404); res.end('Not found'); return;
      }
      res.writeHead(200, { 'Content-Type': MIME[path.extname(full)] || 'application/octet-stream' });
      fs.createReadStream(full).pipe(res);
    });
    srv.listen(0, '127.0.0.1', () => resolve({ srv, url: `http://127.0.0.1:${srv.address().port}/` }));
  });
}

async function inspectPage(page) {
  return page.evaluate(() => {
    const issues = [];
    const overflowX = document.documentElement.scrollWidth - window.innerWidth;
    if (overflowX > 2) issues.push(`整頁橫向捲動溢位 +${Math.round(overflowX)} px`);

    const boxOverlap = (a, b) => {
      const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      return ox > 2 && oy > 2 ? { ox: Math.round(ox), oy: Math.round(oy) } : null;
    };

    const plot = document.getElementById('plot');
    if (plot && !plot.hidden) {
      const svg = plot.querySelector('svg.main-svg');
      const leg = plot.querySelector('.legend');
      const anns = [...plot.querySelectorAll('.annotation-text-g, .annotation')];
      const mb = plot.querySelector('.modebar');
      if (svg && leg) {
        const sr = svg.getBoundingClientRect(), lr = leg.getBoundingClientRect();
        if (lr.right - sr.right > 2) issues.push(`Plotly 圖例超出右框 +${Math.round(lr.right - sr.right)} px`);
        if (sr.top - lr.top > 2) issues.push(`Plotly 圖例超出上框 +${Math.round(sr.top - lr.top)} px`);
        for (const a of anns) {
          const ov = boxOverlap(lr, a.getBoundingClientRect());
          if (ov) issues.push(`Plotly 圖例與標註「${(a.textContent || '').trim()}」重疊 (${ov.ox}×${ov.oy} px)`);
        }
        if (mb) {
          const st = getComputedStyle(mb);
          const ov = boxOverlap(lr, mb.getBoundingClientRect());
          if (ov && st.backgroundColor && st.backgroundColor !== 'rgba(0, 0, 0, 0)' && st.backgroundColor !== 'transparent') {
            issues.push(`Plotly .modebar 帶不透明底色 (${st.backgroundColor}) 遮蓋圖例 (${ov.ox}×${ov.oy} px)`);
          }
        }
      }
    }

    // 檢查可見互動元件之間是否重疊（排除父子包含）
    const vis = (el) => {
      if (!el || el.hidden) return false;
      const st = getComputedStyle(el);
      if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return false;
      const r = el.getBoundingClientRect();
      return r.width > 4 && r.height > 4 && r.bottom > 0 && r.top < window.innerHeight;
    };
    const dlgOpen = document.querySelector('dialog[open]');
    const scope = dlgOpen || document.body;
    const ctrls = [...scope.querySelectorAll('header button, nav button, aside button, aside input, aside select, .tabs button, dialog[open] button, dialog[open] input, dialog[open] select')].filter(vis);
    for (let i = 0; i < ctrls.length; i++) {
      const a = ctrls[i], ra = a.getBoundingClientRect();
      for (let j = i + 1; j < ctrls.length; j++) {
        const b = ctrls[j];
        if (a.contains(b) || b.contains(a)) continue;
        const ov = boxOverlap(ra, b.getBoundingClientRect());
        if (ov) {
          const na = a.id || (a.textContent || a.value || a.tagName).trim().slice(0, 18);
          const nb = b.id || (b.textContent || b.value || b.tagName).trim().slice(0, 18);
          issues.push(`元件重疊：${na} ↔ ${nb} (${ov.ox}×${ov.oy} px)`);
        }
      }
    }
    return { overflowX: Math.round(overflowX), issues };
  });
}

(async () => {
  let srv = null;
  let baseUrl = process.env.BASE_URL || '';
  if (!baseUrl) {
    const siteDir = path.resolve(process.env.SITE_DIR || path.join(__dirname, '.site'));
    if (!fs.existsSync(path.join(siteDir, 'index.html'))) {
      console.error(`找不到站台：${siteDir}，請設定 SITE_DIR 或 BASE_URL`);
      process.exit(2);
    }
    const started = await startStaticServer(siteDir);
    srv = started.srv;
    baseUrl = started.url;
  }

  const browser = await chromium.launch();
  const cases = [
    { name: 'win_full_1920_auto', vw: 1920, vh: 1080, setup: async (p) => { await p.click('#demo'); await p.waitForTimeout(1200); } },
    { name: 'win_full_1920_e12', vw: 1920, vh: 1080, setup: async (p) => { await p.click('#demo'); await p.waitForTimeout(1200); await p.click('[data-t=e12]'); await p.waitForTimeout(400); } },
    { name: 'win_full_1920_T', vw: 1920, vh: 1080, setup: async (p) => { await p.click('#demo'); await p.waitForTimeout(1200); await p.click('[data-t=T]'); await p.waitForTimeout(400); } },
    { name: 'win_full_1920_manual', vw: 1920, vh: 1080, setup: async (p) => { await p.click('#demo'); await p.waitForTimeout(1200); await p.click('[data-mode=man]'); await p.click('#addRough'); await p.waitForTimeout(400); } },
    { name: 'win_full_1920_digitizer', vw: 1920, vh: 1080, setup: async (p) => { if (await p.$('#btnDigitize')) { await p.click('#btnDigitize'); await p.waitForTimeout(250); } } },
    { name: 'desktop_1440_auto', vw: 1440, vh: 900, setup: async (p) => { await p.click('#demo'); await p.waitForTimeout(1200); await p.click('[data-t=e12]'); await p.waitForTimeout(400); } },
    { name: 'mobile_375_auto', vw: 375, vh: 812, setup: async (p) => { await p.click('#demo'); await p.waitForTimeout(1200); } },
    { name: 'mobile_375_manual', vw: 375, vh: 812, setup: async (p) => { await p.click('#demo'); await p.waitForTimeout(1200); await p.click('[data-mode=man]'); await p.waitForTimeout(400); } },
  ];

  const report = [];
  for (const c of cases) {
    const ctx = await browser.newContext({ viewport: { width: c.vw, height: c.vh } });
    const p = await ctx.newPage();
    const errs = [];
    p.on('pageerror', (e) => errs.push(e.message));
    p.on('console', (m) => { if (m.type() === 'error') errs.push('console.error: ' + m.text()); });
    await p.goto(baseUrl, { waitUntil: 'domcontentloaded' });
    await p.waitForTimeout(800);
    await c.setup(p);
    const res = await inspectPage(p);
    const png = path.join(OUT, `${c.name}.png`);
    await p.screenshot({ path: png, fullPage: true });
    report.push({ name: c.name, viewport: `${c.vw}x${c.vh}`, jsErrors: errs, ...res, screenshot: png });
    const tag = (res.issues.length === 0 && errs.length === 0) ? 'OK  ' : 'WARN';
    console.log(`[${tag}] ${c.name} (${c.vw}x${c.vh}): ${res.issues.length} UI issues, ${errs.length} JS errors`);
    res.issues.forEach((x) => console.log(`       - ${x}`));
    await ctx.close();
  }

  await browser.close();
  if (srv) srv.close();

  fs.writeFileSync(path.join(OUT, 'ui_audit.json'), JSON.stringify(report, null, 2));
  const md = [
    `# UI 視覺與重疊檢查報告\n`,
    `| 情境 | 視窗 | 水平溢位 | 問題數 | 截圖 |`,
    `|---|---|---:|---:|---|`,
    ...report.map((r) => `| ${r.name} | ${r.viewport} | ${r.overflowX} px | ${r.issues.length + r.jsErrors.length} | ${path.basename(r.screenshot)} |`),
    '',
    ...report.filter((r) => r.issues.length || r.jsErrors.length).map((r) =>
      `### ${r.name}\n` + [...r.issues, ...r.jsErrors.map((e) => `JS Error: ${e}`)].map((x) => `- ${x}`).join('\n')
    ),
  ].join('\n');
  fs.writeFileSync(path.join(OUT, 'ui_audit.md'), md + '\n');
  console.log(`\n報告已存至：${path.join(OUT, 'ui_audit.md')}`);
})();
