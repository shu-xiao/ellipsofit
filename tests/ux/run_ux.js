// ellipsofit 網頁版：使用者流程 UX 測試（Playwright）
// 用法見 docs/UX_TEST_PLAN.md。
//   BASE_URL=http://127.0.0.1:8811/ node tests/ux/run_ux.js
//   BASE_URL=https://shu-xiao.github.io/ellipsofit/ ONLY=S1,S2 node tests/ux/run_ux.js
// 環境變數：
//   BASE_URL     要測的網址（本機打包版、github.io，或電腦版 http://127.0.0.1:8890/）
//   INPUTS       tests/ux/make_inputs.py 產生的檔案資料夾（預設 tests/ux/.inputs）
//   OUT          輸出資料夾（截圖、report.json、summary.md；預設 tests/ux/out）
//   ONLY         只跑某些情境，例如 S2,S5
//   PY_TIMEOUT   等 Python 就緒的秒數（預設 120）
// 每個檢查點都對應 docs/UX_TEST_PLAN.md 的「預期結果」。失敗不會中斷，最後一起列出。
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const BASE = process.env.BASE_URL || 'http://127.0.0.1:8811/';
const ROOT = path.resolve(__dirname, '..', '..');
const INPUTS = path.resolve(process.env.INPUTS || path.join(__dirname, '.inputs'));
const OUT = path.resolve(process.env.OUT || path.join(__dirname, 'out'));
const ONLY = (process.env.ONLY || '').split(',').filter(Boolean);
const PY_TIMEOUT = +(process.env.PY_TIMEOUT || 120);
fs.mkdirSync(path.join(OUT, 'shots'), { recursive: true });

const results = [];
let cur = '';
function check(id, desc, ok, detail = '') {
  results.push({ scenario: cur, id, desc, ok: !!ok, detail: String(detail).slice(0, 300) });
  console.log(`  ${ok ? 'PASS' : 'FAIL'} ${id} ${desc}${detail ? ' — ' + String(detail).slice(0, 160) : ''}`);
}
const shot = (p, name, full = false) => p.screenshot({ path: path.join(OUT, 'shots', name + '.png'), fullPage: full });
const txt = async (p, sel) => ((await p.textContent(sel).catch(() => '')) || '').trim();

async function open(b, w = 1440, h = 900) {
  const ctx = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1, acceptDownloads: true });
  const p = await ctx.newPage();
  p.errors = [];
  p.on('pageerror', e => p.errors.push(e.message));
  p.on('console', m => { if (m.type() === 'error') p.errors.push('console: ' + m.text()); });
  await p.goto(BASE);
  return p;
}
async function waitPy(p) {
  for (let i = 0; i < PY_TIMEOUT; i++) {
    const s = await txt(p, '#status');
    if (/就緒|失敗/.test(s)) return s;
    await p.waitForTimeout(1000);
  }
  return await txt(p, '#status');
}
async function waitText(p, sel, re, sec = 150) {
  for (let i = 0; i < sec * 2; i++) {
    const t = await txt(p, sel);
    if (re.test(t)) return t;
    await p.waitForTimeout(500);
  }
  return await txt(p, sel);
}
async function waitFit(p, sec = 150) {
  for (let i = 0; i < sec * 2; i++) {
    const t = await txt(p, '#runInfo');
    if (/完成：/.test(t) || await p.$('#runInfo .err')) return t;
    await p.waitForTimeout(500);
  }
  return await txt(p, '#runInfo');
}
const oneLine = (p, sel) => p.$eval(sel, e => { const t = [...e.childNodes].find(n => n.nodeType === 3 && n.textContent.trim()); if (!t) return 0; const r = document.createRange(); r.selectNodeContents(t); return new Set([...r.getClientRects()].map(x => Math.round(x.top))).size; });
const modelSub = p => p.evaluate(() => {
  const m = JSON.parse(localStorage.getItem('ef_model') || 'null'); if (!m) return null;
  const S = m.layers[m.layers.length - 1]; return { material: S.material, subThk: S.subThk };
});

// 公開範例 demo_R.dat（40 nm 膜 / 藍寶石，模擬資料）：S9 / S10 的「真值」
const DEMO = (() => {
  const d = {psi: {}, delta: {}};
  for (const l of fs.readFileSync(path.join(ROOT, 'webapp', 'demo_R.dat'), 'utf8').split('\n')) {
    const r = l.trim().split(/\s+/).map(Number);
    if (r.length < 4 || !isFinite(r[0]) || !isFinite(r[1]) || r[0] < 100) continue;
    (d.psi[r[1]] = d.psi[r[1]] || []).push([r[0], r[2]]);
    (d.delta[r[1]] = d.delta[r[1]] || []).push([r[0], r[3]]);
  }
  return d;
})();
const demoAt = (q, a, x) => { const d = DEMO[q][a]; for (let i = 1; i < d.length; i++) if (d[i][0] >= x) {
  const [x0, y0] = d[i - 1], [x1, y1] = d[i]; return y0 + (y1 - y0) * (x - x0) / (x1 - x0); } return d[d.length - 1][1]; };
const fitThk = async (p) => { const m = ((await p.textContent('body')) || '').match(/擬合厚度\s*([\d.]+)/); return m ? +m[1] : NaN; };
// 在瀏覽器裡畫一張圖當作上傳的照片（不需要任何圖檔或外部套件）
async function drawPhoto(p, spec) {
  const b64 = await p.evaluate((sp) => {
    const c = document.createElement('canvas'); c.width = 1000; c.height = 670;
    const g = c.getContext('2d');
    g.fillStyle = '#e9e6e0'; g.fillRect(0, 0, 1000, 670);
    g.translate(500, 335); g.rotate(-0.012); g.translate(-500, -335);   // 拍照時微微歪斜
    g.fillStyle = '#fbfbfa'; g.fillRect(60, 60, 880, 540);
    const [L, T, R, B] = [150, 110, 900, 530];
    g.strokeStyle = '#222'; g.lineWidth = 2; g.strokeRect(L, T, R - L, B - T);
    g.fillStyle = '#333'; g.font = '16px sans-serif';
    for (let k = 0; k <= 6; k++) g.fillText(String(sp.y0 + k * (sp.y1 - sp.y0) / 6), L - 42, B - k * (B - T) / 6 + 5);
    for (let k = 0; k <= 9; k++) g.fillText(String(sp.x0 + k * 200), L + k * 200 / (sp.x1 - sp.x0) * (R - L) - 14, B + 22);
    g.setLineDash([9, 6]); g.lineWidth = 2.4;
    for (const cv of sp.curves) {
      g.strokeStyle = cv.color; g.beginPath();
      cv.pts.forEach(([x, y], i) => { const X = L + (x - sp.x0) / (sp.x1 - sp.x0) * (R - L), Y = B - (y - sp.y0) / (sp.y1 - sp.y0) * (B - T);
        if (i) g.lineTo(X, Y); else g.moveTo(X, Y); });
      g.stroke();
    }
    const im = g.getImageData(0, 0, 1000, 670), px = im.data;   // 感光雜訊
    for (let i = 0; i < px.length; i += 4) { const n = (Math.random() - 0.5) * 16; px[i] += n; px[i + 1] += n; px[i + 2] += n; }
    g.putImageData(im, 0, 0);
    return c.toDataURL('image/png').split(',')[1];
  }, spec);
  return { name: spec.name, mimeType: 'image/png', buffer: Buffer.from(b64, 'base64') };
}
const ANG_COLORS = { 65: '#1a9c3a', 70: '#1f4fd1', 75: '#7a2bb5' };

// ---------------------------------------------------------------------------
const scenarios = {
  // S1 第一次打開頁面
  async S1(b) {
    const p = await open(b);
    await p.waitForTimeout(1500);
    await shot(p, 'S1_landing_1440x900');
    const modeLines = await oneLine(p, '[data-mode=auto]');
    check('S1.1', '模式切換的「Auto fit」字樣不換行', modeLines === 1, `${modeLines} 行`);
    check('S1.2', '沒資料時 Auto fit 按鈕停用', await p.isDisabled('#btnAuto'));
    check('S1.3', '停用時有說明原因（#autoWhy 非空）', (await txt(p, '#autoWhy')).length > 0, await txt(p, '#autoWhy'));
    const top = await p.$eval('#btnAuto', e => e.getBoundingClientRect().bottom);
    check('S1.4', '「開始 Auto fit」在第一屏內（900 px）', top <= 900, `bottom=${Math.round(top)}`);
    check('S1.5', '基板厚度預設 1 mm', (await p.inputValue('#autoBackThk')) === '1', await p.inputValue('#autoBackThk'));
    const st = await waitPy(p);
    check('S1.6', `Python 在 ${PY_TIMEOUT} 秒內就緒`, /就緒/.test(st), st);
    check('S1.7', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },

  // S2 範例資料 + Quick auto fit + 套用候選
  async S2(b) {
    const p = await open(b);
    await waitPy(p);
    await p.click('[data-mode=auto]');
    await p.click('#demo'); await p.waitForTimeout(1500);
    check('S2.1', '載入範例後資料資訊有內容', (await txt(p, '#dataInfo')).length > 0, await txt(p, '#dataInfo'));
    const sub = await modelSub(p);
    const ui = await p.inputValue('#autoSub');
    check('S2.2', 'Auto 面板的基板與模型一致（範例＝藍寶石）', sub && ui && sub.material && sub.material.toLowerCase().includes(ui.toLowerCase().slice(0, 3)), `model=${JSON.stringify(sub)} ui=${ui}`);
    await p.check('#autoBack'); await p.waitForTimeout(300);
    const sub2 = await modelSub(p);
    check('S2.3', '勾「背面反射」不會把模型基板換成別的材料', sub2 && sub && sub2.material === sub.material, `before=${JSON.stringify(sub)} after=${JSON.stringify(sub2)}`);
    await p.uncheck('#autoBack');
    await shot(p, 'S2_demo_autopanel');
    await p.fill('#autoThk', '40');
    check('S2.4', '有資料後 Auto fit 可按', !(await p.isDisabled('#btnAuto')), await txt(p, '#autoWhy'));
    const t0 = Date.now(); await p.click('#btnAuto');
    const seen = new Set();
    for (let i = 0; i < 600; i++) {
      const t = await txt(p, '#autoInfo'); seen.add(t.slice(0, 60));
      if (/完成|失敗/.test(t)) break; await p.waitForTimeout(500);
    }
    const info = await txt(p, '#autoInfo');
    check('S2.5', 'Quick auto fit 完成', /完成/.test(info) && !/失敗/.test(info), info.slice(0, 200));
    check('S2.6', '過程中有進度更新（≥ 2 種訊息）', seen.size >= 2, `${seen.size} 種，${((Date.now() - t0) / 1000).toFixed(1)} s`);
    await shot(p, 'S2_candidates', true);
    const cands = await p.$$('button[data-cand]');
    check('S2.7', '有候選可以套用', cands.length > 0, `${cands.length} 個`);
    const tbl = await p.$eval('button[data-cand="0"]', e => { const t = e.closest('table'), s = t && t.parentElement; return s ? [s.scrollWidth, s.clientWidth] : [0, 0]; }).catch(() => [0, 0]);
    check('S2.8', '候選表不需要橫向捲動', tbl[0] <= tbl[1] + 2, `scrollW=${tbl[0]} clientW=${tbl[1]}`);
    const reds = await p.$$eval('button[data-cand]', bs => bs.filter(b => /🔴/.test((b.closest('tr') || b).textContent)).length);
    check('S2.9', '範例資料至少有一個候選不是紅燈', reds < cands.length, `🔴×${reds} / ${cands.length}`);
    if (cands.length) {
      // Auto fit 完成後應直接自動套用建議候選：免手動點擊，右邊先顯示曲線、背景跑完完整擬合
      let early = '';
      for (let i = 0; i < 60; i++) {
        early = await txt(p, '#applyNote');
        if (/已自動套用/.test(early) && /先顯示|跑完/.test(early)) break;
        await p.waitForTimeout(250);
      }
      const earlyFit = await p.evaluate(() => { const g = document.getElementById('plot'); return !!(g && g.data && g.data.some(t => /擬合/.test(t.name || ''))); });
      check('S2.10a', '完成後自動套用建議模型並顯示曲線，背景接續完整擬合', /已自動套用/.test(early) && earlyFit, early.slice(0, 120));
      const r = await waitFit(p);
      check('S2.10', '自動套用後背景完整擬合完成', /完成：/.test(r), r.slice(0, 160));
      const applied = await p.evaluate(() => [...document.querySelectorAll('tr, #applyNote, #autoInfo *')].some(e => e.offsetParent && /已自動套用|已套用/.test(e.textContent)));
      check('S2.11', '套用後標出套用了哪個候選（「已自動套用／已套用」）', applied);
      const resVisible = await p.$eval('#ptab', e => { const r = e.getBoundingClientRect(); return r.top < innerHeight && r.bottom > 0; }).catch(() => false);
      check('S2.12', '套用後結果（參數表）在畫面內', resVisible);
      const undoVis = await p.evaluate(() => [...document.querySelectorAll('button')].some(b => b.offsetParent && !b.disabled && /復原/.test(b.textContent)));
      check('S2.13', '套用後看得到可按的「復原」', undoVis);
      await shot(p, 'S2_after_apply');
      await shot(p, 'S2_after_apply_full', true);
      const ptab = await txt(p, '#ptab');
      check('S2.14', '參數表標出停在邊界的參數（若有 ±>1e3）', !/±?\s*\d(\.\d+)?e\+?[3-9]/.test(ptab) || /上限|下限|邊界|無約束/.test(ptab), ptab.slice(0, 200));
    }
    check('S2.15', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },

  // S3 讀檔：壞檔、看不出種類的檔、Ψ／Δ 分開的檔
  async S3(b) {
    const p = await open(b);
    await waitPy(p);
    await p.setInputFiles('#fR', path.join(INPUTS, 'bad.dat')); await p.waitForTimeout(2500);
    const bad = await txt(p, '#dataInfo') + ' ' + await txt(p, '#status');
    check('S3.1', '壞檔會顯示錯誤', /失敗|錯誤|Error|看不出|不支援/.test(bad), bad);
    check('S3.2', '壞檔錯誤是白話、沒有 Python 例外名稱', !/ValueError|Traceback|KeyError/.test(bad), bad);
    await p.setInputFiles('#fR', path.join(INPUTS, 'S1_70.dat')); await p.waitForTimeout(2500);
    const nok = await txt(p, '#dataInfo') + ' ' + await txt(p, '#splitInfo') + ' ' + await txt(p, '#status');
    check('S3.3', '看不出種類的檔，提示要在檔名加 psi/del', /psi|del|Ψ|Δ/.test(nok) && /檔名/.test(nok), nok);
    await p.setInputFiles('#fR', [path.join(INPUTS, 'S1_psi_70.dat'), path.join(INPUTS, 'S1_del_70.dat')]); await p.waitForTimeout(3000);
    const sp = await txt(p, '#dataInfo') + ' ' + await txt(p, '#splitInfo');
    check('S3.4', 'Ψ、Δ 分開的檔一起選可以讀入', /70/.test(sp) && !/失敗|錯誤/.test(sp), sp);
    await shot(p, 'S3_split_loaded');
    check('S3.3b', '看不出種類的檔，提示也說可以用 header 標示', /header/i.test(nok), nok);
    await p.setInputFiles('#fR', [path.join(INPUTS, 'H_a_70.dat'), path.join(INPUTS, 'H_b_70.dat')]); await p.waitForTimeout(3000);
    const hd = await txt(p, '#dataInfo') + ' ' + await txt(p, '#splitInfo');
    check('S3.6', '檔名沒有 psi/del、靠 header 標示的 Ψ、Δ 檔可以讀入', /70/.test(hd) && /H_a_70/.test(hd) && !/失敗|錯誤|看不出/.test(hd), hd);
    await p.setInputFiles('#fR', [path.join(INPUTS, 'W_u16.dat'), path.join(INPUTS, 'W_notes.csv')]); await p.waitForTimeout(3000);
    const wu = await txt(p, '#dataInfo'), wn = await txt(p, '#notices');
    check('S3.7', 'UTF-16 的 WVASE .dat 和別的檔一起選：只載入 .dat、跳通知說明另一個沒載入', /W_u16\.dat/.test(wu) && /70/.test(wu) && !/失敗|看不出/.test(wu) && /W_notes\.csv/.test(wn), wu + ' | ' + wn);
    check('S3.5', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },

  // S4 手動建模：膜層、拖曳振盪器、厚度 0＝自動、擬合
  async S4(b) {
    const p = await open(b);
    await waitPy(p);
    await p.click('#demo'); await p.waitForTimeout(1000);
    await p.click('[data-mode=man]'); await p.waitForTimeout(500);
    await shot(p, 'S4_manual');
    const cramped = await p.$$eval('.layer .hd b', els => els.map(e => e.getBoundingClientRect()).filter(r => r.height > r.width * 1.5).length).catch(() => -1);
    check('S4.1', '膜層標頭沒有擠成直排', cramped === 0, `直排 ${cramped} 個`);
    await p.click('[data-t=eps]'); await p.waitForTimeout(800);
    // 把手：振盪器中心圓點（data-h=peak），Drude 是三角形（data-h=drude）
    const hs = await p.$$eval('#epsSvg .h[data-h=peak], #epsSvg .h[data-h=drude]', a => a.map(x => +x.dataset.j));
    await (await p.$('#epsWrap')).screenshot({ path: path.join(OUT, 'shots', 'S4_eps_drag.png') });
    const model = await p.evaluate(() => JSON.parse(localStorage.getItem('ef_model')));
    const oscs = model.layers.flatMap(L => (L.osc || []).map(o => o.type || o.kind || '')).filter(Boolean);
    const noHandle = oscs.map((t, j) => [t, j]).filter(([, j]) => !hs.includes(j)).map(([t, j]) => `osc${j + 1} ${t}`);
    check('S4.2', '每個振盪器（含 Drude）都有拖曳把手', noHandle.length === 0, noHandle.length ? '沒有把手：' + noHandle.join(', ') : `${hs.length} 個`);
    const brMissing = await p.evaluate(() => { const m = JSON.parse(localStorage.getItem('ef_model')); const L = m.layers.find(l => l.osc); return (L ? L.osc : []).map((o, j) => [o, j]).filter(([o, j]) => o.br && o.en && !document.querySelector(`#epsSvg rect.h[data-h=br][data-j="${j}"]`)).map(([o, j]) => `osc${j + 1}`); });
    check('S4.2b', '有 Br 的振盪器都有 Br 方塊', brMissing.length === 0, brMissing.join(', '));
    check('S4.3', '圖上有圖例或說明文字', (await txt(p, '#epsWrap')).length > 20);
    const c = await p.$('#epsSvg circle.h');
    if (c) {
      const bb = await c.boundingBox();
      const sig = () => p.evaluate(() => { const g = document.querySelector('.js-plotly-plot'); return g && g.data ? JSON.stringify(g.data.map(t => (t.y || []).slice(0, 5))) : ''; });
      const before = await sig();
      await p.mouse.move(bb.x + bb.width / 2, bb.y + bb.height / 2); await p.mouse.down();
      await p.mouse.move(bb.x + 60, bb.y - 30, { steps: 5 }); await p.mouse.up(); await p.waitForTimeout(1500);
      // 主圖在拖曳分頁時是隱藏的：使用者會切回 Ψ 分頁看，這裡也一樣
      await p.click('[data-t=psi]'); await p.waitForTimeout(800);
      check('S4.4', '還沒擬合前拖曳也會更新 Ψ/Δ 預覽（主圖曲線有變）', before !== await sig());
    }
    await p.click('[data-t=psi]');
    const thk = await p.$('input[data-p="layers.1.thk"][data-f="v"]');
    if (thk) { await thk.fill('0'); await thk.dispatchEvent('change'); }
    check('S4.5', '手動模式「開始擬合」可按，或停用時有說明', !(await p.isDisabled('#btnFit')) || (await p.isVisible('#autoWhy')));
    await p.click('#btnFit');
    const r = await waitFit(p);
    check('S4.6', '厚度 0（自動）可以擬合完成', /完成：/.test(r), r.slice(0, 160));
    const v = thk ? +(await p.inputValue('input[data-p="layers.1.thk"][data-f="v"]')) : NaN;
    check('S4.7', '擬合後厚度合理（範例 40 nm ± 5）', Math.abs(v - 40) < 5, `thk=${v}`);
    check('S4.8', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },

  // S5 Global fit 開關
  async S5(b) {
    const p = await open(b);
    await waitPy(p);
    await p.click('#demo'); await p.waitForTimeout(1000);
    const globPos = (ref) => p.evaluate((ref) => {
      const g = document.getElementById('globOn'), r = document.getElementById(ref);
      return {inAuto: !!g.closest('#autoPanel'), below: g.getBoundingClientRect().top >= r.getBoundingClientRect().bottom - 1, vis: !!g.offsetParent};
    }, ref);
    const pa = await globPos('autoBack');
    check('S5.5', 'Auto fit 模式：Global fit 開關在「穿透：考慮背面反射」下方', pa.inAuto && pa.below && pa.vis, JSON.stringify(pa));
    check('S5.6', 'Auto fit 模式：狀態說明只影響「套用」後的完整擬合', /套用/.test(await txt(p, '#globHint')), await txt(p, '#globHint'));
    await p.click('[data-mode=man]');
    const pm = await globPos('btnFit');
    check('S5.7', '手動建模：Global fit 開關回到「開始擬合」下方', !pm.inAuto && pm.below && pm.vis, JSON.stringify(pm));
    const state = [await txt(p, '#globHint'), await p.isVisible('#globHint')];
    check('S5.1', '擬合按鈕附近看得到 Global fit 目前狀態', state[1] && /關閉|開啟|Grid|Random|WVASE|DE/.test(state[0]), state[0]);
    // 進階功能預設收合；按狀態旁的「設定」會展開並看得到 Global fit 選單
    const advClosed = !(await p.evaluate(() => document.getElementById('advAll').open));
    await p.click('#globGo'); await p.waitForTimeout(400);
    check('S5.2', '進階功能預設收合；按「設定」會展開並看得到 Global fit 選單', advClosed && await p.isVisible('#glob'), `預設收合=${advClosed}`);
    await p.selectOption('#glob', { index: 1 }); await p.waitForTimeout(300);
    const state2 = await txt(p, '#globHint');
    check('S5.3', '改選單後狀態文字跟著變', state2 && state2 !== state[0], `${state[0]} → ${state2}`);
    await p.reload(); await p.waitForTimeout(1500);
    check('S5.4', '重新整理後 Global fit 設定保留（或有提示已重設）', (await p.inputValue('#glob')) !== 'off', await p.inputValue('#glob'));
    await p.context().close();
  },

  // S6 進階功能 + 報告匯出
  async S6(b) {
    const p = await open(b);
    await waitPy(p);
    await p.click('#demo'); await p.waitForTimeout(1000);
    await p.click('[data-mode=man]'); await p.click('#btnFit'); await waitFit(p);
    // S8.20 參數表的「WVASE／報告」數值單位切換
    const segOk = await p.evaluate(() => { const s = document.getElementById('pmodeSeg');
      return !!s && !!s.querySelector('[data-pmode=wvase]') && !!s.querySelector('[data-pmode=report]'); });
    await p.click('[data-pmode=wvase]').catch(() => {}); await p.waitForTimeout(300);
    const tW = await txt(p, '#ptab');
    await p.click('[data-pmode=report]').catch(() => {}); await p.waitForTimeout(300);
    const tR = await txt(p, '#ptab'), keep = await p.evaluate(() => localStorage.getItem('ef_pmode'));
    await p.click('[data-pmode=wvase]').catch(() => {}); await p.waitForTimeout(300);
    const tW2 = await txt(p, '#ptab');
    check('S8.20', '參數表有「WVASE／報告」切換，切換後表格改變、切回來相同，選擇會記住', segOk && tW.length > 0 && tR !== tW && tW2 === tW && keep === 'report',
      JSON.stringify({segOk, keep, w: tW.slice(0, 80), r: tR.slice(0, 80)}));
    for (const id of ['advAll', 'plBox', 'tsBox', 'hpBox', 'pbpBox', 'repBox']) await p.evaluate(i => { const e = document.getElementById(i); if (e) e.open = true; }, id);
    for (const [btn, info, name] of [['#btnPl', '#plInfo', 'Profile likelihood'], ['#btnTs', '#tsInfo', '厚度掃描'], ['#btnPbp', '#pbpInfo', '逐點 + KK'], ['#btnHp', '#hpInfo', 'Hampel 尖刺']]) {
      if (!(await p.$(btn))) { check('S6', name + ' 按鈕存在', false); continue; }
      const t0 = Date.now(); await p.click(btn);
      let localProgress = false, t = '';
      for (let i = 0; i < 600; i++) {
        t = await txt(p, info);
        if (/\d+\s*\/\s*\d+|%/.test(t)) localProgress = true;
        if (t && !/計算中|中…|等待/.test(t)) break; await p.waitForTimeout(500);
      }
      check(`S6.${name}`, `${name} 完成且有結果文字`, t.length > 0 && !/失敗|錯誤/.test(t), `${((Date.now() - t0) / 1000).toFixed(1)} s：${t.slice(0, 120)}`);
      const dt = (Date.now() - t0) / 1000;
      if (dt > 3) check(`S6.${name}.進度`, `${name}（超過 3 秒）的進度顯示在自己的面板`, localProgress, `${dt.toFixed(1)} s`);
    }
    const [dl] = await Promise.all([p.waitForEvent('download', { timeout: 8000 }).catch(() => null), p.click('#btnRepCsv')]);
    check('S6.csv', '「下載 CSV」有下載檔案', !!dl, dl ? dl.suggestedFilename() : p.errors.slice(-1)[0] || '');
    const [dl2] = await Promise.all([p.waitForEvent('download', { timeout: 15000 }).catch(() => null), p.click('#btnRepHtml')]);
    check('S6.html', '「下載 HTML 報告」有下載檔案', !!dl2, dl2 ? dl2.suggestedFilename() : p.errors.slice(-1)[0] || '');
    // 匯出薄膜 ε1、ε2：預設 300–2000 nm 每 10 nm，171 行、無表頭、tab、CRLF
    await p.waitForFunction(() => !document.getElementById('btnE12').disabled, null, { timeout: 15000 }).catch(() => {});
    const [dl3] = await Promise.all([p.waitForEvent('download', { timeout: 15000 }).catch(() => null), p.click('#btnE12').catch(() => {})]);
    let e12ok = false, e12d = p.errors.slice(-1)[0] || '';
    if (dl3) {
      const raw = fs.readFileSync(await dl3.path(), 'latin1');
      const lines = raw.split('\r\n');
      const rows = lines.slice(0, -1);
      e12ok = /^e1e2_.*\.txt$/.test(dl3.suggestedFilename()) && lines[lines.length - 1] === '' && rows.length === 171 &&
        rows.every(l => /^\d+\t\S+\t\S+$/.test(l)) && rows[0].startsWith('300\t') && rows[170].startsWith('2000\t');
      e12d = `${dl3.suggestedFilename()}：${rows.length} 行；${JSON.stringify(rows[0])}`;
    }
    check('S6.e1e2', '「下載 ε₁ε₂ .txt」171 行、tab、CRLF、300–2000 nm', e12ok, e12d);
    await shot(p, 'S6_advanced', true);
    check('S6.err', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },

  // S7 版面：三種寬度
  async S7(b) {
    for (const [w, h] of [[1440, 900], [1024, 768], [375, 800]]) {
      const p = await open(b, w, h);
      await p.waitForTimeout(1500);
      await shot(p, `S7_viewport_${w}`);
      const hor = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      check(`S7.${w}.a`, `${w} px 沒有整頁橫向捲動`, hor <= 2, `多出 ${hor} px`);
      const ml = await oneLine(p, '[data-mode=auto]');
      check(`S7.${w}.b`, `${w} px「Auto fit」字樣不換行`, ml === 1, `${ml} 行`);
      await p.click('#demo'); await p.waitForTimeout(1500);
      const clip = await p.evaluate(() => { const l = document.querySelector('.legend'); const s = l && l.closest('svg'); if (!l || !s) return 0; return l.getBoundingClientRect().right - s.getBoundingClientRect().right; });
      check(`S7.${w}.c`, `${w} px 主圖圖例沒有超出圖框`, clip <= 1, `超出 ${Math.round(clip)} px`);
      await shot(p, `S7_viewport_${w}_demo`, true);
      await p.context().close();
    }
  },
  // S8 WVASE 使用者（P5）：慣例、範圍、單位、用語
  async S8(b) {
    const p = await open(b);
    await waitPy(p);
    await p.click('#demo'); await p.waitForTimeout(1500);
    // S8.1 Δ 用 WVASE 慣例顯示：Δ 分頁的「Δ 70° 量測」等於 demo_R.dat 第 4 欄
    await p.click('[data-t=del]'); await p.waitForTimeout(800);
    const file = fs.readFileSync(path.join(ROOT, 'webapp', 'demo_R.dat'), 'utf8').split('\n').map(l => l.trim().split(/\s+/).map(Number)).filter(r => r.length >= 4 && r[1] === 70 && !isNaN(r[3]));
    const tr = await p.evaluate(() => { const g = document.getElementById('plot'); const t = g && g.data && g.data.find(t => /Δ/.test(t.name) && /70/.test(t.name) && /量測|Exp/.test(t.name)); return t ? [Array.from(t.x), Array.from(t.y)] : null; });
    let maxDiff = NaN;
    if (tr && file.length) { maxDiff = 0; file.slice(0, 20).forEach(r => { const i = tr[0].findIndex(x => Math.abs(x - r[0]) < 1e-6); if (i >= 0) maxDiff = Math.max(maxDiff, Math.abs(tr[1][i] - r[3])); }); }
    check('S8.1', '主圖的 Δ 量測值和 WVASE 檔案一致（±0.01°）', maxDiff < 0.01, `最大差 ${maxDiff}`);
    // S8.3 擬合範圍跟著資料
    await p.setInputFiles('#fR', path.join(INPUTS, 'W_400_1000.dat')); await p.waitForTimeout(2500);
    const wr = [await p.inputValue('#wmin').catch(() => ''), await p.inputValue('#wmax').catch(() => '')];
    check('S8.3', '載入 400–1000 nm 的資料後，擬合範圍跟著變（wmin ≥ 400、wmax ≤ 1000）', +wr[0] >= 399 && +wr[1] <= 1001, `wmin=${wr[0]} wmax=${wr[1]}`);
    // S8.2 eV 單位行
    await p.setInputFiles('#fR', path.join(INPUTS, 'W_eV.dat')); await p.waitForTimeout(2500);
    const ev = await txt(p, '#dataInfo') + ' ' + await txt(p, '#status');
    check('S8.2', '單位行是 eV 的 .dat 會換算成 300–2000 nm', /300.{0,3}2000/.test(ev), ev);
    // S8.7 量測 ⟨ε⟩ 圖
    const tabs = await p.$$eval('[data-t]', a => a.map(x => x.textContent));
    check('S8.7', '有畫量測 ⟨ε⟩（pseudo ε）的分頁', tabs.some(t => /⟨ε|pseudo|偽/.test(t)), tabs.join('/'));
    check('S8.16', 'Ψ 和 Δ 是兩個分頁', tabs.some(t => t.trim() === 'Ψ') && tabs.some(t => t.trim() === 'Δ'), tabs.join('/'));
    // S8.12 WVASE 用語
    // 進階功能預設收合，先展開再看用語
    await p.evaluate(() => { const d = document.getElementById('advAll'); if (d) d.open = true; });
    const body = await p.evaluate(() => document.body.innerText);
    const terms = ['Uniqueness', 'Point-by-point|Pt_by_Pt', 'Range', 'MSE'];
    const missing = terms.filter(t => !new RegExp(t, 'i').test(body));
    check('S8.12', '頁面保留 WVASE 用語（括號附英文）', missing.length === 0, missing.length ? '缺：' + missing.join(', ') : '');
    // S8.5 Lorentz style 選單
    const style = await p.evaluate(() => [...document.querySelectorAll('select option')].some(o => /Lor\.?\s*[0-7]|style/i.test(o.textContent)));
    check('S8.5', 'GenOsc 振盪器有 WVASE style（Lor.0/.2…）選擇', style);
    // S8.14 Full 和 Quick 用同一個「薄膜材料類別」選單；金屬在 Full 是由簡入繁，Quick 是直接一次擬合
    await p.click('[data-mode=auto]').catch(() => {}); await p.waitForTimeout(300);
    await p.selectOption('#autoMat', 'metal').catch(() => {});
    await p.click('[data-speed=Q]').catch(() => {}); await p.waitForTimeout(200);
    const qn = await txt(p, '#autoSpeedNote'), qMat = await p.isVisible('#autoMat');
    await p.click('[data-speed=F]').catch(() => {}); await p.waitForTimeout(200);
    const fn = await txt(p, '#autoSpeedNote'), fMat = await p.isVisible('#autoMat'), oldSel = await p.$('#autoKind, #autoMode');
    check('S8.14', 'Full 和 Quick 都用「薄膜材料類別」；金屬 Full 是由簡入繁，Quick 寫「直接一次擬合」', qMat && fMat && !oldSel && /由簡入繁/.test(fn) && /直接/.test(qn), `${qn}；${fn}`);
    // S8.17 Full 模式可以關掉比較慢的步驟
    await p.click('[data-speed=F]').catch(() => {}); await p.waitForTimeout(200);
    const st = await p.evaluate(() => ['stScan', 'stPbpAll', 'stExtras'].map(id => { const e = document.getElementById(id); return e && e.offsetParent !== null; }));
    const thkVis = await p.isVisible('#autoThk');
    check('S8.17', 'Full 模式有「要跑的步驟」勾選（厚度掃描、逐點 n,k、試加振盪器），也看得到大約厚度', st.every(Boolean) && thkVis, JSON.stringify({st, thkVis}));
    await p.click('[data-speed=Q]').catch(() => {}); await p.waitForTimeout(200);
    // S8.18 流程說明在頁面最後，可收合
    const fl = await p.evaluate(() => { const d = document.getElementById('flowAll'); const m = document.querySelector('main');
      return d ? {closed: !d.open, after: !!(m.compareDocumentPosition(d) & Node.DOCUMENT_POSITION_FOLLOWING) && !m.contains(d), q: /Quick/.test(d.textContent) && /由簡入繁/.test(d.textContent)} : null; });
    check('S8.18', '頁面最後有可收合的 Auto fit 流程說明（預設收合）', fl && fl.closed && fl.after && fl.q, JSON.stringify(fl));
    // S8.19 進階功能有擬合範圍和穿透權重，兩種模式都看得到
    await p.evaluate(() => { const d = document.getElementById('advAll'); if (d) d.open = true; });
    const rb = await p.evaluate(() => ['wmin', 'wmax', 'tWeight'].map(id => { const e = document.getElementById(id); return e && e.offsetParent !== null ? e.value : null; }));
    check('S8.19', 'Auto fit 模式在進階功能看得到擬合範圍和穿透權重（預設 100%）', rb.every(v => v != null) && rb[2] === '100', JSON.stringify(rb));
    // S8.15 Auto 面板看得到擬合範圍
    const rng = await txt(p, '#autoRange');
    check('S8.15', 'Auto 面板顯示擬合範圍（Range Select）', /\d+.{0,3}\d+\s*nm/.test(rng), rng);
    // S8.21 手動模式「＋ 表面粗糙層」一鍵插入 50% Bruggeman EMA，只勾厚度，且能匯出 e1e2
    await p.click('[data-mode=man]'); await p.waitForTimeout(300);
    await p.click('#addRough'); await p.waitForTimeout(400);
    const roughInfo = await p.evaluate(() => {
      const m = JSON.parse(localStorage.getItem('ef_model') || 'null');
      const r = m && m.layers && m.layers[1];
      const act = document.getElementById('manAct');
      const sticky = act ? getComputedStyle(act).position : '';
      return {
        ok: !!(r && r.kind === 'ema' && r.emaType === 'bruggeman' && r.matA === 'below' && r.matB === 'air'
          && r.thk && r.thk.fit === true && r.frac && r.frac.v === 0.5 && r.frac.fit === false),
        sticky,
      };
    });
    check('S8.21', '「＋ 表面粗糙層」插入 50% 耦合 Bruggeman EMA（只勾厚度）且主操作列 sticky',
      roughInfo.ok && roughInfo.sticky === 'sticky', JSON.stringify(roughInfo));
    // S8.22 振盪器選單包含 drude_rt (ρ, τ)
    const hasDrudeRt = await p.evaluate(() => [...document.querySelectorAll('select[data-f=otype] option')].some(o => o.value === 'drude_rt'));
    check('S8.22', 'GenOsc 振盪器選單支援 drude_rt (ρ, τ)', hasDrudeRt);
    // S8.22b 振盪器選單包含量子修正 Drude（drude_qc，Kern 2024）
    const hasDrudeQc = await p.evaluate(() => [...document.querySelectorAll('select[data-f=otype] option')].some(o => o.value === 'drude_qc'));
    check('S8.22b', 'GenOsc 振盪器選單支援量子修正 Drude（drude_qc）', hasDrudeQc);
    // S8.23 進階功能：Quick / Full 粗掃與精修、套用後迭代次數、安全上限自動夾取與一鍵還原預設
    await p.evaluate(() => { const d = document.getElementById('advAll'); if (d) d.open = true; const ib = document.getElementById('iterBox'); if (ib) ib.open = true; });
    const iterIds = ['iterQuickCoarse', 'iterQuick', 'iterFullCoarse', 'iterFull', 'iterApply'];
    const defIters = await p.evaluate(ids => ids.map(id => document.getElementById(id)?.value), iterIds);
    await p.fill('#iterQuickCoarse', '999'); await p.dispatchEvent('#iterQuickCoarse', 'change');
    await p.fill('#iterQuick', '999'); await p.dispatchEvent('#iterQuick', 'change');
    await p.fill('#iterFullCoarse', '1'); await p.dispatchEvent('#iterFullCoarse', 'change');
    await p.fill('#iterFull', '2'); await p.dispatchEvent('#iterFull', 'change');
    await p.fill('#iterApply', '80'); await p.dispatchEvent('#iterApply', 'change');
    const clampedIters = await p.evaluate(ids => ids.map(id => document.getElementById(id)?.value), iterIds);
    await p.click('#iterReset');
    const resetIters = await p.evaluate(ids => ids.map(id => document.getElementById(id)?.value), iterIds);
    check('S8.23', '進階功能可改 Quick / Full 粗掃與精修預設次數、受安全上限保護且可一鍵還原預設',
      defIters.join(',') === '10,60,12,60,32' && clampedIters.join(',') === '60,300,3,5,80' && resetIters.join(',') === '10,60,12,60,32',
      JSON.stringify({defIters, clampedIters, resetIters}));
    // S8.24 耗時過久提醒（Quick 高迭代 / Full 慢設定 / Global fit 多起點），預設快速設定時隱藏
    await p.click('[data-mode=auto]'); await p.click('[data-speed=Q]'); await p.waitForTimeout(100);
    const wDef = await p.evaluate(() => ({auto: document.getElementById('autoWarn').hidden, iter: document.getElementById('iterWarn').hidden}));
    await p.fill('#iterQuick', '200'); await p.dispatchEvent('#iterQuick', 'change');
    const wQHi = await p.evaluate(() => ({auto: !document.getElementById('autoWarn').hidden, iter: !document.getElementById('iterWarn').hidden, txt: document.getElementById('autoWarn').textContent}));
    await p.click('#iterReset');
    const wQReset = await p.evaluate(() => document.getElementById('autoWarn').hidden && document.getElementById('iterWarn').hidden);
    await p.click('[data-speed=F]'); await p.waitForTimeout(100);
    const wFull = await p.evaluate(() => ({vis: !document.getElementById('autoWarn').hidden, txt: document.getElementById('autoWarn').textContent}));
    await p.click('[data-speed=Q]');
    await p.click('[data-mode=man]'); await p.waitForTimeout(100);
    const wManDef = await p.evaluate(() => document.getElementById('manWarn').hidden);
    await p.evaluate(() => { const d = document.getElementById('advAll'); if (d) d.open = true; const gb = document.getElementById('globBox'); if (gb) gb.open = true; });
    await p.selectOption('#glob', 'grid'); await p.waitForTimeout(100);
    const wGlob = await p.evaluate(() => ({vis: !document.getElementById('manWarn').hidden, txt: document.getElementById('manWarn').textContent}));
    await p.selectOption('#glob', 'off');
    check('S8.24', 'Quick 高迭代、Full 慢設定與 Global fit 會顯示耗時提醒，還原預設後隱藏',
      wDef.auto && wDef.iter && wQHi.auto && wQHi.iter && /200/.test(wQHi.txt) && wQReset &&
      wFull.vis && /Full/.test(wFull.txt) && wManDef && wGlob.vis && /Global fit/.test(wGlob.txt),
      JSON.stringify({wDef, wQHi: {auto: wQHi.auto, iter: wQHi.iter}, wQReset, wFull: wFull.vis, wManDef, wGlob: wGlob.vis}));
    // S8.25 簡易兩欄 eV 穿透檔自動換算成 nm，無標頭預設 nm 且可手動切換 eV
    const evT = path.join(OUT, 'simple_T_ev.dat');
    fs.writeFileSync(evT, 'Energy(eV)\tT(%)\n1.0\t50\n2.0\t40\n4.0\t20\n');
    await p.setInputFiles('#fT', evT); await p.waitForTimeout(400);
    const tInfo1 = await txt(p, '#tUnitInfo');
    const nmT = path.join(OUT, 'simple_T_nohdr.dat');
    fs.writeFileSync(nmT, '1.0\t0.5\n2.0\t0.4\n4.0\t0.2\n');
    await p.setInputFiles('#fT', nmT); await p.waitForTimeout(400);
    const tInfoDef = await txt(p, '#tUnitInfo');
    await p.selectOption('#tXUnit', 'ev'); await p.waitForTimeout(400);
    const tInfoEv = await txt(p, '#tUnitInfo');
    check('S8.25', '簡易 T 檔標頭 eV 自動換算、無標頭預設 nm 且可手動切換 eV',
      /eV/.test(tInfo1) && !/eV/.test(tInfoDef) && /eV/.test(tInfoEv),
      JSON.stringify({tInfo1, tInfoDef, tInfoEv}));
    // S8.26 本機曲線圖追蹤（開啟對話框、自動找框＋排除紅線＋追蹤穿透曲線並載入）
    await p.click('#btnDigitize'); await p.waitForTimeout(150);
    const digOpen = await p.evaluate(() => document.getElementById('digDlg').open);
    await p.selectOption('#digKind', 'T');
    await p.evaluate(async () => {
      const c = document.createElement('canvas'); c.width = 480; c.height = 300;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#e4e4e4'; ctx.fillRect(0, 0, 480, 300);
      ctx.strokeStyle = '#222'; ctx.lineWidth = 2; ctx.strokeRect(60, 40, 360, 210);
      ctx.strokeStyle = '#d32f2f'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(65, 80); ctx.lineTo(415, 80); ctx.stroke(); // 紅線 Model Fit
      ctx.strokeStyle = '#2f452f'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(65, 190); ctx.lineTo(415, 130); ctx.stroke(); // 實驗線
      const blob = await new Promise(r => c.toBlob(r, 'image/png'));
      const dt = new DataTransfer();
      dt.items.add(new File([blob], 'syn_T.png', {type: 'image/png'}));
      const inp = document.getElementById('digFile');
      inp.files = dt.files;
      inp.dispatchEvent(new Event('change', {bubbles: true}));
    });
    await p.waitForTimeout(500);
    const digCanCommit = await p.evaluate(() => !document.getElementById('digCommit').disabled);
    const digSrc = await txt(p, '#digStatus');
    await p.click('#digCommit'); await p.waitForTimeout(400);
    const digLoaded = await txt(p, '#imgInfo');
    check('S8.26', '本機曲線圖追蹤可開啟對話框、自動找框追蹤並載入穿透 T（無需 AI）',
      digOpen && digCanCommit && /穿透 T：讀到/.test(digLoaded) && /T 追量測數據/.test(digSrc),
      JSON.stringify({digOpen, digCanCommit, digLoaded, digSrc}));
    check('S8.err', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },
  // S9 AI 讀圖（自備 API Key）：不連真的 AI、不用真的 Key。攔下 Gemini / OpenAI / Anthropic 的 API 請求，
  // 回傳預先寫好的結果（demo_R.dat 的 Ψ/Δ），測「設定 Key → 選照片 → 解析回應 → 載入數據 → 擬合」整段。
  async S9(b) {
    const rows = [];
    for (let w = 300; w <= 2000; w += 50) for (const a of [65, 70, 75])
      rows.push([w, a, +demoAt('psi', a, w).toFixed(2), +demoAt('delta', a, w).toFixed(2)]);
    const answer = JSON.stringify({ source: 'plot', rows, note: '測試用的假回應' });
    const PROV = {
      gemini: { url: '**/generativelanguage.googleapis.com/**', key: (h) => h['x-goog-api-key'],
        body: { candidates: [{ content: { parts: [{ text: answer }] } }] } },
      openai: { url: '**/api.openai.com/**', key: (h) => (h.authorization || '').replace('Bearer ', ''),
        body: { choices: [{ message: { content: answer } }] } },
      // Anthropic 的回應包在 ```json 區塊裡：順便測 parseAiJsonText 去掉圍欄
      anthropic: { url: '**/api.anthropic.com/**', key: (h) => h['x-api-key'],
        body: { content: [{ type: 'text', text: '以下是數據：\n```json\n' + answer + '\n```' }] } },
    };
    const cors = { 'access-control-allow-origin': '*', 'access-control-allow-headers': '*', 'access-control-allow-methods': 'POST, OPTIONS' };
    const photo = { name: 'wvase_screen.png', mimeType: 'image/png', buffer: null };
    for (const [prov, P] of Object.entries(PROV)) {
      const p = await open(b);
      const seen = { n: 0, key: '', image: false };
      await p.route(P.url, async (route) => {
        const req = route.request();
        if (req.method() === 'OPTIONS') return route.fulfill({ status: 204, headers: cors });
        seen.n++; seen.key = P.key(req.headers()) || ''; seen.image = (req.postData() || '').length > 2000;
        return route.fulfill({ status: 200, headers: { ...cors, 'content-type': 'application/json' }, body: JSON.stringify(P.body) });
      });
      if (!photo.buffer) Object.assign(photo, await drawPhoto(p, { name: photo.name, x0: 300, x1: 2100, y0: 5, y1: 35,
        curves: [65, 70, 75].map(a => ({ color: ANG_COLORS[a], pts: DEMO.psi[a] })) }));
      await waitPy(p);
      await p.click('#btnAiPhoto');
      await p.selectOption('#aiProv', prov);
      await p.fill('#aiKeyInput', `test-key-${prov}`);
      await p.click('#aiKeySave');
      const rowShown = await p.isVisible('#fImg');
      await p.selectOption('#imgKind', 'R');
      await p.setInputFiles('#fImg', photo);
      const info = await waitText(p, '#dataInfo', /角度/, 60);
      check(`S9.${prov}`, `${prov}：設定 Key 後選照片，送出請求（帶 Key 與圖片）並把回應載入成 3 個角度的數據`,
        rowShown && seen.n >= 1 && seen.key === `test-key-${prov}` && seen.image && /65°.*70°.*75°/.test(info),
        JSON.stringify({ rowShown, ...seen, info: info.slice(0, 90), img: (await txt(p, '#imgInfo')).slice(0, 80) }));
      if (prov === 'gemini') {
        await p.click('[data-mode=auto]');
        await p.selectOption('#autoSub', 'Al2O3').catch(() => {});
        await p.fill('#autoThk', '40');
        await p.click('#btnAuto');
        const done = await waitText(p, '#autoInfo', /完成|失敗/, 240);
        await p.waitForTimeout(3000);
        const thk = await fitThk(p);
        check('S9.fit', 'AI 讀進來的數據可以直接 Auto fit，厚度回到 40 nm 附近（±2 nm）',
          /完成/.test(done) && Math.abs(thk - 40) < 2, `thk=${thk} ${done.slice(0, 80)}`);
        await shot(p, 'S9_ai_fit');
      }
      check(`S9.${prov}.err`, '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
      await p.context().close();
    }
    // 錯誤路徑：Key 無效（HTTP 401）要顯示讀圖失敗與原因，不能卡在進度條
    const p = await open(b);
    await p.route('**/api.openai.com/**', (route) => route.request().method() === 'OPTIONS'
      ? route.fulfill({ status: 204, headers: cors })
      : route.fulfill({ status: 401, headers: { ...cors, 'content-type': 'application/json' }, body: JSON.stringify({ error: { message: 'Incorrect API key provided' } }) }));
    await p.click('#btnAiPhoto');
    await p.selectOption('#aiProv', 'openai');
    await p.fill('#aiKeyInput', 'bad-key');
    await p.click('#aiKeySave');
    await p.selectOption('#imgKind', 'R');
    await p.setInputFiles('#fImg', photo);
    const msg = await waitText(p, '#imgInfo', /失敗/, 30);
    check('S9.401', 'API Key 無效時顯示「讀圖失敗」與 API 的錯誤訊息，進度條收起來',
      /讀圖失敗/.test(msg) && /Incorrect API key/.test(msg) && await p.isHidden('#imgBar'), msg.slice(0, 120));
    await p.context().close();
  },

  // S10 本機曲線圖取點（不用 AI）：多角度 Ψ、Δ 各一張照片，三條彩色虛線會交叉；
  // 每個角度在線上點 2 下 → 套用 → Ψ/Δ 湊齊自動載入 → Auto fit 厚度回到 40 nm 附近。
  async S10(b) {
    const p = await open(b);
    await waitPy(p);
    await p.click('#btnDigitize');
    const SPEC = { psi: { y: [5, 35], lams: [1800, 700] }, delta: { y: [50, 350], lams: [1800, 1000] } };
    const res = {};
    for (const kind of ['psi', 'delta']) {
      const [y0, y1] = SPEC[kind].y;
      const photo = await drawPhoto(p, { name: `${kind}.png`, x0: 300, x1: 2100, y0, y1,
        curves: [65, 70, 75].map(a => ({ color: ANG_COLORS[a], pts: DEMO[kind][a] })) });
      await p.selectOption('#digKind', kind);
      await p.setInputFiles('#digFile', photo);
      await waitText(p, '#digStatus', /找框/, 20);
      for (const [id, v] of [['digX0', 300], ['digX1', 2100], ['digY0', y0], ['digY1', y1]]) {
        await p.fill('#' + id, String(v)); await p.dispatchEvent('#' + id, 'change');
      }
      const chips = await p.locator('#digAngChips [data-di]').allInnerTexts();
      for (let i = 0; i < chips.length; i++) {
        const a = parseFloat(chips[i]); if (!DEMO[kind][a]) continue;
        await p.click(`#digAngChips [data-di="${i}"]`);
        for (const lam of SPEC[kind].lams) {
          const box = await p.locator('#digRectCvs').boundingBox();
          const xf = (lam - 300) / 1800, yf = (demoAt(kind, a, lam) - y0) / (y1 - y0);
          await p.locator('#digRectCvs').click({ position: { x: xf * box.width, y: (1 - yf) * box.height } });
        }
      }
      res[kind + 'Chips'] = await p.locator('#digAngChips [data-di]').allInnerTexts();
      await shot(p, `S10_${kind}_traced`);
      await p.click('#digCommit');
      res[kind] = await txt(p, '#digStatus');
    }
    const info = await waitText(p, '#dataInfo', /角度/, 20);
    check('S10.1', '兩張照片（Ψ、Δ）每個角度都追到線，套用後自動合併載入 3 個角度',
      ['psiChips', 'deltaChips'].every(k => (res[k] || []).length === 3 && res[k].every(t => /✓/.test(t))) && /65°.*70°.*75°/.test(info),
      JSON.stringify({ ...res, info: info.slice(0, 90) }));
    await p.click('[data-mode=auto]');
    await p.selectOption('#autoSub', 'Al2O3').catch(() => {});
    await p.fill('#autoThk', '40');
    await p.click('#btnAuto');
    const done = await waitText(p, '#autoInfo', /完成|失敗/, 240);
    await p.waitForTimeout(3000);
    const thk = await fitThk(p);
    // 交叉曲線若追錯線（舊版的問題），厚度會跑到 30 nm 以下
    check('S10.2', '取點數據 Auto fit 厚度回到 40 nm 附近（±3 nm）', /完成/.test(done) && Math.abs(thk - 40) < 3, `thk=${thk} ${done.slice(0, 80)}`);
    await shot(p, 'S10_fit');
    check('S10.err', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },
  // S11 換檔與停止：畫面說的資料和真正拿去擬合的資料要一致
  async S11(b) {
    const demoR = fs.readFileSync(path.join(ROOT, 'webapp', 'demo_R.dat'), 'utf8');
    const demoT = fs.readFileSync(path.join(ROOT, 'webapp', 'demo_T.dat'), 'utf8');
    const file = (name, text) => ({ name, mimeType: 'text/plain', buffer: Buffer.from(text) });
    const spiky = demoR.split(/\r?\n/).map((l) => { const c = l.trim().split(/\s+/);
      if (c.length >= 4 && [800, 1000].includes(+c[0])) { c[2] = String(+c[2] + 6); return c.join('\t'); } return l; }).join('\n');
    let n = 0;
    const sparseT = demoT.split(/\r?\n/).filter((l) => { const w = parseFloat(l); return !(w > 100) || n++ % 5 === 0; }).join('\n');
    const notes = (p) => p.$$eval('#notices .notice', (e) => e.map((x) => x.textContent).join(' | '));
    const setFile = async (p, sel, f) => { await p.setInputFiles(sel, f); await p.waitForTimeout(1500); };
    const mse = async (p) => {
      await p.evaluate(() => { document.getElementById('runInfo').textContent = ''; document.getElementById('btnFit').click(); });
      const m = (await waitFit(p)).match(/MSE[^→，]*→\s*([\d.]+)/); return m ? +m[1] : NaN;
    };

    const p = await open(b);
    check('S11.0', '開頁時穿透預設勾選', await p.isChecked('#useT') && await p.isVisible('#fT'));
    await waitPy(p);
    await p.click('#demo'); await waitText(p, '#dataInfo', /demo_R/, 20);
    check('S11.1', '範例的 R、T 一起載入，不跳通知', (await notes(p)) === '', await notes(p));
    await setFile(p, '#fR', file('S1_r.dat', spiky));
    let pills = await txt(p, '#loadedFiles');
    check('S11.2', '上傳自己的反射後，範例的穿透 T 自動移除', /S1_r/.test(pills) && !/demo_T/.test(pills), pills);

    // 停止後仍要排除尖刺
    await p.click('[data-mode=man]');
    const raw = await mse(p);
    await p.evaluate(() => document.getElementById('btnHp').click()); await waitText(p, '#hpInfo', /\d+ 個/, 30);
    await p.evaluate(() => document.getElementById('btnHpApply').click()); await waitText(p, '#hpInfo', /已排除/, 30);
    const clean = await mse(p);
    await p.evaluate(() => { document.getElementById('btnFit').click(); document.getElementById('btnStop').click(); });
    await p.waitForTimeout(500); await waitPy(p);
    const after = await mse(p);
    check('S11.3', '排除尖刺後按「停止」，再擬合仍然不含尖刺', clean < raw / 2 && Math.abs(after - clean) < 0.2 * clean,
      `MSE 原始 ${raw} / 排除後 ${clean} / 停止後再擬合 ${after}`);

    // 換反射：舊的穿透先不納入，問過才用
    await setFile(p, '#fT', file('S1_t.dat', demoT));
    check('S11.4', '載入新檔後，排除尖刺的設定取消並說明', /已取消/.test(await txt(p, '#hpInfo')), await txt(p, '#hpInfo'));
    await setFile(p, '#fR', file('S2_r.dat', demoR));
    let msg = await notes(p);
    check('S11.5', '換了反射檔：跳通知，舊的穿透檔先不納入擬合', /S2_r\.dat/.test(msg) && /S1_t\.dat/.test(msg) && !(await p.isChecked('#useT')), msg);
    await shot(p, 'S11_new_R');
    await p.click('#notices button:has-text("是，納入擬合")');
    check('S11.6', '回答「是」之後才納入', await p.isChecked('#useT') && (await notes(p)) === '');

    // 換穿透：反射仍是舊的 → 提醒；接著換反射就視為同一組
    await setFile(p, '#fT', file('S3_t.dat', demoT));
    msg = await notes(p);
    check('S11.7', '換了穿透檔：跳通知，說明反射仍是舊檔', /S3_t\.dat/.test(msg) && /S2_r\.dat/.test(msg), msg);
    await setFile(p, '#fR', file('S3_r.dat', demoR));
    check('S11.8', '先換 T 再換 R：視為同一組，不再問，T 照常納入', (await notes(p)) === '' && await p.isChecked('#useT'), await notes(p));

    // 波長點不同
    await setFile(p, '#fT', file('S3_t_sparse.dat', sparseT));
    msg = await notes(p);
    check('S11.9', 'R、T 波長點不同時跳通知，寫出兩邊的點數', /波長點不同/.test(msg), msg);
    await shot(p, 'S11_grid');
    await setFile(p, '#fT', file('S3_t.dat', demoT));
    check('S11.10', '換回波長一致的 T，波長通知消失', !/波長點不同/.test(await notes(p)), await notes(p));
    // 勾選穿透才顯示檔案上傳
    const picker = () => p.isVisible('#fT');
    const on = await picker(); await p.uncheck('#useT'); const off = await picker(); await p.check('#useT');
    check('S11.11', '穿透預設勾選並顯示檔案上傳；取消勾選就收起來，再勾又出現', on && !off && await picker());

    // 傳反、放錯欄位
    const two = (kind) => DEMO[kind][70].map((r) => r.join('\t')).join('\n') + '\n';
    const tBefore = await txt(p, '#loadedFiles');
    await setFile(p, '#fT', file('S4_psi_70.dat', two('psi')));
    check('S11.12', 'Ψ 檔放到穿透欄：不會被當成 T，改放到反射', (await txt(p, '#loadedFiles')) === tBefore && /S4_psi_70/.test(await txt(p, '#splitInfo')), await txt(p, '#status'));
    await p.setInputFiles('#fR', [file('S4_psi_70.dat', two('delta')), file('S4_del_70.dat', two('psi'))]); await p.waitForTimeout(1500);
    msg = await notes(p);
    check('S11.13', 'Ψ、Δ 兩個檔傳反時跳通知', /Ψ 和 Δ 可能傳反/.test(msg), msg);
    await p.setInputFiles('#fR', [file('S4_psi_70.dat', two('psi')), file('S4_del_70.dat', two('delta'))]); await p.waitForTimeout(1500);
    check('S11.14', '改成正確的檔後通知消失', !/傳反/.test(await notes(p)), await notes(p));
    await setFile(p, '#fT', file('S4_r.dat', demoR));
    check('S11.15', 'WVASE 反射檔放到穿透欄：自動載入成反射', /反射 R\s*S4_r/.test(await txt(p, '#loadedFiles')), await txt(p, '#loadedFiles'));
    const unl = (name, k) => file(name, DEMO.delta[70].map(([w], i) => `${w}\t${(k + i * 0.05).toFixed(3)}`).join('\n') + '\n');
    await setFile(p, '#fT', unl('S5.dat', 60));
    check('S11.16', '沒有標示的 % 穿透檔放到穿透欄：讀成 T，不跳範圍通知', /穿透 T\s*S5\.dat/.test(await txt(p, '#loadedFiles')) && !/0–100%/.test(await notes(p)), await notes(p));
    await setFile(p, '#fT', unl('S6.dat', 150));
    check('S11.17', '沒有標示、數值超過 100 的檔（例如 Δ）放到穿透欄：跳通知', /0–100%/.test(await notes(p)), await notes(p));
    // 不能確定是哪種資料 → 跳通知
    const unsure = async () => /不確定這是哪一種資料/.test(await notes(p));
    await setFile(p, '#fT', unl('S7.dat', 40));
    check('S11.19', '沒有標示的檔放到穿透欄：跳通知請使用者確認', await unsure() && /S7\.dat/.test(await notes(p)), await notes(p));
    await shot(p, 'S11_unsure');
    await p.click('#notices button:has-text("不是，移除穿透檔")'); await p.waitForTimeout(500);
    check('S11.20', '回答「不是」就移除穿透檔，通知消失', !(await unsure()) && !/S7/.test(await txt(p, '#loadedFiles')), await txt(p, '#loadedFiles'));
    await setFile(p, '#fT', file('S8_T.dat', 'nm\tDelta_70\n' + two('delta')));
    check('S11.21', '檔名像 T、表頭寫 Δ：跳通知', await unsure() && /檔名像是 穿透 T/.test(await notes(p)), await notes(p));
    await setFile(p, '#fR', file('S9_r.dat', demoR)); await setFile(p, '#fT', file('S9_t.dat', demoT));
    check('S11.22', '標示清楚的 R、T 檔不跳「不確定」通知', !(await unsure()), await notes(p));
    check('S11.18', 'R、T 檔名顯示在「上傳數據檔」區塊裡', await p.evaluate(() => { const b = document.getElementById('loadedFiles').parentElement; return b.contains(document.getElementById('fR')) && b.contains(document.getElementById('fT')) && b.lastElementChild.id === 'loadedFiles'; }));
    check('S11.err', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },
  // S12 復原、化學式下標、壞的 σ_T、多樣品警告
  async S12(b) {
    const demoR = fs.readFileSync(path.join(ROOT, 'webapp', 'demo_R.dat'), 'utf8');
    const file = (name, text) => ({ name, mimeType: 'text/plain', buffer: Buffer.from(text) });
    const p = await open(b);
    await waitPy(p);
    await p.click('#demo'); await waitText(p, '#dataInfo', /demo_R/, 20);
    await p.click('[data-mode=man]');
    const saved = () => p.evaluate(() => localStorage.getItem('ef_model'));
    const click = async (id) => { await p.evaluate((x) => document.querySelector(x).click(), id); await p.waitForTimeout(300); };
    await click('#addLayer');
    const m0 = await saved(), n0 = JSON.parse(m0).layers.length;
    await click('button[data-act=del][data-i="1"]');
    const n1 = JSON.parse(await saved()).layers.length;
    await click('button[data-act=del][data-i="1"]');
    const n2 = JSON.parse(await saved()).layers.length;
    await click('#undo'); await click('#undo');
    check('S12.1', '連刪兩層後按兩次「復原上一步」，模型完全還原', n1 === n0 - 1 && n2 === n0 - 2 && (await saved()) === m0, `${n0} → ${n1} → ${n2} → ${JSON.parse(await saved()).layers.length} 層`);
    await click('#resetModel');
    const reset = await saved(); await click('#undo');
    check('S12.2', '重設模型後可以復原', reset !== m0 && (await saved()) === m0);
    await click('#pasteModel');
    await p.evaluate((t) => { document.getElementById('modelText').value = t; }, reset);
    await click('#pasteModel'); const pasted = await saved(); await click('#undo');
    check('S12.3', '貼上模型 JSON 後可以復原', pasted !== m0 && (await saved()) === m0);
    check('S12.4', '沒有可復原的步驟時按鈕停用', await p.isDisabled('#undo'));

    const opts = await p.$$eval('#layers select option, select[aria-label="材料"] option', (o) => o.map((x) => [x.value, x.textContent]));
    const al = opts.find(([v]) => v === 'Al2O3'), bk = opts.find(([v]) => v === 'Glass_BK7');
    check('S12.5', '材料選單顯示 Al₂O₃，選項代號仍是 Al2O3，玻璃牌號 BK7 不變', !!al && al[1] === 'Al₂O₃' && !!bk && /BK7/.test(bk[1]), JSON.stringify([al, bk]));

    const wl = DEMO.psi[70].map((r) => r[0]);
    await p.setInputFiles('#fT', file('S1_t.dat', 'nm\tT\tsigma\n' + wl.map((w, i) => `${w}\t0.5\t${i === 3 || i === 9 ? 0 : 0.001}`).join('\n') + '\n'));
    const note = await waitText(p, '#notices', /σ_T/, 10);
    check('S12.6', '穿透檔有 2 點 σ_T 是 0：跳通知，其他點不變', /有 2 個波長點的誤差 σ_T 無效/.test(note), note);
    await shot(p, 'S12_sigma');
    check('S12.err', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },
  // S13 一鍵帶目前參數改跑 Full
  async S13(b) {
    const p = await open(b);
    await waitPy(p);
    await p.click('[data-mode=auto]');
    check('S13.1', '沒有資料時「帶目前參數改跑 Full」停用', await p.isDisabled('#autoCta .toFull'));
    await p.click('#demo'); await waitText(p, '#dataInfo', /demo_R/, 20);
    const look = (sel) => p.evaluate((s) => { const e = document.querySelector(s); return {vis: e.offsetParent !== null, hot: e.classList.contains('hot')}; }, sel);
    // 手動建模：先擬合，再一鍵改跑 Full
    await p.click('[data-mode=man]');
    await p.click('#btnFit'); await waitText(p, '#runInfo', /完成：MSE/, 120);
    const cool = await look('#manAct .toFull');
    check('S13.11', '殘差不大時按鈕仍在，樣式低調', cool.vis && !cool.hot, JSON.stringify(cool));
    await shot(p, 'S13_quiet');
    const before = await p.evaluate(() => JSON.parse(localStorage.getItem('ef_model')));
    const thk0 = +before.layers[1].thk.v, sub0 = before.layers[before.layers.length - 1].material;
    await p.click('#manAct .toFull');
    const info = await waitText(p, '#autoInfo', /逐步建模完成|失敗|沒有產生/, 240);
    const st = await p.evaluate(() => ({man: document.querySelector('#autoPanel').offsetParent !== null, full: document.querySelector('[data-speed=F]').classList.contains('on'),
      labels: [...document.querySelectorAll('#fullCands tr[data-ci] td:nth-child(4)')].map((e) => e.textContent), sub: document.getElementById('autoSub').value, thk: document.getElementById('autoThk').value}));
    check('S13.2', '從手動建模按一下就切到 Auto fit 的 Full 並開始跑', st.man && st.full && /逐步建模完成/.test(info), info.slice(0, 160));
    check('S13.3', '目前的參數帶過去續擬合，列成候選並和 Full 比較', st.labels.some((t) => /沿用目前參數續擬合/.test(t)) && /和目前的參數比較/.test(info), JSON.stringify({thk0, labels: st.labels.map((t) => t.slice(0, 30))}));
    check('S13.4', '基板沿用；大約厚度欄不會被偷偷填值（不縮小 Full 的掃描範圍）', st.sub === sub0 && st.thk === '', JSON.stringify([st.sub, sub0, st.thk]));
    await p.waitForFunction(() => /完整擬合完成|已完成完整擬合|沒有完成/.test(document.getElementById('applyNote').textContent), null, {timeout: 120000});
    const thk1 = await p.evaluate(() => JSON.parse(localStorage.getItem('ef_model')).layers[1].thk.v);
    check('S13.5', '公開範例的厚度約 40 nm', Math.abs(thk1 - 40) < 2, `${thk0} → ${thk1}`);

    // Quick 有結果、背景還在補跑時也能按；三種材料都有按鈕
    for (const mat of ['semiconductor', 'insulator', 'metal']) {
      await p.click('[data-speed=Q]'); await p.selectOption('#autoMat', mat);
      await p.waitForFunction(() => !document.querySelector('#autoCta .toFull').disabled, null, {timeout: 60000}).catch(() => {});
      check('S13.6', `材料選 ${mat} 時按鈕可用`, await p.isEnabled('#autoCta .toFull'));
    }
    await p.click('[data-speed=Q]'); await p.selectOption('#autoMat', 'insulator');   // 金屬膜故意選錯類別 → Quick 結果不好
    await p.click('#btnAuto'); await waitText(p, '#autoInfo', /Quick auto fit 完成|失敗/, 120);
    await p.waitForTimeout(300);
    const bg = await p.evaluate(() => ({busy: !document.getElementById('btnStop').disabled, on: !document.querySelector('#autoCta .toFull').disabled}));
    check('S13.7', 'Quick 套用結果後，背景還在補跑時按鈕也可以按', bg.on, JSON.stringify(bg));
    const note = await waitText(p, '#notices', /建議改跑 Full/, 240);
    check('S13.8', 'Quick 結果不理想會跳通知，附「帶目前參數改跑 Full」', /建議改跑 Full/.test(note), note);
    const hot = await look('#autoCta .toFull');
    check('S13.12', '殘差大時按鈕變醒目', hot.vis && hot.hot, JSON.stringify(hot));
    await shot(p, 'S13_notice');
    await p.selectOption('#autoMat', 'metal');
    await p.click('#notices .notice[data-key=full] button');
    const info2 = await waitText(p, '#autoInfo', /逐步建模完成|失敗|沒有產生/, 240);
    check('S13.9', '按通知上的按鈕直接改跑 Full，通知收起', /逐步建模完成/.test(info2) && !(await p.$('#notices .notice[data-key=full]')), info2.slice(0, 200));
    await shot(p, 'S13_full');
    // 背景補跑途中改跑：先停掉背景，再接著跑 Full
    await p.waitForFunction(() => document.getElementById('btnStop').disabled, null, {timeout: 120000});
    await p.click('[data-speed=Q]'); await p.selectOption('#autoMat', 'insulator');
    await p.click('#btnAuto');
    await p.waitForFunction(() => /Quick auto fit 完成/.test(document.getElementById('autoInfo').textContent) && !document.querySelector('#autoCta .toFull').disabled, null, {timeout: 120000});
    const mid = await p.evaluate(() => !document.getElementById('btnStop').disabled);
    await p.selectOption('#autoMat', 'metal'); await p.click('#autoCta .toFull');
    const info3 = await waitText(p, '#autoInfo', /逐步建模完成|失敗|沒有產生/, 300);
    check('S13.10', '背景還在算時按下，會停掉背景並跑完 Full', mid && /逐步建模完成/.test(info3), `背景中=${mid}；${info3.slice(0, 120)}`);
    check('S13.err', '沒有 JS 錯誤', p.errors.length === 0, p.errors.join(' | '));
    await p.context().close();
  },
};

(async () => {
  const b = await chromium.launch();
  console.log(`BASE_URL=${BASE}\nINPUTS=${INPUTS}\nOUT=${OUT}`);
  for (const [k, fn] of Object.entries(scenarios)) {
    if (ONLY.length && !ONLY.includes(k)) continue;
    cur = k; console.log(`\n== ${k}`);
    try { await fn(b); } catch (e) { check(k + '.crash', '情境跑完沒有例外', false, e.message); }
  }
  await b.close();
  const fail = results.filter(r => !r.ok);
  fs.writeFileSync(path.join(OUT, 'report.json'), JSON.stringify({ base: BASE, date: new Date().toISOString(), results }, null, 1));
  const md = [`# UX 測試結果\n\n- 網址：${BASE}\n- 時間：${new Date().toISOString()}\n- 通過 ${results.length - fail.length} / ${results.length}\n`,
    '| 情境 | 檢查 | 結果 | 細節 |', '|---|---|---|---|',
    ...results.map(r => `| ${r.scenario} | ${r.id} ${r.desc} | ${r.ok ? '✅' : '❌'} | ${r.detail.replace(/\|/g, '/').replace(/\n/g, ' ')} |`)].join('\n');
  fs.writeFileSync(path.join(OUT, 'summary.md'), md + '\n');
  console.log(`\n通過 ${results.length - fail.length} / ${results.length}；結果在 ${OUT}/summary.md`);
  if (process.env.CI) process.exitCode = fail.length ? 1 : 0;   // GitHub Actions：有失敗就標紅
})();
