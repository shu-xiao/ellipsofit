// ellipsofit JS 計算核心：讀資料檔、色散模型、多層膜 TMM（Ψ/Δ、T）、WVASE MSE
// 逐式移植自 Python 核心（ellipsometry/core/io.py、dispersion.py、oscillators.py、tmm_vec.py、tmm_calc.py），
// 讓網頁不用等 Pyodide 就能預覽模型和拖曳調參。擬合仍交給 Python。
// 數值一致性由 tests/test_js_core.py 對照 Python 檢查。
(function (root) {
'use strict';

const HC = 1239.841984;          // units.HC_eVnm（λ ↔ E 換算一律用這個值）
const CM1_TO_EV = HC * 1e-7;
const EPS64 = 2.220446049250313e-16;
const HBAR_EV_S = 6.582119569e-16;
const EPS0_SI = 8.854187817e-12;

class Unsupported extends Error {}

// ---------------------------------------------------------------------------
// 複數
// ---------------------------------------------------------------------------
const C = (re, im = 0) => ({re, im});
const add = (a, b) => C(a.re + b.re, a.im + b.im);
const sub = (a, b) => C(a.re - b.re, a.im - b.im);
const mul = (a, b) => C(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
const scl = (a, s) => C(a.re * s, a.im * s);
const conj = (a) => C(a.re, -a.im);
const neg = (a) => C(-a.re, -a.im);
const abs2 = (a) => a.re * a.re + a.im * a.im;
const cabs = (a) => Math.hypot(a.re, a.im);
function div(a, b) {
  // Smith 演算法，避免溢位
  if (Math.abs(b.re) >= Math.abs(b.im)) {
    const r = b.im / b.re, d = b.re + b.im * r;
    return C((a.re + a.im * r) / d, (a.im - a.re * r) / d);
  }
  const r = b.re / b.im, d = b.re * r + b.im;
  return C((a.re * r + a.im) / d, (a.im * r - a.re) / d);
}
function cexp(a) { const e = Math.exp(a.re); return C(e * Math.cos(a.im), e * Math.sin(a.im)); }
function clog(a) { return C(Math.log(cabs(a)), Math.atan2(a.im, a.re)); }
function csqrt(a) {
  // 主分支（同 numpy：虛部符號跟著輸入虛部，-0 視為負）；用穩定公式避免小虛部被消去
  if (a.re === 0 && a.im === 0) return C(0, a.im);
  const t = Math.sqrt((Math.abs(a.re) + cabs(a)) / 2);
  const negIm = a.im < 0 || (a.im === 0 && Object.is(a.im, -0));
  if (a.re >= 0) return C(t, a.im / (2 * t));
  return C(Math.abs(a.im) / (2 * t), negIm ? -t : t);
}
function cpow(a, p) { if (a.re === 0 && a.im === 0) return C(0, 0); return cexp(scl(clog(a), p)); }
function cdigamma(z) {
  // 遞迴推到 Re z ≥ 10 再用漸近展開
  let acc = C(0, 0);
  while (z.re < 10) { acc = sub(acc, div(C(1), z)); z = add(z, C(1)); }
  const zi = div(C(1), z), zi2 = mul(zi, zi);
  // ln z − 1/(2z) − Σ B_{2k}/(2k z^{2k})
  const B = [1 / 12, -1 / 120, 1 / 252, -1 / 240, 1 / 132, -691 / 32760, 1 / 12];
  let s = C(0, 0), p = zi2;
  for (const b of B) { s = add(s, scl(p, b)); p = mul(p, zi2); }
  return add(acc, sub(sub(clog(z), scl(zi, 0.5)), s));
}

// ---------------------------------------------------------------------------
// 特殊函數與數值 KK
// ---------------------------------------------------------------------------
function dawson(x) {
  // Rybicki 法（Numerical Recipes），取 h = 0.2、20 項，誤差 ~1e-15；|x| < 0.2 用 Taylor 級數
  const H = 0.2, NMAX = 20;
  if (!dawson.c) { dawson.c = []; for (let i = 0; i < NMAX; i++) dawson.c.push(Math.exp(-(((2 * i + 1) * H) ** 2))); }
  const xx = Math.abs(x);
  if (xx < 0.2) {
    // D(x) = Σ (−2x²)^k x / (1·3·…·(2k+1))
    let term = x, sum = x;
    for (let k = 1; k < 12; k++) { term *= -2 * x * x / (2 * k + 1); sum += term; }
    return sum;
  }
  const n0 = 2 * Math.round(0.5 * xx / H), xp = xx - n0 * H;
  let e1 = Math.exp(2 * xp * H); const e2 = e1 * e1;
  let d1 = n0 + 1, d2 = d1 - 2, sum = 0;
  for (let i = 0; i < NMAX; i++, d1 += 2, d2 -= 2, e1 *= e2) sum += dawson.c[i] * (e1 / d1 + 1 / (d2 * e1));
  return Math.sign(x) * Math.exp(-xp * xp) * sum / Math.sqrt(Math.PI);
}

function fft(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = 2 * Math.PI / len * (inverse ? 1 : -1), wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

function kkEps1Uniform(f, h) {
  // oscillators.kk_eps1_uniform：Maclaurin 法 Hilbert 轉換（FFT 卷積）
  const N = f.length - 1;
  const fext = new Float64Array(2 * N + 1);
  for (let j = 0; j <= 2 * N; j++) { const q = j - N; fext[j] = q < 0 ? -f[-q] : f[q]; }
  const klen = 4 * N + 1, kern = new Float64Array(klen);   // K'[m] = K_{2N−m}
  for (let m = 0; m < klen; m++) { const k = 2 * N - m; if (k % 2 !== 0) kern[m] = 1 / k; }
  const n = fext.length + klen - 1;
  let nfft = 1; while (nfft < n) nfft <<= 1;
  const ar = new Float64Array(nfft), ai = new Float64Array(nfft), br = new Float64Array(nfft), bi = new Float64Array(nfft);
  ar.set(fext); br.set(kern);
  fft(ar, ai, false); fft(br, bi, false);
  for (let i = 0; i < nfft; i++) { const r = ar[i] * br[i] - ai[i] * bi[i]; ai[i] = ar[i] * bi[i] + ai[i] * br[i]; ar[i] = r; }
  fft(ar, ai, true);
  const out = new Float64Array(N + 1);
  for (let i = 0; i <= N; i++) out[i] = (2 / Math.PI) * ar[3 * N + i];
  return out;
}

function interp(x, xs, ys) {   // np.interp（端點夾住）
  const n = xs.length;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[n - 1]) return ys[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
  return ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / (xs[hi] - xs[lo]);
}

function kkOnGrid(eps2fn, E, Emax = 60, h = 0.004) {
  const N = Math.ceil(Emax / h);
  const Eg = new Float64Array(N + 1); for (let i = 0; i <= N; i++) Eg[i] = i * h;
  const e2 = eps2fn(Eg), e1 = kkEps1Uniform(e2, h);
  const e2q = eps2fn(Float64Array.from(E));
  return E.map((x, i) => C(interp(x, Eg, e1), e2q[i]));
}

const _codyCache = new Map();
const _CODY_CACHE_MAX = 32;
function codyLorentzCached(E, A, E0, br, Eg, Ep, Et, Eu, Emax = 60, h = 0.004) {
  const EmaxEff = Math.min(Math.max(Emax, 15 * Math.abs(E0)), 200);
  const key = `${A}|${E0}|${br}|${Eg}|${Ep}|${Et}|${Eu}|${EmaxEff}|${h}`;
  let hit = _codyCache.get(key);
  if (hit) {
    _codyCache.delete(key);
    _codyCache.set(key, hit);
  } else {
    const N = Math.ceil(EmaxEff / h);
    const Egrid = new Float64Array(N + 1); for (let i = 0; i <= N; i++) Egrid[i] = i * h;
    const e2g = codyLorentzEps2(Egrid, A, E0, br, Eg, Ep, Et, Eu);
    const e1g = kkEps1Uniform(e2g, h);
    hit = {Egrid, e1g};
    _codyCache.set(key, hit);
    if (_codyCache.size > _CODY_CACHE_MAX) _codyCache.delete(_codyCache.keys().next().value);
  }
  const e2q = codyLorentzEps2(Float64Array.from(E), A, E0, br, Eg, Ep, Et, Eu);
  return E.map((x, i) => C(interp(x, hit.Egrid, hit.e1g), e2q[i]));
}

// ---------------------------------------------------------------------------
// GenOsc 振盪器（dispersion._genosc_term）
// ---------------------------------------------------------------------------
function peakParams(o) {
  const t = o.type.toLowerCase();
  let style = o.style == null ? (t === 'gaussian' ? 0 : 2) : +o.style;
  if (![0, 1, 2, 5, 6, 7].includes(style)) throw new Unsupported('不支援的振幅 style ' + style);
  const cm = style >= 5, base = cm ? style - 5 : style, k = cm ? CM1_TO_EV : 1;
  const en = (o.en || 0) * k, br = (o.br || 0) * k, amp = (o.amp || 0) * (style === 6 ? k : 1);
  const a = base === 0 ? amp : base === 1 ? (br !== 0 ? amp / br : 0) : (br !== 0 ? amp * en / br : 0);
  return [a, en, br];
}
function lorentzNumParams(o) {
  const style = o.style == null ? 2 : +o.style;
  if (![0, 1, 2, 5, 6, 7].includes(style)) throw new Unsupported('不支援的振幅 style ' + style);
  const cm = style >= 5, base = cm ? style - 5 : style, k = cm ? CM1_TO_EV : 1;
  const en = (o.en || 0) * k, br = (o.br || 0) * k, amp = (o.amp || 0) * (style === 6 ? k : 1);
  const num = base === 0 ? amp * br * en : base === 1 ? amp * en : amp * en * en;
  return [num, en, br];
}
function styleFactor(style, amp, en, br) {
  style = style == null ? 0 : +style;
  const cm = style >= 5, base = cm ? style - 5 : style, k = cm ? CM1_TO_EV : 1;
  const e = en * k, b = br * k, a = amp * (style === 6 ? k : 1);
  return [base === 0 ? a : base === 1 ? (b !== 0 ? a / b : 0) : (b !== 0 ? a * e / b : 0), e, b, k];
}

// Drude（WVASE Drd style，手冊 Vol.2 8-20）→ [ωp² (eV²), Γ (eV)]；style null = Drd.1
function drudeParams(o) {
  const style = o.style == null ? 1 : +o.style;
  if (![0, 1, 5, 6].includes(style)) throw new Error('不支援的 Drude style: ' + style);
  const k = style >= 5 ? CM1_TO_EV : 1, amp = +(o.amp || 0), br = +(o.br || 0), g = br * k;
  const wp2 = style === 0 || style === 5 ? amp * br * k * k : amp * k * k;
  return [Math.max(wp2, 0), g];
}
// pole spec → WVASE 強度 A（eV²）。新存檔用 A；舊存檔用 magnitude（= A/En²；En = 0 時 = A）
function poleA(P) {
  if (P == null) return 0;
  if (P.A != null) return +P.A;
  const pos = +P.position || 0, mag = +(P.magnitude || 0);
  return pos === 0 ? mag : mag * pos * pos;
}
function poleMerge(base, ov) {
  const out = Object.assign({}, base || {});
  if (ov && 'A' in ov) delete out.magnitude;
  if (ov && 'magnitude' in ov) delete out.A;
  return Object.assign(out, ov || {});
}

// simulate() 期間收集 Tauc-Lorentz 超出 WVASE 區間、表格材料外推、非被動材料的提醒
// （同 Python fitter.check_tauc_lorentz_bounds、check_material_warnings）
let _tlNotes = null;
function _tlNote(msg) { if (_tlNotes && !_tlNotes.includes(msg)) _tlNotes.push(msg); }
function taucLorentz(E, A, E0, Cc, Eg) {
  if (A === 0 || !(E0 > 0) || Math.abs(Cc) < 1e-12) return E.map(() => C(0, 0));
  const g4 = (x) => +x.toPrecision(4);
  if (Eg >= E0) _tlNote(`Tauc-Lorentz: Eg (${g4(Eg)} eV) >= E0 (${g4(E0)} eV)，超出 WVASE 允許範圍（ε2 在 Eg 以下為 0）`);
  if (Math.abs(Cc) >= 2 * E0) _tlNote(`Tauc-Lorentz: C (${g4(Math.abs(Cc))} eV) >= 2·E0 (${g4(2 * E0)} eV)，計算時 C 被夾到 2·E0，C 沒有作用`);
  // 同 Python oscillators.tauc_lorentz_eps：Eg ≥ E0 照公式算（不夾），C ≥ 2E0 公式不成立只能夾到 2E0
  Cc = Math.min(Math.abs(Cc), 2 * E0 * (1 - 1e-9));
  Eg = Math.max(Eg, 0);
  const alpha = Math.sqrt(4 * E0 * E0 - Cc * Cc), gamma2 = E0 * E0 - Cc * Cc / 2;
  const L1 = Math.log((E0 * E0 + Eg * Eg + alpha * Eg) / (E0 * E0 + Eg * Eg - alpha * Eg));
  const AT = Math.PI - Math.atan((2 * Eg + alpha) / Cc) + Math.atan((alpha - 2 * Eg) / Cc);
  const AT3 = Math.atan((alpha + 2 * Eg) / Cc) + Math.atan((alpha - 2 * Eg) / Cc);
  return E.map((e) => {
    const e2 = e > Eg ? A * E0 * Cc * (e - Eg) ** 2 / ((e * e - E0 * E0) ** 2 + Cc * Cc * e * e) / e : 0;
    const aln = (Eg * Eg - E0 * E0) * e * e + Eg * Eg * Cc * Cc - E0 * E0 * (E0 * E0 + 3 * Eg * Eg);
    const aat = (e * e - E0 * E0) * (E0 * E0 + Eg * Eg) + Eg * Eg * Cc * Cc;
    const z4 = (e * e - gamma2) ** 2 + alpha * alpha * Cc * Cc / 4;
    const es = Math.abs(e - Eg) < 1e-12 ? Eg + 1e-12 : e;
    const t1 = A * Cc * aln / (2 * Math.PI * z4 * alpha * E0) * L1;
    const t2 = -A * aat / (Math.PI * z4 * E0) * AT;
    const t3 = 4 * A * E0 * Eg * (e * e - gamma2) / (Math.PI * z4 * alpha) * AT3;
    let t4 = e > 0 ? -A * E0 * Cc * (e * e + Eg * Eg) / (Math.PI * z4 * e) * Math.log(Math.abs(es - Eg) / (es + Eg)) : 0;
    let t5 = 2 * A * E0 * Cc * Eg / (Math.PI * z4) * Math.log(Math.abs(es - Eg) * (es + Eg) / Math.sqrt((E0 * E0 - Eg * Eg) ** 2 + Eg * Eg * Cc * Cc));
    if (Eg === 0) t5 = 0;
    return C(t1 + t2 + t3 + t4 + t5, e2);
  });
}

function codyLorentzEps2(Ex, A, E0, br, Eg, Ep, Et, Eu) {
  const brEff = Math.max(Math.abs(br), 1e-12);
  const GL = (x) => {
    const dx2 = (x - Eg) ** 2, denG = dx2 + Ep * Ep;
    const G = denG > 0 ? dx2 / denG : 0;
    const L = (A * E0 * brEff * x) / ((x * x - E0 * E0) ** 2 + brEff * brEff * x * x);
    return G * L;
  };
  const Eta = Eg + Et, E1 = (Et > 0 && Eu > 0) ? Eta * GL(Eta) : 0;
  const Ecut = (Eta > 0) ? Math.min(Eu, 0.5 * Eta) : Eu;
  return Ex.map((x) => x > Eta ? GL(x) : (x > 0 && Et > 0 && Eu > 0 && Ecut > 0) ? E1 * (x >= Ecut ? 1 / x : x / (Ecut * Ecut)) * Math.exp((x - Eta) / Eu) : 0);
}

function gTilde(xi, g) {
  // −2ψ(g/ξ) − ξ/g − 2ψ(1 − ξ) − 1/ξ
  return sub(sub(sub(scl(cdigamma(div(C(g), xi)), -2), scl(xi, 1 / g)), scl(cdigamma(sub(C(1), xi)), 2)), div(C(1), xi));
}
function tanguyOne(e, A, Eg, br, R, lng) {
  if (A === 0 || !(R > 0) || !(Eg > 0)) return C(0, 0);
  const g = Math.exp(Math.min(100, Math.max(-30, lng)));
  const xi = (z) => { const u = scl(sub(C(Eg), z), g / R); return div(C(2), add(csqrt(u), csqrt(add(u, C(4))))); };
  const z = C(e, Math.max(Math.abs(br), 1e-12));
  const bracket = sub(add(gTilde(xi(z), g), gTilde(xi(neg(z)), g)), scl(gTilde(xi(C(0, 0)), g), 2));
  return scl(div(bracket, mul(z, z)), A * Math.sqrt(R));
}

// ---------- 量子修正 Drude（Kern et al. 2024, arXiv:2405.03704 Eq. 3；同 oscillators.drude_qc_eps）----------
const KB_EV = 8.617333262e-5, QCD_S_MAX = 12.0, QCD_PANELS = 64, QCD_ORDER = 16;
let QCD_NODES = null;
function gaussLegendre(n) {
  // Newton 法求 Legendre 多項式 P_n 的根（同 numpy.polynomial.legendre.leggauss）
  const x = new Float64Array(n), w = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let z = Math.cos(Math.PI * (i + 0.75) / (n + 0.5)), pp = 0;
    for (let it = 0; it < 100; it++) {
      let p1 = 1, p2 = 0;
      for (let j = 1; j <= n; j++) { const p3 = p2; p2 = p1; p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j; }
      pp = n * (z * p1 - p2) / (z * z - 1);
      const dz = p1 / pp; z -= dz;
      if (Math.abs(dz) < 1e-15) break;
    }
    x[n - 1 - i] = z; w[n - 1 - i] = 2 / ((1 - z * z) * pp * pp);
  }
  return [x, w];
}
function qcdNodes() {
  if (QCD_NODES) return QCD_NODES;
  const [xg, wg] = gaussLegendre(QCD_ORDER), umax = Math.sqrt(QCD_S_MAX), h = umax / QCD_PANELS;
  const s = new Float64Array(QCD_PANELS * QCD_ORDER), w = new Float64Array(QCD_PANELS * QCD_ORDER);
  for (let k = 0; k < QCD_PANELS; k++) {
    const a = k * h, b = (k + 1) * h;
    for (let i = 0; i < QCD_ORDER; i++) {
      const u = 0.5 * (b - a) * xg[i] + 0.5 * (a + b), idx = k * QCD_ORDER + i;
      s[idx] = u * u; w[idx] = 0.5 * (b - a) * wg[i] * 2 * u;
    }
  }
  return (QCD_NODES = [s, w]);
}
function qcdH(x, t) { return (1 - Math.pow(x * x + t * t, 0.25)) * Math.exp(-0.5 * x * x) / (1 + x * x); }
function hilbertEven(fn, x) {
  // (2x/π)·P∫₀^∞ f(s)/(x² − s²) ds，扣除 f(x) 去掉主值奇點，再加回解析的 log 項
  const [s, w] = qcdNodes(), fx = fn(x);
  let integ = 0;
  for (let i = 0; i < s.length; i++) {
    if (Math.abs(x - s[i]) < 1e-7 * Math.max(1, x)) {
      const dx = 1e-6 * Math.max(1, x), lo = Math.max(x - dx, 0);
      integ += w[i] * (-(fn(x + dx) - fn(lo)) / (x + dx - lo) / (2 * Math.max(x, 1e-300)));
    } else integ += w[i] * (fn(s[i]) - fx) / (x * x - s[i] * s[i]);
  }
  const xs = Math.abs(x - QCD_S_MAX) < 1e-9 ? QCD_S_MAX * (1 + 1e-9) : x;
  return (2 / Math.PI) * (x * integ + fx * 0.5 * Math.log(Math.abs((QCD_S_MAX + xs) / (QCD_S_MAX - xs))));
}
function drudeQcEps(E, wp2, g, Q, T) {
  if (!(wp2 > 0 && g > 0)) return E.map(() => C(0, 0));
  const q2 = Q * Q, t = Math.PI * KB_EV * Math.max(+T || 0, 0) / g, fn = (z) => qcdH(z, t);
  return E.map((e) => {
    const base = div(C(-wp2), C(e * e, g * e));
    if (q2 === 0) return base;
    const x = Math.abs(e) / g, pre = wp2 * q2 / (g * e);
    return add(base, C(pre * hilbertEven(fn, x), -pre * fn(x)));
  });
}

function genoscTerm(o, E, egapDefault) {
  const t = o.type.toLowerCase();
  const v = (k) => +(o[k] || 0);
  if (t === 'lorentz') {
    const [num, en, br] = lorentzNumParams(o);
    return E.map((e) => div(C(num), C(en * en - e * e, -br * e)));
  }
  if (t === 'harmonic') {
    const [num, en, br] = lorentzNumParams(o);
    return E.map((e) => div(C(num), C(en * en - e * e + 0.25 * br * br, -br * e)));
  }
  if (t === 'gaussian') {
    const [a, en, br] = peakParams(o), brAbs = Math.abs(br);
    if (brAbs < 1e-12) return E.map(() => C(0, 0));
    const s = brAbs / (2 * Math.sqrt(Math.log(2)));
    return E.map((e) => C(2 * a / Math.sqrt(Math.PI) * (dawson((e + en) / s) - dawson((e - en) / s)),
      a * (Math.exp(-(((e - en) / s) ** 2)) - Math.exp(-(((e + en) / s) ** 2)))));
  }
  if (t === 'drude') {
    const [wp2, g] = drudeParams(o);
    return E.map((e) => div(C(-wp2), C(e * e, g * e)));
  }
  if (t === 'drude_rt') {
    const rho = +(o.rho || 0), tau = +(o.tau || 0);
    if (!(rho > 0 && tau > 0)) return E.map(() => C(0, 0));
    const rhoSI = rho * 0.01, tauSI = tau * 1e-15;
    const g = HBAR_EV_S / tauSI;
    const wp2 = (HBAR_EV_S * HBAR_EV_S) / (EPS0_SI * rhoSI * tauSI);
    return E.map((e) => div(C(-wp2), C(e * e, g * e)));
  }
  if (t === 'drude_qc') return drudeQcEps(E, v('amp'), v('br'), v('Q'), (o.temp == null || o.temp === '') ? 300 : +o.temp);
  if (t === 'tauc_lorentz') return taucLorentz(E, v('amp'), v('en'), v('br'), v('Eg') > 0 ? v('Eg') : egapDefault);
  if (t === 'cody_lorentz') {
    const A = v('amp'), E0 = v('en'), br = v('br'), Eg = v('Eg') > 0 ? v('Eg') : egapDefault;
    const Ep = v('Ep'), Et = v('Et'), Eu = v('Eu');
    return codyLorentzCached(E, A, E0, br, Eg, Ep, Et, Eu);
  }
  if (t === 'tolo') {
    const [a, eto, bto, k] = styleFactor(o.style, v('amp'), v('en'), v('br')), elo = v('elo') * k, blo = v('blo') * k;
    return E.map((e) => scl(div(C(elo * elo - e * e, -blo * e), C(eto * eto - e * e, -bto * e)), a));
  }
  if (t === 'cppb') {
    const [phi, eg, br] = styleFactor(o.style, v('amp'), v('en'), v('br')), mu = o.mu == null ? -0.5 : +o.mu;
    const brEff = Math.max(Math.abs(br), 1e-12);
    const pre = scl(cexp(C(0, v('phase'))), phi);
    return E.map((e) => { const z = C(2 * eg - 2 * e, -brEff); return mul(pre, Math.abs(mu) < 1e-12 ? clog(z) : cpow(div(C(brEff), z), mu)); });
  }
  if (/^cpm[0-3]$/.test(t)) {
    const kind = +t[3], A = v('amp'), En = v('en'), br = v('br');
    if (!(En > 0)) return E.map(() => C(0, 0));
    const brEff = Math.max(Math.abs(br), 1e-12);
    const sign = (kind === 0 || kind === 1) ? 1 : -1;
    return E.map((e) => {
      const chi = scl(C(e, brEff), 1 / En), chi2 = mul(chi, chi), small = cabs(chi) < 1e-4;
      if (kind === 0 || kind === 3) {
        const f = small
          ? add(C(0.25), scl(chi2, 5 / 64))
          : div(sub(sub(C(2), csqrt(add(C(1), chi))), csqrt(sub(C(1), chi))), chi2);
        return scl(f, sign * A / (En ** 1.5));
      }
      const g = small
        ? add(C(1), scl(chi2, 0.5))
        : neg(div(clog(sub(C(1), chi2)), chi2));
      return scl(g, sign * A);
    });
  }
  if (t === 'tanguy') return E.map((e) => tanguyOne(e, v('amp'), v('Eg'), v('br'), v('R'), v('lng')));
  throw new Unsupported('JS 核心還不支援振盪器 ' + o.type);
}

// ---------------------------------------------------------------------------
// 材料
// ---------------------------------------------------------------------------
function pchipSlopes(x, y) {
  // scipy PchipInterpolator 的導數（內點加權調和平均，端點三點公式）
  const n = x.length, h = [], m = [], d = new Float64Array(n);
  if (n < 2) return d;
  for (let i = 0; i < n - 1; i++) {
    const dx = x[i + 1] - x[i];
    h.push(dx);
    m.push(dx === 0 ? 0 : (y[i + 1] - y[i]) / dx);
  }
  if (n === 2) { d[0] = d[1] = m[0]; return d; }
  for (let k = 1; k < n - 1; k++) {
    if (Math.sign(m[k - 1]) !== Math.sign(m[k]) || m[k - 1] === 0 || m[k] === 0) { d[k] = 0; continue; }
    const w1 = 2 * h[k] + h[k - 1], w2 = h[k] + 2 * h[k - 1];
    d[k] = (w1 + w2) / (w1 / m[k - 1] + w2 / m[k]);
  }
  const edge = (h0, h1, m0, m1) => {
    const denom = h0 + h1;
    if (denom === 0) return 0;
    let dd = ((2 * h0 + h1) * m0 - h0 * m1) / denom;
    if (Math.sign(dd) !== Math.sign(m0)) dd = 0;
    else if (Math.sign(m0) !== Math.sign(m1) && Math.abs(dd) > Math.abs(3 * m0)) dd = 3 * m0;
    return dd;
  };
  d[0] = edge(h[0], h[1], m[0], m[1]);
  d[n - 1] = edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
  return d;
}
function makePchip(x, y) {
  const d = pchipSlopes(x, y), n = x.length;
  return (q) => {
    if (q <= x[0]) return y[0];          // 範圍外：端點常數外推（Pointwise 的行為）
    if (q >= x[n - 1]) return y[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (x[mid] <= q) lo = mid; else hi = mid; }
    const h = x[hi] - x[lo], t = (q - x[lo]) / h, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * y[lo] + (t3 - 2 * t2 + t) * h * d[lo] + (-2 * t3 + 3 * t2) * y[hi] + (t3 - t2) * h * d[hi];
  };
}

const library = {};   // name → {wl, n, k, fn}
function registerTable(name, wl, n, k) {
  const idx = wl.map((_, i) => i).sort((a, b) => wl[a] - wl[b]);
  const W = [], N = [], K = [];
  for (const i of idx) {
    const w = +wl[i];
    if (W.length && w === W[W.length - 1]) continue;
    W.push(w); N.push(+n[i]); K.push(+k[i]);
  }
  if (W.length < 2) throw new Error(`材料 ${name} 有效不重複波長點數不足 2 點`);
  library[name] = {wl: W, n: N, k: K, fn: [makePchip(W, N), makePchip(W, K)]};
}
function parseCsvTable(text) {
  // Pointwise.from_csv：欄名 wavelength_nm, n, k
  const lines = String(text || '').split(/\r?\n/).filter((l) => l.trim());
  if (!lines.length) throw new Error('CSV 內容為空');
  const head = lines[0].split(',').map((s) => s.trim());
  const iw = head.indexOf('wavelength_nm'), in_ = head.indexOf('n'), ik = head.indexOf('k');
  if (iw < 0 || in_ < 0 || ik < 0) throw new Error('CSV 需要欄名 wavelength_nm, n, k');
  const need = Math.max(iw, in_, ik);
  const wl = [], n = [], k = [];
  for (const l of lines.slice(1)) {
    const raw = l.split(',');
    if (raw.length <= need) continue;
    const sw = raw[iw].trim(), sn = raw[in_].trim(), sk = raw[ik].trim();
    if (!sw || !sn || !sk) continue;
    const vw = Number(sw), vn = Number(sn), vk = Number(sk);
    if (isFinite(vw) && isFinite(vn) && isFinite(vk)) { wl.push(vw); n.push(vn); k.push(vk); }
  }
  if (wl.length < 2) throw new Error('CSV 有效數據不足 2 筆');
  return {wl, n, k};
}
function loadLibrary(json) { for (const [name, t] of Object.entries(json)) registerTable(name, t.wl, t.n, t.k); }
function materialNames() { return ['air', ...Object.keys(library)].sort(); }

// 兩成分有效介質近似（Bruggeman / Maxwell-Garnett / Linear，對齊 dispersion.ema_epsilon）
const EMA_ALIASES = {bruggeman: 'bruggeman', bema: 'bruggeman', maxwell_garnett: 'maxwell_garnett', 'maxwell-garnett': 'maxwell_garnett', mg: 'maxwell_garnett', linear: 'linear'};
function emaEpsilon(epsA, epsB, fraction = 0.5, emaType = 'bruggeman', depolarization = 1 / 3) {
  const kind = EMA_ALIASES[String(emaType || 'bruggeman').trim().toLowerCase()];
  if (!kind) throw new Error('未知 EMA 類型: ' + emaType);
  const f = +fraction, q = +depolarization;
  if (f === 0) return epsA.map((x) => C(x.re, x.im));
  if (f === 1) return epsB.map((x) => C(x.re, x.im));
  if (kind === 'linear') return epsA.map((ea, i) => add(scl(ea, 1 - f), scl(epsB[i], f)));
  if (kind === 'maxwell_garnett') {
    if (q <= 0) return epsA.map((ea, i) => add(scl(ea, 1 - f), scl(epsB[i], f)));
    const qEff = Math.min(q, 1);
    return epsA.map((ea, i) => {
      const diff = sub(epsB[i], ea);
      const num = mul(ea, add(ea, scl(diff, qEff + f * (1 - qEff))));
      const den = add(ea, scl(diff, qEff * (1 - f)));
      return cabs(den) > 1e-30 ? div(num, den) : C(0, 0);
    });
  }
  if (q <= 0) return epsA.map((ea, i) => add(scl(ea, 1 - f), scl(epsB[i], f)));
  if (q >= 1) return epsA.map((ea, i) => {
    const den = add(scl(ea, f), scl(epsB[i], 1 - f));
    return cabs(den) > 1e-30 ? div(mul(ea, epsB[i]), den) : C(0, 0);
  });
  const inv2 = 0.5 / (1 - q), c4 = 4 * q * (1 - q);
  const bruggemanRoots = (ea, eb) => {
    const B = add(scl(ea, 1 - f - q), scl(eb, f - q));
    const s = csqrt(add(mul(B, B), scl(mul(ea, eb), c4)));
    const sAligned = (B.re * s.re + B.im * s.im) >= 0 ? s : neg(s);
    const rBig = scl(add(B, sAligned), inv2);
    const rSmall = cabs(rBig) > 1e-300 ? div(scl(mul(ea, eb), -q / (1 - q)), rBig) : C(0, 0);
    return [rBig, rSmall];
  };
  return epsA.map((ea, i) => {
    const eb = epsB[i];
    const [r1, r2] = bruggemanRoots(ea, eb);
    const scale = Math.max(cabs(ea) + cabs(eb), 1);
    if (Math.abs(r1.im - r2.im) <= 1e-13 * scale) {
      const d = 1e-9 * scale;
      const [rp1, rp2] = bruggemanRoots(C(ea.re, ea.im + d), C(eb.re, eb.im + d));
      const rp = rp1.im >= rp2.im ? rp1 : rp2;
      return cabs(sub(r1, rp)) <= cabs(sub(r2, rp)) ? r1 : r2;
    }
    return r1.im >= r2.im ? r1 : r2;
  });
}
function emaRefTarget(ref, layerIdx, nLayers) {
  let tok = null;
  if (typeof ref === 'string') { const low = ref.trim().toLowerCase(); if (low === 'below' || low === 'above') tok = low; }
  else if (ref && typeof ref === 'object' && 'ref' in ref) tok = String(ref.ref).trim().toLowerCase();
  if (!tok) return null;
  const target = tok === 'below' ? layerIdx + 1 : layerIdx - 1;
  if (target < 0 || target >= nLayers) throw new Error(`層 L${layerIdx} 的 EMA 耦合參照 "${tok}" 超出膜層範圍`);
  return target;
}
function resolveMaterialSpec(layers, index, seen) {
  const s = seen ? new Set(seen) : new Set();
  if (s.has(index)) throw new Error(`EMA 耦合層形成循環參照（L${index}）`);
  s.add(index);
  const spec = layers[index].material;
  if (!spec || typeof spec !== 'object' || String(spec.model || '').toLowerCase() !== 'ema') return spec;
  const out = Object.assign({}, spec);
  for (const key of ['material_a', 'material_b']) {
    const val = key in out ? out[key] : 'air';
    const target = emaRefTarget(val, index, layers.length);
    if (target != null) out[key] = resolveMaterialSpec(layers, target, s);
  }
  return out;
}

// 材料規格（config 的 material 欄位）→ 在波長 wl（nm）上的複數 ε
function epsilonOf(spec, wl) {
  if (typeof spec === 'string') {
    if (spec === 'air') return wl.map(() => C(1, 0));
    if (spec.toLowerCase() === 'sapphire_uniaxial' || spec.toLowerCase() === 'al2o3_uniaxial') {
      throw new Unsupported('JS 核心不支援單軸材料 ' + spec + '，交由 Python 計算');
    }
    const T = library[spec === 'sapphire' ? 'Sapphire_o_Sellmeier' : spec];
    if (!T) throw new Unsupported('JS 材料庫沒有 ' + spec);
    const lo = T.wl[0], hi = T.wl[T.wl.length - 1];
    if (wl.some((w) => w < lo || w > hi)) _tlNote(rangeWarningMsg(spec, lo, hi));
    return wl.map((w) => { const nc = C(T.fn[0](w), T.fn[1](w)); return mul(nc, nc); });
  }
  const model = (spec.model || '').toLowerCase(), p = spec.params || {};
  if (model === 'uniaxial' || model === 'polynomial_nk') {
    throw new Unsupported('JS 核心不支援色散模型 ' + model + '，交由 Python 計算');
  }
  if (model === 'cauchy') {
    const A = p.A ?? 1.5, B = p.B ?? 0.01, Cc = p.C ?? 0, k0 = p.k0 || 0, Bk = p.B_k || 0, le = (p.lambda_edge_nm ?? 400) / 1000;
    return wl.map((w) => { const u = w / 1000, n = A + B / u ** 2 + Cc / u ** 4, k = k0 > 0 ? k0 * Math.exp(Bk * 1.23984 * (1 / u - 1 / le)) : 0; const nc = C(n, k); return mul(nc, nc); });
  }
  if (model === 'gen_osc') {
    // create_dispersion：params 疊到 layer / oscillators / poles 上
    const layer = Object.assign({}, spec.layer || {});
    for (const k of ['e1_offset', 'egap']) if (k in p) layer[k] = p[k];
    const oscs = (spec.oscillators || []).map((o) => Object.assign({}, o));
    (p.oscillators || []).forEach((po, i) => { if (i < oscs.length && po && typeof po === 'object') Object.assign(oscs[i], po); });
    const poles = {};
    for (const [k, v] of Object.entries(layer.poles || {})) poles[k] = Object.assign({}, v);
    for (const [k, v] of Object.entries(p.poles || {})) poles[k] = poleMerge(poles[k], v);
    const E = wl.map((w) => HC / w);
    const eps = E.map(() => C(layer.e1_offset ?? 1, 0));
    for (const key of ['uv', 'ir']) {
      const P = poles[key]; if (!P) continue;
      // WVASE：ε1 = A/(En² − E²)，En = 0 時 −A/E²
      const pos = +P.position || 0, A = poleA(P);
      if (!A) continue;
      E.forEach((e, i) => {
        const d = pos === 0 ? -A / (e * e) : A / (pos * pos - e * e);
        eps[i] = add(eps[i], C(d, 0));
      });
    }
    for (const o of oscs) {
      if (o.active === false) continue;
      const term = genoscTerm(o, E, layer.egap || 0);
      term.forEach((t, i) => { eps[i] = add(eps[i], t); });
    }
    return eps;
  }
  if (model === 'ema') {
    const ma = spec.material_a ?? 'air', mb = spec.material_b ?? 'air';
    if ((typeof ma === 'string' && /^(below|above)$/i.test(ma.trim())) || (typeof mb === 'string' && /^(below|above)$/i.test(mb.trim()))) {
      throw new Error('EMA 耦合參照 "below"/"above" 需先透過 resolveMaterialSpec 解析');
    }
    const ea = nComplex(ma, wl).map((n) => mul(n, n));
    const eb = nComplex(mb, wl).map((n) => mul(n, n));
    const f = p.fraction ?? spec.fraction ?? 0.5;
    const q = p.depolarization ?? spec.depolarization ?? (1 / 3);
    const kind = spec.ema_type ?? p.ema_type ?? 'bruggeman';
    return emaEpsilon(ea, eb, f, kind, q);
  }
  throw new Unsupported('JS 核心還不支援材料模型 ' + model);
}
// 同 Python dispersion.NON_PASSIVE_MSG / range_warning_msg（字串要一模一樣）
const NON_PASSIVE_MSG = '有材料在部分波長 ε2 < 0（不符合被動吸收），計算時 ñ 取了共軛，等於把 ε2 當正值；'
  + '請檢查振盪器參數（例如 TOLO 的 Elo、Blo、Eto、Bto）';
function rangeWarningMsg(name, lo, hi) {
  return `材料 ${name} 的 n,k 表格範圍是 ${lo.toFixed(0)}–${hi.toFixed(0)} nm，超出的波長用端點值代替，那段的結果不可靠`;
}
function nComplex(spec, wl) {
  return epsilonOf(spec, wl).map((e) => {
    const n = csqrt(e);
    if (n.im < -1e-6) _tlNote(NON_PASSIVE_MSG);   // 非被動：仍取共軛（同 Python），但列進診斷警告
    return n.im < 0 ? conj(n) : n;
  });
}
// webapi.material_eps：ε = ñ²（ε2 < 0 時會被 ñ 的分支修正共軛，與 Python 相同）
function materialEps(spec, E) {
  const wl = E.map((e) => HC / e);
  const sq = (s) => nComplex(s, wl).map((n) => mul(n, n));
  const eps = sq(spec);
  const parts = [];
  if (spec && typeof spec === 'object' && spec.model === 'gen_osc') {
    for (const o of spec.oscillators || []) {
      try { parts.push(sq({model: 'gen_osc', layer: {e1_offset: 0, egap: 0, poles: {}}, oscillators: [o]}).map((x) => x.im)); }
      catch (e) { if (e instanceof Unsupported) throw e; parts.push(null); }
    }
  }
  return {E, e1: eps.map((x) => x.re), e2: eps.map((x) => x.im), parts};
}

// ---------------------------------------------------------------------------
// TMM（tmm_vec.py，逐波長）
// ---------------------------------------------------------------------------
function forwardCos(n, nsin) {
  const s = div(nsin, n), c = csqrt(add(sub(C(1), mul(s, s)), C(0, 0)));
  const nc = mul(n, c);
  const fwd = Math.abs(nc.im) > 100 * EPS64 ? nc.im > 0 : nc.re > 0;
  return fwd ? c : neg(c);
}
function iface(pol, ni, ci, nf, cf) {
  if (pol === 's') {
    const den = add(mul(ni, ci), mul(nf, cf));
    return [div(sub(mul(ni, ci), mul(nf, cf)), den), div(scl(mul(ni, ci), 2), den)];
  }
  const den = add(mul(nf, ci), mul(ni, cf));
  return [div(sub(mul(nf, ci), mul(ni, cf)), den), div(scl(mul(ni, ci), 2), den)];
}
function cohRParratt(pol, ns, ds, cs, wl) {
  const N = ns.length;
  let r = iface(pol, ns[N - 2], cs[N - 2], ns[N - 1], cs[N - 1])[0];
  for (let i = N - 2; i >= 1; i--) {
    const ph = scl(mul(ns[i], cs[i]), 4 * Math.PI * ds[i] / wl);
    const e2 = cexp(C(-ph.im, ph.re));
    const ri = iface(pol, ns[i - 1], cs[i - 1], ns[i], cs[i])[0];
    const x = mul(r, e2);
    r = div(add(ri, x), add(C(1), mul(ri, x)));
  }
  return r;
}
function cohRt(pol, ns, ds, nsin, wl) {
  const cs = ns.map((n) => forwardCos(n, nsin)), N = ns.length;
  const [r01, t01] = iface(pol, ns[0], cs[0], ns[1], cs[1]);
  let anyTZero = cabs(t01) < 1e-300;
  let a = anyTZero ? C(1) : div(C(1), t01), b = anyTZero ? r01 : div(r01, t01), c = b, d = a;
  let logScale = 0;
  for (let i = 1; i < N - 1; i++) {
    let dl = scl(mul(ns[i], cs[i]), 2 * Math.PI * ds[i] / wl);
    if (dl.im > 35) dl = C(dl.re, 35);
    const [ri, ti] = iface(pol, ns[i], cs[i], ns[i + 1], cs[i + 1]);
    if (cabs(ti) < 1e-300) { anyTZero = true; continue; }
    const em = div(cexp(C(dl.im, -dl.re)), ti), ep = div(cexp(C(-dl.im, dl.re)), ti);
    const m00 = em, m01 = mul(ri, em), m10 = mul(ri, ep), m11 = ep;
    [a, b, c, d] = [add(mul(a, m00), mul(b, m10)), add(mul(a, m01), mul(b, m11)), add(mul(c, m00), mul(d, m10)), add(mul(c, m01), mul(d, m11))];
    if (N > 10) {
      const mag = Math.max(cabs(a), cabs(c));
      if (mag > 1e100) { a = scl(a, 1 / mag); b = scl(b, 1 / mag); c = scl(c, 1 / mag); d = scl(d, 1 / mag); logScale += Math.log(mag); }
    }
  }
  if (anyTZero) return {r: cohRParratt(pol, ns, ds, cs, wl), t: C(0, 0), cs};
  const t = logScale ? scl(div(C(1), a), Math.exp(-logScale)) : div(C(1), a);
  return {r: div(c, a), t, cs};
}
function powerT(pol, t, ni, ci, nf, cf) {
  const num = pol === 's' ? mul(nf, cf).re : mul(nf, conj(cf)).re;
  const den = pol === 's' ? mul(ni, ci).re : mul(ni, conj(ci)).re;
  return Math.abs(den) > 1e-300 ? abs2(t) * num / den : 0;
}
function beamSum(c, z, nBack) {
  if (!isFinite(nBack)) {
    const den = sub(C(1), z);
    return cabs(den) > 1e-300 ? div(c, den) : C(0, 0);
  }
  const m = Math.floor(nBack), frac = nBack - m;
  let tot = C(0, 0), term = c;
  for (let i = 0; i < m; i++) { tot = add(tot, term); term = mul(term, z); }
  if (frac > 0) tot = add(tot, scl(term, frac));
  return tot;
}
function stokes(Spp, Sss, Sps) {
  const spPos = Math.max(Spp, 0), ssPos = Math.max(Sss, 0);
  const bothZero = spPos === 0 && ssPos === 0;
  const psi = bothZero ? 0 : Math.atan2(Math.sqrt(spPos), Math.sqrt(ssPos));
  const norm = Math.sqrt(Math.max(spPos * ssPos, 1e-300));
  const X = neg(Sps), cd = Math.min(Math.max(X.re / norm, -1), 1);
  const delta = bothZero ? 0 : Math.acos(cd) * (X.im < -1e-12 * norm ? -1 : 1);
  const I = spPos + ssPos, dop = bothZero ? 1 : Math.sqrt((spPos - ssPos) ** 2 + 4 * abs2(X)) / Math.max(I, 1e-300);
  return [psi, delta, 1 - Math.min(Math.max(dop, 0), 1)];
}
// 單一波長、單一角度：回傳 {psi, delta (rad), Spp, Sss, Sps, T?}
function incoherentSub(nAmb, fn, fd, nSub, dSub, nExit, th0, wl, nBack, firstFrac, wantT) {
  const nsin = scl(nAmb, Math.sin(th0));
  const fwdN = [nAmb, ...fn, nSub], fwdD = [Infinity, ...fd, Infinity];
  const revN = [nSub, ...fn.slice().reverse(), nAmb], revD = [Infinity, ...fd.slice().reverse(), Infinity];
  const cSub = forwardCos(nSub, nsin), cExit = forwardCos(nExit, nsin);
  const kz = scl(mul(nSub, cSub), 2 * Math.PI / wl);
  const single = Math.exp(-2 * kz.im * dSub), A = single * single;
  const coef = {};
  for (const pol of ['s', 'p']) {
    const f = cohRt(pol, fwdN, fwdD, nsin, wl), r = cohRt(pol, revN, revD, nsin, wl);
    const [rb, tb] = iface(pol, nSub, cSub, nExit, cExit);
    coef[pol] = {rf: f.r, tf: f.t, rfr: r.r, tfr: r.t, rb, tb, c0: f.cs[0]};
  }
  const pair = (P, S) => {
    const c = scl(mul(mul(mul(P.tf, P.rb), P.tfr), conj(mul(mul(S.tf, S.rb), S.tfr))), A);
    const z = scl(mul(mul(P.rfr, P.rb), conj(mul(S.rfr, S.rb))), A);
    const back = nBack > 0 ? beamSum(c, z, nBack) : C(0, 0);
    return add(scl(mul(P.rf, conj(S.rf)), firstFrac), back);
  };
  const p = coef.p, s = coef.s;
  const Spp = pair(p, p).re, Sss = pair(s, s).re, Sps = pair(p, s);
  const [psi, delta, depol] = stokes(Spp, Sss, Sps);
  const out = {psi, delta, depol, Spp, Sss, Sps};
  if (wantT) {
    const Tq = {};
    for (const pol of ['s', 'p']) {
      const q = coef[pol];
      const Tf = powerT(pol, q.tf, nAmb, q.c0, nSub, cSub), Tb = powerT(pol, q.tb, nSub, cSub, nExit, cExit);
      const den = 1 - abs2(q.rfr) * abs2(q.rb) * A;
      Tq[pol] = Math.abs(den) > 1e-300 ? Tf * single * Tb / den : 0;
    }
    out.Ts = Tq.s; out.Tp = Tq.p; out.T = 0.5 * (Tq.s + Tq.p);
  }
  return out;
}
function coherentFull(ns, ds, th0, wl, wantT) {
  const nsin = scl(ns[0], Math.sin(th0));
  const s = cohRt('s', ns, ds, nsin, wl), p = cohRt('p', ns, ds, nsin, wl);
  const absP = cabs(p.r), absS = cabs(s.r), bothZero = (absP === 0 && absS === 0);
  const prc = mul(neg(p.r), conj(s.r));
  const out = {psi: bothZero ? 0 : Math.atan2(absP, absS), delta: bothZero ? 0 : Math.atan2(prc.im, prc.re), Spp: abs2(p.r), Sss: abs2(s.r), Sps: mul(p.r, conj(s.r)), depol: 0};
  if (wantT) {
    const L = ns.length - 1;
    out.Ts = powerT('s', s.t, ns[0], s.cs[0], ns[L], s.cs[L]); out.Tp = powerT('p', p.t, ns[0], p.cs[0], ns[L], p.cs[L]);
    out.T = 0.5 * (out.Ts + out.Tp);
  }
  return out;
}

// T 依偏振取值：'u' 非偏振（uT）、'p'（pT）、's'（sT）；與 tmm_calc._pick_T 相同
function pickT(o, pol) { return pol === 'p' ? o.Tp : pol === 's' ? o.Ts : o.T; }
function normTPol(p) {
  const s = String(p || 'u').trim().toLowerCase(), m = {ut: 'u', pt: 'p', st: 's', t: 'u'}[s] || s;
  if (!['u', 'p', 's'].includes(m)) throw new Error('不支援的穿透偏振：' + p);
  return m;
}
// layers: [{material, thickness (nm 或 Infinity), coherent}]（含 ambient 與基板）
// opt.tAoi / opt.tPol：穿透量測的入射角（度）與偏振（tmm_calc.calculate 的 T_aoi_deg / T_pol）
function calculate(layers, wl, aois, opt = {}) {
  const nBack = opt.nBack ?? 0, firstFrac = opt.firstFrac ?? 1, wantT = !!opt.wantT, thkuni = +(opt.thkuni || 0);
  const thT = (+opt.tAoi || 0) * Math.PI / 180, polT = normTPol(opt.tPol);
  if (layers.slice(1, -1).some((L) => !L.coherent)) throw new Unsupported('JS 核心只支援相干膜層');
  const nk = layers.map((L, i) => nComplex(resolveMaterialSpec(layers, i), wl));
  const sub = layers[layers.length - 1], finite = isFinite(sub.thickness);
  const Nw = wl.length, Na = aois.length;
  // 厚度不均（tmm_calc._calculate_nonideal：5 點高斯取樣，強度量加權）
  let axis = [[1, 1]];
  if (thkuni) {
    const n = 5, u = Array.from({length: n}, (_, i) => -1 + 2 * i / (n - 1));
    const w = u.map((x) => Math.exp(-0.5 * (2 * x) ** 2)), sw = w.reduce((a, b) => a + b, 0);
    axis = u.map((x, i) => [Math.max(0, 1 + thkuni / 100 * x), w[i] / sw]);
  }
  const psi = [], delta = [], depol = [], T = wantT ? new Array(Nw).fill(0) : null;
  for (let i = 0; i < Nw; i++) {
    const nAmb = nk[0][i], nSub = nk[nk.length - 1][i], fn = nk.slice(1, -1).map((a) => a[i]), nExit = C(1, 0);
    const pr = [], dr = [], dp = [];
    for (let j = 0; j < Na; j++) {
      const th = (aois[j]) * Math.PI / 180;
      let Spp = 0, Sss = 0, Sps = C(0, 0), last = null;
      for (const [scale, wt] of axis) {
        const fd = layers.slice(1, -1).map((L) => L.thickness * scale);
        let o;
        if (!finite) o = coherentFull([nAmb, ...fn, nSub], [Infinity, ...fd, Infinity], th, wl[i], false);
        else if (sub.coherent) o = coherentFull([nAmb, ...fn, nSub, nExit], [Infinity, ...fd, sub.thickness, Infinity], th, wl[i], false);
        else o = incoherentSub(nAmb, fn, fd, nSub, sub.thickness, nExit, th, wl[i], nBack, firstFrac, false);
        Spp += wt * o.Spp; Sss += wt * o.Sss; Sps = add(Sps, scl(o.Sps, wt)); last = o;
      }
      if (axis.length === 1) { pr.push(last.psi * 180 / Math.PI); dr.push(last.delta * 180 / Math.PI); dp.push(last.depol); }
      else { const [a, b, c] = stokes(Spp, Sss, Sps); pr.push(a * 180 / Math.PI); dr.push(b * 180 / Math.PI); dp.push(c); }
    }
    psi.push(pr); delta.push(dr); depol.push(dp);
    if (T) {
      const dSubT = finite ? sub.thickness : 1e6;
      for (const [scale, wt] of axis) {
        const fd = layers.slice(1, -1).map((L) => L.thickness * scale);
        const o = (finite && sub.coherent)
          ? coherentFull([nAmb, ...fn, nSub, nExit], [Infinity, ...fd, sub.thickness, Infinity], thT, wl[i], true)
          : incoherentSub(nAmb, fn, fd, nSub, dSubT, nExit, thT, wl[i], Infinity, 1, true);
        T[i] += wt * pickT(o, polT);
      }
    }
  }
  return {psi, delta, depol, T, nk};
}

// ---------------------------------------------------------------------------
// 資料檔（io.py）
// ---------------------------------------------------------------------------
const isNum = (s) => s.trim() !== '' && isFinite(Number(s));
function argsort(a) { return a.map((_, i) => i).sort((x, y) => a[x] - a[y]); }
const X_EV_HEADER_RE = /(?:^|[\s,;(\[_/])ev(?:$|[\s,;)\]_/])|(?:energy|photon|hnu|hv)[_\s]*ev\b/i;
const X_NM_HEADER_RE = /(?:^|[\s,;(\[_/])nm(?:$|[\s,;)\]_/])|wavelength[_\s]*nm\b/i;
function normalizeXUnit(u) {
  const s = String(u || 'auto').trim().toLowerCase();
  if (!['auto', 'nm', 'ev'].includes(s)) throw new Error('不支援的橫軸單位：' + u);
  return s;
}
function headerXUnit(lines) {
  const nonComment = [], comments = [];
  for (const raw of lines.slice(0, 20)) {
    const s = raw.trim(); if (!s) continue;
    if (s[0] === '%' || s[0] === '#') { comments.push(s.replace(/^[%#]+\s*/, '')); continue; }
    const toks = s.split('%')[0].trim().replace(/,/g, ' ').split(/\s+/);
    if (toks.length >= 2 && isNum(toks[0]) && isNum(toks[1])) break;
    nonComment.push(s);
  }
  for (const group of [nonComment, comments]) {
    for (const body of group) {
      if (X_EV_HEADER_RE.test(body) && !X_NM_HEADER_RE.test(body)) return 'ev';
      if (X_NM_HEADER_RE.test(body)) return 'nm';
    }
  }
  return 'nm';
}
// 上傳的文字資料檔先轉成 UTF-8、統一換行（io._sniff_encoding 同規則）：
// UTF-16（有 BOM，或沒有 BOM 但一半位元組是 0）解碼後轉 UTF-8；只有 CR 的舊式換行改成 LF。
// 其他檔（純 ASCII / UTF-8）原樣傳回，不複製
function textEncodingOf(u) {
  if (u.length >= 2 && u[0] === 0xFF && u[1] === 0xFE) return 'utf-16le';
  if (u.length >= 2 && u[0] === 0xFE && u[1] === 0xFF) return 'utf-16be';
  const n = Math.min(u.length, 512) & ~1, half = n / 2;
  if (half >= 2) {
    let even = 0, odd = 0;
    for (let i = 0; i < n; i += 2) { if (u[i] === 0) even++; if (u[i + 1] === 0) odd++; }
    if (odd > 0.4 * half && even < 0.1 * half) return 'utf-16le';
    if (even > 0.4 * half && odd < 0.1 * half) return 'utf-16be';
  }
  return 'utf-8';
}
function normalizeTextBytes(buf) {
  const u = new Uint8Array(buf), enc = textEncodingOf(u);
  let s = null;
  if (enc !== 'utf-8') s = new TextDecoder(enc).decode(u);
  else if (u.indexOf(13) >= 0 && u.indexOf(10) < 0) s = new TextDecoder().decode(u);
  if (s == null) return buf;
  s = s.replace(/\r\n?/g, '\n');
  return new TextEncoder().encode(s).buffer;
}
function parseReflection(text, xUnit = 'auto') {
  const xu = normalizeXUnit(xUnit);
  const lines = text.split(/\r\n?|\n/);
  const head = lines.slice(0, 50).join('\n');
  if (/(VASEmethod|RTmethod)\[/.test(head)) return readWvaseReal(lines, xu);
  if (/AOI\s*=\s*([\d.]+)/i.test(head)) return readWvaseLong(lines, xu);
  return readWvaseWide(lines, xu);
}
// WVASE .dat 的單位行（io.wvase_unit / io.to_nm）：nm、eV、Å、µm、cm⁻¹
const UNIT_TO_NM = {nm: (x) => x, a: (x) => x / 10, 'å': (x) => x / 10, angstrom: (x) => x / 10, angstroms: (x) => x / 10, ang: (x) => x / 10,
  um: (x) => x * 1000, 'µm': (x) => x * 1000, 'μm': (x) => x * 1000, micron: (x) => x * 1000, microns: (x) => x * 1000,
  ev: (x) => HC / x, 'cm-1': (x) => 1e7 / x, '1/cm': (x) => 1e7 / x, 'cm^-1': (x) => 1e7 / x, 'cm⁻¹': (x) => 1e7 / x,
  wavenumber: (x) => 1e7 / x, wavenumbers: (x) => 1e7 / x};
const FILE_TAGS = new Set(['r', 't', 'rt', 'e', 'dpole', 'pt', 'st']);
function wvaseUnit(lines) {
  for (const line of lines.slice(0, 20)) {
    const p = line.trim().split(/\s+/); if (!p[0]) continue;
    if (isNum(p[0]) || (p.length >= 3 && ['e', 'dpole', 'pt', 'st', 't'].includes(p[0].toLowerCase()))) break;
    const t = line.trim(); if (t.includes('[') || p.length !== 1) continue;
    const u = t.toLowerCase(); if (FILE_TAGS.has(u)) continue;
    if (UNIT_TO_NM[u]) return u;
    throw new Error(`不認得的單位行「${t}」：可用 nm、eV、Å（A）、µm（um）、cm-1`);
  }
  return 'nm';
}
function toNm(x, unit) {
  if (unit !== 'nm' && !(x > 0)) throw new Error(`單位是 ${unit} 時，第一欄不能有 0 或負值`);
  return UNIT_TO_NM[unit](x);
}
function readWvaseReal(lines, xUnit = 'auto') {
  const rows = [], dpol = [];
  for (let line of lines) {
    line = line.trim(); if (!line) continue;
    const parts = line.split(/\s+/), tag = parts[0].toLowerCase();
    if (tag === 'e' || tag === 'dpole') {
      const vals = parts.slice(1).map(Number); if (!vals.every(isFinite)) continue;
      if (tag === 'e' && vals.length >= 4) rows.push(vals); else if (tag === 'dpole' && vals.length >= 3) dpol.push(vals);
      continue;
    }
    if (!isNum(parts[0]) || parts.length < 4) continue;
    const vals = parts.map(Number); if (!vals.every(isFinite)) continue;
    rows.push(vals);
  }
  if (!rows.length) throw new Error('找不到任何數據行');
  const unit = xUnit === 'auto' ? wvaseUnit(lines) : xUnit;
  if (unit !== 'nm') { for (const r of rows) r[0] = toNm(r[0], unit); for (const v of dpol) v[0] = toNm(v[0], unit); }
  const ncol = Math.min(...rows.map((r) => r.length));
  const aois = [...new Set(rows.map((r) => r[1]))].sort((a, b) => a - b);
  const pick = (aoi) => { const g = rows.filter((r) => r[1] === aoi); return argsort(g.map((r) => r[0])).map((i) => g[i]); };
  const ref = pick(aois[0]).map((r) => r[0]), Nw = ref.length;
  const hasSig = ncol >= 6, hasDp = ncol >= 8;
  const mk = (fill) => Array.from({length: Nw}, () => new Array(aois.length).fill(fill));
  const psi = mk(0), delta = mk(0), sp = hasSig ? mk(0) : null, sd = hasSig ? mk(0) : null;
  const dp = (hasDp || dpol.length) ? mk(NaN) : null, sdp = dp ? mk(NaN) : null;
  aois.forEach((aoi, j) => {
    const g = pick(aoi);
    if (g.length !== Nw || g.some((r, i) => Math.abs(r[0] - ref[i]) > 1e-8 + 1e-5 * Math.abs(ref[i]))) throw new Error(`AOI=${aoi}° 的波長與第一個 AOI 不一致`);
    g.forEach((r, i) => {
      psi[i][j] = r[2]; delta[i][j] = (((180 - r[3] + 180) % 360) + 360) % 360 - 180;   // Δ_tmm = 180° − Δ_WVASE
      if (hasSig) { sp[i][j] = r[4]; sd[i][j] = r[5]; }
      if (hasDp) { dp[i][j] = r[6]; sdp[i][j] = r[7]; }
    });
  });
  for (const v of dpol) {
    const j = aois.indexOf(v[1]); if (j < 0) continue;
    let bi = 0; ref.forEach((w, i) => { if (Math.abs(w - v[0]) < Math.abs(ref[bi] - v[0])) bi = i; });
    if (Math.abs(ref[bi] - v[0]) < 1e-6) { dp[bi][j] = v[2]; sdp[bi][j] = v.length > 3 ? v[3] : NaN; }
  }
  return {wavelength: ref, angles: aois, psi, delta, sigma_psi: sp, sigma_delta: sd, depol: dp, sigma_depol: sdp, x_unit: unit, is_wvase: true};
}
function readWvaseLong(lines, xUnit = 'auto') {
  const secs = []; let cur = null;
  for (const line of lines) {
    const m = /AOI\s*=\s*([\d.]+)/i.exec(line);
    if (m) { cur = {aoi: +m[1], rows: []}; secs.push(cur); continue; }
    if (!cur) continue;
    const s = line.trim(); if (!s || s[0] === '%' || s[0] === '#') continue;
    const p = s.split(/\s+/); if (!isNum(p[0])) continue;
    cur.rows.push(p.map(Number));
  }
  if (!secs.length) throw new Error('找不到任何 "AOI = xxx" 區段');
  if (!secs[0].rows.length) throw new Error('AOI 區段沒有數據行');
  const resolvedX = xUnit === 'auto' ? headerXUnit(lines) : xUnit;
  let ref = secs[0].rows.map((r) => r[0]), Nw = ref.length;
  for (const s of secs.slice(1)) if (s.rows.length !== Nw || s.rows.some((r, i) => Math.abs(r[0] - ref[i]) > 1e-6)) throw new Error(`AOI=${s.aoi}° 與第一段的波長不一致`);
  if (resolvedX !== 'nm') ref = ref.map((x) => toNm(x, resolvedX));
  const ord = argsort(ref); ref = ord.map((i) => ref[i]);
  const col = (k) => ord.map((i) => secs.map((s) => s.rows[i][k]));
  const sig = secs[0].rows[0].length >= 5;
  return {wavelength: ref, angles: secs.map((s) => s.aoi), psi: col(1), delta: col(2).map((r) => r.map(wvToTmm)), sigma_psi: sig ? col(3) : null, sigma_delta: sig ? col(4) : null, depol: null, x_unit: resolvedX, is_wvase: false};
}
// 長／寬格式和 WVASE 原始檔一樣存 WVASE 慣例 Δ（0–360°）；內部用 Δ_tmm = 180° − Δ_WVASE（同 io._wvase_to_tmm_delta）
const wvToTmm = (x) => (((180 - x + 180) % 360) + 360) % 360 - 180;
function readWvaseWide(lines, xUnit = 'auto') {
  const resolvedX = xUnit === 'auto' ? headerXUnit(lines) : xUnit;
  const body = lines.map((l) => l.split('%')[0].trim()).filter((l) => l && l[0] !== '#');
  if (!body.length) throw new Error('寬格式檔案沒有數據行');
  const header = body[0].split(/\s+/);
  if (header.every(isNum)) throw new Error('寬格式必須有 header（例如 Psi_65, Del_65）');
  const cols = {psi: {}, delta: {}, sigma_psi: {}, sigma_delta: {}};
  const map = {psi: 'psi', 'ψ': 'psi', del: 'delta', delta: 'delta', 'δ': 'delta', sigma_psi: 'sigma_psi', sigmapsi: 'sigma_psi', sigma_del: 'sigma_delta', sigmadel: 'sigma_delta'};
  header.slice(1).forEach((h, i) => {
    const m = /^(Psi|Ψ|Del|Delta|Δ|sigma_?Psi|sigma_?Del|Err)[_\-(\s]*(\d+(?:\.\d+)?)/i.exec(h); if (!m) return;
    const kind = map[m[1].toLowerCase()]; if (kind) cols[kind][+m[2]] = i + 1;
  });
  const angles = Object.keys(cols.psi).map(Number).sort((a, b) => a - b);
  if (!angles.length) throw new Error('寬格式 header 找不到 Psi_xx 欄');
  if (angles.some((a) => cols.delta[a] == null)) throw new Error('寬格式缺少對應角度的 Del_xx 欄');
  // 資料欄數可以比 header 多（例如多了沒標名的 σ 欄），只要涵蓋用到的欄就收；
  // 舊版要求欄數完全相等，不符時靜默丟掉全部資料、讀到 0 個波長也不報錯
  const need = 1 + Math.max(...Object.values(cols).flatMap((c) => Object.values(c)));
  const rows = body.slice(1).map((l) => l.split(/\s+/).map(Number)).filter((r) => r.length >= need && r.slice(0, need).every(isFinite));
  if (!rows.length) throw new Error(`寬格式沒有可用的數據行（每行至少要 ${need} 欄數字，才涵蓋 header 用到的欄）`);
  let wl = rows.map((r) => r[0]);
  if (resolvedX !== 'nm') wl = wl.map((x) => toNm(x, resolvedX));
  const ord = argsort(wl); wl = ord.map((i) => wl[i]);
  const g = (k) => ord.map((i) => angles.map((a) => rows[i][cols[k][a]]));
  const sig = angles.every((a) => cols.sigma_psi[a] != null && cols.sigma_delta[a] != null);
  return {wavelength: wl, angles, psi: g('psi'), delta: g('delta').map((r) => r.map(wvToTmm)), sigma_psi: sig ? g('sigma_psi') : null, sigma_delta: sig ? g('sigma_delta') : null, depol: null, x_unit: resolvedX, is_wvase: false};
}
// Ψ、Δ 分開的檔（io.read_psi_delta）：可沒有 header，用檔名含 psi / del 分辨
const PSI_NAME = /psi|Ψ|ψ/i, DEL_NAME = /(?<!mo)del|Δ|δ/i;
const stemOf = (name) => name.replace(/^.*[\\/]/, '').replace(/\.[^.]*$/, '');
const PSI_HEAD = /(?<![a-z])(psi|ψ)(?![a-z])|Ψ/i, DEL_HEAD = /(?<![a-z])(del|delta|δ)(?![a-z])|Δ/i;
const SPLIT_HEADER_HINT = '檔名沒有 psi／del 時，檔案開頭要有一行 header 標明這是哪一種，例如「nm  Psi_70」或「nm  Delta_70」（也可以用 % 或 # 開頭）';
function headerText(text) {   // io.header_text
  const out = [];
  for (const line of text.split(/\r?\n/).slice(0, 20)) {
    const raw = line.trim(), s = raw.replace(/^[%#]+/, '').trim(); if (!s) continue;
    const first = s.replace(/^[,;]+|[,;]+$/g, '').split(/[\s,;]+/)[0];
    if (isNum(first)) { if (!/^[%#]/.test(raw)) break; } else out.push(s);
  }
  return out.join('\n');
}
// 先看檔名；檔名看不出來就看 header（io.classify_psi_delta）
function classifyPsiDelta(name, text) {
  const st = stemOf(name), p = PSI_NAME.test(st), d = DEL_NAME.test(st);
  if (p !== d) return p ? 'psi' : 'delta';
  if (text != null && !(p && d)) {
    const h = headerText(text), hp = PSI_HEAD.test(h), hd = DEL_HEAD.test(h);
    if (hp !== hd) return hp ? 'psi' : 'delta';
  }
  return null;
}
function anglesFromText(text) {
  const re = /(?<![\d.])(\d{2}(?:\.\d+)?)(?![\d.]|\s*(?:nm|um|µm|mm|s|min|h|k|K|C|°C|%))/g, out = [];
  let m; while ((m = re.exec(text))) { const a = +m[1]; if (a >= 10 && a < 90 && !out.includes(a)) out.push(a); }
  return out;
}
function numericRows(text) {
  let header = ''; const rows = [];
  for (const line of text.split(/\r?\n/)) {
    const s = line.split('%')[0].split('#')[0].trim(); if (!s) continue;
    const v = s.replace(/^[,;]+|[,;]+$/g, '').split(/[\s,;]+/).map(Number);
    if (v.every(isFinite)) rows.push(v); else if (!rows.length && !header) header = s;
  }
  if (!rows.length) throw new Error('找不到任何數據行');
  const n = Math.min(...rows.map((r) => r.length));
  if (n < 2) throw new Error('每行至少要有 2 欄（波長、數值）');
  return {header, rows: rows.map((r) => r.slice(0, n))};
}
function splitTable(text, name, angles, xUnit = 'auto') {
  const resolvedX = xUnit === 'auto' ? headerXUnit(text.split(/\r?\n/)) : xUnit;
  const {header, rows} = numericRows(text), ncol = rows[0].length;
  if (resolvedX !== 'nm') for (const r of rows) r[0] = toNm(r[0], resolvedX);
  const byWl = (g) => argsort(g.map((r) => r[0])).map((i) => g[i]);
  if (ncol >= 3) {
    const u = [...new Set(rows.map((r) => r[1]))].sort((a, b) => a - b);
    if (u.length >= 1 && u.length <= 12 && rows.length >= 2 * u.length && u.every((x) => x >= 5 && x < 90)) {
      const out = new Map();
      for (const a of u) { const g = byWl(rows.filter((r) => r[1] === a)); out.set(a, [g.map((r) => r[0]), g.map((r) => r[2]), ncol >= 4 ? g.map((r) => r[3]) : null]); }
      return {map: out, xUnit: resolvedX};
    }
  }
  const hint = angles && angles.length ? angles : (anglesFromText(header).length ? anglesFromText(header) : anglesFromText(stemOf(name)));
  const g = byWl(rows), wl = g.map((r) => r[0]), k = ncol - 1, n = hint.length;
  if (!n) throw new Error(`${name}：看不出入射角。請把角度寫在檔名（例如 psi_70.dat）或在下方填角度`);
  const out = new Map();
  if (k === n) hint.forEach((a, j) => out.set(+a, [wl, g.map((r) => r[1 + j]), null]));
  else if (k === 2 * n) hint.forEach((a, j) => out.set(+a, [wl, g.map((r) => r[1 + 2 * j]), g.map((r) => r[2 + 2 * j])]));
  else throw new Error(`${name}：有 ${k} 個數值欄，但角度是 ${hint.join(', ')}（${n} 個），對不起來`);
  return {map: out, xUnit: resolvedX};
}
// files: [{name, text}]；opts: {angles, wvaseDelta(預設 true), xUnit('auto'|'nm'|'ev')}
function parsePsiDelta(files, opts = {}) {
  const xu = normalizeXUnit(opts.xUnit || opts.x_unit || 'auto');
  const P = new Map(), D = new Map(), units = new Set();
  for (const f of files) {
    const kind = f.kind || classifyPsiDelta(f.name, f.text);
    if (!kind) throw new Error(`${f.name}：檔名和 header 都看不出是 Ψ 還是 Δ。${SPLIT_HEADER_HINT}`);
    const res = splitTable(f.text, f.name, opts.angles, xu);
    units.add(res.xUnit);
    for (const [a, v] of res.map) (kind === 'psi' ? P : D).set(a, v);
  }
  if (!P.size || !D.size) throw new Error(`需要 Ψ 和 Δ 各至少一個檔（現在 Ψ ${P.size ? '有' : '沒有'}、Δ ${D.size ? '有' : '沒有'}）`);
  const angs = [...P.keys()].filter((a) => D.has(a)).sort((a, b) => a - b);
  if (!angs.length) throw new Error(`Ψ 和 Δ 檔的角度對不上：Ψ=${[...P.keys()].join(',')}，Δ=${[...D.keys()].join(',')}`);
  const wl = P.get(angs[0])[0];
  const onGrid = (x, y) => {
    if (x.length === wl.length && x.every((w, i) => Math.abs(w - wl[i]) <= 1e-8 + 1e-5 * Math.abs(wl[i]))) return y;
    if (wl[0] < x[0] - 1e-6 || wl[wl.length - 1] > x[x.length - 1] + 1e-6) throw new Error('Ψ、Δ 或各角度的波長範圍不一致，無法對齊');
    return wl.map((w) => interp(w, x, y));
  };
  const onGridAngle = (x, y) => {
    if (x.length === wl.length && x.every((w, i) => Math.abs(w - wl[i]) <= 1e-8 + 1e-5 * Math.abs(wl[i]))) return y;
    if (wl[0] < x[0] - 1e-6 || wl[wl.length - 1] > x[x.length - 1] + 1e-6) throw new Error('Ψ、Δ 或各角度的波長範圍不一致，無法對齊');
    const unw = y.slice();
    let off = 0;
    for (let i = 1; i < unw.length; i++) {
      if (!isFinite(unw[i]) || !isFinite(unw[i - 1])) continue;
      let diff = (unw[i] + off) - unw[i - 1];
      while (diff > 180) { off -= 360; diff -= 360; }
      while (diff < -180) { off += 360; diff += 360; }
      unw[i] += off;
    }
    return wl.map((w) => interp(w, x, unw));
  };
  const cols = angs.map((a) => { const [pw, pv, ps] = P.get(a), [dw, dv, ds] = D.get(a);
    return [onGrid(pw, pv), onGridAngle(dw, dv), ps ? onGrid(pw, ps) : null, ds ? onGrid(dw, ds) : null]; });
  const wv = opts.wvaseDelta !== false;
  const M = (k, f = (x) => x) => wl.map((_, i) => cols.map((c) => f(c[k][i])));
  const sig = cols.every((c) => c[2] && c[3]);
  return {wavelength: wl, angles: angs, psi: M(0), delta: M(1, (x) => wv ? (((180 - x + 180) % 360) + 360) % 360 - 180 : x),
    sigma_psi: sig ? M(2) : null, sigma_delta: sig ? M(3) : null, depol: null, x_unit: units.has('ev') ? 'ev' : 'nm', is_wvase: false};
}
// 自動辨識檔案是反射 R（'R' / 'psi' / 'delta'）還是穿透 T（'T'）
const T_NAME_RE = /(?:^|[_\-\s.])(?:pT|sT|uT|trans(?:mission)?|T(?!\d+\s*(?:k|c|nm|um|mm|a|mk|s|min|hr)\b))(?:[_\-\s.\d]|$)/i;
const T_HEAD_RE = /(?:^|[\s,;(\[])(%T|pT|sT|uT|trans(?:mission)?|T\s*\(\s*%\s*\)|T)(?:$|[\s,;)\]])/i;
// 檔案內容本身就寫明種類（WVASE 匯出檔的標記或資料行前綴）：'R' / 'T'，看不出來回傳 null
function wvaseKind(text) {
  const lines = String(text || '').split(/\r?\n/), head = lines.slice(0, 20).join('\n');
  if (/RTmethod\[/i.test(head)) return 'T';
  if (/VASEmethod\[/i.test(head) || /AOI\s*=\s*[\d.]+/i.test(head)) return 'R';
  for (const raw of lines.slice(0, 30)) {
    const p = raw.trim().split(/\s+/), t0 = p[0].toLowerCase();
    if (p.length >= 5 && ['pt', 'st', 'ut'].includes(t0) && isNum(p[1])) return 'T';
    if (p.length >= 5 && (t0 === 'e' || t0 === 'dpole') && isNum(p[1])) return 'R';
  }
  return null;
}
// 不能確定檔案種類的原因（網頁用來跳通知）；確定時回傳 null。role 是最後採用的種類：'psi' / 'delta' / 'T' / 'R'
const KIND_LABEL = {psi: 'Ψ', delta: 'Δ', T: '穿透 T', R: 'Ψ 和 Δ'};
function kindDoubt(name, text, role) {
  if (wvaseKind(text)) return null;
  const st = stemOf(name), h = headerText(String(text || ''));
  const pick = (psi, del, t) => psi && del ? 'R' : psi ? 'psi' : del ? 'delta' : t ? 'T' : null;
  const byName = pick(PSI_NAME.test(st), DEL_NAME.test(st), T_NAME_RE.test(st));
  const byHead = pick(PSI_HEAD.test(h), DEL_HEAD.test(h), T_HEAD_RE.test(h));
  if (!byName && !byHead) return '檔名和檔案開頭都沒有標示是哪一種資料';
  if (byName && byHead && byName !== byHead) return `檔名像是 ${KIND_LABEL[byName]}，檔案開頭卻標示 ${KIND_LABEL[byHead]}`;
  const label = byHead || byName;
  if (label !== role) return `檔案的標示是 ${KIND_LABEL[label]}`;
  if (byName && byName !== 'T' && !byHead && T_NAME_RE.test(st)) return `檔名同時有 ${KIND_LABEL[byName]} 和穿透 T 的標示`;
  if (role === 'psi' || role === 'delta') {
    let v = []; try { v = numericRows(String(text)).rows.map((r) => r[1]); } catch (e) { return null; }
    if (v.length && v.every((x) => x >= -0.05 && x <= 1.05)) return `標示是 ${KIND_LABEL[role]}，但數值都在 0–1 之間，像是穿透率`;
  }
  return null;
}
function classifyDataFile(name, text) {
  const txt = String(text || '');
  const lines = txt.split(/\r?\n/);
  const head = lines.slice(0, 20).join('\n');
  if (/RTmethod\[/i.test(head)) return 'T';
  if (/VASEmethod\[/i.test(head) || /AOI\s*=\s*[\d.]+/i.test(head)) return 'R';
  // 先看是否為明確的 Ψ / Δ 分開檔
  const pd = classifyPsiDelta(name, txt);
  if (pd) return pd;
  // 資料行前綴（WVASE pT/sT/uT vs E/dpolE）
  for (const raw of lines.slice(0, 30)) {
    const p = raw.trim().split(/\s+/);
    if (!p[0]) continue;
    const t0 = p[0].toLowerCase();
    if (p.length >= 5 && ['pt', 'st', 'ut'].includes(t0) && isNum(p[1])) return 'T';
    if (p.length >= 5 && (t0 === 'e' || t0 === 'dpole') && isNum(p[1])) return 'R';
  }
  const h = headerText(txt);
  const hasPsiDel = PSI_HEAD.test(h) || DEL_HEAD.test(h);
  if (hasPsiDel) return 'R';
  if (T_HEAD_RE.test(h) || T_NAME_RE.test(stemOf(name))) return 'T';
  // 檢查前幾行純數值：無標頭與檔名提示時，僅在「兩欄、檔名無入射角、且第 2 欄全落在 0–1.05（分數穿透率）」才自動歸為 T；
  // 避免把忘記寫 psi/del 的兩欄橢偏檔（例如 S1_70.dat，數值 10–360°）誤當成穿透 T
  const numRows = [];
  for (const raw of lines.slice(0, 40)) {
    const s = raw.split('%')[0].split('#')[0].trim(); if (!s) continue;
    const p = s.replace(/^[,;]+|[,;]+$/g, '').split(/[\s,;]+/).map(Number);
    if (p.length >= 2 && p.every(isFinite)) { numRows.push(p); if (numRows.length >= 5) break; }
  }
  if (numRows.length >= 2 && numRows.every((r) => r.length === 2) && !anglesFromText(stemOf(name)).length && numRows.every((r) => r[1] >= -0.05 && r[1] <= 1.05)) return 'T';
  return 'R';
}
const T_PERCENT_HEADER_RE = /(%T\b|T\s*%|T\s*\(\s*%\s*\)|\(\s*%\s*T?\s*\)|\bpercent\b|百分比)/i;
function headerMentionsPercent(lines) {
  for (const raw of lines.slice(0, 20)) {
    const s = raw.trim(); if (!s) continue;
    if (s[0] !== '%' && s[0] !== '#') {
      const toks = s.split('%')[0].trim().replace(/,/g, ' ').split(/\s+/);
      if (toks.length >= 2 && isFinite(Number(toks[0])) && isFinite(Number(toks[1]))) break;
    }
    const body = s.replace(/^[%#]+\s*/, '');
    if (T_PERCENT_HEADER_RE.test(body)) return true;
  }
  return false;
}
function parseTransmission(text, unit = 'auto', xUnit = 'auto') {
  if (!['auto', 'fraction', 'percent'].includes(unit)) throw new Error('不支援的穿透率單位：' + unit);
  const xu = normalizeXUnit(xUnit);
  const lines = text.split(/\r?\n/), rows = [];
  if (/RTmethod\[/.test(lines.slice(0, 5).join('\n'))) {
    // 與 io._read_transmission_wvase_real 相同：pT/sT/uT 前綴決定偏振，第 2 欄是入射角
    const POL = {pT: 'p', sT: 's', uT: 'u', T: 'u'}, pols = [];
    for (const line of lines) {
      const p = line.trim().split(/\s+/); if (!p[0]) continue;
      let v = p.map(Number), pol = 'u';
      if (!v.every(isFinite)) { if (p.length >= 5 && p[0] in POL) { v = p.slice(1).map(Number); if (!v.every(isFinite)) continue; pol = POL[p[0]]; } else continue; }
      rows.push(v); pols.push(pol);
    }
    if (!rows.length) throw new Error('找不到穿透數據');
    const unitWl = xu === 'auto' ? wvaseUnit(lines) : xu;
    if (unitWl !== 'nm') for (const r of rows) r[0] = toNm(r[0], unitWl);
    const s = argsort(rows.map((r) => r[0])), four = rows.every((r) => r.length >= 4);
    const aois = [...new Set(rows.map((r) => four ? Math.round(r[1] * 1e6) / 1e6 : 0))].sort((a, b) => a - b);
    if (aois.length > 1) throw new Error(`這個 T 檔含多個入射角（${aois.map((a) => a + '°').join(', ')}）；目前一次只能擬合一個入射角的 T，請分成單一角度的檔再載入`);
    const upol = [...new Set(pols)].sort();
    if (upol.length > 1) throw new Error(`這個 T 檔混了不同偏振（${upol.map((p) => p + 'T').join(', ')}）；請分成單一偏振的檔再載入`);
    let wl = s.map((i) => rows[i][0]), T = s.map((i) => rows[i][four ? 2 : 1]);
    let sig = four ? s.map((i) => rows[i][3]) : null;          // 逐點 σ_T（WVASE pT 第 4 欄）
    // WVASE pT/sT/uT 依手冊 Vol4 p.13 一律為 0–1 分數：auto 不依數值大小除以 100，只有明確指定 percent 才除
    const resolved = unit === 'auto' ? 'fraction' : unit;
    if (resolved === 'percent') { T = T.map((x) => x / 100); if (sig) sig = sig.map((x) => x / 100); }
    return {wavelength: wl, T, sigma_T: sig, unit: resolved, x_unit: unitWl, is_wvase: true, angle: aois[0], polarization: upol[0]};
  }
  // 簡易格式：% / # 註解，可有 header，兩欄 nm T（或三欄含 σ）；標頭明示 eV 時自動換算成 nm（預設 nm）
  for (const line of lines) {
    const s = line.trim(); if (!s || s[0] === '%' || s[0] === '#') continue;
    const p = s.split('%')[0].trim().split(/\s+/).map(Number); if (p.length < 2 || !p.every(isFinite)) continue;
    rows.push(p);
  }
  if (!rows.length) throw new Error('穿透檔需至少 2 欄 (nm, T)');
  const resolvedX = xu === 'auto' ? headerXUnit(lines) : xu;
  let wl = rows.map((r) => r[0]);
  let T = rows.map((r) => r[1]);
  let sig = rows.every((r) => r.length >= 3) ? rows.map((r) => r[2]) : null;   // 第 3 欄 σ_T
  if (resolvedX !== 'nm') wl = wl.map((x) => toNm(x, resolvedX));
  if (wl.length > 1 && wl.some((w, i) => i > 0 && w < wl[i - 1])) {
    const ord = argsort(wl);
    wl = ord.map((i) => wl[i]); T = ord.map((i) => T[i]); if (sig) sig = ord.map((i) => sig[i]);
  }
  const resolved = unit === 'auto' ? ((headerMentionsPercent(lines) || Math.max(...T) > 1.5) ? 'percent' : 'fraction') : unit;
  if (resolved === 'percent') { T = T.map((x) => x / 100); if (sig) sig = sig.map((x) => x / 100); }
  return {wavelength: wl, T, sigma_T: sig, unit: resolved, x_unit: resolvedX, is_wvase: false, angle: 0, polarization: 'u'};
}

// ---------------------------------------------------------------------------
// 模擬（webapi.simulate）
// ---------------------------------------------------------------------------
// io._nearest_measured：每個 T 量測點（tw 遞增）最近的反射波長索引，只看兩者重疊的範圍
function nearestMeasured(wl, tw) {
  const out = new Set();
  if (!tw.length || !wl.length) return out;
  const cand = argsort(wl).filter((i) => wl[i] >= tw[0] && wl[i] <= tw[tw.length - 1]);
  if (!cand.length) return out;
  const ord = argsort(wl), lo = wl[ord[0]], hi = wl[ord[ord.length - 1]];
  let k = 0;
  for (const t of tw) {
    const tol = 1e-8 + 1e-5 * Math.abs(t);
    if (t < lo - tol || t > hi + tol) continue;
    while (k < cand.length - 1 && Math.abs(wl[cand[k + 1]] - t) < Math.abs(wl[cand[k]] - t)) k++;
    out.add(cand[k]);
  }
  return out;
}
// io.grid_mismatch_note：反射與穿透的波長點不同時回傳一句說明，相同時回傳 null
const sameWl = (a, b) => Math.abs(a - b) <= Math.max(0.05, 1e-4 * Math.abs(a));
function gridMismatchNote(rWl, tWl) {
  const r = [...rWl].sort((a, b) => a - b), t = [...tWl].sort((a, b) => a - b);
  if (!r.length || !t.length) return null;
  if (r.length === t.length && r.every((w, i) => sameWl(w, t[i]))) return null;
  let j = 0, common = 0;
  for (const w of r) {
    while (j < t.length - 1 && Math.abs(t[j + 1] - w) <= Math.abs(t[j] - w)) j++;
    if (sameWl(w, t[j])) common++;
  }
  return `反射和穿透的波長點不同：反射 ${r.length} 點（${r[0].toFixed(0)}–${r[r.length - 1].toFixed(0)} nm），`
    + `穿透 ${t.length} 點（${t[0].toFixed(0)}–${t[t.length - 1].toFixed(0)} nm），相同的有 ${common} 點`;
}
// io.fill_sigma_T：壞掉的 T 誤差（不是正有限值）用其他好點的中位數代替；回傳 {sig, nBad}，沒有好點時 sig = null
function fillSigmaT(sig, T) {
  const ok = (x) => x != null && isFinite(x) && x > 0, valid = (i) => T[i] != null && isFinite(T[i]);
  const good = sig.filter((x, i) => ok(x) && valid(i)).sort((a, b) => a - b);
  const nBad = sig.filter((x, i) => valid(i) && !ok(x)).length;
  if (!good.length) return {sig: null, nBad};
  const m = good.length >> 1, med = good.length % 2 ? good[m] : (good[m - 1] + good[m]) / 2;
  return {sig: sig.map((x) => ok(x) ? x : med), nBad};
}
function prepare(R, Tdat, job) {
  let idx = R.wavelength.map((_, i) => i);
  const rng = job.wavelength_range;
  if (rng) idx = idx.filter((i) => R.wavelength[i] >= rng[0] && R.wavelength[i] <= rng[1]);
  let aj = R.angles.map((_, j) => j);
  if (job.angles && job.angles.length) { const sel = aj.filter((j) => job.angles.some((s) => Math.abs(R.angles[j] - s) < 1e-6)); if (sel.length) aj = sel; }
  const pickM = (M) => M ? idx.map((i) => aj.map((j) => M[i][j])) : null;
  const d = {wavelength: idx.map((i) => R.wavelength[i]), angles: aj.map((j) => R.angles[j]), psi: pickM(R.psi), delta: pickM(R.delta), sigma_psi: pickM(R.sigma_psi), sigma_delta: pickM(R.sigma_delta)};
  let T = null, sigT = null;
  if (Tdat && job.use_T) {
    let tw = Tdat.wavelength, tv = Tdat.T, ts = Tdat.sigma_T || null;
    if (tw.length > 1 && tw.some((w, i) => i > 0 && w < tw[i - 1])) {
      const ord = argsort(tw);
      tw = ord.map((i) => tw[i]); tv = ord.map((i) => tv[i]); if (ts) ts = ord.map((i) => ts[i]);
    }
    const same = tw.length === d.wavelength.length && tw.every((w, i) => Math.abs(w - d.wavelength[i]) <= 1e-8 + 1e-5 * Math.abs(d.wavelength[i]));
    if (same) {
      T = tv; sigT = ts;
    } else {
      // 與 Python align_transmission 一致：超出 T 實測範圍設為 null（不外插）；
      // 每個 T 量測點只對應最近的一個反射波長，稀疏的 T 才不會被重複計算
      const good = tw.map((_, i) => i).filter((i) => isFinite(tw[i]) && tv[i] != null && isFinite(tv[i]));
      tw = good.map((i) => tw[i]); tv = good.map((i) => tv[i]); if (ts) ts = fillSigmaT(good.map((i) => ts[i]), tv).sig;
      const use = nearestMeasured(d.wavelength, tw);
      T = d.wavelength.map((w, i) => use.has(i) ? interp(w, tw, tv) : null);
      sigT = ts ? d.wavelength.map((w, i) => use.has(i) ? interp(w, tw, ts) : null) : null;
    }
  }
  return {d, T, sigT};
}
function toLayers(cfg) {
  return cfg.layers.map((L) => {
    const thickness = L.thickness === 'infinite' || L.thickness == null ? Infinity : +L.thickness;
    // 和 tmm_calc.Layer 一致：負厚度或非數字會算出看似合理的 Ψ/Δ，直接報錯
    if (!(thickness >= 0)) throw new Error(`膜層 ${L.name || ''} 的厚度必須 ≥ 0 nm（收到 ${L.thickness}）`);
    return {name: L.name, material: L.material, thickness, coherent: L.coherent !== false};
  });
}
function _expandFitPath(mat, path) {
  if (!path.includes('[*]')) return [path];
  const [prefix, rest] = path.split('[*]', 2);
  const src = (mat.params && Array.isArray(mat.params[prefix])) ? mat.params[prefix]
    : (Array.isArray(mat[prefix]) ? mat[prefix] : null);
  if (!src) return [path];
  return src.map((_, idx) => `${prefix}[${idx}]${rest}`);
}
function varyNames(cfg) {
  const out = [];
  cfg.layers.forEach((L, i) => {
    const m = L.material;
    if (m && typeof m === 'object') {
      for (const f of m.fit || []) {
        for (const exp of _expandFitPath(m, f)) out.push(`L${i}__${exp}`);
      }
    }
    if (L.fit_thickness) out.push(`L${i}__thickness`);
  });
  for (const f of (cfg.model_options || {}).fit || []) out.push('MO__' + f);
  return out;
}
function simulate(job, R, Tdat) {
  const cfg = job.model, {d, T, sigT} = prepare(R, Tdat, job);
  const mo = cfg.model_options || {}, fitCfg = cfg.fit || {}, wChk = fitCfg.weighting || {};
  if (+(mo.bandwidth || 0) !== 0 || +(mo.angle_spread || 0) !== 0
      || (mo.convolution_points != null && +mo.convolution_points !== 5)
      || (mo.convolution_profile != null && mo.convolution_profile !== 'gaussian')) {
    throw new Unsupported('JS 核心不支援頻寬／角度發散或自訂卷積設定，交由 Python 計算');
  }
  if ((R.depol && fitCfg.fit_depolarization !== false)
      || (wChk.angle_weights && Object.keys(wChk.angle_weights).length)
      || (wChk.wavelength_weights && wChk.wavelength_weights.length)) {
    throw new Unsupported('JS 核心不支援去偏振或自訂角度／波長權重，交由 Python 計算');
  }
  const layers = toLayers(cfg);
  const back = mo.backside_reflections === 'inf' ? Infinity : +(mo.backside_reflections || 0);
  const warnings = [];
  _tlNotes = warnings;
  let res;
  try {
    res = calculate(layers, d.wavelength, d.angles.map((a) => a + (+mo.angle_offset || 0)),
      {nBack: back, firstFrac: mo.first_reflection ?? 1, wantT: T != null, thkuni: mo.thickness_nonuniformity,
       tAoi: (Tdat && Tdat.angle) || 0, tPol: (Tdat && Tdat.polarization) || 'u'});
  } finally { _tlNotes = null; }
  // WVASE MSE（fitter._compute_wvase_mse，不含 %Depol）
  const w = (cfg.fit || {}).weighting || {}, M = varyNames(cfg).length;
  const safeSig = (v, fb) => (v != null && isFinite(v) && v > 0) ? v : fb;
  const defSp = safeSig(w.sigma_psi, 1), defSd = safeSig(w.sigma_delta, 1);
  let s2 = 0, nE = 0;
  d.wavelength.forEach((_, i) => d.angles.forEach((_, j) => {
    const pm = d.psi[i][j], dm = d.delta[i][j];
    const sp = safeSig(d.sigma_psi ? d.sigma_psi[i][j] : null, defSp);
    const sd = safeSig(d.sigma_delta ? d.sigma_delta[i][j] : null, defSd);
    if (pm != null && isFinite(pm) && isFinite(res.psi[i][j])) {
      s2 += ((res.psi[i][j] - pm) / sp) ** 2; nE += 1;
    }
    if (dm != null && isFinite(dm) && isFinite(res.delta[i][j])) {
      const dd = ((((res.delta[i][j] - dm + 180) % 360) + 360) % 360) - 180;
      s2 += (dd / sd) ** 2; nE += 1;
    }
  }));
  let mse2 = s2 / Math.max(nE - M, 1);
  if (T && res.T) {
    const validIdx = [];
    for (let i = 0; i < T.length; i++) if (T[i] != null && isFinite(T[i])) validIdx.push(i);
    if (validIdx.length > 0) {
      // fitter._sigma_T_eff：逐點 σ；壞的點用其他點的中位數，全壞才用 weighting.sigma_T
      const perPoint = sigT && sigT.length === T.length ? fillSigmaT(sigT, T).sig : null;
      const sT = (i) => perPoint ? perPoint[i] : (w.sigma_T ?? 0.005), wT = (w.T_weight_percent ?? 100) / 100;
      let t2 = 0;
      for (const i of validIdx) t2 += ((res.T[i] - T[i]) / sT(i) * wT) ** 2;
      mse2 += t2 / Math.max(validIdx.length - M, 1);
    }
  }
  const fin = (x) => (x == null || !isFinite(x)) ? null : x;
  return {
    wavelength: d.wavelength, angles: d.angles, psi_meas: d.psi, delta_meas: d.delta,
    psi_fit: res.psi, delta_fit: res.delta, T_meas: T, T_fit: T ? res.T : null,
    mse: fin(Math.sqrt(mse2)),
    nk: res.nk.map((a, i) => ({index: i, name: layers[i].name, n: a.map((x) => x.re), k: a.map((x) => x.im), thickness: isFinite(layers[i].thickness) ? layers[i].thickness : null})),
    vary: varyNames(cfg), engine: 'js', warnings,
  };
}

// ---------- 參數顯示：「WVASE」與「報告」兩種模式（同 ellipsometry/core/param_display.py）----------
const PD = (() => {
  const HBAR = 6.582119569e-16, EPS0 = 8.854187817e-12;
  const KEY = /^L(\d+)__(.+)$/, OSCK = /^oscillators_(\d+)__(\w+)$/, POLEK = /^poles__(uv|ir)__(\w+)$/;
  const ABBR = {lorentz: 'Lor', gaussian: 'Gau', harmonic: 'Har', drude: 'Drd', drude_rt: 'Drude(ρ,τ)', drude_qc: 'Drude-QC', tauc_lorentz: 'Tauc-Lor', cody_lorentz: 'Cody-Lor',
    tolo: 'TOLO', cppb: 'CPPB', cpm0: 'CPM0', cpm1: 'CPM1', cpm2: 'CPM2', cpm3: 'CPM3', tanguy: 'Tanguy'};
  const STYLED = ['lorentz', 'gaussian', 'harmonic', 'drude', 'tolo', 'cppb'];
  const PNAME = {amp: 'Amp', en: 'En', br: 'Br', Eg: 'Eg', Ep: 'Ep', Et: 'Et', Eu: 'Eu', elo: 'ELO', blo: 'BLO', mu: 'mu', phase: 'Phase', R: 'R', lng: 'ln g', rho: 'ρ', tau: 'τ', Q: 'Q', temp: 'T'};
  const f0 = (x) => +(x || 0);
  const defStyle = (t) => (t === 'lorentz' || t === 'harmonic') ? 2 : t === 'drude' ? 1 : ['gaussian', 'tolo', 'cppb'].includes(t) ? 0 : null;
  const oscStyle = (o) => (o.style == null || o.style === '') ? defStyle(String(o.type || '').toLowerCase()) : +o.style;
  const pname = (t, k) => (k === 'br' && (t === 'tauc_lorentz' || t === 'cody_lorentz')) ? 'C' : (PNAME[k] || k);
  function wvaseUnit(o, k) {
    const t = String(o.type || '').toLowerCase(), st = oscStyle(o), cm = st != null && st >= 5;
    if (k === 'rho') return 'Ω·cm';
    if (k === 'tau') return 'fs';
    if (k === 'mu' || k === 'lng' || k === 'Q') return '';
    if (k === 'temp') return 'K';
    if (k === 'phase') return 'rad';
    if (k === 'amp') {
      if (t === 'drude') return {0: 'eV', 1: 'eV²', 5: 'cm⁻¹', 6: 'cm⁻²'}[st];
      if (t === 'drude_qc') return 'eV²';
      if (['lorentz', 'gaussian', 'harmonic'].includes(t)) return {1: 'eV', 6: 'cm⁻¹'}[st] || '';
      if (t === 'tauc_lorentz' || t === 'cody_lorentz') return 'eV';
      return '';
    }
    if (STYLED.includes(t) && cm && ['en', 'br', 'elo', 'blo'].includes(k)) return 'cm⁻¹';
    return 'eV';
  }
  function oscTag(o) { const t = String(o.type || '').toLowerCase(), ab = ABBR[t] || t; return STYLED.includes(t) ? `${ab}.${oscStyle(o)}` : ab; }
  function mergePole(base, ov) { return poleMerge(base, ov); }
  function resolveLayer(layer, i, vals) {
    const mat = layer.material, thk = layer.thickness;
    const out = {thickness: (`L${i}__thickness` in vals) ? vals[`L${i}__thickness`] : (typeof thk === 'number' ? thk : null), e1: null, poles: {}, oscs: [], other: {}};
    if (!mat || typeof mat !== 'object') return out;
    const p = mat.params || {};
    if (mat.model === 'gen_osc') {
      const lay = mat.layer || {};
      out.e1 = 'e1_offset' in p ? p.e1_offset : (lay.e1_offset ?? 1);
      const poles = {};
      for (const [k, v] of Object.entries(lay.poles || {})) poles[k] = Object.assign({}, v);
      for (const [k, v] of Object.entries(p.poles || {})) poles[k] = mergePole(poles[k], v);
      const oscs = (mat.oscillators || []).map((o) => Object.assign({}, o));
      (p.oscillators || []).forEach((po, j) => { if (j < oscs.length && po && typeof po === 'object') Object.assign(oscs[j], po); });
      out.poles = poles; out.oscs = oscs;
    } else out.other = Object.assign({}, p);
    const pre = `L${i}__`;
    for (const [key, v] of Object.entries(vals)) {
      if (!key.startsWith(pre)) continue;
      const rest = key.slice(pre.length);
      if (rest === 'e1_offset') { out.e1 = v; continue; }
      let m = rest.match(OSCK);
      if (m && +m[1] < out.oscs.length) { out.oscs[+m[1]][m[2]] = v; continue; }
      m = rest.match(POLEK);
      if (m) { const d = out.poles[m[1]] = out.poles[m[1]] || {position: 0}; if (m[2] === 'A') delete d.magnitude; else if (m[2] === 'magnitude') delete d.A; d[m[2]] = v; continue; }
      if (rest !== 'thickness') out.other[rest] = v;
    }
    return out;
  }
  function drudeWG(o) { return drudeParams(Object.assign({}, o, {style: oscStyle(o)})); }
  function rhoTau(wp, g) { return [wp > 0 ? HBAR * g / (EPS0 * wp * wp) * 1e8 : Infinity, g > 0 ? HBAR / g * 1e15 : Infinity]; }
  function wgFromRT(rhoOhmCm, tauFs) { const rho = rhoOhmCm * 0.01, tau = tauFs * 1e-15; return [HBAR * Math.sqrt(1 / (EPS0 * rho * tau)), HBAR / tau]; }
  const pk = (o) => peakParams(Object.assign({}, o, {style: oscStyle(o)}));
  const sf = (o) => styleFactor(oscStyle(o), f0(o.amp), f0(o.en), f0(o.br));
  function reportQ(o) {
    const t = String(o.type || '').toLowerCase();
    if (t === 'drude') {
      const wp = (x) => Math.sqrt(drudeWG(x)[0]), g = (x) => drudeWG(x)[1];
      return [['ωp', 'eV', wp], ['Γ', 'eV', g], ['ρ', 'μΩ·cm', (x) => rhoTau(wp(x), g(x))[0]], ['τ', 'fs', (x) => rhoTau(wp(x), g(x))[1]]];
    }
    if (t === 'drude_rt') {
      const wg = (x) => wgFromRT(+x.rho, +x.tau);
      return [['ωp', 'eV', (x) => wg(x)[0]], ['Γ', 'eV', (x) => wg(x)[1]], ['ρ', 'μΩ·cm', (x) => +x.rho * 1e6], ['τ', 'fs', (x) => +x.tau]];
    }
    if (t === 'drude_qc') {
      const wq = (x) => Math.sqrt(Math.max(f0(x.amp), 0)), gq = (x) => f0(x.br), qq = (x) => f0(x.Q);
      const tq = (x) => (x.temp == null || x.temp === '') ? 300 : +x.temp;
      const rhoDc = (x) => {
        const r = rhoTau(wq(x), gq(x))[0];
        if (!isFinite(r) || !(gq(x) > 0)) return Infinity;
        const f = 1 - qq(x) * qq(x) * (1 - Math.sqrt(Math.PI * KB_EV * Math.max(tq(x), 0) / gq(x)));
        return f > 0 ? r / f : Infinity;
      };
      return [['ωp', 'eV', wq], ['Γ', 'eV', gq], ['Q', '', qq], ['k_F·l ≈ 1/Q', '', (x) => qq(x) > 0 ? 1 / qq(x) : Infinity],
        ['ρ（光學，σ0）', 'μΩ·cm', (x) => rhoTau(wq(x), gq(x))[0]], ['ρ_DC（推算）', 'μΩ·cm', rhoDc], ['τ', 'fs', (x) => rhoTau(wq(x), gq(x))[1]]];
    }
    if (t === 'lorentz') return [['E0', 'eV', (x) => pk(x)[1]], ['γ', 'eV', (x) => pk(x)[2]], ['Δε', '', (x) => { const [a, en, br] = pk(x); return a * br / en; }]];
    if (t === 'harmonic') return [['E0', 'eV', (x) => pk(x)[1]], ['γ', 'eV', (x) => pk(x)[2]], ['Δε', '', (x) => { const [a, en, br] = pk(x); return a * br * en / (en * en + br * br / 4); }]];
    if (t === 'gaussian') return [['中心', 'eV', (x) => pk(x)[1]], ['FWHM', 'eV', (x) => pk(x)[2]], ['ε2 峰值', '', (x) => pk(x)[0]]];
    if (t === 'tolo') return [['A', '', (x) => sf(x)[0]], ['E_LO', 'eV', (x) => f0(x.elo) * sf(x)[3]], ['Γ_LO', 'eV', (x) => f0(x.blo) * sf(x)[3]], ['E_TO', 'eV', (x) => sf(x)[1]], ['Γ_TO', 'eV', (x) => sf(x)[2]]];
    if (t === 'cppb') return [['A', '', (x) => sf(x)[0]], ['Eg', 'eV', (x) => sf(x)[1]], ['Γ', 'eV', (x) => sf(x)[2]], ['mu', '', (x) => x.mu == null ? -0.5 : +x.mu], ['Phase', 'rad', (x) => f0(x.phase)]];
    const keys = {tauc_lorentz: ['amp', 'en', 'br', 'Eg'], cody_lorentz: ['amp', 'en', 'br', 'Eg', 'Ep', 'Et', 'Eu'], tanguy: ['amp', 'Eg', 'br', 'R', 'lng']}[t] || ['amp', 'en', 'br'];
    const lab = {amp: 'A', en: 'E0'};
    return keys.map((k) => [lab[k] || pname(t, k), wvaseUnit(o, k), (x) => f0(x[k])]);
  }
  function buildRows(layers, vary, mode) {
    const rows = [], byLayer = new Map();
    for (const n of vary) {
      const m = n.match(KEY);
      if (!m || +m[1] >= layers.length) { rows.push({key: n, layer: null, label: null, unit: null, deps: [n], param: n}); continue; }
      if (!byLayer.has(+m[1])) byLayer.set(+m[1], []);
      byLayer.get(+m[1]).push(n);
    }
    for (const i of [...byLayer.keys()].sort((a, b) => a - b)) {
      const names = byLayer.get(i), L = resolveLayer(layers[i], i, {}), deps = names.slice(), done = new Set();
      for (const n of names) {
        const rest = n.match(KEY)[2];
        let m;
        if (rest === 'thickness') rows.push({key: n, layer: i, label: 'Thickness', unit: 'nm', fn: (R) => R.thickness, deps: [n], param: n});
        else if (rest === 'e1_offset') rows.push({key: n, layer: i, label: mode === 'wvase' ? 'e1 Offset' : 'ε1 offset', unit: '', fn: (R) => R.e1, deps: [n], param: n});
        else if ((m = rest.match(POLEK))) {
          const side = m[1], k = m[2], num = side === 'uv' ? '#1' : '#2';
          if (mode === 'wvase') {
            if (k === 'position') rows.push({key: n, layer: i, label: `Pole ${num} Pos`, unit: 'eV', fn: (R) => f0(R.poles[side].position), deps: [n], param: n});
            else rows.push({key: n, layer: i, label: `Pole ${num} Mag`, unit: 'eV²', fn: (R) => poleA(R.poles[side]), deps, param: k === 'A' ? n : null});
          } else if (!done.has('pole' + side)) {
            done.add('pole' + side);
            const pos0 = f0((L.poles[side] || {}).position);
            if (pos0 === 0) rows.push({key: n, layer: i, label: `Pole ${num}（0 eV）ωp`, unit: 'eV', fn: (R) => Math.sqrt(Math.max(poleA(R.poles[side]), 0)), deps});
            else {
              rows.push({key: n, layer: i, label: `Pole ${num} 位置`, unit: 'eV', fn: (R) => f0(R.poles[side].position), deps});
              rows.push({key: n + '#de', layer: i, label: `Pole ${num} Δε1(0)`, unit: '', fn: (R) => poleA(R.poles[side]) / (+R.poles[side].position) ** 2, deps});
            }
          }
        } else {
          const om = rest.match(OSCK);
          if (!om || +om[1] >= L.oscs.length) {
            const mat = layers[i].material, isEma = mat && typeof mat === 'object' && String(mat.model || '').toLowerCase() === 'ema';
            if (isEma && rest === 'fraction') {
              if (mode === 'wvase') rows.push({key: n, layer: i, label: 'EMA Fraction', unit: '', fn: (R) => f0(R.other.fraction), deps: [n], param: n});
              else rows.push({key: n, layer: i, label: 'EMA 體積分率', unit: '%', fn: (R) => f0(R.other.fraction) * 100, deps: [n]});
            } else if (isEma && rest === 'depolarization') {
              rows.push({key: n, layer: i, label: mode === 'wvase' ? 'Depolarization q' : '去極化因子 q', unit: '', fn: (R) => +(R.other.depolarization ?? (1 / 3)), deps: [n], param: n});
            } else {
              rows.push({key: n, layer: i, label: rest, unit: '', fn: (R) => R.other[rest], deps: [n], param: n});
            }
            continue;
          }
          const j = +om[1], k = om[2], o = L.oscs[j], t = String(o.type || '').toLowerCase();
          if (mode === 'wvase') rows.push({key: n, layer: i, label: `osc${j + 1} ${oscTag(o)} ${pname(t, k)}`, unit: wvaseUnit(o, k), fn: (R) => f0(R.oscs[j][k]), deps: [n], param: n});
          else if (!done.has('osc' + j)) {
            done.add('osc' + j);
            const tag = ABBR[t] || t;
            reportQ(o).forEach(([lab, unit, f], q) => rows.push({key: `L${i}__oscillators_${j}#${q}`, layer: i, label: `osc${j + 1} ${tag} ${lab}`, unit, fn: (R) => f(R.oscs[j]), deps}));
          }
        }
      }
    }
    return rows;
  }
  function evalRow(row, layers, vals) {
    if (row.layer == null) return vals[row.param] ?? null;
    const R = resolveLayer(layers[row.layer], row.layer, vals);
    try { const v = row.fn(R); return v == null ? null : +v; } catch (e) { return null; }
  }
  function jac(row, layers, vals, names) {
    const J = {};
    for (const n of names) {
      const p = +vals[n], h = 1e-6 * Math.max(Math.abs(p), 1e-3);
      const up = Object.assign({}, vals, {[n]: p + h}), dn = Object.assign({}, vals, {[n]: p - h});
      const a = evalRow(row, layers, up), b = evalRow(row, layers, dn);
      J[n] = (a == null || b == null || !isFinite(a) || !isFinite(b)) ? NaN : (a - b) / (2 * h);
    }
    return J;
  }
  function propagate(J, err, corr, corrNames) {
    const names = Object.keys(J).filter((n) => J[n] !== 0);
    if (!names.length) return null;
    // 有參數無法決定（誤差為 NaN）→ 換算的量也無法決定
    if (names.some((n) => { const e = (err || {})[n]; return typeof e === 'number' && Number.isNaN(e); })) return NaN;
    const idx = {}; (corrNames || []).forEach((n, k) => { idx[n] = k; });
    let s = 0;
    for (const a of names) for (const b of names) {
      const ea = (err || {})[a], eb = (err || {})[b];
      if (ea == null || eb == null || !isFinite(J[a]) || !isFinite(J[b])) return null;
      let r;
      if (a === b) r = 1;
      else if (corr && a in idx && b in idx) { r = corr[idx[a]][idx[b]]; if (r == null) return null; }
      else r = 0;
      s += J[a] * J[b] * ea * eb * r;
    }
    return Math.sqrt(Math.max(s, 0));
  }
  // layers：config.layers；res：{params, vary, correlation, corr_names, start}；errors：{fom90: {...}, stat: {...}}
  function paramRows(layers, res, mode, errors, opts) {
    if (mode !== 'wvase' && mode !== 'report') throw new Error('未知顯示模式 ' + mode);
    errors = errors || {};
    opts = opts || {};
    const params = res.params || {}, start = res.start || null, vary = res.vary || [];
    const varySet = new Set(vary);
    const toOut = (row, isFixed) => {
      const value = evalRow(row, layers, params);
      const st = !isFixed && start ? evalRow(row, layers, Object.assign({}, params, start)) : null;
      const err = {};
      if (isFixed) {
        for (const k of Object.keys(errors)) err[k] = null;
      } else if (row.param != null) {
        for (const [k, e] of Object.entries(errors)) err[k] = (e || {})[row.param] ?? null;
      } else {
        const J = jac(row, layers, params, row.deps.filter((n) => n in params));
        for (const [k, e] of Object.entries(errors)) { const cm = ((k === 'stat' || k === 'stat90') && res.stat_correlation) ? res.stat_correlation : res.correlation; err[k] = propagate(J, e, cm, res.corr_names); }
      }
      return {key: row.key, layer: row.layer, label: row.label, unit: row.unit, direct: row.param != null, fixed: !!isFixed, value, start: st, err};
    };
    const fitted = buildRows(layers, vary, mode).map((row) => toOut(row, false));
    if (!opts.includeFixed) return fitted;
    const fittedKeys = new Set(fitted.map((r) => r.key));
    // 納入所有固定參數（略過值為 0 且未擬合的全域選項如 angle_offset / thickness_nonuniformity）
    const fixedNames = Object.keys(params).filter((n) => {
      if (varySet.has(n)) return false;
      if (n.startsWith('MO__') && (+params[n] === 0 || !isFinite(+params[n]))) return false;
      return true;
    });
    const fixedRows = buildRows(layers, fixedNames, mode)
      .filter((row) => !fittedKeys.has(row.key))
      .map((row) => toOut(row, true));
    return fitted.concat(fixedRows);
  }
  return {paramRows, wvaseUnit, oscTag, resolveLayer};
})();

root.EFCore = {HC, Unsupported, loadLibrary, registerTable, parseCsvTable, materialNames, nComplex, epsilonOf, materialEps, emaEpsilon, resolveMaterialSpec,
  calculate, paramRows: PD.paramRows, wvaseUnit: PD.wvaseUnit, poleA, drudeParams, parseReflection, parseTransmission, parsePsiDelta, kindDoubt, classifyPsiDelta, classifyDataFile, wvaseKind, normalizeTextBytes, SPLIT_HEADER_HINT, simulate, prepare, gridMismatchNote, fillSigmaT, _internal: {dawson, kkEps1Uniform, cdigamma, makePchip}};
})(typeof self !== 'undefined' ? self : this);
