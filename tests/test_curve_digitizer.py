"""本機曲線圖追蹤模組（webapp/digitize.js）單元測試與 HTML/打包整合檢查"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'webapp'


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_digitize_core_homography_red_exclusion_and_dp():
    """合成帶摩爾紋、紅色 Model Fit 與暗綠虛線實驗曲線的傾斜圖框，驗證拉正與追蹤精度"""
    script = r"""
const D = require(process.argv[1]);
const W = 500, H = 320;
const rgba = new Uint8ClampedArray(W * H * 4);
// 灰白背景 + 垂直 LCD 摩爾紋（週期 3 px，振幅 ±18）
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const moire = (x % 3 === 0) ? -18 : (x % 3 === 1 ? 14 : 4);
    const v = Math.max(0, Math.min(255, 225 + moire));
    const i = (y * W + x) * 4;
    rgba[i] = v; rgba[i+1] = v; rgba[i+2] = v; rgba[i+3] = 255;
  }
}
function setPx(x, y, r, g, b) {
  x = Math.round(x); y = Math.round(y);
  if (x < 0 || x >= W || y < 0 || y >= H) return;
  const i = (y * W + x) * 4;
  rgba[i] = r; rgba[i+1] = g; rgba[i+2] = b; rgba[i+3] = 255;
}
function drawLine(p0, p1, r, g, b) {
  const n = Math.ceil(Math.hypot(p1[0]-p0[0], p1[1]-p0[1]) * 2);
  for (let k = 0; k <= n; k++) {
    const t = k / n;
    setPx(p0[0] + (p1[0]-p0[0])*t, p0[1] + (p1[1]-p0[1])*t, r, g, b);
  }
}
// 輕微傾斜的黑框 [TL, TR, BR, BL]
const trueQuad = [[72, 42], [438, 48], [430, 276], [78, 270]];
drawLine(trueQuad[0], trueQuad[1], 30, 30, 30);
drawLine(trueQuad[1], trueQuad[2], 30, 30, 30);
drawLine(trueQuad[2], trueQuad[3], 30, 30, 30);
drawLine(trueQuad[3], trueQuad[0], 30, 30, 30);

// 透過 Homography 畫兩條線：
// 1) 鮮紅 Model Fit（高位置 yFrac = 0.78，必須被排除）
// 2) 暗綠虛線實驗曲線（yFrac = 0.25 + 0.35 * xFrac）
const RW = 400, RH = 240;
const Hmat = D.computeHomography(trueQuad, RW, RH);
const mapPt = (u, v) => {
  const den = Hmat[6]*u + Hmat[7]*v + 1;
  return [(Hmat[0]*u + Hmat[1]*v + Hmat[2])/den, (Hmat[3]*u + Hmat[4]*v + Hmat[5])/den];
};
for (let u = 8; u < RW - 8; u++) {
  const xf = u / (RW - 1);
  // 紅線 Model Fit（實線）
  const vRed = (1 - 0.78) * (RH - 1);
  const [rx, ry] = mapPt(u, vRed);
  setPx(rx, ry, 210, 45, 45); setPx(rx, ry+1, 210, 45, 45);
  // 暗綠虛線實驗曲線（每 6 px 畫 3 px）
  if ((u % 6) < 3) {
    const yfExp = 0.25 + 0.35 * xf;
    const vExp = (1 - yfExp) * (RH - 1);
    const [ex, ey] = mapPt(u, vExp);
    setPx(ex, ey, 45, 65, 45); setPx(ex, ey+1, 45, 65, 45);
  }
}

const detQuad = D.detectPlotQuad(rgba, W, H);
const maxCornerErr = Math.max(...trueQuad.map((p, i) => Math.hypot(p[0]-detQuad[i][0], p[1]-detQuad[i][1])));
const rect = D.rectifyImage(rgba, W, H, detQuad, RW, RH);
const dark = D.buildDarknessMap(rect, RW, RH, {excludeRed: true});
const traced = D.traceCurveDP(dark, RW, RH, {nSamples: 40});
let sq = 0, cnt = 0;
for (const pt of traced.points) {
  if (pt.xFrac < 0.08 || pt.xFrac > 0.92) continue;
  const truth = 0.25 + 0.35 * pt.xFrac;
  sq += (pt.yFrac - truth) ** 2; cnt++;
}
const rmse = Math.sqrt(sq / Math.max(1, cnt));
console.log(JSON.stringify({maxCornerErr, nPts: traced.points.length, rmse}));
"""
    out = subprocess.check_output([shutil.which('node'), '-e', script, str(WEB / 'digitize.js')], text=True, encoding='utf-8')
    res = json.loads(out)
    assert res['maxCornerErr'] < 5.0, res
    assert res['nPts'] >= 30, res
    assert res['rmse'] < 0.03, res


def test_digitize_wiring_in_webapp():
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    for tok in ('digitize.js', 'id="btnDigitize"', 'id="digDlg"', 'id="digRectCvs"',
                'id="digQuadCvs"', 'id="digExRed"', 'id="imgSpeed"', "addEventListener('paste'"):
        assert tok in html
    assert 'digitize.js' in (WEB / 'build_bundle.py').read_text(encoding='utf-8')
    assert 'digitize.js' in (WEB / 'desktop.py').read_text(encoding='utf-8')
