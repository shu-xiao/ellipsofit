(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.EFDigitize = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function ptXY(p) {
    return Array.isArray(p) ? [p[0], p[1]] : [p.x, p.y];
  }

  /**
   * Solve 8x8 linear system A * x = b via Gaussian elimination with partial pivoting.
   */
  function solve8x8(A, b) {
    var n = 8;
    var M = new Array(n);
    for (var i = 0; i < n; i++) {
      M[i] = new Float64Array(n + 1);
      for (var j = 0; j < n; j++) M[i][j] = A[i][j];
      M[i][n] = b[i];
    }
    for (var col = 0; col < n; col++) {
      var pivot = col;
      var maxVal = Math.abs(M[col][col]);
      for (var r = col + 1; r < n; r++) {
        var v = Math.abs(M[r][col]);
        if (v > maxVal) { maxVal = v; pivot = r; }
      }
      if (maxVal < 1e-12) return null;
      if (pivot !== col) {
        var tmp = M[col]; M[col] = M[pivot]; M[pivot] = tmp;
      }
      var diag = M[col][col];
      for (var c = col; c <= n; c++) M[col][c] /= diag;
      for (var r2 = 0; r2 < n; r2++) {
        if (r2 === col) continue;
        var factor = M[r2][col];
        if (factor === 0) continue;
        for (var c2 = col; c2 <= n; c2++) {
          M[r2][c2] -= factor * M[col][c2];
        }
      }
    }
    var x = new Float64Array(n);
    for (var k = 0; k < n; k++) x[k] = M[k][n];
    return x;
  }

  /**
   * Compute 3x3 homography H mapping rectified coords (u, v) in [0..dstW-1] x [0..dstH-1]
   * to source image coords (x, y) given srcQuad = [TL, TR, BR, BL].
   * Returns Float64Array(9) [h0..h8] with h8 = 1.
   */
  function computeHomography(srcQuad, dstW, dstH) {
    var q0 = ptXY(srcQuad[0]), q1 = ptXY(srcQuad[1]);
    var q2 = ptXY(srcQuad[2]), q3 = ptXY(srcQuad[3]);
    var maxU = Math.max(1, dstW - 1);
    var maxV = Math.max(1, dstH - 1);
    var dst = [[0, 0], [maxU, 0], [maxU, maxV], [0, maxV]];
    var src = [q0, q1, q2, q3];

    var A = [];
    var b = [];
    for (var i = 0; i < 4; i++) {
      var u = dst[i][0], v = dst[i][1];
      var x = src[i][0], y = src[i][1];
      A.push([u, v, 1, 0, 0, 0, -x * u, -x * v]);
      b.push(x);
      A.push([0, 0, 0, u, v, 1, -y * u, -y * v]);
      b.push(y);
    }
    var sol = solve8x8(A, b);
    if (!sol) {
      return new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    }
    return new Float64Array([
      sol[0], sol[1], sol[2],
      sol[3], sol[4], sol[5],
      sol[6], sol[7], 1.0
    ]);
  }

  /**
   * Warp source RGBA image (w x h) from 4-corner quad [TL, TR, BR, BL]
   * into rectified Uint8ClampedArray of size outW x outH x 4 using bilinear interpolation.
   */
  function rectifyImage(rgba, w, h, quad, outW, outH) {
    outW = outW || 600;
    outH = outH || 360;
    var H = computeHomography(quad, outW, outH);
    var h0 = H[0], h1 = H[1], h2 = H[2];
    var h3 = H[3], h4 = H[4], h5 = H[5];
    var h6 = H[6], h7 = H[7];

    var out = new Uint8ClampedArray(outW * outH * 4);
    var w1 = w - 1, h1m = h - 1;

    for (var v = 0; v < outH; v++) {
      var rowOff = v * outW;
      var h1v_h2 = h1 * v + h2;
      var h4v_h5 = h4 * v + h5;
      var h7v_1 = h7 * v + 1.0;
      for (var u = 0; u < outW; u++) {
        var denom = h6 * u + h7v_1;
        if (Math.abs(denom) < 1e-9) continue;
        var sx = (h0 * u + h1v_h2) / denom;
        var sy = (h3 * u + h4v_h5) / denom;
        if (!isFinite(sx) || !isFinite(sy)) continue;

        if (sx < 0) sx = 0; else if (sx > w1) sx = w1;
        if (sy < 0) sy = 0; else if (sy > h1m) sy = h1m;

        var x0 = sx | 0;
        var y0 = sy | 0;
        var x1 = x0 < w1 ? x0 + 1 : w1;
        var y1 = y0 < h1m ? y0 + 1 : h1m;
        var fx = sx - x0;
        var fy = sy - y0;
        var fx1 = 1 - fx;
        var fy1 = 1 - fy;

        var w00 = fx1 * fy1;
        var w10 = fx * fy1;
        var w01 = fx1 * fy;
        var w11 = fx * fy;

        var i00 = (y0 * w + x0) * 4;
        var i10 = (y0 * w + x1) * 4;
        var i01 = (y1 * w + x0) * 4;
        var i11 = (y1 * w + x1) * 4;

        var oi = (rowOff + u) * 4;
        out[oi]     = (rgba[i00]     * w00 + rgba[i10]     * w10 + rgba[i01]     * w01 + rgba[i11]     * w11 + 0.5) | 0;
        out[oi + 1] = (rgba[i00 + 1] * w00 + rgba[i10 + 1] * w10 + rgba[i01 + 1] * w01 + rgba[i11 + 1] * w11 + 0.5) | 0;
        out[oi + 2] = (rgba[i00 + 2] * w00 + rgba[i10 + 2] * w10 + rgba[i01 + 2] * w01 + rgba[i11 + 2] * w11 + 0.5) | 0;
        out[oi + 3] = 255;
      }
    }
    return out;
  }

  /**
   * 1D separable box blur on Float32Array (horizontal then optional vertical, or single axis).
   */
  function boxBlurH(src, dst, w, h, r) {
    var inv = 1 / (2 * r + 1);
    for (var y = 0; y < h; y++) {
      var off = y * w;
      var sum = 0;
      for (var k = -r; k <= r; k++) {
        var xk = k < 0 ? 0 : (k >= w ? w - 1 : k);
        sum += src[off + xk];
      }
      dst[off] = sum * inv;
      for (var x = 1; x < w; x++) {
        var xAdd = x + r; if (xAdd >= w) xAdd = w - 1;
        var xSub = x - r - 1; if (xSub < 0) xSub = 0;
        sum += src[off + xAdd] - src[off + xSub];
        dst[off + x] = sum * inv;
      }
    }
  }

  function boxBlurV(src, dst, w, h, r) {
    var inv = 1 / (2 * r + 1);
    var colSum = new Float32Array(w);
    for (var k = -r; k <= r; k++) {
      var yk = k < 0 ? 0 : (k >= h ? h - 1 : k);
      var off = yk * w;
      for (var x = 0; x < w; x++) colSum[x] += src[off + x];
    }
    for (var x0 = 0; x0 < w; x0++) dst[x0] = colSum[x0] * inv;
    for (var y = 1; y < h; y++) {
      var yAdd = y + r; if (yAdd >= h) yAdd = h - 1;
      var ySub = y - r - 1; if (ySub < 0) ySub = 0;
      var addOff = yAdd * w;
      var subOff = ySub * w;
      var dstOff = y * w;
      for (var x = 0; x < w; x++) {
        colSum[x] += src[addOff + x] - src[subOff + x];
        dst[dstOff + x] = colSum[x] * inv;
      }
    }
  }

  /**
   * Iteratively reweighted least squares line fit y = a*x + b.
   */
  function fitLineIRLS(xs, ys, ws) {
    var n = xs.length;
    if (n < 2) return null;
    var w = new Float64Array(n);
    for (var i = 0; i < n; i++) w[i] = ws ? ws[i] : 1.0;

    var a = 0, b = 0;
    for (var iter = 0; iter < 5; iter++) {
      var sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (var i2 = 0; i2 < n; i2++) {
        var wi = w[i2];
        var xi = xs[i2], yi = ys[i2];
        sw += wi;
        sx += wi * xi;
        sy += wi * yi;
        sxx += wi * xi * xi;
        sxy += wi * xi * yi;
      }
      var denom = sw * sxx - sx * sx;
      if (Math.abs(denom) < 1e-9) break;
      a = (sw * sxy - sx * sy) / denom;
      b = (sy - a * sx) / sw;

      // Huber-like reweighting
      var huber = 1.5;
      for (var i3 = 0; i3 < n; i3++) {
        var res = Math.abs(ys[i3] - (a * xs[i3] + b));
        var baseW = ws ? ws[i3] : 1.0;
        w[i3] = res <= huber ? baseW : baseW * (huber / res);
      }
    }
    return { a: a, b: b };
  }

  /**
   * Intersect horizontal-form line (y = a*x + b) and vertical-form line (x = c*y + d).
   */
  function intersectHV(hLine, vLine) {
    var denom = 1.0 - hLine.a * vLine.c;
    if (Math.abs(denom) < 1e-6) return [vLine.d, hLine.b];
    var y = (hLine.a * vLine.d + hLine.b) / denom;
    var x = vLine.c * y + vLine.d;
    return [x, y];
  }

  /**
   * Detect the 4 corners [TL, TR, BR, BL] of the black rectangular plot frame.
   */
  function detectPlotQuad(rgba, w, h) {
    // Downsample if huge so detection stays < 25ms
    var scale = w > 1400 ? Math.ceil(w / 1000) : 1;
    var W = Math.floor(w / scale);
    var H = Math.floor(h / scale);
    var N = W * H;

    var lum = new Float32Array(N);
    if (scale === 1) {
      for (var i = 0; i < N; i++) {
        var p = i * 4;
        lum[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
      }
    } else {
      for (var y = 0; y < H; y++) {
        for (var x = 0; x < W; x++) {
          var sx = x * scale, sy = y * scale;
          var sum = 0, cnt = 0;
          for (var dy = 0; dy < scale; dy++) {
            for (var dx = 0; dx < scale; dx++) {
              var p2 = ((sy + dy) * w + (sx + dx)) * 4;
              sum += 0.299 * rgba[p2] + 0.587 * rgba[p2 + 1] + 0.114 * rgba[p2 + 2];
              cnt++;
            }
          }
          lum[y * W + x] = sum / cnt;
        }
      }
    }

    // 1. Horizontal thin dark line map (kill vertical moire with horizontal blur)
    var rH = Math.max(3, Math.round(W * 0.005));
    var lumH = new Float32Array(N);
    boxBlurH(lum, lumH, W, H, rH);

    // Also 3-tap horizontal [0.25, 0.5, 0.25] + vertical blur for vertical lines
    var rV = Math.max(3, Math.round(H * 0.01));
    var lumH3 = new Float32Array(N);
    for (var y2 = 0; y2 < H; y2++) {
      var off = y2 * W;
      lumH3[off] = lum[off];
      lumH3[off + W - 1] = lum[off + W - 1];
      for (var x2 = 1; x2 < W - 1; x2++) {
        lumH3[off + x2] = 0.25 * lum[off + x2 - 1] + 0.5 * lum[off + x2] + 0.25 * lum[off + x2 + 1];
      }
    }
    var lumV = new Float32Array(N);
    boxBlurV(lumH3, lumV, W, H, rV);

    // Compute prefix sums along columns for fast vertical bg, and along rows for horizontal bg
    var bgBand1 = Math.max(4, Math.round(H * 0.01));
    var bgBand2 = Math.max(12, Math.round(H * 0.032));
    var Hmap = new Float32Array(N);

    // Vertical prefix sum per column on lumH
    var colBuf = new Float32Array(H + 1);
    for (var xc = 0; xc < W; xc++) {
      colBuf[0] = 0;
      for (var yc = 0; yc < H; yc++) colBuf[yc + 1] = colBuf[yc] + lumH[yc * W + xc];
      for (var yc2 = bgBand2; yc2 < H - bgBand2; yc2++) {
        var a0 = yc2 - bgBand2, a1 = yc2 - bgBand1;
        var b0 = yc2 + bgBand1 + 1, b1 = yc2 + bgBand2 + 1;
        var meanAbove = (colBuf[a1] - colBuf[a0]) / (a1 - a0);
        var meanBelow = (colBuf[b1] - colBuf[b0]) / (b1 - b0);
        var minBg = meanAbove < meanBelow ? meanAbove : meanBelow;
        if (minBg > 95) {
          var d = minBg - lumH[yc2 * W + xc];
          if (d > 12) Hmap[yc2 * W + xc] = d;
        }
      }
    }

    var hBand1 = Math.max(4, Math.round(W * 0.005));
    var hBand2 = Math.max(14, Math.round(W * 0.018));
    var Vmap = new Float32Array(N);
    var rowBuf = new Float32Array(W + 1);
    for (var yr = 0; yr < H; yr++) {
      var rOff = yr * W;
      rowBuf[0] = 0;
      for (var xr = 0; xr < W; xr++) rowBuf[xr + 1] = rowBuf[xr] + lumV[rOff + xr];
      for (var xr2 = hBand2; xr2 < W - hBand2; xr2++) {
        var l0 = xr2 - hBand2, l1 = xr2 - hBand1;
        var r0 = xr2 + hBand1 + 1, r1 = xr2 + hBand2 + 1;
        var meanLeft = (rowBuf[l1] - rowBuf[l0]) / (l1 - l0);
        var meanRight = (rowBuf[r1] - rowBuf[r0]) / (r1 - r0);
        var minBgH = meanLeft < meanRight ? meanLeft : meanRight;
        if (minBgH > 95) {
          var dV = minBgH - lumV[rOff + xr2];
          if (dV > 14) Vmap[rOff + xr2] = dV;
        }
      }
    }

    // 2. Coarse Radon search for top/bottom horizontal lines and left/right vertical lines
    var slopes = [];
    for (var s = -0.14; s <= 0.1401; s += 0.007) slopes.push(s);

    var nXSamp = 96;
    var xsSample = new Float32Array(nXSamp);
    for (var k = 0; k < nXSamp; k++) xsSample[k] = W * (0.10 + 0.80 * (k / (nXSamp - 1)));

    function findTopKCandidatesH(yMin, yMax, topK) {
      var cands = [];
      var midX = W * 0.5;
      var yStart = Math.floor(yMin), yEnd = Math.ceil(yMax);
      for (var y0 = yStart; y0 <= yEnd; y0++) {
        var bestS = 0, bestScore = 0;
        for (var si = 0; si < slopes.length; si++) {
          var sl = slopes[si];
          var sc = 0;
          for (var k = 0; k < nXSamp; k++) {
            var x = xsSample[k];
            var y = Math.round(y0 + sl * (x - midX));
            if (y >= 1 && y < H - 1) {
              var xi = x | 0;
              var v = Hmap[y * W + xi];
              var vUp = Hmap[(y - 1) * W + xi];
              var vDn = Hmap[(y + 1) * W + xi];
              if (vUp > v) v = vUp;
              if (vDn > v) v = vDn;
              sc += v > 70 ? 70 : v;
            }
          }
          if (sc > bestScore) { bestScore = sc; bestS = sl; }
        }
        if (bestScore > 0) cands.push({ pos: y0, slope: bestS, score: bestScore });
      }
      cands.sort(function (a, b) { return b.score - a.score; });
      var picked = [];
      var minSep = Math.max(10, H * 0.03);
      for (var i = 0; i < cands.length && picked.length < topK; i++) {
        var ok = true;
        for (var j = 0; j < picked.length; j++) {
          if (Math.abs(cands[i].pos - picked[j].pos) < minSep) { ok = false; break; }
        }
        if (ok) picked.push(cands[i]);
      }
      return picked;
    }

    var nYSamp = 72;
    var ysSample = new Float32Array(nYSamp);
    for (var ky = 0; ky < nYSamp; ky++) ysSample[ky] = H * (0.08 + 0.84 * (ky / (nYSamp - 1)));

    function findTopKCandidatesV(xMin, xMax, topK) {
      var cands = [];
      var midY = H * 0.5;
      var xStart = Math.floor(xMin), xEnd = Math.ceil(xMax);
      for (var x0 = xStart; x0 <= xEnd; x0++) {
        var bestS = 0, bestScore = 0;
        for (var si = 0; si < slopes.length; si++) {
          var sl = slopes[si];
          var sc = 0;
          for (var k = 0; k < nYSamp; k++) {
            var y = ysSample[k];
            var x = Math.round(x0 + sl * (y - midY));
            if (x >= 1 && x < W - 1) {
              var yi = y | 0;
              var v = Vmap[yi * W + x];
              var vL = Vmap[yi * W + x - 1];
              var vR = Vmap[yi * W + x + 1];
              if (vL > v) v = vL;
              if (vR > v) v = vR;
              sc += v > 70 ? 70 : v;
            }
          }
          if (sc > bestScore) { bestScore = sc; bestS = sl; }
        }
        if (bestScore > 0) cands.push({ pos: x0, slope: bestS, score: bestScore });
      }
      cands.sort(function (a, b) { return b.score - a.score; });
      var picked = [];
      var minSep = Math.max(12, W * 0.025);
      for (var i = 0; i < cands.length && picked.length < topK; i++) {
        var ok = true;
        for (var j = 0; j < picked.length; j++) {
          if (Math.abs(cands[i].pos - picked[j].pos) < minSep) { ok = false; break; }
        }
        if (ok) picked.push(cands[i]);
      }
      return picked;
    }

    var topCands = findTopKCandidatesH(H * 0.04, H * 0.45, 5);
    var botCands = findTopKCandidatesH(H * 0.55, H * 0.96, 5);
    var leftCands = findTopKCandidatesV(W * 0.04, W * 0.45, 7);
    var rightCands = findTopKCandidatesV(W * 0.55, W * 0.96, 7);

    function toHLine(c) {
      return { a: c.slope, b: c.pos - c.slope * (W * 0.5) };
    }
    function toVLine(c) {
      return { c: c.slope, d: c.pos - c.slope * (H * 0.5) };
    }

    function segCoverage(p0, p1, map, isHoriz) {
      var n = 48;
      var hits = 0, sumV = 0;
      var startHits = 0, endHits = 0;
      for (var i = 1; i < n; i++) {
        var t = i / n;
        var x = Math.round(p0[0] + (p1[0] - p0[0]) * t);
        var y = Math.round(p0[1] + (p1[1] - p0[1]) * t);
        var best = 0;
        for (var d = -2; d <= 2; d++) {
          var xx = isHoriz ? x : x + d;
          var yy = isHoriz ? y + d : y;
          if (xx >= 0 && xx < W && yy >= 0 && yy < H) {
            var v = map[yy * W + xx];
            if (v > best) best = v;
          }
        }
        var ok = best > 12 ? 1 : 0;
        hits += ok;
        if (i <= 7) startHits += ok;
        if (i >= n - 7) endHits += ok;
        sumV += best > 65 ? 65 : best;
      }
      return {
        frac: hits / (n - 1),
        mean: sumV / (n - 1),
        startFrac: startHits / 7,
        endFrac: endHits / 7
      };
    }

    // Measure how much a vertical line continues OUTSIDE [yTop, yBot] (window borders continue all the way!)
    function vOutsideFrac(vLine, yTop, yBot) {
      var hits = 0, total = 0;
      for (var y = 6; y < yTop - 10; y += 4) {
        var x = Math.round(vLine.c * y + vLine.d);
        if (x >= 1 && x < W - 1) {
          total++;
          if (Vmap[y * W + x] > 16 || Vmap[y * W + x - 1] > 16 || Vmap[y * W + x + 1] > 16) hits++;
        }
      }
      for (var y2 = yBot + 10; y2 < H - 6; y2 += 4) {
        var x2 = Math.round(vLine.c * y2 + vLine.d);
        if (x2 >= 1 && x2 < W - 1) {
          total++;
          if (Vmap[y2 * W + x2] > 16 || Vmap[y2 * W + x2 - 1] > 16 || Vmap[y2 * W + x2 + 1] > 16) hits++;
        }
      }
      return total >= 4 ? hits / total : 0;
    }

    // Score candidate rectangles by corner-to-corner edge coverage and boundedness
    var bestRect = null;
    var bestRectScore = -1e9;

    for (var ti = 0; ti < topCands.length; ti++) {
      var tLine = toHLine(topCands[ti]);
      for (var bi = 0; bi < botCands.length; bi++) {
        var bLine = toHLine(botCands[bi]);
        for (var li = 0; li < leftCands.length; li++) {
          var lLine = toVLine(leftCands[li]);
          for (var ri = 0; ri < rightCands.length; ri++) {
            var rLine = toVLine(rightCands[ri]);

            var tl = intersectHV(tLine, lLine);
            var tr = intersectHV(tLine, rLine);
            var br = intersectHV(bLine, rLine);
            var bl = intersectHV(bLine, lLine);

            var qw = ((tr[0] - tl[0]) + (br[0] - bl[0])) * 0.5;
            var qh = ((bl[1] - tl[1]) + (br[1] - tr[1])) * 0.5;
            if (qw < W * 0.30 || qh < H * 0.30) continue;
            if (tl[0] < 0 || bl[0] < 0 || tr[0] >= W || br[0] >= W) continue;
            if (tl[0] >= tr[0] || bl[0] >= br[0] || tl[1] >= bl[1] || tr[1] >= br[1]) continue;
            if (tl[1] < 0 || tr[1] < 0 || bl[1] >= H || br[1] >= H) continue;

            var cTop = segCoverage(tl, tr, Hmap, true);
            var cBot = segCoverage(bl, br, Hmap, true);
            var cLeft = segCoverage(tl, bl, Vmap, false);
            var cRight = segCoverage(tr, br, Vmap, false);

            var minFrac = Math.min(cTop.frac, cBot.frac, cLeft.frac, cRight.frac);
            var avgFrac = (cTop.frac + cBot.frac + cLeft.frac + cRight.frac) * 0.25;
            var avgMean = (cTop.mean + cBot.mean + cLeft.mean + cRight.mean) * 0.25;

            // Corner-end coverage: reject rectangles whose top/bottom edges don't reach the left/right border
            var leftCornerReach = Math.min(cTop.startFrac, cBot.startFrac);
            var rightCornerReach = Math.min(cTop.endFrac, cBot.endFrac);
            var topCornerReach = Math.min(cLeft.startFrac, cRight.startFrac);
            var botCornerReach = Math.min(cLeft.endFrac, cRight.endFrac);
            var minCorner = Math.min(leftCornerReach, rightCornerReach, topCornerReach, botCornerReach);

            // Check interior brightness at 3x3 grid
            var lumSum = 0;
            for (var gy = 1; gy <= 3; gy++) {
              for (var gx = 1; gx <= 3; gx++) {
                var u = gx * 0.25, v = gy * 0.25;
                var ix = Math.round((tl[0] * (1 - u) + tr[0] * u) * (1 - v) + (bl[0] * (1 - u) + br[0] * u) * v);
                var iy = Math.round((tl[1] * (1 - u) + tr[1] * u) * (1 - v) + (bl[1] * (1 - u) + br[1] * u) * v);
                if (ix < 0) ix = 0; else if (ix >= W) ix = W - 1;
                if (iy < 0) iy = 0; else if (iy >= H) iy = H - 1;
                lumSum += lumH[iy * W + ix];
              }
            }
            var interiorLum = lumSum / 9;
            if (interiorLum < 100) continue;

            var extPen = (vOutsideFrac(lLine, tl[1], bl[1]) + vOutsideFrac(rLine, tr[1], br[1])) * 70;
            var cornerBonus = minCorner * 110 + (leftCornerReach + rightCornerReach + topCornerReach + botCornerReach) * 20;
            var rectScore = minFrac * 120 + avgFrac * 80 + avgMean * 0.4 + cornerBonus - extPen;
            if (rectScore > bestRectScore) {
              bestRectScore = rectScore;
              bestRect = { tLine: tLine, bLine: bLine, lLine: lLine, rLine: rLine, tl: tl, tr: tr, br: br, bl: bl };
            }
          }
        }
      }
    }

    if (!bestRect) {
      // Fallback
      return [
        [w * 0.15, h * 0.15],
        [w * 0.85, h * 0.15],
        [w * 0.85, h * 0.85],
        [w * 0.15, h * 0.85]
      ];
    }

    // 3. Sub-pixel IRLS line refinement on Hmap / Vmap
    function refineEdgeH(p0, p1) {
      var xs = [], ys = [], ws = [];
      var n = 64;
      for (var i = 0; i < n; i++) {
        var t = 0.05 + 0.90 * (i / (n - 1));
        var x = p0[0] + (p1[0] - p0[0]) * t;
        var yEst = p0[1] + (p1[1] - p0[1]) * t;
        var xi = Math.round(x);
        if (xi < 0 || xi >= W) continue;
        var yc = Math.round(yEst);
        var bestY = yc, bestV = 0;
        for (var dy = -5; dy <= 5; dy++) {
          var yy = yc + dy;
          if (yy >= 1 && yy < H - 1) {
            var v = Hmap[yy * W + xi];
            if (v > bestV) { bestV = v; bestY = yy; }
          }
        }
        if (bestV > 14) {
          // Sub-pixel parabolic/centroid around bestY using Hmap
          var num = 0, den = 0;
          for (var d = -1; d <= 1; d++) {
            var yy2 = bestY + d;
            var w2 = Hmap[yy2 * W + xi];
            num += yy2 * w2;
            den += w2;
          }
          xs.push(x);
          ys.push(den > 0 ? num / den : bestY);
          ws.push(bestV);
        }
      }
      return xs.length >= 6 ? fitLineIRLS(xs, ys, ws) : null;
    }

    function refineEdgeV(p0, p1) {
      var ys = [], xs = [], ws = [];
      var n = 64;
      for (var i = 0; i < n; i++) {
        var t = 0.05 + 0.90 * (i / (n - 1));
        var y = p0[1] + (p1[1] - p0[1]) * t;
        var xEst = p0[0] + (p1[0] - p0[0]) * t;
        var yi = Math.round(y);
        if (yi < 0 || yi >= H) continue;
        var xc = Math.round(xEst);
        var bestX = xc, bestV = 0;
        for (var dx = -5; dx <= 5; dx++) {
          var xx = xc + dx;
          if (xx >= 1 && xx < W - 1) {
            var v = Vmap[yi * W + xx];
            if (v > bestV) { bestV = v; bestX = xx; }
          }
        }
        if (bestV > 14) {
          var num = 0, den = 0;
          for (var d = -1; d <= 1; d++) {
            var xx2 = bestX + d;
            var w2 = Vmap[yi * W + xx2];
            num += xx2 * w2;
            den += w2;
          }
          ys.push(y);
          xs.push(den > 0 ? num / den : bestX);
          ws.push(bestV);
        }
      }
      var fit = ys.length >= 6 ? fitLineIRLS(ys, xs, ws) : null;
      return fit ? { c: fit.a, d: fit.b } : null;
    }

    var tRef = refineEdgeH(bestRect.tl, bestRect.tr) || bestRect.tLine;
    var bRef = refineEdgeH(bestRect.bl, bestRect.br) || bestRect.bLine;
    var lRef = refineEdgeV(bestRect.tl, bestRect.bl) || bestRect.lLine;
    var rRef = refineEdgeV(bestRect.tr, bestRect.br) || bestRect.rLine;

    var tlF = intersectHV(tRef, lRef);
    var trF = intersectHV(tRef, rRef);
    var brF = intersectHV(bRef, rRef);
    var blF = intersectHV(bRef, lRef);

    return [
      [tlF[0] * scale, tlF[1] * scale],
      [trF[0] * scale, trF[1] * scale],
      [brF[0] * scale, brF[1] * scale],
      [blF[0] * scale, blF[1] * scale]
    ];
  }

  /**
   * Build darkness score map Float32Array[W * H] from rectified plot RGBA.
   * - Excludes red Model Fit pixels (r - g > redRG && r - b > redRB) dilated by 1 px.
   * - Suppresses vertical LCD moire & illumination gradients using per-column vertical median/percentile background.
   * - Zeroes out pixels within borderMargin (default 3px) of frame edges.
   */
  function buildDarknessMap(rectRgba, W, H, opts) {
    opts = opts || {};
    var excludeRed = opts.excludeRed !== false;
    var redRG = opts.redRG !== undefined ? opts.redRG : 24;
    var redRB = opts.redRB !== undefined ? opts.redRB : 22;
    var rV = opts.bgRadiusV !== undefined ? opts.bgRadiusV : 9;
    var borderMargin = opts.borderMargin !== undefined ? opts.borderMargin : 3;
    var noiseFloor = opts.noiseFloor !== undefined ? opts.noiseFloor : 7;
    var pct = opts.bgPercentile !== undefined ? opts.bgPercentile : 0.68;

    var N = W * H;
    var lumRaw = new Float32Array(N);
    var redRaw = new Uint8Array(N);

    for (var i = 0; i < N; i++) {
      var p = i * 4;
      var r = rectRgba[p], g = rectRgba[p + 1], b = rectRgba[p + 2];
      lumRaw[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      if (excludeRed && r - g > redRG && r - b > redRB) {
        redRaw[i] = 1;
      }
    }

    // Dilate red mask by 1 px (3x3)
    var redMask = new Uint8Array(N);
    for (var y = 0; y < H; y++) {
      var y0 = y > 0 ? y - 1 : 0;
      var y1 = y < H - 1 ? y + 1 : H - 1;
      for (var x = 0; x < W; x++) {
        if (!redRaw[y * W + x]) continue;
        var x0 = x > 0 ? x - 1 : 0;
        var x1 = x < W - 1 ? x + 1 : W - 1;
        for (var yy = y0; yy <= y1; yy++) {
          for (var xx = x0; xx <= x1; xx++) {
            redMask[yy * W + xx] = 1;
          }
        }
      }
    }

    // Very light 3-tap horizontal [0.1, 0.8, 0.1] keeps 1px dots sharp while damping Nyquist moire
    var lum = new Float32Array(N);
    for (var y2 = 0; y2 < H; y2++) {
      var off = y2 * W;
      lum[off] = lumRaw[off];
      lum[off + W - 1] = lumRaw[off + W - 1];
      for (var x2 = 1; x2 < W - 1; x2++) {
        lum[off + x2] = 0.1 * lumRaw[off + x2 - 1] + 0.8 * lumRaw[off + x2] + 0.1 * lumRaw[off + x2 + 1];
      }
    }

    // Per-column sliding 64-bin histogram for vertical background percentile
    var score = new Float32Array(N);
    var hist = new Int32Array(64);
    var bin;

    for (var xc = borderMargin; xc < W - borderMargin; xc++) {
      hist.fill(0);
      var count = 0;
      var initEnd = Math.min(H - 1, rV);
      for (var yi = 0; yi <= initEnd; yi++) {
        var idx = yi * W + xc;
        if (!redMask[idx]) {
          bin = Math.min(63, Math.max(0, (lum[idx] * 0.25) | 0));
          hist[bin]++;
          count++;
        }
      }

      for (var yc = 0; yc < H; yc++) {
        if (yc > 0) {
          var addY = yc + rV;
          if (addY < H) {
            var idxA = addY * W + xc;
            if (!redMask[idxA]) {
              bin = Math.min(63, Math.max(0, (lum[idxA] * 0.25) | 0));
              hist[bin]++;
              count++;
            }
          }
          var remY = yc - rV - 1;
          if (remY >= 0) {
            var idxR = remY * W + xc;
            if (!redMask[idxR]) {
              bin = Math.min(63, Math.max(0, (lum[idxR] * 0.25) | 0));
              hist[bin]--;
              count--;
            }
          }
        }

        if (yc < borderMargin || yc >= H - borderMargin) continue;
        var curIdx = yc * W + xc;
        if (redMask[curIdx] || count === 0) continue;

        var target = (count * pct) | 0;
        var acc = 0;
        var bgBin = 45;
        for (var bIdx = 0; bIdx < 64; bIdx++) {
          acc += hist[bIdx];
          if (acc >= target) { bgBin = bIdx; break; }
        }
        var bg = bgBin * 4 + 2;
        var diff = bg - lum[curIdx] - noiseFloor;
        if (diff > 0) score[curIdx] = diff;
      }
    }

    return score;
  }

  /**
   * Trace a single curve across score[y*W + x] using Viterbi DP with smoothness penalty,
   * dashed-line gap bridging, optional guide points, and optional excludeBand masking.
   */
  function traceCurveDP(scoreIn, W, H, opts) {
    opts = opts || {};
    var maxStep = opts.maxStep !== undefined ? opts.maxStep : 8;
    var lambdaOn = opts.lambda !== undefined ? opts.lambda : 1.0;
    var lambdaEmpty = opts.lambdaEmpty !== undefined ? opts.lambdaEmpty : 8.5;
    var emptyStepCost = opts.emptyStepCost !== undefined ? opts.emptyStepCost : 0.4;
    var nSamples = opts.nSamples !== undefined ? opts.nSamples : 80;
    var excludeRadius = opts.excludeRadius !== undefined ? opts.excludeRadius : 5;
    var excludeKeep = opts.excludeKeep !== undefined ? opts.excludeKeep : 0;  // share of the score left inside excludeBand between the first and last guide
    var guideWeight = opts.guideWeight !== undefined ? opts.guideWeight : 18;
    var autoTrimEnds = opts.autoTrimEnds !== undefined ? opts.autoTrimEnds : true;

    // Copy score if we need to apply excludeBand
    var score = scoreIn;
    if (opts.excludeBand && opts.excludeBand.length > 0) {
      score = new Float32Array(scoreIn);
      var gLo = W, gHi = -1;
      (opts.guides || []).forEach(function (g) { if (g.x < gLo) gLo = g.x; if (g.x > gHi) gHi = g.x; });
      for (var ci = 0; ci < opts.excludeBand.length; ci++) {
        var curve = opts.excludeBand[ci];
        if (!curve || curve.length === 0) continue;
        var exY = new Float32Array(W);
        exY.fill(-1);
        if (curve[0].xFrac !== undefined) {
          var ptsPx = curve.map(function (pt) {
            return { x: pt.xFrac * (W - 1), y: (1 - pt.yFrac) * (H - 1) };
          }).sort(function (a, b) { return a.x - b.x; });
          for (var p = 0; p < ptsPx.length - 1; p++) {
            var p0 = ptsPx[p], p1 = ptsPx[p + 1];
            var x0 = Math.max(0, Math.floor(p0.x)), x1 = Math.min(W - 1, Math.ceil(p1.x));
            var dx = Math.max(1e-6, p1.x - p0.x);
            for (var x = x0; x <= x1; x++) {
              var t = Math.min(1, Math.max(0, (x - p0.x) / dx));
              exY[x] = p0.y + (p1.y - p0.y) * t;
            }
          }
        } else if (curve[0].x !== undefined) {
          for (var p2 = 0; p2 < curve.length; p2++) {
            var xi = Math.round(curve[p2].x);
            if (xi >= 0 && xi < W) exY[xi] = curve[p2].y;
          }
        }
        for (var x = 0; x < W; x++) {
          if (exY[x] < 0) continue;
          var yc = Math.round(exY[x]);
          var yLo = Math.max(0, yc - excludeRadius);
          var yHi = Math.min(H - 1, yc + excludeRadius);
          for (var y = yLo; y <= yHi; y++) {
            score[y * W + x] *= x >= gLo && x <= gHi ? excludeKeep : 0;
          }
        }
      }
    }

    // Saturate node reward so faint curves aren't abandoned for darker distractors or legend text
    var satCap = 24, satHalf = 14;
    var reward = new Float32Array(W * H);
    for (var ri = 0; ri < reward.length; ri++) {
      var s = score[ri];
      if (s > 0) reward[ri] = (satCap * s) / (s + satHalf);
    }

    // Map guide points to column constraints
    var guideMap = new Array(W);
    var rawGuides = (opts.guides || []).slice().sort(function (a, b) { return a.x - b.x; });
    var guides = [];
    for (var gi = 0; gi < rawGuides.length; gi++) {
      var g = rawGuides[gi];
      var gx = Math.max(0, Math.min(W - 1, Math.round(g.x)));
      var gy = Math.max(0, Math.min(H - 1, Math.round(g.y)));
      var bestGy = gy, bestGs = score[gy * W + gx];
      for (var gdy = -5; gdy <= 5; gdy++) {
        var yyG = gy + gdy;
        if (yyG >= 0 && yyG < H) {
          var gs = score[yyG * W + gx] - Math.abs(gdy) * 2;
          if (gs > bestGs && score[yyG * W + gx] > 6) {
            bestGs = gs;
            bestGy = yyG;
          }
        }
      }
      guideMap[gx] = bestGy;
      guides.push({ x: gx, y: bestGy });
    }

    // Pass 1 (guided mode): Build a smooth local-ridge tracking corridor from guides
    // so DP cannot teleport across empty space to competing curves or legend text.
    var yBandMin = new Int16Array(W);
    var yBandMax = new Int16Array(W);
    var corridorR = opts.corridorRadius !== undefined ? opts.corridorRadius : 18;

    if (guides.length > 0) {
      var trackY = new Float32Array(W);

      function trackSegment(trackY, xFrom, yFrom, dir, xStop, targetX, targetY) {
        var curY = yFrom;
        var slope = 0;
        var L = 24;
        if (targetX !== null && Math.abs(targetX - xFrom) <= 40) {
          slope = (targetY - yFrom) / Math.max(1, Math.abs(targetX - xFrom));
        } else {
          var bestInitS = 0, bestInitSc = -1e9;
          for (var si = -4.5; si <= 4.51; si += 0.25) {
            var sumI = 0;
            for (var ki = 1; ki <= L; ki++) {
              var xki = xFrom + dir * ki;
              if (xki < 0 || xki >= W) break;
              var yki = Math.round(curY + si * ki);
              if (yki < 0 || yki >= H) continue;
              var rb = 0;
              for (var di = -2; di <= 2; di++) {
                if (yki + di >= 0 && yki + di < H) {
                  var rvi = reward[(yki + di) * W + xki];
                  if (rvi > rb) rb = rvi;
                }
              }
              sumI += rb;
            }
            var totI = sumI - 0.5 * si * si;
            if (totI > bestInitSc) { bestInitSc = totI; bestInitS = si; }
          }
          slope = bestInitS;
        }
        trackY[xFrom] = curY;

        for (var x = xFrom + dir; dir > 0 ? x <= xStop : x >= xStop; x += dir) {
          var distToTarget = targetX !== null ? Math.abs(targetX - x) : 1e9;
          var bestS = slope;
          var bestScore = -1e9;
          var sMin = Math.max(-6.0, slope - 1.8);
          var sMax = Math.min(6.0, slope + 1.8);

          for (var s = sMin; s <= sMax + 1e-6; s += 0.25) {
            var sumR = 0;
            for (var k = 0; k < L; k++) {
              var xk = x + dir * k;
              if (xk < 0 || xk >= W) break;
              if (targetX !== null && ((dir > 0 && xk > targetX) || (dir < 0 && xk < targetX))) break;
              var yk = Math.round(curY + s * (k + 1));
              if (yk < 0 || yk >= H) { sumR -= 5; continue; }
              var rBest = 0;
              for (var d = -2; d <= 2; d++) {
                var ykd = yk + d;
                if (ykd >= 0 && ykd < H) {
                  var rv = reward[ykd * W + xk];
                  if (rv > rBest) rBest = rv;
                }
              }
              sumR += rBest;
            }
            var pen = 0.9 * (s - slope) * (s - slope) + 0.25 * s * s;
            if (targetX !== null && distToTarget < 60 && distToTarget > 0) {
              var reqS = (targetY - curY) / Math.max(1, distToTarget);
              var wTarget = distToTarget < 25 ? 8.0 : 2.0;
              pen += wTarget * (s - reqS) * (s - reqS);
            }
            var total = sumR - pen;
            if (total > bestScore) {
              bestScore = total;
              bestS = s;
            }
          }

          var nextY = curY + bestS;
          var yi = Math.round(nextY);
          var snapNum = 0, snapDen = 0;
          for (var dyS = -2; dyS <= 2; dyS++) {
            var yys = yi + dyS;
            if (yys >= 0 && yys < H) {
              var scs = score[yys * W + x];
              if (scs > 0) { snapNum += yys * scs; snapDen += scs; }
            }
          }
          if (snapDen > 5) {
            nextY = 0.6 * nextY + 0.4 * (snapNum / snapDen);
            slope = 0.7 * slope + 0.3 * (nextY - curY);
          } else {
            slope = 0.85 * bestS;
          }
          curY = Math.max(0, Math.min(H - 1, nextY));
          trackY[x] = curY;
        }
      }

      // Ink followed between two guides, minus bends: a track that took the wrong branch at a crossing
      // has to turn sharply through empty space to reach the next guide.
      function trackQuality(tr, xa, xb) {
        var q = 0;
        for (var x = xa; x <= xb; x++) {
          var yq = Math.round(tr[x]), best = 0;
          for (var d = -1; d <= 1; d++) {
            if (yq + d >= 0 && yq + d < H && reward[(yq + d) * W + x] > best) best = reward[(yq + d) * W + x];
          }
          q += best;
          if (x > xa && x < xb) { var bend = tr[x + 1] - 2 * tr[x] + tr[x - 1]; q -= 4 * Math.min(100, bend * bend); }
        }
        return q;
      }

      trackSegment(trackY, guides[0].x, guides[0].y, -1, 0, null, 0);
      var trackBack = new Float32Array(W);
      for (var gk = 0; gk < guides.length - 1; gk++) {
        // Follow the segment from both ends and keep the better track
        var ga = guides[gk], gb = guides[gk + 1];
        trackSegment(trackY, ga.x, ga.y, 1, gb.x, gb.x, gb.y);
        trackSegment(trackBack, gb.x, gb.y, -1, ga.x, ga.x, ga.y);
        trackY[gb.x] = gb.y; trackBack[ga.x] = ga.y;
        if (trackQuality(trackBack, ga.x, gb.x) > trackQuality(trackY, ga.x, gb.x)) {
          for (var xt = ga.x; xt <= gb.x; xt++) trackY[xt] = trackBack[xt];
        }
      }
      var lastG = guides[guides.length - 1];
      trackSegment(trackY, lastG.x, lastG.y, 1, W - 1, null, 0);

      for (var xb0 = 0; xb0 < W; xb0++) {
        var rPad = xb0 < W * 0.25 ? corridorR + 6 : corridorR;
        yBandMin[xb0] = Math.max(0, Math.floor(trackY[xb0] - rPad));
        yBandMax[xb0] = Math.min(H - 1, Math.ceil(trackY[xb0] + rPad));
      }
    } else {
      yBandMin.fill(0);
      yBandMax.fill(H - 1);
    }

    var dpPrev = new Float32Array(H);
    var dpCurr = new Float32Array(H);
    var back = new Int16Array(W * H);

    // Initialize x = 0
    for (var y0 = 0; y0 < H; y0++) {
      if (y0 < yBandMin[0] || y0 > yBandMax[0]) {
        dpPrev[y0] = -1e15;
        back[y0] = y0;
        continue;
      }
      var r0 = reward[y0 * W];
      if (guideMap[0] !== undefined) {
        var dg0 = y0 - guideMap[0];
        r0 -= guideWeight * dg0 * dg0;
      }
      dpPrev[y0] = r0;
      back[y0] = y0;
    }

    // Forward DP pass with evidence-aware smoothness penalty
    var penOn = new Float32Array(maxStep + 1);
    var penEmpty = new Float32Array(maxStep + 1);
    for (var d = 0; d <= maxStep; d++) {
      penOn[d] = lambdaOn * d * d;
      penEmpty[d] = lambdaEmpty * d * d + emptyStepCost;
    }

    for (var x = 1; x < W; x++) {
      var gTarget = guideMap[x];
      var backCol = x * H;
      var cMin = yBandMin[x], cMax = yBandMax[x];
      var pBandMin = yBandMin[x - 1], pBandMax = yBandMax[x - 1];
      for (var y = 0; y < H; y++) {
        if (y < cMin || y > cMax) {
          dpCurr[y] = -1e15;
          back[backCol + y] = y;
          continue;
        }
        var rawS = score[y * W + x];
        var penArr = rawS >= 4 ? penOn : penEmpty;
        var yMin = y - maxStep; if (yMin < pBandMin) yMin = pBandMin;
        var yMax = y + maxStep; if (yMax > pBandMax) yMax = pBandMax;

        var bestVal = -1e18;
        var bestPrev = Math.max(pBandMin, Math.min(pBandMax, y));
        if (yMin > yMax) {
          var dClamp = Math.min(maxStep, Math.abs(bestPrev - y));
          bestVal = dpPrev[bestPrev] - penArr[dClamp];
        } else {
          for (var py = yMin; py <= yMax; py++) {
            var diff = py - y;
            if (diff < 0) diff = -diff;
            var val = dpPrev[py] - penArr[diff];
            if (val > bestVal) {
              bestVal = val;
              bestPrev = py;
            }
          }
        }
        var nodeR = reward[y * W + x];
        if (gTarget !== undefined) {
          var dg = y - gTarget;
          nodeR -= guideWeight * dg * dg;
        }
        dpCurr[y] = bestVal + nodeR;
        back[backCol + y] = bestPrev;
      }
      var tmp = dpPrev; dpPrev = dpCurr; dpCurr = tmp;
    }

    // Backtrack from best final y within corridor
    var bestEndY = yBandMin[W - 1];
    var bestEndVal = dpPrev[bestEndY];
    for (var ye = yBandMin[W - 1] + 1; ye <= yBandMax[W - 1]; ye++) {
      if (dpPrev[ye] > bestEndVal) {
        bestEndVal = dpPrev[ye];
        bestEndY = ye;
      }
    }

    var pathInt = new Int16Array(W);
    var curY = bestEndY;
    for (var xb = W - 1; xb >= 0; xb--) {
      pathInt[xb] = curY;
      curY = back[xb * H + curY];
    }

    // Sub-pixel centroid refinement around pathInt[x]
    var pathY = new Float32Array(W);
    var hasHit = new Uint8Array(W);
    for (var xs = 0; xs < W; xs++) {
      var yc = pathInt[xs];
      var num = 0, den = 0;
      for (var dy = -2; dy <= 2; dy++) {
        var yy = yc + dy;
        if (yy >= 0 && yy < H) {
          var wScore = score[yy * W + xs];
          if (wScore > 0) {
            num += yy * wScore;
            den += wScore;
          }
        }
      }
      if (den > 3) {
        pathY[xs] = num / den;
        hasHit[xs] = 1;
      } else {
        pathY[xs] = yc;
      }
    }

    // Detect active data range [xStart, xEnd], ignoring isolated border ticks after a long empty tail
    var xStart = 0, xEnd = W - 1;
    if (autoTrimEnds) {
      var minGuideX = W, maxGuideX = -1;
      for (var gi2 = 0; gi2 < guides.length; gi2++) {
        var gxi = Math.round(guides[gi2].x);
        if (gxi < minGuideX) minGuideX = gxi;
        if (gxi > maxGuideX) maxGuideX = gxi;
      }
      // Find first & last sustained hit (ignore inward border ticks near x=0 or x=W-1)
      var lastSustained = -1;
      for (var xh = W - 13; xh >= 0; xh--) {
        if (hasHit[xh]) {
          // Check density in [xh - 18 .. xh]
          var cnt = 0;
          for (var k = Math.max(0, xh - 18); k <= xh; k++) cnt += hasHit[k];
          if (cnt >= 3) {
            lastSustained = xh;
            break;
          }
        }
      }
      var firstSustained = -1;
      for (var xh2 = 12; xh2 < W; xh2++) {
        if (hasHit[xh2]) {
          var cnt2 = 0;
          for (var k2 = xh2; k2 <= Math.min(W - 1, xh2 + 18); k2++) cnt2 += hasHit[k2];
          if (cnt2 >= 2) {
            firstSustained = xh2;
            break;
          }
        }
      }
      if (firstSustained > 14 && firstSustained <= minGuideX) xStart = firstSustained;
      if (lastSustained >= 0 && W - 1 - lastSustained > 14 && lastSustained >= maxGuideX) xEnd = lastSustained;
    }

    // Sample nSamples evenly spaced points across [xStart, xEnd]
    var points = [];
    var span = Math.max(1, xEnd - xStart);
    for (var sIdx = 0; sIdx < nSamples; sIdx++) {
      var xf = xStart + (span * sIdx) / Math.max(1, nSamples - 1);
      var x0 = Math.floor(xf);
      var x1 = Math.min(W - 1, x0 + 1);
      var t = xf - x0;
      var yf = pathY[x0] * (1 - t) + pathY[x1] * t;
      points.push({
        xFrac: xf / Math.max(1, W - 1),
        yFrac: 1 - yf / Math.max(1, H - 1)
      });
    }

    return {
      points: points,
      pathY: pathY,
      hasHit: hasHit,
      xStart: xStart,
      xEnd: xEnd
    };
  }

  /**
   * Color-guided score for one curve. Multi-angle plots (WVASE etc.) draw each angle in its own color;
   * luminance alone cannot tell crossing curves apart, so the tracer jumps to the neighbour at a crossing.
   * Sample the line color under the user's guide clicks and keep only pixels whose chroma direction
   * matches it. The chroma vector (rgb minus its gray mean) keeps its direction when an anti-aliased
   * line pixel is blended with a gray/white background, so faint dash edges still match.
   * Returns {score, color, similarity} or null when the line is gray/black (no color information);
   * then the caller should fall back to the plain darkness score.
   */
  function colorGuidedScore(score, rectRgba, W, H, guides, opts) {
    opts = opts || {};
    var minChroma = opts.minChroma !== undefined ? opts.minChroma : 40;  // reference must be clearly colored
    var pixChroma = opts.pixChroma !== undefined ? opts.pixChroma : 10;  // weaker pixels carry no color info
    var sharp = opts.sharpness !== undefined ? opts.sharpness : 6;
    var floor = opts.floor !== undefined ? opts.floor : 0.04;
    var win = opts.window !== undefined ? opts.window : 4;
    if (!guides || !guides.length) return null;
    var sr = 0, sg = 0, sb = 0, sw = 0;
    for (var gi = 0; gi < guides.length; gi++) {
      var gx = Math.round(guides[gi].x), gy = Math.round(guides[gi].y);
      // strongest few pixels near the click, red (model fit) pixels ignored
      var cand = [];
      for (var dy = -win; dy <= win; dy++) {
        for (var dx = -win; dx <= win; dx++) {
          var x = gx + dx, y = gy + dy;
          if (x < 0 || y < 0 || x >= W || y >= H) continue;
          var i = y * W + x, sc = score[i];
          if (!(sc > 6)) continue;
          var r = rectRgba[i * 4], g = rectRgba[i * 4 + 1], b = rectRgba[i * 4 + 2];
          if (r - g > 24 && r - b > 22) continue;
          cand.push([sc, r, g, b]);
        }
      }
      cand.sort(function (a, b2) { return b2[0] - a[0]; });
      for (var k = 0; k < Math.min(6, cand.length); k++) {
        sr += cand[k][0] * cand[k][1]; sg += cand[k][0] * cand[k][2]; sb += cand[k][0] * cand[k][3]; sw += cand[k][0];
      }
    }
    if (sw <= 0) return null;
    var cr = sr / sw, cg = sg / sw, cb = sb / sw;
    var cm = (cr + cg + cb) / 3;
    var vr = cr - cm, vg = cg - cm, vb = cb - cm;
    var vn = Math.sqrt(vr * vr + vg * vg + vb * vb);
    if (vn < minChroma * 0.5 || Math.max(cr, cg, cb) - Math.min(cr, cg, cb) < minChroma) return null;
    vr /= vn; vg /= vn; vb /= vn;
    var N = W * H;
    var out = new Float32Array(N);
    var sim = new Float32Array(N);
    for (var j = 0; j < N; j++) {
      var sj = score[j];
      if (!(sj > 0)) continue;
      var pr = rectRgba[j * 4], pg = rectRgba[j * 4 + 1], pb = rectRgba[j * 4 + 2];
      var pm = (pr + pg + pb) / 3;
      var ar = pr - pm, ag = pg - pm, ab = pb - pm;
      var an = Math.sqrt(ar * ar + ag * ag + ab * ab);
      var w = 0;
      if (an >= pixChroma) {
        var c = (ar * vr + ag * vg + ab * vb) / an;
        if (c > 0) w = Math.pow(c, sharp);
      }
      sim[j] = w;
      out[j] = sj * (floor + (1 - floor) * w);
    }
    return { score: out, color: [cr, cg, cb], similarity: sim };
  }

  /** Strongest score within ±r px of each guide, averaged over the guides. */
  function guideSupport(score, W, H, guides, r) {
    r = r === undefined ? 4 : r;
    if (!guides || !guides.length) return 0;
    var tot = 0;
    for (var i = 0; i < guides.length; i++) {
      var gx = Math.round(guides[i].x), gy = Math.round(guides[i].y), best = 0;
      for (var dy = -r; dy <= r; dy++) {
        for (var dx = -r; dx <= r; dx++) {
          var x = gx + dx, y = gy + dy;
          if (x < 0 || y < 0 || x >= W || y >= H) continue;
          var v = score[y * W + x];
          if (v > best) best = v;
        }
      }
      tot += best;
    }
    return tot / guides.length;
  }

  /**
   * Red (Model Fit) pixels, judged relative to the photo's own background tint.
   * A 1 px red line on a photographed LCD is washed out (r - g of only 10-20, below buildDarknessMap's fixed
   * threshold), while the background's r - g is constant to a few counts, so a small excess is significant.
   * r - b must be raised too, otherwise purple data lines would count as red.
   */
  function redLineMask(darkAll, rectRgba, W, H, opts) {
    opts = opts || {};
    var minRG = opts.minRG !== undefined ? opts.minRG : 9;
    var minRB = opts.minRB !== undefined ? opts.minRB : 6;
    var N = W * H, i;
    var hRG = new Int32Array(511), hRB = new Int32Array(511);
    for (i = 0; i < N; i++) {
      hRG[rectRgba[i * 4] - rectRgba[i * 4 + 1] + 255]++;
      hRB[rectRgba[i * 4] - rectRgba[i * 4 + 2] + 255]++;
    }
    function median(h) {
      var acc = 0;
      for (var k = 0; k < 511; k++) { acc += h[k]; if (acc * 2 >= N) return k - 255; }
      return 0;
    }
    var bgRG = median(hRG), bgRB = median(hRB);
    var mask = new Uint8Array(N);
    for (i = 0; i < N; i++) {
      if (darkAll[i] > 0 &&
          rectRgba[i * 4] - rectRgba[i * 4 + 1] - bgRG >= minRG &&
          rectRgba[i * 4] - rectRgba[i * 4 + 2] - bgRB >= minRB) mask[i] = 1;
    }
    return mask;
  }

  /** darkAll without the red pixels and their 1 px fringe: only the measured data (and axes/text) remain. */
  function removeRed(darkAll, red, W, H) {
    var out = new Float32Array(darkAll);
    for (var y = 0; y < H; y++) {
      for (var x = 0; x < W; x++) {
        if (!red[y * W + x]) continue;
        for (var yy = Math.max(0, y - 1); yy <= Math.min(H - 1, y + 1); yy++) {
          for (var xx = Math.max(0, x - 1); xx <= Math.min(W - 1, x + 1); xx++) out[yy * W + xx] = 0;
        }
      }
    }
    return out;
  }

  /**
   * How the measured data and the red fit line lie relative to each other along a traced path.
   * Pixels are collected as offsets from the path in a sliding window that is longer than one dash period,
   * so a dash drawn over the fit line and the red visible in the next gap land on the same offset. A
   * neighbouring angle near a crossing adds data and red at one common offset too, so it does not count as apart.
   * Fractions of the path's columns:
   *  - onRed: red within 2 px of the path;
   *  - apart: most data pixels within `near` px of the path are >= 3 px away from any red.
   */
  function redOverlapStats(res, data, red, W, H, near) {
    near = near === undefined ? 15 : near;
    var half = 14, nOff = 2 * near + 1, x, d;
    var redCnt = new Int32Array(nOff), datCnt = new Int32Array(nOff);
    function addCol(xc, sign) {
      if (xc < res.xStart || xc > res.xEnd) return;
      var y0 = Math.round(res.pathY[xc]) - near;
      for (var k = 0; k < nOff; k++) {
        var y = y0 + k;
        if (y < 0 || y >= H) continue;
        if (red[y * W + xc]) redCnt[k] += sign;
        else if (data[y * W + xc] > 6) datCnt[k] += sign;
      }
    }
    var on = 0, apart = 0, n = 0;
    for (x = res.xStart - half; x < res.xStart + half; x++) addCol(x, 1);
    for (x = res.xStart; x <= res.xEnd; x++) {
      addCol(x + half, 1);
      var hit = 0, tot = 0, far = 0;
      for (d = near - 2; d <= near + 2; d++) hit += redCnt[d];
      for (d = 0; d < nOff; d++) {
        if (!datCnt[d]) continue;
        tot += datCnt[d];
        var r = 0;
        for (var j = Math.max(0, d - 2); j <= Math.min(nOff - 1, d + 2); j++) r += redCnt[j];
        if (r < 2) far += datCnt[d];
      }
      n++;
      if (hit >= 2) on++;
      if (tot >= 4 && far > 0.4 * tot) apart++;
      addCol(x - half, -1);
    }
    return { onRed: on / Math.max(1, n), apart: apart / Math.max(1, n) };
  }

  /**
   * Trace one curve, choosing by itself between the measured data and the red Model Fit line.
   *  - dark: darkness map used when no red separation is wanted or possible (darkAll null);
   *    darkAll: darkness map with the red pixels kept.
   *  - Fit line and data coincide along (almost) the whole curve: trace both together, i.e. the fit line.
   *    Removing red would leave only scattered dashes and the tracer would jump to another angle.
   *  - Otherwise trace the data only and ignore the fit line.
   *  - If the clicked line has a clear color, weight pixels by that color (colorGuidedScore). Curves of
   *    other angles then stay separate at crossings, so curves traced earlier are not masked out
   *    (their ±5 px exclusion band would cut this curve where the two run close together). On the
   *    fit line they are only weakened between the clicks, so a crossing there stays smooth; beyond the
   *    clicks they are masked, so this curve cannot end up on a branch that is already taken.
   * guides may be empty (single T curve). Returns traceCurveDP's result plus {usedRedLine, color, overlap}.
   */
  function traceGuidedCurve(dark, darkAll, rectRgba, W, H, guides, opts) {
    opts = opts || {};
    guides = guides || [];
    var maxApart = opts.maxApart !== undefined ? opts.maxApart : 0.2;
    var nSamples = opts.nSamples !== undefined ? opts.nSamples : 80;
    var useAll = false, base = dark, red = null, overlap = null;
    if (darkAll && rectRgba) {
      red = redLineMask(darkAll, rectRgba, W, H);
      var data = removeRed(darkAll, red, W, H);
      // Narrow corridor: with clicks, stay on the clicked line instead of hopping to a stronger one nearby
      var both = traceCurveDP(darkAll, W, H, { guides: guides, nSamples: 2, corridorRadius: 6 });
      overlap = redOverlapStats(both, data, red, W, H);
      useAll = overlap.onRed >= 0.5 && overlap.apart <= maxApart;
      if (useAll && guides.length) {
        // The path is only certain near the clicks: a click on data far from the fit line has no red there
        var hits = 0;
        for (var g = 0; g < guides.length; g++) {
          var gx = Math.max(0, Math.min(W - 1, Math.round(guides[g].x)));
          var local = { pathY: both.pathY, xStart: Math.max(0, gx - 30), xEnd: Math.min(W - 1, gx + 30) };
          if (redOverlapStats(local, data, red, W, H).onRed >= 0.5) hits++;
        }
        useAll = hits * 2 > guides.length;
      } else if (useAll) {
        // No click: the solid fit line wins the joint trace, so also look at where the data alone lead
        var alone = traceCurveDP(data, W, H, { guides: [], nSamples: 2 });
        useAll = redOverlapStats(alone, data, red, W, H).apart <= maxApart;
      }
      base = useAll ? darkAll : data;
    }
    var col = (rectRgba && opts.useColor !== false) ? colorGuidedScore(base, rectRgba, W, H, guides) : null;
    var res = traceCurveDP(col ? col.score : base, W, H, {
      guides: guides,
      excludeBand: col ? [] : (opts.excludeBand || []),
      excludeKeep: useAll ? 0.35 : 0,
      nSamples: nSamples
    });
    if (res) { res.usedRedLine = useAll; res.color = col ? col.color : null; res.overlap = overlap; }
    return res;
  }

  return {
    computeHomography: computeHomography,
    rectifyImage: rectifyImage,
    detectPlotQuad: detectPlotQuad,
    buildDarknessMap: buildDarknessMap,
    traceCurveDP: traceCurveDP,
    colorGuidedScore: colorGuidedScore,
    guideSupport: guideSupport,
    redLineMask: redLineMask,
    removeRed: removeRed,
    redOverlapStats: redOverlapStats,
    traceGuidedCurve: traceGuidedCurve
  };
});
