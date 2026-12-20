import { fft, ifft } from './fft';

export interface HilbertResult {
  real: Float64Array; // original signal x(t)
  hilbert: Float64Array; // Hilbert transform x_hat(t)
  envelope: Float64Array; // instantaneous amplitude |z(t)|
  instPhaseRad: Float64Array; // unwrapped instantaneous phase (rad)
  instFreqHz: Float64Array; // instantaneous frequency (Hz)
}

/**
 * Exact discrete Hilbert Transform and Analytic Signal via frequency-domain multiplier:
 * Z[k] = X[k] (k=0, N/2), 2*X[k] (0 < k < N/2), 0 (N/2 < k < N)
 * Processes the full sample array of arbitrary length N without silent truncation.
 */
export function computeHilbert(samples: Float64Array, sampleRate: number): HilbertResult {
  const n = samples.length;
  if (n === 0) {
    return {
      real: new Float64Array(0),
      hilbert: new Float64Array(0),
      envelope: new Float64Array(0),
      instPhaseRad: new Float64Array(0),
      instFreqHz: new Float64Array(0),
    };
  }

  // Solve an n×n linear system via Gaussian elimination with partial pivoting.
  const solveLinearSystem = (A: number[][], b: number[]): number[] | null => {
    const dim = b.length;
    const M = new Array<number[]>(dim);
    for (let r = 0; r < dim; r++) {
      const row = new Array<number>(dim + 1);
      for (let c = 0; c < dim; c++) row[c] = A[r][c];
      row[dim] = b[r];
      M[r] = row;
    }
    for (let col = 0; col < dim; col++) {
      let pivot = col;
      let maxV = Math.abs(M[col][col]);
      for (let r = col + 1; r < dim; r++) {
        const v = Math.abs(M[r][col]);
        if (v > maxV) {
          maxV = v;
          pivot = r;
        }
      }
      if (maxV < 1e-18 || !Number.isFinite(maxV)) return null;
      if (pivot !== col) {
        const tmp = M[col];
        M[col] = M[pivot];
        M[pivot] = tmp;
      }
      const diag = M[col][col];
      for (let r = col + 1; r < dim; r++) {
        const factor = M[r][col] / diag;
        for (let c = col; c <= dim; c++) {
          M[r][c] -= factor * M[col][c];
        }
      }
    }
    const x = new Array<number>(dim);
    for (let r = dim - 1; r >= 0; r--) {
      let s = M[r][dim];
      for (let c = r + 1; c < dim; c++) s -= M[r][c] * x[c];
      const v = s / M[r][r];
      if (!Number.isFinite(v)) return null;
      x[r] = v;
    }
    return x;
  };

  // Fit a Forward-Backward Least-Squares (Modified Covariance) AR(p) model to a 1D slice
  // and predict `extLen` samples forward. Avoids Burg's frequency bias on short low-frequency segments.
  // Returns null if ill-conditioned (near-constant/zero) or prediction diverges.
  const fblsPredictForward = (seg: Float64Array, extLen: number): Float64Array | null => {
    const m = seg.length;
    if (m < 16 || extLen <= 0) return null;

    let maxAbsX = 0;
    let energy = 0;
    for (let i = 0; i < m; i++) {
      const v = seg[i];
      energy += v * v;
      const av = Math.abs(v);
      if (av > maxAbsX) maxAbsX = av;
    }
    if (!Number.isFinite(energy) || energy / m < 1e-18) return null;

    const order = Math.max(4, Math.min(16, Math.floor(m / 8)));
    const A: number[][] = Array.from({ length: order }, () => new Array<number>(order).fill(0));
    const b = new Array<number>(order).fill(0);

    // Forward equations: seg[i] ≈ sum_{r=0}^{p-1} coef[r] * seg[i - 1 - r]
    for (let i = order; i < m; i++) {
      const y = seg[i];
      for (let r = 0; r < order; r++) {
        const xr = seg[i - 1 - r];
        b[r] += xr * y;
        const row = A[r];
        for (let c = 0; c < order; c++) {
          row[c] += xr * seg[i - 1 - c];
        }
      }
    }
    // Backward equations: seg[i] ≈ sum_{r=0}^{p-1} coef[r] * seg[i + 1 + r]
    for (let i = 0; i < m - order; i++) {
      const y = seg[i];
      for (let r = 0; r < order; r++) {
        const xr = seg[i + 1 + r];
        b[r] += xr * y;
        const row = A[r];
        for (let c = 0; c < order; c++) {
          row[c] += xr * seg[i + 1 + c];
        }
      }
    }

    let diagSum = 0;
    for (let r = 0; r < order; r++) diagSum += A[r][r];
    const ridge = Math.max(1e-18, (diagSum / order) * 1e-13);
    for (let r = 0; r < order; r++) A[r][r] += ridge;

    const coef = solveLinearSystem(A, b);
    if (!coef) return null;

    // Extrapolate forward and guard against exponential divergence
    const buf = new Float64Array(order + extLen);
    for (let i = 0; i < order; i++) {
      buf[i] = seg[m - order + i];
    }
    const blowupLimit = Math.max(1e-6, maxAbsX * 2.5);
    const pred = new Float64Array(extLen);
    for (let t = 0; t < extLen; t++) {
      let val = 0;
      for (let j = 0; j < order; j++) {
        val += coef[j] * buf[order + t - 1 - j];
      }
      if (!Number.isFinite(val) || Math.abs(val) > blowupLimit) return null;
      buf[order + t] = val;
      pred[t] = val;
    }
    return pred;
  };

  // Fallback mirrored extension with raised-cosine taper to mean
  const mirrorTaperRight = (seg: Float64Array, extLen: number): Float64Array => {
    const m = seg.length;
    let sum = 0;
    for (let i = 0; i < m; i++) sum += seg[i];
    const dc = sum / Math.max(1, m);
    const out = new Float64Array(extLen);
    for (let p = 0; p < extLen; p++) {
      const taper = 0.5 * (1 + Math.cos((Math.PI * (p + 1)) / extLen));
      const idx = Math.max(0, m - 1 - ((p + 1) % Math.max(1, m)));
      out[p] = dc + (seg[idx] - dc) * taper;
    }
    return out;
  };

  // Apply smooth raised-cosine taper only on the outer fraction of an extension to avoid wrap steps
  const taperOuter = (ext: Float64Array, dc: number, frac = 0.25) => {
    const len = ext.length;
    const tLen = Math.max(8, Math.floor(len * frac));
    const start = len - tLen;
    for (let i = 0; i < tLen; i++) {
      const w = 0.5 * (1 + Math.cos((Math.PI * (i + 1)) / tLen));
      ext[start + i] = dc + (ext[start + i] - dc) * w;
    }
  };

  const applyExactAnalyticMultiplier = (buf: Float64Array): Float64Array => {
    const len = buf.length;
    const { re, im } = fft(buf);
    const zRe = new Float64Array(len);
    const zIm = new Float64Array(len);

    zRe[0] = re[0];
    zIm[0] = im[0];

    const half = Math.floor(len / 2);
    const isEven = len % 2 === 0;
    const upperPos = isEven ? half - 1 : half;

    for (let k = 1; k <= upperPos; k++) {
      zRe[k] = 2 * re[k];
      zIm[k] = 2 * im[k];
    }

    if (isEven && half > 0) {
      zRe[half] = re[half];
      zIm[half] = im[half];
    }

    return ifft(zRe, zIm).im;
  };

  let hilbert: Float64Array;
  const isPow2 = (n & (n - 1)) === 0;

  // Check if signal is already smoothly periodic across window edges (whole cycles)
  const endJump = Math.abs(samples[0] - samples[n - 1]);
  let maxA = 0;
  for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 128))) {
    const a = Math.abs(samples[i]);
    if (a > maxA) maxA = a;
  }
  const refSlope = n > 2 ? Math.abs(samples[1] - samples[0]) : 0;
  const endSlopeJump =
    n > 2 ? Math.abs((samples[1] - samples[0]) - (samples[n - 1] - samples[n - 2])) : 0;
  const isSmoothPeriodic =
    n >= 16 &&
    endJump <= Math.max(1e-6, Math.max(refSlope * 1.5, maxA * 1e-4)) &&
    endSlopeJump <= Math.max(1e-6, Math.max(refSlope * 0.25, maxA * 1e-3));

  if (n <= 32768) {
    if (isSmoothPeriodic && (isPow2 || n <= 8192)) {
      hilbert = applyExactAnalyticMultiplier(samples);
    } else {
      // Extend both ends symmetrically by at least 12.5% of N (min 1024, capped at 8192 samples) using AR linear prediction
      const pad = Math.min(8192, Math.max(1024, Math.round(n * 0.125)));
      const fitLen = Math.min(n, Math.max(128, Math.min(512, Math.floor(n / 2))));
      const minTotal = n + 2 * pad;
      let fftLen = 1;
      while (fftLen < minTotal) fftLen *= 2;
      const padL = Math.floor((fftLen - n) / 2);
      const padR = fftLen - n - padL;

      const rightSeg = samples.subarray(n - fitLen, n);
      let rightDc = 0;
      for (let i = 0; i < rightSeg.length; i++) rightDc += rightSeg[i];
      rightDc /= Math.max(1, rightSeg.length);
      const rightExt = fblsPredictForward(rightSeg, padR) ?? mirrorTaperRight(rightSeg, padR);
      taperOuter(rightExt, rightDc, 0.25);

      // Left side: reverse first fitLen samples, predict forward, reverse back
      const leftRev = new Float64Array(fitLen);
      let leftDc = 0;
      for (let i = 0; i < fitLen; i++) {
        const v = samples[fitLen - 1 - i];
        leftRev[i] = v;
        leftDc += v;
      }
      leftDc /= Math.max(1, fitLen);
      const leftPredRev = fblsPredictForward(leftRev, padL) ?? mirrorTaperRight(leftRev, padL);
      taperOuter(leftPredRev, leftDc, 0.25);

      const extended = new Float64Array(fftLen);
      for (let i = 0; i < padL; i++) {
        extended[i] = leftPredRev[padL - 1 - i];
      }
      extended.set(samples, padL);
      extended.set(rightExt, padL + n);

      const hExt = applyExactAnalyticMultiplier(extended);
      hilbert = hExt.slice(padL, padL + n);
    }
  } else {
    // Memory-efficient Overlap-Save 16384-pt Radix-2 Hilbert transform for long signals (> 32768)
    // Extend true boundaries with AR prediction and raised-cosine crossfade adjacent blocks.
    const fftSize = 16384;
    const pad = 4096;
    const fade = 1024;
    const step = 7168;
    const validLen = step + fade; // pad + validLen + pad = 16384
    const fitLen = Math.min(n, 512);

    const rightSeg = samples.subarray(n - fitLen, n);
    let rightDc = 0;
    for (let i = 0; i < rightSeg.length; i++) rightDc += rightSeg[i];
    rightDc /= Math.max(1, rightSeg.length);
    const rightExt = fblsPredictForward(rightSeg, pad) ?? mirrorTaperRight(rightSeg, pad);
    taperOuter(rightExt, rightDc, 0.25);

    const leftRev = new Float64Array(fitLen);
    let leftDc = 0;
    for (let i = 0; i < fitLen; i++) {
      const v = samples[fitLen - 1 - i];
      leftRev[i] = v;
      leftDc += v;
    }
    leftDc /= Math.max(1, fitLen);
    const leftPredRev = fblsPredictForward(leftRev, pad) ?? mirrorTaperRight(leftRev, pad);
    taperOuter(leftPredRev, leftDc, 0.25);
    const leftExt = new Float64Array(pad);
    for (let i = 0; i < pad; i++) leftExt[i] = leftPredRev[pad - 1 - i];

    hilbert = new Float64Array(n);
    const blockBuf = new Float64Array(fftSize);
    const half = fftSize / 2;

    for (let start = 0; start < n; start += step) {
      const srcFrom = start - pad;
      for (let j = 0; j < fftSize; j++) {
        const idx = srcFrom + j;
        if (idx < 0) {
          const li = pad + idx;
          blockBuf[j] = li >= 0 ? leftExt[li] : leftExt[0];
        } else if (idx >= n) {
          const ri = idx - n;
          blockBuf[j] = ri < pad ? rightExt[ri] : rightExt[pad - 1];
        } else {
          blockBuf[j] = samples[idx];
        }
      }

      const { re, im } = fft(blockBuf);
      // Hilbert frequency multiplier: -j * sgn(f) -> (re, im) * (-j) = (im, -re) for k in 1..half-1, +j for k > half
      re[0] = 0;
      im[0] = 0;
      re[half] = 0;
      im[half] = 0;
      for (let k = 1; k < half; k++) {
        const r = re[k];
        const i = im[k];
        re[k] = i;
        im[k] = -r;
        const rk = fftSize - k;
        const r2 = re[rk];
        const i2 = im[rk];
        re[rk] = -i2;
        im[rk] = r2;
      }

      const hilBlock = ifft(re, im).re;
      const validCount = Math.min(validLen, n - start);
      for (let j = 0; j < validCount; j++) {
        if (start > 0 && j < fade) {
          const w = 0.5 * (1 - Math.cos((Math.PI * (j + 0.5)) / fade));
          hilbert[start + j] = (1 - w) * hilbert[start + j] + w * hilBlock[pad + j];
        } else {
          hilbert[start + j] = hilBlock[pad + j];
        }
      }
      if (start + validLen >= n) break;
    }
  }

  const real = new Float64Array(samples); // preserve exact real input
  const envelope = new Float64Array(n);
  const wrappedPhase = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const r = real[i];
    const h = hilbert[i];
    envelope[i] = Math.hypot(r, h);
    wrappedPhase[i] = Math.atan2(h, r);
  }

  // Unwrap phase
  const instPhaseRad = new Float64Array(n);
  instPhaseRad[0] = wrappedPhase[0];
  for (let i = 1; i < n; i++) {
    let diff = wrappedPhase[i] - wrappedPhase[i - 1];
    while (diff > Math.PI) diff -= 2 * Math.PI;
    while (diff < -Math.PI) diff += 2 * Math.PI;
    instPhaseRad[i] = instPhaseRad[i - 1] + diff;
  }

  // Instantaneous frequency via central finite difference
  const instFreqHz = new Float64Array(n);
  const invTwoPiDt = sampleRate / (2 * Math.PI);
  if (n > 1) {
    instFreqHz[0] = (instPhaseRad[1] - instPhaseRad[0]) * invTwoPiDt;
    for (let i = 1; i < n - 1; i++) {
      instFreqHz[i] = 0.5 * (instPhaseRad[i + 1] - instPhaseRad[i - 1]) * invTwoPiDt;
    }
    instFreqHz[n - 1] = (instPhaseRad[n - 1] - instPhaseRad[n - 2]) * invTwoPiDt;
  }

  return {
    real,
    hilbert,
    envelope,
    instPhaseRad,
    instFreqHz,
  };
}
