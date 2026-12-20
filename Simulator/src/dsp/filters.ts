import { fft, ifft } from './fft';

export type FilterKind = 'lowpass' | 'highpass' | 'bandpass';

/**
 * Designs a linear-phase Hamming-windowed Sinc FIR filter impulse response h[n].
 * Odd tap count M guarantees integer group delay (M-1)/2 samples.
 */
export function designFirFilter(
  kind: FilterKind,
  sampleRate: number,
  cutoffLowHz: number,
  cutoffHighHz = 0,
  numTaps = 101
): Float64Array {
  const m = numTaps % 2 === 0 ? numTaps + 1 : numTaps;
  const h = new Float64Array(m);
  const center = (m - 1) / 2;

  const fc1 = Math.max(1e-4, Math.min(0.499, cutoffLowHz / sampleRate));
  const fc2 = Math.max(1e-4, Math.min(0.499, cutoffHighHz / sampleRate));

  const sinc = (x: number) => (Math.abs(x) < 1e-9 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));

  for (let n = 0; n < m; n++) {
    const k = n - center;
    const win = 0.54 - 0.46 * Math.cos((2 * Math.PI * n) / (m - 1));
    let val = 0;
    if (kind === 'lowpass') {
      val = 2 * fc1 * sinc(2 * fc1 * k);
    } else if (kind === 'highpass') {
      val = (k === 0 ? 1 : 0) - 2 * fc1 * sinc(2 * fc1 * k);
    } else {
      const fLow = Math.min(fc1, fc2);
      const fHigh = Math.max(fc1, fc2);
      val = 2 * fHigh * sinc(2 * fHigh * k) - 2 * fLow * sinc(2 * fLow * k);
    }
    h[n] = val * win;
  }

  // Normalize passband gain
  if (kind === 'lowpass') {
    let sum = 0;
    for (let i = 0; i < m; i++) sum += h[i];
    if (Math.abs(sum) > 1e-12) for (let i = 0; i < m; i++) h[i] /= sum;
  } else if (kind === 'bandpass') {
    const fMid = 0.5 * (Math.min(fc1, fc2) + Math.max(fc1, fc2));
    let re = 0;
    let im = 0;
    for (let i = 0; i < m; i++) {
      const ang = -2 * Math.PI * fMid * i;
      re += h[i] * Math.cos(ang);
      im += h[i] * Math.sin(ang);
    }
    const mag = Math.hypot(re, im);
    if (mag > 1e-12) for (let i = 0; i < m; i++) h[i] /= mag;
  }

  return h;
}

/**
 * Causal time-domain linear convolution y[n] = (x * h)[n],
 * returning exact length x.length (with optional group-delay compensation).
 */
export function convolveLinear(
  x: Float64Array,
  h: Float64Array,
  compensateDelay = true
): { output: Float64Array; fullOutput: Float64Array; delaySamples: number } {
  const nx = x.length;
  const nh = h.length;
  const fullLen = nx + nh - 1;
  const fullOutput = new Float64Array(fullLen);

  for (let n = 0; n < nx; n++) {
    const xn = x[n];
    if (xn === 0) continue;
    for (let k = 0; k < nh; k++) {
      fullOutput[n + k] += xn * h[k];
    }
  }

  const delaySamples = Math.floor((nh - 1) / 2);
  const output = new Float64Array(nx);
  const startOffset = compensateDelay ? delaySamples : 0;
  for (let i = 0; i < nx; i++) {
    const idx = i + startOffset;
    output[i] = idx < fullLen ? fullOutput[idx] : 0;
  }

  return { output, fullOutput, delaySamples };
}

/**
 * Applies an arbitrary complex frequency response H(f) to a signal of any length N.
 * Uses exact N-pt FFT up to 32,768 samples and radix-2 Overlap-Save (16,384-pt, 50% overlap) for long recordings.
 */
export function applyComplexFreqTransfer(
  samples: Float64Array,
  sampleRate: number,
  evalH: (signedFreqHz: number, absFreqHz: number, df: number) => { re: number; im: number }
): Float64Array {
  const n = samples.length;
  if (n === 0) return new Float64Array(0);

  if (n <= 32768) {
    // Use smooth mirror-tapered Radix-2 padding when endpoints jump OR for large non-power-of-2 arrays
    // (eliminates Bluestein 65536 overhead ~6x faster while suppressing edge Gibbs ringing)
    const isPow2 = (n & (n - 1)) === 0;
    const endJump = Math.abs(samples[0] - samples[n - 1]);
    let maxA = 0;
    for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 64))) {
      const a = Math.abs(samples[i]);
      if (a > maxA) maxA = a;
    }
    const edgeStep0 = n > 1 ? Math.abs(samples[1] - samples[0]) : 0;
    const edgeStepN = n > 1 ? Math.abs(samples[n - 1] - samples[n - 2]) : 0;
    const isBasebandStepJump =
      endJump > 0.12 * Math.max(1e-6, maxA) && Math.max(edgeStep0, edgeStepN) < 0.15 * Math.max(1e-6, maxA);
    if (isBasebandStepJump || (!isPow2 && n > 8192)) {
      const pad = Math.min(1024, Math.max(128, Math.floor(n / 8)));
      let fftLen = 1;
      while (fftLen < n + 2 * pad) fftLen *= 2;
      let sum = 0;
      for (let i = 0; i < n; i++) sum += samples[i];
      const dc = sum / n;
      const padded = new Float64Array(fftLen);
      padded.fill(dc);
      padded.set(samples, pad);
      // Smooth even mirror reflection tapered to DC eliminates endpoint step discontinuities
      for (let p = 1; p <= pad; p++) {
        const taper = 0.5 * (1 + Math.cos((Math.PI * p) / pad));
        const lIdx = Math.min(n - 1, p);
        const rIdx = Math.max(0, n - 1 - p);
        padded[pad - p] = dc + (samples[lIdx] - dc) * taper;
        if (pad + n - 1 + p < fftLen) {
          padded[pad + n - 1 + p] = dc + (samples[rIdx] - dc) * taper;
        }
      }
      const { re, im } = fft(padded);
      const df = sampleRate / fftLen;
      const half = fftLen / 2;
      for (let k = 0; k < fftLen; k++) {
        const signedK = k <= half ? k : k - fftLen;
        const f = signedK * df;
        const h = evalH(f, Math.abs(f), df);
        const r = re[k];
        const i = im[k];
        re[k] = r * h.re - i * h.im;
        im[k] = r * h.im + i * h.re;
      }
      return ifft(re, im).re.slice(pad, pad + n);
    }

    const { re, im } = fft(samples);
    const df = sampleRate / n;
    const half = Math.floor(n / 2);
    for (let k = 0; k < n; k++) {
      const signedK = k <= half ? k : k - n;
      const f = signedK * df;
      const h = evalH(f, Math.abs(f), df);
      const r = re[k];
      const i = im[k];
      re[k] = r * h.re - i * h.im;
      im[k] = r * h.im + i * h.re;
    }
    return ifft(re, im).re;
  }

  // Overlap-Save with 16384-pt Radix-2 FFT (4096 left pad + 8192 valid hop + 4096 right pad)
  const fftSize = 16384;
  const pad = 4096;
  const hop = 8192;
  const df = sampleRate / fftSize;
  const hRe = new Float64Array(fftSize);
  const hIm = new Float64Array(fftSize);
  const half = fftSize / 2;
  for (let k = 0; k < fftSize; k++) {
    const signedK = k <= half ? k : k - fftSize;
    const f = signedK * df;
    const h = evalH(f, Math.abs(f), df);
    hRe[k] = h.re;
    hIm[k] = h.im;
  }

  const out = new Float64Array(n);
  const blockBuf = new Float64Array(fftSize);
  for (let start = 0; start < n; start += hop) {
    blockBuf.fill(0);
    const srcFrom = start - pad;
    const copyStart = Math.max(0, srcFrom);
    const copyEnd = Math.min(n, srcFrom + fftSize);
    for (let idx = copyStart; idx < copyEnd; idx++) {
      blockBuf[idx - srcFrom] = samples[idx];
    }

    const { re, im } = fft(blockBuf);
    for (let k = 0; k < fftSize; k++) {
      const r = re[k];
      const i = im[k];
      const hr = hRe[k];
      const hi = hIm[k];
      re[k] = r * hr - i * hi;
      im[k] = r * hi + i * hr;
    }
    const timeSeg = ifft(re, im).re;
    const validCount = Math.min(hop, n - start);
    for (let j = 0; j < validCount; j++) {
      out[start + j] = timeSeg[pad + j];
    }
  }

  return out;
}

/**
 * Fast frequency-domain ideal/smooth filtering (zero-phase) preserving exact length N.
 * Uses smooth raised-cosine transition if transitionHz > 0 to avoid ringing.
 */
export function applyFreqFilter(
  samples: Float64Array,
  sampleRate: number,
  options: {
    type: 'lowpass' | 'bandpass' | 'highpass' | 'vsb';
    fLow?: number;
    fHigh?: number;
    fc?: number;
    vestigeHz?: number;
    sideband?: 'usb' | 'lsb';
    transitionHz?: number;
  }
): Float64Array {
  const n = samples.length;
  if (n === 0) return new Float64Array(0);

  return applyComplexFreqTransfer(samples, sampleRate, (_f, absF, df) => {
    const trans = Math.max(df, options.transitionHz ?? df * 2);

    const smoothStep = (freq: number, edge: number, rising: boolean): number => {
      const halfT = trans * 0.5;
      if (rising) {
        if (freq <= edge - halfT) return 0;
        if (freq >= edge + halfT) return 1;
        return 0.5 * (1 - Math.cos((Math.PI * (freq - (edge - halfT))) / trans));
      } else {
        if (freq <= edge - halfT) return 1;
        if (freq >= edge + halfT) return 0;
        return 0.5 * (1 + Math.cos((Math.PI * (freq - (edge - halfT))) / trans));
      }
    };

    let gain = 1;
    if (options.type === 'lowpass') {
      const fCut = options.fHigh ?? options.fLow ?? sampleRate * 0.25;
      gain = smoothStep(absF, fCut, false);
    } else if (options.type === 'highpass') {
      const fCut = options.fLow ?? 100;
      gain = smoothStep(absF, fCut, true);
    } else if (options.type === 'bandpass') {
      const f1 = options.fLow ?? 0;
      const f2 = options.fHigh ?? sampleRate * 0.4;
      gain = smoothStep(absF, f1, true) * smoothStep(absF, f2, false);
    } else if (options.type === 'vsb') {
      const fc = options.fc ?? 1000;
      const fv = Math.max(df, options.vestigeHz ?? 150);
      const sb = options.sideband ?? 'usb';
      const offset = sb === 'usb' ? absF - fc : fc - absF;
      if (offset <= -fv) {
        gain = 0;
      } else if (offset >= fv) {
        const maxSide = options.fHigh ?? fc * 0.8;
        gain = offset <= maxSide ? 1 : smoothStep(offset, maxSide, false);
      } else {
        gain = 0.5 + 0.5 * Math.sin((Math.PI * offset) / (2 * fv));
      }
    }

    return { re: gain, im: 0 };
  });
}

export interface FrequencyResponseResult {
  frequencies: Float64Array;
  magnitude: Float64Array;
  magnitudeDb: Float64Array;
  phaseRad: Float64Array;
  groupDelaySec: Float64Array;
}

/**
 * Computes H(f), |H(f)|, angle(H(f)), and Group Delay tau_g(f) = -d(phi)/d(omega)
 * for any impulse response h[n].
 */
export function computeFilterResponse(
  h: Float64Array,
  sampleRate: number,
  numBins = 512
): FrequencyResponseResult {
  const nFreq = numBins;
  const frequencies = new Float64Array(nFreq);
  const magnitude = new Float64Array(nFreq);
  const magnitudeDb = new Float64Array(nFreq);
  const phaseRad = new Float64Array(nFreq);
  const groupDelaySec = new Float64Array(nFreq);

  for (let k = 0; k < nFreq; k++) {
    const f = (k / (nFreq - 1)) * (sampleRate / 2);
    frequencies[k] = f;
    const omega = (2 * Math.PI * f) / sampleRate;
    let re = 0;
    let im = 0;
    for (let n = 0; n < h.length; n++) {
      re += h[n] * Math.cos(omega * n);
      im -= h[n] * Math.sin(omega * n);
    }
    const mag = Math.hypot(re, im);
    magnitude[k] = mag;
    magnitudeDb[k] = 20 * Math.log10(Math.max(mag, 1e-8));
    phaseRad[k] = Math.atan2(im, re);
  }

  // Unwrap phase and differentiate for group delay
  const unwrapped = new Float64Array(nFreq);
  unwrapped[0] = phaseRad[0];
  for (let k = 1; k < nFreq; k++) {
    let diff = phaseRad[k] - phaseRad[k - 1];
    while (diff > Math.PI) diff -= 2 * Math.PI;
    while (diff < -Math.PI) diff += 2 * Math.PI;
    unwrapped[k] = unwrapped[k - 1] + diff;
  }

  const df = sampleRate / 2 / (nFreq - 1);
  const dOmega = 2 * Math.PI * df;
  for (let k = 1; k < nFreq - 1; k++) {
    groupDelaySec[k] = -0.5 * (unwrapped[k + 1] - unwrapped[k - 1]) / dOmega;
  }
  groupDelaySec[0] = groupDelaySec[1] ?? 0;
  groupDelaySec[nFreq - 1] = groupDelaySec[nFreq - 2] ?? 0;

  return { frequencies, magnitude, magnitudeDb, phaseRad: unwrapped, groupDelaySec };
}

/**
 * First-order pre-emphasis / de-emphasis filter in frequency domain for clean zero-aliasing accuracy.
 * Pre-emphasis: H(f) = 1 + j * 2*pi*f * tau
 * De-emphasis: H(f) = 1 / (1 + j * 2*pi*f * tau)
 */
export function applyEmphasisFilter(
  samples: Float64Array,
  sampleRate: number,
  tauSeconds: number,
  mode: 'pre' | 'de'
): Float64Array {
  const n = samples.length;
  if (n === 0 || tauSeconds <= 0) return new Float64Array(samples);
  return applyComplexFreqTransfer(samples, sampleRate, (f) => {
    const wTau = 2 * Math.PI * f * tauSeconds;
    if (mode === 'pre') {
      return { re: 1, im: wTau };
    }
    const denom = 1 + wTau * wTau;
    return { re: 1 / denom, im: -wTau / denom };
  });
}
