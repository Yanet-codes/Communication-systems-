/**
 * Exact Arbitrary-Length FFT / IFFT Engine (Radix-2 Cooley-Tukey + Bluestein Chirp-Z)
 * Guarantees exact N-point DFT/IDFT without silent truncation or altered sample counts.
 */

export interface ComplexArray {
  re: Float64Array;
  im: Float64Array;
}

export type WindowType = 'rect' | 'hann' | 'hamming' | 'blackman';

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/** In-place Radix-2 Cooley-Tukey FFT on power-of-2 length arrays */
export function radix2Fft(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length;
  if (n <= 1) return;

  // Bit-reversal permutation
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      const ti = im[i];
      re[i] = re[j];
      im[i] = im[j];
      re[j] = tr;
      im[j] = ti;
    }
  }

  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const halfLen = len >> 1;
    const angle = (sign * 2 * Math.PI) / len;
    const wLenRe = Math.cos(angle);
    const wLenIm = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let k = 0; k < halfLen; k++) {
        const uRe = re[i + k];
        const uIm = im[i + k];
        const vRe = re[i + k + halfLen] * wRe - im[i + k + halfLen] * wIm;
        const vIm = re[i + k + halfLen] * wIm + im[i + k + halfLen] * wRe;

        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + halfLen] = uRe - vRe;
        im[i + k + halfLen] = uIm - vIm;

        const nextWRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

/** Exact Bluestein FFT for arbitrary length N */
export function fft(reIn: Float64Array, imIn?: Float64Array, inverse = false): ComplexArray {
  const n = reIn.length;
  if (n === 0) return { re: new Float64Array(0), im: new Float64Array(0) };

  // Fast path if n is power of 2
  if ((n & (n - 1)) === 0) {
    const re = new Float64Array(reIn);
    const im = imIn ? new Float64Array(imIn) : new Float64Array(n);
    radix2Fft(re, im, inverse);
    return { re, im };
  }

  // Bluestein's algorithm for arbitrary N
  const m = nextPow2(2 * n + 1);
  const cosTable = new Float64Array(n);
  const sinTable = new Float64Array(n);
  const sign = inverse ? 1 : -1;

  for (let i = 0; i < n; i++) {
    const angle = (sign * Math.PI * ((i * i) % (2 * n))) / n;
    cosTable[i] = Math.cos(angle);
    sinTable[i] = Math.sin(angle);
  }

  const aRe = new Float64Array(m);
  const aIm = new Float64Array(m);
  const bRe = new Float64Array(m);
  const bIm = new Float64Array(m);

  for (let i = 0; i < n; i++) {
    const xr = reIn[i];
    const xi = imIn ? imIn[i] : 0;
    const cr = cosTable[i];
    const si = sinTable[i];
    aRe[i] = xr * cr - xi * si;
    aIm[i] = xr * si + xi * cr;
  }

  bRe[0] = cosTable[0];
  bIm[0] = -sinTable[0];
  for (let i = 1; i < n; i++) {
    bRe[i] = cosTable[i];
    bIm[i] = -sinTable[i];
    bRe[m - i] = cosTable[i];
    bIm[m - i] = -sinTable[i];
  }

  radix2Fft(aRe, aIm, false);
  radix2Fft(bRe, bIm, false);

  const cRe = new Float64Array(m);
  const cIm = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    cRe[i] = aRe[i] * bRe[i] - aIm[i] * bIm[i];
    cIm[i] = aRe[i] * bIm[i] + aIm[i] * bRe[i];
  }

  radix2Fft(cRe, cIm, true);

  const outRe = new Float64Array(n);
  const outIm = new Float64Array(n);
  const scale = inverse ? 1 / n : 1;
  for (let i = 0; i < n; i++) {
    const cr = cosTable[i];
    const si = sinTable[i];
    outRe[i] = (cRe[i] * cr - cIm[i] * si) * scale;
    outIm[i] = (cRe[i] * si + cIm[i] * cr) * scale;
  }

  return { re: outRe, im: outIm };
}

export function ifft(reIn: Float64Array, imIn: Float64Array): ComplexArray {
  return fft(reIn, imIn, true);
}

export function applyWindow(
  samples: Float64Array,
  windowType: WindowType
): { windowed: Float64Array; coherentGain: number; enbwFactor: number; sumW2: number } {
  const n = samples.length;
  const windowed = new Float64Array(n);
  if (windowType === 'rect' || n <= 1) {
    windowed.set(samples);
    return { windowed, coherentGain: 1, enbwFactor: 1, sumW2: n };
  }

  let sumW = 0;
  let sumW2 = 0;
  for (let i = 0; i < n; i++) {
    let w = 1;
    const x = (2 * Math.PI * i) / (n - 1);
    if (windowType === 'hann') {
      w = 0.5 * (1 - Math.cos(x));
    } else if (windowType === 'hamming') {
      w = 0.54 - 0.46 * Math.cos(x);
    } else if (windowType === 'blackman') {
      w = 0.42 - 0.5 * Math.cos(x) + 0.08 * Math.cos(2 * x);
    }
    windowed[i] = samples[i] * w;
    sumW += w;
    sumW2 += w * w;
  }

  const coherentGain = sumW / n;
  const enbwFactor = (n * sumW2) / (sumW * sumW);
  return { windowed, coherentGain, enbwFactor, sumW2 };
}

export interface SpectrumResult {
  frequencies: Float64Array; // Hz (0 .. fs/2 for single-sided, or -fs/2 .. fs/2 for two-sided)
  magnitude: Float64Array; // Volts (amplitude spectrum)
  magnitudeDb: Float64Array; // dBV
  phaseRad: Float64Array; // radians
  psd: Float64Array; // V^2 / Hz
  psdDb: Float64Array; // dBW/Hz (1 Ohm)
  df: number; // frequency resolution Hz
  dominantPeaks: Array<{ freq: number; mag: number; phaseDeg: number }>;
}

/**
 * Computes spectrum (single-sided or two-sided) over the complete signal without truncating samples.
 * Uses exact N-point FFT up to 65,536 samples and Welch-averaged 16,384-pt radix-2 blocks for longer recordings.
 */
export function computeSpectrum(
  samples: Float64Array,
  sampleRate: number,
  options?: { twoSided?: boolean; window?: WindowType; maxAnalysisSamples?: number }
): SpectrumResult {
  const windowType = options?.window ?? 'rect';
  const twoSided = options?.twoSided ?? false;

  const n = samples.length;
  if (n === 0) {
    return {
      frequencies: new Float64Array(0),
      magnitude: new Float64Array(0),
      magnitudeDb: new Float64Array(0),
      phaseRad: new Float64Array(0),
      psd: new Float64Array(0),
      psdDb: new Float64Array(0),
      df: 0,
      dominantPeaks: [],
    };
  }

  // Long-recording fast full-coverage path (>65536 samples): Welch-averaged 16384-pt Radix-2 blocks across full signal
  if (n > 65536) {
    const segLen = 16384;
    const hop = 8192;
    const starts: number[] = [];
    for (let start = 0; start + segLen <= n; start += hop) {
      starts.push(start);
    }
    if (starts.length === 0) {
      starts.push(0);
    } else if (starts[starts.length - 1] + segLen < n) {
      starts.push(n - segLen);
    }
    const numSegs = starts.length;
    const outLen = twoSided ? segLen : Math.floor(segLen / 2) + 1;
    const frequencies = new Float64Array(outLen);
    const magSqSum = new Float64Array(outLen);
    const psdSum = new Float64Array(outLen);
    const phaseRad = new Float64Array(outLen);
    const df = sampleRate / segLen;
    const midSeg = Math.floor(numSegs / 2);

    for (let s = 0; s < numSegs; s++) {
      const start = starts[s];
      const seg = samples.subarray(start, start + segLen);
      const { windowed, coherentGain, sumW2 } = applyWindow(seg, windowType);
      const { re, im } = fft(windowed);
      const scaleNorm = 1 / (segLen * coherentGain);
      const psdDenom = Math.max(1e-18, sumW2 * sampleRate);

      if (twoSided) {
        const half = Math.floor(segLen / 2);
        for (let idx = 0; idx < segLen; idx++) {
          const k = (idx + half) % segLen;
          if (s === 0) {
            const signedK = k <= half ? k : k - segLen;
            frequencies[idx] = signedK * df;
          }
          const amp = Math.hypot(re[k], im[k]) * scaleNorm;
          magSqSum[idx] += amp * amp;
          psdSum[idx] += (re[k] * re[k] + im[k] * im[k]) / psdDenom;
          if (s === midSeg) phaseRad[idx] = amp > 1e-9 ? Math.atan2(im[k], re[k]) : 0;
        }
      } else {
        for (let k = 0; k < outLen; k++) {
          if (s === 0) frequencies[k] = k * df;
          const isDcOrNyq = k === 0 || k === segLen / 2;
          const factor = isDcOrNyq ? 1 : 2;
          const amp = Math.hypot(re[k], im[k]) * scaleNorm * factor;
          magSqSum[k] += amp * amp;
          psdSum[k] += (factor * (re[k] * re[k] + im[k] * im[k])) / psdDenom;
          if (s === midSeg) phaseRad[k] = amp > 1e-9 ? Math.atan2(im[k], re[k]) : 0;
        }
      }
    }

    const magnitude = new Float64Array(outLen);
    const magnitudeDb = new Float64Array(outLen);
    const psd = new Float64Array(outLen);
    const psdDb = new Float64Array(outLen);
    let maxMag = 0;
    for (let k = 0; k < outLen; k++) {
      magnitude[k] = Math.sqrt(magSqSum[k] / numSegs);
      if (magnitude[k] > maxMag) maxMag = magnitude[k];
      magnitudeDb[k] = 20 * Math.log10(Math.max(magnitude[k], 1e-12));
      psd[k] = psdSum[k] / numSegs;
      psdDb[k] = 10 * Math.log10(Math.max(psd[k], 1e-15));
    }

    const peaks: Array<{ freq: number; mag: number; phaseDeg: number }> = [];
    if (!twoSided) {
      const peakFloor = Math.max(1e-8, maxMag * 1e-3);
      for (let k = 0; k < outLen; k++) {
        const prev = k > 0 ? magnitude[k - 1] : -1;
        const next = k < outLen - 1 ? magnitude[k + 1] : -1;
        if (magnitude[k] >= prev && magnitude[k] >= next && magnitude[k] > peakFloor) {
          peaks.push({
            freq: frequencies[k],
            mag: magnitude[k],
            phaseDeg: (phaseRad[k] * 180) / Math.PI,
          });
        }
      }
      peaks.sort((a, b) => b.mag - a.mag);
    }

    return {
      frequencies,
      magnitude,
      magnitudeDb,
      phaseRad,
      psd,
      psdDb,
      df,
      dominantPeaks: peaks.slice(0, 12),
    };
  }

  const { windowed, coherentGain, sumW2 } = applyWindow(samples, windowType);
  const { re, im } = fft(windowed);
  const df = sampleRate / n;
  const scaleNorm = 1 / (n * coherentGain);
  const psdDenom = Math.max(1e-18, sumW2 * sampleRate);

  if (twoSided) {
    const frequencies = new Float64Array(n);
    const magnitude = new Float64Array(n);
    const magnitudeDb = new Float64Array(n);
    const phaseRad = new Float64Array(n);
    const psd = new Float64Array(n);
    const psdDb = new Float64Array(n);

    const half = Math.floor(n / 2);
    for (let idx = 0; idx < n; idx++) {
      // fftshift index
      const k = (idx + half) % n;
      const signedK = k <= half ? k : k - n;
      frequencies[idx] = signedK * df;
      const amp = Math.hypot(re[k], im[k]) * scaleNorm;
      magnitude[idx] = amp;
      magnitudeDb[idx] = 20 * Math.log10(Math.max(amp, 1e-12));
      phaseRad[idx] = amp > 1e-9 ? Math.atan2(im[k], re[k]) : 0;
      const pVal = (re[k] * re[k] + im[k] * im[k]) / psdDenom;
      psd[idx] = pVal;
      psdDb[idx] = 10 * Math.log10(Math.max(pVal, 1e-15));
    }

    return { frequencies, magnitude, magnitudeDb, phaseRad, psd, psdDb, df, dominantPeaks: [] };
  }

  // Single-sided spectrum [0 .. floor(n/2)]
  const numBins = Math.floor(n / 2) + 1;
  const frequencies = new Float64Array(numBins);
  const magnitude = new Float64Array(numBins);
  const magnitudeDb = new Float64Array(numBins);
  const phaseRad = new Float64Array(numBins);
  const psd = new Float64Array(numBins);
  const psdDb = new Float64Array(numBins);

  let maxMag = 0;
  for (let k = 0; k < numBins; k++) {
    frequencies[k] = k * df;
    const isDcOrNyq = k === 0 || (n % 2 === 0 && k === n / 2);
    const factor = isDcOrNyq ? 1 : 2;
    const amp = Math.hypot(re[k], im[k]) * scaleNorm * factor;
    magnitude[k] = amp;
    if (amp > maxMag) maxMag = amp;
    magnitudeDb[k] = 20 * Math.log10(Math.max(amp, 1e-12));
    phaseRad[k] = amp > 1e-9 ? Math.atan2(im[k], re[k]) : 0;
    const pVal = (factor * (re[k] * re[k] + im[k] * im[k])) / psdDenom;
    psd[k] = pVal;
    psdDb[k] = 10 * Math.log10(Math.max(pVal, 1e-15));
  }

  // Extract top dominant peaks for harmonic & phasor analysis
  const peaks: Array<{ freq: number; mag: number; phaseDeg: number }> = [];
  const peakFloor = Math.max(1e-8, maxMag * 1e-3);
  for (let k = 0; k < numBins; k++) {
    const prev = k > 0 ? magnitude[k - 1] : -1;
    const next = k < numBins - 1 ? magnitude[k + 1] : -1;
    if (magnitude[k] >= prev && magnitude[k] >= next && magnitude[k] > peakFloor) {
      peaks.push({
        freq: frequencies[k],
        mag: magnitude[k],
        phaseDeg: (phaseRad[k] * 180) / Math.PI,
      });
    }
  }
  peaks.sort((a, b) => b.mag - a.mag);

  return {
    frequencies,
    magnitude,
    magnitudeDb,
    phaseRad,
    psd,
    psdDb,
    df,
    dominantPeaks: peaks.slice(0, 12),
  };
}
