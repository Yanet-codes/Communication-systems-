import { SignalConfig, SignalMetrics } from '../types/sim';
import { computeSpectrum } from './fft';
import { applyFreqFilter } from './filters';

/**
 * Safe mathematical expression evaluator for user-defined arbitrary waveforms.
 * Supports t, f, A, pi, sin, cos, tan, abs, exp, sqrt, rect, sinc, step.
 */
export function evaluateArbitraryFormula(
  formula: string,
  t: number,
  f: number,
  A: number
): number {
  const sanitized = formula.trim();
  if (!sanitized) return 0;

  // Allow only safe mathematical identifiers and operators
  const allowedPattern = /^[0-9+\-*/().,\s_a-zA-Z^]+$/;
  if (!allowedPattern.test(sanitized)) return 0;

  const rect = (x: number) => (Math.abs(x) <= 0.5 ? 1 : 0);
  const sinc = (x: number) => (Math.abs(x) < 1e-9 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
  const step = (x: number) => (x >= 0 ? 1 : 0);
  const tri = (x: number) => (Math.abs(x) <= 1 ? 1 - Math.abs(x) : 0);

  try {
    const expr = sanitized.replace(/\^/g, '**');
    const fn = new Function(
      't',
      'f',
      'A',
      'pi',
      'PI',
      'sin',
      'cos',
      'tan',
      'abs',
      'exp',
      'sqrt',
      'sign',
      'rect',
      'sinc',
      'step',
      'tri',
      `"use strict"; return (${expr});`
    );
    const val = fn(
      t,
      f,
      A,
      Math.PI,
      Math.PI,
      Math.sin,
      Math.cos,
      Math.tan,
      Math.abs,
      Math.exp,
      Math.sqrt,
      Math.sign,
      rect,
      sinc,
      step,
      tri
    );
    return Number.isFinite(val) ? val : 0;
  } catch {
    return 0;
  }
}

export function generateSignalSamples(cfg: SignalConfig): Float64Array {
  const n = Math.max(16, Math.min(200000, Math.round(cfg.duration * cfg.sampleRate)));
  const out = new Float64Array(n);
  const dt = 1 / cfg.sampleRate;
  const phi = (cfg.phaseDeg * Math.PI) / 180;
  const f = Math.max(0.1, cfg.frequency);
  const A = cfg.amplitude;
  const dc = cfg.dcOffset;

  if (cfg.waveform === 'arbitrary' && cfg.arbitraryMode === 'samples') {
    const parsed = cfg.arbitrarySamplesText
      .split(/[\s,;]+/)
      .map((v) => parseFloat(v))
      .filter((v) => Number.isFinite(v));
    if (parsed.length > 0) {
      for (let i = 0; i < n; i++) {
        const pos = (i / (n - 1)) * (parsed.length - 1);
        const lo = Math.floor(pos);
        const hi = Math.min(parsed.length - 1, lo + 1);
        const frac = pos - lo;
        out[i] = dc + A * (parsed[lo] * (1 - frac) + parsed[hi] * frac);
      }
      return out;
    }
  }

  for (let i = 0; i < n; i++) {
    const t = i * dt;
    const arg = 2 * Math.PI * f * t + phi;
    const cyc = ((f * t + cfg.phaseDeg / 360) % 1 + 1) % 1; // [0..1)
    let v = 0;

    switch (cfg.waveform) {
      case 'sine':
        v = A * Math.sin(arg);
        break;
      case 'cosine':
        v = A * Math.cos(arg);
        break;
      case 'triangle':
        v = A * (1 - 4 * Math.abs(Math.round(cyc - 0.25) - (cyc - 0.25)));
        // Exact triangle phase-aligned with sin(arg): 0 at 0, +A at 0.25, -A at 0.75
        if (cyc < 0.25) v = A * (4 * cyc);
        else if (cyc < 0.75) v = A * (2 - 4 * cyc);
        else v = A * (4 * cyc - 4);
        break;
      case 'square':
        v = cyc < cfg.dutyCycle ? A : -A;
        break;
      case 'pulseTrain':
        v = cyc < cfg.dutyCycle ? A : 0;
        break;
      case 'rectPulse': {
        const halfW = cfg.pulseWidth * 0.5;
        v = Math.abs(t - cfg.pulseCenter) <= halfW ? A : 0;
        break;
      }
      case 'sawtooth':
        v = A * (2 * cyc - 1);
        break;
      case 'arbitrary': {
        if (cfg.arbitraryMode === 'formula') {
          v = evaluateArbitraryFormula(cfg.arbitraryFormula, t, f, A);
        } else {
          // Drawn control points interpolated over 1 period (or full duration if non-periodic)
          const pts = cfg.arbitraryPoints.length > 1 ? cfg.arbitraryPoints : [0, 1, 0, -1];
          const u = cfg.isPeriodic ? cyc : t / Math.max(cfg.duration, dt);
          const pos = Math.max(0, Math.min(1, u)) * (pts.length - 1);
          const lo = Math.floor(pos);
          const hi = Math.min(pts.length - 1, lo + 1);
          const frac = pos - lo;
          v = A * (pts[lo] * (1 - frac) + pts[hi] * frac);
        }
        break;
      }
    }

    out[i] = v + dc;
  }

  return out;
}

export function computeSignalMetrics(samples: Float64Array, sampleRate: number): SignalMetrics {
  const n = samples.length;
  if (n === 0) {
    return {
      sampleCount: 0,
      sampleRate,
      duration: 0,
      peakPos: 0,
      peakNeg: 0,
      peakAbs: 0,
      peakToPeak: 0,
      meanDc: 0,
      rms: 0,
      acRms: 0,
      averagePower: 0,
      totalEnergy: 0,
      crestFactor: 0,
      bandwidth99: 0,
    };
  }

  let sum = 0;
  let sumSq = 0;
  let peakPos = -Infinity;
  let peakNeg = Infinity;

  for (let i = 0; i < n; i++) {
    const v = samples[i];
    sum += v;
    sumSq += v * v;
    if (v > peakPos) peakPos = v;
    if (v < peakNeg) peakNeg = v;
  }

  const meanDc = sum / n;
  const averagePower = sumSq / n;
  const rms = Math.sqrt(averagePower);
  let acSq = 0;
  for (let i = 0; i < n; i++) {
    const d = samples[i] - meanDc;
    acSq += d * d;
  }
  const acRms = Math.sqrt(acSq / n);
  const peakAbs = Math.max(Math.abs(peakPos), Math.abs(peakNeg));
  const duration = n / sampleRate;
  const totalEnergy = sumSq / sampleRate;
  const crestFactor = rms > 1e-12 ? peakAbs / rms : 0;

  // Estimate 99% AC power bandwidth across complete signal (skip DC bin 0)
  let bandwidth99 = 0;
  const spec = computeSpectrum(samples, sampleRate, { window: 'hann' });
  let totalAcPower = 0;
  for (let k = 1; k < spec.magnitude.length; k++) {
    totalAcPower += spec.magnitude[k] * spec.magnitude[k];
  }
  if (totalAcPower > 1e-18) {
    let cum = 0;
    for (let k = 1; k < spec.magnitude.length; k++) {
      cum += spec.magnitude[k] * spec.magnitude[k];
      if (cum >= 0.99 * totalAcPower) {
        bandwidth99 = spec.frequencies[k];
        break;
      }
    }
  }

  return {
    sampleCount: n,
    sampleRate,
    duration,
    peakPos,
    peakNeg,
    peakAbs,
    peakToPeak: peakPos - peakNeg,
    meanDc,
    rms,
    acRms,
    averagePower,
    totalEnergy,
    crestFactor,
    bandwidth99,
  };
}

/**
 * Resamples audio/signal accurately while preserving exact duration & pitch.
 * Applies a linear-phase anti-alias low-pass filter before downsampling (toRate < fromRate)
 * and uses Hann-windowed sinc interpolation.
 */
export function resampleSignal(
  input: Float64Array,
  fromRate: number,
  toRate: number
): Float64Array {
  if (fromRate === toRate || input.length === 0) return new Float64Array(input);
  const src =
    toRate < fromRate
      ? applyFreqFilter(input, fromRate, {
          type: 'lowpass',
          fHigh: 0.45 * toRate,
          transitionHz: 0.05 * toRate,
        })
      : input;

  const duration = src.length / fromRate;
  const outLen = Math.max(16, Math.round(duration * toRate));
  const out = new Float64Array(outLen);
  const ratio = (src.length - 1) / Math.max(1, outLen - 1);
  const halfTaps = 12;

  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const center = Math.floor(pos);
    let acc = 0;
    let wSum = 0;
    for (let k = center - halfTaps + 1; k <= center + halfTaps; k++) {
      const idx = k < 0 ? 0 : k >= src.length ? src.length - 1 : k;
      const d = pos - k;
      const sincVal = Math.abs(d) < 1e-9 ? 1 : Math.sin(Math.PI * d) / (Math.PI * d);
      const winVal = 0.5 * (1 + Math.cos((Math.PI * d) / halfTaps));
      const w = Math.abs(d) < halfTaps ? sincVal * winVal : 0;
      acc += src[idx] * w;
      wSum += w;
    }
    out[i] = wSum > 1e-12 ? acc / wSum : src[Math.min(src.length - 1, Math.max(0, center))];
  }
  return out;
}

/**
 * Play Float64Array samples through Web Audio API at exact sampleRate (avoiding pitch shift).
 */
export function playAudioSamples(
  samples: Float64Array,
  sampleRate: number,
  onEnded?: () => void
): { stop: () => void } {
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  const safeRate = Math.max(3000, Math.min(192000, sampleRate));

  // If sampleRate < 3000 (e.g. low-frequency demo signal), resample up to 8000 Hz preserving duration
  const playSamples = sampleRate < 3000 ? resampleSignal(samples, sampleRate, 8000) : samples;
  const actualRate = sampleRate < 3000 ? 8000 : safeRate;

  const buffer = ctx.createBuffer(1, playSamples.length, actualRate);
  const ch = buffer.getChannelData(0);

  // Find max to safely normalize only if clipping (>1.0)
  let maxAbs = 0;
  for (let i = 0; i < playSamples.length; i++) {
    const a = Math.abs(playSamples[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs > 0.98 ? 0.9 / maxAbs : 1;
  for (let i = 0; i < playSamples.length; i++) {
    ch[i] = playSamples[i] * scale;
  }

  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(ctx.destination);
  src.onended = () => {
    ctx.close().catch(() => {});
    onEnded?.();
  };
  src.start();

  return {
    stop: () => {
      try {
        src.stop();
      } catch {
        // ignore
      }
      ctx.close().catch(() => {});
      onEnded?.();
    },
  };
}
