import { ChannelConfig } from '../types/sim';
import { createGaussianRng } from './channelNoise';
import { computeHilbert } from './hilbert';

/**
 * Applies transmitter RF imperfections in order:
 * 1. Carrier frequency error (txFreqErrorHz) via analytic signal rotation
 * 2. Oscillator phase noise (txPhaseNoiseStdRad) via seeded Wiener random walk
 * 3. Carrier leakage (txCarrierLeakagePct % of Ac)
 * 4. Power-amplifier cubic nonlinearity y = x + a3 * x^3 (txPaCubicCoeff)
 *
 * Returns the input array unchanged (same values) when all four impairments are 0.
 * I/Q imbalance (txIqGainErrPct / txIqPhaseErrDeg) is applied inside modulateAm for SSB phasing/Weaver.
 */
export function applyTxImpairments(
  signal: Float64Array,
  fs: number,
  cfg: ChannelConfig,
  ctx: { carrierHz: number; carrierAmplitude: number; carrierPhaseDeg: number }
): Float64Array {
  const a3 = cfg.txPaCubicCoeff ?? 0;
  const leakPct = cfg.txCarrierLeakagePct ?? 0;
  const freqErrHz = cfg.txFreqErrorHz ?? 0;
  const pnStd = cfg.txPhaseNoiseStdRad ?? 0;

  if (a3 === 0 && leakPct === 0 && freqErrHz === 0 && pnStd === 0) {
    return signal;
  }

  const n = signal.length;
  const dt = 1 / fs;
  let out: Float64Array = new Float64Array(signal);

  // 1 & 2. Frequency error and Wiener oscillator phase noise via analytic signal
  if (freqErrHz !== 0 || pnStd !== 0) {
    const hil = computeHilbert(out, fs);
    const pnRng = pnStd > 0 ? createGaussianRng((cfg.noiseSeed ?? 4217) + 101) : null;
    let theta = 0;
    const rotated = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      if (pnRng) theta += pnStd * pnRng();
      const ang = 2 * Math.PI * freqErrHz * (i * dt) + theta;
      const c = Math.cos(ang);
      const s = Math.sin(ang);
      rotated[i] = hil.real[i] * c - hil.hilbert[i] * s;
    }
    out = rotated;
  }

  // 3. Carrier leakage added at f_c with carrier phase phi_c
  if (leakPct !== 0) {
    const leakAmp = (leakPct / 100) * ctx.carrierAmplitude;
    const phi0 = (ctx.carrierPhaseDeg * Math.PI) / 180;
    for (let i = 0; i < n; i++) {
      out[i] += leakAmp * Math.cos(2 * Math.PI * ctx.carrierHz * (i * dt) + phi0);
    }
  }

  // 4. PA cubic nonlinearity y = x + a3 * x^3 applied last to whole signal (including leakage)
  if (a3 !== 0) {
    for (let i = 0; i < n; i++) {
      const x = out[i];
      out[i] = x + a3 * x * x * x;
    }
  }

  return out;
}
