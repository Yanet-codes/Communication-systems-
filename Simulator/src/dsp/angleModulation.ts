import { AngleConfig } from '../types/sim';
import { applyComplexFreqTransfer, applyEmphasisFilter, applyFreqFilter } from './filters';
import { computeHilbert } from './hilbert';
import { computeSignalMetrics } from './signalGen';

export interface AngleModulationOutput {
  normalizedMessage: Float64Array;
  messageScalePeak: number;
  carrier: Float64Array;
  modulated: Float64Array;
  instPhaseRad: Float64Array;
  instFreqHz: Float64Array;
  modulationIndexBeta: number;
  carsonBandwidthHz: number;
  narrowbandVsWideband: 'Narrowband (β < 0.3)' | 'Intermediate (0.3 ≤ β < 1)' | 'Wideband (β ≥ 1)';
  besselSidebands: Array<{ order: number; freqOffsetHz: number; besselJn: number; amplitude: number }>;
  totalPower: number;
  notes: string;
  armstrongNbSignal?: Float64Array;
  armstrongNbBeta?: number;
  armstrongF1Hz?: number;
  armstrongAfterMultiplier?: Float64Array;
}

export interface AngleDemodulationOutput {
  stage1: Float64Array; // e.g., hard-limited signal, or quadrature shifted, or PLL VCO error
  stage2: Float64Array; // e.g., differentiated/envelope, or mixer output, or PLL phase error
  recovered: Float64Array;
  pllLockError?: Float64Array;
  pllLocked?: boolean;
  outputSnrNote: string;
}

/**
 * Bessel function of the first kind J_n(x) using power series for J_0, J_1 and stable upward/Miller recurrence.
 */
export function besselJ(n: number, x: number): number {
  const absN = Math.abs(Math.round(n));
  const ax = Math.abs(x);
  if (ax < 1e-12) return absN === 0 ? 1 : 0;

  // Power series converges rapidly for moderate x (x <= 30)
  let sum = 0;
  let term = Math.pow(ax / 2, absN) / factorial(absN);
  for (let k = 0; k < 45; k++) {
    sum += (k % 2 === 0 ? 1 : -1) * term;
    const nextTerm = (term * (ax * ax * 0.25)) / ((k + 1) * (k + absN + 1));
    if (Math.abs(nextTerm) < 1e-15 * Math.max(1, Math.abs(sum))) break;
    term = nextTerm;
  }

  const sign = n < 0 && absN % 2 === 1 ? -1 : 1;
  return sign * sum;
}

function factorial(k: number): number {
  let res = 1;
  for (let i = 2; i <= k; i++) res *= i;
  return res;
}

/**
 * Generates FM (Direct VCO or Armstrong Indirect) or PM signals for arbitrary message inputs.
 */
export function modulateAngle(
  message: Float64Array,
  sampleRate: number,
  cfg: AngleConfig,
  messageBandwidthHz: number
): AngleModulationOutput {
  const n = message.length;
  const dt = 1 / sampleRate;
  const fc = cfg.carrierFrequency;
  const Ac = cfg.carrierAmplitude;
  const phi0 = (cfg.carrierPhaseDeg * Math.PI) / 180;

  // Optional Pre-emphasis before FM/PM
  const procMessage = cfg.preEmphasisEnabled
    ? applyEmphasisFilter(message, sampleRate, cfg.preEmphasisTauUs * 1e-6, 'pre')
    : message;

  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(procMessage[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scalePeak = maxAbs > 1e-12 ? maxAbs : 1;
  const mNorm = new Float64Array(n);
  for (let i = 0; i < n; i++) mNorm[i] = procMessage[i] / scalePeak;

  const carrier = new Float64Array(n);
  const modulated = new Float64Array(n);
  const instPhaseRad = new Float64Array(n);
  const instFreqHz = new Float64Array(n);

  const msgBw = Math.max(1, messageBandwidthHz);

  if (cfg.scheme === 'fm') {
    const deltaF = cfg.freqDeviationHz;
    // Trapezoidal integration of m_n(t)
    let phaseDev = 0;
    const maxIntegralStep = 2 * Math.PI * deltaF * dt;

    let armstrongNbSignal: Float64Array | undefined;
    let armstrongNbBeta: number | undefined;
    let armstrongF1Hz: number | undefined;
    let armstrongAfterMultiplier: Float64Array | undefined;

    if (cfg.fmGenMethod === 'armstrong-indirect') {
      // Real Armstrong indirect FM chain:
      // 1) Generate NBFM at reduced carrier f1 = fc / N and deviation Δf1 = Δf / N:
      //    s_nb(t) = Ac * [cos(θ1) - nbPhase(t) * sin(θ1)]
      // 2) Frequency-multiply ×N and zonal-bandpass filter around fc = N * f1.
      const mult = Math.max(1, Math.round(cfg.armstrongMultiplier));
      const f1 = fc / mult;
      const kfNb = deltaF / mult;
      armstrongF1Hz = f1;
      armstrongNbBeta = kfNb / msgBw;
      armstrongNbSignal = new Float64Array(n);
      const nbStep = 2 * Math.PI * kfNb * dt;
      let nbPhase = 0;

      if (mult === 1) {
        for (let i = 0; i < n; i++) {
          const t = i * dt;
          const mPrev = i > 0 ? mNorm[i - 1] : mNorm[0];
          if (i > 0) nbPhase += 0.5 * (mPrev + mNorm[i]) * nbStep;
          const th1 = 2 * Math.PI * f1 * t + phi0;
          const sNb = Ac * (Math.cos(th1) - nbPhase * Math.sin(th1));
          armstrongNbSignal[i] = sNb;
          carrier[i] = Ac * Math.cos(2 * Math.PI * fc * t + phi0);
          modulated[i] = sNb;
          instPhaseRad[i] = Math.atan(nbPhase);
          instFreqHz[i] = fc + (kfNb * mNorm[i]) / (1 + nbPhase * nbPhase);
        }
        armstrongAfterMultiplier = new Float64Array(armstrongNbSignal);
      } else {
        const afterMult = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          const t = i * dt;
          const mPrev = i > 0 ? mNorm[i - 1] : mNorm[0];
          if (i > 0) nbPhase += 0.5 * (mPrev + mNorm[i]) * nbStep;
          const th1 = 2 * Math.PI * f1 * t + phi0 / mult;
          armstrongNbSignal[i] = Ac * (Math.cos(th1) - nbPhase * Math.sin(th1));
          const totalPhase = 2 * Math.PI * (mult * f1) * t + mult * nbPhase + phi0;
          carrier[i] = Ac * Math.cos(2 * Math.PI * fc * t + phi0);
          afterMult[i] = Ac * Math.cos(totalPhase);
          instPhaseRad[i] = mult * nbPhase;
          instFreqHz[i] = fc + deltaF * mNorm[i];
        }
        armstrongAfterMultiplier = afterMult;
        const zonalHalf = Math.max(msgBw * 2.5, deltaF + msgBw * 3.0);
        const filtered = applyFreqFilter(afterMult, sampleRate, {
          type: 'bandpass',
          fLow: Math.max(5, fc - zonalHalf),
          fHigh: Math.min(sampleRate * 0.48, fc + zonalHalf),
          transitionHz: Math.max(5, msgBw * 0.25),
        });
        modulated.set(filtered);
      }
    } else {
      for (let i = 0; i < n; i++) {
        const t = i * dt;
        const mPrev = i > 0 ? mNorm[i - 1] : mNorm[0];
        if (i > 0) phaseDev += 0.5 * (mPrev + mNorm[i]) * maxIntegralStep;
        const totalPhase = 2 * Math.PI * fc * t + phaseDev + phi0;
        carrier[i] = Ac * Math.cos(2 * Math.PI * fc * t + phi0);
        modulated[i] = Ac * Math.cos(totalPhase);
        instPhaseRad[i] = phaseDev;
        instFreqHz[i] = fc + deltaF * mNorm[i];
      }
    }

    const beta = deltaF / msgBw;
    const carsonBandwidthHz = 2 * (deltaF + msgBw);
    const besselSidebands = [];
    const maxOrder = Math.min(12, Math.max(4, Math.ceil(beta + 3)));
    for (let k = 0; k <= maxOrder; k++) {
      const jn = besselJ(k, beta);
      besselSidebands.push({
        order: k,
        freqOffsetHz: k * msgBw,
        besselJn: jn,
        amplitude: Ac * Math.abs(jn),
      });
    }

    const nbWb =
      beta < 0.3
        ? 'Narrowband (β < 0.3)'
        : beta < 1
          ? 'Intermediate (0.3 ≤ β < 1)'
          : 'Wideband (β ≥ 1)';

    return {
      normalizedMessage: mNorm,
      messageScalePeak: scalePeak,
      carrier,
      modulated,
      instPhaseRad,
      instFreqHz,
      modulationIndexBeta: beta,
      carsonBandwidthHz,
      narrowbandVsWideband: nbWb,
      besselSidebands,
      totalPower: computeSignalMetrics(modulated, sampleRate).averagePower,
      notes: `FM (${cfg.fmGenMethod === 'armstrong-indirect' ? `Armstrong ×${cfg.armstrongMultiplier}, f₁ = ${(armstrongF1Hz ?? fc).toFixed(1)} Hz, β_NB = ${(armstrongNbBeta ?? beta).toFixed(2)}` : 'Direct VCO'}): Instantaneous phase is proportional to ∫m(t)dt; Δf = ${deltaF.toFixed(1)} Hz, β = ${beta.toFixed(2)}.`,
      ...(armstrongNbSignal
        ? { armstrongNbSignal, armstrongNbBeta, armstrongF1Hz, armstrongAfterMultiplier }
        : {}),
    };
  } else {
    // Phase Modulation: s(t) = Ac cos(2*pi*fc*t + kp * m_n(t) + phi0)
    const kp = cfg.phaseDeviationRad;
    for (let i = 0; i < n; i++) {
      const t = i * dt;
      const pDev = kp * mNorm[i];
      carrier[i] = Ac * Math.cos(2 * Math.PI * fc * t + phi0);
      modulated[i] = Ac * Math.cos(2 * Math.PI * fc * t + pDev + phi0);
      instPhaseRad[i] = pDev;
    }

    // Instantaneous frequency for PM = fc + (kp / 2pi) * dm/dt
    for (let i = 0; i < n; i++) {
      const dm =
        i === 0
          ? (mNorm[1] - mNorm[0]) / dt
          : i === n - 1
            ? (mNorm[n - 1] - mNorm[n - 2]) / dt
            : (mNorm[i + 1] - mNorm[i - 1]) / (2 * dt);
      instFreqHz[i] = fc + (kp / (2 * Math.PI)) * dm;
    }

    const beta = kp;
    const estDeltaF = kp * msgBw;
    const carsonBandwidthHz = 2 * (estDeltaF + msgBw);
    const besselSidebands = [];
    const maxOrder = Math.min(12, Math.max(4, Math.ceil(beta + 3)));
    for (let k = 0; k <= maxOrder; k++) {
      const jn = besselJ(k, beta);
      besselSidebands.push({
        order: k,
        freqOffsetHz: k * msgBw,
        besselJn: jn,
        amplitude: Ac * Math.abs(jn),
      });
    }

    const nbWb =
      beta < 0.3
        ? 'Narrowband (β < 0.3)'
        : beta < 1
          ? 'Intermediate (0.3 ≤ β < 1)'
          : 'Wideband (β ≥ 1)';

    return {
      normalizedMessage: mNorm,
      messageScalePeak: scalePeak,
      carrier,
      modulated,
      instPhaseRad,
      instFreqHz,
      modulationIndexBeta: beta,
      carsonBandwidthHz,
      narrowbandVsWideband: nbWb,
      besselSidebands,
      totalPower: computeSignalMetrics(modulated, sampleRate).averagePower,
      notes: `PM: Instantaneous phase Δθ(t) = k_p·m_n(t) (β = Δθ_max = ${beta.toFixed(2)} rad); instantaneous frequency depends on dm(t)/dt.`,
    };
  }
}

/**
 * Demodulates FM or PM using selected architecture:
 * - math-diff: Analytic signal instantaneous frequency / phase
 * - limiter-disc: Hard-limiter -> differentiator -> envelope detector
 * - quadrature: 90° phase-shifted delay multiplier + LPF
 * - pll: Operational discrete-time Phase-Locked Loop (PD + PI Loop Filter + NCO)
 */
export function demodulateAngle(
  rxSignal: Float64Array,
  sampleRate: number,
  cfg: AngleConfig,
  messageBandwidthHz: number,
  scalePeak: number
): AngleDemodulationOutput {
  const n = rxSignal.length;
  const dt = 1 / sampleRate;
  const fc = cfg.carrierFrequency;
  const msgBw = Math.max(5, messageBandwidthHz);

  // Bandpass filter around carrier (Carson BW) before demodulation to remove out-of-band noise
  const carsonHalf =
    cfg.scheme === 'fm'
      ? Math.max(msgBw * 1.5, cfg.freqDeviationHz + msgBw * 1.2)
      : Math.max(msgBw * 1.5, cfg.phaseDeviationRad * msgBw + msgBw * 1.2);
  const bpLow = Math.max(5, fc - carsonHalf);
  const bpHigh = Math.min(sampleRate * 0.48, fc + carsonHalf);
  const bpRx = applyFreqFilter(rxSignal, sampleRate, {
    type: 'bandpass',
    fLow: bpLow,
    fHigh: bpHigh,
    transitionHz: Math.max(5, carsonHalf * 0.12),
  });

  let stage1: Float64Array = new Float64Array(n);
  let stage2: Float64Array = new Float64Array(n);
  let recoveredRaw = new Float64Array(n);
  let pllLockError: Float64Array | undefined;
  let pllLocked: boolean | undefined;

  if (cfg.demodMethod === 'math-diff') {
    const hil = computeHilbert(bpRx, sampleRate);
    stage1 = hil.instPhaseRad;
    stage2 = hil.instFreqHz;

    if (cfg.scheme === 'fm') {
      const df = Math.max(1e-6, cfg.freqDeviationHz);
      for (let i = 0; i < n; i++) {
        recoveredRaw[i] = (hil.instFreqHz[i] - fc) / df;
      }
    } else {
      const kp = Math.max(1e-6, cfg.phaseDeviationRad);
      const phi0 = (cfg.carrierPhaseDeg * Math.PI) / 180;
      // Subtract carrier ramp 2*pi*fc*t + phi0 and unwrap only integer 2*pi multiples (preserves DC!)
      const phaseDev = new Float64Array(n);
      let minP = Infinity;
      let maxP = -Infinity;
      for (let i = 0; i < n; i++) {
        phaseDev[i] = hil.instPhaseRad[i] - 2 * Math.PI * fc * (i * dt) - phi0;
        if (phaseDev[i] < minP) minP = phaseDev[i];
        if (phaseDev[i] > maxP) maxP = phaseDev[i];
      }
      const wrapShift = Math.round((0.5 * (minP + maxP)) / (2 * Math.PI)) * 2 * Math.PI;
      for (let i = 0; i < n; i++) {
        recoveredRaw[i] = (phaseDev[i] - wrapShift) / kp;
      }
    }
  } else if (cfg.demodMethod === 'limiter-disc') {
    // Stage 1: Bandpass-zonal Hard Limiter + BPF (strips AM envelope/noise without odd-harmonic Nyquist aliasing)
    const bpHil = computeHilbert(bpRx, sampleRate);
    const lim = new Float64Array(n);
    const fourOverPi = 4 / Math.PI;
    for (let i = 0; i < n; i++) {
      lim[i] = (fourOverPi * bpRx[i]) / Math.max(1e-6, bpHil.envelope[i]);
    }
    stage1 = applyFreqFilter(lim, sampleRate, {
      type: 'bandpass',
      fLow: bpLow,
      fHigh: bpHigh,
      transitionHz: Math.max(5, carsonHalf * 0.15),
    });

    // Stage 2: Differentiator -> Envelope detector -> Exact discrete-time arcsin FM discriminator
    const diff = new Float64Array(n);
    for (let i = 1; i < n; i++) {
      diff[i] = (stage1[i] - stage1[i - 1]) / dt;
    }
    diff[0] = diff[1] ?? 0;
    const env = computeHilbert(diff, sampleRate).envelope;
    stage2 = env;

    const discPeak = Math.max(1e-6, computeSignalMetrics(stage1, sampleRate).rms * Math.SQRT2);
    const invNorm = 1 / (2 * discPeak * sampleRate);
    const df = Math.max(1e-6, cfg.freqDeviationHz);
    for (let i = 0; i < n; i++) {
      const s = Math.max(-0.999, Math.min(0.999, env[i] * invNorm));
      const fi = (sampleRate / Math.PI) * Math.asin(s);
      recoveredRaw[i] = (fi - fc) / df;
    }

    if (cfg.scheme === 'pm') {
      // Integrate FM discriminator output for PM (skip only boundary finite-diff edge samples for DC estimate)
      const edge = Math.min(3, Math.floor(n * 0.02));
      const i0 = edge;
      const i1 = Math.max(i0 + 1, n - edge);
      let dcPre = 0;
      for (let i = i0; i < i1; i++) dcPre += recoveredRaw[i];
      dcPre /= i1 - i0;
      let acc = 0;
      const ratio = cfg.freqDeviationHz / Math.max(1e-6, cfg.phaseDeviationRad);
      for (let i = 0; i < n; i++) {
        const sample = i < edge ? recoveredRaw[edge] : i >= n - edge ? recoveredRaw[n - edge - 1] : recoveredRaw[i];
        acc += (sample - dcPre) * dt * 2 * Math.PI * ratio;
        recoveredRaw[i] = acc;
      }
      const m = computeSignalMetrics(recoveredRaw, sampleRate).meanDc;
      for (let i = 0; i < n; i++) recoveredRaw[i] -= m;
    }
  } else if (cfg.demodMethod === 'quadrature') {
    // Quadrature Detector: exact frequency-domain delay tau = 1/(4*fc) so phase shift is pi/2 at fc
    // and linear in (f - fc), yielding cos(phi) * sin(phi - dTheta) -> -0.5 * sin(dTheta).
    const tau = 1 / (4 * Math.max(1, fc));
    const quadShift = applyComplexFreqTransfer(bpRx, sampleRate, (f) => {
      const theta = -2 * Math.PI * f * tau;
      return { re: Math.cos(theta), im: Math.sin(theta) };
    });
    stage1 = quadShift;
    const mixer = new Float64Array(n);
    const normPow = Math.max(1e-6, computeSignalMetrics(bpRx, sampleRate).averagePower);
    for (let i = 0; i < n; i++) mixer[i] = (bpRx[i] * quadShift[i]) / normPow;
    stage2 = mixer;

    const scaleQ = -(2 / Math.PI) * (fc / Math.max(1, cfg.freqDeviationHz));
    for (let i = 0; i < n; i++) recoveredRaw[i] = mixer[i] * scaleQ;

    if (cfg.scheme === 'pm') {
      const dcPre = computeSignalMetrics(recoveredRaw, sampleRate).meanDc;
      let acc = 0;
      const ratio = Math.max(1e-6, cfg.freqDeviationHz) / Math.max(1e-6, cfg.phaseDeviationRad);
      for (let i = 0; i < n; i++) {
        acc += (recoveredRaw[i] - dcPre) * dt * 2 * Math.PI * ratio;
        recoveredRaw[i] = acc;
      }
      const m = computeSignalMetrics(recoveredRaw, sampleRate).meanDc;
      for (let i = 0; i < n; i++) recoveredRaw[i] -= m;
    }
  } else {
    // Operational Discrete-Time PLL Demodulator:
    // Analytic Sinusoidal Phase Detector -> PI Loop Filter -> VCO/NCO -> Feedback
    const wn = Math.min(2 * Math.PI * Math.max(20, cfg.pllBandwidthHz), sampleRate * 0.65);
    const zeta = Math.max(0.4, cfg.pllDamping);
    const kp = (2 * zeta * wn) / sampleRate;
    const ki = (wn * wn) / (sampleRate * sampleRate);

    const hilPll = computeHilbert(bpRx, sampleRate);
    const phi0 = (cfg.carrierPhaseDeg * Math.PI) / 180;
    let ncoPhase = phi0;
    let integrator = 0;
    const ncoPhaseTrack = new Float64Array(n);
    pllLockError = new Float64Array(n);

    for (let i = 0; i < n; i++) {
      const t = i * dt;
      const arg = 2 * Math.PI * fc * t + ncoPhase;
      const vcoOut = -Math.sin(arg);
      stage1[i] = vcoOut;

      // Analytic sinusoidal phase detector: sin(theta_in(t) - (2*pi*fc*t + ncoPhase))
      // Preserves true sin(e) capture/cycle-slip physics while avoiding 2*fc Nyquist folding at high fc.
      const env = Math.max(1e-6, hilPll.envelope[i]);
      const ar = bpRx[i] / env;
      const ai = hilPll.hilbert[i] / env;
      const pdErr = ai * Math.cos(arg) - ar * Math.sin(arg);
      stage2[i] = pdErr;
      pllLockError[i] = Math.abs(pdErr);

      // PI loop filter
      integrator += ki * pdErr;
      const loopControl = kp * pdErr + integrator; // proportional to instantaneous freq deviation!
      ncoPhase += loopControl;
      ncoPhaseTrack[i] = ncoPhase;

      // Demodulated FM output = VCO frequency control signal scaled to Delta f
      const instFreqDevHz = (loopControl * sampleRate) / (2 * Math.PI);
      recoveredRaw[i] = instFreqDevHz / Math.max(1e-6, cfg.freqDeviationHz);
    }

    if (cfg.scheme === 'pm') {
      // For PM, VCO phase ncoPhase tracks phi0 + kp*m(t); strip only phi0 and integer 2*pi wraps to preserve DC!
      let minP = Infinity;
      let maxP = -Infinity;
      for (let i = 0; i < n; i++) {
        const d = ncoPhaseTrack[i] - phi0;
        if (d < minP) minP = d;
        if (d > maxP) maxP = d;
      }
      const wrapShift = Math.round((0.5 * (minP + maxP)) / (2 * Math.PI)) * 2 * Math.PI;
      const kpPm = Math.max(1e-6, cfg.phaseDeviationRad);
      for (let i = 0; i < n; i++) {
        recoveredRaw[i] = (ncoPhaseTrack[i] - phi0 - wrapShift) / kpPm;
      }
    }

    const tail = Math.floor(n * 0.7);
    let tailErr = 0;
    for (let i = tail; i < n; i++) tailErr += pllLockError[i];
    tailErr /= Math.max(1, n - tail);
    pllLocked = tailErr < 0.45;
  }

  // Baseband post-detection LPF
  const lpfCut = Math.min(sampleRate * 0.45, Math.max(15, msgBw * 1.4));
  let recovered = applyFreqFilter(recoveredRaw, sampleRate, {
    type: 'lowpass',
    fHigh: lpfCut,
    transitionHz: Math.max(5, lpfCut * 0.15),
  });

  // Apply de-emphasis if pre-emphasis was active
  if (cfg.preEmphasisEnabled) {
    recovered = applyEmphasisFilter(recovered, sampleRate, cfg.preEmphasisTauUs * 1e-6, 'de');
  }

  for (let i = 0; i < n; i++) {
    recovered[i] *= scalePeak;
  }

  return {
    stage1,
    stage2,
    recovered,
    pllLockError,
    pllLocked,
    outputSnrNote: cfg.preEmphasisEnabled
      ? `Pre-emphasis & De-emphasis (τ = ${cfg.preEmphasisTauUs} μs) active: suppresses high-frequency triangular FM noise.`
      : 'Standard post-detection baseband filtering active.',
  };
}
