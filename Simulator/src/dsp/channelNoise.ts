import { ChannelConfig, FriisStage } from '../types/sim';
import { computeSpectrum } from './fft';
import { applyComplexFreqTransfer, applyFreqFilter } from './filters';
import { computeHilbert } from './hilbert';
import { computeSignalMetrics } from './signalGen';

export const BOLTZMANN_K = 1.380649e-23; // J/K

export interface ChannelOutput {
  output: Float64Array;
  cleanAttenuated: Float64Array; // signal component only (after gain/channel distortion, before additive noise)
  noiseOnly: Float64Array; // additive noise + interference component
  inputPowerW: number;
  outputSignalPowerW: number;
  noisePowerW: number;
  voltageGainLinear: number;
  powerGainLinear: number;
  powerGainDb: number;
  measuredSnrDb: number;
  theoreticalThermalNoiseW: number;
  noiseSpectralDensityWPerHz: number;
}

export interface FriisResult {
  totalNoiseFactor: number;
  totalNoiseFigureDb: number;
  totalGainDb: number;
  totalGainLinear: number;
  equivalentNoiseTempK: number;
  stageContributions: Array<{
    id: string;
    name: string;
    gainLinear: number;
    noiseFactor: number;
    cumulativeGainBefore: number;
    noiseContributionFactor: number;
    percentContribution: number;
  }>;
}

/** Deterministic fast PRNG (Mulberry32) */
export function createSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller standard normal N(0,1) generator */
export function createGaussianRng(seed: number): () => number {
  const rand = createSeededRng(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = rand();
    v = rand();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    spare = mag * Math.sin(2.0 * Math.PI * v);
    return mag * Math.cos(2.0 * Math.PI * v);
  };
}

/** Gaussian Q-function Q(x) = 0.5 * erfc(x / sqrt(2)) using accurate Abramowitz & Stegun approximation */
export function qFunction(x: number): number {
  if (x < 0) return 1 - qFunction(-x);
  const z = x / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const erfcVal =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
    t *
    Math.exp(-z * z);
  return 0.5 * erfcVal;
}

/**
 * Applies full practical RF/baseband channel & receiver impairments cleanly,
 * separating clean signal component from additive noise/interference for exact SNR measurement.
 */
export function applyChannelAndNoise(
  inputSignal: Float64Array,
  sampleRate: number,
  cfg: ChannelConfig
): ChannelOutput {
  const n = inputSignal.length;
  const dt = 1 / sampleRate;
  const inputMetrics = computeSignalMetrics(inputSignal, sampleRate);
  const inputPowerW = inputMetrics.averagePower;

  // Outage mode: zero channel gain
  if (cfg.outage) {
    return {
      output: new Float64Array(n),
      cleanAttenuated: new Float64Array(n),
      noiseOnly: new Float64Array(n),
      inputPowerW,
      outputSignalPowerW: 0,
      noisePowerW: 0,
      voltageGainLinear: 0,
      powerGainLinear: 0,
      powerGainDb: -Infinity,
      measuredSnrDb: -Infinity,
      theoreticalThermalNoiseW: cfg.thermalEnabled ? BOLTZMANN_K * cfg.thermalTempK * cfg.thermalBandwidthHz : 0,
      noiseSpectralDensityWPerHz: 0,
    };
  }

  // 1. Gain & Attenuation (Voltage gain = 10^((gainDb - attenDb)/20))
  const netGainDb = cfg.gainDb - cfg.attenuationDb;
  const voltageGain = Math.pow(10, netGainDb / 20);
  const powerGain = voltageGain * voltageGain;

  let sig: Float64Array = new Float64Array(n);
  for (let i = 0; i < n; i++) sig[i] = inputSignal[i] * voltageGain;

  // 2. Sampling-clock error (subtle time-base stretch/compression)
  if (Math.abs(cfg.clockErrorPpm) > 1) {
    const rateFactor = 1 + cfg.clockErrorPpm * 1e-6;
    const warped = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const pos = i * rateFactor;
      const lo = Math.floor(pos);
      const hi = Math.min(n - 1, lo + 1);
      const frac = pos - lo;
      warped[i] = lo < n ? sig[lo] * (1 - frac) + sig[hi] * frac : 0;
    }
    sig = warped;
  }

  // 3. Propagation Delay (fractional delay via linear interpolation)
  if (cfg.propagationDelayMs > 0) {
    const delaySamples = (cfg.propagationDelayMs * 1e-3) * sampleRate;
    const delayed = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const srcIdx = i - delaySamples;
      if (srcIdx >= 0) {
        const lo = Math.floor(srcIdx);
        const hi = Math.min(n - 1, lo + 1);
        const frac = srcIdx - lo;
        delayed[i] = sig[lo] * (1 - frac) + sig[hi] * frac;
      }
    }
    sig = delayed;
  }

  // 4. Multipath & Frequency-Selective Fading
  if (cfg.multipathEnabled && cfg.multipathTaps.length > 0) {
    const mp = new Float64Array(n);
    // Include direct LOS path (tap 0 = 1.0) plus configured echoes
    for (let i = 0; i < n; i++) mp[i] = sig[i];
    for (const tap of cfg.multipathTaps) {
      const dSamples = Math.max(0, (tap.delayMs * 1e-3) * sampleRate);
      for (let i = 0; i < n; i++) {
        const srcIdx = i - dSamples;
        if (srcIdx >= 0) {
          const lo = Math.floor(srcIdx);
          const hi = Math.min(n - 1, lo + 1);
          const frac = srcIdx - lo;
          mp[i] += tap.gain * (sig[lo] * (1 - frac) + sig[hi] * frac);
        }
      }
    }
    sig = mp;
  }

  // 5. LTI Channel Frequency-Dependent Attenuation & Phase Distortion
  if (cfg.ltiDistortionEnabled) {
    const fCut = Math.max(20, cfg.ltiCutoffHz);
    const disp = cfg.ltiPhaseDistortion;
    sig = applyComplexFreqTransfer(sig, sampleRate, (f) => {
      const absF = Math.abs(f);
      // 1st-order frequency rolloff H(f) = 1 / sqrt(1 + (f/fc)^2)
      const mag = 1 / Math.sqrt(1 + (absF / fCut) ** 2);
      // Nonlinear group-delay phase distortion
      const phaseDist = -Math.atan(f / fCut) - disp * 2.5 * Math.sin((Math.PI * f) / (sampleRate * 0.5));
      return {
        re: mag * Math.cos(phaseDist),
        im: mag * Math.sin(phaseDist),
      };
    });
  }

  // 6. Doppler Frequency Shift (frequency translation of passband signal via analytic signal)
  if (Math.abs(cfg.dopplerShiftHz) > 0.05) {
    const hil = computeHilbert(sig, sampleRate);
    const shifted = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const ang = 2 * Math.PI * cfg.dopplerShiftHz * (i * dt);
      shifted[i] = hil.real[i] * Math.cos(ang) - hil.hilbert[i] * Math.sin(ang);
    }
    sig = shifted;
  }

  // 7. Nonlinear Amplifier Distortion (soft clipping / 3rd-order saturation)
  if (cfg.nonlinearDistortion > 0.01) {
    const drive = 1 + cfg.nonlinearDistortion * 4;
    const sigPeak = Math.max(1e-6, computeSignalMetrics(sig, sampleRate).peakAbs);
    const nl = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const xNorm = (sig[i] / sigPeak) * drive;
      nl[i] = (Math.tanh(xNorm) / Math.tanh(drive)) * sigPeak;
    }
    sig = nl;
  }

  // 8. RX Front-end Filter Bandwidth Mismatch (skipped at default ratio = 1)
  const mismatchRatio = cfg.filterMismatchRatio ?? 1;
  if (Math.abs(mismatchRatio - 1) > 1e-4 && n >= 8) {
    const spec = computeSpectrum(sig, sampleRate, { window: 'hann' });
    let maxP = 0;
    for (let k = 1; k < spec.magnitude.length; k++) {
      const p = spec.magnitude[k] * spec.magnitude[k];
      if (p > maxP) maxP = p;
    }
    if (maxP > 1e-18) {
      const thresh = maxP * 0.01;
      let fMin = Infinity;
      let fMax = 0;
      for (let k = 1; k < spec.frequencies.length; k++) {
        const p = spec.magnitude[k] * spec.magnitude[k];
        if (p >= thresh) {
          const f = spec.frequencies[k];
          if (f < fMin) fMin = f;
          if (f > fMax) fMax = f;
        }
      }
      if (fMax > fMin && Number.isFinite(fMin)) {
        const nomBw = Math.max(40, fMax - fMin);
        const effBw = Math.max(10, nomBw * mismatchRatio);
        const fCenter = 0.5 * (fMin + fMax);
        const isBaseband = fMin <= 0.08 * fMax || fCenter - 0.5 * effBw <= 10;
        if (isBaseband) {
          const fCut = Math.min(sampleRate * 0.48, effBw);
          sig = applyFreqFilter(sig, sampleRate, {
            type: 'lowpass',
            fHigh: fCut,
            transitionHz: Math.max(5, Math.min(fCut * 0.12, 40)),
          });
        } else {
          const fLow = Math.max(5, fCenter - 0.5 * effBw);
          const fHigh = Math.min(sampleRate * 0.48, fCenter + 0.5 * effBw);
          sig = applyFreqFilter(sig, sampleRate, {
            type: 'bandpass',
            fLow,
            fHigh,
            transitionHz: Math.max(5, Math.min(effBw * 0.1, 40)),
          });
        }
      }
    }
  }

  // 9. RX LO Carrier Frequency Offset, Static Phase Offset, and Wiener Phase Noise (skipped when all 0)
  const rxCfoHz = cfg.rxCfoHz ?? 0;
  const rxPhaseOffsetDeg = cfg.rxPhaseOffsetDeg ?? 0;
  const loPhaseNoiseStdRad = cfg.loPhaseNoiseStdRad ?? 0;
  if (Math.abs(rxCfoHz) > 1e-6 || Math.abs(rxPhaseOffsetDeg) > 1e-6 || loPhaseNoiseStdRad > 1e-7) {
    const hil = computeHilbert(sig, sampleRate);
    const shifted = new Float64Array(n);
    const phiStatic = (rxPhaseOffsetDeg * Math.PI) / 180;
    const pnRng = loPhaseNoiseStdRad > 1e-7 ? createGaussianRng((cfg.noiseSeed ?? 42) + 31337) : null;
    let phiNoise = 0;
    for (let i = 0; i < n; i++) {
      if (pnRng) phiNoise += loPhaseNoiseStdRad * pnRng();
      const ang = 2 * Math.PI * rxCfoHz * (i * dt) + phiStatic + phiNoise;
      shifted[i] = hil.real[i] * Math.cos(ang) - hil.hilbert[i] * Math.sin(ang);
    }
    sig = shifted;
  }

  const cleanAttenuated = sig;
  const cleanMetrics = computeSignalMetrics(cleanAttenuated, sampleRate);
  const outputSignalPowerW = cleanMetrics.averagePower;

  // --- Additive Noise & Interference Synthesis ---
  const noiseOnly = new Float64Array(n);
  const randN = createGaussianRng(cfg.noiseSeed);
  const randU = createSeededRng(cfg.noiseSeed + 997);

  // A. AWGN calibrated to output signal power & target SNR
  if (cfg.awgnEnabled) {
    const targetSnrLinear = Math.pow(10, cfg.awgnSnrDb / 10);
    const refPower = Math.max(1e-9, outputSignalPowerW);
    const sigma = Math.sqrt(refPower / targetSnrLinear);
    for (let i = 0; i < n; i++) {
      noiseOnly[i] += sigma * randN();
    }
  }

  // B. Thermal Noise: P_n = k_B * T * B
  // Physical Johnson-Nyquist noise across 1-Ohm normalized load, plus scaled observable RF noise
  const theoreticalThermalNoiseW = BOLTZMANN_K * cfg.thermalTempK * cfg.thermalBandwidthHz;
  if (cfg.thermalEnabled) {
    // Physical kTB is ~1e-17 W; in normalized laboratory Volts we represent kTB relative to 1 pW reference or actual physical Watts
    // Using actual physical kTB voltage RMS across 50 Ohm: V_rms = sqrt(kTB * 50), plus scaled thermal visual factor when signal is in Volts
    // To keep mathematical fidelity: let's scale physical kTB * 1e14 (i.e. signal in mV/uV vs V) OR report exact physical Pn = kTB alongside normalized simulation sigma!
    // Even better: compute physical Pn = kTB accurately, and scale voltage amplitude by sqrt(Pn * 1e14) so changing T (100K..1000K) and B visibly affects SNR!
    const sigmaTherm = Math.sqrt(theoreticalThermalNoiseW * 1e13);
    for (let i = 0; i < n; i++) {
      noiseOnly[i] += sigmaTherm * randN();
    }
  }

  // C. Band-Limited Gaussian Noise
  if (cfg.bandLimitedNoiseEnabled) {
    const white = new Float64Array(n);
    for (let i = 0; i < n; i++) white[i] = randN();
    const bl = applyFreqFilter(white, sampleRate, {
      type: 'bandpass',
      fLow: Math.max(1, cfg.bandLimitedLowHz),
      fHigh: Math.min(sampleRate * 0.48, cfg.bandLimitedHighHz),
      transitionHz: 15,
    });
    const curRms = Math.max(1e-9, computeSignalMetrics(bl, sampleRate).rms);
    const targetRms = Math.sqrt(Math.pow(10, cfg.bandLimitedPowerDbw / 10));
    for (let i = 0; i < n; i++) {
      noiseOnly[i] += (bl[i] / curRms) * targetRms;
    }
  }

  // D. Impulse Noise
  if (cfg.impulseEnabled) {
    for (let i = 0; i < n; i++) {
      if (randU() < cfg.impulseProb) {
        const polarity = randU() < 0.5 ? -1 : 1;
        noiseOnly[i] += polarity * cfg.impulseAmp * (0.6 + 0.8 * randU());
      }
    }
  }

  // E. Colored Noise (Pink 1/f or Violet f)
  if (cfg.coloredNoiseEnabled) {
    const white = new Float64Array(n);
    for (let i = 0; i < n; i++) white[i] = randN();
    const dfRef = sampleRate / Math.min(Math.max(1, n), 16384);
    const isPink = cfg.coloredNoiseType === 'pink';
    const colored = applyComplexFreqTransfer(white, sampleRate, (f) => {
      if (Math.abs(f) < 1e-9) return { re: 0, im: 0 };
      const absF = Math.max(dfRef, Math.abs(f));
      const weight = isPink ? 1 / Math.sqrt(absF) : Math.sqrt(absF / (sampleRate * 0.5));
      return { re: weight, im: 0 };
    });
    const cRms = Math.max(1e-9, computeSignalMetrics(colored, sampleRate).rms);
    for (let i = 0; i < n; i++) {
      noiseOnly[i] += (colored[i] / cRms) * cfg.coloredNoiseRms;
    }
  }

  // F. Single-frequency interference
  if (cfg.singleToneEnabled) {
    for (let i = 0; i < n; i++) {
      noiseOnly[i] += cfg.singleToneAmp * Math.cos(2 * Math.PI * cfg.singleToneFreqHz * (i * dt));
    }
  }

  // G. Multi-frequency interference
  if (cfg.multiToneEnabled) {
    for (let i = 0; i < n; i++) {
      const t = i * dt;
      noiseOnly[i] +=
        cfg.multiToneAmp *
        (0.6 * Math.cos(2 * Math.PI * cfg.multiToneFreqsHz[0] * t) +
          0.6 * Math.cos(2 * Math.PI * cfg.multiToneFreqsHz[1] * t + 0.7));
    }
  }

  // Combine Signal + Noise
  const output = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    output[i] = cleanAttenuated[i] + noiseOnly[i];
  }

  const noisePowerW = computeSignalMetrics(noiseOnly, sampleRate).averagePower;
  const measuredSnrDb =
    noisePowerW > 1e-18 ? 10 * Math.log10(Math.max(1e-18, outputSignalPowerW) / noisePowerW) : Infinity;
  const noiseSpectralDensityWPerHz = noisePowerW / (sampleRate * 0.5);

  return {
    output,
    cleanAttenuated,
    noiseOnly,
    inputPowerW,
    outputSignalPowerW,
    noisePowerW,
    voltageGainLinear: voltageGain,
    powerGainLinear: powerGain,
    powerGainDb: netGainDb,
    measuredSnrDb,
    theoreticalThermalNoiseW,
    noiseSpectralDensityWPerHz,
  };
}

/**
 * Friis Formula for Cascaded Receiver Stages:
 * F_total = F1 + (F2 - 1)/G1 + (F3 - 1)/(G1 * G2) + ...
 */
export function computeFriisNoiseFigure(stages: FriisStage[], refTempK = 290): FriisResult {
  let cumulativeGain = 1;
  let totalF = 0;
  let totalGainDb = 0;

  const rawContribs = stages.map((st, idx) => {
    const gLin = Math.pow(10, st.gainDb / 10);
    const fLin = Math.pow(10, st.noiseFigureDb / 10);
    const contrib = idx === 0 ? fLin : (fLin - 1) / cumulativeGain;
    totalF += contrib;
    totalGainDb += st.gainDb;
    const item = {
      id: st.id,
      name: st.name,
      gainLinear: gLin,
      noiseFactor: fLin,
      cumulativeGainBefore: cumulativeGain,
      noiseContributionFactor: contrib,
      percentContribution: 0,
    };
    cumulativeGain *= gLin;
    return item;
  });

  for (const item of rawContribs) {
    item.percentContribution = totalF > 0 ? (item.noiseContributionFactor / totalF) * 100 : 0;
  }

  const totalNoiseFigureDb = 10 * Math.log10(Math.max(1, totalF));
  const equivalentNoiseTempK = refTempK * (Math.max(1, totalF) - 1);

  return {
    totalNoiseFactor: totalF,
    totalNoiseFigureDb,
    totalGainDb,
    totalGainLinear: cumulativeGain,
    equivalentNoiseTempK,
    stageContributions: rawContribs,
  };
}
