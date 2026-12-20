import { RxArchConfig } from '../types/sim';
import { createGaussianRng } from './channelNoise';
import { applyFreqFilter } from './filters';
import { computeSignalMetrics } from './signalGen';

export interface SuperhetStageSignals {
  antennaInput: Float64Array; // desired RF + optional image interferer
  afterPreselector: Float64Array;
  afterLna: Float64Array;
  localOscillator: Float64Array;
  afterMixer: Float64Array; // sum & difference frequencies
  afterIfFilter: Float64Array;
  afterIfAgc: Float64Array;
  loFreqHz: number;
  ifFreqHz: number;
  imageFreqHz: number;
  imageSuppressionDb: number;
  agcGainLinear: number;
}

/**
 * Operational Superheterodyne / Direct-Conversion RF Front-End Simulation:
 * Models RF preselector filtering, image-frequency interference rejection,
 * LNA gain, Local Oscillator mixing (sum & difference frequencies), IF bandpass filtering, and AGC.
 */
export function runRxFrontEnd(
  rxChannelSignal: Float64Array,
  sampleRate: number,
  carrierFreqHz: number,
  cfg: RxArchConfig,
  lnaGainDb = 15,
  options?: {
    loPhaseDeg?: number;
    loFreqOffsetHz?: number;
    loPhaseNoiseStdRad?: number;
    loPhaseNoiseSeed?: number;
  },
  impair?: {
    cfoHz: number;
    phaseOffsetDeg: number;
    loPhaseNoiseStdRad: number;
    filterMismatchRatio: number;
    seed: number;
  }
): SuperhetStageSignals {
  const n = rxChannelSignal.length;
  const dt = 1 / sampleRate;

  const ifFreqHz = cfg.architecture === 'direct-conversion' ? 0 : cfg.ifFrequencyHz;
  const loFreqHz =
    cfg.architecture === 'direct-conversion'
      ? carrierFreqHz
      : cfg.loInjection === 'high-side'
        ? carrierFreqHz + ifFreqHz
        : Math.max(10, carrierFreqHz - ifFreqHz);

  const imageFreqHz =
    cfg.architecture === 'direct-conversion'
      ? carrierFreqHz
      : cfg.loInjection === 'high-side'
        ? loFreqHz + ifFreqHz
        : Math.max(5, loFreqHz - ifFreqHz);

  // 1. Antenna input (optionally inject image-frequency interferer!)
  const antennaInput = new Float64Array(n);
  const safeImageFreq = Math.min(sampleRate * 0.47, imageFreqHz);
  for (let i = 0; i < n; i++) {
    let v = rxChannelSignal[i];
    if (cfg.imageInterfererEnabled && cfg.architecture === 'superheterodyne') {
      v += cfg.imageInterfererAmp * Math.cos(2 * Math.PI * safeImageFreq * (i * dt) + 0.35);
    }
    antennaInput[i] = v;
  }

  // 2. RF Preselector Filter centered at carrierFreqHz
  // Bandwidth controlled by rfPreselectorBwHz (scaled by optional filterMismatchRatio) and selectivity by Q
  const bwScale = impair ? impair.filterMismatchRatio : 1;
  const halfRfBw = Math.max(20, cfg.rfPreselectorBwHz * bwScale * 0.5);
  const rfTrans = Math.max(10, halfRfBw * (1.2 / Math.max(1, cfg.rfPreselectorQ * 0.15)));
  const afterPreselector = applyFreqFilter(antennaInput, sampleRate, {
    type: 'bandpass',
    fLow: Math.max(5, carrierFreqHz - halfRfBw),
    fHigh: Math.min(sampleRate * 0.48, carrierFreqHz + halfRfBw),
    transitionHz: rfTrans,
  });

  // Measure image suppression numerically by comparing interferer power before vs after preselector
  let imageSuppressionDb = 0;
  if (cfg.imageInterfererEnabled && cfg.architecture === 'superheterodyne') {
    const imgOnly = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      imgOnly[i] = cfg.imageInterfererAmp * Math.cos(2 * Math.PI * safeImageFreq * (i * dt) + 0.35);
    }
    const imgFiltered = applyFreqFilter(imgOnly, sampleRate, {
      type: 'bandpass',
      fLow: Math.max(5, carrierFreqHz - halfRfBw),
      fHigh: Math.min(sampleRate * 0.48, carrierFreqHz + halfRfBw),
      transitionHz: rfTrans,
    });
    const pIn = Math.max(1e-12, computeSignalMetrics(imgOnly, sampleRate).averagePower);
    const pOut = Math.max(1e-12, computeSignalMetrics(imgFiltered, sampleRate).averagePower);
    imageSuppressionDb = Math.max(0, 10 * Math.log10(pIn / pOut));
  }

  // 3. Low-Noise Amplifier (LNA)
  const lnaLin = Math.pow(10, lnaGainDb / 20);
  const afterLna = new Float64Array(n);
  for (let i = 0; i < n; i++) afterLna[i] = afterPreselector[i] * lnaLin;

  // 4. Local Oscillator + Mixer (produces sum f_RF + f_LO and difference |f_RF - f_LO| frequencies)
  const localOscillator = new Float64Array(n);
  const afterMixer = new Float64Array(n);
  const loPhaseRad = (((options?.loPhaseDeg ?? 0) + (impair?.phaseOffsetDeg ?? 0)) * Math.PI) / 180;
  const loEffFreqHz = loFreqHz + (options?.loFreqOffsetHz ?? 0) + (impair?.cfoHz ?? 0);
  const pnStd = impair ? impair.loPhaseNoiseStdRad : (options?.loPhaseNoiseStdRad ?? 0);
  const pnSeed = impair ? impair.seed + 202 : (options?.loPhaseNoiseSeed ?? 42) + 31337;
  const pnRng = pnStd > 1e-7 ? createGaussianRng(pnSeed) : null;
  let phiNoise = 0;
  for (let i = 0; i < n; i++) {
    if (pnRng) phiNoise += pnStd * pnRng();
    const lo = Math.cos(2 * Math.PI * loEffFreqHz * (i * dt) + loPhaseRad + phiNoise);
    localOscillator[i] = lo;
    afterMixer[i] = afterLna[i] * lo * 2;
  }

  // 5. IF Filter (or Baseband LPF in Direct-Conversion)
  let afterIfFilter: Float64Array;
  const halfIfBw = Math.max(15, cfg.ifFilterBwHz * bwScale * 0.5);
  if (cfg.architecture === 'direct-conversion') {
    afterIfFilter = applyFreqFilter(afterMixer, sampleRate, {
      type: 'lowpass',
      fHigh: Math.min(sampleRate * 0.48, halfIfBw),
      transitionHz: Math.max(10, halfIfBw * 0.2),
    });
  } else {
    afterIfFilter = applyFreqFilter(afterMixer, sampleRate, {
      type: 'bandpass',
      fLow: Math.max(5, ifFreqHz - halfIfBw),
      fHigh: Math.min(sampleRate * 0.48, ifFreqHz + halfIfBw),
      transitionHz: Math.max(10, halfIfBw * 0.2),
    });
  }

  // 6. IF Amplifier + Automatic Gain Control (AGC)
  const preAgcRms = Math.max(1e-6, computeSignalMetrics(afterIfFilter, sampleRate).rms);
  const agcGainLinear = cfg.agcEnabled ? cfg.agcTargetRms / preAgcRms : 1;
  const afterIfAgc = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    afterIfAgc[i] = afterIfFilter[i] * agcGainLinear;
  }

  return {
    antennaInput,
    afterPreselector,
    afterLna,
    localOscillator,
    afterMixer,
    afterIfFilter,
    afterIfAgc,
    loFreqHz,
    ifFreqHz,
    imageFreqHz: safeImageFreq,
    imageSuppressionDb,
    agcGainLinear,
  };
}
