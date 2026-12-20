import { AmConfig, AmDemodMethod } from '../types/sim';
import { computeSpectrum } from './fft';
import { applyFreqFilter } from './filters';
import { computeHilbert } from './hilbert';
import { computeSignalMetrics } from './signalGen';

export interface AmModulationOutput {
  normalizedMessage: Float64Array;
  messageScalePeak: number;
  carrier: Float64Array;
  modulated: Float64Array;
  carrierPower: number;
  usbPower: number;
  lsbPower: number;
  sidebandPower: number;
  totalPower: number;
  efficiencyPercent: number;
  bandwidthHz: number;
  notes: string;
  pilotPower?: number;
  pilotPowerFraction?: number;
  pilotSnrLossDb?: number;
}

export interface EnvelopeDetectorOutput {
  rectified: Float64Array;
  diodeOutput: Float64Array;
  capacitorVoltage: Float64Array;
  recoveredDcRemoved: Float64Array;
  rcTauSec: number;
  recommendedTauMin: number;
  recommendedTauMax: number;
  status: 'optimal' | 'diagonal-clipping' | 'excessive-ripple' | 'overmodulated';
  statusText: string;
}

export interface CarrierRecoveryOutput {
  method: 'pilot' | 'squaring' | 'costas';
  recoveredCarrier: Float64Array;
  demodulatedRaw: Float64Array;
  recoveredMessage: Float64Array;
  phaseErrorDeg: Float64Array;
  freqErrorHz: Float64Array;
  locked: boolean;
  finalPhaseErrorDeg: number;
  finalFreqErrorHz: number;
  phaseErrorStdTailDeg?: number;
  pilotPowerFraction?: number;
  pilotSnrLossDb?: number;
  statusNote?: string;
}

export interface AmDemodDispatchOutput {
  method: AmDemodMethod;
  recovered: Float64Array;
  demodStage: Float64Array;
  envelope?: EnvelopeDetectorOutput;
  coherent?: { localOsc: Float64Array; mixerOutput: Float64Array; recovered: Float64Array };
  carrierRecovery?: CarrierRecoveryOutput;
}

/**
 * Computes the power-weighted RMS frequency of an arbitrary baseband signal (excluding DC),
 * replacing heuristic fundamental-frequency guesses for envelope detector RC diagnostics.
 */
export function computeEffectiveMessageFreqHz(
  message: Float64Array,
  sampleRate: number,
  fallbackHz = 50
): number {
  if (!message || message.length < 4) return Math.max(1, fallbackHz);
  // Remove time-domain DC mean before Hann windowing so DC offset does not leak into low bins
  let mean = 0;
  for (let i = 0; i < message.length; i++) mean += message[i];
  mean /= message.length;
  const zeroMean = new Float64Array(message.length);
  for (let i = 0; i < message.length; i++) zeroMean[i] = message[i] - mean;

  const spec = computeSpectrum(zeroMean, sampleRate, { window: 'hann' });
  let num = 0;
  let den = 0;
  for (let k = 1; k < spec.frequencies.length; k++) {
    const f = spec.frequencies[k];
    if (f <= 0) continue;
    const p = spec.magnitude[k] * spec.magnitude[k];
    num += p * f * f;
    den += p;
  }
  if (den <= 1e-18) return Math.max(1, fallbackHz);
  return Math.max(1, Math.sqrt(num / den));
}

/**
 * Generates modulated waveform for AM (DSB-LC), DSB-SC, SSB-SC (Filtering/Phasing/Weaver), or VSB.
 * Supports arbitrary periodic & non-periodic signals (audio, pulses, video scanlines, etc.).
 */
export function modulateAm(
  message: Float64Array,
  sampleRate: number,
  cfg: AmConfig,
  messageBandwidthHz: number
): AmModulationOutput {
  const n = message.length;
  const dt = 1 / sampleRate;
  const phi0 = (cfg.carrierPhaseDeg * Math.PI) / 180;
  const fc = cfg.carrierFrequency;
  const Ac = cfg.carrierAmplitude;
  const mu = cfg.modulationIndex;

  // Normalize message by its peak magnitude so modulation index mu is physically well-defined
  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(message[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scalePeak = maxAbs > 1e-12 ? maxAbs : 1;
  const mNorm = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    mNorm[i] = message[i] / scalePeak;
  }

  const carrier = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    carrier[i] = Ac * Math.cos(2 * Math.PI * fc * (i * dt) + phi0);
  }

  let modulated: Float64Array = new Float64Array(n);
  let notes = '';
  const msgBw = Math.max(10, messageBandwidthHz);

  if (cfg.scheme === 'am') {
    for (let i = 0; i < n; i++) {
      const env = 1 + mu * mNorm[i];
      modulated[i] = Ac * env * Math.cos(2 * Math.PI * fc * (i * dt) + phi0);
    }
    notes =
      mu > 1
        ? `Overmodulation (μ = ${mu.toFixed(2)} > 1): phase reversals occur when 1 + μ·m_n(t) < 0, causing envelope detector distortion.`
        : `Standard DSB-LC envelope modulation with μ = ${mu.toFixed(2)}.`;
  } else if (cfg.scheme === 'dsb-sc') {
    for (let i = 0; i < n; i++) {
      modulated[i] = Ac * mNorm[i] * Math.cos(2 * Math.PI * fc * (i * dt) + phi0);
    }
    notes = 'Suppressed carrier double-sideband: zero carrier component, 100% power efficiency in sidebands; requires coherent detection.';
  } else if (cfg.scheme === 'ssb-sc') {
    const iqG = 1 + (cfg.iqGainErrPct ?? 0) / 100;
    const iqPhi = ((cfg.iqPhaseErrDeg ?? 0) * Math.PI) / 180;
    if (cfg.ssbMethod === 'phasing') {
      const { hilbert } = computeHilbert(mNorm, sampleRate);
      const sign = cfg.sideband === 'usb' ? -1 : 1;
      for (let i = 0; i < n; i++) {
        const arg = 2 * Math.PI * fc * (i * dt) + phi0;
        modulated[i] = 0.5 * Ac * (mNorm[i] * Math.cos(arg) + sign * iqG * hilbert[i] * Math.sin(arg + iqPhi));
      }
      notes = `Phasing SSB (${cfg.sideband.toUpperCase()}): uses exact Hilbert transform m̂(t) to cancel unwanted sideband in quadrature.`;
    } else if (cfg.ssbMethod === 'weaver') {
      // Weaver SSB method: shift baseband by f0 = msgBw/2 in I/Q, LPF at f0, mix up to fc +/- f0
      const f0 = Math.min(msgBw * 0.5, fc * 0.4);
      const iBase = new Float64Array(n);
      const qBase = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const t = i * dt;
        iBase[i] = mNorm[i] * Math.cos(2 * Math.PI * f0 * t);
        qBase[i] = mNorm[i] * Math.sin(2 * Math.PI * f0 * t);
      }
      const iFilt = applyFreqFilter(iBase, sampleRate, { type: 'lowpass', fHigh: f0, transitionHz: Math.max(5, f0 * 0.05) });
      const qFilt = applyFreqFilter(qBase, sampleRate, { type: 'lowpass', fHigh: f0, transitionHz: Math.max(5, f0 * 0.05) });

      const fSub = cfg.sideband === 'usb' ? fc + f0 : fc - f0;
      const qSign = cfg.sideband === 'usb' ? 1 : -1;
      for (let i = 0; i < n; i++) {
        const t = i * dt;
        const arg = 2 * Math.PI * fSub * t + phi0;
        modulated[i] = Ac * (iFilt[i] * Math.cos(arg) + qSign * iqG * qFilt[i] * Math.sin(arg + iqPhi));
      }
      notes = `Weaver SSB (${cfg.sideband.toUpperCase()}): quadrature sub-carrier mixing at f₀ = ${f0.toFixed(0)} Hz avoids sharp brick-wall RF filters.`;
    } else {
      // Filtering method: DSB-SC -> sharp bandpass
      const dsb = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        dsb[i] = Ac * mNorm[i] * Math.cos(2 * Math.PI * fc * (i * dt) + phi0);
      }
      const trans = Math.max((sampleRate / n) * 2, Math.min(25, msgBw * 0.08));
      modulated = applyFreqFilter(dsb, sampleRate, {
        type: 'bandpass',
        fLow: cfg.sideband === 'usb' ? fc : Math.max(0, fc - msgBw * 1.25),
        fHigh: cfg.sideband === 'usb' ? fc + msgBw * 1.25 : fc,
        transitionHz: trans,
      });
      notes = `Filtering SSB (${cfg.sideband.toUpperCase()}): DSB-SC passed through sideband-selective bandpass filter.`;
    }
  } else {
    // VSB: DSB-SC -> vestigial filter with odd symmetry around fc
    const dsb = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      dsb[i] = Ac * mNorm[i] * Math.cos(2 * Math.PI * fc * (i * dt) + phi0);
    }
    modulated = applyFreqFilter(dsb, sampleRate, {
      type: 'vsb',
      fc,
      vestigeHz: cfg.vsbVestigeHz,
      sideband: cfg.sideband,
      fHigh: msgBw * 1.25,
      transitionHz: Math.max(10, msgBw * 0.1),
    });
    notes = `VSB (${cfg.sideband.toUpperCase()} + ${cfg.vsbVestigeHz.toFixed(0)} Hz vestige): odd-symmetric transition around f_c preserves DC/low-frequency message fidelity.`;
  }

  // Optional low-level pilot insertion at f_c for suppressed-carrier schemes when pilot recovery is active
  let pilotPower = 0;
  let pilotPowerFraction: number | undefined;
  let pilotSnrLossDb: number | undefined;
  const sidebandPowerBeforePilot =
    cfg.scheme !== 'am' ? computeSignalMetrics(modulated, sampleRate).averagePower : 0;

  if (cfg.scheme !== 'am' && cfg.pilotInserted === true) {
    const pilotAmp = Math.max(0, cfg.pilotLevel) * Ac;
    if (pilotAmp > 0) {
      for (let i = 0; i < n; i++) {
        modulated[i] += pilotAmp * Math.cos(2 * Math.PI * fc * (i * dt) + phi0);
      }
      pilotPower = 0.5 * pilotAmp * pilotAmp;
    }
  }

  // Exact power & spectral breakdown
  const modMetrics = computeSignalMetrics(modulated, sampleRate);
  const totalPower = modMetrics.averagePower;
  const mNormPower = computeSignalMetrics(mNorm, sampleRate).averagePower;

  let carrierPower = 0;
  let usbPower = 0;
  let lsbPower = 0;
  let bandwidthHz = msgBw;

  if (cfg.scheme === 'am') {
    carrierPower = 0.5 * Ac * Ac;
    const sbTotal = 0.5 * Ac * Ac * mu * mu * mNormPower;
    usbPower = sbTotal * 0.5;
    lsbPower = sbTotal * 0.5;
    bandwidthHz = 2 * msgBw;
  } else if (cfg.scheme === 'dsb-sc') {
    carrierPower = pilotPower;
    usbPower = sidebandPowerBeforePilot * 0.5;
    lsbPower = sidebandPowerBeforePilot * 0.5;
    bandwidthHz = 2 * msgBw;
  } else if (cfg.scheme === 'ssb-sc') {
    carrierPower = pilotPower;
    usbPower = cfg.sideband === 'usb' ? sidebandPowerBeforePilot : 0;
    lsbPower = cfg.sideband === 'lsb' ? sidebandPowerBeforePilot : 0;
    bandwidthHz = msgBw;
  } else {
    carrierPower = pilotPower;
    // Estimate USB vs LSB power numerically
    const sbRatio = Math.min(0.45, cfg.vsbVestigeHz / (msgBw + cfg.vsbVestigeHz));
    usbPower = cfg.sideband === 'usb' ? sidebandPowerBeforePilot * (1 - sbRatio) : sidebandPowerBeforePilot * sbRatio;
    lsbPower = cfg.sideband === 'lsb' ? sidebandPowerBeforePilot * (1 - sbRatio) : sidebandPowerBeforePilot * sbRatio;
    bandwidthHz = msgBw + cfg.vsbVestigeHz;
  }

  const sidebandPower = usbPower + lsbPower;
  const efficiencyPercent = totalPower > 1e-12 ? Math.min(100, (sidebandPower / totalPower) * 100) : 0;

  if (cfg.scheme !== 'am' && cfg.pilotInserted === true) {
    pilotPowerFraction = totalPower > 1e-12 ? pilotPower / totalPower : 0;
    pilotSnrLossDb =
      sidebandPower > 1e-12 && totalPower > sidebandPower
        ? 10 * Math.log10(totalPower / sidebandPower)
        : 0;
    notes += ` Pilot tone inserted at f_c (level = ${cfg.pilotLevel.toFixed(2)}·Ac, ${(pilotPowerFraction * 100).toFixed(1)}% of Tx power, −${pilotSnrLossDb.toFixed(2)} dB message SNR loss).`;
  }

  return {
    normalizedMessage: mNorm,
    messageScalePeak: scalePeak,
    carrier,
    modulated,
    carrierPower,
    usbPower,
    lsbPower,
    sidebandPower,
    totalPower,
    efficiencyPercent,
    bandwidthHz,
    notes,
    ...(pilotPowerFraction !== undefined ? { pilotPower, pilotPowerFraction, pilotSnrLossDb } : {}),
  };
}

/**
 * Operational sample-by-sample Diode + RC Envelope Detector.
 * Models diode conduction threshold, capacitor charging, and exponential RC discharge.
 */
export function runEnvelopeDetector(
  rxSignal: Float64Array,
  sampleRate: number,
  cfg: AmConfig,
  messageFreqHz: number,
  scalePeak: number,
  options?: { rxCarrierGain?: number }
): EnvelopeDetectorOutput {
  const n = rxSignal.length;
  const dt = 1 / sampleRate;
  const rc = Math.max(1e-7, cfg.envR * cfg.envC);
  const decay = Math.exp(-dt / rc);
  const vd = cfg.diodeDrop;

  const rectified = new Float64Array(n);
  const diodeOutput = new Float64Array(n);
  const capacitorVoltage = new Float64Array(n);

  let vc = Math.max(0, rxSignal[0] - vd);
  for (let i = 0; i < n; i++) {
    const vin = rxSignal[i];
    rectified[i] = Math.max(0, vin);
    if (vin - vd > vc) {
      // Diode forward-biased: capacitor charges to vin - vd
      vc = vin - vd;
      diodeOutput[i] = vc;
    } else {
      // Diode reverse-biased: capacitor discharges exponentially through R
      vc = vc * decay;
      diodeOutput[i] = 0;
    }
    capacitorVoltage[i] = vc;
  }

  // Exact discrete-time carrier-cycle RC sag factor across K = fs/fc samples per RF period:
  // sum_{k=0}^{K-1} decay^k / K = (1 - exp(-alpha)) / (K * (1 - decay)).
  // Subtracting the carrier pedestal instead of finite-window mean(v_C) preserves true baseband DC components
  // (e.g., dcOffset, unipolar pulses, and average video brightness) while removing only the unmodulated carrier level.
  const fc = Math.max(1, cfg.carrierFrequency);
  const alpha = 1 / (fc * rc);
  const samplesPerCarrier = Math.max(1, sampleRate / fc);
  let sagMean =
    alpha > 1e-4 && 1 - decay > 1e-9
      ? (1 - Math.exp(-alpha)) / (samplesPerCarrier * (1 - decay))
      : 1 - 0.5 * alpha + (alpha * alpha) / 6;

  // At moderate samples-per-carrier (< 24), discrete sampling misses continuous carrier crests slightly;
  // evaluate exact discrete steady-state RC response to an unmodulated carrier at (fc, phi0, fs).
  if (samplesPerCarrier < 24 && fc < sampleRate * 0.49) {
    const nRef = Math.min(1024, Math.max(160, Math.round(samplesPerCarrier * 32)));
    const phi0 = (cfg.carrierPhaseDeg * Math.PI) / 180;
    let vcRef = Math.max(0, Math.cos(phi0));
    let sumRef = 0;
    let cntRef = 0;
    const steadyStartRef = Math.floor(nRef * 0.4);
    for (let i = 0; i < nRef; i++) {
      const vin = Math.cos(2 * Math.PI * fc * (i * dt) + phi0);
      if (vin > vcRef) vcRef = vin;
      else vcRef *= decay;
      if (i >= steadyStartRef) {
        sumRef += vcRef;
        cntRef++;
      }
    }
    if (cntRef > 0) sagMean = Math.max(0.05, sumRef / cntRef);
  }

  const rxGain = options?.rxCarrierGain ?? 1.0;
  const carrierPedestal = Math.max(0, cfg.carrierAmplitude * rxGain - vd) * sagMean;

  const rawRecovered = new Float64Array(n);
  const denom = Math.max(1e-6, sagMean * cfg.carrierAmplitude * rxGain * cfg.modulationIndex);
  for (let i = 0; i < n; i++) {
    rawRecovered[i] = ((capacitorVoltage[i] - carrierPedestal) / denom) * scalePeak;
  }

  // Post-RC baseband smoothing removes residual >= f_c carrier sawtooth ripple from the final recovered output
  // while leaving capacitorVoltage unfiltered for internal detector inspection & diagonal-clipping diagnostics.
  const rippleCutHz = Math.min(sampleRate * 0.45, Math.max(20, fc * 0.55));
  const recoveredDcRemoved = applyFreqFilter(rawRecovered, sampleRate, {
    type: 'lowpass',
    fHigh: rippleCutHz,
    transitionHz: Math.max(5, rippleCutHz * 0.16),
  });

  // Diagnostic bounds: 1/fc << RC << 1/fm (and diagonal clipping bound: RC <= sqrt(1 - mu^2) / (2*pi*fm*mu))
  const fm = Math.max(1, messageFreqHz);
  const tauMin = 1.5 / fc;
  const muEff = Math.min(0.98, Math.max(0.05, cfg.modulationIndex));
  const tauMax = Math.sqrt(Math.max(0.01, 1 - muEff * muEff)) / (2 * Math.PI * fm * muEff);

  let status: EnvelopeDetectorOutput['status'] = 'optimal';
  let statusText =
    fc <= fm * 2
      ? `Carrier frequency (${fc.toFixed(0)} Hz) is close to effective message rate (${fm.toFixed(0)} Hz); raise f_c ≥ 4·f_m or use coherent detection for minimal ripple.`
      : `Optimal RC time constant (${(rc * 1000).toFixed(3)} ms) satisfies 1/f_c ≪ RC ≪ 1/(ω_m·μ); carrier pedestal removed with DC fidelity preserved.`;

  if (cfg.scheme === 'am' && cfg.modulationIndex > 1) {
    status = 'overmodulated';
    statusText = `Overmodulation (μ = ${cfg.modulationIndex.toFixed(2)} > 1): Envelope folds at |m(t)| peaks; diode detector cannot track phase reversals.`;
  } else if (cfg.scheme !== 'am') {
    status = 'overmodulated';
    statusText = `Envelope detection fails on ${cfg.scheme.toUpperCase()} because there is no large carrier term to keep the envelope positive; use coherent detection.`;
  } else if (rc > tauMax * 1.15) {
    status = 'diagonal-clipping';
    statusText = `Diagonal clipping (RC = ${(rc * 1000).toFixed(3)} ms > ${(tauMax * 1000).toFixed(3)} ms): Capacitor discharges too slowly to follow falling envelope slopes.`;
  } else if (rc < tauMin * 0.7) {
    status = 'excessive-ripple';
    statusText = `Excessive carrier ripple (RC = ${(rc * 1000).toFixed(3)} ms < ${(tauMin * 1000).toFixed(3)} ms): Capacitor discharges noticeably between RF carrier cycles.`;
  }

  return {
    rectified,
    diodeOutput,
    capacitorVoltage,
    recoveredDcRemoved,
    rcTauSec: rc,
    recommendedTauMin: tauMin,
    recommendedTauMax: tauMax,
    status,
    statusText,
  };
}

/**
 * Coherent demodulation with local oscillator phase and frequency mismatch.
 */
export function runCoherentDemodulator(
  rxSignal: Float64Array,
  sampleRate: number,
  cfg: AmConfig,
  messageBandwidthHz: number,
  scalePeak: number,
  options?: { rxCarrierGain?: number }
): { localOsc: Float64Array; mixerOutput: Float64Array; recovered: Float64Array } {
  const n = rxSignal.length;
  const dt = 1 / sampleRate;
  const fcLo = cfg.carrierFrequency + cfg.rxFreqOffsetHz;
  const phiLo = ((cfg.carrierPhaseDeg + cfg.rxPhaseErrorDeg) * Math.PI) / 180;

  const localOsc = new Float64Array(n);
  const mixerOutput = new Float64Array(n);

  const gainFactor =
    cfg.scheme === 'ssb-sc' || cfg.scheme === 'vsb'
      ? 4 / Math.max(1e-6, cfg.carrierAmplitude)
      : 2 / Math.max(1e-6, cfg.carrierAmplitude);

  for (let i = 0; i < n; i++) {
    const lo = Math.cos(2 * Math.PI * fcLo * (i * dt) + phiLo);
    localOsc[i] = lo;
    mixerOutput[i] = rxSignal[i] * lo * gainFactor;
  }

  const lpfCut = Math.min(sampleRate * 0.45, Math.max(20, messageBandwidthHz * 1.35));
  let recovered = applyFreqFilter(mixerOutput, sampleRate, {
    type: 'lowpass',
    fHigh: lpfCut,
    transitionHz: Math.max(5, lpfCut * 0.15),
  });

  if (cfg.scheme === 'am') {
    // Remove only the synchronous carrier DC term (g_rx * cos(dPhi)) so true message DC is preserved
    const rxGain = options?.rxCarrierGain ?? 1.0;
    const dPhiRad = (cfg.rxPhaseErrorDeg * Math.PI) / 180;
    const carrierDc = Math.abs(cfg.rxFreqOffsetHz) <= 0.05 ? rxGain * Math.cos(dPhiRad) : rxGain;
    const out = new Float64Array(n);
    const mu = Math.max(1e-6, cfg.modulationIndex);
    for (let i = 0; i < n; i++) {
      out[i] = ((recovered[i] - carrierDc) / mu) * scalePeak;
    }
    recovered = out;
  } else {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = recovered[i] * scalePeak;
    recovered = out;
  }

  return { localOsc, mixerOutput, recovered };
}

/**
 * Carrier Recovery Loops:
 * - Pilot-tone recovery (extracts carrier with narrow BPF + phase tracker)
 * - Squaring loop (squares DSB-SC to get 2*fc, BPF at 2fc, divides frequency/phase by 2)
 * - Costas loop (real discrete-time I/Q loop with PI loop filter & NCO)
 */
export function runCarrierRecovery(
  rxSignal: Float64Array,
  sampleRate: number,
  cfg: AmConfig,
  method: 'pilot' | 'squaring' | 'costas',
  messageBandwidthHz: number,
  scalePeak: number,
  options?: { rxCarrierGain?: number }
): CarrierRecoveryOutput {
  const n = rxSignal.length;
  const dt = 1 / sampleRate;
  const fc = cfg.carrierFrequency;
  const initialFreqErr = cfg.rxFreqOffsetHz;
  const initialPhaseErrRad = ((cfg.carrierPhaseDeg + cfg.rxPhaseErrorDeg) * Math.PI) / 180;

  const recoveredCarrier = new Float64Array(n);
  const demodulatedRaw = new Float64Array(n);
  const phaseErrorDeg = new Float64Array(n);
  const freqErrorHz = new Float64Array(n);

  // PI loop filter parameters normalized to sample rate (no artificial damping floor)
  const wn = Math.max(20, cfg.pllLoopGain * 240); // rad/s
  const zeta = Math.max(0.1, cfg.pllDamping);
  const kp = (2 * zeta * wn) / sampleRate;
  const ki = (wn * wn) / (sampleRate * sampleRate);

  let ncoPhase = initialPhaseErrRad;
  let ncoFreqOffset = initialFreqErr; // Hz
  let integrator = 0;

  // Normalize RX RMS so loop gain stays stable regardless of signal amplitude
  const rxRms = Math.max(1e-6, computeSignalMetrics(rxSignal, sampleRate).rms);

  let pilotPowerFraction: number | undefined;
  let pilotSnrLossDb: number | undefined;
  let lastMeasErrDeg = cfg.rxPhaseErrorDeg;

  if (method === 'costas') {
    // Analytic complex downconversion eliminates 2*fc double-frequency ripple and 1-pole LPF phase lag
    // while operating strictly on rxSignal (never uses true cfg.carrierPhaseDeg).
    const rxHil = computeHilbert(rxSignal, sampleRate);
    for (let i = 0; i < n; i++) {
      const t = i * dt;
      const zR = rxHil.real[i] / rxRms;
      const zI = rxHil.hilbert[i] / rxRms;
      const loPhase = 2 * Math.PI * (fc + ncoFreqOffset) * t + ncoPhase;
      const cosLo = Math.cos(loPhase);
      const sinLo = Math.sin(loPhase);

      const iB = zR * cosLo + zI * sinLo;
      const qB = zR * sinLo - zI * cosLo;

      // Normalized Costas phase error detector: E[0.5 * I * Q] = 0.5 * sin(2*phase_err) ≈ phase_err (K_d = 1)
      const err = 0.5 * iB * qB;
      integrator += ki * err;
      const freqCorrection = kp * err + integrator;
      ncoPhase -= freqCorrection;

      recoveredCarrier[i] = cosLo;
      demodulatedRaw[i] = (rxSignal[i] * cosLo * 2) / Math.max(1e-6, cfg.carrierAmplitude);

      // Measure phase error directly from I/Q arms (modulo π); hold during message zero crossings
      const iqMag = Math.hypot(iB, qB);
      if (iqMag > 0.15) {
        let measRad = Math.atan2(qB, iB);
        if (measRad > Math.PI / 2) measRad -= Math.PI;
        if (measRad < -Math.PI / 2) measRad += Math.PI;
        lastMeasErrDeg = (measRad * 180) / Math.PI;
      }
      phaseErrorDeg[i] = lastMeasErrDeg;
      freqErrorHz[i] = ncoFreqOffset - (freqCorrection * sampleRate) / (2 * Math.PI);
    }
  } else if (method === 'squaring') {
    // Squaring loop: s^2(t) has component at 2*fc -> track 2*fc with PLL then divide by 2
    const sq = new Float64Array(n);
    for (let i = 0; i < n; i++) sq[i] = (rxSignal[i] / rxRms) ** 2;
    const bpf2fc = applyFreqFilter(sq, sampleRate, {
      type: 'bandpass',
      fLow: Math.max(1, 2 * fc - Math.max(30, fc * 0.12)),
      fHigh: Math.min(sampleRate * 0.48, 2 * fc + Math.max(30, fc * 0.12)),
      transitionHz: 20,
    });
    const bpf2fcPeak = Math.max(1e-6, computeSignalMetrics(bpf2fc, sampleRate).rms * Math.SQRT2);
    const bpf2fcHil = computeHilbert(bpf2fc, sampleRate);

    for (let i = 0; i < n; i++) {
      const t = i * dt;
      const loPhase = 2 * Math.PI * (fc + ncoFreqOffset) * t + ncoPhase;
      const norm2R = bpf2fc[i] / bpf2fcPeak;
      const norm2I = bpf2fcHil.hilbert[i] / bpf2fcPeak;
      // Analytic 2*fc phase detector cancels 4*fc ripple: 0.5*sin(2*(lo - true)) ≈ lo - true (K_d = 1)
      const s2 = norm2R * Math.sin(2 * loPhase) - norm2I * Math.cos(2 * loPhase);
      const c2 = norm2R * Math.cos(2 * loPhase) + norm2I * Math.sin(2 * loPhase);
      const err = 0.5 * s2;
      integrator += ki * err;
      const corr = kp * err + integrator;
      ncoPhase -= corr;

      const cosLo = Math.cos(loPhase);
      recoveredCarrier[i] = cosLo;
      demodulatedRaw[i] = (rxSignal[i] * cosLo * 2) / Math.max(1e-6, cfg.carrierAmplitude);

      // Measured phase error from analytic 2*fc tone (modulo π, no carrierPhaseDeg truth)
      phaseErrorDeg[i] = ((0.5 * Math.atan2(s2, c2)) * 180) / Math.PI;
      freqErrorHz[i] = ncoFreqOffset - (corr * sampleRate) / (2 * Math.PI);
    }
  } else {
    // Real Pilot-tone recovery: extract transmitted pilot at f_c with narrow BPF (±25 Hz), lock PLL without knowing true phase
    const pilotExtracted = applyFreqFilter(rxSignal, sampleRate, {
      type: 'bandpass',
      fLow: Math.max(1, fc - 25),
      fHigh: Math.min(sampleRate * 0.48, fc + 25),
      transitionHz: 10,
    });
    const pilotMetrics = computeSignalMetrics(pilotExtracted, sampleRate);
    const pilotRms = Math.max(1e-9, pilotMetrics.rms);
    const pilotPeak = pilotRms * Math.SQRT2;
    const rxTotalPower = Math.max(1e-12, rxRms * rxRms);
    const pilotPowerEst = Math.min(rxTotalPower, pilotMetrics.averagePower);
    pilotPowerFraction = pilotPowerEst / rxTotalPower;
    const nonPilotPower = rxTotalPower - pilotPowerEst;
    pilotSnrLossDb =
      nonPilotPower > 1e-12 && rxTotalPower > nonPilotPower
        ? 10 * Math.log10(rxTotalPower / nonPilotPower)
        : 0;

    // Hilbert analytic signal of extracted pilot gives unbiased instantaneous phase detector & measured phase error
    const pilotHil = computeHilbert(pilotExtracted, sampleRate);

    for (let i = 0; i < n; i++) {
      const t = i * dt;
      const loPhase = 2 * Math.PI * (fc + ncoFreqOffset) * t + ncoPhase;
      const pR = pilotExtracted[i] / pilotPeak;
      const pI = pilotHil.hilbert[i] / pilotPeak;
      // sin(loPhase - pilotPhase) = pR*sin(loPhase) - pI*cos(loPhase) -> negative feedback via ncoPhase -= corr
      const err = pR * Math.sin(loPhase) - pI * Math.cos(loPhase);
      integrator += ki * err;
      const corr = kp * err + integrator;
      ncoPhase -= corr;

      const cosLo = Math.cos(loPhase);
      recoveredCarrier[i] = cosLo;
      demodulatedRaw[i] = (rxSignal[i] * cosLo * 2) / Math.max(1e-6, cfg.carrierAmplitude);

      // Measured phase error relative to extracted pilot tone (never uses true cfg.carrierPhaseDeg)
      const pCos = pR * Math.cos(loPhase) + pI * Math.sin(loPhase);
      phaseErrorDeg[i] = (Math.atan2(err, pCos) * 180) / Math.PI;
      freqErrorHz[i] = ncoFreqOffset - (corr * sampleRate) / (2 * Math.PI);
    }
  }

  const lpfCut = Math.min(sampleRate * 0.45, Math.max(20, messageBandwidthHz * 1.35));
  let recoveredMessage = applyFreqFilter(demodulatedRaw, sampleRate, {
    type: 'lowpass',
    fHigh: lpfCut,
    transitionHz: Math.max(5, lpfCut * 0.15),
  });

  const outScaled = new Float64Array(n);
  if (cfg.scheme === 'am') {
    const rxGain = options?.rxCarrierGain ?? 1.0;
    const mu = Math.max(1e-6, cfg.modulationIndex);
    for (let i = 0; i < n; i++) {
      outScaled[i] = ((recoveredMessage[i] - rxGain) / mu) * scalePeak;
    }
  } else {
    const rxGain = options?.rxCarrierGain ?? 1.0;
    const pilotDc = cfg.pilotInserted === true ? Math.max(0, cfg.pilotLevel) * rxGain : 0;
    const factor = cfg.scheme === 'ssb-sc' || cfg.scheme === 'vsb' ? 2 : 1;
    for (let i = 0; i < n; i++) outScaled[i] = (recoveredMessage[i] - pilotDc) * scalePeak * factor;
  }
  recoveredMessage = outScaled;

  // Measured lock detection over the final 20% of samples (phase-error mean, std, and freq residual)
  const tailStart = Math.floor(n * 0.8);
  const tailLen = Math.max(1, n - tailStart);
  let meanTail = 0;
  let avgTailAbsErr = 0;
  let avgTailFreqErr = 0;
  for (let i = tailStart; i < n; i++) {
    meanTail += phaseErrorDeg[i];
    avgTailAbsErr += Math.abs(phaseErrorDeg[i]);
    avgTailFreqErr += Math.abs(freqErrorHz[i]);
  }
  meanTail /= tailLen;
  avgTailAbsErr /= tailLen;
  avgTailFreqErr /= tailLen;

  let varTail = 0;
  for (let i = tailStart; i < n; i++) {
    const d = phaseErrorDeg[i] - meanTail;
    varTail += d * d;
  }
  const phaseErrorStdTailDeg = Math.sqrt(varTail / tailLen);
  const locked = phaseErrorStdTailDeg < 10 && avgTailAbsErr < 15 && avgTailFreqErr < 5;

  const statusNote = locked
    ? `Locked (tail σ_φ = ${phaseErrorStdTailDeg.toFixed(2)}°, |Δf| = ${avgTailFreqErr.toFixed(2)} Hz).`
    : `Out of lock (tail σ_φ = ${phaseErrorStdTailDeg.toFixed(2)}°, |Δφ| = ${avgTailAbsErr.toFixed(1)}°, |Δf| = ${avgTailFreqErr.toFixed(1)} Hz).`;

  return {
    method,
    recoveredCarrier,
    demodulatedRaw,
    recoveredMessage,
    phaseErrorDeg,
    freqErrorHz,
    locked,
    finalPhaseErrorDeg: phaseErrorDeg[n - 1] ?? 0,
    finalFreqErrorHz: freqErrorHz[n - 1] ?? 0,
    phaseErrorStdTailDeg,
    ...(pilotPowerFraction !== undefined ? { pilotPowerFraction, pilotSnrLossDb } : {}),
    statusNote,
  };
}

/**
 * Unified AM-family demodulator supporting all 5 user-selectable methods:
 * 'envelope', 'coherent', 'pilot', 'squaring', and 'costas'.
 */
export function demodulateAmByMethod(
  rxSignal: Float64Array,
  sampleRate: number,
  cfg: AmConfig,
  messageBandwidthHz: number,
  messageFreqHz: number,
  scalePeak: number,
  options?: { rxCarrierGain?: number }
): AmDemodDispatchOutput {
  if (cfg.demodMethod === 'envelope') {
    const envelope = runEnvelopeDetector(rxSignal, sampleRate, cfg, messageFreqHz, scalePeak, options);
    return {
      method: 'envelope',
      recovered: envelope.recoveredDcRemoved,
      demodStage: envelope.capacitorVoltage,
      envelope,
    };
  }
  if (cfg.demodMethod === 'coherent') {
    const coherent = runCoherentDemodulator(rxSignal, sampleRate, cfg, messageBandwidthHz, scalePeak, options);
    return {
      method: 'coherent',
      recovered: coherent.recovered,
      demodStage: coherent.mixerOutput,
      coherent,
    };
  }
  const carrierRecovery = runCarrierRecovery(
    rxSignal,
    sampleRate,
    cfg,
    cfg.demodMethod,
    messageBandwidthHz,
    scalePeak,
    options
  );
  return {
    method: cfg.demodMethod,
    recovered: carrierRecovery.recoveredMessage,
    demodStage: carrierRecovery.demodulatedRaw,
    carrierRecovery,
  };
}
