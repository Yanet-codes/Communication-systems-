import { AmConfig, AngleConfig, ChannelConfig } from '../types/sim';
import { computeEffectiveMessageFreqHz, modulateAm, runCoherentDemodulator, runEnvelopeDetector } from './amModulation';
import { demodulateAngle, modulateAngle } from './angleModulation';
import { applyChannelAndNoise } from './channelNoise';
import { applyTxImpairments } from './impairments';
import { computeSignalMetrics } from './signalGen';

export interface SchemePerformanceRow {
  schemeId: string;
  label: string;
  bandwidthHz: number;
  txPowerW: number;
  carrierPowerW: number;
  sidebandPowerW: number;
  powerEfficiencyPct: number;
  rxSignalPowerW: number;
  noisePowerInBandW: number;
  preDetectionSnrDb: number;
  postDetectionSnrDb: number;
  theoreticalFom: number;
  measuredFom: number;
  rmse: number;
  correlation: number;
  recoveredSamples: Float64Array;
}

/**
 * Computes Pearson correlation coefficient and RMSE between original and recovered waveforms.
 * Removes residual DC mean when comparing AC messages if requested, or evaluates direct fidelity.
 */
export function computeReconstructionMetrics(
  original: Float64Array,
  recovered: Float64Array
): { mse: number; rmse: number; nrmsePct: number; correlation: number; measuredSnrDb: number } {
  const n = Math.min(original.length, recovered.length);
  if (n === 0) return { mse: 0, rmse: 0, nrmsePct: 0, correlation: 0, measuredSnrDb: 0 };

  let meanO = 0;
  let meanR = 0;
  for (let i = 0; i < n; i++) {
    meanO += original[i];
    meanR += recovered[i];
  }
  meanO /= n;
  meanR /= n;

  let num = 0;
  let denO = 0;
  let denR = 0;
  let sse = 0;
  let sigEnergy = 0;

  for (let i = 0; i < n; i++) {
    const o = original[i];
    const r = recovered[i];
    const doVal = o - meanO;
    const drVal = r - meanR;
    num += doVal * drVal;
    denO += doVal * doVal;
    denR += drVal * drVal;
    const err = o - r;
    sse += err * err;
    sigEnergy += o * o;
  }

  const mse = sse / n;
  const rmse = Math.sqrt(mse);
  const origRms = Math.sqrt(sigEnergy / n);
  const nrmsePct = origRms > 1e-12 ? (rmse / origRms) * 100 : 0;
  const denom = Math.sqrt(denO * denR);
  const correlation = denom > 1e-12 ? Math.max(-1, Math.min(1, num / denom)) : 0;
  const measuredSnrDb = mse > 1e-15 ? 10 * Math.log10(Math.max(1e-15, sigEnergy / n) / mse) : 99;

  return { mse, rmse, nrmsePct, correlation, measuredSnrDb };
}

/**
 * Runs consistent benchmark comparison across AM, DSB-SC, SSB-SC, VSB, FM, and PM
 * on the active input signal and current channel/noise settings.
 */
export function runSystemBenchmark(
  message: Float64Array,
  sampleRate: number,
  msgBwHz: number,
  msgFreqHz: number,
  amCfg: AmConfig,
  angleCfg: AngleConfig,
  chCfg: ChannelConfig
): SchemePerformanceRow[] {
  const mMetrics = computeSignalMetrics(message, sampleRate);
  const mPeak = Math.max(1e-9, mMetrics.peakAbs);
  // Normalized message power m_n^2 bar
  const mnPower = mMetrics.averagePower / (mPeak * mPeak);

  const schemes: Array<{ id: 'am' | 'dsb-sc' | 'ssb-sc' | 'vsb' | 'fm' | 'pm'; label: string }> = [
    { id: 'am', label: 'AM (DSB-LC)' },
    { id: 'dsb-sc', label: 'DSB-SC' },
    { id: 'ssb-sc', label: 'SSB-SC (USB)' },
    { id: 'vsb', label: 'VSB' },
    { id: 'fm', label: 'FM (WBFM)' },
    { id: 'pm', label: 'PM' },
  ];

  const rows: SchemePerformanceRow[] = [];

  for (const s of schemes) {
    if (s.id === 'am' || s.id === 'dsb-sc' || s.id === 'ssb-sc' || s.id === 'vsb') {
      const localAm: AmConfig = {
        ...amCfg,
        scheme: s.id,
        demodMethod: s.id === 'am' ? 'envelope' : 'coherent',
        iqGainErrPct: chCfg.txIqGainErrPct ?? 0,
        iqPhaseErrDeg: chCfg.txIqPhaseErrDeg ?? 0,
      };
      const mod = modulateAm(message, sampleRate, localAm, msgBwHz);
      const txImpaired = applyTxImpairments(mod.modulated, sampleRate, chCfg, {
        carrierHz: localAm.carrierFrequency,
        carrierAmplitude: localAm.carrierAmplitude,
        carrierPhaseDeg: localAm.carrierPhaseDeg,
      });
      const ch = applyChannelAndNoise(txImpaired, sampleRate, chCfg);

      const effFreqHz = computeEffectiveMessageFreqHz(message, sampleRate, msgFreqHz);
      let rec: Float64Array;
      if (s.id === 'am') {
        rec = runEnvelopeDetector(ch.output, sampleRate, localAm, effFreqHz, mod.messageScalePeak, {
          rxCarrierGain: ch.voltageGainLinear,
        }).recoveredDcRemoved;
      } else {
        rec = runCoherentDemodulator(ch.output, sampleRate, localAm, msgBwHz, mod.messageScalePeak, {
          rxCarrierGain: ch.voltageGainLinear,
        }).recovered;
      }

      const fidelity = computeReconstructionMetrics(message, rec);
      const preSnrLin = ch.noisePowerW > 1e-18 ? ch.outputSignalPowerW / ch.noisePowerW : 1e6;
      // Scale channel noise to baseband equivalent gamma = SNR_o / SNR_c
      const snrBasebandRef = preSnrLin * (sampleRate * 0.5 / Math.max(1, msgBwHz));
      const postSnrLin = Math.pow(10, fidelity.measuredSnrDb / 10);

      let theoreticalFom = 1;
      if (s.id === 'am') {
        const mu = localAm.modulationIndex;
        theoreticalFom = (mu * mu * mnPower) / (1 + mu * mu * mnPower);
      } else if (s.id === 'vsb') {
        theoreticalFom = 0.85;
      }

      rows.push({
        schemeId: s.id,
        label: s.label,
        bandwidthHz: mod.bandwidthHz,
        txPowerW: mod.totalPower,
        carrierPowerW: mod.carrierPower,
        sidebandPowerW: mod.sidebandPower,
        powerEfficiencyPct: mod.efficiencyPercent,
        rxSignalPowerW: ch.outputSignalPowerW,
        noisePowerInBandW: ch.noisePowerW,
        preDetectionSnrDb: ch.measuredSnrDb,
        postDetectionSnrDb: fidelity.measuredSnrDb,
        theoreticalFom,
        measuredFom: snrBasebandRef > 1e-9 ? Math.min(50, postSnrLin / Math.max(1e-6, preSnrLin)) : theoreticalFom,
        rmse: fidelity.rmse,
        correlation: fidelity.correlation,
        recoveredSamples: rec,
      });
    } else {
      const localAngle: AngleConfig = {
        ...angleCfg,
        scheme: s.id,
      };
      const mod = modulateAngle(message, sampleRate, localAngle, msgBwHz);
      const txImpaired = applyTxImpairments(mod.modulated, sampleRate, chCfg, {
        carrierHz: localAngle.carrierFrequency,
        carrierAmplitude: localAngle.carrierAmplitude,
        carrierPhaseDeg: localAngle.carrierPhaseDeg,
      });
      const ch = applyChannelAndNoise(txImpaired, sampleRate, chCfg);
      const dem = demodulateAngle(ch.output, sampleRate, localAngle, msgBwHz, mod.messageScalePeak);
      const fidelity = computeReconstructionMetrics(message, dem.recovered);

      const beta = mod.modulationIndexBeta;
      const theoreticalFom =
        s.id === 'fm' ? 3 * beta * beta * mnPower : localAngle.phaseDeviationRad ** 2 * mnPower;
      const preSnrLin = ch.noisePowerW > 1e-18 ? ch.outputSignalPowerW / ch.noisePowerW : 1e6;
      const postSnrLin = Math.pow(10, fidelity.measuredSnrDb / 10);

      rows.push({
        schemeId: s.id,
        label: s.label,
        bandwidthHz: mod.carsonBandwidthHz,
        txPowerW: mod.totalPower,
        carrierPowerW: 0,
        sidebandPowerW: mod.totalPower,
        powerEfficiencyPct: 100,
        rxSignalPowerW: ch.outputSignalPowerW,
        noisePowerInBandW: ch.noisePowerW,
        preDetectionSnrDb: ch.measuredSnrDb,
        postDetectionSnrDb: fidelity.measuredSnrDb,
        theoreticalFom,
        measuredFom: preSnrLin > 1e-9 ? postSnrLin / preSnrLin : theoreticalFom,
        rmse: fidelity.rmse,
        correlation: fidelity.correlation,
        recoveredSamples: dem.recovered,
      });
    }
  }

  return rows;
}
