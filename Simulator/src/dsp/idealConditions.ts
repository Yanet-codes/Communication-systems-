import {
  ActiveModulationFamily,
  ActiveSignal,
  AmConfig,
  AngleConfig,
  ChannelConfig,
  RxArchConfig,
} from '../types/sim';

export function buildIdealChannelConfig(base?: Partial<ChannelConfig>): ChannelConfig {
  return {
    ...(base as ChannelConfig),
    attenuationDb: 0,
    gainDb: 0,
    outage: false,
    awgnEnabled: false,
    awgnSnrDb: base?.awgnSnrDb ?? 22,
    thermalEnabled: false,
    thermalTempK: base?.thermalTempK ?? 290,
    thermalBandwidthHz: base?.thermalBandwidthHz ?? 4000,
    bandLimitedNoiseEnabled: false,
    bandLimitedLowHz: base?.bandLimitedLowHz ?? 800,
    bandLimitedHighHz: base?.bandLimitedHighHz ?? 2200,
    bandLimitedPowerDbw: base?.bandLimitedPowerDbw ?? -25,
    impulseEnabled: false,
    impulseProb: base?.impulseProb ?? 0.004,
    impulseAmp: base?.impulseAmp ?? 1.2,
    coloredNoiseEnabled: false,
    coloredNoiseType: base?.coloredNoiseType ?? 'pink',
    coloredNoiseRms: base?.coloredNoiseRms ?? 0.08,
    singleToneEnabled: false,
    singleToneFreqHz: base?.singleToneFreqHz ?? 1200,
    singleToneAmp: base?.singleToneAmp ?? 0.25,
    multiToneEnabled: false,
    multiToneFreqsHz: base?.multiToneFreqsHz ?? [950, 1450],
    multiToneAmp: base?.multiToneAmp ?? 0.2,
    propagationDelayMs: 0,
    multipathEnabled: false,
    multipathTaps: base?.multipathTaps ?? [
      { id: 'tap1', gain: 0.45, delayMs: 2.5 },
      { id: 'tap2', gain: -0.25, delayMs: 5.0 },
    ],
    ltiDistortionEnabled: false,
    ltiCutoffHz: base?.ltiCutoffHz ?? 2500,
    ltiPhaseDistortion: base?.ltiPhaseDistortion ?? 0.25,
    dopplerShiftHz: 0,
    txPaCubicCoeff: 0,
    txCarrierLeakagePct: 0,
    txFreqErrorHz: 0,
    txPhaseNoiseStdRad: 0,
    txIqGainErrPct: 0,
    txIqPhaseErrDeg: 0,
    rxCfoHz: 0,
    rxPhaseOffsetDeg: 0,
    loPhaseNoiseStdRad: 0,
    filterMismatchRatio: 1.0,
    nonlinearDistortion: 0,
    clockErrorPpm: 0,
    noiseSeed: base?.noiseSeed ?? 4217,
  };
}

export function isChannelIdeal(c: ChannelConfig): boolean {
  return (
    c.attenuationDb === 0 &&
    c.gainDb === 0 &&
    !c.outage &&
    !c.awgnEnabled &&
    !c.thermalEnabled &&
    !c.bandLimitedNoiseEnabled &&
    !c.impulseEnabled &&
    !c.coloredNoiseEnabled &&
    !c.singleToneEnabled &&
    !c.multiToneEnabled &&
    c.propagationDelayMs === 0 &&
    !c.multipathEnabled &&
    !c.ltiDistortionEnabled &&
    Math.abs(c.dopplerShiftHz) <= 0.05 &&
    (c.txPaCubicCoeff ?? 0) === 0 &&
    (c.txCarrierLeakagePct ?? 0) === 0 &&
    (c.txFreqErrorHz ?? 0) === 0 &&
    (c.txPhaseNoiseStdRad ?? 0) === 0 &&
    (c.txIqGainErrPct ?? 0) === 0 &&
    (c.txIqPhaseErrDeg ?? 0) === 0 &&
    c.rxCfoHz === 0 &&
    c.rxPhaseOffsetDeg === 0 &&
    c.loPhaseNoiseStdRad === 0 &&
    Math.abs(c.filterMismatchRatio - 1.0) <= 1e-6 &&
    c.nonlinearDistortion <= 0.01 &&
    Math.abs(c.clockErrorPpm) <= 1
  );
}

/**
 * One-shot realistic-conditions preset setting typical mild TX, channel, and RX impairments
 * without retuning carrier frequency, IF, filters, or sample rate.
 */
export function computeRealisticChannelConfig(base: ChannelConfig): ChannelConfig {
  return {
    ...base,
    awgnEnabled: true,
    awgnSnrDb: 20,
    attenuationDb: 6,
    propagationDelayMs: 1,
    nonlinearDistortion: 0.05,
    clockErrorPpm: 20,
    txPaCubicCoeff: -0.05,
    txCarrierLeakagePct: 2,
    txFreqErrorHz: 3,
    txPhaseNoiseStdRad: 0.002,
    txIqGainErrPct: 2,
    txIqPhaseErrDeg: 2,
    rxCfoHz: 2,
    rxPhaseOffsetDeg: 10,
    loPhaseNoiseStdRad: 0.002,
    filterMismatchRatio: 1.1,
  };
}

/** Realistic TX and channel impairment preset for FM (additive over base; leaves RX/filter/IQ fields as-is). */
export function computeRealisticFmChannelConfig(base: ChannelConfig): ChannelConfig {
  return {
    ...base,
    awgnEnabled: true,
    awgnSnrDb: 12,
    attenuationDb: 6,
    propagationDelayMs: 1,
    nonlinearDistortion: 0.05,
    clockErrorPpm: 20,
    txPaCubicCoeff: -0.05,
    txCarrierLeakagePct: 2,
    txFreqErrorHz: 3,
    txPhaseNoiseStdRad: 0.002,
    txIqGainErrPct: 0,
    txIqPhaseErrDeg: 0,
  };
}

/** Realistic TX and channel impairment preset for PM (additive over base; leaves RX/filter/IQ fields as-is). */
export function computeRealisticPmChannelConfig(base: ChannelConfig): ChannelConfig {
  return {
    ...base,
    awgnEnabled: true,
    awgnSnrDb: 15,
    attenuationDb: 6,
    propagationDelayMs: 1,
    nonlinearDistortion: 0.05,
    clockErrorPpm: 20,
    txPaCubicCoeff: -0.05,
    txCarrierLeakagePct: 2,
    txFreqErrorHz: 1,
    txPhaseNoiseStdRad: 0.002,
    txIqGainErrPct: 0,
    txIqPhaseErrDeg: 0,
  };
}

/** Deep-copies a ChannelConfig so nested arrays/taps are never shared by reference. */
export function cloneChannelConfig(cfg: ChannelConfig): ChannelConfig {
  return {
    ...cfg,
    multiToneFreqsHz: [cfg.multiToneFreqsHz[0], cfg.multiToneFreqsHz[1]],
    multipathTaps: cfg.multipathTaps.map((t) => ({ ...t })),
  };
}

/** Returns neutral ideal channel config when Ideal is on without mutating tabCfg; otherwise returns tabCfg itself. */
export function resolveTabChannelConfig(tabCfg: ChannelConfig, idealOn: boolean): ChannelConfig {
  return idealOn ? buildIdealChannelConfig(tabCfg) : tabCfg;
}

export interface IdealSystemInput {
  activeSignal: Pick<ActiveSignal, 'sampleRate' | 'estimatedBandwidth' | 'fundamentalFreq' | 'sourceKind'>;
  modFamily: ActiveModulationFamily;
  amCfg: AmConfig;
  angleCfg: AngleConfig;
  channelCfg: ChannelConfig;
  rxArchCfg: RxArchConfig;
}

export interface IdealSystemResolution {
  amCfg: AmConfig;
  angleCfg: AngleConfig;
  channelCfg: ChannelConfig;
  rxArchCfg: RxArchConfig;
  adjustedSummary: string[];
  architectureNotes: string[];
}

function roundToStep(val: number, step: number): number {
  return Math.round(val / step) * step;
}

/**
 * Computes a complete, theoretically consistent ideal end-to-end configuration
 * (Ideal Transmitter + Transparent Channel + Ideal Synchronized & Bandwidth-Matched Receiver)
 * for the active signal, modulation scheme, and receiver architecture.
 */
export function computeIdealSystemConfigs(input: IdealSystemInput): IdealSystemResolution {
  const { activeSignal, modFamily, amCfg, angleCfg, channelCfg, rxArchCfg } = input;
  const fs = Math.max(1000, activeSignal.sampleRate);
  const msgBw = Math.max(20, activeSignal.estimatedBandwidth);
  const fmEff = Math.max(1, activeSignal.fundamentalFreq);

  const adjustedSummary: string[] = [];
  const architectureNotes: string[] = [];

  // 1. Perfect Transparent Channel (r(t) = s(t))
  const nextChannel = buildIdealChannelConfig(channelCfg);

  // 2. Ideal AM-Family TX & RX Configuration
  let amDemodMethod = amCfg.demodMethod;
  if (amCfg.scheme !== 'am' && amDemodMethod === 'envelope') {
    amDemodMethod = 'coherent';
    adjustedSummary.push(`Demodulator switched from Envelope to Coherent for ${amCfg.scheme.toUpperCase()}`);
  }
  if (amCfg.scheme === 'ssb-sc' && (amDemodMethod === 'squaring' || amDemodMethod === 'costas')) {
    amDemodMethod = 'coherent';
    adjustedSummary.push('Demodulator set to Coherent for SSB-SC phase fidelity');
  }

  let amMu = amCfg.modulationIndex;
  if (amCfg.scheme === 'am' && amDemodMethod === 'envelope' && (amMu > 0.9 || amMu < 0.2)) {
    amMu = 0.75;
    adjustedSummary.push(`AM modulation index adjusted to μ = ${amMu} (non-overmodulated)`);
  }

  const amAc = amCfg.carrierAmplitude > 0.1 ? amCfg.carrierAmplitude : 1.0;

  const foldAlias = (freq: number): number => {
    const modFs = Math.abs(freq % fs);
    return modFs > fs * 0.5 ? fs - modFs : modFs;
  };

  const isCleanEnvelopeCarrier = (fcCand: number): boolean => {
    for (const k of [2, 3, 4, 5, 6]) {
      const alias = foldAlias(k * fcCand);
      if (alias > 1e-3 && alias < msgBw * 1.85) return false;
    }
    return true;
  };

  // Carrier frequency bounds for AM family
  const minAmFcSideband =
    amCfg.scheme === 'vsb'
      ? Math.max(200, (msgBw + amCfg.vsbVestigeHz) * 1.35)
      : Math.max(200, msgBw * 1.65);
  const minAmFcEnv =
    amCfg.scheme === 'am' && amDemodMethod === 'envelope'
      ? Math.max(minAmFcSideband, msgBw * 4.4, fmEff * 10)
      : minAmFcSideband;

  // Squaring loop creates 2*fc, which must remain below Nyquist (fs/2)
  const maxAmFc =
    amDemodMethod === 'squaring'
      ? Math.max(100, fs * 0.22 - msgBw * 0.5)
      : amCfg.scheme === 'am' && amDemodMethod === 'envelope'
        ? Math.max(150, fs * 0.38 - msgBw * 0.6)
        : Math.max(150, fs * 0.44 - msgBw * 1.15);
  const targetMinAmFc = Math.min(maxAmFc, minAmFcEnv);
  let amFc = amCfg.carrierFrequency;
  if (amFc < targetMinAmFc || amFc > maxAmFc) {
    amFc = Math.round(Math.min(maxAmFc, Math.max(targetMinAmFc, amFc)) / 10) * 10;
    amFc = Math.max(100, amFc);
    adjustedSummary.push(`AM carrier tuned to f_c = ${amFc} Hz for ${msgBw.toFixed(0)} Hz signal BW`);
  }
  if (amCfg.scheme === 'am' && amDemodMethod === 'envelope' && !isCleanEnvelopeCarrier(amFc)) {
    const startFc = Math.round(targetMinAmFc / 50) * 50;
    for (let cand = startFc; cand <= maxAmFc; cand += 50) {
      if (isCleanEnvelopeCarrier(cand)) {
        amFc = cand;
        adjustedSummary.push(`AM envelope carrier shifted to beat-free f_c = ${amFc} Hz`);
        break;
      }
    }
  }

  // Optimal Envelope Detector RC (1.5/fc < RC < tauMax)
  let nextEnvR = amCfg.envR;
  let nextEnvC = amCfg.envC;
  if (amCfg.scheme === 'am' && amDemodMethod === 'envelope') {
    const tauMin = 1.5 / Math.max(1, amFc);
    const muEff = Math.min(0.95, Math.max(0.1, amMu));
    const fmSlope = Math.max(fmEff, msgBw * 0.38);
    const tauMax = Math.sqrt(Math.max(0.01, 1 - muEff * muEff)) / (2 * Math.PI * fmSlope * muEff);
    const idealRc =
      tauMax > tauMin * 1.1
        ? Math.sqrt(tauMin * tauMax * 0.85)
        : Math.max(1e-5, Math.min(tauMax * 0.85, tauMin * 1.1));

    const curRc = amCfg.envR * amCfg.envC;
    if (curRc < tauMin * 1.05 || curRc > tauMax * 0.85) {
      const targetC =
        idealRc > 1.5e-3 ? 1.0e-6 : idealRc > 3e-4 ? 0.5e-6 : idealRc > 4e-5 ? 0.1e-6 : 0.02e-6;
      nextEnvR = Math.max(100, Math.min(20000, roundToStep(idealRc / targetC, 50)));
      nextEnvC = Math.max(0.01e-6, Math.min(5.0e-6, Number((idealRc / nextEnvR).toPrecision(3))));
      adjustedSummary.push(`Envelope RC tuned to R=${nextEnvR} Ω, C=${(nextEnvC * 1e6).toFixed(3)} μF`);
    }
  }

  const nextAm: AmConfig = {
    ...amCfg,
    demodMethod: amDemodMethod,
    carrierAmplitude: amAc,
    carrierFrequency: amFc,
    modulationIndex: amMu,
    envR: nextEnvR,
    envC: nextEnvC,
    diodeDrop: 0,
    rxPhaseErrorDeg: 0,
    rxFreqOffsetHz: 0,
    pllLoopGain: Math.max(1.0, amCfg.pllLoopGain),
    pllDamping: 0.707,
  };

  // 3. Ideal Angle (FM / PM) TX & RX Configuration
  const angleAc = angleCfg.carrierAmplitude > 0.1 ? angleCfg.carrierAmplitude : 1.0;
  let freqDev = angleCfg.freqDeviationHz;
  let phaseDev = angleCfg.phaseDeviationRad;
  const maxHalfCarson = fs * 0.19;

  if (angleCfg.scheme === 'fm') {
    const maxSafeFmDev = Math.max(50, roundToStep(Math.max(50, maxHalfCarson - msgBw * 1.25), 10));
    const minIdealFmDev = Math.min(maxSafeFmDev, Math.round(msgBw * 1.05 / 10) * 10);
    if (freqDev < minIdealFmDev) {
      freqDev = minIdealFmDev;
      adjustedSummary.push(`FM Δf raised to ${freqDev} Hz (β ≥ 1.0) for ${msgBw.toFixed(0)} Hz signal fidelity`);
    } else if (freqDev + msgBw * 1.25 > maxHalfCarson) {
      freqDev = maxSafeFmDev;
      adjustedSummary.push(`FM Δf matched to ${freqDev} Hz for Nyquist margin`);
    }
  }
  if (angleCfg.scheme === 'pm') {
    const pmWrapCap = activeSignal.sourceKind === 'video' ? 2.2 : 8.0;
    const pmNyqCap = Math.max(0.2, (maxHalfCarson - msgBw * 1.25) / msgBw);
    const pmCap = Math.min(pmWrapCap, pmNyqCap);
    if (phaseDev > pmCap) {
      phaseDev = Math.max(0.2, Number(pmCap.toPrecision(2)));
      adjustedSummary.push(`PM k_p matched to ${phaseDev} rad for unwrap & Nyquist margin`);
    }
  }

  const angleCarsonHalf =
    angleCfg.scheme === 'fm' ? freqDev + msgBw * 1.3 : phaseDev * msgBw + msgBw * 1.3;
  const maxAngleFc = Math.max(200, fs * 0.45 - angleCarsonHalf);
  const minAngleFc = Math.min(maxAngleFc, Math.max(300, angleCarsonHalf * 1.35, msgBw * 2.5));
  let angleFc = angleCfg.carrierFrequency;
  if (angleFc < minAngleFc || angleFc > maxAngleFc) {
    angleFc = Math.round(Math.min(maxAngleFc, Math.max(minAngleFc, angleFc)) / 10) * 10;
    angleFc = Math.max(200, angleFc);
    adjustedSummary.push(`Angle carrier tuned to f_c = ${angleFc} Hz (Carson BW)`);
  }

  const minPllBw = Math.min(fs * 0.095, Math.max(180, msgBw * 2.0));
  const maxStablePllBw = Math.round(fs * 0.1);
  const nextPllBw = Math.min(maxStablePllBw, Math.max(angleCfg.pllBandwidthHz, Math.round(minPllBw)));

  // Ensure Armstrong narrowband approximation stays clean if selected
  const beta = angleCfg.scheme === 'fm' ? freqDev / msgBw : phaseDev;
  const minArmMult = angleCfg.fmGenMethod === 'armstrong-indirect' ? Math.max(angleCfg.armstrongMultiplier, Math.ceil(beta / 0.3)) : angleCfg.armstrongMultiplier;

  const nextAngle: AngleConfig = {
    ...angleCfg,
    carrierAmplitude: angleAc,
    carrierFrequency: angleFc,
    freqDeviationHz: freqDev,
    phaseDeviationRad: phaseDev,
    pllBandwidthHz: nextPllBw,
    pllDamping: 0.707,
    armstrongMultiplier: Math.min(32, Math.max(1, minArmMult)),
  };

  // 4. Ideal Receiver Front-End & Architecture Bandwidths
  let rfHalfBw =
    modFamily === 'am'
      ? (nextAm.scheme === 'vsb' ? Math.max(msgBw, nextAm.vsbVestigeHz) : msgBw) * 1.3
      : (nextAngle.scheme === 'fm' ? nextAngle.freqDeviationHz : nextAngle.phaseDeviationRad * msgBw) + msgBw * 1.3;

  let activeFc = modFamily === 'am' ? nextAm.carrierFrequency : nextAngle.carrierFrequency;

  const nextPreselectorQ = Math.max(rxArchCfg.rfPreselectorQ, 60);
  const nextPreselectorBw = Math.min(
    Math.round(fs * 0.85),
    Math.ceil(Math.max(400, rfHalfBw * 2.4) / 50) * 50
  );

  let nextIfBw = rxArchCfg.ifFilterBwHz;
  let nextIfFreq = rxArchCfg.ifFrequencyHz;
  let nextLoInjection = rxArchCfg.loInjection;

  const isSuperhetPlanValid = (
    candFc: number,
    candIf: number,
    candLoSide: 'high-side' | 'low-side',
    halfRf: number,
    halfIf: number
  ): boolean => {
    if (candFc - halfRf < 80 || candFc + halfRf > fs * 0.47) return false;
    if (candIf - halfIf * 1.15 < 50 || candIf + halfIf * 1.15 > fs * 0.46) return false;
    if (modFamily === 'am' && nextAm.scheme === 'am' && nextAm.demodMethod === 'envelope' && !isCleanEnvelopeCarrier(candIf)) {
      return false;
    }
    const lo = candLoSide === 'high-side' ? candFc + candIf : candFc - candIf;
    if (lo < 80 || lo > fs * 0.48) return false;
    const sumCenter = candFc + lo;
    const ifLow = candIf - halfIf * 1.18;
    const ifHigh = candIf + halfIf * 1.18;
    // Sample 7 points across the mixer sum band [sumCenter - halfRf, sumCenter + halfRf] and check both direct and Nyquist-folded positions
    for (let s = 0; s <= 6; s++) {
      const fSum = sumCenter - halfRf + (2 * halfRf * s) / 6;
      const fFold = foldAlias(fSum);
      if (fFold >= ifLow && fFold <= ifHigh) return false;
    }
    return true;
  };

  if (rxArchCfg.architecture === 'direct-conversion') {
    const bbNeeded = modFamily === 'angle' ? rfHalfBw : msgBw * 1.35;
    nextIfBw = Math.min(
      Math.round(fs * 0.85),
      Math.ceil(Math.max(300, bbNeeded * 2.6) / 50) * 50
    );
    if (modFamily === 'angle') {
      architectureNotes.push(
        'Direct-conversion (single real mixer) folds positive and negative FM/PM frequency deviations around 0 Hz; I/Q quadrature zero-IF or superheterodyne is theoretically required for distortionless angle demodulation.'
      );
    }
  } else {
    // Superheterodyne: size IF BW >= 2.4 * rfHalfBw and guarantee alias-free LO + IF placement
    const computeIfBounds = (halfRf: number) => {
      const idealBw = Math.ceil(Math.max(300, halfRf * 2.4) / 50) * 50;
      const bw = Math.min(Math.round(fs * 0.4), idealBw);
      const hIf = bw * 0.5;
      const minEnvIf =
        modFamily === 'am' && nextAm.scheme === 'am' && nextAm.demodMethod === 'envelope'
          ? Math.max(500, msgBw * 4.4, fmEff * 20)
          : 0;
      const maxIf = Math.max(150, Math.floor((fs * 0.44 - hIf * 1.15) / 50) * 50);
      const minIf = Math.min(maxIf, Math.ceil(Math.max(hIf * 1.2 + 50, minEnvIf) / 50) * 50);
      return { bw, hIf, minIf, maxIf, idealBw };
    };

    let ifBounds = computeIfBounds(rfHalfBw);
    nextIfBw = ifBounds.bw;
    nextIfFreq = Math.max(ifBounds.minIf, Math.min(ifBounds.maxIf, nextIfFreq));

    if (!isSuperhetPlanValid(activeFc, nextIfFreq, nextLoInjection, rfHalfBw, ifBounds.hIf)) {
      // Search for a valid alias-free (fc, ifFreq, loInjection) plan prioritizing minimal user delta
      let found: { fc: number; ifFreq: number; loSide: 'high-side' | 'low-side' } | null = null;
      const loSides: Array<'high-side' | 'low-side'> =
        nextLoInjection === 'high-side' ? ['high-side', 'low-side'] : ['low-side', 'high-side'];

      const stepIf = Math.max(50, roundToStep((ifBounds.maxIf - ifBounds.minIf) / 14, 50));
      const ifCandidates: number[] = [nextIfFreq];
      for (let f = ifBounds.minIf; f <= ifBounds.maxIf; f += stepIf) {
        ifCandidates.push(Math.round(f / 50) * 50);
      }

      const fcMin = modFamily === 'am' ? targetMinAmFc : minAngleFc;
      const fcMax = modFamily === 'am' ? maxAmFc : maxAngleFc;
      const stepFc = Math.max(50, roundToStep((fcMax - fcMin) / 16, 50));
      const fcCandidates: number[] = [activeFc];
      for (let f = fcMin; f <= fcMax; f += stepFc) {
        fcCandidates.push(Math.round(f / 50) * 50);
      }

      // First try keeping activeFc, then try searching fcCandidates
      outerSearch: for (const candFc of fcCandidates) {
        for (const candLo of loSides) {
          for (const candIf of ifCandidates) {
            if (isSuperhetPlanValid(candFc, candIf, candLo, rfHalfBw, ifBounds.hIf)) {
              found = { fc: candFc, ifFreq: candIf, loSide: candLo };
              break outerSearch;
            }
          }
        }
      }

      // Fallback for wideband FM/PM where rfHalfBw leaves no guard margin: slightly tighten deviation
      if (!found && modFamily === 'angle') {
        for (const scaleDev of [0.75, 0.55, 0.4, 0.3]) {
          const reducedDev =
            nextAngle.scheme === 'fm'
              ? Math.max(50, roundToStep(nextAngle.freqDeviationHz * scaleDev, 50))
              : nextAngle.freqDeviationHz;
          const reducedKp =
            nextAngle.scheme === 'pm'
              ? Math.max(0.25, Number((nextAngle.phaseDeviationRad * scaleDev).toPrecision(2)))
              : nextAngle.phaseDeviationRad;
          const testRfHalf =
            (nextAngle.scheme === 'fm' ? reducedDev : reducedKp * msgBw) + msgBw * 1.3;
          const testBounds = computeIfBounds(testRfHalf);
          const testMinFc = Math.min(fs * 0.45 - testRfHalf, Math.max(300, testRfHalf * 1.2));
          const testMaxFc = Math.max(testMinFc, fs * 0.45 - testRfHalf);
          for (let candFc = testMinFc; candFc <= testMaxFc; candFc += Math.max(100, stepFc)) {
            for (const candLo of loSides) {
              for (let candIf = testBounds.minIf; candIf <= testBounds.maxIf; candIf += Math.max(100, stepIf)) {
                if (isSuperhetPlanValid(candFc, candIf, candLo, testRfHalf, testBounds.hIf)) {
                  if (nextAngle.scheme === 'fm') {
                    nextAngle.freqDeviationHz = reducedDev;
                    adjustedSummary.push(`FM Δf tuned to ${reducedDev} Hz for alias-free Superhet IF`);
                  } else {
                    nextAngle.phaseDeviationRad = reducedKp;
                    adjustedSummary.push(`PM k_p tuned to ${reducedKp} rad for alias-free Superhet IF`);
                  }
                  rfHalfBw = testRfHalf;
                  ifBounds = testBounds;
                  nextIfBw = testBounds.bw;
                  found = { fc: Math.round(candFc / 50) * 50, ifFreq: Math.round(candIf / 50) * 50, loSide: candLo };
                  break;
                }
              }
              if (found) break;
            }
            if (found) break;
          }
          if (found) break;
        }
      }

      if (found) {
        if (found.fc !== activeFc) {
          activeFc = found.fc;
          if (modFamily === 'am') nextAm.carrierFrequency = activeFc;
          else nextAngle.carrierFrequency = activeFc;
          adjustedSummary.push(`Carrier f_c tuned to ${activeFc} Hz for alias-free Superhet mixer`);
        }
        if (found.ifFreq !== rxArchCfg.ifFrequencyHz) {
          nextIfFreq = found.ifFreq;
          adjustedSummary.push(`Superhet IF set to f_IF = ${nextIfFreq} Hz, BW = ${nextIfBw} Hz`);
        }
        if (found.loSide !== nextLoInjection) {
          nextLoInjection = found.loSide;
          adjustedSummary.push(`LO injection set to ${nextLoInjection} to avoid mixer sum aliasing`);
        }
      }
    } else if (nextIfFreq !== rxArchCfg.ifFrequencyHz || nextIfBw !== rxArchCfg.ifFilterBwHz) {
      adjustedSummary.push(`Superhet IF set to f_IF = ${nextIfFreq} Hz, BW = ${nextIfBw} Hz`);
    }

    // Re-match Envelope RC against actual IF carrier when Superhet feeds an Envelope Detector
    if (modFamily === 'am' && nextAm.scheme === 'am' && nextAm.demodMethod === 'envelope') {
      const ifTauMin = 1.5 / Math.max(1, nextIfFreq);
      const muEff = Math.min(0.95, Math.max(0.1, nextAm.modulationIndex));
      const fmSlope = Math.max(fmEff, msgBw * 0.38);
      const ifTauMax = Math.sqrt(Math.max(0.01, 1 - muEff * muEff)) / (2 * Math.PI * fmSlope * muEff);
      const curRc = nextAm.envR * nextAm.envC;
      if (curRc < ifTauMin * 1.02 || curRc > ifTauMax * 0.88) {
        const idealRc =
          ifTauMax > ifTauMin * 1.05
            ? Math.sqrt(ifTauMin * ifTauMax * 0.85)
            : Math.max(1e-5, Math.min(ifTauMax * 0.85, ifTauMin * 1.02));
        const targetC =
          idealRc > 1.5e-3 ? 1.0e-6 : idealRc > 3e-4 ? 0.5e-6 : idealRc > 4e-5 ? 0.1e-6 : 0.02e-6;
        nextAm.envR = Math.max(100, Math.min(20000, roundToStep(idealRc / targetC, 50)));
        nextAm.envC = Math.max(0.01e-6, Math.min(5.0e-6, Number((idealRc / nextAm.envR).toPrecision(3))));
      }
    }

    if (ifBounds.idealBw > fs * 0.4) {
      architectureNotes.push(
        `Signal RF bandwidth (${(rfHalfBw * 2).toFixed(0)} Hz) approaches superheterodyne Nyquist limit at f_s = ${fs} Hz; IF bandwidth clamped to ${nextIfBw} Hz.`
      );
    }
  }

  if (nextPreselectorBw !== rxArchCfg.rfPreselectorBwHz || nextIfBw !== rxArchCfg.ifFilterBwHz) {
    adjustedSummary.push(`RX Preselector BW = ${nextPreselectorBw} Hz, IF/Baseband BW = ${nextIfBw} Hz`);
  }

  const nextRxArch: RxArchConfig = {
    ...rxArchCfg,
    ifFrequencyHz: nextIfFreq,
    loInjection: nextLoInjection,
    rfPreselectorBwHz: nextPreselectorBw,
    rfPreselectorQ: nextPreselectorQ,
    ifFilterBwHz: nextIfBw,
    agcEnabled: true,
    agcTargetRms: rxArchCfg.agcTargetRms > 0.1 ? rxArchCfg.agcTargetRms : 0.7,
    imageInterfererEnabled: false,
  };

  return {
    amCfg: nextAm,
    angleCfg: nextAngle,
    channelCfg: nextChannel,
    rxArchCfg: nextRxArch,
    adjustedSummary,
    architectureNotes,
  };
}
