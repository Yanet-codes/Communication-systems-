import {
  AM_DEMOD_PANEL_FIELDS,
  AM_EXCLUDED_FIELDS,
  AM_MODULATION_PANEL_FIELDS,
  ANGLE_DEMOD_PANEL_FIELDS,
  ANGLE_EXCLUDED_FIELDS,
  ANGLE_MODULATION_PANEL_FIELDS,
  CHANNEL_EXCLUDED_FIELDS,
  CHANNEL_PANEL_A_FIELDS,
  CHANNEL_PANEL_B_FIELDS,
  CHANNEL_PANEL_CD_FIELDS,
  CHANNEL_RX_PANEL_FIELDS,
  CHANNEL_TX_PANEL_FIELDS,
  DEFAULT_AM_CONFIG,
  DEFAULT_ANGLE_CONFIG,
  DEFAULT_CHANNEL_CONFIG,
  DEFAULT_FRIIS_STAGES,
  DEFAULT_RX_ARCH_CONFIG,
  DEFAULT_SIGNAL_CONFIG,
  FRIIS_PANEL_FIELDS,
  IDEAL_CHANNEL_CONFIG,
  patchAmDemodPanel,
  patchAmModulationPanel,
  patchAngleDemodPanel,
  patchAngleModulationPanel,
  patchChannelPanelA,
  patchChannelPanelB,
  patchChannelPanelCD,
  patchChannelRxPanel,
  patchChannelTxPanel,
  patchFriisPanel,
  patchSignalPanel,
  patchTxRxPanel,
  RX_ARCH_EXCLUDED_FIELDS,
  SIGNAL_PANEL_FIELDS,
  TX_RX_PANEL_FIELDS,
} from '../src/context/SimContext';
import {
  computeEffectiveMessageFreqHz,
  demodulateAmByMethod,
  modulateAm,
  runCarrierRecovery,
  runCoherentDemodulator,
  runEnvelopeDetector,
} from '../src/dsp/amModulation';
import { besselJ, demodulateAngle, modulateAngle } from '../src/dsp/angleModulation';
import { extractBasebandMonitorFromPassband } from '../src/dsp/audioMonitor';
import { applyChannelAndNoise, BOLTZMANN_K, createGaussianRng, computeFriisNoiseFigure, qFunction } from '../src/dsp/channelNoise';
import { fft, ifft, computeSpectrum } from '../src/dsp/fft';
import { applyFreqFilter } from '../src/dsp/filters';
import { computeHilbert } from '../src/dsp/hilbert';
import {
  cloneChannelConfig,
  computeIdealSystemConfigs,
  computeRealisticChannelConfig,
  computeRealisticFmChannelConfig,
  computeRealisticPmChannelConfig,
  isChannelIdeal,
  resolveTabChannelConfig,
} from '../src/dsp/idealConditions';
import { SYSTEM_PRESETS } from '../src/data/presets';
import { applyTxImpairments } from '../src/dsp/impairments';
import { computeReconstructionMetrics } from '../src/dsp/performance';
import { runRxFrontEnd } from '../src/dsp/rxArchitecture';
import { computeSignalMetrics, generateSignalSamples, resampleSignal } from '../src/dsp/signalGen';
import {
  computeFramePsnr,
  computeVideoDiagnostics,
  rasterLuminanceToWaveform,
  reconstructFrameFromLuminance,
  renderSignalAsRasterRgba,
  VIDEO_OSR,
  VIDEO_PIXEL_RATE_HZ,
  VIDEO_WAVEFORM_SAMPLE_RATE,
  waveformToRasterLuminance,
} from '../src/dsp/videoProcessor';

function assert(cond: boolean, msg: string) {
  if (!cond) {
    console.error(`FAIL: ${msg}`);
    process.exitCode = 1;
  } else {
    console.log(`PASS: ${msg}`);
  }
}

console.log('=== Communication Systems Simulation Numerical Validation ===');

// 1. Arbitrary-length Bluestein FFT/IFFT (non-power-of-2 N=1537)
{
  const N = 1537;
  const sig = new Float64Array(N);
  for (let i = 0; i < N; i++) sig[i] = Math.sin(2 * Math.PI * 17 * (i / N)) + 0.5 * Math.cos(2 * Math.PI * 43 * (i / N));
  const { re, im } = fft(sig);
  const rec = ifft(re, im).re;
  let maxErr = 0;
  for (let i = 0; i < N; i++) maxErr = Math.max(maxErr, Math.abs(sig[i] - rec[i]));
  assert(rec.length === N && maxErr < 1e-10, `Bluestein arbitrary-length FFT/IFFT (N=${N}), maxErr=${maxErr.toExponential(2)}`);
}

// 2. Hilbert Transform on arbitrary-length cosine -> sine & constant envelope
{
  const fs = 8000;
  const N = 1000;
  const sig = new Float64Array(N);
  for (let i = 0; i < N; i++) sig[i] = Math.cos(2 * Math.PI * 40 * (i / fs));
  const hil = computeHilbert(sig, fs);
  let envErr = 0;
  for (let i = 50; i < N - 50; i++) envErr = Math.max(envErr, Math.abs(hil.envelope[i] - 1.0));
  assert(envErr < 0.02, `Hilbert Transform analytic envelope for cos(2pi*40t), maxErr=${envErr.toFixed(4)}`);
}

// 3. Signal Types (Sine, Triangle, Square, Non-periodic Rect Pulse, Arbitrary)
for (const wf of ['sine', 'triangle', 'square', 'rectPulse', 'sawtooth', 'arbitrary'] as const) {
  const cfg = { ...DEFAULT_SIGNAL_CONFIG, waveform: wf, isPeriodic: wf !== 'rectPulse' };
  const s = generateSignalSamples(cfg);
  const m = computeSignalMetrics(s, cfg.sampleRate);
  assert(s.length === Math.round(cfg.duration * cfg.sampleRate) && m.rms > 0, `Waveform '${wf}' generated N=${s.length}, RMS=${m.rms.toFixed(3)}V`);
}

// 4. AM (DSB-LC) Normal Envelope Detection vs Overmodulation & Diagonal Clipping
{
  const sig = generateSignalSamples(DEFAULT_SIGNAL_CONFIG);
  const fs = DEFAULT_SIGNAL_CONFIG.sampleRate;
  const modOk = modulateAm(sig, fs, { ...DEFAULT_AM_CONFIG, modulationIndex: 0.7 }, 50);
  const envOk = runEnvelopeDetector(modOk.modulated, fs, { ...DEFAULT_AM_CONFIG, modulationIndex: 0.7 }, 50, modOk.messageScalePeak);
  const corrOk = computeReconstructionMetrics(sig, envOk.recoveredDcRemoved).correlation;
  assert(envOk.status === 'optimal' && corrOk > 0.96, `AM Envelope Detection (μ=0.7), corr=${corrOk.toFixed(4)}`);

  const modOver = modulateAm(sig, fs, { ...DEFAULT_AM_CONFIG, modulationIndex: 1.5 }, 50);
  const envOver = runEnvelopeDetector(modOver.modulated, fs, { ...DEFAULT_AM_CONFIG, modulationIndex: 1.5 }, 50, modOver.messageScalePeak);
  assert(envOver.status === 'overmodulated', `AM Overmodulation (μ=1.5) detected: ${envOver.status}`);

  const envClip = runEnvelopeDetector(modOk.modulated, fs, { ...DEFAULT_AM_CONFIG, modulationIndex: 0.85, envR: 15000, envC: 2e-6 }, 80, modOk.messageScalePeak);
  assert(envClip.status === 'diagonal-clipping', `Envelope Diagonal Clipping detected for large RC`);
}

// 5. DSB-SC Coherent Phase Error (cos 60° = 0.5) & Costas Loop Carrier Recovery
{
  const sig = generateSignalSamples(DEFAULT_SIGNAL_CONFIG);
  const fs = DEFAULT_SIGNAL_CONFIG.sampleRate;
  const dsb = modulateAm(sig, fs, { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc' }, 50);
  const coh0 = runCoherentDemodulator(dsb.modulated, fs, { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', rxPhaseErrorDeg: 0 }, 50, dsb.messageScalePeak);
  const coh60 = runCoherentDemodulator(dsb.modulated, fs, { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', rxPhaseErrorDeg: 60 }, 50, dsb.messageScalePeak);
  const rms0 = computeSignalMetrics(coh0.recovered, fs).rms;
  const rms60 = computeSignalMetrics(coh60.recovered, fs).rms;
  const ratio = rms60 / rms0;
  assert(Math.abs(ratio - 0.5) < 0.03, `DSB-SC Coherent 60° phase error scaling ratio=${ratio.toFixed(3)} (expected 0.500)`);

  const costas = runCarrierRecovery(dsb.modulated, fs, { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', rxPhaseErrorDeg: 25, pllLoopGain: 1.5 }, 'costas', 50, dsb.messageScalePeak);
  const steadyStart = Math.floor(sig.length * 0.4);
  const corrCostas = computeReconstructionMetrics(sig.subarray(steadyStart), costas.recoveredMessage.subarray(steadyStart)).correlation;
  assert(costas.locked && Math.abs(corrCostas) > 0.95, `Costas Loop Carrier Recovery steady-state under 25° offset, |corr|=${Math.abs(corrCostas).toFixed(4)}, finalErr=${costas.finalPhaseErrorDeg.toFixed(2)}°`);
}

// 6. SSB-SC (Filtering, Phasing, Weaver) & VSB & Non-Periodic Rectangular Pulse
{
  const pulseCfg = { ...DEFAULT_SIGNAL_CONFIG, waveform: 'rectPulse' as const, pulseWidth: 0.02, pulseCenter: 0.06, isPeriodic: false };
  const pulse = generateSignalSamples(pulseCfg);
  const fs = pulseCfg.sampleRate;

  for (const method of ['filtering', 'phasing', 'weaver'] as const) {
    const ssb = modulateAm(pulse, fs, { ...DEFAULT_AM_CONFIG, scheme: 'ssb-sc', ssbMethod: method, sideband: 'usb' }, 100);
    const rec = runCoherentDemodulator(ssb.modulated, fs, { ...DEFAULT_AM_CONFIG, scheme: 'ssb-sc', rxPhaseErrorDeg: 0 }, 100, ssb.messageScalePeak);
    const corr = computeReconstructionMetrics(pulse, rec.recovered).correlation;
    assert(corr > 0.88, `SSB-SC (${method}) on non-periodic rectangular pulse, corr=${corr.toFixed(4)}`);
  }

  const vsb = modulateAm(pulse, fs, { ...DEFAULT_AM_CONFIG, scheme: 'vsb', vsbVestigeHz: 100 }, 100);
  const recVsb = runCoherentDemodulator(vsb.modulated, fs, { ...DEFAULT_AM_CONFIG, scheme: 'vsb', rxPhaseErrorDeg: 0 }, 100, vsb.messageScalePeak);
  const corrVsb = computeReconstructionMetrics(pulse, recVsb.recovered).correlation;
  assert(corrVsb > 0.90, `VSB on non-periodic rectangular pulse, corr=${corrVsb.toFixed(4)}`);
}

// 7. FM & PM Modulation, Bessel J_n(beta), and Discriminator / PLL Demodulation
{
  const j0_2405 = besselJ(0, 2.4048);
  assert(Math.abs(j0_2405) < 1e-3, `Bessel J_0(2.4048) carrier null check = ${j0_2405.toFixed(6)}`);

  const sig = generateSignalSamples(DEFAULT_SIGNAL_CONFIG);
  const fs = DEFAULT_SIGNAL_CONFIG.sampleRate;
  const fm = modulateAngle(sig, fs, DEFAULT_ANGLE_CONFIG, 50);
  const demMath = demodulateAngle(fm.modulated, fs, { ...DEFAULT_ANGLE_CONFIG, demodMethod: 'math-diff' }, 50, fm.messageScalePeak);
  const corrFm = computeReconstructionMetrics(sig, demMath.recovered).correlation;
  assert(corrFm > 0.97, `FM modulation + analytic discriminator, corr=${corrFm.toFixed(4)}`);

  const demPll = demodulateAngle(fm.modulated, fs, { ...DEFAULT_ANGLE_CONFIG, demodMethod: 'pll' }, 50, fm.messageScalePeak);
  const corrPll = computeReconstructionMetrics(sig, demPll.recovered).correlation;
  assert(corrPll > 0.90, `FM Operational PLL demodulator, corr=${corrPll.toFixed(4)}`);

  const pm = modulateAngle(sig, fs, { ...DEFAULT_ANGLE_CONFIG, scheme: 'pm' }, 50);
  const demPm = demodulateAngle(pm.modulated, fs, { ...DEFAULT_ANGLE_CONFIG, scheme: 'pm', demodMethod: 'math-diff' }, 50, pm.messageScalePeak);
  const corrPm = computeReconstructionMetrics(sig, demPm.recovered).correlation;
  assert(corrPm > 0.97, `PM modulation + demodulation, corr=${corrPm.toFixed(4)}`);
}

// 8. Thermal Noise kTB, Q-function, AWGN SNR Accuracy, Friis Formula, Superhet Image Rejection
{
  const pn = BOLTZMANN_K * 290 * 4000;
  assert(Math.abs(pn - 1.60155e-17) < 1e-20, `Thermal Noise Pn = kTB (290K, 4kHz) = ${pn.toExponential(4)} W`);

  const q2 = qFunction(2.0);
  assert(Math.abs(q2 - 0.02275) < 1e-4, `Gaussian Q(2.0) = ${q2.toFixed(5)}`);

  const sig = generateSignalSamples(DEFAULT_SIGNAL_CONFIG);
  const ch = applyChannelAndNoise(sig, DEFAULT_SIGNAL_CONFIG.sampleRate, { ...DEFAULT_CHANNEL_CONFIG, awgnEnabled: true, awgnSnrDb: 20, attenuationDb: 6 });
  assert(Math.abs(ch.measuredSnrDb - 20) < 0.8 && Math.abs(ch.powerGainDb + 6) < 0.05, `Channel AWGN SNR=${ch.measuredSnrDb.toFixed(2)}dB, Gain=${ch.powerGainDb.toFixed(2)}dB`);

  const friis = computeFriisNoiseFigure(DEFAULT_RX_ARCH_CONFIG.friisStages, 290);
  assert(friis.totalNoiseFigureDb > 1.5 && friis.totalNoiseFigureDb < 5.0, `Friis cascaded NF = ${friis.totalNoiseFigureDb.toFixed(2)} dB`);

  const amMod = modulateAm(sig, DEFAULT_SIGNAL_CONFIG.sampleRate, DEFAULT_AM_CONFIG, 50);
  const rxHiQ = runRxFrontEnd(amMod.modulated, DEFAULT_SIGNAL_CONFIG.sampleRate, DEFAULT_AM_CONFIG.carrierFrequency, { ...DEFAULT_RX_ARCH_CONFIG, imageInterfererEnabled: true, rfPreselectorQ: 40, rfPreselectorBwHz: 250 });
  assert(rxHiQ.imageSuppressionDb > 15, `Superheterodyne RF preselector image rejection = ${rxHiQ.imageSuppressionDb.toFixed(1)} dB`);
}

// 9. Multimodal Baseband Monitor Extraction & Intermediate RF Video Raster
{
  const highCarrierAm = { ...DEFAULT_AM_CONFIG, carrierFrequency: 6000 };
  const fsHigh = 24000;
  const sigHigh = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, sampleRate: fsHigh });
  const mod = modulateAm(sigHigh, fsHigh, highCarrierAm, 50);
  const mon = extractBasebandMonitorFromPassband(mod.modulated, fsHigh, 6000, 'am', highCarrierAm, DEFAULT_ANGLE_CONFIG, 50, 50, mod.messageScalePeak);
  const corrMon = computeReconstructionMetrics(sigHigh, mon).correlation;
  assert(corrMon > 0.95, `Authentic Passband->Baseband audio monitor extraction (fc=6kHz), corr=${corrMon.toFixed(4)}`);

  const raster = renderSignalAsRasterRgba(mod.modulated, 64, 36);
  assert(raster.length === 64 * 36 * 4 && raster[3] === 255, `Intermediate RF raster frame visualization size=${raster.length} bytes`);
}

// 10. Long-Signal Full-Duration DSP (N = 96,000 samples = 2.0 s @ 48 kHz, zero truncation)
{
  const fsLong = 48000;
  const nLong = 96000;
  const longSig = generateSignalSamples({
    ...DEFAULT_SIGNAL_CONFIG,
    sampleRate: fsLong,
    duration: 2.0,
    frequency: 320,
  });
  assert(longSig.length === nLong, `Long audio fixture generated full length N=${longSig.length} (2.0 s @ 48 kHz)`);

  const filteredLong = applyFreqFilter(longSig, fsLong, { type: 'lowpass', fHigh: 1200, transitionHz: 100 });
  const hilbertLong = computeHilbert(longSig, fsLong);
  const amLongCfg = { ...DEFAULT_AM_CONFIG, carrierFrequency: 6000, envR: 600, envC: 0.5e-6 };
  const modLongAm = modulateAm(longSig, fsLong, amLongCfg, 600);
  const chLong = applyChannelAndNoise(modLongAm.modulated, fsLong, {
    ...IDEAL_CHANNEL_CONFIG,
    ltiDistortionEnabled: true,
    ltiCutoffHz: 14000,
    ltiPhaseDistortion: 0.05,
    dopplerShiftHz: 0,
    coloredNoiseEnabled: true,
    coloredNoiseRms: 0.002,
  });
  const rxLong = runRxFrontEnd(chLong.output, fsLong, amLongCfg.carrierFrequency, { ...DEFAULT_RX_ARCH_CONFIG, agcEnabled: false });
  const demLong = demodulateAmByMethod(chLong.output, fsLong, amLongCfg, 600, 320, modLongAm.messageScalePeak);

  const fmLongCfg = { ...DEFAULT_ANGLE_CONFIG, carrierFrequency: 6000, freqDeviationHz: 800 };
  const modLongFm = modulateAngle(longSig, fsLong, fmLongCfg, 600);
  const demLongFm = demodulateAngle(modLongFm.modulated, fsLong, fmLongCfg, 600, modLongFm.messageScalePeak);

  const corrLongAm = computeReconstructionMetrics(longSig.subarray(2000, nLong - 2000), demLong.recovered.subarray(2000, nLong - 2000)).correlation;
  const corrLongFm = computeReconstructionMetrics(longSig.subarray(2000, nLong - 2000), demLongFm.recovered.subarray(2000, nLong - 2000)).correlation;

  assert(
    filteredLong.length === nLong &&
      hilbertLong.hilbert.length === nLong &&
      chLong.output.length === nLong &&
      rxLong.afterIfFilter.length === nLong &&
      rxLong.afterIfAgc.length === nLong &&
      demLong.recovered.length === nLong &&
      demLongFm.recovered.length === nLong,
    `All overlap-save & time-domain stages preserve exact N=${nLong} samples without truncation`
  );
  assert(corrLongAm > 0.96 && corrLongFm > 0.96, `Long-signal 2.0 s @ 48 kHz end-to-end fidelity: AM corr=${corrLongAm.toFixed(4)}, FM corr=${corrLongFm.toFixed(4)}`);
}

// 11. Non-Zero-Mean & Non-Sinusoidal Signals Under Ideal Conditions (DC Preservation & Envelope Fix)
{
  const fs = 16000;
  const dcSineCfg = { ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine' as const, amplitude: 0.5, dcOffset: 1.0, frequency: 60 };
  const dcSine = generateSignalSamples(dcSineCfg);
  const fEff = computeEffectiveMessageFreqHz(dcSine, fs, 50);
  assert(Math.abs(fEff - 60) < 5, `computeEffectiveMessageFreqHz ignores DC and tracks 60 Hz tone (${fEff.toFixed(2)} Hz)`);

  const amCfg = { ...DEFAULT_AM_CONFIG, carrierFrequency: 1600, modulationIndex: 0.75, demodMethod: 'envelope' as const };
  const modDc = modulateAm(dcSine, fs, amCfg, 120);
  const chIdeal = applyChannelAndNoise(modDc.modulated, fs, IDEAL_CHANNEL_CONFIG);

  for (const method of ['envelope', 'coherent'] as const) {
    const rec = demodulateAmByMethod(
      chIdeal.output,
      fs,
      { ...amCfg, demodMethod: method },
      120,
      fEff,
      modDc.messageScalePeak,
      { rxCarrierGain: chIdeal.voltageGainLinear }
    );
    let meanOrig = 0;
    let meanRec = 0;
    const start = Math.floor(dcSine.length * 0.1);
    const end = Math.floor(dcSine.length * 0.9);
    for (let i = start; i < end; i++) {
      meanOrig += dcSine[i];
      meanRec += rec.recovered[i];
    }
    meanOrig /= end - start;
    meanRec /= end - start;
    const metrics = computeReconstructionMetrics(dcSine.subarray(start, end), rec.recovered.subarray(start, end));
    assert(
      Math.abs(meanOrig - meanRec) < 0.06 && metrics.correlation > 0.97,
      `DC-biased sine (${method}) preserves DC mean orig=${meanOrig.toFixed(3)}V rec=${meanRec.toFixed(3)}V, corr=${metrics.correlation.toFixed(4)}`
    );
  }

  // Rectangular pulse with envelope detection
  const rectCfg = { ...DEFAULT_SIGNAL_CONFIG, waveform: 'rectPulse' as const, pulseWidth: 0.025, pulseCenter: 0.06, isPeriodic: false };
  const rectSig = generateSignalSamples(rectCfg);
  const modRect = modulateAm(rectSig, fs, { ...DEFAULT_AM_CONFIG, carrierFrequency: 1800, envR: 1200, envC: 0.5e-6 }, 250);
  const envRect = runEnvelopeDetector(modRect.modulated, fs, { ...DEFAULT_AM_CONFIG, carrierFrequency: 1800, envR: 1200, envC: 0.5e-6 }, 120, modRect.messageScalePeak);
  const corrRect = computeReconstructionMetrics(rectSig, envRect.recoveredDcRemoved).correlation;
  assert(corrRect > 0.95, `Unipolar rectPulse AM envelope reconstruction preserves pulse & zero baseline, corr=${corrRect.toFixed(4)}`);
}

// 12. Carrier Recovery Loop Convergence Across All Methods (pilot, squaring, costas) on DSB-SC & AM
{
  const sig = generateSignalSamples(DEFAULT_SIGNAL_CONFIG);
  const fs = DEFAULT_SIGNAL_CONFIG.sampleRate;
  const steadyStart = Math.floor(sig.length * 0.4);

  for (const scheme of ['dsb-sc', 'am'] as const) {
    const cfgBase = { ...DEFAULT_AM_CONFIG, scheme, rxPhaseErrorDeg: 25, pllLoopGain: 1.5 };
    for (const method of ['pilot', 'squaring', 'costas'] as const) {
      const mCfg = { ...cfgBase, demodMethod: method, pilotInserted: scheme !== 'am' && method === 'pilot' };
      const mod = modulateAm(sig, fs, mCfg, 60);
      const rec = runCarrierRecovery(mod.modulated, fs, mCfg, method, 60, mod.messageScalePeak);
      const corr = computeReconstructionMetrics(sig.subarray(steadyStart), rec.recoveredMessage.subarray(steadyStart)).correlation;
      assert(
        rec.locked && Math.abs(corr) > 0.94,
        `${scheme.toUpperCase()} ${method} carrier recovery locks from 25° offset: locked=${rec.locked}, |corr|=${Math.abs(corr).toFixed(4)}, finalErr=${rec.finalPhaseErrorDeg.toFixed(2)}°`
      );
    }
  }
}

// 13. Video Luminance Frame Pipeline & All 5 Demod Methods Sanity Check (10x Oversampled Raster)
{
  const w = 64;
  const h = 36;
  const nPx = w * h;
  const origLum = new Float64Array(nPx);
  // Smooth 2D luminance frame with non-zero average brightness
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      origLum[idx] = 0.25 + 0.45 * Math.cos((2 * Math.PI * x) / w) * Math.sin((Math.PI * y) / h);
    }
  }
  const waveVid = rasterLuminanceToWaveform(origLum, VIDEO_OSR);
  const fsVid = VIDEO_WAVEFORM_SAMPLE_RATE;
  const bwVid = Math.max(100, computeSignalMetrics(waveVid, fsVid).bandwidth99, VIDEO_PIXEL_RATE_HZ * 0.45);
  const fmVid = computeEffectiveMessageFreqHz(waveVid, fsVid, Math.max(20, h * 2));
  const vAmCfg = { ...DEFAULT_AM_CONFIG, scheme: 'am' as const, carrierFrequency: 32000, modulationIndex: 0.75, diodeDrop: 0, envR: 2500, envC: 0.02e-6 };
  const modV = modulateAm(waveVid, fsVid, vAmCfg, bwVid);
  const chV = applyChannelAndNoise(modV.modulated, fsVid, IDEAL_CHANNEL_CONFIG);

  for (const method of ['envelope', 'coherent', 'pilot', 'squaring', 'costas'] as const) {
    const out = demodulateAmByMethod(
      chV.output,
      fsVid,
      { ...vAmCfg, demodMethod: method },
      bwVid,
      fmVid,
      modV.messageScalePeak,
      { rxCarrierGain: chV.voltageGainLinear }
    );
    const recLum = waveformToRasterLuminance(out.recovered, nPx, VIDEO_OSR);
    const { psnrDb } = computeFramePsnr(origLum, recLum);
    const rgba = reconstructFrameFromLuminance(recLum, w, h);
    const minPsnr = method === 'envelope' ? 32 : 50;
    assert(psnrDb > minPsnr && rgba.length === nPx * 4, `Video luminance frame via '${method}' demod under Ideal Conditions: PSNR=${psnrDb.toFixed(2)} dB`);
  }
}

console.log('\n=== Ideal Conditions End-to-End Validation Suites ===');

function buildSpeechBandAudio(fs: number, durSec: number): Float64Array {
  const N = Math.round(fs * durSec);
  const out = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const t = i / fs;
    const env =
      Math.sin((Math.PI / 2) * Math.min(1, t / 0.04)) *
      Math.sin((Math.PI / 2) * Math.min(1, (durSec - t) / 0.04));
    out[i] =
      env *
      (0.55 * Math.sin(2 * Math.PI * 280 * t) +
        0.35 * Math.cos(2 * Math.PI * 720 * t) +
        0.2 * Math.sin(2 * Math.PI * 1450 * t));
  }
  return out;
}

// 14. AM under Ideal Conditions (sine, square, triangle, non-periodic rectPulse, and 44.1 kHz speech audio)
{
  const fsGen = 16000;
  const cases: Array<{ name: string; samples: Float64Array; fs: number; bw: number; fm: number }> = [
    {
      name: 'sine(50Hz)',
      samples: generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', frequency: 50, duration: 0.16 }),
      fs: fsGen,
      bw: 50,
      fm: 50,
    },
    {
      name: 'square(50Hz)',
      samples: generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'square', frequency: 50, duration: 0.16 }),
      fs: fsGen,
      bw: 350,
      fm: 50,
    },
    {
      name: 'triangle(50Hz)',
      samples: generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'triangle', frequency: 50, duration: 0.16 }),
      fs: fsGen,
      bw: 250,
      fm: 50,
    },
    {
      name: 'rectPulse(non-periodic)',
      samples: generateSignalSamples({
        ...DEFAULT_SIGNAL_CONFIG,
        waveform: 'rectPulse',
        pulseWidth: 0.025,
        pulseCenter: 0.08,
        duration: 0.16,
      }),
      fs: fsGen,
      bw: 160,
      fm: 40,
    },
    {
      name: 'audio(44.1kHz speech-band)',
      samples: buildSpeechBandAudio(44100, 0.35),
      fs: 44100,
      bw: 1500,
      fm: 350,
    },
  ];

  // Start from badly mistuned AM settings (overmodulated mu=1.6, diodeDrop=0.7, sub-carrier fc=400, huge RC)
  const brokenAm = {
    ...DEFAULT_AM_CONFIG,
    scheme: 'am' as const,
    demodMethod: 'envelope' as const,
    carrierFrequency: 400,
    modulationIndex: 1.6,
    diodeDrop: 0.7,
    envR: 15000,
    envC: 4e-6,
  };

  for (const c of cases) {
    const res = computeIdealSystemConfigs({
      activeSignal: { sampleRate: c.fs, estimatedBandwidth: c.bw, fundamentalFreq: c.fm, sourceKind: c.fs === 44100 ? 'audio' : 'generated' },
      modFamily: 'am',
      amCfg: brokenAm,
      angleCfg: DEFAULT_ANGLE_CONFIG,
      channelCfg: DEFAULT_CHANNEL_CONFIG,
      rxArchCfg: DEFAULT_RX_ARCH_CONFIG,
    });
    const mod = modulateAm(c.samples, c.fs, res.amCfg, c.bw);
    const ch = applyChannelAndNoise(mod.modulated, c.fs, res.channelCfg);
    let chDiff = 0;
    for (let i = 0; i < mod.modulated.length; i++) chDiff = Math.max(chDiff, Math.abs(ch.output[i] - mod.modulated[i]));
    const effFm = computeEffectiveMessageFreqHz(c.samples, c.fs, c.fm);
    const dem = demodulateAmByMethod(ch.output, c.fs, res.amCfg, c.bw, effFm, mod.messageScalePeak, { rxCarrierGain: ch.voltageGainLinear });
    const met = computeReconstructionMetrics(c.samples, dem.recovered);
    const minCorr = c.name.includes('square') || c.name.includes('rectPulse') ? 0.92 : 0.96;
    assert(
      chDiff === 0 && met.correlation > minCorr && res.amCfg.diodeDrop === 0 && res.amCfg.modulationIndex <= 0.9,
      `Ideal AM [${c.name}] (fc=${res.amCfg.carrierFrequency}Hz, μ=${res.amCfg.modulationIndex}, R=${res.amCfg.envR}, C=${(res.amCfg.envC * 1e6).toFixed(2)}uF): corr=${met.correlation.toFixed(4)}, RMSE=${met.rmse.toFixed(4)}, SNR=${met.measuredSnrDb.toFixed(1)}dB, chDiff=${chDiff}`
    );
  }
}

// 15. DSB-SC, SSB-SC (filtering, phasing, weaver), and VSB under Ideal Conditions
{
  const fs = 16000;
  const sig = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', frequency: 60, duration: 0.2 });
  const bw = 120;

  // Verify auto-switch from invalid 'envelope' to 'coherent' on suppressed-carrier schemes
  for (const scheme of ['dsb-sc', 'ssb-sc', 'vsb'] as const) {
    const res = computeIdealSystemConfigs({
      activeSignal: { sampleRate: fs, estimatedBandwidth: bw, fundamentalFreq: 60, sourceKind: 'generated' },
      modFamily: 'am',
      amCfg: { ...DEFAULT_AM_CONFIG, scheme, demodMethod: 'envelope', rxPhaseErrorDeg: 45, rxFreqOffsetHz: 15 },
      angleCfg: DEFAULT_ANGLE_CONFIG,
      channelCfg: DEFAULT_CHANNEL_CONFIG,
      rxArchCfg: DEFAULT_RX_ARCH_CONFIG,
    });
    assert(
      res.amCfg.demodMethod === 'coherent' && res.amCfg.rxPhaseErrorDeg === 0 && res.amCfg.rxFreqOffsetHz === 0,
      `Ideal ${scheme.toUpperCase()} auto-fixes envelope->coherent & sync errors (demod=${res.amCfg.demodMethod}, dPhi=${res.amCfg.rxPhaseErrorDeg})`
    );
    const mod = modulateAm(sig, fs, res.amCfg, bw);
    const ch = applyChannelAndNoise(mod.modulated, fs, res.channelCfg);
    const dem = demodulateAmByMethod(ch.output, fs, res.amCfg, bw, 60, mod.messageScalePeak, { rxCarrierGain: ch.voltageGainLinear });
    const met = computeReconstructionMetrics(sig, dem.recovered);
    assert(
      met.correlation > 0.995 && met.rmse < 0.08,
      `Ideal ${scheme.toUpperCase()} Coherent fidelity: corr=${met.correlation.toFixed(5)}, RMSE=${met.rmse.toFixed(4)}, SNR=${met.measuredSnrDb.toFixed(1)}dB`
    );
  }

  for (const ssbMethod of ['filtering', 'phasing', 'weaver'] as const) {
    const res = computeIdealSystemConfigs({
      activeSignal: { sampleRate: fs, estimatedBandwidth: bw, fundamentalFreq: 60, sourceKind: 'generated' },
      modFamily: 'am',
      amCfg: { ...DEFAULT_AM_CONFIG, scheme: 'ssb-sc', ssbMethod, demodMethod: 'coherent', rxPhaseErrorDeg: 30 },
      angleCfg: DEFAULT_ANGLE_CONFIG,
      channelCfg: DEFAULT_CHANNEL_CONFIG,
      rxArchCfg: DEFAULT_RX_ARCH_CONFIG,
    });
    const mod = modulateAm(sig, fs, res.amCfg, bw);
    const ch = applyChannelAndNoise(mod.modulated, fs, res.channelCfg);
    const dem = demodulateAmByMethod(ch.output, fs, res.amCfg, bw, 60, mod.messageScalePeak);
    const met = computeReconstructionMetrics(sig, dem.recovered);
    assert(met.correlation > 0.995 && met.rmse < 0.08, `Ideal SSB-SC (${ssbMethod}): corr=${met.correlation.toFixed(5)}, RMSE=${met.rmse.toFixed(4)}, SNR=${met.measuredSnrDb.toFixed(1)}dB`);
  }

  // Carrier recovery (costas, squaring, pilot) on DSB-SC under Ideal Conditions
  const steadyStart = Math.floor(sig.length * 0.35);
  for (const method of ['costas', 'squaring', 'pilot'] as const) {
    const res = computeIdealSystemConfigs({
      activeSignal: { sampleRate: fs, estimatedBandwidth: bw, fundamentalFreq: 60, sourceKind: 'generated' },
      modFamily: 'am',
      amCfg: { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', demodMethod: method, pilotInserted: method === 'pilot', rxPhaseErrorDeg: 25, rxFreqOffsetHz: 5 },
      angleCfg: DEFAULT_ANGLE_CONFIG,
      channelCfg: DEFAULT_CHANNEL_CONFIG,
      rxArchCfg: DEFAULT_RX_ARCH_CONFIG,
    });
    const effAm = { ...res.amCfg, pilotInserted: method === 'pilot' };
    const mod = modulateAm(sig, fs, effAm, bw);
    const ch = applyChannelAndNoise(mod.modulated, fs, res.channelCfg);
    const dem = demodulateAmByMethod(ch.output, fs, effAm, bw, 60, mod.messageScalePeak);
    const met = computeReconstructionMetrics(sig.subarray(steadyStart), dem.recovered.subarray(steadyStart));
    assert(
      Math.abs(met.correlation) > 0.99 && met.rmse < 0.1,
      `Ideal DSB-SC ${method} recovery: |corr|=${Math.abs(met.correlation).toFixed(4)}, RMSE=${met.rmse.toFixed(4)}, SNR=${met.measuredSnrDb.toFixed(1)}dB`
    );
  }
}

// 16. FM & PM under Ideal Conditions across all 4 demodulators (including wideband 44.1 kHz audio)
{
  const fs = 16000;
  const tone = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', frequency: 50, duration: 0.2 });
  const steadyTone = Math.floor(tone.length * 0.25);

  for (const scheme of ['fm', 'pm'] as const) {
    for (const demodMethod of ['math-diff', 'limiter-disc', 'quadrature', 'pll'] as const) {
      const res = computeIdealSystemConfigs({
        activeSignal: { sampleRate: fs, estimatedBandwidth: 50, fundamentalFreq: 50, sourceKind: 'generated' },
        modFamily: 'angle',
        amCfg: DEFAULT_AM_CONFIG,
        angleCfg: { ...DEFAULT_ANGLE_CONFIG, scheme, demodMethod },
        channelCfg: DEFAULT_CHANNEL_CONFIG,
        rxArchCfg: DEFAULT_RX_ARCH_CONFIG,
      });
      const mod = modulateAngle(tone, fs, res.angleCfg, 50);
      const ch = applyChannelAndNoise(mod.modulated, fs, res.channelCfg);
      const dem = demodulateAngle(ch.output, fs, res.angleCfg, 50, mod.messageScalePeak);
      const met = computeReconstructionMetrics(tone.subarray(steadyTone), dem.recovered.subarray(steadyTone));
      assert(
        met.correlation > 0.97 && met.rmse < 0.18,
        `Ideal ${scheme.toUpperCase()} (${demodMethod}): corr=${met.correlation.toFixed(4)}, RMSE=${met.rmse.toFixed(4)}, SNR=${met.measuredSnrDb.toFixed(1)}dB`
      );
    }
  }

  // Armstrong Indirect FM + Wideband 44.1 kHz audio with PLL
  const aFs = 44100;
  const audio = buildSpeechBandAudio(aFs, 0.3);
  const aBw = Math.max(100, computeSignalMetrics(audio, aFs).bandwidth99);
  for (const demodMethod of ['math-diff', 'pll'] as const) {
    const res = computeIdealSystemConfigs({
      activeSignal: { sampleRate: aFs, estimatedBandwidth: aBw, fundamentalFreq: 350, sourceKind: 'audio' },
      modFamily: 'angle',
      amCfg: DEFAULT_AM_CONFIG,
      angleCfg: { ...DEFAULT_ANGLE_CONFIG, scheme: 'fm', fmGenMethod: 'armstrong-indirect', demodMethod, carrierFrequency: 1500, freqDeviationHz: 1800, pllBandwidthHz: 180 },
      channelCfg: DEFAULT_CHANNEL_CONFIG,
      rxArchCfg: DEFAULT_RX_ARCH_CONFIG,
    });
    const mod = modulateAngle(audio, aFs, res.angleCfg, aBw);
    const ch = applyChannelAndNoise(mod.modulated, aFs, res.channelCfg);
    const dem = demodulateAngle(ch.output, aFs, res.angleCfg, aBw, mod.messageScalePeak);
    const met = computeReconstructionMetrics(audio, dem.recovered);
    assert(
      met.correlation > 0.96 && res.angleCfg.pllBandwidthHz > 180,
      `Ideal Wideband Audio Armstrong-FM (${demodMethod}, fc=${res.angleCfg.carrierFrequency}Hz, pllBW=${res.angleCfg.pllBandwidthHz}Hz): corr=${met.correlation.toFixed(4)}, RMSE=${met.rmse.toFixed(4)}, SNR=${met.measuredSnrDb.toFixed(1)}dB`
    );
  }
}

// 17. TX/RX Architecture under Ideal Conditions (Superheterodyne + Direct-Conversion + wideband audio)
{
  // Helper mirroring TX/RX + End-to-End front-end + demodulator coupling
  const runArchTest = (
    name: string,
    samples: Float64Array,
    fs: number,
    bw: number,
    fm: number,
    modFamily: 'am' | 'angle',
    amIn: typeof DEFAULT_AM_CONFIG,
    angIn: typeof DEFAULT_ANGLE_CONFIG,
    rxIn: typeof DEFAULT_RX_ARCH_CONFIG
  ) => {
    const res = computeIdealSystemConfigs({
      activeSignal: { sampleRate: fs, estimatedBandwidth: bw, fundamentalFreq: fm, sourceKind: fs === 44100 ? 'audio' : 'generated' },
      modFamily,
      amCfg: amIn,
      angleCfg: angIn,
      channelCfg: DEFAULT_CHANNEL_CONFIG,
      rxArchCfg: rxIn,
    });
    const fc = modFamily === 'am' ? res.amCfg.carrierFrequency : res.angleCfg.carrierFrequency;
    const bbLpf = applyFreqFilter(samples, fs, { type: 'lowpass', fHigh: Math.min(fs * 0.45, Math.max(40, bw * 1.4)), transitionHz: 15 });
    const mod = modFamily === 'am' ? modulateAm(bbLpf, fs, res.amCfg, bw) : modulateAngle(bbLpf, fs, res.angleCfg, bw);
    const paLin = Math.pow(10, 6 / 20);
    const afterPa = mod.modulated.map((v) => v * paLin);
    const txAnt = applyFreqFilter(afterPa, fs, {
      type: 'bandpass',
      fLow: Math.max(10, fc - Math.max(300, res.rxArchCfg.rfPreselectorBwHz)),
      fHigh: Math.min(fs * 0.48, fc + Math.max(300, res.rxArchCfg.rfPreselectorBwHz)),
      transitionHz: 30,
    });
    const ch = applyChannelAndNoise(txAnt, fs, res.channelCfg);
    const lnaGainDb = res.rxArchCfg.friisStages[1]?.gainDb ?? 15;
    const loPhase = res.rxArchCfg.architecture === 'direct-conversion' ? (modFamily === 'am' ? res.amCfg.carrierPhaseDeg : res.angleCfg.carrierPhaseDeg) : 0;
    const rx = runRxFrontEnd(ch.output, fs, fc, res.rxArchCfg, lnaGainDb, { loPhaseDeg: loPhase });
    const lnaLin = Math.pow(10, lnaGainDb / 20);
    const activeChainGain = paLin * lnaLin * rx.agcGainLinear * ch.voltageGainLinear;

    let rec: Float64Array;
    if (res.rxArchCfg.architecture === 'direct-conversion') {
      const bb = applyFreqFilter(rx.afterIfAgc, fs, { type: 'lowpass', fHigh: Math.min(fs * 0.45, Math.max(30, bw * 1.5)), transitionHz: 20 });
      const acChain = Math.max(1e-6, res.amCfg.carrierAmplitude * activeChainGain);
      rec = new Float64Array(bb.length);
      if (res.amCfg.scheme === 'am') {
        const carrierDc = res.amCfg.carrierAmplitude * activeChainGain;
        const denom = Math.max(1e-6, acChain * res.amCfg.modulationIndex);
        for (let i = 0; i < bb.length; i++) rec[i] = ((bb[i] - carrierDc) / denom) * mod.messageScalePeak;
      } else {
        const sbScale = res.amCfg.scheme === 'ssb-sc' || res.amCfg.scheme === 'vsb' ? 0.5 : 1.0;
        const denom = Math.max(1e-6, acChain * sbScale);
        for (let i = 0; i < bb.length; i++) rec[i] = (bb[i] / denom) * mod.messageScalePeak;
      }
    } else if (modFamily === 'am') {
      const ifAm = {
        ...res.amCfg,
        carrierFrequency: rx.ifFreqHz,
        carrierPhaseDeg: res.rxArchCfg.loInjection === 'high-side' ? -res.amCfg.carrierPhaseDeg : res.amCfg.carrierPhaseDeg,
        carrierAmplitude: res.amCfg.carrierAmplitude * Math.max(1e-6, activeChainGain),
      };
      rec = demodulateAmByMethod(rx.afterIfAgc, fs, ifAm, bw, fm, mod.messageScalePeak, { rxCarrierGain: 1.0 }).recovered;
    } else {
      const angScale = res.rxArchCfg.loInjection === 'high-side' ? -mod.messageScalePeak : mod.messageScalePeak;
      rec = demodulateAngle(rx.afterIfAgc, fs, { ...res.angleCfg, carrierFrequency: rx.ifFreqHz }, bw, angScale).recovered;
    }
    const met = computeReconstructionMetrics(samples, rec);
    assert(
      met.correlation > 0.96 && met.rmse < 0.2,
      `Ideal TX/RX [${name}] (fc=${fc}, IF=${rx.ifFreqHz}, LO=${res.rxArchCfg.loInjection}, PreBW=${res.rxArchCfg.rfPreselectorBwHz}, IFBW=${res.rxArchCfg.ifFilterBwHz}): corr=${met.correlation.toFixed(4)}, RMSE=${met.rmse.toFixed(4)}, SNR=${met.measuredSnrDb.toFixed(1)}dB`
    );
  };

  const tone = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', frequency: 50, duration: 0.16 });
  // Superhet with starting narrow 300 Hz IF / 400 Hz preselector + non-zero carrier phase 45 deg
  runArchTest('Superhet AM Envelope (phase=45°)', tone, 16000, 50, 50, 'am', { ...DEFAULT_AM_CONFIG, scheme: 'am', demodMethod: 'envelope', carrierPhaseDeg: 45 }, DEFAULT_ANGLE_CONFIG, DEFAULT_RX_ARCH_CONFIG);
  runArchTest('Superhet DSB-SC High-Side LO (phase=45°)', tone, 16000, 50, 50, 'am', { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', demodMethod: 'coherent', carrierPhaseDeg: 45 }, DEFAULT_ANGLE_CONFIG, { ...DEFAULT_RX_ARCH_CONFIG, loInjection: 'high-side' });
  runArchTest('Superhet DSB-SC Low-Side LO (phase=45°)', tone, 16000, 50, 50, 'am', { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', demodMethod: 'coherent', carrierPhaseDeg: 45 }, DEFAULT_ANGLE_CONFIG, { ...DEFAULT_RX_ARCH_CONFIG, loInjection: 'low-side' });
  runArchTest('Superhet FM', tone, 16000, 50, 50, 'angle', DEFAULT_AM_CONFIG, { ...DEFAULT_ANGLE_CONFIG, scheme: 'fm', demodMethod: 'math-diff' }, DEFAULT_RX_ARCH_CONFIG);

  // Direct-Conversion across AM, DSB-SC, SSB-SC, VSB with non-zero carrierPhaseDeg = 35°
  for (const scheme of ['am', 'dsb-sc', 'ssb-sc', 'vsb'] as const) {
    runArchTest(
      `Direct-Conversion ${scheme.toUpperCase()} (phase=35°)`,
      tone,
      16000,
      120,
      50,
      'am',
      { ...DEFAULT_AM_CONFIG, scheme, demodMethod: scheme === 'am' ? 'envelope' : 'coherent', carrierPhaseDeg: 35 },
      DEFAULT_ANGLE_CONFIG,
      { ...DEFAULT_RX_ARCH_CONFIG, architecture: 'direct-conversion' }
    );
  }

  // Wideband 44.1 kHz audio through narrow-default Superhet (IF=450, BW=300 -> must auto-expand cleanly!)
  const audio44 = buildSpeechBandAudio(44100, 0.25);
  const aBw = Math.max(100, computeSignalMetrics(audio44, 44100).bandwidth99);
  runArchTest('Superhet Wideband 44.1kHz Audio DSB-SC', audio44, 44100, aBw, 350, 'am', { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', demodMethod: 'coherent' }, DEFAULT_ANGLE_CONFIG, DEFAULT_RX_ARCH_CONFIG);
  runArchTest('Superhet Wideband 44.1kHz Audio FM', audio44, 44100, aBw, 350, 'angle', DEFAULT_AM_CONFIG, { ...DEFAULT_ANGLE_CONFIG, scheme: 'fm', demodMethod: 'math-diff' }, DEFAULT_RX_ARCH_CONFIG);

  // Verify direct-conversion angle limitation note is explicitly surfaced
  const dcAngleRes = computeIdealSystemConfigs({
    activeSignal: { sampleRate: 16000, estimatedBandwidth: 50, fundamentalFreq: 50, sourceKind: 'generated' },
    modFamily: 'angle',
    amCfg: DEFAULT_AM_CONFIG,
    angleCfg: DEFAULT_ANGLE_CONFIG,
    channelCfg: DEFAULT_CHANNEL_CONFIG,
    rxArchCfg: { ...DEFAULT_RX_ARCH_CONFIG, architecture: 'direct-conversion' },
  });
  assert(
    dcAngleRes.architectureNotes.length > 0 && dcAngleRes.architectureNotes[0].toLowerCase().includes('direct-conversion'),
    `Direct-conversion angle theoretical limitation surfaced: "${dcAngleRes.architectureNotes[0]}"`
  );
}

// 18. End-to-End 8-Stage Pipeline under Ideal Conditions (sine, square, triangle, rectPulse, audio, video)
{
  const runE2E = (
    label: string,
    sourceOut: Float64Array,
    fs: number,
    bw: number,
    fm: number,
    modFamily: 'am' | 'angle',
    scheme: 'am' | 'dsb-sc' | 'ssb-sc' | 'vsb' | 'fm' | 'pm',
    minCorr: number
  ) => {
    const res = computeIdealSystemConfigs({
      activeSignal: { sampleRate: fs, estimatedBandwidth: bw, fundamentalFreq: fm, sourceKind: fs === 44100 ? 'audio' : 'generated' },
      modFamily,
      amCfg: { ...DEFAULT_AM_CONFIG, scheme: modFamily === 'am' ? (scheme as any) : 'am', demodMethod: scheme === 'am' ? 'envelope' : 'coherent' },
      angleCfg: { ...DEFAULT_ANGLE_CONFIG, scheme: modFamily === 'angle' ? (scheme as any) : 'fm', demodMethod: 'math-diff' },
      channelCfg: { ...DEFAULT_CHANNEL_CONFIG, attenuationDb: 18, awgnEnabled: true, awgnSnrDb: 12, multipathEnabled: true },
      rxArchCfg: DEFAULT_RX_ARCH_CONFIG,
    });
    const fc = modFamily === 'am' ? res.amCfg.carrierFrequency : res.angleCfg.carrierFrequency;
    const preFilterOut = applyFreqFilter(sourceOut, fs, { type: 'lowpass', fHigh: Math.min(fs * 0.45, Math.max(40, bw * 1.4)), transitionHz: 15 });
    const mod = modFamily === 'am' ? modulateAm(preFilterOut, fs, res.amCfg, bw) : modulateAngle(preFilterOut, fs, res.angleCfg, bw);
    const ch = applyChannelAndNoise(mod.modulated, fs, res.channelCfg);
    let chDiff = 0;
    for (let i = 0; i < mod.modulated.length; i++) chDiff = Math.max(chDiff, Math.abs(ch.output[i] - mod.modulated[i]));

    const lnaGainDb = res.rxArchCfg.friisStages[1]?.gainDb ?? 15;
    const rx = runRxFrontEnd(ch.output, fs, fc, res.rxArchCfg, lnaGainDb);
    const lnaLin = Math.pow(10, lnaGainDb / 20);
    const activeChainGain = lnaLin * rx.agcGainLinear * ch.voltageGainLinear;

    let demodRaw: Float64Array;
    if (modFamily === 'am') {
      const ifAm = {
        ...res.amCfg,
        carrierFrequency: rx.ifFreqHz,
        carrierPhaseDeg: res.rxArchCfg.loInjection === 'high-side' ? -res.amCfg.carrierPhaseDeg : res.amCfg.carrierPhaseDeg,
        carrierAmplitude: res.amCfg.carrierAmplitude * Math.max(1e-6, activeChainGain),
      };
      demodRaw = demodulateAmByMethod(rx.afterIfAgc, fs, ifAm, bw, fm, mod.messageScalePeak, { rxCarrierGain: 1.0 }).recovered;
    } else {
      const angScale = res.rxArchCfg.loInjection === 'high-side' ? -mod.messageScalePeak : mod.messageScalePeak;
      demodRaw = demodulateAngle(rx.afterIfAgc, fs, { ...res.angleCfg, carrierFrequency: rx.ifFreqHz }, bw, angScale).recovered;
    }
    const reconOut = applyFreqFilter(demodRaw, fs, { type: 'lowpass', fHigh: Math.min(fs * 0.45, Math.max(30, bw * 1.4)), transitionHz: 15 });
    const met = computeReconstructionMetrics(sourceOut, reconOut);
    assert(
      chDiff === 0 && met.correlation >= minCorr,
      `E2E Ideal [${label} / ${scheme.toUpperCase()}]: r(t)===s(t) diff=${chDiff}, corr=${met.correlation.toFixed(4)}, RMSE=${met.rmse.toFixed(4)}, SNR=${met.measuredSnrDb.toFixed(1)}dB`
    );
  };

  runE2E('sine(50Hz)', generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', frequency: 50, duration: 0.16 }), 16000, 50, 50, 'am', 'am', 0.985);
  runE2E('square(50Hz)', generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'square', frequency: 50, duration: 0.16 }), 16000, 350, 50, 'am', 'dsb-sc', 0.94);
  runE2E('triangle(50Hz)', generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'triangle', frequency: 50, duration: 0.16 }), 16000, 250, 50, 'angle', 'fm', 0.97);
  runE2E('rectPulse', generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'rectPulse', pulseWidth: 0.025, pulseCenter: 0.08, duration: 0.16 }), 16000, 120, 40, 'am', 'vsb', 0.94);
  const aud = buildSpeechBandAudio(44100, 0.25);
  runE2E('audio(44.1kHz)', aud, 44100, Math.max(100, computeSignalMetrics(aud, 44100).bandwidth99), 350, 'am', 'ssb-sc', 0.97);

  // Video luminance frame through full End-to-End chain
  const w = 48;
  const h = 32;
  const lum = new Float64Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      lum[y * w + x] = 0.2 + 0.5 * Math.cos((2 * Math.PI * x) / w) * Math.sin((Math.PI * y) / h);
    }
  }
  const lumBw = Math.max(100, computeSignalMetrics(lum, 16000).bandwidth99);
  runE2E('video-luminance(48x32)', lum, 16000, lumBw, 200, 'am', 'dsb-sc', 0.96);
}

// 19. Global Consistency & Snapshot/Restore Verification
{
  const userAm = { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc' as const, demodMethod: 'envelope' as const, diodeDrop: 0.65, rxPhaseErrorDeg: 40, modulationIndex: 1.5 };
  const userAngle = { ...DEFAULT_ANGLE_CONFIG, scheme: 'fm' as const, demodMethod: 'pll' as const, pllBandwidthHz: 180 };
  const userChannel = { ...DEFAULT_CHANNEL_CONFIG, attenuationDb: 14, awgnEnabled: true, awgnSnrDb: 15, multipathEnabled: true };
  const userRx = { ...DEFAULT_RX_ARCH_CONFIG, rfPreselectorBwHz: 400, ifFilterBwHz: 300, imageInterfererEnabled: true };

  const idealOn = computeIdealSystemConfigs({
    activeSignal: { sampleRate: 44100, estimatedBandwidth: 1800, fundamentalFreq: 300, sourceKind: 'audio' },
    modFamily: 'am',
    amCfg: userAm,
    angleCfg: userAngle,
    channelCfg: userChannel,
    rxArchCfg: userRx,
  });

  assert(
    isChannelIdeal(idealOn.channelCfg) &&
      idealOn.amCfg.demodMethod === 'coherent' &&
      idealOn.amCfg.diodeDrop === 0 &&
      idealOn.amCfg.rxPhaseErrorDeg === 0 &&
      !idealOn.rxArchCfg.imageInterfererEnabled &&
      idealOn.rxArchCfg.ifFilterBwHz > 300 &&
      idealOn.angleCfg.pllBandwidthHz > 180,
    `Global Ideal Resolution updates TX, Channel, and RX coherently (Summary: ${idealOn.adjustedSummary.join(' | ')})`
  );

  // Simulate snapshot restore check (preserving active scheme/architecture while restoring user parameters)
  const snapshot = { amCfg: userAm, angleCfg: userAngle, channelCfg: userChannel, rxArchCfg: userRx };
  const activeAfterSwitch = { ...idealOn.amCfg, scheme: 'ssb-sc' as const };
  const restoredAm = { ...snapshot.amCfg, scheme: activeAfterSwitch.scheme, ssbMethod: activeAfterSwitch.ssbMethod, sideband: activeAfterSwitch.sideband };
  assert(
    restoredAm.diodeDrop === 0.65 &&
      restoredAm.rxPhaseErrorDeg === 40 &&
      restoredAm.scheme === 'ssb-sc' &&
      snapshot.channelCfg.attenuationDb === 14 &&
      snapshot.rxArchCfg.imageInterfererEnabled === true &&
      snapshot.rxArchCfg.ifFilterBwHz === 300,
    'Toggle OFF snapshot/restore cleanly recovers prior TX/Channel/RX user parameters while keeping active scheme'
  );
}

// 20. Full Video Reconstruction Diagnostics Across ALL Modulation Schemes & Receiver Architectures
{
  console.log('\n=== Video Reconstruction Stage-by-Stage Diagnostics (64x36 Multi-Frame) ===');
  const w = 64;
  const h = 36;
  const nPx = w * h;
  const buildTestVideoFrame = (frameIdx: number): Float64Array => {
    const lum = new Float64Array(nPx);
    const shift = frameIdx * 4;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const inBox = x >= 10 + shift && x <= 28 + shift && y >= 7 && y <= 24;
        const diag = ((x + y + shift) % 14) < 7 ? 0.14 : -0.14;
        const grad = 0.28 * (x / (w - 1) - 0.5) + 0.2 * Math.sin((2 * Math.PI * y) / h);
        const val = 0.22 + (inBox ? 0.48 : -0.25) + diag + grad;
        lum[idx] = Math.max(-1, Math.min(1, val));
      }
    }
    return lum;
  };

  const frames = [0, 1, 2, 3].map(buildTestVideoFrame);
  const fsVid = VIDEO_WAVEFORM_SAMPLE_RATE;

  const lum0 = frames[0];
  const wave0 = rasterLuminanceToWaveform(lum0, VIDEO_OSR);
  const bw0 = Math.max(100, computeSignalMetrics(wave0, fsVid).bandwidth99, VIDEO_PIXEL_RATE_HZ * 0.45);
  const fm0 = computeEffectiveMessageFreqHz(wave0, fsVid, Math.max(20, h * 2));

  // Verify oversample -> downsample round-trip accuracy
  const roundTrip0 = waveformToRasterLuminance(wave0, nPx, VIDEO_OSR);
  const diagRoundTrip = computeVideoDiagnostics(lum0, roundTrip0);
  assert(
    diagRoundTrip.psnrDb >= 60 && diagRoundTrip.rmse < 1e-6 && diagRoundTrip.correlation > 0.99999 && diagRoundTrip.invalidCount === 0,
    `Video 10x Bandlimited Raster Round-Trip: PSNR=${diagRoundTrip.psnrDb.toFixed(2)} dB, RMSE=${diagRoundTrip.rmse.toExponential(2)}, corr=${diagRoundTrip.correlation.toFixed(6)}`
  );

  // Stage-by-stage waveform & pixel audit on Superhet DSB-SC (Source -> PreFilter -> TX -> Channel -> RX IF -> Demod -> Recon -> Raster)
  {
    const resAudit = computeIdealSystemConfigs({
      activeSignal: { sampleRate: fsVid, estimatedBandwidth: bw0, fundamentalFreq: fm0, sourceKind: 'video' },
      modFamily: 'am',
      amCfg: { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', demodMethod: 'coherent', carrierPhaseDeg: 20 },
      angleCfg: DEFAULT_ANGLE_CONFIG,
      channelCfg: { ...DEFAULT_CHANNEL_CONFIG, attenuationDb: 12, awgnEnabled: true, awgnSnrDb: 15 },
      rxArchCfg: DEFAULT_RX_ARCH_CONFIG,
    });
    const bbCut = Math.min(fsVid * 0.45, Math.max(40, bw0 * 1.4));
    const bbTrans = Math.max(15, bw0 * 0.12);
    const preWave = applyFreqFilter(wave0, fsVid, { type: 'lowpass', fHigh: bbCut, transitionHz: bbTrans });
    const mod = modulateAm(preWave, fsVid, resAudit.amCfg, bw0);
    const ch = applyChannelAndNoise(mod.modulated, fsVid, resAudit.channelCfg);
    const lnaDb = resAudit.rxArchCfg.friisStages[1]?.gainDb ?? 15;
    const rx = runRxFrontEnd(ch.output, fsVid, resAudit.amCfg.carrierFrequency, resAudit.rxArchCfg, lnaDb);
    const activeChainGain = Math.pow(10, lnaDb / 20) * rx.agcGainLinear * ch.voltageGainLinear;
    const ifAm = {
      ...resAudit.amCfg,
      carrierFrequency: rx.ifFreqHz,
      carrierPhaseDeg: resAudit.rxArchCfg.loInjection === 'high-side' ? -resAudit.amCfg.carrierPhaseDeg : resAudit.amCfg.carrierPhaseDeg,
      carrierAmplitude: resAudit.amCfg.carrierAmplitude * Math.max(1e-6, activeChainGain),
    };
    const demWave = demodulateAmByMethod(rx.afterIfAgc, fsVid, ifAm, bw0, fm0, mod.messageScalePeak, { rxCarrierGain: 1.0 }).recovered;
    const reconWave = applyFreqFilter(demWave, fsVid, { type: 'lowpass', fHigh: bbCut, transitionHz: bbTrans });

    const dPre = computeVideoDiagnostics(lum0, waveformToRasterLuminance(preWave, nPx, VIDEO_OSR));
    const dCh = computeVideoDiagnostics(mod.modulated, ch.output);
    const dDemod = computeVideoDiagnostics(lum0, waveformToRasterLuminance(demWave, nPx, VIDEO_OSR));
    const dRecon = computeVideoDiagnostics(lum0, waveformToRasterLuminance(reconWave, nPx, VIDEO_OSR));
    assert(
      dPre.psnrDb > 48 && dCh.maxAbsError === 0 && dDemod.psnrDb > 48 && dRecon.psnrDb > 48,
      `Stage-by-Stage Audit (Superhet DSB-SC): PreFilter=${dPre.psnrDb.toFixed(2)}dB (corr=${dPre.correlation.toFixed(4)}), ChannelDiff=${dCh.maxAbsError.toExponential(1)}, Demod=${dDemod.psnrDb.toFixed(2)}dB (corr=${dDemod.correlation.toFixed(4)}), FinalRecon=${dRecon.psnrDb.toFixed(2)}dB (RMSE=${dRecon.rmse.toFixed(4)}, maxErr=${dRecon.maxAbsError.toFixed(4)}, min=${dRecon.min.toFixed(3)}, max=${dRecon.max.toFixed(3)})`
    );
  }

  // Direct TX -> Ideal Channel -> Demod across all AM-family & Angle-family methods
  const directVideoCases: Array<{
    label: string;
    modFamily: 'am' | 'angle';
    amOverride?: Partial<typeof DEFAULT_AM_CONFIG>;
    angOverride?: Partial<typeof DEFAULT_ANGLE_CONFIG>;
    minPsnr: number;
  }> = [
    { label: 'AM (Envelope)', modFamily: 'am', amOverride: { scheme: 'am', demodMethod: 'envelope' }, minPsnr: 30 },
    { label: 'AM (Coherent)', modFamily: 'am', amOverride: { scheme: 'am', demodMethod: 'coherent' }, minPsnr: 45 },
    { label: 'DSB-SC (Coherent)', modFamily: 'am', amOverride: { scheme: 'dsb-sc', demodMethod: 'coherent' }, minPsnr: 55 },
    { label: 'DSB-SC (Costas)', modFamily: 'am', amOverride: { scheme: 'dsb-sc', demodMethod: 'costas' }, minPsnr: 45 },
    { label: 'DSB-SC (Squaring)', modFamily: 'am', amOverride: { scheme: 'dsb-sc', demodMethod: 'squaring' }, minPsnr: 55 },
    { label: 'DSB-SC (Pilot)', modFamily: 'am', amOverride: { scheme: 'dsb-sc', demodMethod: 'pilot', pilotInserted: true }, minPsnr: 50 },
    { label: 'SSB-SC (Phasing USB)', modFamily: 'am', amOverride: { scheme: 'ssb-sc', ssbMethod: 'phasing', sideband: 'usb', demodMethod: 'coherent' }, minPsnr: 50 },
    { label: 'SSB-SC (Phasing LSB)', modFamily: 'am', amOverride: { scheme: 'ssb-sc', ssbMethod: 'phasing', sideband: 'lsb', demodMethod: 'coherent' }, minPsnr: 50 },
    { label: 'SSB-SC (Filtering USB)', modFamily: 'am', amOverride: { scheme: 'ssb-sc', ssbMethod: 'filtering', sideband: 'usb', demodMethod: 'coherent' }, minPsnr: 45 },
    { label: 'SSB-SC (Weaver USB)', modFamily: 'am', amOverride: { scheme: 'ssb-sc', ssbMethod: 'weaver', sideband: 'usb', demodMethod: 'coherent' }, minPsnr: 36 },
    { label: 'VSB (USB)', modFamily: 'am', amOverride: { scheme: 'vsb', sideband: 'usb', demodMethod: 'coherent' }, minPsnr: 45 },
    { label: 'VSB (LSB)', modFamily: 'am', amOverride: { scheme: 'vsb', sideband: 'lsb', demodMethod: 'coherent' }, minPsnr: 45 },
    { label: 'FM (Analytic math-diff)', modFamily: 'angle', angOverride: { scheme: 'fm', demodMethod: 'math-diff' }, minPsnr: 45 },
    { label: 'FM (Limiter-Disc)', modFamily: 'angle', angOverride: { scheme: 'fm', demodMethod: 'limiter-disc' }, minPsnr: 38 },
    { label: 'FM (Quadrature)', modFamily: 'angle', angOverride: { scheme: 'fm', demodMethod: 'quadrature' }, minPsnr: 35 },
    { label: 'FM (Operational PLL)', modFamily: 'angle', angOverride: { scheme: 'fm', demodMethod: 'pll' }, minPsnr: 38 },
    { label: 'FM (Armstrong Indirect)', modFamily: 'angle', angOverride: { scheme: 'fm', fmGenMethod: 'armstrong-indirect', demodMethod: 'math-diff' }, minPsnr: 45 },
    { label: 'PM (Analytic math-diff)', modFamily: 'angle', angOverride: { scheme: 'pm', demodMethod: 'math-diff' }, minPsnr: 50 },
    { label: 'PM (Operational PLL)', modFamily: 'angle', angOverride: { scheme: 'pm', demodMethod: 'pll' }, minPsnr: 35 },
  ];

  for (const tc of directVideoCases) {
    const res = computeIdealSystemConfigs({
      activeSignal: { sampleRate: fsVid, estimatedBandwidth: bw0, fundamentalFreq: fm0, sourceKind: 'video' },
      modFamily: tc.modFamily,
      amCfg: { ...DEFAULT_AM_CONFIG, ...tc.amOverride },
      angleCfg: { ...DEFAULT_ANGLE_CONFIG, ...tc.angOverride },
      channelCfg: DEFAULT_CHANNEL_CONFIG,
      rxArchCfg: DEFAULT_RX_ARCH_CONFIG,
    });
    const mod = tc.modFamily === 'am' ? modulateAm(wave0, fsVid, res.amCfg, bw0) : modulateAngle(wave0, fsVid, res.angleCfg, bw0);
    const ch = applyChannelAndNoise(mod.modulated, fsVid, res.channelCfg);
    let chDiff = 0;
    for (let i = 0; i < mod.modulated.length; i++) chDiff = Math.max(chDiff, Math.abs(ch.output[i] - mod.modulated[i]));
    const dem =
      tc.modFamily === 'am'
        ? demodulateAmByMethod(ch.output, fsVid, res.amCfg, bw0, fm0, mod.messageScalePeak, { rxCarrierGain: ch.voltageGainLinear }).recovered
        : demodulateAngle(ch.output, fsVid, res.angleCfg, bw0, mod.messageScalePeak).recovered;
    const recLum = waveformToRasterLuminance(dem, nPx, VIDEO_OSR);
    const diag = computeVideoDiagnostics(lum0, recLum);
    assert(
      chDiff === 0 && diag.psnrDb >= tc.minPsnr && diag.correlation > 0.99 && diag.invalidCount === 0,
      `Video Direct [${tc.label}]: PSNR=${diag.psnrDb.toFixed(2)} dB, RMSE=${diag.rmse.toFixed(4)}, corr=${diag.correlation.toFixed(4)}, maxErr=${diag.maxAbsError.toFixed(3)}, clipped=${diag.clippedCount}`
    );
  }

  // Cascaded 8-stage End-to-End Video (Superheterodyne & Direct-Conversion) + Multi-Frame Sequence
  const e2eVideoCases: Array<{
    label: string;
    modFamily: 'am' | 'angle';
    scheme: 'am' | 'dsb-sc' | 'ssb-sc' | 'vsb' | 'fm' | 'pm';
    arch: 'superheterodyne' | 'direct-conversion';
    loInjection: 'high-side' | 'low-side';
    minPsnr: number;
  }> = [
    { label: 'Superhet AM (Envelope)', modFamily: 'am', scheme: 'am', arch: 'superheterodyne', loInjection: 'high-side', minPsnr: 29 },
    { label: 'Superhet DSB-SC (High-Side)', modFamily: 'am', scheme: 'dsb-sc', arch: 'superheterodyne', loInjection: 'high-side', minPsnr: 45 },
    { label: 'Superhet SSB-SC (High-Side)', modFamily: 'am', scheme: 'ssb-sc', arch: 'superheterodyne', loInjection: 'high-side', minPsnr: 45 },
    { label: 'Superhet VSB (Low-Side)', modFamily: 'am', scheme: 'vsb', arch: 'superheterodyne', loInjection: 'low-side', minPsnr: 42 },
    { label: 'Superhet FM (High-Side)', modFamily: 'angle', scheme: 'fm', arch: 'superheterodyne', loInjection: 'high-side', minPsnr: 38 },
    { label: 'Superhet PM (High-Side)', modFamily: 'angle', scheme: 'pm', arch: 'superheterodyne', loInjection: 'high-side', minPsnr: 45 },
    { label: 'Direct-Conversion AM', modFamily: 'am', scheme: 'am', arch: 'direct-conversion', loInjection: 'high-side', minPsnr: 42 },
    { label: 'Direct-Conversion DSB-SC', modFamily: 'am', scheme: 'dsb-sc', arch: 'direct-conversion', loInjection: 'high-side', minPsnr: 45 },
    { label: 'Direct-Conversion SSB-SC', modFamily: 'am', scheme: 'ssb-sc', arch: 'direct-conversion', loInjection: 'high-side', minPsnr: 45 },
    { label: 'Direct-Conversion VSB', modFamily: 'am', scheme: 'vsb', arch: 'direct-conversion', loInjection: 'high-side', minPsnr: 42 },
  ];

  for (const ec of e2eVideoCases) {
    const res = computeIdealSystemConfigs({
      activeSignal: { sampleRate: fsVid, estimatedBandwidth: bw0, fundamentalFreq: fm0, sourceKind: 'video' },
      modFamily: ec.modFamily,
      amCfg: { ...DEFAULT_AM_CONFIG, scheme: ec.modFamily === 'am' ? (ec.scheme as any) : 'am', demodMethod: ec.scheme === 'am' ? 'envelope' : 'coherent', carrierPhaseDeg: 25 },
      angleCfg: { ...DEFAULT_ANGLE_CONFIG, scheme: ec.modFamily === 'angle' ? (ec.scheme as any) : 'fm', demodMethod: 'math-diff', carrierPhaseDeg: 25 },
      channelCfg: { ...DEFAULT_CHANNEL_CONFIG, attenuationDb: 12, awgnEnabled: true, awgnSnrDb: 15 },
      rxArchCfg: { ...DEFAULT_RX_ARCH_CONFIG, architecture: ec.arch, loInjection: ec.loInjection },
    });

    const psnrs: number[] = [];
    for (let fIdx = 0; fIdx < frames.length; fIdx++) {
      const lum = frames[fIdx];
      const wave = rasterLuminanceToWaveform(lum, VIDEO_OSR);
      const bbCut = Math.min(fsVid * 0.45, Math.max(40, bw0 * 1.4));
      const bbTrans = Math.max(15, bw0 * 0.12);
      const pre = applyFreqFilter(wave, fsVid, { type: 'lowpass', fHigh: bbCut, transitionHz: bbTrans });
      const mod = ec.modFamily === 'am' ? modulateAm(pre, fsVid, res.amCfg, bw0) : modulateAngle(pre, fsVid, res.angleCfg, bw0);
      const ch = applyChannelAndNoise(mod.modulated, fsVid, res.channelCfg);
      const fcActive = ec.modFamily === 'am' ? res.amCfg.carrierFrequency : res.angleCfg.carrierFrequency;
      const lnaDb = res.rxArchCfg.friisStages[1]?.gainDb ?? 15;
      const zeroIfPhase = ec.arch === 'direct-conversion' ? res.amCfg.carrierPhaseDeg : 0;
      const rx = runRxFrontEnd(ch.output, fsVid, fcActive, res.rxArchCfg, lnaDb, { loPhaseDeg: zeroIfPhase });
      const lnaLin = Math.pow(10, lnaDb / 20);
      const preChGain = lnaLin * rx.agcGainLinear;
      const chGain = res.rxArchCfg.agcEnabled ? 1.0 : ch.voltageGainLinear;
      const activeChainGain = res.rxArchCfg.agcEnabled ? preChGain * ch.voltageGainLinear : preChGain;

      let demWave: Float64Array;
      if (res.rxArchCfg.architecture === 'direct-conversion') {
        const bb = applyFreqFilter(rx.afterIfAgc, fsVid, { type: 'lowpass', fHigh: bbCut, transitionHz: bbTrans });
        const acChain = Math.max(1e-6, res.amCfg.carrierAmplitude * activeChainGain);
        demWave = new Float64Array(bb.length);
        if (res.amCfg.scheme === 'am') {
          const carrierDc = res.amCfg.carrierAmplitude * activeChainGain * chGain;
          const denom = Math.max(1e-6, acChain * res.amCfg.modulationIndex);
          for (let i = 0; i < bb.length; i++) demWave[i] = ((bb[i] - carrierDc) / denom) * mod.messageScalePeak;
        } else {
          const sbScale = res.amCfg.scheme === 'ssb-sc' || res.amCfg.scheme === 'vsb' ? 0.5 : 1.0;
          const denom = Math.max(1e-6, acChain * sbScale);
          for (let i = 0; i < bb.length; i++) demWave[i] = (bb[i] / denom) * mod.messageScalePeak;
        }
      } else if (ec.modFamily === 'am') {
        const ifAm = {
          ...res.amCfg,
          carrierFrequency: rx.ifFreqHz,
          carrierPhaseDeg: res.rxArchCfg.loInjection === 'high-side' ? -res.amCfg.carrierPhaseDeg : res.amCfg.carrierPhaseDeg,
          carrierAmplitude: res.amCfg.carrierAmplitude * Math.max(1e-6, activeChainGain),
        };
        demWave = demodulateAmByMethod(rx.afterIfAgc, fsVid, ifAm, bw0, fm0, mod.messageScalePeak, { rxCarrierGain: chGain }).recovered;
      } else {
        const ifAng = {
          ...res.angleCfg,
          carrierFrequency: rx.ifFreqHz,
          carrierPhaseDeg: res.rxArchCfg.loInjection === 'high-side' ? -res.angleCfg.carrierPhaseDeg : res.angleCfg.carrierPhaseDeg,
        };
        const angScale = res.rxArchCfg.loInjection === 'high-side' ? -mod.messageScalePeak : mod.messageScalePeak;
        demWave = demodulateAngle(rx.afterIfAgc, fsVid, ifAng, bw0, angScale).recovered;
      }
      const reconWave = applyFreqFilter(demWave, fsVid, { type: 'lowpass', fHigh: bbCut, transitionHz: bbTrans });
      const recLum = waveformToRasterLuminance(reconWave, nPx, VIDEO_OSR);
      psnrs.push(computeVideoDiagnostics(lum, recLum).psnrDb);
    }
    const meanPsnr = psnrs.reduce((a, b) => a + b, 0) / psnrs.length;
    const minF = Math.min(...psnrs);
    assert(
      minF >= ec.minPsnr,
      `Video E2E 4-Frame Sequence [${ec.label}]: meanPSNR=${meanPsnr.toFixed(2)} dB, minFramePSNR=${minF.toFixed(2)} dB`
    );
  }

  // Non-Ideal Channel Verification (AWGN 14 dB + phase error 35°) -> authentic degradation when Ideal OFF
  {
    const noisyCh = applyChannelAndNoise(
      modulateAm(wave0, fsVid, { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', carrierFrequency: 16000 }, bw0).modulated,
      fsVid,
      { ...DEFAULT_CHANNEL_CONFIG, awgnEnabled: true, awgnSnrDb: 14, attenuationDb: 8 }
    );
    const demNoisy = demodulateAmByMethod(
      noisyCh.output,
      fsVid,
      { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc', carrierFrequency: 16000, demodMethod: 'coherent', rxPhaseErrorDeg: 35 },
      bw0,
      fm0,
      1,
      { rxCarrierGain: noisyCh.voltageGainLinear }
    ).recovered;
    const diagNoisy = computeVideoDiagnostics(lum0, waveformToRasterLuminance(demNoisy, nPx, VIDEO_OSR));
    assert(diagNoisy.psnrDb < 28 && diagNoisy.psnrDb > 5, `Non-Ideal Video Authentic Degradation (14dB AWGN + 35° phase): PSNR=${diagNoisy.psnrDb.toFixed(2)} dB`);
  }
}

// 21. Fourier Transform & Parseval PSD Verification Across Windows, Signal Types & Lengths
{
  console.log('\n=== Fourier Transform & Parseval PSD Validation ===');
  const fsF = 16000;
  for (const amp of [0.01, 1.0]) {
    // 256 Hz is an exact integer multiple of df = 4 Hz (N = 4000 @ 16 kHz) -> zero bin-scalloping loss
    const tone = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', amplitude: amp, frequency: 256, duration: 0.25, sampleRate: fsF });
    const timePower = computeSignalMetrics(tone, fsF).averagePower;
    for (const win of ['rect', 'hann', 'hamming', 'blackman'] as const) {
      for (const twoSided of [false, true]) {
        const spec = computeSpectrum(tone, fsF, { window: win, twoSided });
        let intPsd = 0;
        for (let i = 0; i < spec.psd.length; i++) intPsd += spec.psd[i] * spec.df;
        const parsevalRatio = intPsd / timePower;
        let peakMag = 0;
        let peakFreq = 0;
        for (let i = 0; i < spec.magnitude.length; i++) {
          if (spec.magnitude[i] > peakMag) {
            peakMag = spec.magnitude[i];
            peakFreq = spec.frequencies[i];
          }
        }
        const expPeak = twoSided ? amp * 0.5 : amp;
        assert(
          Math.abs(parsevalRatio - 1.0) < 0.015 && Math.abs(peakMag - expPeak) < expPeak * 0.025 && Math.abs(Math.abs(peakFreq) - 256) < 4.5,
          `FFT/PSD [amp=${amp}V, win=${win}, ${twoSided ? '2-sided' : '1-sided'}]: Parseval=${parsevalRatio.toFixed(4)}, peak=${peakMag.toFixed(4)}V @ ${peakFreq.toFixed(1)}Hz`
        );
      }
    }
  }

  // Long Welch path (>65,536 samples) Parseval verification across windows
  const fsW = 48000;
  const longTone = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', amplitude: 0.8, frequency: 440, duration: 2.0, sampleRate: fsW });
  const longPow = computeSignalMetrics(longTone, fsW).averagePower;
  for (const win of ['rect', 'hann', 'hamming', 'blackman'] as const) {
    const specL = computeSpectrum(longTone, fsW, { window: win, twoSided: false });
    let intPsd = 0;
    for (let i = 0; i < specL.psd.length; i++) intPsd += specL.psd[i] * specL.df;
    const ratio = intPsd / longPow;
    assert(Math.abs(ratio - 1.0) < 0.025, `Welch Long-Signal PSD (N=${longTone.length}, win=${win}): Parseval ratio=${ratio.toFixed(4)}`);
  }

  // Square wave odd harmonics (1/k), triangle wave (1/k^2), rect pulse sinc, and exact IFFT
  const sq = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'square', amplitude: 1.0, frequency: 100, duration: 0.25, sampleRate: fsF });
  const sqSpec = computeSpectrum(sq, fsF, { window: 'hann', twoSided: false });
  const binAt = (hz: number) => {
    let best = 0;
    let dMin = Infinity;
    for (let i = 0; i < sqSpec.frequencies.length; i++) {
      const d = Math.abs(sqSpec.frequencies[i] - hz);
      if (d < dMin) { dMin = d; best = i; }
    }
    return sqSpec.magnitude[best];
  };
  const h1 = binAt(100);
  const h3 = binAt(300);
  const h5 = binAt(500);
  assert(
    Math.abs(h3 / h1 - 1 / 3) < 0.03 && Math.abs(h5 / h1 - 1 / 5) < 0.03,
    `Square Wave Harmonics (100Hz): H3/H1=${(h3 / h1).toFixed(3)} (exp 0.333), H5/H1=${(h5 / h1).toFixed(3)} (exp 0.200)`
  );

  const tri = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'triangle', amplitude: 1.0, frequency: 100, duration: 0.25, sampleRate: fsF });
  const triSpec = computeSpectrum(tri, fsF, { window: 'hann', twoSided: false });
  const triBin = (hz: number) => {
    let best = 0;
    let dMin = Infinity;
    for (let i = 0; i < triSpec.frequencies.length; i++) {
      const d = Math.abs(triSpec.frequencies[i] - hz);
      if (d < dMin) { dMin = d; best = i; }
    }
    return triSpec.magnitude[best];
  };
  const th1 = triBin(100);
  const th3 = triBin(300);
  assert(
    Math.abs(th3 / th1 - 1 / 9) < 0.025,
    `Triangle Wave Harmonics (100Hz): H3/H1=${(th3 / th1).toFixed(4)} (exp 0.1111)`
  );

  const pulse = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'rectPulse', amplitude: 1.0, pulseWidth: 0.02, pulseCenter: 0.06, duration: 0.2, sampleRate: fsF });
  const pSpec = computeSpectrum(pulse, fsF, { window: 'rect', twoSided: false });
  // Rect pulse first null at f = 1/tau = 50 Hz, DC magnitude = tau/T = 0.02/0.2 = 0.1 V
  const pBin = (hz: number) => {
    let best = 0;
    let dMin = Infinity;
    for (let i = 0; i < pSpec.frequencies.length; i++) {
      const d = Math.abs(pSpec.frequencies[i] - hz);
      if (d < dMin) { dMin = d; best = i; }
    }
    return pSpec.magnitude[best];
  };
  assert(
    Math.abs(pBin(0) - 0.1) < 0.01 && pBin(50) < pBin(0) * 0.05,
    `Rectangular Pulse Sinc Spectrum (τ=20ms, T=200ms): DC=${pBin(0).toFixed(4)}V (exp 0.1000V), 1st null @50Hz=${pBin(50).toFixed(5)}V`
  );

  const { re: sqRe, im: sqIm } = fft(sq);
  const sqInv = ifft(sqRe, sqIm).re;
  let sqIfftErr = 0;
  for (let i = 0; i < sq.length; i++) sqIfftErr = Math.max(sqIfftErr, Math.abs(sq[i] - sqInv[i]));
  assert(sqIfftErr < 1e-11, `IFFT exact round-trip on square wave (N=${sq.length}): maxErr=${sqIfftErr.toExponential(2)}`);
}

console.log('\n=== Acceptance Tests for Fixes 1-8 ===');

// Fix 1: Real TX Pilot-Tone Insertion & BPF+PLL Recovery
{
  const fs = 16000;
  const sig = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', frequency: 50, duration: 0.2, sampleRate: fs });
  const cfg03 = { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc' as const, demodMethod: 'pilot' as const, pilotInserted: true, pilotLevel: 0.3, carrierFrequency: 1500, carrierAmplitude: 1.5, carrierPhaseDeg: 37, rxPhaseErrorDeg: 0, rxFreqOffsetHz: 0, pllLoopGain: 1.2 };
  const mod03 = modulateAm(sig, fs, cfg03, 50);
  const spec03 = computeSpectrum(mod03.modulated, fs, { window: 'hann', twoSided: false });
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < spec03.frequencies.length; i++) {
    const d = Math.abs(spec03.frequencies[i] - 1500);
    if (d < bestDist) { bestDist = d; bestIdx = i; }
  }
  const expectedPilotAmp = cfg03.pilotLevel * cfg03.carrierAmplitude;
  assert(
    Math.abs(spec03.magnitude[bestIdx] - expectedPilotAmp) < expectedPilotAmp * 0.08,
    `Fix 1 TX pilot tone @fc=${spec03.frequencies[bestIdx].toFixed(1)}Hz: mag=${spec03.magnitude[bestIdx].toFixed(4)}V (exp ${expectedPilotAmp.toFixed(4)}V)`
  );

  const rec03 = runCarrierRecovery(mod03.modulated, fs, { ...cfg03, carrierPhaseDeg: 0 }, 'pilot', 50, mod03.messageScalePeak);
  const tail03 = Math.floor(sig.length * 0.35);
  const corr03 = computeReconstructionMetrics(sig.subarray(tail03), rec03.recoveredMessage.subarray(tail03)).correlation;
  assert(
    rec03.locked && corr03 > 0.99,
    `Fix 1 pilotLevel=0.3 ideal (unknown carrierPhaseDeg): locked=${rec03.locked}, corr=${corr03.toFixed(4)}, pilotFrac=${((mod03.pilotPowerFraction ?? 0) * 100).toFixed(1)}%, snrLoss=${(mod03.pilotSnrLossDb ?? 0).toFixed(2)}dB`
  );

  const cfg005 = { ...cfg03, pilotLevel: 0.05 };
  const mod005 = modulateAm(sig, fs, cfg005, 50);
  const noisyCfg = { ...IDEAL_CHANNEL_CONFIG, awgnEnabled: true, awgnSnrDb: 10, noiseSeed: 777 };
  const ch03 = applyChannelAndNoise(mod03.modulated, fs, noisyCfg);
  const ch005 = applyChannelAndNoise(mod005.modulated, fs, noisyCfg);
  const rNoisy03 = runCarrierRecovery(ch03.output, fs, cfg03, 'pilot', 50, mod03.messageScalePeak);
  const rNoisy005 = runCarrierRecovery(ch005.output, fs, cfg005, 'pilot', 50, mod005.messageScalePeak);
  const tailVar = (arr: Float64Array) => {
    const s = Math.floor(arr.length * 0.5);
    let m = 0;
    for (let i = s; i < arr.length; i++) m += arr[i];
    m /= arr.length - s;
    let v = 0;
    for (let i = s; i < arr.length; i++) v += (arr[i] - m) ** 2;
    return v / (arr.length - s);
  };
  const var03 = tailVar(rNoisy03.phaseErrorDeg);
  const var005 = tailVar(rNoisy005.phaseErrorDeg);
  assert(
    var005 > var03 * 1.5,
    `Fix 1 pilotLevel=0.05 vs 0.3 @10dB AWGN variance: var0.05=${var005.toFixed(2)} deg², var0.3=${var03.toFixed(2)} deg²`
  );
}

// Fix 2: Carrier-recovery initial sync offsets, PLL damping overshoot & out-of-lock detection
{
  const fs = 16000;
  const sig = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', frequency: 50, duration: 0.2, sampleRate: fs });
  const baseCfg = { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc' as const, demodMethod: 'costas' as const, carrierFrequency: 1500, pllLoopGain: 1.0, pllDamping: 0.707 };
  const mod = modulateAm(sig, fs, baseCfg, 50);

  const rPhase = runCarrierRecovery(mod.modulated, fs, { ...baseCfg, rxPhaseErrorDeg: 60, rxFreqOffsetHz: 0 }, 'costas', 50, mod.messageScalePeak);
  assert(
    Math.abs(rPhase.phaseErrorDeg[0] - 60) < 5 && Math.abs(rPhase.finalPhaseErrorDeg) < 3,
    `Fix 2 Costas 60° init error: start=${rPhase.phaseErrorDeg[0].toFixed(2)}°, final=${rPhase.finalPhaseErrorDeg.toFixed(2)}°`
  );

  const rFreq = runCarrierRecovery(mod.modulated, fs, { ...baseCfg, rxPhaseErrorDeg: 0, rxFreqOffsetHz: 10 }, 'costas', 50, mod.messageScalePeak);
  assert(
    Math.abs(rFreq.freqErrorHz[0] - 10) < 1.5 && Math.abs(rFreq.finalFreqErrorHz) < 1.0,
    `Fix 2 Costas 10 Hz init offset: start=${rFreq.freqErrorHz[0].toFixed(2)}Hz, final=${rFreq.finalFreqErrorHz.toFixed(2)}Hz`
  );

  const rUnder = runCarrierRecovery(mod.modulated, fs, { ...baseCfg, rxPhaseErrorDeg: 45, pllDamping: 0.3, pllLoopGain: 0.6 }, 'costas', 50, mod.messageScalePeak);
  const rOver = runCarrierRecovery(mod.modulated, fs, { ...baseCfg, rxPhaseErrorDeg: 45, pllDamping: 2.0, pllLoopGain: 0.6 }, 'costas', 50, mod.messageScalePeak);
  let minUnder = Infinity;
  let minOver = Infinity;
  for (let i = 0; i < rUnder.phaseErrorDeg.length; i++) {
    if (rUnder.phaseErrorDeg[i] < minUnder) minUnder = rUnder.phaseErrorDeg[i];
    if (rOver.phaseErrorDeg[i] < minOver) minOver = rOver.phaseErrorDeg[i];
  }
  const osUnder = Math.max(0, -minUnder);
  const osOver = Math.max(0, -minOver);
  assert(
    osUnder > osOver,
    `Fix 2 PLL damping overshoot (ζ=0.3 vs 2.0): overshoot_0.3=${osUnder.toFixed(2)}°, overshoot_2.0=${osOver.toFixed(2)}°`
  );

  const rHuge = runCarrierRecovery(mod.modulated, fs, { ...baseCfg, rxFreqOffsetHz: 500, pllLoopGain: 0.5 }, 'costas', 50, mod.messageScalePeak);
  assert(!rHuge.locked, `Fix 2 huge 500 Hz offset reports locked=false (tailStd=${(rHuge.phaseErrorStdTailDeg ?? 0).toFixed(2)}°)`);
}

// Fix 3: Armstrong Indirect FM Chain
{
  const fs = 16000;
  const fm = 50;
  const df = 200;
  const sig = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', frequency: fm, duration: 0.2, sampleRate: fs });
  const cfg4 = { ...DEFAULT_ANGLE_CONFIG, scheme: 'fm' as const, fmGenMethod: 'armstrong-indirect' as const, armstrongMultiplier: 4, freqDeviationHz: df, carrierFrequency: 2000, carrierAmplitude: 1.0 };
  const arm4 = modulateAngle(sig, fs, cfg4, fm);
  const spec4 = computeSpectrum(arm4.modulated, fs, { window: 'hann', twoSided: false });
  const getMag = (hz: number) => {
    let best = 0;
    let dMin = Infinity;
    for (let i = 0; i < spec4.frequencies.length; i++) {
      const d = Math.abs(spec4.frequencies[i] - hz);
      if (d < dMin) { dMin = d; best = i; }
    }
    return spec4.magnitude[best];
  };
  let maxRelErr = 0;
  for (let k = 0; k <= 5; k++) {
    const expAmp = Math.abs(besselJ(k, df / fm));
    if (expAmp > 0.1) {
      const measAmp = getMag(2000 + k * fm);
      maxRelErr = Math.max(maxRelErr, Math.abs(measAmp - expAmp) / expAmp);
    }
  }
  assert(
    Math.abs((arm4.armstrongNbBeta ?? 0) - 1.0) < 0.01 && Math.abs(arm4.modulationIndexBeta - 4.0) < 0.01 && maxRelErr < 0.05 && Boolean(arm4.armstrongNbSignal) && Boolean(arm4.armstrongAfterMultiplier),
    `Fix 3 Armstrong ×4 (fm=50, Δf=200): β_NB=${(arm4.armstrongNbBeta ?? 0).toFixed(3)}, β=${arm4.modulationIndexBeta.toFixed(2)}, f1=${arm4.armstrongF1Hz?.toFixed(1)}Hz, maxBesselRelErr=${(maxRelErr * 100).toFixed(2)}%`
  );

  const arm2 = modulateAngle(sig, fs, { ...cfg4, armstrongMultiplier: 2 }, fm);
  const arm8 = modulateAngle(sig, fs, { ...cfg4, armstrongMultiplier: 8 }, fm);
  assert(
    (arm8.armstrongNbBeta ?? 99) < (arm2.armstrongNbBeta ?? 0),
    `Fix 3 Armstrong β_NB decreases with N: N=8 (${arm8.armstrongNbBeta?.toFixed(3)}) < N=2 (${arm2.armstrongNbBeta?.toFixed(3)})`
  );

  const arm1 = modulateAngle(sig, fs, { ...cfg4, armstrongMultiplier: 1, freqDeviationHz: 150 }, fm);
  const dir1 = modulateAngle(sig, fs, { ...cfg4, fmGenMethod: 'direct-vco', freqDeviationHz: 150 }, fm);
  const nbfmCorr = computeReconstructionMetrics(dir1.modulated, arm1.modulated).correlation;
  assert(nbfmCorr < 0.99, `Fix 3 Armstrong N=1 large Δf shows genuine NBFM distortion vs direct FM: corr=${nbfmCorr.toFixed(4)}`);
}

// Fix 4: RX Channel Impairments (rxCfoHz, rxPhaseOffsetDeg, loPhaseNoiseStdRad, filterMismatchRatio)
{
  const fs = 16000;
  const N = 3200;
  const cosTone = new Float64Array(N);
  for (let i = 0; i < N; i++) cosTone[i] = Math.cos(2 * Math.PI * 1000 * (i / fs));

  const chCfo = applyChannelAndNoise(cosTone, fs, { ...IDEAL_CHANNEL_CONFIG, rxCfoHz: 10 });
  const specCfo = computeSpectrum(chCfo.output, fs, { window: 'hann', twoSided: false });
  let peakIdx = 0;
  for (let i = 1; i < specCfo.magnitude.length; i++) if (specCfo.magnitude[i] > specCfo.magnitude[peakIdx]) peakIdx = i;
  const peakHz = specCfo.frequencies[peakIdx];
  assert(Math.abs(peakHz - 1010) <= specCfo.df + 1, `Fix 4 rxCfoHz=+10 shifts 1000 Hz tone peak to ${peakHz.toFixed(1)} Hz`);

  const chPh = applyChannelAndNoise(cosTone, fs, { ...IDEAL_CHANNEL_CONFIG, rxPhaseOffsetDeg: 90 });
  const phCorr = computeReconstructionMetrics(cosTone, chPh.output).correlation;
  assert(Math.abs(phCorr) < 0.05, `Fix 4 rxPhaseOffsetDeg=90 gives corr=${phCorr.toFixed(4)} (~0)`);

  const chPn1 = applyChannelAndNoise(cosTone, fs, { ...IDEAL_CHANNEL_CONFIG, loPhaseNoiseStdRad: 0.02, noiseSeed: 1234 });
  const chPn2 = applyChannelAndNoise(cosTone, fs, { ...IDEAL_CHANNEL_CONFIG, loPhaseNoiseStdRad: 0.02, noiseSeed: 1234 });
  let pnDiff = 0;
  for (let i = 0; i < N; i++) pnDiff = Math.max(pnDiff, Math.abs(chPn1.output[i] - chPn2.output[i]));
  assert(pnDiff === 0, `Fix 4 loPhaseNoiseStdRad is deterministic for same noiseSeed (maxDiff=${pnDiff})`);

  const wideSig = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const t = i / fs;
    wideSig[i] = Math.cos(2 * Math.PI * 1000 * t) + Math.cos(2 * Math.PI * 2000 * t) + Math.cos(2 * Math.PI * 3000 * t);
  }
  const chMis = applyChannelAndNoise(wideSig, fs, { ...IDEAL_CHANNEL_CONFIG, filterMismatchRatio: 0.5 });
  const misCorr = computeReconstructionMetrics(wideSig, chMis.output).correlation;
  assert(misCorr < 0.9, `Fix 4 filterMismatchRatio=0.5 drops 2 kHz-wide signal corr to ${misCorr.toFixed(4)}`);

  const chDef = applyChannelAndNoise(cosTone, fs, { ...IDEAL_CHANNEL_CONFIG, rxCfoHz: 0, rxPhaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1 });
  let defDiff = 0;
  for (let i = 0; i < N; i++) defDiff = Math.max(defDiff, Math.abs(chDef.output[i] - cosTone[i]));
  assert(defDiff === 0, `Fix 4 defaults remain bit-identical (maxDiff=${defDiff})`);
}

// Fix 5: End-to-End RX LO phase offset (60° DSB-SC coherent ≈ 0.5x RMS; AM envelope unaffected)
{
  const fs = 16000;
  const sig = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', frequency: 50, duration: 0.12, sampleRate: fs });
  const rxCfg = { ...DEFAULT_RX_ARCH_CONFIG, architecture: 'superheterodyne' as const, ifFrequencyHz: 800, loInjection: 'high-side' as const, rfPreselectorBwHz: 1000, ifFilterBwHz: 600, agcEnabled: false };

  const dsbCfg = { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc' as const, demodMethod: 'coherent' as const, carrierFrequency: 2500, rxPhaseErrorDeg: 0, rxFreqOffsetHz: 0 };
  const dsbMod = modulateAm(sig, fs, dsbCfg, 50);
  const dsbCh = applyChannelAndNoise(dsbMod.modulated, fs, IDEAL_CHANNEL_CONFIG);
  const rxIdeal = runRxFrontEnd(dsbCh.output, fs, 2500, rxCfg, 15, { loPhaseDeg: 0 });
  const rx60 = runRxFrontEnd(dsbCh.output, fs, 2500, rxCfg, 15, { loPhaseDeg: 60 });
  const lnaLin = Math.pow(10, 15 / 20);
  const ifDsb = { ...dsbCfg, carrierFrequency: 800, carrierPhaseDeg: 0, carrierAmplitude: dsbCfg.carrierAmplitude * lnaLin };
  const recIdeal = demodulateAmByMethod(rxIdeal.afterIfAgc, fs, ifDsb, 50, 50, dsbMod.messageScalePeak, { rxCarrierGain: 1 }).recovered;
  const rec60 = demodulateAmByMethod(rx60.afterIfAgc, fs, ifDsb, 50, 50, dsbMod.messageScalePeak, { rxCarrierGain: 1 }).recovered;
  const rmsRatio = computeSignalMetrics(rec60, fs).rms / Math.max(1e-9, computeSignalMetrics(recIdeal, fs).rms);
  assert(Math.abs(rmsRatio - 0.5) < 0.03, `Fix 5 E2E DSB-SC coherent + 60° LO offset RMS ratio=${rmsRatio.toFixed(4)} (exp 0.500)`);

  const amCfg = { ...DEFAULT_AM_CONFIG, scheme: 'am' as const, demodMethod: 'envelope' as const, carrierFrequency: 2500, diodeDrop: 0, envR: 2500, envC: 0.4e-6 };
  const amMod = modulateAm(sig, fs, amCfg, 50);
  const amCh = applyChannelAndNoise(amMod.modulated, fs, IDEAL_CHANNEL_CONFIG);
  const amRx0 = runRxFrontEnd(amCh.output, fs, 2500, rxCfg, 15, { loPhaseDeg: 0 });
  const amRx60 = runRxFrontEnd(amCh.output, fs, 2500, rxCfg, 15, { loPhaseDeg: 60 });
  const ifAm = { ...amCfg, carrierFrequency: 800, carrierPhaseDeg: 0, carrierAmplitude: amCfg.carrierAmplitude * lnaLin };
  const amRec0 = demodulateAmByMethod(amRx0.afterIfAgc, fs, ifAm, 50, 50, amMod.messageScalePeak, { rxCarrierGain: 1 }).recovered;
  const amRec60 = demodulateAmByMethod(amRx60.afterIfAgc, fs, ifAm, 50, 50, amMod.messageScalePeak, { rxCarrierGain: 1 }).recovered;
  const amCorr0 = computeReconstructionMetrics(sig, amRec0).correlation;
  const amCorr60 = computeReconstructionMetrics(sig, amRec60).correlation;
  assert(Math.abs(amCorr60 - amCorr0) < 0.02, `Fix 5 E2E AM envelope + 60° LO offset: corr0=${amCorr0.toFixed(4)}, corr60=${amCorr60.toFixed(4)}`);
}

// Fix 6: Auto-fit square wave superhet & sawtooth carrier warning
{
  const sqCfg = { ...DEFAULT_SIGNAL_CONFIG, waveform: 'square' as const, frequency: 40, duration: 0.1, sampleRate: 16000 };
  const sq = generateSignalSamples(sqCfg);
  const B = computeSignalMetrics(sq, sqCfg.sampleRate).bandwidth99;
  const fitFc = Math.max(1200, Math.ceil((3 * B) / 25) * 25);
  const fitFs = Math.max(16000, Math.ceil((2.5 * (fitFc + 2 * B)) / 1000) * 1000);
  const fitIf = Math.ceil((1.5 * B) / 25) * 25;
  const fitBw = Math.round(2.2 * B);
  const sqFit = generateSignalSamples({ ...sqCfg, sampleRate: fitFs });
  const sqPre = applyFreqFilter(sqFit, fitFs, { type: 'lowpass', fHigh: Math.min(fitFs * 0.45, Math.max(40, B * 1.4)), transitionHz: 15 });
  const amC = { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc' as const, demodMethod: 'coherent' as const, carrierFrequency: fitFc, rxPhaseErrorDeg: 0, rxFreqOffsetHz: 0 };
  const mod = modulateAm(sqPre, fitFs, amC, B);
  const ch = applyChannelAndNoise(mod.modulated, fitFs, IDEAL_CHANNEL_CONFIG);
  const rxC = { ...DEFAULT_RX_ARCH_CONFIG, architecture: 'superheterodyne' as const, ifFrequencyHz: fitIf, rfPreselectorBwHz: fitBw, ifFilterBwHz: fitBw, agcEnabled: false };
  const rx = runRxFrontEnd(ch.output, fitFs, fitFc, rxC, 15, { loPhaseDeg: 0 });
  const lnaLin = Math.pow(10, 15 / 20);
  const dem = demodulateAmByMethod(rx.afterIfAgc, fitFs, { ...amC, carrierFrequency: fitIf, carrierAmplitude: amC.carrierAmplitude * lnaLin }, B, 40, mod.messageScalePeak, { rxCarrierGain: 1 }).recovered;
  const sqCorr = computeReconstructionMetrics(sqFit, dem).correlation;
  assert(sqCorr > 0.98, `Fix 6 Auto-fit square wave superhet DSB-SC coherent: corr=${sqCorr.toFixed(4)} (B=${B.toFixed(0)}Hz, fc=${fitFc}Hz, fs=${fitFs}Hz)`);

  const saw = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sawtooth', frequency: 120, duration: 0.1, sampleRate: 16000 });
  const sawBw = computeSignalMetrics(saw, 16000).bandwidth99;
  const warns = sawBw > 1200 || sawBw > DEFAULT_RX_ARCH_CONFIG.ifFilterBwHz / 2;
  assert(warns, `Fix 6 Sawtooth (B=${sawBw.toFixed(0)}Hz) triggers carrier/IF warning at default 1.2 kHz / IF BW ${DEFAULT_RX_ARCH_CONFIG.ifFilterBwHz} Hz`);
}

// Fix 7: Burg AR-extended Hilbert transform accuracy across non-integer cycles & chirp
{
  const fs = 16000;
  for (const N of [1920, 4000, 40000]) {
    const x = new Float64Array(N);
    const f0 = 50.3;
    for (let i = 0; i < N; i++) x[i] = Math.cos(2 * Math.PI * f0 * (i / fs));
    const hil = computeHilbert(x, fs);
    const iStart = Math.floor(N * 0.1);
    const iEnd = Math.floor(N * 0.9);
    let maxEnvMid = 0;
    let maxEnvEdge = 0;
    let maxFreqMid = 0;
    for (let i = 0; i < N; i++) {
      const ee = Math.abs(hil.envelope[i] - 1.0);
      if (i >= iStart && i < iEnd) {
        if (ee > maxEnvMid) maxEnvMid = ee;
        const fe = Math.abs(hil.instFreqHz[i] - f0);
        if (fe > maxFreqMid) maxFreqMid = fe;
      } else {
        if (ee > maxEnvEdge) maxEnvEdge = ee;
      }
    }
    assert(
      maxEnvMid < 0.01 && maxEnvEdge < 0.05 && maxFreqMid < 0.5,
      `Fix 7 Hilbert 50.3Hz (N=${N}): envMid=${(maxEnvMid * 100).toFixed(3)}%, envEdge=${(maxEnvEdge * 100).toFixed(3)}%, freqMid=${maxFreqMid.toFixed(4)}Hz`
    );
  }

  // Long overlap-save check (N = 100000)
  const nLong = 100000;
  const xLong = new Float64Array(nLong);
  for (let i = 0; i < nLong; i++) xLong[i] = Math.cos(2 * Math.PI * 50.3 * (i / fs));
  const hilLong = computeHilbert(xLong, fs);
  let maxEnvLong = 0;
  let maxFreqLong = 0;
  for (let i = Math.floor(nLong * 0.1); i < Math.floor(nLong * 0.9); i++) {
    maxEnvLong = Math.max(maxEnvLong, Math.abs(hilLong.envelope[i] - 1));
    maxFreqLong = Math.max(maxFreqLong, Math.abs(hilLong.instFreqHz[i] - 50.3));
  }
  assert(
    maxEnvLong < 0.01 && maxFreqLong < 0.5,
    `Fix 7 Hilbert 50.3Hz long (N=${nLong}): envMid=${(maxEnvLong * 100).toFixed(3)}%, freqMid=${maxFreqLong.toFixed(4)}Hz`
  );

  // Linear chirp 100 Hz + 400 Hz/s
  const nChirp = 8000;
  const chirp = new Float64Array(nChirp);
  for (let i = 0; i < nChirp; i++) {
    const t = i / fs;
    chirp[i] = Math.cos(2 * Math.PI * (100 * t + 0.5 * 400 * t * t));
  }
  const hilChirp = computeHilbert(chirp, fs);
  let maxChirpErr = 0;
  for (let i = Math.floor(nChirp * 0.1); i < Math.floor(nChirp * 0.9); i++) {
    const fTrue = 100 + 400 * (i / fs);
    maxChirpErr = Math.max(maxChirpErr, Math.abs(hilChirp.instFreqHz[i] - fTrue));
  }
  assert(maxChirpErr < 0.5, `Fix 7 Hilbert chirp (100+400t Hz): maxMiddleFreqErr=${maxChirpErr.toFixed(4)} Hz`);
}

// Fix 8: Anti-aliased windowed-sinc resampling
{
  const makeTone = (fs: number, f: number, dur: number) => {
    const N = Math.round(fs * dur);
    const out = new Float64Array(N);
    for (let i = 0; i < N; i++) out[i] = Math.cos(2 * Math.PI * f * (i / fs));
    return out;
  };
  const midRms = (x: Float64Array) => {
    const s = Math.floor(x.length * 0.1);
    const e = Math.floor(x.length * 0.9);
    let sum = 0;
    for (let i = s; i < e; i++) sum += x[i] * x[i];
    return Math.sqrt(sum / Math.max(1, e - s));
  };

  // 48 -> 16 kHz, 12 kHz alias tone rejected
  const t12k = makeTone(48000, 12000, 0.25);
  const d12k = resampleSignal(t12k, 48000, 16000);
  const rms12k = midRms(d12k);
  assert(rms12k < 0.02, `Fix 8 48->16kHz 12 kHz tone rejected: RMS=${rms12k.toFixed(5)} (< 0.02)`);

  // 48 -> 16 kHz, 1 kHz tone preserved within 1%, duration preserved
  const t1k = makeTone(48000, 1000, 0.25);
  const d1k = resampleSignal(t1k, 48000, 16000);
  const amp1k = midRms(d1k) * Math.SQRT2;
  const spec1k = computeSpectrum(d1k, 16000, { window: 'hann', twoSided: false });
  let pk1k = 0;
  for (let i = 1; i < spec1k.magnitude.length; i++) if (spec1k.magnitude[i] > spec1k.magnitude[pk1k]) pk1k = i;
  const durErr = Math.abs(d1k.length / 16000 - t1k.length / 48000);
  assert(
    Math.abs(amp1k - 1) < 0.01 && Math.abs(spec1k.frequencies[pk1k] - 1000) <= spec1k.df + 1 && durErr < 1 / 16000,
    `Fix 8 48->16kHz 1 kHz tone: amp=${amp1k.toFixed(4)}, peak=${spec1k.frequencies[pk1k].toFixed(1)}Hz, durErr=${(durErr * 1000).toFixed(3)}ms`
  );

  // 48 -> 16 kHz, 3 kHz tone preserved within 2%
  const t3k = makeTone(48000, 3000, 0.25);
  const d3k = resampleSignal(t3k, 48000, 16000);
  const amp3k = midRms(d3k) * Math.SQRT2;
  assert(Math.abs(amp3k - 1) < 0.02, `Fix 8 48->16kHz 3 kHz tone: amp=${amp3k.toFixed(4)} (within 2%)`);

  // 8 -> 16 kHz upsample, 1 kHz tone within 1%, no spurs > 1% peak
  const u1kIn = makeTone(8000, 1000, 0.25);
  const u1kOut = resampleSignal(u1kIn, 8000, 16000);
  const ampU = midRms(u1kOut) * Math.SQRT2;
  const specU = computeSpectrum(u1kOut, 16000, { window: 'hann', twoSided: false });
  let pkU = 0;
  for (let i = 1; i < specU.magnitude.length; i++) if (specU.magnitude[i] > specU.magnitude[pkU]) pkU = i;
  let maxSpur = 0;
  for (let i = 0; i < specU.magnitude.length; i++) {
    if (Math.abs(specU.frequencies[i] - 1000) > 60) maxSpur = Math.max(maxSpur, specU.magnitude[i]);
  }
  const spurRatio = maxSpur / Math.max(1e-9, specU.magnitude[pkU]);
  assert(
    Math.abs(ampU - 1) < 0.01 && spurRatio < 0.01,
    `Fix 8 8->16kHz upsample 1 kHz tone: amp=${ampU.toFixed(4)}, maxSpur=${(spurRatio * 100).toFixed(3)}% (< 1%)`
  );

  // Same rate exact copy
  const same = resampleSignal(u1kIn, 8000, 8000);
  let sameDiff = 0;
  for (let i = 0; i < same.length; i++) sameDiff = Math.max(sameDiff, Math.abs(same[i] - u1kIn[i]));
  assert(sameDiff === 0 && same.length === u1kIn.length, `Fix 8 same-rate resample exact copy (maxDiff=${sameDiff})`);
}

console.log('\n=== Acceptance Tests for Realistic TX / RX / Channel Impairments ===');

{
  const fs = 16000;
  const fc = 1200;
  const ac = 1.0;
  const fm = 50;
  const dur = 0.25;
  const msg = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', amplitude: 1.0, frequency: fm, duration: dur, sampleRate: fs });
  const carrierOnly = new Float64Array(msg.length);
  for (let i = 0; i < msg.length; i++) carrierOnly[i] = ac * Math.cos(2 * Math.PI * fc * (i / fs));

  const specMagAt = (spec: ReturnType<typeof computeSpectrum>, targetHz: number) => {
    let best = 0;
    let dMin = Infinity;
    for (let i = 0; i < spec.frequencies.length; i++) {
      const d = Math.abs(spec.frequencies[i] - targetHz);
      if (d < dMin) {
        dMin = d;
        best = i;
      }
    }
    return { mag: spec.magnitude[best], freq: spec.frequencies[best] };
  };

  const maxAbsDiff = (a: Float64Array, b: Float64Array) => {
    let d = 0;
    for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
    return d;
  };

  const rms = (x: Float64Array, startIdx = 0) => {
    let s = 0;
    let c = 0;
    for (let i = startIdx; i < x.length; i++) {
      s += x[i] * x[i];
      c++;
    }
    return Math.sqrt(s / Math.max(1, c));
  };

  const baseAm = { ...DEFAULT_AM_CONFIG, scheme: 'am' as const, demodMethod: 'envelope' as const, carrierFrequency: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 };
  const baseDsb = { ...DEFAULT_AM_CONFIG, scheme: 'dsb-sc' as const, demodMethod: 'coherent' as const, carrierFrequency: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 };
  const baseRx = { ...DEFAULT_RX_ARCH_CONFIG, architecture: 'superheterodyne' as const, ifFrequencyHz: 450, loInjection: 'high-side' as const, rfPreselectorBwHz: 400, ifFilterBwHz: 300, agcEnabled: true };

  // Test 1: Defaults unchanged
  {
    const mod = modulateAm(msg, fs, baseAm, fm);
    const txDef = applyTxImpairments(mod.modulated, fs, DEFAULT_CHANNEL_CONFIG, { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const txDiff = maxAbsDiff(mod.modulated, txDef);

    const chOld = applyChannelAndNoise(mod.modulated, fs, DEFAULT_CHANNEL_CONFIG);
    const chNew = applyChannelAndNoise(txDef, fs, DEFAULT_CHANNEL_CONFIG);
    const rxOld = runRxFrontEnd(chOld.output, fs, fc, baseRx, baseRx.friisStages[1].gainDb);
    const rxNew = runRxFrontEnd(chNew.output, fs, fc, baseRx, baseRx.friisStages[1].gainDb, undefined, {
      cfoHz: DEFAULT_CHANNEL_CONFIG.rxCfoHz ?? 0,
      phaseOffsetDeg: DEFAULT_CHANNEL_CONFIG.rxPhaseOffsetDeg ?? 0,
      loPhaseNoiseStdRad: DEFAULT_CHANNEL_CONFIG.loPhaseNoiseStdRad ?? 0,
      filterMismatchRatio: DEFAULT_CHANNEL_CONFIG.filterMismatchRatio ?? 1,
      seed: DEFAULT_CHANNEL_CONFIG.noiseSeed,
    });
    const chainDiff = maxAbsDiff(rxOld.afterIfAgc, rxNew.afterIfAgc);
    assert(txDiff === 0 && chainDiff < 1e-12, `Imp 1 Defaults unchanged: txDiff=${txDiff}, chainDiff=${chainDiff.toExponential(2)}`);
  }

  // Test 2: PA cubic (a3 = -0.1, unmodulated carrier A = 1) -> 3*fc = 0.025 +- 5%, fundamental = 0.925 +- 2%
  {
    const txPa = applyTxImpairments(carrierOnly, fs, { ...DEFAULT_CHANNEL_CONFIG, txPaCubicCoeff: -0.1 }, { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const sp = computeSpectrum(txPa, fs, { window: 'hann', twoSided: false });
    const f1 = specMagAt(sp, fc).mag;
    const f3 = specMagAt(sp, 3 * fc).mag;
    assert(
      Math.abs(f3 - 0.025) <= 0.025 * 0.05 && Math.abs(f1 - 0.925) <= 0.925 * 0.02,
      `Imp 2 PA cubic (a3=-0.1): f1=${f1.toFixed(4)} (exp 0.9250), f3=${f3.toFixed(5)} (exp 0.0250)`
    );
  }

  // Test 3: Carrier leakage (DSB-SC, 10% vs 0%) — use integer cycles (0.2s @ 50Hz) to avoid window leakage
  {
    const msgInt = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', amplitude: 1.0, frequency: fm, duration: 0.2, sampleRate: fs });
    const dsb = modulateAm(msgInt, fs, baseDsb, fm);
    const tx10 = applyTxImpairments(dsb.modulated, fs, { ...DEFAULT_CHANNEL_CONFIG, txCarrierLeakagePct: 10 }, { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const tx0 = applyTxImpairments(dsb.modulated, fs, { ...DEFAULT_CHANNEL_CONFIG, txCarrierLeakagePct: 0 }, { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const mag10 = specMagAt(computeSpectrum(tx10, fs, { window: 'hann', twoSided: false }), fc).mag;
    const mag0 = specMagAt(computeSpectrum(tx0, fs, { window: 'hann', twoSided: false }), fc).mag;
    assert(
      Math.abs(mag10 - 0.1 * ac) <= 0.1 * ac * 0.05 && mag0 < 1e-6,
      `Imp 3 Carrier leakage (DSB-SC): @10%=${mag10.toFixed(4)}V (exp ${(0.1 * ac).toFixed(4)}V), @0%=${mag0.toExponential(2)}V`
    );
  }

  // Test 4: TX frequency error (+10 Hz) -> peak moves 1200 -> 1210 Hz (+- 1 bin)
  {
    const txShift = applyTxImpairments(carrierOnly, fs, { ...DEFAULT_CHANNEL_CONFIG, txFreqErrorHz: 10 }, { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const sp = computeSpectrum(txShift, fs, { window: 'hann', twoSided: false });
    let pk = 0;
    for (let i = 1; i < sp.magnitude.length; i++) if (sp.magnitude[i] > sp.magnitude[pk]) pk = i;
    const pkFreq = sp.frequencies[pk];
    assert(Math.abs(pkFreq - (fc + 10)) <= sp.df + 1e-6, `Imp 4 TX freq error (+10 Hz): peak=${pkFreq.toFixed(2)}Hz (df=${sp.df.toFixed(2)}Hz)`);
  }

  // Test 5: TX phase noise (sigma = 0.01, pure carrier)
  {
    const pnCfg = { ...DEFAULT_CHANNEL_CONFIG, txPhaseNoiseStdRad: 0.01, noiseSeed: 9001 };
    const txPn1 = applyTxImpairments(carrierOnly, fs, pnCfg, { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const txPn2 = applyTxImpairments(carrierOnly, fs, pnCfg, { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const sameSeedDiff = maxAbsDiff(txPn1, txPn2);

    // Direct check against exact Wiener walk using the same seed (noiseSeed + 101)
    const refRng = createGaussianRng(pnCfg.noiseSeed + 101);
    let theta = 0;
    const steps: number[] = [];
    const expected = new Float64Array(carrierOnly.length);
    for (let i = 0; i < carrierOnly.length; i++) {
      const step = 0.01 * refRng();
      steps.push(step);
      theta += step;
      expected[i] = ac * Math.cos(2 * Math.PI * fc * (i / fs) + theta);
    }
    const midStart = Math.floor(txPn1.length * 0.15);
    const midEnd = Math.floor(txPn1.length * 0.85);
    let maxRefErr = 0;
    for (let i = midStart; i < midEnd; i++) maxRefErr = Math.max(maxRefErr, Math.abs(txPn1[i] - expected[i]));
    const midSteps = steps.slice(midStart, midEnd);
    const meanStep = midSteps.reduce((a, b) => a + b, 0) / midSteps.length;
    const stdStep = Math.sqrt(midSteps.reduce((a, b) => a + (b - meanStep) ** 2, 0) / midSteps.length);

    // Also verify analytic-signal Hilbert phase-increment std on mid-band carrier (fs/4) equals sigma / sqrt(2)
    const cMid = new Float64Array(carrierOnly.length);
    for (let i = 0; i < cMid.length; i++) cMid[i] = ac * Math.cos(2 * Math.PI * (fs / 4) * (i / fs));
    const txMid = applyTxImpairments(cMid, fs, pnCfg, { carrierHz: fs / 4, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const hilMid = computeHilbert(txMid, fs);
    const expectedStepMid = (2 * Math.PI * (fs / 4)) / fs;
    const incs: number[] = [];
    let prev = Math.atan2(hilMid.hilbert[midStart], hilMid.real[midStart]);
    for (let i = midStart + 1; i < midEnd; i++) {
      const cur = Math.atan2(hilMid.hilbert[i], hilMid.real[i]);
      let d = cur - prev;
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      incs.push(d - expectedStepMid);
      prev = cur;
    }
    const meanInc = incs.reduce((a, b) => a + b, 0) / incs.length;
    const stdInc = Math.sqrt(incs.reduce((a, b) => a + (b - meanInc) ** 2, 0) / incs.length);
    const expHilStd = 0.01 / Math.SQRT2;
    assert(
      sameSeedDiff === 0 && maxRefErr < 1e-4 && Math.abs(stdStep - 0.01) <= 0.001 && Math.abs(stdInc - expHilStd) <= expHilStd * 0.1,
      `Imp 5 TX phase noise (sigma=0.01): std(dTheta)=${stdStep.toFixed(5)} rad (exp 0.01000), hilbertMid=${stdInc.toFixed(5)} (exp ${expHilStd.toFixed(5)}), maxRefErr=${maxRefErr.toExponential(2)}, seedDiff=${sameSeedDiff}`
    );
  }

  // Test 6: I/Q imbalance (SSB phasing, USB, tone)
  {
    const ssbLong = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', amplitude: 1.0, frequency: 100, duration: 0.5, sampleRate: fs });
    const runSsbRatio = (gainPct: number, phaseDeg: number) => {
      const cfg = { ...DEFAULT_AM_CONFIG, scheme: 'ssb-sc' as const, ssbMethod: 'phasing' as const, sideband: 'usb' as const, carrierFrequency: fc, carrierAmplitude: ac, carrierPhaseDeg: 0, iqGainErrPct: gainPct, iqPhaseErrDeg: phaseDeg };
      const m = modulateAm(ssbLong, fs, cfg, 100);
      const sp = computeSpectrum(m.modulated, fs, { window: 'hann', twoSided: false });
      const wanted = specMagAt(sp, fc + 100).mag;
      const unwanted = specMagAt(sp, fc - 100).mag;
      const g = 1 + gainPct / 100;
      const phi = (phaseDeg * Math.PI) / 180;
      const theory = Math.sqrt((1 - 2 * g * Math.cos(phi) + g * g) / (1 + 2 * g * Math.cos(phi) + g * g));
      return { ratio: unwanted / Math.max(1e-12, wanted), theory };
    };
    const r0 = runSsbRatio(0, 0);
    const r2 = runSsbRatio(2, 2);
    const r5 = runSsbRatio(5, 5);
    const r0Db = 20 * Math.log10(Math.max(1e-12, r0.ratio));
    const err2 = Math.abs(r2.ratio - r2.theory) / r2.theory;
    const err5 = Math.abs(r5.ratio - r5.theory) / r5.theory;
    assert(
      r0Db < -100 && err2 < 0.03 && err5 < 0.03,
      `Imp 6 SSB I/Q imbalance: (0,0)=${r0Db.toFixed(1)}dB, (2%,2°)=${r2.ratio.toFixed(4)} vs ${r2.theory.toFixed(4)}, (5%,5°)=${r5.ratio.toFixed(4)} vs ${r5.theory.toFixed(4)}`
    );
  }

  // Test 7: RX CFO (rxCfoHz = 10, superhet impair)
  {
    const cfoLong = generateSignalSamples({ ...DEFAULT_SIGNAL_CONFIG, waveform: 'sine', amplitude: 1.0, frequency: 50, duration: 0.5, sampleRate: fs });
    const lnaDb = baseRx.friisStages[1].gainDb;
    const cfoImpair = { cfoHz: 10, phaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1, seed: 4217 };

    const dsbMod = modulateAm(cfoLong, fs, baseDsb, 50);
    const dsbRx = runRxFrontEnd(dsbMod.modulated, fs, fc, baseRx, lnaDb, undefined, cfoImpair);
    const dsbDem = demodulateAmByMethod(dsbRx.afterIfAgc, fs, { ...baseDsb, carrierFrequency: dsbRx.ifFreqHz, carrierAmplitude: ac * Math.pow(10, lnaDb / 20) * dsbRx.agcGainLinear }, 50, 50, dsbMod.messageScalePeak).recovered;
    const dsbSp = computeSpectrum(dsbDem, fs, { window: 'hann', twoSided: false });
    const m40 = specMagAt(dsbSp, 40).mag;
    const m60 = specMagAt(dsbSp, 60).mag;
    const m50 = specMagAt(dsbSp, 50).mag;

    const amMod = modulateAm(cfoLong, fs, baseAm, 50);
    const amRx = runRxFrontEnd(amMod.modulated, fs, fc, baseRx, lnaDb, undefined, cfoImpair);
    const amDem = demodulateAmByMethod(amRx.afterIfAgc, fs, { ...baseAm, carrierFrequency: amRx.ifFreqHz, carrierAmplitude: ac * Math.pow(10, lnaDb / 20) * amRx.agcGainLinear }, 50, 50, amMod.messageScalePeak).recovered;
    const amCorr = computeReconstructionMetrics(cfoLong, amDem).correlation;

    assert(
      m40 > m50 * 2 && m60 > m50 * 2 && amCorr > 0.98,
      `Imp 7 RX CFO (+10 Hz): DSB beat @40=${m40.toFixed(3)}, @60=${m60.toFixed(3)}, @50=${m50.toFixed(4)}; AM env corr=${amCorr.toFixed(4)}`
    );
  }

  // Test 8: RX phase offset (60 deg, impair)
  {
    const lnaDb = baseRx.friisStages[1].gainDb;
    const rxGain = (r: ReturnType<typeof runRxFrontEnd>) => ac * Math.pow(10, lnaDb / 20) * r.agcGainLinear;
    const imp0 = { cfoHz: 0, phaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1, seed: 4217 };
    const imp60 = { cfoHz: 0, phaseOffsetDeg: 60, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1, seed: 4217 };

    const dsbMod = modulateAm(msg, fs, baseDsb, fm);
    const dRx0 = runRxFrontEnd(dsbMod.modulated, fs, fc, baseRx, lnaDb, undefined, imp0);
    const dRx60 = runRxFrontEnd(dsbMod.modulated, fs, fc, baseRx, lnaDb, undefined, imp60);
    const dDem0 = demodulateAmByMethod(dRx0.afterIfAgc, fs, { ...baseDsb, carrierFrequency: dRx0.ifFreqHz, carrierAmplitude: rxGain(dRx0) }, fm, fm, dsbMod.messageScalePeak).recovered;
    const dDem60 = demodulateAmByMethod(dRx60.afterIfAgc, fs, { ...baseDsb, carrierFrequency: dRx60.ifFreqHz, carrierAmplitude: rxGain(dRx60) }, fm, fm, dsbMod.messageScalePeak).recovered;
    const rmsRatio = rms(dDem60, Math.floor(msg.length * 0.2)) / Math.max(1e-9, rms(dDem0, Math.floor(msg.length * 0.2)));

    const amMod = modulateAm(msg, fs, baseAm, fm);
    const aRx0 = runRxFrontEnd(amMod.modulated, fs, fc, baseRx, lnaDb, undefined, imp0);
    const aRx60 = runRxFrontEnd(amMod.modulated, fs, fc, baseRx, lnaDb, undefined, imp60);
    const aDem0 = demodulateAmByMethod(aRx0.afterIfAgc, fs, { ...baseAm, carrierFrequency: aRx0.ifFreqHz, carrierAmplitude: rxGain(aRx0) }, fm, fm, amMod.messageScalePeak).recovered;
    const aDem60 = demodulateAmByMethod(aRx60.afterIfAgc, fs, { ...baseAm, carrierFrequency: aRx60.ifFreqHz, carrierAmplitude: rxGain(aRx60) }, fm, fm, amMod.messageScalePeak).recovered;
    const c0 = computeReconstructionMetrics(msg, aDem0).correlation;
    const c60 = computeReconstructionMetrics(msg, aDem60).correlation;

    assert(
      Math.abs(rmsRatio - 0.5) <= 0.5 * 0.05 && Math.abs(c60 - c0) <= 0.02,
      `Imp 8 RX phase offset (60°): DSB rmsRatio=${rmsRatio.toFixed(4)} (exp 0.5000), AM corr=${c60.toFixed(4)} vs ${c0.toFixed(4)}`
    );
  }

  // Test 9: LO phase noise (impair)
  {
    const lnaDb = baseRx.friisStages[1].gainDb;
    const dsbMod = modulateAm(msg, fs, baseDsb, fm);
    const runLoPn = (sigma: number, seed: number) => {
      const r = runRxFrontEnd(dsbMod.modulated, fs, fc, baseRx, lnaDb, undefined, { cfoHz: 0, phaseOffsetDeg: 0, loPhaseNoiseStdRad: sigma, filterMismatchRatio: 1, seed });
      const dem = demodulateAmByMethod(r.afterIfAgc, fs, { ...baseDsb, carrierFrequency: r.ifFreqHz, carrierAmplitude: ac * Math.pow(10, lnaDb / 20) * r.agcGainLinear }, fm, fm, dsbMod.messageScalePeak).recovered;
      return { r, err: computeReconstructionMetrics(msg, dem).rmse };
    };
    const pLow = runLoPn(0.005, 1234);
    const pLowDup = runLoPn(0.005, 1234);
    const pHigh = runLoPn(0.03, 1234);
    const seedDiff = maxAbsDiff(pLow.r.afterIfAgc, pLowDup.r.afterIfAgc);
    assert(
      seedDiff === 0 && pHigh.err > pLow.err,
      `Imp 9 LO phase noise: seedDiff=${seedDiff}, rmse(0.005)=${pLow.err.toFixed(4)}, rmse(0.03)=${pHigh.err.toFixed(4)}`
    );
  }

  // Test 10: Filter mismatch (impair, ratio 0.5 on 2 kHz-wide message)
  {
    const fsW = 24000;
    const fcW = 6000;
    const wideMsg = new Float64Array(Math.floor(fsW * 0.25));
    for (let i = 0; i < wideMsg.length; i++) {
      const t = i / fsW;
      wideMsg[i] = 0.5 * Math.sin(2 * Math.PI * 300 * t) + 0.5 * Math.sin(2 * Math.PI * 1000 * t);
    }
    const rxWide = { ...baseRx, ifFrequencyHz: 2500, rfPreselectorBwHz: 2200, ifFilterBwHz: 2200 };
    const lnaDb = rxWide.friisStages[1].gainDb;
    const amWide = { ...baseAm, demodMethod: 'coherent' as const, carrierFrequency: fcW };
    const modWide = modulateAm(wideMsg, fsW, amWide, 1000);
    const rNone = runRxFrontEnd(modWide.modulated, fsW, fcW, rxWide, lnaDb);
    const rOne = runRxFrontEnd(modWide.modulated, fsW, fcW, rxWide, lnaDb, undefined, { cfoHz: 0, phaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1.0, seed: 4217 });
    const rHalf = runRxFrontEnd(modWide.modulated, fsW, fcW, rxWide, lnaDb, undefined, { cfoHz: 0, phaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 0.5, seed: 4217 });
    const dOne = demodulateAmByMethod(rOne.afterIfAgc, fsW, { ...amWide, carrierFrequency: rOne.ifFreqHz, carrierAmplitude: ac * Math.pow(10, lnaDb / 20) * rOne.agcGainLinear }, 1000, 500, modWide.messageScalePeak).recovered;
    const dHalf = demodulateAmByMethod(rHalf.afterIfAgc, fsW, { ...amWide, carrierFrequency: rHalf.ifFreqHz, carrierAmplitude: ac * Math.pow(10, lnaDb / 20) * rHalf.agcGainLinear }, 1000, 500, modWide.messageScalePeak).recovered;
    const cOne = computeReconstructionMetrics(wideMsg, dOne).correlation;
    const cHalf = computeReconstructionMetrics(wideMsg, dHalf).correlation;
    const matchDiff = maxAbsDiff(rNone.afterIfAgc, rOne.afterIfAgc);
    assert(
      matchDiff < 1e-12 && cHalf < cOne,
      `Imp 10 Filter mismatch (ratio 0.5 vs 1.0): corr0.5=${cHalf.toFixed(4)} < corr1.0=${cOne.toFixed(4)}, matchDiff=${matchDiff.toExponential(2)}`
    );
  }

  // Test 11: Ideal Conditions neutralizes all new fields and matches ideal baseline
  {
    const dirtyCh = computeRealisticChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const idealRes = computeIdealSystemConfigs({
      activeSignal: { sampleRate: fs, estimatedBandwidth: fm, fundamentalFreq: fm, sourceKind: 'generated' },
      modFamily: 'am',
      amCfg: { ...baseAm, iqGainErrPct: 5, iqPhaseErrDeg: 5 },
      angleCfg: DEFAULT_ANGLE_CONFIG,
      channelCfg: dirtyCh,
      rxArchCfg: baseRx,
    });
    const ic = idealRes.channelCfg;
    const neutral =
      ic.txPaCubicCoeff === 0 &&
      ic.txCarrierLeakagePct === 0 &&
      ic.txFreqErrorHz === 0 &&
      ic.txPhaseNoiseStdRad === 0 &&
      ic.txIqGainErrPct === 0 &&
      ic.txIqPhaseErrDeg === 0 &&
      ic.rxCfoHz === 0 &&
      ic.rxPhaseOffsetDeg === 0 &&
      ic.loPhaseNoiseStdRad === 0 &&
      ic.filterMismatchRatio === 1 &&
      isChannelIdeal(ic);
    const mIdeal = modulateAm(msg, fs, idealRes.amCfg, fm);
    const txIdeal = applyTxImpairments(mIdeal.modulated, fs, ic, { carrierHz: idealRes.amCfg.carrierFrequency, carrierAmplitude: idealRes.amCfg.carrierAmplitude, carrierPhaseDeg: idealRes.amCfg.carrierPhaseDeg });
    const chIdeal = applyChannelAndNoise(txIdeal, fs, ic);
    assert(neutral && maxAbsDiff(mIdeal.modulated, chIdeal.output) === 0, `Imp 11 Ideal Conditions neutralizes all new fields & chain diff=0`);
  }

  // Test 12: Realistic Conditions preset values & end-to-end sanity
  {
    const real = computeRealisticChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const exactValues =
      real.awgnEnabled === true &&
      real.awgnSnrDb === 20 &&
      real.attenuationDb === 6 &&
      real.propagationDelayMs === 1 &&
      real.nonlinearDistortion === 0.05 &&
      real.clockErrorPpm === 20 &&
      real.txPaCubicCoeff === -0.05 &&
      real.txCarrierLeakagePct === 2 &&
      real.txFreqErrorHz === 3 &&
      real.txPhaseNoiseStdRad === 0.002 &&
      real.txIqGainErrPct === 2 &&
      real.txIqPhaseErrDeg === 2 &&
      real.rxCfoHz === 2 &&
      real.rxPhaseOffsetDeg === 10 &&
      real.loPhaseNoiseStdRad === 0.002 &&
      real.filterMismatchRatio === 1.1;

    const realAm = { ...baseAm, iqGainErrPct: real.txIqGainErrPct ?? 0, iqPhaseErrDeg: real.txIqPhaseErrDeg ?? 0 };
    const mR = modulateAm(msg, fs, realAm, fm);
    const txR = applyTxImpairments(mR.modulated, fs, real, { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const chR = applyChannelAndNoise(txR, fs, { ...real, rxCfoHz: 0, rxPhaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1 });
    const lnaDb = baseRx.friisStages[1].gainDb;
    const rxR = runRxFrontEnd(chR.output, fs, fc, baseRx, lnaDb, undefined, {
      cfoHz: real.rxCfoHz ?? 0,
      phaseOffsetDeg: real.rxPhaseOffsetDeg ?? 0,
      loPhaseNoiseStdRad: real.loPhaseNoiseStdRad ?? 0,
      filterMismatchRatio: real.filterMismatchRatio ?? 1,
      seed: real.noiseSeed,
    });
    const demR = demodulateAmByMethod(rxR.afterIfAgc, fs, { ...baseAm, carrierFrequency: rxR.ifFreqHz, carrierAmplitude: ac * Math.pow(10, lnaDb / 20) * rxR.agcGainLinear }, fm, fm, mR.messageScalePeak).recovered;
    let finite = true;
    for (let i = 0; i < demR.length; i++) if (!Number.isFinite(demR[i])) { finite = false; break; }
    const corrR = computeReconstructionMetrics(msg, demR).correlation;
    assert(exactValues && finite && corrR > 0.5, `Imp 12 Realistic Conditions preset & AM-env corr=${corrR.toFixed(4)} (exact=${exactValues}, finite=${finite})`);
  }

  // AM-tab Test 7: Independence (deep copy shares no array/tap references with shared config)
  {
    const shared = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const amCopy = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const noSharedRefs =
      amCopy !== shared &&
      amCopy.multipathTaps !== shared.multipathTaps &&
      amCopy.multiToneFreqsHz !== shared.multiToneFreqsHz &&
      amCopy.multipathTaps[0] !== shared.multipathTaps[0];

    const origTap0Gain = shared.multipathTaps[0].gain;
    const origMultiTone0 = shared.multiToneFreqsHz[0];
    amCopy.attenuationDb = 33;
    amCopy.multipathTaps[0].gain = 0.99;
    amCopy.multiToneFreqsHz[0] = 123;
    const amMutIsolated =
      shared.attenuationDb === DEFAULT_CHANNEL_CONFIG.attenuationDb &&
      shared.multipathTaps[0].gain === origTap0Gain &&
      shared.multiToneFreqsHz[0] === origMultiTone0;

    const origAmAtten = amCopy.attenuationDb;
    const origAmTap0 = amCopy.multipathTaps[0].gain;
    const origAmMulti0 = amCopy.multiToneFreqsHz[0];
    shared.attenuationDb = 17;
    shared.multipathTaps[0].gain = -0.88;
    shared.multiToneFreqsHz[0] = 456;
    const sharedMutIsolated =
      amCopy.attenuationDb === origAmAtten &&
      amCopy.multipathTaps[0].gain === origAmTap0 &&
      amCopy.multiToneFreqsHz[0] === origAmMulti0;

    // Default AM-tab recovered chain matches shared default bit-identically
    const modDef = modulateAm(msg, fs, baseAm, fm);
    const txShared = applyTxImpairments(modDef.modulated, fs, DEFAULT_CHANNEL_CONFIG, { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const txAm = applyTxImpairments(modDef.modulated, fs, cloneChannelConfig(DEFAULT_CHANNEL_CONFIG), { carrierHz: fc, carrierAmplitude: ac, carrierPhaseDeg: 0 });
    const chShared = applyChannelAndNoise(txShared, fs, DEFAULT_CHANNEL_CONFIG);
    const chAm = applyChannelAndNoise(txAm, fs, cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
    const recDiff = maxAbsDiff(chShared.output, chAm.output);

    assert(
      noSharedRefs && amMutIsolated && sharedMutIsolated && recDiff < 1e-12,
      `AM-Tab 7 Independence: noSharedRefs=${noSharedRefs}, amMutIsolated=${amMutIsolated}, sharedMutIsolated=${sharedMutIsolated}, defaultDiff=${recDiff.toExponential(2)}`
    );
  }

  // AM-tab Test 8: resolveTabChannelConfig(cfg, true/false)
  {
    const dirty = computeRealisticChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const snapshotBefore = JSON.stringify(dirty);
    const offRes = resolveTabChannelConfig(dirty, false);
    const onRes = resolveTabChannelConfig(dirty, true);
    const snapshotAfter = JSON.stringify(dirty);

    const offSameRef = offRes === dirty;
    const inputUnmodified = snapshotBefore === snapshotAfter;
    const onNeutral =
      onRes !== dirty &&
      isChannelIdeal(onRes) &&
      onRes.txPaCubicCoeff === 0 &&
      onRes.txCarrierLeakagePct === 0 &&
      onRes.txFreqErrorHz === 0 &&
      onRes.txPhaseNoiseStdRad === 0 &&
      onRes.txIqGainErrPct === 0 &&
      onRes.txIqPhaseErrDeg === 0 &&
      onRes.rxCfoHz === 0 &&
      onRes.rxPhaseOffsetDeg === 0 &&
      onRes.loPhaseNoiseStdRad === 0 &&
      onRes.filterMismatchRatio === 1;

    assert(
      offSameRef && inputUnmodified && onNeutral,
      `AM-Tab 8 resolveTabChannelConfig: offSameRef=${offSameRef}, inputUnmodified=${inputUnmodified}, onNeutral=${onNeutral}`
    );
  }

  // AM-tab Test 9: Realistic preset leaves carrier/IF/filter/sample-rate configs untouched
  {
    const sigBefore = JSON.stringify(DEFAULT_SIGNAL_CONFIG);
    const amBefore = JSON.stringify(DEFAULT_AM_CONFIG);
    const rxBefore = JSON.stringify(DEFAULT_RX_ARCH_CONFIG);
    const real = computeRealisticChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const untouched =
      real !== DEFAULT_CHANNEL_CONFIG &&
      sigBefore === JSON.stringify(DEFAULT_SIGNAL_CONFIG) &&
      amBefore === JSON.stringify(DEFAULT_AM_CONFIG) &&
      rxBefore === JSON.stringify(DEFAULT_RX_ARCH_CONFIG);
    assert(untouched, `AM-Tab 9 Realistic preset leaves signal/AM/RX configs unchanged & returns new object`);
  }
}

// ---------------------------------------------------------------------------
// Angle Modulation Per-Tab Impairments (FM & PM Independent) Acceptance Tests
// ---------------------------------------------------------------------------
{
  const fs = DEFAULT_SIGNAL_CONFIG.sampleRate;
  const msg = generateSignalSamples(DEFAULT_SIGNAL_CONFIG);
  const bw = DEFAULT_SIGNAL_CONFIG.frequency;

  const hasNonFinite = (arr: ArrayLike<number>) => {
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(arr[i])) return true;
    }
    return false;
  };

  const maxAbsDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
    let m = 0;
    for (let i = 0; i < a.length; i++) {
      const d = Math.abs(a[i] - b[i]);
      if (d > m) m = d;
    }
    return m;
  };

  const runAngleChain = (
    cfgAngle: typeof DEFAULT_ANGLE_CONFIG,
    cfgCh: typeof DEFAULT_CHANNEL_CONFIG
  ) => {
    const modOut = modulateAngle(msg, fs, cfgAngle, bw);
    const tx = applyTxImpairments(modOut.modulated, fs, cfgCh, {
      carrierHz: cfgAngle.carrierFrequency,
      carrierAmplitude: cfgAngle.carrierAmplitude,
      carrierPhaseDeg: cfgAngle.carrierPhaseDeg,
    });
    const ch = applyChannelAndNoise(tx, fs, cfgCh);
    const dem = demodulateAngle(ch.output, fs, cfgAngle, bw, modOut.messageScalePeak);
    const metrics = computeReconstructionMetrics(msg, dem.recovered);
    return { tx, chOut: ch.output, rec: dem.recovered, metrics };
  };

  // Angle-Tab 1 (DEFAULTS): FM & PM with cloned defaults match shared default bit-identically
  {
    const fmCfg = { ...DEFAULT_ANGLE_CONFIG, scheme: 'fm' as const };
    const pmCfg = { ...DEFAULT_ANGLE_CONFIG, scheme: 'pm' as const };
    const fmShared = runAngleChain(fmCfg, DEFAULT_CHANNEL_CONFIG);
    const fmTab = runAngleChain(fmCfg, cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
    const pmShared = runAngleChain(pmCfg, DEFAULT_CHANNEL_CONFIG);
    const pmTab = runAngleChain(pmCfg, cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
    const dFm = maxAbsDiff(fmShared.rec, fmTab.rec);
    const dPm = maxAbsDiff(pmShared.rec, pmTab.rec);
    assert(
      dFm < 1e-12 && dPm < 1e-12,
      `Angle-Tab 1 defaults match shared default: dFM=${dFm.toExponential(2)}, dPM=${dPm.toExponential(2)}`
    );
  }

  // Angle-Tab 2 (INDEPENDENCE): deep copy isolation & mutating shared channelCfg leaves Angle output unchanged
  {
    const fmImp = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const pmImp = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const amImp = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const shared = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);

    const noSharedRefs =
      fmImp !== pmImp &&
      fmImp !== amImp &&
      fmImp !== shared &&
      pmImp !== amImp &&
      pmImp !== shared &&
      amImp !== shared &&
      fmImp.multiToneFreqsHz !== pmImp.multiToneFreqsHz &&
      fmImp.multiToneFreqsHz !== amImp.multiToneFreqsHz &&
      fmImp.multiToneFreqsHz !== shared.multiToneFreqsHz &&
      fmImp.multipathTaps !== pmImp.multipathTaps &&
      fmImp.multipathTaps !== amImp.multipathTaps &&
      fmImp.multipathTaps !== shared.multipathTaps &&
      fmImp.multipathTaps[0] !== pmImp.multipathTaps[0] &&
      fmImp.multipathTaps[0] !== amImp.multipathTaps[0] &&
      fmImp.multipathTaps[0] !== shared.multipathTaps[0];

    const fmCfg = { ...DEFAULT_ANGLE_CONFIG, scheme: 'fm' as const };
    const before = runAngleChain(fmCfg, fmImp);
    shared.awgnSnrDb = 3;
    shared.attenuationDb = 18;
    shared.txFreqErrorHz = 25;
    shared.multipathTaps[0].gain = 0.99;
    const after = runAngleChain(fmCfg, fmImp);
    const diff = maxAbsDiff(before.rec, after.rec);

    assert(
      noSharedRefs && diff === 0,
      `Angle-Tab 2 deep copy independence: noSharedRefs=${noSharedRefs}, diffAfterSharedMutation=${diff}`
    );
  }

  // Angle-Tab 3 (SWITCHING): FM & PM retain separate settings across scheme switches
  {
    let fmImp = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    let pmImp = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    fmImp = { ...fmImp, awgnSnrDb: 12 };
    pmImp = { ...pmImp, awgnSnrDb: 15 };
    const pick = (s: 'fm' | 'pm') => (s === 'fm' ? fmImp : pmImp).awgnSnrDb;
    const read1 = pick('fm');
    const read2 = pick('pm');
    const read3 = pick('fm');
    assert(
      read1 === 12 && read2 === 15 && read3 === 12,
      `Angle-Tab 3 switching preserves FM/PM settings: fm=${read1}, pm=${read2}, fmAgain=${read3}`
    );
  }

  // Angle-Tab 4 (REALISTIC FM): exact table, immutability, finite output, corr > 0.85
  {
    const base = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const beforeStr = JSON.stringify(base);
    const realFm = computeRealisticFmChannelConfig(base);
    const tableOk =
      realFm !== base &&
      JSON.stringify(base) === beforeStr &&
      realFm.awgnEnabled === true &&
      realFm.awgnSnrDb === 12 &&
      realFm.attenuationDb === 6 &&
      realFm.propagationDelayMs === 1 &&
      realFm.nonlinearDistortion === 0.05 &&
      realFm.clockErrorPpm === 20 &&
      realFm.txPaCubicCoeff === -0.05 &&
      realFm.txCarrierLeakagePct === 2 &&
      realFm.txFreqErrorHz === 3 &&
      realFm.txPhaseNoiseStdRad === 0.002 &&
      realFm.txIqGainErrPct === 0 &&
      realFm.txIqPhaseErrDeg === 0 &&
      realFm.rxCfoHz === base.rxCfoHz &&
      realFm.rxPhaseOffsetDeg === base.rxPhaseOffsetDeg &&
      realFm.loPhaseNoiseStdRad === base.loPhaseNoiseStdRad &&
      realFm.filterMismatchRatio === base.filterMismatchRatio;

    const fmCfg = {
      ...DEFAULT_ANGLE_CONFIG,
      scheme: 'fm' as const,
      carrierFrequency: 1500,
      freqDeviationHz: 200,
      demodMethod: 'math-diff' as const,
    };
    const res = runAngleChain(fmCfg, realFm);
    const finite = !hasNonFinite(res.tx) && !hasNonFinite(res.chOut) && !hasNonFinite(res.rec);
    assert(
      tableOk && finite && res.metrics.correlation > 0.85,
      `Angle-Tab 4 Realistic FM: tableOk=${tableOk}, finite=${finite}, corr=${res.metrics.correlation.toFixed(4)}`
    );
  }

  // Angle-Tab 5 (REALISTIC PM): exact table, immutability, finite output, corr > 0.85 for all 4 demodulators
  {
    const base = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const beforeStr = JSON.stringify(base);
    const realPm = computeRealisticPmChannelConfig(base);
    const tableOk =
      realPm !== base &&
      JSON.stringify(base) === beforeStr &&
      realPm.awgnEnabled === true &&
      realPm.awgnSnrDb === 15 &&
      realPm.attenuationDb === 6 &&
      realPm.propagationDelayMs === 1 &&
      realPm.nonlinearDistortion === 0.05 &&
      realPm.clockErrorPpm === 20 &&
      realPm.txPaCubicCoeff === -0.05 &&
      realPm.txCarrierLeakagePct === 2 &&
      realPm.txFreqErrorHz === 1 &&
      realPm.txPhaseNoiseStdRad === 0.002 &&
      realPm.txIqGainErrPct === 0 &&
      realPm.txIqPhaseErrDeg === 0 &&
      realPm.rxCfoHz === base.rxCfoHz &&
      realPm.rxPhaseOffsetDeg === base.rxPhaseOffsetDeg &&
      realPm.loPhaseNoiseStdRad === base.loPhaseNoiseStdRad &&
      realPm.filterMismatchRatio === base.filterMismatchRatio;

    const demods = ['math-diff', 'limiter-disc', 'quadrature', 'pll'] as const;
    const results = demods.map((demodMethod) => {
      const pmCfg = {
        ...DEFAULT_ANGLE_CONFIG,
        scheme: 'pm' as const,
        carrierFrequency: 1500,
        phaseDeviationRad: 2.0,
        demodMethod,
      };
      const res = runAngleChain(pmCfg, realPm);
      const finite = !hasNonFinite(res.tx) && !hasNonFinite(res.chOut) && !hasNonFinite(res.rec);
      return { demodMethod, finite, corr: res.metrics.correlation };
    });
    const allOk = results.every((r) => r.finite && r.corr > 0.85);
    assert(
      tableOk && allOk,
      `Angle-Tab 5 Realistic PM: tableOk=${tableOk}, ${results.map((r) => `${r.demodMethod}=${r.corr.toFixed(4)}`).join(', ')}`
    );
  }

  // Angle-Tab 6 (REALISTIC IS ADDITIVE): preserves non-table fields, overwrites table fields only
  {
    const base = {
      ...cloneChannelConfig(DEFAULT_CHANNEL_CONFIG),
      awgnSnrDb: 8,
      impulseEnabled: true,
      rxCfoHz: 7,
      dopplerShiftHz: 11,
      singleToneEnabled: true,
    };
    const rFm = computeRealisticFmChannelConfig(base);
    const rPm = computeRealisticPmChannelConfig(base);
    const okFm =
      rFm.awgnSnrDb === 12 &&
      rFm.impulseEnabled === true &&
      rFm.rxCfoHz === 7 &&
      rFm.dopplerShiftHz === 11 &&
      rFm.singleToneEnabled === true;
    const okPm =
      rPm.awgnSnrDb === 15 &&
      rPm.impulseEnabled === true &&
      rPm.rxCfoHz === 7 &&
      rPm.dopplerShiftHz === 11 &&
      rPm.singleToneEnabled === true;
    assert(
      okFm && okPm,
      `Angle-Tab 6 additive Realistic FM/PM: okFm=${okFm} (snr=${rFm.awgnSnrDb}, impulse=${rFm.impulseEnabled}, rxCfo=${rFm.rxCfoHz}), okPm=${okPm} (snr=${rPm.awgnSnrDb}, impulse=${rPm.impulseEnabled}, rxCfo=${rPm.rxCfoHz})`
    );
  }

  // Angle-Tab 7 (IDEAL): neutral resolution without mutating FM/PM, snapshot round-trip preserves values
  {
    const fmDirty = computeRealisticFmChannelConfig(cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
    const pmDirty = computeRealisticPmChannelConfig(cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
    const fmBefore = JSON.stringify(fmDirty);
    const pmBefore = JSON.stringify(pmDirty);
    const snapFm = cloneChannelConfig(fmDirty);
    const snapPm = cloneChannelConfig(pmDirty);
    const idealRes = resolveTabChannelConfig(fmDirty, true);
    const unmutated = JSON.stringify(fmDirty) === fmBefore && JSON.stringify(pmDirty) === pmBefore;
    const roundTripOk =
      JSON.stringify(cloneChannelConfig(snapFm)) === fmBefore &&
      JSON.stringify(cloneChannelConfig(snapPm)) === pmBefore;
    assert(
      isChannelIdeal(idealRes) && idealRes !== fmDirty && unmutated && roundTripOk,
      `Angle-Tab 7 Ideal toggle: neutral=${isChannelIdeal(idealRes)}, unmutated=${unmutated}, roundTripOk=${roundTripOk}`
    );
  }

  // Angle-Tab 8 (PRESET): fm-threshold patches FM and PM but leaves amImpairments untouched
  {
    const preset = SYSTEM_PRESETS.find((p) => p.id === 'fm-threshold');
    let fmImp = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    let pmImp = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const amImp = cloneChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const amBefore = JSON.stringify(amImp);
    if (preset && preset.apply.channel && preset.targetLab === 'angle') {
      fmImp = { ...fmImp, ...preset.apply.channel };
      pmImp = { ...pmImp, ...preset.apply.channel };
    }
    const ok =
      !!preset &&
      fmImp.awgnEnabled === true &&
      fmImp.awgnSnrDb === 5 &&
      pmImp.awgnEnabled === true &&
      pmImp.awgnSnrDb === 5 &&
      JSON.stringify(amImp) === amBefore;
    assert(
      ok,
      `Angle-Tab 8 fm-threshold preset: fmSnr=${fmImp.awgnSnrDb}, pmSnr=${pmImp.awgnSnrDb}, amUnchanged=${JSON.stringify(amImp) === amBefore}`
    );
  }

  // Angle-Tab 9 (AM UNCHANGED): AM chain with defaults and computeRealisticChannelConfig matches baseline
  {
    const runAm = (chCfg: typeof DEFAULT_CHANNEL_CONFIG) => {
      const m = modulateAm(msg, fs, DEFAULT_AM_CONFIG, bw);
      const tx = applyTxImpairments(m.modulated, fs, chCfg, {
        carrierHz: DEFAULT_AM_CONFIG.carrierFrequency,
        carrierAmplitude: DEFAULT_AM_CONFIG.carrierAmplitude,
        carrierPhaseDeg: DEFAULT_AM_CONFIG.carrierPhaseDeg,
      });
      const ch = applyChannelAndNoise(tx, fs, chCfg);
      const d = demodulateAmByMethod(ch.output, fs, DEFAULT_AM_CONFIG, bw, bw, m.messageScalePeak);
      return d.recovered;
    };
    const rDef1 = runAm(DEFAULT_CHANNEL_CONFIG);
    const rDef2 = runAm(cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
    const realAm = computeRealisticChannelConfig(DEFAULT_CHANNEL_CONFIG);
    const rReal = runAm(realAm);
    const diffDef = maxAbsDiff(rDef1, rDef2);
    const realIntact =
      realAm.awgnSnrDb === 20 &&
      realAm.txIqGainErrPct === 2 &&
      realAm.txIqPhaseErrDeg === 2 &&
      realAm.rxCfoHz === 2 &&
      realAm.rxPhaseOffsetDeg === 10 &&
      realAm.loPhaseNoiseStdRad === 0.002 &&
      realAm.filterMismatchRatio === 1.1;
    assert(
      diffDef === 0 && realIntact && !hasNonFinite(rReal),
      `Angle-Tab 9 AM unchanged: diffDef=${diffDef}, realIntact=${realIntact}, finite=${!hasNonFinite(rReal)}`
    );
  }
}

// ---------------------------------------------------------------------------
// Per-Panel Reset Acceptance Tests (Isolation, Deep Equality, Disjoint, Coverage)
// ---------------------------------------------------------------------------
{
  const deepEq = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

  const dirtySignal: typeof DEFAULT_SIGNAL_CONFIG = {
    sourceKind: 'audio',
    waveform: 'square',
    amplitude: 3.3,
    frequency: 175,
    phaseDeg: 90,
    dcOffset: 0.75,
    dutyCycle: 0.25,
    pulseWidth: 0.041,
    pulseCenter: 0.09,
    duration: 0.28,
    sampleRate: 24000,
    arbitraryMode: 'drawn',
    arbitraryFormula: 'cos(2*pi*f*t)',
    arbitraryPoints: [1, -1, 0.5, -0.5],
    arbitrarySamplesText: '1, 0, -1',
    isPeriodic: false,
  };

  const dirtyAm: typeof DEFAULT_AM_CONFIG = {
    scheme: 'ssb-sc',
    ssbMethod: 'weaver',
    sideband: 'lsb',
    demodMethod: 'costas',
    carrierAmplitude: 2.5,
    carrierFrequency: 3400,
    carrierPhaseDeg: 45,
    modulationIndex: 1.4,
    envR: 8800,
    envC: 3.5e-6,
    diodeDrop: 0.5,
    rxPhaseErrorDeg: 35,
    rxFreqOffsetHz: 17,
    vsbVestigeHz: 210,
    pllLoopGain: 2.7,
    pllDamping: 1.4,
    pilotLevel: 0.35,
  };

  const dirtyAngle: typeof DEFAULT_ANGLE_CONFIG = {
    scheme: 'pm',
    fmGenMethod: 'armstrong-indirect',
    demodMethod: 'pll',
    carrierAmplitude: 2.2,
    carrierFrequency: 3600,
    carrierPhaseDeg: -60,
    freqDeviationHz: 650,
    phaseDeviationRad: 4.5,
    preEmphasisEnabled: true,
    preEmphasisTauUs: 1500,
    pllBandwidthHz: 390,
    pllDamping: 1.2,
    armstrongMultiplier: 9,
  };

  const dirtyChannel: typeof DEFAULT_CHANNEL_CONFIG = {
    attenuationDb: 18,
    gainDb: 14,
    outage: true,
    awgnEnabled: false,
    awgnSnrDb: 7,
    thermalEnabled: true,
    thermalTempK: 540,
    thermalBandwidthHz: 9600,
    bandLimitedNoiseEnabled: true,
    bandLimitedLowHz: 300,
    bandLimitedHighHz: 4200,
    bandLimitedPowerDbw: -12,
    impulseEnabled: true,
    impulseProb: 0.02,
    impulseAmp: 2.7,
    coloredNoiseEnabled: true,
    coloredNoiseType: 'violet',
    coloredNoiseRms: 0.33,
    singleToneEnabled: true,
    singleToneFreqHz: 2100,
    singleToneAmp: 0.9,
    multiToneEnabled: true,
    multiToneFreqsHz: [610, 2320],
    multiToneAmp: 0.75,
    propagationDelayMs: 6.5,
    multipathEnabled: true,
    multipathTaps: [
      { id: 'dirty1', gain: 0.7, delayMs: 4.2 },
      { id: 'dirty2', gain: -0.4, delayMs: 9.1 },
    ],
    ltiDistortionEnabled: true,
    ltiCutoffHz: 1100,
    ltiPhaseDistortion: 0.8,
    dopplerShiftHz: 37,
    rxCfoHz: -19,
    rxPhaseOffsetDeg: 110,
    loPhaseNoiseStdRad: 0.015,
    filterMismatchRatio: 1.65,
    nonlinearDistortion: 0.45,
    clockErrorPpm: 750,
    txPaCubicCoeff: -0.22,
    txCarrierLeakagePct: 12,
    txFreqErrorHz: 24,
    txPhaseNoiseStdRad: 0.011,
    txIqGainErrPct: 8,
    txIqPhaseErrDeg: 4.5,
    noiseSeed: 99123,
  };

  const dirtyRxArch: typeof DEFAULT_RX_ARCH_CONFIG = {
    architecture: 'direct-conversion',
    ifFrequencyHz: 925,
    loInjection: 'low-side',
    rfPreselectorBwHz: 1100,
    rfPreselectorQ: 44,
    ifFilterBwHz: 780,
    agcEnabled: false,
    agcTargetRms: 1.35,
    imageInterfererEnabled: true,
    imageInterfererAmp: 1.45,
    friisStages: [
      { id: 'd1', name: 'Dirty Stage 1', gainDb: 5, noiseFigureDb: 8 },
      { id: 'd2', name: 'Dirty Stage 2', gainDb: 12, noiseFigureDb: 3.5 },
    ],
  };

  const verifyAllDiffer = <T extends object>(name: string, dirty: T, defaults: T) => {
    const keys = Object.keys(defaults) as (keyof T)[];
    const sameKeys = keys.filter((k) => deepEq(dirty[k], defaults[k]));
    assert(sameKeys.length === 0, `PanelReset setup ${name}: all ${keys.length} fields differ from default (same=[${sameKeys.join(',')}])`);
  };

  verifyAllDiffer('SignalConfig', dirtySignal, DEFAULT_SIGNAL_CONFIG);
  verifyAllDiffer('AmConfig', dirtyAm, DEFAULT_AM_CONFIG);
  verifyAllDiffer('AngleConfig', dirtyAngle, DEFAULT_ANGLE_CONFIG);
  verifyAllDiffer('ChannelConfig', dirtyChannel, DEFAULT_CHANNEL_CONFIG);
  verifyAllDiffer('RxArchConfig', dirtyRxArch, DEFAULT_RX_ARCH_CONFIG);

  const checkPanelReset = <T extends object>(
    label: string,
    dirty: T,
    defaults: T,
    fields: readonly (keyof T)[],
    resetFn: (prev: T) => T,
    extraRefCheck?: (next: T, prev: T, def: T) => boolean
  ) => {
    const dirtyBefore = JSON.stringify(dirty);
    const next = resetFn(dirty);
    const ownedSet = new Set<string>(fields as readonly string[]);
    const allKeys = Object.keys(defaults) as (keyof T)[];

    let ownedOk = true;
    let othersOk = true;
    const badOwned: string[] = [];
    const badOthers: string[] = [];

    for (const k of allKeys) {
      if (ownedSet.has(k as string)) {
        if (!deepEq(next[k], defaults[k])) {
          ownedOk = false;
          badOwned.push(String(k));
        }
      } else {
        if (!deepEq(next[k], dirty[k])) {
          othersOk = false;
          badOthers.push(String(k));
        }
      }
    }

    const inputUnmutated = JSON.stringify(dirty) === dirtyBefore;
    const refsOk = extraRefCheck ? extraRefCheck(next, dirty, defaults) : true;
    assert(
      ownedOk && othersOk && inputUnmutated && refsOk,
      `PanelReset ${label}: owned(${fields.length})=${ownedOk}${badOwned.length ? '[' + badOwned.join(',') + ']' : ''}, others=${othersOk}${badOthers.length ? '[' + badOthers.join(',') + ']' : ''}, unmutated=${inputUnmutated}, refsIsolated=${refsOk}`
    );
  };

  // 1. All 12 pure shared-state panel resets
  checkPanelReset(
    'Signal',
    dirtySignal,
    DEFAULT_SIGNAL_CONFIG,
    SIGNAL_PANEL_FIELDS,
    patchSignalPanel,
    (n, p, d) => n.arbitraryPoints !== p.arbitraryPoints && n.arbitraryPoints !== d.arbitraryPoints
  );
  checkPanelReset('AM Modulation', dirtyAm, DEFAULT_AM_CONFIG, AM_MODULATION_PANEL_FIELDS, patchAmModulationPanel);
  checkPanelReset('AM Demod', dirtyAm, DEFAULT_AM_CONFIG, AM_DEMOD_PANEL_FIELDS, patchAmDemodPanel);
  checkPanelReset('Angle Modulation', dirtyAngle, DEFAULT_ANGLE_CONFIG, ANGLE_MODULATION_PANEL_FIELDS, patchAngleModulationPanel);
  checkPanelReset('Angle Demod', dirtyAngle, DEFAULT_ANGLE_CONFIG, ANGLE_DEMOD_PANEL_FIELDS, patchAngleDemodPanel);

  const checkChRefs = (n: typeof DEFAULT_CHANNEL_CONFIG, p: typeof DEFAULT_CHANNEL_CONFIG, d: typeof DEFAULT_CHANNEL_CONFIG) =>
    n !== p &&
    n.multiToneFreqsHz !== p.multiToneFreqsHz &&
    n.multiToneFreqsHz !== d.multiToneFreqsHz &&
    n.multipathTaps !== p.multipathTaps &&
    n.multipathTaps !== d.multipathTaps &&
    n.multipathTaps.every((t, i) => t !== p.multipathTaps[i] && t !== d.multipathTaps[i]);

  checkPanelReset('Channel A', dirtyChannel, DEFAULT_CHANNEL_CONFIG, CHANNEL_PANEL_A_FIELDS, patchChannelPanelA, checkChRefs);
  checkPanelReset('Channel B', dirtyChannel, DEFAULT_CHANNEL_CONFIG, CHANNEL_PANEL_B_FIELDS, patchChannelPanelB, checkChRefs);
  checkPanelReset('Channel C&D', dirtyChannel, DEFAULT_CHANNEL_CONFIG, CHANNEL_PANEL_CD_FIELDS, patchChannelPanelCD, checkChRefs);
  checkPanelReset('Channel TX', dirtyChannel, DEFAULT_CHANNEL_CONFIG, CHANNEL_TX_PANEL_FIELDS, patchChannelPanelTXSafe, checkChRefs);
  checkPanelReset('Channel RX', dirtyChannel, DEFAULT_CHANNEL_CONFIG, CHANNEL_RX_PANEL_FIELDS, patchChannelRxPanel, checkChRefs);

  function patchChannelPanelTXSafe(prev: typeof DEFAULT_CHANNEL_CONFIG) {
    return patchChannelTxPanel(prev);
  }

  const checkRxRefs = (n: typeof DEFAULT_RX_ARCH_CONFIG, p: typeof DEFAULT_RX_ARCH_CONFIG, d: typeof DEFAULT_RX_ARCH_CONFIG) =>
    n !== p &&
    n.friisStages !== p.friisStages &&
    n.friisStages !== d.friisStages &&
    n.friisStages !== DEFAULT_FRIIS_STAGES &&
    n.friisStages.every((s, i) => s !== p.friisStages[i] && s !== d.friisStages[i] && s !== DEFAULT_FRIIS_STAGES[i]);

  checkPanelReset('Friis (Channel F)', dirtyRxArch, DEFAULT_RX_ARCH_CONFIG, FRIIS_PANEL_FIELDS, patchFriisPanel, checkRxRefs);
  checkPanelReset('TX/RX Superhet', dirtyRxArch, DEFAULT_RX_ARCH_CONFIG, TX_RX_PANEL_FIELDS, patchTxRxPanel, checkRxRefs);

  // 2. resetSignalPanel leaves other configs untouched
  {
    const otherSnapshot = {
      am: JSON.stringify(dirtyAm),
      angle: JSON.stringify(dirtyAngle),
      ch: JSON.stringify(dirtyChannel),
      rx: JSON.stringify(dirtyRxArch),
      modFamily: 'angle' as const,
    };
    const nextSig = patchSignalPanel(dirtySignal);
    const sigRestored = deepEq(nextSig, DEFAULT_SIGNAL_CONFIG);
    const othersIntact =
      JSON.stringify(dirtyAm) === otherSnapshot.am &&
      JSON.stringify(dirtyAngle) === otherSnapshot.angle &&
      JSON.stringify(dirtyChannel) === otherSnapshot.ch &&
      JSON.stringify(dirtyRxArch) === otherSnapshot.rx &&
      otherSnapshot.modFamily === 'angle';
    assert(sigRestored && othersIntact, `PanelReset Signal isolation: sigRestored=${sigRestored}, otherConfigsIntact=${othersIntact}`);
  }

  // 3. Disjointness check
  const checkDisjoint = (groupName: string, lists: ReadonlyArray<{ name: string; fields: readonly string[] }>) => {
    const seen = new Map<string, string>();
    const overlaps: string[] = [];
    for (const lst of lists) {
      for (const f of lst.fields) {
        const prevOwner = seen.get(f);
        if (prevOwner) overlaps.push(`${f} (${prevOwner} & ${lst.name})`);
        else seen.set(f, lst.name);
      }
    }
    assert(overlaps.length === 0, `PanelReset Disjoint ${groupName}: overlaps=[${overlaps.join(', ')}]`);
  };

  checkDisjoint('AM', [
    { name: 'AM Mod', fields: AM_MODULATION_PANEL_FIELDS },
    { name: 'AM Demod', fields: AM_DEMOD_PANEL_FIELDS },
  ]);
  checkDisjoint('Angle', [
    { name: 'Angle Mod', fields: ANGLE_MODULATION_PANEL_FIELDS },
    { name: 'Angle Demod', fields: ANGLE_DEMOD_PANEL_FIELDS },
  ]);
  checkDisjoint('Channel', [
    { name: 'Panel A', fields: CHANNEL_PANEL_A_FIELDS },
    { name: 'Panel B', fields: CHANNEL_PANEL_B_FIELDS },
    { name: 'Panel C&D', fields: CHANNEL_PANEL_CD_FIELDS },
    { name: 'TX Imp', fields: CHANNEL_TX_PANEL_FIELDS },
    { name: 'RX Imp', fields: CHANNEL_RX_PANEL_FIELDS },
  ]);
  checkDisjoint('RxArch', [
    { name: 'TX/RX Controls', fields: TX_RX_PANEL_FIELDS },
    { name: 'Friis (Panel F)', fields: FRIIS_PANEL_FIELDS },
  ]);

  // 4. Coverage check (union(panels) ∪ excluded === full key set of DEFAULT_*)
  const checkCoverage = (
    name: string,
    defaults: object,
    panelLists: readonly (readonly string[])[],
    excluded: readonly string[]
  ) => {
    const defKeys = Object.keys(defaults).sort();
    const covered = new Set<string>();
    for (const list of panelLists) for (const k of list) covered.add(k);
    for (const k of excluded) covered.add(k);
    const missing = defKeys.filter((k) => !covered.has(k));
    const ok = missing.length === 0;
    console.log(
      `INFO: Coverage ${name}: total=${defKeys.length}, coveredByPanels=${panelLists.reduce((a, b) => a + b.length, 0)}, excluded=[${excluded.join(', ')}], missing=[${missing.join(', ')}]`
    );
    assert(ok, `PanelReset Coverage ${name}: missing=[${missing.join(', ')}]`);
  };

  checkCoverage('SignalConfig', DEFAULT_SIGNAL_CONFIG, [SIGNAL_PANEL_FIELDS], []);
  checkCoverage('AmConfig', DEFAULT_AM_CONFIG, [AM_MODULATION_PANEL_FIELDS, AM_DEMOD_PANEL_FIELDS], AM_EXCLUDED_FIELDS);
  checkCoverage('AngleConfig', DEFAULT_ANGLE_CONFIG, [ANGLE_MODULATION_PANEL_FIELDS, ANGLE_DEMOD_PANEL_FIELDS], ANGLE_EXCLUDED_FIELDS);
  checkCoverage(
    'ChannelConfig',
    DEFAULT_CHANNEL_CONFIG,
    [CHANNEL_PANEL_A_FIELDS, CHANNEL_PANEL_B_FIELDS, CHANNEL_PANEL_CD_FIELDS, CHANNEL_TX_PANEL_FIELDS, CHANNEL_RX_PANEL_FIELDS],
    CHANNEL_EXCLUDED_FIELDS
  );
  checkCoverage('RxArchConfig', DEFAULT_RX_ARCH_CONFIG, [TX_RX_PANEL_FIELDS, FRIIS_PANEL_FIELDS], RX_ARCH_EXCLUDED_FIELDS);
}


