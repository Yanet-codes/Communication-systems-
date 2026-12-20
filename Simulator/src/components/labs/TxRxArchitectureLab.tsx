import React, { useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import { useSim } from '../../context/SimContext';
import { computeEffectiveMessageFreqHz, demodulateAmByMethod, modulateAm } from '../../dsp/amModulation';
import { demodulateAngle, modulateAngle } from '../../dsp/angleModulation';
import { audioMonitor, extractBasebandMonitorFromPassband } from '../../dsp/audioMonitor';
import { applyChannelAndNoise } from '../../dsp/channelNoise';
import { computeSpectrum } from '../../dsp/fft';
import { applyFreqFilter } from '../../dsp/filters';
import { applyTxImpairments } from '../../dsp/impairments';
import { runRxFrontEnd } from '../../dsp/rxArchitecture';
import { computeSignalMetrics } from '../../dsp/signalGen';
import {
  computeFramePsnr,
  rasterLuminanceToWaveform,
  reconstructFrameFromLuminance,
  renderSignalAsRasterRgba,
  VIDEO_OSR,
  VIDEO_PIXEL_RATE_HZ,
  VIDEO_WAVEFORM_SAMPLE_RATE,
  waveformToRasterLuminance,
} from '../../dsp/videoProcessor';
import { RxArchitectureType } from '../../types/sim';
import { SignalPlot } from '../plots/SignalPlot';
import { CollapsibleSection, IdealConditionsButton, MetricTile, PanelResetRow, ParameterSlider, StickyControlPanel, TheoryCard } from '../ui/LabPrimitives';
import { StageAudioButton, StageOutputCard } from '../ui/StageOutputCard';
import { useTheme } from '../../theme/ThemeContext';
import { signalColor } from '../../theme/palette';

type TxRxProbeId =
  | 'tx-baseband-lpf'
  | 'tx-modulator'
  | 'tx-rf-pa'
  | 'rx-antenna'
  | 'rx-preselector'
  | 'rx-lna'
  | 'rx-mixer'
  | 'rx-if-filter'
  | 'rx-agc'
  | 'rx-demod';

const INITIAL_TX_PA_GAIN_DB = 6;

export const TxRxArchitectureLab: React.FC = () => {
  const {
    activeSignal,
    signalCfg,
    setSignalCfg,
    modFamily,
    amCfg,
    setAmCfg,
    angleCfg,
    setAngleCfg,
    channelCfg,
    rxArchCfg,
    setRxArchCfg,
    resetTxRxPanel,
    videoMedia,
    selectedVideoFrameIdx,
    idealConditions,
    idealArchNotes,
    applyRealisticConditions,
  } = useSim();
  const { theme } = useTheme();
  const [selectedProbe, setSelectedProbe] = useState<TxRxProbeId>('rx-mixer');
  const [txPaGainDb, setTxPaGainDb] = useState<number>(INITIAL_TX_PA_GAIN_DB);
  const [autoFitSummary, setAutoFitSummary] = useState<string | null>(null);

  const workingMsg = activeSignal.samples;
  const fs = activeSignal.sampleRate;

  const fc = modFamily === 'am' ? amCfg.carrierFrequency : angleCfg.carrierFrequency;

  const effAmCfg = useMemo(
    () => ({
      ...amCfg,
      pilotInserted: amCfg.scheme !== 'am' && amCfg.demodMethod === 'pilot',
      iqGainErrPct: channelCfg.txIqGainErrPct ?? 0,
      iqPhaseErrDeg: channelCfg.txIqPhaseErrDeg ?? 0,
    }),
    [amCfg, channelCfg.txIqGainErrPct, channelCfg.txIqPhaseErrDeg]
  );

  const channelCfgNoRx = useMemo(
    () => ({
      ...channelCfg,
      rxCfoHz: 0,
      rxPhaseOffsetDeg: 0,
      loPhaseNoiseStdRad: 0,
      filterMismatchRatio: 1,
    }),
    [channelCfg]
  );

  const rxImpair = useMemo(
    () =>
      idealConditions
        ? { cfoHz: 0, phaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1, seed: channelCfg.noiseSeed }
        : {
            cfoHz: channelCfg.rxCfoHz ?? 0,
            phaseOffsetDeg: channelCfg.rxPhaseOffsetDeg ?? 0,
            loPhaseNoiseStdRad: channelCfg.loPhaseNoiseStdRad ?? 0,
            filterMismatchRatio: channelCfg.filterMismatchRatio ?? 1,
            seed: channelCfg.noiseSeed,
          },
    [idealConditions, channelCfg.rxCfoHz, channelCfg.rxPhaseOffsetDeg, channelCfg.loPhaseNoiseStdRad, channelCfg.filterMismatchRatio, channelCfg.noiseSeed]
  );

  const handleAutoFit = () => {
    const B = Math.max(1, activeSignal.estimatedBandwidth);
    const nextFc = Math.max(fc, Math.ceil((3 * B) / 25) * 25);
    const nextFs = Math.max(fs, Math.ceil((2.5 * (nextFc + 2 * B)) / 1000) * 1000);
    const nextPreBw = Math.round(2.2 * B);
    const nextIfBw = Math.round(2.2 * B);
    const nextIfFreq = Math.max(rxArchCfg.ifFrequencyHz, Math.ceil((1.5 * B) / 25) * 25);

    if (modFamily === 'am') {
      setAmCfg((p) => ({ ...p, carrierFrequency: nextFc }));
    } else {
      setAngleCfg((p) => ({ ...p, carrierFrequency: nextFc }));
    }
    if (signalCfg.sourceKind === 'generated' && nextFs > fs) {
      setSignalCfg((p) => ({ ...p, sampleRate: Math.min(96000, nextFs) }));
    }
    setRxArchCfg((p) => ({
      ...p,
      rfPreselectorBwHz: nextPreBw,
      ifFilterBwHz: nextIfBw,
      ifFrequencyHz: nextIfFreq,
    }));
    setAutoFitSummary(
      `Auto-fit for B=${B.toFixed(0)} Hz: f_c=${nextFc} Hz, f_s=${signalCfg.sourceKind === 'generated' ? Math.min(96000, nextFs) : fs} Hz, Preselector=${nextPreBw} Hz, IF=${nextIfFreq} Hz (BW ${nextIfBw} Hz).`
    );
  };

  const bwWarningText =
    activeSignal.estimatedBandwidth > fc || activeSignal.estimatedBandwidth > rxArchCfg.ifFilterBwHz / 2
      ? `Message bandwidth B = ${activeSignal.estimatedBandwidth.toFixed(0)} Hz exceeds carrier f_c (${fc} Hz) or half IF bandwidth (${(rxArchCfg.ifFilterBwHz / 2).toFixed(0)} Hz). Click "Auto-fit to message" to match RF/IF settings.`
      : null;

  // Transmitter Internal Stages
  const txStages = useMemo(() => {
    const bbLpf = applyFreqFilter(workingMsg, fs, {
      type: 'lowpass',
      fHigh: Math.min(fs * 0.45, Math.max(40, activeSignal.estimatedBandwidth * 1.4)),
      transitionHz: 15,
    });
    const mod =
      modFamily === 'am'
        ? modulateAm(bbLpf, fs, effAmCfg, activeSignal.estimatedBandwidth)
        : modulateAngle(bbLpf, fs, angleCfg, activeSignal.estimatedBandwidth);
    const modImpaired = applyTxImpairments(mod.modulated, fs, channelCfg, {
      carrierHz: fc,
      carrierAmplitude: modFamily === 'am' ? amCfg.carrierAmplitude : angleCfg.carrierAmplitude,
      carrierPhaseDeg: modFamily === 'am' ? amCfg.carrierPhaseDeg : angleCfg.carrierPhaseDeg,
    });

    const paLin = Math.pow(10, txPaGainDb / 20);
    const afterPa = new Float64Array(modImpaired.length);
    for (let i = 0; i < afterPa.length; i++) afterPa[i] = modImpaired[i] * paLin;

    const txAnt = applyFreqFilter(afterPa, fs, {
      type: 'bandpass',
      fLow: Math.max(10, fc - Math.max(300, rxArchCfg.rfPreselectorBwHz)),
      fHigh: Math.min(fs * 0.48, fc + Math.max(300, rxArchCfg.rfPreselectorBwHz)),
      transitionHz: 30,
    });

    return {
      bbLpf,
      modulated: modImpaired,
      scalePeak: mod.messageScalePeak,
      afterPa,
      txAnt,
    };
  }, [workingMsg, fs, modFamily, effAmCfg, amCfg.carrierAmplitude, amCfg.carrierPhaseDeg, angleCfg, channelCfg, activeSignal.estimatedBandwidth, txPaGainDb, fc, rxArchCfg.rfPreselectorBwHz]);

  // Channel (RX LO & filter mismatch are applied once in runRxFrontEnd below)
  const chOut = useMemo(() => applyChannelAndNoise(txStages.txAnt, fs, channelCfgNoRx), [txStages.txAnt, fs, channelCfgNoRx]);

  // Receiver Front-End (Direct-Conversion vs Superheterodyne)
  const lnaGainDb = rxArchCfg.friisStages[1]?.gainDb ?? 15;
  const zeroIfPhaseDeg =
    idealConditions && rxArchCfg.architecture === 'direct-conversion'
      ? modFamily === 'am'
        ? amCfg.carrierPhaseDeg
        : angleCfg.carrierPhaseDeg
      : 0;
  const rxFront = useMemo(
    () => runRxFrontEnd(chOut.output, fs, fc, rxArchCfg, lnaGainDb, { loPhaseDeg: zeroIfPhaseDeg }, rxImpair),
    [chOut.output, fs, fc, rxArchCfg, lnaGainDb, zeroIfPhaseDeg, rxImpair]
  );

  // Demodulate from IF (Superhet) or Baseband (Direct-Conversion)
  const rxDemod = useMemo(() => {
    const targetCarrier = rxArchCfg.architecture === 'superheterodyne' ? rxFront.ifFreqHz : 0;
    const paLin = Math.pow(10, txPaGainDb / 20);
    const lnaLin = Math.pow(10, lnaGainDb / 20);
    const preChGain = paLin * lnaLin * rxFront.agcGainLinear;
    const chGain = rxArchCfg.agcEnabled ? 1.0 : chOut.voltageGainLinear;
    const activeChainGain = rxArchCfg.agcEnabled ? preChGain * chOut.voltageGainLinear : preChGain;

    if (rxArchCfg.architecture === 'direct-conversion') {
      // Direct-conversion mixer already shifted desired signal to baseband!
      const bb = applyFreqFilter(rxFront.afterIfAgc, fs, {
        type: 'lowpass',
        fHigh: Math.min(fs * 0.45, Math.max(30, activeSignal.estimatedBandwidth * 1.5)),
        transitionHz: 20,
      });
      if (modFamily === 'am') {
        const acChain = Math.max(1e-6, amCfg.carrierAmplitude * activeChainGain);
        const out = new Float64Array(bb.length);
        if (amCfg.scheme === 'am') {
          const carrierDc = amCfg.carrierAmplitude * activeChainGain * chGain;
          const denom = Math.max(1e-6, acChain * amCfg.modulationIndex);
          for (let i = 0; i < bb.length; i++) {
            out[i] = ((bb[i] - carrierDc) / denom) * txStages.scalePeak;
          }
        } else {
          const sbScale = amCfg.scheme === 'ssb-sc' || amCfg.scheme === 'vsb' ? 0.5 : 1.0;
          const denom = Math.max(1e-6, acChain * sbScale);
          for (let i = 0; i < bb.length; i++) {
            out[i] = (bb[i] / denom) * txStages.scalePeak;
          }
        }
        return out;
      }
      return bb;
    }
    if (modFamily === 'am') {
      const ifCarrierPhase =
        rxArchCfg.loInjection === 'high-side' ? -amCfg.carrierPhaseDeg : amCfg.carrierPhaseDeg;
      const ifAmCfg = {
        ...effAmCfg,
        carrierFrequency: targetCarrier,
        carrierPhaseDeg: ifCarrierPhase,
        carrierAmplitude: amCfg.carrierAmplitude * Math.max(1e-6, activeChainGain),
      };
      return demodulateAmByMethod(
        rxFront.afterIfAgc,
        fs,
        ifAmCfg,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        txStages.scalePeak,
        { rxCarrierGain: chGain }
      ).recovered;
    } else {
      const ifAngleCfg = {
        ...angleCfg,
        carrierFrequency: targetCarrier,
        carrierPhaseDeg:
          rxArchCfg.loInjection === 'high-side' ? -angleCfg.carrierPhaseDeg : angleCfg.carrierPhaseDeg,
      };
      const angScale = rxArchCfg.loInjection === 'high-side' ? -txStages.scalePeak : txStages.scalePeak;
      return demodulateAngle(rxFront.afterIfAgc, fs, ifAngleCfg, activeSignal.estimatedBandwidth, angScale)
        .recovered;
    }
  }, [rxArchCfg.architecture, rxArchCfg.loInjection, rxArchCfg.agcEnabled, rxFront.afterIfAgc, rxFront.ifFreqHz, rxFront.agcGainLinear, fs, modFamily, amCfg, effAmCfg, angleCfg, activeSignal.fundamentalFreq, activeSignal.estimatedBandwidth, txStages.scalePeak, txPaGainDb, lnaGainDb, chOut.voltageGainLinear]);

  const probeDataMap: Record<
    TxRxProbeId,
    { title: string; stage: string; samples: Float64Array; isPassband: boolean; carrierHz: number }
  > = {
    'tx-baseband-lpf': { title: 'TX Baseband Filter Output', stage: 'Transmitter · Pre-Modulation LPF', samples: txStages.bbLpf, isPassband: false, carrierHz: 0 },
    'tx-modulator': { title: 'TX Modulator Output', stage: `Transmitter · f_c = ${fc} Hz`, samples: txStages.modulated, isPassband: true, carrierHz: fc },
    'tx-rf-pa': { title: 'TX RF Power Amp & Antenna', stage: `Transmitter · Gain = +${txPaGainDb} dB`, samples: txStages.txAnt, isPassband: true, carrierHz: fc },
    'rx-antenna': { title: 'RX Antenna Input', stage: rxArchCfg.imageInterfererEnabled ? `Desired f_c=${fc} Hz + Image f_img=${rxFront.imageFreqHz.toFixed(0)} Hz` : 'Channel Output', samples: rxFront.antennaInput, isPassband: true, carrierHz: fc },
    'rx-preselector': { title: 'RF Preselector Output', stage: `Q = ${rxArchCfg.rfPreselectorQ}, BW = ${rxArchCfg.rfPreselectorBwHz} Hz`, samples: rxFront.afterPreselector, isPassband: true, carrierHz: fc },
    'rx-lna': { title: 'Low-Noise Amplifier (LNA) Output', stage: `LNA Gain = ${lnaGainDb} dB`, samples: rxFront.afterLna, isPassband: true, carrierHz: fc },
    'rx-mixer': { title: 'Mixer Output (Sum & Difference Frequencies)', stage: `f_LO = ${rxFront.loFreqHz.toFixed(0)} Hz · f_IF = ${rxFront.ifFreqHz.toFixed(0)} Hz`, samples: rxFront.afterMixer, isPassband: true, carrierHz: rxArchCfg.architecture === 'superheterodyne' ? rxFront.ifFreqHz : 0 },
    'rx-if-filter': { title: rxArchCfg.architecture === 'superheterodyne' ? 'IF Bandpass Filter Output' : 'Baseband Channel LPF Output', stage: `BW = ${rxArchCfg.ifFilterBwHz} Hz`, samples: rxFront.afterIfFilter, isPassband: rxArchCfg.architecture === 'superheterodyne', carrierHz: rxArchCfg.architecture === 'superheterodyne' ? rxFront.ifFreqHz : 0 },
    'rx-agc': { title: 'IF Amplifier + AGC Output', stage: `AGC Gain = ${rxFront.agcGainLinear.toFixed(2)}×`, samples: rxFront.afterIfAgc, isPassband: rxArchCfg.architecture === 'superheterodyne', carrierHz: rxArchCfg.architecture === 'superheterodyne' ? rxFront.ifFreqHz : 0 },
    'rx-demod': { title: 'Demodulator & Baseband Output', stage: 'Recovered Message', samples: rxDemod, isPassband: false, carrierHz: 0 },
  };

  const activeProbe = probeDataMap[selectedProbe];
  const probeSpec = useMemo(() => computeSpectrum(activeProbe.samples, fs, { window: 'hann' }), [activeProbe.samples, fs]);
  const probeMetrics = useMemo(() => computeSignalMetrics(activeProbe.samples, fs), [activeProbe.samples, fs]);
  const refPeak = useMemo(() => Math.max(1, computeSignalMetrics(workingMsg, fs).peakAbs), [workingMsg, fs]);

  const txRfMonitor = useMemo(
    () =>
      extractBasebandMonitorFromPassband(
        txStages.txAnt,
        fs,
        fc,
        modFamily,
        amCfg,
        angleCfg,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        txStages.scalePeak
      ),
    [txStages.txAnt, txStages.scalePeak, fs, fc, modFamily, amCfg, angleCfg, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq]
  );

  const rxAntMonitor = useMemo(
    () =>
      extractBasebandMonitorFromPassband(
        rxFront.afterPreselector,
        fs,
        fc,
        modFamily,
        amCfg,
        angleCfg,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        txStages.scalePeak
      ),
    [rxFront.afterPreselector, txStages.scalePeak, fs, fc, modFamily, amCfg, angleCfg, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq]
  );

  const rxIfMonitor = useMemo(() => {
    if (rxArchCfg.architecture === 'direct-conversion') {
      return applyFreqFilter(rxFront.afterIfAgc, fs, {
        type: 'lowpass',
        fHigh: Math.min(fs * 0.45, activeSignal.estimatedBandwidth * 1.5),
        transitionHz: 20,
      });
    }
    const monScale =
      modFamily === 'angle' && rxArchCfg.loInjection === 'high-side'
        ? -txStages.scalePeak
        : txStages.scalePeak;
    return extractBasebandMonitorFromPassband(
      rxFront.afterIfAgc,
      fs,
      rxFront.ifFreqHz,
      modFamily,
      amCfg,
      angleCfg,
      activeSignal.estimatedBandwidth,
      activeSignal.fundamentalFreq,
      monScale
    );
  }, [rxArchCfg.architecture, rxArchCfg.loInjection, rxFront.afterIfAgc, rxFront.ifFreqHz, fs, modFamily, amCfg, angleCfg, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq, txStages.scalePeak]);

  const activeProbeMonitor = useMemo(() => {
    if (!activeProbe.isPassband || activeProbe.carrierHz <= 1) return activeProbe.samples;
    return extractBasebandMonitorFromPassband(
      activeProbe.samples,
      fs,
      activeProbe.carrierHz,
      modFamily,
      amCfg,
      angleCfg,
      activeSignal.estimatedBandwidth,
      activeSignal.fundamentalFreq,
      txStages.scalePeak
    );
  }, [activeProbe, fs, modFamily, amCfg, angleCfg, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq, txStages.scalePeak]);

  const videoStages = useMemo(() => {
    if (!videoMedia || videoMedia.frames.length === 0) return null;
    const idx = Math.max(0, Math.min(videoMedia.frames.length - 1, selectedVideoFrameIdx));
    const frame = videoMedia.frames[idx];
    const w = frame.width;
    const h = frame.height;
    const nPx = frame.luminance.length;
    const scanFs = VIDEO_WAVEFORM_SAMPLE_RATE;
    const wave = rasterLuminanceToWaveform(frame.luminance, VIDEO_OSR);
    const videoBw = Math.max(100, computeSignalMetrics(wave, scanFs).bandwidth99, VIDEO_PIXEL_RATE_HZ * 0.45);
    const bbCut = Math.min(scanFs * 0.45, Math.max(40, videoBw * 1.4));

    const bb = applyFreqFilter(wave, scanFs, { type: 'lowpass', fHigh: bbCut, transitionHz: Math.max(15, videoBw * 0.12) });
    const mod =
      modFamily === 'am'
        ? modulateAm(bb, scanFs, effAmCfg, videoBw)
        : modulateAngle(bb, scanFs, angleCfg, videoBw);
    const modImpaired = applyTxImpairments(mod.modulated, scanFs, channelCfg, {
      carrierHz: fc,
      carrierAmplitude: modFamily === 'am' ? amCfg.carrierAmplitude : angleCfg.carrierAmplitude,
      carrierPhaseDeg: modFamily === 'am' ? amCfg.carrierPhaseDeg : angleCfg.carrierPhaseDeg,
    });
    const paLin = Math.pow(10, txPaGainDb / 20);
    const afterPa = new Float64Array(modImpaired.length);
    for (let i = 0; i < afterPa.length; i++) afterPa[i] = modImpaired[i] * paLin;

    const ch = applyChannelAndNoise(afterPa, scanFs, channelCfgNoRx);
    const rx = runRxFrontEnd(ch.output, scanFs, fc, rxArchCfg, lnaGainDb, { loPhaseDeg: zeroIfPhaseDeg }, rxImpair);

    let recWave: Float64Array;
    const lnaLin = Math.pow(10, lnaGainDb / 20);
    const preChGain = paLin * lnaLin * rx.agcGainLinear;
    const chGain = rxArchCfg.agcEnabled ? 1.0 : ch.voltageGainLinear;
    const activeChainGain = rxArchCfg.agcEnabled ? preChGain * ch.voltageGainLinear : preChGain;

    if (rxArchCfg.architecture === 'direct-conversion') {
      const rxBb = applyFreqFilter(rx.afterIfAgc, scanFs, { type: 'lowpass', fHigh: bbCut, transitionHz: Math.max(15, videoBw * 0.12) });
      if (modFamily === 'am') {
        const acChain = Math.max(1e-6, amCfg.carrierAmplitude * activeChainGain);
        recWave = new Float64Array(rxBb.length);
        if (amCfg.scheme === 'am') {
          const carrierDc = amCfg.carrierAmplitude * activeChainGain * chGain;
          const denom = Math.max(1e-6, acChain * amCfg.modulationIndex);
          for (let i = 0; i < rxBb.length; i++) {
            recWave[i] = ((rxBb[i] - carrierDc) / denom) * mod.messageScalePeak;
          }
        } else {
          const sbScale = amCfg.scheme === 'ssb-sc' || amCfg.scheme === 'vsb' ? 0.5 : 1.0;
          const denom = Math.max(1e-6, acChain * sbScale);
          for (let i = 0; i < rxBb.length; i++) {
            recWave[i] = (rxBb[i] / denom) * mod.messageScalePeak;
          }
        }
      } else {
        recWave = rxBb;
      }
    } else if (modFamily === 'am') {
      const ifCarrierPhase =
        rxArchCfg.loInjection === 'high-side' ? -amCfg.carrierPhaseDeg : amCfg.carrierPhaseDeg;
      const ifAm = {
        ...effAmCfg,
        carrierFrequency: rx.ifFreqHz,
        carrierPhaseDeg: ifCarrierPhase,
        carrierAmplitude: amCfg.carrierAmplitude * Math.max(1e-6, activeChainGain),
      };
      const frameEffFreq = computeEffectiveMessageFreqHz(wave, scanFs, Math.max(20, h * 2));
      recWave = demodulateAmByMethod(rx.afterIfAgc, scanFs, ifAm, videoBw, frameEffFreq, mod.messageScalePeak, {
        rxCarrierGain: chGain,
      }).recovered;
    } else {
      const ifAng = {
        ...angleCfg,
        carrierFrequency: rx.ifFreqHz,
        carrierPhaseDeg:
          rxArchCfg.loInjection === 'high-side' ? -angleCfg.carrierPhaseDeg : angleCfg.carrierPhaseDeg,
      };
      const angScale = rxArchCfg.loInjection === 'high-side' ? -mod.messageScalePeak : mod.messageScalePeak;
      recWave = demodulateAngle(rx.afterIfAgc, scanFs, ifAng, videoBw, angScale).recovered;
    }

    const bbLum = waveformToRasterLuminance(bb, nPx, VIDEO_OSR);
    const recLum = waveformToRasterLuminance(recWave, nPx, VIDEO_OSR);

    return {
      width: w,
      height: h,
      frameNum: idx + 1,
      bbRgba: reconstructFrameFromLuminance(bbLum, w, h),
      txRgba: renderSignalAsRasterRgba(afterPa, w, h),
      rxPreRgba: renderSignalAsRasterRgba(rx.afterPreselector, w, h),
      ifRgba: renderSignalAsRasterRgba(rx.afterIfAgc, w, h),
      demodRgba: reconstructFrameFromLuminance(recLum, w, h),
      psnrDb: computeFramePsnr(frame.luminance, recLum).psnrDb,
    };
  }, [videoMedia, selectedVideoFrameIdx, modFamily, amCfg, effAmCfg, angleCfg, txPaGainDb, channelCfg, channelCfgNoRx, rxImpair, fc, rxArchCfg, lnaGainDb, zeroIfPhaseDeg]);

  const txBlocks: Array<{ id: TxRxProbeId; name: string; sub: string }> = [
    { id: 'tx-baseband-lpf', name: 'Baseband LPF', sub: `BW ${(activeSignal.estimatedBandwidth * 1.4).toFixed(0)} Hz` },
    { id: 'tx-modulator', name: `${modFamily.toUpperCase()} Modulator`, sub: `f_c ${fc} Hz` },
    { id: 'tx-rf-pa', name: 'RF PA + TX Filter', sub: `+${txPaGainDb} dB` },
  ];

  const rxBlocks: Array<{ id: TxRxProbeId; name: string; sub: string }> = [
    { id: 'rx-antenna', name: 'Antenna Input', sub: rxArchCfg.imageInterfererEnabled ? '+Image Jammer' : 'RF In' },
    { id: 'rx-preselector', name: 'RF Preselector', sub: `Q=${rxArchCfg.rfPreselectorQ}` },
    { id: 'rx-lna', name: 'LNA', sub: `+${lnaGainDb} dB` },
    { id: 'rx-mixer', name: 'Mixer + LO', sub: `f_LO ${rxFront.loFreqHz.toFixed(0)} Hz` },
    { id: 'rx-if-filter', name: rxArchCfg.architecture === 'superheterodyne' ? 'IF Filter' : 'Baseband LPF', sub: `BW ${rxArchCfg.ifFilterBwHz} Hz` },
    { id: 'rx-agc', name: 'IF Amp + AGC', sub: `${rxFront.agcGainLinear.toFixed(1)}×` },
    { id: 'rx-demod', name: 'Demodulator', sub: 'Baseband Out' },
  ];

  return (
    <div className="space-y-4">
      {/* Interactive Architecture Block Chain */}
      <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-display font-semibold text-sm text-slate-900">
              Operational TX → Channel → RX Signal Chain (Click Any Stage to Probe)
            </h3>
            <p className="text-xs text-slate-500">
              Every block processes actual sample arrays using the active signal, modulation parameters, and channel model.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleAutoFit}
              className="px-2.5 py-1 rounded border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 whitespace-nowrap"
            >
              Auto-fit to message
            </button>
            <IdealConditionsButton compact />
            <button
              type="button"
              onClick={applyRealisticConditions}
              className="inline-flex items-center gap-1.5 rounded-md border font-medium transition-colors whitespace-nowrap px-2.5 py-1 text-xs bg-white text-slate-700 border-slate-300 hover:bg-slate-50 hover:border-slate-400"
              title="Apply realistic transmitter, channel, and receiver impairments to the shared channel"
            >
              Realistic Conditions
            </button>
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {(
                [
                  { id: 'superheterodyne', label: 'Superheterodyne RX' },
                  { id: 'direct-conversion', label: 'Direct-Conversion (Zero-IF)' },
                ] as Array<{ id: RxArchitectureType; label: string }>
              ).map((a) => (
                <button
                  key={a.id}
                  type="button"
                  onClick={() => setRxArchCfg((p) => ({ ...p, architecture: a.id }))}
                  className={`px-3 py-1 text-xs font-medium rounded-md transition-colors ${
                    rxArchCfg.architecture === a.id ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                  }`}
                >
                  {a.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Clickable Blocks */}
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] font-semibold text-slate-500 w-10">TX:</span>
            {txBlocks.map((b, i) => (
              <React.Fragment key={b.id}>
                <button
                  type="button"
                  onClick={() => setSelectedProbe(b.id)}
                  className={`px-3 py-2 rounded-md border text-left transition-colors ${
                    selectedProbe === b.id
                      ? 'bg-blue-600 text-white border-blue-600'
                      : 'bg-slate-50 text-slate-800 border-slate-200 hover:border-blue-400'
                  }`}
                >
                  <div className="text-xs font-semibold leading-tight">{b.name}</div>
                  <div className={`text-[10px] font-mono ${selectedProbe === b.id ? 'text-blue-100' : 'text-slate-500'}`}>
                    {b.sub}
                  </div>
                </button>
                {i < txBlocks.length - 1 && <span className="text-slate-400 text-xs">→</span>}
              </React.Fragment>
            ))}
            <span className="text-slate-400 text-xs mx-1">→ [Channel] →</span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] font-semibold text-slate-500 w-10">RX:</span>
            {rxBlocks.map((b, i) => (
              <React.Fragment key={b.id}>
                <button
                  type="button"
                  onClick={() => setSelectedProbe(b.id)}
                  className={`px-2.5 py-2 rounded-md border text-left transition-colors ${
                    selectedProbe === b.id
                      ? 'bg-blue-600 text-white border-blue-600'
                      : 'bg-slate-50 text-slate-800 border-slate-200 hover:border-blue-400'
                  }`}
                >
                  <div className="text-xs font-semibold leading-tight">{b.name}</div>
                  <div className={`text-[10px] font-mono ${selectedProbe === b.id ? 'text-blue-100' : 'text-slate-500'}`}>
                    {b.sub}
                  </div>
                </button>
                {i < rxBlocks.length - 1 && <span className="text-slate-400 text-xs">→</span>}
              </React.Fragment>
            ))}
          </div>
        </div>

        {autoFitSummary && (
          <div className="bg-emerald-50 border border-emerald-200 rounded-md px-3 py-1.5 text-[11px] text-emerald-900">
            {autoFitSummary}
          </div>
        )}

        {bwWarningText && (
          <div className="bg-amber-50 border border-amber-200 rounded-md px-3 py-2 text-xs text-amber-900">
            ▲ {bwWarningText}
          </div>
        )}

        {(idealArchNotes.length > 0 || (rxArchCfg.architecture === 'direct-conversion' && modFamily === 'angle')) && (
          <div className="bg-amber-50 border border-amber-200 rounded-md px-3 py-2 text-xs text-amber-900">
            {idealArchNotes[0] ??
              'Direct-conversion (single real mixer) folds positive and negative FM/PM frequency deviations around 0 Hz; I/Q quadrature zero-IF or superheterodyne is required for distortionless angle demodulation.'}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Controls */}
        <StickyControlPanel className="lg:col-span-4 space-y-4">
          <CollapsibleSection title="TX & Superheterodyne Controls" subtitle="RF / LO / IF Tuning">
            <div className="space-y-4">
              <PanelResetRow
                onReset={() => {
                  resetTxRxPanel();
                  setTxPaGainDb(INITIAL_TX_PA_GAIN_DB);
                  setAutoFitSummary(null);
                }}
              />
              <ParameterSlider
                label="TX RF PA Gain"
                value={txPaGainDb}
                min={0}
                max={20}
                step={1}
                unit="dB"
                onChange={setTxPaGainDb}
              />

              {rxArchCfg.architecture === 'superheterodyne' && (
                <>
                  <ParameterSlider
                    label="Intermediate Frequency (f_IF)"
                    value={rxArchCfg.ifFrequencyHz}
                    min={150}
                    max={Math.max(2000, Math.round(fs * 0.42))}
                    step={25}
                    unit="Hz"
                    hint={`LO = ${rxFront.loFreqHz.toFixed(0)} Hz · Image = ${rxFront.imageFreqHz.toFixed(0)} Hz`}
                    onChange={(v) => setRxArchCfg((p) => ({ ...p, ifFrequencyHz: v }))}
                  />
                  <div>
                    <label className="block text-xs font-medium text-slate-700 mb-1">LO Injection Side</label>
                    <select
                      value={rxArchCfg.loInjection}
                      onChange={(e) => setRxArchCfg((p) => ({ ...p, loInjection: e.target.value as 'high-side' | 'low-side' }))}
                      className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
                    >
                      <option value="high-side">High-Side (f_LO = f_c + f_IF)</option>
                      <option value="low-side">Low-Side (f_LO = f_c - f_IF)</option>
                    </select>
                  </div>
                </>
              )}

              <ParameterSlider
                label="RF Preselector Bandwidth"
                value={rxArchCfg.rfPreselectorBwHz}
                min={100}
                max={Math.max(2500, Math.round(fs * 0.45))}
                step={50}
                unit="Hz"
                onChange={(v) => setRxArchCfg((p) => ({ ...p, rfPreselectorBwHz: v }))}
              />

              <ParameterSlider
                label="RF Preselector Selectivity (Q)"
                value={rxArchCfg.rfPreselectorQ}
                min={2}
                max={60}
                step={1}
                hint="Higher Q sharpens RF filter skirts to reject image frequency."
                onChange={(v) => setRxArchCfg((p) => ({ ...p, rfPreselectorQ: v }))}
              />

              <ParameterSlider
                label="IF / Channel Filter BW"
                value={rxArchCfg.ifFilterBwHz}
                min={80}
                max={Math.max(2000, Math.round(fs * 0.45))}
                step={20}
                unit="Hz"
                onChange={(v) => setRxArchCfg((p) => ({ ...p, ifFilterBwHz: v }))}
              />

              <label className="flex items-center gap-2 text-xs font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={rxArchCfg.agcEnabled}
                  onChange={(e) => setRxArchCfg((p) => ({ ...p, agcEnabled: e.target.checked }))}
                />
                Enable Automatic Gain Control (AGC)
              </label>

              {rxArchCfg.architecture === 'superheterodyne' && (
                <div className="pt-2 border-t border-slate-200 space-y-2.5">
                  <label className="flex items-center gap-2 text-xs font-semibold text-amber-800">
                    <input
                      type="checkbox"
                      checked={rxArchCfg.imageInterfererEnabled}
                      onChange={(e) => setRxArchCfg((p) => ({ ...p, imageInterfererEnabled: e.target.checked }))}
                    />
                    Inject Image-Frequency Interferer
                  </label>
                  {rxArchCfg.imageInterfererEnabled && (
                    <ParameterSlider
                      label="Image Jammer Amplitude"
                      value={rxArchCfg.imageInterfererAmp}
                      min={0.1}
                      max={2.0}
                      step={0.05}
                      unit="V"
                      hint={`Injected at f_img = ${rxFront.imageFreqHz.toFixed(0)} Hz; mixes onto f_IF unless rejected by RF Preselector!`}
                      onChange={(v) => setRxArchCfg((p) => ({ ...p, imageInterfererAmp: v }))}
                    />
                  )}
                </div>
              )}
            </div>
          </CollapsibleSection>
        </StickyControlPanel>

        {/* Probe Visualizations */}
        <div className="lg:col-span-8 space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <MetricTile label="Desired RF (f_c)" value={`${fc}`} unit="Hz" />
            <MetricTile label="Local Osc (f_LO)" value={rxFront.loFreqHz.toFixed(0)} unit="Hz" />
            <MetricTile label="Image Freq (f_img)" value={rxFront.imageFreqHz.toFixed(0)} unit="Hz" />
            <MetricTile
              label="Image Rejection"
              value={rxArchCfg.imageInterfererEnabled ? `${rxFront.imageSuppressionDb.toFixed(1)}` : 'N/A'}
              unit={rxArchCfg.imageInterfererEnabled ? 'dB' : ''}
              tone={rxFront.imageSuppressionDb > 15 ? 'nominal' : 'warning'}
            />
          </div>

          {/* Selected Probe Audio Monitor */}
          <div className="bg-white border border-slate-200 rounded-lg px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-xs font-semibold text-slate-900">
                Selected Probe Audio: {activeProbe.title}
              </div>
              <div className="text-[11px] text-slate-500">
                {activeProbe.isPassband && activeProbe.carrierHz > 4000
                  ? `Carrier f = ${activeProbe.carrierHz.toFixed(0)} Hz is RF passband (>4 kHz); use baseband monitor below.`
                  : activeProbe.isPassband
                    ? `Passband signal at ${activeProbe.carrierHz.toFixed(0)} Hz plus baseband monitor.`
                    : `Direct baseband audio at ${fs} Hz.`}
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {(!activeProbe.isPassband || activeProbe.carrierHz <= 4000) ? (
                <StageAudioButton
                  stageId={`probe-direct-${selectedProbe}`}
                  label={activeProbe.isPassband ? `Play Signal (${activeProbe.carrierHz.toFixed(0)} Hz)` : 'Play Stage Audio'}
                  samples={activeProbe.samples}
                  sampleRate={fs}
                  referencePeak={refPeak}
                />
              ) : (
                <StageAudioButton
                  stageId={`probe-blocked-${selectedProbe}`}
                  label=""
                  samples={activeProbe.samples}
                  sampleRate={fs}
                  disabledReason={`RF (${activeProbe.carrierHz.toFixed(0)} Hz) Non-audible`}
                />
              )}
              {activeProbe.isPassband && activeProbe.carrierHz > 1 && (
                <StageAudioButton
                  stageId={`probe-mon-${selectedProbe}`}
                  label="Play Baseband Monitor"
                  samples={activeProbeMonitor}
                  sampleRate={fs}
                  referencePeak={refPeak}
                  variant="primary"
                />
              )}
              <button
                type="button"
                onClick={() =>
                  audioMonitor.playSequence([
                    { id: 'txrx-bb', samples: txStages.bbLpf, sampleRate: fs, referencePeak: refPeak },
                    { id: 'txrx-txmon', samples: txRfMonitor, sampleRate: fs, referencePeak: refPeak },
                    { id: 'txrx-rxmon', samples: rxAntMonitor, sampleRate: fs, referencePeak: refPeak },
                    { id: 'txrx-ifmon', samples: rxIfMonitor, sampleRate: fs, referencePeak: refPeak },
                    { id: 'txrx-demod', samples: rxDemod, sampleRate: fs, referencePeak: refPeak },
                  ])
                }
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium bg-slate-900 text-white rounded hover:bg-slate-800 whitespace-nowrap"
              >
                <Play className="w-3 h-3" /> Compare 5 Stages
              </button>
            </div>
          </div>

          <SignalPlot
            title={`Probe Waveform: ${activeProbe.title}`}
            stageLabel={`${activeProbe.stage} · RMS = ${probeMetrics.rms.toFixed(3)} V`}
            traces={[{ id: 'probeW', label: activeProbe.title, data: activeProbe.samples, color: signalColor('message', theme) }]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={230}
          />

          <SignalPlot
            title={`Probe Spectrum: ${activeProbe.title}`}
            stageLabel="Frequency Domain Inspection (Sum, Difference & Image Components)"
            traces={[{ id: 'probeS', label: '|X(f)|', data: probeSpec.magnitude, color: signalColor('spectrum', theme) }]}
            xValues={probeSpec.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="Magnitude"
            yUnit="V"
            markers={
              rxArchCfg.architecture === 'superheterodyne'
                ? [
                    { x: fc, label: 'f_c', color: signalColor('carrier', theme) },
                    { x: rxFront.ifFreqHz, label: 'f_IF', color: signalColor('modulated', theme) },
                    { x: rxFront.imageFreqHz, label: 'f_img', color: signalColor('error', theme) },
                  ]
                : [{ x: fc, label: 'f_c', color: signalColor('carrier', theme) }]
            }
            height={230}
          />

          <TheoryCard
            title="Superheterodyne Mixing & Image-Frequency Rejection"
            equation="f_LO = f_c + f_IF (High-Side),   f_image = f_LO + f_IF = f_c + 2·f_IF,   |f_image - f_LO| = f_IF"
            variables="f_c: desired RF carrier, f_LO: local oscillator, f_IF: intermediate frequency, f_image: unwanted image frequency"
            explanation="Both f_c and f_image mix with f_LO to produce the exact same difference frequency f_IF, so the IF filter alone cannot separate them. An RF Preselector filter centered at f_c must attenuate f_image before the mixer."
          />
        </div>
      </div>

      {/* Immediate Always-Visible Stage-by-Stage Multimodal Chain */}
      <CollapsibleSection
        title="Immediate Stage-by-Stage TX / RX Multimodal Chain"
        subtitle="Automatic Waveform, Spectrum, Audio Monitor & Video Previews Across Key Architecture Stages"
      >
        <div className="space-y-3">
          <StageOutputCard
            stageId="txrx-s1-bb"
            title="Stage 1 · TX Baseband LPF Output"
            subtitle={`Bandlimited message before carrier modulation · Cutoff ${(activeSignal.estimatedBandwidth * 1.4).toFixed(0)} Hz`}
            samples={txStages.bbLpf}
            sampleRate={fs}
            traceColor={signalColor('message', theme)}
            referencePeak={refPeak}
            videoPreview={
              videoStages
                ? {
                    title: `Frame #${videoStages.frameNum} Baseband LPF`,
                    caption: 'Bandlimited luminance raster',
                    rgba: videoStages.bbRgba,
                    width: videoStages.width,
                    height: videoStages.height,
                  }
                : undefined
            }
          />
          <StageOutputCard
            stageId="txrx-s2-txrf"
            title="Stage 2 · TX Modulator & RF PA Output"
            subtitle={`Transmitted passband RF at f_c = ${fc} Hz · PA Gain = +${txPaGainDb} dB`}
            samples={txStages.txAnt}
            sampleRate={fs}
            traceColor={signalColor('modulated', theme)}
            referencePeak={refPeak}
            isPassband
            carrierFreqHz={fc}
            monitorSamples={txRfMonitor}
            monitorLabel="Play TX RF Monitor"
            videoPreview={
              videoStages
                ? {
                    title: `Frame #${videoStages.frameNum} TX RF Raster`,
                    caption: 'Modulated RF + PA output',
                    rgba: videoStages.txRgba,
                    width: videoStages.width,
                    height: videoStages.height,
                  }
                : undefined
            }
          />
          <StageOutputCard
            stageId="txrx-s3-rxpre"
            title="Stage 3 · RX Antenna & RF Preselector Output"
            subtitle={`Preselector Q = ${rxArchCfg.rfPreselectorQ}, BW = ${rxArchCfg.rfPreselectorBwHz} Hz`}
            samples={rxFront.afterPreselector}
            sampleRate={fs}
            traceColor={signalColor('channel', theme)}
            referencePeak={refPeak}
            isPassband
            carrierFreqHz={fc}
            monitorSamples={rxAntMonitor}
            monitorLabel="Play Preselector Monitor"
            videoPreview={
              videoStages
                ? {
                    title: `Frame #${videoStages.frameNum} RX Preselector Raster`,
                    caption: 'After channel + RF preselector',
                    rgba: videoStages.rxPreRgba,
                    width: videoStages.width,
                    height: videoStages.height,
                  }
                : undefined
            }
          />
          <StageOutputCard
            stageId="txrx-s4-if"
            title={rxArchCfg.architecture === 'superheterodyne' ? 'Stage 4 · Mixer + IF Filter + AGC Output' : 'Stage 4 · Zero-IF Mixer + Baseband LPF + AGC Output'}
            subtitle={
              rxArchCfg.architecture === 'superheterodyne'
                ? `f_LO = ${rxFront.loFreqHz.toFixed(0)} Hz → f_IF = ${rxFront.ifFreqHz.toFixed(0)} Hz · AGC ${rxFront.agcGainLinear.toFixed(2)}×`
                : `Direct-conversion Zero-IF · AGC ${rxFront.agcGainLinear.toFixed(2)}×`
            }
            samples={rxFront.afterIfAgc}
            sampleRate={fs}
            traceColor={signalColor('theory', theme)}
            referencePeak={refPeak}
            isPassband={rxArchCfg.architecture === 'superheterodyne'}
            carrierFreqHz={rxArchCfg.architecture === 'superheterodyne' ? rxFront.ifFreqHz : 0}
            monitorSamples={rxIfMonitor}
            monitorLabel="Play IF Baseband Monitor"
            videoPreview={
              videoStages
                ? {
                    title: `Frame #${videoStages.frameNum} IF / AGC Raster`,
                    caption: 'Filtered IF / Zero-IF stream',
                    rgba: videoStages.ifRgba,
                    width: videoStages.width,
                    height: videoStages.height,
                  }
                : undefined
            }
          />
          <StageOutputCard
            stageId="txrx-s5-demod"
            title="Stage 5 · Final Demodulator Baseband Output"
            subtitle="Recovered message waveform after IF/Zero-IF detection"
            samples={rxDemod}
            sampleRate={fs}
            traceColor={signalColor('recovered', theme)}
            referencePeak={refPeak}
            videoPreview={
              videoStages
                ? {
                    title: `Frame #${videoStages.frameNum} Reconstructed Frame`,
                    caption: 'Demodulated output image',
                    rgba: videoStages.demodRgba,
                    width: videoStages.width,
                    height: videoStages.height,
                    psnrDb: videoStages.psnrDb,
                  }
                : undefined
            }
          />
        </div>
      </CollapsibleSection>
    </div>
  );
};
