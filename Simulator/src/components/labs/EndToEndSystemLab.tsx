import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  Volume2,
} from 'lucide-react';
import { useSim } from '../../context/SimContext';
import {
  computeEffectiveMessageFreqHz,
  demodulateAmByMethod,
  modulateAm,
} from '../../dsp/amModulation';
import { demodulateAngle, modulateAngle } from '../../dsp/angleModulation';
import { audioMonitor, extractBasebandMonitorFromPassband } from '../../dsp/audioMonitor';
import { applyChannelAndNoise } from '../../dsp/channelNoise';
import { computeSpectrum } from '../../dsp/fft';
import { applyFreqFilter } from '../../dsp/filters';
import { computeIdealSystemConfigs } from '../../dsp/idealConditions';
import { applyTxImpairments } from '../../dsp/impairments';
import { computeReconstructionMetrics } from '../../dsp/performance';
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
import { AmDemodMethod, AmScheme, AngleDemodMethod, AngleScheme, RxArchitectureType } from '../../types/sim';
import { SignalPlot } from '../plots/SignalPlot';
import { CollapsibleSection, IdealConditionsButton, MetricTile, ParameterSlider, StickyControlPanel } from '../ui/LabPrimitives';
import { ReconstructedFrameEntry, ReconstructedVideoPlayer } from '../ui/ReconstructedVideoPlayer';
import { StageAudioButton, StageOutputCard, StageVideoPreview } from '../ui/StageOutputCard';
import { useTheme } from '../../theme/ThemeContext';
import { signalColor, type SignalRole } from '../../theme/palette';

const BLOCK_TRACE_ROLE: Record<string, SignalRole> = {
  source: 'message',
  preprocess: 'theory',
  tx: 'modulated',
  channel: 'channel',
  rx: 'carrier',
  demod: 'envelope',
  recon: 'recovered',
  dest: 'recovered',
};

const FIVE_STAGE_ROLE: Record<string, SignalRole> = {
  'cmp-1-orig': 'message',
  'cmp-2-tx': 'modulated',
  'cmp-3-rx': 'channel',
  'cmp-4-demod': 'envelope',
  'cmp-5-recon': 'recovered',
};

interface PipelineBlockData {
  id: string;
  order: number;
  title: string;
  subtitle: string;
  inputSamples: Float64Array;
  outputSamples: Float64Array;
  traceColor: string;
  isPassband: boolean;
  carrierFreqHz: number;
  monitorSamples?: Float64Array;
  monitorLabel?: string;
  metrics: {
    rms: number;
    power: number;
    peak: number;
    extraLabel: string;
  };
  subBlocks: Array<{ name: string; detail: string; value: string }>;
  limitationWarning?: string;
}

interface FrameStageOutputs {
  frameIndex: number;
  timestamp: number;
  width: number;
  height: number;
  origRgba: Uint8ClampedArray;
  extractedLumRgba: Uint8ClampedArray;
  preFilterRgba: Uint8ClampedArray;
  txRfRgba: Uint8ClampedArray;
  chRfRgba: Uint8ClampedArray;
  rxIfRgba: Uint8ClampedArray;
  demodRgba: Uint8ClampedArray;
  reconRgba: Uint8ClampedArray;
  psnrDb: number;
  mse: number;
}

export const EndToEndSystemLab: React.FC = () => {
  const {
    activeSignal,
    signalCfg,
    videoMedia,
    selectedVideoFrameIdx,
    setSelectedVideoFrameIdx,
    modFamily,
    setModFamily,
    amCfg,
    setAmCfg,
    angleCfg,
    setAngleCfg,
    channelCfg,
    setChannelCfg,
    rxArchCfg,
    setRxArchCfg,
    setSignalCfg,
    idealConditions,
    idealArchNotes,
    applyRealisticConditions,
  } = useSim();
  const { theme } = useTheme();

  const [autoFitSummary, setAutoFitSummary] = useState<string | null>(null);

  const [activeStageIdx, setActiveStageIdx] = useState<number>(0);
  const [selectedProbeIdx, setSelectedProbeIdx] = useState<number>(7);
  const [expandedBlocks, setExpandedBlocks] = useState<Record<string, boolean>>({
    tx: true,
    channel: false,
    rx: true,
  });
  const [isAnimating, setIsAnimating] = useState<boolean>(false);
  const [animSpeedMs, setAnimSpeedMs] = useState<number>(950);

  // Automatic Video Frame-Sequence Transmission & Synchronized Playback
  const [videoProcessing, setVideoProcessing] = useState<boolean>(false);
  const [videoProcPct, setVideoProcPct] = useState<number>(0);
  const [reconstructedFrames, setReconstructedFrames] = useState<ReconstructedFrameEntry[]>([]);
  const [reconstructedVideoAudio, setReconstructedVideoAudio] = useState<Float64Array | null>(null);
  const [comparisonViewMode, setComparisonViewMode] = useState<'both' | 'time' | 'freq'>('both');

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

  const channelCfgNoLo = useMemo(
    () => ({
      ...channelCfg,
      rxCfoHz: 0,
      rxPhaseOffsetDeg: 0,
      loPhaseNoiseStdRad: 0,
      filterMismatchRatio: 1,
    }),
    [channelCfg]
  );

  const handleAutoFit = useCallback(() => {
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
  }, [activeSignal.estimatedBandwidth, fc, fs, modFamily, rxArchCfg.ifFrequencyHz, signalCfg.sourceKind, setAmCfg, setAngleCfg, setSignalCfg, setRxArchCfg]);

  const bwWarningText =
    activeSignal.estimatedBandwidth > fc || activeSignal.estimatedBandwidth > rxArchCfg.ifFilterBwHz / 2
      ? `Message bandwidth B = ${activeSignal.estimatedBandwidth.toFixed(0)} Hz exceeds carrier f_c (${fc} Hz) or half IF bandwidth (${(rxArchCfg.ifFilterBwHz / 2).toFixed(0)} Hz). Severe spectral folding or clipping will occur—click "Auto-fit to message".`
      : null;

  // --- Full Coupled End-to-End Simulation Chain ---
  const chain = useMemo(() => {
    // Stage 0: Information Source
    const sourceOut = workingMsg;
    const srcMetrics = computeSignalMetrics(sourceOut, fs);

    // Stage 1: Input Signal Processing (Baseband anti-aliasing LPF / Conditioning)
    const preFilterOut = applyFreqFilter(sourceOut, fs, {
      type: 'lowpass',
      fHigh: Math.min(fs * 0.45, Math.max(40, activeSignal.estimatedBandwidth * 1.4)),
      transitionHz: 15,
    });
    const preMetrics = computeSignalMetrics(preFilterOut, fs);

    // Stage 2: Transmitter (Modulator + RF PA + TX Filter)
    let txModulated: Float64Array;
    let scalePeak = 1;
    let txBw = activeSignal.estimatedBandwidth * 2;
    let modSummary = '';
    if (modFamily === 'am') {
      const m = modulateAm(preFilterOut, fs, effAmCfg, activeSignal.estimatedBandwidth);
      txModulated = applyTxImpairments(m.modulated, fs, channelCfg, {
        carrierHz: fc,
        carrierAmplitude: amCfg.carrierAmplitude,
        carrierPhaseDeg: amCfg.carrierPhaseDeg,
      });
      scalePeak = m.messageScalePeak;
      txBw = m.bandwidthHz;
      modSummary = `${amCfg.scheme.toUpperCase()} (f_c=${fc} Hz)`;
    } else {
      const m = modulateAngle(preFilterOut, fs, angleCfg, activeSignal.estimatedBandwidth);
      txModulated = applyTxImpairments(m.modulated, fs, channelCfg, {
        carrierHz: fc,
        carrierAmplitude: angleCfg.carrierAmplitude,
        carrierPhaseDeg: angleCfg.carrierPhaseDeg,
      });
      scalePeak = m.messageScalePeak;
      txBw = m.carsonBandwidthHz;
      modSummary = `${angleCfg.scheme.toUpperCase()} (β=${m.modulationIndexBeta.toFixed(2)})`;
    }
    const txMetrics = computeSignalMetrics(txModulated, fs);

    // Stage 3: Channel (Attenuation, Delay, Multipath, LTI, Noise & Interference)
    // RX LO & filter mismatch are applied once in runRxFrontEnd below (never double-applied).
    const chOut = applyChannelAndNoise(txModulated, fs, channelCfgNoLo);
    const chMetrics = computeSignalMetrics(chOut.output, fs);

    // Stage 4: Receiver Front-End (RF Preselector, LNA, Mixer/LO, IF Filter, AGC)
    const lnaGainDb = rxArchCfg.friisStages[1]?.gainDb ?? 15;
    const zeroIfPhaseDeg =
      idealConditions && rxArchCfg.architecture === 'direct-conversion'
        ? modFamily === 'am'
          ? amCfg.carrierPhaseDeg
          : angleCfg.carrierPhaseDeg
        : 0;
    const rxImpair = idealConditions
      ? { cfoHz: 0, phaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1, seed: channelCfg.noiseSeed }
      : {
          cfoHz: channelCfg.rxCfoHz ?? 0,
          phaseOffsetDeg: channelCfg.rxPhaseOffsetDeg ?? 0,
          loPhaseNoiseStdRad: channelCfg.loPhaseNoiseStdRad ?? 0,
          filterMismatchRatio: channelCfg.filterMismatchRatio ?? 1,
          seed: channelCfg.noiseSeed,
        };
    const rxFront = runRxFrontEnd(
      chOut.output,
      fs,
      fc,
      rxArchCfg,
      lnaGainDb,
      { loPhaseDeg: zeroIfPhaseDeg },
      rxImpair
    );
    const rxPreDemod = rxFront.afterIfAgc;
    const rxMetrics = computeSignalMetrics(rxPreDemod, fs);

    // Stage 5: Demodulator
    const targetCarrier =
      rxArchCfg.architecture === 'superheterodyne' ? rxFront.ifFreqHz : 0;
    const lnaLin = Math.pow(10, lnaGainDb / 20);
    const preChGain = lnaLin * rxFront.agcGainLinear;
    const chGain = rxArchCfg.agcEnabled ? 1.0 : chOut.voltageGainLinear;
    const activeChainGain = rxArchCfg.agcEnabled ? preChGain * chOut.voltageGainLinear : preChGain;

    let demodRaw: Float64Array;
    let limitationWarning: string | undefined;

    if (channelCfg.outage) {
      demodRaw = new Float64Array(workingMsg.length);
      limitationWarning = 'Channel outage is active (zero channel gain); no signal reaches the receiver.';
    } else if (rxArchCfg.architecture === 'direct-conversion') {
      demodRaw = applyFreqFilter(rxPreDemod, fs, {
        type: 'lowpass',
        fHigh: Math.min(fs * 0.45, Math.max(30, activeSignal.estimatedBandwidth * 1.4)),
        transitionHz: 20,
      });
      if (modFamily === 'angle') {
        limitationWarning =
          'Single-channel Zero-IF mixing folds positive & negative FM/PM deviations around 0 Hz; superheterodyne or quadrature I/Q zero-IF is needed for distortionless angle demodulation.';
      } else {
        const acChain = Math.max(1e-6, amCfg.carrierAmplitude * activeChainGain);
        const scaled = new Float64Array(demodRaw.length);
        if (amCfg.scheme === 'am') {
          const carrierDc = amCfg.carrierAmplitude * activeChainGain * chGain;
          const denom = Math.max(1e-6, acChain * amCfg.modulationIndex);
          for (let i = 0; i < scaled.length; i++) {
            scaled[i] = ((demodRaw[i] - carrierDc) / denom) * scalePeak;
          }
        } else {
          const sbScale = amCfg.scheme === 'ssb-sc' || amCfg.scheme === 'vsb' ? 0.5 : 1.0;
          const denom = Math.max(1e-6, acChain * sbScale);
          for (let i = 0; i < scaled.length; i++) {
            scaled[i] = (demodRaw[i] / denom) * scalePeak;
          }
        }
        demodRaw = scaled;
      }
    } else if (modFamily === 'am') {
      const ifCarrierPhase =
        rxArchCfg.loInjection === 'high-side' ? -amCfg.carrierPhaseDeg : amCfg.carrierPhaseDeg;
      const ifAmCfg = {
        ...effAmCfg,
        carrierFrequency: targetCarrier,
        carrierPhaseDeg: ifCarrierPhase,
        carrierAmplitude: amCfg.carrierAmplitude * Math.max(1e-6, activeChainGain),
      };
      const demodOut = demodulateAmByMethod(
        rxPreDemod,
        fs,
        ifAmCfg,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        scalePeak,
        { rxCarrierGain: chGain }
      );
      demodRaw = demodOut.recovered;
      if (demodOut.envelope && demodOut.envelope.status !== 'optimal') {
        limitationWarning = demodOut.envelope.statusText;
      }
    } else {
      const ifAngleCfg = {
        ...angleCfg,
        carrierFrequency: targetCarrier,
        carrierPhaseDeg:
          rxArchCfg.loInjection === 'high-side' ? -angleCfg.carrierPhaseDeg : angleCfg.carrierPhaseDeg,
      };
      const angScale = rxArchCfg.loInjection === 'high-side' ? -scalePeak : scalePeak;
      demodRaw = demodulateAngle(rxPreDemod, fs, ifAngleCfg, activeSignal.estimatedBandwidth, angScale).recovered;
    }
    const demodMetrics = computeSignalMetrics(demodRaw, fs);

    // Stage 6: Output Reconstruction (Post-detection Baseband LPF & Gain Match)
    const reconOut = applyFreqFilter(demodRaw, fs, {
      type: 'lowpass',
      fHigh: Math.min(fs * 0.45, Math.max(30, activeSignal.estimatedBandwidth * 1.4)),
      transitionHz: 15,
    });
    const reconMetrics = computeSignalMetrics(reconOut, fs);

    // Stage 7: Destination Evaluation
    const fidelity = computeReconstructionMetrics(sourceOut, reconOut);

    // Authentic baseband monitoring signals extracted directly from each passband stage
    const txMonitor = extractBasebandMonitorFromPassband(
      txModulated,
      fs,
      fc,
      modFamily,
      amCfg,
      angleCfg,
      activeSignal.estimatedBandwidth,
      activeSignal.fundamentalFreq,
      scalePeak
    );
    const chMonitor = extractBasebandMonitorFromPassband(
      chOut.output,
      fs,
      fc,
      modFamily,
      amCfg,
      angleCfg,
      activeSignal.estimatedBandwidth,
      activeSignal.fundamentalFreq,
      scalePeak
    );
    const rxFrontMonitor =
      rxArchCfg.architecture === 'direct-conversion'
        ? demodRaw
        : extractBasebandMonitorFromPassband(
            rxPreDemod,
            fs,
            rxFront.ifFreqHz,
            modFamily,
            amCfg,
            angleCfg,
            activeSignal.estimatedBandwidth,
            activeSignal.fundamentalFreq,
            modFamily === 'angle' && rxArchCfg.loInjection === 'high-side' ? -scalePeak : scalePeak
          );

    const blocks: PipelineBlockData[] = [
      {
        id: 'source',
        order: 0,
        title: '1. Information Source',
        subtitle: activeSignal.label,
        inputSamples: sourceOut,
        outputSamples: sourceOut,
        traceColor: signalColor('message', theme),
        isPassband: false,
        carrierFreqHz: 0,
        metrics: {
          rms: srcMetrics.rms,
          power: srcMetrics.averagePower,
          peak: srcMetrics.peakAbs,
          extraLabel: `${activeSignal.isPeriodic ? 'Periodic' : 'Non-Periodic'} · N=${sourceOut.length}`,
        },
        subBlocks: [
          { name: 'Source Type', detail: 'Active Lab Input', value: signalCfg.sourceKind.toUpperCase() },
          { name: 'Sample Rate', detail: 'System f_s', value: `${fs} Hz` },
          { name: 'Est. Bandwidth', detail: '99% Power BW', value: `${activeSignal.estimatedBandwidth.toFixed(1)} Hz` },
        ],
      },
      {
        id: 'preprocess',
        order: 1,
        title: '2. Input Signal Processing',
        subtitle: 'Bandlimiting & Conditioning',
        inputSamples: sourceOut,
        outputSamples: preFilterOut,
        traceColor: signalColor('theory', theme),
        isPassband: false,
        carrierFreqHz: 0,
        metrics: {
          rms: preMetrics.rms,
          power: preMetrics.averagePower,
          peak: preMetrics.peakAbs,
          extraLabel: `LPF Cutoff ${(activeSignal.estimatedBandwidth * 1.4).toFixed(0)} Hz`,
        },
        subBlocks: [
          { name: 'Anti-Aliasing LPF', detail: 'Baseband Shaping', value: `${(activeSignal.estimatedBandwidth * 1.4).toFixed(0)} Hz` },
          { name: 'Normalization', detail: 'Peak Scaling', value: `${scalePeak.toFixed(3)} V` },
        ],
      },
      {
        id: 'tx',
        order: 2,
        title: '3. Transmitter',
        subtitle: modSummary,
        inputSamples: preFilterOut,
        outputSamples: txModulated,
        traceColor: signalColor('modulated', theme),
        isPassband: true,
        carrierFreqHz: fc,
        monitorSamples: txMonitor,
        monitorLabel: 'Play TX Baseband Monitor',
        metrics: {
          rms: txMetrics.rms,
          power: txMetrics.averagePower,
          peak: txMetrics.peakAbs,
          extraLabel: `BW = ${txBw.toFixed(0)} Hz`,
        },
        subBlocks: [
          { name: 'Baseband Filter', detail: 'Pre-Modulation', value: 'Active' },
          { name: 'Carrier Oscillator', detail: 'f_c / A_c', value: `${fc} Hz / ${modFamily === 'am' ? amCfg.carrierAmplitude : angleCfg.carrierAmplitude} V` },
          { name: 'Modulator', detail: modSummary, value: `P_t = ${txMetrics.averagePower.toFixed(3)} W` },
          { name: 'RF PA & TX Filter', detail: 'Antenna Coupling', value: `BW ${txBw.toFixed(0)} Hz` },
        ],
      },
      {
        id: 'channel',
        order: 3,
        title: '4. Physical Channel',
        subtitle: channelCfg.outage ? 'OUTAGE (G=0)' : `Atten ${channelCfg.attenuationDb} dB · AWGN ${channelCfg.awgnEnabled ? channelCfg.awgnSnrDb + ' dB' : 'Off'}`,
        inputSamples: txModulated,
        outputSamples: chOut.output,
        traceColor: signalColor('channel', theme),
        isPassband: true,
        carrierFreqHz: fc,
        monitorSamples: chMonitor,
        monitorLabel: 'Play Channel Baseband Monitor',
        metrics: {
          rms: chMetrics.rms,
          power: chMetrics.averagePower,
          peak: chMetrics.peakAbs,
          extraLabel: `SNR = ${Number.isFinite(chOut.measuredSnrDb) ? chOut.measuredSnrDb.toFixed(1) + ' dB' : '∞'}`,
        },
        subBlocks: [
          { name: 'Attenuation / Gain', detail: 'Link Loss', value: `${(channelCfg.gainDb - channelCfg.attenuationDb).toFixed(1)} dB` },
          { name: 'Propagation Delay', detail: 'Time Shift', value: `${channelCfg.propagationDelayMs.toFixed(1)} ms` },
          { name: 'Additive Noise', detail: 'Noise Power P_n', value: `${chOut.noisePowerW.toExponential(2)} W` },
          { name: 'Multipath / LTI', detail: 'Dispersion', value: channelCfg.multipathEnabled || channelCfg.ltiDistortionEnabled ? 'Enabled' : 'Ideal' },
        ],
      },
      {
        id: 'rx',
        order: 4,
        title: '5. Receiver Front-End',
        subtitle: rxArchCfg.architecture === 'superheterodyne' ? `Superhet (f_IF = ${rxFront.ifFreqHz} Hz)` : 'Direct-Conversion',
        inputSamples: chOut.output,
        outputSamples: rxPreDemod,
        traceColor: signalColor('carrier', theme),
        isPassband: rxArchCfg.architecture === 'superheterodyne',
        carrierFreqHz: rxArchCfg.architecture === 'superheterodyne' ? rxFront.ifFreqHz : 0,
        monitorSamples: rxFrontMonitor,
        monitorLabel: 'Play RX IF Monitor',
        metrics: {
          rms: rxMetrics.rms,
          power: rxMetrics.averagePower,
          peak: rxMetrics.peakAbs,
          extraLabel: `LO = ${rxFront.loFreqHz.toFixed(0)} Hz`,
        },
        subBlocks: [
          { name: 'RF Preselector', detail: `Q = ${rxArchCfg.rfPreselectorQ}`, value: `BW ${rxArchCfg.rfPreselectorBwHz} Hz` },
          { name: 'LNA', detail: 'Low-Noise Stage', value: `+${lnaGainDb} dB` },
          { name: 'Mixer + Local Osc', detail: rxArchCfg.loInjection, value: `f_LO ${rxFront.loFreqHz.toFixed(0)} Hz` },
          { name: 'IF Filter + AGC', detail: rxArchCfg.agcEnabled ? 'AGC Locked' : 'AGC Off', value: `${rxFront.agcGainLinear.toFixed(2)}×` },
        ],
      },
      {
        id: 'demod',
        order: 5,
        title: '6. Demodulator',
        subtitle: modFamily === 'am' ? `${amCfg.demodMethod} detector` : `${angleCfg.demodMethod} demodulator`,
        inputSamples: rxPreDemod,
        outputSamples: demodRaw,
        traceColor: signalColor('envelope', theme),
        isPassband: false,
        carrierFreqHz: 0,
        metrics: {
          rms: demodMetrics.rms,
          power: demodMetrics.averagePower,
          peak: demodMetrics.peakAbs,
          extraLabel: 'Baseband Extraction',
        },
        subBlocks: [
          {
            name: 'Detector Core',
            detail: modFamily === 'am' ? amCfg.demodMethod : angleCfg.demodMethod,
            value: limitationWarning ? 'Check Alert' : 'Active',
          },
          {
            name: 'Sync / Tracking',
            detail: 'Carrier/Phase',
            value: `Δφ=${amCfg.rxPhaseErrorDeg}°`,
          },
        ],
        limitationWarning,
      },
      {
        id: 'recon',
        order: 6,
        title: '7. Output Reconstruction',
        subtitle: 'Post-Detection LPF & Scaling',
        inputSamples: demodRaw,
        outputSamples: reconOut,
        traceColor: signalColor('recovered', theme),
        isPassband: false,
        carrierFreqHz: 0,
        metrics: {
          rms: reconMetrics.rms,
          power: reconMetrics.averagePower,
          peak: reconMetrics.peakAbs,
          extraLabel: 'Smoothed Baseband',
        },
        subBlocks: [
          { name: 'Reconstruction LPF', detail: 'Out-of-band noise rejection', value: `${(activeSignal.estimatedBandwidth * 1.4).toFixed(0)} Hz` },
          { name: 'De-Emphasis', detail: 'FM High-Freq Noise Cut', value: modFamily === 'angle' && angleCfg.preEmphasisEnabled ? 'Active' : 'Bypass' },
        ],
      },
      {
        id: 'dest',
        order: 7,
        title: '8. Destination & Fidelity',
        subtitle: `Corr ρ = ${fidelity.correlation.toFixed(3)} · Output SNR = ${fidelity.measuredSnrDb.toFixed(1)} dB`,
        inputSamples: sourceOut,
        outputSamples: reconOut,
        traceColor: signalColor('recovered', theme),
        isPassband: false,
        carrierFreqHz: 0,
        metrics: {
          rms: reconMetrics.rms,
          power: reconMetrics.averagePower,
          peak: reconMetrics.peakAbs,
          extraLabel: `RMSE = ${fidelity.rmse.toFixed(3)} V`,
        },
        subBlocks: [
          { name: 'Correlation (ρ)', detail: 'Waveform Fidelity', value: fidelity.correlation.toFixed(4) },
          { name: 'Output SNR', detail: 'Signal / Error Power', value: `${fidelity.measuredSnrDb.toFixed(1)} dB` },
          { name: 'NRMSE', detail: 'Normalized Error', value: `${fidelity.nrmsePct.toFixed(1)}%` },
        ],
      },
    ];

    return {
      blocks,
      sourceOut,
      preFilterOut,
      txModulated,
      txMonitor,
      chOut,
      chMonitor,
      rxPreDemod,
      rxFrontMonitor,
      demodRaw,
      reconOut,
      fidelity,
      scalePeak,
      refPeak: Math.max(1, srcMetrics.peakAbs),
      ifFreqHz: rxFront.ifFreqHz,
    };
  }, [workingMsg, fs, activeSignal, signalCfg.sourceKind, modFamily, amCfg, effAmCfg, angleCfg, channelCfg, channelCfgNoLo, rxArchCfg, fc, idealConditions]);

  // Process a single video frame synchronously through all 8 stages
  const processSingleVideoFrame = useCallback(
    (frameIdx: number): FrameStageOutputs | null => {
      if (!videoMedia || videoMedia.frames.length === 0) return null;
      const idx = Math.max(0, Math.min(videoMedia.frames.length - 1, frameIdx));
      const frame = videoMedia.frames[idx];
      const w = frame.width;
      const h = frame.height;
      const nPx = frame.luminance.length;
      const scanFs = VIDEO_WAVEFORM_SAMPLE_RATE;
      const wave = rasterLuminanceToWaveform(frame.luminance, VIDEO_OSR);
      const videoBw = Math.max(100, computeSignalMetrics(wave, scanFs).bandwidth99, VIDEO_PIXEL_RATE_HZ * 0.45);
      const bbCut = Math.min(scanFs * 0.45, Math.max(40, videoBw * 1.4));
      const bbTrans = Math.max(15, videoBw * 0.12);

      const preWave = applyFreqFilter(wave, scanFs, { type: 'lowpass', fHigh: bbCut, transitionHz: bbTrans });
      const mod =
        modFamily === 'am'
          ? modulateAm(preWave, scanFs, effAmCfg, videoBw)
          : modulateAngle(preWave, scanFs, angleCfg, videoBw);
      const modImpaired = applyTxImpairments(mod.modulated, scanFs, channelCfg, {
        carrierHz: fc,
        carrierAmplitude: modFamily === 'am' ? amCfg.carrierAmplitude : angleCfg.carrierAmplitude,
        carrierPhaseDeg: modFamily === 'am' ? amCfg.carrierPhaseDeg : angleCfg.carrierPhaseDeg,
      });
      const ch = applyChannelAndNoise(modImpaired, scanFs, {
        ...channelCfgNoLo,
        noiseSeed: channelCfg.noiseSeed + idx * 31,
      });
      const lnaGainDb = rxArchCfg.friisStages[1]?.gainDb ?? 15;
      const zeroIfPhaseDeg =
        idealConditions && rxArchCfg.architecture === 'direct-conversion'
          ? modFamily === 'am'
            ? amCfg.carrierPhaseDeg
            : angleCfg.carrierPhaseDeg
          : 0;
      const rxImpair = idealConditions
        ? { cfoHz: 0, phaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1, seed: channelCfg.noiseSeed + idx * 31 }
        : {
            cfoHz: channelCfg.rxCfoHz ?? 0,
            phaseOffsetDeg: channelCfg.rxPhaseOffsetDeg ?? 0,
            loPhaseNoiseStdRad: channelCfg.loPhaseNoiseStdRad ?? 0,
            filterMismatchRatio: channelCfg.filterMismatchRatio ?? 1,
            seed: channelCfg.noiseSeed + idx * 31,
          };
      const rx = runRxFrontEnd(
        ch.output,
        scanFs,
        fc,
        rxArchCfg,
        lnaGainDb,
        { loPhaseDeg: zeroIfPhaseDeg },
        rxImpair
      );
      const ifCarrier = rxArchCfg.architecture === 'superheterodyne' ? rx.ifFreqHz : 0;
      const lnaLin = Math.pow(10, lnaGainDb / 20);
      const preChGain = lnaLin * rx.agcGainLinear;
      const chGain = rxArchCfg.agcEnabled ? 1.0 : ch.voltageGainLinear;
      const activeChainGain = rxArchCfg.agcEnabled ? preChGain * ch.voltageGainLinear : preChGain;

      let demodWave: Float64Array;
      if (channelCfg.outage) {
        demodWave = new Float64Array(wave.length);
      } else if (rxArchCfg.architecture === 'direct-conversion') {
        const bb = applyFreqFilter(rx.afterIfAgc, scanFs, { type: 'lowpass', fHigh: bbCut, transitionHz: bbTrans });
        if (modFamily === 'am') {
          const acChain = Math.max(1e-6, amCfg.carrierAmplitude * activeChainGain);
          demodWave = new Float64Array(bb.length);
          if (amCfg.scheme === 'am') {
            const carrierDc = amCfg.carrierAmplitude * activeChainGain * chGain;
            const denom = Math.max(1e-6, acChain * amCfg.modulationIndex);
            for (let i = 0; i < bb.length; i++) {
              demodWave[i] = ((bb[i] - carrierDc) / denom) * mod.messageScalePeak;
            }
          } else {
            const sbScale = amCfg.scheme === 'ssb-sc' || amCfg.scheme === 'vsb' ? 0.5 : 1.0;
            const denom = Math.max(1e-6, acChain * sbScale);
            for (let i = 0; i < bb.length; i++) {
              demodWave[i] = (bb[i] / denom) * mod.messageScalePeak;
            }
          }
        } else {
          demodWave = bb;
        }
      } else if (modFamily === 'am') {
        const ifCarrierPhase =
          rxArchCfg.loInjection === 'high-side' ? -amCfg.carrierPhaseDeg : amCfg.carrierPhaseDeg;
        const ifAm = {
          ...effAmCfg,
          carrierFrequency: ifCarrier,
          carrierPhaseDeg: ifCarrierPhase,
          carrierAmplitude: amCfg.carrierAmplitude * Math.max(1e-6, activeChainGain),
        };
        const frameEffFreq = computeEffectiveMessageFreqHz(wave, scanFs, Math.max(20, h * 2));
        demodWave = demodulateAmByMethod(rx.afterIfAgc, scanFs, ifAm, videoBw, frameEffFreq, mod.messageScalePeak, {
          rxCarrierGain: chGain,
        }).recovered;
      } else {
        const ifAng = {
          ...angleCfg,
          carrierFrequency: ifCarrier,
          carrierPhaseDeg:
            rxArchCfg.loInjection === 'high-side' ? -angleCfg.carrierPhaseDeg : angleCfg.carrierPhaseDeg,
        };
        const angScale = rxArchCfg.loInjection === 'high-side' ? -mod.messageScalePeak : mod.messageScalePeak;
        demodWave = demodulateAngle(rx.afterIfAgc, scanFs, ifAng, videoBw, angScale).recovered;
      }

      const reconWave = applyFreqFilter(demodWave, scanFs, { type: 'lowpass', fHigh: bbCut, transitionHz: bbTrans });
      const preLum = waveformToRasterLuminance(preWave, nPx, VIDEO_OSR);
      const demodLum = waveformToRasterLuminance(demodWave, nPx, VIDEO_OSR);
      const reconLum = waveformToRasterLuminance(reconWave, nPx, VIDEO_OSR);
      const { mse, psnrDb } = computeFramePsnr(frame.luminance, reconLum);

      return {
        frameIndex: idx,
        timestamp: frame.timestamp,
        width: w,
        height: h,
        origRgba: frame.rgbaOriginal,
        extractedLumRgba: reconstructFrameFromLuminance(frame.luminance, w, h),
        preFilterRgba: reconstructFrameFromLuminance(preLum, w, h),
        txRfRgba: renderSignalAsRasterRgba(modImpaired, w, h),
        chRfRgba: renderSignalAsRasterRgba(ch.output, w, h),
        rxIfRgba: renderSignalAsRasterRgba(rx.afterIfAgc, w, h),
        demodRgba: reconstructFrameFromLuminance(demodLum, w, h),
        reconRgba: reconstructFrameFromLuminance(reconLum, w, h),
        psnrDb,
        mse,
      };
    },
    [videoMedia, modFamily, amCfg, effAmCfg, angleCfg, channelCfg, channelCfgNoLo, fc, rxArchCfg, idealConditions]
  );

  // Immediate active frame stage previews (updates synchronously on every slider/frame change!)
  const activeFrameStages = useMemo(
    () => processSingleVideoFrame(selectedVideoFrameIdx),
    [processSingleVideoFrame, selectedVideoFrameIdx]
  );

  // Automatically process all video frames & video audio track through the complete End-to-End chain
  useEffect(() => {
    if (!videoMedia || videoMedia.frames.length === 0) {
      setReconstructedFrames([]);
      setReconstructedVideoAudio(null);
      return;
    }

    let cancelled = false;
    const total = videoMedia.frames.length;
    setVideoProcessing(true);
    setVideoProcPct(0);

    const runAll = async () => {
      const results: ReconstructedFrameEntry[] = [];
      for (let i = 0; i < total; i++) {
        if (cancelled) return;
        const st = processSingleVideoFrame(i);
        if (st) {
          results.push({ rgba: st.reconRgba, psnrDb: st.psnrDb, mse: st.mse });
        }
        setVideoProcPct(Math.round(((i + 1) / total) * 100));
        if (i % 3 === 0) await new Promise((r) => setTimeout(r, 0));
      }

      let recAudio: Float64Array | null = null;
      if (!cancelled && videoMedia.audioTrack && videoMedia.audioTrack.samples.length > 0) {
        const aFs = videoMedia.audioTrack.workingSampleRate;
        const aSamples = videoMedia.audioTrack.samples;
        const aBw = Math.max(100, computeSignalMetrics(aSamples, aFs).bandwidth99);
        const aEffFreq = computeEffectiveMessageFreqHz(aSamples, aFs, 250);
        const effCfg = idealConditions
          ? computeIdealSystemConfigs({
              activeSignal: { sampleRate: aFs, estimatedBandwidth: aBw, fundamentalFreq: aEffFreq, sourceKind: 'audio' },
              modFamily,
              amCfg,
              angleCfg,
              channelCfg,
              rxArchCfg,
            })
          : { amCfg, angleCfg, channelCfg, rxArchCfg };
        const eAm = {
          ...effCfg.amCfg,
          pilotInserted: effCfg.amCfg.scheme !== 'am' && effCfg.amCfg.demodMethod === 'pilot',
          iqGainErrPct: channelCfg.txIqGainErrPct ?? 0,
          iqPhaseErrDeg: channelCfg.txIqPhaseErrDeg ?? 0,
        };
        const eAng = effCfg.angleCfg;
        const eRx = effCfg.rxArchCfg;
        const eFc = modFamily === 'am' ? eAm.carrierFrequency : eAng.carrierFrequency;
        const aZeroIfPhase =
          idealConditions && eRx.architecture === 'direct-conversion'
            ? modFamily === 'am'
              ? eAm.carrierPhaseDeg
              : eAng.carrierPhaseDeg
            : 0;

        const aPre = applyFreqFilter(aSamples, aFs, {
          type: 'lowpass',
          fHigh: Math.min(aFs * 0.45, Math.max(40, aBw * 1.4)),
          transitionHz: 15,
        });
        const aMod =
          modFamily === 'am'
            ? modulateAm(aPre, aFs, eAm, aBw)
            : modulateAngle(aPre, aFs, eAng, aBw);
        const aModImpaired = applyTxImpairments(aMod.modulated, aFs, channelCfg, {
          carrierHz: eFc,
          carrierAmplitude: modFamily === 'am' ? eAm.carrierAmplitude : eAng.carrierAmplitude,
          carrierPhaseDeg: modFamily === 'am' ? eAm.carrierPhaseDeg : eAng.carrierPhaseDeg,
        });
        const aCh = applyChannelAndNoise(aModImpaired, aFs, channelCfgNoLo);
        const lnaGainDb = eRx.friisStages[1]?.gainDb ?? 15;
        const aRxImpair = idealConditions
          ? { cfoHz: 0, phaseOffsetDeg: 0, loPhaseNoiseStdRad: 0, filterMismatchRatio: 1, seed: channelCfg.noiseSeed }
          : {
              cfoHz: channelCfg.rxCfoHz ?? 0,
              phaseOffsetDeg: channelCfg.rxPhaseOffsetDeg ?? 0,
              loPhaseNoiseStdRad: channelCfg.loPhaseNoiseStdRad ?? 0,
              filterMismatchRatio: channelCfg.filterMismatchRatio ?? 1,
              seed: channelCfg.noiseSeed,
            };
        const aRx = runRxFrontEnd(
          aCh.output,
          aFs,
          eFc,
          eRx,
          lnaGainDb,
          { loPhaseDeg: aZeroIfPhase },
          aRxImpair
        );
        const lnaLin = Math.pow(10, lnaGainDb / 20);
        const preChGain = lnaLin * aRx.agcGainLinear;
        const chGain = eRx.agcEnabled ? 1.0 : aCh.voltageGainLinear;
        const activeChainGain = eRx.agcEnabled ? preChGain * aCh.voltageGainLinear : preChGain;

        let aDemod: Float64Array;
        if (channelCfg.outage) {
          aDemod = new Float64Array(aSamples.length);
        } else if (eRx.architecture === 'direct-conversion') {
          const bb = applyFreqFilter(aRx.afterIfAgc, aFs, {
            type: 'lowpass',
            fHigh: Math.min(aFs * 0.45, Math.max(30, aBw * 1.4)),
            transitionHz: 20,
          });
          if (modFamily === 'am') {
            const acChain = Math.max(1e-6, eAm.carrierAmplitude * activeChainGain);
            aDemod = new Float64Array(bb.length);
            if (eAm.scheme === 'am') {
              const carrierDc = eAm.carrierAmplitude * activeChainGain * chGain;
              const denom = Math.max(1e-6, acChain * eAm.modulationIndex);
              for (let i = 0; i < bb.length; i++) aDemod[i] = ((bb[i] - carrierDc) / denom) * aMod.messageScalePeak;
            } else {
              const sbScale = eAm.scheme === 'ssb-sc' || eAm.scheme === 'vsb' ? 0.5 : 1.0;
              const denom = Math.max(1e-6, acChain * sbScale);
              for (let i = 0; i < bb.length; i++) aDemod[i] = (bb[i] / denom) * aMod.messageScalePeak;
            }
          } else {
            aDemod = bb;
          }
        } else if (modFamily === 'am') {
          const ifAmCfg = {
            ...eAm,
            carrierFrequency: aRx.ifFreqHz,
            carrierPhaseDeg: eRx.loInjection === 'high-side' ? -eAm.carrierPhaseDeg : eAm.carrierPhaseDeg,
            carrierAmplitude: eAm.carrierAmplitude * Math.max(1e-6, activeChainGain),
          };
          aDemod = demodulateAmByMethod(aRx.afterIfAgc, aFs, ifAmCfg, aBw, aEffFreq, aMod.messageScalePeak, {
            rxCarrierGain: chGain,
          }).recovered;
        } else {
          const ifAngCfg = {
            ...eAng,
            carrierFrequency: aRx.ifFreqHz,
            carrierPhaseDeg:
              eRx.loInjection === 'high-side' ? -eAng.carrierPhaseDeg : eAng.carrierPhaseDeg,
          };
          const angScale = eRx.loInjection === 'high-side' ? -aMod.messageScalePeak : aMod.messageScalePeak;
          aDemod = demodulateAngle(aRx.afterIfAgc, aFs, ifAngCfg, aBw, angScale).recovered;
        }
        recAudio = applyFreqFilter(aDemod, aFs, {
          type: 'lowpass',
          fHigh: Math.min(aFs * 0.45, Math.max(30, aBw * 1.4)),
          transitionHz: 15,
        });
      }

      if (!cancelled) {
        setReconstructedFrames(results);
        setReconstructedVideoAudio(recAudio);
        setVideoProcessing(false);
      }
    };

    runAll();
    return () => {
      cancelled = true;
    };
  }, [videoMedia, processSingleVideoFrame, modFamily, amCfg, angleCfg, channelCfg, channelCfgNoLo, rxArchCfg, fc, idealConditions]);

  // Live Cascade Animation Timer
  useEffect(() => {
    if (!isAnimating) return;
    const id = window.setInterval(() => {
      setActiveStageIdx((prev) => {
        const next = (prev + 1) % chain.blocks.length;
        setSelectedProbeIdx(next);
        return next;
      });
    }, animSpeedMs);
    return () => window.clearInterval(id);
  }, [isAnimating, animSpeedMs, chain.blocks.length]);

  const selectedBlock = chain.blocks[selectedProbeIdx] ?? chain.blocks[0];
  const probeInSpec = useMemo(
    () => computeSpectrum(selectedBlock.inputSamples, fs, { window: 'hann' }),
    [selectedBlock.inputSamples, fs]
  );
  const probeOutSpec = useMemo(
    () => computeSpectrum(selectedBlock.outputSamples, fs, { window: 'hann' }),
    [selectedBlock.outputSamples, fs]
  );

  // Spectra for the 5-stage synchronized comparison
  const fiveStageData = useMemo(() => {
    const items = [
      {
        id: 'cmp-1-orig',
        title: '1. Original Input m(t)',
        subtitle: 'Information Source',
        samples: chain.sourceOut,
        color: signalColor('message', theme),
        isPassband: false,
        carrierHz: 0,
        monitorSamples: chain.sourceOut,
      },
      {
        id: 'cmp-2-tx',
        title: '2. Intermediate Transmitted s(t)',
        subtitle: `Modulated RF (${fc} Hz)`,
        samples: chain.txModulated,
        color: signalColor('modulated', theme),
        isPassband: true,
        carrierHz: fc,
        monitorSamples: chain.txMonitor,
      },
      {
        id: 'cmp-3-rx',
        title: '3. Received Signal r(t)',
        subtitle: 'Channel Impaired Output',
        samples: chain.chOut.output,
        color: signalColor('channel', theme),
        isPassband: true,
        carrierHz: fc,
        monitorSamples: chain.chMonitor,
      },
      {
        id: 'cmp-4-demod',
        title: '4. Demodulated Signal',
        subtitle: 'Detector Raw Baseband',
        samples: chain.demodRaw,
        color: signalColor('envelope', theme),
        isPassband: false,
        carrierHz: 0,
        monitorSamples: chain.demodRaw,
      },
      {
        id: 'cmp-5-recon',
        title: '5. Final Reconstructed Output m̂(t)',
        subtitle: `Post-LPF · ρ = ${chain.fidelity.correlation.toFixed(3)}`,
        samples: chain.reconOut,
        color: signalColor('recovered', theme),
        isPassband: false,
        carrierHz: 0,
        monitorSamples: chain.reconOut,
      },
    ];
    return items.map((item) => ({
      ...item,
      spectrum: computeSpectrum(item.samples, fs, { window: 'hann' }),
    }));
  }, [chain, fc, fs]);

  const blockVideoPreviewMap = useMemo(() => {
    if (!activeFrameStages) return {};
    const fNum = activeFrameStages.frameIndex + 1;
    const w = activeFrameStages.width;
    const h = activeFrameStages.height;
    return {
      source: { title: `Frame #${fNum} Original`, caption: 'Source RGBA frame', rgba: activeFrameStages.origRgba, width: w, height: h },
      preprocess: { title: `Frame #${fNum} Preprocessed`, caption: 'Baseband LPF luminance', rgba: activeFrameStages.preFilterRgba, width: w, height: h },
      tx: { title: `Frame #${fNum} TX RF Raster`, caption: `Modulated RF (${fc} Hz)`, rgba: activeFrameStages.txRfRgba, width: w, height: h },
      channel: { title: `Frame #${fNum} Channel Raster`, caption: 'Impaired RF signal raster', rgba: activeFrameStages.chRfRgba, width: w, height: h },
      rx: { title: `Frame #${fNum} RX IF Raster`, caption: 'Preselector + Mixer + AGC', rgba: activeFrameStages.rxIfRgba, width: w, height: h },
      demod: { title: `Frame #${fNum} Demodulated`, caption: 'Raw detected luminance', rgba: activeFrameStages.demodRgba, width: w, height: h },
      recon: { title: `Frame #${fNum} Reconstructed`, caption: 'Post-LPF luminance', rgba: activeFrameStages.reconRgba, width: w, height: h, psnrDb: activeFrameStages.psnrDb },
      dest: {
        title: `Frame #${fNum} Original`,
        caption: 'Source reference',
        rgba: activeFrameStages.origRgba,
        width: w,
        height: h,
        psnrDb: activeFrameStages.psnrDb,
        secondaryTitle: `Reconstructed (${activeFrameStages.psnrDb.toFixed(1)} dB)`,
        secondaryCaption: 'End-to-end recovered frame',
        secondaryRgba: activeFrameStages.reconRgba,
      },
    } as Record<string, React.ComponentProps<typeof StageOutputCard>['videoPreview']>;
  }, [activeFrameStages, fc]);

  return (
    <div className="space-y-5">
      {/* System-Level Quick Controls & Animation Transport */}
      <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display font-bold text-base text-slate-900">
              End-to-End Communication System Simulator
            </h2>
            <p className="text-xs text-slate-500">
              Live cascaded execution of <span className="font-semibold text-slate-700">{activeSignal.label}</span> using shared TX, Channel, and RX models.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={handleAutoFit}
              className="px-2.5 py-1.5 rounded border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 whitespace-nowrap"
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
            <button
              type="button"
              onClick={() => {
                setIsAnimating(false);
                setActiveStageIdx(0);
                setSelectedProbeIdx(0);
              }}
              title="Restart Sequence"
              className="p-2 rounded border border-slate-200 hover:bg-slate-100 text-slate-700"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setIsAnimating(false);
                const prev = (activeStageIdx - 1 + chain.blocks.length) % chain.blocks.length;
                setActiveStageIdx(prev);
                setSelectedProbeIdx(prev);
              }}
              title="Previous Stage"
              className="p-2 rounded border border-slate-200 hover:bg-slate-100 text-slate-700"
            >
              <SkipBack className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setIsAnimating((a) => !a)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                isAnimating
                  ? 'bg-amber-600 text-white hover:bg-amber-700'
                  : 'bg-blue-600 text-white hover:bg-blue-700'
              }`}
            >
              {isAnimating ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {isAnimating ? 'Pause Flow' : 'Animate Flow'}
            </button>
            <button
              type="button"
              onClick={() => {
                setIsAnimating(false);
                const next = (activeStageIdx + 1) % chain.blocks.length;
                setActiveStageIdx(next);
                setSelectedProbeIdx(next);
              }}
              title="Step Next Stage"
              className="p-2 rounded border border-slate-200 hover:bg-slate-100 text-slate-700"
            >
              <SkipForward className="w-3.5 h-3.5" />
            </button>
            <select
              value={animSpeedMs}
              onChange={(e) => setAnimSpeedMs(parseInt(e.target.value, 10))}
              className="px-2 py-1.5 text-xs border border-slate-200 rounded bg-white"
            >
              <option value={1500}>0.5× Speed</option>
              <option value={950}>1.0× Speed</option>
              <option value={450}>2.0× Speed</option>
            </select>
          </div>
        </div>

        {/* Live System-Level Experiment Controls */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 pt-2 border-t border-slate-100">
          <div>
            <label className="block text-[11px] font-medium text-slate-600 mb-1">Modulation Scheme</label>
            <select
              value={modFamily === 'am' ? amCfg.scheme : angleCfg.scheme}
              onChange={(e) => {
                const v = e.target.value;
                if (v === 'fm' || v === 'pm') {
                  setModFamily('angle');
                  setAngleCfg((p) => ({ ...p, scheme: v as AngleScheme }));
                } else {
                  setModFamily('am');
                  setAmCfg((p) => ({
                    ...p,
                    scheme: v as AmScheme,
                    demodMethod: v === 'am' ? 'envelope' : 'coherent',
                  }));
                }
              }}
              className="w-full px-2 py-1.5 text-xs border border-slate-300 rounded bg-white"
            >
              <option value="am">AM (DSB-LC)</option>
              <option value="dsb-sc">DSB-SC</option>
              <option value="ssb-sc">SSB-SC</option>
              <option value="vsb">VSB</option>
              <option value="fm">FM (Frequency Mod)</option>
              <option value="pm">PM (Phase Mod)</option>
            </select>
          </div>

          <div>
            <label className="block text-[11px] font-medium text-slate-600 mb-1">Receiver Architecture</label>
            <select
              value={rxArchCfg.architecture}
              onChange={(e) => setRxArchCfg((p) => ({ ...p, architecture: e.target.value as RxArchitectureType }))}
              className="w-full px-2 py-1.5 text-xs border border-slate-300 rounded bg-white"
            >
              <option value="superheterodyne">Superheterodyne RX</option>
              <option value="direct-conversion">Direct-Conversion RX</option>
            </select>
          </div>

          <div>
            <label className="block text-[11px] font-medium text-slate-600 mb-1">Demodulator</label>
            {modFamily === 'am' ? (
              <select
                value={amCfg.demodMethod}
                onChange={(e) => setAmCfg((p) => ({ ...p, demodMethod: e.target.value as AmDemodMethod }))}
                className="w-full px-2 py-1.5 text-xs border border-slate-300 rounded bg-white"
              >
                <option value="envelope">Envelope Detector (Diode+RC)</option>
                <option value="coherent">Coherent Detector</option>
                <option value="costas">Costas Loop Recovery</option>
                <option value="squaring">Squaring Loop Recovery</option>
                <option value="pilot">Pilot-Tone Recovery</option>
              </select>
            ) : (
              <select
                value={angleCfg.demodMethod}
                onChange={(e) => setAngleCfg((p) => ({ ...p, demodMethod: e.target.value as AngleDemodMethod }))}
                className="w-full px-2 py-1.5 text-xs border border-slate-300 rounded bg-white"
              >
                <option value="math-diff">Analytic Discriminator</option>
                <option value="limiter-disc">Limiter-Discriminator</option>
                <option value="quadrature">Quadrature Detector</option>
                <option value="pll">PLL Demodulator</option>
              </select>
            )}
          </div>

          <div>
            <ParameterSlider
              label="AWGN SNR"
              value={channelCfg.awgnEnabled ? channelCfg.awgnSnrDb : 45}
              min={0}
              max={45}
              step={1}
              unit="dB"
              onChange={(v) => setChannelCfg((p) => ({ ...p, awgnEnabled: v < 45, awgnSnrDb: v }))}
            />
          </div>

          <div>
            <ParameterSlider
              label="Channel Attenuation"
              value={channelCfg.attenuationDb}
              min={0}
              max={40}
              step={1}
              unit="dB"
              onChange={(v) => setChannelCfg((p) => ({ ...p, attenuationDb: v }))}
            />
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

        {idealArchNotes.length > 0 && (
          <div className="bg-amber-50 border border-amber-200 rounded-md px-3 py-2 text-xs text-amber-900">
            {idealArchNotes[0]}
          </div>
        )}
      </div>

      {/* Live Cascaded Expandable Block Diagram + Synchronized Probe View */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <StickyControlPanel className="lg:col-span-5 space-y-2">
          {chain.blocks.map((blk, idx) => {
            const isActiveAnim = activeStageIdx === idx;
            const isSelected = selectedProbeIdx === idx;
            const isExpanded = !!expandedBlocks[blk.id];
            return (
              <div key={blk.id} className="space-y-1">
                <div
                  className={`rounded-lg border transition-all ${
                    isSelected
                      ? 'border-blue-600 bg-blue-50/60 ring-1 ring-blue-500/30'
                      : isActiveAnim
                        ? 'border-amber-500 bg-amber-50/40'
                        : 'border-slate-200 bg-white hover:border-slate-300'
                  }`}
                >
                  <div className="flex items-center justify-between px-3 py-2.5 gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedProbeIdx(idx);
                        setActiveStageIdx(idx);
                      }}
                      className="flex-1 text-left min-w-0"
                    >
                      <div className="flex items-center gap-2">
                        <span className="font-display font-semibold text-xs text-slate-900 truncate">
                          {blk.title}
                        </span>
                        {isAnimating && isActiveAnim && (
                          <span className="text-[10px] font-mono font-semibold text-amber-700">
                            ● ACTIVE
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-slate-500 truncate mt-0.5">{blk.subtitle}</div>
                    </button>

                    <div className="text-right shrink-0 font-mono text-[11px] text-slate-700">
                      <div>{blk.metrics.power.toFixed(3)} W</div>
                      <div className="text-[10px] text-slate-500">{blk.metrics.extraLabel}</div>
                    </div>

                    <button
                      type="button"
                      onClick={() =>
                        setExpandedBlocks((p) => ({ ...p, [blk.id]: !p[blk.id] }))
                      }
                      title="Expand internal blocks"
                      className="p-1 text-slate-400 hover:text-slate-800 rounded"
                    >
                      {isExpanded ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
                    </button>
                  </div>

                  {blk.limitationWarning && (
                    <div className="mx-3 mb-2.5 px-2.5 py-1.5 bg-amber-50 border border-amber-200 rounded text-[11px] text-amber-900">
                      ▲ {blk.limitationWarning}
                    </div>
                  )}

                  {isExpanded && (
                    <div className="px-3 pb-3 pt-1.5 border-t border-slate-100 space-y-2">
                      <div className="grid grid-cols-2 gap-1.5">
                        {blk.subBlocks.map((sb, sIdx) => (
                          <div key={sIdx} className="bg-slate-50 border border-slate-200/70 rounded px-2 py-1.5">
                            <div className="text-[10px] font-semibold text-slate-800 truncate">{sb.name}</div>
                            <div className="text-[10px] text-slate-500 truncate">{sb.detail}</div>
                            <div className="font-mono text-[10px] text-blue-700 font-medium mt-0.5 truncate">
                              {sb.value}
                            </div>
                          </div>
                        ))}
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5 pt-1">
                        {(!blk.isPassband || blk.carrierFreqHz <= 4000) ? (
                          <StageAudioButton
                            stageId={`blk-audio-${blk.id}`}
                            label={blk.isPassband ? `Play RF (${blk.carrierFreqHz} Hz)` : 'Play Stage Audio'}
                            samples={blk.outputSamples}
                            sampleRate={fs}
                            referencePeak={chain.refPeak}
                          />
                        ) : (
                          <StageAudioButton
                            stageId={`blk-rf-blocked-${blk.id}`}
                            label=""
                            samples={blk.outputSamples}
                            sampleRate={fs}
                            disabledReason={`RF (${blk.carrierFreqHz} Hz) Non-audible`}
                          />
                        )}
                        {blk.monitorSamples && (
                          <StageAudioButton
                            stageId={`blk-mon-${blk.id}`}
                            label={blk.monitorLabel ?? 'Play Baseband Monitor'}
                            samples={blk.monitorSamples}
                            sampleRate={fs}
                            referencePeak={chain.refPeak}
                            variant="primary"
                          />
                        )}
                      </div>
                    </div>
                  )}
                </div>

                {idx < chain.blocks.length - 1 && (
                  <div className="flex justify-center">
                    <div
                      className={`text-xs font-mono leading-none ${
                        isAnimating && activeStageIdx === idx ? 'text-amber-600 font-bold' : 'text-slate-300'
                      }`}
                    >
                      ↓
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </StickyControlPanel>

        {/* Right: Active Block Signal Probe + End-to-End Fidelity */}
        <div className="lg:col-span-7 space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <MetricTile
              label="Channel Pre-SNR"
              value={Number.isFinite(chain.chOut.measuredSnrDb) ? chain.chOut.measuredSnrDb.toFixed(1) : '∞'}
              unit="dB"
            />
            <MetricTile
              label="Final Output SNR"
              value={chain.fidelity.measuredSnrDb.toFixed(1)}
              unit="dB"
              tone={chain.fidelity.correlation > 0.9 ? 'nominal' : 'warning'}
            />
            <MetricTile
              label="Correlation (ρ)"
              value={chain.fidelity.correlation.toFixed(4)}
              tone={chain.fidelity.correlation > 0.9 ? 'nominal' : chain.fidelity.correlation > 0.5 ? 'warning' : 'critical'}
            />
            <MetricTile label="Reconstruction RMSE" value={chain.fidelity.rmse.toFixed(4)} unit="V" />
          </div>

          <SignalPlot
            title={`Stage Probe: ${selectedBlock.title} — Input vs. Output Waveform`}
            stageLabel={selectedBlock.subtitle}
            traces={[
              { id: 'pin', label: 'Block Input', data: selectedBlock.inputSamples, color: signalColor('carrier', theme), dashed: true },
              { id: 'pout', label: 'Block Output', data: selectedBlock.outputSamples, color: signalColor('recovered', theme), lineWidth: 1.8 },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={215}
          />

          <SignalPlot
            title={`Stage Probe Spectrum: ${selectedBlock.title}`}
            stageLabel="Input Spectrum vs Output Spectrum"
            traces={[
              { id: 'sin', label: '|Input(f)|', data: probeInSpec.magnitude, color: signalColor('message', theme), dashed: true },
              { id: 'sout', label: '|Output(f)|', data: probeOutSpec.magnitude, color: signalColor('recovered', theme) },
            ]}
            xValues={probeOutSpec.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="Magnitude"
            yUnit="V"
            height={200}
          />

          <SignalPlot
            title="End-to-End Fidelity: Original Input Message vs. Final Reconstructed Output"
            stageLabel={`ρ = ${chain.fidelity.correlation.toFixed(4)} · NRMSE = ${chain.fidelity.nrmsePct.toFixed(1)}%`}
            traces={[
              { id: 'e2eOrig', label: 'Original Input m(t)', data: chain.sourceOut, color: signalColor('message', theme), dashed: true },
              { id: 'e2eRec', label: 'Final Reconstructed m̂(t)', data: chain.reconOut, color: signalColor('recovered', theme), lineWidth: 2 },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={220}
          />
        </div>
      </div>

      {/* Dedicated Synchronized 5-Stage Multimodal Comparison Panel */}
      <CollapsibleSection
        title="Synchronized 5-Stage Multimodal Comparison"
        subtitle="Original Input · Transmitted Signal · Received Signal · Demodulated Signal · Final Reconstructed Output"
        action={
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1 bg-slate-100 p-0.5 rounded text-[11px]">
              {(['both', 'time', 'freq'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setComparisonViewMode(m)}
                  className={`px-2 py-0.5 rounded ${
                    comparisonViewMode === m ? 'bg-white text-slate-900 shadow-sm font-medium' : 'text-slate-600'
                  }`}
                >
                  {m === 'both' ? 'Wave + Spec' : m === 'time' ? 'Waveforms' : 'Spectra'}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() =>
                audioMonitor.playSequence(
                  fiveStageData.map((s) => ({
                    id: s.id,
                    samples: s.monitorSamples,
                    sampleRate: fs,
                    referencePeak: chain.refPeak,
                  }))
                )
              }
              className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium bg-slate-900 text-white rounded hover:bg-slate-800 whitespace-nowrap"
            >
              <Volume2 className="w-3.5 h-3.5" /> Play 5-Stage Sequence (1 → 5)
            </button>
          </div>
        }
      >
        <div className="space-y-3">
          {/* Audition buttons row for all 5 stages */}
          <div className="flex flex-wrap items-center gap-2 pb-2 border-b border-slate-100">
            {fiveStageData.map((st) => (
              <div key={st.id} className="flex items-center gap-1">
                {st.isPassband && st.carrierHz > 4000 ? (
                  <StageAudioButton
                    stageId={`${st.id}-mon`}
                    label={`${st.title.split(' ')[0]} Monitor`}
                    samples={st.monitorSamples}
                    sampleRate={fs}
                    referencePeak={chain.refPeak}
                  />
                ) : (
                  <StageAudioButton
                    stageId={st.id}
                    label={st.isPassband ? `${st.title.split(' ')[0]} Monitor` : st.title.replace(/ \(.*\)/, '')}
                    samples={st.monitorSamples}
                    sampleRate={fs}
                    referencePeak={chain.refPeak}
                    variant={st.id === 'cmp-5-recon' ? 'primary' : 'secondary'}
                  />
                )}
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-3">
            {fiveStageData.map((item) => (
              <div key={item.id} className="space-y-2">
                {(comparisonViewMode === 'both' || comparisonViewMode === 'time') && (
                  <SignalPlot
                    title={item.title}
                    stageLabel={item.subtitle}
                    traces={[{ id: `${item.id}-t`, label: item.title, data: item.samples, color: signalColor(FIVE_STAGE_ROLE[item.id] ?? 'message', theme) }]}
                    sampleRate={fs}
                    xLabel="t"
                    xUnit="s"
                    yLabel="V"
                    yUnit="V"
                    height={150}
                  />
                )}
                {(comparisonViewMode === 'both' || comparisonViewMode === 'freq') && (
                  <SignalPlot
                    title={`${item.title.split(' ')[0]} Spectrum`}
                    stageLabel={`Δf = ${item.spectrum.df.toFixed(1)} Hz`}
                    traces={[{ id: `${item.id}-f`, label: '|X(f)|', data: item.spectrum.magnitude, color: signalColor('spectrum', theme) }]}
                    xValues={item.spectrum.frequencies}
                    xLabel="f"
                    xUnit="Hz"
                    yLabel="|X|"
                    yUnit="V"
                    height={140}
                  />
                )}
              </div>
            ))}
          </div>
        </div>
      </CollapsibleSection>

      {/* Synchronized End-to-End Video Processing & Reconstruction */}
      {videoMedia && videoMedia.frames.length > 0 && activeFrameStages && (
        <CollapsibleSection
          title="Synchronized End-to-End Video Processing & Stage Reconstruction"
          subtitle={`${videoMedia.fileName} · ${videoMedia.frames.length} Frames (${videoMedia.procWidth}×${videoMedia.procHeight} Raster)${
            videoProcessing ? ` · Updating All Frames (${videoProcPct}%)` : ' · All Frames Ready'
          }`}
        >
          <div className="space-y-4">
            <ReconstructedVideoPlayer
              videoMedia={videoMedia}
              reconstructedFrames={reconstructedFrames}
              activeFrameIndex={activeFrameStages.frameIndex}
              onSelectFrame={setSelectedVideoFrameIdx}
              processing={videoProcessing}
              processingPct={videoProcPct}
              processedAudio={reconstructedVideoAudio}
              processedAudioSampleRate={videoMedia.audioTrack?.workingSampleRate}
              stageLabel={`End-to-End (${modFamily === 'am' ? amCfg.scheme.toUpperCase() : angleCfg.scheme.toUpperCase()} · ${rxArchCfg.architecture})`}
            />

            {/* Complete 8-Stage Visual Chain for Current Frame */}
            <div className="space-y-2">
              <div className="text-xs font-semibold text-slate-800">
                All 8 Intermediate Video Processing & Raster Representations (Frame #{activeFrameStages.frameIndex + 1})
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                <StageVideoPreview
                  title="1. Original Frame"
                  caption="Extracted RGBA video frame"
                  rgba={activeFrameStages.origRgba}
                  width={activeFrameStages.width}
                  height={activeFrameStages.height}
                />
                <StageVideoPreview
                  title="2. Extracted Luminance"
                  caption="BT.601 Y scanline stream"
                  rgba={activeFrameStages.extractedLumRgba}
                  width={activeFrameStages.width}
                  height={activeFrameStages.height}
                />
                <StageVideoPreview
                  title="3. Preprocessed (LPF)"
                  caption="Bandlimited raster luminance"
                  rgba={activeFrameStages.preFilterRgba}
                  width={activeFrameStages.width}
                  height={activeFrameStages.height}
                />
                <StageVideoPreview
                  title="4. Transmitted RF Raster"
                  caption={`Modulated RF (${fc} Hz) carrier`}
                  rgba={activeFrameStages.txRfRgba}
                  width={activeFrameStages.width}
                  height={activeFrameStages.height}
                />
                <StageVideoPreview
                  title="5. Channel Impaired Raster"
                  caption="After noise, fading & distortion"
                  rgba={activeFrameStages.chRfRgba}
                  width={activeFrameStages.width}
                  height={activeFrameStages.height}
                />
                <StageVideoPreview
                  title="6. Received IF / Zero-IF"
                  caption="After RX Preselector, Mixer & AGC"
                  rgba={activeFrameStages.rxIfRgba}
                  width={activeFrameStages.width}
                  height={activeFrameStages.height}
                />
                <StageVideoPreview
                  title="7. Demodulated Frame"
                  caption="Raw detector luminance"
                  rgba={activeFrameStages.demodRgba}
                  width={activeFrameStages.width}
                  height={activeFrameStages.height}
                />
                <StageVideoPreview
                  title="8. Final Reconstructed"
                  caption="Post-LPF recovered frame"
                  rgba={activeFrameStages.reconRgba}
                  width={activeFrameStages.width}
                  height={activeFrameStages.height}
                  psnrDb={activeFrameStages.psnrDb}
                />
              </div>
            </div>
          </div>
        </CollapsibleSection>
      )}

      {/* Persistent Immediate Stage-by-Stage Output Monitor for All 8 Cascaded Blocks */}
      <CollapsibleSection
        title="Persistent Stage-by-Stage Multimodal Output Monitor (All 8 Cascaded Blocks)"
        subtitle="Live Waveforms, Frequency Spectra, Numerical Metrics, Audio & Video Previews Updated Automatically"
      >
        <div className="space-y-3">
          {chain.blocks.map((blk) => (
            <StageOutputCard
              key={blk.id}
              stageId={`e2e-persist-${blk.id}`}
              title={blk.title}
              subtitle={blk.subtitle}
              samples={blk.outputSamples}
              sampleRate={fs}
              traceColor={signalColor(BLOCK_TRACE_ROLE[blk.id] ?? 'message', theme)}
              referencePeak={chain.refPeak}
              isPassband={blk.isPassband}
              carrierFreqHz={blk.carrierFreqHz}
              monitorSamples={blk.monitorSamples}
              monitorLabel={blk.monitorLabel}
              extraMetric={blk.metrics.extraLabel}
              videoPreview={blockVideoPreviewMap[blk.id]}
              defaultExpanded={blk.id === 'source' || blk.id === 'tx' || blk.id === 'channel' || blk.id === 'dest'}
            />
          ))}
        </div>
      </CollapsibleSection>
    </div>
  );
};
