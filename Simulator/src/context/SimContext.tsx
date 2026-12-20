import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActiveModulationFamily,
  ActiveSignal,
  AmConfig,
  AngleConfig,
  AudioMediaData,
  ChannelConfig,
  LabId,
  RxArchConfig,
  SignalConfig,
  SystemPreset,
  VideoMediaData,
} from '../types/sim';
import { computeEffectiveMessageFreqHz } from '../dsp/amModulation';
import {
  buildIdealChannelConfig,
  cloneChannelConfig,
  computeIdealSystemConfigs,
  computeRealisticChannelConfig,
  computeRealisticFmChannelConfig,
  computeRealisticPmChannelConfig,
  isChannelIdeal,
} from '../dsp/idealConditions';
import { computeSignalMetrics, generateSignalSamples } from '../dsp/signalGen';
import {
  rasterLuminanceToWaveform,
  VIDEO_OSR,
  VIDEO_PIXEL_RATE_HZ,
  VIDEO_WAVEFORM_SAMPLE_RATE,
} from '../dsp/videoProcessor';

export const DEFAULT_SIGNAL_CONFIG: SignalConfig = {
  sourceKind: 'generated',
  waveform: 'sine',
  amplitude: 1.0,
  frequency: 50,
  phaseDeg: 0,
  dcOffset: 0,
  dutyCycle: 0.5,
  pulseWidth: 0.025,
  pulseCenter: 0.06,
  duration: 0.12,
  sampleRate: 16000,
  arbitraryMode: 'formula',
  arbitraryFormula: 'A * (sin(2*pi*f*t) + 0.5*cos(2*pi*3*f*t))',
  arbitraryPoints: [0, 0.35, 0.75, 1, 0.85, 0.4, 0, -0.45, -0.85, -1, -0.7, -0.3, 0, 0.25, 0.5, 0.2, 0],
  arbitrarySamplesText: '0, 0.5, 0.9, 1, 0.8, 0.3, -0.2, -0.7, -1, -0.8, -0.3, 0',
  isPeriodic: true,
};

export const DEFAULT_AM_CONFIG: AmConfig = {
  scheme: 'am',
  ssbMethod: 'phasing',
  sideband: 'usb',
  demodMethod: 'envelope',
  carrierAmplitude: 1.0,
  carrierFrequency: 1200,
  carrierPhaseDeg: 0,
  modulationIndex: 0.75,
  envR: 2500,
  envC: 1.0e-6,
  diodeDrop: 0.0,
  rxPhaseErrorDeg: 0,
  rxFreqOffsetHz: 0,
  vsbVestigeHz: 80,
  pllLoopGain: 1.0,
  pllDamping: 0.707,
  pilotLevel: 0.15,
};

export const DEFAULT_ANGLE_CONFIG: AngleConfig = {
  scheme: 'fm',
  fmGenMethod: 'direct-vco',
  demodMethod: 'math-diff',
  carrierAmplitude: 1.0,
  carrierFrequency: 1500,
  carrierPhaseDeg: 0,
  freqDeviationHz: 200,
  phaseDeviationRad: 2.0,
  preEmphasisEnabled: false,
  preEmphasisTauUs: 750,
  pllBandwidthHz: 180,
  pllDamping: 0.707,
  armstrongMultiplier: 4,
};

export const DEFAULT_CHANNEL_CONFIG: ChannelConfig = {
  attenuationDb: 0,
  gainDb: 0,
  outage: false,
  awgnEnabled: true,
  awgnSnrDb: 22,
  thermalEnabled: false,
  thermalTempK: 290,
  thermalBandwidthHz: 4000,
  bandLimitedNoiseEnabled: false,
  bandLimitedLowHz: 800,
  bandLimitedHighHz: 2200,
  bandLimitedPowerDbw: -25,
  impulseEnabled: false,
  impulseProb: 0.004,
  impulseAmp: 1.2,
  coloredNoiseEnabled: false,
  coloredNoiseType: 'pink',
  coloredNoiseRms: 0.08,
  singleToneEnabled: false,
  singleToneFreqHz: 1200,
  singleToneAmp: 0.25,
  multiToneEnabled: false,
  multiToneFreqsHz: [950, 1450],
  multiToneAmp: 0.2,
  propagationDelayMs: 0,
  multipathEnabled: false,
  multipathTaps: [
    { id: 'tap1', gain: 0.45, delayMs: 2.5 },
    { id: 'tap2', gain: -0.25, delayMs: 5.0 },
  ],
  ltiDistortionEnabled: false,
  ltiCutoffHz: 2500,
  ltiPhaseDistortion: 0.25,
  dopplerShiftHz: 0,
  rxCfoHz: 0,
  rxPhaseOffsetDeg: 0,
  loPhaseNoiseStdRad: 0,
  filterMismatchRatio: 1.0,
  nonlinearDistortion: 0,
  clockErrorPpm: 0,
  txPaCubicCoeff: 0,
  txCarrierLeakagePct: 0,
  txFreqErrorHz: 0,
  txPhaseNoiseStdRad: 0,
  txIqGainErrPct: 0,
  txIqPhaseErrDeg: 0,
  noiseSeed: 4217,
};

export const DEFAULT_FRIIS_STAGES = [
  { id: 's1', name: 'RF Preselector Filter', gainDb: -1.5, noiseFigureDb: 1.5 },
  { id: 's2', name: 'Low-Noise Amplifier (LNA)', gainDb: 18, noiseFigureDb: 1.8 },
  { id: 's3', name: 'Downconversion Mixer', gainDb: -6.0, noiseFigureDb: 7.0 },
  { id: 's4', name: 'IF Filter + IF Amplifier', gainDb: 25, noiseFigureDb: 4.5 },
];

export const DEFAULT_RX_ARCH_CONFIG: RxArchConfig = {
  architecture: 'superheterodyne',
  ifFrequencyHz: 450,
  loInjection: 'high-side',
  rfPreselectorBwHz: 400,
  rfPreselectorQ: 20,
  ifFilterBwHz: 300,
  agcEnabled: true,
  agcTargetRms: 0.7,
  imageInterfererEnabled: false,
  imageInterfererAmp: 0.65,
  friisStages: DEFAULT_FRIIS_STAGES,
};

export const IDEAL_CHANNEL_CONFIG: ChannelConfig = buildIdealChannelConfig(DEFAULT_CHANNEL_CONFIG);

// --- Per-Panel Reset Field Lists (derived from each panel's rendered JSX controls) ---

export const SIGNAL_PANEL_FIELDS = [
  'sourceKind',
  'waveform',
  'amplitude',
  'frequency',
  'phaseDeg',
  'dcOffset',
  'dutyCycle',
  'pulseWidth',
  'pulseCenter',
  'duration',
  'sampleRate',
  'arbitraryMode',
  'arbitraryFormula',
  'arbitraryPoints',
  'arbitrarySamplesText',
  'isPeriodic',
] as const satisfies readonly (keyof SignalConfig)[];

export const AM_MODULATION_PANEL_FIELDS = [
  'scheme',
  'ssbMethod',
  'sideband',
  'vsbVestigeHz',
  'carrierFrequency',
  'carrierAmplitude',
  'carrierPhaseDeg',
  'modulationIndex',
] as const satisfies readonly (keyof AmConfig)[];

export const AM_DEMOD_PANEL_FIELDS = [
  'demodMethod',
  'envR',
  'envC',
  'diodeDrop',
  'rxPhaseErrorDeg',
  'rxFreqOffsetHz',
  'pilotLevel',
  'pllLoopGain',
  'pllDamping',
] as const satisfies readonly (keyof AmConfig)[];

export const AM_EXCLUDED_FIELDS: readonly string[] = [
  'pilotInserted', // derived in effAmCfg; no direct UI control
  'iqGainErrPct', // sourced from amImpairments; no control in AM mod/demod panels
  'iqPhaseErrDeg', // sourced from amImpairments; no control in AM mod/demod panels
];

export const ANGLE_MODULATION_PANEL_FIELDS = [
  'scheme',
  'fmGenMethod',
  'armstrongMultiplier',
  'freqDeviationHz',
  'phaseDeviationRad',
  'carrierFrequency',
  'carrierAmplitude',
  'carrierPhaseDeg',
] as const satisfies readonly (keyof AngleConfig)[];

export const ANGLE_DEMOD_PANEL_FIELDS = [
  'demodMethod',
  'pllBandwidthHz',
  'pllDamping',
  'preEmphasisEnabled',
  'preEmphasisTauUs',
] as const satisfies readonly (keyof AngleConfig)[];

export const ANGLE_EXCLUDED_FIELDS: readonly string[] = [];

export const CHANNEL_PANEL_A_FIELDS = [
  'attenuationDb',
  'gainDb',
  'outage',
] as const satisfies readonly (keyof ChannelConfig)[];

export const CHANNEL_PANEL_B_FIELDS = [
  'awgnEnabled',
  'awgnSnrDb',
  'thermalEnabled',
  'thermalTempK',
  'thermalBandwidthHz',
  'bandLimitedNoiseEnabled',
  'bandLimitedLowHz',
  'bandLimitedHighHz',
  'bandLimitedPowerDbw',
  'impulseEnabled',
  'impulseProb',
  'impulseAmp',
  'coloredNoiseEnabled',
  'coloredNoiseType',
  'coloredNoiseRms',
  'singleToneEnabled',
  'singleToneFreqHz',
  'singleToneAmp',
  'multiToneEnabled',
  'multiToneAmp',
] as const satisfies readonly (keyof ChannelConfig)[];

export const CHANNEL_PANEL_CD_FIELDS = [
  'propagationDelayMs',
  'multipathEnabled',
  'multipathTaps',
  'ltiDistortionEnabled',
  'ltiCutoffHz',
  'ltiPhaseDistortion',
  'dopplerShiftHz',
  'nonlinearDistortion',
  'clockErrorPpm',
] as const satisfies readonly (keyof ChannelConfig)[];

export const CHANNEL_TX_PANEL_FIELDS = [
  'txPaCubicCoeff',
  'txCarrierLeakagePct',
  'txFreqErrorHz',
  'txPhaseNoiseStdRad',
  'txIqGainErrPct',
  'txIqPhaseErrDeg',
] as const satisfies readonly (keyof ChannelConfig)[];

export const CHANNEL_RX_PANEL_FIELDS = [
  'rxCfoHz',
  'rxPhaseOffsetDeg',
  'loPhaseNoiseStdRad',
  'filterMismatchRatio',
] as const satisfies readonly (keyof ChannelConfig)[];

export const CHANNEL_EXCLUDED_FIELDS: readonly string[] = [
  'multiToneFreqsHz', // no slider/input control rendered in Channel & Noise Lab
  'noiseSeed', // randomized via Panel B header "Reseed" button; not a parameter control
];

export const FRIIS_PANEL_FIELDS = [
  'friisStages',
] as const satisfies readonly (keyof RxArchConfig)[];

export const TX_RX_PANEL_FIELDS = [
  'ifFrequencyHz',
  'loInjection',
  'rfPreselectorBwHz',
  'rfPreselectorQ',
  'ifFilterBwHz',
  'agcEnabled',
  'imageInterfererEnabled',
  'imageInterfererAmp',
] as const satisfies readonly (keyof RxArchConfig)[];

export const RX_ARCH_EXCLUDED_FIELDS: readonly string[] = [
  'architecture', // toggled in the top block-chain header bar, not inside TX & Superheterodyne Controls panel
  'agcTargetRms', // no UI control
];

function cloneSignalConfigBase(cfg: SignalConfig): SignalConfig {
  return { ...cfg, arbitraryPoints: [...cfg.arbitraryPoints] };
}

function cloneRxArchConfigBase(cfg: RxArchConfig): RxArchConfig {
  return { ...cfg, friisStages: cfg.friisStages.map((s) => ({ ...s })) };
}

function pickPatch<T extends object, K extends keyof T>(
  defaults: T,
  fields: readonly K[]
): Partial<T> {
  const patch: Partial<T> = {};
  for (const key of fields) {
    patch[key] = defaults[key];
  }
  return patch;
}

export function patchSignalPanel(prev: SignalConfig): SignalConfig {
  const next: SignalConfig = {
    ...cloneSignalConfigBase(prev),
    ...pickPatch(DEFAULT_SIGNAL_CONFIG, SIGNAL_PANEL_FIELDS),
  };
  next.arbitraryPoints = [...DEFAULT_SIGNAL_CONFIG.arbitraryPoints];
  return next;
}

export function patchAmModulationPanel(prev: AmConfig): AmConfig {
  return { ...prev, ...pickPatch(DEFAULT_AM_CONFIG, AM_MODULATION_PANEL_FIELDS) };
}

export function patchAmDemodPanel(prev: AmConfig): AmConfig {
  return { ...prev, ...pickPatch(DEFAULT_AM_CONFIG, AM_DEMOD_PANEL_FIELDS) };
}

export function patchAngleModulationPanel(prev: AngleConfig): AngleConfig {
  return { ...prev, ...pickPatch(DEFAULT_ANGLE_CONFIG, ANGLE_MODULATION_PANEL_FIELDS) };
}

export function patchAngleDemodPanel(prev: AngleConfig): AngleConfig {
  return { ...prev, ...pickPatch(DEFAULT_ANGLE_CONFIG, ANGLE_DEMOD_PANEL_FIELDS) };
}

export function patchChannelPanelA(prev: ChannelConfig): ChannelConfig {
  return {
    ...cloneChannelConfig(prev),
    ...pickPatch(DEFAULT_CHANNEL_CONFIG, CHANNEL_PANEL_A_FIELDS),
  };
}

export function patchChannelPanelB(prev: ChannelConfig): ChannelConfig {
  return {
    ...cloneChannelConfig(prev),
    ...pickPatch(DEFAULT_CHANNEL_CONFIG, CHANNEL_PANEL_B_FIELDS),
  };
}

export function patchChannelPanelCD(prev: ChannelConfig): ChannelConfig {
  const next: ChannelConfig = {
    ...cloneChannelConfig(prev),
    ...pickPatch(DEFAULT_CHANNEL_CONFIG, CHANNEL_PANEL_CD_FIELDS),
  };
  next.multipathTaps = DEFAULT_CHANNEL_CONFIG.multipathTaps.map((t) => ({ ...t }));
  return next;
}

export function patchChannelTxPanel(prev: ChannelConfig): ChannelConfig {
  return {
    ...cloneChannelConfig(prev),
    ...pickPatch(DEFAULT_CHANNEL_CONFIG, CHANNEL_TX_PANEL_FIELDS),
  };
}

export function patchChannelRxPanel(prev: ChannelConfig): ChannelConfig {
  return {
    ...cloneChannelConfig(prev),
    ...pickPatch(DEFAULT_CHANNEL_CONFIG, CHANNEL_RX_PANEL_FIELDS),
  };
}

export function patchFriisPanel(prev: RxArchConfig): RxArchConfig {
  return {
    ...cloneRxArchConfigBase(prev),
    friisStages: DEFAULT_FRIIS_STAGES.map((s) => ({ ...s })),
  };
}

export function patchTxRxPanel(prev: RxArchConfig): RxArchConfig {
  return {
    ...cloneRxArchConfigBase(prev),
    ...pickPatch(DEFAULT_RX_ARCH_CONFIG, TX_RX_PANEL_FIELDS),
  };
}

interface SavedImpairmentSnapshot {
  amCfg: AmConfig;
  angleCfg: AngleConfig;
  channelCfg: ChannelConfig;
  amImpairments: ChannelConfig;
  fmImpairments: ChannelConfig;
  pmImpairments: ChannelConfig;
  rxArchCfg: RxArchConfig;
}

interface SimContextValue {
  activeLab: LabId;
  setActiveLab: (lab: LabId) => void;
  signalCfg: SignalConfig;
  setSignalCfg: React.Dispatch<React.SetStateAction<SignalConfig>>;
  audioMedia: AudioMediaData | null;
  setAudioMedia: React.Dispatch<React.SetStateAction<AudioMediaData | null>>;
  videoMedia: VideoMediaData | null;
  setVideoMedia: React.Dispatch<React.SetStateAction<VideoMediaData | null>>;
  selectedVideoFrameIdx: number;
  setSelectedVideoFrameIdx: React.Dispatch<React.SetStateAction<number>>;
  modFamily: ActiveModulationFamily;
  setModFamily: (fam: ActiveModulationFamily) => void;
  amCfg: AmConfig;
  setAmCfg: React.Dispatch<React.SetStateAction<AmConfig>>;
  angleCfg: AngleConfig;
  setAngleCfg: React.Dispatch<React.SetStateAction<AngleConfig>>;
  channelCfg: ChannelConfig;
  setChannelCfg: React.Dispatch<React.SetStateAction<ChannelConfig>>;
  amImpairments: ChannelConfig;
  setAmImpairments: React.Dispatch<React.SetStateAction<ChannelConfig>>;
  resetAmImpairments: () => void;
  applyRealisticAmImpairments: () => void;
  fmImpairments: ChannelConfig;
  setFmImpairments: React.Dispatch<React.SetStateAction<ChannelConfig>>;
  resetFmImpairments: () => void;
  applyRealisticFmImpairments: () => void;
  pmImpairments: ChannelConfig;
  setPmImpairments: React.Dispatch<React.SetStateAction<ChannelConfig>>;
  resetPmImpairments: () => void;
  applyRealisticPmImpairments: () => void;
  rxArchCfg: RxArchConfig;
  setRxArchCfg: React.Dispatch<React.SetStateAction<RxArchConfig>>;
  activeSignal: ActiveSignal;
  activePresetName: string | null;
  idealConditions: boolean;
  idealSummary: string[];
  idealArchNotes: string[];
  toggleIdealConditions: () => void;
  applyRealisticConditions: () => void;
  applyPreset: (preset: SystemPreset) => void;
  resetAll: () => void;
  resetChannel: () => void;
  resetSignalPanel: () => void;
  resetAmModulationPanel: () => void;
  resetAmDemodPanel: () => void;
  resetAngleModulationPanel: () => void;
  resetAngleDemodPanel: () => void;
  resetChannelPanelA: () => void;
  resetChannelPanelB: () => void;
  resetChannelPanelCD: () => void;
  resetChannelTxPanel: () => void;
  resetChannelRxPanel: () => void;
  resetFriisPanel: () => void;
  resetTxRxPanel: () => void;
}

const SimContext = createContext<SimContextValue | null>(null);

export function SimProvider({ children }: { children: React.ReactNode }) {
  const [activeLab, setActiveLab] = useState<LabId>('input');
  const [signalCfg, setSignalCfg] = useState<SignalConfig>(DEFAULT_SIGNAL_CONFIG);
  const [audioMedia, setAudioMedia] = useState<AudioMediaData | null>(null);
  const [videoMedia, setVideoMedia] = useState<VideoMediaData | null>(null);
  const [selectedVideoFrameIdx, setSelectedVideoFrameIdx] = useState<number>(0);

  const [modFamily, setModFamily] = useState<ActiveModulationFamily>('am');
  const [amCfg, setAmCfgRaw] = useState<AmConfig>(DEFAULT_AM_CONFIG);
  const [angleCfg, setAngleCfg] = useState<AngleConfig>(DEFAULT_ANGLE_CONFIG);
  const [channelCfg, setChannelCfgRaw] = useState<ChannelConfig>(DEFAULT_CHANNEL_CONFIG);
  const [amImpairments, setAmImpairmentsRaw] = useState<ChannelConfig>(() => cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
  const [fmImpairments, setFmImpairmentsRaw] = useState<ChannelConfig>(() => cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
  const [pmImpairments, setPmImpairmentsRaw] = useState<ChannelConfig>(() => cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
  const [rxArchCfg, setRxArchCfgRaw] = useState<RxArchConfig>(DEFAULT_RX_ARCH_CONFIG);
  const [activePresetName, setActivePresetName] = useState<string | null>(null);
  const [idealConditions, setIdealConditions] = useState<boolean>(false);
  const [idealSummary, setIdealSummary] = useState<string[]>([]);
  const [idealArchNotes, setIdealArchNotes] = useState<string[]>([]);
  const savedImpairmentsRef = useRef<SavedImpairmentSnapshot | null>(null);

  const setChannelCfg: React.Dispatch<React.SetStateAction<ChannelConfig>> = useCallback(
    (action) => {
      setChannelCfgRaw((prev) => {
        const next = typeof action === 'function' ? action(prev) : action;
        if (!isChannelIdeal(next)) setIdealConditions(false);
        return next;
      });
    },
    []
  );

  const setAmImpairments: React.Dispatch<React.SetStateAction<ChannelConfig>> = useCallback(
    (action) => {
      setAmImpairmentsRaw((prev) => {
        const next = typeof action === 'function' ? action(prev) : action;
        if (!isChannelIdeal(next)) setIdealConditions(false);
        return next;
      });
    },
    []
  );

  const setFmImpairments: React.Dispatch<React.SetStateAction<ChannelConfig>> = useCallback(
    (action) => {
      setFmImpairmentsRaw((prev) => {
        const next = typeof action === 'function' ? action(prev) : action;
        if (!isChannelIdeal(next)) setIdealConditions(false);
        return next;
      });
    },
    []
  );

  const setPmImpairments: React.Dispatch<React.SetStateAction<ChannelConfig>> = useCallback(
    (action) => {
      setPmImpairmentsRaw((prev) => {
        const next = typeof action === 'function' ? action(prev) : action;
        if (!isChannelIdeal(next)) setIdealConditions(false);
        return next;
      });
    },
    []
  );

  const setAmCfg: React.Dispatch<React.SetStateAction<AmConfig>> = useCallback((action) => {
    setAmCfgRaw((prev) => {
      const next = typeof action === 'function' ? action(prev) : action;
      if (next.diodeDrop !== 0 || next.rxPhaseErrorDeg !== 0 || next.rxFreqOffsetHz !== 0) {
        setIdealConditions(false);
      }
      return next;
    });
  }, []);

  const setRxArchCfg: React.Dispatch<React.SetStateAction<RxArchConfig>> = useCallback((action) => {
    setRxArchCfgRaw((prev) => {
      const next = typeof action === 'function' ? action(prev) : action;
      if (next.imageInterfererEnabled) {
        setIdealConditions(false);
      }
      return next;
    });
  }, []);

  const activeSignal: ActiveSignal = useMemo(() => {
    if (signalCfg.sourceKind === 'audio' && audioMedia) {
      const m = computeSignalMetrics(audioMedia.samples, audioMedia.workingSampleRate);
      const effFreq = computeEffectiveMessageFreqHz(
        audioMedia.samples,
        audioMedia.workingSampleRate,
        Math.max(20, Math.min(400, m.bandwidth99 * 0.2))
      );
      return {
        id: `audio-${audioMedia.fileName}-${audioMedia.workingSampleRate}`,
        label: `Audio: ${audioMedia.fileName}`,
        samples: audioMedia.samples,
        sampleRate: audioMedia.workingSampleRate,
        duration: audioMedia.samples.length / audioMedia.workingSampleRate,
        isPeriodic: false,
        fundamentalFreq: effFreq,
        estimatedBandwidth: Math.max(50, m.bandwidth99),
        sourceKind: 'audio',
      };
    }

    if (signalCfg.sourceKind === 'video' && videoMedia && videoMedia.frames.length > 0) {
      const idx = Math.max(0, Math.min(videoMedia.frames.length - 1, selectedVideoFrameIdx));
      const frame = videoMedia.frames[idx];
      // Oversample raster luminance by VIDEO_OSR (10x) so the 16 kHz pixel raster waveform
      // sits at 160 kHz sample rate with comfortable RF/IF Nyquist headroom.
      const scanRate = VIDEO_WAVEFORM_SAMPLE_RATE;
      const samples = rasterLuminanceToWaveform(frame.luminance, VIDEO_OSR);
      const m = computeSignalMetrics(samples, scanRate);
      const effFreq = computeEffectiveMessageFreqHz(samples, scanRate, Math.max(20, frame.height * 2));
      return {
        id: `video-${videoMedia.fileName}-f${idx}`,
        label: `Video Frame #${idx + 1} (${frame.width}×${frame.height} Raster)`,
        samples,
        sampleRate: scanRate,
        duration: frame.luminance.length / VIDEO_PIXEL_RATE_HZ,
        isPeriodic: false,
        fundamentalFreq: effFreq,
        estimatedBandwidth: Math.max(100, m.bandwidth99, VIDEO_PIXEL_RATE_HZ * 0.45),
        sourceKind: 'video',
      };
    }

    const samples = generateSignalSamples(signalCfg);
    const isPeriodic = signalCfg.waveform !== 'rectPulse' && (signalCfg.waveform !== 'arbitrary' || signalCfg.isPeriodic);
    const m = computeSignalMetrics(samples, signalCfg.sampleRate);
    const estBw =
      signalCfg.waveform === 'sine' || signalCfg.waveform === 'cosine'
        ? signalCfg.frequency
        : signalCfg.waveform === 'rectPulse'
          ? Math.max(20, m.bandwidth99, 2 / Math.max(1e-4, signalCfg.pulseWidth))
          : Math.max(signalCfg.frequency, m.bandwidth99);
    const fundFreq =
      signalCfg.waveform === 'sine' || signalCfg.waveform === 'cosine'
        ? signalCfg.frequency
        : computeEffectiveMessageFreqHz(samples, signalCfg.sampleRate, signalCfg.frequency);

    return {
      id: `gen-${signalCfg.waveform}-${signalCfg.frequency}-${signalCfg.sampleRate}-${signalCfg.duration}`,
      label: `Generated: ${signalCfg.waveform} (${signalCfg.frequency} Hz)`,
      samples,
      sampleRate: signalCfg.sampleRate,
      duration: samples.length / signalCfg.sampleRate,
      isPeriodic,
      fundamentalFreq: fundFreq,
      estimatedBandwidth: estBw,
      sourceKind: 'generated',
    };
  }, [signalCfg, audioMedia, videoMedia, selectedVideoFrameIdx]);

  const toggleIdealConditions = useCallback(() => {
    if (!idealConditions) {
      savedImpairmentsRef.current = {
        amCfg,
        angleCfg,
        channelCfg,
        amImpairments: cloneChannelConfig(amImpairments),
        fmImpairments: cloneChannelConfig(fmImpairments),
        pmImpairments: cloneChannelConfig(pmImpairments),
        rxArchCfg,
      };
      const resolved = computeIdealSystemConfigs({
        activeSignal,
        modFamily,
        amCfg,
        angleCfg,
        channelCfg,
        rxArchCfg,
      });
      setChannelCfgRaw(resolved.channelCfg);
      setAmCfgRaw(resolved.amCfg);
      setAngleCfg(resolved.angleCfg);
      setRxArchCfgRaw(resolved.rxArchCfg);
      setIdealSummary(resolved.adjustedSummary);
      setIdealArchNotes(resolved.architectureNotes);
      setIdealConditions(true);
    } else {
      const snap = savedImpairmentsRef.current;
      if (snap) {
        setChannelCfgRaw(snap.channelCfg);
        setAmImpairmentsRaw(cloneChannelConfig(snap.amImpairments));
        setFmImpairmentsRaw(cloneChannelConfig(snap.fmImpairments));
        setPmImpairmentsRaw(cloneChannelConfig(snap.pmImpairments));
        setAmCfgRaw((prev) => ({
          ...snap.amCfg,
          scheme: prev.scheme,
          ssbMethod: prev.ssbMethod,
          sideband: prev.sideband,
        }));
        setAngleCfg((prev) => ({
          ...snap.angleCfg,
          scheme: prev.scheme,
          fmGenMethod: prev.fmGenMethod,
        }));
        setRxArchCfgRaw((prev) => ({
          ...snap.rxArchCfg,
          architecture: prev.architecture,
        }));
      } else {
        setChannelCfgRaw(DEFAULT_CHANNEL_CONFIG);
      }
      setIdealSummary([]);
      setIdealArchNotes([]);
      setIdealConditions(false);
    }
  }, [idealConditions, activeSignal, modFamily, amCfg, angleCfg, channelCfg, amImpairments, fmImpairments, pmImpairments, rxArchCfg]);

  const applyRealisticConditions = useCallback(() => {
    setIdealConditions(false);
    setChannelCfgRaw((prev) => computeRealisticChannelConfig(prev));
  }, []);

  const applyRealisticAmImpairments = useCallback(() => {
    setIdealConditions(false);
    setAmImpairmentsRaw((prev) => computeRealisticChannelConfig(prev));
  }, []);

  const resetAmImpairments = useCallback(() => {
    setIdealConditions(false);
    setAmImpairmentsRaw(cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
  }, []);

  const applyRealisticFmImpairments = useCallback(() => {
    setIdealConditions(false);
    setFmImpairmentsRaw((prev) => computeRealisticFmChannelConfig(prev));
  }, []);

  const resetFmImpairments = useCallback(() => {
    setIdealConditions(false);
    setFmImpairmentsRaw(cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
  }, []);

  const applyRealisticPmImpairments = useCallback(() => {
    setIdealConditions(false);
    setPmImpairmentsRaw((prev) => computeRealisticPmChannelConfig(prev));
  }, []);

  const resetPmImpairments = useCallback(() => {
    setIdealConditions(false);
    setPmImpairmentsRaw(cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
  }, []);

  // Keep Ideal Conditions synchronized across all labs when signal, scheme, or architecture changes
  useEffect(() => {
    if (!idealConditions) return;
    const resolved = computeIdealSystemConfigs({
      activeSignal,
      modFamily,
      amCfg,
      angleCfg,
      channelCfg,
      rxArchCfg,
    });
    if (
      resolved.amCfg.demodMethod !== amCfg.demodMethod ||
      resolved.amCfg.carrierFrequency !== amCfg.carrierFrequency ||
      resolved.amCfg.carrierAmplitude !== amCfg.carrierAmplitude ||
      resolved.amCfg.modulationIndex !== amCfg.modulationIndex ||
      resolved.amCfg.envR !== amCfg.envR ||
      resolved.amCfg.envC !== amCfg.envC ||
      resolved.amCfg.diodeDrop !== amCfg.diodeDrop ||
      resolved.amCfg.rxPhaseErrorDeg !== amCfg.rxPhaseErrorDeg ||
      resolved.amCfg.rxFreqOffsetHz !== amCfg.rxFreqOffsetHz ||
      resolved.amCfg.pllLoopGain !== amCfg.pllLoopGain
    ) {
      setAmCfgRaw(resolved.amCfg);
    }
    if (
      resolved.angleCfg.carrierFrequency !== angleCfg.carrierFrequency ||
      resolved.angleCfg.carrierAmplitude !== angleCfg.carrierAmplitude ||
      resolved.angleCfg.freqDeviationHz !== angleCfg.freqDeviationHz ||
      resolved.angleCfg.phaseDeviationRad !== angleCfg.phaseDeviationRad ||
      resolved.angleCfg.pllBandwidthHz !== angleCfg.pllBandwidthHz ||
      resolved.angleCfg.armstrongMultiplier !== angleCfg.armstrongMultiplier
    ) {
      setAngleCfg(resolved.angleCfg);
    }
    if (
      resolved.rxArchCfg.ifFrequencyHz !== rxArchCfg.ifFrequencyHz ||
      resolved.rxArchCfg.loInjection !== rxArchCfg.loInjection ||
      resolved.rxArchCfg.rfPreselectorBwHz !== rxArchCfg.rfPreselectorBwHz ||
      resolved.rxArchCfg.rfPreselectorQ !== rxArchCfg.rfPreselectorQ ||
      resolved.rxArchCfg.ifFilterBwHz !== rxArchCfg.ifFilterBwHz ||
      resolved.rxArchCfg.agcEnabled !== rxArchCfg.agcEnabled ||
      resolved.rxArchCfg.imageInterfererEnabled !== rxArchCfg.imageInterfererEnabled
    ) {
      setRxArchCfgRaw(resolved.rxArchCfg);
    }
    if (!isChannelIdeal(channelCfg)) {
      setChannelCfgRaw(resolved.channelCfg);
    }
    setIdealSummary((prev) =>
      prev.join('|') === resolved.adjustedSummary.join('|') ? prev : resolved.adjustedSummary
    );
    setIdealArchNotes((prev) =>
      prev.join('|') === resolved.architectureNotes.join('|') ? prev : resolved.architectureNotes
    );
  }, [idealConditions, activeSignal, modFamily, amCfg, angleCfg, channelCfg, rxArchCfg]);

  const applyPreset = (preset: SystemPreset) => {
    setActivePresetName(preset.name);
    setIdealConditions(false);
    if (preset.apply.signal) {
      setSignalCfg((prev) => ({ ...prev, ...preset.apply.signal }));
    }
    if (preset.apply.modFamily) {
      setModFamily(preset.apply.modFamily);
    }
    if (preset.apply.am) {
      setAmCfgRaw((prev) => ({ ...prev, ...preset.apply.am }));
    }
    if (preset.apply.angle) {
      setAngleCfg((prev) => ({ ...prev, ...preset.apply.angle }));
    }
    if (preset.apply.channel) {
      setChannelCfgRaw((prev) => ({ ...prev, ...preset.apply.channel }));
      if (preset.targetLab === 'angle') {
        setFmImpairmentsRaw((prev) => ({ ...prev, ...preset.apply.channel }));
        setPmImpairmentsRaw((prev) => ({ ...prev, ...preset.apply.channel }));
      }
    }
    if (preset.apply.rxArch) {
      setRxArchCfgRaw((prev) => ({ ...prev, ...preset.apply.rxArch }));
    }
    setActiveLab(preset.targetLab);
  };

  const resetChannel = () => {
    setIdealConditions(false);
    setChannelCfgRaw(DEFAULT_CHANNEL_CONFIG);
  };

  const resetSignalPanel = useCallback(() => {
    setIdealConditions(false);
    setSignalCfg((prev) => patchSignalPanel(prev));
  }, []);

  const resetAmModulationPanel = useCallback(() => {
    setIdealConditions(false);
    setAmCfgRaw((prev) => patchAmModulationPanel(prev));
  }, []);

  const resetAmDemodPanel = useCallback(() => {
    setIdealConditions(false);
    setAmCfgRaw((prev) => patchAmDemodPanel(prev));
  }, []);

  const resetAngleModulationPanel = useCallback(() => {
    setIdealConditions(false);
    setAngleCfg((prev) => patchAngleModulationPanel(prev));
  }, []);

  const resetAngleDemodPanel = useCallback(() => {
    setIdealConditions(false);
    setAngleCfg((prev) => patchAngleDemodPanel(prev));
  }, []);

  const resetChannelPanelA = useCallback(() => {
    setIdealConditions(false);
    setChannelCfgRaw((prev) => patchChannelPanelA(prev));
  }, []);

  const resetChannelPanelB = useCallback(() => {
    setIdealConditions(false);
    setChannelCfgRaw((prev) => patchChannelPanelB(prev));
  }, []);

  const resetChannelPanelCD = useCallback(() => {
    setIdealConditions(false);
    setChannelCfgRaw((prev) => patchChannelPanelCD(prev));
  }, []);

  const resetChannelTxPanel = useCallback(() => {
    setIdealConditions(false);
    setChannelCfgRaw((prev) => patchChannelTxPanel(prev));
  }, []);

  const resetChannelRxPanel = useCallback(() => {
    setIdealConditions(false);
    setChannelCfgRaw((prev) => patchChannelRxPanel(prev));
  }, []);

  const resetFriisPanel = useCallback(() => {
    setIdealConditions(false);
    setRxArchCfgRaw((prev) => patchFriisPanel(prev));
  }, []);

  const resetTxRxPanel = useCallback(() => {
    setIdealConditions(false);
    setRxArchCfgRaw((prev) => patchTxRxPanel(prev));
  }, []);

  const resetAll = () => {
    setIdealConditions(false);
    setSignalCfg(DEFAULT_SIGNAL_CONFIG);
    setModFamily('am');
    setAmCfgRaw(DEFAULT_AM_CONFIG);
    setAngleCfg(DEFAULT_ANGLE_CONFIG);
    setChannelCfgRaw(DEFAULT_CHANNEL_CONFIG);
    setAmImpairmentsRaw(cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
    setFmImpairmentsRaw(cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
    setPmImpairmentsRaw(cloneChannelConfig(DEFAULT_CHANNEL_CONFIG));
    setRxArchCfgRaw(DEFAULT_RX_ARCH_CONFIG);
    setActivePresetName(null);
  };

  return (
    <SimContext.Provider
      value={{
        activeLab,
        setActiveLab,
        signalCfg,
        setSignalCfg,
        audioMedia,
        setAudioMedia,
        videoMedia,
        setVideoMedia,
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
        amImpairments,
        setAmImpairments,
        resetAmImpairments,
        applyRealisticAmImpairments,
        fmImpairments,
        setFmImpairments,
        resetFmImpairments,
        applyRealisticFmImpairments,
        pmImpairments,
        setPmImpairments,
        resetPmImpairments,
        applyRealisticPmImpairments,
        rxArchCfg,
        setRxArchCfg,
        activeSignal,
        activePresetName,
        idealConditions,
        idealSummary,
        idealArchNotes,
        toggleIdealConditions,
        applyRealisticConditions,
        applyPreset,
        resetAll,
        resetChannel,
        resetSignalPanel,
        resetAmModulationPanel,
        resetAmDemodPanel,
        resetAngleModulationPanel,
        resetAngleDemodPanel,
        resetChannelPanelA,
        resetChannelPanelB,
        resetChannelPanelCD,
        resetChannelTxPanel,
        resetChannelRxPanel,
        resetFriisPanel,
        resetTxRxPanel,
      }}
    >
      {children}
    </SimContext.Provider>
  );
}

export function useSim() {
  const ctx = useContext(SimContext);
  if (!ctx) throw new Error('useSim must be used inside SimProvider');
  return ctx;
}
