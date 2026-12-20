export type LabId =
  | 'input'
  | 'analysis'
  | 'am'
  | 'angle'
  | 'channel'
  | 'architecture'
  | 'performance'
  | 'endToEnd';

export type SignalSourceKind = 'generated' | 'audio' | 'video';

export type GeneratedWaveformType =
  | 'sine'
  | 'cosine'
  | 'triangle'
  | 'square'
  | 'rectPulse'
  | 'pulseTrain'
  | 'sawtooth'
  | 'arbitrary';

export type ArbitraryInputMode = 'formula' | 'drawn' | 'samples';

export interface SignalConfig {
  sourceKind: SignalSourceKind;
  waveform: GeneratedWaveformType;
  amplitude: number; // V
  frequency: number; // Hz
  phaseDeg: number; // degrees
  dcOffset: number; // V
  dutyCycle: number; // 0.05 to 0.95
  pulseWidth: number; // seconds (for rectPulse)
  pulseCenter: number; // seconds (for rectPulse)
  duration: number; // seconds
  sampleRate: number; // Hz
  arbitraryMode: ArbitraryInputMode;
  arbitraryFormula: string;
  arbitraryPoints: number[]; // 32 control points [-1..1]
  arbitrarySamplesText: string;
  isPeriodic: boolean;
}

export interface AudioMediaData {
  fileName: string;
  originalSampleRate: number;
  channels: number;
  originalDuration: number;
  /** Mono-mixed or channel-selected working samples at workingSampleRate */
  samples: Float64Array;
  workingSampleRate: number;
  /** Original full-resolution AudioBuffer channels for faithful playback reference */
  rawMono: Float64Array;
  channelMode: 'mono-mix' | 'left' | 'right';
  resampledNote: string;
}

export interface ExtractedVideoFrame {
  index: number;
  timestamp: number; // seconds
  width: number;
  height: number;
  /** Grayscale luminance or RGB packed data at processing resolution */
  luminance: Float64Array; // [0..1], length = procWidth * procHeight
  rgbaOriginal: Uint8ClampedArray; // original frame preview
}

export interface VideoMediaData {
  fileName: string;
  width: number;
  height: number;
  procWidth: number;
  procHeight: number;
  fps: number;
  duration: number;
  frames: ExtractedVideoFrame[];
  audioTrack: AudioMediaData | null;
  objectUrl: string;
  isFrameRateCapped?: boolean;
  extractionNote?: string;
}

export interface ActiveSignal {
  id: string;
  label: string;
  samples: Float64Array;
  sampleRate: number;
  duration: number;
  isPeriodic: boolean;
  fundamentalFreq: number; // Hz (estimated or configured)
  estimatedBandwidth: number; // Hz
  sourceKind: SignalSourceKind;
}

export interface SignalMetrics {
  sampleCount: number;
  sampleRate: number;
  duration: number;
  peakPos: number;
  peakNeg: number;
  peakAbs: number;
  peakToPeak: number;
  meanDc: number;
  rms: number;
  acRms: number;
  averagePower: number; // V^2 (normalized to 1 Ohm)
  totalEnergy: number; // V^2 * s
  crestFactor: number;
  bandwidth99: number; // Hz
}

export type AmScheme = 'am' | 'dsb-sc' | 'ssb-sc' | 'vsb';
export type SsbMethod = 'filtering' | 'phasing' | 'weaver';
export type SidebandChoice = 'usb' | 'lsb';
export type AmDemodMethod = 'envelope' | 'coherent' | 'pilot' | 'squaring' | 'costas';

export interface AmConfig {
  scheme: AmScheme;
  ssbMethod: SsbMethod;
  sideband: SidebandChoice;
  demodMethod: AmDemodMethod;
  carrierAmplitude: number; // V
  carrierFrequency: number; // Hz
  carrierPhaseDeg: number; // deg
  modulationIndex: number; // mu (0.1 to 2.0)
  // Envelope detector parameters
  envR: number; // Ohms
  envC: number; // Farads
  diodeDrop: number; // V
  // Coherent / sync mismatch
  rxPhaseErrorDeg: number; // deg
  rxFreqOffsetHz: number; // Hz
  // VSB parameters
  vsbVestigeHz: number; // vestigial width in Hz
  // Carrier recovery loop
  pllLoopGain: number;
  pllDamping: number;
  pilotLevel: number; // relative amplitude 0.05..0.5
  pilotInserted?: boolean; // when true, modulateAm inserts pilot tone at fc for DSB-SC/SSB-SC/VSB
  iqGainErrPct?: number; // optional SSB phasing/Weaver quadrature branch gain error (%)
  iqPhaseErrDeg?: number; // optional SSB phasing/Weaver quadrature branch phase error (deg)
}

export type AngleScheme = 'fm' | 'pm';
export type FmGenMethod = 'direct-vco' | 'armstrong-indirect';
export type AngleDemodMethod = 'math-diff' | 'limiter-disc' | 'quadrature' | 'pll';

export interface AngleConfig {
  scheme: AngleScheme;
  fmGenMethod: FmGenMethod;
  demodMethod: AngleDemodMethod;
  carrierAmplitude: number; // V
  carrierFrequency: number; // Hz
  carrierPhaseDeg: number; // deg
  freqDeviationHz: number; // delta f (Hz)
  phaseDeviationRad: number; // k_p * max|m| (rad)
  preEmphasisEnabled: boolean;
  preEmphasisTauUs: number; // microseconds (default 75 us or scaled)
  pllBandwidthHz: number;
  pllDamping: number;
  armstrongMultiplier: number; // N frequency multiplication factor
}

export interface MultipathTap {
  id: string;
  gain: number; // linear voltage gain
  delayMs: number; // milliseconds
}

export interface ChannelConfig {
  // Attenuation / Gain / Outage
  attenuationDb: number; // dB (0..60)
  gainDb: number; // dB (-20..40)
  outage: boolean;
  // Noise types
  awgnEnabled: boolean;
  awgnSnrDb: number; // target SNR in dB
  thermalEnabled: boolean;
  thermalTempK: number; // Kelvin (e.g. 290 K)
  thermalBandwidthHz: number; // Hz
  bandLimitedNoiseEnabled: boolean;
  bandLimitedLowHz: number;
  bandLimitedHighHz: number;
  bandLimitedPowerDbw: number;
  impulseEnabled: boolean;
  impulseProb: number; // 0..0.05
  impulseAmp: number; // V
  coloredNoiseEnabled: boolean;
  coloredNoiseType: 'pink' | 'violet';
  coloredNoiseRms: number;
  singleToneEnabled: boolean;
  singleToneFreqHz: number;
  singleToneAmp: number;
  multiToneEnabled: boolean;
  multiToneFreqsHz: [number, number];
  multiToneAmp: number;
  // Propagation & LTI distortion
  propagationDelayMs: number;
  multipathEnabled: boolean;
  multipathTaps: MultipathTap[];
  ltiDistortionEnabled: boolean;
  ltiCutoffHz: number;
  ltiPhaseDistortion: number; // 0..1 allpass dispersion factor
  dopplerShiftHz: number;
  // Transmitter imperfections
  txPaCubicCoeff: number; // -0.5 .. 0 (y = x + a3 * x^3)
  txCarrierLeakagePct: number; // 0 .. 30 (% of carrier amplitude Ac)
  txFreqErrorHz: number; // -100 .. +100 Hz
  txPhaseNoiseStdRad: number; // 0 .. 0.05 rad/sample Wiener step
  txIqGainErrPct: number; // 0 .. 20 % quadrature gain error (SSB phasing/Weaver)
  txIqPhaseErrDeg: number; // 0 .. 10 deg quadrature phase error (SSB phasing/Weaver)
  // Practical RX imperfections
  rxCfoHz: number;
  rxPhaseOffsetDeg: number;
  loPhaseNoiseStdRad: number;
  filterMismatchRatio: number; // 0.3 .. 2.0 (1.0 = matched)
  nonlinearDistortion: number; // 0 .. 1 (0 = linear)
  clockErrorPpm: number; // sampling clock drift
  noiseSeed: number;
}

export type RxArchitectureType = 'direct-conversion' | 'superheterodyne';

export interface FriisStage {
  id: string;
  name: string;
  gainDb: number;
  noiseFigureDb: number;
}

export interface RxArchConfig {
  architecture: RxArchitectureType;
  ifFrequencyHz: number;
  loInjection: 'high-side' | 'low-side';
  rfPreselectorBwHz: number;
  rfPreselectorQ: number;
  ifFilterBwHz: number;
  agcEnabled: boolean;
  agcTargetRms: number;
  imageInterfererEnabled: boolean;
  imageInterfererAmp: number;
  friisStages: FriisStage[];
}

export type ActiveModulationFamily = 'am' | 'angle';

export interface EndToEndStageResult {
  id: string;
  title: string;
  subtitle: string;
  waveform: Float64Array;
  sampleRate: number;
  metrics: {
    rms: number;
    power: number;
    peak: number;
    snrDb?: number;
    bandwidthHz?: number;
  };
  notes: string;
  subBlocks?: Array<{
    name: string;
    detail: string;
    value: string;
  }>;
}

export interface SystemPreset {
  id: string;
  name: string;
  category: 'AM' | 'FM/PM' | 'Channel' | 'Architecture' | 'Sampling';
  targetLab: LabId;
  description: string;
  expectedObservation: string;
  apply: {
    signal?: Partial<SignalConfig>;
    modFamily?: ActiveModulationFamily;
    am?: Partial<AmConfig>;
    angle?: Partial<AngleConfig>;
    channel?: Partial<ChannelConfig>;
    rxArch?: Partial<RxArchConfig>;
  };
}
