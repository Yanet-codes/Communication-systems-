import React, { useEffect, useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import { useSim } from '../../context/SimContext';
import { audioMonitor } from '../../dsp/audioMonitor';
import { createGaussianRng, qFunction } from '../../dsp/channelNoise';
import { fft, ifft, computeSpectrum, WindowType } from '../../dsp/fft';
import { applyFreqFilter, computeFilterResponse, convolveLinear, designFirFilter } from '../../dsp/filters';
import { computeHilbert } from '../../dsp/hilbert';
import { computeSignalMetrics } from '../../dsp/signalGen';
import {
  computeFramePsnr,
  reconstructFrameFromLuminance,
  VIDEO_OSR,
  waveformToRasterLuminance,
} from '../../dsp/videoProcessor';
import { PhasorCanvas } from '../plots/PhasorCanvas';
import { SignalPlot } from '../plots/SignalPlot';
import { CollapsibleSection, MetricTile, PanelResetRow, ParameterSlider, StickyControlPanel, TheoryCard } from '../ui/LabPrimitives';
import { StageAudioButton, StageVideoPreview } from '../ui/StageOutputCard';
import { useTheme } from '../../theme/ThemeContext';
import { PHASOR_ROLES, signalColor } from '../../theme/palette';

type AnalysisModule = 'sampling' | 'fourier' | 'hilbert' | 'phasor' | 'lti' | 'random';

const INITIAL_QUANT_BITS = 6;
const INITIAL_RECON_MODE: 'ideal-sinc' | 'sample-hold' | 'practical-lpf' = 'ideal-sinc';
const INITIAL_FFT_WINDOW: WindowType = 'hann';
const INITIAL_TWO_SIDED = false;
const INITIAL_PHASOR_TIME = 0;
const INITIAL_PHASOR_RUNNING = false;
const INITIAL_LTI_PRESET: 'lpf' | 'rc-decay' | 'bpf' | 'dispersive' = 'lpf';
const INITIAL_LTI_TAPS = 61;
const INITIAL_COMPENSATE_DELAY = true;
const INITIAL_RV_MEAN = 0;
const INITIAL_RV_STD = 1.0;
const INITIAL_RV_COUNT = 2048;
const INITIAL_Q_ARG_X = 2.0;
const INITIAL_NOISE_FILTER_CUTOFF = 1500;

const getInitialTargetSampleFs = (sampleRate: number) => Math.min(sampleRate, 1000);
const getInitialLtiCutoffHz = (fundamentalFreq: number) => Math.max(40, Math.round(fundamentalFreq * 2.2));

export const SignalAnalysisLab: React.FC = () => {
  const { activeSignal, signalCfg, videoMedia, selectedVideoFrameIdx } = useSim();
  const { theme } = useTheme();
  const [moduleTab, setModuleTab] = useState<AnalysisModule>('sampling');

  // A. Sampling & Quantization controls
  const nyquistRec = Math.max(100, Math.ceil(activeSignal.estimatedBandwidth * 2.5));
  const [targetSampleFs, setTargetSampleFs] = useState<number>(() => getInitialTargetSampleFs(activeSignal.sampleRate));
  const [quantBits, setQuantBits] = useState<number>(INITIAL_QUANT_BITS);
  const [reconMode, setReconMode] = useState<'ideal-sinc' | 'sample-hold' | 'practical-lpf'>(INITIAL_RECON_MODE);

  // B. Fourier controls
  const [fftWindow, setFftWindow] = useState<WindowType>(INITIAL_FFT_WINDOW);
  const [twoSided, setTwoSided] = useState<boolean>(INITIAL_TWO_SIDED);

  // D. Phasor time animation
  const [phasorTime, setPhasorTime] = useState<number>(INITIAL_PHASOR_TIME);
  const [phasorRunning, setPhasorRunning] = useState<boolean>(INITIAL_PHASOR_RUNNING);
  useEffect(() => {
    if (!phasorRunning) return;
    const id = window.setInterval(() => setPhasorTime((t) => t + 0.0005), 30);
    return () => window.clearInterval(id);
  }, [phasorRunning]);

  // E. LTI System controls
  const [ltiPreset, setLtiPreset] = useState<'lpf' | 'rc-decay' | 'bpf' | 'dispersive'>(INITIAL_LTI_PRESET);
  const [ltiCutoffHz, setLtiCutoffHz] = useState<number>(() => getInitialLtiCutoffHz(activeSignal.fundamentalFreq));
  const [ltiTaps, setLtiTaps] = useState<number>(INITIAL_LTI_TAPS);
  const [compensateDelay, setCompensateDelay] = useState<boolean>(INITIAL_COMPENSATE_DELAY);

  // F. Random Process controls
  const [rvMean, setRvMean] = useState<number>(INITIAL_RV_MEAN);
  const [rvStd, setRvStd] = useState<number>(INITIAL_RV_STD);
  const [rvCount, setRvCount] = useState<number>(INITIAL_RV_COUNT);
  const [qArgX, setQArgX] = useState<number>(INITIAL_Q_ARG_X);
  const [noiseFilterCutoff, setNoiseFilterCutoff] = useState<number>(INITIAL_NOISE_FILTER_CUTOFF);

  const resetSamplingPanel = () => {
    setTargetSampleFs(getInitialTargetSampleFs(activeSignal.sampleRate));
    setQuantBits(INITIAL_QUANT_BITS);
    setReconMode(INITIAL_RECON_MODE);
  };

  const resetFourierPanel = () => {
    setFftWindow(INITIAL_FFT_WINDOW);
    setTwoSided(INITIAL_TWO_SIDED);
  };

  const resetPhasorPanel = () => {
    setPhasorTime(INITIAL_PHASOR_TIME);
    setPhasorRunning(INITIAL_PHASOR_RUNNING);
  };

  const resetLtiPanel = () => {
    setLtiPreset(INITIAL_LTI_PRESET);
    setLtiCutoffHz(getInitialLtiCutoffHz(activeSignal.fundamentalFreq));
    setLtiTaps(INITIAL_LTI_TAPS);
    setCompensateDelay(INITIAL_COMPENSATE_DELAY);
  };

  const resetRandomPanel = () => {
    setRvMean(INITIAL_RV_MEAN);
    setRvStd(INITIAL_RV_STD);
    setRvCount(INITIAL_RV_COUNT);
    setQArgX(INITIAL_Q_ARG_X);
    setNoiseFilterCutoff(INITIAL_NOISE_FILTER_CUTOFF);
  };

  // Process the complete active signal across all analysis modules
  const workingSignal = activeSignal.samples;
  const n = workingSignal.length;
  const fs = activeSignal.sampleRate;

  // --- A. Sampling & Reconstruction ---
  const samplingData = useMemo(() => {
    const orig = workingSignal;
    const step = Math.max(1, Math.round(fs / Math.max(20, targetSampleFs)));
    const actualFs = fs / step;
    const sampleHold = new Float64Array(n);
    const sampledDots = new Float64Array(n);
    const sampledIndices: number[] = [];

    for (let i = 0; i < n; i++) {
      const heldIdx = Math.floor(i / step) * step;
      sampleHold[i] = orig[heldIdx];
      sampledDots[i] = i % step === 0 ? orig[i] : NaN;
      if (i % step === 0) sampledIndices.push(i);
    }

    let reconstructed: Float64Array = new Float64Array(n);
    if (reconMode === 'sample-hold') {
      reconstructed = sampleHold;
    } else if (reconMode === 'ideal-sinc') {
      // Exact Whittaker-Shannon sinc interpolation from discrete samples
      const ts = step / fs;
      for (let i = 0; i < n; i++) {
        const t = i / fs;
        let sum = 0;
        const centerK = Math.floor(i / step);
        const kStart = Math.max(0, centerK - 24);
        const kEnd = Math.min(sampledIndices.length - 1, centerK + 24);
        for (let k = kStart; k <= kEnd; k++) {
          const idx = sampledIndices[k];
          const u = (t - idx / fs) / ts;
          const s = Math.abs(u) < 1e-8 ? 1 : Math.sin(Math.PI * u) / (Math.PI * u);
          sum += orig[idx] * s;
        }
        reconstructed[i] = sum;
      }
    } else {
      // Practical LPF applied to sample-and-hold stairstep
      reconstructed = applyFreqFilter(sampleHold, fs, {
        type: 'lowpass',
        fHigh: Math.min(fs * 0.45, actualFs * 0.48),
        transitionHz: Math.max(10, actualFs * 0.1),
      });
    }

    // ADC Quantization
    const m = computeSignalMetrics(orig, fs);
    const peak = Math.max(1e-6, m.peakAbs);
    const levels = Math.pow(2, quantBits);
    const qStep = (2 * peak) / (levels - 1);
    const quantized = new Float64Array(n);
    const qError = new Float64Array(n);
    let errPow = 0;
    for (let i = 0; i < n; i++) {
      const qv = Math.round((orig[i] + peak) / qStep) * qStep - peak;
      quantized[i] = qv;
      qError[i] = orig[i] - qv;
      errPow += qError[i] * qError[i];
    }
    errPow /= Math.max(1, n);
    const measuredSqnrDb = errPow > 1e-16 ? 10 * Math.log10(Math.max(1e-16, m.averagePower) / errPow) : 99;
    const theoreticalSqnrDb = 6.02 * quantBits + 1.76;

    // Aliasing check
    const isAliased = actualFs < 2 * activeSignal.estimatedBandwidth;

    return {
      actualFs,
      sampleHold,
      sampledDots,
      reconstructed,
      quantized,
      qError,
      qStep,
      measuredSqnrDb,
      theoreticalSqnrDb,
      isAliased,
    };
  }, [workingSignal, n, fs, targetSampleFs, reconMode, quantBits, activeSignal.estimatedBandwidth]);

  // --- B. Fourier Analysis + IFFT check ---
  const fourierData = useMemo(() => {
    const spec = computeSpectrum(workingSignal, fs, { twoSided, window: fftWindow });
    let inv: Float64Array;
    if (n <= 65536) {
      const { re, im } = fft(workingSignal);
      inv = ifft(re, im).re;
    } else {
      // Exact block-wise radix-2 FFT/IFFT round-trip across complete signal length
      inv = new Float64Array(n);
      const blockSize = 16384;
      for (let start = 0; start < n; start += blockSize) {
        const end = Math.min(n, start + blockSize);
        const chunk = workingSignal.subarray(start, end);
        const { re, im } = fft(chunk);
        const blockInv = ifft(re, im).re;
        inv.set(blockInv, start);
      }
    }
    let maxErr = 0;
    for (let i = 0; i < n; i++) {
      const d = Math.abs(workingSignal[i] - inv[i]);
      if (d > maxErr) maxErr = d;
    }
    return { spec, inv, maxErr };
  }, [workingSignal, fs, twoSided, fftWindow, n]);

  // --- C. Hilbert Transform ---
  const hilbertData = useMemo(() => computeHilbert(workingSignal, fs), [workingSignal, fs]);

  // --- D. Phasor Components ---
  const phasorComponents = useMemo(() => {
    const spec = computeSpectrum(workingSignal, fs, { window: 'hann' });
    const palette = PHASOR_ROLES.map((role) => signalColor(role, theme));
    return spec.dominantPeaks.slice(0, 6).map((p, idx) => ({
      freqHz: p.freq,
      magnitude: p.mag,
      phaseDeg: p.phaseDeg,
      color: palette[idx % palette.length],
    }));
  }, [workingSignal, fs, theme]);

  // --- E. LTI System ---
  const ltiData = useMemo(() => {
    let h: Float64Array;
    if (ltiPreset === 'lpf') {
      h = designFirFilter('lowpass', fs, ltiCutoffHz, 0, ltiTaps);
    } else if (ltiPreset === 'bpf') {
      h = designFirFilter('bandpass', fs, Math.max(10, ltiCutoffHz * 0.5), Math.min(fs * 0.45, ltiCutoffHz * 1.5), ltiTaps);
    } else if (ltiPreset === 'rc-decay') {
      const len = ltiTaps;
      h = new Float64Array(len);
      const tau = 1 / (2 * Math.PI * Math.max(10, ltiCutoffHz));
      let sum = 0;
      for (let i = 0; i < len; i++) {
        h[i] = Math.exp(-(i / fs) / tau);
        sum += h[i];
      }
      for (let i = 0; i < len; i++) h[i] /= sum;
    } else {
      // Dispersive multipath / nonlinear phase channel
      const len = ltiTaps;
      h = new Float64Array(len);
      h[0] = 0.65;
      h[Math.min(len - 1, Math.round(len * 0.28))] = 0.42;
      h[Math.min(len - 1, Math.round(len * 0.62))] = -0.25;
    }

    const conv = convolveLinear(workingSignal, h, compensateDelay);
    const resp = computeFilterResponse(h, fs, 256);
    return { h, conv, resp };
  }, [ltiPreset, ltiCutoffHz, ltiTaps, compensateDelay, workingSignal, fs]);

  // --- F. Random Processes ---
  const randomData = useMemo(() => {
    const randN = createGaussianRng(1337);
    const x = new Float64Array(rvCount);
    for (let i = 0; i < rvCount; i++) {
      x[i] = rvMean + rvStd * randN();
    }
    const filtered = applyFreqFilter(x, fs, {
      type: 'lowpass',
      fHigh: Math.min(fs * 0.48, noiseFilterCutoff),
      transitionHz: 40,
    });

    // Empirical mean & variance (first half vs second half for WSS check)
    let sum1 = 0;
    let sum2 = 0;
    const half = Math.floor(rvCount / 2);
    for (let i = 0; i < half; i++) sum1 += x[i];
    for (let i = half; i < rvCount; i++) sum2 += x[i];
    const mean1 = sum1 / half;
    const mean2 = sum2 / (rvCount - half);
    const empMean = (sum1 + sum2) / rvCount;
    let varSum = 0;
    for (let i = 0; i < rvCount; i++) varSum += (x[i] - empMean) ** 2;
    const empVar = varSum / rvCount;

    // Histogram (32 bins across [mean - 4*std, mean + 4*std])
    const numBins = 32;
    const minX = rvMean - 4 * rvStd;
    const maxX = rvMean + 4 * rvStd;
    const binW = (maxX - minX) / numBins;
    const binCenters = new Float64Array(numBins);
    const histPdf = new Float64Array(numBins);
    const theoPdf = new Float64Array(numBins);

    for (let i = 0; i < rvCount; i++) {
      const b = Math.floor((x[i] - minX) / binW);
      if (b >= 0 && b < numBins) histPdf[b] += 1;
    }
    for (let b = 0; b < numBins; b++) {
      const cx = minX + (b + 0.5) * binW;
      binCenters[b] = cx;
      histPdf[b] = histPdf[b] / (rvCount * binW);
      theoPdf[b] =
        (1 / (rvStd * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * ((cx - rvMean) / rvStd) ** 2);
    }

    // Autocorrelation R_X(tau) for lags -40..+40
    const maxLag = 40;
    const lags = new Float64Array(2 * maxLag + 1);
    const acfRaw = new Float64Array(2 * maxLag + 1);
    const acfFilt = new Float64Array(2 * maxLag + 1);
    for (let l = -maxLag; l <= maxLag; l++) {
      const idx = l + maxLag;
      lags[idx] = l;
      let sRaw = 0;
      let sFilt = 0;
      const absL = Math.abs(l);
      const count = rvCount - absL;
      for (let i = 0; i < count; i++) {
        sRaw += x[i] * x[i + absL];
        sFilt += filtered[i] * filtered[i + absL];
      }
      acfRaw[idx] = sRaw / count;
      acfFilt[idx] = sFilt / count;
    }

    const psdFilt = computeSpectrum(filtered, fs, { window: 'hann' });
    return {
      x,
      filtered,
      empMean,
      empVar,
      mean1,
      mean2,
      binCenters,
      histPdf,
      theoPdf,
      lags,
      acfRaw,
      acfFilt,
      psdFilt,
      qVal: qFunction(qArgX),
    };
  }, [rvMean, rvStd, rvCount, fs, noiseFilterCutoff, qArgX]);

  const refPeak = useMemo(() => Math.max(1, computeSignalMetrics(workingSignal, fs).peakAbs), [workingSignal, fs]);

  const videoStageFrames = useMemo(() => {
    if (signalCfg.sourceKind !== 'video' || !videoMedia || !videoMedia.frames.length) return null;
    const fr = videoMedia.frames[Math.max(0, Math.min(videoMedia.frames.length - 1, selectedVideoFrameIdx))];
    const nPx = fr.luminance.length;
    const reconLum = waveformToRasterLuminance(samplingData.reconstructed, nPx, VIDEO_OSR);
    const quantLum = waveformToRasterLuminance(samplingData.quantized, nPx, VIDEO_OSR);
    const ltiLum = waveformToRasterLuminance(ltiData.conv.output, nPx, VIDEO_OSR);
    const origRgba = reconstructFrameFromLuminance(fr.luminance, fr.width, fr.height);
    const reconRgba = reconstructFrameFromLuminance(reconLum, fr.width, fr.height);
    const quantRgba = reconstructFrameFromLuminance(quantLum, fr.width, fr.height);
    const ltiRgba = reconstructFrameFromLuminance(ltiLum, fr.width, fr.height);
    return {
      fr,
      origRgba,
      reconRgba,
      quantRgba,
      ltiRgba,
      reconPsnr: computeFramePsnr(fr.luminance, reconLum).psnrDb,
      quantPsnr: computeFramePsnr(fr.luminance, quantLum).psnrDb,
      ltiPsnr: computeFramePsnr(fr.luminance, ltiLum).psnrDb,
    };
  }, [signalCfg.sourceKind, videoMedia, selectedVideoFrameIdx, samplingData.reconstructed, samplingData.quantized, ltiData.conv.output]);

  return (
    <div className="space-y-4">
      {/* Sub-module Switcher */}
      <div className="flex flex-wrap items-center gap-1.5 p-1 bg-white border border-slate-200 rounded-lg">
        {[
          { id: 'sampling', label: 'A. Sampling & Quantization' },
          { id: 'fourier', label: 'B. Fourier & PSD' },
          { id: 'hilbert', label: 'C. Hilbert & Analytic' },
          { id: 'phasor', label: 'D. Harmonic Phasors' },
          { id: 'lti', label: 'E. LTI Convolution' },
          { id: 'random', label: 'F. Random Processes' },
        ].map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => setModuleTab(m.id as AnalysisModule)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
              moduleTab === m.id ? 'bg-blue-600 text-white' : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            {m.label}
          </button>
        ))}
      </div>

      {moduleTab === 'sampling' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <StickyControlPanel className="lg:col-span-4 space-y-4">
            <CollapsibleSection title="Sampling & ADC Controls" subtitle="Nyquist Theorem">
              <div className="space-y-4">
                <PanelResetRow onReset={resetSamplingPanel} />
                <ParameterSlider
                  label="Downsampled Rate (f_s')"
                  value={targetSampleFs}
                  min={Math.max(20, Math.round(activeSignal.fundamentalFreq * 0.6))}
                  max={fs}
                  step={Math.max(5, Math.round(fs / 200))}
                  unit="Hz"
                  hint={`Recommended Nyquist ≥ ${nyquistRec} Hz (2.5 × BW).`}
                  onChange={setTargetSampleFs}
                />
                <button
                  type="button"
                  onClick={() => setTargetSampleFs(Math.min(fs, nyquistRec * 2))}
                  className="w-full py-1.5 px-3 text-xs font-medium bg-blue-50 text-blue-700 border border-blue-200 rounded hover:bg-blue-100"
                >
                  Apply Recommended f_s = {Math.min(fs, nyquistRec * 2)} Hz
                </button>
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">Reconstruction Filter</label>
                  <select
                    value={reconMode}
                    onChange={(e) => setReconMode(e.target.value as typeof reconMode)}
                    className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
                  >
                    <option value="ideal-sinc">Ideal Sinc Interpolation</option>
                    <option value="practical-lpf">Practical Low-Pass Filter</option>
                    <option value="sample-hold">Zero-Order Sample & Hold</option>
                  </select>
                </div>
                <ParameterSlider
                  label="ADC Resolution (N bits)"
                  value={quantBits}
                  min={2}
                  max={16}
                  step={1}
                  unit="bits"
                  hint={`Uniform quantizer with ${Math.pow(2, quantBits)} levels.`}
                  onChange={setQuantBits}
                />
              </div>
            </CollapsibleSection>
          </StickyControlPanel>
          <div className="lg:col-span-8 space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <MetricTile
                label="Effective f_s'"
                value={samplingData.actualFs.toFixed(0)}
                unit="Hz"
                tone={samplingData.isAliased ? 'critical' : 'nominal'}
                subtext={samplingData.isAliased ? '▲ ALIASED (< 2·BW)' : '● Nyquist Satisfied'}
              />
              <MetricTile label="Nyquist Rate (2·BW)" value={(2 * activeSignal.estimatedBandwidth).toFixed(0)} unit="Hz" />
              <MetricTile label="Measured SQNR" value={samplingData.measuredSqnrDb.toFixed(1)} unit="dB" />
              <MetricTile label="Theory 6.02N+1.76" value={samplingData.theoreticalSqnrDb.toFixed(1)} unit="dB" />
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-700">Stage Audio Comparison</span>
              <div className="flex flex-wrap items-center gap-1.5">
                <StageAudioButton stageId="sa-orig" label="Original" samples={workingSignal} sampleRate={fs} referencePeak={refPeak} />
                <StageAudioButton stageId="sa-sh" label="Sample & Hold" samples={samplingData.sampleHold} sampleRate={fs} referencePeak={refPeak} />
                <StageAudioButton stageId="sa-recon" label="Reconstructed" samples={samplingData.reconstructed} sampleRate={fs} referencePeak={refPeak} variant="primary" />
                <StageAudioButton stageId="sa-quant" label={`Quantized (${quantBits}-bit)`} samples={samplingData.quantized} sampleRate={fs} referencePeak={refPeak} />
                <StageAudioButton stageId="sa-qerr" label="Quantization Error" samples={samplingData.qError} sampleRate={fs} />
                <button
                  type="button"
                  onClick={() =>
                    audioMonitor.playSequence([
                      { id: 'sa-orig', samples: workingSignal, sampleRate: fs, referencePeak: refPeak },
                      { id: 'sa-quant', samples: samplingData.quantized, sampleRate: fs, referencePeak: refPeak },
                      { id: 'sa-recon', samples: samplingData.reconstructed, sampleRate: fs, referencePeak: refPeak },
                    ])
                  }
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium rounded bg-slate-900 text-white hover:bg-slate-800 whitespace-nowrap"
                >
                  <Play className="w-3 h-3" /> Compare Orig → Quant → Recon
                </button>
              </div>
            </div>

            {videoStageFrames && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 bg-white border border-slate-200 rounded-lg p-3">
                <StageVideoPreview title="Original Luminance Frame" caption={`Frame #${videoStageFrames.fr.index + 1}`} rgba={videoStageFrames.origRgba} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} />
                <StageVideoPreview title="Sampled & Reconstructed Frame" caption={`${reconMode} @ ${samplingData.actualFs.toFixed(0)} Hz`} rgba={videoStageFrames.reconRgba} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} psnrDb={videoStageFrames.reconPsnr} />
                <StageVideoPreview title={`${quantBits}-bit Quantized Frame`} caption={`${Math.pow(2, quantBits)} luminance levels`} rgba={videoStageFrames.quantRgba} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} psnrDb={videoStageFrames.quantPsnr} />
              </div>
            )}

            <SignalPlot
              title="Sampling, Aliasing & Reconstruction"
              stageLabel={`f_s' = ${samplingData.actualFs.toFixed(0)} Hz · ${reconMode}`}
              traces={[
                { id: 'orig', label: 'Original Reference', data: workingSignal, color: signalColor('carrier', theme), dashed: true },
                { id: 'recon', label: 'Reconstructed', data: samplingData.reconstructed, color: signalColor('recovered', theme) },
                { id: 'sh', label: 'Sample & Hold', data: samplingData.sampleHold, color: signalColor('modulated', theme), lineWidth: 1.1 },
              ]}
              sampleRate={fs}
              xLabel="Time"
              xUnit="s"
              yLabel="Amplitude"
              yUnit="V"
            />

            <SignalPlot
              title={`ADC Quantization (${quantBits}-bit, Δ = ${samplingData.qStep.toFixed(4)} V)`}
              stageLabel="Quantized Signal vs Quantization Error e_q(t)"
              traces={[
                { id: 'q', label: 'Quantized x_q(t)', data: samplingData.quantized, color: signalColor('recovered', theme) },
                { id: 'err', label: 'Error e_q(t)', data: samplingData.qError, color: signalColor('error', theme) },
              ]}
              sampleRate={fs}
              xLabel="Time"
              xUnit="s"
              yLabel="Amplitude"
              yUnit="V"
              height={210}
            />
          </div>
        </div>
      )}

      {moduleTab === 'fourier' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <StickyControlPanel className="lg:col-span-4 space-y-4">
            <CollapsibleSection title="Fourier Transform Settings" subtitle="Exact Bluestein / Radix-2 DFT">
              <div className="space-y-3">
                <PanelResetRow onReset={resetFourierPanel} />
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">Analysis Window</label>
                  <select
                    value={fftWindow}
                    onChange={(e) => setFftWindow(e.target.value as WindowType)}
                    className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
                  >
                    <option value="rect">Rectangular (No Window)</option>
                    <option value="hann">Hann</option>
                    <option value="hamming">Hamming</option>
                    <option value="blackman">Blackman</option>
                  </select>
                </div>
                <label className="flex items-center gap-2 text-xs text-slate-700">
                  <input type="checkbox" checked={twoSided} onChange={(e) => setTwoSided(e.target.checked)} />
                  Display Two-Sided Spectrum (-f_s/2 to +f_s/2)
                </label>
                <div className="bg-slate-50 border border-slate-200 rounded p-2.5 text-xs space-y-1">
                  <div className="font-semibold text-slate-800">Dominant Harmonics / Peaks</div>
                  <div className="max-h-48 overflow-y-auto font-mono text-[11px] space-y-1">
                    {fourierData.spec.dominantPeaks.map((pk, idx) => (
                      <div key={idx} className="flex justify-between text-slate-600">
                        <span>{pk.freq.toFixed(1)} Hz</span>
                        <span>{pk.mag.toFixed(3)} V ({pk.phaseDeg.toFixed(0)}°)</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </CollapsibleSection>
          </StickyControlPanel>
          <div className="lg:col-span-8 space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <MetricTile label="FFT Points (N)" value={`${n}`} />
              <MetricTile label="Freq Resolution Δf" value={fourierData.spec.df.toFixed(2)} unit="Hz" />
              <MetricTile label="Max IFFT Error" value={fourierData.maxErr.toExponential(2)} unit="V" tone="nominal" />
              <MetricTile label="99% Power BW" value={activeSignal.estimatedBandwidth.toFixed(1)} unit="Hz" />
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-3 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-700">Fourier & Inverse Transform Audio</span>
              <div className="flex flex-wrap gap-1.5">
                <StageAudioButton stageId="ft-orig" label="Original x(t)" samples={workingSignal} sampleRate={fs} referencePeak={refPeak} />
                <StageAudioButton stageId="ft-ifft" label="IFFT{X(f)}" samples={fourierData.inv} sampleRate={fs} referencePeak={refPeak} variant="primary" />
              </div>
            </div>
            <SignalPlot
              title="Fourier Magnitude Spectrum |X(f)|"
              stageLabel={twoSided ? 'Two-Sided Amplitude Spectrum' : 'Single-Sided Amplitude Spectrum'}
              traces={[
                { id: 'mag', label: '|X(f)| (V)', data: fourierData.spec.magnitude, color: signalColor('spectrum', theme) },
              ]}
              xValues={fourierData.spec.frequencies}
              xLabel="Frequency"
              xUnit="Hz"
              yLabel="Magnitude"
              yUnit="V"
              xMinInit={twoSided ? -Math.min(fs / 2, Math.max(400, activeSignal.estimatedBandwidth * 4)) : 0}
              xMaxInit={Math.min(fs / 2, Math.max(400, activeSignal.estimatedBandwidth * 4))}
              height={220}
            />
            <SignalPlot
              title="Power Spectral Density (PSD)"
              stageLabel={twoSided ? 'Two-Sided PSD (Parseval Normalized)' : 'Single-Sided PSD (Parseval Normalized)'}
              traces={[
                { id: 'psd', label: 'PSD (dBW/Hz)', data: fourierData.spec.psdDb, color: signalColor('spectrum', theme) },
              ]}
              xValues={fourierData.spec.frequencies}
              xLabel="Frequency"
              xUnit="Hz"
              yLabel="PSD"
              yUnit="dBW/Hz"
              xMinInit={twoSided ? -Math.min(fs / 2, Math.max(400, activeSignal.estimatedBandwidth * 4)) : 0}
              xMaxInit={Math.min(fs / 2, Math.max(400, activeSignal.estimatedBandwidth * 4))}
              height={200}
            />
            <SignalPlot
              title="Inverse Fourier Transform (IFFT) Verification"
              stageLabel="Original x(t) vs IFFT{X(f)}"
              traces={[
                { id: 'orig', label: 'Original x(t)', data: workingSignal, color: signalColor('message', theme), dashed: true },
                { id: 'inv', label: 'IFFT Reconstructed', data: fourierData.inv, color: signalColor('recovered', theme) },
              ]}
              sampleRate={fs}
              xLabel="Time"
              xUnit="s"
              yLabel="Amplitude"
              yUnit="V"
              height={200}
            />
          </div>
        </div>
      )}

      {moduleTab === 'hilbert' && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <MetricTile label="Analytic Samples" value={`${hilbertData.real.length}`} />
            <MetricTile label="Mean Envelope" value={computeSignalMetrics(hilbertData.envelope, fs).meanDc.toFixed(3)} unit="V" />
            <MetricTile label="Peak Envelope" value={computeSignalMetrics(hilbertData.envelope, fs).peakAbs.toFixed(3)} unit="V" />
            <MetricTile label="Mean Inst. Freq" value={computeSignalMetrics(hilbertData.instFreqHz, fs).meanDc.toFixed(1)} unit="Hz" />
          </div>
          <div className="bg-white border border-slate-200 rounded-lg p-3 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-slate-700">Analytic Signal Audio Monitoring</span>
            <div className="flex flex-wrap gap-1.5">
              <StageAudioButton stageId="ht-orig" label="Original x(t)" samples={hilbertData.real} sampleRate={fs} referencePeak={refPeak} />
              <StageAudioButton stageId="ht-imag" label="Hilbert x̂(t) (-90°)" samples={hilbertData.hilbert} sampleRate={fs} referencePeak={refPeak} variant="primary" />
            </div>
          </div>
          <SignalPlot
            title="Hilbert Transform & Analytic Signal Envelope"
            stageLabel="z(t) = x(t) + j·x̂(t)"
            traces={[
              { id: 're', label: 'Original x(t)', data: hilbertData.real, color: signalColor('message', theme) },
              { id: 'im', label: 'Hilbert x̂(t)', data: hilbertData.hilbert, color: signalColor('aux2', theme) },
              { id: 'env', label: 'Envelope |z(t)|', data: hilbertData.envelope, color: signalColor('envelope', theme), lineWidth: 2 },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
          />
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            <SignalPlot
              title="Instantaneous Phase φ(t)"
              stageLabel="Unwrapped arg(z(t))"
              traces={[{ id: 'ph', label: 'φ(t)', data: hilbertData.instPhaseRad, color: signalColor('theory', theme) }]}
              sampleRate={fs}
              xLabel="Time"
              xUnit="s"
              yLabel="Phase"
              yUnit="rad"
              height={210}
            />
            <SignalPlot
              title="Instantaneous Frequency f_i(t)"
              stageLabel="(1/2π) dφ/dt"
              traces={[{ id: 'if', label: 'f_i(t)', data: hilbertData.instFreqHz, color: signalColor('modulated', theme) }]}
              sampleRate={fs}
              xLabel="Time"
              xUnit="s"
              yLabel="Frequency"
              yUnit="Hz"
              height={210}
            />
          </div>
        </div>
      )}

      {moduleTab === 'phasor' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <StickyControlPanel className="lg:col-span-4 space-y-4">
            <CollapsibleSection title="Phasor Time Scrubber" subtitle="Harmonic Decomposition">
              <div className="space-y-4">
                <PanelResetRow onReset={resetPhasorPanel} />
                <ParameterSlider
                  label="Observation Instant (t)"
                  value={phasorTime}
                  min={0}
                  max={activeSignal.duration}
                  step={0.0005}
                  unit="s"
                  onChange={setPhasorTime}
                />
                <button
                  type="button"
                  onClick={() => setPhasorRunning((r) => !r)}
                  className="w-full py-2 px-3 text-xs font-medium bg-slate-900 text-white rounded hover:bg-slate-800"
                >
                  {phasorRunning ? 'Pause Phasor Rotation' : 'Animate Phasor Rotation'}
                </button>
                <div className="space-y-1.5 text-xs font-mono">
                  {phasorComponents.map((c, idx) => (
                    <div key={idx} className="flex items-center justify-between border-b border-slate-100 py-1">
                      <span className="flex items-center gap-1.5">
                        <span className="w-2.5 h-2.5 rounded-full inline-block" style={{ backgroundColor: c.color }} />
                        {c.freqHz.toFixed(1)} Hz
                      </span>
                      <span>
                        {c.magnitude.toFixed(3)} V ∠ {c.phaseDeg.toFixed(1)}°
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </CollapsibleSection>
          </StickyControlPanel>
          <div className="lg:col-span-8 flex flex-col sm:flex-row gap-4 items-start">
            <PhasorCanvas
              title="Rotating Harmonic Phasors & Tip-to-Tail Sum"
              components={phasorComponents}
              timeSec={phasorTime}
              size={310}
            />
            <div className="flex-1 w-full">
              <SignalPlot
                title="Input Signal with Current Phasor Instant"
                stageLabel={`t = ${phasorTime.toFixed(4)} s`}
                traces={[{ id: 'sig', label: 'x(t)', data: workingSignal, color: signalColor('message', theme) }]}
                sampleRate={fs}
                xLabel="Time"
                xUnit="s"
                yLabel="Amplitude"
                yUnit="V"
                height={310}
                markers={[{ x: phasorTime, label: 't', color: signalColor('envelope', theme) }]}
              />
            </div>
          </div>
        </div>
      )}

      {moduleTab === 'lti' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <StickyControlPanel className="lg:col-span-4 space-y-4">
            <CollapsibleSection title="LTI System Configuration" subtitle="y(t) = x(t) * h(t)">
              <div className="space-y-3">
                <PanelResetRow onReset={resetLtiPanel} />
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">System Impulse Response h(t)</label>
                  <select
                    value={ltiPreset}
                    onChange={(e) => setLtiPreset(e.target.value as typeof ltiPreset)}
                    className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
                  >
                    <option value="lpf">Linear-Phase Sinc Low-Pass Filter</option>
                    <option value="rc-decay">Causal 1st-Order RC Low-Pass (Phase Distortion)</option>
                    <option value="bpf">Band-Pass Filter</option>
                    <option value="dispersive">Dispersive Multipath Channel (Amplitude + Group Delay)</option>
                  </select>
                </div>
                <ParameterSlider
                  label="Cutoff / Center Freq"
                  value={ltiCutoffHz}
                  min={20}
                  max={Math.round(fs * 0.4)}
                  step={10}
                  unit="Hz"
                  onChange={setLtiCutoffHz}
                />
                <ParameterSlider
                  label="Impulse Length (M taps)"
                  value={ltiTaps}
                  min={15}
                  max={151}
                  step={2}
                  unit="samples"
                  onChange={setLtiTaps}
                />
                <label className="flex items-center gap-2 text-xs text-slate-700">
                  <input
                    type="checkbox"
                    checked={compensateDelay}
                    onChange={(e) => setCompensateDelay(e.target.checked)}
                  />
                  Compensate Linear Group Delay ({ltiData.conv.delaySamples} samples)
                </label>
              </div>
            </CollapsibleSection>
          </StickyControlPanel>
          <div className="lg:col-span-8 space-y-4">
            <div className="bg-white border border-slate-200 rounded-lg p-3 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-700">LTI Input vs. Filtered Output Audio</span>
              <div className="flex flex-wrap gap-1.5">
                <StageAudioButton stageId="lti-in" label="Input x(t)" samples={workingSignal} sampleRate={fs} referencePeak={refPeak} />
                <StageAudioButton stageId="lti-out" label="Filtered y(t)" samples={ltiData.conv.output} sampleRate={fs} referencePeak={refPeak} variant="primary" />
                <button
                  type="button"
                  onClick={() =>
                    audioMonitor.playSequence([
                      { id: 'lti-in', samples: workingSignal, sampleRate: fs, referencePeak: refPeak },
                      { id: 'lti-out', samples: ltiData.conv.output, sampleRate: fs, referencePeak: refPeak },
                    ])
                  }
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium rounded bg-slate-900 text-white hover:bg-slate-800 whitespace-nowrap"
                >
                  <Play className="w-3 h-3" /> Compare Input → Output
                </button>
              </div>
            </div>
            {videoStageFrames && (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 bg-white border border-slate-200 rounded-lg p-3">
                <StageVideoPreview title="LTI Input Frame" caption={`Frame #${videoStageFrames.fr.index + 1}`} rgba={videoStageFrames.origRgba} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} />
                <StageVideoPreview title="LTI Filtered Output Frame" caption={`${ltiPreset} · f_c = ${ltiCutoffHz} Hz`} rgba={videoStageFrames.ltiRgba} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} psnrDb={videoStageFrames.ltiPsnr} />
              </div>
            )}
            <SignalPlot
              title="LTI Convolution: Input x(t) vs Output y(t) = x(t) * h(t)"
              stageLabel={`h[n] length = ${ltiTaps} taps`}
              traces={[
                { id: 'in', label: 'Input x(t)', data: workingSignal, color: signalColor('carrier', theme), dashed: true },
                { id: 'out', label: 'Output y(t)', data: ltiData.conv.output, color: signalColor('recovered', theme) },
              ]}
              sampleRate={fs}
              xLabel="Time"
              xUnit="s"
              yLabel="Amplitude"
              yUnit="V"
            />
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <SignalPlot
                title="Impulse Response h[n]"
                stageLabel="Discrete-Time Kernel"
                traces={[{ id: 'h', label: 'h[n]', data: ltiData.h, color: signalColor('recovered', theme) }]}
                sampleRate={fs}
                xLabel="Time"
                xUnit="s"
                yLabel="h[n]"
                yUnit=""
                stemMode
                height={200}
              />
              <SignalPlot
                title="Frequency Response |H(f)| & Group Delay τ_g(f)"
                stageLabel="Amplitude & Phase Distortion"
                traces={[
                  { id: 'hmag', label: '|H(f)|', data: ltiData.resp.magnitude, color: signalColor('spectrum', theme) },
                  { id: 'gd', label: 'τ_g (ms)', data: ltiData.resp.groupDelaySec.map((v) => v * 1000), color: signalColor('error', theme) },
                ]}
                xValues={ltiData.resp.frequencies}
                xLabel="Frequency"
                xUnit="Hz"
                yLabel="Gain / Delay"
                yUnit="lin / ms"
                xMinInit={0}
                xMaxInit={Math.min(fs / 2, Math.max(800, ltiCutoffHz * 3))}
                height={200}
              />
            </div>
          </div>
        </div>
      )}

      {moduleTab === 'random' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <StickyControlPanel className="lg:col-span-4 space-y-4">
            <CollapsibleSection title="Gaussian Random Process & Q(x)" subtitle="WSS & Filtered Noise">
              <div className="space-y-4">
                <PanelResetRow onReset={resetRandomPanel} />
                <ParameterSlider label="Mean (μ)" value={rvMean} min={-2} max={2} step={0.1} unit="V" onChange={setRvMean} />
                <ParameterSlider label="Std Deviation (σ)" value={rvStd} min={0.1} max={3} step={0.1} unit="V" onChange={setRvStd} />
                <ParameterSlider label="Realization Length" value={rvCount} min={256} max={8192} step={256} unit="samples" onChange={setRvCount} />
                <ParameterSlider label="Noise LPF Cutoff" value={noiseFilterCutoff} min={100} max={Math.round(fs * 0.45)} step={100} unit="Hz" onChange={setNoiseFilterCutoff} />
                <ParameterSlider
                  label="Q-Function Argument (x)"
                  value={qArgX}
                  min={0}
                  max={5}
                  step={0.1}
                  unit="σ"
                  hint={`Tail probability P(Z > ${qArgX.toFixed(1)}) = Q(${qArgX.toFixed(1)}) = ${randomData.qVal.toExponential(3)}`}
                  onChange={setQArgX}
                />
              </div>
            </CollapsibleSection>
          </StickyControlPanel>
          <div className="lg:col-span-8 space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <MetricTile label="Sample Mean E[X]" value={randomData.empMean.toFixed(3)} unit="V" subtext={`Half1: ${randomData.mean1.toFixed(2)} / Half2: ${randomData.mean2.toFixed(2)}`} />
              <MetricTile label="Sample Variance σ²" value={randomData.empVar.toFixed(3)} unit="V²" subtext={`Theory σ² = ${(rvStd * rvStd).toFixed(3)}`} />
              <MetricTile label="Gaussian Q(x)" value={randomData.qVal.toExponential(2)} />
              <MetricTile label="WSS Verification" value="Mean & ACF Invariant" tone="nominal" />
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-3 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-700">Random Noise Realization Audio</span>
              <div className="flex flex-wrap gap-1.5">
                <StageAudioButton stageId="rv-white" label="White Gaussian Noise" samples={randomData.x} sampleRate={fs} />
                <StageAudioButton stageId="rv-filt" label={`LPF Colored (${noiseFilterCutoff} Hz)`} samples={randomData.filtered} sampleRate={fs} variant="primary" />
              </div>
            </div>
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <SignalPlot
                title="Gaussian PDF: Theoretical vs Empirical Histogram"
                stageLabel={`N(${rvMean.toFixed(1)}, ${(rvStd * rvStd).toFixed(2)})`}
                traces={[
                  { id: 'theo', label: 'Theoretical f_X(x)', data: randomData.theoPdf, color: signalColor('theory', theme) },
                  { id: 'hist', label: 'Empirical PDF', data: randomData.histPdf, color: signalColor('channel', theme), dashed: true },
                ]}
                xValues={randomData.binCenters}
                xLabel="Amplitude x"
                xUnit="V"
                yLabel="Density"
                yUnit="1/V"
                height={220}
              />
              <SignalPlot
                title="Autocorrelation R_X(τ)"
                stageLabel="White Noise Impulse vs Filtered Noise"
                traces={[
                  { id: 'acfR', label: 'White R_X(τ)', data: randomData.acfRaw, color: signalColor('noise', theme) },
                  { id: 'acfF', label: 'Filtered R_Y(τ)', data: randomData.acfFilt, color: signalColor('recovered', theme) },
                ]}
                xValues={randomData.lags}
                xLabel="Lag τ"
                xUnit="samples"
                yLabel="R_X(τ)"
                yUnit="V²"
                height={220}
              />
            </div>
            <SignalPlot
              title="Filtered Noise PSD S_Y(f) = |H(f)|² · N₀/2"
              stageLabel={`LPF Cutoff = ${noiseFilterCutoff} Hz`}
              traces={[{ id: 'psdf', label: 'Filtered Noise PSD (dBW/Hz)', data: randomData.psdFilt.psdDb, color: signalColor('noise', theme) }]}
              xValues={randomData.psdFilt.frequencies}
              xLabel="Frequency"
              xUnit="Hz"
              yLabel="PSD"
              yUnit="dBW/Hz"
              height={200}
            />
          </div>
        </div>
      )}

      <TheoryCard
        title="Signal Analysis Mathematical Foundations"
        equation="x_a(t) = x(t) + j·H{x(t)},   y(t) = ∫ x(τ)h(t - τ)dτ,   S_Y(f) = |H(f)|² S_X(f)"
        variables="H{x}: Hilbert transform, h(t): impulse response, S_X(f): power spectral density, Q(x): Gaussian tail integral"
        explanation="Sampling requires f_s ≥ 2B to avoid spectral folding (aliasing). The Hilbert transform shifts every positive-frequency component by -90°, forming the analytic signal whose magnitude equals the instantaneous envelope. LTI filtering shapes both deterministic signals via convolution and random noise PSDs via |H(f)|²."
      />
    </div>
  );
};
