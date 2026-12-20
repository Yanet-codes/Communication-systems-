import React, { useMemo, useState } from 'react';
import { Play, Plus, RefreshCw, Trash2 } from 'lucide-react';
import { useSim } from '../../context/SimContext';
import { computeEffectiveMessageFreqHz, demodulateAmByMethod, modulateAm } from '../../dsp/amModulation';
import { demodulateAngle, modulateAngle } from '../../dsp/angleModulation';
import { audioMonitor, extractBasebandMonitorFromPassband } from '../../dsp/audioMonitor';
import { applyChannelAndNoise, BOLTZMANN_K, computeFriisNoiseFigure } from '../../dsp/channelNoise';
import { computeSpectrum } from '../../dsp/fft';
import { applyTxImpairments } from '../../dsp/impairments';
import { computeReconstructionMetrics } from '../../dsp/performance';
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
import { SignalPlot } from '../plots/SignalPlot';
import { CollapsibleSection, IdealConditionsButton, MetricTile, PanelResetRow, ParameterSlider, StickyControlPanel, TheoryCard } from '../ui/LabPrimitives';
import { StageAudioButton, StageVideoPreview } from '../ui/StageOutputCard';
import { useTheme } from '../../theme/ThemeContext';
import { signalColor } from '../../theme/palette';

const INITIAL_TEST_SIGNAL_MODE: 'modulated' | 'baseband' = 'modulated';

export const ChannelNoiseLab: React.FC = () => {
  const {
    activeSignal,
    modFamily,
    amCfg,
    angleCfg,
    channelCfg,
    setChannelCfg,
    rxArchCfg,
    setRxArchCfg,
    resetChannel,
    resetChannelPanelA,
    resetChannelPanelB,
    resetChannelPanelCD,
    resetChannelTxPanel,
    resetChannelRxPanel,
    resetFriisPanel,
    applyRealisticConditions,
    videoMedia,
    selectedVideoFrameIdx,
  } = useSim();
  const { theme } = useTheme();

  const [testSignalMode, setTestSignalMode] = useState<'modulated' | 'baseband'>(INITIAL_TEST_SIGNAL_MODE);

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

  const { txSignal, modScalePeak } = useMemo(() => {
    if (testSignalMode === 'baseband') {
      return { txSignal: workingMsg, modScalePeak: 1 };
    }
    if (modFamily === 'am') {
      const m = modulateAm(workingMsg, fs, effAmCfg, activeSignal.estimatedBandwidth);
      const tx = applyTxImpairments(m.modulated, fs, channelCfg, {
        carrierHz: amCfg.carrierFrequency,
        carrierAmplitude: amCfg.carrierAmplitude,
        carrierPhaseDeg: amCfg.carrierPhaseDeg,
      });
      return { txSignal: tx, modScalePeak: m.messageScalePeak };
    }
    const m = modulateAngle(workingMsg, fs, angleCfg, activeSignal.estimatedBandwidth);
    const tx = applyTxImpairments(m.modulated, fs, channelCfg, {
      carrierHz: angleCfg.carrierFrequency,
      carrierAmplitude: angleCfg.carrierAmplitude,
      carrierPhaseDeg: angleCfg.carrierPhaseDeg,
    });
    return { txSignal: tx, modScalePeak: m.messageScalePeak };
  }, [testSignalMode, workingMsg, fs, modFamily, effAmCfg, amCfg.carrierFrequency, amCfg.carrierAmplitude, amCfg.carrierPhaseDeg, angleCfg, channelCfg, activeSignal.estimatedBandwidth]);

  const chOut = useMemo(() => applyChannelAndNoise(txSignal, fs, channelCfg), [txSignal, fs, channelCfg]);

  // Post-demodulation output signal & SNR
  const demodulatedSignal = useMemo(() => {
    if (testSignalMode === 'baseband') {
      return chOut.output;
    }
    if (modFamily === 'am') {
      return demodulateAmByMethod(
        chOut.output,
        fs,
        effAmCfg,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        modScalePeak,
        { rxCarrierGain: chOut.voltageGainLinear }
      ).recovered;
    }
    return demodulateAngle(chOut.output, fs, angleCfg, activeSignal.estimatedBandwidth, modScalePeak).recovered;
  }, [testSignalMode, chOut.output, chOut.voltageGainLinear, modFamily, effAmCfg, angleCfg, fs, activeSignal.fundamentalFreq, activeSignal.estimatedBandwidth, modScalePeak]);

  const postDemodSnrDb = useMemo(
    () => computeReconstructionMetrics(workingMsg, demodulatedSignal).measuredSnrDb,
    [workingMsg, demodulatedSignal]
  );

  const txCleanMonitor = useMemo(() => {
    if (testSignalMode === 'baseband') return chOut.cleanAttenuated;
    return extractBasebandMonitorFromPassband(
      chOut.cleanAttenuated,
      fs,
      fc,
      modFamily,
      amCfg,
      angleCfg,
      activeSignal.estimatedBandwidth,
      activeSignal.fundamentalFreq,
      modScalePeak
    );
  }, [testSignalMode, chOut.cleanAttenuated, fs, fc, modFamily, amCfg, angleCfg, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq, modScalePeak]);

  const msgPeak = useMemo(() => Math.max(1, computeSignalMetrics(workingMsg, fs).peakAbs), [workingMsg, fs]);
  const txPeak = useMemo(() => Math.max(1, computeSignalMetrics(txSignal, fs).peakAbs), [txSignal, fs]);
  const isPassbandAudible = testSignalMode === 'baseband' || fc <= 4000;

  const rxSpectrum = useMemo(() => computeSpectrum(chOut.output, fs, { window: 'hann' }), [chOut.output, fs]);
  const noiseSpectrum = useMemo(() => computeSpectrum(chOut.noiseOnly, fs, { window: 'hann' }), [chOut.noiseOnly, fs]);

  const friis = useMemo(() => computeFriisNoiseFigure(rxArchCfg.friisStages, 290), [rxArchCfg.friisStages]);

  const videoStagePreviews = useMemo(() => {
    if (!videoMedia || videoMedia.frames.length === 0) return null;
    const idx = Math.max(0, Math.min(videoMedia.frames.length - 1, selectedVideoFrameIdx));
    const frame = videoMedia.frames[idx];
    const w = frame.width;
    const h = frame.height;
    const scanFs = VIDEO_WAVEFORM_SAMPLE_RATE;
    const wave = rasterLuminanceToWaveform(frame.luminance, VIDEO_OSR);
    const bw = Math.max(100, computeSignalMetrics(wave, scanFs).bandwidth99, VIDEO_PIXEL_RATE_HZ * 0.45);

    let frameTx: Float64Array = wave;
    let frameScale = 1;
    if (testSignalMode === 'modulated') {
      if (modFamily === 'am') {
        const m = modulateAm(wave, scanFs, effAmCfg, bw);
        frameTx = applyTxImpairments(m.modulated, scanFs, channelCfg, {
          carrierHz: amCfg.carrierFrequency,
          carrierAmplitude: amCfg.carrierAmplitude,
          carrierPhaseDeg: amCfg.carrierPhaseDeg,
        });
        frameScale = m.messageScalePeak;
      } else {
        const m = modulateAngle(wave, scanFs, angleCfg, bw);
        frameTx = applyTxImpairments(m.modulated, scanFs, channelCfg, {
          carrierHz: angleCfg.carrierFrequency,
          carrierAmplitude: angleCfg.carrierAmplitude,
          carrierPhaseDeg: angleCfg.carrierPhaseDeg,
        });
        frameScale = m.messageScalePeak;
      }
    }

    const frameCh = applyChannelAndNoise(frameTx, scanFs, channelCfg);
    let recWave: Float64Array;
    if (testSignalMode === 'baseband') {
      recWave = frameCh.output;
    } else if (modFamily === 'am') {
      const frameEffFreq = computeEffectiveMessageFreqHz(wave, scanFs, Math.max(20, h * 2));
      recWave = demodulateAmByMethod(
        frameCh.output,
        scanFs,
        effAmCfg,
        bw,
        frameEffFreq,
        frameScale,
        { rxCarrierGain: frameCh.voltageGainLinear }
      ).recovered;
    } else {
      recWave = demodulateAngle(frameCh.output, scanFs, angleCfg, bw, frameScale).recovered;
    }

    const recLum = waveformToRasterLuminance(recWave, frame.luminance.length, VIDEO_OSR);
    const psnr = computeFramePsnr(frame.luminance, recLum).psnrDb;
    return {
      frameIndex: idx,
      timestamp: frame.timestamp,
      width: w,
      height: h,
      cleanRgba: reconstructFrameFromLuminance(frame.luminance, w, h),
      cleanAttenRgba: renderSignalAsRasterRgba(frameCh.cleanAttenuated, w, h),
      noisyChRgba: renderSignalAsRasterRgba(frameCh.output, w, h),
      demodRgba: reconstructFrameFromLuminance(recLum, w, h),
      psnrDb: psnr,
    };
  }, [videoMedia, selectedVideoFrameIdx, testSignalMode, modFamily, effAmCfg, amCfg.carrierFrequency, amCfg.carrierAmplitude, amCfg.carrierPhaseDeg, angleCfg, channelCfg]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Left Column: All Channel & Noise Controls */}
      <StickyControlPanel className="lg:col-span-4 space-y-4">
        <CollapsibleSection
          title="A. Gain, Attenuation & Outage"
          subtitle="Channel Link Budget"
          action={
            <div className="flex flex-wrap items-center gap-1.5">
              <IdealConditionsButton compact />
              <button
                type="button"
                onClick={applyRealisticConditions}
                className="inline-flex items-center gap-1.5 rounded-md border font-medium transition-colors whitespace-nowrap px-2.5 py-1 text-xs bg-white text-slate-700 border-slate-300 hover:bg-slate-50 hover:border-slate-400"
                title="Apply realistic transmitter, channel, and receiver impairments to the shared channel"
              >
                Realistic Conditions
              </button>
              <button type="button" onClick={resetChannel} className="text-xs text-slate-500 hover:text-slate-900">
                Reset Channel
              </button>
            </div>
          }
        >
          <div className="space-y-3">
            <PanelResetRow
              onReset={() => {
                resetChannelPanelA();
                setTestSignalMode(INITIAL_TEST_SIGNAL_MODE);
              }}
            />
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
              <button
                type="button"
                onClick={() => setTestSignalMode('modulated')}
                className={`py-1 text-xs font-medium rounded ${
                  testSignalMode === 'modulated' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                }`}
              >
                Modulated RF Signal
              </button>
              <button
                type="button"
                onClick={() => setTestSignalMode('baseband')}
                className={`py-1 text-xs font-medium rounded ${
                  testSignalMode === 'baseband' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                }`}
              >
                Baseband Message
              </button>
            </div>

            <ParameterSlider
              label="Channel Attenuation (L)"
              value={channelCfg.attenuationDb}
              min={0}
              max={60}
              step={1}
              unit="dB"
              onChange={(v) => setChannelCfg((p) => ({ ...p, attenuationDb: v }))}
            />
            <ParameterSlider
              label="Channel Amplifier Gain (G)"
              value={channelCfg.gainDb}
              min={-20}
              max={40}
              step={1}
              unit="dB"
              onChange={(v) => setChannelCfg((p) => ({ ...p, gainDb: v }))}
            />
            <label className="flex items-center gap-2 text-xs font-medium text-rose-700">
              <input
                type="checkbox"
                checked={channelCfg.outage}
                onChange={(e) => setChannelCfg((p) => ({ ...p, outage: e.target.checked }))}
              />
              Simulate Channel Outage (Zero Gain G = 0)
            </label>
          </div>
        </CollapsibleSection>

        <CollapsibleSection
          title="B. Additive Noise & Interference"
          subtitle="7 Models"
          action={
            <button
              type="button"
              onClick={() => setChannelCfg((p) => ({ ...p, noiseSeed: Math.floor(Math.random() * 100000) }))}
              title="New Random Noise Realization"
              className="text-xs text-blue-600 hover:text-blue-800 flex items-center gap-1"
            >
              <RefreshCw className="w-3 h-3" /> Reseed
            </button>
          }
        >
          <div className="space-y-3 text-xs">
            <PanelResetRow onReset={resetChannelPanelB} />
            {/* AWGN */}
            <div className="border-b border-slate-100 pb-2.5 space-y-2">
              <label className="flex items-center gap-2 font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={channelCfg.awgnEnabled}
                  onChange={(e) => setChannelCfg((p) => ({ ...p, awgnEnabled: e.target.checked }))}
                />
                Additive White Gaussian Noise (AWGN)
              </label>
              {channelCfg.awgnEnabled && (
                <ParameterSlider
                  label="Target AWGN SNR"
                  value={channelCfg.awgnSnrDb}
                  min={-5}
                  max={45}
                  step={1}
                  unit="dB"
                  onChange={(v) => setChannelCfg((p) => ({ ...p, awgnSnrDb: v }))}
                />
              )}
            </div>

            {/* Thermal Noise Pn = kTB */}
            <div className="border-b border-slate-100 pb-2.5 space-y-2">
              <label className="flex items-center gap-2 font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={channelCfg.thermalEnabled}
                  onChange={(e) => setChannelCfg((p) => ({ ...p, thermalEnabled: e.target.checked }))}
                />
                Thermal Noise (P_n = k·T·B)
              </label>
              {channelCfg.thermalEnabled && (
                <>
                  <ParameterSlider
                    label="Temperature (T)"
                    value={channelCfg.thermalTempK}
                    min={50}
                    max={1200}
                    step={10}
                    unit="K"
                    onChange={(v) => setChannelCfg((p) => ({ ...p, thermalTempK: v }))}
                  />
                  <ParameterSlider
                    label="Noise Bandwidth (B)"
                    value={channelCfg.thermalBandwidthHz}
                    min={200}
                    max={20000}
                    step={200}
                    unit="Hz"
                    hint={`kTB = ${(BOLTZMANN_K * channelCfg.thermalTempK * channelCfg.thermalBandwidthHz).toExponential(3)} W`}
                    onChange={(v) => setChannelCfg((p) => ({ ...p, thermalBandwidthHz: v }))}
                  />
                </>
              )}
            </div>

            {/* Band-limited Gaussian */}
            <div className="border-b border-slate-100 pb-2.5 space-y-2">
              <label className="flex items-center gap-2 font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={channelCfg.bandLimitedNoiseEnabled}
                  onChange={(e) => setChannelCfg((p) => ({ ...p, bandLimitedNoiseEnabled: e.target.checked }))}
                />
                Band-Limited Gaussian Noise
              </label>
              {channelCfg.bandLimitedNoiseEnabled && (
                <>
                  <ParameterSlider
                    label="Noise Band Low"
                    value={channelCfg.bandLimitedLowHz}
                    min={50}
                    max={Math.round(fs * 0.4)}
                    step={50}
                    unit="Hz"
                    onChange={(v) => setChannelCfg((p) => ({ ...p, bandLimitedLowHz: v }))}
                  />
                  <ParameterSlider
                    label="Noise Band High"
                    value={channelCfg.bandLimitedHighHz}
                    min={100}
                    max={Math.round(fs * 0.48)}
                    step={50}
                    unit="Hz"
                    onChange={(v) => setChannelCfg((p) => ({ ...p, bandLimitedHighHz: v }))}
                  />
                  <ParameterSlider
                    label="Noise Power"
                    value={channelCfg.bandLimitedPowerDbw}
                    min={-40}
                    max={0}
                    step={1}
                    unit="dBW"
                    onChange={(v) => setChannelCfg((p) => ({ ...p, bandLimitedPowerDbw: v }))}
                  />
                </>
              )}
            </div>

            {/* Impulse Noise */}
            <div className="border-b border-slate-100 pb-2.5 space-y-2">
              <label className="flex items-center gap-2 font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={channelCfg.impulseEnabled}
                  onChange={(e) => setChannelCfg((p) => ({ ...p, impulseEnabled: e.target.checked }))}
                />
                Impulse Noise (Spikes)
              </label>
              {channelCfg.impulseEnabled && (
                <>
                  <ParameterSlider
                    label="Impulse Rate"
                    value={channelCfg.impulseProb * 100}
                    min={0.1}
                    max={5}
                    step={0.1}
                    unit="%"
                    onChange={(v) => setChannelCfg((p) => ({ ...p, impulseProb: v / 100 }))}
                  />
                  <ParameterSlider
                    label="Impulse Amplitude"
                    value={channelCfg.impulseAmp}
                    min={0.2}
                    max={4}
                    step={0.1}
                    unit="V"
                    onChange={(v) => setChannelCfg((p) => ({ ...p, impulseAmp: v }))}
                  />
                </>
              )}
            </div>

            {/* Colored Noise */}
            <div className="border-b border-slate-100 pb-2.5 space-y-2">
              <label className="flex items-center gap-2 font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={channelCfg.coloredNoiseEnabled}
                  onChange={(e) => setChannelCfg((p) => ({ ...p, coloredNoiseEnabled: e.target.checked }))}
                />
                Colored Noise (1/f Pink or f Violet)
              </label>
              {channelCfg.coloredNoiseEnabled && (
                <div className="space-y-2">
                  <select
                    value={channelCfg.coloredNoiseType}
                    onChange={(e) => setChannelCfg((p) => ({ ...p, coloredNoiseType: e.target.value as 'pink' | 'violet' }))}
                    className="w-full px-2 py-1 text-xs border border-slate-300 rounded bg-white"
                  >
                    <option value="pink">Pink Noise (1/f PSD)</option>
                    <option value="violet">Violet Noise (f² Differentiated PSD)</option>
                  </select>
                  <ParameterSlider
                    label="Colored Noise RMS"
                    value={channelCfg.coloredNoiseRms}
                    min={0.01}
                    max={0.8}
                    step={0.01}
                    unit="V"
                    onChange={(v) => setChannelCfg((p) => ({ ...p, coloredNoiseRms: v }))}
                  />
                </div>
              )}
            </div>

            {/* Single & Multi-tone interference */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={channelCfg.singleToneEnabled}
                  onChange={(e) => setChannelCfg((p) => ({ ...p, singleToneEnabled: e.target.checked }))}
                />
                Single-Tone CW Interference
              </label>
              {channelCfg.singleToneEnabled && (
                <>
                  <ParameterSlider
                    label="Interferer Freq"
                    value={channelCfg.singleToneFreqHz}
                    min={50}
                    max={Math.round(fs * 0.45)}
                    step={25}
                    unit="Hz"
                    onChange={(v) => setChannelCfg((p) => ({ ...p, singleToneFreqHz: v }))}
                  />
                  <ParameterSlider
                    label="Interferer Amp"
                    value={channelCfg.singleToneAmp}
                    min={0.05}
                    max={2.0}
                    step={0.05}
                    unit="V"
                    onChange={(v) => setChannelCfg((p) => ({ ...p, singleToneAmp: v }))}
                  />
                </>
              )}

              <label className="flex items-center gap-2 font-medium text-slate-800 pt-1">
                <input
                  type="checkbox"
                  checked={channelCfg.multiToneEnabled}
                  onChange={(e) => setChannelCfg((p) => ({ ...p, multiToneEnabled: e.target.checked }))}
                />
                Multi-Tone Interference
              </label>
              {channelCfg.multiToneEnabled && (
                <ParameterSlider
                  label="Multi-Tone Amp"
                  value={channelCfg.multiToneAmp}
                  min={0.05}
                  max={2.0}
                  step={0.05}
                  unit="V"
                  onChange={(v) => setChannelCfg((p) => ({ ...p, multiToneAmp: v }))}
                />
              )}
            </div>
          </div>
        </CollapsibleSection>

        <CollapsibleSection title="C & D. Propagation & RX Imperfections" subtitle="Multipath, LTI, Nonlinearity" defaultOpen={false}>
          <div className="space-y-3">
            <PanelResetRow onReset={resetChannelPanelCD} />
            <ParameterSlider
              label="Propagation Delay"
              value={channelCfg.propagationDelayMs}
              min={0}
              max={20}
              step={0.5}
              unit="ms"
              onChange={(v) => setChannelCfg((p) => ({ ...p, propagationDelayMs: v }))}
            />
            <label className="flex items-center gap-2 text-xs font-medium text-slate-800">
              <input
                type="checkbox"
                checked={channelCfg.multipathEnabled}
                onChange={(e) => setChannelCfg((p) => ({ ...p, multipathEnabled: e.target.checked }))}
              />
              Multipath & Frequency-Selective Fading
            </label>
            {channelCfg.multipathEnabled && (
              <div className="space-y-2 pl-2 border-l border-slate-200">
                {channelCfg.multipathTaps.map((tap, idx) => (
                  <div key={tap.id} className="grid grid-cols-2 gap-2 text-[11px]">
                    <ParameterSlider
                      label={`Tap ${idx + 1} Gain`}
                      value={tap.gain}
                      min={-1}
                      max={1}
                      step={0.05}
                      onChange={(v) =>
                        setChannelCfg((p) => ({
                          ...p,
                          multipathTaps: p.multipathTaps.map((t) => (t.id === tap.id ? { ...t, gain: v } : t)),
                        }))
                      }
                    />
                    <ParameterSlider
                      label={`Delay (ms)`}
                      value={tap.delayMs}
                      min={0.2}
                      max={15}
                      step={0.2}
                      onChange={(v) =>
                        setChannelCfg((p) => ({
                          ...p,
                          multipathTaps: p.multipathTaps.map((t) => (t.id === tap.id ? { ...t, delayMs: v } : t)),
                        }))
                      }
                    />
                  </div>
                ))}
              </div>
            )}

            <label className="flex items-center gap-2 text-xs font-medium text-slate-800">
              <input
                type="checkbox"
                checked={channelCfg.ltiDistortionEnabled}
                onChange={(e) => setChannelCfg((p) => ({ ...p, ltiDistortionEnabled: e.target.checked }))}
              />
              LTI Amplitude & Phase Distortion
            </label>
            {channelCfg.ltiDistortionEnabled && (
              <>
                <ParameterSlider
                  label="Channel -3dB Cutoff"
                  value={channelCfg.ltiCutoffHz}
                  min={200}
                  max={Math.round(fs * 0.48)}
                  step={100}
                  unit="Hz"
                  onChange={(v) => setChannelCfg((p) => ({ ...p, ltiCutoffHz: v }))}
                />
                <ParameterSlider
                  label="Group Delay Dispersion"
                  value={channelCfg.ltiPhaseDistortion}
                  min={0}
                  max={1}
                  step={0.05}
                  onChange={(v) => setChannelCfg((p) => ({ ...p, ltiPhaseDistortion: v }))}
                />
              </>
            )}

            <ParameterSlider
              label="Doppler Frequency Shift"
              value={channelCfg.dopplerShiftHz}
              min={-100}
              max={100}
              step={2}
              unit="Hz"
              onChange={(v) => setChannelCfg((p) => ({ ...p, dopplerShiftHz: v }))}
            />
            <ParameterSlider
              label="Amplifier Nonlinearity"
              value={channelCfg.nonlinearDistortion}
              min={0}
              max={1}
              step={0.05}
              onChange={(v) => setChannelCfg((p) => ({ ...p, nonlinearDistortion: v }))}
            />
            <ParameterSlider
              label="Sampling Clock Error"
              value={channelCfg.clockErrorPpm}
              min={-2000}
              max={2000}
              step={50}
              unit="ppm"
              onChange={(v) => setChannelCfg((p) => ({ ...p, clockErrorPpm: v }))}
            />
          </div>
        </CollapsibleSection>

        <CollapsibleSection
          title="Transmitter imperfections"
          subtitle="PA, LO leakage, drift & SSB I/Q balance"
          defaultOpen={false}
        >
          <div className="space-y-3">
            <PanelResetRow onReset={resetChannelTxPanel} />
            <ParameterSlider
              label="PA Cubic Nonlinearity (a₃)"
              value={channelCfg.txPaCubicCoeff ?? 0}
              min={-0.5}
              max={0}
              step={0.01}
              hint="Soft-compression cubic term y = x + a₃·x³ creating 3·f_c harmonics and spectral regrowth."
              onReset={() => setChannelCfg((p) => ({ ...p, txPaCubicCoeff: 0 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, txPaCubicCoeff: v }))}
            />
            <ParameterSlider
              label="Carrier Leakage"
              value={channelCfg.txCarrierLeakagePct ?? 0}
              min={0}
              max={30}
              step={0.5}
              unit="%"
              hint="Residual unmodulated carrier at f_c expressed as a percentage of A_c."
              onReset={() => setChannelCfg((p) => ({ ...p, txCarrierLeakagePct: 0 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, txCarrierLeakagePct: v }))}
            />
            <ParameterSlider
              label="TX Carrier Frequency Error"
              value={channelCfg.txFreqErrorHz ?? 0}
              min={-100}
              max={100}
              step={1}
              unit="Hz"
              hint="Shifts the transmitted RF spectrum away from the nominal carrier frequency."
              onReset={() => setChannelCfg((p) => ({ ...p, txFreqErrorHz: 0 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, txFreqErrorHz: v }))}
            />
            <ParameterSlider
              label="TX Phase Noise (σ)"
              value={channelCfg.txPhaseNoiseStdRad ?? 0}
              min={0}
              max={0.05}
              step={0.001}
              unit="rad"
              hint="Seeded Wiener random-walk phase jitter per sample on the transmitter LO."
              onReset={() => setChannelCfg((p) => ({ ...p, txPhaseNoiseStdRad: 0 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, txPhaseNoiseStdRad: v }))}
            />
            <ParameterSlider
              label="SSB I/Q Gain Mismatch"
              value={channelCfg.txIqGainErrPct ?? 0}
              min={0}
              max={20}
              step={0.5}
              unit="%"
              hint="Applies to Phasing/Weaver SSB only (no effect on Filtering SSB, AM, DSB-SC, or VSB)."
              onReset={() => setChannelCfg((p) => ({ ...p, txIqGainErrPct: 0 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, txIqGainErrPct: v }))}
            />
            <ParameterSlider
              label="SSB I/Q Phase Error"
              value={channelCfg.txIqPhaseErrDeg ?? 0}
              min={0}
              max={10}
              step={0.2}
              unit="deg"
              hint="Applies to Phasing/Weaver SSB only (no effect on Filtering SSB, AM, DSB-SC, or VSB)."
              onReset={() => setChannelCfg((p) => ({ ...p, txIqPhaseErrDeg: 0 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, txIqPhaseErrDeg: v }))}
            />
          </div>
        </CollapsibleSection>

        <CollapsibleSection
          title="Receiver imperfections"
          subtitle="LO offset, phase error, phase noise & filter BW"
          defaultOpen={false}
        >
          <div className="space-y-3">
            <PanelResetRow onReset={resetChannelRxPanel} />
            <ParameterSlider
              label="RX Carrier Frequency Offset (CFO)"
              value={channelCfg.rxCfoHz ?? 0}
              min={-100}
              max={100}
              step={1}
              unit="Hz"
              hint="Shifts the received passband spectrum via the analytic signal."
              onReset={() => setChannelCfg((p) => ({ ...p, rxCfoHz: 0 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, rxCfoHz: v }))}
            />
            <ParameterSlider
              label="RX Static Phase Offset"
              value={channelCfg.rxPhaseOffsetDeg ?? 0}
              min={0}
              max={360}
              step={5}
              unit="deg"
              hint="Rotates carrier phase; 90° creates a quadrature null on coherent RX."
              onReset={() => setChannelCfg((p) => ({ ...p, rxPhaseOffsetDeg: 0 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, rxPhaseOffsetDeg: v }))}
            />
            <ParameterSlider
              label="LO Phase Noise (σ)"
              value={channelCfg.loPhaseNoiseStdRad ?? 0}
              min={0}
              max={0.05}
              step={0.001}
              unit="rad"
              hint="Seeded Wiener random-walk phase jitter per sample (tied to noise seed)."
              onReset={() => setChannelCfg((p) => ({ ...p, loPhaseNoiseStdRad: 0 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, loPhaseNoiseStdRad: v }))}
            />
            <ParameterSlider
              label="RX Filter Bandwidth Ratio"
              value={channelCfg.filterMismatchRatio ?? 1}
              min={0.3}
              max={3.0}
              step={0.05}
              unit="×"
              hint="Scales effective passband width relative to signal BW (1.0× = matched)."
              onReset={() => setChannelCfg((p) => ({ ...p, filterMismatchRatio: 1 }))}
              onChange={(v) => setChannelCfg((p) => ({ ...p, filterMismatchRatio: v }))}
            />
          </div>
        </CollapsibleSection>
      </StickyControlPanel>

      {/* Right Column: Measurements, Waveforms, Spectra & Friis Chain */}
      <div className="lg:col-span-8 space-y-4">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
          <MetricTile label="Input Power P_in" value={chOut.inputPowerW.toFixed(4)} unit="W" />
          <MetricTile label="Output Sig P_out" value={chOut.outputSignalPowerW.toFixed(4)} unit="W" />
          <MetricTile label="Voltage Gain A_v" value={chOut.voltageGainLinear.toFixed(3)} unit="V/V" />
          <MetricTile label="Power Gain G_p" value={Number.isFinite(chOut.powerGainDb) ? chOut.powerGainDb.toFixed(1) : '-∞'} unit="dB" />
          <MetricTile
            label="RX Input SNR"
            value={Number.isFinite(chOut.measuredSnrDb) ? chOut.measuredSnrDb.toFixed(1) : '∞'}
            unit="dB"
            tone={chOut.measuredSnrDb < 10 ? 'critical' : 'nominal'}
          />
          <MetricTile
            label="Post-Demod SNR"
            value={Number.isFinite(postDemodSnrDb) ? postDemodSnrDb.toFixed(1) : '∞'}
            unit="dB"
          />
        </div>

        {/* Immediate Stage-by-Stage Audio & Video Channel Monitor */}
        <div className="bg-white border border-slate-200 rounded-lg p-3.5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-xs font-semibold text-slate-900">
                Channel Stage Audio & Impairment Monitoring ({fs} Hz)
              </div>
              <div className="text-[11px] text-slate-500">
                Relative gain & attenuation preserved without excessive normalization. Compare clean signal, isolated noise, and impaired output.
              </div>
            </div>
            <button
              type="button"
              onClick={() =>
                audioMonitor.playSequence([
                  { id: 'ch-msg', samples: workingMsg, sampleRate: fs, referencePeak: msgPeak },
                  { id: 'ch-clean-mon', samples: txCleanMonitor, sampleRate: fs, referencePeak: msgPeak },
                  { id: 'ch-noise', samples: chOut.noiseOnly, sampleRate: fs, referencePeak: txPeak },
                  { id: 'ch-demod', samples: demodulatedSignal, sampleRate: fs, referencePeak: msgPeak },
                ])
              }
              className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium bg-slate-900 text-white rounded hover:bg-slate-800 whitespace-nowrap"
            >
              <Play className="w-3 h-3" /> Compare Clean → Attenuated → Noise → Output
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <StageAudioButton
              stageId="ch-msg"
              label="1. Clean Message"
              samples={workingMsg}
              sampleRate={fs}
              referencePeak={msgPeak}
            />
            <StageAudioButton
              stageId="ch-clean-mon"
              label="2. Attenuated Signal (Monitor)"
              samples={txCleanMonitor}
              sampleRate={fs}
              referencePeak={msgPeak}
            />
            <StageAudioButton
              stageId="ch-noise"
              label="3. Isolated Noise"
              samples={chOut.noiseOnly}
              sampleRate={fs}
              referencePeak={txPeak}
            />
            {isPassbandAudible ? (
              <StageAudioButton
                stageId="ch-out-rf"
                label={testSignalMode === 'baseband' ? '4. Channel Output r(t)' : `4. Channel RF (${fc} Hz)`}
                samples={chOut.output}
                sampleRate={fs}
                referencePeak={txPeak}
              />
            ) : (
              <StageAudioButton
                stageId="ch-out-blocked"
                label=""
                samples={chOut.output}
                sampleRate={fs}
                disabledReason={`Channel RF (${fc} Hz) — Non-audible`}
              />
            )}
            <StageAudioButton
              stageId="ch-demod"
              label="5. Post-Demod Output"
              samples={demodulatedSignal}
              sampleRate={fs}
              referencePeak={msgPeak}
              variant="primary"
            />
          </div>

          {videoStagePreviews && (
            <div className="pt-2 border-t border-slate-100 space-y-2">
              <div className="text-[11px] font-medium text-slate-600">
                Active Video Frame #{videoStagePreviews.frameIndex + 1} ({videoStagePreviews.timestamp.toFixed(2)} s) Through Channel Impairments
              </div>
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
                <StageVideoPreview
                  title="1. Input Luminance"
                  caption="Clean baseband raster"
                  rgba={videoStagePreviews.cleanRgba}
                  width={videoStagePreviews.width}
                  height={videoStagePreviews.height}
                />
                <StageVideoPreview
                  title="2. Clean Attenuated"
                  caption={testSignalMode === 'modulated' ? 'Attenuated RF raster' : 'Attenuated baseband'}
                  rgba={videoStagePreviews.cleanAttenRgba}
                  width={videoStagePreviews.width}
                  height={videoStagePreviews.height}
                />
                <StageVideoPreview
                  title="3. Channel Output r(t)"
                  caption="After noise, fading & distortion"
                  rgba={videoStagePreviews.noisyChRgba}
                  width={videoStagePreviews.width}
                  height={videoStagePreviews.height}
                />
                <StageVideoPreview
                  title="4. Reconstructed Frame"
                  caption="Post-channel recovered frame"
                  rgba={videoStagePreviews.demodRgba}
                  width={videoStagePreviews.width}
                  height={videoStagePreviews.height}
                  psnrDb={videoStagePreviews.psnrDb}
                />
              </div>
            </div>
          )}
        </div>

        <SignalPlot
          title="Channel Output vs. Clean Attenuated Signal"
          stageLabel={`Noise Power P_n = ${chOut.noisePowerW.toExponential(2)} W · N₀ ≈ ${chOut.noiseSpectralDensityWPerHz.toExponential(2)} W/Hz`}
          traces={[
            { id: 'clean', label: 'Clean Attenuated Signal', data: chOut.cleanAttenuated, color: signalColor('carrier', theme), dashed: true },
            { id: 'rx', label: 'Noisy Channel Output r(t)', data: chOut.output, color: signalColor('channel', theme) },
          ]}
          sampleRate={fs}
          xLabel="Time"
          xUnit="s"
          yLabel="Amplitude"
          yUnit="V"
          height={230}
        />

        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SignalPlot
            title="Channel Output Spectrum |R(f)|"
            stageLabel="Signal + Noise + Interference"
            traces={[{ id: 'rspec', label: '|R(f)|', data: rxSpectrum.magnitude, color: signalColor('spectrum', theme) }]}
            xValues={rxSpectrum.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="Magnitude"
            yUnit="V"
            height={210}
          />
          <SignalPlot
            title="Noise & Interference PSD"
            stageLabel="Isolated Additive Noise Floor"
            traces={[{ id: 'npsd', label: 'Noise PSD (dBW/Hz)', data: noiseSpectrum.psdDb, color: signalColor('noise', theme) }]}
            xValues={noiseSpectrum.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="PSD"
            yUnit="dBW/Hz"
            height={210}
          />
        </div>

        {/* F. Friis Cascaded Receiver Noise Figure */}
        <CollapsibleSection
          title="F. Cascaded Receiver Noise Performance (Friis Formula)"
          subtitle="Build & Analyze Multi-Stage RF Chain"
          action={
            <button
              type="button"
              onClick={() =>
                setRxArchCfg((p) => ({
                  ...p,
                  friisStages: [
                    ...p.friisStages,
                    { id: `st-${Date.now()}`, name: `Stage ${p.friisStages.length + 1}`, gainDb: 10, noiseFigureDb: 4 },
                  ],
                }))
              }
              className="flex items-center gap-1 text-xs font-medium text-blue-600 hover:text-blue-800"
            >
              <Plus className="w-3.5 h-3.5" /> Add Stage
            </button>
          }
        >
          <div className="space-y-4">
            <PanelResetRow onReset={resetFriisPanel} />
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <MetricTile label="Total Noise Figure" value={friis.totalNoiseFigureDb.toFixed(2)} unit="dB" tone="nominal" />
              <MetricTile label="Total Noise Factor F" value={friis.totalNoiseFactor.toFixed(3)} />
              <MetricTile label="Equiv. Noise Temp T_e" value={friis.equivalentNoiseTempK.toFixed(1)} unit="K" />
              <MetricTile label="Total Chain Gain" value={friis.totalGainDb.toFixed(1)} unit="dB" />
            </div>

            <div className="space-y-2">
              {rxArchCfg.friisStages.map((st, idx) => {
                const contrib = friis.stageContributions[idx];
                return (
                  <div
                    key={st.id}
                    className="grid grid-cols-1 sm:grid-cols-12 gap-2 items-center bg-slate-50 border border-slate-200 rounded-md p-2.5 text-xs"
                  >
                    <div className="sm:col-span-4">
                      <input
                        type="text"
                        value={st.name}
                        onChange={(e) =>
                          setRxArchCfg((p) => ({
                            ...p,
                            friisStages: p.friisStages.map((s) => (s.id === st.id ? { ...s, name: e.target.value } : s)),
                          }))
                        }
                        className="w-full px-2 py-1 bg-white border border-slate-300 rounded text-xs font-medium"
                      />
                    </div>
                    <div className="sm:col-span-3 flex items-center gap-1.5">
                      <span className="text-slate-500">Gain:</span>
                      <input
                        type="number"
                        step={0.5}
                        value={st.gainDb}
                        onChange={(e) =>
                          setRxArchCfg((p) => ({
                            ...p,
                            friisStages: p.friisStages.map((s) =>
                              s.id === st.id ? { ...s, gainDb: parseFloat(e.target.value) || 0 } : s
                            ),
                          }))
                        }
                        className="w-16 px-1.5 py-1 bg-white border border-slate-300 rounded font-mono"
                      />
                      <span className="text-slate-400">dB</span>
                    </div>
                    <div className="sm:col-span-3 flex items-center gap-1.5">
                      <span className="text-slate-500">NF:</span>
                      <input
                        type="number"
                        min={0}
                        step={0.1}
                        value={st.noiseFigureDb}
                        onChange={(e) =>
                          setRxArchCfg((p) => ({
                            ...p,
                            friisStages: p.friisStages.map((s) =>
                              s.id === st.id ? { ...s, noiseFigureDb: Math.max(0, parseFloat(e.target.value) || 0) } : s
                            ),
                          }))
                        }
                        className="w-16 px-1.5 py-1 bg-white border border-slate-300 rounded font-mono"
                      />
                      <span className="text-slate-400">dB</span>
                    </div>
                    <div className="sm:col-span-2 flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] text-blue-700 font-semibold">
                        {contrib ? `${contrib.percentContribution.toFixed(1)}%` : '0%'}
                      </span>
                      {rxArchCfg.friisStages.length > 1 && (
                        <button
                          type="button"
                          onClick={() =>
                            setRxArchCfg((p) => ({
                              ...p,
                              friisStages: p.friisStages.filter((s) => s.id !== st.id),
                            }))
                          }
                          className="text-slate-400 hover:text-rose-600"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </CollapsibleSection>

        <TheoryCard
          title="Thermal Noise, Friis Formula & Link Budget Equations"
          equation="P_n = k_B T B,   F_total = F_1 + (F_2 - 1)/G_1 + (F_3 - 1)/(G_1 G_2) + …,   NF = 10·log10(F_total)"
          variables="k_B = 1.3806×10⁻²³ J/K, T: temperature (K), B: noise-equivalent bandwidth (Hz), F_i: linear noise factor, G_i: linear power gain"
          explanation="Because the first stage noise factor F_1 enters directly while subsequent stages are divided by cumulative upstream gain, placing a low-noise high-gain LNA near the antenna dominates overall receiver sensitivity."
        />
      </div>
    </div>
  );
};
