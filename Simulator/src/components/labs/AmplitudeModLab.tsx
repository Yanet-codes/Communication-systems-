import React, { useEffect, useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import { useSim } from '../../context/SimContext';
import { audioMonitor, extractBasebandMonitorFromPassband } from '../../dsp/audioMonitor';
import {
  computeEffectiveMessageFreqHz,
  demodulateAmByMethod,
  modulateAm,
} from '../../dsp/amModulation';
import { applyChannelAndNoise } from '../../dsp/channelNoise';
import { computeSpectrum } from '../../dsp/fft';
import { computeIdealSystemConfigs, resolveTabChannelConfig } from '../../dsp/idealConditions';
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
import { AmDemodMethod, AmScheme, SidebandChoice, SsbMethod } from '../../types/sim';
import { SignalPlot } from '../plots/SignalPlot';
import { ImpairmentsPanel } from '../ui/ImpairmentsPanel';
import { CollapsibleSection, IdealConditionsButton, MetricTile, PanelResetRow, ParameterSlider, StickyControlPanel, TheoryCard } from '../ui/LabPrimitives';
import { ReconstructedFrameEntry, ReconstructedVideoPlayer } from '../ui/ReconstructedVideoPlayer';
import { StageAudioButton, StageVideoPreview } from '../ui/StageOutputCard';
import { useTheme } from '../../theme/ThemeContext';
import { signalColor } from '../../theme/palette';

const INITIAL_ALLOW_INVALID_COMBOS = false;

export const AmplitudeModLab: React.FC = () => {
  const {
    activeSignal,
    signalCfg,
    setSignalCfg,
    amCfg,
    setAmCfg,
    angleCfg,
    amImpairments,
    setAmImpairments,
    resetAmImpairments,
    applyRealisticAmImpairments,
    resetAmModulationPanel,
    resetAmDemodPanel,
    rxArchCfg,
    idealConditions,
    setModFamily,
    videoMedia,
    selectedVideoFrameIdx,
    setSelectedVideoFrameIdx,
  } = useSim();
  const { theme } = useTheme();

  const tabChannelCfg = useMemo(
    () => resolveTabChannelConfig(amImpairments, idealConditions),
    [amImpairments, idealConditions]
  );

  const [allowInvalidCombos, setAllowInvalidCombos] = useState(INITIAL_ALLOW_INVALID_COMBOS);

  const workingMsg = activeSignal.samples;
  const fs = activeSignal.sampleRate;

  const isDemodInvalidForScheme = (scheme: AmScheme, method: AmDemodMethod): string | null => {
    if (scheme !== 'am' && method === 'envelope') {
      return `Envelope detection requires a large carrier (AM only), not ${scheme.toUpperCase()}.`;
    }
    if ((scheme === 'ssb-sc' || scheme === 'vsb') && (method === 'squaring' || method === 'costas')) {
      return `${method === 'squaring' ? 'Squaring' : 'Costas'} loop requires symmetric double-sideband spectrum (AM or DSB-SC).`;
    }
    return null;
  };

  const effAmCfg = useMemo(
    () => ({
      ...amCfg,
      pilotInserted: amCfg.scheme !== 'am' && amCfg.demodMethod === 'pilot',
      iqGainErrPct: tabChannelCfg.txIqGainErrPct ?? 0,
      iqPhaseErrDeg: tabChannelCfg.txIqPhaseErrDeg ?? 0,
    }),
    [amCfg, tabChannelCfg.txIqGainErrPct, tabChannelCfg.txIqPhaseErrDeg]
  );

  // Run Modulation
  const modOut = useMemo(
    () => modulateAm(workingMsg, fs, effAmCfg, activeSignal.estimatedBandwidth),
    [workingMsg, fs, effAmCfg, activeSignal.estimatedBandwidth]
  );

  const txImpaired = useMemo(
    () =>
      applyTxImpairments(modOut.modulated, fs, tabChannelCfg, {
        carrierHz: amCfg.carrierFrequency,
        carrierAmplitude: amCfg.carrierAmplitude,
        carrierPhaseDeg: amCfg.carrierPhaseDeg,
      }),
    [modOut.modulated, fs, tabChannelCfg, amCfg.carrierFrequency, amCfg.carrierAmplitude, amCfg.carrierPhaseDeg]
  );

  // Run AM-tab Independent Channel & Noise
  const chOut = useMemo(
    () => applyChannelAndNoise(txImpaired, fs, tabChannelCfg),
    [txImpaired, fs, tabChannelCfg]
  );

  // Run Unified Demodulation across all 5 AM detector methods
  const demodRes = useMemo(
    () =>
      demodulateAmByMethod(
        chOut.output,
        fs,
        effAmCfg,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        modOut.messageScalePeak,
        { rxCarrierGain: chOut.voltageGainLinear }
      ),
    [chOut.output, chOut.voltageGainLinear, fs, effAmCfg, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq, modOut.messageScalePeak]
  );

  const envOut = demodRes.envelope;
  const cohOut = demodRes.coherent;
  const recovLoopOut = demodRes.carrierRecovery ?? null;
  const finalRecovered = demodRes.recovered;

  const fidelity = useMemo(
    () => computeReconstructionMetrics(workingMsg, finalRecovered),
    [workingMsg, finalRecovered]
  );

  const modSpectrum = useMemo(
    () => computeSpectrum(txImpaired, fs, { window: 'hann' }),
    [txImpaired, fs]
  );

  const chSpectrum = useMemo(
    () => computeSpectrum(chOut.output, fs, { window: 'hann' }),
    [chOut.output, fs]
  );

  const recSpectrum = useMemo(
    () => computeSpectrum(finalRecovered, fs, { window: 'hann' }),
    [finalRecovered, fs]
  );

  const txBasebandMonitor = useMemo(
    () =>
      extractBasebandMonitorFromPassband(
        txImpaired,
        fs,
        amCfg.carrierFrequency,
        'am',
        amCfg,
        angleCfg,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        modOut.messageScalePeak
      ),
    [txImpaired, modOut.messageScalePeak, fs, amCfg, angleCfg, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq]
  );

  const chBasebandMonitor = useMemo(
    () =>
      extractBasebandMonitorFromPassband(
        chOut.output,
        fs,
        amCfg.carrierFrequency,
        'am',
        amCfg,
        angleCfg,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        modOut.messageScalePeak
      ),
    [chOut.output, modOut.messageScalePeak, fs, amCfg, angleCfg, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq]
  );

  const refPeak = useMemo(
    () => Math.max(1, computeSignalMetrics(workingMsg, fs).peakAbs),
    [workingMsg, fs]
  );
  const rfPeak = useMemo(
    () => Math.max(1, computeSignalMetrics(txImpaired, fs).peakAbs),
    [txImpaired, fs]
  );
  const isRfAudible = amCfg.carrierFrequency <= 4000;

  const videoStageFrames = useMemo(() => {
    if (signalCfg.sourceKind !== 'video' || !videoMedia || !videoMedia.frames.length) return null;
    const fr = videoMedia.frames[Math.max(0, Math.min(videoMedia.frames.length - 1, selectedVideoFrameIdx))];
    const recLum = waveformToRasterLuminance(finalRecovered, fr.luminance.length, VIDEO_OSR);
    const origRgba = reconstructFrameFromLuminance(fr.luminance, fr.width, fr.height);
    const txRaster = renderSignalAsRasterRgba(txImpaired, fr.width, fr.height);
    const chRaster = renderSignalAsRasterRgba(chOut.output, fr.width, fr.height);
    const recRgba = reconstructFrameFromLuminance(recLum, fr.width, fr.height);
    const psnr = computeFramePsnr(fr.luminance, recLum).psnrDb;
    return { fr, origRgba, txRaster, chRaster, recRgba, psnr };
  }, [signalCfg.sourceKind, videoMedia, selectedVideoFrameIdx, txImpaired, chOut.output, finalRecovered]);

  // Full frame-sequence & audio track video reconstruction for AmplitudeModLab
  const [videoFramesRec, setVideoFramesRec] = useState<ReconstructedFrameEntry[]>([]);
  const [videoRecAudio, setVideoRecAudio] = useState<Float64Array | null>(null);
  const [videoProc, setVideoProc] = useState(false);
  const [videoProcPct, setVideoProcPct] = useState(0);

  useEffect(() => {
    if (signalCfg.sourceKind !== 'video' || !videoMedia || videoMedia.frames.length === 0) {
      setVideoFramesRec([]);
      setVideoRecAudio(null);
      setVideoProc(false);
      return;
    }
    let cancelled = false;
    setVideoProc(true);
    setVideoProcPct(0);

    const run = async () => {
      const scanFs = VIDEO_WAVEFORM_SAMPLE_RATE;
      const out: ReconstructedFrameEntry[] = [];
      for (let i = 0; i < videoMedia.frames.length; i++) {
        if (cancelled) return;
        const fr = videoMedia.frames[i];
        const wave = rasterLuminanceToWaveform(fr.luminance, VIDEO_OSR);
        const bw = Math.max(100, computeSignalMetrics(wave, scanFs).bandwidth99, VIDEO_PIXEL_RATE_HZ * 0.45);
        const effF = computeEffectiveMessageFreqHz(wave, scanFs, Math.max(20, fr.height * 2));
        const m = modulateAm(wave, scanFs, effAmCfg, bw);
        const mTx = applyTxImpairments(m.modulated, scanFs, tabChannelCfg, {
          carrierHz: effAmCfg.carrierFrequency,
          carrierAmplitude: effAmCfg.carrierAmplitude,
          carrierPhaseDeg: effAmCfg.carrierPhaseDeg,
        });
        const ch = applyChannelAndNoise(mTx, scanFs, {
          ...tabChannelCfg,
          noiseSeed: tabChannelCfg.noiseSeed + i * 31,
        });
        const dWave = demodulateAmByMethod(ch.output, scanFs, effAmCfg, bw, effF, m.messageScalePeak, {
          rxCarrierGain: ch.voltageGainLinear,
        }).recovered;
        const recLum = waveformToRasterLuminance(dWave, fr.luminance.length, VIDEO_OSR);
        out.push({
          rgba: reconstructFrameFromLuminance(recLum, fr.width, fr.height),
          psnrDb: computeFramePsnr(fr.luminance, recLum).psnrDb,
        });
        setVideoProcPct(Math.round(((i + 1) / videoMedia.frames.length) * 100));
        if (i % 4 === 0) await new Promise((r) => setTimeout(r, 0));
      }

      let recAud: Float64Array | null = null;
      if (!cancelled && videoMedia.audioTrack && videoMedia.audioTrack.samples.length > 0) {
        const aFs = videoMedia.audioTrack.workingSampleRate;
        const aSamples = videoMedia.audioTrack.samples;
        const aMet = computeSignalMetrics(aSamples, aFs);
        const aBw = Math.max(100, aMet.bandwidth99);
        const aEff = computeEffectiveMessageFreqHz(aSamples, aFs, 250);
        const effAudBase = idealConditions
          ? computeIdealSystemConfigs({
              activeSignal: { sampleRate: aFs, estimatedBandwidth: aBw, fundamentalFreq: aEff, sourceKind: 'audio' },
              modFamily: 'am',
              amCfg: effAmCfg,
              angleCfg,
              channelCfg: tabChannelCfg,
              rxArchCfg,
            }).amCfg
          : effAmCfg;
        const effAudCfg = {
          ...effAudBase,
          pilotInserted: effAudBase.scheme !== 'am' && effAudBase.demodMethod === 'pilot',
          iqGainErrPct: tabChannelCfg.txIqGainErrPct ?? 0,
          iqPhaseErrDeg: tabChannelCfg.txIqPhaseErrDeg ?? 0,
        };
        const aMod = modulateAm(aSamples, aFs, effAudCfg, aBw);
        const aTx = applyTxImpairments(aMod.modulated, aFs, tabChannelCfg, {
          carrierHz: effAudCfg.carrierFrequency,
          carrierAmplitude: effAudCfg.carrierAmplitude,
          carrierPhaseDeg: effAudCfg.carrierPhaseDeg,
        });
        const aCh = applyChannelAndNoise(aTx, aFs, tabChannelCfg);
        recAud = demodulateAmByMethod(
          aCh.output,
          aFs,
          effAudCfg,
          aBw,
          aEff,
          aMod.messageScalePeak,
          { rxCarrierGain: aCh.voltageGainLinear }
        ).recovered;
      }

      if (!cancelled) {
        setVideoFramesRec(out);
        setVideoRecAudio(recAud);
        setVideoProc(false);
      }
    };
    run();
    return () => {
      cancelled = true;
    };
  }, [signalCfg.sourceKind, videoMedia, effAmCfg, angleCfg, tabChannelCfg, rxArchCfg, idealConditions]);

  const maxCarrierSafe = Math.max(200, Math.round(fs * 0.42));

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Left Control Deck */}
      <StickyControlPanel className="lg:col-span-4 space-y-4">
        <CollapsibleSection
          title="Modulation Scheme & Carrier"
          subtitle="AM / DSB-SC / SSB / VSB"
          action={
            <div className="flex flex-wrap items-center gap-1.5">
              <IdealConditionsButton compact />
              <button
                type="button"
                onClick={applyRealisticAmImpairments}
                className="inline-flex items-center gap-1.5 rounded-md border font-medium transition-colors whitespace-nowrap px-2.5 py-1 text-xs bg-white text-slate-700 border-slate-300 hover:bg-slate-50 hover:border-slate-400"
                title="Apply realistic transmitter and channel impairments to this tab only (keeps carrier, filters, and sample rate unchanged)"
              >
                Realistic Conditions
              </button>
            </div>
          }
        >
          <div className="space-y-4">
            <PanelResetRow onReset={resetAmModulationPanel} />
            <div className="grid grid-cols-4 gap-1 p-1 bg-slate-100 rounded-lg">
              {(
                [
                  { id: 'am', label: 'AM' },
                  { id: 'dsb-sc', label: 'DSB-SC' },
                  { id: 'ssb-sc', label: 'SSB-SC' },
                  { id: 'vsb', label: 'VSB' },
                ] as Array<{ id: AmScheme; label: string }>
              ).map((s) => (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => {
                    setModFamily('am');
                    setAmCfg((p) => {
                      const nextMethod =
                        !allowInvalidCombos && isDemodInvalidForScheme(s.id, p.demodMethod)
                          ? s.id === 'am'
                            ? 'envelope'
                            : 'coherent'
                          : s.id === 'am'
                            ? 'envelope'
                            : p.demodMethod === 'envelope'
                              ? 'coherent'
                              : p.demodMethod;
                      return {
                        ...p,
                        scheme: s.id,
                        demodMethod: nextMethod,
                      };
                    });
                  }}
                  className={`py-1.5 text-xs font-medium rounded-md transition-colors ${
                    amCfg.scheme === s.id
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {s.label}
                </button>
              ))}
            </div>

            {amCfg.scheme === 'ssb-sc' && (
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] font-medium text-slate-700 mb-1">SSB Generation</label>
                  <select
                    value={amCfg.ssbMethod}
                    onChange={(e) => setAmCfg((p) => ({ ...p, ssbMethod: e.target.value as SsbMethod }))}
                    className="w-full px-2 py-1.5 text-xs border border-slate-300 rounded bg-white"
                  >
                    <option value="filtering">Filtering Method</option>
                    <option value="phasing">Phasing (Hilbert)</option>
                    <option value="weaver">Weaver Method</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-700 mb-1">Sideband</label>
                  <select
                    value={amCfg.sideband}
                    onChange={(e) => setAmCfg((p) => ({ ...p, sideband: e.target.value as SidebandChoice }))}
                    className="w-full px-2 py-1.5 text-xs border border-slate-300 rounded bg-white"
                  >
                    <option value="usb">USB (Upper)</option>
                    <option value="lsb">LSB (Lower)</option>
                  </select>
                </div>
              </div>
            )}

            {amCfg.scheme === 'vsb' && (
              <div className="space-y-3">
                <div>
                  <label className="block text-[11px] font-medium text-slate-700 mb-1">Primary Sideband</label>
                  <select
                    value={amCfg.sideband}
                    onChange={(e) => setAmCfg((p) => ({ ...p, sideband: e.target.value as SidebandChoice }))}
                    className="w-full px-2 py-1.5 text-xs border border-slate-300 rounded bg-white"
                  >
                    <option value="usb">USB + Lower Vestige</option>
                    <option value="lsb">LSB + Upper Vestige</option>
                  </select>
                </div>
                <ParameterSlider
                  label="VSB Vestigial Width (f_v)"
                  value={amCfg.vsbVestigeHz}
                  min={15}
                  max={400}
                  step={5}
                  unit="Hz"
                  hint="Odd-symmetric transition around f_c; preserves low-frequency/DC components."
                  onChange={(v) => setAmCfg((p) => ({ ...p, vsbVestigeHz: v }))}
                />
              </div>
            )}

            <ParameterSlider
              label="Carrier Frequency (f_c)"
              value={Math.min(maxCarrierSafe, amCfg.carrierFrequency)}
              min={200}
              max={maxCarrierSafe}
              step={25}
              unit="Hz"
              onChange={(v) => setAmCfg((p) => ({ ...p, carrierFrequency: v }))}
            />

            <ParameterSlider
              label="Carrier Amplitude (A_c)"
              value={amCfg.carrierAmplitude}
              min={0.2}
              max={3.0}
              step={0.1}
              unit="V"
              onChange={(v) => setAmCfg((p) => ({ ...p, carrierAmplitude: v }))}
            />

            <ParameterSlider
              label="Carrier Initial Phase (φ_c)"
              value={amCfg.carrierPhaseDeg}
              min={-180}
              max={180}
              step={5}
              unit="deg"
              onChange={(v) => setAmCfg((p) => ({ ...p, carrierPhaseDeg: v }))}
            />

            {amCfg.scheme === 'am' && (
              <ParameterSlider
                label="Modulation Index (μ)"
                value={amCfg.modulationIndex}
                min={0.1}
                max={2.0}
                step={0.05}
                unit=""
                hint={amCfg.modulationIndex > 1 ? '▲ Overmodulation (μ > 1)' : '● Normal modulation (0 < μ ≤ 1)'}
                onChange={(v) => setAmCfg((p) => ({ ...p, modulationIndex: v }))}
              />
            )}

            {signalCfg.sourceKind === 'generated' && (
              <div className="pt-2 border-t border-slate-200 space-y-3">
                <div className="text-[11px] font-semibold text-slate-600">Synced Message Quick-Adjust</div>
                <ParameterSlider
                  label="Message Amplitude (A_m)"
                  value={signalCfg.amplitude}
                  min={0.2}
                  max={4.0}
                  step={0.1}
                  unit="V"
                  onChange={(v) => setSignalCfg((p) => ({ ...p, amplitude: v }))}
                />
                <ParameterSlider
                  label="Message Frequency (f_m)"
                  value={signalCfg.frequency}
                  min={5}
                  max={300}
                  step={5}
                  unit="Hz"
                  onChange={(v) => setSignalCfg((p) => ({ ...p, frequency: v }))}
                />
              </div>
            )}
          </div>
        </CollapsibleSection>

        <CollapsibleSection title="Demodulation & Carrier Recovery" subtitle="Detector Controls">
          <div className="space-y-4">
            <PanelResetRow
              onReset={() => {
                resetAmDemodPanel();
                setAllowInvalidCombos(INITIAL_ALLOW_INVALID_COMBOS);
              }}
            />
            <div className="space-y-2">
              <label className="block text-xs font-medium text-slate-700 mb-1">Demodulator / Carrier Recovery</label>
              <select
                value={amCfg.demodMethod}
                onChange={(e) => setAmCfg((p) => ({ ...p, demodMethod: e.target.value as AmDemodMethod }))}
                className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
              >
                {(
                  [
                    { value: 'envelope', label: 'Operational Envelope Detector (Diode + RC)' },
                    { value: 'coherent', label: 'Coherent Synchronous Detector' },
                    { value: 'pilot', label: 'Carrier Recovery: Pilot-Tone + PLL' },
                    { value: 'squaring', label: 'Carrier Recovery: Squaring Loop' },
                    { value: 'costas', label: 'Carrier Recovery: Costas I/Q Loop' },
                  ] as Array<{ value: AmDemodMethod; label: string }>
                ).map((opt) => {
                  const invalidReason = isDemodInvalidForScheme(amCfg.scheme, opt.value);
                  const disabled = !allowInvalidCombos && Boolean(invalidReason);
                  return (
                    <option
                      key={opt.value}
                      value={opt.value}
                      disabled={disabled}
                      title={invalidReason ?? undefined}
                    >
                      {opt.label}{disabled ? ' (Invalid for scheme)' : ''}
                    </option>
                  );
                })}
              </select>
              <label className="flex items-center gap-2 text-[11px] text-slate-600 cursor-pointer">
                <input
                  type="checkbox"
                  checked={allowInvalidCombos}
                  onChange={(e) => setAllowInvalidCombos(e.target.checked)}
                />
                Allow invalid combinations (educational)
              </label>
            </div>

            {amCfg.demodMethod === 'envelope' && envOut && (
              <div className="space-y-3">
                <ParameterSlider
                  label="Load Resistance (R)"
                  value={amCfg.envR}
                  min={100}
                  max={20000}
                  step={100}
                  unit="Ω"
                  onChange={(v) => setAmCfg((p) => ({ ...p, envR: v }))}
                />
                <ParameterSlider
                  label="Hold Capacitance (C)"
                  value={amCfg.envC * 1e6}
                  min={0.05}
                  max={5.0}
                  step={0.05}
                  unit="μF"
                  onChange={(v) => setAmCfg((p) => ({ ...p, envC: v * 1e-6 }))}
                />
                <ParameterSlider
                  label="Diode Forward Drop (V_d)"
                  value={amCfg.diodeDrop}
                  min={0}
                  max={0.7}
                  step={0.05}
                  unit="V"
                  onChange={(v) => setAmCfg((p) => ({ ...p, diodeDrop: v }))}
                />
                <div
                  className={`text-xs p-2.5 rounded border ${
                    envOut.status === 'optimal'
                      ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                      : 'bg-amber-50 border-amber-200 text-amber-800'
                  }`}
                >
                  <div className="font-semibold">
                    {envOut.status === 'optimal' ? '● Nominal Envelope Tracking' : `▲ ${envOut.status.toUpperCase()}`}
                  </div>
                  <p className="mt-1 text-[11px] leading-snug">{envOut.statusText}</p>
                </div>
              </div>
            )}

            {amCfg.demodMethod !== 'envelope' && (
              <div className="space-y-3">
                <ParameterSlider
                  label="LO Phase Mismatch (Δφ)"
                  value={amCfg.rxPhaseErrorDeg}
                  min={-180}
                  max={180}
                  step={5}
                  unit="deg"
                  hint="In coherent detection, output scales by cos(Δφ). Carrier recovery loops track this error."
                  onChange={(v) => setAmCfg((p) => ({ ...p, rxPhaseErrorDeg: v }))}
                />
                <ParameterSlider
                  label="LO Frequency Offset (Δf)"
                  value={amCfg.rxFreqOffsetHz}
                  min={-40}
                  max={40}
                  step={1}
                  unit="Hz"
                  onChange={(v) => setAmCfg((p) => ({ ...p, rxFreqOffsetHz: v }))}
                />
                {(amCfg.demodMethod === 'pilot' || amCfg.demodMethod === 'squaring' || amCfg.demodMethod === 'costas') && (
                  <>
                    <p className="text-[11px] text-slate-600 leading-snug bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5">
                      Loops start with the specified error and acquire lock. The error sliders set the initial mismatch.
                    </p>
                    {amCfg.demodMethod === 'pilot' && amCfg.scheme !== 'am' && (
                      <ParameterSlider
                        label="TX Pilot Level (ratio to A_c)"
                        value={amCfg.pilotLevel}
                        min={0.05}
                        max={0.5}
                        step={0.01}
                        unit="×A_c"
                        hint="Lower pilot saves TX power but increases receiver phase jitter under noise."
                        onChange={(v) => setAmCfg((p) => ({ ...p, pilotLevel: v }))}
                      />
                    )}
                    <ParameterSlider
                      label="Loop Natural Gain"
                      value={amCfg.pllLoopGain}
                      min={0.2}
                      max={4.0}
                      step={0.1}
                      unit=""
                      onChange={(v) => setAmCfg((p) => ({ ...p, pllLoopGain: v }))}
                    />
                    <ParameterSlider
                      label="PLL Damping (ζ)"
                      value={amCfg.pllDamping}
                      min={0.2}
                      max={2.5}
                      step={0.05}
                      unit=""
                      hint="Underdamped (ζ < 0.7) overshoots; overdamped (ζ > 1) settles slower."
                      onChange={(v) => setAmCfg((p) => ({ ...p, pllDamping: v }))}
                    />
                  </>
                )}
                {recovLoopOut && (
                  <div
                    className={`text-xs p-2.5 rounded border ${
                      recovLoopOut.locked
                        ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                        : 'bg-amber-50 border-amber-200 text-amber-800'
                    }`}
                  >
                    <div className="font-semibold">
                      {recovLoopOut.locked ? '● Loop Locked' : '▲ Acquiring / Out of Lock'}
                    </div>
                    <div className="font-mono text-[11px] mt-1">
                      Final Phase Err: {recovLoopOut.finalPhaseErrorDeg.toFixed(1)}° · Freq Err: {recovLoopOut.finalFreqErrorHz.toFixed(2)} Hz
                    </div>
                    {recovLoopOut.statusNote && (
                      <div className="text-[11px] mt-0.5">{recovLoopOut.statusNote}</div>
                    )}
                    {amCfg.demodMethod === 'pilot' && modOut.pilotPowerFraction !== undefined && (
                      <div className="font-mono text-[11px] mt-1">
                        Pilot Power: {(modOut.pilotPowerFraction * 100).toFixed(1)}% · SNR Loss: {(modOut.pilotSnrLossDb ?? 0).toFixed(2)} dB
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </CollapsibleSection>

        <CollapsibleSection
          title="Impairments (this tab only)"
          subtitle="Independent of Channel & Noise Lab"
          defaultOpen={false}
        >
          <ImpairmentsPanel
            cfg={amImpairments}
            onChange={(patch) => setAmImpairments((p) => ({ ...p, ...patch }))}
            onResetAll={resetAmImpairments}
            showIq={true}
            idealActive={idealConditions}
          />
        </CollapsibleSection>
      </StickyControlPanel>

      {/* Right Visualization & Probes */}
      <div className="lg:col-span-8 space-y-4">
        {/* Power & Bandwidth Metrics (ideal modulator) */}
        <div className="space-y-1">
          <div className="text-[10px] font-medium text-slate-400 text-right">
            Power, efficiency &amp; bandwidth reflect the ideal modulator
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
            <MetricTile label="Transmitted Power" value={modOut.totalPower.toFixed(3)} unit="W" subtext="ideal modulator" />
            <MetricTile label="Carrier Power P_c" value={modOut.carrierPower.toFixed(3)} unit="W" subtext="ideal modulator" />
            <MetricTile label="Sideband Power" value={modOut.sidebandPower.toFixed(3)} unit="W" subtext={`USB ${modOut.usbPower.toFixed(2)} · LSB ${modOut.lsbPower.toFixed(2)}`} />
            <MetricTile label="Power Efficiency η" value={modOut.efficiencyPercent.toFixed(1)} unit="%" subtext="ideal modulator" />
            <MetricTile label="RF Bandwidth B_T" value={modOut.bandwidthHz.toFixed(0)} unit="Hz" subtext="ideal modulator" />
            <MetricTile
              label="Recovery Correlation"
              value={fidelity.correlation.toFixed(3)}
              tone={fidelity.correlation > 0.9 ? 'nominal' : fidelity.correlation > 0.5 ? 'warning' : 'critical'}
              subtext={`RMSE: ${fidelity.rmse.toFixed(3)} V`}
            />
          </div>
        </div>

        <p className="text-xs text-slate-600 bg-white border border-slate-200 rounded-md px-3.5 py-2">
          {modOut.notes}
        </p>

        {/* Immediate Stage-by-Stage Multimodal Audio & Video Strip */}
        <div className="bg-white border border-slate-200 rounded-lg p-3 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="font-display font-semibold text-xs text-slate-900">
                Immediate Stage-by-Stage Audio Monitoring
              </div>
              <div className="text-[11px] text-slate-500">
                Authentic stage samples · RF carriers &gt; 4 kHz play via baseband monitor extracted from stage RF samples
              </div>
            </div>
            <button
              type="button"
              onClick={() =>
                audioMonitor.playSequence([
                  { id: 'am-msg', samples: workingMsg, sampleRate: fs, referencePeak: refPeak },
                  { id: 'am-tx-mon', samples: txBasebandMonitor, sampleRate: fs, referencePeak: refPeak },
                  { id: 'am-ch-mon', samples: chBasebandMonitor, sampleRate: fs, referencePeak: refPeak },
                  { id: 'am-rec', samples: finalRecovered, sampleRate: fs, referencePeak: refPeak },
                ])
              }
              className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium rounded bg-slate-900 text-white hover:bg-slate-800 whitespace-nowrap"
            >
              <Play className="w-3 h-3" /> Compare Stages A→B
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <StageAudioButton stageId="am-msg" label="1. Message m(t)" samples={workingMsg} sampleRate={fs} referencePeak={refPeak} />
            {isRfAudible ? (
              <StageAudioButton stageId="am-tx-rf" label={`2. TX RF (${amCfg.carrierFrequency} Hz)`} samples={txImpaired} sampleRate={fs} referencePeak={rfPeak} />
            ) : (
              <StageAudioButton stageId="am-tx-rf-blk" label="" samples={txImpaired} sampleRate={fs} disabledReason={`2. TX RF (${amCfg.carrierFrequency} Hz) Non-audible`} />
            )}
            <StageAudioButton stageId="am-tx-mon" label="2b. TX Baseband Monitor" samples={txBasebandMonitor} sampleRate={fs} referencePeak={refPeak} />
            {isRfAudible && (
              <StageAudioButton stageId="am-ch-rf" label="3. Channel RF" samples={chOut.output} sampleRate={fs} referencePeak={rfPeak} />
            )}
            <StageAudioButton stageId="am-ch-mon" label="3b. Channel Baseband Monitor" samples={chBasebandMonitor} sampleRate={fs} referencePeak={refPeak} />
            <StageAudioButton
              stageId="am-demod"
              label="4. Demod Stage"
              samples={demodRes.demodStage}
              sampleRate={fs}
            />
            <StageAudioButton stageId="am-rec" label="5. Final Recovered m̂(t)" samples={finalRecovered} sampleRate={fs} referencePeak={refPeak} variant="primary" />
          </div>

          {videoStageFrames && (
            <div className="pt-2 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <StageVideoPreview title="1. Original Luminance" caption={`Frame #${videoStageFrames.fr.index + 1}`} rgba={videoStageFrames.origRgba} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} />
              <StageVideoPreview title="2. TX Modulated RF Raster" caption={`${amCfg.scheme.toUpperCase()} f_c=${amCfg.carrierFrequency} Hz`} rgba={videoStageFrames.txRaster} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} />
              <StageVideoPreview title="3. Channel Impaired Raster" caption={`SNR = ${Number.isFinite(chOut.measuredSnrDb) ? chOut.measuredSnrDb.toFixed(1) + ' dB' : '∞'}`} rgba={videoStageFrames.chRaster} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} />
              <StageVideoPreview title="4. Recovered Video Frame" caption={`${amCfg.demodMethod} output`} rgba={videoStageFrames.recRgba} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} psnrDb={videoStageFrames.psnr} />
            </div>
          )}
        </div>

        {signalCfg.sourceKind === 'video' && videoMedia && videoMedia.frames.length > 0 && (
          <ReconstructedVideoPlayer
            videoMedia={videoMedia}
            reconstructedFrames={videoFramesRec}
            activeFrameIndex={selectedVideoFrameIdx}
            onSelectFrame={setSelectedVideoFrameIdx}
            processing={videoProc}
            processingPct={videoProcPct}
            processedAudio={videoRecAudio}
            processedAudioSampleRate={videoMedia.audioTrack?.workingSampleRate}
            stageLabel={`${amCfg.scheme.toUpperCase()} (${amCfg.demodMethod})`}
          />
        )}

        {/* 1, 2, 3: Message, Carrier, Modulated Signal */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SignalPlot
            title="1 & 2. Baseband Message & Carrier Reference"
            stageLabel="Transmitter Input"
            traces={[
              { id: 'msg', label: 'Message m(t)', data: workingMsg, color: signalColor('message', theme) },
              { id: 'car', label: 'Carrier c(t)', data: modOut.carrier, color: signalColor('carrier', theme), lineWidth: 1.0 },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={210}
          />
          <SignalPlot
            title="3. Modulated RF Signal s(t)"
            stageLabel={`${amCfg.scheme.toUpperCase()} Output`}
            traces={[{ id: 'mod', label: 'Modulated s(t)', data: modOut.modulated, color: signalColor('modulated', theme) }]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={210}
          />
        </div>

        {/* 4 & 8: Spectrum & Signal after Channel */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SignalPlot
            title="4. Modulated Signal Spectrum |S(f)|"
            stageLabel={`f_c = ${amCfg.carrierFrequency} Hz`}
            traces={[{ id: 'spec', label: '|S(f)|', data: modSpectrum.magnitude, color: signalColor('spectrum', theme) }]}
            xValues={modSpectrum.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="Magnitude"
            yUnit="V"
            xMinInit={Math.max(0, amCfg.carrierFrequency - Math.max(600, modOut.bandwidthHz * 1.5))}
            xMaxInit={Math.min(fs / 2, amCfg.carrierFrequency + Math.max(600, modOut.bandwidthHz * 1.5))}
            markers={[{ x: amCfg.carrierFrequency, label: 'f_c', color: signalColor('carrier', theme) }]}
            height={210}
          />
          <SignalPlot
            title="8a. Signal After Channel & Noise"
            stageLabel={`Measured Pre-Detection SNR = ${Number.isFinite(chOut.measuredSnrDb) ? chOut.measuredSnrDb.toFixed(1) + ' dB' : '∞ (Noiseless)'}`}
            traces={[{ id: 'ch', label: 'Received r(t)', data: chOut.output, color: signalColor('channel', theme) }]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={210}
          />
        </div>

        <SignalPlot
          title="8b. Channel Output Spectrum |R(f)|"
          stageLabel="Passband Noise & Attenuation Included"
          traces={[{ id: 'chspec', label: '|R(f)|', data: chSpectrum.magnitude, color: signalColor('spectrum', theme) }]}
          xValues={chSpectrum.frequencies}
          xLabel="Frequency"
          xUnit="Hz"
          yLabel="Magnitude"
          yUnit="V"
          xMinInit={Math.max(0, amCfg.carrierFrequency - Math.max(800, modOut.bandwidthHz * 2))}
          xMaxInit={Math.min(fs / 2, amCfg.carrierFrequency + Math.max(800, modOut.bandwidthHz * 2))}
          markers={[{ x: amCfg.carrierFrequency, label: 'f_c', color: signalColor('carrier', theme) }]}
          height={190}
        />

        {/* 9. Internal Demodulator / Carrier Recovery Stage */}
        {amCfg.demodMethod === 'envelope' && envOut && (
          <SignalPlot
            title="9. Operational Envelope Detector Internals"
            stageLabel={`RC = ${(envOut.rcTauSec * 1000).toFixed(3)} ms`}
            traces={[
              { id: 'rect', label: 'Rectified Diode Output', data: envOut.rectified, color: signalColor('carrier', theme), lineWidth: 1.0 },
              { id: 'cap', label: 'Capacitor Envelope v_C(t)', data: envOut.capacitorVoltage, color: signalColor('envelope', theme), lineWidth: 2 },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Voltage"
            yUnit="V"
            height={220}
          />
        )}

        {amCfg.demodMethod === 'coherent' && cohOut && (
          <SignalPlot
            title="9. Coherent Detector Local Oscillator & Mixer Output"
            stageLabel={`Δφ = ${amCfg.rxPhaseErrorDeg}°, Δf = ${amCfg.rxFreqOffsetHz} Hz`}
            traces={[
              { id: 'lo', label: 'Local Oscillator', data: cohOut.localOsc, color: signalColor('carrier', theme), lineWidth: 1.0 },
              { id: 'mix', label: 'Mixer Product (Pre-LPF)', data: cohOut.mixerOutput, color: signalColor('modulated', theme) },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={220}
          />
        )}

        {recovLoopOut && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <SignalPlot
                title={`9a. Carrier Recovery (${recovLoopOut.method.toUpperCase()} Loop) Phase Error`}
                stageLabel={recovLoopOut.locked ? 'Phase-Locked' : 'Tracking'}
                traces={[{ id: 'perr', label: 'Phase Error (deg)', data: recovLoopOut.phaseErrorDeg, color: signalColor('error', theme) }]}
                sampleRate={fs}
                xLabel="Time"
                xUnit="s"
                yLabel="Error"
                yUnit="deg"
                height={200}
              />
              <SignalPlot
                title="9b. Loop Frequency Error"
                stageLabel={`Final Δf = ${recovLoopOut.finalFreqErrorHz.toFixed(2)} Hz`}
                traces={[{ id: 'ferr', label: 'Freq Error (Hz)', data: recovLoopOut.freqErrorHz, color: signalColor('error', theme) }]}
                sampleRate={fs}
                xLabel="Time"
                xUnit="s"
                yLabel="Freq Error"
                yUnit="Hz"
                height={200}
              />
            </div>
            <SignalPlot
              title="9c. Recovered Carrier vs Mixer Output"
              stageLabel="Loop Internal Signal"
              traces={[
                { id: 'rcar', label: 'Recovered LO', data: recovLoopOut.recoveredCarrier, color: signalColor('carrier', theme), lineWidth: 1.0 },
                { id: 'draw', label: 'Demodulated Raw', data: recovLoopOut.demodulatedRaw, color: signalColor('modulated', theme) },
              ]}
              sampleRate={fs}
              xLabel="Time"
              xUnit="s"
              yLabel="Amplitude"
              yUnit="V"
              height={190}
            />
          </div>
        )}

        {/* 10. Original vs Recovered Message Waveform & Spectrum */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SignalPlot
            title="10a. Original vs. Recovered Message Waveform"
            stageLabel={`SNR = ${fidelity.measuredSnrDb.toFixed(1)} dB · ρ = ${fidelity.correlation.toFixed(4)}`}
            traces={[
              { id: 'orig', label: 'Original m(t)', data: workingMsg, color: signalColor('message', theme), dashed: true },
              { id: 'rec', label: 'Recovered m̂(t)', data: finalRecovered, color: signalColor('recovered', theme), lineWidth: 2 },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={220}
          />
          <SignalPlot
            title="10b. Recovered Message Spectrum |M̂(f)|"
            stageLabel="Post-Demodulation Baseband Spectrum"
            traces={[{ id: 'recspec', label: '|M̂(f)|', data: recSpectrum.magnitude, color: signalColor('spectrum', theme) }]}
            xValues={recSpectrum.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="Magnitude"
            yUnit="V"
            xMinInit={0}
            xMaxInit={Math.min(fs / 2, Math.max(600, activeSignal.estimatedBandwidth * 3))}
            height={220}
          />
        </div>

        {/* Comparison Table */}
        <CollapsibleSection title="AM Family Scheme Comparison" subtitle="Bandwidth, Power, Complexity & Noise" defaultOpen={false}>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Scheme</th>
                  <th className="py-2 pr-3 font-medium">Bandwidth</th>
                  <th className="py-2 pr-3 font-medium">Carrier Power</th>
                  <th className="py-2 pr-3 font-medium">Max Power Eff. (Tone)</th>
                  <th className="py-2 pr-3 font-medium">RX Complexity</th>
                  <th className="py-2 font-medium">Noise Performance (FOM γ)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-700 font-mono text-[11px]">
                <tr>
                  <td className="py-2 pr-3 font-sans font-semibold text-slate-900">AM (DSB-LC)</td>
                  <td className="py-2 pr-3">2W</td>
                  <td className="py-2 pr-3">A_c² / 2 (Large)</td>
                  <td className="py-2 pr-3">33.3% (μ=1)</td>
                  <td className="py-2 pr-3 font-sans">Low (Diode + RC)</td>
                  <td className="py-2">μ²m̄² / (1 + μ²m̄²) ≤ 1/3</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 font-sans font-semibold text-slate-900">DSB-SC</td>
                  <td className="py-2 pr-3">2W</td>
                  <td className="py-2 pr-3">0 (Suppressed)</td>
                  <td className="py-2 pr-3">100%</td>
                  <td className="py-2 pr-3 font-sans">Medium (Costas / Squaring)</td>
                  <td className="py-2">γ = 1</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 font-sans font-semibold text-slate-900">SSB-SC</td>
                  <td className="py-2 pr-3">W (50% saved)</td>
                  <td className="py-2 pr-3">0 (Suppressed)</td>
                  <td className="py-2 pr-3">100%</td>
                  <td className="py-2 pr-3 font-sans">High (Hilbert / Weaver)</td>
                  <td className="py-2">γ = 1</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 font-sans font-semibold text-slate-900">VSB</td>
                  <td className="py-2 pr-3">W + f_v</td>
                  <td className="py-2 pr-3">0 or Pilot</td>
                  <td className="py-2 pr-3">~85–95%</td>
                  <td className="py-2 pr-3 font-sans">Medium-High</td>
                  <td className="py-2">γ ≈ 0.8–0.95</td>
                </tr>
              </tbody>
            </table>
          </div>
        </CollapsibleSection>

        <TheoryCard
          title="Amplitude Modulation & Envelope Detection Governing Equations"
          equation="s_AM(t) = A_c[1 + μ·m_n(t)]cos(ω_c t),   s_SSB(t) = (A_c/2)[m(t)cos(ω_c t) ∓ m̂(t)sin(ω_c t)]"
          variables="μ: modulation index, m̂(t): Hilbert transform, η = P_SB / P_total, RC constraint: 1/f_c ≪ RC ≪ √(1-μ²)/(ω_m·μ)"
          explanation="Conventional AM embeds a full carrier so a simple diode-RC envelope detector works without carrier synchronization, at the cost of ≥ 67% carrier power overhead. DSB-SC and SSB-SC achieve 100% power efficiency by suppressing the carrier, requiring coherent phase/frequency recovery."
          predictionVsMeasured={{
            predicted: `Theory BW = ${modOut.bandwidthHz.toFixed(0)} Hz · P_t = ${modOut.totalPower.toFixed(3)} W`,
            measured: `Measured Eff = ${modOut.efficiencyPercent.toFixed(1)}% · RX Corr = ${fidelity.correlation.toFixed(3)}`,
          }}
        />
      </div>
    </div>
  );
};
