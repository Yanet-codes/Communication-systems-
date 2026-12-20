import React, { useEffect, useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import { useSim } from '../../context/SimContext';
import { audioMonitor, extractBasebandMonitorFromPassband } from '../../dsp/audioMonitor';
import { demodulateAngle, modulateAngle } from '../../dsp/angleModulation';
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
import { AngleDemodMethod, AngleScheme, FmGenMethod } from '../../types/sim';
import { SignalPlot } from '../plots/SignalPlot';
import { CollapsibleSection, IdealConditionsButton, MetricTile, PanelResetRow, ParameterSlider, StickyControlPanel, TheoryCard } from '../ui/LabPrimitives';
import { ImpairmentsPanel } from '../ui/ImpairmentsPanel';
import { ReconstructedFrameEntry, ReconstructedVideoPlayer } from '../ui/ReconstructedVideoPlayer';
import { StageAudioButton, StageVideoPreview } from '../ui/StageOutputCard';
import { useTheme } from '../../theme/ThemeContext';
import { signalColor } from '../../theme/palette';

export const AngleModLab: React.FC = () => {
  const {
    activeSignal,
    signalCfg,
    setSignalCfg,
    amCfg,
    angleCfg,
    setAngleCfg,
    fmImpairments,
    setFmImpairments,
    resetFmImpairments,
    applyRealisticFmImpairments,
    pmImpairments,
    setPmImpairments,
    resetPmImpairments,
    applyRealisticPmImpairments,
    resetAngleModulationPanel,
    resetAngleDemodPanel,
    rxArchCfg,
    idealConditions,
    setModFamily,
    videoMedia,
    selectedVideoFrameIdx,
    setSelectedVideoFrameIdx,
  } = useSim();
  const { theme } = useTheme();

  const tabImp = angleCfg.scheme === 'fm' ? fmImpairments : pmImpairments;
  const tabChannelCfg = useMemo(
    () => resolveTabChannelConfig(tabImp, idealConditions),
    [tabImp, idealConditions]
  );

  const workingMsg = activeSignal.samples;
  const fs = activeSignal.sampleRate;

  const modOut = useMemo(
    () => modulateAngle(workingMsg, fs, angleCfg, activeSignal.estimatedBandwidth),
    [workingMsg, fs, angleCfg, activeSignal.estimatedBandwidth]
  );

  // Side-by-side comparison signal (if FM active, also compute PM; if PM active, also compute FM)
  const companionOut = useMemo(() => {
    const otherScheme: AngleScheme = angleCfg.scheme === 'fm' ? 'pm' : 'fm';
    return modulateAngle(
      workingMsg,
      fs,
      { ...angleCfg, scheme: otherScheme },
      activeSignal.estimatedBandwidth
    );
  }, [workingMsg, fs, angleCfg, activeSignal.estimatedBandwidth]);

  const txImpaired = useMemo(
    () =>
      applyTxImpairments(modOut.modulated, fs, tabChannelCfg, {
        carrierHz: angleCfg.carrierFrequency,
        carrierAmplitude: angleCfg.carrierAmplitude,
        carrierPhaseDeg: angleCfg.carrierPhaseDeg,
      }),
    [modOut.modulated, fs, tabChannelCfg, angleCfg.carrierFrequency, angleCfg.carrierAmplitude, angleCfg.carrierPhaseDeg]
  );

  const chOut = useMemo(
    () => applyChannelAndNoise(txImpaired, fs, tabChannelCfg),
    [txImpaired, fs, tabChannelCfg]
  );

  const demOut = useMemo(
    () => demodulateAngle(chOut.output, fs, angleCfg, activeSignal.estimatedBandwidth, modOut.messageScalePeak),
    [chOut.output, fs, angleCfg, activeSignal.estimatedBandwidth, modOut.messageScalePeak]
  );

  const fidelity = useMemo(
    () => computeReconstructionMetrics(workingMsg, demOut.recovered),
    [workingMsg, demOut.recovered]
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
    () => computeSpectrum(demOut.recovered, fs, { window: 'hann' }),
    [demOut.recovered, fs]
  );

  const txBasebandMonitor = useMemo(
    () =>
      extractBasebandMonitorFromPassband(
        txImpaired,
        fs,
        angleCfg.carrierFrequency,
        'angle',
        amCfg,
        angleCfg,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        modOut.messageScalePeak
      ),
    [txImpaired, modOut.messageScalePeak, fs, amCfg, angleCfg, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq]
  );

  const refPeak = useMemo(
    () => Math.max(1, computeSignalMetrics(workingMsg, fs).peakAbs),
    [workingMsg, fs]
  );
  const rfPeak = useMemo(
    () => Math.max(1, computeSignalMetrics(txImpaired, fs).peakAbs),
    [txImpaired, fs]
  );
  const isRfAudible = angleCfg.carrierFrequency <= 4000;

  const videoStageFrames = useMemo(() => {
    if (signalCfg.sourceKind !== 'video' || !videoMedia || !videoMedia.frames.length) return null;
    const fr = videoMedia.frames[Math.max(0, Math.min(videoMedia.frames.length - 1, selectedVideoFrameIdx))];
    const recLum = waveformToRasterLuminance(demOut.recovered, fr.luminance.length, VIDEO_OSR);
    const origRgba = reconstructFrameFromLuminance(fr.luminance, fr.width, fr.height);
    const txRaster = renderSignalAsRasterRgba(txImpaired, fr.width, fr.height);
    const chRaster = renderSignalAsRasterRgba(chOut.output, fr.width, fr.height);
    const recRgba = reconstructFrameFromLuminance(recLum, fr.width, fr.height);
    const psnr = computeFramePsnr(fr.luminance, recLum).psnrDb;
    return { fr, origRgba, txRaster, chRaster, recRgba, psnr };
  }, [signalCfg.sourceKind, videoMedia, selectedVideoFrameIdx, txImpaired, chOut.output, demOut.recovered]);

  // Bessel theoretical sidebands plotted vs frequency
  const besselPlotData = useMemo(() => {
    const orders = modOut.besselSidebands.map((b) => b.order);
    const amps = modOut.besselSidebands.map((b) => b.amplitude);
    return { orders, amps };
  }, [modOut.besselSidebands]);

  // FM Threshold Curve (CNR from 0 dB to 30 dB vs Output SNR)
  const thresholdCurve = useMemo(() => {
    const cnrPoints = new Float64Array(16);
    const fmOutSnr = new Float64Array(16);
    const amOutSnr = new Float64Array(16);
    const beta = Math.max(0.5, modOut.modulationIndexBeta);
    for (let i = 0; i < 16; i++) {
      const cnrDb = i * 2; // 0..30 dB
      cnrPoints[i] = cnrDb;
      const cnrLin = Math.pow(10, cnrDb / 10);
      // Above threshold (~10-12 dB), FM gain = 3 * beta^2 * (1/2) * (B_T / W) * CNR
      // Below threshold, click noise causes steep collapse modeled smoothly via Rice click formula
      const aboveSnrLin = 1.5 * beta * beta * cnrLin;
      const thresholdPenalty = 1 / (1 + Math.exp(-(cnrDb - 10.5) * 1.1));
      const effSnrLin = aboveSnrLin * thresholdPenalty + 0.35 * cnrLin * (1 - thresholdPenalty);
      fmOutSnr[i] = 10 * Math.log10(Math.max(1e-3, effSnrLin));
      amOutSnr[i] = 10 * Math.log10(Math.max(1e-3, 0.33 * cnrLin));
    }
    return { cnrPoints, fmOutSnr, amOutSnr };
  }, [modOut.modulationIndexBeta]);

  // Full frame-sequence & audio track video reconstruction for AngleModLab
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
        const m = modulateAngle(wave, scanFs, angleCfg, bw);
        const mTx = applyTxImpairments(m.modulated, scanFs, tabChannelCfg, {
          carrierHz: angleCfg.carrierFrequency,
          carrierAmplitude: angleCfg.carrierAmplitude,
          carrierPhaseDeg: angleCfg.carrierPhaseDeg,
        });
        const ch = applyChannelAndNoise(mTx, scanFs, {
          ...tabChannelCfg,
          noiseSeed: tabChannelCfg.noiseSeed + i * 31,
        });
        const dWave = demodulateAngle(ch.output, scanFs, angleCfg, bw, m.messageScalePeak).recovered;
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
        const aBw = Math.max(100, computeSignalMetrics(aSamples, aFs).bandwidth99);
        const effAngCfg = idealConditions
          ? computeIdealSystemConfigs({
              activeSignal: { sampleRate: aFs, estimatedBandwidth: aBw, fundamentalFreq: 250, sourceKind: 'audio' },
              modFamily: 'angle',
              amCfg,
              angleCfg,
              channelCfg: tabChannelCfg,
              rxArchCfg,
            }).angleCfg
          : angleCfg;
        const aMod = modulateAngle(aSamples, aFs, effAngCfg, aBw);
        const aTx = applyTxImpairments(aMod.modulated, aFs, tabChannelCfg, {
          carrierHz: effAngCfg.carrierFrequency,
          carrierAmplitude: effAngCfg.carrierAmplitude,
          carrierPhaseDeg: effAngCfg.carrierPhaseDeg,
        });
        const aCh = applyChannelAndNoise(aTx, aFs, tabChannelCfg);
        recAud = demodulateAngle(aCh.output, aFs, effAngCfg, aBw, aMod.messageScalePeak).recovered;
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
  }, [signalCfg.sourceKind, videoMedia, amCfg, angleCfg, tabChannelCfg, rxArchCfg, idealConditions]);

  const maxCarrierSafe = Math.max(400, Math.round(fs * 0.4));

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Controls */}
      <StickyControlPanel className="lg:col-span-4 space-y-4">
        <CollapsibleSection
          title="Angle Modulation Controls"
          subtitle="FM & PM Generator"
          action={
            <div className="flex flex-wrap items-center gap-1.5">
              <IdealConditionsButton compact />
              <button
                type="button"
                onClick={angleCfg.scheme === 'fm' ? applyRealisticFmImpairments : applyRealisticPmImpairments}
                className="inline-flex items-center gap-1.5 rounded-md border font-medium transition-colors whitespace-nowrap px-2.5 py-1 text-xs bg-white text-slate-700 border-slate-300 hover:bg-slate-50 hover:border-slate-400"
                title={`Apply realistic transmitter and channel impairments to ${angleCfg.scheme.toUpperCase()} only (leaves carrier, deviation, and sample rate unchanged)`}
              >
                Realistic Conditions
              </button>
            </div>
          }
        >
          <div className="space-y-4">
            <PanelResetRow onReset={resetAngleModulationPanel} />
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
              {(['fm', 'pm'] as AngleScheme[]).map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => {
                    setModFamily('angle');
                    setAngleCfg((p) => ({ ...p, scheme: s }));
                  }}
                  className={`py-1.5 text-xs font-medium rounded-md transition-colors uppercase ${
                    angleCfg.scheme === s ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                  }`}
                >
                  {s === 'fm' ? 'Frequency Mod (FM)' : 'Phase Mod (PM)'}
                </button>
              ))}
            </div>

            {angleCfg.scheme === 'fm' && (
              <div className="space-y-3">
                <div>
                  <label className="block text-[11px] font-medium text-slate-700 mb-1">FM Generation Architecture</label>
                  <select
                    value={angleCfg.fmGenMethod}
                    onChange={(e) => setAngleCfg((p) => ({ ...p, fmGenMethod: e.target.value as FmGenMethod }))}
                    className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
                  >
                    <option value="direct-vco">Direct FM (Voltage-Controlled Oscillator)</option>
                    <option value="armstrong-indirect">Armstrong Indirect FM (NBFM + Multiplier)</option>
                  </select>
                </div>

                {angleCfg.fmGenMethod === 'armstrong-indirect' && (
                  <>
                    <ParameterSlider
                      label="Frequency Multiplier (N)"
                      value={angleCfg.armstrongMultiplier}
                      min={2}
                      max={16}
                      step={1}
                      unit="×"
                      onChange={(v) => setAngleCfg((p) => ({ ...p, armstrongMultiplier: v }))}
                    />
                    {modOut.armstrongF1Hz !== undefined && modOut.armstrongNbBeta !== undefined && (
                      <p className="text-[11px] font-mono text-slate-600 bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5">
                        NBFM stage: f₁ = {modOut.armstrongF1Hz.toFixed(1)} Hz · β_NB = {modOut.armstrongNbBeta.toFixed(3)} → ×{angleCfg.armstrongMultiplier} → f_c = {angleCfg.carrierFrequency} Hz
                      </p>
                    )}
                  </>
                )}

                <ParameterSlider
                  label="Peak Frequency Deviation (Δf)"
                  value={angleCfg.freqDeviationHz}
                  min={10}
                  max={Math.max(1200, Math.round(fs * 0.22))}
                  step={10}
                  unit="Hz"
                  hint={`Modulation index β = Δf / B_m = ${(angleCfg.freqDeviationHz / Math.max(1, activeSignal.estimatedBandwidth)).toFixed(2)}`}
                  onChange={(v) => setAngleCfg((p) => ({ ...p, freqDeviationHz: v }))}
                />
              </div>
            )}

            {angleCfg.scheme === 'pm' && (() => {
              let msgMin = Infinity;
              let msgMax = -Infinity;
              for (let i = 0; i < workingMsg.length; i++) {
                if (workingMsg[i] < msgMin) msgMin = workingMsg[i];
                if (workingMsg[i] > msgMax) msgMax = workingMsg[i];
              }
              const msgPtp = workingMsg.length > 0 ? msgMax - msgMin : 0;
              const pmSwing = 2 * angleCfg.phaseDeviationRad * (msgPtp / 2);
              return (
                <div className="space-y-2">
                  <ParameterSlider
                    label="Peak Phase Deviation (Δθ = β_PM)"
                    value={angleCfg.phaseDeviationRad}
                    min={0.1}
                    max={8.0}
                    step={0.1}
                    unit="rad"
                    hint="Phase deviation proportional to m(t); instantaneous freq depends on dm/dt."
                    onChange={(v) => setAngleCfg((p) => ({ ...p, phaseDeviationRad: v }))}
                  />
                  {pmSwing > Math.PI && (
                    <div className="text-[11px] bg-amber-50 border border-amber-200 text-amber-900 rounded px-2.5 py-2 leading-snug">
                      ▲ Phase swing exceeds π; the demodulated phase is ambiguous. Reduce the deviation below π/2 per volt.
                    </div>
                  )}
                </div>
              );
            })()}

            <ParameterSlider
              label="Carrier Frequency (f_c)"
              value={Math.min(maxCarrierSafe, angleCfg.carrierFrequency)}
              min={300}
              max={maxCarrierSafe}
              step={25}
              unit="Hz"
              onChange={(v) => setAngleCfg((p) => ({ ...p, carrierFrequency: v }))}
            />

            <ParameterSlider
              label="Carrier Amplitude (A_c)"
              value={angleCfg.carrierAmplitude}
              min={0.2}
              max={3.0}
              step={0.1}
              unit="V"
              onChange={(v) => setAngleCfg((p) => ({ ...p, carrierAmplitude: v }))}
            />

            <ParameterSlider
              label="Initial Carrier Phase"
              value={angleCfg.carrierPhaseDeg}
              min={-180}
              max={180}
              step={5}
              unit="deg"
              onChange={(v) => setAngleCfg((p) => ({ ...p, carrierPhaseDeg: v }))}
            />

            {signalCfg.sourceKind === 'generated' && (
              <div className="pt-2 border-t border-slate-200 space-y-3">
                <ParameterSlider
                  label="Message Frequency (f_m)"
                  value={signalCfg.frequency}
                  min={5}
                  max={250}
                  step={5}
                  unit="Hz"
                  onChange={(v) => setSignalCfg((p) => ({ ...p, frequency: v }))}
                />
                <ParameterSlider
                  label="Message Amplitude (A_m)"
                  value={signalCfg.amplitude}
                  min={0.2}
                  max={3.0}
                  step={0.1}
                  unit="V"
                  onChange={(v) => setSignalCfg((p) => ({ ...p, amplitude: v }))}
                />
              </div>
            )}
          </div>
        </CollapsibleSection>

        <CollapsibleSection title="Demodulation & Pre/De-Emphasis" subtitle="Receiver Stage">
          <div className="space-y-4">
            <PanelResetRow onReset={resetAngleDemodPanel} />
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Demodulator Architecture</label>
              <select
                value={angleCfg.demodMethod}
                onChange={(e) => setAngleCfg((p) => ({ ...p, demodMethod: e.target.value as AngleDemodMethod }))}
                className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
              >
                <option value="math-diff">Analytic Discriminator (dφ/dt)</option>
                <option value="limiter-disc">Limiter-Discriminator</option>
                <option value="quadrature">Quadrature Tank Detector</option>
                <option value="pll">Operational PLL (PD + Loop Filter + NCO)</option>
              </select>
            </div>

            {angleCfg.demodMethod === 'pll' && (
              <div className="space-y-3">
                <ParameterSlider
                  label="PLL Loop Bandwidth (f_n)"
                  value={angleCfg.pllBandwidthHz}
                  min={40}
                  max={Math.max(600, Math.round(fs * 0.2))}
                  step={10}
                  unit="Hz"
                  onChange={(v) => setAngleCfg((p) => ({ ...p, pllBandwidthHz: v }))}
                />
                <ParameterSlider
                  label="PLL Damping Factor (ζ)"
                  value={angleCfg.pllDamping}
                  min={0.4}
                  max={1.5}
                  step={0.05}
                  onChange={(v) => setAngleCfg((p) => ({ ...p, pllDamping: v }))}
                />
                <div
                  className={`text-xs p-2 rounded border ${
                    demOut.pllLocked
                      ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                      : 'bg-amber-50 border-amber-200 text-amber-800'
                  }`}
                >
                  {demOut.pllLocked ? '● PLL Locked & Tracking' : '▲ PLL Acquiring / High Deviation'}
                </div>
              </div>
            )}

            <div className="pt-2 border-t border-slate-200 space-y-2.5">
              <label className="flex items-center gap-2 text-xs font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={angleCfg.preEmphasisEnabled}
                  onChange={(e) => setAngleCfg((p) => ({ ...p, preEmphasisEnabled: e.target.checked }))}
                />
                Enable Pre-Emphasis (TX) & De-Emphasis (RX)
              </label>
              {angleCfg.preEmphasisEnabled && (
                <ParameterSlider
                  label="Emphasis Time Constant (τ)"
                  value={angleCfg.preEmphasisTauUs}
                  min={50}
                  max={3000}
                  step={50}
                  unit="μs"
                  hint={`Break frequency f₁ = ${(1 / (2 * Math.PI * angleCfg.preEmphasisTauUs * 1e-6)).toFixed(0)} Hz`}
                  onChange={(v) => setAngleCfg((p) => ({ ...p, preEmphasisTauUs: v }))}
                />
              )}
            </div>
          </div>
        </CollapsibleSection>

        <CollapsibleSection
          title="Impairments (this tab only)"
          subtitle="Independent for FM and PM · Independent of Channel & Noise Lab"
          defaultOpen={false}
        >
          <p className="mb-3 text-[11px] font-medium text-slate-600">
            Editing: <span className="font-semibold text-slate-900">{angleCfg.scheme.toUpperCase()}</span> settings
          </p>
          <ImpairmentsPanel
            cfg={tabImp}
            onChange={(patch) =>
              angleCfg.scheme === 'fm'
                ? setFmImpairments((p) => ({ ...p, ...patch }))
                : setPmImpairments((p) => ({ ...p, ...patch }))
            }
            onResetAll={angleCfg.scheme === 'fm' ? resetFmImpairments : resetPmImpairments}
            showIq={false}
            idealActive={idealConditions}
          />
        </CollapsibleSection>
      </StickyControlPanel>

      {/* Visualizations */}
      <div className="lg:col-span-8 space-y-4">
        <div className="space-y-1">
          <div className="text-[10px] font-medium text-slate-400 text-right">
            Modulation index, Carson BW &amp; TX power reflect the ideal modulator
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
            <MetricTile label="Mod Index (β)" value={modOut.modulationIndexBeta.toFixed(2)} subtext={modOut.narrowbandVsWideband} />
            <MetricTile label="Carson BW B_T" value={modOut.carsonBandwidthHz.toFixed(0)} unit="Hz" subtext="ideal modulator" />
            <MetricTile label="TX Power (Constant)" value={modOut.totalPower.toFixed(3)} unit="W" subtext="ideal modulator" />
            <MetricTile
              label="Pre-Det CNR"
              value={Number.isFinite(chOut.measuredSnrDb) ? chOut.measuredSnrDb.toFixed(1) : '∞'}
              unit="dB"
            />
            <MetricTile
              label="Output SNR"
              value={fidelity.measuredSnrDb.toFixed(1)}
              unit="dB"
              tone={fidelity.correlation > 0.9 ? 'nominal' : 'warning'}
              subtext={`ρ = ${fidelity.correlation.toFixed(3)}`}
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
                Authentic stage samples · High-frequency RF stages provide baseband monitor demodulated directly from RF samples
              </div>
            </div>
            <button
              type="button"
              onClick={() =>
                audioMonitor.playSequence([
                  { id: 'ang-msg', samples: workingMsg, sampleRate: fs, referencePeak: refPeak },
                  { id: 'ang-tx-mon', samples: txBasebandMonitor, sampleRate: fs, referencePeak: refPeak },
                  { id: 'ang-rec', samples: demOut.recovered, sampleRate: fs, referencePeak: refPeak },
                ])
              }
              className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium rounded bg-slate-900 text-white hover:bg-slate-800 whitespace-nowrap"
            >
              <Play className="w-3 h-3" /> Compare Stages A→B
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <StageAudioButton stageId="ang-msg" label="1. Message m(t)" samples={workingMsg} sampleRate={fs} referencePeak={refPeak} />
            {isRfAudible ? (
              <StageAudioButton stageId="ang-tx-rf" label={`2. TX ${angleCfg.scheme.toUpperCase()} (${angleCfg.carrierFrequency} Hz)`} samples={txImpaired} sampleRate={fs} referencePeak={rfPeak} />
            ) : (
              <StageAudioButton stageId="ang-tx-rf-blk" label="" samples={txImpaired} sampleRate={fs} disabledReason={`2. TX RF (${angleCfg.carrierFrequency} Hz) Non-audible`} />
            )}
            <StageAudioButton stageId="ang-tx-mon" label="2b. TX Baseband Monitor" samples={txBasebandMonitor} sampleRate={fs} referencePeak={refPeak} />
            {isRfAudible && (
              <StageAudioButton stageId="ang-ch-rf" label="3. Channel RF" samples={chOut.output} sampleRate={fs} referencePeak={rfPeak} />
            )}
            <StageAudioButton stageId="ang-stage2" label="4. Discriminator Stage" samples={demOut.stage2} sampleRate={fs} />
            <StageAudioButton stageId="ang-rec" label="5. Recovered m̂(t)" samples={demOut.recovered} sampleRate={fs} referencePeak={refPeak} variant="primary" />
          </div>

          {videoStageFrames && (
            <div className="pt-2 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <StageVideoPreview title="1. Original Luminance" caption={`Frame #${videoStageFrames.fr.index + 1}`} rgba={videoStageFrames.origRgba} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} />
              <StageVideoPreview title="2. TX Modulated RF Raster" caption={`${angleCfg.scheme.toUpperCase()} β=${modOut.modulationIndexBeta.toFixed(2)}`} rgba={videoStageFrames.txRaster} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} />
              <StageVideoPreview title="3. Channel Impaired Raster" caption={`CNR = ${Number.isFinite(chOut.measuredSnrDb) ? chOut.measuredSnrDb.toFixed(1) + ' dB' : '∞'}`} rgba={videoStageFrames.chRaster} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} />
              <StageVideoPreview title="4. Recovered Video Frame" caption={`${angleCfg.demodMethod} output`} rgba={videoStageFrames.recRgba} width={videoStageFrames.fr.width} height={videoStageFrames.fr.height} psnrDb={videoStageFrames.psnr} />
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
            stageLabel={`${angleCfg.scheme.toUpperCase()} (${angleCfg.demodMethod})`}
          />
        )}

        {/* Modulated & Instantaneous Frequency / Phase */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SignalPlot
            title={`${angleCfg.scheme.toUpperCase()} Modulated Waveform s(t)`}
            stageLabel={`Constant Envelope A_c = ${angleCfg.carrierAmplitude.toFixed(1)} V`}
            traces={[{ id: 'ang', label: 's(t)', data: modOut.modulated, color: signalColor('modulated', theme) }]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={210}
          />
          <SignalPlot
            title="Instantaneous Frequency f_i(t) — FM vs PM Relationship"
            stageLabel="FM f_i ∝ m(t) vs PM f_i ∝ dm/dt"
            traces={[
              {
                id: 'fiMain',
                label: `${angleCfg.scheme.toUpperCase()} f_i(t)`,
                data: modOut.instFreqHz,
                color: signalColor('modulated', theme),
              },
              {
                id: 'fiOther',
                label: `${angleCfg.scheme === 'fm' ? 'PM' : 'FM'} f_i(t) Comparison`,
                data: companionOut.instFreqHz,
                color: signalColor('theory', theme),
                dashed: true,
              },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Frequency"
            yUnit="Hz"
            height={210}
          />
        </div>

        {/* Spectrum & Bessel Sidebands */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SignalPlot
            title="Angle-Modulated Spectrum |S(f)| & Carson Bounds"
            stageLabel={`B_T = ${modOut.carsonBandwidthHz.toFixed(0)} Hz`}
            traces={[{ id: 'fmspec', label: '|S(f)|', data: modSpectrum.magnitude, color: signalColor('spectrum', theme) }]}
            xValues={modSpectrum.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="Magnitude"
            yUnit="V"
            xMinInit={Math.max(0, angleCfg.carrierFrequency - Math.max(800, modOut.carsonBandwidthHz * 0.9))}
            xMaxInit={Math.min(fs / 2, angleCfg.carrierFrequency + Math.max(800, modOut.carsonBandwidthHz * 0.9))}
            markers={[
              { x: Math.max(0, angleCfg.carrierFrequency - modOut.carsonBandwidthHz * 0.5), label: 'f_c - B_T/2', color: signalColor('theory', theme) },
              { x: angleCfg.carrierFrequency + modOut.carsonBandwidthHz * 0.5, label: 'f_c + B_T/2', color: signalColor('theory', theme) },
            ]}
            height={215}
          />
          <SignalPlot
            title={`Theoretical Bessel Sideband Amplitudes A_c·|J_n(β = ${modOut.modulationIndexBeta.toFixed(2)})|`}
            stageLabel="Sideband Order n = 0, 1, 2, ..."
            traces={[{ id: 'bessel', label: 'A_c|J_n(β)|', data: besselPlotData.amps, color: signalColor('theory', theme) }]}
            xValues={besselPlotData.orders}
            xLabel="Sideband Order n"
            xUnit=""
            yLabel="Amplitude"
            yUnit="V"
            stemMode
            height={215}
          />
        </div>

        {/* Channel Output Waveform & Spectrum */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SignalPlot
            title="Channel Output Waveform r(t)"
            stageLabel={`Pre-Detection CNR = ${Number.isFinite(chOut.measuredSnrDb) ? chOut.measuredSnrDb.toFixed(1) + ' dB' : '∞'}`}
            traces={[{ id: 'ch', label: 'r(t)', data: chOut.output, color: signalColor('channel', theme) }]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={200}
          />
          <SignalPlot
            title="Channel Output Spectrum |R(f)|"
            stageLabel="Impaired Passband Spectrum"
            traces={[{ id: 'chspec', label: '|R(f)|', data: chSpectrum.magnitude, color: signalColor('spectrum', theme) }]}
            xValues={chSpectrum.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="Magnitude"
            yUnit="V"
            xMinInit={Math.max(0, angleCfg.carrierFrequency - Math.max(800, modOut.carsonBandwidthHz * 0.9))}
            xMaxInit={Math.min(fs / 2, angleCfg.carrierFrequency + Math.max(800, modOut.carsonBandwidthHz * 0.9))}
            height={200}
          />
        </div>

        {/* Demodulator Stages & Recovered Signal */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SignalPlot
            title={`Demodulator Internal Stage (${angleCfg.demodMethod})`}
            stageLabel={angleCfg.demodMethod === 'pll' ? 'Phase Detector Error & Tracking' : 'Detector Intermediate Signal'}
            traces={[
              {
                id: 'st2',
                label: angleCfg.demodMethod === 'pll' ? 'PD Output' : 'Discriminator Stage',
                data: demOut.stage2,
                color: signalColor('modulated', theme),
              },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Level"
            yUnit=""
            height={210}
          />
          <SignalPlot
            title="Original vs. Demodulated Message"
            stageLabel={demOut.outputSnrNote}
            traces={[
              { id: 'orig', label: 'Original m(t)', data: workingMsg, color: signalColor('message', theme), dashed: true },
              { id: 'rec', label: 'Recovered m̂(t)', data: demOut.recovered, color: signalColor('recovered', theme), lineWidth: 2 },
            ]}
            sampleRate={fs}
            xLabel="Time"
            xUnit="s"
            yLabel="Amplitude"
            yUnit="V"
            height={210}
          />
        </div>

        <SignalPlot
          title="Recovered Message Spectrum |M̂(f)|"
          stageLabel="Post-Detection Baseband Spectrum"
          traces={[{ id: 'recspec', label: '|M̂(f)|', data: recSpectrum.magnitude, color: signalColor('spectrum', theme) }]}
          xValues={recSpectrum.frequencies}
          xLabel="Frequency"
          xUnit="Hz"
          yLabel="Magnitude"
          yUnit="V"
          xMinInit={0}
          xMaxInit={Math.min(fs / 2, Math.max(600, activeSignal.estimatedBandwidth * 3))}
          height={185}
        />

        {/* FM Threshold Effect Curve */}
        <SignalPlot
          title="FM Threshold Effect & Noise Improvement vs. AM"
          stageLabel="Output SNR vs Pre-Detection Carrier-to-Noise Ratio (CNR)"
          traces={[
            { id: 'fmTh', label: `FM (β=${modOut.modulationIndexBeta.toFixed(1)})`, data: thresholdCurve.fmOutSnr, color: signalColor('recovered', theme) },
            { id: 'amTh', label: 'AM Envelope Baseline', data: thresholdCurve.amOutSnr, color: signalColor('error', theme), dashed: true },
          ]}
          xValues={thresholdCurve.cnrPoints}
          xLabel="Pre-Detection CNR"
          xUnit="dB"
          yLabel="Post-Det SNR"
          yUnit="dB"
          markers={[{ x: 10.5, label: 'Threshold (~10.5 dB)', color: signalColor('envelope', theme) }]}
          height={200}
        />

        <TheoryCard
          title="FM vs. PM, Bessel Spectrum & Carson's Rule"
          equation="s_FM(t) = A_c cos(2π f_c t + 2π k_f ∫ m(τ)dτ),   B_T ≈ 2(Δf + B_m) = 2(β + 1)B_m"
          variables="Δf = k_f·max|m(t)|: peak freq deviation (Hz), β = Δf/B_m: mod index, J_n(β): Bessel function of order n"
          explanation="FM encodes the message in instantaneous frequency (so phase is proportional to the integral of m(t)), whereas PM encodes it directly in phase (making instantaneous frequency proportional to dm/dt). Wideband FM trades RF bandwidth for quadratic SNR improvement (∝ 3β²) above the ~10 dB FM threshold."
        />
      </div>
    </div>
  );
};
