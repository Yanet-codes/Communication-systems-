import React, { useMemo } from 'react';
import { useSim } from '../../context/SimContext';
import { runSystemBenchmark } from '../../dsp/performance';
import { computeSignalMetrics } from '../../dsp/signalGen';
import {
  computeFramePsnr,
  reconstructFrameFromLuminance,
  VIDEO_OSR,
  waveformToRasterLuminance,
} from '../../dsp/videoProcessor';
import { SignalPlot } from '../plots/SignalPlot';
import { CollapsibleSection, IdealConditionsButton, MetricTile, TheoryCard } from '../ui/LabPrimitives';
import { StageAudioButton, StageVideoPreview } from '../ui/StageOutputCard';
import { useTheme } from '../../theme/ThemeContext';
import { signalColor } from '../../theme/palette';

export const SystemPerformanceLab: React.FC = () => {
  const { activeSignal, signalCfg, amCfg, angleCfg, channelCfg, setActiveLab, videoMedia, selectedVideoFrameIdx } = useSim();
  const { theme } = useTheme();

  const workingMsg = activeSignal.samples;

  const rows = useMemo(
    () =>
      runSystemBenchmark(
        workingMsg,
        activeSignal.sampleRate,
        activeSignal.estimatedBandwidth,
        activeSignal.fundamentalFreq,
        amCfg,
        angleCfg,
        channelCfg
      ),
    [workingMsg, activeSignal.sampleRate, activeSignal.estimatedBandwidth, activeSignal.fundamentalFreq, amCfg, angleCfg, channelCfg]
  );

  const schemeIndices = useMemo(() => rows.map((_, i) => i + 1), [rows]);
  const postSnrs = useMemo(() => rows.map((r) => Math.max(-10, Math.min(60, r.postDetectionSnrDb))), [rows]);
  const preSnrs = useMemo(
    () => rows.map((r) => (Number.isFinite(r.preDetectionSnrDb) ? Math.max(-10, Math.min(60, r.preDetectionSnrDb)) : 45)),
    [rows]
  );
  const bandwidths = useMemo(() => rows.map((r) => r.bandwidthHz), [rows]);

  const bestSnrRow = useMemo(
    () => [...rows].sort((a, b) => b.postDetectionSnrDb - a.postDetectionSnrDb)[0],
    [rows]
  );
  const minBwRow = useMemo(() => [...rows].sort((a, b) => a.bandwidthHz - b.bandwidthHz)[0], [rows]);
  const refPeak = useMemo(
    () => Math.max(1, computeSignalMetrics(workingMsg, activeSignal.sampleRate).peakAbs),
    [workingMsg, activeSignal.sampleRate]
  );

  const videoCompareFrames = useMemo(() => {
    if (signalCfg.sourceKind !== 'video' || !videoMedia || !videoMedia.frames.length) return null;
    const fr = videoMedia.frames[Math.max(0, Math.min(videoMedia.frames.length - 1, selectedVideoFrameIdx))];
    return {
      fr,
      items: rows.map((r) => {
        const recLum = waveformToRasterLuminance(r.recoveredSamples, fr.luminance.length, VIDEO_OSR);
        return {
          id: r.schemeId,
          label: r.label,
          rgba: reconstructFrameFromLuminance(recLum, fr.width, fr.height),
          psnr: computeFramePsnr(fr.luminance, recLum).psnrDb,
        };
      }),
    };
  }, [signalCfg.sourceKind, videoMedia, selectedVideoFrameIdx, rows]);

  return (
    <div className="space-y-4">
      <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="font-display font-semibold text-sm text-slate-900">
            Quantitative Cross-Scheme Performance Benchmark
          </h3>
          <p className="text-xs text-slate-500">
            Evaluating AM, DSB-SC, SSB-SC, VSB, FM, and PM on <span className="font-semibold text-slate-700">{activeSignal.label}</span> under identical channel conditions.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <IdealConditionsButton compact />
          <button
            type="button"
            onClick={() => setActiveLab('channel')}
            className="px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-md"
          >
            Adjust Channel / Noise Conditions
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <MetricTile
          label="Highest Post-Det SNR"
          value={bestSnrRow ? bestSnrRow.label : '-'}
          subtext={bestSnrRow ? `${bestSnrRow.postDetectionSnrDb.toFixed(1)} dB` : ''}
          tone="nominal"
        />
        <MetricTile
          label="Most Bandwidth-Efficient"
          value={minBwRow ? minBwRow.label : '-'}
          subtext={minBwRow ? `${minBwRow.bandwidthHz.toFixed(0)} Hz` : ''}
        />
        <MetricTile
          label="Active Channel AWGN"
          value={channelCfg.awgnEnabled ? `${channelCfg.awgnSnrDb} dB` : 'Disabled'}
          subtext={`Atten: ${channelCfg.attenuationDb} dB`}
        />
        <MetricTile
          label="Message 99% BW"
          value={activeSignal.estimatedBandwidth.toFixed(1)}
          unit="Hz"
        />
      </div>

      {/* Immediate Cross-Scheme Multimodal Audio & Video Audition */}
      <div className="bg-white border border-slate-200 rounded-lg p-3.5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="font-display font-semibold text-xs text-slate-900">
              Cross-Scheme Recovered Output Audition
            </div>
            <div className="text-[11px] text-slate-500">
              Audition recovered baseband outputs across all 6 modulation schemes under identical channel impairments
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <StageAudioButton
              stageId="perf-orig"
              label="Original Input"
              samples={workingMsg}
              sampleRate={activeSignal.sampleRate}
              referencePeak={refPeak}
            />
            {rows.map((r) => (
              <StageAudioButton
                key={r.schemeId}
                stageId={`perf-${r.schemeId}`}
                label={r.label}
                samples={r.recoveredSamples}
                sampleRate={activeSignal.sampleRate}
                referencePeak={refPeak}
              />
            ))}
          </div>
        </div>

        {videoCompareFrames && (
          <div className="pt-2 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
            {videoCompareFrames.items.map((it) => (
              <StageVideoPreview
                key={it.id}
                title={it.label}
                caption={`Frame #${videoCompareFrames.fr.index + 1}`}
                rgba={it.rgba}
                width={videoCompareFrames.fr.width}
                height={videoCompareFrames.fr.height}
                psnrDb={it.psnr}
              />
            ))}
          </div>
        )}
      </div>

      {/* Quantitative Matrix */}
      <CollapsibleSection title="Theoretical vs. Simulated Performance Matrix" subtitle="Power, Bandwidth, SNR, Figure of Merit & Fidelity">
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Modulation</th>
                <th className="py-2 pr-3 font-medium">BW (Hz)</th>
                <th className="py-2 pr-3 font-medium">TX P_t (W)</th>
                <th className="py-2 pr-3 font-medium">P_c / P_SB (W)</th>
                <th className="py-2 pr-3 font-medium">Eff. η</th>
                <th className="py-2 pr-3 font-medium">Pre-Det SNR</th>
                <th className="py-2 pr-3 font-medium">Post-Det SNR</th>
                <th className="py-2 pr-3 font-medium">Theory FOM γ</th>
                <th className="py-2 pr-3 font-medium">RMSE (V)</th>
                <th className="py-2 font-medium">Corr ρ</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono text-[11px] text-slate-800">
              {rows.map((r) => (
                <tr key={r.schemeId} className="hover:bg-slate-50">
                  <td className="py-2 pr-3 font-sans font-semibold text-slate-900">{r.label}</td>
                  <td className="py-2 pr-3">{r.bandwidthHz.toFixed(0)}</td>
                  <td className="py-2 pr-3">{r.txPowerW.toFixed(3)}</td>
                  <td className="py-2 pr-3">
                    {r.carrierPowerW.toFixed(2)} / {r.sidebandPowerW.toFixed(2)}
                  </td>
                  <td className="py-2 pr-3">{r.powerEfficiencyPct.toFixed(1)}%</td>
                  <td className="py-2 pr-3">
                    {Number.isFinite(r.preDetectionSnrDb) ? `${r.preDetectionSnrDb.toFixed(1)} dB` : '∞'}
                  </td>
                  <td className="py-2 pr-3 font-semibold text-blue-700">
                    {r.postDetectionSnrDb.toFixed(1)} dB
                  </td>
                  <td className="py-2 pr-3">{r.theoreticalFom.toFixed(2)}</td>
                  <td className="py-2 pr-3">{r.rmse.toFixed(3)}</td>
                  <td className={`py-2 font-semibold ${r.correlation > 0.9 ? 'text-emerald-700' : 'text-amber-700'}`}>
                    {r.correlation.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </CollapsibleSection>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <SignalPlot
          title="Pre-Detection vs. Post-Detection SNR by Scheme (1:AM, 2:DSB, 3:SSB, 4:VSB, 5:FM, 6:PM)"
          stageLabel="Empirical Noise Performance Comparison"
          traces={[
            { id: 'pre', label: 'Pre-Detection SNR (dB)', data: preSnrs, color: signalColor('channel', theme), dashed: true },
            { id: 'post', label: 'Post-Detection SNR (dB)', data: postSnrs, color: signalColor('recovered', theme), lineWidth: 2 },
          ]}
          xValues={schemeIndices}
          xLabel="Scheme Index"
          xUnit=""
          yLabel="SNR"
          yUnit="dB"
          showMarkers
          height={220}
        />
        <SignalPlot
          title="RF Transmission Bandwidth Requirement (1:AM .. 6:PM)"
          stageLabel="Bandwidth vs Power-Noise Tradeoff"
          traces={[{ id: 'bw', label: 'Occupied BW (Hz)', data: bandwidths, color: signalColor('theory', theme) }]}
          xValues={schemeIndices}
          xLabel="Scheme Index"
          xUnit=""
          yLabel="Bandwidth"
          yUnit="Hz"
          stemMode
          height={220}
        />
      </div>

      <TheoryCard
        title="Figure of Merit & Power-Bandwidth Tradeoff"
        equation="γ_DSB-SC = 1,   γ_SSB = 1,   γ_AM = μ²m̄² / (1 + μ²m̄²),   γ_FM = 3β²m̄²,   γ_PM = k_p²m̄²"
        variables="γ = SNR_o / SNR_c: Figure of Merit, m̄²: normalized message power, β: FM modulation index"
        explanation="DSB-SC and SSB achieve γ = 1 (with SSB consuming half the RF bandwidth). Conventional AM suffers γ ≤ 1/3 due to carrier power. Wideband FM achieves γ > 1 (noise suppression gain) by expanding RF bandwidth to 2(Δf + W)."
      />
    </div>
  );
};
