import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, Play, Square, Volume2 } from 'lucide-react';
import { audioMonitor, useAudioMonitorId } from '../../dsp/audioMonitor';
import { computeSpectrum } from '../../dsp/fft';
import { computeSignalMetrics } from '../../dsp/signalGen';
import { useTheme } from '../../theme/ThemeContext';
import { signalColor } from '../../theme/palette';
import { SignalPlot } from '../plots/SignalPlot';

export const StageAudioButton: React.FC<{
  stageId: string;
  label: string;
  samples: Float64Array;
  sampleRate: number;
  referencePeak?: number;
  variant?: 'primary' | 'secondary';
  disabledReason?: string;
}> = ({ stageId, label, samples, sampleRate, referencePeak, variant = 'secondary', disabledReason }) => {
  const activeId = useAudioMonitorId();
  const isPlaying = activeId === stageId;

  if (disabledReason) {
    return (
      <span
        title={disabledReason}
        className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium bg-slate-100 text-slate-500 border border-slate-200 rounded"
      >
        <Volume2 className="w-3 h-3 opacity-50" />
        {disabledReason}
      </span>
    );
  }

  return (
    <button
      type="button"
      onClick={() => {
        if (isPlaying) audioMonitor.stop();
        else audioMonitor.play(stageId, samples, sampleRate, { referencePeak });
      }}
      className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
        isPlaying
          ? 'bg-rose-600 text-white hover:bg-rose-700'
          : variant === 'primary'
            ? 'bg-blue-600 text-white hover:bg-blue-700'
            : 'bg-slate-100 text-slate-800 hover:bg-slate-200 border border-slate-200'
      }`}
    >
      {isPlaying ? <Square className="w-3 h-3" /> : <Play className="w-3 h-3" />}
      {isPlaying ? `Stop ${label}` : label}
    </button>
  );
};

export const StageVideoPreview: React.FC<{
  title: string;
  caption: string;
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  psnrDb?: number;
}> = ({ title, caption, rgba, width, height, psnrDb }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c || rgba.length !== width * height * 4) return;
    c.width = width;
    c.height = height;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  }, [rgba, width, height]);

  return (
    <div className="bg-slate-900 border border-slate-700 rounded-md p-2 flex flex-col gap-1">
      <div className="flex items-center justify-between gap-2 text-[10px] font-mono">
        <span className="text-slate-200 font-semibold truncate">{title}</span>
        {psnrDb !== undefined && (
          <span className="text-cyan-300 shrink-0">PSNR {psnrDb.toFixed(1)} dB</span>
        )}
      </div>
      <canvas
        ref={canvasRef}
        className="w-full aspect-video object-contain bg-black rounded border border-slate-800"
      />
      <div className="text-[10px] text-slate-400 leading-tight truncate">{caption}</div>
    </div>
  );
};

export interface StageOutputCardProps {
  stageId: string;
  title: string;
  subtitle: string;
  samples: Float64Array;
  sampleRate: number;
  traceColor?: string;
  referencePeak?: number;
  isPassband?: boolean;
  carrierFreqHz?: number;
  monitorSamples?: Float64Array;
  monitorLabel?: string;
  videoPreview?: {
    title: string;
    caption: string;
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    psnrDb?: number;
    secondaryTitle?: string;
    secondaryCaption?: string;
    secondaryRgba?: Uint8ClampedArray;
  };
  defaultExpanded?: boolean;
  extraMetric?: string;
}

/**
 * Immediate stage-by-stage multimodal output panel:
 * Always exposes actual waveform, frequency spectrum, numerical metrics, audio monitor, and video preview.
 */
export const StageOutputCard: React.FC<StageOutputCardProps> = ({
  stageId,
  title,
  subtitle,
  samples,
  sampleRate,
  traceColor,
  referencePeak,
  isPassband = false,
  carrierFreqHz = 0,
  monitorSamples,
  monitorLabel = 'Play Baseband Monitor',
  videoPreview,
  defaultExpanded = true,
  extraMetric,
}) => {
  const { theme } = useTheme();
  const resolvedTraceColor = traceColor ?? signalColor('message', theme);
  const [expanded, setExpanded] = useState(defaultExpanded);
  const [viewMode, setViewMode] = useState<'both' | 'time' | 'freq'>('both');

  const metrics = useMemo(() => computeSignalMetrics(samples, sampleRate), [samples, sampleRate]);
  const spectrum = useMemo(() => computeSpectrum(samples, sampleRate, { window: 'hann' }), [samples, sampleRate]);

  // Audible carrier limit check: carriers <= 4000 Hz are genuinely audible; > 4000 Hz are labeled as non-audible RF passband
  const isRfAudible = !isPassband || carrierFreqHz <= 4000;

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="px-3.5 py-2.5 bg-slate-50/80 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          className="flex items-center gap-2 text-left min-w-0"
        >
          {expanded ? (
            <ChevronDown className="w-4 h-4 text-slate-500 shrink-0" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-500 shrink-0" />
          )}
          <div className="min-w-0">
            <div className="font-display font-semibold text-xs text-slate-900 truncate">{title}</div>
            <div className="text-[11px] text-slate-500 truncate">{subtitle}</div>
          </div>
        </button>

        <div className="flex flex-wrap items-center gap-2">
          <div className="hidden sm:flex items-center gap-2 font-mono text-[11px] text-slate-600 mr-1">
            <span>RMS {metrics.rms.toFixed(3)} V</span>
            <span>·</span>
            <span>P {metrics.averagePower.toFixed(4)} W</span>
            {extraMetric && (
              <>
                <span>·</span>
                <span className="text-blue-700 font-semibold">{extraMetric}</span>
              </>
            )}
          </div>

          {!isPassband ? (
            <StageAudioButton
              stageId={`${stageId}-direct`}
              label="Play Stage Audio"
              samples={samples}
              sampleRate={sampleRate}
              referencePeak={referencePeak}
              variant="primary"
            />
          ) : (
            <div className="flex flex-wrap items-center gap-1.5">
              {isRfAudible ? (
                <StageAudioButton
                  stageId={`${stageId}-rf`}
                  label={`Play RF (${carrierFreqHz.toFixed(0)} Hz)`}
                  samples={samples}
                  sampleRate={sampleRate}
                  referencePeak={referencePeak}
                />
              ) : (
                <StageAudioButton
                  stageId={`${stageId}-rf-blocked`}
                  label=""
                  samples={samples}
                  sampleRate={sampleRate}
                  disabledReason={`RF Passband (${carrierFreqHz.toFixed(0)} Hz) — Non-audible`}
                />
              )}
              {monitorSamples && (
                <StageAudioButton
                  stageId={`${stageId}-mon`}
                  label={monitorLabel}
                  samples={monitorSamples}
                  sampleRate={sampleRate}
                  referencePeak={referencePeak}
                  variant="primary"
                />
              )}
            </div>
          )}
        </div>
      </div>

      {expanded && (
        <div className="p-3 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] text-slate-500 font-mono">
              N = {metrics.sampleCount} · f_s = {sampleRate} Hz · Peak = {metrics.peakAbs.toFixed(3)} V
            </span>
            <div className="flex items-center gap-1 bg-slate-100 p-0.5 rounded text-[11px]">
              {(['both', 'time', 'freq'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setViewMode(m)}
                  className={`px-2 py-0.5 rounded capitalize ${
                    viewMode === m ? 'bg-white text-slate-900 shadow-sm font-medium' : 'text-slate-600'
                  }`}
                >
                  {m === 'both' ? 'Wave + Spec' : m === 'time' ? 'Waveform' : 'Spectrum'}
                </button>
              ))}
            </div>
          </div>

          <div
            className={`grid gap-3 ${
              videoPreview
                ? viewMode === 'both'
                  ? 'grid-cols-1 xl:grid-cols-12'
                  : 'grid-cols-1 lg:grid-cols-12'
                : viewMode === 'both'
                  ? 'grid-cols-1 xl:grid-cols-2'
                  : 'grid-cols-1'
            }`}
          >
            {(viewMode === 'both' || viewMode === 'time') && (
              <div className={videoPreview ? (viewMode === 'both' ? 'xl:col-span-4' : 'lg:col-span-8') : ''}>
                <SignalPlot
                  title="Waveform"
                  stageLabel={title}
                  traces={[{ id: `${stageId}-w`, label: title, data: samples, color: resolvedTraceColor }]}
                  sampleRate={sampleRate}
                  xLabel="t"
                  xUnit="s"
                  yLabel="Amp"
                  yUnit="V"
                  height={160}
                />
              </div>
            )}

            {(viewMode === 'both' || viewMode === 'freq') && (
              <div className={videoPreview ? (viewMode === 'both' ? 'xl:col-span-4' : 'lg:col-span-8') : ''}>
                <SignalPlot
                  title="Frequency Spectrum"
                  stageLabel={`Δf = ${spectrum.df.toFixed(1)} Hz`}
                  traces={[{ id: `${stageId}-s`, label: '|X(f)|', data: spectrum.magnitude, color: signalColor('spectrum', theme) }]}
                  xValues={spectrum.frequencies}
                  xLabel="f"
                  xUnit="Hz"
                  yLabel="|X|"
                  yUnit="V"
                  height={160}
                />
              </div>
            )}

            {videoPreview && (
              <div className={viewMode === 'both' ? 'xl:col-span-4' : 'lg:col-span-4'}>
                <div className={`grid gap-2 ${videoPreview.secondaryRgba ? 'grid-cols-2' : 'grid-cols-1'}`}>
                  <StageVideoPreview
                    title={videoPreview.title}
                    caption={videoPreview.caption}
                    rgba={videoPreview.rgba}
                    width={videoPreview.width}
                    height={videoPreview.height}
                    psnrDb={videoPreview.psnrDb}
                  />
                  {videoPreview.secondaryRgba && videoPreview.secondaryTitle && (
                    <StageVideoPreview
                      title={videoPreview.secondaryTitle}
                      caption={videoPreview.secondaryCaption ?? ''}
                      rgba={videoPreview.secondaryRgba}
                      width={videoPreview.width}
                      height={videoPreview.height}
                    />
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
