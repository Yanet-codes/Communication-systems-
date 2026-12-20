import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Film, Music, RotateCcw, Upload, Waves } from 'lucide-react';
import { useSim } from '../../context/SimContext';
import { computeSpectrum } from '../../dsp/fft';
import { computeSignalMetrics, resampleSignal } from '../../dsp/signalGen';
import { extractVideoMedia, reconstructFrameFromLuminance } from '../../dsp/videoProcessor';
import { ArbitraryInputMode, ExtractedVideoFrame, GeneratedWaveformType } from '../../types/sim';
import { SignalPlot } from '../plots/SignalPlot';
import { CollapsibleSection, MetricTile, ParameterSlider, StickyControlPanel, TheoryCard } from '../ui/LabPrimitives';
import { StageAudioButton, StageVideoPreview } from '../ui/StageOutputCard';
import { useTheme } from '../../theme/ThemeContext';
import { plotTheme, signalColor } from '../../theme/palette';

const VideoThumbCanvas: React.FC<{
  frame: ExtractedVideoFrame;
  selected: boolean;
  onClick: () => void;
}> = ({ frame, selected, onClick }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    c.width = frame.width;
    c.height = frame.height;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.putImageData(new ImageData(new Uint8ClampedArray(frame.rgbaOriginal), frame.width, frame.height), 0, 0);
  }, [frame]);

  return (
    <button
      type="button"
      onClick={onClick}
      className={`shrink-0 flex flex-col items-center p-1 rounded border text-[10px] font-mono transition-colors ${
        selected ? 'border-blue-600 bg-blue-50 text-blue-800' : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
      }`}
    >
      <canvas ref={ref} className="w-16 h-10 object-contain bg-black rounded-sm" />
      <span className="mt-0.5">#{frame.index + 1} · {frame.timestamp.toFixed(2)}s</span>
    </button>
  );
};

const WAVEFORM_OPTIONS: Array<{ id: GeneratedWaveformType; label: string }> = [
  { id: 'sine', label: 'Sinusoidal' },
  { id: 'cosine', label: 'Cosinusoidal' },
  { id: 'triangle', label: 'Triangular' },
  { id: 'square', label: 'Square' },
  { id: 'rectPulse', label: 'Rectangular Pulse' },
  { id: 'pulseTrain', label: 'Pulse Train' },
  { id: 'sawtooth', label: 'Sawtooth' },
  { id: 'arbitrary', label: 'Arbitrary' },
];

export const InputSignalLab: React.FC = () => {
  const {
    signalCfg,
    setSignalCfg,
    audioMedia,
    setAudioMedia,
    videoMedia,
    setVideoMedia,
    selectedVideoFrameIdx,
    setSelectedVideoFrameIdx,
    activeSignal,
    resetSignalPanel,
  } = useSim();
  const { theme } = useTheme();

  const [audioDecodeError, setAudioDecodeError] = useState<string | null>(null);
  const [audioLoading, setAudioLoading] = useState(false);
  const [rawAudioChannels, setRawAudioChannels] = useState<{ left: Float64Array; right: Float64Array | null; fs: number } | null>(null);

  const [videoLoading, setVideoLoading] = useState(false);
  const [videoProgress, setVideoProgress] = useState(0);
  const [videoError, setVideoError] = useState<string | null>(null);

  const framePreviewRef = useRef<HTMLCanvasElement | null>(null);
  const drawCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [isDrawingWave, setIsDrawingWave] = useState(false);

  const metrics = useMemo(
    () => computeSignalMetrics(activeSignal.samples, activeSignal.sampleRate),
    [activeSignal]
  );

  const spectrum = useMemo(
    () => computeSpectrum(activeSignal.samples, activeSignal.sampleRate, { window: 'hann' }),
    [activeSignal]
  );

  const phaseDegArray = useMemo(() => {
    const arr = new Float64Array(spectrum.phaseRad.length);
    for (let i = 0; i < arr.length; i++) arr[i] = (spectrum.phaseRad[i] * 180) / Math.PI;
    return arr;
  }, [spectrum]);

  // Render selected video frame preview canvas
  useEffect(() => {
    if (!videoMedia || !videoMedia.frames.length || !framePreviewRef.current) return;
    const frame = videoMedia.frames[Math.max(0, Math.min(videoMedia.frames.length - 1, selectedVideoFrameIdx))];
    const canvas = framePreviewRef.current;
    canvas.width = frame.width;
    canvas.height = frame.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = new ImageData(new Uint8ClampedArray(frame.rgbaOriginal), frame.width, frame.height);
    ctx.putImageData(img, 0, 0);
  }, [videoMedia, selectedVideoFrameIdx]);

  // Render interactive arbitrary waveform drawing canvas
  useEffect(() => {
    if (signalCfg.waveform !== 'arbitrary' || signalCfg.arbitraryMode !== 'drawn') return;
    const canvas = drawCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    const pt = plotTheme(theme);
    ctx.fillStyle = pt.bg;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = pt.zeroAxis;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    const pts = signalCfg.arbitraryPoints;
    ctx.strokeStyle = signalColor('message', theme);
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const px = (idx / (pts.length - 1)) * w;
      const py = ((1 - p) / 2) * h;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    ctx.fillStyle = signalColor('envelope', theme);
    pts.forEach((p, idx) => {
      const px = (idx / (pts.length - 1)) * w;
      const py = ((1 - p) / 2) * h;
      ctx.beginPath();
      ctx.arc(px, py, 4, 0, Math.PI * 2);
      ctx.fill();
    });
  }, [signalCfg.waveform, signalCfg.arbitraryMode, signalCfg.arbitraryPoints, theme]);

  const handleDrawPointer = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = drawCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const xFrac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const yVal = Math.max(-1, Math.min(1, 1 - 2 * ((e.clientY - rect.top) / rect.height)));
    const idx = Math.round(xFrac * (signalCfg.arbitraryPoints.length - 1));
    setSignalCfg((prev) => {
      const next = [...prev.arbitraryPoints];
      next[idx] = parseFloat(yVal.toFixed(3));
      return { ...prev, arbitraryPoints: next };
    });
  };

  const handleAudioUpload = async (file: File) => {
    setAudioDecodeError(null);
    setAudioLoading(true);
    try {
      const buf = await file.arrayBuffer();
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      const decoded = await ctx.decodeAudioData(buf);
      const ch0 = new Float64Array(decoded.getChannelData(0));
      const ch1 = decoded.numberOfChannels > 1 ? new Float64Array(decoded.getChannelData(1)) : null;
      ctx.close().catch(() => {});

      const leftFull = new Float64Array(ch0.length);
      leftFull.set(ch0);
      const rightFull = ch1 ? new Float64Array(ch1.length) : null;
      if (rightFull && ch1) rightFull.set(ch1);
      setRawAudioChannels({ left: leftFull, right: rightFull, fs: decoded.sampleRate });

      const mono = new Float64Array(leftFull.length);
      for (let i = 0; i < mono.length; i++) {
        mono[i] = rightFull ? 0.5 * (leftFull[i] + rightFull[i]) : leftFull[i];
      }

      // Preserve complete audio duration and native sample rate by default (user can still resample via selector)
      const workFs = decoded.sampleRate;
      const workingSamples = mono;
      const note = `Complete ${decoded.duration.toFixed(2)} s recording (${mono.length.toLocaleString()} samples) decoded at native ${decoded.sampleRate} Hz (pitch & duration preserved).`;

      setAudioMedia({
        fileName: file.name,
        originalSampleRate: decoded.sampleRate,
        channels: decoded.numberOfChannels,
        originalDuration: decoded.duration,
        samples: workingSamples,
        workingSampleRate: workFs,
        rawMono: mono,
        channelMode: 'mono-mix',
        resampledNote: note,
      });
      setSignalCfg((prev) => ({ ...prev, sourceKind: 'audio' }));
    } catch (err) {
      setAudioDecodeError(err instanceof Error ? err.message : 'Unable to decode audio file in browser.');
    } finally {
      setAudioLoading(false);
    }
  };

  const updateAudioChannelOrRate = (mode: 'mono-mix' | 'left' | 'right', newFs: number) => {
    if (!audioMedia || !rawAudioChannels) return;
    const { left, right, fs } = rawAudioChannels;
    const base = new Float64Array(left.length);
    for (let i = 0; i < base.length; i++) {
      if (mode === 'left' || !right) base[i] = left[i];
      else if (mode === 'right') base[i] = right[i];
      else base[i] = 0.5 * (left[i] + right[i]);
    }
    const workingSamples = newFs === fs ? base : resampleSignal(base, fs, newFs);
    const downNote = newFs < fs ? ' Anti-alias low-pass applied before downsampling.' : '';
    setAudioMedia({
      ...audioMedia,
      channelMode: mode,
      workingSampleRate: newFs,
      samples: workingSamples,
      resampledNote: `Full recording (${(workingSamples.length / newFs).toFixed(2)} s, ${workingSamples.length.toLocaleString()} samples) · Channel: ${mode} · Working Fs = ${newFs} Hz (original ${fs} Hz, pitch & duration preserved).${downNote}`,
    });
  };

  const handleVideoUpload = async (file: File) => {
    setVideoError(null);
    setVideoLoading(true);
    setVideoProgress(5);
    try {
      const data = await extractVideoMedia(file, {
        maxFrames: 120,
        procWidth: 64,
        onProgress: (p) => setVideoProgress(p),
      });
      setVideoMedia(data);
      setSelectedVideoFrameIdx(0);
      setSignalCfg((prev) => ({ ...prev, sourceKind: 'video' }));
    } catch (err) {
      setVideoError(err instanceof Error ? err.message : 'Failed to decode video.');
    } finally {
      setVideoLoading(false);
    }
  };

  const activeVideoFrame = useMemo(() => {
    if (!videoMedia || !videoMedia.frames.length) return null;
    return videoMedia.frames[Math.max(0, Math.min(videoMedia.frames.length - 1, selectedVideoFrameIdx))];
  }, [videoMedia, selectedVideoFrameIdx]);

  const activeLuminanceRgba = useMemo(() => {
    if (!activeVideoFrame) return null;
    return reconstructFrameFromLuminance(activeVideoFrame.luminance, activeVideoFrame.width, activeVideoFrame.height);
  }, [activeVideoFrame]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Left Column: Input Selection & Signal Configuration */}
      <StickyControlPanel className="lg:col-span-4 space-y-4">
        <CollapsibleSection
          title="Signal Source & Type"
          subtitle="Unified Laboratory Input"
          action={
            <button
              type="button"
              onClick={resetSignalPanel}
              title="Reset only the signal settings in this panel to their defaults"
              className="text-xs text-slate-500 hover:text-slate-900 flex items-center gap-1"
            >
              <RotateCcw className="w-3 h-3" /> Reset
            </button>
          }
        >
          <div className="space-y-4">
            {/* Source Kind Tabs */}
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-lg">
              {[
                { id: 'generated', label: 'Generator', icon: Waves },
                { id: 'audio', label: 'Audio File', icon: Music },
                { id: 'video', label: 'Video File', icon: Film },
              ].map((tab) => {
                const Icon = tab.icon;
                const active = signalCfg.sourceKind === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setSignalCfg((prev) => ({ ...prev, sourceKind: tab.id as typeof prev.sourceKind }))}
                    className={`flex items-center justify-center gap-1.5 px-2 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                      active ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    {tab.label}
                  </button>
                );
              })}
            </div>

            {signalCfg.sourceKind === 'generated' && (
              <div className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1.5">Waveform Shape</label>
                  <div className="grid grid-cols-2 gap-1.5">
                    {WAVEFORM_OPTIONS.map((w) => (
                      <button
                        key={w.id}
                        type="button"
                        onClick={() =>
                          setSignalCfg((prev) => ({
                            ...prev,
                            waveform: w.id,
                            isPeriodic: w.id !== 'rectPulse',
                          }))
                        }
                        className={`px-2.5 py-1.5 text-xs font-medium rounded-md border text-left transition-colors truncate ${
                          signalCfg.waveform === w.id
                            ? 'bg-blue-50 border-blue-500 text-blue-800'
                            : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        {w.label}
                      </button>
                    ))}
                  </div>
                </div>

                <ParameterSlider
                  label="Peak Amplitude (A)"
                  value={signalCfg.amplitude}
                  min={0.1}
                  max={5.0}
                  step={0.1}
                  unit="V"
                  hint="Peak excursion of the baseband message signal."
                  onChange={(v) => setSignalCfg((p) => ({ ...p, amplitude: v }))}
                />

                {signalCfg.waveform !== 'rectPulse' && (
                  <ParameterSlider
                    label="Fundamental Frequency (f₀)"
                    value={signalCfg.frequency}
                    min={5}
                    max={400}
                    step={1}
                    unit="Hz"
                    hint="Baseband message frequency (keep < f_s / 2)."
                    onChange={(v) => setSignalCfg((p) => ({ ...p, frequency: v }))}
                  />
                )}

                {signalCfg.waveform === 'rectPulse' && (
                  <>
                    <ParameterSlider
                      label="Pulse Width (τ)"
                      value={signalCfg.pulseWidth}
                      min={0.002}
                      max={0.1}
                      step={0.001}
                      unit="s"
                      hint="Non-periodic rectangular pulse width; spectrum follows sinc(f·τ)."
                      onChange={(v) => setSignalCfg((p) => ({ ...p, pulseWidth: v }))}
                    />
                    <ParameterSlider
                      label="Pulse Center (t₀)"
                      value={signalCfg.pulseCenter}
                      min={0.01}
                      max={Math.max(0.05, signalCfg.duration - 0.01)}
                      step={0.002}
                      unit="s"
                      onChange={(v) => setSignalCfg((p) => ({ ...p, pulseCenter: v }))}
                    />
                  </>
                )}

                {(signalCfg.waveform === 'square' || signalCfg.waveform === 'pulseTrain') && (
                  <ParameterSlider
                    label="Duty Cycle"
                    value={signalCfg.dutyCycle * 100}
                    min={5}
                    max={95}
                    step={1}
                    unit="%"
                    onChange={(v) => setSignalCfg((p) => ({ ...p, dutyCycle: v / 100 }))}
                  />
                )}

                <ParameterSlider
                  label="Initial Phase (φ)"
                  value={signalCfg.phaseDeg}
                  min={-180}
                  max={180}
                  step={5}
                  unit="deg"
                  onChange={(v) => setSignalCfg((p) => ({ ...p, phaseDeg: v }))}
                />

                <ParameterSlider
                  label="DC Offset"
                  value={signalCfg.dcOffset}
                  min={-2}
                  max={2}
                  step={0.05}
                  unit="V"
                  onChange={(v) => setSignalCfg((p) => ({ ...p, dcOffset: v }))}
                />

                <ParameterSlider
                  label="Signal Duration (T)"
                  value={signalCfg.duration}
                  min={0.02}
                  max={0.5}
                  step={0.01}
                  unit="s"
                  onChange={(v) => setSignalCfg((p) => ({ ...p, duration: v }))}
                />

                <ParameterSlider
                  label="Sampling Frequency (f_s)"
                  value={signalCfg.sampleRate}
                  min={4000}
                  max={48000}
                  step={1000}
                  unit="Hz"
                  hint={`Produces ${Math.round(signalCfg.duration * signalCfg.sampleRate)} discrete samples.`}
                  onChange={(v) => setSignalCfg((p) => ({ ...p, sampleRate: v }))}
                />

                {signalCfg.waveform === 'arbitrary' && (
                  <div className="pt-2 border-t border-slate-200 space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-800">Arbitrary Waveform Input</span>
                      <div className="flex gap-1 bg-slate-100 p-0.5 rounded">
                        {(['formula', 'drawn', 'samples'] as ArbitraryInputMode[]).map((m) => (
                          <button
                            key={m}
                            type="button"
                            onClick={() => setSignalCfg((p) => ({ ...p, arbitraryMode: m }))}
                            className={`px-2 py-0.5 text-[11px] rounded capitalize ${
                              signalCfg.arbitraryMode === m ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                            }`}
                          >
                            {m}
                          </button>
                        ))}
                      </div>
                    </div>

                    {signalCfg.arbitraryMode === 'formula' && (
                      <div className="space-y-1.5">
                        <input
                          type="text"
                          value={signalCfg.arbitraryFormula}
                          onChange={(e) => setSignalCfg((p) => ({ ...p, arbitraryFormula: e.target.value }))}
                          className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                        />
                        <p className="text-[11px] text-slate-500">
                          Variables: <span className="font-mono">t, f, A, pi</span> · Functions:{' '}
                          <span className="font-mono">sin, cos, sinc, rect, tri, step, exp</span>
                        </p>
                      </div>
                    )}

                    {signalCfg.arbitraryMode === 'drawn' && (
                      <div className="space-y-1.5">
                        <canvas
                          ref={drawCanvasRef}
                          width={320}
                          height={120}
                          onMouseDown={(e) => {
                            setIsDrawingWave(true);
                            handleDrawPointer(e);
                          }}
                          onMouseMove={(e) => isDrawingWave && handleDrawPointer(e)}
                          onMouseUp={() => setIsDrawingWave(false)}
                          onMouseLeave={() => setIsDrawingWave(false)}
                          className="w-full h-28 rounded border border-slate-300 cursor-crosshair"
                        />
                        <label className="flex items-center gap-2 text-xs text-slate-700">
                          <input
                            type="checkbox"
                            checked={signalCfg.isPeriodic}
                            onChange={(e) => setSignalCfg((p) => ({ ...p, isPeriodic: e.target.checked }))}
                          />
                          Repeat drawn shape periodically at f₀
                        </label>
                      </div>
                    )}

                    {signalCfg.arbitraryMode === 'samples' && (
                      <textarea
                        rows={3}
                        value={signalCfg.arbitrarySamplesText}
                        onChange={(e) => setSignalCfg((p) => ({ ...p, arbitrarySamplesText: e.target.value }))}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 rounded-md"
                        placeholder="Comma-separated sample values..."
                      />
                    )}
                  </div>
                )}
              </div>
            )}

            {signalCfg.sourceKind === 'audio' && (
              <div className="space-y-3">
                <label className="flex flex-col items-center justify-center gap-2 p-4 border-2 border-dashed border-slate-300 rounded-lg hover:border-blue-500 hover:bg-blue-50/30 cursor-pointer transition-colors">
                  <Upload className="w-5 h-5 text-blue-600" />
                  <span className="text-xs font-medium text-slate-700">
                    {audioLoading ? 'Decoding audio...' : 'Upload WAV, MP3, AAC, or OGG'}
                  </span>
                  <input
                    type="file"
                    accept="audio/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleAudioUpload(f);
                    }}
                  />
                </label>

                {audioDecodeError && (
                  <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded p-2.5">
                    {audioDecodeError}
                  </div>
                )}

                {audioMedia && (
                  <div className="space-y-3 bg-slate-50 border border-slate-200 rounded-md p-3 text-xs">
                    <div className="font-semibold text-slate-900 truncate">{audioMedia.fileName}</div>
                    <div className="text-slate-600 space-y-1 font-mono text-[11px]">
                      <div>Native Fs: {audioMedia.originalSampleRate} Hz · Channels: {audioMedia.channels}</div>
                      <div>Original Duration: {audioMedia.originalDuration.toFixed(2)} s</div>
                      <div>Working Samples: {audioMedia.samples.length.toLocaleString()}</div>
                    </div>
                    <p className="text-[11px] text-slate-600 leading-snug">{audioMedia.resampledNote}</p>

                    <div className="space-y-2 pt-1">
                      <label className="block text-[11px] font-medium text-slate-700">Working Sample Rate (Pitch Preserved)</label>
                      <select
                        value={audioMedia.workingSampleRate}
                        onChange={(e) => {
                          const nfs = parseInt(e.target.value, 10);
                          updateAudioChannelOrRate(audioMedia.channelMode, nfs);
                        }}
                        className="w-full px-2 py-1.5 text-xs bg-white border border-slate-300 rounded"
                      >
                        {[8000, 11025, 16000, 22050, audioMedia.originalSampleRate]
                          .filter((v, i, a) => a.indexOf(v) === i)
                          .sort((a, b) => a - b)
                          .map((r) => (
                            <option key={r} value={r}>
                              {r} Hz {r === audioMedia.originalSampleRate ? '(Native)' : ''}
                            </option>
                          ))}
                      </select>

                      {audioMedia.channels > 1 && (
                        <div>
                          <label className="block text-[11px] font-medium text-slate-700 mb-1">Channel Routing</label>
                          <div className="grid grid-cols-3 gap-1">
                            {(['mono-mix', 'left', 'right'] as const).map((m) => (
                              <button
                                key={m}
                                type="button"
                                onClick={() => updateAudioChannelOrRate(m, audioMedia.workingSampleRate)}
                                className={`py-1 text-[11px] rounded border capitalize ${
                                  audioMedia.channelMode === m
                                    ? 'bg-blue-600 text-white border-blue-600'
                                    : 'bg-white text-slate-700 border-slate-300'
                                }`}
                              >
                                {m}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      <div className="pt-2 border-t border-slate-200 flex flex-wrap gap-1.5">
                        <StageAudioButton
                          stageId="input-audio-native"
                          label={`Play Native (${audioMedia.originalSampleRate} Hz)`}
                          samples={audioMedia.rawMono}
                          sampleRate={audioMedia.originalSampleRate}
                          referencePeak={Math.max(1, metrics.peakAbs)}
                        />
                        <StageAudioButton
                          stageId="input-audio-working"
                          label={`Play Resampled (${audioMedia.workingSampleRate} Hz)`}
                          samples={audioMedia.samples}
                          sampleRate={audioMedia.workingSampleRate}
                          referencePeak={Math.max(1, metrics.peakAbs)}
                          variant="primary"
                        />
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {signalCfg.sourceKind === 'video' && (
              <div className="space-y-3">
                <label className="flex flex-col items-center justify-center gap-2 p-4 border-2 border-dashed border-slate-300 rounded-lg hover:border-blue-500 hover:bg-blue-50/30 cursor-pointer transition-colors">
                  <Upload className="w-5 h-5 text-blue-600" />
                  <span className="text-xs font-medium text-slate-700">
                    {videoLoading ? `Extracting frames (${videoProgress}%)...` : 'Upload MP4 or WebM Video'}
                  </span>
                  <input
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleVideoUpload(f);
                    }}
                  />
                </label>

                {videoError && (
                  <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded p-2.5">
                    {videoError}
                  </div>
                )}

                {videoMedia && (
                  <div className="space-y-3 bg-slate-50 border border-slate-200 rounded-md p-3 text-xs">
                    <div className="font-semibold text-slate-900 truncate">{videoMedia.fileName}</div>
                    <div className="font-mono text-[11px] text-slate-600 space-y-0.5">
                      <div>Source: {videoMedia.width}×{videoMedia.height} · {videoMedia.duration.toFixed(2)} s</div>
                      <div>Raster Stream: {videoMedia.procWidth}×{videoMedia.procHeight} @ {videoMedia.fps.toFixed(1)} fps ({videoMedia.frames.length} frames)</div>
                      <div>Audio Track: {videoMedia.audioTrack ? `${videoMedia.audioTrack.originalSampleRate} Hz extracted` : 'None detected'}</div>
                    </div>

                    <div className="flex items-center gap-3">
                      <canvas
                        ref={framePreviewRef}
                        className="w-28 h-20 object-contain bg-slate-900 rounded border border-slate-300"
                      />
                      <div className="flex-1 space-y-1">
                        <div className="text-[11px] font-medium text-slate-700">
                          Frame #{selectedVideoFrameIdx + 1} · t ={' '}
                          {videoMedia.frames[selectedVideoFrameIdx]?.timestamp.toFixed(3)} s
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={Math.max(0, videoMedia.frames.length - 1)}
                          step={1}
                          value={selectedVideoFrameIdx}
                          onChange={(e) => setSelectedVideoFrameIdx(parseInt(e.target.value, 10))}
                          className="w-full lab-slider"
                        />
                        {videoMedia.audioTrack && (
                          <button
                            type="button"
                            onClick={() => {
                              setAudioMedia(videoMedia.audioTrack);
                              setSignalCfg((p) => ({ ...p, sourceKind: 'audio' }));
                            }}
                            className="text-[11px] text-blue-600 hover:underline font-medium"
                          >
                            Switch active signal to extracted Audio Track
                          </button>
                        )}
                      </div>
                    </div>

                    <p className="text-[11px] text-slate-500 leading-snug">
                      Analog Video Representation: Each frame is raster-scanned row-by-row into an ordered luminance waveform m(t) ∈ [-1, +1] V for modulation and frame-by-frame reconstruction.
                    </p>
                  </div>
                )}
              </div>
            )}

            {/* Immediate Stage Audio Monitor */}
            <div className="pt-2 border-t border-slate-200 flex flex-wrap items-center justify-between gap-2">
              <StageAudioButton
                stageId="input-active-signal"
                label="Play Active Input Signal"
                samples={activeSignal.samples}
                sampleRate={activeSignal.sampleRate}
                referencePeak={Math.max(1, metrics.peakAbs)}
                variant="primary"
              />
              {videoMedia?.audioTrack && signalCfg.sourceKind === 'video' && (
                <StageAudioButton
                  stageId="input-video-audio-track"
                  label="Play Video Audio Track"
                  samples={videoMedia.audioTrack.samples}
                  sampleRate={videoMedia.audioTrack.workingSampleRate}
                />
              )}
            </div>
          </div>
        </CollapsibleSection>
      </StickyControlPanel>

      {/* Right Column: Mandatory Signal Visualization & Probes */}
      <div className="lg:col-span-8 space-y-4">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
          <MetricTile label="Sampling Rate" value={`${metrics.sampleRate}`} unit="Hz" />
          <MetricTile label="Samples (N)" value={`${metrics.sampleCount}`} />
          <MetricTile label="Duration" value={metrics.duration.toFixed(4)} unit="s" />
          <MetricTile label="Peak |m(t)|" value={metrics.peakAbs.toFixed(3)} unit="V" />
          <MetricTile label="RMS Value" value={metrics.rms.toFixed(3)} unit="V" />
          <MetricTile label="Avg Power (1Ω)" value={metrics.averagePower.toFixed(4)} unit="W" />
        </div>

        {signalCfg.sourceKind === 'video' && videoMedia && activeVideoFrame && activeLuminanceRgba && (
          <div className="bg-white border border-slate-200 rounded-lg p-3.5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-display font-semibold text-xs text-slate-900">
                  Immediate Video Source & Extracted Frame Sequence
                </div>
                <div className="text-[11px] text-slate-500">
                  Original video, frame #{activeVideoFrame.index + 1} RGB, BT.601 luminance raster scanline representation
                </div>
              </div>
              <span className="font-mono text-[11px] text-slate-600">
                Frame {activeVideoFrame.index + 1}/{videoMedia.frames.length} · t = {activeVideoFrame.timestamp.toFixed(3)} s
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div className="bg-slate-900 border border-slate-700 rounded-md p-2 flex flex-col gap-1">
                <div className="text-[10px] font-mono text-slate-200 font-semibold">Original Video File</div>
                <video
                  src={videoMedia.objectUrl}
                  controls
                  className="w-full aspect-video bg-black rounded border border-slate-800"
                />
                <div className="text-[10px] text-slate-400 truncate">
                  {videoMedia.width}×{videoMedia.height} · {videoMedia.duration.toFixed(2)} s
                </div>
              </div>
              <StageVideoPreview
                title={`Extracted RGB Frame #${activeVideoFrame.index + 1}`}
                caption={`Timestamp ${activeVideoFrame.timestamp.toFixed(3)} s`}
                rgba={activeVideoFrame.rgbaOriginal}
                width={activeVideoFrame.width}
                height={activeVideoFrame.height}
              />
              <StageVideoPreview
                title="Luminance Scanline Frame (TX Input)"
                caption={`${activeVideoFrame.width}×${activeVideoFrame.height} BT.601 Y ∈ [-1, +1] V`}
                rgba={activeLuminanceRgba}
                width={activeVideoFrame.width}
                height={activeVideoFrame.height}
              />
            </div>

            <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
              {videoMedia.frames.map((fr) => (
                <VideoThumbCanvas
                  key={fr.index}
                  frame={fr}
                  selected={fr.index === activeVideoFrame.index}
                  onClick={() => setSelectedVideoFrameIdx(fr.index)}
                />
              ))}
            </div>
          </div>
        )}

        <SignalPlot
          title={`Time-Domain Input Signal — ${activeSignal.label}`}
          stageLabel={activeSignal.isPeriodic ? 'Periodic Signal' : 'Finite-Duration / Non-Periodic Signal'}
          traces={[{ id: 'input', label: 'm(t)', data: activeSignal.samples, color: signalColor('message', theme) }]}
          sampleRate={activeSignal.sampleRate}
          xLabel="Time"
          xUnit="s"
          yLabel="Amplitude"
          yUnit="V"
          height={250}
        />

        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <SignalPlot
            title="Amplitude Spectrum |M(f)|"
            stageLabel={`Δf = ${spectrum.df.toFixed(2)} Hz · 99% BW ≈ ${metrics.bandwidth99.toFixed(1)} Hz`}
            traces={[{ id: 'mag', label: '|M(f)|', data: spectrum.magnitude, color: signalColor('spectrum', theme) }]}
            xValues={spectrum.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="Magnitude"
            yUnit="V"
            xMinInit={0}
            xMaxInit={Math.min(activeSignal.sampleRate / 2, Math.max(500, metrics.bandwidth99 * 3))}
            height={220}
          />

          <SignalPlot
            title="Phase Spectrum ∠M(f)"
            stageLabel="Single-Sided Phase (deg)"
            traces={[{ id: 'phase', label: '∠M(f)', data: phaseDegArray, color: signalColor('theory', theme) }]}
            xValues={spectrum.frequencies}
            xLabel="Frequency"
            xUnit="Hz"
            yLabel="Phase"
            yUnit="deg"
            xMinInit={0}
            xMaxInit={Math.min(activeSignal.sampleRate / 2, Math.max(500, metrics.bandwidth99 * 3))}
            height={220}
          />
        </div>

        <TheoryCard
          title="Continuous vs. Discrete Signal & Spectral Representation"
          equation="X[k] = Σ_{n=0}^{N-1} x[n] · e^{-j 2π k n / N},   Δf = f_s / N,   P = (1/N) Σ |x[n]|^2"
          variables="x[n]: discrete samples (V), f_s: sampling rate (Hz), N: sample count, Δf: frequency bin spacing (Hz)"
          explanation="Every continuous-time waveform x(t) is represented numerically over a finite observation window T = N/f_s. Periodic signals exhibit discrete harmonic line spectra at multiples of f₀, whereas finite-duration non-periodic pulses (like a single rectangular pulse) yield a continuous sinc-like spectral envelope sampled at resolution Δf = 1/T."
          application="All downstream laboratories (Sampling, AM, FM/PM, Channel Noise, Superheterodyne RX, and End-to-End System) operate directly on this exact sample vector."
        />
      </div>
    </div>
  );
};
