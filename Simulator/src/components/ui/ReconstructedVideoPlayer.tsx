import React, { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Download, Pause, Play } from 'lucide-react';
import { audioMonitor } from '../../dsp/audioMonitor';
import { VideoMediaData } from '../../types/sim';
import { StageAudioButton } from './StageOutputCard';

export interface ReconstructedFrameEntry {
  rgba: Uint8ClampedArray;
  psnrDb: number;
  mse?: number;
}

interface ReconstructedVideoPlayerProps {
  videoMedia: VideoMediaData;
  reconstructedFrames: ReconstructedFrameEntry[];
  activeFrameIndex: number;
  onSelectFrame: (idx: number) => void;
  processing: boolean;
  processingPct: number;
  processedAudio?: Float64Array | null;
  processedAudioSampleRate?: number;
  audioReferencePeak?: number;
  stageLabel: string;
}

export const ReconstructedVideoPlayer: React.FC<ReconstructedVideoPlayerProps> = ({
  videoMedia,
  reconstructedFrames,
  activeFrameIndex,
  onSelectFrame,
  processing,
  processingPct,
  processedAudio,
  processedAudioSampleRate,
  audioReferencePeak = 1,
  stageLabel,
}) => {
  const [playing, setPlaying] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportNote, setExportNote] = useState<string | null>(null);

  const origCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const recCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number | null>(null);

  const safeIdx = Math.max(0, Math.min(videoMedia.frames.length - 1, activeFrameIndex));
  const currentFrame = videoMedia.frames[safeIdx];
  const currentRecon = reconstructedFrames[safeIdx];

  // Draw active Original & Reconstructed canvases whenever frame or reconstructed data updates
  useEffect(() => {
    if (!currentFrame) return;
    const { width: w, height: h, rgbaOriginal } = currentFrame;

    if (origCanvasRef.current) {
      const c = origCanvasRef.current;
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d');
      if (ctx) ctx.putImageData(new ImageData(new Uint8ClampedArray(rgbaOriginal), w, h), 0, 0);
    }

    if (recCanvasRef.current && currentRecon && currentRecon.rgba.length === w * h * 4) {
      const c = recCanvasRef.current;
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d');
      if (ctx) ctx.putImageData(new ImageData(new Uint8ClampedArray(currentRecon.rgba), w, h), 0, 0);
    }
  }, [currentFrame, currentRecon]);

  // Exact timestamp-synchronized Play/Pause loop with processed audio track
  useEffect(() => {
    if (!playing || videoMedia.frames.length === 0) return;

    const frames = videoMedia.frames;
    const totalDur = Math.max(0.1, videoMedia.duration);
    const startFrame = safeIdx >= frames.length - 1 ? 0 : safeIdx;
    const startOffsetSec = frames[startFrame]?.timestamp ?? 0;

    // Play the reconstructed/processed audio track from startOffsetSec if present
    const audioSamples = processedAudio ?? videoMedia.audioTrack?.samples ?? null;
    const audioFs = processedAudioSampleRate ?? videoMedia.audioTrack?.workingSampleRate ?? 16000;
    if (audioSamples && audioSamples.length > 0) {
      const startSample = Math.min(
        audioSamples.length - 1,
        Math.max(0, Math.floor(startOffsetSec * audioFs))
      );
      const slice = audioSamples.subarray(startSample);
      if (slice.length > 0) {
        audioMonitor.play(`rec-video-sync-${stageLabel}`, slice, audioFs, {
          referencePeak: audioReferencePeak,
        });
      }
    }

    const t0 = performance.now();
    let lastShown = startFrame;

    const tick = (now: number) => {
      const elapsedSec = startOffsetSec + (now - t0) / 1000;
      if (elapsedSec >= totalDur) {
        setPlaying(false);
        audioMonitor.stop();
        onSelectFrame(0);
        return;
      }

      // Find latest frame whose timestamp <= elapsedSec
      let targetIdx = lastShown;
      while (
        targetIdx + 1 < frames.length &&
        frames[targetIdx + 1].timestamp <= elapsedSec
      ) {
        targetIdx++;
      }
      if (targetIdx !== lastShown) {
        lastShown = targetIdx;
        onSelectFrame(targetIdx);
      }
      rafRef.current = window.requestAnimationFrame(tick);
    };

    rafRef.current = window.requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) window.cancelAnimationFrame(rafRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing]);

  // Stop playback cleanly on unmount
  useEffect(() => {
    return () => {
      if (rafRef.current !== null) window.cancelAnimationFrame(rafRef.current);
    };
  }, []);

  const canExportWebm =
    typeof window !== 'undefined' &&
    typeof MediaRecorder !== 'undefined' &&
    reconstructedFrames.length === videoMedia.frames.length &&
    reconstructedFrames.length > 0;

  const handleExportWebm = async () => {
    if (!canExportWebm || exporting) return;
    setExporting(true);
    setExportNote(null);
    setPlaying(false);
    audioMonitor.stop();

    let exportAudioCtx: AudioContext | null = null;
    try {
      const w = videoMedia.procWidth;
      const h = videoMedia.procHeight;
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('Canvas unavailable.');

      const fps = Math.max(1, videoMedia.fps);
      const stream = canvas.captureStream(fps);
      let audioSource: AudioBufferSourceNode | null = null;

      if (
        processedAudio &&
        processedAudio.length > 0 &&
        processedAudioSampleRate &&
        processedAudioSampleRate > 0 &&
        typeof AudioContext !== 'undefined'
      ) {
        try {
          exportAudioCtx = new AudioContext();
          const buf = exportAudioCtx.createBuffer(1, processedAudio.length, processedAudioSampleRate);
          const chData = buf.getChannelData(0);
          const peak = Math.max(1e-4, audioReferencePeak);
          for (let i = 0; i < processedAudio.length; i++) {
            const v = processedAudio[i] / peak;
            chData[i] = Math.max(-1, Math.min(1, Number.isFinite(v) ? v : 0));
          }
          const dest = exportAudioCtx.createMediaStreamDestination();
          audioSource = exportAudioCtx.createBufferSource();
          audioSource.buffer = buf;
          audioSource.connect(dest);
          const audioTrack = dest.stream.getAudioTracks()[0];
          if (audioTrack) stream.addTrack(audioTrack);
        } catch {
          // Proceed with video-only WebM export if audio muxing fails in this browser
        }
      }

      const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
        ? 'video/webm;codecs=vp9'
        : MediaRecorder.isTypeSupported('video/webm')
          ? 'video/webm'
          : '';
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      const chunks: BlobPart[] = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };

      const done = new Promise<Blob>((resolve) => {
        recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
      });

      recorder.start();
      if (audioSource) audioSource.start();
      const frameMs = Math.max(16, (videoMedia.duration * 1000) / reconstructedFrames.length);
      for (let i = 0; i < reconstructedFrames.length; i++) {
        ctx.putImageData(
          new ImageData(new Uint8ClampedArray(reconstructedFrames[i].rgba), w, h),
          0,
          0
        );
        await new Promise((r) => setTimeout(r, frameMs));
      }
      if (audioSource) {
        try {
          audioSource.stop();
        } catch {
          // already ended
        }
      }
      recorder.stop();

      const blob = await done;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `reconstructed-${videoMedia.fileName.replace(/\.[^.]+$/, '')}.webm`;
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 5000);
      setExportNote(
        audioSource
          ? 'Exported reconstructed luminance video + audio (.webm).'
          : 'Exported reconstructed luminance video (.webm).'
      );
    } catch (err) {
      setExportNote(err instanceof Error ? err.message : 'Unable to export .webm in this browser.');
    } finally {
      if (exportAudioCtx) {
        exportAudioCtx.close().catch(() => {});
      }
      setExporting(false);
    }
  };

  if (!currentFrame) return null;

  const avgPsnr =
    reconstructedFrames.length > 0
      ? reconstructedFrames.reduce((acc, r) => acc + r.psnrDb, 0) / reconstructedFrames.length
      : currentRecon?.psnrDb ?? 0;

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-3.5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="font-display font-semibold text-xs text-slate-900">
            Playable Reconstructed Video Stream — {stageLabel}
          </div>
          <div className="text-[11px] text-slate-500">
            {processing
              ? `Processing complete frame sequence (${processingPct}%)...`
              : `${reconstructedFrames.length}/${videoMedia.frames.length} frames ready · Mean PSNR ${avgPsnr.toFixed(1)} dB · ${videoMedia.fps.toFixed(1)} fps`}
          </div>
        </div>
        {canExportWebm && (
          <button
            type="button"
            disabled={exporting || processing}
            onClick={handleExportWebm}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium rounded border border-slate-300 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <Download className="w-3 h-3" />
            {exporting ? 'Exporting .webm...' : 'Export Reconstructed (.webm)'}
          </button>
        )}
      </div>

      {/* Transport controls */}
      <div className="flex flex-wrap items-center gap-2 bg-slate-50 border border-slate-200 rounded-md p-2">
        <button
          type="button"
          onClick={() => {
            if (playing) {
              setPlaying(false);
              audioMonitor.stop();
            } else {
              setPlaying(true);
            }
          }}
          className="px-3 py-1.5 text-xs font-medium bg-slate-900 text-white rounded flex items-center gap-1.5 whitespace-nowrap"
        >
          {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          {playing ? 'Pause Reconstructed' : 'Play Reconstructed Video'}
        </button>

        <button
          type="button"
          onClick={() => {
            setPlaying(false);
            audioMonitor.stop();
            onSelectFrame(Math.max(0, safeIdx - 1));
          }}
          title="Previous Frame"
          className="p-1.5 border border-slate-300 bg-white rounded hover:bg-slate-100"
        >
          <ChevronLeft className="w-3.5 h-3.5" />
        </button>

        <button
          type="button"
          onClick={() => {
            setPlaying(false);
            audioMonitor.stop();
            onSelectFrame(Math.min(videoMedia.frames.length - 1, safeIdx + 1));
          }}
          title="Next Frame"
          className="p-1.5 border border-slate-300 bg-white rounded hover:bg-slate-100"
        >
          <ChevronRight className="w-3.5 h-3.5" />
        </button>

        <input
          type="range"
          min={0}
          max={Math.max(0, videoMedia.frames.length - 1)}
          value={safeIdx}
          onChange={(e) => {
            setPlaying(false);
            audioMonitor.stop();
            onSelectFrame(parseInt(e.target.value, 10));
          }}
          className="flex-1 min-w-[120px] lab-slider"
        />

        <span className="font-mono text-[11px] text-slate-700 whitespace-nowrap">
          Frame {safeIdx + 1}/{videoMedia.frames.length} · t = {currentFrame.timestamp.toFixed(2)}s / {videoMedia.duration.toFixed(2)}s
        </span>

        {processedAudio && processedAudioSampleRate && (
          <StageAudioButton
            stageId={`rec-vid-proc-audio-${stageLabel}`}
            label="Processed Video Audio"
            samples={processedAudio}
            sampleRate={processedAudioSampleRate}
            referencePeak={audioReferencePeak}
            variant="primary"
          />
        )}
      </div>

      {/* Side-by-side comparison */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-start">
        <div className="bg-slate-900 rounded-md p-2.5 text-center space-y-1.5">
          <div className="text-[11px] font-medium text-slate-300">Original Video Reference</div>
          <video
            src={videoMedia.objectUrl}
            controls
            className="mx-auto w-full aspect-video bg-black rounded border border-slate-700"
          />
        </div>
        <div className="bg-slate-900 rounded-md p-2.5 text-center space-y-1.5">
          <div className="text-[11px] font-medium text-slate-300">
            Original Frame #{safeIdx + 1} ({currentFrame.timestamp.toFixed(2)}s)
          </div>
          <canvas
            ref={origCanvasRef}
            className="mx-auto w-full aspect-video object-contain bg-black rounded border border-slate-700"
          />
        </div>
        <div className="bg-slate-900 rounded-md p-2.5 text-center space-y-1.5">
          <div className="text-[11px] font-medium text-cyan-300">
            Reconstructed Frame #{safeIdx + 1} · PSNR = {(currentRecon?.psnrDb ?? 0).toFixed(1)} dB
          </div>
          <canvas
            ref={recCanvasRef}
            className="mx-auto w-full aspect-video object-contain bg-black rounded border border-slate-700"
          />
        </div>
      </div>

      <p className="text-[11px] text-slate-500 leading-snug">
        {videoMedia.extractionNote ??
          `Grayscale ITU-R BT.601 luminance-only scanline reconstruction across ${videoMedia.frames.length} extracted frames (${videoMedia.fps.toFixed(2)} fps).`}
        {exportNote ? ` · ${exportNote}` : ''}
      </p>
    </div>
  );
};
