import { ExtractedVideoFrame, VideoMediaData } from '../types/sim';

/**
 * Decodes an uploaded video file into an ordered frame sequence with timestamps,
 * detected FPS, resolution, and extracted synchronized audio track (via Web Audio API).
 */
export async function extractVideoMedia(
  file: File,
  options?: { maxFrames?: number; procWidth?: number; procHeight?: number; onProgress?: (pct: number) => void }
): Promise<VideoMediaData> {
  const objectUrl = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.src = objectUrl;
  video.muted = true;
  video.playsInline = true;
  video.crossOrigin = 'anonymous';

  await new Promise<void>((resolve, reject) => {
    video.onloadedmetadata = () => resolve();
    video.onerror = () => reject(new Error('Failed to decode video metadata.'));
  });

  const width = video.videoWidth || 320;
  const height = video.videoHeight || 240;
  const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 2.0;

  // Extract complete video timeline at up to 15 fps (capped at maxFrames for responsive per-frame RF modulation)
  const maxFrames = options?.maxFrames ?? 120;
  const targetFps = 15;
  const totalUncapped = Math.max(4, Math.round(duration * targetFps));
  const isFrameRateCapped = totalUncapped > maxFrames;
  const totalFrames = Math.min(maxFrames, totalUncapped);
  const fps = totalFrames / duration;

  const procWidth = options?.procWidth ?? 64;
  const procHeight = options?.procHeight ?? Math.max(36, Math.round((height / width) * 64));

  const canvas = document.createElement('canvas');
  canvas.width = procWidth;
  canvas.height = procHeight;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable.');

  const frames: ExtractedVideoFrame[] = [];
  for (let i = 0; i < totalFrames; i++) {
    const timestamp = (i / Math.max(1, totalFrames - 1)) * Math.max(0, duration - 0.02);
    video.currentTime = timestamp;
    await new Promise<void>((resolve) => {
      const onSeeked = () => {
        video.removeEventListener('seeked', onSeeked);
        resolve();
      };
      video.addEventListener('seeked', onSeeked);
    });

    ctx.drawImage(video, 0, 0, procWidth, procHeight);
    const imgData = ctx.getImageData(0, 0, procWidth, procHeight);
    const rgbaOriginal = new Uint8ClampedArray(imgData.data);
    const lum = new Float64Array(procWidth * procHeight);

    for (let p = 0; p < lum.length; p++) {
      const r = rgbaOriginal[p * 4];
      const g = rgbaOriginal[p * 4 + 1];
      const b = rgbaOriginal[p * 4 + 2];
      // ITU-R BT.601 luminance normalized to [-1, +1] AC-coupled analog video scanline
      const y = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
      lum[p] = y * 2 - 1;
    }

    frames.push({
      index: i,
      timestamp,
      width: procWidth,
      height: procHeight,
      luminance: lum,
      rgbaOriginal,
    });
    options?.onProgress?.(Math.round(((i + 1) / totalFrames) * 85));
  }

  // Extract synchronized audio track if present
  let audioTrack: VideoMediaData['audioTrack'] = null;
  try {
    const buf = await file.arrayBuffer();
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const audioCtx = new AudioCtx();
    const decoded = await audioCtx.decodeAudioData(buf.slice(0));
    const ch0 = decoded.getChannelData(0);
    const rawMono = new Float64Array(ch0.length);
    if (decoded.numberOfChannels > 1) {
      const ch1 = decoded.getChannelData(1);
      for (let i = 0; i < ch0.length; i++) rawMono[i] = 0.5 * (ch0[i] + ch1[i]);
    } else {
      for (let i = 0; i < ch0.length; i++) rawMono[i] = ch0[i];
    }
    audioCtx.close().catch(() => {});

    audioTrack = {
      fileName: `${file.name} (Audio Track)`,
      originalSampleRate: decoded.sampleRate,
      channels: decoded.numberOfChannels,
      originalDuration: decoded.duration,
      samples: rawMono,
      workingSampleRate: decoded.sampleRate,
      rawMono,
      channelMode: 'mono-mix',
      resampledNote: 'Extracted at native audio sample rate.',
    };
  } catch {
    audioTrack = null;
  }

  options?.onProgress?.(100);

  const extractionNote = isFrameRateCapped
    ? `Extracted ${totalFrames} frames across full ${duration.toFixed(2)} s (${fps.toFixed(2)} fps effective rate, capped at ${maxFrames} frames); grayscale ITU-R BT.601 luminance-only raster.`
    : `Extracted complete ${totalFrames}-frame sequence (${fps.toFixed(2)} fps) across ${duration.toFixed(2)} s; grayscale ITU-R BT.601 luminance-only raster.`;

  return {
    fileName: file.name,
    width,
    height,
    procWidth,
    procHeight,
    fps,
    duration,
    frames,
    audioTrack,
    objectUrl,
    isFrameRateCapped,
    extractionNote,
  };
}

export const VIDEO_PIXEL_RATE_HZ = 16000;
export const VIDEO_OSR = 10;
export const VIDEO_WAVEFORM_SAMPLE_RATE = VIDEO_PIXEL_RATE_HZ * VIDEO_OSR;

const sincKernelCache = new Map<number, Float64Array[]>();
const SINC_RADIUS = 12;

function getWindowedSincKernels(osr: number): Float64Array[] {
  const cached = sincKernelCache.get(osr);
  if (cached) return cached;
  const kernels: Float64Array[] = [];
  const tapCount = 2 * SINC_RADIUS + 1;
  for (let p = 0; p < osr; p++) {
    const w = new Float64Array(tapCount);
    const frac = p / osr;
    let sum = 0;
    for (let k = -SINC_RADIUS; k <= SINC_RADIUS; k++) {
      const u = frac - k;
      const sincVal = Math.abs(u) < 1e-9 ? 1 : Math.sin(Math.PI * u) / (Math.PI * u);
      const winPos = (u + SINC_RADIUS) / (2 * SINC_RADIUS);
      const blackman =
        winPos >= 0 && winPos <= 1
          ? 0.42 - 0.5 * Math.cos(2 * Math.PI * winPos) + 0.08 * Math.cos(4 * Math.PI * winPos)
          : 0;
      const val = sincVal * blackman;
      w[k + SINC_RADIUS] = val;
      sum += val;
    }
    if (Math.abs(sum) > 1e-12) {
      for (let i = 0; i < tapCount; i++) w[i] /= sum;
    }
    kernels.push(w);
  }
  sincKernelCache.set(osr, kernels);
  return kernels;
}

/**
 * Converts discrete raster luminance pixels (length = W*H) into a bandlimited analog
 * scanline waveform oversampled by `osr` (default 10x -> 160 kHz), using cached
 * 12-lobe Blackman-windowed-sinc interpolation with symmetric reflection at boundaries.
 */
export function rasterLuminanceToWaveform(
  luminance: Float64Array,
  osr = VIDEO_OSR
): Float64Array {
  const numPixels = luminance.length;
  if (numPixels === 0) return new Float64Array(0);
  if (osr <= 1) return new Float64Array(luminance);

  const out = new Float64Array(numPixels * osr);
  const kernels = getWindowedSincKernels(osr);

  for (let i = 0; i < numPixels; i++) {
    const base = i * osr;
    out[base] = luminance[i];
    for (let p = 1; p < osr; p++) {
      const kWeights = kernels[p];
      let acc = 0;
      for (let k = -SINC_RADIUS; k <= SINC_RADIUS; k++) {
        let idx = i + k;
        if (idx < 0) idx = -idx;
        if (idx >= numPixels) idx = 2 * (numPixels - 1) - idx;
        if (idx < 0) idx = 0;
        if (idx >= numPixels) idx = numPixels - 1;
        acc += luminance[idx] * kWeights[k + SINC_RADIUS];
      }
      out[base + p] = acc;
    }
  }
  return out;
}

/**
 * Samples an oversampled analog luminance waveform back at exact raster pixel centers.
 * Preserves pixel ordering, frame dimensions, and DC without smoothing or sharpening.
 */
export function waveformToRasterLuminance(
  waveform: Float64Array,
  numPixels: number,
  osr = VIDEO_OSR
): Float64Array {
  const out = new Float64Array(numPixels);
  if (numPixels === 0 || waveform.length === 0) return out;
  if (waveform.length === numPixels) {
    out.set(waveform);
    return out;
  }
  if (waveform.length === numPixels * osr) {
    for (let i = 0; i < numPixels; i++) {
      out[i] = waveform[i * osr];
    }
    return out;
  }
  const ratio = waveform.length / numPixels;
  for (let i = 0; i < numPixels; i++) {
    const idx = Math.min(waveform.length - 1, Math.max(0, Math.round(i * ratio)));
    out[i] = waveform[idx];
  }
  return out;
}

export interface VideoStageDiagnostics {
  rmse: number;
  correlation: number;
  maxAbsError: number;
  psnrDb: number;
  min: number;
  max: number;
  clippedCount: number;
  invalidCount: number;
}

/**
 * Computes numerical stage-by-stage video metrics comparing a candidate raster/waveform
 * against a reference raster/waveform (accounting for finite/clipped/invalid samples).
 */
export function computeVideoDiagnostics(
  reference: Float64Array,
  candidate: Float64Array
): VideoStageDiagnostics {
  const n = Math.min(reference.length, candidate.length);
  if (n === 0) {
    return {
      rmse: 0,
      correlation: 0,
      maxAbsError: 0,
      psnrDb: 60,
      min: 0,
      max: 0,
      clippedCount: 0,
      invalidCount: 0,
    };
  }

  let meanRef = 0;
  let meanCand = 0;
  let validCount = 0;
  let invalidCount = 0;
  let clippedCount = 0;
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let i = 0; i < n; i++) {
    const r = reference[i];
    const c = candidate[i];
    if (!Number.isFinite(c) || !Number.isFinite(r)) {
      invalidCount++;
      continue;
    }
    if (c < -1.001 || c > 1.001) clippedCount++;
    if (c < minVal) minVal = c;
    if (c > maxVal) maxVal = c;
    meanRef += r;
    meanCand += c;
    validCount++;
  }

  if (validCount === 0) {
    return {
      rmse: Infinity,
      correlation: 0,
      maxAbsError: Infinity,
      psnrDb: 0,
      min: 0,
      max: 0,
      clippedCount,
      invalidCount,
    };
  }

  meanRef /= validCount;
  meanCand /= validCount;

  let sseLum = 0;
  let sse01 = 0;
  let maxAbsError = 0;
  let cov = 0;
  let varRef = 0;
  let varCand = 0;

  for (let i = 0; i < n; i++) {
    const r = reference[i];
    const c = candidate[i];
    if (!Number.isFinite(c) || !Number.isFinite(r)) continue;
    const err = Math.abs(r - c);
    if (err > maxAbsError) maxAbsError = err;
    sseLum += err * err;

    const r01 = (r + 1) * 0.5;
    const c01 = Math.max(0, Math.min(1, (c + 1) * 0.5));
    const d01 = r01 - c01;
    sse01 += d01 * d01;

    const dr = r - meanRef;
    const dc = c - meanCand;
    cov += dr * dc;
    varRef += dr * dr;
    varCand += dc * dc;
  }

  const rmse = Math.sqrt(sseLum / validCount);
  const mse01 = sse01 / validCount;
  const psnrDb = mse01 > 1e-12 ? 10 * Math.log10(1 / mse01) : 60;
  const denom = Math.sqrt(varRef * varCand);
  const correlation = denom > 1e-12 ? Math.max(-1, Math.min(1, cov / denom)) : 1;

  return {
    rmse,
    correlation,
    maxAbsError,
    psnrDb,
    min: minVal,
    max: maxVal,
    clippedCount,
    invalidCount,
  };
}

/**
 * Reconstructs an RGBA frame buffer from demodulated raster-scanned luminance samples [-1, +1].
 * Preserves color tint optionally or displays authentic analog monochrome luminance scanlines.
 */
export function reconstructFrameFromLuminance(
  recoveredLum: Float64Array,
  width: number,
  height: number
): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let p = 0; p < width * height; p++) {
    const norm = Math.max(0, Math.min(1, (recoveredLum[p] + 1) * 0.5));
    const byteVal = Math.round(norm * 255);
    rgba[p * 4] = byteVal;
    rgba[p * 4 + 1] = byteVal;
    rgba[p * 4 + 2] = byteVal;
    rgba[p * 4 + 3] = 255;
  }
  return rgba;
}

export function computeFramePsnr(origLum: Float64Array, recLum: Float64Array): { mse: number; psnrDb: number } {
  const n = Math.min(origLum.length, recLum.length);
  if (n === 0) return { mse: 0, psnrDb: 99 };
  let sse = 0;
  for (let i = 0; i < n; i++) {
    // Compare in [0..1] pixel intensity space
    const o = (origLum[i] + 1) * 0.5;
    const r = Math.max(0, Math.min(1, (recLum[i] + 1) * 0.5));
    const d = o - r;
    sse += d * d;
  }
  const mse = sse / n;
  const psnrDb = mse > 1e-12 ? 10 * Math.log10(1 / mse) : 60;
  return { mse, psnrDb };
}

/**
 * Maps an arbitrary intermediate signal (e.g. modulated RF carrier, noisy channel waveform, or IF signal)
 * directly onto a 2D raster intensity image so carrier fringes, noise snow, and attenuation are visibly inspectable.
 */
export function renderSignalAsRasterRgba(
  samples: Float64Array,
  width: number,
  height: number
): Uint8ClampedArray {
  const totalPixels = width * height;
  const rgba = new Uint8ClampedArray(totalPixels * 4);
  if (samples.length === 0) return rgba;

  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  const scale = peak > 1e-9 ? peak : 1;

  for (let p = 0; p < totalPixels; p++) {
    const idx = Math.min(samples.length - 1, Math.floor((p / totalPixels) * samples.length));
    const norm = Math.max(-1, Math.min(1, samples[idx] / scale));
    const v = Math.round(((norm + 1) * 0.5) * 255);
    rgba[p * 4] = Math.round(v * 0.72);
    rgba[p * 4 + 1] = Math.round(v * 0.94);
    rgba[p * 4 + 2] = v;
    rgba[p * 4 + 3] = 255;
  }
  return rgba;
}

