import { useEffect, useState } from 'react';
import { AmConfig, AngleConfig } from '../types/sim';
import { demodulateAmByMethod } from './amModulation';
import { demodulateAngle } from './angleModulation';
import { resampleSignal } from './signalGen';

type Listener = (activeId: string | null) => void;

class GlobalAudioMonitor {
  private currentStop: (() => void) | null = null;
  private activeId: string | null = null;
  private listeners = new Set<Listener>();
  private seqCancelled = false;

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  getActiveId(): string | null {
    return this.activeId;
  }

  private notify() {
    this.listeners.forEach((fn) => fn(this.activeId));
  }

  stop() {
    this.seqCancelled = true;
    if (this.currentStop) {
      try {
        this.currentStop();
      } catch {
        // ignore
      }
      this.currentStop = null;
    }
    this.activeId = null;
    this.notify();
  }

  /**
   * Plays a Float64Array at its exact sampleRate, preserving duration, timing, and relative amplitude.
   * Avoids excessive normalization: only scales down if |peak| > 0.98 (to prevent DAC clipping).
   */
  play(stageId: string, samples: Float64Array, sampleRate: number, options?: { referencePeak?: number; onEnded?: () => void }) {
    this.stop();
    this.seqCancelled = false;
    if (!samples || samples.length === 0) return;

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();

    // If sampleRate < 3000 Hz, resample cleanly to 8000 Hz preserving exact duration & pitch
    const needsUp = sampleRate < 3000;
    const targetRate = needsUp ? 8000 : Math.min(192000, sampleRate);
    const playSamples = needsUp ? resampleSignal(samples, sampleRate, targetRate) : samples;

    const buffer = ctx.createBuffer(1, playSamples.length, targetRate);
    const ch = buffer.getChannelData(0);

    // Preserve relative gain (so attenuation is genuinely audible!) while preventing hard clipping
    let maxAbs = 0;
    for (let i = 0; i < playSamples.length; i++) {
      const a = Math.abs(playSamples[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const refPeak = options?.referencePeak ?? 1.0;
    const normDiv = Math.max(1.0, refPeak, maxAbs > 0.98 ? maxAbs / 0.92 : 1.0);
    for (let i = 0; i < playSamples.length; i++) {
      const v = playSamples[i] / normDiv;
      ch[i] = Math.max(-0.98, Math.min(0.98, v));
    }

    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(ctx.destination);

    this.activeId = stageId;
    this.notify();

    let stoppedManually = false;
    src.onended = () => {
      ctx.close().catch(() => {});
      if (!stoppedManually && this.activeId === stageId) {
        this.activeId = null;
        this.currentStop = null;
        this.notify();
        options?.onEnded?.();
      }
    };

    this.currentStop = () => {
      stoppedManually = true;
      try {
        src.stop();
      } catch {
        // ignore
      }
      ctx.close().catch(() => {});
    };

    src.start();
  }

  /**
   * Sequentially plays an ordered list of stages so the user can hear how the signal evolves step-by-step.
   */
  playSequence(
    items: Array<{ id: string; samples: Float64Array; sampleRate: number; referencePeak?: number }>,
    onStageChange?: (id: string | null) => void
  ) {
    this.stop();
    this.seqCancelled = false;
    let idx = 0;

    const playNext = () => {
      if (this.seqCancelled || idx >= items.length) {
        this.activeId = null;
        this.notify();
        onStageChange?.(null);
        return;
      }
      const item = items[idx++];
      onStageChange?.(item.id);
      this.play(item.id, item.samples, item.sampleRate, {
        referencePeak: item.referencePeak,
        onEnded: () => {
          if (!this.seqCancelled) {
            window.setTimeout(playNext, 220);
          }
        },
      });
    };

    playNext();
  }
}

export const audioMonitor = new GlobalAudioMonitor();

export function useAudioMonitorId(): string | null {
  const [activeId, setActiveId] = useState<string | null>(audioMonitor.getActiveId());
  useEffect(() => audioMonitor.subscribe(setActiveId), []);
  return activeId;
}

/**
 * Extracts an authentic audible baseband monitoring signal directly from an RF/IF stage's actual samples
 * (never substituting the original input signal!), for passband stages whose carrier frequency is high.
 */
export function extractBasebandMonitorFromPassband(
  passbandSamples: Float64Array,
  sampleRate: number,
  carrierFreqHz: number,
  modFamily: 'am' | 'angle',
  amCfg: AmConfig,
  angleCfg: AngleConfig,
  msgBwHz: number,
  msgFundHz: number,
  scalePeak: number
): Float64Array {
  if (carrierFreqHz <= 1) {
    // Already baseband (e.g. direct-conversion zero-IF)
    return passbandSamples;
  }
  if (modFamily === 'am') {
    const cfg = { ...amCfg, carrierFrequency: carrierFreqHz };
    return demodulateAmByMethod(passbandSamples, sampleRate, cfg, msgBwHz, msgFundHz, scalePeak).recovered;
  }
  const cfg = { ...angleCfg, carrierFrequency: carrierFreqHz };
  return demodulateAngle(passbandSamples, sampleRate, cfg, msgBwHz, scalePeak).recovered;
}
