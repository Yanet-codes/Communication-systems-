import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import { useTheme } from '../../theme/ThemeContext';
import { plotTheme, readableOnDarkSurface, signalColor, TRACE_AUX_ROLES } from '../../theme/palette';

export interface PlotTrace {
  id: string;
  label: string;
  data: Float64Array | number[];
  color: string;
  dashed?: boolean;
  lineWidth?: number;
}

interface SignalPlotProps {
  title: string;
  stageLabel: string;
  traces: PlotTrace[];
  xValues?: Float64Array | number[];
  sampleRate?: number;
  xLabel: string;
  xUnit: string;
  yLabel: string;
  yUnit: string;
  height?: number;
  xMinInit?: number;
  xMaxInit?: number;
  yRangeFixed?: [number, number];
  showMarkers?: boolean;
  stemMode?: boolean;
  markers?: Array<{ x: number; label: string; color?: string }>;
}

export const SignalPlot: React.FC<SignalPlotProps> = ({
  title,
  stageLabel,
  traces,
  xValues,
  sampleRate = 16000,
  xLabel,
  xUnit,
  yLabel,
  yUnit,
  height = 240,
  xMinInit,
  xMaxInit,
  yRangeFixed,
  showMarkers = false,
  stemMode = false,
  markers = [],
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const { theme } = useTheme();
  const pt = plotTheme(theme);
  const traceDefaults = useMemo(
    () => TRACE_AUX_ROLES.map((role) => signalColor(role, theme)),
    [theme]
  );

  const [hiddenIds, setHiddenIds] = useState<Record<string, boolean>>({});
  const [zoomX, setZoomX] = useState<number>(1);
  const [panFrac, setPanFrac] = useState<number>(0); // 0..1 start offset
  const [hoverInfo, setHoverInfo] = useState<{ x: number; values: Array<{ label: string; val: number; color: string }> } | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef<{ clientX: number; panStart: number }>({ clientX: 0, panStart: 0 });

  const visibleTraces = useMemo(
    () => traces.filter((t) => !hiddenIds[t.id] && t.data && t.data.length > 0),
    [traces, hiddenIds]
  );

  const primaryLen = visibleTraces[0]?.data.length ?? traces[0]?.data.length ?? 0;

  // Full x-domain bounds
  const { fullXMin, fullXMax } = useMemo(() => {
    if (xMinInit !== undefined && xMaxInit !== undefined) {
      return { fullXMin: xMinInit, fullXMax: xMaxInit };
    }
    if (xValues && xValues.length > 0) {
      return { fullXMin: xValues[0], fullXMax: xValues[xValues.length - 1] };
    }
    const maxT = primaryLen > 1 ? (primaryLen - 1) / sampleRate : 1;
    return { fullXMin: 0, fullXMax: maxT };
  }, [xMinInit, xMaxInit, xValues, primaryLen, sampleRate]);

  // Visible x-window
  const xSpan = Math.max(1e-12, (fullXMax - fullXMin) / zoomX);
  const maxPan = Math.max(0, 1 - 1 / zoomX);
  const clampedPan = Math.max(0, Math.min(maxPan, panFrac));
  const viewXMin = fullXMin + clampedPan * (fullXMax - fullXMin);
  const viewXMax = viewXMin + xSpan;

  // Compute y-bounds over visible traces inside [viewXMin, viewXMax]
  const { yMin, yMax } = useMemo(() => {
    if (yRangeFixed) return { yMin: yRangeFixed[0], yMax: yRangeFixed[1] };
    let minV = Infinity;
    let maxV = -Infinity;
    for (const tr of visibleTraces) {
      const len = tr.data.length;
      for (let i = 0; i < len; i++) {
        const xv = xValues ? xValues[i] : i / sampleRate;
        if (xv < viewXMin || xv > viewXMax) continue;
        const v = tr.data[i];
        if (!Number.isFinite(v)) continue;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }
    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) {
      return { yMin: -1, yMax: 1 };
    }
    if (Math.abs(maxV - minV) < 1e-9) {
      return { yMin: minV - 1, yMax: maxV + 1 };
    }
    const pad = (maxV - minV) * 0.12;
    return { yMin: minV - pad, yMax: maxV + pad };
  }, [visibleTraces, xValues, sampleRate, viewXMin, viewXMax, yRangeFixed]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const draw = () => {
      const rect = container.getBoundingClientRect();
      const width = Math.max(300, Math.floor(rect.width));
      const dpr = window.devicePixelRatio || 1;
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Background
      ctx.fillStyle = pt.bg;
      ctx.fillRect(0, 0, width, height);

      const padL = 54;
      const padR = 16;
      const padT = 14;
      const padB = 30;
      const plotW = width - padL - padR;
      const plotH = height - padT - padB;

      // Grid lines
      ctx.strokeStyle = pt.grid;
      ctx.lineWidth = 1;
      const xTicks = 6;
      const yTicks = 4;

      ctx.font = '10px "IBM Plex Mono", monospace';
      ctx.fillStyle = pt.tickText;
      ctx.textAlign = 'center';

      for (let i = 0; i <= xTicks; i++) {
        const px = padL + (i / xTicks) * plotW;
        ctx.beginPath();
        ctx.moveTo(px, padT);
        ctx.lineTo(px, padT + plotH);
        ctx.stroke();

        const xVal = viewXMin + (i / xTicks) * (viewXMax - viewXMin);
        const label =
          Math.abs(xVal) >= 1000
            ? xVal.toFixed(0)
            : Math.abs(xVal) >= 10
              ? xVal.toFixed(1)
              : Math.abs(xVal) >= 0.1
                ? xVal.toFixed(3)
                : xVal.toFixed(4);
        ctx.fillText(label, px, height - 10);
      }

      ctx.textAlign = 'right';
      for (let j = 0; j <= yTicks; j++) {
        const py = padT + (j / yTicks) * plotH;
        ctx.beginPath();
        ctx.moveTo(padL, py);
        ctx.lineTo(padL + plotW, py);
        ctx.stroke();

        const yVal = yMax - (j / yTicks) * (yMax - yMin);
        const label =
          Math.abs(yVal) >= 100
            ? yVal.toFixed(0)
            : Math.abs(yVal) >= 1
              ? yVal.toFixed(2)
              : yVal.toExponential(1);
        ctx.fillText(label, padL - 6, py + 3);
      }

      // Zero axis highlight if inside range
      if (yMin < 0 && yMax > 0) {
        const zeroY = padT + ((yMax - 0) / (yMax - yMin)) * plotH;
        ctx.strokeStyle = pt.zeroAxis;
        ctx.beginPath();
        ctx.moveTo(padL, zeroY);
        ctx.lineTo(padL + plotW, zeroY);
        ctx.stroke();
      }

      // Clip to plot box
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, plotH);
      ctx.clip();

      // Optional vertical markers (e.g. Nyquist, Carson BW, fc)
      for (const mk of markers) {
        if (mk.x < viewXMin || mk.x > viewXMax) continue;
        const mx = padL + ((mk.x - viewXMin) / (viewXMax - viewXMin)) * plotW;
        ctx.strokeStyle = mk.color ?? pt.markerDefault;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(mx, padT);
        ctx.lineTo(mx, padT + plotH);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = mk.color ?? pt.markerDefault;
        ctx.textAlign = 'left';
        ctx.fillText(mk.label, Math.min(padL + plotW - 60, mx + 4), padT + 12);
      }

      // Draw traces (with min-max decimation when points > 2 * plotW so peaks never disappear!)
      visibleTraces.forEach((tr, tIdx) => {
        const len = tr.data.length;
        const color = tr.color || traceDefaults[tIdx % traceDefaults.length];
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = tr.lineWidth ?? 1.65;
        if (tr.dashed) ctx.setLineDash([5, 4]);
        else ctx.setLineDash([]);

        // Find index range within [viewXMin, viewXMax]
        let startIdx = 0;
        let endIdx = len - 1;
        if (!xValues) {
          startIdx = Math.max(0, Math.floor(viewXMin * sampleRate) - 1);
          endIdx = Math.min(len - 1, Math.ceil(viewXMax * sampleRate) + 1);
        } else {
          // Binary/linear clamp
          while (startIdx < len - 1 && xValues[startIdx + 1] < viewXMin) startIdx++;
          while (endIdx > startIdx && xValues[endIdx - 1] > viewXMax) endIdx--;
        }

        const visibleCount = endIdx - startIdx + 1;
        const zeroY = Math.max(padT, Math.min(padT + plotH, padT + ((yMax - 0) / (yMax - yMin)) * plotH));

        if (stemMode && visibleCount <= 350) {
          for (let i = startIdx; i <= endIdx; i++) {
            const xv = xValues ? xValues[i] : i / sampleRate;
            const px = padL + ((xv - viewXMin) / (viewXMax - viewXMin)) * plotW;
            const py = padT + ((yMax - tr.data[i]) / (yMax - yMin)) * plotH;
            ctx.beginPath();
            ctx.moveTo(px, zeroY);
            ctx.lineTo(px, py);
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(px, py, 2.5, 0, Math.PI * 2);
            ctx.fill();
          }
        } else if (visibleCount > plotW * 2.5) {
          // Pixel-bucket min-max envelope decimation preserves high-frequency carrier envelopes!
          ctx.beginPath();
          let started = false;
          for (let pxOff = 0; pxOff < plotW; pxOff++) {
            const i0 = startIdx + Math.floor((pxOff / plotW) * visibleCount);
            const i1 = Math.min(endIdx, startIdx + Math.floor(((pxOff + 1) / plotW) * visibleCount));
            let bucketMin = Infinity;
            let bucketMax = -Infinity;
            for (let k = i0; k <= i1; k++) {
              const v = tr.data[k];
              if (v < bucketMin) bucketMin = v;
              if (v > bucketMax) bucketMax = v;
            }
            if (!Number.isFinite(bucketMin)) continue;
            const pyMin = padT + ((yMax - bucketMax) / (yMax - yMin)) * plotH;
            const pyMax = padT + ((yMax - bucketMin) / (yMax - yMin)) * plotH;
            const px = padL + pxOff;
            if (!started) {
              ctx.moveTo(px, pyMin);
              started = true;
            } else {
              ctx.lineTo(px, pyMin);
            }
            ctx.lineTo(px, pyMax);
          }
          ctx.stroke();
        } else {
          ctx.beginPath();
          let started = false;
          for (let i = startIdx; i <= endIdx; i++) {
            const xv = xValues ? xValues[i] : i / sampleRate;
            const yv = tr.data[i];
            if (!Number.isFinite(yv)) continue;
            const px = padL + ((xv - viewXMin) / (viewXMax - viewXMin)) * plotW;
            const py = padT + ((yMax - yv) / (yMax - yMin)) * plotH;
            if (!started) {
              ctx.moveTo(px, py);
              started = true;
            } else {
              ctx.lineTo(px, py);
            }
          }
          ctx.stroke();

          if (showMarkers && visibleCount <= 160) {
            for (let i = startIdx; i <= endIdx; i++) {
              const xv = xValues ? xValues[i] : i / sampleRate;
              const yv = tr.data[i];
              const px = padL + ((xv - viewXMin) / (viewXMax - viewXMin)) * plotW;
              const py = padT + ((yMax - yv) / (yMax - yMin)) * plotH;
              ctx.beginPath();
              ctx.arc(px, py, 2.4, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }
        ctx.setLineDash([]);
      });

      // Crosshair probe line
      if (hoverInfo && hoverInfo.x >= viewXMin && hoverInfo.x <= viewXMax) {
        const hx = padL + ((hoverInfo.x - viewXMin) / (viewXMax - viewXMin)) * plotW;
        ctx.strokeStyle = pt.crosshair;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, padT);
        ctx.lineTo(hx, padT + plotH);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.restore();

      // Axis unit badges inside bottom-right / top-left
      ctx.fillStyle = pt.axisLabel;
      ctx.font = '10px "IBM Plex Sans", sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText(`${xLabel} (${xUnit})`, width - padR, height - 2);
      ctx.textAlign = 'left';
      ctx.fillText(`${yLabel} (${yUnit})`, padL + 4, padT + 10);
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [visibleTraces, xValues, sampleRate, height, viewXMin, viewXMax, yMin, yMax, showMarkers, stemMode, markers, hoverInfo, xLabel, xUnit, yLabel, yUnit, pt, traceDefaults]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const padL = 54;
    const padR = 16;
    const plotW = rect.width - padL - padR;
    const relX = e.clientX - rect.left - padL;

    if (isDragging) {
      const dx = e.clientX - dragStartRef.current.clientX;
      const fracDelta = -(dx / Math.max(1, plotW)) / zoomX;
      setPanFrac(Math.max(0, Math.min(maxPan, dragStartRef.current.panStart + fracDelta)));
      return;
    }

    if (relX < 0 || relX > plotW || visibleTraces.length === 0) {
      setHoverInfo(null);
      return;
    }

    const xAtCursor = viewXMin + (relX / plotW) * (viewXMax - viewXMin);
    const values: Array<{ label: string; val: number; color: string }> = [];

    for (const tr of visibleTraces) {
      let idx = 0;
      if (xValues && xValues.length > 0) {
        // Binary search closest index
        let lo = 0;
        let hi = xValues.length - 1;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (xValues[mid] < xAtCursor) lo = mid + 1;
          else hi = mid;
        }
        idx = lo;
      } else {
        idx = Math.max(0, Math.min(tr.data.length - 1, Math.round(xAtCursor * sampleRate)));
      }
      values.push({ label: tr.label, val: tr.data[idx] ?? 0, color: tr.color });
    }
    setHoverInfo({ x: xAtCursor, values });
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      {/* Plot Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 border-b border-slate-200 bg-slate-50/70">
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-xs">
            <span className="font-display font-semibold text-slate-900 truncate">{title}</span>
            <span className="text-slate-400">·</span>
            <span className="text-slate-500 truncate">{stageLabel}</span>
          </div>
          <div className="flex flex-wrap items-center gap-3 mt-1">
            {traces.map((tr) => {
              const hidden = !!hiddenIds[tr.id];
              return (
                <button
                  key={tr.id}
                  type="button"
                  onClick={() => setHiddenIds((prev) => ({ ...prev, [tr.id]: !prev[tr.id] }))}
                  className={`flex items-center gap-1.5 text-[11px] font-medium transition-opacity ${
                    hidden ? 'opacity-40 line-through' : 'opacity-100'
                  }`}
                >
                  <span
                    className="inline-block w-3 h-0.5 rounded-full"
                    style={{ backgroundColor: tr.color }}
                  />
                  <span className="text-slate-700">{tr.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Zoom / Pan Controls */}
        <div className="flex items-center gap-1 shrink-0">
          {hoverInfo && (
            <div className="hidden lg:flex items-center gap-2 mr-2 px-2 py-0.5 bg-slate-900 text-slate-100 rounded text-[11px] font-mono">
              <span>
                {xLabel}: {hoverInfo.x.toFixed(4)} {xUnit}
              </span>
              {hoverInfo.values.slice(0, 2).map((v, i) => (
                <span key={i} style={{ color: readableOnDarkSurface(v.color, theme) }}>
                  {v.val.toFixed(3)} {yUnit}
                </span>
              ))}
            </div>
          )}
          <button
            type="button"
            onClick={() => setZoomX((z) => Math.min(32, z * 1.5))}
            title="Zoom In Time/Frequency"
            className="p-1.5 text-slate-500 hover:text-slate-900 hover:bg-slate-200/70 rounded transition-colors"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              const nextZ = Math.max(1, zoomX / 1.5);
              setZoomX(nextZ);
              if (nextZ <= 1.01) setPanFrac(0);
            }}
            title="Zoom Out"
            className="p-1.5 text-slate-500 hover:text-slate-900 hover:bg-slate-200/70 rounded transition-colors"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setZoomX(1);
              setPanFrac(0);
            }}
            title="Reset Zoom & Pan"
            className="p-1.5 text-slate-500 hover:text-slate-900 hover:bg-slate-200/70 rounded transition-colors"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Canvas Viewport */}
      <div ref={containerRef} className="w-full relative select-none">
        <canvas
          ref={canvasRef}
          className={`block w-full ${isDragging ? 'cursor-grabbing' : 'cursor-crosshair'}`}
          onMouseDown={(e) => {
            if (zoomX > 1) {
              setIsDragging(true);
              dragStartRef.current = { clientX: e.clientX, panStart: clampedPan };
            }
          }}
          onMouseUp={() => setIsDragging(false)}
          onMouseLeave={() => {
            setIsDragging(false);
            setHoverInfo(null);
          }}
          onMouseMove={handleMouseMove}
          onWheel={(e) => {
            if (e.ctrlKey || e.shiftKey) {
              e.preventDefault();
              if (e.deltaY < 0) setZoomX((z) => Math.min(32, z * 1.2));
              else {
                const nz = Math.max(1, zDivide(zoomX, 1.2));
                setZoomX(nz);
                if (nz <= 1.01) setPanFrac(0);
              }
            }
          }}
        />
      </div>
      {/* Mobile / Compact Probe Readout Bar */}
      {hoverInfo && (
        <div className="lg:hidden flex flex-wrap items-center gap-3 px-3 py-1.5 bg-slate-900 text-slate-100 text-[11px] font-mono border-t border-slate-800">
          <span>
            {xLabel}: {hoverInfo.x.toFixed(4)} {xUnit}
          </span>
          {hoverInfo.values.map((v, i) => (
            <span key={i} style={{ color: readableOnDarkSurface(v.color, theme) }}>
              {v.label}: {v.val.toFixed(3)} {yUnit}
            </span>
          ))}
        </div>
      )}
    </div>
  );
};

function zDivide(z: number, factor: number): number {
  return z / factor;
}
