import React, { useEffect, useRef } from 'react';
import { useTheme } from '../../theme/ThemeContext';
import { PHASOR_ROLES, plotTheme, signalColor } from '../../theme/palette';

export interface PhasorComponent {
  freqHz: number;
  magnitude: number;
  phaseDeg: number;
  color?: string;
}

export const PhasorCanvas: React.FC<{
  title: string;
  components: PhasorComponent[];
  timeSec: number;
  size?: number;
}> = ({ title, components, timeSec, size = 250 }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const { theme } = useTheme();
  const pt = plotTheme(theme);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const cx = size / 2;
    const cy = size / 2;
    const maxR = size * 0.39;

    ctx.fillStyle = pt.bg;
    ctx.fillRect(0, 0, size, size);

    // Polar rings
    ctx.strokeStyle = pt.polarGrid;
    ctx.lineWidth = 1;
    [0.25, 0.5, 0.75, 1].forEach((f) => {
      ctx.beginPath();
      ctx.arc(cx, cy, maxR * f, 0, Math.PI * 2);
      ctx.stroke();
    });

    // Cross axes
    ctx.beginPath();
    ctx.moveTo(cx - maxR - 10, cy);
    ctx.lineTo(cx + maxR + 10, cy);
    ctx.moveTo(cx, cy - maxR - 10);
    ctx.lineTo(cx, cy + maxR + 10);
    ctx.stroke();

    ctx.fillStyle = pt.axisLabel;
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText('Re (0°)', cx + maxR - 32, cy - 6);
    ctx.fillText('Im (90°)', cx + 6, cy - maxR + 6);

    const maxMag = Math.max(1e-6, ...components.map((c) => c.magnitude));
    const palette = PHASOR_ROLES.map((role) => signalColor(role, theme));

    let tipX = cx;
    let tipY = cy;
    components.slice(0, 8).forEach((comp, idx) => {
      const r = (comp.magnitude / maxMag) * maxR;
      const angle = 2 * Math.PI * comp.freqHz * timeSec + (comp.phaseDeg * Math.PI) / 180;
      const color = comp.color ?? palette[idx % palette.length];

      // Draw from origin AND tip-to-tail resultant path
      const vx = r * Math.cos(angle);
      const vy = -r * Math.sin(angle);

      // Origin vector (translucent if multiple)
      ctx.strokeStyle = color;
      ctx.lineWidth = idx === 0 ? 2.2 : 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + vx, cy + vy);
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(cx + vx, cy + vy, 3, 0, Math.PI * 2);
      ctx.fill();

      tipX += vx;
      tipY += vy;
    });

    // Resultant sum tip marker if multiple harmonics
    if (components.length > 1) {
      ctx.strokeStyle = pt.resultant;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(tipX, tipY);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [components, timeSec, size, theme, pt]);

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="px-3.5 py-2 border-b border-slate-200 bg-slate-50/70 text-xs font-display font-semibold text-slate-900">
        {title}
      </div>
      <div className="p-3 flex flex-col items-center">
        <canvas
          ref={canvasRef}
          style={{ width: size, height: size, borderColor: pt.canvasBorder }}
          className="rounded border"
        />
      </div>
    </div>
  );
};
