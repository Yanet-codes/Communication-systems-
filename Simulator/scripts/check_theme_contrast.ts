import { PHASOR_ROLES, plotTheme, SIGNAL_COLORS, type SignalRole } from '../src/theme/palette';
import type { Theme } from '../src/theme/ThemeContext';

type Rgb = [number, number, number];
type Lab = [number, number, number];

function parseHex(hex: string): Rgb {
  const clean = hex.replace('#', '');
  const full =
    clean.length === 3
      ? clean
          .split('')
          .map((c) => c + c)
          .join('')
      : clean;
  const n = parseInt(full, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function srgbToLinear(c: number): number {
  const s = c / 255;
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

function relativeLuminance(hex: string): number {
  const [r, g, b] = parseHex(hex);
  return 0.2126 * srgbToLinear(r) + 0.7152 * srgbToLinear(g) + 0.0722 * srgbToLinear(b);
}

function contrastRatio(hexA: string, hexB: string): number {
  const l1 = relativeLuminance(hexA);
  const l2 = relativeLuminance(hexB);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

function rgbToLab(hex: string): Lab {
  const [r8, g8, b8] = parseHex(hex);
  const r = srgbToLinear(r8);
  const g = srgbToLinear(g8);
  const b = srgbToLinear(b8);

  // sRGB -> XYZ (D65)
  const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
  const y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.0;
  const z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function deltaE76(hexA: string, hexB: string): number {
  const [l1, a1, b1] = rgbToLab(hexA);
  const [l2, a2, b2] = rgbToLab(hexB);
  return Math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2);
}

// UI surface pairs mirroring src/index.css Light & Dark variables.
const UI_CHECKS: Array<{ label: string; fg: string; bg: string; min: number }> = [
  // Light theme
  { label: 'Light body text / page bg', fg: '#0f172a', bg: '#f8fafc', min: 4.5 },
  { label: 'Light card text / card bg', fg: '#0f172a', bg: '#ffffff', min: 4.5 },
  { label: 'Light body-alt text (slate-700) / card bg', fg: '#334155', bg: '#ffffff', min: 4.5 },
  { label: 'Light muted text (slate-500) / card bg', fg: '#64748b', bg: '#ffffff', min: 4.5 },
  { label: 'Light muted text (slate-600) / card bg', fg: '#475569', bg: '#ffffff', min: 4.5 },
  { label: 'Light dark button text / bg-slate-900', fg: '#ffffff', bg: '#0f172a', min: 4.5 },
  // Dark theme
  { label: 'Dark body text / page bg', fg: '#f1f5f9', bg: '#0b1220', min: 4.5 },
  { label: 'Dark card text / card bg', fg: '#f1f5f9', bg: '#111827', min: 4.5 },
  { label: 'Dark body-alt text (slate-700) / card bg', fg: '#cbd5e1', bg: '#111827', min: 4.5 },
  { label: 'Dark muted text (slate-500) / card bg', fg: '#94a3b8', bg: '#111827', min: 4.5 },
  { label: 'Dark muted text (slate-600) / card bg', fg: '#a8b5c8', bg: '#111827', min: 4.5 },
  { label: 'Dark dark-button text / bg-slate-900', fg: '#f8fafc', bg: '#1e293b', min: 4.5 },
  { label: 'Dark blue badge text / bg-blue-50', fg: '#93c5fd', bg: '#172554', min: 4.5 },
  { label: 'Dark emerald badge text / bg-emerald-50', fg: '#6ee7b7', bg: '#052e16', min: 4.5 },
  { label: 'Dark amber badge text / bg-amber-50', fg: '#fcd34d', bg: '#451a03', min: 4.5 },
  { label: 'Dark rose badge text / bg-rose-50', fg: '#fda4af', bg: '#4c0519', min: 4.5 },
  { label: 'Dark plot ticks / plot bg', fg: '#94a3b8', bg: '#0b1120', min: 4.5 },
  { label: 'Light plot ticks / plot bg', fg: '#475569', bg: '#ffffff', min: 4.5 },
];

// Every set of roles that appear together on the same plot.
const CO_PLOTTED_GROUPS: Array<{ plot: string; roles: readonly SignalRole[] }> = [
  { plot: 'AM: Message & Carrier', roles: ['message', 'carrier'] },
  { plot: 'AM/Angle/E2E/IFFT: Original vs Recovered', roles: ['message', 'recovered'] },
  { plot: 'Sampling: Original / Reconstructed / S&H', roles: ['carrier', 'recovered', 'modulated'] },
  { plot: 'ADC Quantization: Quantized / Error', roles: ['recovered', 'error'] },
  { plot: 'Hilbert Transform: x(t) / x_hat(t) / Envelope', roles: ['message', 'aux2', 'envelope'] },
  { plot: 'LTI Convolution & Stage Probe: Input vs Output', roles: ['carrier', 'recovered'] },
  { plot: 'LTI Freq Resp & Group Delay', roles: ['spectrum', 'error'] },
  { plot: 'Gaussian PDF: Theoretical vs Empirical', roles: ['theory', 'channel'] },
  { plot: 'Autocorrelation: White vs Filtered', roles: ['noise', 'recovered'] },
  { plot: 'Envelope Detector: Rectified vs Capacitor', roles: ['carrier', 'envelope'] },
  { plot: 'Coherent Detector / Carrier Recovery: LO vs Mixer', roles: ['carrier', 'modulated'] },
  { plot: 'Angle Inst. Freq: Active vs Companion', roles: ['modulated', 'theory'] },
  { plot: 'FM Threshold vs AM Baseline', roles: ['recovered', 'error'] },
  { plot: 'Channel & Noise: Clean vs Noisy', roles: ['carrier', 'channel'] },
  { plot: 'System Perf SNR: Pre vs Post', roles: ['channel', 'recovered'] },
  { plot: 'E2E Probe Spectrum: Input vs Output', roles: ['message', 'recovered'] },
  { plot: 'Phasor Canvas (6 harmonics)', roles: PHASOR_ROLES },
  { plot: 'SignalPlot TRACE_DEFAULTS (4 aux)', roles: ['aux1', 'aux2', 'aux3', 'aux4'] },
];

let failed = false;

console.log('=== (a) UI Text Contrast Ratios (min 4.5:1) ===');
for (const c of UI_CHECKS) {
  const ratio = contrastRatio(c.fg, c.bg);
  const pass = ratio >= c.min;
  if (!pass) failed = true;
  console.log(`${pass ? 'PASS' : 'FAIL'}  ${ratio.toFixed(2)}:1  ${c.label} (${c.fg} on ${c.bg})`);
}

console.log('\n=== (b) Signal Role Contrast vs Plot Background (min 3.0:1) ===');
for (const theme of ['light', 'dark'] as Theme[]) {
  const bg = plotTheme(theme).bg;
  console.log(`-- ${theme.toUpperCase()} plot bg: ${bg} --`);
  for (const role of Object.keys(SIGNAL_COLORS) as SignalRole[]) {
    const fg = SIGNAL_COLORS[role][theme];
    const ratio = contrastRatio(fg, bg);
    const pass = ratio >= 3.0;
    if (!pass) failed = true;
    console.log(`${pass ? 'PASS' : 'FAIL'}  ${ratio.toFixed(2)}:1  ${role.padEnd(10)} ${fg}`);
  }
}

console.log('\n=== (c) Co-Plotted Role Pair Separation (CIE76 dE >= 25) ===');
for (const theme of ['light', 'dark'] as Theme[]) {
  let minPair = { dE: Infinity, plot: '', r1: '', r2: '', c1: '', c2: '' };
  let themeFailures = 0;
  for (const grp of CO_PLOTTED_GROUPS) {
    for (let i = 0; i < grp.roles.length; i++) {
      for (let j = i + 1; j < grp.roles.length; j++) {
        const r1 = grp.roles[i];
        const r2 = grp.roles[j];
        const c1 = SIGNAL_COLORS[r1][theme];
        const c2 = SIGNAL_COLORS[r2][theme];
        const dE = deltaE76(c1, c2);
        if (dE < minPair.dE) {
          minPair = { dE, plot: grp.plot, r1, r2, c1, c2 };
        }
        if (dE < 25) {
          failed = true;
          themeFailures++;
          console.log(
            `FAIL  dE=${dE.toFixed(1)}  [${theme}] ${grp.plot}: ${r1}(${c1}) vs ${r2}(${c2})`
          );
        }
      }
    }
  }
  console.log(
    `${themeFailures === 0 ? 'PASS' : 'FAIL'}  [${theme.toUpperCase()}] closest co-plotted pair: dE=${minPair.dE.toFixed(1)} (${minPair.r1} ${minPair.c1} vs ${minPair.r2} ${minPair.c2} in "${minPair.plot}")`
  );
}

if (failed) {
  console.error('\nContrast / Delta-E check FAILED.');
  process.exit(1);
}
console.log('\nAll contrast and Delta-E checks PASSED.');
