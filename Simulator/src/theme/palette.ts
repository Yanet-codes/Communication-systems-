import { useMemo } from 'react';
import { type Theme, useTheme } from './ThemeContext';

export type SignalRole =
  | 'message'
  | 'carrier'
  | 'modulated'
  | 'channel'
  | 'noise'
  | 'recovered'
  | 'theory'
  | 'envelope'
  | 'error'
  | 'spectrum'
  | 'aux1'
  | 'aux2'
  | 'aux3'
  | 'aux4';

export interface RoleColorPair {
  light: string;
  dark: string;
}

/**
 * Colour-blind-safe Okabe-Ito-based signal role palette.
 * - `light` values are tuned for >= 3:1 contrast against #ffffff plot canvas.
 * - `dark` values are tuned for >= 3:1 contrast against #0b1120 plot canvas.
 * - Co-plotted roles are checked via scripts/check_theme_contrast.ts for CIE76 dE >= 25.
 */
export const SIGNAL_COLORS: Record<SignalRole, RoleColorPair> = {
  message: { light: '#0072B2', dark: '#56B4E9' },
  carrier: { light: '#6B7280', dark: '#9CA3AF' },
  modulated: { light: '#B45309', dark: '#F59E0B' },
  channel: { light: '#D55E00', dark: '#FB7C3C' },
  noise: { light: '#B5499A', dark: '#E08BC8' },
  recovered: { light: '#007A5A', dark: '#2BD4A0' },
  theory: { light: '#5B5BA6', dark: '#A5A5E8' },
  envelope: { light: '#9A6F00', dark: '#F4C542' },
  error: { light: '#C62828', dark: '#FF6B6B' },
  spectrum: { light: '#0072B2', dark: '#56B4E9' },
  aux1: { light: '#0072B2', dark: '#56B4E9' },
  aux2: { light: '#D55E00', dark: '#FB7C3C' },
  aux3: { light: '#007A5A', dark: '#2BD4A0' },
  aux4: { light: '#B5499A', dark: '#E08BC8' },
};

export const TRACE_AUX_ROLES: readonly SignalRole[] = ['aux1', 'aux2', 'aux3', 'aux4', 'theory'];

export const PHASOR_ROLES: readonly SignalRole[] = [
  'aux1',
  'aux2',
  'aux3',
  'aux4',
  'envelope',
  'carrier',
];

export interface PlotThemeColors {
  bg: string;
  grid: string;
  polarGrid: string;
  zeroAxis: string;
  tickText: string;
  axisLabel: string;
  markerDefault: string;
  crosshair: string;
  resultant: string;
  canvasBorder: string;
  readoutBg: string;
  readoutText: string;
  readoutBorder: string;
}

export function plotTheme(theme: Theme): PlotThemeColors {
  if (theme === 'dark') {
    return {
      bg: '#0b1120',
      grid: 'rgba(148, 163, 184, 0.16)',
      polarGrid: 'rgba(148, 163, 184, 0.18)',
      zeroAxis: 'rgba(148, 163, 184, 0.35)',
      tickText: '#94a3b8',
      axisLabel: '#94a3b8',
      markerDefault: '#fbbf24',
      crosshair: 'rgba(248, 250, 252, 0.45)',
      resultant: '#f8fafc',
      canvasBorder: '#1e293b',
      readoutBg: '#0f172a',
      readoutText: '#f1f5f9',
      readoutBorder: '#334155',
    };
  }
  return {
    bg: '#ffffff',
    grid: 'rgba(15, 23, 42, 0.10)',
    polarGrid: 'rgba(15, 23, 42, 0.14)',
    zeroAxis: 'rgba(15, 23, 42, 0.32)',
    tickText: '#475569',
    axisLabel: '#475569',
    markerDefault: '#b45309',
    crosshair: 'rgba(15, 23, 42, 0.45)',
    resultant: '#0f172a',
    canvasBorder: '#e2e8f0',
    readoutBg: '#0f172a',
    readoutText: '#f1f5f9',
    readoutBorder: '#1e293b',
  };
}

export function signalColor(role: SignalRole, theme: Theme): string {
  return SIGNAL_COLORS[role][theme];
}

/**
 * Maps a light-theme signal colour back to its dark-theme counterpart for display
 * inside the dark hover-readout badge. Returns the original colour if no match.
 */
const LIGHT_TO_DARK: Record<string, string> = Object.fromEntries(
  (Object.keys(SIGNAL_COLORS) as SignalRole[]).map((role) => [
    SIGNAL_COLORS[role].light.toLowerCase(),
    SIGNAL_COLORS[role].dark,
  ])
);

export function readableOnDarkSurface(hexColor: string, theme: Theme): string {
  if (theme === 'dark') return hexColor;
  return LIGHT_TO_DARK[hexColor.toLowerCase()] ?? hexColor;
}

export function useSignalColors(): Record<SignalRole, string> {
  const { theme } = useTheme();
  return useMemo(() => {
    const out = {} as Record<SignalRole, string>;
    for (const role of Object.keys(SIGNAL_COLORS) as SignalRole[]) {
      out[role] = SIGNAL_COLORS[role][theme];
    }
    return out;
  }, [theme]);
}
