import React, { useEffect, useRef } from 'react';
import { Moon, Sun } from 'lucide-react';
import { AmplitudeModLab } from './components/labs/AmplitudeModLab';
import { AngleModLab } from './components/labs/AngleModLab';
import { ChannelNoiseLab } from './components/labs/ChannelNoiseLab';
import { EndToEndSystemLab } from './components/labs/EndToEndSystemLab';
import { InputSignalLab } from './components/labs/InputSignalLab';
import { SignalAnalysisLab } from './components/labs/SignalAnalysisLab';
import { SystemPerformanceLab } from './components/labs/SystemPerformanceLab';
import { TxRxArchitectureLab } from './components/labs/TxRxArchitectureLab';
import { IdealConditionsButton } from './components/ui/LabPrimitives';
import { SimProvider, useSim } from './context/SimContext';
import { SYSTEM_PRESETS } from './data/presets';
import { useTheme } from './theme/ThemeContext';
import { LabId } from './types/sim';

const LAB_TABS: Array<{ id: LabId; label: string }> = [
  { id: 'input', label: 'Input Signal Lab' },
  { id: 'analysis', label: 'Signal Analysis & LTI' },
  { id: 'am', label: 'Amplitude Modulation' },
  { id: 'angle', label: 'Angle Modulation (FM/PM)' },
  { id: 'channel', label: 'Channel & Noise Lab' },
  { id: 'architecture', label: 'TX / RX Architecture' },
  { id: 'performance', label: 'System Performance' },
  { id: 'endToEnd', label: 'End-to-End Communication System' },
];

function SimulatorShell() {
  const {
    activeLab,
    setActiveLab,
    activeSignal,
    modFamily,
    amCfg,
    angleCfg,
    activePresetName,
    applyPreset,
    resetAll,
  } = useSim();
  const { theme, toggleTheme } = useTheme();

  const bodyScrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bodyScrollRef.current?.scrollTo({ top: 0 });
  }, [activeLab]);

  useEffect(() => {
    const el = bodyScrollRef.current;
    if (!el) return;
    const syncHeight = () => {
      el.style.setProperty('--body-h', `${el.clientHeight}px`);
    };
    syncHeight();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(syncHeight);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const currentPreset = SYSTEM_PRESETS.find((p) => p.name === activePresetName) ?? null;

  return (
    <div className="h-dvh flex flex-col overflow-hidden bg-slate-50 text-slate-900">
      {/* Top Navigation Bar (Strict 3-Zone Contract) */}
      <header className="shrink-0 bg-white border-b border-slate-200 px-6 py-3.5">
        <div className="max-w-[1440px] mx-auto flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveLab('input');
            }}
            className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Communication Systems Simulation
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <button
              type="button"
              onClick={() => setActiveLab('input')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Signal Input
            </button>
            <button
              type="button"
              onClick={() => setActiveLab(modFamily === 'am' ? 'am' : 'angle')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Modulation
            </button>
            <button
              type="button"
              onClick={() => setActiveLab('channel')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Channel & RX
            </button>
            <button
              type="button"
              onClick={() => setActiveLab('endToEnd')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              End-to-End System
            </button>
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={theme === 'dark' ? 'Switch to Light theme' : 'Switch to Dark theme'}
              title={theme === 'dark' ? 'Switch to Light theme' : 'Switch to Dark theme'}
              className="p-2 text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors shrink-0"
            >
              {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
            <button
              type="button"
              onClick={resetAll}
              className="px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              Reset Chain
            </button>
          </div>
        </div>
      </header>

      {/* Workspace Continuity Ribbon & Experiment Presets */}
      <div className="shrink-0 bg-white border-b border-slate-200 px-6 py-2.5 active-chain-bar">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-3 active-chain-row">
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600 active-chain-summary">
            <span className="font-semibold text-slate-900">Active Chain:</span>
            <span className="font-mono">{activeSignal.label}</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono">{activeSignal.sampleRate} Hz</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono">
              {modFamily === 'am'
                ? `${amCfg.scheme.toUpperCase()} (f_c = ${amCfg.carrierFrequency} Hz)`
                : `${angleCfg.scheme.toUpperCase()} (f_c = ${angleCfg.carrierFrequency} Hz)`}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2 active-chain-controls">
            <IdealConditionsButton compact />
            <label htmlFor="preset-select" className="text-xs font-medium text-slate-600 whitespace-nowrap">
              Experiment Preset:
            </label>
            <select
              id="preset-select"
              value={currentPreset?.id ?? ''}
              onChange={(e) => {
                const found = SYSTEM_PRESETS.find((p) => p.id === e.target.value);
                if (found) applyPreset(found);
              }}
              className="px-2.5 py-1.5 text-xs bg-slate-50 border border-slate-300 rounded-md text-slate-800 max-w-xs"
            >
              <option value="">Custom Configuration</option>
              {SYSTEM_PRESETS.map((p) => (
                <option key={p.id} value={p.id}>
                  [{p.category}] {p.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        {currentPreset && (
          <div className="max-w-[1440px] mx-auto mt-2 pt-2 border-t border-slate-100 text-xs text-slate-600 flex flex-wrap gap-x-4 gap-y-1">
            <span>
              <strong className="text-slate-800">{currentPreset.name}:</strong> {currentPreset.description}
            </span>
            <span className="text-blue-700">
              <strong>Observe:</strong> {currentPreset.expectedObservation}
            </span>
          </div>
        )}
      </div>

      {/* Laboratory Tabs */}
      <div className="shrink-0 bg-slate-100/80 border-b border-slate-200 shadow-[0_1px_2px_rgba(15,23,42,0.05)] px-6">
        <div className="max-w-[1440px] mx-auto flex items-center gap-1 overflow-x-auto py-2 tab-scroll">
          {LAB_TABS.map((tab) => {
            const active = activeLab === tab.id;
            const isEndToEnd = tab.id === 'endToEnd';
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveLab(tab.id)}
                className={`px-3.5 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? isEndToEnd
                      ? 'bg-blue-600 text-white shadow-sm'
                      : 'bg-white text-slate-900 shadow-sm border border-slate-200'
                    : isEndToEnd
                      ? 'text-blue-700 hover:bg-blue-50'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-white/60'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Scrollable Laboratory Workspace */}
      <div ref={bodyScrollRef} className="flex-1 min-h-0 overflow-y-auto">
        <main className="max-w-[1440px] w-full mx-auto px-4 sm:px-6 pt-5 pb-8">
          {activeLab === 'input' && <InputSignalLab />}
          {activeLab === 'analysis' && <SignalAnalysisLab />}
          {activeLab === 'am' && <AmplitudeModLab />}
          {activeLab === 'angle' && <AngleModLab />}
          {activeLab === 'channel' && <ChannelNoiseLab />}
          {activeLab === 'architecture' && <TxRxArchitectureLab />}
          {activeLab === 'performance' && <SystemPerformanceLab />}
          {activeLab === 'endToEnd' && <EndToEndSystemLab />}
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <SimProvider>
      <SimulatorShell />
    </SimProvider>
  );
}
