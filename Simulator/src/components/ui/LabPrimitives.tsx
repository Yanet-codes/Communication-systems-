import React, { useState } from 'react';
import { ChevronDown, ChevronRight, RotateCcw, Sparkles } from 'lucide-react';
import { useSim } from '../../context/SimContext';

export function CollapsibleSection({
  title,
  subtitle,
  defaultOpen = true,
  children,
  action,
}: {
  title: string;
  subtitle?: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
  action?: React.ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="flex items-center justify-between px-4 py-3 bg-slate-50/70 border-b border-slate-200/80">
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          className="flex items-center gap-2 text-left min-w-0 flex-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 rounded"
        >
          {open ? (
            <ChevronDown className="w-4 h-4 text-slate-500 shrink-0" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-500 shrink-0" />
          )}
          <span className="font-display font-semibold text-sm text-slate-900 truncate">{title}</span>
          {subtitle && (
            <span className="text-xs text-slate-500 hidden sm:inline truncate">· {subtitle}</span>
          )}
        </button>
        {action && <div className="ml-3 shrink-0">{action}</div>}
      </div>
      {open && <div className="p-4">{children}</div>}
    </div>
  );
}

export function ParameterSlider({
  label,
  value,
  min,
  max,
  step,
  unit,
  hint,
  onChange,
  onReset,
  formatValue,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  hint?: string;
  onChange: (val: number) => void;
  onReset?: () => void;
  formatValue?: (v: number) => string;
}) {
  const displayVal = formatValue ? formatValue(value) : Number.isInteger(step) ? value.toFixed(0) : value.toFixed(3).replace(/\.?0+$/, '');
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <label className="text-xs font-medium text-slate-700 truncate">{label}</label>
        <div className="flex items-center gap-1.5 shrink-0">
          <span className="font-mono text-xs font-semibold text-slate-900">
            {displayVal}
            {unit ? <span className="text-slate-400 font-normal ml-1">{unit}</span> : null}
          </span>
          {onReset && (
            <button
              type="button"
              onClick={onReset}
              title={`Reset ${label}`}
              className="p-0.5 text-slate-400 hover:text-slate-700 rounded transition-colors"
            >
              <RotateCcw className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={Math.min(max, Math.max(min, value))}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full lab-slider"
      />
      {hint && <p className="text-[11px] leading-snug text-slate-500">{hint}</p>}
    </div>
  );
}

export function MetricTile({
  label,
  value,
  unit,
  subtext,
  tone = 'neutral',
}: {
  label: string;
  value: string;
  unit?: string;
  subtext?: string;
  tone?: 'neutral' | 'nominal' | 'warning' | 'critical';
}) {
  const toneClass =
    tone === 'nominal'
      ? 'text-emerald-700'
      : tone === 'warning'
        ? 'text-amber-700'
        : tone === 'critical'
          ? 'text-rose-700'
          : 'text-slate-900';

  return (
    <div className="bg-slate-50 border border-slate-200/80 rounded-md px-3 py-2.5">
      <div className="text-[11px] font-medium text-slate-500 truncate">{label}</div>
      <div className={`font-mono text-base font-semibold mt-0.5 ${toneClass} truncate`}>
        {value}
        {unit ? <span className="text-[11px] font-normal text-slate-400 ml-1">{unit}</span> : null}
      </div>
      {subtext && <div className="text-[11px] text-slate-500 mt-0.5 truncate">{subtext}</div>}
    </div>
  );
}

export function TheoryCard({
  title,
  equation,
  variables,
  explanation,
  application,
  predictionVsMeasured,
}: {
  title: string;
  equation: string;
  variables: string;
  explanation: string;
  application?: string;
  predictionVsMeasured?: { predicted: string; measured: string };
}) {
  return (
    <CollapsibleSection title={title} subtitle="Governing Principle & Equations" defaultOpen={false}>
      <div className="space-y-3 text-sm text-slate-700">
        <div className="bg-slate-900 text-cyan-300 font-mono text-xs sm:text-sm px-4 py-2.5 rounded-md overflow-x-auto">
          {equation}
        </div>
        <div className="text-xs text-slate-600">
          <span className="font-semibold text-slate-800">Variables & Units: </span>
          <span className="font-mono">{variables}</span>
        </div>
        <p className="text-xs leading-relaxed text-slate-600">{explanation}</p>
        {application && (
          <p className="text-xs text-slate-600">
            <span className="font-semibold text-slate-800">Engineering Application: </span>
            {application}
          </p>
        )}
        {predictionVsMeasured && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
            <div className="bg-slate-50 border border-slate-200 rounded-md p-2.5">
              <div className="text-[11px] text-slate-500 font-medium">Theoretical Prediction</div>
              <div className="font-mono text-xs font-semibold text-slate-900 mt-0.5">
                {predictionVsMeasured.predicted}
              </div>
            </div>
            <div className="bg-blue-50/50 border border-blue-200 rounded-md p-2.5">
              <div className="text-[11px] text-blue-700 font-medium">Measured Simulation</div>
              <div className="font-mono text-xs font-semibold text-blue-900 mt-0.5">
                {predictionVsMeasured.measured}
              </div>
            </div>
          </div>
        )}
      </div>
    </CollapsibleSection>
  );
}

export function IdealConditionsButton({ compact = false }: { compact?: boolean }) {
  const { idealConditions, idealSummary, idealArchNotes, toggleIdealConditions } = useSim();
  const detailText =
    idealConditions && (idealSummary.length > 0 || idealArchNotes.length > 0)
      ? `Ideal End-to-End active (${[...idealSummary, ...idealArchNotes].join('; ')}). Click to restore your prior TX/Channel/RX settings.`
      : idealConditions
        ? 'Ideal End-to-End active: ideal TX, transparent r(t)=s(t) channel, matched RX bandwidths & zero sync/diode errors. Click to restore prior settings.'
        : 'Configure ideal TX, transparent channel r(t)=s(t), and synchronized bandwidth-matched RX across all labs without bypassing DSP.';
  return (
    <button
      type="button"
      onClick={toggleIdealConditions}
      title={detailText}
      className={`inline-flex items-center gap-1.5 rounded-md border font-medium transition-colors whitespace-nowrap ${
        compact ? 'px-2.5 py-1 text-xs' : 'px-3 py-1.5 text-xs'
      } ${
        idealConditions
          ? 'bg-emerald-600 text-white border-emerald-600 hover:bg-emerald-700'
          : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50 hover:border-slate-400'
      }`}
    >
      <Sparkles className="w-3.5 h-3.5 shrink-0" />
      <span>{idealConditions ? 'Ideal Conditions: ON (Restore)' : 'Ideal Conditions'}</span>
    </button>
  );
}

export function StickyControlPanel({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={`lg:sticky lg:top-4 lg:max-h-[calc(var(--body-h,calc(100dvh-12rem))-2rem)] lg:overflow-y-auto lg:overscroll-y-contain lg:pr-1 panel-scroll ${className}`}>
      {children}
    </div>
  );
}

export function PanelResetRow({
  onReset,
  label = 'Reset panel',
  title = 'Reset only the controls in this panel to their defaults',
}: {
  onReset: () => void;
  label?: string;
  title?: string;
}) {
  return (
    <div className="flex items-center justify-end">
      <button
        type="button"
        onClick={onReset}
        title={title}
        className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
      >
        <RotateCcw className="w-3 h-3" />
        {label}
      </button>
    </div>
  );
}

