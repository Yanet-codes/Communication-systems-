import React from 'react';
import { RotateCcw } from 'lucide-react';
import { ChannelConfig, MultipathTap } from '../../types/sim';
import { ParameterSlider } from './LabPrimitives';

export interface ImpairmentsPanelProps {
  cfg: ChannelConfig;
  onChange: (patch: Partial<ChannelConfig>) => void;
  onResetAll: () => void;
  showIq?: boolean;
  idealActive?: boolean;
}

const DEFAULT_ECHO_TAP: MultipathTap = {
  id: 'tap1',
  gain: 0.45,
  delayMs: 2.5,
};

export const ImpairmentsPanel: React.FC<ImpairmentsPanelProps> = ({
  cfg,
  onChange,
  onResetAll,
  showIq = true,
  idealActive = false,
}) => {
  const echoTap: MultipathTap = cfg.multipathTaps[0] ?? DEFAULT_ECHO_TAP;

  const updateEcho = (patch: Partial<MultipathTap>) => {
    const nextTap: MultipathTap = { ...echoTap, ...patch };
    const rest = cfg.multipathTaps.length > 1 ? cfg.multipathTaps.slice(1) : [];
    onChange({ multipathTaps: [nextTap, ...rest] });
  };

  return (
    <div className="space-y-4">
      {idealActive && (
        <div className="rounded-md border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 text-[11px] font-medium text-emerald-800">
          Ideal Conditions active: impairments bypassed
        </div>
      )}

      <div className="flex items-center justify-end">
        <button
          type="button"
          onClick={onResetAll}
          className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
        >
          <RotateCcw className="w-3 h-3" />
          Reset all impairments
        </button>
      </div>

      {/* A. Channel & interference */}
      <div className="space-y-3">
        <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 border-b border-slate-100 pb-1">
          A. Channel &amp; Interference
        </div>

        <ParameterSlider
          label="Attenuation"
          value={cfg.attenuationDb}
          min={0}
          max={60}
          step={0.5}
          unit="dB"
          hint="Path loss applied to the transmitted waveform before additive noise."
          onReset={() => onChange({ attenuationDb: 0 })}
          onChange={(v) => onChange({ attenuationDb: v })}
        />

        <div className="space-y-2 pt-1 border-t border-slate-100">
          <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={cfg.awgnEnabled}
              onChange={(e) => onChange({ awgnEnabled: e.target.checked })}
              className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
            />
            AWGN (White Gaussian Noise)
          </label>
          {cfg.awgnEnabled && (
            <ParameterSlider
              label="AWGN Target SNR"
              value={cfg.awgnSnrDb}
              min={0}
              max={40}
              step={0.5}
              unit="dB"
              hint="Signal-to-noise ratio referenced to the attenuated signal power."
              onReset={() => onChange({ awgnSnrDb: 22 })}
              onChange={(v) => onChange({ awgnSnrDb: v })}
            />
          )}
        </div>

        <div className="space-y-2 pt-1 border-t border-slate-100">
          <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={cfg.impulseEnabled}
              onChange={(e) => onChange({ impulseEnabled: e.target.checked })}
              className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
            />
            Impulse Noise
          </label>
          {cfg.impulseEnabled && (
            <div className="space-y-2.5">
              <ParameterSlider
                label="Impulse Probability"
                value={cfg.impulseProb}
                min={0}
                max={0.05}
                step={0.001}
                hint="Probability per sample of adding a random bipolar spike."
                onReset={() => onChange({ impulseProb: 0.004 })}
                onChange={(v) => onChange({ impulseProb: v })}
              />
              <ParameterSlider
                label="Impulse Amplitude"
                value={cfg.impulseAmp}
                min={0}
                max={5}
                step={0.1}
                unit="V"
                hint="Peak magnitude of each additive impulse spike."
                onReset={() => onChange({ impulseAmp: 1.2 })}
                onChange={(v) => onChange({ impulseAmp: v })}
              />
            </div>
          )}
        </div>

        <div className="space-y-2 pt-1 border-t border-slate-100">
          <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={cfg.singleToneEnabled}
              onChange={(e) => onChange({ singleToneEnabled: e.target.checked })}
              className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
            />
            Single-Tone Interference
          </label>
          {cfg.singleToneEnabled && (
            <div className="space-y-2.5">
              <ParameterSlider
                label="Interferer Frequency"
                value={cfg.singleToneFreqHz}
                min={20}
                max={7500}
                step={10}
                unit="Hz"
                hint="Frequency of the continuous sinusoidal interferer added in the channel."
                onReset={() => onChange({ singleToneFreqHz: 1200 })}
                onChange={(v) => onChange({ singleToneFreqHz: v })}
              />
              <ParameterSlider
                label="Interferer Amplitude"
                value={cfg.singleToneAmp}
                min={0}
                max={2}
                step={0.05}
                unit="V"
                hint="Peak amplitude of the single-tone CW interferer."
                onReset={() => onChange({ singleToneAmp: 0.25 })}
                onChange={(v) => onChange({ singleToneAmp: v })}
              />
            </div>
          )}
        </div>

        <div className="space-y-2 pt-1 border-t border-slate-100">
          <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={cfg.multipathEnabled}
              onChange={(e) => onChange({ multipathEnabled: e.target.checked })}
              className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
            />
            Multipath Echo
          </label>
          {cfg.multipathEnabled && (
            <div className="space-y-2.5">
              <ParameterSlider
                label="Echo Delay"
                value={echoTap.delayMs}
                min={0.1}
                max={20}
                step={0.1}
                unit="ms"
                hint="Propagation delay of the reflected echo path relative to the direct path."
                onReset={() => updateEcho({ delayMs: DEFAULT_ECHO_TAP.delayMs })}
                onChange={(v) => updateEcho({ delayMs: v })}
              />
              <ParameterSlider
                label="Echo Relative Amplitude"
                value={echoTap.gain}
                min={-1}
                max={1}
                step={0.05}
                hint="Linear voltage gain of the single echo tap (negative inverts phase)."
                onReset={() => updateEcho({ gain: DEFAULT_ECHO_TAP.gain })}
                onChange={(v) => updateEcho({ gain: v })}
              />
            </div>
          )}
        </div>

        <div className="space-y-2 pt-1 border-t border-slate-100">
          <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={cfg.ltiDistortionEnabled}
              onChange={(e) => onChange({ ltiDistortionEnabled: e.target.checked })}
              className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
            />
            Bandwidth-Limiting Distortion
          </label>
          {cfg.ltiDistortionEnabled && (
            <ParameterSlider
              label="Channel Cutoff Frequency"
              value={cfg.ltiCutoffHz}
              min={200}
              max={7500}
              step={50}
              unit="Hz"
              hint="Low-pass cutoff modeling band-limited channel attenuation of sidebands."
              onReset={() => onChange({ ltiCutoffHz: 2500 })}
              onChange={(v) => onChange({ ltiCutoffHz: v })}
            />
          )}
        </div>

        <div className="space-y-2.5 pt-1 border-t border-slate-100">
          <ParameterSlider
            label="Propagation Delay"
            value={cfg.propagationDelayMs}
            min={0}
            max={20}
            step={0.5}
            unit="ms"
            hint="Bulk time delay added across the channel before reception."
            onReset={() => onChange({ propagationDelayMs: 0 })}
            onChange={(v) => onChange({ propagationDelayMs: v })}
          />
          <ParameterSlider
            label="Doppler Shift"
            value={cfg.dopplerShiftHz}
            min={-100}
            max={100}
            step={1}
            unit="Hz"
            hint="Frequency shift caused by relative transmitter-receiver motion."
            onReset={() => onChange({ dopplerShiftHz: 0 })}
            onChange={(v) => onChange({ dopplerShiftHz: v })}
          />
        </div>
      </div>

      {/* B. Non-linearity and clock */}
      <div className="space-y-3 pt-2 border-t border-slate-200">
        <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 border-b border-slate-100 pb-1">
          B. Non-Linearity &amp; Clock
        </div>
        <ParameterSlider
          label="Channel Nonlinear Distortion"
          value={cfg.nonlinearDistortion}
          min={0}
          max={1}
          step={0.05}
          hint="Soft-clipping saturation distortion introducing harmonics and intermodulation."
          onReset={() => onChange({ nonlinearDistortion: 0 })}
          onChange={(v) => onChange({ nonlinearDistortion: v })}
        />
        <ParameterSlider
          label="Sampling Clock Error"
          value={cfg.clockErrorPpm}
          min={-2000}
          max={2000}
          step={10}
          unit="ppm"
          hint="Relative TX/RX clock rate drift resampled across the signal duration."
          onReset={() => onChange({ clockErrorPpm: 0 })}
          onChange={(v) => onChange({ clockErrorPpm: v })}
        />
      </div>

      {/* C. Transmitter imperfections */}
      <div className="space-y-3 pt-2 border-t border-slate-200">
        <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 border-b border-slate-100 pb-1">
          C. Transmitter Imperfections
        </div>
        <ParameterSlider
          label="PA Cubic Nonlinearity (a₃)"
          value={cfg.txPaCubicCoeff ?? 0}
          min={-0.5}
          max={0}
          step={0.01}
          hint="Soft-compression cubic term y = x + a₃·x³ creating 3·f_c harmonics."
          onReset={() => onChange({ txPaCubicCoeff: 0 })}
          onChange={(v) => onChange({ txPaCubicCoeff: v })}
        />
        <ParameterSlider
          label="Carrier Leakage"
          value={cfg.txCarrierLeakagePct ?? 0}
          min={0}
          max={30}
          step={0.5}
          unit="%"
          hint="Residual unmodulated carrier at f_c expressed as a percentage of A_c."
          onReset={() => onChange({ txCarrierLeakagePct: 0 })}
          onChange={(v) => onChange({ txCarrierLeakagePct: v })}
        />
        <ParameterSlider
          label="TX Carrier Frequency Error"
          value={cfg.txFreqErrorHz ?? 0}
          min={-100}
          max={100}
          step={1}
          unit="Hz"
          hint="Shifts the transmitted RF spectrum away from the nominal carrier frequency."
          onReset={() => onChange({ txFreqErrorHz: 0 })}
          onChange={(v) => onChange({ txFreqErrorHz: v })}
        />
        <ParameterSlider
          label="TX Phase Noise (σ)"
          value={cfg.txPhaseNoiseStdRad ?? 0}
          min={0}
          max={0.05}
          step={0.001}
          unit="rad"
          hint="Seeded Wiener random-walk phase jitter per sample on the transmit oscillator."
          onReset={() => onChange({ txPhaseNoiseStdRad: 0 })}
          onChange={(v) => onChange({ txPhaseNoiseStdRad: v })}
        />
        {showIq && (
          <>
            <ParameterSlider
              label="SSB I/Q Gain Mismatch"
              value={cfg.txIqGainErrPct ?? 0}
              min={0}
              max={20}
              step={0.5}
              unit="%"
              hint="SSB phasing and Weaver only; no effect on filtering SSB, AM, DSB-SC, or VSB."
              onReset={() => onChange({ txIqGainErrPct: 0 })}
              onChange={(v) => onChange({ txIqGainErrPct: v })}
            />
            <ParameterSlider
              label="SSB I/Q Phase Error"
              value={cfg.txIqPhaseErrDeg ?? 0}
              min={0}
              max={10}
              step={0.2}
              unit="deg"
              hint="SSB phasing and Weaver only; no effect on filtering SSB, AM, DSB-SC, or VSB."
              onReset={() => onChange({ txIqPhaseErrDeg: 0 })}
              onChange={(v) => onChange({ txIqPhaseErrDeg: v })}
            />
          </>
        )}
      </div>
    </div>
  );
};
