<div align="center">
<img width="1200" height="475" alt="GHBanner" src="https://ai.google.dev/static/site-assets/images/share-ais-513315318.png" />
</div>

# Run and deploy your AI Studio app

This contains everything you need to run your app locally.

View your app in AI Studio: (https://communication-systems-simulation-1070.ai.studio/)

## Run Locally

**Prerequisites:**  Node.js


1. Install dependencies:
   `npm install`
2. Set the `GEMINI_API_KEY` in [.env.local](.env.local) to your Gemini API key
3. Run the app:
   `npm run dev`
# Communication Systems Simulator
 
An interactive, browser-based laboratory for analog communication systems. Generate or upload a message (a waveform, an audio file or a video clip), modulate it (AM, DSB-SC, SSB, VSB, FM or PM), send it through a configurable noisy channel, receive it with a direct-conversion or superheterodyne receiver, and compare the recovered signal with the original in the time domain, frequency domain, phasor and Hilbert displays.
 
Built for the *Analog Communication* course (Addis Ababa University, Semester I, 2026). The goal is a tool for **checking theory**: change one parameter and watch the textbook law appear in the plots and read-outs.
 
- **Live simulator:** (https://communication-systems-simulation-1070.ai.studio/)
- **Source code:** `(https://github.com/Yanet-codes/Communication-systems-)`
 
> Everything runs in the browser. There is no back end and **no API key is needed**. The `GEMINI_API_KEY` entry in `.env.example` is left over from Google AI Studio and is not used by the simulator.
 
---
 
## Contents
 
1. [What it does](#what-it-does)
2. [Quick start](#quick-start)
3. [The eight labs](#the-eight-labs)
4. [Controls that work in every lab](#controls-that-work-in-every-lab)
5. [Guided experiments (presets)](#guided-experiments-presets)
6. [Theory implemented](#theory-implemented)
7. [Verification and tests](#verification-and-tests)
8. [Project structure](#project-structure)
9. [Deployment](#deployment)
10. [Known limitations](#known-limitations)
11. [Troubleshooting](#troubleshooting)
 
---
 
## What it does
 
| Area | Included |
|---|---|
| **Inputs** | Sine, cosine, triangle, square, rectangular pulse, pulse train, sawtooth and arbitrary waveforms (formula, hand-drawn points, or pasted samples). Uploaded audio (WAV, MP3, AAC, OGG) and video clips. |
| **Transforms** | Exact-length DFT and FFT (any length, Bluestein algorithm), inverse FFT, windows (rectangular, Hann, Hamming, Blackman), power spectral density, Hilbert transform and analytic signal, convolution and LTI filtering, autocorrelation, Gaussian noise statistics and the Q-function. |
| **Modulation** | AM (DSB-LC), DSB-SC, SSB (filtering, phasing and Weaver methods, upper or lower sideband), VSB, FM (direct and Armstrong indirect), PM. |
| **Demodulation** | Envelope detector with RC dynamics, coherent detector, carrier recovery (pilot tone, squaring loop, Costas loop), and four angle demodulators (analytic, limiter-discriminator, quadrature, PLL), plus pre-emphasis and de-emphasis. |
| **Channel** | Attenuation, gain, outage, AWGN at a target SNR, thermal noise (kTB), band-limited, impulse, colored, single-tone and two-tone noise, delay, multipath, LTI distortion, Doppler, amplifier non-linearity and sampling-clock error. |
| **Transmitter and receiver imperfections** | PA non-linearity, carrier leakage, carrier-frequency error, phase noise, SSB I/Q imbalance; receiver frequency offset, phase offset, LO phase noise, filter mismatch. |
| **Receivers** | Direct conversion and superheterodyne (preselector, mixer, IF filter, AGC, image interferer), plus a Friis cascaded noise-figure calculator. |
| **Measurements** | Peak, RMS, power, energy, crest factor, 99 % bandwidth, modulation efficiency, carrier and sideband power, pre- and post-detection SNR, correlation, RMSE, video PSNR, figure of merit. |
| **Other** | Ideal Conditions button, Realistic Conditions buttons, nine guided presets, per-panel Reset buttons, audio playback and video reconstruction, light and dark theme. |
 
---
 
## Quick start
 
**Requirements:** [Node.js](https://nodejs.org) version **20.19 or newer** (or 22.12 or newer). The project uses Vite 8.
 
```bash
npm install
npm run dev        # starts the simulator at http://localhost:3000
```
 
Other commands:
 
| Command | What it does |
|---|---|
| `npm run dev` | Development server on port 3000 |
| `npm run build` | Production build into `dist/` (static files) |
| `npm run preview` | Serve the production build locally |
| `npm run lint` | Type-check the whole project (`tsc --noEmit`) |
| `npx tsx scripts/validate_dsp.ts` | Run the 228 automated numerical checks |
| `npx tsx scripts/check_theme_contrast.ts` | Check text and plot-colour contrast in both themes |
 
### A first five-minute tour
 
1. Open **Input Signal Lab**. The default message is a 1 V, 50 Hz sine sampled at 16 kHz.
2. Go to **Amplitude Modulation**. Raise the modulation index μ above 1 and watch the detector report *overmodulated*.
3. Switch the scheme to **DSB-SC** with the coherent detector and move the LO phase error to 60°: the output amplitude halves (cos 60° = 0.5).
4. Go to **Angle Modulation**, choose FM, and raise the deviation until β = 2.405: the carrier line disappears from the spectrum (the first Bessel null).
5. Open **Channel & Noise**, enable AWGN, and lower the SNR to see the noise floor rise in the spectrum.
6. Press **Ideal Conditions** in any lab to get a clean baseline, and **Realistic Conditions** to add mild imperfections.
 
---
 
## The eight labs
 
| Lab | Purpose | Main controls | Main displays |
|---|---|---|---|
| **Input Signal Lab** | Create and inspect the message | Source (generated, audio, video), waveform, amplitude, frequency, phase, DC, duty cycle, duration, sample rate | Waveform, magnitude and phase spectra, harmonics, Nyquist demonstration, phasor with time scrubber, signal metrics, playback |
| **Signal Analysis & LTI** | Transform and system tools in six sub-tabs: Sampling and quantization, Fourier and PSD, Hilbert, Harmonic phasors, LTI convolution, Random processes | Sampling rate, quantizer bits, reconstruction method, FFT window, filter type and cut-off, noise settings | Spectrum, PSD, IFFT check, analytic envelope, instantaneous phase and frequency, impulse and frequency response, noise PDF, autocorrelation |
| **Amplitude Modulation** | AM, DSB-SC, SSB, VSB | Scheme, carrier, modulation index, envelope R and C, SSB method and sideband, VSB vestige, demodulator, LO phase and frequency error, PLL gain and damping | Message, carrier, modulated signal, spectrum, detector internals, loop traces, power split, efficiency, bandwidth |
| **Angle Modulation** | FM and PM | FM or PM, direct or Armstrong, carrier, deviation, phase deviation, pre-emphasis, demodulator, PLL | Instantaneous frequency, spectrum with Carson bounds, Bessel sideband table, FM threshold, FM versus PM |
| **Channel & Noise** | The link between transmitter and receiver | Attenuation, gain, outage, seven noise models, delay, multipath, filter, Doppler, non-linearity, TX and RX imperfections, Friis stages | Waveforms at each stage, spectrum, noise PSD, measured SNR, power gain, noise figure |
| **TX / RX Architecture** | Receiver front end | Direct conversion or superheterodyne, IF, LO side, preselector and IF bandwidth, AGC, image interferer | Stage-by-stage waveforms and spectra, image rejection, cascaded noise figure |
| **System Performance** | Compare the six schemes side by side | Uses the active message and channel | Table and charts of bandwidth, power, efficiency, pre- and post-detection SNR, figure of merit, RMSE and correlation |
| **End-to-End Communication System** | The complete chain | Ideal Conditions, presets, reset chain | Every stage of the chain with metrics, audio and video reconstruction |
 
**Which modulator does the Channel & Noise lab use?** It uses whichever family you last chose in the Amplitude Modulation tab (family "AM") or the Angle Modulation tab (family "angle"). It modulates a clean copy of the message with that tab's current settings.
 
---
 
## Controls that work in every lab
 
- **Ideal Conditions:** sets the transmitter, channel and receiver so that the received signal equals the transmitted signal (no noise or impairments, suitable carrier and filters, coherent detection where needed). Turning it off restores your earlier settings.
- **Realistic Conditions:** applies a mild, preset set of impairments. The AM tab and the FM and PM settings each have their own button, and **the settings in each tab are independent**. In the Angle tab, FM and PM keep separate settings.
- **Impairments (this tab only):** in the Amplitude Modulation and Angle Modulation tabs, a panel of channel and transmitter sliders that applies only to that tab.
- **Reset panel:** each parameter panel in the left column has its own Reset button that restores only that panel's controls. The header's **Reset Chain** button restores everything.
- **Light and dark theme:** the Sun/Moon button in the header. Your choice is remembered in the browser. Signals are coloured by role (message, carrier, modulated, channel, noise, recovered, theory, envelope, error) with a colour-blind-safe palette.
- **Impairments and the Channel & Noise lab:** the Channel & Noise lab starts from the clean modulated signal and applies only its own impairments. The impairments set in the AM, FM and PM tabs are not carried over, so nothing is applied twice.
 
---
 
## Guided experiments (presets)
 
Choose one from the **Experiment Preset** menu in the header. Each preset sets the lab, the signal and the settings, and states what you should observe.
 
| Preset | What it shows |
|---|---|
| AM Normal vs Overmodulation | Envelope folds at μ = 1.4; the envelope detector distorts while coherent detection recovers the message |
| Envelope Detector Diagonal Clipping | A large RC prevents the capacitor from following the falling envelope |
| DSB-SC Coherent Phase Mismatch (60°) | Output amplitude drops by cos 60° = 0.5 |
| SSB-SC Phasing Method (USB) | Single-sideband generation with the Hilbert transform |
| VSB Asymmetric Vestige Filter | Partial suppression of one sideband and the vestige width |
| Wideband FM & Bessel Sidebands | β = 5 with Bessel sidebands and Carson bandwidth |
| FM Threshold Effect under Heavy AWGN | Output SNR collapse at low channel SNR |
| Superheterodyne Image Frequency Rejection | The image interferer and the preselector's rejection |
| Non-Periodic Rectangular Pulse Chain | A pulse through the chain and its sinc spectrum |
 
---
 
## Theory implemented
 
The simulator is built to reproduce these results, and the test suite checks each of them numerically.
 
| Topic | Result |
|---|---|
| AM power efficiency | η = μ² / (2 + μ²) for a sine message (33.3 % at μ = 1) |
| Envelope detector | No diagonal clipping if RC ≤ √(1 − μ²) / (μ·ω_m) |
| DSB-SC coherent detection | Output ∝ cos φ for an LO phase error φ; frequency error gives a beat |
| SSB and VSB | Bandwidth W for SSB, W + f_v for VSB |
| FM spectrum | Sidebands J_n(β); carrier null at β = 2.405, 5.520, … |
| Carson's rule | B ≈ 2(Δf + W) |
| Figure of merit | DSB-SC and SSB: 1. AM: μ²⟨m²⟩ / (1 + μ²⟨m²⟩). FM: 3β²⟨m²⟩ |
| Thermal noise | P = kTB (1.6016×10⁻¹⁷ W at 290 K and 4 kHz) |
| Friis cascade | F = F₁ + (F₂ − 1)/G₁ + (F₃ − 1)/(G₁G₂) + … (3.78 dB for the default chain) |
| Superheterodyne | f_LO = f_RF ± f_IF; the image at f_RF ± 2f_IF must be removed before mixing |
| SSB I/Q imbalance | Unwanted-sideband ratio √((1 − 2g·cosφ + g²) / (1 + 2g·cosφ + g²)) |
 
---
 
## Verification and tests
 
```bash
npx tsx scripts/validate_dsp.ts
```
 
The script imports the same DSP modules the interface uses and checks them against analytic expectations. In the current version it runs **228 checks, all passing**. They cover:
 
- the exact-length FFT and Parseval's theorem for all windows,
- the Hilbert transform and envelope,
- every waveform generator,
- AM, DSB-SC, SSB (three methods), VSB, FM and PM,
- carrier recovery loops,
- thermal noise, the Q-function and the Friis cascade,
- superheterodyne image rejection,
- Ideal Conditions end to end for every scheme and both receiver architectures,
- video and audio paths,
- the transmitter, receiver and channel impairments,
- the independence of the per-tab impairments, and
- the per-panel reset functions.
 
Random noise is seeded (default seed 4217), so every run and every experiment is exactly repeatable. "New Random Noise Realization" draws a different sequence.
 
---
 
## Project structure
 
```
src/
  dsp/           Numerical engine: pure functions on Float64Array
                 signalGen, fft, hilbert, filters, amModulation, angleModulation,
                 channelNoise, impairments, rxArchitecture, performance,
                 videoProcessor, audioMonitor, idealConditions
  components/
    labs/        The eight lab screens
    plots/       SignalPlot and PhasorCanvas (canvas drawing)
    ui/          Shared controls, impairments panel, stage cards, video player
  context/       SimContext: the shared settings and the reset/ideal/realistic logic
  theme/         Light/dark theme and the signal colour palette
  data/          The nine experiment presets
  types/         Configuration types
scripts/
  validate_dsp.ts          Numerical validation (228 checks)
  check_theme_contrast.ts  Colour contrast check for both themes
```
 
Built with React 19, TypeScript, Vite 8 and Tailwind CSS 4. All signal processing is written in plain TypeScript with no external DSP library, so every block can be read and audited.
 
---
 
## Deployment
 
The build is static, so any static host works.
 
**GitHub with Vercel or Netlify (recommended):**
1. Push the repository to GitHub.
2. Import it in Vercel or Netlify.
3. Framework preset **Vite**, build command `npm run build`, output directory `dist`.
4. Every push to the deployed branch redeploys automatically and gives a link you can share.
 
**Google Cloud Run:** build the project, serve `dist/` from a small static server (for example nginx) in a container, and deploy it with unauthenticated access.
 
Before you submit, open the link in a private browser window, upload a short audio file and a short video, and check that playback and the reset buttons work.
 
---
 
## Known limitations
 
These are known gaps, listed so nobody is surprised.
 
- **No spectrum waterfall (spectrogram) display** yet. A short-time FFT view is the recommended addition.
- **No built-in help panel.** Each lab explains itself through plot titles, preset descriptions and stage notes.
- **AWGN SNR is defined over the whole simulation band (0 to fs/2).** It equals the SNR in the signal band only if the signal fills the band. The measured figure of merit and the FM threshold position are therefore offset from textbook values by 10·log₁₀(fs / 2B). The SNR read-outs in the Performance lab are internally consistent but should not be compared with textbook numbers directly.
- **With AWGN switched on, attenuation does not change the SNR,** because the noise is set relative to the attenuated signal. Fixed-level noise (thermal, band-limited, impulse, colored, tones) is affected by attenuation as expected.
- **Direct conversion with FM or PM** is limited by the single real mixer, which folds positive and negative frequency deviations. The simulator reports this instead of showing a misleading result. Use the superheterodyne receiver for angle modulation.
- **Video** is reduced to a 64-pixel-wide luminance raster and at most 120 frames, so a 30-second clip is shown at about 4 frames per second.
- **The Hilbert transform** is accurate to a few tenths of a percent for whole-cycle records. Very long records (tens of thousands of samples) with a non-integer number of cycles can have edge errors of a few percent.
- **The "violet" colored-noise option** has a PSD that rises in proportion to f, so it is closer to blue noise than the textbook f² violet noise.
 
---
 
## Troubleshooting
 
| Problem | Fix |
|---|---|
| `npm install` or the dev server fails with an engine error | Update Node.js to version 20.19 or newer, or 22.12 or newer |
| Blank page after deployment | Make sure the host serves the `dist` folder and the build command is `npm run build` |
| The theme does not stay after a reload | The browser blocks local storage (for example in a private window). The simulator still works, but it starts in the light theme |
| Audio does not play | Browsers require a click before sound. Press a play button first |
| A video seems to have few frames | This is expected: video is capped at 120 frames |
| A result looks wrong after changing many settings | Press **Reset Chain** in the header, or **Ideal Conditions** for a clean baseline |
 
---
 
## Credits
 
Built in Google AI Studio and extended by the group for the Analog Communication course, Addis Ababa University. References: Haykin and Moher, *Communication Systems*; Lathi and Ding, *Modern Digital and Analog Communication Systems*; Proakis and Salehi, *Communication Systems Engineering*.
 
