# Coherent S-Band Clutter Modulation & WSR-88D KDDC Physics Specification

**Scope:** First-principles reference specification for offline coherent I/Q clutter modulation, classical MTI/IIR/Regression/GMAP clutter filters, and real NEXRAD Level-II validation on `KDDC20160524_232840_V06.gz` (Dodge City, KS; 24 May 2016, VCP 212).  
**Provenance:** Closed-form equations derived from cited primary literature; KDDC radar and wind-farm statistics measured directly from cached `data/raw/KDDC20160524_232840_V06.gz` and `data/external/usgs_kddc_turbines_le2016.json`.

---

## 1. Fundamental WSR-88D KDDC Parameters & Sign Convention

| Parameter | Symbol | Spec Value (`sim-core`) | Real `KDDC` V06 Archive (`sw=0` / `sw=1`) | Relation / Dimensional Check |
| :--- | :---: | :---: | :---: | :--- |
| Wavelength | $\lambda$ | `0.107 m` | `0.102–0.107 m` | $f_0 = c/\lambda = 2.802\text{ GHz}$ (S-band `2.7–3.0 GHz`) |
| Pulse Repetition Frequency | $\mathrm{PRF}$ | `1222.8 Hz` | `~321.9 Hz` (`sw=0`) / `~1281.2 Hz` (`sw=1`) | $T_s = 1/\mathrm{PRF} = 817.8\ \mu\text{s}$ |
| Nyquist Velocity | $v_a$ | `32.71 m/s` | `8.21 m/s` (`sw=0`) / `32.71 m/s` (`sw=1`) | $v_a = \lambda\,\mathrm{PRF}/4$ (`32.710 m/s`) |
| Unambiguous Range | $R_{ua}$ | `122.58 km` | `466.0 km` (`sw=0`) / `117.0 km` (`sw=1`) | $R_{ua} = c/(2\,\mathrm{PRF})$ |
| One-Way 3-dB Beamwidth | $\theta_B$ | `0.95 deg` (`0.01658 rad`) | `~0.95 deg` | S-band 8.5 m dish |
| Azimuth Scan Rate | $\omega_{\rm az}$ | `18.0 deg/s` (`0.3142 rad/s`) | `21.34 deg/s` (`sw=0`) / `19.94 deg/s` (`sw=1`) | `dt = 16.87 s` / `18.05 s` per 360° |
| Gate Spacing | $\Delta r$ | `250.0 m` | `250.0 m` (`1832` gates) | Pulse width $\approx 1.57\ \mu\text{s}$ |
| Azimuth Step | $\Delta\phi$ | `0.50 deg` (super-res) | `0.50 deg` (`720` rays) | $M \approx 34.0$ pulses at `18 deg/s`, `64.5` per $\theta_B$ |
| Elevation (lowest split cut) | $\theta_e$ | `0.48 / 0.44 deg` | `0.48 deg` (`sw=0`) / `0.44 deg` (`sw=1`) | $\cos\theta_e \approx 0.99997$ |

**Parameter reconciliation note:** The V06 `sw=1` archive reports both `v_a = 32.71 m/s` and `R_ua = 117.0 km`. Holding both exact implies $\mathrm{PRF} = c/(2 R_{ua}) = 1281.2\text{ Hz}$ and $\lambda = 4 v_a / \mathrm{PRF} = 0.1021\text{ m}$ ($f_0 = 2.936\text{ GHz}$), which lies within the operational WSR-88D band. The nominal simulator triple ($\lambda=0.107\text{ m}$, $\mathrm{PRF}=1222.8\text{ Hz}$, $v_a=32.71\text{ m/s}$) reproduces the exact Nyquist velocity within 4.5% of $R_{ua}$ and is locked across `sim-core` and `baselines`.

**Consistent meteorological sign convention:**
- Receding scatterer ($v > 0$) has increasing slant range $R(t) = R_0 + v t$, yielding complex baseband phase $s(t) \propto \exp\!\left(-j\frac{4\pi v t}{\lambda}\right)$.
- Lag-1 autocorrelation: $R(1) = \mathbb{E}\!\left[s^*[n]\,s[n+1]\right]$.
- Pulse-pair mean velocity and spectrum width (Doviak & Zrnić 1993, Ch. 6, Eq. 6.26):
  $$\hat{v} = -\frac{v_a}{\pi}\arg R(1), \qquad \widehat{\sigma}_v = \frac{\sqrt{2}\,v_a}{\pi}\sqrt{\max\!\left(\ln\frac{R(0) - N}{|R(1)|},\,0\right)}$$
  *(Derivation check: $|R(T_s)| = S\exp(-2\pi^2(2\sigma_v/\lambda)^2 T_s^2) = S\exp(-\pi^2\sigma_v^2/(2 v_a^2))$ using $v_a = \lambda/(4T_s)$.)*
- Ascending Doppler FFT axis ($-v_a \to +v_a$): a receding target ($v > 0$) peaks at $+v$ (note: baseband DFT frequency is $f_d = -2v/\lambda$ matching $\exp(-j 4\pi v t / \lambda)$).
- Uniform-spectrum saturation limit for pulse-pair SW: $\sigma_{v,\mathrm{unif}} = v_a / \sqrt{3} = \mathbf{18.89\ m/s}$, matching the KDDC V06 encoding ceiling (`SW_max = 19.0 m/s`, `0.5 m/s` step).

---

## 2. Antenna Scanning Spectral Broadening

Assume a circularly symmetric Gaussian one-way power pattern with 3-dB beamwidth $\theta_B$ (Doviak & Zrnić 1993, Ch. 5; Zrnić 1977):
$$f(\theta) = \exp\!\left[-4\ln 2\left(\frac{\theta}{\theta_B}\right)^2\right]$$
Here $f(\theta)$ is both the **one-way power pattern** and the **two-way field (amplitude) pattern**; $f^2(\theta) = \exp\!\left[-8\ln 2(\theta/\theta_B)^2\right]$ is the **two-way power pattern**, whose angular standard deviation is $\sigma_{\theta,2\mathrm{way}} = \theta_B / (4\sqrt{\ln 2}) \approx 0.300\,\theta_B$ (whereas one-way power std is $\sigma_{\theta,1\mathrm{way}} = \theta_B / (2\sqrt{2\ln 2}) \approx 0.425\,\theta_B$).

### 2.1 Discrete Point Tower vs. Distributed Ground Scatterers

1. **Isolated point tower swept continuously across the beam ($s_{\rm pt}(t) = A\,f(\omega_{\rm eff}\,t)$, $\omega_{\rm eff} = \omega_{\rm az}\cos\theta_e$):**
   The Fourier energy spectrum $S_{\rm pt}(f) = |\mathcal{F}\{f(\omega_{\rm eff} t)\}|^2$ is Gaussian with exact frequency and velocity standard deviations:
   $$\sigma_{f,\mathrm{scan}} = \frac{\sqrt{\ln 2}}{\pi}\frac{\omega_{\rm eff}}{\theta_B} \approx 0.2650\,\frac{\omega_{\rm eff}}{\theta_B}\ \ [\mathrm{Hz}]$$
   $$\sigma_{v,\mathrm{scan}}^{\mathrm{pt}} = \frac{\lambda}{2}\sigma_{f,\mathrm{scan}} = \frac{\sqrt{\ln 2}}{2\pi}\,\frac{\lambda\,\omega_{\rm az}\cos\theta_e}{\theta_B} \approx 0.1325\,\frac{\lambda\,\omega_{\rm az}\cos\theta_e}{\theta_B}\ \ [\mathrm{m/s}]$$
   *Check (dimensions):* $[\lambda] = \mathrm{m}$, $[\omega_{\rm az}/\theta_B] = \mathrm{s}^{-1} \implies \mathrm{m/s}$ (with $\omega_{\rm az}, \theta_B$ in matching angular units).

2. **Distributed stationary ground clutter (incoherent continuum filling the beam):**
   By the Wiener–Khinchin theorem, if each scatterer is weighted by the exact two-way amplitude pattern $f(\theta)$, the autocorrelation is $R(\tau) \propto \int f(\theta)f(\theta - \omega_{\rm eff}\tau)\,d\theta = \exp\!\left[-2\ln 2(\omega_{\rm eff}\tau/\theta_B)^2\right]$, which has the **same infinite-dwell Gaussian width** $\sigma_{v,\mathrm{scan}}^{\mathrm{pt}}$ (verified numerically by both FFT and lag-1 pulse-pair).
   In `sim-core`'s API, `sigma_v_scan_distributed_ms` additionally exposes the narrower `two-way power-weighted` convention:
   $$\sigma_{v,\mathrm{scan}}^{\mathrm{dist,2w}} = \frac{\sigma_{v,\mathrm{scan}}^{\mathrm{pt}}}{\sqrt{2}} = \frac{\sqrt{\ln 2}}{2\pi\sqrt{2}}\,\frac{\lambda\,\omega_{\rm az}\cos\theta_e}{\theta_B} \approx 0.0937\,\frac{\lambda\,\omega_{\rm az}\cos\theta_e}{\theta_B}\ \ [\mathrm{m/s}]$$
   corresponding to taking the effective envelope width as $\sigma_{\theta,2\mathrm{way}} = 0.300\,\theta_B$ rather than $0.425\,\theta_B$.

3. **Exact KDDC Numerical Values ($\lambda=0.107\text{ m}$, $\theta_B=0.95^\circ$, $\theta_e=0.44^\circ$):**

| Scan Rate $\omega_{\rm az}$ | $\sigma_{v,\mathrm{scan}}^{\mathrm{pt}}$ (Eq. 2-way amp.) | $\sigma_{v,\mathrm{scan}}^{\mathrm{dist,2w}} = \sigma_{v,\mathrm{scan}}^{\mathrm{pt}}/\sqrt{2}$ | $\sigma_{v,\mathrm{tot}}$ with $\sigma_{v,\mathrm{int}}=0.25\text{ m/s}$ |
| :---: | :---: | :---: | :---: |
| `18.0 deg/s` (nominal) | **`0.269 m/s`** | **`0.190 m/s`** | `0.367 m/s` (pt) / `0.314 m/s` (dist) |
| `19.94 deg/s` (KDDC `sw=1`) | **`0.298 m/s`** | **`0.210 m/s`** | `0.389 m/s` (pt) / `0.327 m/s` (dist) |

4. **Finite-CPI window self-broadening caveat:** Over a single `0.5°` super-res dwell at `18 deg/s` ($M=34$ pulses, $T_d = 27.8\text{ ms}$), lag-1 pulse-pair estimates on a pure DC tone are already broadened by the analysis window itself: Rectangular `2.54 m/s` (unwindowed edge discontinuity), Hann `1.15 m/s`, Blackman `1.33 m/s`, 4-term Blackman–Harris `1.56 m/s`. Longer dwells ($M=128$, $T_d=104.7\text{ ms}$) shrink window broadening by $\sim 4\times$, isolating physical clutter width.

---

## 3. Intrinsic Ground/Foliage Clutter & Compound-Gaussian Statistics

1. **Intrinsic Clutter Motion (ICM; Billingsley 2002):**
   Land clutter combines a zero-Doppler DC impulse (rigid structures, tree trunks) with wind-driven AC spectral skirts from moving foliage. While Billingsley's empirical model is two-sided exponential ($\propto \exp(-\beta |v|)$, with equivalent RMS spread $\sigma_v \approx \sqrt{2}/\beta$ scaling with wind speed and carrier frequency), standard radar meteorology trackers and MTI/GMAP designs map ICM to an effective Gaussian width $\sigma_{v,\mathrm{int}} \in [0.10, 0.50]\text{ m/s}$ at S-band (light–moderate winds). Combined with antenna scanning:
   $$\sigma_{v,\mathrm{clutter}} = \sqrt{\sigma_{v,\mathrm{scan}}^2 + \sigma_{v,\mathrm{int}}^2}$$

2. **Compound-Gaussian / K-Distributed Amplitude Modulation:**
   Spatial heterogeneity across land/urban/terrain resolution cells produces heavy-tailed non-Rayleigh clutter amplitudes modeled as a product of fast speckle $g[n] \sim \mathcal{CN}(0, 1)$ and a slowly varying positive texture $\tau \sim \mathrm{Gamma}(\nu, 1/\nu)$ ($\mathbb{E}[\tau]=1$, $\mathrm{Var}[\tau]=1/\nu$):
   $$s[n] = \sqrt{P\,\tau}\,g[n] \implies \mathbb{E}\!\left[|s[n]|^2\right] = P$$
   The marginal amplitude $A = |s|$ follows the **K-distribution** with shape parameter $\nu > 0$ ($\nu \to \infty$ recovers Rayleigh speckle; $\nu \in [0.5, 3]$ produces spiky terrain/tower clutter with strong tail exceedances):
   $$p_A(a) = \frac{4}{\Gamma(\nu)}\left(\frac{\nu}{P}\right)^{(\nu+1)/2} a^{\nu}\,K_{\nu-1}\!\left(2a\sqrt{\frac{\nu}{P}}\right), \qquad a \ge 0$$

---

## 4. Three-Blade Wind-Turbine Micro-Doppler Kinematics

Grounded in Isom et al. (2009), Gallardo-Hernando (2010), and Norin (2015), plus the **874 pre-2016 USGS turbines** around KDDC. Table 4 reports exact empirical `KDDC` `SW` quantiles matching `out/clutter_modulation/metrics.json` (**gate-selection mask:** all valid `sw=1` `SW` gates aligned to the `sw=0` azimuth grid inside each ROI with `range_km <= 128 km`, **no reflectivity threshold**; compare `Z >= 15 dBZ` subsets which shift medians up by `~0.5–1.5 m/s` on sparse farms):

| KDDC Wind-Farm ROI | USGS Count ($n$) | Rotor Diameter $D$ (m) | Blade Length $L=D/2$ (m) | Hub Height $H$ (m) | Real `KDDC` `n_sw` | Real `KDDC` `SW` p10 / p50 / p75 / p90 / max (m/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `WF1_Cimarron_East_WNW` | `72` | `108.0` | `54.0` | `80.0` | `1,141` | `2.0 / 7.5 / 10.0 / 13.0 / 19.0` |
| `WF2_Cimarron_West_WNW` | `50` | `108.0` | `54.0` | `80.0` | `1,323` | `2.0 / 6.5 / 8.5 / 10.5 / 19.0` |
| `WF3_Ensign_WSW` | `107` | `47.0, 101.0, 108.0` | `23.5–54.0` | `65.0–80.0` | `1,387` | `1.5 / 4.0 / 7.5 / 11.5 / 19.0` |
| `WF4_Spearville_ENE` | `147` | `77.0, 82.5, 101.0` | `38.5–50.5` | `80.0` | `1,905` | `2.0 / 7.0 / 9.5 / 15.0 / 19.0` |
| `WF5_Bucklin_SE_Embedded` | `55` | `82.5` | `41.25` | `80.0` | `208` | `1.5 / 4.5 / 6.0 / 8.0 / 15.0` |
| `All_WF_Combined` | `431` | `47.0–108.0` | `23.5–54.0` | `65.0–80.0` | `5,964` | `2.0 / 6.5 / — / 12.3 / 19.0` |
| *Supercell Ref: `Central_Tornadic`* | — | — | — | — | `31,384` | **`1.0 / 2.0 / 3.0 / 4.5 / 19.0`** |
| *Supercell Ref: `Northern_71dBZ`* | — | — | — | — | `18,889` | **`1.5 / 3.0 / 4.0 / 5.5 / 19.0`** *(core $Z \ge 50$: `2.5 / 3.5 / 4.5 / 11.5`)* |

*(Note: `n_sw` and `p10/p50/p90` match `metrics.json:falsification_audit.kddc_comparison.real_moments` identically; `p75/max` computed on the same `sw=0`-aligned `range_km <= 128 km` mask. On `WF2–WF5`, 1-gate rounding differences of `±1` arise purely from Py-ART nearest-azimuth tie-breaking. Real `WF1–WF5` `Z_med` values in `metrics.json` are `16.0 / 10.0 / 13.5 / 17.0 / 23.2 dBZ`, with `All_WF_Combined = 14.5 dBZ` and `Central_Tornadic = 45.0 dBZ`.)*

### 4.1 Closed-Form Blade Kinematics & Aliasing

For an $N_b$-blade rotor ($N_b=3$) rotating at $\Omega = 2\pi\,\mathrm{RPM}/60$ with yaw angle $\gamma$ relative to radar line-of-sight ($\gamma=0^\circ$: face-on, zero radial blade motion; $\gamma=90^\circ$: broadside, maximum radial tip velocity):
- **Maximum radial tip velocity:**
  $$v_{\mathrm{tip,max}} = \Omega\,L\,|\sin\gamma|$$
  At broadside ($\gamma=90^\circ$) and typical utility rotation (`12–15 rpm`, $\Omega = 1.26\text{–}1.57\text{ rad/s}$):
  - `D = 47.0 m` ($L=23.5\text{ m}$): $v_{\mathrm{tip}} = 29.5\text{–}36.9\text{ m/s}$ (marginally aliased).
  - `D = 82.5 m` ($L=41.25\text{ m}$): $v_{\mathrm{tip}} = 51.8\text{–}64.8\text{ m/s}$ (aliased to `-13.6` to `-0.6 m/s`).
  - `D = 108.0 m` ($L=54.0\text{ m}$): $v_{\mathrm{tip}} = 67.9\text{–}84.8\text{ m/s}$ (aliased across the full $\pm 32.71\text{ m/s}$ Nyquist interval, wrapping $1\text{–}2\times$!).
- **Aliased velocity:** $v_{\mathrm{alias}} = \bigl((v + v_a) \bmod 2 v_a\bigr) - v_a$.
- **Blade-flash periodicity:**
  - Single-direction specular flash period (vertical blade perpendicular to LOS, $N_b=3$):
    $$T_{\mathrm{flash}} = \frac{2\pi}{N_b\,\Omega} = \frac{20}{\mathrm{RPM}}\ [\mathrm{s}] \quad\Longrightarrow\quad f_{\mathrm{flash}} = \frac{N_b\,\Omega}{2\pi} = \frac{\mathrm{RPM}}{20}\ [\mathrm{Hz}]$$
    At `10–18 rpm`: $T_{\mathrm{flash}} = 2.00\text{–}1.11\text{ s}$ ($f_{\mathrm{flash}} = 0.50\text{–}0.90\text{ Hz}$).
  - Symmetric approach + recede flash half-period (horizontal-aspect specular/tip crossings per revolution):
    $$T_{\mathrm{sym}} = \frac{\pi}{N_b\,\Omega} = \frac{10}{\mathrm{RPM}}\ [\mathrm{s}] \quad (1.00\text{–}0.56\text{ s at }10\text{–}18\text{ rpm})$$
  Because a single radar dwell lasts only $T_d \approx 28\text{–}105\text{ ms} \ll T_{\mathrm{flash}}$, individual rays sample intermittent, aspect-dependent flashes rather than steady-state rotor averages.

### 4.2 Why Pulse-Pair Spectrum Width Jumps to `5–18 m/s` on Wind Farms

Model a wind-turbine gate as stationary tower clutter ($P_t$ at $v=0$) plus symmetric blade flashes ($P_b/2$ each at $\pm v_b$). Exact lag-1 autocorrelation and resulting pulse-pair SW are:
$$R(0) = P_t + P_b, \qquad R(1) = P_t + P_b \cos\!\left(\frac{\pi v_b}{v_a}\right)$$
$$\widehat{\sigma}_v = \frac{\sqrt{2}\,v_a}{\pi}\sqrt{\ln\!\left(\frac{P_t + P_b}{P_t + P_b\cos(\pi v_b/v_a)}\right)}$$
Because $\cos(\pi v_b/v_a)$ crosses zero at $|v_b| = v_a/2 = \mathbf{16.35\ m/s}$ and turns negative beyond it, blade flashes aggressively suppress $|R(1)|/R(0)$:
- $P_b/P_t = 0.25$, $|v_b| = 15\text{–}30\text{ m/s}$ $\implies \widehat{\sigma}_v = \mathbf{6.4\text{–}10.4\ m/s}$.
- $P_b/P_t = 0.50$, $|v_b| = 10\text{–}30\text{ m/s}$ $\implies \widehat{\sigma}_v = \mathbf{5.8\text{–}15.2\ m/s}$.
- $P_b/P_t = 1.00$, $|v_b| = 10\text{–}20\text{ m/s}$ $\implies \widehat{\sigma}_v = \mathbf{7.2\text{–}15.5\ m/s}$ (and `21.0–29.8 m/s` for `25–30 m/s`, hard-capped at `19.0 m/s` in NEXRAD V06).
- $P_b/P_t = 2.00$, $|v_b| \ge 20\text{ m/s}$ $\implies \widehat{\sigma}_v \ge \mathbf{22.1\ m/s}$ (saturates at the `19.0 m/s` cap; $R(1) \le 0$ for $|v_b| \ge 21.8\text{ m/s}$).
- Conversely, in **real KDDC `WF5_Bucklin_SE_Embedded`**, supercell precipitation power adds coherent meteorological energy, diluting $P_b/(P_t + P_{\rm wx})$ and lowering median SW to `4.5 m/s` (p90 `8.0 m/s`), alongside `31.6%` missing Doppler gates (`208/304`). **Synthetic reversal caveat:** In the unattenuated offline PPI simulation (`metrics.json`), synthetic `WF5` median SW instead rises to **`12.06 m/s`** (`+7.56 m/s`, `2.7×` real KDDC) because the high-RCS blade-flash model dominates even inside the embedded ROI rather than diluting beneath storm power — this is tracked explicitly as a sim-to-real modeling gap.
- In the **71 dBZ supercell** (`Northern_71dBZ`) and **`Central_Tornadic`** supercell, velocity variance comes from atmospheric turbulence and sub-beam shear, keeping median SW at **`2.0–3.0 m/s`** (`2.5 m/s` inside the `Z >= 50 dBZ` core).

---

## 5. Windowed Zero-Doppler Spectral Leakage Bounds (Harris 1978)

Verified numerically with $N=64$ zero-padded to $N_{\mathrm{FFT}}=65536$ (periodic DFT windows):

| Window | Peak Sidelobe Level (PSL) | Main-Lobe 3-dB BW (bins) | Null-to-Null BW (bins) | ENBW (bins) | Coherent Gain (dB) | Critical $\mathrm{CSR}_{\mathrm{crit}} = -\mathrm{PSL}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rectangular** | **`-13.3 dB`** | `0.88` | `2.0` | `1.00` | `0.00` | `13.3 dB` |
| **Hann** | **`-31.5 dB`** | `1.44` | `4.0` | `1.50` | `-6.02` | `31.5 dB` |
| **Blackman** | **`-58.1 dB`** | `1.64` | `6.0` | `1.73` | `-7.54` | `58.1 dB` |
| **4-term Blackman–Harris** | **`-92.0 dB`** | `1.90` | `8.0` | `2.00` | `-8.90` | `92.0 dB` |

**CSR leakage ceiling:** Zero-Doppler clutter leaks into distant weather Doppler bins at level $\mathrm{CSR} + \mathrm{PSL}$. To keep leakage at least $M_{\mathrm{margin}}$ dB below weather power:
$$\mathrm{CSR}_{\max} = -\mathrm{PSL} - M_{\mathrm{margin}}\quad(\text{e.g., for } M_{\mathrm{margin}}=10\text{ dB, Blackman supports }\mathrm{CSR}\le 48.1\text{ dB}).$$
With a `30–60 dB` ground/tower clutter-to-signal ratio, Rectangular and Hann windows leak directly across the entire Nyquist band; **Blackman or 4-term Blackman–Harris** is mandatory prior to Doppler spectral processing or GMAP.

---

## 6. Classical MTI, IIR, Regression & GMAP Transfer Functions

Define normalized electrical Doppler angle $\theta = 2\pi f_d T_s = \pi v / v_a \in [-\pi, +\pi]$.

| Filter | Analytical Power Transfer / Structure | Half-Notch `@ -3 dB` (`PRF=1222.8 Hz`) | Half-Notch `@ -20 dB` | Half-Notch `@ -40 dB` |
| :--- | :--- | :---: | :---: | :---: |
| **2-pulse MTI** `[1, -1]/√2` | $|H(\theta)|^2_{\mathrm{norm}} = \sin^2(\theta/2)$ | `16.38 m/s` | `2.09 m/s` | `0.21 m/s` |
| **3-pulse MTI** `[1, -2, 1]/√6` | $|H(\theta)|^2_{\mathrm{norm}} = \sin^4(\theta/2)$ | `20.82 m/s` | `6.70 m/s` | `2.09 m/s` |
| **4-pulse MTI** `[1, -3, 3, -1]/√20` | $|H(\theta)|^2_{\mathrm{norm}} = \sin^6(\theta/2)$ | `22.91 m/s` | `10.05 m/s` | `4.52 m/s` |
| **Elliptic IIR (5th-order)** | Sharp high-pass (`scipy.signal.ellip`), steady-state `lfilter_zi` | `~1.5 m/s` (cutoff) | `< 1.5 m/s` | `50 dB` stopband |
| **Legendre Reg., $P=3$** (Torres & Zrnić 1999) | Projection $P_\perp = I - Q Q^T$ (`N=64` / `N=128`), transient-free | `1.63 / 0.82 m/s` | `0.82 / 0.41 m/s` | `0.44 / 0.22 m/s` |
| **GMAP** (Siggia & Passarelli 2004) | Adaptive Gaussian DC fit + notch + flanking weather interpolation | Adaptive ($\le 0.20 v_a$) | Adaptive to CSR & $\sigma_{v,c}$ | Spectral window floor |

**Analytical MTI Improvement Factor** (white-noise normalized, Gaussian clutter width $\sigma_v$, $\rho_k = \exp\!\left(-8\pi^2 \sigma_v^2 (k T_s)^2 / \lambda^2\right)$):
- 2-pulse: $I_2 = (1 - \rho_1)^{-1} \implies$ **`34.7 dB`** at $\sigma_v=0.27\text{ m/s}$, drops to **`9.6 dB`** at `5 m/s`, **`4.3 dB`** at `10 m/s`.
- 3-pulse: $I_3 = \bigl(1 - \tfrac{4}{3}\rho_1 + \tfrac{1}{3}\rho_2\bigr)^{-1} \implies$ **`66.5 dB`** at `0.27 m/s`, drops to **`16.6 dB`** at `5 m/s`, **`6.7 dB`** at `10 m/s`.
- 4-pulse: $I_4 = \bigl(1 - \tfrac{3}{2}\rho_1 + \tfrac{3}{5}\rho_2 - \tfrac{1}{10}\rho_3\bigr)^{-1} \implies$ **`96.4 dB`** at `0.27 m/s`, drops to **`22.0 dB`** at `5 m/s`, **`8.3 dB`** at `10 m/s`.

**Why narrow DC notches fundamentally fail on spinning turbine blades:**  
Static ground clutter sits inside $|\Delta v| \lesssim 0.3\text{–}1.0\text{ m/s}$, well inside Legendre/IIR/GMAP stopbands. Spinning turbine blades span $\pm\Omega L|\sin\gamma|$ (often exceeding $\pm v_a = \pm 32.71\text{ m/s}$ and wrapping across the **entire** Nyquist interval), so they sit squarely inside the **passband** of every DC clutter filter. Canceling them with a fixed notch would wipe out all weather velocities.

---

## 7. Real `KDDC` Level-II vs. Idealized I/Q Divergence Mechanisms

When comparing offline physics-simulated PPI moments against real `KDDC20160524_232840_V06.gz`, six physical and pipeline mechanisms create systematic divergence that falsification tests must account for rather than ignore:

1. **Upstream operational WSR-88D GMAP already applied:** Level-II V06 does not carry raw I/Q; operational ORDA applies GMAP before moments are quantized and archived (note: the archived `KDDC` V06 file contains no `clutter_filter_power_removed` / `CFP` field). Stationary tower energy has already been partially removed, whereas aliased spinning-blade flashes survive.
2. **Split-cut scan/time & elevation offset (`sw=0` vs. `sw=1`):** Dual-pol fields (`Z_DR`, `rho_hv`, `Phi_DP`) come from `sw=0` (`0.48°`, `t = 0.50–17.38 s`, `21.34 deg/s`, `R_ua = 466 km`), whereas `V` and `SW` come from `sw=1` (`0.44°`, `t = 18.06–36.11 s`, `19.94 deg/s`, `R_ua = 117 km`). That creates a **`~17.5–18.7 s`** advection/blade-phase lag and **`0.04°`** vertical offset between paired moments at the same azimuth.
3. **Terrain, Earth curvature, and beam blockage:** At range $r$, beam center height (4/3-Earth model) increases as $h(r) \approx r\sin\theta_e + r^2/(2 k_e R_E)$ ($k_e=4/3$, $R_E=6371\text{ km}$). Subtle refraction, partial terrain masking, and tower-top vs. hub height illumination vary across the five farms (`17–56 km` range).
4. **Multi-turbine wake, yaw, RPM, and rotor heterogeneity:** Real farms contain heterogeneous models (`D = 47–108 m`, `H = 65–80 m`), turbulent wakes, variable blade pitch, asynchronous phases, and spatial wind-direction shifts across farm footprints — flattening sharp single-turbine harmonics into broad, non-stationary spectra.
5. **Multipath range tails & tower-blade bounce:** Delayed blade–tower–ground double/triple bounces push apparent clutter energy several gates (`0.5–1.5 km`) downrange behind physical turbine coordinates.
6. **Range folding (second-trip), SZ-2 phase coding & SW censoring:** On `sw=1`, `R_ua = 117.0 km`, so supercell echoes beyond `117 km` fold into the first trip. Operational SZ-2 phase coding and SNR/CSR thresholds censor contaminated gates (`234,636` valid `SW` gates vs. `237,566` valid `V` gates), and `SW` is quantized in `0.5 m/s` steps and **hard-capped at `19.0 m/s`** (`0.44%` of all valid `sw=1` gates sit at the cap).

---

## 8. Primary References

1. **Billingsley, J. B. (2002).** *Low-Angle Radar Land Clutter: Measurements and Empirical Models.* SciTech Publishing / IEE.
2. **Doviak, R. J., & Zrnić, D. S. (1993).** *Doppler Radar and Weather Observations* (2nd ed.). Academic Press (reprinted Dover, 2006).
3. **Gallardo-Hernando, B. (2010).** Wind turbine clutter characterization in meteorological radars. In *Radar Technology*, InTech (see also *IET Radar, Sonar & Navig.*, 2011).
4. **Harris, F. J. (1978).** On the use of windows for harmonic analysis with the discrete Fourier transform. *Proc. IEEE*, 66(1), 51–83.
5. **Isom, B. M., Palmer, R. D., Secrest, G. S., Rhoton, R. D., et al. (2009).** Detailed observations of wind turbine clutter with scanning weather radars. *J. Atmos. Oceanic Technol.*, 26(5), 894–911.
6. **Norin, L. (2015).** A quantitative analysis of the impact of wind turbines on operational Doppler weather radar data. *Atmos. Meas. Tech.*, 8(2), 593–609.
7. **Park, H. S., Ryzhkov, A. V., Zrnić, D. S., & Kim, K.-E. (2009).** The hydrometeor classification algorithm for the polarimetric WSR-88D. *Weather Forecast.*, 24, 730–748.
8. **Siggia, A. D., & Passarelli, R. E., Jr. (2004).** Gaussian model adaptive processing (GMAP) for improved ground clutter cancellation and moment calculation. *Proc. 3rd European Conf. on Radar Meteorology (ERAD)*, Visby, Sweden, 67–73 (also Vol. 2, 421–424).
9. **Torres, S. M., & Zrnić, D. S. (1999).** Ground clutter canceling with a regression filter. *J. Atmos. Oceanic Technol.*, 16(10), 1364–1372.
10. **Zrnić, D. S. (1975).** Simulation of weatherlike Doppler spectra and signals. *J. Appl. Meteorol.*, 14(4), 619–620.
