import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python (Radio RF Modulation)",
        "language": "python",
        "name": "radio_rf_kernel"
    },
    "language_info": {
        "name": "python",
        "version": "3.11.15"
    }
}

cells = []

# ==============================================================================
# CELL 1: Markdown Title & Foundation
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""# 📻 AM and FM Radio Signals: Time & Frequency Domain Analysis

Welcome to this interactive computational laboratory on **Radio Frequency (RF) Modulation**. This notebook explores the physics, mathematics, and digital signal processing behind the two most foundational analog modulation techniques in communications history:

1. **Amplitude Modulation (AM)**
2. **Frequency Modulation (FM)**

---

### 🎯 Core Objectives
In this notebook, you will:
- Understand **why modulation is essential** for wireless electromagnetic transmission (antenna physics, frequency division multiplexing, channel propagation).
- Generate and inspect the **unmodulated baseband message** and **high-frequency RF carrier** in both the **Time Domain** and **Frequency Domain (FFT)**.
- Formulate and analyze **Amplitude Modulation (AM)**: modulation index ($\mu$), envelope relationships, double-sideband spectrum ($B = 2f_m$), and transmitter power distribution.
- Implement and test **AM Demodulation** using diode rectification and Butterworth low-pass filtering.
- Formulate and analyze **Frequency Modulation (FM)**: instantaneous frequency, frequency deviation ($\Delta f$), modulation index ($\beta$), Bessel functions of the first kind ($J_n$), and Carson's Bandwidth Rule.
- Implement and test **FM Demodulation** using differentiation (slope detection) and Hilbert phase tracking.
- Run a head-to-head **Noise Immunity Experiment** demonstrating why Edwin Armstrong's FM system with a hard limiter drastically outperforms AM under static and atmospheric noise.
- Review a **Grand Unified 4-Signal Comparison** summarizing both techniques side-by-side.

---

### 🔍 Why Modulate?
Why can't we transmit audio signals (human speech or music at $20\text{ Hz} - 20\text{ kHz}$) directly into the air through an antenna?

1. **Antenna Dimensions ($\lambda = c / f$)**:
   An efficient dipole antenna requires a physical length on the order of half a wavelength ($L \approx \lambda / 2$).
   - For an audio tone of $f = 100\text{ Hz}$, the wavelength in free space is:
     $$\lambda = \frac{c}{f} = \frac{3 \times 10^8\text{ m/s}}{100\text{ Hz}} = 3,000,000\text{ m} = 3,000\text{ km}$$
     A half-wave antenna would need to be **$1,500\text{ km}$ long** (the distance from New York to Miami)!
   - By modulating onto an RF carrier at $f_c = 100\text{ MHz}$ (FM broadcast band):
     $$\lambda = \frac{3 \times 10^8}{10^8} = 3\text{ m} \implies \frac{\lambda}{2} = 1.5\text{ m} \approx 5\text{ feet}$$
     An antenna becomes compact, practical, and portable!
2. **Simultaneous Transmission (Frequency Division Multiplexing - FDM)**:
   If all radio stations broadcast their raw baseband audio ($20\text{ Hz} - 20\text{ kHz}$) simultaneously over the air, all signals would occupy the exact same spectrum, resulting in a single unintelligible cacophony. Modulation shifts each station to a unique RF carrier frequency ($f_{c1}, f_{c2}, \dots$), allowing hundreds of stations to coexist without interference.
3. **Atmospheric Propagation**:
   High-frequency electromagnetic waves radiate efficiently into free space, bounce off the ionosphere (AM skywave propagation for thousands of miles), or travel via line-of-sight space waves (FM VHF).
"""))

# ==============================================================================
# CELL 2: Markdown Section 1 - Setup
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 1. Setup & Spectral Analysis Tools

To inspect both time and frequency representations, we establish our signal processing toolkit using `numpy`, `scipy.signal`, and `matplotlib`.

### Fast Fourier Transform (FFT) Scaling
A continuous-time signal $x(t)$ sampled at sampling frequency $f_s$ with $N$ samples has a Discrete Fourier Transform (DFT) $X[k]$. For real-valued signals, negative frequencies are redundant complex conjugates of positive frequencies. We compute the **single-sided amplitude spectrum**:
$$\text{Amplitude}(f_k) = \frac{2}{N} |X[k]| \quad \text{for } 0 < f_k < \frac{f_s}{2}$$
This normalization ensures that a pure cosine wave $A \cos(2\pi f_0 t)$ displays a spectral peak with an exact height equal to its physical amplitude $A$.
"""))

# ==============================================================================
# CELL 3: Code Cell 1 - Setup & Helpers
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import scipy.special as special

# Configure clean, publication-quality plotting styles
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 14,
    'lines.linewidth': 1.6,
    'grid.alpha': 0.35,
    'grid.linestyle': '--',
    'axes.grid': True
})

def compute_spectrum(sig, fs):
    """
    Compute the single-sided amplitude spectrum of a real signal.
    
    Parameters:
        sig (ndarray): 1D array of time-domain signal samples
        fs (float): Sampling frequency in Hz
        
    Returns:
        freqs (ndarray): Frequency bins (Hz) from 0 up to fs/2
        amplitude (ndarray): Calibrated physical amplitude spectrum
    """
    N = len(sig)
    fft_vals = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(N, d=1.0/fs)
    # Scale: DC component scaled by 1/N, AC frequencies scaled by 2/N
    amplitude = (2.0 / N) * np.abs(fft_vals)
    amplitude[0] /= 2.0  # Correct DC factor
    return freqs, amplitude

print("DSP and plotting environment ready!")
'''))

# ==============================================================================
# CELL 4: Markdown Section 2 - Unmodulated Signals
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 2. Unmodulated Signals: The Message (Baseband) & Carrier (RF)

Every radio transmission begins with two unmodulated signals:

1. **Modulating Signal (Message) $m(t)$**:
   The low-frequency information signal containing voice, music, or telemetry.
   $$m(t) = A_m \cos(2\pi f_m t)$$
   - In our simulation: $f_m = 100\text{ Hz}$, $A_m = 1.0\text{ V}$.
   - Period: $T_m = \frac{1}{f_m} = 10\text{ ms}$.

2. **Carrier Signal $c(t)$**:
   The high-frequency pure sinusoidal wave generated by an RF local oscillator.
   $$c(t) = A_c \cos(2\pi f_c t)$$
   - In our simulation: $f_c = 2,000\text{ Hz}$ ($2\text{ kHz}$), $A_c = 1.0\text{ V}$.
   - Period: $T_c = \frac{1}{f_c} = 0.5\text{ ms}$.

*(Note: In commercial broadcast, $f_c$ is hundreds of kHz to hundreds of MHz. We choose $f_c = 2000\text{ Hz}$ and $f_m = 100\text{ Hz}$ with $f_s = 100\text{ kHz}$ so that both individual RF cycles and message envelopes are clearly visible side-by-side without aliasing).*
"""))

# ==============================================================================
# CELL 5: Code Cell 2 - Unmodulated Signals
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''# Simulation Parameters
fs = 100000        # Sampling frequency: 100 kHz (Nyquist frequency = 50 kHz)
duration = 0.1     # Duration: 100 ms (contains exactly 10 cycles of fm and 200 cycles of fc)
t = np.linspace(0, duration, int(fs * duration), endpoint=False)

# Message Parameters
fm = 100           # Message frequency: 100 Hz
Am = 1.0           # Message amplitude: 1.0 V
m = Am * np.cos(2 * np.pi * fm * t)

# Carrier Parameters
fc = 2000          # Carrier frequency: 2000 Hz
Ac = 1.0           # Carrier amplitude: 1.0 V
c = Ac * np.cos(2 * np.pi * fc * t)

# Compute Spectra
f_m_axis, spec_m = compute_spectrum(m, fs)
f_c_axis, spec_c = compute_spectrum(c, fs)

# Visualization
fig, axs = plt.subplots(2, 2, figsize=(15, 7.5))

# Message Time Domain
axs[0, 0].plot(t * 1000, m, color='#2ca02c', lw=2.0)
axs[0, 0].set_title(r"Message Signal $m(t)$ [Baseband Audio Information]")
axs[0, 0].set_xlabel("Time (ms)")
axs[0, 0].set_ylabel("Amplitude (V)")
axs[0, 0].set_xlim(0, 30)  # Show 3 full cycles (30 ms)
axs[0, 0].set_ylim(-1.3, 1.3)

# Message Frequency Domain
axs[0, 1].plot(f_m_axis, spec_m, color='#2ca02c', lw=1.8)
axs[0, 1].set_title(r"Message Spectrum $|M(f)|$")
axs[0, 1].set_xlabel("Frequency (Hz)")
axs[0, 1].set_ylabel("Amplitude (V)")
axs[0, 1].set_xlim(0, 500)
axs[0, 1].set_ylim(0, 1.25)
axs[0, 1].annotate(f"Baseband Tone: {fm} Hz\nPeak: {Am} V", xy=(fm, Am), xytext=(fm + 40, Am - 0.25),
                   arrowprops=dict(facecolor='black', shrink=0.08, width=1.2, headwidth=6))

# Carrier Time Domain
axs[1, 0].plot(t * 1000, c, color='#ff7f0e', lw=1.5)
axs[1, 0].set_title(r"Carrier Wave $c(t)$ [High-Frequency RF Vehicle]")
axs[1, 0].set_xlabel("Time (ms)")
axs[1, 0].set_ylabel("Amplitude (V)")
axs[1, 0].set_xlim(0, 5)   # Zoomed to 5 ms to resolve individual RF cycles
axs[1, 0].set_ylim(-1.3, 1.3)

# Carrier Frequency Domain
axs[1, 1].plot(f_c_axis, spec_c, color='#ff7f0e', lw=1.8)
axs[1, 1].set_title(r"Carrier Spectrum $|C(f)|$")
axs[1, 1].set_xlabel("Frequency (Hz)")
axs[1, 1].set_ylabel("Amplitude (V)")
axs[1, 1].set_xlim(0, 4000)
axs[1, 1].set_ylim(0, 1.25)
axs[1, 1].annotate(f"RF Carrier: {fc} Hz\nPeak: {Ac} V", xy=(fc, Ac), xytext=(fc + 200, Ac - 0.25),
                   arrowprops=dict(facecolor='black', shrink=0.08, width=1.2, headwidth=6))

plt.tight_layout()
plt.show()
'''))

# ==============================================================================
# CELL 6: Markdown Section 3 - AM Theory
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 3. Amplitude Modulation (AM)

### Mathematical Formulation
In standard **Double Sideband Full Carrier (DSB-FC) AM**, the instantaneous amplitude of the carrier wave is varied linearly in proportion to the message signal:

$$s_{AM}(t) = [A_c + m(t)] \cos(2\pi f_c t)$$

Substituting our single-tone message $m(t) = A_m \cos(2\pi f_m t)$:

$$s_{AM}(t) = A_c \left[ 1 + \frac{A_m}{A_c} \cos(2\pi f_m t) \right] \cos(2\pi f_c t) = A_c [1 + \mu \cos(2\pi f_m t)] \cos(2\pi f_c t)$$

where $\mu = \frac{A_m}{A_c}$ is defined as the **Modulation Index** (or Modulation Depth).

---

### Trigonometric Expansion & The Frequency Spectrum
Using the product-to-sum trigonometric identity $\cos(A)\cos(B) = \frac{1}{2}[\cos(A+B) + \cos(A-B)]$:

$$s_{AM}(t) = \underbrace{A_c \cos(2\pi f_c t)}_{\text{Unmodulated Carrier}} + \underbrace{\frac{\mu A_c}{2} \cos(2\pi (f_c - f_m) t)}_{\text{Lower Sideband (LSB)}} + \underbrace{\frac{\mu A_c}{2} \cos(2\pi (f_c + f_m) t)}_{\text{Upper Sideband (USB)}}$$

### Three Crucial Spectral & Physical Properties:
1. **Spectral Components**:
   The AM spectrum consists of exactly **three discrete spectral lines**:
   - Carrier at $f_c = 2,000\text{ Hz}$ with amplitude $A_c$.
   - Lower Sideband (LSB) at $f_c - f_m = 1,900\text{ Hz}$ with amplitude $\frac{\mu A_c}{2}$.
   - Upper Sideband (USB) at $f_c + f_m = 2,100\text{ Hz}$ with amplitude $\frac{\mu A_c}{2}$.
2. **Transmission Bandwidth**:
   The frequency bandwidth required to transmit an AM signal is:
   $$B_{AM} = (f_c + f_m) - (f_c - f_m) = 2 f_m$$
   The bandwidth is strictly **twice the highest baseband message frequency**.
3. **Power Distribution & Inefficiency**:
   The average transmitted power across a $1\,\Omega$ load is:
   $$P_{\text{total}} = P_{\text{carrier}} + P_{\text{LSB}} + P_{\text{USB}} = \frac{A_c^2}{2} + \frac{\mu^2 A_c^2}{8} + \frac{\mu^2 A_c^2}{8} = \frac{A_c^2}{2} \left( 1 + \frac{\mu^2}{2} \right)$$
   Even at maximum distortionless modulation ($\mu = 1.0$):
   $$\frac{P_{\text{sidebands}}}{P_{\text{total}}} = \frac{\frac{1}{2}}{1 + \frac{1}{2}} = \frac{1}{3} \approx 33.3\%$$
   **Two-thirds (66.7%) of total transmitter power is consumed by the unmodulated carrier**, which carries zero intelligence! The intelligence resides exclusively in the sidebands.
"""))

# ==============================================================================
# CELL 7: Code Cell 3 - AM Signal & Envelopes
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''# AM Signal Generation with mu = 0.8 (80% modulation)
mu = 0.8
s_am = Ac * (1.0 + mu * np.cos(2 * np.pi * fm * t)) * np.cos(2 * np.pi * fc * t)

# Calculate Envelopes
envelope_upper = Ac * (1.0 + mu * np.cos(2 * np.pi * fm * t))
envelope_lower = -envelope_upper

# Compute Spectrum
f_am_axis, spec_am = compute_spectrum(s_am, fs)

# Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

# Time domain plot
ax1.plot(t * 1000, s_am, color='#1f77b4', lw=1.2, label=r'$s_{AM}(t)$ Modulated Wave')
ax1.plot(t * 1000, envelope_upper, 'r--', lw=2.0, label=r'Upper Envelope $+A_c[1+\mu m_n(t)]$')
ax1.plot(t * 1000, envelope_lower, 'r--', lw=2.0, label=r'Lower Envelope $-A_c[1+\mu m_n(t)]$')
ax1.set_title(rf"AM Signal in Time Domain (Modulation Index $\mu = {mu}$)")
ax1.set_xlabel("Time (ms)")
ax1.set_ylabel("Amplitude (V)")
ax1.set_xlim(0, 30)
ax1.set_ylim(-2.1, 2.1)
ax1.legend(loc='upper right', framealpha=0.9)

# Frequency domain plot
ax2.plot(f_am_axis, spec_am, color='#1f77b4', lw=1.6)
ax2.set_title(r"AM Spectrum $|S_{AM}(f)|$")
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Amplitude (V)")
ax2.set_xlim(1600, 2400)
ax2.set_ylim(0, 1.25)

# Annotate peaks
ax2.annotate(f"Carrier: {fc} Hz\nAmp: {Ac:.1f} V", xy=(fc, Ac), xytext=(fc + 40, Ac - 0.15),
             arrowprops=dict(facecolor='#ff7f0e', shrink=0.08, width=1.5, headwidth=6))
ax2.annotate(f"LSB: {fc-fm} Hz\nAmp: {mu*Ac/2:.2f} V", xy=(fc - fm, mu * Ac / 2), xytext=(fc - fm - 180, mu * Ac / 2 + 0.25),
             arrowprops=dict(facecolor='#2ca02c', shrink=0.08, width=1.5, headwidth=6))
ax2.annotate(f"USB: {fc+fm} Hz\nAmp: {mu*Ac/2:.2f} V", xy=(fc + fm, mu * Ac / 2), xytext=(fc + fm + 30, mu * Ac / 2 + 0.25),
             arrowprops=dict(facecolor='#2ca02c', shrink=0.08, width=1.5, headwidth=6))

# Highlight Transmission Bandwidth
ax2.axvspan(fc - fm, fc + fm, color='lightblue', alpha=0.35, label=rf'Bandwidth $B = 2f_m = {2*fm}$ Hz')
ax2.legend(loc='upper right')

plt.tight_layout()
plt.show()
'''))

# ==============================================================================
# CELL 8: Markdown Section 3.1 - Modulation Index
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""### 3.1 Modulation Index ($\mu$): Under-Modulation, 100% Modulation, and Over-Modulation

The modulation index $\mu = \frac{A_m}{A_c}$ dictates the envelope fidelity:

1. **Under-Modulation ($\mu < 1.0$, e.g., $\mu = 0.5$)**:
   - The factor $[1 + \mu \cos(2\pi f_m t)] > 0$ for all time $t$.
   - The carrier envelope never touches zero. A simple diode detector can track the envelope cleanly without distortion.
2. **100% Modulation ($\mu = 1.0$)**:
   - The envelope reaches exactly $0\text{ V}$ at the negative peak of the message.
   - Represents the theoretical maximum for distortionless envelope detection with maximum sideband power.
3. **Over-Modulation ($\mu > 1.0$, e.g., $\mu = 1.5$)**:
   - The quantity $[1 + \mu \cos(2\pi f_m t)]$ dips below zero!
   - This causes the carrier wave to undergo an abrupt **$180^\circ$ phase inversion** at each zero crossing.
   - When passed through an envelope detector, the negative portion of the envelope is inverted upward ($|A_c + m(t)|$), causing severe acoustic distortion and generating harmonic "splatter" into adjacent radio channels.
"""))

# ==============================================================================
# CELL 9: Code Cell 4 - Compare mu
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''# Compare mu = 0.5, 1.0, 1.5
mu_values = [0.5, 1.0, 1.5]
titles = [
    r"Under-Modulated ($\mu = 0.5$): Clean Envelope",
    r"Critical Modulation ($\mu = 1.0$): Reaches Zero Boundary",
    r"Over-Modulated ($\mu = 1.5$): Envelope Inversion & Phase Reversal!"
]

fig, axs = plt.subplots(3, 2, figsize=(16, 10.5))

for idx, val in enumerate(mu_values):
    s_test = Ac * (1.0 + val * np.cos(2 * np.pi * fm * t)) * np.cos(2 * np.pi * fc * t)
    env_up = Ac * (1.0 + val * np.cos(2 * np.pi * fm * t))
    env_lo = -env_up
    f_ax, sp_ax = compute_spectrum(s_test, fs)
    
    # Time domain
    axs[idx, 0].plot(t * 1000, s_test, color='#1f77b4', lw=1.0)
    axs[idx, 0].plot(t * 1000, env_up, 'r--', lw=1.6, label='Upper Envelope' if idx == 0 else "")
    axs[idx, 0].plot(t * 1000, env_lo, 'r--', lw=1.6, label='Lower Envelope' if idx == 0 else "")
    axs[idx, 0].axhline(0, color='gray', linestyle=':', alpha=0.7)
    axs[idx, 0].set_title(titles[idx])
    axs[idx, 0].set_xlabel("Time (ms)")
    axs[idx, 0].set_ylabel("Amplitude (V)")
    axs[idx, 0].set_xlim(0, 25)
    axs[idx, 0].set_ylim(-2.7, 2.7)
    if idx == 0:
        axs[idx, 0].legend(loc='upper right')
    
    # Frequency domain
    axs[idx, 1].plot(f_ax, sp_ax, color='#1f77b4', lw=1.5)
    axs[idx, 1].set_title(rf"Spectrum $|S_{{AM}}(f)|$ for $\mu = {val}$ (Sidebands: {val * Ac / 2:.2f} V)")
    axs[idx, 1].set_xlabel("Frequency (Hz)")
    axs[idx, 1].set_ylabel("Amplitude (V)")
    axs[idx, 1].set_xlim(1600, 2400)
    axs[idx, 1].set_ylim(0, 1.25)
    axs[idx, 1].axvline(fc, color='#ff7f0e', linestyle=':', alpha=0.6)
    axs[idx, 1].axvline(fc - fm, color='#2ca02c', linestyle=':', alpha=0.6)
    axs[idx, 1].axvline(fc + fm, color='#2ca02c', linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()
'''))

# ==============================================================================
# CELL 10: Markdown Section 4 - AM Demodulation
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 4. AM Demodulation: Diode Envelope Detector & Filtering

How does an AM radio receiver extract the baseband audio $m(t)$ from the incoming modulated wave $s_{AM}(t)$?

### 1. The Physical Diode Envelope Detector
Historically, the simplest receiver is the **Crystal Radio**:
1. **Half-Wave Rectification**: A semiconductor diode conducts only during positive half-cycles:
   $$y_{\text{rect}}(t) = \max(0, s_{AM}(t))$$
   Mathematically, multiplying by a half-wave switching function produces a DC component, an envelope component $\frac{1}{\pi} [A_c + m(t)]$, and RF harmonics at $f_c, 2f_c, \dots$.
2. **Low-Pass Filter (RC network)**: Discharges between carrier peaks:
   $$\frac{1}{f_c} \ll RC \ll \frac{1}{f_m}$$
   This strips off the RF carrier ripple ($2\text{ kHz}$) while retaining the audio envelope ($100\text{ Hz}$).
3. **DC Blocking Capacitor**: Removes the DC offset ($A_c / \pi$), delivering the pure baseband audio $\hat{m}(t)$ to the speaker.

### 2. The Ideal Hilbert Analytic Envelope
The envelope $E(t)$ of any narrowband signal $s(t)$ can also be calculated via the **Hilbert transform** $\mathcal{H}\{s(t)\}$:
$$E(t) = \sqrt{s(t)^2 + [\mathcal{H}\{s(t)\}]^2}$$
For $\mu \le 1.0$, $E(t) = A_c [1 + \mu m_n(t)]$. Subtracting $A_c$ yields the original message with mathematical perfection.

Let's simulate the diode detector with a 4th-order Butterworth low-pass filter and compare its recovery for normal modulation ($\mu = 0.8$) against over-modulation ($\mu = 1.5$).
"""))

# ==============================================================================
# CELL 11: Code Cell 5 - AM Demodulation
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''# Demodulation function simulating Diode Rectifier + Butterworth Low-Pass Filter
def demodulate_am_diode(signal_in, fs, cutoff_freq=250):
    # Step 1: Diode Half-wave rectification
    rectified = np.maximum(0, signal_in)
    # Step 2: Low-pass filter (4th order Butterworth)
    nyquist = fs / 2.0
    b, a = signal.butter(4, cutoff_freq / nyquist, btype='low')
    filtered = signal.filtfilt(b, a, rectified)
    # Step 3: Remove DC component and rescale by pi (reversing half-wave 1/pi factor)
    m_recovered = (filtered - np.mean(filtered)) * np.pi
    return rectified, m_recovered

# Demodulate mu = 0.8
rect_08, m_rec_08 = demodulate_am_diode(s_am, fs, cutoff_freq=300)

# Generate and demodulate overmodulated signal mu = 1.5
s_am_over = Ac * (1.0 + 1.5 * np.cos(2 * np.pi * fm * t)) * np.cos(2 * np.pi * fc * t)
rect_15, m_rec_15 = demodulate_am_diode(s_am_over, fs, cutoff_freq=300)

fig, axs = plt.subplots(2, 2, figsize=(16, 8.5))

# Subplot 1: Normal Modulation Rectification
axs[0, 0].plot(t * 1000, s_am, color='lightgray', lw=1.0, label=r'Raw $s_{AM}(t)$')
axs[0, 0].plot(t * 1000, rect_08, color='#1f77b4', lw=1.2, label='Diode Rectified')
axs[0, 0].set_title(r"Normal Modulation ($\mu = 0.8$): Diode Rectification")
axs[0, 0].set_xlabel("Time (ms)")
axs[0, 0].set_ylabel("Amplitude (V)")
axs[0, 0].set_xlim(0, 20)
axs[0, 0].legend(loc='upper right')

# Subplot 2: Normal Modulation Audio Recovery
axs[0, 1].plot(t * 1000, m * mu, 'k--', lw=2.2, label=r'Transmitted Message $m(t)$')
axs[0, 1].plot(t * 1000, m_rec_08, color='#2ca02c', lw=1.8, label=r'Demodulated Output $\hat{m}(t)$')
axs[0, 1].set_title(r"Normal Modulation ($\mu = 0.8$): Audio Recovery")
axs[0, 1].set_xlabel("Time (ms)")
axs[0, 1].set_ylabel("Amplitude (V)")
axs[0, 1].set_xlim(0, 20)
corr_08 = np.corrcoef(m[200:-200] * mu, m_rec_08[200:-200])[0, 1]
axs[0, 1].text(0.03, 0.1, f"Signal Correlation: {corr_08:.4f}\n(Near-Perfect Reproduction)",
               transform=axs[0, 1].transAxes, bbox=dict(facecolor='white', alpha=0.85))
axs[0, 1].legend(loc='upper right')

# Subplot 3: Over-Modulation Rectification
axs[1, 0].plot(t * 1000, s_am_over, color='lightgray', lw=1.0, label=r'Raw $s_{AM}(t)$')
axs[1, 0].plot(t * 1000, rect_15, color='#d62728', lw=1.2, label='Diode Rectified')
axs[1, 0].set_title(r"Over-Modulation ($\mu = 1.5$): Diode Rectification")
axs[1, 0].set_xlabel("Time (ms)")
axs[1, 0].set_ylabel("Amplitude (V)")
axs[1, 0].set_xlim(0, 20)
axs[1, 0].legend(loc='upper right')

# Subplot 4: Over-Modulation Severe Distortion
axs[1, 1].plot(t * 1000, m * 1.5, 'k--', lw=2.2, label=r'Transmitted Message $m(t)$')
axs[1, 1].plot(t * 1000, m_rec_15, color='#d62728', lw=1.8, label=r'Demodulated Output $\hat{m}(t)$')
axs[1, 1].set_title(r"Over-Modulation ($\mu = 1.5$): Severe Distortion")
axs[1, 1].set_xlabel("Time (ms)")
axs[1, 1].set_ylabel("Amplitude (V)")
axs[1, 1].set_xlim(0, 20)
corr_15 = np.corrcoef(m[200:-200] * 1.5, m_rec_15[200:-200])[0, 1]
axs[1, 1].text(0.03, 0.1, f"Signal Correlation: {corr_15:.4f}\n(Harmonic Clipping Distortion)",
               transform=axs[1, 1].transAxes, bbox=dict(facecolor='white', alpha=0.85))
axs[1, 1].legend(loc='upper right')

plt.tight_layout()
plt.show()
'''))

# ==============================================================================
# CELL 12: Markdown Section 5 - FM Theory
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 5. Frequency Modulation (FM)

In 1933, electrical engineer **Edwin Armstrong** patented Frequency Modulation. Rather than altering the carrier amplitude (which is inherently vulnerable to static), FM maintains a **strictly constant amplitude** and encodes the message in the carrier's **frequency**.

---

### Mathematical Formulation
1. **Constant Envelope**:
   $$A(t) = A_c = \text{constant}$$
2. **Instantaneous Frequency $f_i(t)$**:
   The instantaneous frequency varies linearly with the modulating signal:
   $$f_i(t) = f_c + k_f m(t) = f_c + \Delta f \cos(2\pi f_m t)$$
   where:
   - $k_f$ is the frequency sensitivity constant ($\text{Hz/V}$).
   - $\Delta f = k_f A_m$ is the **Peak Frequency Deviation** (the maximum shift away from $f_c$).
3. **Instantaneous Phase $\theta(t)$**:
   Phase is the integral of instantaneous angular frequency $\omega_i(t) = 2\pi f_i(t)$:
   $$\theta(t) = 2\pi \int_0^t f_i(\tau) d\tau = 2\pi f_c t + 2\pi k_f \int_0^t m(\tau) d\tau$$
   For a single-tone message $m(t) = A_m \cos(2\pi f_m t)$:
   $$\theta(t) = 2\pi f_c t + \frac{\Delta f}{f_m} \sin(2\pi f_m t) = 2\pi f_c t + \beta \sin(2\pi f_m t)$$
   where $\beta = \frac{\Delta f}{f_m}$ is defined as the **FM Modulation Index**.
4. **The FM Signal Equation**:
   $$s_{FM}(t) = A_c \cos\left(2\pi f_c t + \beta \sin(2\pi f_m t)\right)$$

---

### Bessel Functions & The FM Spectrum
Because the modulating message sits inside the trigonometric argument, FM is a non-linear modulation. Applying the **Jacobi-Anger expansion**:

$$s_{FM}(t) = A_c \sum_{n=-\infty}^{\infty} J_n(\beta) \cos(2\pi (f_c + n f_m) t)$$

where $J_n(\beta)$ is the **Bessel function of the first kind of order $n$**.

#### Fundamental Properties of the FM Spectrum:
1. **Infinite Sideband Pairs**: Unlike AM (which produces strictly two sidebands), FM theoretically generates an infinite series of sideband pairs spaced at multiples of $f_m$ around the carrier: $f_c \pm f_m, f_c \pm 2f_m, f_c \pm 3f_m, \dots$.
2. **Bessel Weighting**: The spectral height of each sideband at $f_c + n f_m$ is given by $A_c |J_n(\beta)|$.
3. **Conservation of Power**: By the identity $\sum_{n=-\infty}^{\infty} J_n^2(\beta) = 1$:
   $$P_{\text{total}} = \frac{A_c^2}{2} = \text{constant}$$
   Unlike AM, the transmitted power in FM never changes with modulation; power simply shifts from the carrier into the sideband pairs!

---

### Carson's Bandwidth Rule
Although the theoretical bandwidth is infinite, Bessel coefficients $|J_n(\beta)|$ decay rapidly for $|n| > \beta + 1$.
**Carson's Rule** establishes that $98\%$ of the total signal energy is contained within:

$$B_{FM} \approx 2(\Delta f + f_m) = 2 f_m (\beta + 1)$$

- When $\beta \ll 1$ (Narrowband FM): $B \approx 2 f_m$ (compact, matching AM bandwidth).
- When $\beta \gg 1$ (Wideband FM): $B \approx 2 \Delta f$ (broad, dominated by frequency excursion).
"""))

# ==============================================================================
# CELL 13: Code Cell 6 - FM Waveform & Spectrum
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''# FM Signal Parameters
beta = 3.0           # Modulation index beta = Delta_f / f_m
delta_f = beta * fm  # Peak frequency deviation: 3 * 100 = 300 Hz

# Instantaneous Frequency: oscillates between 1700 Hz and 2300 Hz
f_inst = fc + delta_f * np.cos(2 * np.pi * fm * t)

# FM Phase and Modulated Waveform
phi_fm = 2 * np.pi * fc * t + beta * np.sin(2 * np.pi * fm * t)
s_fm = Ac * np.cos(phi_fm)

# Spectrum
f_fm_axis, spec_fm = compute_spectrum(s_fm, fs)

# Carson's Bandwidth
carson_bw = 2 * fm * (beta + 1)  # 2 * 100 * (3 + 1) = 800 Hz
f_lower = fc - carson_bw / 2
f_upper = fc + carson_bw / 2

# Plotting
fig, axs = plt.subplots(3, 1, figsize=(15, 10))

# 1. Instantaneous Frequency
axs[0].plot(t * 1000, f_inst, color='purple', lw=2.0)
axs[0].axhline(fc, color='gray', linestyle='--', label=rf'Carrier Center $f_c = {fc}$ Hz')
axs[0].set_title(rf"Instantaneous Frequency $f_i(t) = f_c + \Delta f \cos(2\pi f_m t)$ (Deviation $\Delta f = \pm {delta_f}$ Hz)")
axs[0].set_xlabel("Time (ms)")
axs[0].set_ylabel("Frequency (Hz)")
axs[0].set_xlim(0, 25)
axs[0].set_ylim(fc - delta_f - 100, fc + delta_f + 100)
axs[0].legend(loc='upper right')

# 2. Time-Domain Waveform
axs[1].plot(t * 1000, s_fm, color='#9467bd', lw=1.2, label=r'$s_{FM}(t)$')
axs[1].axhline(Ac, color='red', linestyle=':', alpha=0.7, label='Envelope is Constant ($A_c = 1.0$ V)')
axs[1].axhline(-Ac, color='red', linestyle=':', alpha=0.7)
axs[1].set_title(rf"FM Modulated Signal in Time Domain (Modulation Index $\beta = {beta}$)")
axs[1].set_xlabel("Time (ms)")
axs[1].set_ylabel("Amplitude (V)")
axs[1].set_xlim(0, 20)
axs[1].set_ylim(-1.4, 1.4)
axs[1].annotate("Wave Compression\n(High Frequency)", xy=(2.5, 0), xytext=(1.8, -1.25),
                arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=5))
axs[1].annotate("Wave Dilation\n(Low Frequency)", xy=(7.5, 0), xytext=(6.8, 1.1),
                arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=5))
axs[1].legend(loc='upper right')

# 3. Frequency Spectrum & Sidebands
axs[2].plot(f_fm_axis, spec_fm, color='#9467bd', lw=1.6, label='FM Spectrum')
axs[2].axvspan(f_lower, f_upper, color='plum', alpha=0.3, label=rf"Carson's Bandwidth $B = {carson_bw:.0f}$ Hz (>98% energy)")
axs[2].set_title(r"FM Frequency Spectrum $|S_{FM}(f)|$ (Carrier + Multiple Bessel Sidebands)")
axs[2].set_xlabel("Frequency (Hz)")
axs[2].set_ylabel("Amplitude (V)")
axs[2].set_xlim(1200, 2800)
axs[2].set_ylim(0, 0.6)

# Annotate theoretical Bessel sideband amplitudes
for n in range(-5, 6):
    f_sideband = fc + n * fm
    theo_amp = Ac * np.abs(special.jv(n, beta))
    if theo_amp > 0.03:
        lbl = rf"$J_{{{abs(n)}}}$" if n != 0 else "$J_0$"
        axs[2].text(f_sideband, theo_amp + 0.02, lbl, ha='center', fontsize=9, fontweight='bold', color='indigo')

axs[2].legend(loc='upper right')

plt.tight_layout()
plt.show()
'''))

# ==============================================================================
# CELL 14: Markdown Section 5.1 - Bessel Curves
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""### 5.1 Bessel Functions and the Effect of Modulation Index ($\beta$)

To see how the FM spectrum dynamically redistributes energy as $\beta$ changes, we examine the Bessel functions $J_n(\beta)$.

#### Critical Observations:
1. **Carrier Nulls**: In AM, the carrier peak remains rigidly fixed at $A_c$. In FM, the carrier component is scaled by $J_0(\beta)$. At $\beta \approx 2.405, 5.520, 8.654$, $J_0(\beta) = 0$! At these exact points, **the carrier completely vanishes**, and 100% of the transmitted energy resides in the sidebands. RF engineers use this exact property to calibrate transmitter deviation meters.
2. **Narrowband FM (NBFM, $\beta = 0.5$)**: Only $J_0$ and $J_1$ have significant magnitude. The spectrum closely resembles AM (one carrier and one pair of sidebands), requiring minimal bandwidth ($B \approx 2f_m$). Used in mobile radios, marine VHF, and walkie-talkies.
3. **Wideband FM (WBFM, $\beta = 5.0$)**: The energy spreads across many sideband pairs, creating a wide spectrum with enormous noise immunity. Used in commercial FM broadcast radio ($\Delta f = 75\text{ kHz}$, $f_m = 15\text{ kHz} \implies \beta = 5$).
"""))

# ==============================================================================
# CELL 15: Code Cell 7 - Bessel Plots
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''# 1. Bessel Function Curves vs Beta
beta_range = np.linspace(0, 8, 500)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

for n in range(5):
    ax1.plot(beta_range, special.jv(n, beta_range), lw=2.0, label=rf'$J_{n}(\beta)$')

ax1.axhline(0, color='gray', linestyle=':', alpha=0.7)
ax1.set_title(r"Bessel Functions of the First Kind $J_n(\beta)$")
ax1.set_xlabel(r"Modulation Index $\beta$")
ax1.set_ylabel(r"Amplitude Weight $J_n(\beta)$")
ax1.set_xlim(0, 8)
ax1.set_ylim(-0.5, 1.1)

# Highlight First Carrier Null
null_1 = 2.4048
ax1.plot(null_1, 0, 'ro')
ax1.annotate(rf"First Carrier Null\n$\beta \approx {null_1:.3f}$", xy=(null_1, 0), xytext=(null_1 + 0.3, 0.25),
             arrowprops=dict(facecolor='red', shrink=0.08, width=1.5, headwidth=6))
ax1.legend(loc='upper right')

# 2. Spectrum Comparison across beta = 0.5, 2.0, 5.0
betas = [0.5, 2.0, 5.0]
colors = ['#2ca02c', '#ff7f0e', '#9467bd']
labels = [r'NBFM ($\beta=0.5$)', r'Medium FM ($\beta=2.0$)', r'WBFM ($\beta=5.0$)']

for b_val, col, lbl in zip(betas, colors, labels):
    phi_temp = 2 * np.pi * fc * t + b_val * np.sin(2 * np.pi * fm * t)
    s_temp = Ac * np.cos(phi_temp)
    f_ax, sp_ax = compute_spectrum(s_temp, fs)
    ax2.plot(f_ax, sp_ax, color=col, lw=1.6, alpha=0.8, label=lbl)

ax2.set_title(r"FM Spectral Broadening across Modulation Index $\beta$")
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Amplitude (V)")
ax2.set_xlim(1200, 2800)
ax2.set_ylim(0, 1.0)
ax2.legend(loc='upper right')

plt.tight_layout()
plt.show()
'''))

# ==============================================================================
# CELL 16: Markdown Section 6 - FM Demodulation
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 6. FM Demodulation: Differentiator Slope Detection & Hilbert Phase Tracking

How does an FM receiver recover the audio message $m(t)$ when amplitude is constant and frequency fluctuates?

### Method 1: Slope Detection (Differentiator + Envelope Detector)
Differentiating the FM signal with respect to time converts frequency variations into amplitude variations:
$$\frac{d}{dt} s_{FM}(t) = \frac{d}{dt} [A_c \cos(\theta(t))] = -A_c \left[\frac{d\theta}{dt}\right] \sin(\theta(t))$$
Since $\frac{d\theta}{dt} = 2\pi f_i(t) = 2\pi [f_c + \Delta f \cos(2\pi f_m t)]$:
$$\frac{d}{dt} s_{FM}(t) = -2\pi A_c [f_c + \Delta f \cos(2\pi f_m t)] \sin(\theta(t))$$

Notice what occurs:
- The differentiated waveform is now an **AM-FM hybrid wave**!
- Its envelope is directly proportional to $[f_c + \Delta f \cos(2\pi f_m t)]$.
- Passing this derivative through an envelope detector and removing the carrier DC bias ($2\pi f_c A_c$) recovers $m(t)$ cleanly!

### Method 2: Instantaneous Phase Extraction (Hilbert Transform)
Forming the analytic signal $z(t) = s_{FM}(t) + j \mathcal{H}\{s_{FM}(t)\} = A_c e^{j\theta(t)}$:
1. Extract phase: $\theta(t) = \text{unwrap}(\arg(z(t)))$.
2. Differentiate: $f_i(t) = \frac{1}{2\pi} \frac{d\theta}{dt}$.
3. Remove carrier offset: $\hat{m}(t) = \frac{f_i(t) - f_c}{\Delta f}$.
"""))

# ==============================================================================
# CELL 17: Code Cell 8 - FM Demodulation
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''# 1. Slope Detection Demodulation (Differentiator + Envelope + LPF)
ds_dt = np.gradient(s_fm, 1.0 / fs)

# Envelope of derivative via Hilbert transform
env_diff = np.abs(signal.hilbert(ds_dt))

# Low pass filter to remove residual carrier ripple
b_fm, a_fm = signal.butter(4, (3 * fm) / (fs / 2.0), btype='low')
env_filtered = signal.filtfilt(b_fm, a_fm, env_diff)

# Remove carrier DC component and normalize
m_recovered_fm = (env_filtered - np.mean(env_filtered))
m_recovered_fm = m_recovered_fm / (2 * np.pi * delta_f * Ac)

# 2. Hilbert Phase Discriminator
analytic_fm = signal.hilbert(s_fm)
inst_phase = np.unwrap(np.angle(analytic_fm))
inst_freq_hz = np.gradient(inst_phase, 1.0 / fs) / (2 * np.pi)
m_hilbert_fm = (inst_freq_hz - fc) / delta_f

# Visualization
fig, axs = plt.subplots(2, 2, figsize=(16, 8.5))

# Subplot 1: Differentiated FM Wave (Notice Envelope Variations!)
axs[0, 0].plot(t * 1000, ds_dt / (2 * np.pi * fc), color='gray', lw=0.8, alpha=0.6, label='Normalized Derivative')
axs[0, 0].plot(t * 1000, env_filtered / (2 * np.pi * fc), color='purple', lw=2.0, label='Extracted Envelope')
axs[0, 0].set_title("FM Differentiation: Frequency-to-Amplitude Conversion")
axs[0, 0].set_xlabel("Time (ms)")
axs[0, 0].set_ylabel("Normalized Amplitude")
axs[0, 0].set_xlim(0, 20)
axs[0, 0].legend(loc='upper right')

# Subplot 2: Slope Detector Recovered Audio vs Original
axs[0, 1].plot(t * 1000, m, 'k--', lw=2.2, label=r'Original Message $m(t)$')
axs[0, 1].plot(t * 1000, m_recovered_fm, color='purple', lw=1.8, label=r'Slope Detector Output $\hat{m}(t)$')
axs[0, 1].set_title("Slope Detector: Demodulated Output vs Original")
axs[0, 1].set_xlabel("Time (ms)")
axs[0, 1].set_ylabel("Amplitude (V)")
axs[0, 1].set_xlim(0, 20)
corr_slope = np.corrcoef(m[200:-200], m_recovered_fm[200:-200])[0, 1]
axs[0, 1].text(0.03, 0.1, f"Signal Correlation: {corr_slope:.5f}\n(Virtually Exact Recovery)",
               transform=axs[0, 1].transAxes, bbox=dict(facecolor='white', alpha=0.85))
axs[0, 1].legend(loc='upper right')

# Subplot 3: Hilbert Phase Demodulator Tracking
axs[1, 0].plot(t * 1000, inst_freq_hz, color='darkmagenta', lw=1.5)
axs[1, 0].axhline(fc, color='gray', linestyle='--', label=rf'Carrier $f_c = {fc}$ Hz')
axs[1, 0].set_title("Hilbert Transform: Instantaneous Frequency Tracking")
axs[1, 0].set_xlabel("Time (ms)")
axs[1, 0].set_ylabel("Frequency (Hz)")
axs[1, 0].set_xlim(0, 20)
axs[1, 0].set_ylim(fc - delta_f - 100, fc + delta_f + 100)
axs[1, 0].legend(loc='upper right')

# Subplot 4: Hilbert Demodulated Audio vs Original
axs[1, 1].plot(t * 1000, m, 'k--', lw=2.2, label=r'Original Message $m(t)$')
axs[1, 1].plot(t * 1000, m_hilbert_fm, color='darkmagenta', lw=1.8, label=r'Hilbert Discriminator Output')
axs[1, 1].set_title("Hilbert Discriminator: Demodulated Output vs Original")
axs[1, 1].set_xlabel("Time (ms)")
axs[1, 1].set_ylabel("Amplitude (V)")
axs[1, 1].set_xlim(0, 20)
corr_hilbert_fm = np.corrcoef(m[200:-200], m_hilbert_fm[200:-200])[0, 1]
axs[1, 1].text(0.03, 0.1, f"Signal Correlation: {corr_hilbert_fm:.5f}\n(Exact Recovery)",
               transform=axs[1, 1].transAxes, bbox=dict(facecolor='white', alpha=0.85))
axs[1, 1].legend(loc='upper right')

plt.tight_layout()
plt.show()
'''))

# ==============================================================================
# CELL 18: Markdown Section 7 - Noise Resilience
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 7. The Great Armstrong Advantage: Noise Resilience (AM vs. FM)

Why does FM sound crystal clear and static-free, while AM crackles whenever lightning strikes, an appliance starts, or a car drives past?

### The Physics of Environmental Interference & The FM Limiter
1. **The Nature of RF Noise**: Natural and man-made electrical disturbances (lightning strikes, automotive spark plugs, motor brushes, power transmission line corona discharge) induce high-amplitude **amplitude fluctuations** into receiving antennas:
   $$r(t) = [A(t) + n_{\text{env}}(t)] \cos(\phi(t))$$
2. **The Incurable AM Vulnerability**: In AM, the transmitted information **is** the amplitude envelope $[A_c + m(t)]$. Therefore, any amplitude spike $n_{\text{env}}(t)$ passes directly into the detector. There is no physical filter that can separate an envelope spike from an audio peak without destroying the audio!
3. **The FM Triumph — The Hard Limiter**: In FM, all intelligence resides exclusively in the **frequency / zero-crossing times** $\phi(t)$. The amplitude carries zero intelligence.
   Before FM demodulation, the receiver passes the noisy incoming signal through an **Amplitude Limiter / Clipper**:
   $$y_{\text{lim}}(t) = A_0 \cdot \text{sign}(r_{FM}(t)) \quad \text{or} \quad \text{clip}(r_{FM}(t), -A_0, A_0)$$
   The limiter shears off **100% of amplitude variations and static bursts completely**, restoring a pristine constant-amplitude waveform. The frequency discriminator then demodulates pure, static-free audio!

Let's simulate both AM and FM transmitted over an identical noisy channel subjected to atmospheric amplitude bursts (simulating lightning static and electrical spikes).
"""))

# ==============================================================================
# CELL 19: Code Cell 9 - Noise Experiment
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''# 1. Simulate Environmental Static Noise Bursts (Lightning / Motor Spark Spikes)
np.random.seed(42)

# Background thermal noise + severe environmental static bursts
env_noise = np.random.normal(0, 0.05, len(t))
burst_starts = [int(0.015 * fs), int(0.038 * fs), int(0.062 * fs), int(0.082 * fs)]
for start in burst_starts:
    burst_len = int(0.0025 * fs)  # 2.5 ms duration static burst
    pulse = 1.2 * np.sin(np.linspace(0, np.pi, burst_len))
    env_noise[start:start + burst_len] += pulse

# 2. Received Signals over the Noisy Channel
# In AM, envelope noise directly alters the received envelope:
r_am = (Ac * (1.0 + mu * np.cos(2 * np.pi * fm * t)) + env_noise) * np.cos(2 * np.pi * fc * t)

# In FM, the same environmental noise alters the RF carrier envelope:
r_fm = (Ac + env_noise) * np.cos(phi_fm)

# 3. FM Receiver Limiter Action
# The FM receiver passes the signal through an amplitude limiter, clipping it to constant amplitude Ac
r_fm_limited = np.clip(r_fm, -Ac, Ac)

# 4. Demodulation
# AM Diode Demodulation
rect_am_noisy = np.maximum(0, r_am)
b_am, a_am = signal.butter(4, 300 / (fs / 2.0), btype='low')
m_am_demod = (signal.filtfilt(b_am, a_am, rect_am_noisy) - np.mean(rect_am_noisy)) * np.pi

# FM Demodulation of Limited Signal via Hilbert Discriminator
analytic_lim = signal.hilbert(r_fm_limited)
inst_p_lim = np.unwrap(np.angle(analytic_lim))
inst_f_lim = np.gradient(inst_p_lim, 1.0 / fs) / (2 * np.pi)
b_fm_out, a_fm_out = signal.butter(4, 300 / (fs / 2.0), btype='low')
m_fm_demod = signal.filtfilt(b_fm_out, a_fm_out, (inst_f_lim - fc) / delta_f)

# Compute Mean Squared Error (MSE) against clean transmitted message
crop = slice(int(0.005 * fs), int(0.095 * fs))
mse_am = np.mean((m[crop] * mu - m_am_demod[crop])**2)
mse_fm = np.mean((m[crop] - m_fm_demod[crop])**2)
max_err_am = np.max(np.abs(m[crop] * mu - m_am_demod[crop]))
max_err_fm = np.max(np.abs(m[crop] - m_fm_demod[crop]))

# Visualization
fig, axs = plt.subplots(4, 1, figsize=(15, 12))

# Row 1: Environmental Amplitude Static Spikes
axs[0].plot(t * 1000, env_noise, color='crimson', lw=1.2)
axs[0].set_title("Environmental Noise: Atmospheric Static Bursts (Lightning Strikes / Motor Ignition Spikes)")
axs[0].set_xlabel("Time (ms)")
axs[0].set_ylabel("Noise Amp (V)")
axs[0].set_xlim(0, 50)

# Row 2: Corrupted RF Waveforms
axs[1].plot(t * 1000, r_am, color='#1f77b4', lw=1.0, alpha=0.8, label='Corrupted AM Signal (Envelope Distorted)')
axs[1].plot(t * 1000, r_fm + 3.0, color='#9467bd', lw=1.0, alpha=0.8, label='Corrupted FM Signal (Shifted +3V)')
axs[1].set_title("Received RF Waveforms on the Antenna (Both Injected with Atmospheric Static)")
axs[1].set_xlabel("Time (ms)")
axs[1].set_ylabel("Amplitude (V)")
axs[1].set_xlim(0, 30)
axs[1].legend(loc='upper right')

# Row 3: FM Hard Limiter Operation
axs[2].plot(t * 1000, r_fm, color='lightgray', lw=1.0, label='Corrupted FM Input (Noisy Spikes)')
axs[2].plot(t * 1000, r_fm_limited, color='#9467bd', lw=1.5, label='Output of FM Limiter (Amplitude Spikes Sheared Off!)')
axs[2].set_title("FM Receiver Front-End: Limiter Completely Strips Amplitude Static Prior to Detection")
axs[2].set_xlabel("Time (ms)")
axs[2].set_ylabel("Amplitude (V)")
axs[2].set_xlim(12, 22)
axs[2].set_ylim(-1.5, 1.5)
axs[2].legend(loc='upper right')

# Row 4: Demodulated Audio Output Comparison
axs[3].plot(t * 1000, m_am_demod, color='#1f77b4', lw=1.5, alpha=0.85, label=rf'Demodulated AM Audio (MSE: {mse_am:.5f}, Peak Spike Error: {max_err_am:.2f} V)')
axs[3].plot(t * 1000, m_fm_demod, color='#9467bd', lw=2.0, alpha=0.9, label=rf'Demodulated FM Audio (MSE: {mse_fm:.5f}, Peak Spike Error: {max_err_fm:.2f} V)')
axs[3].plot(t * 1000, m * mu, 'k--', lw=1.5, label=r'Transmitted Clean Message $m(t)$')
axs[3].set_title("Demodulated Audio: Severe AM Static Pops vs Pristine FM Sound Quality")
axs[3].set_xlabel("Time (ms)")
axs[3].set_ylabel("Amplitude (V)")
axs[3].set_xlim(0, 50)
axs[3].legend(loc='upper right')

plt.tight_layout()
plt.show()

print(f"AM Audio Mean Squared Error (MSE): {mse_am:.6f}")
print(f"FM Audio Mean Squared Error (MSE): {mse_fm:.6f}")
print(f"FM Noise Advantage: FM achieves {mse_am / mse_fm:.1f}x lower noise power than AM!")
print(f"Static Spike Suppression: AM peak spike is {max_err_am / max_err_fm:.1f}x larger than FM!")
'''))

# ==============================================================================
# CELL 20: Markdown Section 8 - Unified Comparison
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 8. Grand Unified Comparison: Time Domain & Frequency Domain Side-by-Side

Below is the complete side-by-side view showing all four signals simultaneously in both the **Time Domain** (left) and **Frequency Domain** (right):

1. **Message Signal $m(t)$**: Baseband audio information ($f_m = 100\text{ Hz}$).
2. **Carrier Wave $c(t)$**: High-frequency RF vehicle ($f_c = 2,000\text{ Hz}$).
3. **AM Modulated Wave $s_{AM}(t)$**: Varying amplitude, constant frequency, carrier + 2 sidebands ($B = 2f_m$).
4. **FM Modulated Wave $s_{FM}(t)$**: Constant amplitude, varying frequency, carrier + multiple Bessel sidebands ($B \approx 2(\Delta f + f_m)$).
"""))

# ==============================================================================
# CELL 21: Code Cell 10 - Unified Plot
# ==============================================================================
cells.append(nbf.v4.new_code_cell(r'''fig, axs = plt.subplots(4, 2, figsize=(16, 12.5))

# 1. Message
axs[0, 0].plot(t * 1000, m, color='#2ca02c', lw=1.8)
axs[0, 0].set_title(r"1. Message Signal $m(t)$ [Baseband Audio Information]")
axs[0, 0].set_ylabel("Amp (V)")
axs[0, 0].set_xlim(0, 30)

axs[0, 1].plot(f_m_axis, spec_m, color='#2ca02c', lw=1.8)
axs[0, 1].set_title(r"Message Spectrum $|M(f)|$ [Single Baseband Peak at $f_m$]")
axs[0, 1].set_ylabel("Amp (V)")
axs[0, 1].set_xlim(0, 3000)
axs[0, 1].annotate(r"$f_m = 100$ Hz", xy=(100, 1.0), xytext=(200, 0.8),
                   arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=5))

# 2. Carrier
axs[1, 0].plot(t * 1000, c, color='#ff7f0e', lw=1.2)
axs[1, 0].set_title(r"2. Carrier Wave $c(t)$ [High-Frequency Unmodulated RF]")
axs[1, 0].set_ylabel("Amp (V)")
axs[1, 0].set_xlim(0, 10)  # Zoomed to 10 ms

axs[1, 1].plot(f_c_axis, spec_c, color='#ff7f0e', lw=1.8)
axs[1, 1].set_title(r"Carrier Spectrum $|C(f)|$ [Single RF Peak at $f_c$]")
axs[1, 1].set_ylabel("Amp (V)")
axs[1, 1].set_xlim(0, 3000)
axs[1, 1].annotate(r"$f_c = 2000$ Hz", xy=(2000, 1.0), xytext=(2100, 0.8),
                   arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=5))

# 3. AM Signal
axs[2, 0].plot(t * 1000, s_am, color='#1f77b4', lw=1.2)
axs[2, 0].plot(t * 1000, envelope_upper, 'r--', lw=1.4)
axs[2, 0].plot(t * 1000, envelope_lower, 'r--', lw=1.4)
axs[2, 0].set_title(r"3. AM Modulated Wave $s_{AM}(t)$ [Varying Amplitude, Constant Frequency]")
axs[2, 0].set_ylabel("Amp (V)")
axs[2, 0].set_xlim(0, 30)

axs[2, 1].plot(f_am_axis, spec_am, color='#1f77b4', lw=1.8)
axs[2, 1].axvspan(fc - fm, fc + fm, color='lightblue', alpha=0.35)
axs[2, 1].set_title(rf"AM Spectrum $|S_{{AM}}(f)|$ [Carrier + Exactly 2 Sidebands, $B = {2*fm}$ Hz]")
axs[2, 1].set_ylabel("Amp (V)")
axs[2, 1].set_xlim(0, 3000)
axs[2, 1].annotate("LSB", xy=(fc - fm, 0.4), xytext=(fc - fm - 250, 0.6), arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=5))
axs[2, 1].annotate("Carrier", xy=(fc, 1.0), xytext=(fc - 120, 1.15), arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=5))
axs[2, 1].annotate("USB", xy=(fc + fm, 0.4), xytext=(fc + fm + 100, 0.6), arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=5))

# 4. FM Signal
axs[3, 0].plot(t * 1000, s_fm, color='#9467bd', lw=1.2)
axs[3, 0].set_title(r"4. FM Modulated Wave $s_{FM}(t)$ [Constant Amplitude, Varying Frequency]")
axs[3, 0].set_xlabel("Time (ms)")
axs[3, 0].set_ylabel("Amp (V)")
axs[3, 0].set_xlim(0, 30)

axs[3, 1].plot(f_fm_axis, spec_fm, color='#9467bd', lw=1.8)
axs[3, 1].axvspan(f_lower, f_upper, color='plum', alpha=0.35)
axs[3, 1].set_title(rf"FM Spectrum $|S_{{FM}}(f)|$ [Carrier + Multiple Bessel Sidebands, Carson $B = {carson_bw:.0f}$ Hz]")
axs[3, 1].set_xlabel("Frequency (Hz)")
axs[3, 1].set_ylabel("Amp (V)")
axs[3, 1].set_xlim(0, 3000)

plt.tight_layout()
plt.show()
'''))

# ==============================================================================
# CELL 22: Markdown Section 9 - Summary Matrix & Conclusions
# ==============================================================================
cells.append(nbf.v4.new_markdown_cell(r"""## 9. Comprehensive Comparison Matrix: AM vs. FM

| Feature / Metric | Amplitude Modulation (AM) | Frequency Modulation (FM) |
| :--- | :--- | :--- |
| **Modulated Parameter** | Carrier Amplitude $A(t) = A_c [1 + \mu m_n(t)]$ | Carrier Frequency $f_i(t) = f_c + \Delta f m_n(t)$ |
| **Envelope Constancy** | **Varying** (tracks message shape) | **Constant** ($A(t) = A_c = \text{const}$) |
| **Transmission Bandwidth** | $B = 2 f_m$ (narrow, spectrum-efficient) | $B \approx 2(\Delta f + f_m) = 2 f_m (\beta + 1)$ (wide) |
| **Spectral Structure** | Carrier + 2 Sidebands (LSB & USB) | Carrier + Infinite pairs of Bessel sidebands |
| **Transmitter Power** | $P_{\text{total}} = \frac{A_c^2}{2}(1 + \frac{\mu^2}{2})$ (increases with modulation) | $P_{\text{total}} = \frac{A_c^2}{2}$ (strictly constant, redistributes) |
| **Power Efficiency** | **Poor** (Carrier absorbs $\ge 66.7\%$ of total power) | **High** (All transmitter power used in information wave) |
| **Noise Resilience** | **Poor** (Amplitude noise directly enters audio) | **Excellent** (Hard limiter slices all amplitude noise) |
| **Capture Effect** | Absent (co-channel stations sound like crosstalk) | **Present** (Stronger station completely suppresses weaker station) |
| **Receiver Complexity** | Extremely simple (Diode + RC envelope filter) | Moderate (requires limiter, discriminator / PLL / quadrature) |
| **Typical RF Bands** | Medium Wave (MW: $530 - 1700\text{ kHz}$), Shortwave (SW) | VHF Band II ($88 - 108\text{ MHz}$), UHF |
| **Primary Real-World Uses** | Long-distance broadcast, Aviation VHF air-traffic control | High-Fidelity audio broadcast, Marine radio, Weather radio, Walkie-talkies |

---

### 💡 Key Engineering Insights:
1. **The Fundamental Trade-off (Bandwidth vs. Noise Immunity)**:
   - AM is spectrally frugal ($B = 2f_m$), allowing narrow channel spacing ($10\text{ kHz}$ in the US), but is vulnerable to electrical static and has limited audio fidelity ($5\text{ kHz}$ audio bandwidth).
   - FM trades bandwidth for noise immunity: by spreading energy across $200\text{ kHz}$ wide channels ($\approx 10\times$ the bandwidth of AM), FM achieves high audio fidelity ($15\text{ kHz}$ stereo) and near-immunity to environmental static.
2. **Why Aviation VHF Still Uses AM**:
   - Commercial aircraft communications still use AM on $118 - 137\text{ MHz}$ despite FM's superior audio quality. Why? Because FM exhibits the **Capture Effect** (the receiver completely suppresses the weaker signal). In aviation, if two pilots transmit simultaneously during an emergency, an AM receiver produces an audible heterodyne squeal alerting the air traffic controller that two signals are colliding, whereas an FM receiver would silently ignore the weaker transmission!
3. **Power Conservation**:
   - In AM, increasing modulation depth increases transmitter power output.
   - In FM, total power is strictly constant ($P = A_c^2 / 2$); modulation merely redistributes this constant energy among the carrier and Bessel sidebands.
"""))

nb.cells = cells

print(f"Notebook assembled with {len(nb.cells)} cells.")

# Write unexecuted notebook
notebook_path = "radio_modulation_am_fm.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook saved to {notebook_path}. Now executing cells...")

# Execute notebook using NotebookClient
client = NotebookClient(nb, timeout=600, kernel_name="radio_rf_kernel")
client.execute()

# Save executed notebook with embedded plots and outputs
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook successfully executed and saved with all cell outputs and plots embedded!")
