# 📻 AM and FM Radio Signals Demonstration

An interactive, visual, and mathematical laboratory in Python exploring **Amplitude Modulation (AM)** and **Frequency Modulation (FM)** in both the **Time Domain** and **Frequency Domain**.

---

## 🚀 Quick Start

### 1. Requirements & Setup
This project uses Python 3.10+ (tested on Python 3.11/3.14). A virtual environment can be initialized with `uv` or `pip`:

```bash
# Using uv (fastest)
uv venv .venv
uv pip install -r requirements.txt --python .venv\Scripts\python.exe

# Or standard pip
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Notebook
Open the notebook in VS Code, Antigravity IDE, JupyterLab, or standard Jupyter:

```bash
.venv\Scripts\jupyter notebook radio_modulation_am_fm.ipynb
```

> **Note**: All cell outputs and high-resolution plots are **pre-computed and pre-rendered**. You can immediately open and read `radio_modulation_am_fm.ipynb` without running cells first!

---

## 📚 Notebook Contents

| Section | Topic | Visualizations |
| :--- | :--- | :--- |
| **1. Setup** | Spectral Analysis & FFT Calibration | Amplitude-calibrated single-sided FFT tool |
| **2. Unmodulated Signals** | Baseband Message $m(t)$ vs RF Carrier $c(t)$ | Side-by-side time waveforms and spectral delta peaks |
| **3. Amplitude Modulation** | DSB-FC AM, Sidebands, Bandwidth $B = 2f_m$ | Time wave with $\pm$ envelope overlay, LSB/Carrier/USB spectrum |
| **3.1 Modulation Depth** | Under ($\mu=0.5$), Critical ($\mu=1.0$), Over ($\mu=1.5$) | 3-row comparison demonstrating $180^\circ$ phase reversal & splatter |
| **4. AM Demodulation** | Diode envelope detector & Butterworth LPF | Rectification, audio recovery, and distortion comparison |
| **5. Frequency Modulation** | Frequency deviation $\Delta f$, index $\beta$, Carson's Rule | Instantaneous frequency, wave compression/dilation, Bessel sidebands |
| **5.1 Bessel Curves** | $J_n(\beta)$ functions and carrier nulls ($\beta \approx 2.405$) | Bessel curves + Spectral broadening across $\beta = 0.5, 2.0, 5.0$ |
| **6. FM Demodulation** | Differentiator slope detection & Hilbert phase tracking | Differentiated AM-FM wave, envelope extraction, audio recovery |
| **7. Noise Immunity** | Edwin Armstrong's FM limiter vs AM under static | AWGN + lightning static burst test, limiter action, MSE comparison |
| **8. Grand Unified View** | Message, Carrier, AM, FM side-by-side | 4-row synchronized Time Domain vs Frequency Domain view |
| **9. Comparison Matrix** | Full AM vs. FM engineering trade-offs | Detailed metrics table and aviation VHF case study |

---

## 🔬 Core Physical & Engineering Principles Demonstrated

1. **Why Modulate**: Audio wavelengths at $100\text{ Hz}$ are $3,000\text{ km}$ long ($\lambda/2 = 1,500\text{ km}$ antenna needed). Modulating onto RF shrinks antennas to practical lengths (e.g., $1.5\text{ m}$ at $100\text{ MHz}$) and allows simultaneous broadcast of multiple stations without interference (FDM).
2. **AM Double-Sideband**: Modulating amplitude creates two sidebands ($f_c \pm f_m$) requiring bandwidth $B = 2f_m$. However, the unmodulated carrier consumes $\ge 66.7\%$ of transmitter power.
3. **FM Bessel Distribution**: Modulating frequency creates infinite Bessel sidebands $J_n(\beta)$, with bandwidth governed by Carson's Rule ($B \approx 2(\Delta f + f_m)$). Carrier amplitude drops to zero at carrier nulls ($\beta \approx 2.405, 5.520$). Total transmitter power remains constant.
4. **Noise Immunity**: Environmental noise (lightning, spark ignitions, motors) induces amplitude envelope variations. FM passes signals through an amplitude limiter, completely shearing off amplitude noise spikes ($>15,000\times$ lower noise power), whereas AM directly suffers from audible pops and crackles.
