import librosa
import librosa.display
import matplotlib.pyplot as plt
from IPython.display import Audio, display

from google.colab import files
files.upload()
# -- Ganti path file sesuai audio Anda --
file_path_indoor = 'indoor.mp3'
file_path_outdoor = 'outdoor.mp3'

def load_and_visualize(file_path, title='Audio'):
    # Load audio
    y, sr = librosa.load(file_path, sr=None)  # sr=None agar sample rate asli tidak berubah
    duration = librosa.get_duration(y=y, sr=sr)
    print(f'File       : {file_path}')
    print(f'Sample Rate: {sr} Hz')
    print(f'Durasi     : {duration:.2f} detik')

    # Visualization
    plt.figure(figsize=(14, 4))
    librosa.display.waveshow(y, sr=sr)
    plt.title(f'Waveform {title}')
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.show()

    # Listen
    print("Audio:")
    display(Audio(data=y, rate=sr))

    return y, sr

# ==== INDOOR ====
print("INDOOR :")
y_indoor, sr_indoor = load_and_visualize(file_path_indoor, title="Indoor")

# ==== OUTDOOR ====
print("\nOUTDOOR :")
y_outdoor, sr_outdoor = load_and_visualize(file_path_outdoor, title="Outdoor")
import numpy as np
import pywt
from scipy import signal
from IPython.display import Audio, display

# --- threshold universal (global, sederhana) ---
def universal_threshold(detail_coeffs):
    d = np.concatenate([c.ravel() for c in detail_coeffs])
    sigma = np.median(np.abs(d)) / 0.6745
    return sigma * np.sqrt(2 * np.log(d.size))

# --- wavelet denoise 1D ---
def wavelet_denoise(y, wavelet='sym8', level=5, mode='soft'):
    coeffs = pywt.wavedec(y, wavelet=wavelet, level=level)
    cA, cD_list = coeffs[0], coeffs[1:]
    lam = universal_threshold(cD_list)
    new_coeffs = [cA]
    for cD in cD_list:
        new_cD = pywt.threshold(cD, lam, mode=mode)
        new_coeffs.append(new_cD)
    y_dn = pywt.waverec(new_coeffs, wavelet=wavelet)
    return y_dn[:len(y)]
levels = [4, 5, 6]

results = {
    "indoor": {},
    "outdoor": {}
}

for lvl in levels:
    # INDOOR
    y_dn_indoor = wavelet_denoise(y_indoor, wavelet='sym8', level=lvl, mode='soft')
    results["indoor"][lvl] = {"signal": y_dn_indoor}

    # OUTDOOR
    y_dn_outdoor = wavelet_denoise(y_outdoor, wavelet='sym8', level=lvl, mode='soft')
    results["outdoor"][lvl] = {"signal": y_dn_outdoor}
print("=== INDOOR ORIGINAL ===")
display(Audio(y_indoor, rate=sr_indoor))

for lvl in levels:
    print(f"INDOOR - Wavelet sym8 level {lvl}")
    display(Audio(results["indoor"][lvl]["signal"], rate=sr_indoor))


print("=== OUTDOOR ORIGINAL ===")
display(Audio(y_outdoor, rate=sr_outdoor))


for lvl in levels:
    print(f"OUTDOOR - Wavelet sym8 level {lvl}")
    display(Audio(results["outdoor"][lvl]["signal"], rate=sr_outdoor))

import matplotlib.pyplot as plt
import librosa
import librosa.display

def residual_energy_ratio(original, denoised):
    """Rasio energi residual = ||y - y_dn||^2 / ||y||^2."""
    original = np.asarray(original)
    denoised = np.asarray(denoised)
    res = original - denoised
    return np.sum(res**2) / np.sum(original**2)
metrics = {
    "indoor": {},
    "outdoor": {}
}

for lvl in levels:
    y_dn_in  = results["indoor"][lvl]["signal"]
    y_dn_out = results["outdoor"][lvl]["signal"]

    rer_in  = residual_energy_ratio(y_indoor,  y_dn_in)
    rer_out = residual_energy_ratio(y_outdoor, y_dn_out)

    metrics["indoor"][lvl]  = {"rer": rer_in}
    metrics["outdoor"][lvl] = {"rer": rer_out}

print("=== METRIK RESIDUAL ENERGY RATIO (lebih kecil -> lebih banyak noise terbuang) ===")
for env in ["indoor", "outdoor"]:
    print(f"\n{env.upper()}:")
    for lvl in levels:
        print(f"  Level {lvl}: RER = {metrics[env][lvl]['rer']:.4f}")
def plot_spectrogram(y, sr, title):
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()
    plt.show()

# contoh: indoor, semua level
for lvl in levels:
    y_dn_in = results["indoor"][lvl]["signal"]
    plot_spectrogram(y_dn_in, sr_indoor, f"INDOOR - sym8 level {lvl} (spectrogram)")

# jika mau bandingkan dengan original:
plot_spectrogram(y_indoor, sr_indoor, "INDOOR - Original (spectrogram)")

for lvl in levels:
    y_dn_in = results["outdoor"][lvl]["signal"]
    plot_spectrogram(y_dn_in, sr_outdoor, f"outdoor - sym8 level {lvl} (spectrogram)")

# jika mau bandingkan dengan original:
plot_spectrogram(y_outdoor, sr_outdoor, "outdoor - Original (spectrogram)")
y_indoor_dn  = results["indoor"][4]["signal"]
y_outdoor_dn = results["outdoor"][4]["signal"]
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter, butter, filtfilt

# === HASIL DENOISING YANG SUDAH ADA ===
# # dari kode sebelumnya:
# # y_indoor_dn  = results["indoor"][4]["signal"]
# # sr_indoor    = sample rate indoor

# # ========= FUNGSI BANTU =========
def rms(signal):
    return np.sqrt(np.mean(signal**2))

def estimate_highfreq_noise(signal, sr, cutoff=2500):
    b, a = butter(4, cutoff/(sr/2), btype='high')
    noise = filtfilt(b, a, signal)
    return rms(noise)

def apply_fir_window(signal, sr, cutoff_hz, num_taps, window_type, mode="low"):
    nyq = sr / 2
    if mode == "low":
        taps = firwin(num_taps, cutoff_hz/nyq, window=window_type)
    elif mode == "high":
        taps = firwin(num_taps, cutoff_hz/nyq, window=window_type, pass_zero=False)
    else:
        raise ValueError("mode harus 'low' atau 'high'")
    filtered = lfilter(taps, 1.0, signal)
    return filtered, taps

# ========= PARAMETER =========
windows     = ["hamming", "hann", "blackman", "boxcar"]
cutoff_lp   = 2500   # low-pass
cutoff_hp   = 200    # high-pass
num_taps_lp = 301
num_taps_hp = 201

results_fir_indoor = {}

# ========= FILTERING PADA HASIL DENOISING =========
for w in windows:
    results_fir_indoor[w] = {}

    # LOW-PASS
    sig_lp, taps_lp = apply_fir_window(
        y_indoor_dn, sr_indoor, cutoff_lp, num_taps_lp, w, mode='low'
    )
    results_fir_indoor[w]["lp"] = {
        "signal": sig_lp,
        "taps":   taps_lp,
        "rms":    rms(sig_lp),
        "noise":  estimate_highfreq_noise(sig_lp, sr_indoor)
    }

    # HIGH-PASS
    sig_hp, taps_hp = apply_fir_window(
        y_indoor_dn, sr_indoor, cutoff_hp, num_taps_hp, w, mode='high'
    )
    results_fir_indoor[w]["hp"] = {
        "signal": sig_hp,
        "taps":   taps_hp,
        "rms":    rms(sig_hp),
        "noise":  estimate_highfreq_noise(sig_hp, sr_indoor)
    }

    # BAND-PASS = HP -> LP
    sig_bp_step1, _ = apply_fir_window(
        y_indoor_dn, sr_indoor, cutoff_hp, num_taps_hp, w, mode='high'
    )
    sig_bp_step2, _ = apply_fir_window(
        sig_bp_step1, sr_indoor, cutoff_lp, num_taps_lp, w, mode='low'
    )
    results_fir_indoor[w]["bp"] = {
        "signal": sig_bp_step2,
        "rms":    rms(sig_bp_step2),
        "noise":  estimate_highfreq_noise(sig_bp_step2, sr_indoor)
    }

# ========= CEK HASIL =========
print("\n=== INDOOR (HASIL DENOISING LEVEL 4 + FILTERING) ===")
for w in windows:
    lp = results_fir_indoor[w]["lp"]
    hp = results_fir_indoor[w]["hp"]
    bp = results_fir_indoor[w]["bp"]
    print(f"[{w}] LP  RMS={lp['rms']:.6f}  Noise>2500Hz={lp['noise']:.6f}")
    print(f" [{w}] HP  RMS={hp['rms']:.6f}  Noise>2500Hz={hp['noise']:.6f}")
    print(f"[{w}] BP  RMS={bp['rms']:.6f}  Noise>2500Hz={bp['noise']:.6f}")

import matplotlib.pyplot as plt

for w in windows:
    plt.figure(figsize=(14, 4))
    plt.title(f"INDOOR: Asli vs Denoise lvl 4 vs FIR BP ({w})")

    # Asli
    plt.plot(y_indoor, color="gray", alpha=0.4, label="Asli")

    # Hasil denoising level 4
    plt.plot(y_indoor_dn, color="blue", alpha=0.7, label="Denoise lvl 4")

    # Hasil denoise + band-pass FIR
    sig_bp = results_fir_indoor[w]["bp"]["signal"]
    plt.plot(sig_bp, color="red", alpha=0.9, label=f"Denoise+BP ({w})")

    plt.xlabel("Sample")
    plt.ylabel("Amplitudo")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter, butter, filtfilt

# === CONTOH: AMBIL HASIL DENOISING OUTDOOR LEVEL 4 ===
# pastikan 'results', 'sr_outdoor' sudah ada
# y_outdoor_dn = results["outdoor"][4]["signal"]

# ========= FUNGSI BANTU =========
def rms(signal):
    return np.sqrt(np.mean(signal**2))

def estimate_highfreq_noise(signal, sr, cutoff=2500):
    b, a = butter(4, cutoff/(sr/2), btype='high')
    noise = filtfilt(b, a, signal)
    return rms(noise)

def apply_fir_window(signal, sr, cutoff_hz, num_taps, window_type, mode="low"):
    nyq = sr / 2
    if mode == "low":
        taps = firwin(num_taps, cutoff_hz/nyq, window=window_type)
    elif mode == "high":
        taps = firwin(num_taps, cutoff_hz/nyq, window=window_type, pass_zero=False)
    else:
        raise ValueError("mode harus 'low' atau 'high'")
    filtered = lfilter(taps, 1.0, signal)
    return filtered, taps

# ========= PARAMETER =========
windows     = ["hamming", "hann", "blackman", "boxcar"]
cutoff_lp   = 2500   # low-pass
cutoff_hp   = 200    # high-pass
num_taps_lp = 301
num_taps_hp = 201

results_fir_outdoor = {}   # <-- ini yang kurang sebelumnya

# ========= FILTERING PADA HASIL DENOISING =========
for w in windows:
    results_fir_outdoor[w] = {}

    # LOW-PASS
    sig_lp, taps_lp = apply_fir_window(
        y_outdoor_dn, sr_outdoor, cutoff_lp, num_taps_lp, w, mode='low'
    )
    results_fir_outdoor[w]["lp"] = {
        "signal": sig_lp,
        "taps":   taps_lp,
        "rms":    rms(sig_lp),
        "noise":  estimate_highfreq_noise(sig_lp, sr_outdoor)
    }

    # HIGH-PASS
    sig_hp, taps_hp = apply_fir_window(
        y_outdoor_dn, sr_outdoor, cutoff_hp, num_taps_hp, w, mode='high'
    )
    results_fir_outdoor[w]["hp"] = {
        "signal": sig_hp,
        "taps":   taps_hp,
        "rms":    rms(sig_hp),
        "noise":  estimate_highfreq_noise(sig_hp, sr_outdoor)
    }

    # BAND-PASS = HP -> LP
    sig_bp_step1, _ = apply_fir_window(
        y_outdoor_dn, sr_outdoor, cutoff_hp, num_taps_hp, w, mode='high'
    )
    sig_bp_step2, _ = apply_fir_window(
        sig_bp_step1, sr_outdoor, cutoff_lp, num_taps_lp, w, mode='low'
    )
    results_fir_outdoor[w]["bp"] = {
        "signal": sig_bp_step2,
        "rms":    rms(sig_bp_step2),
        "noise":  estimate_highfreq_noise(sig_bp_step2, sr_outdoor)
    }

# ========= CEK HASIL =========
print("\n=== OUTDOOR (HASIL DENOISING LEVEL 4 + FILTERING) ===")
for w in windows:
    lp = results_fir_outdoor[w]["lp"]
    hp = results_fir_outdoor[w]["hp"]
    bp = results_fir_outdoor[w]["bp"]
    print(f"[{w}] LP  RMS={lp['rms']:.6f}  Noise>2500Hz={lp['noise']:.6f}")
    print(f"     HP  RMS={hp['rms']:.6f}  Noise>2500Hz={hp['noise']:.6f}")
    print(f"     BP  RMS={bp['rms']:.6f}  Noise>2500Hz={bp['noise']:.6f}")
import matplotlib.pyplot as plt

for w in windows:
    plt.figure(figsize=(14, 4))
    plt.title(f"OUTDOOR: Asli vs Denoise lvl 4 vs FIR BP ({w})")

    # Asli
    plt.plot(y_outdoor, color="gray", alpha=0.4, label="Asli")

    # Hasil denoising level 4
    plt.plot(y_outdoor_dn, color="blue", alpha=0.7, label="Denoise lvl 4")

    # Hasil denoise + band-pass FIR
    sig_bp = results_fir_outdoor[w]["bp"]["signal"]
    plt.plot(sig_bp, color="red", alpha=0.9, label=f"Denoise+BP ({w})")

    plt.xlabel("Sample")
    plt.ylabel("Amplitudo")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()
import numpy as np
from scipy.signal import butter, cheby1, cheby2, ellip, filtfilt


y_indoor_dn  = results["indoor"][4]["signal"]
y_outdoor_dn = results["outdoor"][4]["signal"]



# ============================================================
# 2. FUNGSI BANTU
# ============================================================
def rms(signal):
    return np.sqrt(np.mean(signal**2))

def estimate_highfreq_noise(signal, sr, cutoff=2500):
    b, a = butter(4, cutoff/(sr/2), btype='high')
    noise = filtfilt(b, a, signal)
    return rms(noise)

def apply_iir_filter(signal, b, a):
    return filtfilt(b, a, signal)   # zero‑phase

# ============================================================
# 3. PARAMETER IIR
# ================================================2500========
cutoff_lp = 2500
cutoff_hp = 200
order_lp  = 6
order_hp  = 4

filter_names = ["butterworth", "cheby1", "cheby2", "elliptic"]

# ============================================================
# 4. INDOOR: IIR LP / HP / BP SETELAH DENOISING
# ============================================================
iir_lp_indoor = {}
iir_hp_indoor = {}
iir_bp_indoor = {}

# LOW-PASS
b, a = butter(order_lp, cutoff_lp/(sr_indoor/2), btype='low')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_lp_indoor["butterworth"] = {"signal": sig, "rms": rms(sig),
                                "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = cheby1(order_lp, 0.5, cutoff_lp/(sr_indoor/2), btype='low')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_lp_indoor["cheby1"] = {"signal": sig, "rms": rms(sig),
                           "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = cheby2(order_lp, 40, cutoff_lp/(sr_indoor/2), btype='low')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_lp_indoor["cheby2"] = {"signal": sig, "rms": rms(sig),
                           "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = ellip(order_lp, 1, 60, cutoff_lp/(sr_indoor/2), btype='low')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_lp_indoor["elliptic"] = {"signal": sig, "rms": rms(sig),
                             "noise": estimate_highfreq_noise(sig, sr_indoor)}

print("INDOOR - LOW-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_lp_indoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise>2500Hz = {v['noise']:.6f}")

# HIGH-PASS
b, a = butter(order_hp, cutoff_hp/(sr_indoor/2), btype='high')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_hp_indoor["butterworth"] = {"signal": sig, "rms": rms(sig),
                                "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = cheby1(order_hp, 0.5, cutoff_hp/(sr_indoor/2), btype='high')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_hp_indoor["cheby1"] = {"signal": sig, "rms": rms(sig),
                           "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = cheby2(order_hp, 40, cutoff_hp/(sr_indoor/2), btype='high')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_hp_indoor["cheby2"] = {"signal": sig, "rms": rms(sig),
                           "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = ellip(order_hp, 1, 60, cutoff_hp/(sr_indoor/2), btype='high')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_hp_indoor["elliptic"] = {"signal": sig, "rms": rms(sig),
                             "noise": estimate_highfreq_noise(sig, sr_indoor)}

print("\nINDOOR - HIGH-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_hp_indoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise>2500Hz = {v['noise']:.6f}")

# BAND-PASS = HP -> LP
for name in filter_names:
    if name == "butterworth":
        b_hp, a_hp = butter(order_hp, cutoff_hp/(sr_indoor/2), btype='high')
        b_lp, a_lp = butter(order_lp, cutoff_lp/(sr_indoor/2), btype='low')
    elif name == "cheby1":
        b_hp, a_hp = cheby1(order_hp, 0.5, cutoff_hp/(sr_indoor/2), btype='high')
        b_lp, a_lp = cheby1(order_lp, 0.5, cutoff_lp/(sr_indoor/2), btype='low')
    elif name == "cheby2":
        b_hp, a_hp = cheby2(order_hp, 40, cutoff_hp/(sr_indoor/2), btype='high')
        b_lp, a_lp = cheby2(order_lp, 40, cutoff_lp/(sr_indoor/2), btype='low')
    elif name == "elliptic":
        b_hp, a_hp = ellip(order_hp, 1, 60, cutoff_hp/(sr_indoor/2), btype='high')
        b_lp, a_lp = ellip(order_lp, 1, 60, cutoff_lp/(sr_indoor/2), btype='low')

    sig_hp = apply_iir_filter(y_indoor_dn, b_hp, a_hp)
    sig_bp = apply_iir_filter(sig_hp, b_lp, a_lp)

    iir_bp_indoor[name] = {
        "signal": sig_bp,
        "rms": rms(sig_bp),
        "noise": estimate_highfreq_noise(sig_bp, sr_indoor)
    }

print("\nINDOOR - BAND-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_bp_indoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise = {v['noise']:.6f}")

# ============================================================
# 5. OUTDOOR: IIR LP / HP / BP SETELAH DENOISING
# ============================================================
iir_lp_outdoor = {}
iir_hp_outdoor = {}
iir_bp_outdoor = {}

# LOW-PASS
b, a = butter(order_lp, cutoff_lp/(sr_outdoor/2), btype='low')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_lp_outdoor["butterworth"] = {"signal": sig, "rms": rms(sig),
                                 "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = cheby1(order_lp, 0.5, cutoff_lp/(sr_outdoor/2), btype='low')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_lp_outdoor["cheby1"] = {"signal": sig, "rms": rms(sig),
                            "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = cheby2(order_lp, 40, cutoff_lp/(sr_outdoor/2), btype='low')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_lp_outdoor["cheby2"] = {"signal": sig, "rms": rms(sig),
                            "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = ellip(order_lp, 1, 60, cutoff_lp/(sr_outdoor/2), btype='low')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_lp_outdoor["elliptic"] = {"signal": sig, "rms": rms(sig),
                              "noise": estimate_highfreq_noise(sig, sr_outdoor)}

print("\nOUTDOOR - LOW-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_lp_outdoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise>2500Hz = {v['noise']:.6f}")

# HIGH-PASS
b, a = butter(order_hp, cutoff_hp/(sr_outdoor/2), btype='high')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_hp_outdoor["butterworth"] = {"signal": sig, "rms": rms(sig),
                                 "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = cheby1(order_hp, 0.5, cutoff_hp/(sr_outdoor/2), btype='high')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_hp_outdoor["cheby1"] = {"signal": sig, "rms": rms(sig),
                            "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = cheby2(order_hp, 40, cutoff_hp/(sr_outdoor/2), btype='high')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_hp_outdoor["cheby2"] = {"signal": sig, "rms": rms(sig),
                            "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = ellip(order_hp, 1, 60, cutoff_hp/(sr_outdoor/2), btype='high')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_hp_outdoor["elliptic"] = {"signal": sig, "rms": rms(sig),
                              "noise": estimate_highfreq_noise(sig, sr_outdoor)}

print("\nOUTDOOR - HIGH-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_hp_outdoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise>2500Hz = {v['noise']:.6f}")

# BAND-PASS = HP -> LP
for name in filter_names:
    if name == "butterworth":
        b_hp, a_hp = butter(order_hp, cutoff_hp/(sr_outdoor/2), btype='high')
        b_lp, a_lp = butter(order_lp, cutoff_lp/(sr_outdoor/2), btype='low')
    elif name == "cheby1":
        b_hp, a_hp = cheby1(order_hp, 0.5, cutoff_hp/(sr_outdoor/2), btype='high')
        b_lp, a_lp = cheby1(order_lp, 0.5, cutoff_lp/(sr_outdoor/2), btype='low')
    elif name == "cheby2":
        b_hp, a_hp = cheby2(order_hp, 40, cutoff_hp/(sr_outdoor/2), btype='high')
        b_lp, a_lp = cheby2(order_lp, 40, cutoff_lp/(sr_outdoor/2), btype='low')
    elif name == "elliptic":
        b_hp, a_hp = ellip(order_hp, 1, 60, cutoff_hp/(sr_outdoor/2), btype='high')
        b_lp, a_lp = ellip(order_lp, 1, 60, cutoff_lp/(sr_outdoor/2), btype='low')

    sig_hp = apply_iir_filter(y_outdoor_dn, b_hp, a_hp)
    sig_bp = apply_iir_filter(sig_hp, b_lp, a_lp)

    iir_bp_outdoor[name] = {
        "signal": sig_bp,
        "rms": rms(sig_bp),
        "noise": estimate_highfreq_noise(sig_bp, sr_outdoor)
    }

print("\nOUTDOOR - BAND-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_bp_outdoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise = {v['noise']:.6f}")
for name in ["butterworth", "cheby1", "cheby2", "elliptic"]:
    plt.figure(figsize=(14, 4))
    plt.title(f"INDOOR: Asli vs Denoise lvl 4 vs IIR BP ({name})")

    plt.plot(y_indoor,    color="gray", alpha=0.4, label="Asli")
    plt.plot(y_indoor_dn, color="blue", alpha=0.7, label="Denoise lvl 4")

    sig_bp = iir_bp_indoor[name]["signal"]
    plt.plot(sig_bp, color="red", alpha=0.9, label=f"Denoise+IIR BP ({name})")

    plt.xlabel("Sample")
    plt.ylabel("Amplitudo")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()
import matplotlib.pyplot as plt

for w in windows:
    plt.figure(figsize=(14, 4))
    plt.title(f"OUTDOOR: Asli vs Denoise lvl 4 vs FIR BP ({w})")

    # Asli
    plt.plot(y_outdoor, color="gray", alpha=0.4, label="Asli")

    # Hasil denoising level 4
    plt.plot(y_outdoor_dn, color="blue", alpha=0.7, label="Denoise lvl 4")

    # Hasil denoise + band-pass FIR
    sig_bp = results_fir_outdoor[w]["bp"]["signal"]
    plt.plot(sig_bp, color="red", alpha=0.9, label=f"Denoise+BP ({w})")

    plt.xlabel("Sample")
    plt.ylabel("Amplitudo")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()
import numpy as np
from scipy.signal import butter, cheby1, cheby2, ellip, filtfilt

# 1. HASIL DENOISING YANG DIPILIH (LEVEL 4)


y_indoor_dn  = results["indoor"][4]["signal"]
y_outdoor_dn = results["outdoor"][4]["signal"]


# 2. FUNGSI BANTU

def rms(signal):
    return np.sqrt(np.mean(signal**2))

def estimate_highfreq_noise(signal, sr, cutoff=2500):
    b, a = butter(4, cutoff/(sr/2), btype='high')
    noise = filtfilt(b, a, signal)
    return rms(noise)

def apply_iir_filter(signal, b, a):
    return filtfilt(b, a, signal)   # zero‑phase

# ============================================================
# 3. PARAMETER IIR
# ============================================================
cutoff_lp = 2500
cutoff_hp = 200
order_lp  = 6
order_hp  = 4

filter_names = ["butterworth", "cheby1", "cheby2", "elliptic"]

# ============================================================
# 4. INDOOR: IIR LP / HP / BP SETELAH DENOISING
# ============================================================
iir_lp_indoor = {}
iir_hp_indoor = {}
iir_bp_indoor = {}

# LOW-PASS
b, a = butter(order_lp, cutoff_lp/(sr_indoor/2), btype='low')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_lp_indoor["butterworth"] = {"signal": sig, "rms": rms(sig),
                                "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = cheby1(order_lp, 0.5, cutoff_lp/(sr_indoor/2), btype='low')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_lp_indoor["cheby1"] = {"signal": sig, "rms": rms(sig),
                           "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = cheby2(order_lp, 40, cutoff_lp/(sr_indoor/2), btype='low')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_lp_indoor["cheby2"] = {"signal": sig, "rms": rms(sig),
                           "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = ellip(order_lp, 1, 60, cutoff_lp/(sr_indoor/2), btype='low')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_lp_indoor["elliptic"] = {"signal": sig, "rms": rms(sig),
                             "noise": estimate_highfreq_noise(sig, sr_indoor)}

print("INDOOR - LOW-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_lp_indoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise>2500Hz = {v['noise']:.6f}")

# HIGH-PASS
b, a = butter(order_hp, cutoff_hp/(sr_indoor/2), btype='high')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_hp_indoor["butterworth"] = {"signal": sig, "rms": rms(sig),
                                "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = cheby1(order_hp, 0.5, cutoff_hp/(sr_indoor/2), btype='high')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_hp_indoor["cheby1"] = {"signal": sig, "rms": rms(sig),
                           "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = cheby2(order_hp, 40, cutoff_hp/(sr_indoor/2), btype='high')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_hp_indoor["cheby2"] = {"signal": sig, "rms": rms(sig),
                           "noise": estimate_highfreq_noise(sig, sr_indoor)}

b, a = ellip(order_hp, 1, 60, cutoff_hp/(sr_indoor/2), btype='high')
sig = apply_iir_filter(y_indoor_dn, b, a)
iir_hp_indoor["elliptic"] = {"signal": sig, "rms": rms(sig),
                             "noise": estimate_highfreq_noise(sig, sr_indoor)}

print("\nINDOOR - HIGH-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_hp_indoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise>2500Hz = {v['noise']:.6f}")

# BAND-PASS = HP -> LP
for name in filter_names:
    if name == "butterworth":
        b_hp, a_hp = butter(order_hp, cutoff_hp/(sr_indoor/2), btype='high')
        b_lp, a_lp = butter(order_lp, cutoff_lp/(sr_indoor/2), btype='low')
    elif name == "cheby1":
        b_hp, a_hp = cheby1(order_hp, 0.5, cutoff_hp/(sr_indoor/2), btype='high')
        b_lp, a_lp = cheby1(order_lp, 0.5, cutoff_lp/(sr_indoor/2), btype='low')
    elif name == "cheby2":
        b_hp, a_hp = cheby2(order_hp, 40, cutoff_hp/(sr_indoor/2), btype='high')
        b_lp, a_lp = cheby2(order_lp, 40, cutoff_lp/(sr_indoor/2), btype='low')
    elif name == "elliptic":
        b_hp, a_hp = ellip(order_hp, 1, 60, cutoff_hp/(sr_indoor/2), btype='high')
        b_lp, a_lp = ellip(order_lp, 1, 60, cutoff_lp/(sr_indoor/2), btype='low')

    sig_hp = apply_iir_filter(y_indoor_dn, b_hp, a_hp)
    sig_bp = apply_iir_filter(sig_hp, b_lp, a_lp)

    iir_bp_indoor[name] = {
        "signal": sig_bp,
        "rms": rms(sig_bp),
        "noise": estimate_highfreq_noise(sig_bp, sr_indoor)
    }

print("\nINDOOR - BAND-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_bp_indoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise = {v['noise']:.6f}")

# ============================================================
# 5. OUTDOOR: IIR LP / HP / BP SETELAH DENOISING
# ============================================================
iir_lp_outdoor = {}
iir_hp_outdoor = {}
iir_bp_outdoor = {}

# LOW-PASS
b, a = butter(order_lp, cutoff_lp/(sr_outdoor/2), btype='low')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_lp_outdoor["butterworth"] = {"signal": sig, "rms": rms(sig),
                                 "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = cheby1(order_lp, 0.5, cutoff_lp/(sr_outdoor/2), btype='low')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_lp_outdoor["cheby1"] = {"signal": sig, "rms": rms(sig),
                            "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = cheby2(order_lp, 40, cutoff_lp/(sr_outdoor/2), btype='low')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_lp_outdoor["cheby2"] = {"signal": sig, "rms": rms(sig),
                            "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = ellip(order_lp, 1, 60, cutoff_lp/(sr_outdoor/2), btype='low')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_lp_outdoor["elliptic"] = {"signal": sig, "rms": rms(sig),
                              "noise": estimate_highfreq_noise(sig, sr_outdoor)}

print("\nOUTDOOR - LOW-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_lp_outdoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise>2500Hz = {v['noise']:.6f}")

# HIGH-PASS
b, a = butter(order_hp, cutoff_hp/(sr_outdoor/2), btype='high')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_hp_outdoor["butterworth"] = {"signal": sig, "rms": rms(sig),
                                 "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = cheby1(order_hp, 0.5, cutoff_hp/(sr_outdoor/2), btype='high')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_hp_outdoor["cheby1"] = {"signal": sig, "rms": rms(sig),
                            "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = cheby2(order_hp, 40, cutoff_hp/(sr_outdoor/2), btype='high')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_hp_outdoor["cheby2"] = {"signal": sig, "rms": rms(sig),
                            "noise": estimate_highfreq_noise(sig, sr_outdoor)}

b, a = ellip(order_hp, 1, 60, cutoff_hp/(sr_outdoor/2), btype='high')
sig = apply_iir_filter(y_outdoor_dn, b, a)
iir_hp_outdoor["elliptic"] = {"signal": sig, "rms": rms(sig),
                              "noise": estimate_highfreq_noise(sig, sr_outdoor)}

print("\nOUTDOOR - HIGH-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_hp_outdoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise>2500Hz = {v['noise']:.6f}")

# BAND-PASS = HP -> LP
for name in filter_names:
    if name == "butterworth":
        b_hp, a_hp = butter(order_hp, cutoff_hp/(sr_outdoor/2), btype='high')
        b_lp, a_lp = butter(order_lp, cutoff_lp/(sr_outdoor/2), btype='low')
    elif name == "cheby1":
        b_hp, a_hp = cheby1(order_hp, 0.5, cutoff_hp/(sr_outdoor/2), btype='high')
        b_lp, a_lp = cheby1(order_lp, 0.5, cutoff_lp/(sr_outdoor/2), btype='low')
    elif name == "cheby2":
        b_hp, a_hp = cheby2(order_hp, 40, cutoff_hp/(sr_outdoor/2), btype='high')
        b_lp, a_lp = cheby2(order_lp, 40, cutoff_lp/(sr_outdoor/2), btype='low')
    elif name == "elliptic":
        b_hp, a_hp = ellip(order_hp, 1, 60, cutoff_hp/(sr_outdoor/2), btype='high')
        b_lp, a_lp = ellip(order_lp, 1, 60, cutoff_lp/(sr_outdoor/2), btype='low')

    sig_hp = apply_iir_filter(y_outdoor_dn, b_hp, a_hp)
    sig_bp = apply_iir_filter(sig_hp, b_lp, a_lp)

    iir_bp_outdoor[name] = {
        "signal": sig_bp,
        "rms": rms(sig_bp),
        "noise": estimate_highfreq_noise(sig_bp, sr_outdoor)
    }

print("\nOUTDOOR - BAND-PASS IIR (setelah denoise lvl 4):")
for name, v in iir_bp_outdoor.items():
    print(f"- {name:10} | RMS = {v['rms']:.6f} | Noise = {v['noise']:.6f}")
for name in ["butterworth", "cheby1", "cheby2", "elliptic"]:
    plt.figure(figsize=(14, 4))
    plt.title(f"INDOOR: Asli vs Denoise lvl 4 dan IIR BP ({name})")

    plt.plot(y_indoor,    color="gray", alpha=0.4, label="Asli")
    plt.plot(y_indoor_dn, color="blue", alpha=0.7, label="Denoise lvl 4")

    sig_bp = iir_bp_indoor[name]["signal"]
    plt.plot(sig_bp, color="red", alpha=0.9, label=f"Denoise+IIR BP ({name})")

    plt.xlabel("Sample")
    plt.ylabel("Amplitudo")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()
for name in ["butterworth", "cheby1", "cheby2", "elliptic"]:
    plt.figure(figsize=(14, 4))
    plt.title(f"OUTDOOR: Asli vs Denoise lvl 4 vs IIR BP ({name})")

    plt.plot(y_outdoor,    color="gray", alpha=0.4, label="Asli")
    plt.plot(y_outdoor_dn, color="blue", alpha=0.7, label="Denoise lvl 4")

    sig_bp = iir_bp_outdoor[name]["signal"]
    plt.plot(sig_bp, color="red", alpha=0.9, label=f"Denoise+IIR BP ({name})")

    plt.xlabel("Sample")
    plt.ylabel("Amplitudo")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()
from IPython.display import Audio

print("Memainkan audio asli:")
display(Audio(data=y_outdoor, rate=sr_outdoor))
from IPython.display import Audio

# The y_indoor_dn used to generate results_fir_indoor is from wavelet level 4 (from cell 6dUKjXWyF12L)
fixed_level = 4

for w_type, filter_type_dict in results_fir_indoor.items():
   
    # Access the band-pass results for the current window type
    band_pass_signal = filter_type_dict["bp"]["signal"]

    print(f"\nMemainkan audio hasil filter FIR (Level {fixed_level}, Window: {w_type}, Filter Type: Band-Pass):")
    display(Audio(data=band_pass_signal, rate=sr_indoor))
from IPython.display import Audio

# The y_indoor_dn used to generate results_fir_indoor is from wavelet level 4 (from cell 6dUKjXWyF12L)
fixed_level = 4

for w_type, filter_type_dict in results_fir_outdoor.items():

    # Access the band-pass results for the current window type
    band_pass_signal = filter_type_dict["bp"]["signal"]

    print(f"\nMemainkan audio hasil filter FIR (Level {fixed_level}, Window: {w_type}, Filter Type: Band-Pass):")
    display(Audio(data=band_pass_signal, rate=sr_outdoor))
from IPython.display import Audio, display

# Assuming iir_bp_indoor and sr_indoor are available from previous execution

for name, data in iir_bp_indoor.items():
    print(f"\nMemainkan audio hasil filter IIR (Indoor, Filter: {name}, Type: Band-Pass):")
    display(Audio(data=data["signal"], rate=sr_indoor))
from IPython.display import Audio, display

# Assuming iir_bp_outdoor and sr_outdoor are available from previous execution

for name, data in iir_bp_outdoor.items():
    print(f"\nMemainkan audio hasil filter IIR (Outdoor, Filter: {name}, Type: Band-Pass):")
    display(Audio(data=data["signal"], rate=sr_outdoor))
