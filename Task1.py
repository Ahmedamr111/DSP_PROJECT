# full_gui_with_tasks_with_dft.py
import os
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import messagebox, filedialog, simpledialog

from task4 import convolution
from task5 import DFT, IDFT

# ---------------------- FIR Filter Functions (Task 7) ----------------------
def perform_fast_conv(sig_vals, filt_vals):
    len_sig = len(sig_vals)
    len_filt = len(filt_vals)
    total_len = len_sig + len_filt - 1
    sig_padded = np.pad(sig_vals, (0, total_len - len_sig), 'constant')
    filt_padded = np.pad(filt_vals, (0, total_len - len_filt), 'constant')
    sig_freq = DFT(sig_padded)
    filt_freq = DFT(filt_padded)
    prod_freq = sig_freq * filt_freq
    time_domain = IDFT(prod_freq)
    return np.real(time_domain).tolist()

def select_window_type(attenuation):
    if attenuation <= 21:
        return "Rectangular"
    elif attenuation <= 44:
        return "Hanning"
    elif attenuation <= 53:
        return "Hamming"
    else:
        return "Blackman"

def calculate_filter_order(win_type, trans_band, samp_freq):
    norm_trans = trans_band / samp_freq
    if win_type == "Rectangular":
        order = 0.9 / norm_trans
    elif win_type == "Hanning":
        order = 3.1 / norm_trans
    elif win_type == "Hamming":
        order = 3.3 / norm_trans
    elif win_type == "Blackman":
        order = 5.5 / norm_trans
    order = math.ceil(order)
    if order % 2 == 0:
        order = order + 1
    return order

def compute_normalized_cutoffs(filt_type, samp_freq, trans_band, cutoff1_ideal, cutoff2_ideal=0):
    norm_cutoff1 = 0
    norm_cutoff2 = 0
    if filt_type == "Low pass":
        norm_cutoff1 = (cutoff1_ideal + (trans_band / 2)) / samp_freq
    if filt_type == "High pass":
        norm_cutoff1 = (cutoff1_ideal - (trans_band / 2)) / samp_freq
    if filt_type == "Band pass":
        norm_cutoff1 = (cutoff1_ideal - (trans_band / 2)) / samp_freq
        norm_cutoff2 = (cutoff2_ideal + (trans_band / 2)) / samp_freq
    if filt_type == "Band stop":
        norm_cutoff1 = (cutoff1_ideal + (trans_band / 2)) / samp_freq
        norm_cutoff2 = (cutoff2_ideal - (trans_band / 2)) / samp_freq
    return norm_cutoff1, norm_cutoff2

def generate_filter_coeffs(filt_type, order, norm_cutoff1, norm_cutoff2):
    half_order = math.floor(order / 2)
    pi_val = np.pi
    coeffs = []
    if filt_type == "Low pass":
        coeffs.append(2 * norm_cutoff1)
        for idx in range(1, half_order + 1):
            val = (2 * norm_cutoff1 * math.sin(idx * 2 * pi_val * norm_cutoff1)) / (idx * 2 * pi_val * norm_cutoff1)
            coeffs.append(val)
    elif filt_type == "High pass":
        coeffs.append(1 - (2 * norm_cutoff1))
        for idx in range(1, half_order + 1):
            val = (-2 * norm_cutoff1 * math.sin(idx * 2 * pi_val * norm_cutoff1)) / (idx * 2 * pi_val * norm_cutoff1)
            coeffs.append(val)
    elif filt_type == "Band pass":
        coeffs.append(2 * (norm_cutoff2 - norm_cutoff1))
        for idx in range(1, half_order + 1):
            val = ((2 * norm_cutoff2 * math.sin(idx * 2 * pi_val * norm_cutoff2)) / (idx * 2 * pi_val * norm_cutoff2)) - ((2 * norm_cutoff1 * math.sin(idx * 2 * pi_val * norm_cutoff1)) / (idx * 2 * pi_val * norm_cutoff1))
            coeffs.append(val)
    elif filt_type == "Band stop":
        coeffs.append(1 - 2 * (norm_cutoff2 - norm_cutoff1))
        for idx in range(1, half_order + 1):
            val = ((2 * norm_cutoff1 * math.sin(idx * 2 * pi_val * norm_cutoff1)) / (idx * 2 * pi_val * norm_cutoff1)) - ((2 * norm_cutoff2 * math.sin(idx * 2 * pi_val * norm_cutoff2)) / (idx * 2 * pi_val * norm_cutoff2))
            coeffs.append(val)
    return coeffs

def generate_window_coeffs(win_type, order):
    half_order = math.floor(order / 2)
    pi_val = np.pi
    coeffs = []
    if win_type == "Rectangular":
        for idx in range(0, half_order + 1):
            coeffs.append(1)
    elif win_type == "Hanning":
        for idx in range(0, half_order + 1):
            val = 0.5 + (0.5 * math.cos((2 * pi_val * idx) / order))
            coeffs.append(val)
    elif win_type == "Hamming":
        for idx in range(0, half_order + 1):
            val = 0.54 + (0.46 * math.cos((2 * pi_val * idx) / order))
            coeffs.append(val)
    elif win_type == "Blackman":
        for idx in range(0, half_order + 1):
            val = 0.42 + (0.5 * math.cos((2 * pi_val * idx) / (order - 1))) + (0.08 * math.cos((4 * pi_val * idx) / (order - 1)))
            coeffs.append(val)
    return coeffs

def design_fir_filter(filt_type, win_type, order, norm_cutoff1, norm_cutoff2=0):
    half_order = math.floor(order / 2)
    filt_coeffs = generate_filter_coeffs(filt_type, order, norm_cutoff1, norm_cutoff2)
    win_coeffs = generate_window_coeffs(win_type, order)
    designed_coeffs = (np.array(filt_coeffs) * np.array(win_coeffs)).tolist()
    inds = []
    vals = []
    coeff_dict = {}
    for idx in range(-half_order, half_order + 1):
        coeff_dict[idx] = designed_coeffs[abs(idx)]
    inds = list(coeff_dict.keys())
    vals = list(coeff_dict.values())
    return inds, vals

def load_signal_data_fir(file_path):
    """Load signal data for FIR filter (different format from read_signal_from_file)"""
    inds = []
    vals = []
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
            content = file.readlines()[3:]
        for entry in content:
            segments = entry.strip().split()
            if len(segments) >= 2:
                inds.append(int(segments[0]))
                vals.append(float(segments[1]))
    except:
        pass
    return inds, vals

def validate_fir_signals(ref_file, user_inds, user_vals):
    ref_inds = []
    ref_vals = []
    try:
        with open(ref_file, 'r') as file:
            for _ in range(4):
                file.readline()
            for line in file:
                cleaned = line.strip()
                if len(cleaned.split(' ')) == 2:
                    segments = cleaned.split(' ')
                    idx_val = int(segments[0])
                    amp_val = float(segments[1])
                    ref_inds.append(idx_val)
                    ref_vals.append(amp_val)
                else:
                    break
    except:
        return False
    if (len(ref_vals) != len(user_vals)) or (len(ref_inds) != len(user_inds)):
        return False
    for pos in range(len(user_inds)):
        if user_inds[pos] != ref_inds[pos]:
            return False
    for pos in range(len(ref_vals)):
        if abs(user_vals[pos] - ref_vals[pos]) >= 0.01:
            return False
    return True

# ---------------------- File I/O helpers ----------------------
def read_single_column_signal(filename):
    """
    Read a signal file that contains only values (one per line, no headers or indices).
    Returns (indices_list, values_list) where indices are 0..N-1
    """
    indices = []
    values = []
    if not os.path.exists(filename):
        return indices, values
    try:
        with open(filename, "r") as f:
            lines = f.readlines()
        for i, line in enumerate(lines):
            line = line.strip()
            if line:  # Skip empty lines
                try:
                    val = float(line)
                    indices.append(i)
                    values.append(val)
                except:
                    continue
        # Re-index from 0 to N-1
        indices = list(range(len(values)))
    except:
        pass
    return indices, values

def read_signal_from_file(filename):
    """
    Read the project's simple format:
    skip first two header lines, next line N, then N lines of "index value"
    Returns (indices_list, values_list)
    
    Falls back to single-column format (values only) if standard format fails.
    """
    indices = []
    values = []
    if not os.path.exists(filename):
        return indices, values
    with open(filename, "r") as f:
        lines = f.readlines()
    if len(lines) < 3:
        # Try single-column format for short files
        return read_single_column_signal(filename)
    
    # Try standard format first
    try:
        header_lines = lines[:2]
        data_lines = lines[2:]
        N = int(data_lines[0].strip())
        for line in data_lines[1:1+N]:
            parts = line.strip().split()
            if len(parts) >= 2:
                idx = int(parts[0])
                val = float(parts[1])
                indices.append(idx)
                values.append(val)
        if values:  # Standard format worked
            return indices, values
    except Exception:
        pass
    
    # Fallback: try single-column format (values only, one per line)
    return read_single_column_signal(filename)

def read_amp_phase_file(filename):
    """
    Read file that contains amplitude and phase per sample.
    Format expected: skip first two header lines, then N, then N lines of "amp phase"
    Returns (amps_list, phases_list)
    """
    amps = []
    phases = []
    if not os.path.exists(filename):
        return amps, phases
    with open(filename, "r") as f:
        lines = f.readlines()
    if len(lines) < 3:
        return [], []
    lines = lines[2:]
    try:
        N = int(lines[0].strip())
    except Exception:
        return [], []
    for line in lines[1:1+N]:
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                # Handle 'f' suffix if present (e.g., "20.905f")
                a_str = parts[0].replace('f', '')
                p_str = parts[1].replace('f', '')
                a = float(a_str)
                p = float(p_str)
                amps.append(a)
                phases.append(p)
            except:
                continue
    return amps, phases

def format_val_for_output(v, decimals=12):
    """Format numeric value for writing: integer if very close, else trimmed decimals."""
    if abs(v - round(v)) < 1e-12:
        return str(int(round(v)))
    s = f"{v:.{decimals}f}"
    s = s.rstrip('0').rstrip('.')
    return s if s != "" else "0"

def write_simple_output_file(filename, indices, values, decimals=12):
    """Write file in expected format with header lines."""
    with open(filename, "w") as f:
        f.write("0\n0\n")
        f.write(str(len(indices)) + "\n")
        for i, v in zip(indices, values):
            f.write(f"{i} {format_val_for_output(v, decimals)}\n")

def format_val_with_f(v, decimals=12):
    """Format numeric value: integer if close, else trimmed decimals with 'f' suffix."""
    if abs(v - round(v)) < 1e-12:
        return str(int(round(v)))
    s = f"{v:.{decimals}f}"
    s = s.rstrip('0').rstrip('.')
    return s + "f" if s != "" else "0"

def write_amp_phase_file(filename, amps, phases, decimals=12):
    """
    Write amplitude-phase pair per line with header format.
    """
    with open(filename, "w") as f:
        f.write("0\n")
        f.write("1\n")
        f.write(str(len(amps)) + "\n")
        for a, p in zip(amps, phases):
            f.write(f"{format_val_with_f(a, decimals)} {format_val_with_f(p, decimals)}\n")


# ---------------------- Signal processing ----------------------
def moving_average_indices_values(indices, values, window):
    if window <= 0:
        raise ValueError("Window must be >=1")
    out_vals = []
    for n in range(len(values)):
        start = max(0, n - window + 1)
        window_vals = values[start:n+1]
        avg = sum(window_vals) / len(window_vals)
        out_vals.append(avg)
    return indices.copy(), out_vals

def first_derivative_indices_values(indices, values):
    out = []
    for i in range(len(values)):
        if i == 0:
            out.append(0.0)
        else:
            out.append(values[i] - values[i-1])
    return indices.copy(), out

def second_derivative_indices_values(indices, values):
    """
    Backward second difference:
      y[0] = 0
      y[1] = 0
      y[n] = x[n] - 2*x[n-1] + x[n-2]  for n >= 2
    """
    N = len(values)
    out = []
    for n in range(N):
        if n < 2:
            out.append(0.0)
        else:
            out.append(values[n] - 2*values[n-1] + values[n-2])
    return indices.copy(), out

def convolve_arbitrary_index_sequences(i1, v1, i2, v2):
    res = {}
    for a_idx, a_val in zip(i1, v1):
        for b_idx, b_val in zip(i2, v2):
            n = a_idx + b_idx
            res[n] = res.get(n, 0.0) + a_val * b_val
    res_indices = sorted(res.keys())
    res_values = [res[k] for k in res_indices]
    return res_indices, res_values

# ---------------------- Trimming helper (Option B) ----------------------
def trim_leading_trailing_zeros(vals, eps=1e-9):
    """
    Trim leading/trailing values that are nearly zero.
    If all values are zero, return a single zero [0.0].
    """
    N = len(vals)
    if N == 0:
        return [0.0]
    start = 0
    while start < N and abs(vals[start]) <= eps:
        start += 1
    end = N - 1
    while end >= 0 and abs(vals[end]) <= eps:
        end -= 1
    if start > end:
        return [0.0]
    return vals[start:end+1]

# ---------------------- DFT / IDFT Utilities ----------------------
def compute_dft_from_time(values):
    """
    Compute DFT (complex) using manual summation formula.
    X[k] = sum_{n=0}^{N-1} x[n] * exp(-j * 2*pi * k * n / N)
    Return amps (magnitudes) and phases (radians, in [-pi,pi]).
    """
    x = np.array(values, dtype=float)
    N = len(x)
    X = np.zeros(N, dtype=complex)
    
    for k in range(N):
        sum_val = 0.0 + 0.0j
        for n in range(N):
            angle = -2 * np.pi * k * n / N
            sum_val += x[n] * (np.cos(angle) + 1j * np.sin(angle))
        X[k] = sum_val
        
    amps = np.abs(X)
    phases = np.angle(X)  # between -pi and pi
    return amps.tolist(), phases.tolist()

def compute_idft_from_amp_phase(amps, phases):
    """
    Build complex spectrum from amp and phase, then inverse DFT to get time signal (real).
    x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(j * 2*pi * k * n / N)
    """
    amps = np.array(amps, dtype=float)
    phases = np.array(phases, dtype=float)
    N = len(amps)
    
    # Reconstruct X[k]
    X = amps * (np.cos(phases) + 1j * np.sin(phases))
    
    x_rec = np.zeros(N, dtype=float)
    
    for n in range(N):
        sum_val = 0.0 + 0.0j
        for k in range(N):
            angle = 2 * np.pi * k * n / N
            sum_val += X[k] * (np.cos(angle) + 1j * np.sin(angle))
        x_rec[n] = sum_val.real / N
        
    return x_rec.tolist()

# ---------------------- Compare helpers ----------------------
# ---------------------- Compare helpers ----------------------
def SignalSamplesAreEqual(expected_indices, expected_samples, your_indices, your_samples):
    if len(expected_samples) != len(your_samples) or len(expected_indices) != len(your_indices):
        return False
    for i in range(len(your_indices)):
        if your_indices[i] != expected_indices[i]:
            return False
    for i in range(len(expected_samples)):
        if abs(your_samples[i] - expected_samples[i]) > 0.01: # Tolerance 0.01 as per other test files
            return False
    return True

def compare_dft_files():
    fn1 = filedialog.askopenfilename(title="Select first amp-phase file (reference)", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn1: return
    fn2 = filedialog.askopenfilename(title="Select second amp-phase file (to compare)", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn2: return
    
    a1, p1 = read_amp_phase_file(fn1)
    a2, p2 = read_amp_phase_file(fn2)
    
    if not a1 or not a2:
        messagebox.showwarning("File Error", "One of the files is missing or malformed"); return
        
    # Assume indices are 0..N-1
    indices = list(range(len(a1)))
    
    # Compare Amplitudes
    ok_amp = SignalSamplesAreEqual(indices, a1, indices, a2)
    
    # Compare Phases
    ok_ph = SignalSamplesAreEqual(indices, p1, indices, p2)
    
    msg = f"Amplitude match: {'YES' if ok_amp else 'NO'}\nPhase match: {'YES' if ok_ph else 'NO'}"
    if ok_amp and ok_ph:
        msg += "\n\nTest Passed!"
    else:
        msg += "\n\nTest Failed!"
        
    messagebox.showinfo("Compare Result", msg)

# ---------------------- MovingAvg helpers ----------------------
def movingavg_trim_and_reindex(indices, values, M):
    _, full_vals = moving_average_indices_values(indices, values, M)
    trimmed = full_vals[M-1:]
    if len(trimmed) == 0:
        return [], []
    new_indices = list(range(len(trimmed)))
    return new_indices, trimmed

def write_movingavg_out_file(input_file="MovingAvg_input.txt", output_file="MovingAvg_out1.txt", M=3, decimals=12):
    i_vals, v_vals = read_signal_from_file(input_file)
    if not i_vals:
        raise FileNotFoundError(f"{input_file} not found or empty")
    new_i, new_v = movingavg_trim_and_reindex(i_vals, v_vals, M)
    write_simple_output = write_simple_output_file
    write_simple_output(output_file, new_i, new_v, decimals)
    return new_i, new_v

def write_trimmed_derivative_outputs(input_file="Derivative_input.txt", out1="1st_derivative_out.txt", out2="2nd_derivative_out.txt", decimals=12):
    i_vals, v_vals = read_signal_from_file(input_file)
    if not i_vals:
        raise FileNotFoundError(f"{input_file} not found or empty")
    _, fv = first_derivative_indices_values(i_vals, v_vals)
    _, sv = second_derivative_indices_values(i_vals, v_vals)
    
    # Lab 3 requirement: Drop the first sample for 1st derivative, first 2 for 2nd derivative
    # instead of trimming zeros based on value.
    if len(fv) > 1:
        fv_trim = fv[1:]
    else:
        fv_trim = []
        
    if len(sv) > 2:
        sv_trim = sv[2:]
    else:
        sv_trim = []
        
    write_simple_output_file(out1, list(range(len(fv_trim))), fv_trim, decimals)
    write_simple_output_file(out2, list(range(len(sv_trim))), sv_trim, decimals)
    return list(range(len(fv_trim))), fv_trim, list(range(len(sv_trim))), sv_trim

# ---------------------- GUI and plotting ----------------------
t, signal = read_signal_from_file("Signal1.txt")
if not t:
    t, signal = [0], [0.0]

root = tk.Tk()
root.title("DSP Signal Processing Suite")
root.geometry("1200x900")

# ---------------------- Modern Styling ----------------------
# Color scheme
BG_COLOR = "#1e2330"          # Dark blue-gray background
FRAME_BG = "#2a3142"          # Slightly lighter frame background
ACCENT_COLOR = "#4a9eff"      # Bright blue accent
ACCENT_HOVER = "#6ab4ff"      # Lighter blue for hover
TEXT_COLOR = "#ffffff"        # White text
SECONDARY_TEXT = "#a8b4c4"    # Gray text
BUTTON_BG = "#3d4659"         # Button background
ENTRY_BG = "#3d4659"          # Entry background
SUCCESS_COLOR = "#4ade80"     # Green for success
WARNING_COLOR = "#f59e0b"     # Orange for warning

# Configure root window
root.configure(bg=BG_COLOR)

# Configure ttk styles
from tkinter import ttk
style = ttk.Style()
style.theme_use('clam')

# Configure button style
style.configure('TButton',
    background=BUTTON_BG,
    foreground=TEXT_COLOR,
    font=('Segoe UI', 9, 'bold'),
    borderwidth=0,
    focuscolor='none',
    padding=(10, 5))
style.map('TButton',
    background=[('active', ACCENT_COLOR), ('pressed', ACCENT_HOVER)],
    foreground=[('active', TEXT_COLOR)])

# Accent button style
style.configure('Accent.TButton',
    background=ACCENT_COLOR,
    foreground=TEXT_COLOR,
    font=('Segoe UI', 9, 'bold'),
    borderwidth=0,
    padding=(12, 6))
style.map('Accent.TButton',
    background=[('active', ACCENT_HOVER), ('pressed', '#3d8eef')])

# Configure label style
style.configure('TLabel',
    background=FRAME_BG,
    foreground=TEXT_COLOR,
    font=('Segoe UI', 9))

style.configure('Header.TLabel',
    background=FRAME_BG,
    foreground=ACCENT_COLOR,
    font=('Segoe UI', 10, 'bold'))

# Configure frame style
style.configure('TFrame', background=FRAME_BG)
style.configure('Card.TFrame', background=FRAME_BG)

# Configure labelframe style
style.configure('TLabelframe', background=FRAME_BG, foreground=TEXT_COLOR)
style.configure('TLabelframe.Label', 
    background=FRAME_BG, 
    foreground=ACCENT_COLOR,
    font=('Segoe UI', 10, 'bold'))

# Configure entry style
style.configure('TEntry',
    fieldbackground=ENTRY_BG,
    foreground=TEXT_COLOR,
    insertcolor=TEXT_COLOR,
    borderwidth=1,
    relief='flat')

# Configure checkbutton
style.configure('TCheckbutton',
    background=FRAME_BG,
    foreground=TEXT_COLOR,
    font=('Segoe UI', 9))
style.map('TCheckbutton',
    background=[('active', FRAME_BG)])

# Configure radiobutton
style.configure('TRadiobutton',
    background=FRAME_BG,
    foreground=TEXT_COLOR,
    font=('Segoe UI', 9))
style.map('TRadiobutton',
    background=[('active', FRAME_BG)])

# Custom styled entry that works with tk
def create_styled_entry(parent, width=8, **kwargs):
    entry = tk.Entry(parent, width=width, 
                     bg=ENTRY_BG, fg=TEXT_COLOR, 
                     insertbackground=TEXT_COLOR,
                     font=('Segoe UI', 9),
                     relief='flat', bd=2,
                     highlightthickness=1,
                     highlightcolor=ACCENT_COLOR,
                     highlightbackground=BUTTON_BG,
                     **kwargs)
    return entry

# Custom styled button using tk (for consistent hover effects)
def create_styled_button(parent, text, command, accent=False, **kwargs):
    bg = ACCENT_COLOR if accent else BUTTON_BG
    hover_bg = ACCENT_HOVER if accent else ACCENT_COLOR
    btn = tk.Button(parent, text=text, command=command,
                    bg=bg, fg=TEXT_COLOR,
                    font=('Segoe UI', 9, 'bold'),
                    relief='flat', bd=0,
                    padx=12, pady=5,
                    cursor='hand2',
                    activebackground=hover_bg,
                    activeforeground=TEXT_COLOR,
                    **kwargs)
    # Hover effects
    btn.bind('<Enter>', lambda e: btn.configure(bg=hover_bg))
    btn.bind('<Leave>', lambda e: btn.configure(bg=bg))
    return btn

# Custom styled label
def create_styled_label(parent, text, header=False, **kwargs):
    font = ('Segoe UI', 10, 'bold') if header else ('Segoe UI', 9)
    fg = ACCENT_COLOR if header else TEXT_COLOR
    label = tk.Label(parent, text=text, bg=FRAME_BG, fg=fg, font=font, **kwargs)
    return label

# Custom styled frame
def create_styled_frame(parent, **kwargs):
    frame = tk.Frame(parent, bg=FRAME_BG, **kwargs)
    return frame

# Custom styled labelframe
def create_styled_labelframe(parent, text, **kwargs):
    lf = tk.LabelFrame(parent, text=text, 
                       bg=FRAME_BG, fg=ACCENT_COLOR,
                       font=('Segoe UI', 10, 'bold'),
                       bd=1, relief='solid',
                       highlightbackground=BUTTON_BG,
                       **kwargs)
    return lf

# ---------------------- Main container ----------------------
main_container = tk.Frame(root, bg=BG_COLOR)
main_container.pack(fill='both', expand=True, padx=10, pady=10)

# Title bar
title_frame = tk.Frame(main_container, bg=BG_COLOR)
title_frame.pack(fill='x', pady=(0, 10))
title_label = tk.Label(title_frame, text="🎵 DSP Signal Processing Suite", 
                       bg=BG_COLOR, fg=TEXT_COLOR,
                       font=('Segoe UI', 16, 'bold'))
title_label.pack(side='left')

# Plot styling
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(10, 4), facecolor=BG_COLOR)
ax.set_facecolor(FRAME_BG)
ax.plot(t, signal, marker='o', color=ACCENT_COLOR, linewidth=1.5, markersize=4)
ax.set_title("Original Signal (Signal1.txt)", color=TEXT_COLOR, fontsize=11)
ax.set_xlabel("Time (s)", color=SECONDARY_TEXT)
ax.set_ylabel("Amplitude", color=SECONDARY_TEXT)
ax.tick_params(colors=SECONDARY_TEXT)
ax.grid(True, alpha=0.3, color=BUTTON_BG)
for spine in ax.spines.values():
    spine.set_color(BUTTON_BG)

# Canvas for plot
canvas_frame = tk.Frame(main_container, bg=FRAME_BG, bd=1, relief='solid')
canvas_frame.pack(fill='x', pady=(0, 10))
canvas = FigureCanvasTkAgg(fig, master=canvas_frame)
canvas.draw()
canvas.get_tk_widget().pack(padx=5, pady=5)

# Scrollable frame for controls
controls_canvas = tk.Canvas(main_container, bg=BG_COLOR, highlightthickness=0)
scrollbar = tk.Scrollbar(main_container, orient="vertical", command=controls_canvas.yview)
scrollable_frame = tk.Frame(controls_canvas, bg=BG_COLOR)

scrollable_frame.bind(
    "<Configure>",
    lambda e: controls_canvas.configure(scrollregion=controls_canvas.bbox("all"))
)

controls_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
controls_canvas.configure(yscrollcommand=scrollbar.set)

# Mouse wheel scrolling
def on_mousewheel(event):
    controls_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
controls_canvas.bind_all("<MouseWheel>", on_mousewheel)

controls_canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# ---------- top controls ----------
top_frame = create_styled_labelframe(scrollable_frame, text="Basic Operations")
top_frame.pack(pady=6, fill='x', padx=5)

# Amplify
entry_amp = create_styled_entry(top_frame, width=8)
entry_amp.insert(0, "1")
entry_amp.pack(side='left', padx=6)
def amplify_signal():
    try:
        factor = float(entry_amp.get())
    except:
        messagebox.showwarning("Input Error", "Amplify factor must be a number"); return
    t1, s1 = read_signal_from_file("Signal1.txt")
    if not t1:
        messagebox.showwarning("File Error", "Signal1.txt not found or empty"); return
    arr = np.array(s1) * factor
    ax.clear(); ax.plot(t1, arr, marker='o'); ax.set_title("Amplified Signal"); ax.grid(True); canvas.draw()
create_styled_button(top_frame, text="Amplify", command=amplify_signal).pack(side='left', padx=6)

# Add / subtract
def add_signals():
    t1, s1 = read_signal_from_file("Signal1.txt")
    t2, s2 = read_signal_from_file("Signal 2.txt")
    if not t1 and not t2:
        messagebox.showwarning("File Error", "Signal files missing"); return
    all_idx = sorted(set(t1) | set(t2))
    d1 = dict(zip(t1, s1)); d2 = dict(zip(t2, s2))
    summed = [d1.get(i, 0.0) + d2.get(i, 0.0) for i in all_idx]
    ax.clear(); ax.plot(all_idx, summed, marker='o'); ax.set_title("Added Signals"); ax.grid(True); canvas.draw()
create_styled_button(top_frame, text="Add", command=add_signals).pack(side='left', padx=6)

def subtract_signals():
    t1, s1 = read_signal_from_file("Signal1.txt")
    t2, s2 = read_signal_from_file("Signal 2.txt")
    if not t1 and not t2:
        messagebox.showwarning("File Error", "Signal files missing"); return
    all_idx = sorted(set(t1) | set(t2))
    d1 = dict(zip(t1, s1)); d2 = dict(zip(t2, s2))
    sub = [d1.get(i,0.0) - d2.get(i,0.0) for i in all_idx]
    ax.clear(); ax.plot(all_idx, sub, marker='o'); ax.set_title("Subtracted Signals (1 - 2)"); ax.grid(True); canvas.draw()
create_styled_button(top_frame, text="Subtract", command=subtract_signals).pack(side='left', padx=6)

# Delay Right
entry_shift = create_styled_entry(top_frame, width=8)
entry_shift.insert(0, "1")
entry_shift.pack(side='left', padx=6)
def delay_right():
    try:
        shift = int(entry_shift.get())
    except:
        messagebox.showwarning("Input Error", "Shift must be integer"); return
    t1, s1 = read_signal_from_file("Signal1.txt")
    if not t1:
        messagebox.showwarning("File Error", "Signal1.txt not found"); return
    shifted_idx = [i + shift for i in t1]
    ax.clear(); ax.plot(shifted_idx, s1, marker='o'); ax.set_title(f"Shifted Signal (right by {shift})"); ax.grid(True); canvas.draw()
tk.Button(top_frame, text="Delay Right", command=delay_right).pack(side='left', padx=6)

# Folding (time reverse)
def fold_signal():
    t1, s1 = read_signal_from_file("Signal1.txt")
    if not t1:
        messagebox.showwarning("File Error", "Signal1.txt not found"); return
    ax.clear(); ax.plot([-i for i in t1[::-1]], s1[::-1], marker='o'); ax.set_title("Time-reversed (folded) Signal"); ax.grid(True); canvas.draw()
tk.Button(top_frame, text="Folding", command=fold_signal).pack(side='left', padx=6)

# Revert original
def show_original():
    t1, s1 = read_signal_from_file("Signal1.txt")
    if not t1:
        messagebox.showwarning("File Error", "Signal1.txt not found"); return
    ax.clear(); ax.plot(t1, s1, marker='o'); ax.set_title("Original Signal"); ax.grid(True); canvas.draw()
tk.Button(top_frame, text="Revert to original", command=show_original).pack(side='left', padx=6)

# ------------------- Generation frame -------------------
gen_frame = create_styled_labelframe(scrollable_frame, text="Signal Generation")
gen_frame.pack(pady=6, fill='x', padx=5)
wave_type = tk.StringVar(value='sin')
tk.Label(gen_frame, text="Wave Type:").pack(side='left', padx=6)
tk.Radiobutton(gen_frame, text="Sine", variable=wave_type, value='sin').pack(side='left')
tk.Radiobutton(gen_frame, text="Cosine", variable=wave_type, value='cos').pack(side='left')

sig1_frame = tk.Frame(gen_frame); sig1_frame.pack(side='left', padx=8)
tk.Label(sig1_frame, text="A1").pack(); entry_A1 = tk.Entry(sig1_frame, width=6); entry_A1.insert(0,"1"); entry_A1.pack()
tk.Label(sig1_frame, text="f1").pack(); entry_f1 = tk.Entry(sig1_frame, width=6); entry_f1.insert(0,"1"); entry_f1.pack()
tk.Label(sig1_frame, text="θ1").pack(); entry_theta1 = tk.Entry(sig1_frame, width=6); entry_theta1.insert(0,"0"); entry_theta1.pack()
tk.Label(sig1_frame, text="fs1").pack(); entry_fs1 = tk.Entry(sig1_frame, width=6); entry_fs1.insert(0,"10"); entry_fs1.pack()

sig2_frame = tk.Frame(gen_frame); sig2_frame.pack(side='left', padx=8)
tk.Label(sig2_frame, text="A2").pack(); entry_A2 = tk.Entry(sig2_frame, width=6); entry_A2.insert(0,"1"); entry_A2.pack()
tk.Label(sig2_frame, text="f2").pack(); entry_f2 = tk.Entry(sig2_frame, width=6); entry_f2.insert(0,"1"); entry_f2.pack()
tk.Label(sig2_frame, text="θ2").pack(); entry_theta2 = tk.Entry(sig2_frame, width=6); entry_theta2.insert(0,"0"); entry_theta2.pack()
tk.Label(sig2_frame, text="fs2").pack(); entry_fs2 = tk.Entry(sig2_frame, width=6); entry_fs2.insert(0,"10"); entry_fs2.pack()

is_discrete_var = tk.BooleanVar(value=False)
tk.Checkbutton(gen_frame, text="Discrete Representation", variable=is_discrete_var).pack(side='left', padx=8)

def plot_generated_signals(t1, s1, t2=None, s2=None, is_discrete=False):
    ax.clear()
    if is_discrete:
        ax.stem(t1, s1, linefmt='b-', markerfmt='bo', basefmt=' ', label='Signal 1')
    else:
        ax.plot(t1, s1, 'b-', linewidth=1, label='Signal 1')
    if s2 is not None:
        if is_discrete:
            ax.stem(t2, s2, linefmt='r-', markerfmt='ro', basefmt=' ', label='Signal 2')
        else:
            ax.plot(t2, s2, 'r-', linewidth=1, label='Signal 2')
    ax.set_title("Generated Signals")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude"); ax.grid(True); ax.legend()
    canvas.draw()

def generate_signals():
    try:
        A1 = float(entry_A1.get()); f1 = float(entry_f1.get()); theta1 = float(entry_theta1.get()); fs1 = float(entry_fs1.get())
        A2 = float(entry_A2.get()); f2 = float(entry_f2.get()); theta2 = float(entry_theta2.get()); fs2 = float(entry_fs2.get())
    except:
        messagebox.showwarning("Input Error", "Invalid numeric parameters"); return
    selected_wave = wave_type.get()
    duration = 2.0
    is_discrete = is_discrete_var.get()
    if is_discrete:
        t1 = np.arange(0, duration, 1/fs1); t2 = np.arange(0, duration, 1/fs2)
    else:
        t1 = np.linspace(0, duration, 1000); t2 = t1.copy()
    omega1 = 2*np.pi*f1; omega2 = 2*np.pi*f2
    p1 = omega1*t1 + theta1; p2 = omega2*t2 + theta2
    s1 = A1*(np.sin(p1) if selected_wave=='sin' else np.cos(p1))
    s2 = A2*(np.sin(p2) if selected_wave=='sin' else np.cos(p2))
    plot_generated_signals(t1, s1, t2, s2, is_discrete)

tk.Button(gen_frame, text="Generate Signals", command=generate_signals).pack(side='left', padx=8)

# ---------------------- Quantization ----------------------
quant_frame = create_styled_labelframe(scrollable_frame, text="Quantization")
quant_frame.pack(pady=6, fill='x', padx=5)
tk.Label(quant_frame, text="Quantization Levels:").pack(side='left', padx=6)
entry_levels = tk.Entry(quant_frame, width=8); entry_levels.pack(side='left', padx=6)
tk.Label(quant_frame, text="or Bits:").pack(side='left', padx=6)
entry_bits = tk.Entry(quant_frame, width=8); entry_bits.pack(side='left', padx=6)

def quantize_signal(t_in, sig):
    levels_text = entry_levels.get().strip(); bits_text = entry_bits.get().strip()
    if not levels_text and not bits_text:
        messagebox.showwarning("Input Error", "Please enter Levels or Bits for quantization."); return
    try:
        if levels_text:
            L = int(levels_text)
            is_bits_mode = False
        else:
            bits = int(bits_text); L = 2**bits
            is_bits_mode = True
    except:
        messagebox.showwarning("Input Error", "Invalid numeric input."); return
        
    sig = np.array(sig)
    min_val, max_val = sig.min(), sig.max()
    
    if L <= 0: L = 1
    
    if max_val == min_val:
        delta = 1.0
    else:
        delta = (max_val - min_val) / L
        
    # Quantize
    # q_index = floor((val - min) / delta)
    # quantized = min + q_index * delta + delta/2
    
    quantized_sig = []
    q_indices = []
    errors = []
    
    for val in sig:
        if delta == 0:
            q_idx = 0
        else:
            q_idx = int(np.floor((val - min_val) / delta))
            # Handle the exact max case
            if q_idx >= L:
                q_idx = L - 1
        
        q_val = min_val + (q_idx * delta) + (delta / 2.0)
        
        quantized_sig.append(q_val)
        q_indices.append(q_idx)
        errors.append(q_val - val)
        
    ax.clear(); ax.plot(t_in, sig, linestyle='--', label='Original'); ax.step(t_in, quantized_sig, where='mid', label='Quantized'); ax.set_title(f"Quantized Signal ({L} levels)"); ax.grid(True); ax.legend(); canvas.draw()
    
    top = tk.Toplevel(root); top.title("Quantization Results")
    txt = tk.Text(top, width=60, height=20); txt.pack(padx=6, pady=6)
    
    bits_needed = int(np.ceil(np.log2(L))) if L>0 else 1
    
    # Header
    txt.insert('end', "0\n0\n0\n") # Matching the provided output format (3 lines of header? Wait, checking file again)
    
    # Reset text widget content
    txt.delete('1.0', 'end')
    txt.insert('end', "0\n0\n")
    txt.insert('end', f"{len(sig)}\n")

    if is_bits_mode:
        # Format: Encoded Quantized
        for i in range(len(sig)):
            qidx = q_indices[i]
            code = format(qidx, f'0{bits_needed}b')
            qval = quantized_sig[i]
            txt.insert('end', f"{code} {format_val_for_output(qval, 3)}\n")
    else:
        # Format: IntervalIndex Encoded Quantized Error
        for i in range(len(sig)):
            qidx = q_indices[i]
            code = format(qidx, f'0{bits_needed}b')
            qval = quantized_sig[i]
            err = errors[i]
            # IntervalIndex seems to be 1-based index of the level
            interval_idx = qidx + 1
            txt.insert('end', f"{interval_idx} {code} {format_val_for_output(qval, 3)} {format_val_for_output(err, 3)}\n")
            
    txt.config(state='disabled')

def load_and_quantize():
    fn = filedialog.askopenfilename(title="Select Signal for Quantization", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn: return
    t, s = read_signal_from_file(fn)
    if not s:
        messagebox.showwarning("Error", "Could not read signal"); return
    quantize_signal(t, s)

tk.Button(quant_frame, text="Quantize Signal...", command=load_and_quantize).pack(side='left', padx=8)

# ---------------------- Tasks (MovingAvg, Derivatives, Conv) ----------------------
tasks_frame = create_styled_labelframe(scrollable_frame, text="Signal Processing Tasks")
tasks_frame.pack(pady=6, fill='x', padx=5)
tk.Label(tasks_frame, text="Moving Average Window:").pack(side='left', padx=6)
entry_window = tk.Entry(tasks_frame, width=6); entry_window.insert(0,"3"); entry_window.pack(side='left', padx=6)

def compute_moving_avg_and_plot_trimmed():
    try:
        M = int(entry_window.get())
    except:
        messagebox.showwarning("Input Error", "Window must be integer"); return
    i_vals, v_vals = read_signal_from_file("MovingAvg_input.txt")
    if not i_vals:
        messagebox.showwarning("File Error", "MovingAvg_input.txt not found or empty"); return
    new_i, new_v = movingavg_trim_and_reindex(i_vals, v_vals, M)
    ax.clear(); ax.plot(new_i, new_v, marker='o'); ax.set_title(f"Moving Average (M={M}) - trimmed & reindexed"); ax.grid(True); canvas.draw()
    top = tk.Toplevel(root); top.title("MovingAvg_out (trimmed)")
    txt = tk.Text(top, width=40, height=15); txt.pack(padx=6, pady=6)
    txt.insert('end', "0\n0\n"); txt.insert('end', str(len(new_i)) + "\n")
    for idx, val in zip(new_i, new_v):
        txt.insert('end', f"{idx} {format_val_for_output(val,6)}\n")
    txt.config(state='disabled')

tk.Button(tasks_frame, text="Moving Average (Show Trimmed)", command=compute_moving_avg_and_plot_trimmed).pack(side='left', padx=6)

def gen_save_mavg1():
    try:
        new_i, new_v = write_movingavg_out_file("MovingAvg_input.txt", "MovingAvg_out1.txt", M=3, decimals=6)
    except Exception as e:
        messagebox.showwarning("Error", str(e)); return
    ax.clear(); ax.plot(new_i, new_v, marker='o'); ax.set_title("MovingAvg_out1 (generated)"); ax.grid(True); canvas.draw()
    top = tk.Toplevel(root); top.title("MovingAvg_out1.txt (generated)")
    txt = tk.Text(top, width=40, height=15); txt.pack(padx=6,pady=6)
    txt.insert('end', "0\n0\n"); txt.insert('end', str(len(new_i)) + "\n")
    for idx, val in zip(new_i, new_v):
        txt.insert('end', f"{idx} {format_val_for_output(val,6)}\n")
    txt.config(state='disabled')
    messagebox.showinfo("Done", "MovingAvg_out1.txt generated and displayed.")

tk.Button(tasks_frame, text="Generate & Save MovingAvg_out1.txt (M=3)", command=gen_save_mavg1).pack(side='left', padx=6)

def gen_save_mavg2():
    try:
        new_i, new_v = write_movingavg_out_file("MovingAvg_input.txt", "MovingAvg_out2.txt", M=5, decimals=6)
    except Exception as e:
        messagebox.showwarning("Error", str(e)); return
    ax.clear(); ax.plot(new_i, new_v, marker='o'); ax.set_title("MovingAvg_out2 (generated)"); ax.grid(True); canvas.draw()
    top = tk.Toplevel(root); top.title("MovingAvg_out2.txt (generated)")
    txt = tk.Text(top, width=40, height=15); txt.pack(padx=6,pady=6)
    txt.insert('end', "0\n0\n"); txt.insert('end', str(len(new_i)) + "\n")
    for idx, val in zip(new_i, new_v):
        txt.insert('end', f"{idx} {format_val_for_output(val,6)}\n")
    txt.config(state='disabled')
    messagebox.showinfo("Done", "MovingAvg_out2.txt generated and displayed.")
tk.Button(tasks_frame, text="Generate & Save MovingAvg_out2.txt (M=5)", command=gen_save_mavg2).pack(side='left', padx=6)

def gen_save_derivatives_trimmed():
    try:
        idx1, fv_trim, idx2, sv_trim = write_trimmed_derivative_outputs("Derivative_input.txt", out1="1st_derivative_out.txt", out2="2nd_derivative_out.txt", decimals=6)
    except Exception as e:
        messagebox.showwarning("Error", str(e)); return
    ax.clear(); ax.plot(idx1, fv_trim, marker='o'); ax.set_title("First Derivative (trimmed)"); ax.grid(True); canvas.draw()
    top1 = tk.Toplevel(root); top1.title("1st_derivative_out.txt (generated)")
    t1 = tk.Text(top1, width=40, height=15); t1.pack(padx=6,pady=6)
    t1.insert('end', "0\n0\n"); t1.insert('end', str(len(idx1)) + "\n")
    for idx, val in zip(idx1, fv_trim):
        t1.insert('end', f"{idx} {format_val_for_output(val,6)}\n")
    t1.config(state='disabled')
    top2 = tk.Toplevel(root); top2.title("2nd_derivative_out.txt (generated)")
    t2 = tk.Text(top2, width=40, height=15); t2.pack(padx=6,pady=6)
    t2.insert('end', "0\n0\n"); t2.insert('end', str(len(idx2)) + "\n")
    for idx, val in zip(idx2, sv_trim):
        t2.insert('end', f"{idx} {format_val_for_output(val,6)}\n")
    t2.config(state='disabled')
    messagebox.showinfo("Done", "Derivative files generated and displayed.")

tk.Button(tasks_frame, text="Generate & Save 1st/2nd Derivative (trimmed)", command=gen_save_derivatives_trimmed).pack(side='left', padx=6)

def compute_convolution_and_plot():
    fn1 = filedialog.askopenfilename(title="Select Signal 1 for Convolution", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn1: return
    fn2 = filedialog.askopenfilename(title="Select Signal 2 for Convolution", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn2: return
    
    s1_i, s1_v = read_signal_from_file(fn1)
    s2_i, s2_v = read_signal_from_file(fn2)
    
    if not s1_i or not s2_i:
        messagebox.showwarning("File Error", "One of the files is missing or malformed"); return
        
    ci, cv = convolve_arbitrary_index_sequences(s1_i, s1_v, s2_i, s2_v)
    
    ax.clear(); ax.stem(ci, cv, basefmt=" "); ax.set_title("Convolution Result"); ax.grid(True); canvas.draw()
    
    top = tk.Toplevel(root); top.title("Convolution Result")
    txt = tk.Text(top, width=40, height=15); txt.pack(padx=6, pady=6)
    txt.insert('end', "0\n0\n"); txt.insert('end', str(len(ci)) + "\n")
    for idx, val in zip(ci, cv):
        txt.insert('end', f"{idx} {int(val) if val.is_integer() else format_val_for_output(val, 6)}\n")
    txt.config(state='disabled')

tk.Button(tasks_frame, text="Convolution", command=compute_convolution_and_plot).pack(side='left', padx=6)

# ---------------------- Correlation ----------------------
def compute_correlation(indices1, values1, indices2, values2, periodic=True, norm_mode='none'):
    """
    Compute correlation between two signals.
    r12(j) = sum_{n=0}^{N-1} x1[n] * x2[n+j]
    
    periodic: bool
    norm_mode: 'none' (sum), '1/N' (mean), 'normalized' (cosine similarity)
    """
    v1 = np.array(values1, dtype=float)
    v2 = np.array(values2, dtype=float)
    N = len(v1)
    
    if len(v2) != N:
        max_len = max(len(v1), len(v2))
        v1 = np.pad(v1, (0, max_len - len(v1)), 'constant')
        v2 = np.pad(v2, (0, max_len - len(v2)), 'constant')
        N = max_len

    r12 = []
    
    # Pre-compute energies for normalization
    if norm_mode == 'normalized':
        E1 = np.sum(v1**2)
        E2 = np.sum(v2**2)
        denom = np.sqrt(E1 * E2)
        if denom == 0: denom = 1.0
    
    for j in range(N):
        sum_val = 0
        for n in range(N):
            if periodic:
                idx2 = (n + j) % N
                val2 = v2[idx2]
            else:
                idx2 = n + j
                if 0 <= idx2 < N:
                    val2 = v2[idx2]
                else:
                    val2 = 0.0
            
            sum_val += v1[n] * val2
            
        if norm_mode == '1/N':
            r12.append(sum_val / N)
        elif norm_mode == 'normalized':
            r12.append(sum_val / denom)
        else:
            r12.append(sum_val)
        
    return list(range(N)), r12

corr_frame = create_styled_labelframe(scrollable_frame, text="Correlation")
corr_frame.pack(pady=8, fill='x', padx=5)

corr_periodic_var = tk.BooleanVar(value=True)
tk.Checkbutton(corr_frame, text="Periodic", variable=corr_periodic_var).pack(side='left', padx=6)

norm_var = tk.StringVar(value="none")
tk.Label(corr_frame, text="Norm:").pack(side='left', padx=2)
tk.Radiobutton(corr_frame, text="None", variable=norm_var, value="none").pack(side='left')
tk.Radiobutton(corr_frame, text="1/N", variable=norm_var, value="1/N").pack(side='left')
tk.Radiobutton(corr_frame, text="Normalized", variable=norm_var, value="normalized").pack(side='left')

def run_correlation():
    # Load two files
    fn1 = filedialog.askopenfilename(title="Select Signal 1 for Correlation", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn1: return
    fn2 = filedialog.askopenfilename(title="Select Signal 2 for Correlation", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn2: return
    
    i1, v1 = read_signal_from_file(fn1)
    i2, v2 = read_signal_from_file(fn2)
    
    if not v1 or not v2:
        messagebox.showwarning("Error", "Could not read signals"); return
        
    is_periodic = corr_periodic_var.get()
    mode = norm_var.get()
    
    # Compute
    idx_out, val_out = compute_correlation(i1, v1, i2, v2, periodic=is_periodic, norm_mode=mode)
    
    # Plot
    ax.clear()
    ax.stem(idx_out, val_out, basefmt=" ")
    ax.set_title(f"Correlation ({'Periodic' if is_periodic else 'Non-Periodic'}, {mode})")
    ax.set_xlabel("Lag (j)")
    ax.set_ylabel("r12(j)")
    ax.grid(True)
    canvas.draw()
    
    # Show text results
    top = tk.Toplevel(root); top.title("Correlation Results")
    txt = tk.Text(top, width=50, height=15); txt.pack(padx=6, pady=6)
    txt.insert('end', "0\n0\n"); txt.insert('end', str(len(idx_out)) + "\n")
    for i, v in zip(idx_out, val_out):
        txt.insert('end', f"{i} {format_val_for_output(v, 8)}\n")
    txt.config(state='disabled')

tk.Button(corr_frame, text="Compute Correlation", command=run_correlation).pack(side='left', padx=6)

# ---------------------- Time Delay Analysis ----------------------
def compute_time_delay(indices1, values1, indices2, values2, fs):
    """
    Compute time delay between two signals using cross-correlation.
    Delay = Lag_max * Ts = Lag_max / Fs
    """
    # Use Periodic correlation as default/standard for this context
    idx, r12 = compute_correlation(indices1, values1, indices2, values2, periodic=True, norm_mode='none')
    
    # Find index of max correlation
    max_val = -float('inf')
    max_idx = -1
    for i, val in zip(idx, r12):
        if val > max_val:
            max_val = val
            max_idx = i
            
    delay = max_idx / fs
    return delay

delay_frame = create_styled_labelframe(scrollable_frame, text="Time Delay Analysis")
delay_frame.pack(pady=8, fill='x', padx=5)
create_styled_label(delay_frame, text="Fs:").pack(side='left', padx=2)
entry_fs_delay = create_styled_entry(delay_frame, width=6)
entry_fs_delay.insert(0, "100")
entry_fs_delay.pack(side='left', padx=2)

def run_time_delay():
    fn1 = filedialog.askopenfilename(title="Select Signal 1", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn1: return
    fn2 = filedialog.askopenfilename(title="Select Signal 2", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn2: return
    
    try:
        fs = float(entry_fs_delay.get())
    except:
        messagebox.showwarning("Input Error", "Invalid Fs"); return
        
    i1, v1 = read_signal_from_file(fn1)
    i2, v2 = read_signal_from_file(fn2)
    
    if not v1 or not v2:
        messagebox.showwarning("Error", "Could not read signals"); return
        
    delay = compute_time_delay(i1, v1, i2, v2, fs)
    
    messagebox.showinfo("Time Delay", f"Calculated Delay: {delay} seconds\n(Lag Index: {int(delay*fs)})")

tk.Button(delay_frame, text="Compute Delay", command=run_time_delay).pack(side='left', padx=6)

# ---------------------- Signal Classification (Point 3) ----------------------
classify_frame = create_styled_labelframe(scrollable_frame, text="Signal Classification (Correlation)")
classify_frame.pack(pady=8, fill='x', padx=5)

def classify_signal():
    """
    Classify an input signal as Class A or Class B based on correlation.
    
    Algorithm:
    1. Load input signal
    2. Load all template signals for Class A
    3. Load all template signals for Class B
    4. For each class, compute normalized correlation between input and each template
    5. Find max correlation for each comparison
    6. Average the max correlations for each class
    7. Classify based on which class has higher average
    """
    # Get input signal
    input_fn = filedialog.askopenfilename(title="Select Input Signal to Classify", 
                                           filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not input_fn: 
        return
    
    i_input, v_input = read_signal_from_file(input_fn)
    if not v_input:
        messagebox.showwarning("Error", "Could not read input signal")
        return
    
    # Get Class A templates folder
    class_a_folder = filedialog.askdirectory(title="Select Folder Containing Class A Templates")
    if not class_a_folder:
        return
    
    # Get Class B templates folder    
    class_b_folder = filedialog.askdirectory(title="Select Folder Containing Class B Templates")
    if not class_b_folder:
        return
    
    # Load all template signals from each class folder
    def load_templates_from_folder(folder):
        templates = []
        for fname in os.listdir(folder):
            if fname.endswith('.txt'):
                fpath = os.path.join(folder, fname)
                i_temp, v_temp = read_signal_from_file(fpath)
                if v_temp:
                    templates.append((fname, i_temp, v_temp))
        return templates
    
    class_a_templates = load_templates_from_folder(class_a_folder)
    class_b_templates = load_templates_from_folder(class_b_folder)
    
    if not class_a_templates:
        messagebox.showwarning("Error", "No valid template files found in Class A folder")
        return
    if not class_b_templates:
        messagebox.showwarning("Error", "No valid template files found in Class B folder")
        return
    
    # Compute max correlation with each template in each class
    def compute_max_corr_with_templates(input_indices, input_values, templates):
        max_corrs = []
        for fname, t_indices, t_values in templates:
            # Compute normalized correlation
            _, r12 = compute_correlation(input_indices, input_values, t_indices, t_values, 
                                         periodic=True, norm_mode='normalized')
            # Get max correlation value
            max_corr = max(r12)
            max_corrs.append((fname, max_corr))
        return max_corrs
    
    class_a_corrs = compute_max_corr_with_templates(i_input, v_input, class_a_templates)
    class_b_corrs = compute_max_corr_with_templates(i_input, v_input, class_b_templates)
    
    # Compute average of max correlations for each class
    avg_a = sum(mc for _, mc in class_a_corrs) / len(class_a_corrs) if class_a_corrs else 0
    avg_b = sum(mc for _, mc in class_b_corrs) / len(class_b_corrs) if class_b_corrs else 0
    
    # Classification decision
    if avg_a > avg_b:
        classification = "Class A"
    else:
        classification = "Class B"
    
    # Show results
    result_msg = f"CLASSIFICATION RESULT: {classification}\n\n"
    result_msg += f"Average Max Correlation with Class A: {avg_a:.6f}\n"
    result_msg += f"Average Max Correlation with Class B: {avg_b:.6f}\n\n"
    result_msg += "Details:\n"
    result_msg += "Class A Templates:\n"
    for fname, mc in class_a_corrs:
        result_msg += f"  - {fname}: max_corr = {mc:.6f}\n"
    result_msg += "\nClass B Templates:\n"
    for fname, mc in class_b_corrs:
        result_msg += f"  - {fname}: max_corr = {mc:.6f}\n"
    
    # Show in popup
    top = tk.Toplevel(root)
    top.title("Classification Result")
    txt = tk.Text(top, width=60, height=25)
    txt.pack(padx=6, pady=6)
    txt.insert('end', result_msg)
    txt.config(state='disabled')
    
    # Plot the correlations
    ax.clear()
    labels_a = [f"A:{fname[:8]}" for fname, _ in class_a_corrs]
    labels_b = [f"B:{fname[:8]}" for fname, _ in class_b_corrs]
    values_a = [mc for _, mc in class_a_corrs]
    values_b = [mc for _, mc in class_b_corrs]
    
    all_labels = labels_a + labels_b
    all_values = values_a + values_b
    colors = ['blue'] * len(labels_a) + ['red'] * len(labels_b)
    
    bars = ax.bar(range(len(all_labels)), all_values, color=colors)
    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=8)
    ax.axhline(y=avg_a, color='blue', linestyle='--', label=f'Avg A: {avg_a:.4f}')
    ax.axhline(y=avg_b, color='red', linestyle='--', label=f'Avg B: {avg_b:.4f}')
    ax.set_title(f"Classification: {classification}")
    ax.set_ylabel("Max Correlation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    canvas.draw()
    
    messagebox.showinfo("Classification", f"Signal classified as: {classification}\n\nAvg Class A: {avg_a:.6f}\nAvg Class B: {avg_b:.6f}")

tk.Button(classify_frame, text="Classify Signal (Select Folders)", command=classify_signal).pack(side='left', padx=6)

# Alternative: Classify using file selection (for individual template files)
def classify_signal_files():
    """
    Classify an input signal by selecting individual template files.
    """
    # Get input signal
    input_fn = filedialog.askopenfilename(title="Select Input Signal to Classify", 
                                           filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not input_fn: 
        return
    
    i_input, v_input = read_signal_from_file(input_fn)
    if not v_input:
        messagebox.showwarning("Error", "Could not read input signal")
        return
    
    # Get Class A templates (multiple file selection)
    messagebox.showinfo("Class A", "Now select ALL template files for Class A (hold Ctrl to select multiple)")
    class_a_files = filedialog.askopenfilenames(title="Select Class A Template Files", 
                                                 filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not class_a_files:
        return
    
    # Get Class B templates (multiple file selection)
    messagebox.showinfo("Class B", "Now select ALL template files for Class B (hold Ctrl to select multiple)")
    class_b_files = filedialog.askopenfilenames(title="Select Class B Template Files", 
                                                 filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not class_b_files:
        return
    
    # Load templates
    def load_templates_from_files(file_list):
        templates = []
        for fpath in file_list:
            fname = os.path.basename(fpath)
            i_temp, v_temp = read_signal_from_file(fpath)
            if v_temp:
                templates.append((fname, i_temp, v_temp))
        return templates
    
    class_a_templates = load_templates_from_files(class_a_files)
    class_b_templates = load_templates_from_files(class_b_files)
    
    if not class_a_templates:
        messagebox.showwarning("Error", "No valid template files found in Class A selection")
        return
    if not class_b_templates:
        messagebox.showwarning("Error", "No valid template files found in Class B selection")
        return
    
    # Compute max correlation with each template in each class
    def compute_max_corr_with_templates(input_indices, input_values, templates):
        max_corrs = []
        for fname, t_indices, t_values in templates:
            _, r12 = compute_correlation(input_indices, input_values, t_indices, t_values, 
                                         periodic=True, norm_mode='normalized')
            max_corr = max(r12)
            max_corrs.append((fname, max_corr))
        return max_corrs
    
    class_a_corrs = compute_max_corr_with_templates(i_input, v_input, class_a_templates)
    class_b_corrs = compute_max_corr_with_templates(i_input, v_input, class_b_templates)
    
    # Compute average of max correlations
    avg_a = sum(mc for _, mc in class_a_corrs) / len(class_a_corrs) if class_a_corrs else 0
    avg_b = sum(mc for _, mc in class_b_corrs) / len(class_b_corrs) if class_b_corrs else 0
    
    # Classification
    classification = "Class A" if avg_a > avg_b else "Class B"
    
    # Show results
    result_msg = f"CLASSIFICATION RESULT: {classification}\n\n"
    result_msg += f"Average Max Correlation with Class A: {avg_a:.6f}\n"
    result_msg += f"Average Max Correlation with Class B: {avg_b:.6f}\n\n"
    result_msg += "Details:\n"
    result_msg += "Class A Templates:\n"
    for fname, mc in class_a_corrs:
        result_msg += f"  - {fname}: max_corr = {mc:.6f}\n"
    result_msg += "\nClass B Templates:\n"
    for fname, mc in class_b_corrs:
        result_msg += f"  - {fname}: max_corr = {mc:.6f}\n"
    
    top = tk.Toplevel(root)
    top.title("Classification Result")
    txt = tk.Text(top, width=60, height=25)
    txt.pack(padx=6, pady=6)
    txt.insert('end', result_msg)
    txt.config(state='disabled')
    
    # Plot
    ax.clear()
    labels_a = [f"A:{fname[:8]}" for fname, _ in class_a_corrs]
    labels_b = [f"B:{fname[:8]}" for fname, _ in class_b_corrs]
    values_a = [mc for _, mc in class_a_corrs]
    values_b = [mc for _, mc in class_b_corrs]
    
    all_labels = labels_a + labels_b
    all_values = values_a + values_b
    colors = ['blue'] * len(labels_a) + ['red'] * len(labels_b)
    
    bars = ax.bar(range(len(all_labels)), all_values, color=colors)
    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=8)
    ax.axhline(y=avg_a, color='blue', linestyle='--', label=f'Avg A: {avg_a:.4f}')
    ax.axhline(y=avg_b, color='red', linestyle='--', label=f'Avg B: {avg_b:.4f}')
    ax.set_title(f"Classification: {classification}")
    ax.set_ylabel("Max Correlation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    canvas.draw()
    
    messagebox.showinfo("Classification", f"Signal classified as: {classification}\n\nAvg Class A: {avg_a:.6f}\nAvg Class B: {avg_b:.6f}")

tk.Button(classify_frame, text="Classify Signal (Select Files)", command=classify_signal_files).pack(side='left', padx=6)

# Test case buttons for point3 Files
def run_classification_test(test_file, expected_class="Unknown"):
    """
    Run classification test with predefined Class 1 and Class 2 folders.
    Class 1 = down signals, Class 2 = up signals
    """
    base_dir = "point3 Files"
    class1_folder = os.path.join(base_dir, "Class 1")  # down signals
    class2_folder = os.path.join(base_dir, "Class 2")  # up signals
    test_path = os.path.join(base_dir, "Test Signals", test_file)
    
    if not os.path.exists(test_path):
        messagebox.showwarning("Error", f"Test file not found: {test_path}")
        return
    
    i_input, v_input = read_signal_from_file(test_path)
    if not v_input:
        messagebox.showwarning("Error", "Could not read input signal")
        return
    
    # Load templates from each class folder
    def load_templates_from_folder(folder):
        templates = []
        if not os.path.exists(folder):
            return templates
        for fname in os.listdir(folder):
            if fname.endswith('.txt'):
                fpath = os.path.join(folder, fname)
                i_temp, v_temp = read_signal_from_file(fpath)
                if v_temp:
                    templates.append((fname, i_temp, v_temp))
        return templates
    
    class1_templates = load_templates_from_folder(class1_folder)
    class2_templates = load_templates_from_folder(class2_folder)
    
    if not class1_templates:
        messagebox.showwarning("Error", f"No templates found in {class1_folder}")
        return
    if not class2_templates:
        messagebox.showwarning("Error", f"No templates found in {class2_folder}")
        return
    
    # Compute max correlation with each template
    def compute_max_corr_with_templates(input_indices, input_values, templates):
        max_corrs = []
        for fname, t_indices, t_values in templates:
            _, r12 = compute_correlation(input_indices, input_values, t_indices, t_values, 
                                         periodic=True, norm_mode='normalized')
            max_corr = max(r12)
            max_corrs.append((fname, max_corr))
        return max_corrs
    
    class1_corrs = compute_max_corr_with_templates(i_input, v_input, class1_templates)
    class2_corrs = compute_max_corr_with_templates(i_input, v_input, class2_templates)
    
    # Compute averages
    avg_1 = sum(mc for _, mc in class1_corrs) / len(class1_corrs) if class1_corrs else 0
    avg_2 = sum(mc for _, mc in class2_corrs) / len(class2_corrs) if class2_corrs else 0
    
    # Classification
    classification = "Class 1 (Down)" if avg_1 > avg_2 else "Class 2 (Up)"
    
    # Show results
    result_msg = f"Test File: {test_file}\n"
    result_msg += f"Expected: {expected_class}\n\n"
    result_msg += f"CLASSIFICATION RESULT: {classification}\n\n"
    result_msg += f"Average Max Correlation with Class 1 (Down): {avg_1:.6f}\n"
    result_msg += f"Average Max Correlation with Class 2 (Up): {avg_2:.6f}\n\n"
    result_msg += "Details:\n"
    result_msg += "Class 1 (Down) Templates:\n"
    for fname, mc in class1_corrs:
        result_msg += f"  - {fname}: max_corr = {mc:.6f}\n"
    result_msg += "\nClass 2 (Up) Templates:\n"
    for fname, mc in class2_corrs:
        result_msg += f"  - {fname}: max_corr = {mc:.6f}\n"
    
    top = tk.Toplevel(root)
    top.title(f"Classification: {test_file}")
    txt = tk.Text(top, width=60, height=25)
    txt.pack(padx=6, pady=6)
    txt.insert('end', result_msg)
    txt.config(state='disabled')
    
    # Plot
    ax.clear()
    labels_1 = [f"Down:{fname[:6]}" for fname, _ in class1_corrs]
    labels_2 = [f"Up:{fname[:4]}" for fname, _ in class2_corrs]
    values_1 = [mc for _, mc in class1_corrs]
    values_2 = [mc for _, mc in class2_corrs]
    
    all_labels = labels_1 + labels_2
    all_values = values_1 + values_2
    colors = ['blue'] * len(labels_1) + ['red'] * len(labels_2)
    
    bars = ax.bar(range(len(all_labels)), all_values, color=colors)
    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=8)
    ax.axhline(y=avg_1, color='blue', linestyle='--', label=f'Avg Down: {avg_1:.4f}')
    ax.axhline(y=avg_2, color='red', linestyle='--', label=f'Avg Up: {avg_2:.4f}')
    ax.set_title(f"Classification: {classification} ({test_file})")
    ax.set_ylabel("Max Correlation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    canvas.draw()
    
    messagebox.showinfo("Classification Test", f"Test: {test_file}\nExpected: {expected_class}\n\nResult: {classification}\n\nAvg Class 1 (Down): {avg_1:.6f}\nAvg Class 2 (Up): {avg_2:.6f}")

# Create test buttons row
classify_test_row = create_styled_frame(classify_frame)
classify_test_row.pack(fill='x', pady=2)
create_styled_label(classify_test_row, text="Test Cases:").pack(side='left', padx=4)
tk.Button(classify_test_row, text="Test1 (Down)", 
          command=lambda: run_classification_test("Test1.txt", "Class 1 (Down)")).pack(side='left', padx=2)
tk.Button(classify_test_row, text="Test2 (Up)", 
          command=lambda: run_classification_test("Test2.txt", "Class 2 (Up)")).pack(side='left', padx=2)

# Compare DFT amplitude/phase with expected file
# Compare DFT amplitude/phase with expected file
# (Function definition moved to helper section)

# ---------------------- DFT / IDFT UI ----------------------
dft_frame = create_styled_labelframe(scrollable_frame, text="DFT / IDFT")
dft_frame.pack(pady=8, fill='x', padx=5)

def run_compute_dft():
    fn = filedialog.askopenfilename(title="Select Signal for DFT", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn: return
    t, s = read_signal_from_file(fn)
    if not s:
        messagebox.showwarning("Error", "Could not read signal"); return
    
    try:
        fs_str = simpledialog.askstring("Sampling Frequency", "Enter Sampling Frequency (Fs) in Hz:", initialvalue="1")
        if fs_str is None: return
        fs = float(fs_str)
    except:
        fs = 1.0
        
    amps, phases = compute_dft_from_time(s)
    
    # Plot Amplitude and Phase
    fig_dft, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    freqs = [k * fs / len(s) for k in range(len(s))] # Frequency axis if Fs is known
    
    ax1.stem(freqs, amps, basefmt=" ")
    ax1.set_title("DFT Amplitude")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True)
    
    ax2.stem(freqs, phases, basefmt=" ")
    ax2.set_title("DFT Phase")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Phase (rad)")
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Show text results
    top = tk.Toplevel(root); top.title("DFT Results (Amp, Phase)")
    txt = tk.Text(top, width=50, height=20); txt.pack(padx=6, pady=6)
    txt.insert('end', "0\n0\n"); txt.insert('end', str(len(amps)) + "\n")
    for i, (a, p) in enumerate(zip(amps, phases)):
        txt.insert('end', f"{format_val_for_output(a, 12)} {format_val_for_output(p, 12)}\n")
    txt.config(state='disabled')
    
    # Ask to save
    if messagebox.askyesno("Save", "Save Amplitude/Phase to file?"):
        out_fn = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files","*.txt")])
        if out_fn:
            write_simple_output_file(out_fn, amps, phases, decimals=12) # Reusing write helper but passing amps as indices? No, wait.
            # write_simple_output_file expects (filename, indices, values, decimals)
            # But the format for Amp/Phase file is likely "0\n0\nN\nAmp Phase\n..."
            # Let's write it manually to be safe or check write_simple_output_file
            with open(out_fn, 'w') as f:
                f.write("0\n0\n")
                f.write(f"{len(amps)}\n")
                for a, p in zip(amps, phases):
                    f.write(f"{format_val_for_output(a, 12)} {format_val_for_output(p, 12)}\n")

def run_compute_idft():
    fn = filedialog.askopenfilename(title="Select Amp/Phase file for IDFT", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn: return
    amps, phases = read_amp_phase_file(fn)
    if not amps:
        messagebox.showwarning("Error", "Could not read Amp/Phase file"); return
        
    x_rec = compute_idft_from_amp_phase(amps, phases)
    
    # Plot Reconstructed Signal
    ax.clear()
    ax.stem(range(len(x_rec)), x_rec, basefmt=" ")
    ax.set_title("IDFT Reconstructed Signal")
    ax.set_xlabel("Index")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    canvas.draw()
    
    # Show text results
    top = tk.Toplevel(root); top.title("IDFT Results (Time Domain)")
    txt = tk.Text(top, width=40, height=20); txt.pack(padx=6, pady=6)
    txt.insert('end', "0\n0\n"); txt.insert('end', str(len(x_rec)) + "\n")
    for i, val in enumerate(x_rec):
        txt.insert('end', f"{i} {int(val) if abs(val-round(val))<1e-9 else format_val_for_output(val, 6)}\n")
    txt.config(state='disabled')
    
    # Ask to save
    if messagebox.askyesno("Save", "Save Reconstructed Signal to file?"):
        out_fn = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files","*.txt")])
        if out_fn:
            # Reconstructed signal is time-domain, so standard format: 0\n0\nN\nindex value...
            write_simple_output_file(out_fn, list(range(len(x_rec))), x_rec, decimals=6)

tk.Button(dft_frame, text="Compute DFT", command=run_compute_dft).pack(side='left', padx=6)
tk.Button(dft_frame, text="Compute IDFT", command=run_compute_idft).pack(side='left', padx=6)
tk.Button(dft_frame, text="Compare two amp/phase files", command=compare_dft_files).pack(side='left', padx=6)

# ---------------------- FIR Filter Design (Task 7) ----------------------
fir_frame = create_styled_labelframe(scrollable_frame, text="FIR Filter Design (Task 7)")
fir_frame.pack(pady=8, fill='x', padx=5)

# Row 1: Filter Type and Sampling Frequency
fir_row1 = create_styled_frame(fir_frame)
fir_row1.pack(fill='x', pady=2)
tk.Label(fir_row1, text="Filter Type:").pack(side='left', padx=4)
fir_filter_type = tk.StringVar(value="Low pass")
fir_type_menu = tk.OptionMenu(fir_row1, fir_filter_type, "Low pass", "High pass", "Band pass", "Band stop")
fir_type_menu.pack(side='left', padx=4)

tk.Label(fir_row1, text="Sampling Freq (Hz):").pack(side='left', padx=4)
entry_fir_fs = tk.Entry(fir_row1, width=8); entry_fir_fs.insert(0, "8000"); entry_fir_fs.pack(side='left', padx=4)

tk.Label(fir_row1, text="Stop Band Atten (dB):").pack(side='left', padx=4)
entry_fir_atten = tk.Entry(fir_row1, width=6); entry_fir_atten.insert(0, "50"); entry_fir_atten.pack(side='left', padx=4)

tk.Label(fir_row1, text="Transition Band (Hz):").pack(side='left', padx=4)
entry_fir_trans = tk.Entry(fir_row1, width=6); entry_fir_trans.insert(0, "500"); entry_fir_trans.pack(side='left', padx=4)

# Row 2: Cutoff Frequencies
fir_row2 = create_styled_frame(fir_frame)
fir_row2.pack(fill='x', pady=2)
tk.Label(fir_row2, text="Cutoff Fc1 (Hz):").pack(side='left', padx=4)
entry_fir_fc1 = tk.Entry(fir_row2, width=8); entry_fir_fc1.insert(0, "1500"); entry_fir_fc1.pack(side='left', padx=4)

tk.Label(fir_row2, text="Cutoff Fc2 (Hz, for Band):").pack(side='left', padx=4)
entry_fir_fc2 = tk.Entry(fir_row2, width=8); entry_fir_fc2.insert(0, "2000"); entry_fir_fc2.pack(side='left', padx=4)

def run_design_fir_filter():
    try:
        filt_type = fir_filter_type.get()
        samp_freq = float(entry_fir_fs.get())
        atten_stop = float(entry_fir_atten.get())
        trans_band = float(entry_fir_trans.get())
        cutoff1 = float(entry_fir_fc1.get())
        cutoff2 = float(entry_fir_fc2.get()) if filt_type in ["Band pass", "Band stop"] else 0
    except:
        messagebox.showwarning("Input Error", "Invalid numeric input"); return
    
    win_type = select_window_type(atten_stop)
    filter_order = calculate_filter_order(win_type, trans_band, samp_freq)
    norm_cutoff1, norm_cutoff2 = compute_normalized_cutoffs(filt_type, samp_freq, trans_band, cutoff1, cutoff2)
    filt_inds, filt_vals = design_fir_filter(filt_type, win_type, filter_order, norm_cutoff1, norm_cutoff2)
    
    # Plot filter coefficients
    ax.clear()
    ax.stem(filt_inds, filt_vals, basefmt=" ")
    ax.set_title(f"FIR Filter Coefficients ({filt_type}, {win_type}, Order={filter_order})")
    ax.set_xlabel("n")
    ax.set_ylabel("h[n]")
    ax.grid(True)
    canvas.draw()
    
    # Show text results
    top = tk.Toplevel(root); top.title("FIR Filter Coefficients")
    txt = tk.Text(top, width=40, height=20); txt.pack(padx=6, pady=6)
    txt.insert('end', f"Filter Type: {filt_type}\n")
    txt.insert('end', f"Window Type: {win_type}\n")
    txt.insert('end', f"Filter Order: {filter_order}\n\n")
    txt.insert('end', "Coefficients:\n")
    for idx, val in zip(filt_inds, filt_vals):
        txt.insert('end', f"{idx} {format_val_for_output(val, 8)}\n")
    txt.config(state='disabled')
    
    messagebox.showinfo("Filter Designed", f"Window: {win_type}\nOrder: {filter_order}")

def apply_fir_filter_to_signal():
    fn = filedialog.askopenfilename(title="Select Signal to Filter", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn: return
    
    try:
        filt_type = fir_filter_type.get()
        samp_freq = float(entry_fir_fs.get())
        atten_stop = float(entry_fir_atten.get())
        trans_band = float(entry_fir_trans.get())
        cutoff1 = float(entry_fir_fc1.get())
        cutoff2 = float(entry_fir_fc2.get()) if filt_type in ["Band pass", "Band stop"] else 0
    except:
        messagebox.showwarning("Input Error", "Invalid numeric input"); return
    
    win_type = select_window_type(atten_stop)
    filter_order = calculate_filter_order(win_type, trans_band, samp_freq)
    norm_cutoff1, norm_cutoff2 = compute_normalized_cutoffs(filt_type, samp_freq, trans_band, cutoff1, cutoff2)
    filt_inds, filt_vals = design_fir_filter(filt_type, win_type, filter_order, norm_cutoff1, norm_cutoff2)
    
    sig_inds, sig_vals = load_signal_data_fir(fn)
    if not sig_inds:
        sig_inds, sig_vals = read_signal_from_file(fn)
    if not sig_inds:
        messagebox.showwarning("File Error", "Could not read signal file"); return
    
    # Apply filter using convolution
    filtered_inds, filtered_vals = convolution(sig_inds, sig_vals, filt_inds, filt_vals)
    
    # Plot result
    ax.clear()
    ax.plot(filtered_inds, filtered_vals, marker='.')
    ax.set_title(f"Filtered Signal ({filt_type})")
    ax.set_xlabel("n")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    canvas.draw()
    
    # Show text results
    top = tk.Toplevel(root); top.title("Filtered Signal")
    txt = tk.Text(top, width=40, height=20); txt.pack(padx=6, pady=6)
    txt.insert('end', "0\n0\n")
    txt.insert('end', f"{len(filtered_inds)}\n")
    for idx, val in zip(filtered_inds, filtered_vals):
        txt.insert('end', f"{idx} {format_val_for_output(val, 6)}\n")
    txt.config(state='disabled')

def apply_fir_filter_fourier():
    fn = filedialog.askopenfilename(title="Select Signal to Filter (Fourier)", filetypes=[("Text files","*.txt"),("All files","*.*")])
    if not fn: return
    
    try:
        filt_type = fir_filter_type.get()
        samp_freq = float(entry_fir_fs.get())
        atten_stop = float(entry_fir_atten.get())
        trans_band = float(entry_fir_trans.get())
        cutoff1 = float(entry_fir_fc1.get())
        cutoff2 = float(entry_fir_fc2.get()) if filt_type in ["Band pass", "Band stop"] else 0
    except:
        messagebox.showwarning("Input Error", "Invalid numeric input"); return
    
    win_type = select_window_type(atten_stop)
    filter_order = calculate_filter_order(win_type, trans_band, samp_freq)
    norm_cutoff1, norm_cutoff2 = compute_normalized_cutoffs(filt_type, samp_freq, trans_band, cutoff1, cutoff2)
    filt_inds, filt_vals = design_fir_filter(filt_type, win_type, filter_order, norm_cutoff1, norm_cutoff2)
    
    sig_inds, sig_vals = load_signal_data_fir(fn)
    if not sig_inds:
        sig_inds, sig_vals = read_signal_from_file(fn)
    if not sig_inds:
        messagebox.showwarning("File Error", "Could not read signal file"); return
    
    # Apply filter using Fast Convolution (DFT)
    filtered_vals = perform_fast_conv(sig_vals, filt_vals)
    filtered_inds = list(range(len(filtered_vals)))
    
    # Plot result
    ax.clear()
    ax.plot(filtered_inds, filtered_vals, marker='.')
    ax.set_title(f"Filtered Signal (Fourier, {filt_type})")
    ax.set_xlabel("n")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    canvas.draw()
    
    # Show text results
    top = tk.Toplevel(root); top.title("Filtered Signal (Fourier)")
    txt = tk.Text(top, width=40, height=20); txt.pack(padx=6, pady=6)
    txt.insert('end', "0\n0\n")
    txt.insert('end', f"{len(filtered_inds)}\n")
    for idx, val in zip(filtered_inds, filtered_vals):
        txt.insert('end', f"{idx} {format_val_for_output(val, 6)}\n")
    txt.config(state='disabled')

# Row 3: Buttons
fir_row3 = create_styled_frame(fir_frame)
fir_row3.pack(fill='x', pady=4)
tk.Button(fir_row3, text="Design Filter", command=run_design_fir_filter).pack(side='left', padx=4)
tk.Button(fir_row3, text="Apply Filter (Convolution)", command=apply_fir_filter_to_signal).pack(side='left', padx=4)
tk.Button(fir_row3, text="Apply Filter (Fourier)", command=apply_fir_filter_fourier).pack(side='left', padx=4)

# ---------------------- FIR Test Cases (Task 7) ----------------------
fir_test_frame = create_styled_labelframe(scrollable_frame, text="FIR Filter Test Cases (Task 7)")
fir_test_frame.pack(pady=8, fill='x', padx=5)

def run_fir_test_case(test_name, filt_type, samp_freq, atten_stop, cutoff1, cutoff2, trans_band, coeff_file=None, sig_file=None, ref_file=None, use_fourier=False):
    win_type = select_window_type(atten_stop)
    filter_order = calculate_filter_order(win_type, trans_band, samp_freq)
    norm_cutoff1, norm_cutoff2 = compute_normalized_cutoffs(filt_type, samp_freq, trans_band, cutoff1, cutoff2)
    filt_inds, filt_vals = design_fir_filter(filt_type, win_type, filter_order, norm_cutoff1, norm_cutoff2)
    
    if coeff_file:
        # Test filter coefficients
        ref_inds, ref_vals = load_signal_data_fir(coeff_file)
        ax.clear()
        ax.stem(filt_inds, filt_vals, basefmt=" ", linefmt='b-', markerfmt='bo', label='Generated')
        ax.stem(ref_inds, ref_vals, basefmt=" ", linefmt='r-', markerfmt='rx', label='Expected')
        ax.set_title(f"{test_name} - Filter Coefficients")
        ax.legend()
        ax.grid(True)
        canvas.draw()
        
        if validate_fir_signals(coeff_file, filt_inds, filt_vals):
            messagebox.showinfo(test_name, "Test PASSED - Coefficients Match!")
        else:
            messagebox.showwarning(test_name, "Test FAILED - Coefficients Mismatch!")
    
    elif sig_file and ref_file:
        # Test filtered signal
        sig_inds, sig_vals = load_signal_data_fir(sig_file)
        ref_inds, ref_vals = load_signal_data_fir(ref_file)
        
        if use_fourier:
            actual_vals = perform_fast_conv(sig_vals, filt_vals)
            actual_inds = list(range(len(actual_vals)))
        else:
            actual_inds, actual_vals = convolution(sig_inds, sig_vals, filt_inds, filt_vals)
        
        ax.clear()
        ax.plot(actual_inds, actual_vals, 'b-', label='Generated', alpha=0.7)
        ax.plot(ref_inds, ref_vals, 'r--', label='Expected', alpha=0.7)
        ax.set_title(f"{test_name} - Filtered Signal")
        ax.legend()
        ax.grid(True)
        canvas.draw()
        
        if validate_fir_signals(ref_file, actual_inds, actual_vals):
            messagebox.showinfo(test_name, "Test PASSED - Signals Match!")
        else:
            messagebox.showwarning(test_name, "Test FAILED - Signals Mismatch!")

# Test buttons
fir_test_row1 = tk.Frame(fir_test_frame); fir_test_row1.pack(fill='x', pady=2)
tk.Label(fir_test_row1, text="Low Pass:").pack(side='left', padx=4)
tk.Button(fir_test_row1, text="Test 1 (Coeffs)", command=lambda: run_fir_test_case(
    "LP Test 1", "Low pass", 8000, 50, 1500, 0, 500,
    coeff_file="Testcase 1\\LPFCoefficients.txt")).pack(side='left', padx=2)
tk.Button(fir_test_row1, text="Test 2 (Conv)", command=lambda: run_fir_test_case(
    "LP Test 2", "Low pass", 8000, 50, 1500, 0, 500,
    sig_file="Testcase 2\\ecg400.txt",
    ref_file="Testcase 2\\ecg_low_pass_filtered.txt")).pack(side='left', padx=2)
tk.Button(fir_test_row1, text="Test 2 (Fourier)", command=lambda: run_fir_test_case(
    "LP Test 2 Fourier", "Low pass", 8000, 50, 1500, 0, 500,
    sig_file="Testcase 2\\ecg400.txt",
    ref_file="Testcase 2\\ecg_low_pass_filtered.txt", use_fourier=True)).pack(side='left', padx=2)

fir_test_row2 = tk.Frame(fir_test_frame); fir_test_row2.pack(fill='x', pady=2)
tk.Label(fir_test_row2, text="High Pass:").pack(side='left', padx=4)
tk.Button(fir_test_row2, text="Test 3 (Coeffs)", command=lambda: run_fir_test_case(
    "HP Test 3", "High pass", 8000, 70, 1500, 0, 500,
    coeff_file="Testcase 3\\HPFCoefficients.txt")).pack(side='left', padx=2)
tk.Button(fir_test_row2, text="Test 4 (Conv)", command=lambda: run_fir_test_case(
    "HP Test 4", "High pass", 8000, 70, 1500, 0, 500,
    sig_file="Testcase 4\\ecg400.txt",
    ref_file="Testcase 4\\ecg_high_pass_filtered.txt")).pack(side='left', padx=2)
tk.Button(fir_test_row2, text="Test 4 (Fourier)", command=lambda: run_fir_test_case(
    "HP Test 4 Fourier", "High pass", 8000, 70, 1500, 0, 500,
    sig_file="Testcase 4\\ecg400.txt",
    ref_file="Testcase 4\\ecg_high_pass_filtered.txt", use_fourier=True)).pack(side='left', padx=2)

fir_test_row3 = tk.Frame(fir_test_frame); fir_test_row3.pack(fill='x', pady=2)
tk.Label(fir_test_row3, text="Band Pass:").pack(side='left', padx=4)
tk.Button(fir_test_row3, text="Test 5 (Coeffs)", command=lambda: run_fir_test_case(
    "BP Test 5", "Band pass", 1000, 60, 150, 250, 50,
    coeff_file="Testcase 5\\BPFCoefficients.txt")).pack(side='left', padx=2)
tk.Button(fir_test_row3, text="Test 6 (Conv)", command=lambda: run_fir_test_case(
    "BP Test 6", "Band pass", 1000, 60, 150, 250, 50,
    sig_file="Testcase 6\\ecg400.txt",
    ref_file="Testcase 6\\ecg_band_pass_filtered.txt")).pack(side='left', padx=2)
tk.Button(fir_test_row3, text="Test 6 (Fourier)", command=lambda: run_fir_test_case(
    "BP Test 6 Fourier", "Band pass", 1000, 60, 150, 250, 50,
    sig_file="Testcase 6\\ecg400.txt",
    ref_file="Testcase 6\\ecg_band_pass_filtered.txt", use_fourier=True)).pack(side='left', padx=2)

fir_test_row4 = tk.Frame(fir_test_frame); fir_test_row4.pack(fill='x', pady=2)
tk.Label(fir_test_row4, text="Band Stop:").pack(side='left', padx=4)
tk.Button(fir_test_row4, text="Test 7 (Coeffs)", command=lambda: run_fir_test_case(
    "BS Test 7", "Band stop", 1000, 60, 150, 250, 50,
    coeff_file="Testcase 7\\BSFCoefficients.txt")).pack(side='left', padx=2)
tk.Button(fir_test_row4, text="Test 8 (Conv)", command=lambda: run_fir_test_case(
    "BS Test 8", "Band stop", 1000, 60, 150, 250, 50,
    sig_file="Testcase 8\\ecg400.txt",
    ref_file="Testcase 8\\ecg_band_stop_filtered.txt")).pack(side='left', padx=2)
tk.Button(fir_test_row4, text="Test 8 (Fourier)", command=lambda: run_fir_test_case(
    "BS Test 8 Fourier", "Band stop", 1000, 60, 150, 250, 50,
    sig_file="Testcase 8\\ecg400.txt",
    ref_file="Testcase 8\\ecg_band_stop_filtered.txt", use_fourier=True)).pack(side='left', padx=2)


# ---------------------- End GUI building ----------------------
if __name__ == "__main__":
    root.mainloop()
