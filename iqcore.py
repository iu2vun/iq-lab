"""
iqcore — I/O e DSP per segnali IQ da SDR.

Formati supportati (lettura e scrittura):
    cs8   : complex signed 8-bit interleaved  (I0,Q0,I1,Q1,...)  int8
    cs16  : complex signed 16-bit interleaved (little-endian)    int16
    cu8   : complex UNSIGNED 8-bit (formato nativo RTL-SDR)      uint8, offset 127.5
    cf32  : complex float32 interleaved (formato "grezzo" GNU Radio)
    wav   : WAV stereo  (canale L = I, canale R = Q)
    csv   : due colonne  I,Q  (con o senza intestazione)

Nessuna dipendenza da PyQt/SoapySDR: solo numpy + scipy.
Modulo testabile in modo headless.
"""

from __future__ import annotations

import os
import numpy as np
from scipy import signal as sps
from scipy.io import wavfile

# ---------------------------------------------------------------------------
# Formati
# ---------------------------------------------------------------------------

RAW_FORMATS = ("cs8", "cs16", "cu8", "cf32")   # nessun sample-rate incorporato
ALL_FORMATS = RAW_FORMATS + ("wav", "csv")

# fattori di normalizzazione verso float in [-1, 1]
_INT8_SCALE = 127.0
_INT16_SCALE = 32767.0


def format_from_path(path: str) -> str:
    """Deduce il formato dall'estensione del file."""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mapping = {
        "cs8": "cs8", "sc8": "cs8", "c8": "cs8",
        "cs16": "cs16", "sc16": "cs16", "c16": "cs16",
        "cu8": "cu8", "uc8": "cu8",
        "cf32": "cf32", "fc32": "cf32", "cfile": "cf32", "raw": "cf32",
        "wav": "wav",
        "csv": "csv", "txt": "csv",
    }
    return mapping.get(ext, "cf32")


# ---------------------------------------------------------------------------
# Lettura
# ---------------------------------------------------------------------------

def read_iq(path: str, fmt: str | None = None) -> tuple[np.ndarray, float | None]:
    """
    Legge un file IQ e restituisce (samples_complex64, sample_rate).

    Per i formati grezzi (cs8/cs16/cu8/cf32) e csv, sample_rate = None:
    va fornito dall'utente. Per il WAV, il sample rate è quello del file.
    """
    if fmt is None:
        fmt = format_from_path(path)
    fmt = fmt.lower()

    if fmt == "cs8":
        raw = np.fromfile(path, dtype=np.int8).astype(np.float32) / _INT8_SCALE
        return _interleaved_to_complex(raw), None

    if fmt == "cu8":
        raw = (np.fromfile(path, dtype=np.uint8).astype(np.float32) - 127.5) / 127.5
        return _interleaved_to_complex(raw), None

    if fmt == "cs16":
        raw = np.fromfile(path, dtype="<i2").astype(np.float32) / _INT16_SCALE
        return _interleaved_to_complex(raw), None

    if fmt == "cf32":
        raw = np.fromfile(path, dtype="<f4").astype(np.float32)
        return _interleaved_to_complex(raw), None

    if fmt == "wav":
        return _read_wav(path)

    if fmt == "csv":
        return _read_csv(path), None

    raise ValueError(f"Formato non supportato: {fmt}")


def _interleaved_to_complex(raw: np.ndarray) -> np.ndarray:
    if raw.size % 2:
        raw = raw[:-1]  # scarta campione spaiato
    return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)


def _read_wav(path: str) -> tuple[np.ndarray, float]:
    fs, data = wavfile.read(path)
    data = np.asarray(data)
    # normalizza secondo il dtype
    if data.dtype == np.int16:
        data = data.astype(np.float32) / _INT16_SCALE
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483647.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    else:  # float32 / float64
        data = data.astype(np.float32)

    if data.ndim == 1:
        # mono: interpretato come solo I (Q = 0)
        x = data.astype(np.float32) + 0j
    else:
        x = data[:, 0] + 1j * data[:, 1]
    return x.astype(np.complex64), float(fs)


def _read_csv(path: str) -> np.ndarray:
    """CSV robusto: due colonne I,Q; salta intestazioni/commenti."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(";", ",").replace("\t", ",").split(",")
            if len(parts) < 2:
                continue
            try:
                i = float(parts[0])
                q = float(parts[1])
            except ValueError:
                continue  # riga di intestazione
            rows.append((i, q))
    if not rows:
        raise ValueError("CSV vuoto o senza colonne I,Q valide")
    arr = np.asarray(rows, dtype=np.float32)
    return (arr[:, 0] + 1j * arr[:, 1]).astype(np.complex64)


# ---------------------------------------------------------------------------
# Scrittura
# ---------------------------------------------------------------------------

def write_iq(path: str, x: np.ndarray, fmt: str | None = None,
             sample_rate: float | None = None) -> None:
    """
    Scrive campioni complessi su file nel formato indicato.
    x va inteso in scala [-1, 1] (parte reale/immaginaria).
    """
    if fmt is None:
        fmt = format_from_path(path)
    fmt = fmt.lower()
    x = np.asarray(x).astype(np.complex64)

    if fmt == "cs8":
        _write_interleaved_int(path, x, np.int8, _INT8_SCALE)
    elif fmt == "cu8":
        inter = _complex_to_interleaved(x)
        np.clip(np.round(inter * 127.5 + 127.5), 0, 255).astype(np.uint8).tofile(path)
    elif fmt == "cs16":
        _write_interleaved_int(path, x, "<i2", _INT16_SCALE)
    elif fmt == "cf32":
        _complex_to_interleaved(x).astype("<f4").tofile(path)
    elif fmt == "wav":
        if sample_rate is None:
            raise ValueError("Il formato WAV richiede sample_rate")
        stereo = np.column_stack([x.real, x.imag])
        pcm = np.clip(np.round(stereo * _INT16_SCALE), -32768, 32767).astype(np.int16)
        wavfile.write(path, int(sample_rate), pcm)
    elif fmt == "csv":
        header = "I,Q"
        if sample_rate:
            header = f"# sample_rate={sample_rate}\nI,Q"
        np.savetxt(path, np.column_stack([x.real, x.imag]),
                   delimiter=",", header=header, comments="", fmt="%.7g")
    else:
        raise ValueError(f"Formato non supportato: {fmt}")


def _complex_to_interleaved(x: np.ndarray) -> np.ndarray:
    inter = np.empty(x.size * 2, dtype=np.float32)
    inter[0::2] = x.real
    inter[1::2] = x.imag
    return inter


def _write_interleaved_int(path, x, dtype, scale):
    inter = _complex_to_interleaved(x)
    lim = scale
    np.clip(np.round(inter * scale), -lim - 1, lim).astype(dtype).tofile(path)


# ---------------------------------------------------------------------------
# DSP — Spettro (FFT / PSD)
# ---------------------------------------------------------------------------

def compute_spectrum(x: np.ndarray, fs: float, fc: float = 0.0,
                     nfft: int = 4096, window: str = "hann",
                     averages: int = 8, ref_db: float = 0.0):
    """
    Spettro di ampiezza in dBFS (0 dBFS = tono complesso a fondo scala).

    Ritorna (freqs_Hz, power_dB). freqs è centrato su fc.
    Media su più segmenti (Welch-like) per ridurre il rumore.
    """
    x = np.asarray(x).astype(np.complex64)
    n = len(x)
    if n < 2:
        return np.array([fc]), np.array([-200.0])
    nfft = int(min(nfft, n))
    win = sps.get_window(window, nfft, fftbins=True).astype(np.float32)
    win_sum = np.sum(win)

    nseg = max(1, min(int(averages), n // nfft))
    acc = np.zeros(nfft, dtype=np.float64)
    for k in range(nseg):
        seg = x[k * nfft:(k + 1) * nfft] * win
        X = np.fft.fftshift(np.fft.fft(seg, nfft)) / win_sum
        acc += np.abs(X) ** 2
    psd = acc / nseg
    power_db = 10.0 * np.log10(psd + 1e-20) + ref_db

    freqs = fc + np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))
    return freqs.astype(np.float64), power_db.astype(np.float64)


# ---------------------------------------------------------------------------
# DSP — Zero-span (potenza vs tempo)
# ---------------------------------------------------------------------------

def compute_zero_span(x: np.ndarray, fs: float, offset: float = 0.0,
                      rbw: float | None = None, ref_db: float = 0.0,
                      max_points: int = 4000):
    """
    Modalità zero-span di un analizzatore di spettro: potenza vs tempo
    a una frequenza fissa.

    offset : Hz rispetto al centro (seleziona una portante nella banda)
    rbw    : larghezza di banda di risoluzione (Hz). Applica un passa-basso
             a rbw/2 dopo aver traslato la portante a banda base.
    Ritorna (t_s, power_dB).
    """
    x = np.asarray(x).astype(np.complex64)
    n = len(x)
    if n == 0:
        return np.array([0.0]), np.array([-200.0])

    t = np.arange(n) / fs
    y = x
    if offset:
        y = y * np.exp(-2j * np.pi * offset * t).astype(np.complex64)

    if rbw and rbw > 0:
        wn = (rbw / 2.0) / (fs / 2.0)
        wn = float(min(max(wn, 1e-4), 0.99))
        b, a = sps.butter(4, wn)
        y = sps.filtfilt(b, a, y)

    p_lin = np.abs(y) ** 2
    # decimazione per il display: envelope di picco per blocco
    if n > max_points:
        step = n // max_points
        m = (n // step) * step
        blocks = p_lin[:m].reshape(-1, step)
        p_disp = blocks.max(axis=1)
        t_disp = t[:m:step][: p_disp.size]
    else:
        p_disp = p_lin
        t_disp = t

    power_db = 10.0 * np.log10(p_disp + 1e-20) + ref_db
    return t_disp.astype(np.float64), power_db.astype(np.float64)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def dbfs_to_dbm(db_offset: float) -> float:
    """Placeholder: l'offset dBFS->dBm dipende dalla calibrazione dello strumento."""
    return db_offset


def estimate_peak(freqs: np.ndarray, power_db: np.ndarray) -> tuple[float, float]:
    """Ritorna (frequenza_del_picco, livello_dB)."""
    i = int(np.argmax(power_db))
    return float(freqs[i]), float(power_db[i])
