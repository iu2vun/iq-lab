#!/usr/bin/env python3
"""
IQ Lab — Registratore e analizzatore RF per SDR.

Funzioni:
  * Cattura live da qualsiasi SDR supportata da SoapySDR
    (USRP, HackRF, PlutoSDR, RTL-SDR, LimeSDR, SDRplay, Airspy, FOBOS, ...).
  * Registrazione su file in formato selezionabile: cs8, cs16, cu8, cf32, wav, csv.
  * Caricamento e analisi di file IQ esistenti (cs8/cs16/cu8/cf32/wav/csv).
  * Visualizzazione live: FFT (spettro), Zero-span (potenza vs tempo), Waterfall.

GUI reattiva con PyQt + pyqtgraph.

Avvio:  python iq_lab.py
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

import iqcore

# --- compatibilità enum PyQt5 / PyQt6 (in PyQt6 sono "scoped") ----------------
_DASH = getattr(getattr(QtCore.Qt, "PenStyle", QtCore.Qt), "DashLine")

# --- SoapySDR opzionale: l'app parte comunque in modalità "solo file" ---------
try:
    import SoapySDR
    from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32
    HAVE_SOAPY = True
except Exception:  # pragma: no cover
    HAVE_SOAPY = False


# =============================================================================
# Thread di cattura SDR
# =============================================================================
class CaptureThread(QtCore.QThread):
    block = QtCore.Signal(object)      # numpy complex64
    error = QtCore.Signal(str)
    started_ok = QtCore.Signal()

    def __init__(self, args: dict, fs: float, fc: float, gain: float,
                 agc: bool, antenna: str | None, block_size: int = 262144):
        super().__init__()
        self.args = args
        self.fs = fs
        self.fc = fc
        self.gain = gain
        self.agc = agc
        self.antenna = antenna
        self.block_size = int(block_size)
        self._running = False

    def stop(self):
        self._running = False

    def run(self):
        if not HAVE_SOAPY:
            self.error.emit("SoapySDR non installato.")
            return
        dev = stream = None
        try:
            dev = SoapySDR.Device(self.args)
            dev.setSampleRate(SOAPY_SDR_RX, 0, float(self.fs))
            dev.setFrequency(SOAPY_SDR_RX, 0, float(self.fc))
            try:
                dev.setGainMode(SOAPY_SDR_RX, 0, bool(self.agc))
            except Exception:
                pass
            if not self.agc:
                try:
                    dev.setGain(SOAPY_SDR_RX, 0, float(self.gain))
                except Exception:
                    pass
            if self.antenna:
                try:
                    dev.setAntenna(SOAPY_SDR_RX, 0, self.antenna)
                except Exception:
                    pass

            stream = dev.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
            dev.activateStream(stream)
            self.started_ok.emit()

            buff = np.empty(self.block_size, np.complex64)
            self._running = True
            while self._running:
                sr = dev.readStream(stream, [buff], len(buff), timeoutUs=1000000)
                n = sr.ret
                if n > 0:
                    self.block.emit(buff[:n].copy())
                elif n == SoapySDR.SOAPY_SDR_TIMEOUT:
                    continue
                elif n == SoapySDR.SOAPY_SDR_OVERFLOW:
                    continue
                elif n < 0:
                    # errore transitorio: piccola pausa e riprova
                    time.sleep(0.005)
        except Exception as exc:  # pragma: no cover
            self.error.emit(str(exc))
        finally:
            try:
                if stream is not None:
                    dev.deactivateStream(stream)
                    dev.closeStream(stream)
            except Exception:
                pass


# =============================================================================
# Finestra principale
# =============================================================================
class MainWindow(QtWidgets.QMainWindow):
    WATERFALL_ROWS = 220

    def __init__(self):
        super().__init__()
        self.setWindowTitle("IQ Lab — Registratore & Analizzatore RF")
        self.resize(1280, 820)

        # stato
        self.capture: CaptureThread | None = None
        self.source_mode = "file"           # 'live' | 'file'
        self.fs = 2.048e6
        self.fc = 100e6
        self.display_iq = np.zeros(0, np.complex64)
        self._recent = deque()              # blocchi live recenti
        self._recent_len = 0
        self._recording = False
        self._rec_blocks: list[np.ndarray] = []
        self._wf = None                     # buffer waterfall

        self._build_ui()
        self._refresh_devices()
        self._set_status("Pronto. Nessuna acquisizione in corso.")

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._on_tick)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        # ---- pannello controlli (sinistra) ----
        panel = QtWidgets.QWidget()
        panel.setMaximumWidth(330)
        form = QtWidgets.QVBoxLayout(panel)

        # sorgente
        form.addWidget(self._section("Sorgente"))
        self.device_combo = QtWidgets.QComboBox()
        btn_refresh = QtWidgets.QPushButton("↻")
        btn_refresh.setFixedWidth(34)
        btn_refresh.clicked.connect(self._refresh_devices)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.device_combo, 1)
        row.addWidget(btn_refresh)
        form.addLayout(row)

        self.btn_load = QtWidgets.QPushButton("Carica file IQ…")
        self.btn_load.clicked.connect(self._load_file)
        form.addWidget(self.btn_load)

        # parametri radio
        form.addWidget(self._section("Parametri"))
        grid = QtWidgets.QFormLayout()
        self.freq_spin = self._dspin(0.0, 8000.0, self.fc / 1e6, " MHz", 6)
        self.rate_spin = self._dspin(0.0, 100.0, self.fs / 1e6, " Msps", 6)
        self.gain_spin = self._dspin(0.0, 80.0, 30.0, " dB", 1)
        self.agc_chk = QtWidgets.QCheckBox("AGC (guadagno automatico)")
        self.ant_edit = QtWidgets.QLineEdit()
        self.ant_edit.setPlaceholderText("antenna (opz., es. RX2/LNAW)")
        grid.addRow("Frequenza:", self.freq_spin)
        grid.addRow("Sample rate:", self.rate_spin)
        grid.addRow("Guadagno:", self.gain_spin)
        grid.addRow("", self.agc_chk)
        grid.addRow("Antenna:", self.ant_edit)
        form.addLayout(grid)

        self.btn_start = QtWidgets.QPushButton("▶ Avvia acquisizione")
        self.btn_start.clicked.connect(self._toggle_capture)
        form.addWidget(self.btn_start)

        # registrazione
        form.addWidget(self._section("Registrazione"))
        self.fmt_combo = QtWidgets.QComboBox()
        self.fmt_combo.addItems(["cs16", "cs8", "cu8", "cf32", "wav", "csv"])
        grid2 = QtWidgets.QFormLayout()
        grid2.addRow("Formato file:", self.fmt_combo)
        self.rec_secs = self._dspin(0.0, 3600.0, 0.0, " s", 1)
        grid2.addRow("Durata (0=man.):", self.rec_secs)
        form.addLayout(grid2)
        self.btn_rec = QtWidgets.QPushButton("● Registra")
        self.btn_rec.setCheckable(True)
        self.btn_rec.clicked.connect(self._toggle_record)
        form.addWidget(self.btn_rec)
        self.btn_save = QtWidgets.QPushButton("Salva buffer corrente…")
        self.btn_save.clicked.connect(self._save_buffer)
        form.addWidget(self.btn_save)

        # analisi
        form.addWidget(self._section("Analisi"))
        grid3 = QtWidgets.QFormLayout()
        self.nfft_combo = QtWidgets.QComboBox()
        self.nfft_combo.addItems(["1024", "2048", "4096", "8192", "16384", "32768"])
        self.nfft_combo.setCurrentText("4096")
        self.win_combo = QtWidgets.QComboBox()
        self.win_combo.addItems(["hann", "blackman", "hamming", "flattop", "boxcar"])
        self.avg_spin = self._ispin(1, 200, 8)
        self.ref_spin = self._dspin(-200.0, 200.0, 0.0, " dB", 1)
        grid3.addRow("FFT size:", self.nfft_combo)
        grid3.addRow("Finestra:", self.win_combo)
        grid3.addRow("Medie:", self.avg_spin)
        grid3.addRow("Rif. (offset dB):", self.ref_spin)
        form.addLayout(grid3)

        form.addWidget(self._section("Zero-span"))
        grid4 = QtWidgets.QFormLayout()
        self.zs_offset = self._dspin(-50.0, 50.0, 0.0, " kHz", 3)
        self.zs_rbw = self._dspin(0.0, 10000.0, 0.0, " kHz", 3)
        grid4.addRow("Offset:", self.zs_offset)
        grid4.addRow("RBW (0=off):", self.zs_rbw)
        form.addLayout(grid4)

        for w in (self.nfft_combo, self.win_combo, self.ref_spin,
                  self.zs_offset, self.zs_rbw):
            (w.currentTextChanged if hasattr(w, "currentTextChanged")
             else w.valueChanged).connect(self._replot_if_file)
        self.avg_spin.valueChanged.connect(self._replot_if_file)

        form.addStretch(1)
        root.addWidget(panel)

        # ---- grafici (destra) ----
        tabs = QtWidgets.QTabWidget()
        root.addWidget(tabs, 1)

        # tab 1: spettro + zero-span
        plots = pg.GraphicsLayoutWidget()
        self.p_spec = plots.addPlot(row=0, col=0, title="Spettro (FFT)")
        self.p_spec.setLabel("bottom", "Frequenza", units="Hz")
        self.p_spec.setLabel("left", "Potenza", units="dB")
        self.p_spec.showGrid(x=True, y=True, alpha=0.3)
        self.curve_spec = self.p_spec.plot(pen=pg.mkPen("#33d17a", width=1))
        self.peak_line = pg.InfiniteLine(angle=90, movable=False,
                                         pen=pg.mkPen("#f6d32d", style=_DASH))
        self.p_spec.addItem(self.peak_line)
        self.peak_text = pg.TextItem(color="#f6d32d", anchor=(0, 1))
        self.p_spec.addItem(self.peak_text)

        self.p_zs = plots.addPlot(row=1, col=0, title="Zero-span (potenza vs tempo)")
        self.p_zs.setLabel("bottom", "Tempo", units="s")
        self.p_zs.setLabel("left", "Potenza", units="dB")
        self.p_zs.showGrid(x=True, y=True, alpha=0.3)
        self.curve_zs = self.p_zs.plot(pen=pg.mkPen("#62a0ea", width=1))
        tabs.addTab(plots, "Spettro + Zero-span")

        # tab 2: waterfall
        wf_widget = pg.GraphicsLayoutWidget()
        self.p_wf = wf_widget.addPlot(title="Waterfall")
        self.p_wf.setLabel("bottom", "Frequenza", units="Hz")
        self.p_wf.setLabel("left", "Tempo (righe)")
        self.img_wf = pg.ImageItem()
        self.p_wf.addItem(self.img_wf)
        try:
            self.img_wf.setColorMap(pg.colormap.get("inferno"))
        except Exception:
            pass
        tabs.addTab(wf_widget, "Waterfall")

        self.status = self.statusBar()

    def _section(self, text):
        lbl = QtWidgets.QLabel(text)
        f = lbl.font()
        f.setBold(True)
        lbl.setFont(f)
        return lbl

    def _dspin(self, lo, hi, val, suffix="", decimals=3):
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setValue(val)
        s.setSuffix(suffix)
        return s

    def _ispin(self, lo, hi, val):
        s = QtWidgets.QSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    def _set_status(self, text):
        self.statusBar().showMessage(text)

    # -------------------------------------------------------------- dispositivi
    def _refresh_devices(self):
        self.device_combo.clear()
        if not HAVE_SOAPY:
            self.device_combo.addItem("SoapySDR non installato — solo file", None)
            return
        try:
            devs = SoapySDR.Device.enumerate()
        except Exception as exc:
            self.device_combo.addItem(f"Errore enumerazione: {exc}", None)
            return
        if not devs:
            self.device_combo.addItem("Nessuna SDR trovata", None)
            return
        for d in devs:
            label = d.get("label") or d.get("driver") or str(dict(d))
            self.device_combo.addItem(label, dict(d))

    # -------------------------------------------------------------- cattura
    def _toggle_capture(self):
        if self.capture and self.capture.isRunning():
            self._stop_capture()
        else:
            self._start_capture()

    def _start_capture(self):
        args = self.device_combo.currentData()
        if args is None:
            self._warn("Nessun dispositivo SDR selezionato/disponibile.")
            return
        self.fs = self.rate_spin.value() * 1e6
        self.fc = self.freq_spin.value() * 1e6
        if self.fs <= 0:
            self._warn("Sample rate non valido.")
            return

        self._recent.clear()
        self._recent_len = 0
        self._wf = None

        self.capture = CaptureThread(
            args=args, fs=self.fs, fc=self.fc,
            gain=self.gain_spin.value(), agc=self.agc_chk.isChecked(),
            antenna=self.ant_edit.text().strip() or None,
        )
        self.capture.block.connect(self._on_block)
        self.capture.error.connect(self._on_capture_error)
        self.capture.started_ok.connect(
            lambda: self._set_status(f"Acquisizione a {self.fc/1e6:.4f} MHz, "
                                     f"{self.fs/1e6:.3f} Msps"))
        self.source_mode = "live"
        self.capture.start()
        self.btn_start.setText("■ Ferma acquisizione")
        self.timer.start(60)

    def _stop_capture(self):
        self.timer.stop()
        if self.capture:
            self.capture.stop()
            self.capture.wait(2000)
            self.capture = None
        if self._recording:
            self._finish_recording()
        self.btn_start.setText("▶ Avvia acquisizione")
        self._set_status("Acquisizione fermata.")

    def _on_capture_error(self, msg):
        self._stop_capture()
        self._warn(f"Errore SDR: {msg}")

    def _on_block(self, block: np.ndarray):
        # buffer rolling per display (~ ultimi 2 secondi o 4 Ms)
        self._recent.append(block)
        self._recent_len += block.size
        cap = int(max(self.fs * 2, 1 << 21))
        while self._recent_len - self._recent[0].size > cap and len(self._recent) > 1:
            self._recent_len -= self._recent.popleft().size
        # registrazione
        if self._recording:
            self._rec_blocks.append(block)
            if self.rec_secs.value() > 0:
                got = sum(b.size for b in self._rec_blocks) / self.fs
                if got >= self.rec_secs.value():
                    self._finish_recording()

    def _on_tick(self):
        if self.source_mode != "live" or not self._recent:
            return
        x = np.concatenate(self._recent)
        self.display_iq = x
        self._update_plots(x, self.fs, self.fc, push_waterfall=True)

    # -------------------------------------------------------------- file
    def _load_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Apri file IQ", "",
            "IQ (*.cs8 *.sc8 *.cs16 *.sc16 *.cu8 *.cf32 *.raw *.wav *.csv *.txt);;Tutti (*)")
        if not path:
            return
        fmt = iqcore.format_from_path(path)
        try:
            x, fs = iqcore.read_iq(path, fmt)
        except Exception as exc:
            self._warn(f"Impossibile leggere il file: {exc}")
            return

        if fs is None:
            fs = self.rate_spin.value() * 1e6
            self._set_status(f"{os.path.basename(path)} [{fmt}] — "
                             f"sample rate non nel file: uso {fs/1e6:.3f} Msps "
                             f"(modifica il campo 'Sample rate' e ricarica se serve)")
        else:
            self.rate_spin.setValue(fs / 1e6)
            self._set_status(f"{os.path.basename(path)} [{fmt}] — "
                             f"{len(x)} campioni, fs={fs/1e6:.3f} Msps")

        if self.capture and self.capture.isRunning():
            self._stop_capture()
        self.source_mode = "file"
        self.fs = fs
        self.fc = self.freq_spin.value() * 1e6
        self.display_iq = x
        self._wf = None
        self._update_plots(x, self.fs, self.fc, push_waterfall=True, full_waterfall=True)

    def _replot_if_file(self):
        if self.source_mode == "file" and self.display_iq.size:
            self.fc = self.freq_spin.value() * 1e6
            self._update_plots(self.display_iq, self.fs, self.fc,
                               push_waterfall=True, full_waterfall=True)

    # -------------------------------------------------------------- registrazione
    def _toggle_record(self):
        if self.btn_rec.isChecked():
            if self.source_mode != "live" or not (self.capture and self.capture.isRunning()):
                self.btn_rec.setChecked(False)
                self._warn("Avvia prima l'acquisizione live.")
                return
            self._rec_blocks = []
            self._recording = True
            self.btn_rec.setText("● Registrazione…")
            self._set_status("Registrazione in corso.")
        else:
            self._finish_recording()

    def _finish_recording(self):
        self._recording = False
        self.btn_rec.setChecked(False)
        self.btn_rec.setText("● Registra")
        if not self._rec_blocks:
            self._set_status("Nessun campione registrato.")
            return
        data = np.concatenate(self._rec_blocks)
        self._rec_blocks = []
        fmt = self.fmt_combo.currentText()
        self._write_dialog(data, fmt)

    def _save_buffer(self):
        if self.display_iq.size == 0:
            self._warn("Nessun dato da salvare.")
            return
        self._write_dialog(self.display_iq, self.fmt_combo.currentText())

    def _write_dialog(self, data, fmt):
        default = f"capture_{time.strftime('%Y%m%d_%H%M%S')}.{fmt}"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Salva IQ", default, f"{fmt} (*.{fmt});;Tutti (*)")
        if not path:
            return
        try:
            iqcore.write_iq(path, data, fmt, sample_rate=self.fs)
            self._set_status(f"Salvati {len(data)} campioni in {os.path.basename(path)} [{fmt}]")
        except Exception as exc:
            self._warn(f"Errore salvataggio: {exc}")

    # -------------------------------------------------------------- plotting
    def _update_plots(self, x, fs, fc, push_waterfall=False, full_waterfall=False):
        if x.size < 8:
            return
        nfft = int(self.nfft_combo.currentText())
        win = self.win_combo.currentText()
        avg = self.avg_spin.value()
        ref = self.ref_spin.value()

        freqs, pdb = iqcore.compute_spectrum(x, fs, fc, nfft, win, avg, ref)
        self.curve_spec.setData(freqs, pdb)
        pf, pl = iqcore.estimate_peak(freqs, pdb)
        self.peak_line.setValue(pf)
        self.peak_text.setText(f"{pf/1e6:.4f} MHz\n{pl:.1f} dB")
        self.peak_text.setPos(pf, pl)

        offset = self.zs_offset.value() * 1e3
        rbw = self.zs_rbw.value() * 1e3
        t, zs = iqcore.compute_zero_span(x, fs, offset, rbw if rbw > 0 else None, ref)
        self.curve_zs.setData(t, zs)

        if push_waterfall:
            self._push_waterfall(freqs, pdb, fc, fs, full=full_waterfall)

    def _push_waterfall(self, freqs, pdb, fc, fs, full=False):
        n = len(pdb)
        if self._wf is None or self._wf.shape[1] != n:
            self._wf = np.full((self.WATERFALL_ROWS, n), -120.0, np.float32)
        self._wf = np.roll(self._wf, 1, axis=0)
        self._wf[0, :] = pdb
        self.img_wf.setImage(self._wf.T, autoLevels=True)
        # scala assi in frequenza
        self.img_wf.setRect(QtCore.QRectF(freqs[0], 0,
                                          freqs[-1] - freqs[0], self.WATERFALL_ROWS))

    # -------------------------------------------------------------- util
    def _warn(self, msg):
        self._set_status(msg)
        QtWidgets.QMessageBox.warning(self, "IQ Lab", msg)

    def closeEvent(self, ev):
        self._stop_capture()
        ev.accept()


def main():
    pg.setConfigOptions(antialias=True, background="#1a1a1a", foreground="#dddddd")
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    if not HAVE_SOAPY:
        msg = ("SoapySDR non trovato: modalita' solo-file attiva "
               "(carica un file IQ per analizzarlo).")
        win._set_status(msg)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
