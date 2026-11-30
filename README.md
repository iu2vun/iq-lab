# IQ Lab — Registratore & Analizzatore RF per SDR

Strumento da banco per catturare, registrare e analizzare segnali IQ da qualsiasi
SDR supportata da **SoapySDR**, con visualizzazione live di **FFT (spettro)**,
**Zero-span (potenza vs tempo)** e **Waterfall**.

## Funzioni

- **Cattura live** da USRP, HackRF, PlutoSDR, RTL-SDR, LimeSDR, SDRplay, Airspy,
  FOBOS, LibreSDR e qualunque altra SDR con un driver SoapySDR.
- **Registrazione su file** in formato selezionabile: `cs8`, `cs16`, `cu8`, `cf32`, `wav`, `csv`.
- **Analisi da file** di IQ esistenti negli stessi formati.
- **FFT** con dimensione, finestra e medie configurabili; marker di picco automatico.
- **Zero-span** con offset di frequenza e RBW (filtro passa-basso) regolabili.
- **Waterfall** a scorrimento.

## Installazione

### 1. Parte Python (sempre necessaria)
```bash
pip install numpy scipy pyqtgraph PyQt5
```
Con questa sola parte l'app si avvia in **modalità solo-file**: puoi caricare e
analizzare file IQ, ma non catturare dal vivo.

### 2. SoapySDR + driver (per la cattura live)
SoapySDR **non** si installa con pip: serve il pacchetto di sistema più i moduli
del driver della tua SDR, e i binding Python.

**Windows** — il modo più semplice è [PothosSDR](https://github.com/pothosware/PothosSDR/wiki)
(installer che include SoapySDR, i driver comuni e i binding Python), oppure conda:
```bash
conda install -c conda-forge soapysdr soapysdr-module-all
```

**Linux (Debian/Ubuntu)**
```bash
sudo apt install python3-soapysdr soapysdr-module-all
```

**macOS (Homebrew)**
```bash
brew install soapysdr
```

Moduli driver per le SDR più comuni (se non già inclusi):
`soapysdr-module-rtlsdr`, `soapysdr-module-hackrf`, `soapysdr-module-uhd` (USRP),
`soapysdr-module-plutosdr`, `soapysdr-module-lms7` (LimeSDR), `soapysdr-module-sdrplay`,
`soapysdr-module-airspy`.

Verifica che tutto sia visibile:
```bash
SoapySDRUtil --find
```

## Avvio
```bash
python iq_lab.py
```

## Uso rapido

1. Seleziona la SDR dal menù a tendina (premi ↻ per riscansionare).
2. Imposta **Frequenza**, **Sample rate**, **Guadagno** (o attiva l'AGC).
3. Premi **▶ Avvia acquisizione**: spettro, zero-span e waterfall si aggiornano dal vivo.
4. Per registrare: scegli il **Formato file**, eventualmente una **durata**, poi **● Registra**.
   Con durata 0 la registrazione è manuale (ripremi per fermare e salvare).
5. **Salva buffer corrente** salva ciò che è a schermo.
6. **Carica file IQ…** apre un file esistente per l'analisi. Per i formati grezzi
   (cs8/cs16/cu8/cf32) e csv imposta prima il **Sample rate** corretto.

### Zero-span
Imposta **Offset** per spostarti su una portante all'interno della banda catturata e
**RBW** per applicare un filtro di risoluzione: il grafico mostra la potenza di quella
portante nel tempo (utile per burst, ON/OFF, modulazioni d'ampiezza, stabilità).

## Note sui formati

| Formato | Tipo | Sample rate nel file |
|---------|------|----------------------|
| `cs8`   | complex int8 interleaved | no |
| `cs16`  | complex int16 interleaved (LE) | no |
| `cu8`   | complex uint8 (nativo RTL-SDR) | no |
| `cf32`  | complex float32 interleaved (GNU Radio) | no |
| `wav`   | WAV stereo (L=I, R=Q) | sì |
| `csv`   | due colonne `I,Q` | no |

I livelli sono in **dBFS** (0 dB = tono complesso a fondo scala). Per leggere in
**dBm** inserisci l'offset di calibrazione del tuo setup nel campo *Rif. (offset dB)*.

## Struttura

- `iqcore.py` — I/O dei formati + DSP (FFT, zero-span). Nessuna dipendenza GUI/SDR.
- `iq_lab.py` — interfaccia pyqtgraph + cattura SoapySDR.
