import streamlit as st
import numpy as np
import librosa
import pyloudnorm as pyln


st.title("Mix vs Reference")

file_a = st.file_uploader("Carica il tuo brano", type=["wav", "mp3", "aiff", "flac"])
file_b = st.file_uploader("Carica la reference", type=["wav", "mp3", "aiff", "flac"])

mostra_db = st.toggle("Mostra i valori precisi in dB", value=False)

# nome banda: (fmin, fmax)
bands = {
    "SUB (20-120 Hz)": (20, 120),
    "BASSI (120-250 Hz)": (120, 250),
    "MEDI BASSI (250-600 Hz)": (250, 600),
    "MEDI (600-2000 Hz)": (600, 2000),
    "MEDI ALTI (2-4 kHz)": (2000, 4000),
    "ALTI (4-8 kHz)": (4000, 8000),
    "ARIA (8-16 kHz)": (8000, 16000),
}

# nome banda: (termine se in eccesso, termine se in difetto)
termini = {
    "SUB (20-120 Hz)":         ("rumble", "light / leggero"),
    "BASSI (120-250 Hz)":      ("boomy", "thin / sottile"),
    "MEDI BASSI (250-600 Hz)": ("boxy", "empty / vuoto"),
    "MEDI (600-2000 Hz)":      ("nasale / honky", "distante"),
    "MEDI ALTI (2-4 kHz)":     ("harsh / stridulo", "muffled / opaco"),
    "ALTI (4-8 kHz)":          ("sibilante", "dark / scuro"),
    "ARIA (8-16 kHz)":         ("frizzy", "chiuso"),
}

# nome banda: (cosa c'è in quella zona, dove intervenire)
contenuto = {
    "SUB (20-120 Hz)": (
        "fondamentale di kick e 808, bassi sintetici, corpo del basso",
        "high-pass sugli strumenti che non servono lì, controlla kick vs basso (sidechain / EQ complementare)",
    ),
    "BASSI (120-250 Hz)": (
        "corpo di basso, kick (punch), chitarre, toms, voce maschile (calore)",
        "pulisci l'accumulo tra basso, chitarre e tastiere; shelf o bell stretta sulle tracce che si sovrappongono",
    ),
    "MEDI BASSI (250-600 Hz)": (
        "fango del mix: corpo di chitarre, piano, snare, voce, basso (armoniche)",
        "taglia sulle tracce di accompagnamento per fare spazio a voce e solista",
    ),
    "MEDI (600-2000 Hz)": (
        "presenza di voce, chitarre, snare, sintetizzatori, parte 'carnosa' del mix",
        "controlla voce e strumenti solisti; attenzione a risonanze nasali su voce e chitarre",
    ),
    "MEDI ALTI (2-4 kHz)": (
        "intelligibilità della voce, attacco di snare e kick, pick delle chitarre, consonanti",
        "lavora su voce e chitarre ritmiche; troppo qui stanca l'ascolto, poco toglie presenza",
    ),
    "ALTI (4-8 kHz)": (
        "sibilanti (s, t), hi-hat, piatti, definizione e dettaglio degli attacchi",
        "de-esser sulla voce, controlla hi-hat e piatti, saturazione leggera per dare definizione",
    ),
    "ARIA (8-16 kHz)": (
        "brillantezza, aria della voce, shimmer dei piatti, spazio dei riverberi",
        "high shelf sul bus master o sulla voce; occhio ai rumori e alla qualità dei file (mp3 tagliano qui)",
    ),
}


def suggerimento(nome, val, tolleranza=3.0):
    """Restituisce (descrizione, azione) oppure None se la banda è simile."""
    if abs(val) < tolleranza:
        return None
    eccesso, difetto = termini[nome]
    if val > 0:
        termine, azione = eccesso, "abbassa"   # troppa energia -> togli
    else:
        termine, azione = difetto, "alza"      # poca energia -> aggiungi
    intensita = "troppo" if abs(val) > 6 else "un po'"
    return f"{intensita} {termine}", azione


def livello_banda(S, freqs, fmin, fmax, mask):
    # somma l'energia della banda, poi converte in dB, poi mediana nel tempo
    idx = (freqs >= fmin) & (freqs <= fmax)
    return np.median(10 * np.log10(S[idx][:, mask].sum(axis=0) + 1e-12))


def crest(x, sr, finestra=3):
    # Crest calcolato su finestre da 3 secondi, poi MEDIANA:
    # un singolo picco isolato non falsa il risultato
    n = int(sr * finestra)
    valori = [20 * np.log10(np.max(np.abs(x[i:i+n])) + 1e-12)
              - 20 * np.log10(np.sqrt(np.mean(x[i:i+n] ** 2)) + 1e-12)
              for i in range(0, len(x) - n + 1, n)]
    return np.median(valori)


def to_mono(x):
    return x if x.ndim == 1 else np.mean(x, axis=0)


def stft_power(x, n_fft, hop):
    # Somma le potenze dei canali (coerente con il calcolo dei LUFS)
    x = np.atleast_2d(x)  # 2d perché l'audio può essere stereo o mono
    return sum(np.abs(librosa.stft(c, n_fft=n_fft, hop_length=hop)) ** 2 for c in x)


if file_a and file_b:
    a, sr = librosa.load(file_a, sr=None, mono=False)
    b, _ = librosa.load(file_b, sr=sr, mono=False)

    _, idx_a = librosa.effects.trim(to_mono(a), top_db=40)
    _, idx_b = librosa.effects.trim(to_mono(b), top_db=40)
    a = a[..., idx_a[0]:idx_a[1]]
    b = b[..., idx_b[0]:idx_b[1]]

    min_len = min(a.shape[-1], b.shape[-1])
    a, b = a[..., :min_len], b[..., :min_len]

    # ---------------- LOUDNESS ----------------
    st.subheader("Loudness")
    meter = pyln.Meter(sr)
    lufs_a = meter.integrated_loudness(a.T if a.ndim > 1 else a)
    lufs_b = meter.integrated_loudness(b.T if b.ndim > 1 else b)
    diff_lufs = lufs_a - lufs_b

    st.write(f"LUFS Mix: {lufs_a:.2f} LUFS")
    st.write(f"LUFS Reference: {lufs_b:.2f} LUFS")
    if diff_lufs > 1:
        st.write(f"Mix più forte di circa {diff_lufs:.1f} LUFS")
    elif diff_lufs < -1:
        st.write(f"Reference più forte di circa {abs(diff_lufs):.1f} LUFS")
    else:
        st.write(f"Loudness simile alla reference ({abs(diff_lufs):.1f} LUFS di differenza)")

    # normalizzo i due brani per generare consigli di EQ sensati
    target_lufs = -20.0
    a = a * (10 ** ((target_lufs - lufs_a) / 20))
    b = b * (10 ** ((target_lufs - lufs_b) / 20))

    n_fft, hop = 8192, 2048
    S_a = stft_power(a, n_fft, hop)
    S_b = stft_power(b, n_fft, hop)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # energia totale per ogni fetta; tengo solo le fette con abbastanza energia
    tot_a, tot_b = S_a.sum(axis=0), S_b.sum(axis=0)
    mask = (tot_a > tot_a.max() * 10 ** (-50 / 10)) & (tot_b > tot_b.max() * 10 ** (-50 / 10))

    # ---------------- EQ ----------------
    st.subheader("Consigli EQ")
    if np.any(mask):
        grezze = {nome: livello_banda(S_a, freqs, fmin, fmax, mask)
                        - livello_banda(S_b, freqs, fmin, fmax, mask)
                  for nome, (fmin, fmax) in bands.items()}
        # riferimento robusto: mediana di tutte le bande
        offset = np.median(list(grezze.values()))
        risultati = [(nome, d - offset) for nome, d in grezze.items()]

        trovato = False
        for nome, d in sorted(risultati, key=lambda r: -abs(r[1]))[:3]:
            sugg = suggerimento(nome, d)
            if sugg is None:
                continue
            desc, azione = sugg
            trovato = True
            riga = f"**{nome}** → {desc} → {azione}"
            if mostra_db:
                riga += f" ({d:+.1f} dB)"
            st.write(riga)

            cosa, dove = contenuto[nome]
            with st.expander(f"Cosa c'è in {nome} e dove intervenire"):
                st.write(f"**Cosa vive qui:** {cosa}")
                st.write(f"**Dove intervenire:** {dove}")

        if not trovato:
            st.write("Bilanciamento tonale simile alla reference (nessuna banda oltre la soglia)")
    else:
        st.warning("Non c'è abbastanza segnale per analizzare le frequenze")

    # ---------------- COMPRESSIONE ----------------
    st.subheader("Compressione (crest factor)")
    crest_a = crest(to_mono(a), sr)
    crest_b = crest(to_mono(b), sr)
    diff = crest_a - crest_b

    st.write(f"Crest Mix: {crest_a:.2f} dB")
    st.write(f"Crest Ref: {crest_b:.2f} dB")
    if diff < -1:
        st.write("Il tuo brano è PIÙ compresso → riduci compressione")
    elif diff > 1:
        st.write("Il tuo brano è MENO compresso → aggiungi compressione")
    else:
        st.write("Compressione simile alla reference")