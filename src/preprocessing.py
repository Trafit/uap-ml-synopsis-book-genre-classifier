"""Pembersihan teks sinopsis.

PENTING: urutan dan aturan langkah di sini identik dengan bagian 2.1 notebook training.
Model dilatih pada teks hasil pembersihan ini, sehingga teks pengguna harus dibersihkan
dengan cara yang sama agar prediksi konsisten dengan metrik yang diukur.
"""
import html
import re

MIN_WORDS = 10          # sinopsis lebih pendek dari ini dibuang saat training
EN_THRESHOLD = 0.20     # ambang rasio stopword Inggris (heuristik bahasa)

EN_STOP = set(
    "the and of to a in is that it for with as was he she his her they on by at "
    "from this are be but not or an had have you i who their which when what one all".split()
)

_TRANS = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u2013": "-", "\u2014": " - ", "\u2212": "-",
    "\u2026": "...", "\u00a0": " ", "\u200b": "",
})


def step_html(t: str) -> str:
    t = html.unescape(t)
    return re.sub(r"<[^>]+>", " ", t)


def step_url(t: str) -> str:
    return re.sub(r"https?://\S+|www\.\S+", " ", t)


def step_boilerplate(t: str) -> str:
    pat = r"alternate\s+cover\s+edition\s+(?:of|for)?\s*(?:isbn)?\s*[:#]?\s*\d{9,13}[xX]?"
    return re.sub(pat, " ", t, flags=re.IGNORECASE)


def step_punct(t: str) -> str:
    return t.translate(_TRANS)


def step_glue(t: str) -> str:
    # sisipkan spasi pada pola "kata.Kata" (kalimat menempel akibat tag yang terhapus)
    return re.sub(r"(?<=[A-Za-z0-9][.!?])(?=[A-Z][A-Za-z])", " ", t)


def step_space(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


STEPS = (step_html, step_url, step_boilerplate, step_punct, step_glue, step_space)


def clean_text(text: str) -> str:
    """Terapkan seluruh langkah pembersihan (huruf besar/kecil tidak diubah)."""
    for fn in STEPS:
        text = fn(text)
    return text


def english_score(text: str) -> float:
    """Rasio stopword Inggris terhadap jumlah kata; heuristik kasar, bukan detektor bahasa."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    total = len(re.findall(r"\w+", text))
    return sum(w in EN_STOP for w in words) / max(total, 1)


def count_words(text: str) -> int:
    return len(text.split())
