"""Lentera Aksara — dashboard klasifikasi genre buku dari sinopsis.

Menjalankan lokal : streamlit run app.py
Konfigurasi       : MODEL_DIR (folder model, default ./model) dan HF_MODEL_REPO (repo Hugging Face Hub
                    untuk bobot DistilBERT jika tidak ada di folder model). Lihat DEPLOY.md.

Berkas ini hanya mengatur layout, komponen, state, dan logika tampilan. Seluruh gaya visual berada
di src/dashboard.css, tema dasar di .streamlit/config.toml, sedangkan logika inti (pembersihan teks,
model, dan LIME) tetap di folder src/.
"""
from __future__ import annotations

import html
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explain import explain_text, highlight_html  # noqa: E402
from src.models import GenrePredictor, ModelNotFoundError  # noqa: E402
from src.preprocessing import EN_THRESHOLD, MIN_WORDS, clean_text, count_words, english_score  # noqa: E402

MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
ASSETS_DIR = ROOT / "assets"
CSS_PATH = ROOT / "src" / "dashboard.css"

PAGES = ["Beranda", "Prediksi", "Jelajahi Model", "Performa & Tentang"]
PRED_MODES = ["Satu sinopsis", "Banyak sinopsis (batch)"]
MODE_LABELS = {
    "final": "Sistem akhir",
    "distilbert": "DistilBERT",
    "bilstm": "BiLSTM",
    "compare": "Bandingkan semua",
}
SINGLE_MODE_LABELS = {
    "final": "Sistem akhir",
    "distilbert": "DistilBERT",
    "bilstm": "BiLSTM",
    "compare": "Bandingkan semua model",
}
BATCH_MAX_ROWS = 500
BATCH_CHUNK = 64
EXAMPLE_PLACEHOLDER = "— pilih contoh sinopsis —"
AUTO_LABEL = "Otomatis (prediksi teratas)"

EXAMPLES = {
    "Fantasi: penyihir muda": (
        "A young orphan discovers that he can wield an ancient and forbidden magic. Hunted by a dark sorcerer "
        "who rules the dying kingdom, he must cross haunted forests and frozen mountains with a band of "
        "unlikely allies, a thief, a disgraced knight, and a dragon hatchling, before the last star fades."),
    "Nonfiksi: sejarah ekonomi": (
        "This book examines the economic causes of the Industrial Revolution through archival records and a "
        "statistical analysis of wages in eighteenth-century Britain. Drawing on decades of research, the author "
        "argues that high wages and cheap energy, not culture or institutions alone, explain why the factory "
        "system first took hold there."),
    "Romance: dua orang yang dipaksa bersama": (
        "When a small-town baker and a returning city lawyer are forced to share a kitchen for a summer, old "
        "rivalries soften into something neither of them expected. Between late-night recipes, a stubborn "
        "family feud, and one unforgettable wedding, they must decide whether love is worth the risk."),
    "Horor: rumah tua": (
        "The family moves into the old house on Alder Street for a fresh start. But the whispers in the walls "
        "grow louder every night, the cellar door will not stay locked, and something that has been waiting "
        "for decades is finally hungry. By the time they understand what lives below, it is too late to leave."),
    "Fiksi ilmiah: koloni di bulan": (
        "In the year 2210 the first colony on the Moon loses contact with Earth. Engineer Mara Voss wakes from "
        "cryosleep to find the station empty, its life-support failing, and an alien signal repeating from "
        "beneath the crater. She has seventy hours of oxygen to learn what happened to the crew."),
    "Misteri: detektif kota kecil": (
        "When the town librarian is found dead in a locked reading room, retired detective Ruth Calloway is "
        "pulled back into the work she swore to leave. Every neighbor has a secret, every clue points somewhere "
        "different, and the killer is closer than she thinks."),
}
EXAMPLE_NAMES = list(EXAMPLES)

# Ikon SVG (merek, empty state, dsb.) dipasang lewat CSS mask/data-URI di src/dashboard.css karena
# st.html menyaring tag <svg>. Di sini hanya nama ikon yang valid untuk kelas `.ico-<nama>`.
ICON_KEYS = {"book", "spark", "search", "chart", "file", "table", "info"}


# ============================================================================
# Utilitas umum
# ============================================================================
def esc(value) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def read_json(name: str):
    path = MODEL_DIR / name
    if path.is_file():
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
    return None


def fmt_num(value, digits: int = 4, signed: bool = False) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def fmt_pct(value, digits: int = 1, signed: bool = False) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v * 100:+.{digits}f}%" if signed else f"{v * 100:.{digits}f}%"


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "—"


def short_text(text: str, limit: int = 120) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def predicate_or_none(value):
    try:
        v = float(value)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def inject_css():
    try:
        css = CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        return
    st.html(f"<style>{css}</style>")


def get_hf_repo():
    repo = os.environ.get("HF_MODEL_REPO")
    if repo:
        return repo
    try:
        return st.secrets.get("HF_MODEL_REPO")
    except Exception:
        return None


@st.cache_resource(show_spinner="Memuat model (pertama kali dapat memakan beberapa menit)...")
def load_predictor(model_dir: str, hf_repo):
    return GenrePredictor(model_dir, hf_repo=hf_repo)


# ============================================================================
# Logika batch (fungsi murni agar mudah diuji)
# ============================================================================
def parse_csv_bytes(data: bytes) -> pd.DataFrame:
    """Membaca unggahan CSV menjadi DataFrame dengan nama kolom yang unik dan tidak kosong."""
    if not data or not data.strip():
        raise ValueError("Berkas CSV kosong atau tidak berisi data.")
    text, decode_error = None, None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError as exc:
            decode_error = exc
    if text is None:
        raise ValueError(f"Berkas tidak dapat dibaca sebagai teks: {decode_error}")
    df = None
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except Exception:
        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            raise ValueError(f"CSV tidak dapat dibaca: {exc}") from exc
    if df.empty or df.shape[1] == 0:
        raise ValueError("CSV tidak memiliki baris dan kolom data.")
    names, seen = [], {}
    for i, col in enumerate(df.columns):
        base = str(col).strip()
        if not base or base.lower().startswith("unnamed:"):
            base = f"kolom_{i + 1}"
        name = base
        if name in seen:
            seen[base] += 1
            name = f"{base} ({seen[base]})"
        else:
            seen[base] = 1
        names.append(name)
    df.columns = names
    return df


def detect_text_column(df: pd.DataFrame):
    """Memilih kolom yang paling mirip teks sinopsis (panjang, banyak kata, bukan angka)."""
    best_col, best_score = None, -float("inf")
    for col in df.columns:
        series = df[col].dropna().astype(str)
        series = series[series.str.strip() != ""]
        if series.empty:
            continue
        sample = series.head(60)
        words = sample.str.split().str.len()
        mean_words = float(words.mean())
        mean_len = float(sample.str.len().mean())
        numeric_ratio = float(pd.to_numeric(sample.str.strip(), errors="coerce").notna().mean())
        if numeric_ratio >= 0.5 or mean_words < 0.8:
            continue
        diversity = float(series.nunique() > 1)
        score = mean_words * 2.0 + min(mean_len, 600.0) / 20.0 + diversity * 1.5
        if score > best_score:
            best_col, best_score = col, score
    return best_col


def build_batch_output(raw_texts, clean_texts, probs, classes, token_counts=None, max_len=None):
    """Menyusun daftar baris hasil batch beserta tanda peringatan per baris.

    Baris dengan teks kosong setelah pembersihan tidak diprediksi (probs None) dan ditandai.
    """
    records = []
    n = len(raw_texts)
    probs = probs if probs is not None else [None] * n
    for i in range(n):
        raw = str(raw_texts[i]) if raw_texts[i] is not None and str(raw_texts[i]) != "nan" else ""
        clean = str(clean_texts[i]) if clean_texts[i] is not None else ""
        p = probs[i]
        flags = []
        if not clean.strip():
            flags.append("teks kosong")
        else:
            n_words = count_words(clean)
            if n_words < MIN_WORDS:
                flags.append(f"pendek (<{MIN_WORDS} kata)")
            if english_score(clean) < EN_THRESHOLD:
                flags.append("bukan bahasa Inggris")
            if token_counts is not None and max_len is not None and token_counts[i] > max_len:
                flags.append("terpotong")
        rec = {
            "No": i + 1,
            "Teks asli": raw,
            "Teks bersih": clean,
            "Teks (awal)": short_text(raw, 110) or "(kosong)",
            "Genre teratas": "—",
            "Probabilitas": np.nan,
            "Top-3": "—",
        }
        if p is not None and clean.strip():
            p = np.asarray(p, dtype=float)
            order = np.argsort(-p)
            k = min(3, len(classes))
            rec["Genre teratas"] = classes[int(order[0])]
            rec["Probabilitas"] = float(p[order[0]])
            rec["Top-3"] = ", ".join(f"{classes[int(j)]} ({p[j] * 100:.1f}%)" for j in order[:k])
        rec["Tanda"] = ", ".join(flags) if flags else "—"
        records.append(rec)
    return records


def batch_records_to_frame(records) -> pd.DataFrame:
    """Tabel ringkas untuk diunduh pengguna."""
    rows = []
    for r in records:
        p = r.get("Probabilitas")
        rows.append({
            "No": r["No"],
            "Teks asli": r["Teks asli"],
            "Teks bersih": r["Teks bersih"],
            "Genre teratas": r["Genre teratas"],
            "Probabilitas": "" if p is None or not np.isfinite(p) else f"{float(p):.4f}",
            "Top-3": r["Top-3"],
            "Tanda": r["Tanda"],
        })
    return pd.DataFrame(rows, columns=["No", "Teks asli", "Teks bersih", "Genre teratas",
                                       "Probabilitas", "Top-3", "Tanda"])


def batch_distribution(records, classes):
    """Hitung distribusi genre teratas dan ringkasan keyakinan dari hasil batch."""
    counts = {c: 0 for c in classes}
    confidences, flagged, predicted = [], 0, 0
    for r in records:
        if r["Tanda"] != "—":
            flagged += 1
        if r["Genre teratas"] in counts and np.isfinite(r.get("Probabilitas", np.nan)):
            counts[r["Genre teratas"]] += 1
            confidences.append(float(r["Probabilitas"]))
            predicted += 1
    dist = sorted(((c, n) for c, n in counts.items() if n > 0), key=lambda kv: (-kv[1], kv[0]))
    return {
        "total": len(records),
        "predicted": predicted,
        "flagged": flagged,
        "mean_conf": float(np.mean(confidences)) if confidences else None,
        "counts": dist,
    }


def sample_csv_bytes(classes) -> bytes:
    rows = [{"judul": "Contoh 1", "sinopsis": EXAMPLES[EXAMPLE_NAMES[0]]},
            {"judul": "Contoh 2", "sinopsis": EXAMPLES[EXAMPLE_NAMES[1]]},
            {"judul": "Contoh 3", "sinopsis": EXAMPLES[EXAMPLE_NAMES[3]]},
            {"judul": "Contoh 4", "sinopsis": ""}]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


# ============================================================================
# Komponen HTML kecil
# ============================================================================
def bars_html(probs, classes, k=None, scale: str = "prob", ranked: bool = True, compact: bool = False) -> str:
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(-probs)
    if k is not None:
        order = order[: max(1, int(k))]
    if scale == "rel":
        base = float(probs[order[0]]) if len(order) and probs[order[0]] > 0 else 1.0
    else:
        base = 1.0
    rows = []
    for rank, idx in enumerate(order, start=1):
        p = float(np.clip(probs[idx], 0.0, 1.0))
        width = max(p / base * 100.0, 1.5 if p > 0 else 0.0)
        cls = "bar-row top" if rank == 1 else "bar-row"
        if compact:
            cls += " compact"
        rank_html = f'<span class="bar-rank">{rank}</span>' if (ranked and not compact) else ""
        rows.append(
            f'<div class="{cls}">{rank_html}<span class="bar-name" title="{esc(classes[idx])}">{esc(classes[idx])}</span>'
            f'<span class="bar-track"><span style="--w:{width:.2f}%"></span></span>'
            f'<span class="bar-val">{p * 100:.1f}%</span></div>'
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


def lime_bars_html(words) -> str:
    if not words:
        return ""
    max_w = max(abs(float(w)) for _, w in words) or 1.0
    rows = []
    for word, weight in words:
        weight = float(weight)
        width = max(abs(weight) / max_w * 100.0, 3.0)
        side = "pos" if weight > 0 else "neg"
        rows.append(
            f'<div class="lime-row"><span class="lime-word" title="{esc(word)}">{esc(word)}</span>'
            f'<span class="lime-track"><span class="lime-fill {side}" style="--w:{width:.2f}%"></span></span>'
            f'<span class="lime-val">{weight:+.3f}</span></div>'
        )
    return '<div class="lime-chart">' + "".join(rows) + "</div>"


def empty_state_html(icon: str, title: str, text: str, hint: str = "", center: bool = False) -> str:
    cls = "empty-state center" if center else "empty-state"
    hint_html = f'<p class="empty-hint">{esc(hint)}</p>' if hint else ""
    icon_name = icon if icon in ICON_KEYS else "info"
    return (f'<div class="{cls}"><span class="empty-icon"><span class="ico ico-{icon_name}"></span></span>'
            f'<p class="empty-title">{esc(title)}</p><p class="empty-text">{esc(text)}</p>{hint_html}</div>')


def section_head_html(kicker: str, title: str, desc: str = "") -> str:
    desc_html = f'<p class="section-desc">{esc(desc)}</p>' if desc else ""
    return (f'<div class="section-head"><div class="section-head-copy">'
            f'<p class="card-kicker">{esc(kicker)}</p><h2 class="section-title">{esc(title)}</h2>'
            f'{desc_html}</div></div>')


def page_header_html(kicker: str, title_html: str, lead: str) -> str:
    return (f'<header class="page-header"><p class="eyebrow">{esc(kicker)}</p>'
            f'<h1 class="display">{title_html}</h1><p class="lead">{esc(lead)}</p></header>')


def notice_html(text_html: str, kind: str = "info", icon: str = "i") -> str:
    return (f'<div class="notice notice-{kind}"><span class="notice-icon">{esc(icon)}</span>'
            f'<div>{text_html}</div></div>')


# ============================================================================
# Topbar, footer, error
# ============================================================================
def _go(page: str):
    st.session_state["nav_page"] = page


def _nav_changed():
    if not st.session_state.get("nav_page"):
        st.session_state["nav_page"] = "Beranda"


def render_topbar(model_ok: bool):
    st.session_state.setdefault("nav_page", "Beranda")
    with st.container(key="topbar"):
        c_brand, c_nav, c_status = st.columns([1.15, 2.3, 1.05], vertical_alignment="center")
        with c_brand:
            with st.container(key="brand"):
                st.html(
                    '<div class="brand-wrap">'
                    '<span class="brand-mark" aria-hidden="true"></span>'
                    '<span class="brand-text"><strong>Lentera Aksara</strong>'
                    '<small>Klasifikasi Genre Buku</small></span></div>'
                )
        with c_nav:
            with st.container(key="navwrap"):
                st.pills("Navigasi halaman", PAGES, key="nav_page", label_visibility="collapsed",
                         on_change=_nav_changed)
        with c_status:
            with st.container(key="top_status"):
                if model_ok:
                    st.html('<span class="status-chip"><span class="status-dot"></span>Model aktif</span>')
                else:
                    st.html('<span class="status-chip off"><span class="status-dot"></span>Model belum dimuat</span>')


def render_footer():
    st.html(
        '<footer class="site-footer">'
        '<div class="footer-brand"><span class="footer-mark" aria-hidden="true"></span>'
        '<strong>Lentera Aksara</strong></div>'
        '<div class="footer-meta"><span>Proyek UAP Machine Learning · Klasifikasi genre buku dari sinopsis.</span>'
        '<span>Model dilatih pada sinopsis berbahasa Inggris; hasil prediksi adalah perkiraan, bukan penilaian mutlak.</span>'
        '</div></footer>'
    )


def render_model_error(err: Exception):
    st.html(
        '<div class="error-shell"><div class="error-card">'
        '<p class="eyebrow">Model belum siap</p>'
        '<h1>Artefak model tidak ditemukan.</h1>'
        '<p>Aplikasi membutuhkan bobot DistilBERT (dan opsional BiLSTM) beserta <code>label_map.json</code> '
        'di folder <code>model/</code>. Tanpa itu halaman prediksi, penjelasan, dan evaluasi tidak dapat dijalankan.</p>'
        '<p>Periksa variabel lingkungan <code>MODEL_DIR</code> atau <code>HF_MODEL_REPO</code>, lalu ikuti langkah '
        'pemasangan di <code>DEPLOY.md</code>. Setelah artefak tersedia, muat ulang halaman ini.</p>'
        '</div></div>'
    )
    st.error(f"Model belum tersedia.\n\n{err}")


# ============================================================================
# Komponen berbasis data evaluasi
# ============================================================================
def pick(mapping, *keys, default=None):
    if not isinstance(mapping, dict):
        return default
    for k in keys:
        if mapping.get(k) is not None:
            return mapping[k]
    return default


def metric_line_html(label: str, pct: float, value_text: str | None = None) -> str:
    pct = float(np.clip(pct if np.isfinite(pct) else 0.0, 0.0, 1.0))
    return (f'<div class="metric-line"><span>{esc(label)}</span>'
            f'<span class="track"><span style="--w:{pct * 100:.1f}%"></span></span>'
            f'<b>{esc(value_text if value_text is not None else f"{pct * 100:.1f}%")}</b></div>')


def model_cards_html(results) -> str:
    """Kartu perbandingan BiLSTM vs DistilBERT dari results.json (kosong jika tak tersedia)."""
    lstm = results.get("bilstm") if isinstance(results, dict) else None
    bert = results.get("distilbert") if isinstance(results, dict) else None
    if not lstm and not bert:
        return ""
    f1_l = predicate_or_none((lstm or {}).get("f1_macro"))
    f1_b = predicate_or_none((bert or {}).get("f1_macro"))
    cards = []
    specs = [("bilstm", "BiLSTM", "Dari nol · Embedding → BiLSTM → max-pooling", lstm, f1_l),
             ("distilbert", "DistilBERT", "Fine-tuning distilbert-base-uncased", bert, f1_b)]
    for key, name, sub, m, f1 in specs:
        if not m:
            cards.append(
                f'<article class="model-card"><div class="model-card-head"><h3 class="model-card-name">{name}</h3></div>'
                f'<p class="model-card-meta">Metrik model ini belum tersedia di <code>model/results.json</code>.</p></article>'
            )
            continue
        winner = (f1 is not None and f1_l is not None and f1_b is not None and
                  ((key == "distilbert" and f1 > f1_l) or (key == "bilstm" and f1 > f1_b)))
        badge = '<span class="badge badge-green">F1 tertinggi</span>' if winner else f'<span class="badge badge-neutral">{sub.split(" · ")[0]}</span>'
        lines = []
        for label, k in [("Accuracy", "accuracy"), ("Presisi macro", "precision_macro"),
                         ("Recall macro", "recall_macro"), ("F1 macro", "f1_macro"),
                         ("F1 weighted", "f1_weighted")]:
            v = predicate_or_none(m.get(k))
            if v is not None:
                lines.append(metric_line_html(label, v, f"{v * 100:.1f}%"))
        ci = m.get("macro_f1_ci95")
        ci_text = ""
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            ci_text = f" · CI95 F1 [{fmt_num(ci[0], 3)}, {fmt_num(ci[1], 3)}]"
        meta_bits = []
        if m.get("params") is not None:
            meta_bits.append(f"{fmt_int(m['params'])} parameter")
        if m.get("best_epoch") is not None:
            meta_bits.append(f"epoch terbaik {m['best_epoch']}")
        meta = " · ".join(meta_bits) + ci_text
        f1_text = f"{f1 * 100:.1f}%" if f1 is not None else "—"
        cards.append(
            f'<article class="model-card{" winner" if winner else ""}">'
            f'<div class="model-card-head"><h3 class="model-card-name">{name}</h3>{badge}</div>'
            f'<p class="model-card-f1"><small>Macro-F1 pada data uji</small>{f1_text}</p>'
            f'<div class="model-card-metrics">{"".join(lines)}</div>'
            f'<p class="model-card-meta">{esc(sub)}<br>{esc(meta)}</p></article>'
        )
    return '<div class="compare-grid">' + "".join(cards) + "</div>"


def _table_html(headers, rows, numeric_cols=(), model_col=None) -> str:
    head = "".join(
        f'<th class="{"num" if i in numeric_cols else ""}">{esc(h)}</th>' for i, h in enumerate(headers)
    )
    body = []
    for row in rows:
        cells = []
        for i, cell in enumerate(row):
            cls = []
            if i in numeric_cols:
                cls.append("num")
            if model_col is not None and i == model_col:
                cls.append("model-name")
            cells.append(f'<td class="{" ".join(cls)}">{cell}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div class="table-scroll"><table class="data-table"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


# ============================================================================
# Halaman: Beranda
# ============================================================================
def render_home(classes, results):
    results = results or {}
    final_cfg = read_json("final_system.json") or {}
    ds = results.get("dataset") if isinstance(results.get("dataset"), dict) else {}
    lstm = results.get("bilstm") or {}
    bert = results.get("distilbert") or {}
    n_classes = len(classes)

    ladder = final_cfg.get("ladder") if isinstance(final_cfg.get("ladder"), list) else []
    if ladder:
        last = ladder[-1] if isinstance(ladder[-1], dict) else {}
        headline_val = predicate_or_none(pick(last, "test macro-F1", "test_macro_f1", "macro_f1"))
        headline_label = "Macro-F1 sistem akhir pada data uji"
        parts = []
        if final_cfg.get("use_ensemble"):
            parts.append("ensemble DistilBERT + BiLSTM")
        else:
            parts.append("DistilBERT")
        if final_cfg.get("use_bias"):
            parts.append("bias kelas")
        headline_src = f"Sistem akhir ({' + '.join(parts)})"
    else:
        headline_val = predicate_or_none(bert.get("f1_macro"))
        headline_label = "Macro-F1 DistilBERT pada data uji"
        headline_src = "DistilBERT baseline (sistem akhir saat ini)"

    n_total = ds.get("n_total")
    n_test = ds.get("n_test") or results.get("n_test")
    hero_rows = []
    if bert.get("f1_macro") is not None:
        hero_rows.append(("DistilBERT · F1 macro", fmt_num(bert.get("f1_macro"), 3)))
    if lstm.get("f1_macro") is not None:
        hero_rows.append(("BiLSTM · F1 macro", fmt_num(lstm.get("f1_macro"), 3)))
    if results.get("majority_baseline_accuracy") is not None:
        hero_rows.append(("Baseline tebak mayoritas", fmt_pct(results.get("majority_baseline_accuracy"), 1)))
    if n_total is not None:
        hero_rows.append(("Sinopsis siap latih", fmt_int(n_total)))

    if headline_val is not None:
        hero_metric_html = (f'<p class="hero-card-label">{esc(headline_label)}</p>'
                            f'<p class="hero-card-metric">{headline_val:.3f}</p>'
                            f'<p class="hero-card-sub">{esc(headline_src)} · skala 0–1, makin tinggi makin baik.</p>')
    else:
        hero_metric_html = ('<p class="hero-card-label">Metrik belum tersedia</p>'
                            '<div class="hero-card-empty"><p>Artefak evaluasi (<code>model/results.json</code>) belum '
                            'ditemukan. Jalankan notebook/evaluasi terlebih dahulu untuk menampilkan angka nyata.</p></div>')
    hero_rows_html = ""
    if hero_rows:
        hero_rows_html = '<div class="hero-card-rows">' + "".join(
            f'<div class="hero-row"><span>{esc(k)}</span><span>{esc(v)}</span></div>' for k, v in hero_rows
        ) + "</div>"

    chips = [f"{n_classes} genre", "BiLSTM + DistilBERT", "Penjelasan LIME"]
    if n_total is not None:
        chips.append(f"{fmt_int(n_total)} sinopsis")
    if ds.get("n_test") is not None:
        chips.append(f"{fmt_int(ds['n_test'])} data uji")
    chips_html = "".join(
        f'<span class="chip{" chip-accent" if i == 0 else ""}">{esc(c)}</span>' for i, c in enumerate(chips)
    )

    st.html(
        '<section class="hero">'
        '<div class="hero-copy">'
        '<p class="eyebrow">UAP Machine Learning · Klasifikasi Teks</p>'
        '<h1 class="display">Tebak genre buku dari <em>sinopsisnya</em>, lalu pahami alasannya.</h1>'
        '<p class="lead">Lentera Aksara membaca sinopsis berbahasa Inggris, memetakannya ke salah satu dari '
        f'{n_classes} genre, dan menunjukkan kata-kata yang mendorong keputusan model. '
        'Semua angka di halaman ini berasal dari artefak evaluasi nyata proyek.</p>'
        f'<div class="hero-chips">{chips_html}</div>'
        '</div>'
        '<aside class="hero-card">'
        '<div class="hero-card-top"><span class="hero-card-no">No. 01</span>'
        '<span class="hero-card-no">Lentera Aksara</span></div>'
        f'{hero_metric_html}{hero_rows_html}'
        '</aside></section>'
    )

    with st.container(key="hero_cta"):
        b1, b2, _spacer = st.columns([1.1, 1.1, 2.2])
        with b1:
            st.button("Coba prediksi sekarang", type="primary", key="hero_predict", width="stretch",
                      on_click=_go, args=("Prediksi",))
        with b2:
            st.button("Jelajahi cara model bekerja", key="hero_explore", width="stretch",
                      on_click=_go, args=("Jelajahi Model",))

    # --- Statistik ringkas
    stat_items = [
        ("Sinopsis siap latih", fmt_int(ds.get("n_total")) if ds.get("n_total") is not None else "—",
         "Setelah pembersihan dan filter kualitas" if ds else "Statistik dataset belum tersedia di results.json"),
        ("Kelas genre", str(n_classes), "Genre halus digabung menjadi satu label"),
        ("Data uji", fmt_int(n_test) if n_test is not None else "—", "Tidak pernah dilihat saat pelatihan"),
        ("Tebakan mayoritas", fmt_pct(results.get("majority_baseline_accuracy"), 1),
         "Akurasi baseline naif (selalu kelas terbanyak)"),
    ]
    st.html('<div class="stat-grid">' + "".join(
        f'<div class="stat"><p class="stat-label">{esc(a)}</p><p class="stat-value">{esc(b)}</p>'
        f'<p class="stat-sub">{esc(c)}</p></div>' for a, b, c in stat_items) + "</div>")

    # --- Cara kerja
    steps = [
        ("01", "Masukkan teks", "Tempel satu sinopsis, pilih contoh, unggah berkas .txt, atau unggah CSV untuk prediksi banyak buku sekaligus."),
        ("02", "Pembersihan teks", "Tag HTML, tautan, dan spasi dirapikan dengan aturan yang sama persis seperti saat pelatihan model."),
        ("03", "Model menilai", "DistilBERT dan/atau BiLSTM memberi probabilitas untuk tiap genre; sistem akhir memakai model terbaik yang tersedia."),
        ("04", "Baca & jelaskan", "Lihat genre teratas, sebaran probabilitas, lalu bedah kata kunci yang mendorong atau menahan prediksi dengan LIME."),
    ]
    st.html(
        '<section class="section"><div class="section-head"><div class="section-head-copy">'
        '<p class="card-kicker">Alur kerja</p><h2 class="section-title">Dari sinopsis ke genre dalam empat langkah</h2>'
        '<p class="section-desc">Setiap langkah transparan: teks yang diproses, probabilitas tiap kelas, dan alasan '
        'di balik prediksi dapat diperiksa langsung di halaman Prediksi.</p></div></div>'
        '<div class="steps-grid cols-4">' + "".join(
            f'<article class="card"><span class="step-no">{n}</span><h3>{esc(t)}</h3><p>{esc(d)}</p></article>'
            for n, t, d in steps) + '</div></section>'
    )

    # --- Perbandingan model
    cards = model_cards_html(results)
    st.html(
        '<section class="section"><div class="section-head"><div class="section-head-copy">'
        '<p class="card-kicker">Dua pendekatan</p><h2 class="section-title">BiLSTM dari nol vs DistilBERT fine-tuning</h2>'
        '<p class="section-desc">Keduanya dievaluasi pada pembagian data uji yang sama. Metrik utama adalah macro-F1 '
        'agar setiap genre berbobot setara, termasuk kelas yang jumlahnya sedikit.</p></div></div>'
        + (cards if cards else empty_state_html(
            "chart", "Metrik model belum tersedia",
            "Berkas model/results.json tidak ditemukan atau tidak memuat metrik BiLSTM dan DistilBERT. "
            "Halaman Performa & Tentang akan menampilkan tabel kosong sampai artefak evaluasi tersedia."))
        + '</section>'
    )

    # --- Dataset & kelas
    counts = ds.get("train_class_counts") or ds.get("test_class_counts") if isinstance(ds, dict) else None
    if isinstance(counts, dict) and counts:
        ordered = sorted(counts.items(), key=lambda kv: (-int(kv[1]), kv[0]))
        max_count = max(int(v) for _, v in ordered) or 1
        total_count = sum(int(v) for _, v in ordered) or 1
        rows_html = []
        for name, cnt in ordered:
            cnt = int(cnt)
            share = cnt / total_count * 100
            rows_html.append(
                f'<div class="class-row"><div class="class-row-top"><span class="class-name">{esc(name)}</span>'
                f'<span class="class-count">{fmt_int(cnt)} · {share:.1f}%</span></div>'
                f'<span class="track"><span style="--w:{cnt / max_count * 100:.1f}%"></span></span></div>'
            )
        source_label = "data latih" if ds.get("train_class_counts") else "data uji"
        stages = ds.get("stages") if isinstance(ds.get("stages"), list) else []
        stage_note = ""
        if stages:
            bits = []
            for st_item in stages:
                if isinstance(st_item, dict) and st_item.get("tahap") is not None:
                    bits.append(f"{st_item['tahap']}: <strong>{fmt_int(st_item.get('jumlah'))}</strong>")
                elif isinstance(st_item, (list, tuple)) and len(st_item) == 2:
                    bits.append(f"{st_item[0]}: <strong>{fmt_int(st_item[1])}</strong>")
            if bits:
                stage_note = ('<div class="result-block">' + notice_html(
                    "Penyaringan data — " + " → ".join(bits) +
                    f". Ambang yang dipakai: minimal {ds.get('min_words', MIN_WORDS)} kata, skor bahasa Inggris ≥ "
                    f"{ds.get('en_threshold', EN_THRESHOLD)}, dan tiap kelas minimal 500 contoh.", "accent", "§") + '</div>')
        st.html(
            '<section class="section"><div class="section-head"><div class="section-head-copy">'
            '<p class="card-kicker">Data & kelas</p><h2 class="section-title">Sebaran kelas pada ' + source_label + '</h2>'
            '<p class="section-desc">Dataset asli memiliki banyak genre per buku; label diambil dari genre pertama yang '
            'terdaftar pada peta 12 kelas. Distribusi kelas tidak seimbang sehingga macro-F1 lebih informatif '
            'daripada akurasi saja.</p></div></div>'
            f'<div class="class-grid">{"".join(rows_html)}</div>{stage_note}</section>'
        )
    else:
        st.html(
            '<section class="section"><div class="section-head"><div class="section-head-copy">'
            '<p class="card-kicker">Data & kelas</p><h2 class="section-title">Sebaran kelas</h2></div></div>'
            + empty_state_html("table", "Statistik distribusi kelas belum tersedia",
                               "model/results.json belum memuat jumlah contoh per kelas. "
                               "Jalankan ulang skrip evaluasi atau notebook untuk melengkapi artefak ini.")
            + '</section>'
        )

    # --- Pita CTA penutup
    with st.container(key="cta_band"):
        st.html(
            '<div class="cta-band-copy">'
            '<h2>Siap mencoba sinopsismu sendiri?</h2>'
            '<p>Mulai dari satu sinopsis, bandingkan ketiga mode model, lalu lihat kata-kata yang paling berpengaruh '
            'terhadap prediksinya.</p></div>'
        )
        with st.container(key="cta_actions"):
            c1, c2, _sp = st.columns([1.15, 1.15, 2.2])
            with c1:
                st.button("Buka halaman Prediksi", type="primary", key="cta_predict", width="stretch",
                          on_click=_go, args=("Prediksi",))
            with c2:
                st.button("Lihat performa lengkap", key="cta_perf", width="stretch",
                          on_click=_go, args=("Performa & Tentang",))


# ============================================================================
# Halaman: Prediksi (callback & panel single)
# ============================================================================
def load_example():
    choice = st.session_state.get("example_choice", EXAMPLE_PLACEHOLDER)
    if choice in EXAMPLES:
        st.session_state["text_input"] = EXAMPLES[choice]
        st.session_state.pop("result", None)
        st.session_state.pop("lime", None)


def load_upload():
    f = st.session_state.get("upload_txt")
    if f is not None:
        try:
            st.session_state["text_input"] = f.getvalue().decode("utf-8", errors="ignore")
            st.session_state.pop("result", None)
            st.session_state.pop("lime", None)
        except Exception:
            pass


def _clear_single():
    st.session_state["text_input"] = ""
    st.session_state["example_choice"] = EXAMPLE_PLACEHOLDER
    st.session_state.pop("result", None)
    st.session_state.pop("lime", None)


def _reset_batch():
    for key in ("batch_result", "batch_error"):
        st.session_state.pop(key, None)


def _sync_explain_cls():
    res = st.session_state.get("result")
    m = st.session_state.get("explain_mode")
    if res and m in res.get("probs", {}):
        st.session_state["explain_cls"] = int(np.argmax(res["probs"][m]))


def _single_result_panel(classes, predictor, res, top_k: int):
    if not res:
        st.html(empty_state_html(
            "spark", "Belum ada prediksi",
            "Tulis atau tempel sinopsis di sebelah kiri, pilih contoh, atau unggah berkas .txt, lalu tekan "
            "“Prediksi genre”. Hasil, peringatan kualitas teks, dan distribusi probabilitas akan muncul di sini.",
            "Model membaca sinopsis berbahasa Inggris; hasil bukan penilaian mutlak."))
        return

    for kind, msg in res.get("notes", []):
        if kind == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    if res["mode"] == "compare":
        probs = res["probs"]
        model_keys = list(probs.keys())
        cards_html = []
        for m in model_keys:
            p = np.asarray(probs[m], dtype=float)
            top = int(np.argmax(p))
            cards_html.append(
                f'<div class="model-result">'
                f'<div class="model-result-head">'
                f'<div><p class="model-result-name">{esc(MODE_LABELS[m])}</p>'
                f'<p class="model-result-genre">{esc(classes[top])}</p></div>'
                f'<p class="model-result-pct">{p[top] * 100:.1f}%</p>'
                f'</div>'
                f'{bars_html(p, classes, k=min(3, len(classes)), scale="rel", ranked=False, compact=True)}</div>'
            )
        st.html('<div class="compare-stack">' + "".join(cards_html) + '</div>')
        tops = {m: classes[int(np.argmax(probs[m]))] for m in model_keys}
        if len(set(tops.values())) == 1:
            st.success(f"Semua model sepakat: **{next(iter(tops.values()))}**.")
        else:
            detail = "; ".join(f"{MODE_LABELS[m]} → {g}" for m, g in tops.items())
            st.warning(f"Model tidak sepakat: {detail}.")
        with st.expander("Semua probabilitas tiap model"):
            for m in model_keys:
                st.html(f'<p class="card-kicker">{esc(MODE_LABELS[m])}</p>{bars_html(probs[m], classes)}')
        with st.expander("Teks setelah dibersihkan"):
            st.html(f'<div class="clean-text">{esc(res["clean"])}</div>')
        return

    m = res["mode"]
    p = np.asarray(res["probs"][m], dtype=float)
    top = int(np.argmax(p))
    conf = float(p[top])
    n_words = count_words(res["clean"])
    runner_up = float(np.sort(p)[-2]) if len(p) > 1 else 0.0
    model_desc = predictor.describe_final() if m == "final" else (
        "DistilBERT" if m == "distilbert" else "BiLSTM")
    badge_cls = "badge-accent" if m == "final" else "badge-green"
    st.html(
        '<div class="verdict">'
        f'<div class="verdict-top"><span class="badge {badge_cls}">{esc(MODE_LABELS[m])}</span>'
        f'<span class="verdict-model">{esc(model_desc)}</span></div>'
        '<p class="verdict-label">Genre paling mungkin</p>'
        f'<p class="verdict-genre">{esc(classes[top])}</p>'
        f'<div class="result-meta"><span class="badge badge-neutral">{n_words} kata</span>'
        f'<span class="badge badge-neutral">selisih vs peringkat 2: {(conf - runner_up) * 100:.1f} poin</span></div>'
        f'<div class="verdict-confidence"><span class="confidence-num">{conf * 100:.1f}%</span>'
        '<span class="confidence-label">keyakinan model untuk genre ini</span></div>'
        f'<div class="scorebar scorebar-lg"><span style="--w:{conf * 100:.1f}%"></span></div>'
        '</div>'
    )
    st.html(
        '<div class="result-block"><p class="result-block-title">' + f"{min(top_k, len(classes))} genre teratas" +
        '</p>' + bars_html(p, classes, k=top_k) + '</div>'
    )
    if top_k < len(classes):
        with st.expander("Semua probabilitas dan teks yang diproses"):
            st.html(bars_html(p, classes))
            st.html('<p class="result-block-title">Teks setelah dibersihkan</p>'
                    f'<div class="clean-text">{esc(res["clean"])}</div>')


def _lime_panel(classes, predictor, res):
    head = (
        '<div class="panel-head"><span class="step-tag">Langkah 3</span>'
        '<h2>Mengapa genre itu? Bedah dengan LIME</h2>'
        '<p>LIME mengacak kata pada sinopsis, mengukur perubahan probabilitas kelas target, lalu menandai kata '
        'yang mendorong (hijau) atau menahan (merah) prediksi.</p></div>'
    )
    st.html(head)
    if not res:
        st.html(empty_state_html(
            "search", "Penjelasan menunggu prediksi",
            "Jalankan prediksi lebih dulu. Setelah itu kamu bisa memilih model dan kelas yang ingin dijelaskan, "
            "lalu melihat sorotan kata serta grafik bobotnya di sini.",
            "LIME bersifat lokal untuk satu sinopsis dan tidak menjelaskan perilaku model secara keseluruhan."))
        return

    avail = [m for m in res["probs"].keys()]
    usable = [m for m in avail if m in predictor.available_modes] or avail
    for key in ("explain_mode", "explain_cls"):
        value = st.session_state.get(key)
        if key == "explain_mode" and value not in usable:
            st.session_state.pop(key, None)
        if key == "explain_cls" and (not isinstance(value, (int, np.integer)) or not 0 <= int(value) < len(classes)):
            st.session_state.pop(key, None)

    st.session_state.setdefault("explain_mode", usable[0])
    with st.container(key="lime_controls"):
        c_mode, c_cls = st.columns([1, 1], gap="medium")
        with c_mode:
            explain_mode = st.selectbox("Model yang dijelaskan", usable, key="explain_mode",
                                        format_func=lambda m: MODE_LABELS.get(m, m),
                                        on_change=_sync_explain_cls)
        with c_cls:
            default_cls = int(np.argmax(res["probs"][explain_mode]))
            st.session_state.setdefault("explain_cls", default_cls)
            explain_cls = st.selectbox("Kelas yang dijelaskan", list(range(len(classes))), key="explain_cls",
                                       format_func=lambda i: classes[int(i)])
    with st.expander("Pengaturan LIME"):
        st.slider("Jumlah perturbasi", 100, 1000, 300, 50, key="lime_samples",
                  help="Lebih banyak perturbasi membuat bobot lebih stabil tetapi lebih lambat, terutama untuk "
                       "DistilBERT di CPU.")
        st.slider("Jumlah kata ditampilkan", 5, 15, 10, key="lime_features")

    if st.button("Jelaskan prediksi dengan LIME", key="btn_lime"):
        with st.spinner("Menghitung penjelasan LIME (bisa memakan waktu di CPU)..."):
            try:
                words = explain_text(
                    res["clean"], lambda t, m=explain_mode: predictor.proba(list(t), m), classes,
                    int(explain_cls), num_features=int(st.session_state.get("lime_features", 10)),
                    num_samples=int(st.session_state.get("lime_samples", 300)),
                )
            except Exception as exc:  # tampilkan pesan yang ramah, bukan layar merah
                st.error(f"Penjelasan LIME gagal dihitung: {exc}")
            else:
                st.session_state["lime"] = {
                    "words": [(str(w), float(v)) for w, v in words],
                    "mode": explain_mode, "cls": int(explain_cls),
                    "samples": int(st.session_state.get("lime_samples", 300)),
                    "clean": res["clean"],
                }

    lime = st.session_state.get("lime")
    if not lime or lime.get("clean") != res["clean"]:
        st.caption("Tekan tombol di atas untuk menghitung penjelasan LIME pada prediksi ini.")
        return

    cls_name = classes[int(lime["cls"])]
    st.html(
        '<div class="result-block"><p class="result-block-title">Penjelasan untuk kelas ' + esc(cls_name) +
        f' · {esc(MODE_LABELS.get(lime["mode"], lime["mode"]))} · {lime["samples"]} perturbasi</p></div>'
    )
    with st.container(key="lime_highlight"):
        st.html(highlight_html(lime["clean"], lime["words"]))
    st.html(
        '<div class="lime-legend">'
        '<span class="legend-item"><span class="legend-dot pos"></span>mendorong kelas ini</span>'
        '<span class="legend-item"><span class="legend-dot neg"></span>menahan kelas ini</span>'
        '<span>Semakin pekat semakin besar pengaruhnya.</span></div>'
    )
    words = lime["words"]
    if words:
        strongest_pos = max(words, key=lambda kv: kv[1])
        strongest_neg = min(words, key=lambda kv: kv[1])
        pos_insight = (f'<div class="insight"><h4>Pendorong terkuat</h4><p>“{esc(strongest_pos[0])}”</p>'
                       f'<small>bobot {strongest_pos[1]:+.3f} — kehadiran kata ini menaikkan peluang kelas '
                       f'{esc(cls_name)}.</small></div>')
        if strongest_neg[1] < 0:
            neg_insight = (f'<div class="insight"><h4>Penahan terkuat</h4><p>“{esc(strongest_neg[0])}”</p>'
                           f'<small>bobot {strongest_neg[1]:+.3f} — kehadiran kata ini menurunkan peluang kelas '
                           f'{esc(cls_name)}.</small></div>')
        else:
            neg_insight = ('<div class="insight"><h4>Penahan terkuat</h4><p>Tidak ada</p>'
                           '<small>Semua kata terpilih bernilai positif untuk kelas ini.</small></div>')
        st.html('<div class="insight-grid">' + pos_insight + neg_insight + '</div>')
        st.html(lime_bars_html(words))
    st.caption("LIME hanya menilai kehadiran kata (bukan urutan atau konteks kalimat) dan bersifat lokal untuk "
               "sinopsis ini. Bobot dapat berubah bila jumlah perturbasi atau model yang dijelaskan berbeda.")


def _batch_panel(classes, predictor):
    st.html(
        '<div class="panel-head"><span class="step-tag">Batch</span>'
        '<h2>Prediksi banyak sinopsis dari satu CSV</h2>'
        '<p>Unggah CSV dengan satu kolom berisi sinopsis, pilih kolom teksnya (dideteksi otomatis), lalu jalankan '
        'prediksi. Setiap baris mendapat genre teratas, keyakinan, top-3, dan tanda kualitas teks.</p></div>'
    )
    with st.container(key="batch_grid"):
        c_up, c_cfg = st.columns([1.25, 1], gap="large")
        with c_up:
            uploaded = st.file_uploader(
                "Berkas CSV (maks. 10 MB)", type=["csv"], key="upload_csv", on_change=_reset_batch,
                help="Pemisah koma, titik koma, atau tab dikenali otomatis. Baris pertama harus berisi nama kolom.")
            st.html('<p class="helper">Kolom teks dideteksi dari isinya (kolom terpanjang dengan banyak kata). '
                    'Kamu bisa menggantinya lewat pilihan di bawah. Maksimal '
                    f'<strong>{BATCH_MAX_ROWS} baris</strong> diproses per unggahan.</p>')
        with c_cfg:
            batch_opts = list(predictor.available_modes)
            if st.session_state.get("seg_batch_mode") not in batch_opts:
                st.session_state.pop("seg_batch_mode", None)
            st.radio("Model untuk batch", batch_opts, horizontal=True, key="seg_batch_mode",
                     format_func=lambda m: MODE_LABELS.get(m, m), on_change=_reset_batch)
            st.html('<p class="helper">Mode “Bandingkan semua” tidak tersedia untuk batch agar proses tetap cepat; '
                    'jalankan ulang dengan model lain bila perlu.</p>')
            st.download_button("Unduh contoh CSV", data=sample_csv_bytes(classes),
                               file_name="contoh_sinopsis.csv", mime="text/csv", key="download_template")

    if uploaded is None:
        st.html('<div class="result-block">' + empty_state_html(
            "file", "Belum ada berkas CSV",
            "Unggah CSV berisi kolom teks sinopsis untuk memulai prediksi batch. Tanpa berkas, tidak ada yang "
            "diproses dan tidak ada hasil yang ditampilkan.",
            "Contoh: kolom “sinopsis” berisi satu sinopsis bahasa Inggris per baris. Unduh contoh CSV di atas.") + '</div>')
        return

    try:
        df = parse_csv_bytes(uploaded.getvalue())
    except ValueError as exc:
        st.error(f"CSV tidak dapat diproses: {exc}")
        return

    cols = list(df.columns)
    if st.session_state.get("batch_col") not in cols:
        detected = detect_text_column(df)
        if detected is None:
            st.error("Tidak ada kolom berisi teks yang dapat diproses. Pastikan CSV punya minimal satu kolom teks "
                     "sinopsis yang tidak kosong.")
            return
        st.session_state["batch_col"] = detected

    col = st.selectbox("Kolom teks sinopsis", cols, key="batch_col", on_change=_reset_batch)
    detected_note = " (dideteksi otomatis dari isi kolom)" if col == detect_text_column(df) else ""
    st.html(
        f'<p class="helper"><strong>{esc(uploaded.name)}</strong> · {fmt_int(len(df))} baris · {len(cols)} kolom'
        f'{esc(detected_note)}</p>'
    )
    st.caption("Pratinjau 5 baris pertama")
    st.dataframe(df.head(5), width="stretch", height=205, hide_index=True)

    raw_all = df[col]
    non_empty_total = int(raw_all.dropna().astype(str).str.strip().ne("").sum())
    if non_empty_total == 0:
        st.error(f"Kolom “{col}” tidak berisi teks apa pun. Pilih kolom lain atau periksa kembali isi CSV.")
        return

    n_rows = len(df)
    truncated_from = n_rows if n_rows > BATCH_MAX_ROWS else 0
    work_df = df.head(BATCH_MAX_ROWS)
    if truncated_from:
        st.info(f"CSV berisi {fmt_int(n_rows)} baris; hanya {BATCH_MAX_ROWS} baris pertama yang diproses agar "
                "tetap responsif.")
    texts_raw = work_df[col].tolist()
    clean_preview = [clean_text("" if pd.isna(t) else str(t)) for t in texts_raw]
    n_empty = sum(1 for c in clean_preview if not c.strip())
    if n_empty:
        st.caption(f"{n_empty} baris kosong setelah pembersihan akan dilewati dan ditandai “teks kosong”.")

    mode = st.session_state.get("seg_batch_mode", batch_opts[0])
    sig = (uploaded.name, len(uploaded.getvalue()), col, mode)

    with st.container(key="batch_actions"):
        a1, a2, _sp = st.columns([1.3, 1, 1.9])
        run_batch = a1.button("Jalankan prediksi batch", type="primary", key="btn_batch", width="stretch")
        a2.button("Bersihkan hasil", key="btn_batch_clear", width="stretch", on_click=_reset_batch)

    if run_batch:
        clean_list = [clean_text("" if pd.isna(t) else str(t)) for t in texts_raw]
        non_empty_idx = [i for i, c in enumerate(clean_list) if c.strip()]
        probs_list = [None] * len(clean_list)
        token_counts = [0] * len(clean_list)
        try:
            with st.spinner(f"Memprediksi {len(non_empty_idx)} sinopsis dengan {MODE_LABELS.get(mode, mode)}..."):
                bar = st.progress(0.0, text="Menyiapkan data...")
                clean_chunk = [clean_list[i] for i in non_empty_idx]
                computed = []
                for start in range(0, len(clean_chunk), BATCH_CHUNK):
                    batch = clean_chunk[start:start + BATCH_CHUNK]
                    computed.append(np.asarray(predictor.proba(batch, mode), dtype=float))
                    done = min(start + len(batch), len(clean_chunk))
                    bar.progress(done / max(len(clean_chunk), 1),
                                 text=f"Memproses {done} dari {len(clean_chunk)} sinopsis...")
                full = np.vstack(computed)
                for pos, idx in enumerate(non_empty_idx):
                    probs_list[idx] = full[pos]
                try:
                    enc = predictor.tok([clean_list[i] for i in non_empty_idx], truncation=False)["input_ids"]
                    for pos, idx in enumerate(non_empty_idx):
                        token_counts[idx] = len(enc[pos])
                except Exception:
                    pass
                bar.empty()
        except Exception as exc:
            st.session_state["batch_error"] = f"Prediksi batch gagal dijalankan: {exc}"
            st.session_state.pop("batch_result", None)
        else:
            records = build_batch_output(texts_raw, clean_list, probs_list, classes,
                                         token_counts=token_counts, max_len=predictor.bert_max_len)
            st.session_state["batch_result"] = {
                "sig": sig, "records": records, "mode": mode, "col": col, "file": uploaded.name,
                "truncated_from": truncated_from, "max_len": predictor.bert_max_len,
            }
            st.session_state.pop("batch_error", None)

    error = st.session_state.get("batch_error")
    if error:
        st.error(error)

    result = st.session_state.get("batch_result")
    if not result:
        return
    if result.get("sig") != sig:
        st.info("Berkas, kolom, atau model berubah. Tekan “Jalankan prediksi batch” untuk memperbarui hasil di bawah.")
        return

    records = result["records"]
    summary = batch_distribution(records, classes)
    conf = summary["mean_conf"]
    top_genre = summary["counts"][0] if summary["counts"] else None
    stats = [
        ("Sinopsis diproses", fmt_int(summary["total"]), f"Model {MODE_LABELS.get(result['mode'], result['mode'])}"),
        ("Rata-rata keyakinan", fmt_pct(conf, 1) if conf is not None else "—",
         "Hanya untuk baris yang berhasil diprediksi"),
        ("Baris ditandai", fmt_int(summary["flagged"]),
         "Perlu dicek manual: kosong, pendek, bukan Inggris, atau terpotong"),
        ("Genre terbanyak", esc(top_genre[0]) if top_genre else "—",
         f"{fmt_int(top_genre[1])} sinopsis" if top_genre else "Belum ada genre teratas"),
    ]
    st.html('<div class="result-block"><div class="stat-grid">' + "".join(
        f'<div class="stat"><p class="stat-label">{esc(a)}</p><p class="stat-value">{b}</p>'
        f'<p class="stat-sub">{esc(c)}</p></div>' for a, b, c in stats) + '</div></div>')

    if summary["predicted"] == 0:
        st.html(notice_html("Semua baris kosong setelah pembersihan sehingga tidak ada prediksi yang bisa "
                            "ditampilkan. Periksa kolom teks yang dipilih.", "accent", "!"))
        return

    dist_rows = []
    for i, (name, cnt) in enumerate(summary["counts"], start=1):
        share = cnt / summary["predicted"] * 100
        dist_rows.append(
            f'<div class="bar-row"><span class="bar-rank">{i}</span><span class="bar-name" title="{esc(name)}">'
            f'{esc(name)}</span><span class="bar-track"><span style="--w:{share:.1f}%"></span></span>'
            f'<span class="bar-val">{fmt_int(cnt)} ({share:.0f}%)</span></div>'
        )
    st.html(
        '<div class="result-block"><div class="card"><p class="card-kicker">Ringkasan distribusi</p>'
        '<h3>Genre teratas per sinopsis</h3>'
        '<p>Persentase dihitung dari '
        f'{fmt_int(summary["predicted"])} sinopsis yang berhasil diprediksi, bukan dari seluruh baris.</p>'
        f'<div class="bars result-block">{"".join(dist_rows)}</div></div></div>'
    )

    disp = pd.DataFrame([
        {
            "No": r["No"],
            "Teks (awal)": r["Teks (awal)"],
            "Genre teratas": r["Genre teratas"],
            "Keyakinan (%)": (round(float(r["Probabilitas"]) * 100, 1)
                              if np.isfinite(r.get("Probabilitas", np.nan)) else None),
            "Top-3": r["Top-3"],
            "Tanda": r["Tanda"],
        } for r in records
    ])
    st.html('<p class="result-block-title">Tabel hasil ('
            + f'{fmt_int(len(records))} baris)</p>')
    st.dataframe(
        disp, width="stretch", hide_index=True, height=min(470, 42 + 35 * len(disp)),
        column_config={
            "No": st.column_config.NumberColumn("No", width="small"),
            "Teks (awal)": st.column_config.TextColumn("Teks (awal)", width="large"),
            "Genre teratas": st.column_config.TextColumn("Genre teratas", width="medium"),
            "Keyakinan (%)": st.column_config.NumberColumn("Keyakinan (%)", format="%.1f", width="small"),
            "Top-3": st.column_config.TextColumn("Top-3", width="large"),
            "Tanda": st.column_config.TextColumn("Tanda", width="medium"),
        },
    )
    st.caption(f"Tanda membantu menemukan baris yang perlu dicek manual: teks kosong, pendek (<{MIN_WORDS} kata), "
               f"bukan bahasa Inggris, atau terpotong (>{result.get('max_len', predictor.bert_max_len)} token). "
               "Baris kosong tidak diprediksi.")
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(uploaded.name).stem)[:40] or "batch"
    st.download_button(
        "Unduh hasil prediksi (CSV)", data=batch_records_to_frame(records).to_csv(index=False).encode("utf-8-sig"),
        file_name=f"hasil_prediksi_{stem}_{result['mode']}.csv", mime="text/csv", key="download_batch",
    )


def render_predict(classes, predictor, results):
    st.html(page_header_html(
        "Ruang kerja",
        "Prediksi genre & <em>bedah alasannya</em>",
        "Uji satu sinopsis atau ratusan sekaligus. Pilih model, baca probabilitas tiap genre, lalu periksa kata "
        "yang paling memengaruhi prediksi lewat LIME."
    ))

    mode_options = ["final", "distilbert"] + (["bilstm"] if "bilstm" in predictor.available_modes else []) + ["compare"]
    if st.session_state.get("mode") not in mode_options:
        st.session_state.pop("mode", None)
    top_upper = max(3, min(8, len(classes)))

    with st.container(key="pred_config"):
        st.html('<div class="panel-head"><h2>Konfigurasi prediksi</h2>'
                '<p>Model dipakai untuk prediksi tunggal; mode batch punya pilihan modelnya sendiri di bawah.</p></div>')
        c_mode, c_topk = st.columns([2.2, 1], gap="large")
        with c_mode:
            mode = st.radio("Model", mode_options, horizontal=True, key="mode",
                            format_func=lambda m: SINGLE_MODE_LABELS.get(m, m))
            desc = predictor.describe_final() if mode == "final" else {
                "distilbert": "DistilBERT",
                "bilstm": "BiLSTM",
                "compare": "Jalankan semua model yang tersedia lalu bandingkan hasilnya.",
            }.get(mode, "")
            st.html(f'<p class="config-hint"><span class="badge badge-green">Aktif</span>'
                    f'<span>{esc(desc)}</span></p>')
        with c_topk:
            top_k = st.slider("Genre teratas ditampilkan", 3, top_upper, min(5, top_upper), key="top_k")

    st.radio("Jenis prediksi", PRED_MODES, horizontal=True, key="seg_pred_type")
    pred_type = st.session_state.get("seg_pred_type") or PRED_MODES[0]

    if pred_type == PRED_MODES[1]:
        with st.container(key="panel_batch"):
            _batch_panel(classes, predictor)
        return

    with st.container(key="layout_predict"):
        c_in, c_out = st.columns([1.02, 0.98], gap="large")
        with c_in:
            with st.container(key="panel_input"):
                st.html(
                    '<div class="panel-head"><span class="step-tag">Langkah 1</span>'
                    '<h2>Tulis atau unggah sinopsis</h2>'
                    '<p>Tempel sinopsis bahasa Inggris, pilih contoh, atau unggah berkas .txt. Teks dibersihkan '
                    'otomatis sebelum masuk ke model.</p></div>'
                )
                st.selectbox("Contoh sinopsis", [EXAMPLE_PLACEHOLDER] + EXAMPLE_NAMES, key="example_choice",
                             on_change=load_example)
                st.file_uploader("Atau unggah berkas .txt", type=["txt"], key="upload_txt", on_change=load_upload)
                st.text_area("Sinopsis buku (bahasa Inggris)", key="text_input", height=235,
                             placeholder="Tempel sinopsis di sini, minimal sekitar 10 kata...")
                with st.container(key="single_actions"):
                    a1, a2 = st.columns([1.45, 1], gap="small")
                    run = a1.button("Prediksi genre", type="primary", key="btn_predict", width="stretch")
                    a2.button("Bersihkan", key="btn_clear", width="stretch", on_click=_clear_single)
                st.html(f'<p class="helper">Minimal sekitar <strong>{MIN_WORDS} kata</strong> bahasa Inggris agar hasil '
                        'lebih andal. Mengganti contoh atau mengunggah berkas akan mengisi kotak teks dan menghapus '
                        'hasil sebelumnya.</p>')
        with c_out:
            with st.container(key="panel_result"):
                st.html(
                    '<div class="panel-head"><span class="step-tag">Langkah 2</span><h2>Hasil prediksi</h2>'
                    '<p>Genre teratas, tingkat keyakinan, peringatan kualitas teks, dan distribusi probabilitas '
                    'muncul di sini.</p></div>'
                )
                if run:
                    text = st.session_state.get("text_input", "") or ""
                    clean = clean_text(text)
                    if not clean.strip():
                        st.warning("Sinopsis masih kosong. Tulis atau tempel teks terlebih dahulu.")
                    else:
                        modes = list(predictor.available_modes) if mode == "compare" else [mode]
                        try:
                            with st.spinner("Memprediksi..."):
                                probs = {m: np.asarray(predictor.proba([clean], m)[0], dtype=float) for m in modes}
                        except Exception as exc:
                            st.error(f"Prediksi gagal dijalankan: {exc}")
                        else:
                            notes = []
                            n_words_clean = count_words(clean)
                            if n_words_clean < MIN_WORDS:
                                notes.append(("warning", f"Sinopsis hanya {n_words_clean} kata; model dilatih pada "
                                                         f"sinopsis minimal {MIN_WORDS} kata, sehingga hasilnya kurang "
                                                         "andal."))
                            if english_score(clean) < EN_THRESHOLD:
                                notes.append(("warning", "Teks ini tampaknya bukan bahasa Inggris (rasio kata umum "
                                                         "Inggris rendah). Model dilatih pada sinopsis berbahasa Inggris, "
                                                         "jadi prediksinya kemungkinan tidak andal."))
                            try:
                                n_tokens = predictor.n_bert_tokens(clean)
                            except Exception:
                                n_tokens = 0
                            if n_tokens > predictor.bert_max_len:
                                notes.append(("info", f"Sinopsis sekitar {n_tokens} token; DistilBERT hanya membaca "
                                                      f"{predictor.bert_max_len} token pertama sehingga bagian akhir teks "
                                                      "tidak dipertimbangkan."))
                            st.session_state["result"] = {
                                "raw": text, "clean": clean, "probs": probs, "mode": mode,
                                "notes": notes, "tokens": n_tokens,
                            }
                            st.session_state.pop("lime", None)
                _single_result_panel(classes, predictor, st.session_state.get("result"),
                                     int(st.session_state.get("top_k", min(5, top_upper))))

    with st.container(key="panel_lime"):
        _lime_panel(classes, predictor, st.session_state.get("result"))


# ============================================================================
# Halaman: Jelajahi Model
# ============================================================================
def _clear_explore():
    st.session_state["explore_text"] = ""
    st.session_state.pop("explore_result", None)


def _explore_lime_display(classes, er):
    p = np.asarray(er["probs"], dtype=float)
    top = int(np.argmax(p))
    cls_name = classes[int(er["label"])]
    st.html(
        '<div class="verdict">'
        f'<div class="verdict-top"><span class="badge badge-green">{esc(MODE_LABELS.get(er["mode"], er["mode"]))}</span>'
        f'<span class="verdict-model">{esc(predictor_label(er["mode"]))}</span></div>'
        '<p class="verdict-label">Prediksi model</p>'
        f'<p class="verdict-genre">{esc(classes[top])}</p>'
        f'<div class="result-meta"><span class="badge badge-neutral">keyakinan {p[top] * 100:.1f}%</span>'
        f'<span class="badge badge-accent">kelas dijelaskan: {esc(cls_name)}</span></div>'
        f'<div class="scorebar"><span style="--w:{p[top] * 100:.1f}%"></span></div></div>'
    )
    with st.container(key="lime_highlight"):
        st.html(highlight_html(er["clean"], er["words"]))
    st.html(
        '<div class="lime-legend">'
        '<span class="legend-item"><span class="legend-dot pos"></span>mendorong kelas ini</span>'
        '<span class="legend-item"><span class="legend-dot neg"></span>menahan kelas ini</span>'
        f'<span>{int(er["samples"])} perturbasi · {len(er["words"])} kata</span></div>'
    )
    words = er["words"]
    if words:
        pos = max(words, key=lambda kv: kv[1])
        neg = min(words, key=lambda kv: kv[1])
        pos_card = (f'<div class="insight"><h4>Pendorong terkuat</h4><p>“{esc(pos[0])}”</p>'
                    f'<small>bobot {pos[1]:+.3f} untuk kelas {esc(cls_name)}.</small></div>')
        if neg[1] < 0:
            neg_card = (f'<div class="insight"><h4>Penahan terkuat</h4><p>“{esc(neg[0])}”</p>'
                        f'<small>bobot {neg[1]:+.3f} untuk kelas {esc(cls_name)}.</small></div>')
        else:
            neg_card = ('<div class="insight"><h4>Penahan terkuat</h4><p>Tidak ada</p>'
                        '<small>Semua kata terpilih bernilai positif untuk kelas ini.</small></div>')
        st.html('<div class="insight-grid">' + pos_card + neg_card + '</div>')
        st.html('<div class="result-block">' + lime_bars_html(words) + '</div>')
    st.caption("LIME menilai kehadiran kata, bukan urutan atau konteks kalimat. Bobotnya lokal untuk satu teks dan "
               "bisa berubah bila jumlah perturbasi, model, atau kelas target diganti.")


def predictor_label(mode: str) -> str:
    return {"final": "Sistem akhir", "distilbert": "DistilBERT",
            "bilstm": "BiLSTM"}.get(mode, mode)


def render_explore(classes, predictor, results):
    results = results or {}
    st.html(page_header_html(
        "Laboratorium model",
        "Bedah cara model <em>membaca</em> cerita",
        "Lihat bagaimana LIME menyorot kata yang menentukan sebuah prediksi, bandingkan kedua arsitektur, dan "
        "periksa kelas mana yang masih sering tertukar."
    ))

    # --- Cara kerja LIME
    lime_steps = [
        ("Variasi teks", "Kata-kata pada sinopsis dihapus atau diganti secara acak berkali-kali untuk membuat "
                         "banyak versi perturbasi."),
        ("Ukur perubahan", "Model memprediksi ulang setiap versi; perubahan probabilitas kelas target dicatat "
                           "sebagai pengaruh kata-kata yang diubah."),
        ("Bobot lokal", "Kata dengan bobot positif mendorong kelas target, bobot negatif menahannya. Hasilnya "
                        "hanya berlaku untuk sinopsis ini."),
    ]
    st.html(
        '<section class="section"><div class="section-head"><div class="section-head-copy">'
        '<p class="card-kicker">Penjelasan model</p><h2 class="section-title">LIME dalam tiga langkah</h2>'
        '<p class="section-desc">LIME (Local Interpretable Model-agnostic Explanations) memperlakukan model sebagai '
        'kotak hitam: cukup beri teks, ia mengembalikan probabilitas kelas.</p></div></div>'
        '<div class="lime-steps">' + "".join(
            f'<article class="card"><span class="step-no">{i:02d}</span><h3>{esc(t)}</h3><p>{esc(d)}</p></article>'
            for i, (t, d) in enumerate(lime_steps, start=1)) + '</div>'
        '<div class="result-block">' + notice_html(
            "<strong>Batas penting.</strong> LIME menjelaskan satu prediksi, bukan seluruh perilaku model. Ia "
            "mengabaikan urutan kata dan konteks, dan bobot dapat bergeser jika jumlah perturbasi diubah.",
            "accent", "!") + '</div></section>'
    )

    # --- LIME interaktif
    with st.container(key="panel_explore_lime"):
        st.html(
            '<div class="panel-head"><span class="step-tag">Coba sendiri</span><h2>Panel penjelasan LIME</h2>'
            '<p>Tulis sinopsis, pilih model dan kelas target, lalu lihat kata mana yang paling berpengaruh. Kamu juga '
            'bisa memakai panel LIME di halaman Prediksi setelah melakukan prediksi.</p></div>'
        )
        st.session_state.setdefault("explore_text", EXAMPLES[EXAMPLE_NAMES[0]])
        st.text_area("Teks yang akan dijelaskan (bahasa Inggris)", key="explore_text", height=170,
                     placeholder="Tulis atau tempel sinopsis berbahasa Inggris...")
        modes = list(predictor.available_modes)
        if st.session_state.get("explore_mode") not in modes:
            st.session_state.pop("explore_mode", None)
        cls_options = [AUTO_LABEL] + list(classes)
        if st.session_state.get("explore_cls") not in cls_options:
            st.session_state.pop("explore_cls", None)
        with st.container(key="explore_controls"):
            c1, c2 = st.columns([1, 1.2], gap="medium")
            with c1:
                em = st.selectbox("Model", modes, key="explore_mode",
                                  format_func=lambda m: MODE_LABELS.get(m, m))
            with c2:
                chosen_cls = st.selectbox("Kelas yang dijelaskan", cls_options, key="explore_cls")
        with st.expander("Pengaturan LIME"):
            st.slider("Jumlah perturbasi", 100, 1000, 200, 50, key="explore_samples",
                      help="Lebih banyak = lebih stabil, tetapi lebih lambat.")
            st.slider("Jumlah kata ditampilkan", 5, 15, 10, key="explore_features")
        with st.container(key="explore_actions"):
            a1, a2, _sp = st.columns([1.3, 1, 1.9])
            run = a1.button("Jelaskan dengan LIME", type="primary", key="btn_explore_lime", width="stretch")
            a2.button("Bersihkan", key="btn_explore_clear", width="stretch", on_click=_clear_explore)

        if run:
            text = st.session_state.get("explore_text", "") or ""
            clean = clean_text(text)
            if not clean.strip():
                st.warning("Teks masih kosong. Tulis atau tempel sinopsis terlebih dahulu.")
            else:
                try:
                    with st.spinner("Menghitung prediksi dan penjelasan LIME..."):
                        p = np.asarray(predictor.proba([clean], em)[0], dtype=float)
                        label = int(np.argmax(p)) if chosen_cls == AUTO_LABEL else list(classes).index(chosen_cls)
                        words = explain_text(
                            clean, lambda t, m=em: predictor.proba(list(t), m), classes, label,
                            num_features=int(st.session_state.get("explore_features", 10)),
                            num_samples=int(st.session_state.get("explore_samples", 200)),
                        )
                except Exception as exc:
                    st.error(f"Penjelasan LIME gagal dihitung: {exc}")
                else:
                    st.session_state["explore_result"] = {
                        "clean": clean, "mode": em, "label": label, "probs": p,
                        "words": [(str(w), float(v)) for w, v in words],
                        "samples": int(st.session_state.get("explore_samples", 200)),
                        "text": text,
                    }

        er = st.session_state.get("explore_result")
        if er:
            st.html('<div class="result-block">' + '<p class="result-block-title">Hasil penjelasan</p></div>')
            _explore_lime_display(classes, er)
        else:
            st.html('<div class="result-block">' + empty_state_html(
                "search", "Belum ada penjelasan",
                "Teks contoh sudah terisi di atas. Tekan “Jelaskan dengan LIME” untuk melihat kata yang mendorong "
                "atau menahan prediksi kelas target.", "Coba ganti model atau kelas target untuk membandingkan.") + '</div>')

    # --- Perbandingan model
    cards = model_cards_html(results)
    st.html(
        '<section class="section"><div class="section-head"><div class="section-head-copy">'
        '<p class="card-kicker">Perbandingan model</p><h2 class="section-title">BiLSTM vs DistilBERT</h2>'
        '<p class="section-desc">Kedua model melihat teks yang sudah dibersihkan dengan cara sama. DistilBERT '
        'memahami konteks dua arah lewat mekanisme atensi, sedangkan BiLSTM membaca urutan kata ke depan dan ke '
        'belakang lalu mengambil representasi terkuatnya.</p></div></div>'
        + (cards if cards else empty_state_html(
            "chart", "Perbandingan belum tersedia",
            "Metrik BiLSTM dan DistilBERT belum ada di model/results.json.")) + '</section>'
    )

    # --- F1 per kelas
    pc_bert = (results.get("distilbert") or {}).get("per_class")
    pc_lstm = (results.get("bilstm") or {}).get("per_class")
    available_pc = [k for k, v in (("distilbert", pc_bert), ("bilstm", pc_lstm)) if isinstance(v, dict) and v]
    if available_pc:
        if st.session_state.get("seg_metric_model") not in available_pc:
            st.session_state.pop("seg_metric_model", None)
        st.html(
            '<section class="section"><div class="section-head"><div class="section-head-copy">'
            '<p class="card-kicker">Per kelas</p><h2 class="section-title">Di genre mana model kuat dan lemah?</h2>'
            '<p class="section-desc">F1 menggabungkan presisi dan recall. Kelas dengan F1 rendah berarti model sering '
            'salah mengenalinya atau melewatkannya; dukungan (support) menunjukkan jumlah contoh uji kelas itu.</p>'
            '</div></div>'
        )
        chosen_model = st.radio("Model untuk rincian per kelas", available_pc, horizontal=True,
                                key="seg_metric_model", format_func=lambda m: MODE_LABELS.get(m, m))
        pc = {"distilbert": pc_bert, "bilstm": pc_lstm}[chosen_model]
        rows = []
        for cname, m in pc.items():
            if not isinstance(m, dict):
                continue
            rows.append((cname, float(m.get("f1", 0.0)), m))
        rows.sort(key=lambda item: -item[1])
        bar_rows = []
        for rank, (cname, f1, m) in enumerate(rows, start=1):
            pct = float(np.clip(f1, 0.0, 1.0)) * 100
            cls = "bar-row top" if rank == 1 else "bar-row"
            bar_rows.append(
                f'<div class="{cls}"><span class="bar-rank">{rank}</span>'
                f'<span class="bar-name" title="{esc(cname)} · n={m.get("support", "—")}">{esc(cname)}</span>'
                f'<span class="bar-track"><span style="--w:{pct:.1f}%"></span></span>'
                f'<span class="bar-val">{f1:.3f}</span></div>'
            )
        strongest = rows[0] if rows else None
        weakest = rows[-1] if rows else None
        insight = ''
        if strongest and weakest and len(rows) > 1:
            insight = (
                '<div class="insight-grid result-block">'
                f'<div class="insight"><h4>Kelas terkuat</h4><p>{esc(strongest[0])}</p>'
                f'<small>F1 {strongest[1]:.3f} · support {strongest[2].get("support", "—")}</small></div>'
                f'<div class="insight"><h4>Kelas terlemah</h4><p>{esc(weakest[0])}</p>'
                f'<small>F1 {weakest[1]:.3f} · support {weakest[2].get("support", "—")}</small></div></div>'
            )
        st.html(
            '<div class="card"><p class="card-kicker">F1 per kelas · ' + esc(MODE_LABELS.get(chosen_model, chosen_model)) +
            '</p><h3>Peringkat F1 pada data uji</h3>'
            f'<div class="bars result-block">{"".join(bar_rows)}</div>{insight}</div>'
        )
        tbl_rows = [
            [esc(cname), fmt_num(m.get("precision"), 3), fmt_num(m.get("recall"), 3), fmt_num(m.get("f1"), 3),
             fmt_int(m.get("support"))]
            for cname, _, m in rows
        ]
        with st.expander("Tabel lengkap presisi, recall, dan support per kelas"):
            st.html(_table_html(["Kelas", "Presisi", "Recall", "F1", "Support"], tbl_rows,
                                numeric_cols=(1, 2, 3, 4), model_col=0))
        st.html('</section>')
    else:
        st.html(
            '<section class="section"><div class="section-head"><div class="section-head-copy">'
            '<p class="card-kicker">Per kelas</p><h2 class="section-title">F1 per kelas</h2></div></div>'
            + empty_state_html("table", "Rincian per kelas belum tersedia",
                               "model/results.json belum memuat metrik precision, recall, dan F1 per kelas. "
                               "Jalankan ulang skrip evaluasi untuk melengkapinya.") + '</section>'
        )

    # --- Kesalahan umum
    conf_cards = []
    for key, name in (("distilbert", "DistilBERT"), ("bilstm", "BiLSTM")):
        confs = (results.get(key) or {}).get("top_confusions")
        if not isinstance(confs, list) or not confs:
            continue
        items = []
        for c in confs[:5]:
            if not isinstance(c, dict):
                continue
            items.append(
                '<li><span class="confusion-pair">' + esc(c.get("benar", "?")) + '<span>→</span>' +
                esc(c.get("prediksi", "?")) + '</span>'
                f'<span class="confusion-count">{fmt_int(c.get("jumlah"))}×</span>'
                f'<span class="confusion-note">{fmt_num(c.get("persen_dari_kelas"), 1)}% dari kelas sebenarnya</span></li>'
            )
        conf_cards.append(
            f'<article class="confusion-card"><h3>{esc(name)} — kesalahan terbanyak</h3>'
            f'<ul class="confusion-list">{"".join(items)}</ul></article>'
        )
    if conf_cards:
        st.html(
            '<section class="section"><div class="section-head"><div class="section-head-copy">'
            '<p class="card-kicker">Pola kesalahan</p><h2 class="section-title">Kelas yang paling sering tertukar</h2>'
            '<p class="section-desc">Pasangan “kelas sebenarnya → prediksi model” dengan jumlah kejadian terbanyak '
            'pada data uji. Kesalahan wajar terjadi pada genre yang maknanya beririsan, misalnya Young Adult dengan '
            'Fantasy atau Romance.</p></div></div>'
            f'<div class="confusion-grid">{"".join(conf_cards)}</div></section>'
        )
    else:
        st.html(
            '<section class="section"><div class="section-head"><div class="section-head-copy">'
            '<p class="card-kicker">Pola kesalahan</p><h2 class="section-title">Kelas yang paling sering tertukar</h2>'
            '</div></div>' + empty_state_html(
                "info", "Daftar kesalahan umum belum tersedia",
                "Artefak results.json belum memuat pasangan kelas yang sering tertukar.") + '</section>'
        )

    # --- Figur F1 per kelas
    fig_path = ASSETS_DIR / "f1_per_class.png"
    with st.container(key="fig_f1_per_class"):
        if fig_path.is_file():
            st.image(str(fig_path), caption="Gambar 1. Perbandingan F1 per kelas: BiLSTM vs DistilBERT.", width="stretch")
        else:
            st.html(empty_state_html(
                "chart", "Gambar F1 per kelas tidak ditemukan",
                "Letakkan f1_per_class.png di folder assets/ untuk menampilkannya di sini."))

    # --- Figur contoh LIME (data uji)
    lime_fig = ASSETS_DIR / "lime_example.png"
    if lime_fig.is_file():
        with st.container(key="fig_lime_example"):
            st.image(str(lime_fig), caption="Gambar 2. Contoh penjelasan LIME pada sinopsis data uji (BiLSTM vs DistilBERT).",
                     width="stretch")


# ============================================================================
# Halaman: Performa & Tentang
# ============================================================================
def _figure_card(fname: str, caption: str, key: str):
    path = ASSETS_DIR / fname
    with st.container(key=f"fig_{key}"):
        if path.is_file():
            st.image(str(path), caption=caption, width="stretch")
        else:
            st.html(empty_state_html(
                "chart", "Gambar belum tersedia",
                f"Berkas {fname} tidak ditemukan di folder assets/. Jalankan skrip evaluasi untuk membuatnya."))


def render_performance(classes, predictor, results):
    results = results or {}
    final_cfg = read_json("final_system.json") or {}
    ds = results.get("dataset") if isinstance(results.get("dataset"), dict) else {}
    lstm = results.get("bilstm") or {}
    bert = results.get("distilbert") or {}

    st.html(page_header_html(
        "Bukti & dokumentasi",
        "Angka di balik <em>lampu</em> ini",
        "Semua metrik dihitung pada data uji yang tidak dipakai saat pelatihan. Halaman ini juga merangkum "
        "metodologi, keterbatasan, dan artefak visual proyek."
    ))

    # --- Metrik utama & tabel
    f1_l = predicate_or_none(lstm.get("f1_macro"))
    f1_b = predicate_or_none(bert.get("f1_macro"))
    diff = results.get("distilbert_minus_bilstm_f1_macro") if isinstance(
        results.get("distilbert_minus_bilstm_f1_macro"), dict) else None
    st.html(
        '<section class="section"><div class="section-head"><div class="section-head-copy">'
        '<p class="card-kicker">Data uji</p><h2 class="section-title">Metrik utama</h2>'
        f'<p class="section-desc">Dievaluasi pada {fmt_int(ds.get("n_test") or results.get("n_test"))} sinopsis uji. '
        'Macro-F1 menjadi metrik utama karena memberi bobot setara untuk semua genre, termasuk kelas minoritas.</p>'
        '</div></div>'
    )
    if not lstm and not bert:
        st.html(empty_state_html(
            "chart", "Metrik evaluasi belum tersedia",
            "model/results.json tidak ditemukan atau tidak berisi metrik BiLSTM maupun DistilBERT. "
            "Jalankan evaluasi pada data uji lalu salin hasilnya ke folder model/."))
        st.html('</section>')
    else:
        final_metrics = final_cfg.get("metrics_test") if isinstance(final_cfg.get("metrics_test"), dict) else None
        f1_final = predicate_or_none((final_metrics or {}).get("f1_macro"))
        stats = []
        if f1_final is not None:
            stats.append(("Macro-F1 · Sistem akhir", f"{f1_final:.4f}",
                          "Akurasi " + fmt_pct(final_metrics.get("accuracy")) + " · " + predictor.describe_final()))
        if f1_b is not None:
            stats.append(("Macro-F1 · DistilBERT", f"{f1_b:.4f}",
                          "Akurasi " + fmt_pct(bert.get("accuracy")) + " · baseline"))
        if f1_l is not None:
            stats.append(("Macro-F1 · BiLSTM", f"{f1_l:.4f}",
                          "Akurasi " + fmt_pct(lstm.get("accuracy")) + " · baseline dari nol"))
        if f1_final is None:
            if diff and diff.get("mean") is not None:
                stats.append(("Selisih DistilBERT − BiLSTM", f"{float(diff['mean']):+.4f}",
                              "Positif berarti DistilBERT lebih baik"))
            elif f1_b is not None and f1_l is not None:
                stats.append(("Selisih DistilBERT − BiLSTM", f"{f1_b - f1_l:+.4f}",
                              "Dihitung dari macro-F1 pada data uji"))
        stats.append(("Baseline tebakan mayoritas", fmt_pct(results.get("majority_baseline_accuracy")),
                      "Selalu menebak kelas terbanyak"))
        st.html('<div class="stat-grid">' + "".join(
            f'<div class="stat{" accent" if i == 0 else ""}"><p class="stat-label">{esc(a)}</p>'
            f'<p class="stat-value">{esc(b)}</p><p class="stat-sub">{esc(c)}</p></div>'
            for i, (a, b, c) in enumerate(stats)) + '</div>')

        rows = []
        for key, name in (("bilstm", "BiLSTM (baseline)"), ("distilbert", "DistilBERT (baseline)")):
            m = results.get(key)
            if not isinstance(m, dict):
                continue
            ci = m.get("macro_f1_ci95")
            ci_text = f"[{fmt_num(ci[0], 3)}, {fmt_num(ci[1], 3)}]" if isinstance(ci, (list, tuple)) and len(ci) == 2 else "—"
            rows.append([
                esc(name), fmt_num(m.get("accuracy"), 4), fmt_num(m.get("precision_macro"), 4),
                fmt_num(m.get("recall_macro"), 4), fmt_num(m.get("f1_macro"), 4), esc(ci_text),
                fmt_num(m.get("f1_weighted"), 4), fmt_int(m.get("params")),
                "—" if m.get("best_epoch") is None else str(m.get("best_epoch")),
            ])
        if final_metrics and f1_final is not None:
            total_params = None
            if lstm.get("params") is not None and bert.get("params") is not None:
                total_params = int(lstm["params"]) + int(bert["params"]) if final_cfg.get("use_ensemble") else int(bert["params"])
            rows.append([
                esc("Sistem akhir (ensemble)"), fmt_num(final_metrics.get("accuracy"), 4),
                fmt_num(final_metrics.get("precision_macro"), 4), fmt_num(final_metrics.get("recall_macro"), 4),
                fmt_num(final_metrics.get("f1_macro"), 4), "—",
                fmt_num(final_metrics.get("f1_weighted"), 4), fmt_int(total_params), "—",
            ])
        if rows:
            st.html('<div class="result-block">' + _table_html(
                ["Model", "Accuracy", "Presisi macro", "Recall macro", "F1 macro", "CI95 F1 macro",
                 "F1 weighted", "Parameter", "Epoch terbaik"], rows,
                numeric_cols=(1, 2, 3, 4, 5, 6, 7, 8), model_col=0) + '</div>')
            st.html('<p class="table-note">CI95 = interval kepercayaan 95% hasil bootstrap 1.000 resampel pada data '
                    'uji. Parameter adalah jumlah bobot yang dapat dilatih; epoch terbaik dipilih berdasarkan '
                    'macro-F1 validasi.</p>')

        # --- Bootstrap
        boot_cards = []
        for key, name, m in (("bilstm", "BiLSTM", lstm), ("distilbert", "DistilBERT", bert)):
            ci = m.get("macro_f1_ci95")
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                boot_cards.append(
                    f'<div class="stat"><p class="stat-label">CI95 macro-F1 · {name}</p>'
                    f'<p class="stat-value" style="font-size:clamp(1.35rem,2.2vw,1.75rem)">'
                    f'{fmt_num(ci[0], 3)} – {fmt_num(ci[1], 3)}</p>'
                    f'<p class="stat-sub">Rentang wajar skor jika data uji diambil ulang secara acak.</p></div>'
                )
        if boot_cards:
            diff_html = ""
            if diff and isinstance(diff.get("ci95"), (list, tuple)) and len(diff["ci95"]) == 2:
                lo, hi = diff["ci95"]
                significant = "Tidak mencakup nol" if (lo > 0 or hi < 0) else "Mencakup nol"
                diff_html = (
                    '<div class="result-block">' + notice_html(
                        f"<strong>Uji berpasangan DistilBERT − BiLSTM.</strong> Selisih rata-rata macro-F1 "
                        f"<strong>{float(diff.get('mean', 0)):+.4f}</strong> dengan CI95 "
                        f"<strong>[{float(lo):+.4f}, {float(hi):+.4f}]</strong>. {significant}, sehingga keunggulan "
                        "DistilBERT konsisten pada resampel data uji ini.", "info", "±") + '</div>'
                )
            st.html('<div class="result-block"><div class="stat-grid cols-2">' + "".join(boot_cards) +
                    '</div></div>' + diff_html)

        # --- Sistem akhir / tangga peningkatan
        ladder = final_cfg.get("ladder") if isinstance(final_cfg.get("ladder"), list) else []
        if ladder:
            dicts = [item for item in ladder if isinstance(item, dict)]
            headers = list(dicts[0].keys()) if dicts else []
            if headers:
                ladder_rows = []
                for item in dicts:
                    row = []
                    for h in headers:
                        v = item.get(h)
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            row.append(fmt_num(v, 4))
                        else:
                            row.append(esc(v if v is not None else "—"))
                    ladder_rows.append(row)
                st.html(
                    '<div class="result-block"><div class="section-head"><div class="section-head-copy">'
                    '<p class="card-kicker">Sistem akhir</p><h2 class="section-title">Tangga peningkatan</h2>'
                    '<p class="section-desc">Setiap baris adalah tahap yang diuji pada validasi dan data uji.</p>'
                    '</div></div>' + _table_html(headers, ladder_rows, numeric_cols=tuple(range(1, len(headers))),
                                                 model_col=0) + '</div>'
                )
            boot = final_cfg.get("bootstrap_diff_macro_f1_vs_baseline")
            if isinstance(boot, dict) and isinstance(boot.get("ci95"), (list, tuple)) and len(boot["ci95"]) == 2:
                lo, hi = boot["ci95"]
                st.caption(f"Selisih macro-F1 sistem akhir terhadap DistilBERT baseline: {float(boot.get('mean', 0)):+.4f} "
                           f"(bootstrap 95%: {lo:+.4f} sampai {hi:+.4f}).")
            if (ASSETS_DIR / "improvement.png").is_file():
                _figure_card("improvement.png", "Gambar 2. Tangga peningkatan macro-F1 dan F1 per kelas: baseline vs sistem akhir.", "improvement")
        else:
            desc_final = predictor.describe_final()
            notes = " ".join(predictor.notes) if predictor.notes else ""
            st.html('<div class="result-block">' + notice_html(
                f"<strong>Sistem akhir saat ini: {esc(desc_final)}.</strong> Berkas <code>final_system.json</code> belum "
                "tersedia di folder model/, sehingga tahap ensemble, penyesuaian bias kelas, dan tangga peningkatan "
                "belum diaktifkan di aplikasi. Halaman ini hanya menampilkan model baseline yang artefaknya nyata "
                f"tersedia. {esc(notes)}", "info", "i") + '</div>')
    st.html('</section>')

    # --- Confusion matrix
    st.html(
        '<section class="section"><div class="section-head"><div class="section-head-copy">'
        '<p class="card-kicker">Analisis kesalahan</p><h2 class="section-title">Confusion matrix data uji</h2>'
        '<p class="section-desc">Baris adalah kelas sebenarnya, kolom adalah prediksi model. Angka pada diagonal '
        'adalah prediksi benar; sel di luar diagonal menunjukkan ke mana kesalahan mengalir.</p></div></div>'
    )
    with st.container(key="layout_figs"):
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _figure_card("distilbert_cm.png", "Gambar 3. Confusion matrix DistilBERT baseline (data uji).", "distilbert_cm")
        with c2:
            _figure_card("bilstm_cm.png", "Gambar 4. Confusion matrix BiLSTM baseline (data uji).", "bilstm_cm")
    st.html('</section>')

    # --- Kurva training
    st.html(
        '<section class="section"><div class="section-head"><div class="section-head-copy">'
        '<p class="card-kicker">Proses pelatihan</p><h2 class="section-title">Kurva pelatihan</h2>'
        '<p class="section-desc">Perbandingan loss dan macro-F1 pada data latih dan validasi per epoch. Epoch terbaik '
        'dipilih dari macro-F1 validasi, bukan dari data uji.</p></div></div>'
    )
    with st.container(key="layout_figs_curve"):
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _figure_card("distilbert_curve.png", "Gambar 5. Kurva pelatihan DistilBERT baseline.", "distilbert_curve")
        with c2:
            _figure_card("bilstm_curve.png", "Gambar 6. Kurva pelatihan BiLSTM baseline.", "bilstm_curve")
    st.html('</section>')

    # --- Dokumentasi & keterbatasan
    seed = ds.get("seed", results.get("seed", 42))
    split_text = (f"{fmt_int(ds.get('n_train'))} latih · {fmt_int(ds.get('n_val'))} validasi · "
                  f"{fmt_int(ds.get('n_test'))} uji") if ds.get("n_train") is not None else "pembagian latih/validasi/uji"
    n_total_text = f"{fmt_int(ds.get('n_total'))} sinopsis" if ds.get("n_total") is not None else "sinopsis yang lolos penyaringan"
    about_html = (
        '<article class="card"><p class="card-kicker">Tentang proyek</p><h3>Lentera Aksara</h3>'
        '<p><strong>Tugas.</strong> Memprediksi genre sebuah buku dari teks sinopsis berbahasa Inggris '
        f'(klasifikasi teks {len(classes)} kelas): {esc(", ".join(classes))}.</p>'
        '<p><strong>Data.</strong> Comprehensive Literary Greats Dataset (Kaggle, The Devastator) berisi data buku '
        'Goodreads. Karena satu buku punya banyak genre, label diambil dari genre pertama pada daftar yang termasuk '
        'peta 12 kelas (misalnya Mystery, Thriller, dan Crime digabung). Setelah pembersihan: '
        f'{n_total_text}, dibagi {split_text} (seed {seed}).</p>'
        '<p><strong>Model.</strong> BiLSTM dilatih dari nol (Embedding → BiLSTM dua arah → max-pooling → Dense). '
        'DistilBERT adalah fine-tuning <code>distilbert-base-uncased</code>. Sistem akhir saat ini: '
        f'{esc(predictor.describe_final())}.</p>'
        '<p><strong>Penjelasan.</strong> LIME (paket <code>lime</code>) dipakai untuk menyorot kata yang mendorong '
        'atau menahan kelas target; pembersihan teks mengikuti aturan yang sama persis dengan saat pelatihan.</p>'
        '</article>'
    )
    limits_html = (
        '<article class="card"><p class="card-kicker">Keterbatasan</p><h3>Yang perlu diingat saat membaca hasil</h3>'
        '<p><strong>Bahasa dan panjang.</strong> Model hanya dilatih pada sinopsis berbahasa Inggris minimal '
        f'{MIN_WORDS} kata. Teks non-Inggris atau sangat pendek tetap bisa diprediksi, tetapi hasilnya kurang andal '
        'dan aplikasi menampilkan peringatan.</p>'
        '<p><strong>Genre itu subjektif.</strong> Batas antar genre kabur, terutama Young Adult (kategori audiens) '
        'dengan Fantasy atau Romance, serta Classics (status buku). Sebagian kesalahan model wajar terjadi di sana.</p>'
        '<p><strong>Petunjuk semu.</strong> Sebagian sinopsis latih masih memuat frasa katalog edisi (misalnya '
        '“alternate cover”), yang berpotensi dipelajari model sebagai petunjuk semu.</p>'
        '<p><strong>Pemotongan teks.</strong> DistilBERT hanya membaca '
        f'{predictor.bert_max_len} token pertama; bagian akhir sinopsis panjang tidak dipertimbangkan. LIME juga '
        'hanya menjelaskan kehadiran kata untuk satu contoh, bukan hubungan sebab-akibat.</p>'
        '<p><strong>Reproduksibilitas.</strong> Hasil dapat berbeda sedikit antar lingkungan (CPU/GPU, versi pustaka). '
        'Baca metrik sebagai perkiraan performa, bukan jaminan.</p></article>'
    )
    st.html(
        '<section class="section"><div class="section-head"><div class="section-head-copy">'
        '<p class="card-kicker">Dokumentasi</p><h2 class="section-title">Tentang proyek & keterbatasan</h2>'
        '<p class="section-desc">Ringkasan metodologi dan hal-hal yang perlu diingat sebelum memakai prediksi untuk '
        'keperluan nyata.</p></div></div>'
        f'<div class="doc-grid" id="doc-grid">{about_html}{limits_html}</div></section>'
    )


# ============================================================================
# Titik masuk
# ============================================================================
def main():
    st.set_page_config(
        page_title="Lentera Aksara — Klasifikasi Genre Buku",
        page_icon="📖",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()

    predictor, error = None, None
    try:
        predictor = load_predictor(str(MODEL_DIR), get_hf_repo())
    except ModelNotFoundError as exc:
        error = exc
    except Exception as exc:  # artefak rusak / dependensi bermasalah: tampilkan halaman error yang ramah
        error = RuntimeError(f"Gagal memuat model: {exc}")

    render_topbar(predictor is not None)
    if error is not None:
        render_model_error(error)
        render_footer()
        return

    classes = list(predictor.classes)
    results = read_json("results.json") or {}
    page = st.session_state.get("nav_page") or "Beranda"
    if page not in PAGES:
        page = "Beranda"

    if page == "Beranda":
        render_home(classes, results)
    elif page == "Prediksi":
        render_predict(classes, predictor, results)
    elif page == "Jelajahi Model":
        render_explore(classes, predictor, results)
    else:
        render_performance(classes, predictor, results)
    render_footer()


if __name__ == "__main__":
    main()



