"""Penjelasan prediksi dengan LIME dan penyorotan kata."""
import html
import re


def explain_text(text, predict_fn, class_names, label, num_features=10, num_samples=300, seed=42):
    """Mengembalikan daftar (kata, bobot) untuk kelas `label`.

    Bobot positif mendorong kelas itu, negatif menahannya. LIME hanya menilai kehadiran kata
    (bukan urutan) dan bersifat lokal untuk satu sinopsis.
    """
    from lime.lime_text import LimeTextExplainer
    explainer = LimeTextExplainer(class_names=list(class_names), random_state=seed)
    exp = explainer.explain_instance(text, predict_fn, labels=(int(label),),
                                     num_features=num_features, num_samples=num_samples)
    return exp.as_list(label=int(label))


def highlight_html(text, weights):
    """HTML satu baris: kata berbobot diberi latar hijau (mendorong) atau merah (menahan)."""
    wmap = dict(weights)
    max_w = max((abs(v) for v in wmap.values()), default=0.0) or 1.0
    out = []
    for part in re.split(r"(\W+)", text):
        esc = html.escape(part).replace("$", "&#36;")
        w = wmap.get(part)
        if w is None or not part.strip():
            out.append(esc)
            continue
        alpha = 0.18 + 0.62 * min(1.0, abs(w) / max_w)
        rgb = "46,160,67" if w > 0 else "218,54,51"
        out.append(f'<span title="bobot {w:+.3f}" style="background:rgba({rgb},{alpha:.2f});'
                   f'padding:1px 4px;border-radius:5px">{esc}</span>')
    return '<div style="line-height:2;font-size:1rem">' + "".join(out) + "</div>"
