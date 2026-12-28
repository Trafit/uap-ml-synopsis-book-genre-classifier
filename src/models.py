"""Pemuatan model dan prediksi (BiLSTM, DistilBERT, dan sistem akhir)."""
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")   # sama dengan bagian 3 notebook
MODES = ("final", "distilbert", "bilstm")


class ModelNotFoundError(FileNotFoundError):
    """Berkas model yang dibutuhkan tidak ditemukan."""


class BiLSTMClassifier(nn.Module):
    """Arsitektur identik dengan bagian 3 notebook (nama parameter harus sama agar state_dict cocok)."""

    def __init__(self, vocab_size, emb_dim, hidden, n_classes, dropout, pad_idx=0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.emb_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x, lengths):
        e = self.emb_drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]).unsqueeze(-1)
        out = out.masked_fill(~mask, float("-inf"))
        return self.fc(self.drop(out.max(dim=1).values))


def _read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _has_weights(folder: Path) -> bool:
    return (folder / "config.json").is_file() and any(
        (folder / n).is_file() for n in ("model.safetensors", "pytorch_model.bin"))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class GenrePredictor:
    """Memuat komponen sistem dan menyediakan probabilitas 12 kelas untuk teks BERSIH.

    Teks harus sudah dilewatkan ke `src.preprocessing.clean_text` oleh pemanggil.
    Mode: "final" (DistilBERT + BiLSTM + bias kelas sesuai final_system.json),
    "distilbert", dan "bilstm".
    """

    def __init__(self, model_dir, hf_repo=None, device=None):
        self.model_dir = Path(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.notes = []

        fs_path = self.model_dir / "final_system.json"
        self.has_final_system = fs_path.is_file()
        if self.has_final_system:
            self.cfg = _read_json(fs_path)
            self.classes = self.cfg["classes"]
            bert_sub = self.cfg.get("bert_dir", "distilbert_final")
            lstm_sub = self.cfg.get("lstm_dir", "bilstm_final")
            self.bert_max_len = int(self.cfg.get("bert_max_len", 256))
            self.w_bert = float(self.cfg.get("bert_weight", 1.0))
            self.use_ensemble = bool(self.cfg.get("use_ensemble", False))
            self.bias = (np.array(self.cfg["class_bias"], dtype=np.float64)
                         if self.cfg.get("use_bias") else None)
        else:
            lm_path = self.model_dir / "label_map.json"
            if not lm_path.is_file():
                raise ModelNotFoundError(
                    f"Tidak ada final_system.json maupun label_map.json di {self.model_dir}. "
                    "Salin hasil notebook ke folder model/ (lihat DEPLOY.md).")
            self.cfg = {}
            self.classes = _read_json(lm_path)["classes"]
            bert_sub, lstm_sub = "distilbert", "bilstm"
            self.bert_max_len = 256
            self.w_bert, self.use_ensemble, self.bias = 1.0, False, None
            self.notes.append("final_system.json tidak ditemukan: 'sistem akhir' memakai DistilBERT baseline saja.")
        self.n_classes = len(self.classes)

        self._load_bert(bert_sub, hf_repo)
        self._load_lstm(lstm_sub)

        if self.use_ensemble and self.lstm is None:
            self.use_ensemble = False
            self.notes.append("BiLSTM tidak ditemukan: ensemble dinonaktifkan, sistem akhir memakai DistilBERT saja.")

    # ------------------------------------------------------------------ pemuatan
    def _load_bert(self, subdir, hf_repo):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        local = self.model_dir / subdir
        if _has_weights(local):
            source = str(local)
        elif hf_repo:
            source = hf_repo
            self.notes.append(f"Bobot DistilBERT diunduh dari Hugging Face Hub: {hf_repo}")
        else:
            raise ModelNotFoundError(
                f"Bobot DistilBERT tidak ditemukan di {local}. Letakkan folder hasil notebook di sana, "
                "atau set HF_MODEL_REPO ke repo model di Hugging Face Hub (lihat DEPLOY.md).")
        self.tok = AutoTokenizer.from_pretrained(source)
        self.bert = AutoModelForSequenceClassification.from_pretrained(source).to(self.device).eval()
        if self.bert.config.num_labels != self.n_classes:
            raise ValueError(f"Jumlah kelas DistilBERT ({self.bert.config.num_labels}) "
                             f"tidak sama dengan jumlah kelas sistem ({self.n_classes}).")

    def _load_lstm(self, subdir):
        self.lstm = None
        folder = self.model_dir / subdir
        needed = [folder / n for n in ("bilstm.pt", "vocab.json", "config.json")]
        if not all(p.is_file() for p in needed):
            self.notes.append("BiLSTM tidak ditemukan: hanya DistilBERT yang tersedia.")
            return
        cfg = _read_json(folder / "config.json")
        self.itos = _read_json(folder / "vocab.json")
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.lstm_cfg = cfg
        model = BiLSTMClassifier(cfg["vocab_size"], cfg["emb_dim"], cfg["hidden"],
                                 cfg["n_classes"], cfg["dropout"], cfg.get("pad_idx", 0))
        state = torch.load(folder / "bilstm.pt", map_location=self.device)
        model.load_state_dict(state)
        self.lstm = model.to(self.device).eval()

    # ------------------------------------------------------------------ informasi
    @property
    def available_modes(self):
        modes = ["final", "distilbert"]
        if self.lstm is not None:
            modes.append("bilstm")
        return modes

    def describe_final(self) -> str:
        parts = ["DistilBERT"]
        if self.use_ensemble:
            parts.append(f"BiLSTM (bobot DistilBERT {self.w_bert:.2f})")
        if self.bias is not None:
            parts.append("penyesuaian bias kelas")
        return " + ".join(parts)

    def n_bert_tokens(self, text: str) -> int:
        return len(self.tok(text, truncation=False)["input_ids"])

    # ------------------------------------------------------------------ probabilitas
    @torch.inference_mode()
    def proba_bert(self, texts, batch_size=32):
        texts, out = list(texts), []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], truncation=True, max_length=self.bert_max_len,
                           padding=True, return_tensors="pt")
            logits = self.bert(input_ids=enc["input_ids"].to(self.device),
                               attention_mask=enc["attention_mask"].to(self.device)).logits
            out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        return np.vstack(out)

    def _encode_lstm(self, text):
        unk = self.lstm_cfg.get("unk_idx", 1)
        ids = [self.stoi.get(t, unk) for t in TOKEN_RE.findall(text.lower())[: self.lstm_cfg["max_len"]]]
        return ids or [unk]

    @torch.inference_mode()
    def proba_lstm(self, texts, batch_size=128):
        if self.lstm is None:
            raise ModelNotFoundError("BiLSTM tidak tersedia.")
        texts, out = list(texts), []
        pad = self.lstm_cfg.get("pad_idx", 0)
        for i in range(0, len(texts), batch_size):
            seqs = [torch.tensor(self._encode_lstm(t), dtype=torch.long) for t in texts[i:i + batch_size]]
            lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
            x = pad_sequence(seqs, batch_first=True, padding_value=pad)
            out.append(torch.softmax(self.lstm(x.to(self.device), lens.to(self.device)), dim=1).cpu().numpy())
        return np.vstack(out)

    def proba_final(self, texts):
        p = self.proba_bert(texts)
        if self.use_ensemble:
            p = self.w_bert * p + (1.0 - self.w_bert) * self.proba_lstm(texts)
        if self.bias is not None:
            p = _softmax(np.log(np.clip(p, 1e-9, 1.0)) + self.bias)
        return p

    def proba(self, texts, mode="final"):
        if mode == "final":
            return self.proba_final(texts)
        if mode == "distilbert":
            return self.proba_bert(texts)
        if mode == "bilstm":
            return self.proba_lstm(texts)
        raise ValueError(f"Mode tidak dikenal: {mode}")
