"""Membangun artefak model MINI (acak) agar aplikasi dan fungsi prediksi dapat diuji tanpa model asli."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASSES = ["Children", "Fantasy & Paranormal", "Nonfiction", "Romance"]
WORDS = ("the and of to a in is that it for with as was he she his her they on by at from this are be but not "
         "or an had have you who their which when what one all magic dragon love book history war child "
         "story kingdom wedding economic wages young orphan sorcerer baker lawyer summer").split()


def build_fake_model_dir(root: Path, with_final_system=True, with_lstm=True) -> Path:
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, PreTrainedTokenizerFast

    torch.manual_seed(0)
    root.mkdir(parents=True, exist_ok=True)
    n_cls = len(CLASSES)
    bert_dir = root / ("distilbert_final" if with_final_system else "distilbert")

    vocab_list = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS)) + list("abcdefghijklmnopqrstuvwxyz.,'-")
    vocab = {w: i for i, w in enumerate(vocab_list)}
    tk = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    cfg = DistilBertConfig(vocab_size=len(vocab_list), dim=16, n_layers=1, n_heads=2, hidden_dim=32,
                           max_position_embeddings=128, pad_token_id=0, num_labels=n_cls)
    DistilBertForSequenceClassification(cfg).save_pretrained(bert_dir)
    fast.save_pretrained(bert_dir)

    lstm_dir = root / ("bilstm_final" if with_final_system else "bilstm")
    if with_lstm:
        from src.models import BiLSTMClassifier
        itos = ["<pad>", "<unk>"] + sorted(set(WORDS))
        lcfg = {"vocab_size": len(itos), "emb_dim": 8, "hidden": 8, "dropout": 0.1, "n_classes": n_cls,
                "max_len": 50, "pad_idx": 0, "unk_idx": 1}
        lstm_dir.mkdir(parents=True, exist_ok=True)
        torch.save(BiLSTMClassifier(len(itos), 8, 8, n_cls, 0.1).state_dict(), lstm_dir / "bilstm.pt")
        (lstm_dir / "vocab.json").write_text(json.dumps(itos))
        (lstm_dir / "config.json").write_text(json.dumps(lcfg))

    (root / "label_map.json").write_text(json.dumps({"classes": CLASSES}))
    (root / "results.json").write_text(json.dumps({
        "n_test": 100, "majority_baseline_accuracy": 0.3,
        "bilstm": {"accuracy": .5, "precision_macro": .5, "recall_macro": .5, "f1_macro": .5,
                   "params": 1000, "best_epoch": 3, "macro_f1_ci95": [.42, .58]},
        "distilbert": {"accuracy": .6, "precision_macro": .6, "recall_macro": .6, "f1_macro": .6,
                       "params": 5000, "best_epoch": 2, "macro_f1_ci95": [.52, .68]},
        "distilbert_minus_bilstm_f1_macro": {"mean": 0.1, "ci95": [0.02, 0.18]}}))
    if with_final_system:
        (root / "final_system.json").write_text(json.dumps({
            "bert_dir": "distilbert_final", "bert_max_len": 64, "lstm_dir": "bilstm_final",
            "bert_weight": 0.7, "use_ensemble": with_lstm, "use_bias": True,
            "class_bias": [0.3, -0.2, 0.0, 0.1], "classes": CLASSES,
            "ladder": [{"tahap": "baseline", "val macro-F1": .5, "test macro-F1": .5, "test accuracy": .5}],
            "bootstrap_diff_macro_f1_vs_baseline": {"mean": 0.01, "ci95": [-0.01, 0.03]}}))
    return root


@pytest.fixture(scope="session")
def fake_model_dir(tmp_path_factory):
    return build_fake_model_dir(tmp_path_factory.mktemp("model_final"))


@pytest.fixture(scope="session")
def fake_baseline_dir(tmp_path_factory):
    return build_fake_model_dir(tmp_path_factory.mktemp("model_baseline"), with_final_system=False)
