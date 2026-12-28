import numpy as np
import pytest

from src.models import GenrePredictor, ModelNotFoundError

TEXT = "A young orphan discovers magic and must defeat the dark sorcerer of the kingdom."


def test_final_system_loads_and_probabilities_are_valid(fake_model_dir):
    p = GenrePredictor(fake_model_dir, device="cpu")
    assert p.has_final_system and p.use_ensemble and p.bias is not None
    assert set(p.available_modes) == {"final", "distilbert", "bilstm"}
    for mode in p.available_modes:
        probs = p.proba([TEXT, "love and a wedding in the summer"], mode)
        assert probs.shape == (2, len(p.classes))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5) and (probs >= 0).all()


def test_final_differs_from_bert_alone_because_of_ensemble_and_bias(fake_model_dir):
    p = GenrePredictor(fake_model_dir, device="cpu")
    assert not np.allclose(p.proba([TEXT], "final"), p.proba([TEXT], "distilbert"))


def test_batch_matches_single(fake_model_dir):
    p = GenrePredictor(fake_model_dir, device="cpu")
    texts = [TEXT, "history of economic wages", "a child and a dragon"]
    batch = p.proba(texts, "final")
    single = np.vstack([p.proba([t], "final") for t in texts])
    assert np.allclose(batch, single, atol=1e-5)


def test_baseline_layout_falls_back_to_distilbert(fake_baseline_dir):
    p = GenrePredictor(fake_baseline_dir, device="cpu")
    assert not p.has_final_system and not p.use_ensemble
    assert np.allclose(p.proba([TEXT], "final"), p.proba([TEXT], "distilbert"), atol=1e-6)
    assert any("final_system.json" in n for n in p.notes)


def test_missing_model_gives_clear_error(tmp_path):
    (tmp_path / "label_map.json").write_text('{"classes": ["a", "b"]}')
    with pytest.raises(ModelNotFoundError):
        GenrePredictor(tmp_path, device="cpu")
