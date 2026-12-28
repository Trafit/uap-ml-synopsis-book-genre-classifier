import importlib
import os
import sys

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "tests") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tests"))

from conftest import CLASSES  # noqa: E402

TEXT = ("A young orphan discovers magic and must journey across the kingdom with a band of allies "
        "to defeat the dark sorcerer before the last star fades.")
FRENCH = "Il était une fois un roi très puissant qui vivait dans le château avec sa famille et ses amis"
PAGES = ["Beranda", "Prediksi", "Jelajahi Model", "Performa & Tentang"]


def _app(monkeypatch, model_dir):
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.fixture()
def app(fake_model_dir, monkeypatch):
    return _app(monkeypatch, fake_model_dir)


def _go(app, page):
    app.button_group(key="nav_page").set_value(page).run()
    assert not app.exception, app.exception
    return app


def test_app_starts_on_home(app):
    nav = app.button_group(key="nav_page")
    assert nav.value == "Beranda"
    assert nav.options == PAGES
    assert not app.error
    assert not app.exception


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_error(app, page):
    _go(app, page)
    assert not app.error, [e.value for e in app.error]
    assert not app.exception, app.exception


def test_buttons_navigate_between_pages(app):
    app.button(key="hero_predict").click().run()
    assert app.button_group(key="nav_page").value == "Prediksi"
    _go(app, "Beranda")
    app.button(key="cta_perf").click().run()
    assert app.button_group(key="nav_page").value == "Performa & Tentang"


def test_empty_input_warns(app):
    _go(app, "Prediksi")
    app.button(key="btn_predict").click().run()
    assert not app.exception
    assert any("kosong" in w.value.lower() for w in app.warning)


def test_predict_single_then_lime(app):
    _go(app, "Prediksi")
    app.text_area(key="text_input").set_value(TEXT).run()
    app.button(key="btn_predict").click().run()
    assert not app.exception, app.exception
    assert "result" in app.session_state
    res = app.session_state["result"]
    assert res["mode"] == "final" and list(res["probs"]) == ["final"]
    assert abs(float(np.sum(res["probs"]["final"])) - 1.0) < 1e-4
    assert res["notes"] == []
    assert not app.warning

    app.slider(key="lime_samples").set_value(100).run()
    app.button(key="btn_lime").click().run()
    assert not app.exception, app.exception
    assert not app.error, [e.value for e in app.error]
    assert "lime" in app.session_state
    lime = app.session_state["lime"]
    assert lime["mode"] == "final" and lime["clean"] == res["clean"]
    assert 0 < len(lime["words"]) <= 10


def test_clear_button_resets_result(app):
    _go(app, "Prediksi")
    app.text_area(key="text_input").set_value(TEXT).run()
    app.button(key="btn_predict").click().run()
    assert "result" in app.session_state
    app.button(key="btn_clear").click().run()
    assert not app.exception
    assert "result" not in app.session_state
    assert "lime" not in app.session_state


def test_compare_mode_shows_all_models(app):
    _go(app, "Prediksi")
    app.radio(key="mode").set_value("compare").run()
    app.text_area(key="text_input").set_value(TEXT).run()
    app.button(key="btn_predict").click().run()
    assert not app.exception, app.exception
    assert not app.error, [e.value for e in app.error]
    assert set(app.session_state["result"]["probs"]) == {"final", "distilbert", "bilstm"}


def test_non_english_and_short_text_warn(app):
    _go(app, "Prediksi")
    app.text_area(key="text_input").set_value(FRENCH).run()
    app.button(key="btn_predict").click().run()
    assert not app.exception
    messages = " ".join(w.value for w in app.warning).lower()
    assert "bahasa inggris" in messages
    assert any("kata" in w.value.lower() for w in app.warning)


def test_explore_lime_panel(app):
    _go(app, "Jelajahi Model")
    assert app.selectbox(key="explore_mode").value in ("final", "distilbert", "bilstm")
    app.slider(key="explore_samples").set_value(100).run()
    app.button(key="btn_explore_lime").click().run()
    assert not app.exception, app.exception
    assert not app.error, [e.value for e in app.error]
    assert "explore_result" in app.session_state
    er = app.session_state["explore_result"]
    assert er["mode"] == "final"
    assert 0 < len(er["words"]) <= 10
    assert abs(float(np.sum(er["probs"])) - 1.0) < 1e-4

    app.button(key="btn_explore_clear").click().run()
    assert "explore_result" not in app.session_state


def test_explore_empty_text_warns(app):
    _go(app, "Jelajahi Model")
    app.text_area(key="explore_text").set_value("   ").run()
    app.button(key="btn_explore_lime").click().run()
    assert not app.exception
    assert any("kosong" in w.value.lower() for w in app.warning)


def test_batch_prediction_from_csv(app):
    _go(app, "Prediksi")
    app.radio(key="seg_pred_type").set_value("Banyak sinopsis (batch)").run()
    assert not app.exception
    assert not app.button  # belum ada berkas: tidak ada tombol jalankan

    csv = ("judul;sinopsis\n"
           f"A;{TEXT}\n"
           "B;\n"
           f"C;{FRENCH}\n")
    app.file_uploader(key="upload_csv").set_value(("contoh.csv", csv.encode("utf-8"), "text/csv")).run()
    assert not app.exception, app.exception
    assert app.selectbox(key="batch_col").value == "sinopsis"
    app.button(key="btn_batch").click().run()
    assert not app.exception, app.exception
    assert not app.error, [e.value for e in app.error]
    assert "batch_result" in app.session_state
    result = app.session_state["batch_result"]
    assert result["col"] == "sinopsis" and result["mode"] == "final"
    recs = result["records"]
    assert len(recs) == 3
    assert recs[0]["Genre teratas"] in CLASSES
    assert np.isfinite(recs[0]["Probabilitas"])
    assert recs[1]["Genre teratas"] == "—" and "kosong" in recs[1]["Tanda"]
    assert "bukan bahasa Inggris" in recs[2]["Tanda"]
    # pratinjau + tabel hasil
    assert len(app.dataframe) >= 2

    # Mengganti kolom atau model menghapus hasil lama
    app.selectbox(key="batch_col").set_value("judul").run()
    assert "batch_result" not in app.session_state


def test_batch_numeric_only_csv_shows_error(app):
    _go(app, "Prediksi")
    app.radio(key="seg_pred_type").set_value("Banyak sinopsis (batch)").run()
    app.file_uploader(key="upload_csv").set_value(("angka.csv", b"a,b\n1,2\n3,4\n", "text/csv")).run()
    assert not app.exception
    assert any("teks" in e.value.lower() for e in app.error)


def test_batch_bad_csv_shows_error(app):
    _go(app, "Prediksi")
    app.radio(key="seg_pred_type").set_value("Banyak sinopsis (batch)").run()
    app.file_uploader(key="upload_csv").set_value(("kosong.csv", b"   ", "text/csv")).run()
    assert not app.exception
    assert any("csv" in e.value.lower() for e in app.error)


def test_baseline_without_final_system(fake_baseline_dir, monkeypatch):
    at = _app(monkeypatch, fake_baseline_dir)
    _go(at, "Prediksi")
    at.text_area(key="text_input").set_value(TEXT).run()
    at.button(key="btn_predict").click().run()
    assert not at.exception, at.exception
    res = at.session_state["result"]
    assert res["mode"] == "final" and abs(float(np.sum(res["probs"]["final"])) - 1.0) < 1e-4
    _go(at, "Performa & Tentang")
    assert not at.error


def test_missing_model_shows_error(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Model belum tersedia" in e.value for e in at.error)
    # Navigasi tetap dirender agar pengguna bisa membaca halaman error
    assert at.button_group(key="nav_page").value == "Beranda"


# ------------------------------------------------------------------ fungsi batch murni
app_module = importlib.import_module("app")


def test_parse_csv_bytes_handles_delimiters_and_bom():
    df = app_module.parse_csv_bytes("judul;sinopsis\nA;Hello world\n".encode("utf-8-sig"))
    assert list(df.columns) == ["judul", "sinopsis"]
    assert df.iloc[0]["sinopsis"] == "Hello world"


def test_parse_csv_bytes_deduplicates_columns_and_rejects_empty():
    df = app_module.parse_csv_bytes(b"teks,teks,\nA,B,C\n")
    assert list(df.columns) == ["teks", "teks.1", "kolom_3"]
    with pytest.raises(ValueError):
        app_module.parse_csv_bytes(b"   ")
    with pytest.raises(ValueError):
        app_module.parse_csv_bytes(b"a,b\n")


def test_detect_text_column_prefers_synopsis():
    df = app_module.parse_csv_bytes(
        ("id,judul,sinopsis\n1,Contoh A,\"" + TEXT + "\"\n2,Contoh B,\"" + FRENCH + "\"\n").encode("utf-8"))
    assert app_module.detect_text_column(df) == "sinopsis"
    numeric = app_module.parse_csv_bytes(b"a,b\n1,2\n3,4\n")
    assert app_module.detect_text_column(numeric) is None


def test_build_batch_output_and_distribution():
    raws = [TEXT, "", "Too short magic"]
    cleans = [app_module.clean_text(t) for t in raws]
    probs = [np.array([0.1, 0.7, 0.2]), None, np.array([0.6, 0.3, 0.1])]
    classes = ["A", "B", "C"]
    recs = app_module.build_batch_output(raws, cleans, probs, classes,
                                         token_counts=[300, 0, 5], max_len=256)
    assert recs[0]["Genre teratas"] == "B" and recs[0]["Tanda"] == "terpotong"
    assert "B (70.0%)" in recs[0]["Top-3"] and "C (20.0%)" in recs[0]["Top-3"]
    assert recs[1]["Genre teratas"] == "—" and "teks kosong" in recs[1]["Tanda"]
    assert recs[2]["Tanda"].startswith("pendek")
    dist = app_module.batch_distribution(recs, classes)
    assert dist["total"] == 3 and dist["predicted"] == 2 and dist["flagged"] == 3
    assert dist["counts"] == [("A", 1), ("B", 1)]
    assert abs(dist["mean_conf"] - 0.65) < 1e-9
    frame = app_module.batch_records_to_frame(recs)
    assert list(frame.columns) == ["No", "Teks asli", "Teks bersih", "Genre teratas",
                                   "Probabilitas", "Top-3", "Tanda"]
    assert frame.loc[0, "Probabilitas"] == "0.7000"


def test_sample_csv_is_valid():
    df = app_module.parse_csv_bytes(app_module.sample_csv_bytes(CLASSES))
    assert {"judul", "sinopsis"}.issubset(df.columns)
    assert len(df) == 4
    assert app_module.detect_text_column(df) == "sinopsis"
