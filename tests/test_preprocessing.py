from src.preprocessing import clean_text, count_words, english_score


def test_html_entities_and_tags():
    assert clean_text("Fun &amp; games<br />Next") == "Fun & games Next"


def test_url_removed():
    assert "http" not in clean_text("See https://example.com/x for more. A good book")


def test_boilerplate_removed():
    out = clean_text("Alternate cover edition of ISBN 9780679783268Since its success the book grew")
    assert "ISBN" not in out and out.startswith("Since its success")


def test_typographic_punctuation_normalized():
    assert clean_text("It\u2019s \u201cquoted\u201d \u2014 yes") == 'It\'s "quoted" - yes'


def test_glued_sentences_split():
    assert clean_text("WINNING MEANS FAME.LOSING MEANS DEATH.THE GAMES BEGIN") == \
        "WINNING MEANS FAME. LOSING MEANS DEATH. THE GAMES BEGIN"


def test_abbreviation_not_broken():
    assert "U.S.A" in clean_text("He moved to the U.S.A last year")


def test_whitespace_collapsed_and_case_kept():
    assert clean_text("  Hello \n\n  World  ") == "Hello World"


def test_idempotent():
    once = clean_text("It\u2019s <b>great</b>.Really")
    assert clean_text(once) == once


def test_english_score_and_word_count():
    assert english_score("The boy and the dog went to the park with his friend") > 0.2
    assert english_score("Il \u00e9tait une fois un roi tr\u00e8s puissant qui vivait dans le ch\u00e2teau") < 0.2
    assert count_words("one two three") == 3
