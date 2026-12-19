import math

from popper.verify import stats as st
from popper.verify.normalize import normalize
from popper.verify.numbers import numbers_match, parse_number, unit_from_header
from popper.verify.quote_match import match_quote


def test_normalize_ligatures_hyphenation_quotes_dashes_ws():
    assert normalize("eﬃcient  “quoted” – test") == 'efficient "quoted" - test'
    assert normalize("distil-\nlation of the   data") == "distillation of the data"
    assert normalize("it’s a − b") == "it's a - b"
    assert normalize("A × B ± 0.3") == "A x B +/- 0.3"


def test_exact_then_fuzzy_recorded_as_fuzzy():
    text = "Generally speaking, the weight is large when the difference between predicted probability and label is large."
    assert match_quote("the weight is large when the difference", text).mode == "exact"
    # OCR-style single character typo inside a word is allowed, and recorded as fuzzy
    r = match_quote("Generally speaking, the weight is large when the differenee between predicted probability and label is large.", text)
    assert r.ok and r.mode == "fuzzy" and r.score >= 0.97
    # whole-word substitution is not noise
    assert not match_quote("Generally speaking, the weight is never large when the difference between predicted probability and label is large.", text).ok
    # numbers must be identical even when similarity is high
    t2 = "Accuracy reaches 71.4 percent on the held-out split of the benchmark dataset after training."
    assert not match_quote("Accuracy reaches 74.1 percent on the held-out split of the benchmark dataset after training.", t2).ok


def test_number_parse_and_half_last_digit_tolerance():
    p = parse_number("71.4 ± 0.6")
    assert (p.value, p.uncertainty, p.decimals) == (71.4, 0.6, 1)
    assert numbers_match(71.4, 1, "percent", 71.4, "percent")[0]
    assert numbers_match(71.4, 1, "percent", 71.44, "percent")[0]  # within half of the last digit (0.05)
    assert not numbers_match(71.4, 1, "percent", 71.5, "percent")[0]
    assert numbers_match(71.4, 1, "percent", 0.714, "fraction")[0]  # percent vs fraction
    assert not numbers_match(71.4, 1, "percent", 0.74, "fraction")[0]
    assert numbers_match(250, 0, "ms", 0.25, "s")[0]  # ms vs s
    assert not numbers_match(250, 0, "ms", 25, "percent")[0]  # dimension mismatch
    assert unit_from_header("Accuracy (%)") == "percent" and unit_from_header("Latency (ms)") == "ms"


def test_stats_interval_effect_power():
    assert st.intervals_overlap(71.4, 0.6, 70.9, 0.6)
    assert not st.intervals_overlap(71.4, 0.6, 68.9, 0.7)
    assert st.effect_direction(71.4, 68.9) == 1 and st.effect_direction(1, 2) == -1
    d = st.cohens_d(71.4, 0.6 * math.sqrt(5), 5, 68.9, 0.7 * math.sqrt(5), 5)
    assert d > 1.5 and st.magnitude_label(d) == "large"
    assert st.power_flag(0.2, 20, 20)["status"] == "underpowered"
    assert st.power_flag(1.5, 30, 30)["status"] == "ok"
    out = st.compare_results({"value": 71.4, "uncertainty": 0.6, "n": 5, "sd": 1.0}, {"value": 68.9, "uncertainty": 0.7, "n": 5, "sd": 1.0})
    assert out["direction"] == 1 and out["overlap"] is False and "power" in out
