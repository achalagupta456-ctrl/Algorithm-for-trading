from quantmind.behavior import analyse_headlines, score_headline


def test_empty_headlines():
    result = analyse_headlines([])
    assert result["headline_count"] == 0
    assert result["disagreement"] == 0.0


def test_scores_are_bounded():
    assert -1.0 <= score_headline("Strong growth and record profit") <= 1.0
    assert -1.0 <= score_headline("Weak outlook and warning") <= 1.0


def test_mixed_sample_reports_disagreement():
    result = analyse_headlines(["Strong profit growth", "Warning of weak demand"])
    assert result["headline_count"] == 2
    assert 0.0 <= result["disagreement"] <= 1.0
