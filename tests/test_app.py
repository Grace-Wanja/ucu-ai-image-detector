"""End-to-end checks of the web app in a headless browser: valid input, bad input, edge cases."""
import re

RESULT_READY = "document.querySelector('#p-result') && !document.querySelector('#p-result').hidden"


def pick(page, path):
    page.evaluate("document.querySelector('#p-result').hidden = true")
    page.set_input_files("#file", str(path))


def wait_result(page):
    page.wait_for_function(RESULT_READY, timeout=120_000)


def test_model_loads_and_status_shows_ready(page):
    assert "ready" in page.inner_text("#modelstate").lower()


def test_normal_photo_gets_score_zone_and_explanation(page, files):
    pick(page, files["normal"])
    wait_result(page)
    score = float(re.search(r"[\d.]+", page.inner_text("#score")).group())
    assert 0 <= score <= 100
    verdict = page.inner_text("#verdict").lower()
    assert any(w in verdict for w in ("real", "uncertain", "ai"))
    # the zone shown must agree with the score and the published zone limits (30% and 50%)
    # the score is shown rounded to a whole percent, so a value within half a point of a limit can sit either side
    if min(abs(score - 30), abs(score - 50)) <= 0.5:
        pass
    elif score < 30:
        assert "real" in verdict
    elif score >= 50:
        assert "ai" in verdict
    else:
        assert "uncertain" in verdict
    assert len(page.inner_text("#vmeans")) > 20       # plain-language meaning is always shown
    assert "Checked on this device" in page.inner_text("#timing")


def test_png_is_accepted(page, files):
    pick(page, files["png"])
    wait_result(page)


def test_tiny_image_does_not_crash(page, files):
    pick(page, files["tiny"])
    wait_result(page)


def test_extreme_aspect_ratio_does_not_crash(page, files):
    pick(page, files["wide"])
    wait_result(page)


def test_text_file_is_refused_with_a_clear_message(page, files):
    pick(page, files["text"])
    page.wait_for_selector("#error:not([hidden])")
    assert "not a picture" in page.inner_text("#error").lower()


def test_corrupt_image_gives_error_not_a_blank_page(page, files):
    pick(page, files["corrupt"])
    page.wait_for_selector("#error:not([hidden])", timeout=60_000)
    assert page.inner_text("#error").strip() != ""


def test_oversized_file_is_refused(page, files):
    pick(page, files["huge"])
    page.wait_for_selector("#error:not([hidden])")
    assert "larger than" in page.inner_text("#error").lower()


def test_same_photo_scores_the_same_twice(page, files):
    pick(page, files["normal"]); wait_result(page); a = page.inner_text("#score")
    pick(page, files["normal"]); wait_result(page); b = page.inner_text("#score")
    assert a == b                                      # inference is deterministic


def test_stress_test_runs_and_scores_every_strength(page, files):
    pick(page, files["normal"]); wait_result(page)
    page.click("[data-view=lab]")
    page.click("#labrun")
    page.wait_for_function("(document.querySelector('#labout').innerText.match(/%/g) || []).length >= 5", timeout=240_000)
    assert page.inner_text("#labout").count("%") >= 5    # as given plus four re-saved strengths
