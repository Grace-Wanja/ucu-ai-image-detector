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


# ---- every tappable thing does what its label says ----

def _pick_via(page, selector, path):
    with page.expect_file_chooser() as fc:
        page.click(selector)
    fc.value.set_files(str(path))


def test_suspicion_map_card_shows_the_map_without_a_second_tap(page, files):
    _pick_via(page, "button.card[data-go=map]", files["normal"])
    page.wait_for_function("document.querySelector('#mapbtn').textContent.includes('Hide')", timeout=180_000)
    assert page.is_visible("#maplegend")


def test_photo_check_card_opens_the_picker_and_gives_a_verdict(page, files):
    _pick_via(page, "button.card[data-go=pick]", files["normal"])
    page.wait_for_function(RESULT_READY, timeout=120_000)
    assert page.locator("#mapcanvas").evaluate("c => c.width") == 0  # no map unless asked


def test_stress_test_card_picks_a_photo_and_runs_the_test(page, files):
    _pick_via(page, "button.card[data-go=lab]", files["normal"])
    page.wait_for_function("(document.querySelector('#labout').innerText.match(/%/g) || []).length >= 5", timeout=240_000)
    assert page.is_visible("#v-lab")


def test_lab_tab_with_no_photo_lets_you_choose_one(page, files):
    page.click(".tabs button[data-view=lab]")
    assert page.is_visible("#labpick")
    page.set_input_files("#file3", str(files["normal"]))
    page.wait_for_function("(document.querySelector('#labout').innerText.match(/%/g) || []).length >= 5", timeout=240_000)


def test_run_stress_test_button_on_result_runs_it(page, files):
    pick(page, files["normal"]); wait_result(page)
    page.click("#tolab")
    page.wait_for_function("(document.querySelector('#labout').innerText.match(/%/g) || []).length >= 5", timeout=240_000)


def test_choosing_a_photo_normally_does_not_open_the_map(page, files):
    # a cancelled card tap must not carry over to the next ordinary pick
    page.evaluate("after = 'map'")
    with page.expect_file_chooser() as fc:
        page.click("label.pill.gold:has(#file)")
    fc.value.set_files(str(files["normal"]))
    page.wait_for_function(RESULT_READY, timeout=120_000)
    page.wait_for_timeout(1500)
    assert "Show" in page.text_content("#mapbtn")


def test_logo_returns_to_the_start_screen(page, files):
    pick(page, files["normal"]); wait_result(page)
    page.click(".brand")
    assert page.is_visible("#p-empty") and not page.is_visible("#p-result")


def test_tabs_and_footer_links_open_their_views(page):
    for v in ["lab", "history", "about", "photo"]:
        page.click(f".tabs button[data-view={v}]")
        assert page.is_visible(f"#v-{v}")
    for v in ["lab", "history", "about"]:
        page.click(f"footer a[href='#{v}']")
        assert page.is_visible(f"#v-{v}")


def test_about_zone_buttons_switch_text(page):
    page.click(".tabs button[data-view=about]")
    for z in ["unsure", "ai", "real"]:
        page.click(f".rband .z[data-z={z}]")
        assert page.is_visible(f".rtext [data-for={z}]")


def test_history_lists_a_check_and_can_be_cleared(page, files):
    pick(page, files["normal"]); wait_result(page)
    page.click(".tabs button[data-view=history]")
    assert page.locator("#hlist .hitem").count() >= 1
    page.click("#hclear")
    assert page.locator("#hlist .hitem").count() == 0


def test_video_file_is_refused_politely(page, tmp_path):
    p = tmp_path / "clip.mp4"; p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    page.set_input_files("#file", str(p))
    page.wait_for_selector("#error:not([hidden])")


def test_batch_gives_one_final_result_with_the_40_percent_line(page, files, tmp_path):
    import shutil
    a = tmp_path / "a.jpg"; b = tmp_path / "b.jpg"
    shutil.copy(files["normal"], a); shutil.copy(files["normal"], b)
    csv = tmp_path / "labels.csv"; csv.write_text("filename,label\na.jpg,real\nb.jpg,ai\n")
    page.click(".tabs button[data-view=lab]")
    page.set_input_files("#bfiles", [str(a), str(b), str(csv)])
    page.wait_for_selector("#bfound:not([hidden])")
    assert "2 images: 1 real, 1 AI" in page.text_content("#bfound")
    assert page.input_value("#blimit") == "2"
    page.click("#brun")
    page.wait_for_function("document.querySelector('#btext').textContent.startsWith('Done')", timeout=120_000)
    assert "40% decision line" in page.text_content("#bsum")
    assert page.locator("#cm2 td").count() == 4 and page.locator("#btable tbody tr").count() == 2


def test_check_many_photos_button_opens_the_batch_test(page):
    page.click("#tobatch")
    assert page.is_visible("#v-lab") and page.is_visible("#batch")


def test_several_photos_in_the_main_picker_go_to_the_batch_test(page, files, tmp_path):
    import shutil
    a = tmp_path / "x1.jpg"; b = tmp_path / "x2.jpg"
    shutil.copy(files["normal"], a); shutil.copy(files["normal"], b)
    page.set_input_files("#file", [str(a), str(b)])
    page.wait_for_selector("#bfound:not([hidden])")
    assert page.is_visible("#v-lab") and "Found 2 images" in page.text_content("#bfound")


def test_back_button_on_result_returns_to_start(page, files):
    pick(page, files["normal"]); wait_result(page)
    page.click("#backbtn")
    page.wait_for_selector("#p-empty:not([hidden])")


def test_browser_back_leaves_the_result(page, files):
    pick(page, files["normal"]); wait_result(page)
    page.go_back()
    page.wait_for_selector("#p-empty:not([hidden])")


def test_batch_card_opens_the_batch_test(page):
    page.click("#cardbatch")
    assert page.is_visible("#batch")
