"""Browser checks against a local static server (Playwright with Chrome)."""
import argparse
import csv
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


SITE = Path(__file__).resolve().parents[1]
SCORES = SITE / "archive/files/r5-selection-v2-v30.csv"
COHORTS = {"history": 11905, "paired": 11860, "fresh": 13}
METRICS = ("mean_first_iou_pct", "top1", "top3", "top5", "severe")


def read_scores(path=SCORES):
    rows = {key: {} for key in COHORTS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            cohort, model = row["cohort"], row["model"]
            assert cohort in rows and model not in rows[cohort], row
            games = int(row["games"])
            assert games == COHORTS[cohort] and 0 <= float(row[METRICS[0]]) <= 100, row
            assert 0 <= int(row["severe"]) <= games, row
            assert 0 <= int(row["top1"]) <= int(row["top3"]) <= games, row
            if model in ("guard", "faxer"):
                assert row["top5"] == "", row
            else:
                assert int(row["top3"]) <= int(row["top5"]) <= games, row
            rows[cohort][model] = row
    latest = max([30] + [int(m[1:]) for m in rows["history"] if re.fullmatch(r"v[3-9]\d", m)])
    versions = [f"v{i}" for i in range(latest, 20, -1)] + ["v2", "v19", "v18"]
    for cohort, by_model in rows.items():
        expected = versions + ["guard"] + ([] if cohort == "history" else ["faxer"])
        assert set(expected) == set(by_model), (cohort, set(expected) ^ set(by_model))
        rows[cohort] = {model: by_model[model] for model in expected}
    return versions, rows


def label(model):
    if model in ("guard", "faxer", "v2"):
        return {"guard": "Guarded", "faxer": "Faxer V2", "v2": "V2"}[model]
    return f"V{model[1]}.{model[2]}"


def value(row, key):
    if row[key] == "":
        return "—"
    rate = float(row[key]) if key == METRICS[0] else 100 * int(row[key]) / int(row["games"])
    return str(Decimal.from_float(rate).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)) + "%"


def check_selection(page, rows, key):
    expect(page.locator(".version-row strong")).to_have_text([label(model) for model in rows])
    expect(page.locator(".version-row b")).to_have_text([value(row, key) for row in rows.values()])
    if key != METRICS[0]:
        for text, row in zip(page.locator(".version-row").all_text_contents(), rows.values()):
            count = f"{int(row[key]):,} / {int(row['games']):,}" if row[key] else "Three picks only"
            assert count in text, (row, key, text)


def check_hybrids(page):
    data = json.loads((SITE / "archive/hybrids.json").read_bytes())
    rows, n = data["rows"], data["n"]
    assert n == COHORTS["paired"] and len(rows) > 1

    def rates(row):
        for key in ("hits", "top3", "mean", "severe"):
            value = float(row[key]) if key == "mean" else 100 * row[key] / n
            yield str(Decimal.from_float(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) + "%"

    expect(page.locator("main h1")).to_have_text(data["title"])
    expect(page.locator(".hybrid-notes li")).to_have_text(data["findings"])
    table = page.locator("#hybrid-table")
    expect(table.locator("tbody th")).to_have_text([r["name"] for r in rows])
    expect(table.locator("tbody td")).to_have_text([v for r in rows for v in rates(r)])
    for index in (1, 0):
        page.locator("#hybrid-focus").select_option(str(index))
        expect(table.locator(".highlight th")).to_have_text(rows[index]["name"])
        expect(page.locator("#hybrid-stats strong")).to_have_text(list(rates(rows[index])))
    table.locator("thead button").nth(1).click()
    expect(table.locator("tbody td:nth-child(2)")).to_have_text(
        [next(rates(row)) for row in sorted(rows, key=lambda r: r["hits"])])


def check(p, url, screenshots):
    versions, scores = read_scores()
    catalog = json.loads((SITE / "archive/catalog.json").read_bytes())
    reports, files = catalog["reports"], catalog["files"]
    topics = json.loads((SITE / "tools/topics.json").read_bytes())
    tables = sum("|" in line and all(re.fullmatch(":?-+:?", cell.strip())
                                    for cell in line.strip().strip("|").split("|"))
                 for report in reports for line in report["text"].splitlines())
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 950})
    page.set_default_timeout(3500)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == 'error' else None)
    page.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)

    def width_ok():
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), page.url

    def shot(name):
        page.wait_for_load_state("networkidle")
        if screenshots:
            page.screenshot(path=f"{screenshots}/{name}.png")

    try:
        page.goto(url)
        shot("overview")
        expect(page.locator('main a[href="#hybrids"]')).to_be_visible()
        expect(page.locator("#visual circle")).to_have_count(15)
        width_ok()
        page.locator("#map").select_option("ED")
        page.locator("#game").select_option("ED-0015")
        expect(page.locator("#radius")).to_contain_text("under review")
        page.locator("#stages button").first.click()
        expect(page.locator("#visual circle")).to_have_count(3)
        page.locator(".expand").click()
        expect(page.locator("#full svg")).to_be_visible()
        page.keyboard.press("Escape")
        page.locator("#study").select_option("1")
        page.locator("#metric button").nth(3).click()
        expect(page.locator(".bar b").first).to_have_text("53.20%")
        page.locator("#sample button").last.click()
        expect(page.locator(".bar b").first).to_have_text("8 / 13")
        page.reload()
        expect(page.locator("#game")).to_have_value("ED-0015")
        expect(page.locator(".bar b").first).to_have_text("8 / 13")
        page.locator(".footnote a").click()
        expect(page.locator("#r5-selection-v19")).to_be_in_viewport()
        page.locator("#tables").check()
        expect(page.locator(".prose p").first).to_be_hidden()
        page.locator("#tables").uncheck()
        page.locator(".prose th button").first.click()
        expect(page.locator("th").first).to_have_attribute("aria-sort", "ascending")
        page.locator("nav a").nth(1).click()
        expect(page.locator(".entry")).to_have_count(len(reports))
        assert sum(int(meta.split(" ")[0]) for meta in page.locator(".entry .meta").all_text_contents()
                   if "table" in meta) == tables
        page.locator("#query").fill("v1.9")
        page.reload()
        expect(page.locator("#query")).to_have_value("v1.9")
        assert 0 < page.locator(".entry").count() < len(reports)
        page.locator("#reset").click()
        page.locator("#topic").select_option("Openings")
        expect(page.locator(".entry")).to_have_count(sum(topics[r["path"]][0] == "Openings" for r in reports))
        page.locator("nav a").nth(2).click()
        expect(page.locator(".entry")).to_have_count(len(files))
        page.locator("#format").select_option("predictor")
        expect(page.locator(".entry")).to_have_count(sum(f.get("category") == "predictor" for f in files))
        page.locator("#format").select_option("")
        page.locator(".entry").first.click()
        expect(page.locator("tbody tr")).to_have_count(25)
        page.locator("#next").click()
        expect(page.locator("#page")).to_contain_text("Page 2")
        page.locator("#rows").fill("ED-0015")
        expect(page.locator("tbody tr")).to_have_count(5)
        page.locator("th button").nth(1).click()
        with page.expect_download():
            page.locator("a[download]").click()
        page.locator("nav a").nth(3).click()
        entries = page.evaluate("log.map(row => row.join(' '))")
        for query in ("e58fec0", "d3aba18"):
            count = sum(query in entry for entry in entries)
            assert count > 0
            page.locator("#query").fill(query)
            expect(page.locator("details")).to_have_count(count)
        page.locator("nav a").first.click()
        page.locator("#study").select_option(label="R5 · V2–" + label(versions[0]))
        featured = versions[:2] + ["v25"]
        expect(page.locator(".bar .line span")).to_have_text(["Selection " + label(m) for m in featured])
        expect(page.locator(".bar b")).to_have_text([value(scores["history"][m], METRICS[0]) for m in featured])
        page.locator("#metric button").nth(2).click()
        page.locator(".footnote a").click()
        check_selection(page, scores["history"], "top3")
        targets = ["r5-selection-" + model for model in versions]
        links = page.locator(".version-row a").evaluate_all("els => els.map(a => a.hash)")
        assert links == ["#report/r5-predictability.md~" + target for target in targets]
        shot("selection")
        page.locator('main a[href="#hybrids"]').click()
        check_hybrids(page)
        width_ok()
        shot("hybrids")
        page.locator('main a[href$="~r5-hybrid-findings"]').click()
        expect(page.locator("#r5-hybrid-findings")).to_be_in_viewport()
        page.locator('nav a[href="#selection"]').click()
        page.locator("#subset button").nth(1).click()
        check_selection(page, scores["paired"], "top3")
        page.locator("#measure button").nth(3).click()
        check_selection(page, scores["paired"], "top5")
        page.reload()
        check_selection(page, scores["paired"], "top5")
        page.locator("#subset button").last.click()
        check_selection(page, scores["fresh"], "top5")
        for i, rows in enumerate(scores.values()):
            page.locator("#subset button").nth(i).click()
            for j, key in enumerate(METRICS):
                page.locator("#measure button").nth(j).click()
                check_selection(page, rows, key)
            expect(page.locator("#series tbody td")).to_have_text([
                cell for model, row in rows.items() for cell in [label(model), *(value(row, k) for k in METRICS)]
            ])
        page.locator(".version-row a").first.click()
        expect(page.locator("#" + targets[0])).to_be_in_viewport()
        for target in targets:
            expect(page.locator(".prose h2#" + target)).to_have_count(1)
        page.locator("nav a").first.click()
        page.reload()
        page.set_viewport_size({"width": 390, "height": 844})
        shot("phone")
        width_ok()
        page.locator('nav a[href="#selection"]').click()
        expect(page.locator(".version-row")).to_have_count(len(scores["history"]))
        shot("selection-mobile")
        page.locator('main a[href="#hybrids"]').click()
        check_hybrids(page)
        width_ok()
        shot("hybrids-mobile")
        page.set_viewport_size({"width": 320, "height": 850})
        width_ok()
        page.set_viewport_size({"width": 390, "height": 844})
        page.locator('nav a[href="#selection"]').click()
        expect(page.locator(".version-row")).to_have_count(len(scores["history"]))
        width_ok()
        for width in (320, 390, 768, 1024, 1100, 1366):
            page.set_viewport_size({"width": width, "height": 850})
            width_ok()
        page.set_viewport_size({"width": 390, "height": 844})
        for anchor in ["library","data","data/map-captures/rings.csv","report/faxer-comparison.md","log","overview"]:
            page.goto(url+"#"+anchor)
            page.wait_for_url(url+"#"+anchor)
            page.wait_for_load_state("networkidle")
            width_ok()
        page.goto(url+"classic.html")
        expect(page.locator("#compare .row")).to_have_count(3)
        expect(page.locator("#entries details").first).to_be_visible()
        expect(page.locator("#entries details")).to_have_count(len(entries))
        assert page.request.get(url+"predictor.html").ok
        assert not errors
        print("Checks passed")
    finally:
        print("Browser errors:", errors)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766/")
    parser.add_argument("--screenshots")
    args = parser.parse_args()
    with sync_playwright() as session:
        check(session, args.url, args.screenshots)
