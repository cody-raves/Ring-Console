"""Browser checks against a local static server (Playwright with Chrome)."""
import argparse
from playwright.sync_api import sync_playwright, expect


def check(p, url, screenshots):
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
        expect(page.locator(".entry")).to_have_count(90)
        assert sum(int(meta.split(" ")[0]) for meta in page.locator(".entry .meta").all_text_contents()
                   if "table" in meta) == 518
        page.locator("#query").fill("v1.9")
        page.reload()
        expect(page.locator("#query")).to_have_value("v1.9")
        assert 0 < page.locator(".entry").count() < 90
        page.locator("#reset").click()
        page.locator("#topic").select_option("Openings")
        expect(page.locator(".entry")).to_have_count(10)
        page.locator("nav a").nth(2).click()
        expect(page.locator(".entry")).to_have_count(126)
        page.locator("#format").select_option("predictor")
        expect(page.locator(".entry")).to_have_count(9)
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
        print(page.locator("#count").text_content())
        page.locator("#query").fill("e58fec0")
        expect(page.locator("details")).to_have_count(1)
        page.locator("#query").fill("d3aba18")
        expect(page.locator("details")).to_have_count(11)
        page.locator("nav a").first.click()
        page.locator("#study").select_option("4")
        expect(page.locator(".bar b").first).to_have_text("53.624%")
        page.locator("#metric button").nth(2).click()
        page.locator(".footnote a").click()
        expect(page.locator(".version-row")).to_have_count(14)
        expect(page.locator(".version-row").first).to_contain_text("4,691 / 11,905")
        targets = page.locator(".version-row a").evaluate_all("els => els.map(a => a.hash.split('~')[1])")
        assert len(set(targets)) == 13
        shot("selection")
        page.locator("#subset button").nth(1).click()
        expect(page.locator(".version-row").last).to_contain_text("3,413 / 11,860")
        page.locator("#measure button").nth(3).click()
        expect(page.locator(".version-row").last).to_contain_text("Three picks only")
        page.reload()
        expect(page.locator(".version-row").first).to_contain_text("6,184 / 11,860")
        page.locator("#subset button").last.click()
        expect(page.locator(".version-row").first).to_contain_text("8 / 13")
        page.locator(".version-row a").first.click()
        expect(page.locator("#r5-selection-v30")).to_be_in_viewport()
        for target in targets:
            expect(page.locator(".prose h2#" + target)).to_have_count(1)
        page.locator("nav a").first.click()
        page.reload()
        page.set_viewport_size({"width": 390, "height": 844})
        shot("phone")
        width_ok()
        page.locator('nav a[href="#selection"]').click()
        expect(page.locator(".version-row")).to_have_count(14)
        shot("selection-mobile")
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
        expect(page.locator("#entries details")).to_have_count(68)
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
