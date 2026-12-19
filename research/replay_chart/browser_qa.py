"""Optional local visual smoke: requires Playwright and a headless Chromium, not needed to render."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Check a local replay report in an offline browser")
    p.add_argument("html", type=Path)
    p.add_argument("--browser", help="optional Chromium executable")
    p.add_argument("--width", type=int, default=1180)
    p.add_argument("--png", type=Path, help="optional screenshot path")
    args = p.parse_args()
    from playwright.sync_api import sync_playwright
    path = args.html.resolve(strict=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=args.browser)
        with browser.new_context(viewport={"width":args.width, "height":1000}, offline=True) as ctx:
            page = ctx.new_page()
            errors, requests = [], []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("request", lambda r: requests.append(r.url))
            page.goto(path.as_uri(),wait_until="load")
            svg = page.locator("svg:visible")
            assert svg.count() == 1
            assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
            for checkbox, layer in (("#show-q",".quote-layer"),("#show-e",".exec-layer")):
                c = page.locator(checkbox)
                c.uncheck()
                assert svg.locator(layer).evaluate("g => getComputedStyle(g).display") == "none"
                c.check()
                assert svg.locator(layer).evaluate("g => getComputedStyle(g).display") != "none"
            assert not errors, errors
            assert not [s for s in requests if not s.startswith("file:")], requests
            metrics=page.locator(".metric strong").all_text_contents()
            print(f"{args.width}px, metrics={','.join(metrics)}, rows={page.locator('tbody tr').count()}, no external requests")
            if args.png:
                page.screenshot(path=str(args.png))
        browser.close()


if __name__ == "__main__":
    main()
