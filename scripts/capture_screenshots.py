#!/usr/bin/env python3
"""Capture reproducible screenshots from a running PRISM//RECO dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8550")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "screenshots",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1050})
        page.goto(args.base_url, wait_until="networkidle")
        page.wait_for_function("document.querySelector('#metric-hit').textContent !== '—'")
        page.wait_for_timeout(500)
        page.screenshot(path=args.output_dir / "command-center.png", full_page=True)

        page.get_by_role("button", name="Audience lab", exact=True).click()
        page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
        page.select_option("#user-select", "")
        page.get_by_role("button", name="Photography").click()
        page.get_by_role("button", name="Generate slate").click()
        page.wait_for_function("document.querySelector('#serving-mode').textContent === 'COLD START'")
        page.wait_for_function("document.querySelectorAll('.product-card').length >= 6")
        page.wait_for_timeout(800)
        page.screenshot(path=args.output_dir / "audience-lab.png", full_page=True)

        first_similar = page.locator("[data-similar]").first
        first_similar.click()
        page.wait_for_function("document.querySelectorAll('#similar-grid > div').length > 0")
        page.wait_for_timeout(800)
        page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
        page.screenshot(path=args.output_dir / "similarity-explorer.png", full_page=True)

        page.wait_for_function("!document.querySelector('#toast').classList.contains('show')")
        page.get_by_role("button", name="Evidence", exact=True).click()
        page.wait_for_function("document.querySelectorAll('#leaderboard-body tr').length === 4")
        page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
        page.wait_for_timeout(800)
        page.screenshot(path=args.output_dir / "evidence-room.png", full_page=True)
        browser.close()

    print(f"Captured four dashboard views in {args.output_dir}")


if __name__ == "__main__":
    main()
