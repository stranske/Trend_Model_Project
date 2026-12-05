"""Exercise the real presentation-safe Pages artifact in Chromium."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import re
import struct
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from zipfile import ZipFile

from playwright.sync_api import Page, expect, sync_playwright


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, _format: str, *args: object) -> None:
        pass


def _check(page: Page, url: str) -> None:
    media_errors: list[str] = []
    page.on(
        "console",
        lambda message: (
            media_errors.append(message.text)
            if "MediaFileHandler: Missing file" in message.text
            else None
        ),
    )
    page.set_default_timeout(30_000)
    page.goto(f"{url}?profile=presentation_safe", wait_until="domcontentloaded")
    page.get_by_role("button", name=re.compile("Run Demo")).click(timeout=120_000)
    expect(page.get_by_role("heading", name="Results", exact=True)).to_be_visible(timeout=120_000)
    print("Verified synthetic demo reached Results.")
    page.get_by_text("Monte Carlo", exact=True).first.click()
    page.get_by_role("combobox", name=re.compile(r"Scenario$")).click()
    page.get_by_role("option", name=re.compile(r"^hf_diversified_5y\b")).click()
    # The scenario selection recreates the Streamlit widgets. Let that
    # rerun settle before changing overrides and allow each key to commit.
    expect(
        page.get_by_text("Diversified hedge fund sleeve 5-year projection", exact=True)
    ).to_be_visible()
    page.wait_for_timeout(750)
    sliders = page.get_by_role("slider")
    for slider, target in ((sliders.nth(0), "100"), (sliders.nth(2), "1")):
        for _ in range(5):
            if slider.get_attribute("aria-valuenow") == target:
                break
            slider.press("ArrowLeft")
            page.wait_for_timeout(400)
        expect(slider).to_have_attribute("aria-valuenow", target)
    expect(page.get_by_label("Random seed")).to_have_value("2025")
    page.get_by_role("button", name="Validate scenario", exact=True).click()
    expect(page.get_by_text("Validation completed successfully.", exact=True)).to_be_visible(
        timeout=30_000
    )

    expect(sliders.nth(0)).to_have_attribute("aria-valuenow", "100")
    expect(sliders.nth(2)).to_have_attribute("aria-valuenow", "1")
    print("Verified Monte Carlo preflight.")
    page.get_by_role("button", name="Run simulation", exact=True).click()
    expect(page.get_by_text("Simulation: 5 years, 60 monthly periods.", exact=True)).to_be_visible(
        timeout=240_000
    )
    expect(page.get_by_text(re.compile("Fan chart: out-of-sample evaluation"))).to_be_visible()
    print("Verified preflight, 60 monthly simulation periods, and labeled evaluation dates.")

    # No sleeps or page reruns initiated by the test between consecutive downloads.
    labels = ["Download summary CSV", "Download ZIP bundle", "Download charts bundle"]
    receipts = []
    for label in labels:
        with page.expect_download(timeout=30_000) as pending:
            page.get_by_role("button", name=label, exact=True).click()
        download = pending.value
        receipts.append((download.suggested_filename, download.path().read_bytes()))
    (csv_name, summary), (zip_name, bundle), (_, charts) = receipts
    rows = list(csv.DictReader(io.StringIO(summary.decode("utf-8"))))
    assert rows and all(
        math.isfinite(float(row[key]))
        for row in rows
        for key in ("Sharpe (median)", "Terminal Wealth")
    )
    with ZipFile(io.BytesIO(bundle)) as archive:
        assert archive.testzip() is None
        assert summary == archive.read("summary.csv")
    with ZipFile(io.BytesIO(charts)) as archive:
        assert archive.testzip() is None
        fan = json.loads(archive.read("Fan_Chart.json"))
    median = next(trace for trace in fan["data"] if trace["name"] == "Median")
    dates = median["x"]
    # Out-of-sample chart need not span the whole simulation, but the old
    # quarter-count/month-cadence bug produced only six monthly observations.
    assert len(dates) >= 12 and len({date[:7] for date in dates}) == len(dates), dates
    raw = median["y"]
    values = (
        [item[0] for item in struct.iter_unpack("<d", base64.b64decode(raw["bdata"]))]
        if isinstance(raw, dict)
        else raw
    )
    assert len(values) == len(dates) and all(math.isfinite(value) for value in values)
    assert not media_errors, media_errors
    print(
        f"Verified {csv_name}, {zip_name}, chart ZIP, and {len(dates)} populated dated NAV points."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--chrome-executable", type=Path)
    opts = parser.parse_args()
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(_QuietHandler, directory=str(opts.artifact.resolve()))
    ) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=opts.chrome_executable)
                with browser.new_context(
                    accept_downloads=True, viewport={"width": 1440, "height": 1000}
                ) as context:
                    page = context.new_page()
                    try:
                        _check(page, f"http://127.0.0.1:{server.server_port}/")
                    except Exception:
                        print(page.locator("body").inner_text(timeout=5_000)[-4000:])
                        raise
                browser.close()
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
