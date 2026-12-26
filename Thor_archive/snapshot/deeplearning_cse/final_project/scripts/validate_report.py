#!/usr/bin/env python3
"""CPU-only browser validation of the actual self-contained report entry page.

Requires Playwright. Chromium is launched with GPU and software rasterizer
disabled. All remote-origin document loads are served by an in-memory route;
every unexpected request is blocked and reported.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from urllib.parse import urldefrag

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def exercise(page, source, origin, scripting, csp=False, screenshot=None):
    errors, unexpected, requests = [], [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    remote_url = "https://profile-preview.vscode-cdn.net/embedded/report/index.html"
    if csp:
        source = source.replace("<head>", '<head><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:; script-src \'none\'">', 1)
    if origin == "remote":
        def route_handler(route):
            requests.append(route.request.url)
            if urldefrag(route.request.url)[0] == remote_url and route.request.is_navigation_request():
                route.fulfill(status=200, content_type="text/html; charset=utf-8", body=source)
            else:
                unexpected.append(route.request.url)
                route.abort()
        page.route("**/*", route_handler)
        page.goto(remote_url, wait_until="load")
    else:
        def request_handler(request):
            requests.append(request.url)
            if not request.url.startswith("file:"):
                unexpected.append(request.url)
        page.on("request", request_handler)
        page.goto(origin, wait_until="load")
    page.wait_for_timeout(150)
    original_url = page.url
    enhanced = scripting and not csp
    assert page.locator("h1").is_visible()
    assert page.locator(".nav-link").count() >= 3
    if screenshot:
        page.screenshot(path=str(screenshot), full_page=False)
    nav_results = []
    links = page.locator(".nav-link")
    for i in range(links.count()):
        target = links.nth(i).get_attribute("data-target")
        links.nth(i).click()
        if enhanced:
            assert page.url == original_url, (page.url, original_url)
            if target == "all":
                assert page.locator("main > .panel[hidden]").count() == 0
            else:
                shown = page.locator("main > .panel:not([hidden])")
                assert shown.count() == 1
                assert shown.first.get_attribute("data-view") == target
        else:
            assert urldefrag(page.url)[0] == urldefrag(original_url)[0]
            assert page.locator("main > .panel[hidden]").count() == 0
        nav_results.append(target)
    trees = page.locator(".tree-node")
    tree_result = {"count": trees.count()}
    if trees.count():
        root = trees.first
        if root.get_attribute("open") is not None:
            root.locator(":scope > summary").click()
        assert root.get_attribute("open") is None
        assert root.locator(":scope > summary > .collapsed-track").is_visible()
        assert not root.locator(":scope > summary > .expanded-track").is_visible()
        root.locator(":scope > summary").click()
        assert root.get_attribute("open") is not None
        assert not root.locator(":scope > summary > .collapsed-track").is_visible()
        expanded = root.locator(":scope > summary > .expanded-track")
        assert expanded.is_visible()
        segments = expanded.locator(":scope > span")
        assert segments.count() > 0
        widths = [segments.nth(i).bounding_box()["width"] for i in range(segments.count())]
        assert any(w > 0 for w in widths)
        tree_result["root_segments"] = segments.count()
        child = root.locator(":scope > .tree-children > .tree-node")
        if child.count():
            nested = child.first
            was_open = nested.get_attribute("open") is not None
            nested.locator(":scope > summary").click()
            assert (nested.get_attribute("open") is not None) != was_open
            nested.locator(":scope > summary").click()
            assert (nested.get_attribute("open") is not None) == was_open
            tree_result["nested_click"] = True
        if screenshot:
            root.scroll_into_view_if_needed()
            page.screenshot(path=str(screenshot.with_name(screenshot.stem+"_hierarchy.png")), full_page=False)
    if enhanced:
        page.locator("#expand-all").click()
        assert page.locator(".tree-node[open]").count() == trees.count()
        page.locator("#collapse-all").click()
        assert page.locator(".tree-node[open]").count() == 0
        page.locator('.nav-link[data-target="methods"]').click()
        with page.expect_download() as download_event:
            page.locator("#download-data").click()
        download = download_event.value
        data = json.loads(Path(download.path()).read_text())
        assert isinstance(data, list) and data
        assert page.url == original_url
    assert not unexpected, unexpected
    assert not errors, errors
    return {"origin": "remote mocked webview" if origin == "remote" else "local file", "javascript_enabled": scripting,
            "csp_blocks_scripts": csp, "enhanced": enhanced, "model_navigation_targets": nav_results,
            "tree": tree_result, "unexpected_network_requests": unexpected, "page_errors": errors,
            "resource_requests": len(requests), "same_document_navigation": True, "pass": True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=ROOT/"reports/index.html")
    ap.add_argument("--output", type=Path, default=ROOT/"reports/browser_validation")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.report.read_text(encoding="utf-8")
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-gpu", "--disable-software-rasterizer", "--disable-dev-shm-usage"])
        cases = [("file", True, False), ("remote", True, False), ("file", False, False), ("remote", False, False), ("remote", True, True)]
        for i, (origin, scripting, csp) in enumerate(cases):
            context = browser.new_context(java_script_enabled=scripting, viewport={"width":1440,"height":1000}, device_scale_factor=1)
            page = context.new_page()
            results.append(exercise(page, source, origin if origin == "remote" else args.report.resolve().as_uri(), scripting, csp,
                                    args.output/f"{i}_{origin}_{'csp' if csp else 'js' if scripting else 'nojs'}.png"))
            context.close()
        # Small-screen reading and entry-page model switches use the same document.
        context = browser.new_context(viewport={"width":390,"height":844}, device_scale_factor=1)
        page = context.new_page()
        results.append(exercise(page, source, "remote", True, False, args.output/"mobile.png"))
        context.close()
        browser.close()
    output = {"report":str(args.report), "cpu_only_browser_flags":["--disable-gpu","--disable-software-rasterizer"], "all_passed":all(r["pass"] for r in results), "cases":results}
    (args.output/"validation.json").write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
