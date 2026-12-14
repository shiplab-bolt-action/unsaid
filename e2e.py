import tempfile
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

import app

with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
    app.DB = str(Path(temp) / "test.sqlite")
    srv = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    browser = pw.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1320, "height": 850})
    page.set_default_timeout(4000)
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{srv.server_port}")

    def click(op: str):
        page.locator('[data-op="' + op + '"]').first.click()

    def nav(i: int):
        page.locator(f'aside [data-id="{i}"]').click()

    page.wait_for_selector("table")
    page.screenshot(path="/tmp/unsaid-check.png")
    page.locator("tr").filter(has_text="決済有効 = false").locator("button").click()
    assert "escalate" in page.locator("#body").input_value()
    click("preview")
    click("save")
    page.get_by_text("再テスト完了", exact=False).wait_for()
    assert page.locator(".stats strong").last.inner_text() == "2"
    page.reload()
    page.get_by_text("v2", exact=True).first.wait_for()
    nav(4)
    click("detail")
    click("dismiss")
    page.locator("dialog").wait_for(state="hidden")
    nav(3)
    page.locator('[data-id="CONFLICT"]').click()
    assert page.locator("tbody tr").count() == 1
    click("mutation")
    page.wait_for_selector("pre")
    nav(2)
    page.locator("summary").first.click()
    nav(5)
    nav(1)
    page.locator("#file").set_input_files("examples/event.md")
    page.wait_for_function("document.querySelector('#name').value==='event.md'")
    click("preview")
    click("save")
    page.wait_for_selector("h1:text('Overview')")
    page.set_viewport_size({"width": 390, "height": 844})
    click("theme")
    click("lang")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errors, errors
    browser.close()
    srv.shutdown()
    print("Chrome E2E passed")
