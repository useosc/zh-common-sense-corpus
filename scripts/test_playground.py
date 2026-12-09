"""Verify playground chat works end to end in a fresh page (auto-load path)."""
from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto("http://127.0.0.1:7865", wait_until="networkidle")
        page.fill("#input", "中国的首都是哪里？")
        page.click("#sendBtn")
        page.wait_for_timeout(15000)
        body = page.inner_text("#messages")
        print("messages:", body[:300].replace("\n", " | "))
        print("console errors:", errors[:3])
        page.screenshot(path="docs/figs/playground_autoload.png")
        b.close()


if __name__ == "__main__":
    main()
