"""Screenshot the local playground for preview."""
from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1500, "height": 940})
        page.goto("http://127.0.0.1:7865", wait_until="networkidle")
        page.wait_for_timeout(1500)
        page.screenshot(path="docs/figs/playground_home.png")
        # tokenizer demo
        page.fill("#tokInput", "中国的首都是北京，一年有十二个月。")
        page.click("#tokRun")
        page.wait_for_timeout(800)
        page.screenshot(path="docs/figs/playground_tokenizer.png")
        b.close()
        print("saved screenshots")


if __name__ == "__main__":
    main()
