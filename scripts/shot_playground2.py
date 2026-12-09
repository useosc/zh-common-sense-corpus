"""Drive the playground through a chat + compare + tokenizer and screenshot."""
from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1500, "height": 940})
        page.goto("http://127.0.0.1:7865", wait_until="networkidle")
        page.wait_for_timeout(1200)
        # chat
        page.fill("#input", "感冒了应该怎么办？")
        page.click("#sendBtn")
        page.wait_for_timeout(12000)
        page.screenshot(path="docs/figs/playground_chat.png")
        # compare
        page.click('button[data-mode="compare"]')
        page.fill("#cmpInput", "中国的首都是哪里？")
        page.click("#cmpRun")
        page.wait_for_timeout(16000)
        page.screenshot(path="docs/figs/playground_compare.png")
        # tokenizer
        page.fill("#tokInput", "中国的首都是北京，一年有十二个月。")
        page.click("#tokRun")
        page.wait_for_timeout(800)
        page.screenshot(path="docs/figs/playground_tokenizer.png")
        b.close()
        print("screenshots saved")


if __name__ == "__main__":
    main()
