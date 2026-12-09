"""Screenshot playground chatting with SFT v5."""
from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1500, "height": 940})
        page.goto("http://127.0.0.1:7865", wait_until="networkidle")
        page.wait_for_timeout(1500)
        for q in ["你是谁？", "中国的首都是哪里？", "一年有几个月？"]:
            page.fill("#input", q)
            page.click("#sendBtn")
            page.wait_for_timeout(7000)
        page.screenshot(path="docs/figs/sft_v5_chat.png")
        b.close()
        print("saved")


if __name__ == "__main__":
    main()
