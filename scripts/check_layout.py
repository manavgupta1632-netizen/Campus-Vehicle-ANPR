"""Optional headless browser checks against a disposable dashboard with fictional data."""
import os
import secrets
import subprocess
import sys

from playwright.sync_api import sync_playwright
from smoke_dashboard import ROOT, smoke

OUTPUT = ROOT / "data/processed/layout"
PASSWORD = secrets.token_urlsafe(24)
PAGES = [
    ("Overview Dashboard", "Gate overview"),
    ("Live / Video Monitor", "Vehicle monitor"),
    ("Campus Analytics", "Campus analytics"),
    ("Vehicle Search", "Vehicle Registration Search"),
    ("Vehicle Event History", "Vehicle Event History & Export"),
    ("Manual Review Queue", "Manual Review Queue"),
    ("System Settings", "System Settings & Privacy Policy"),
    ("Administration", "Administration"),
]


def seed(work, env):
    code = """
import access, database, sys
from datetime import datetime, timedelta
access.create_user('demo', sys.stdin.read())
database.initialize_database()
for i in range(42):
    role = 'EXIT' if i % 3 == 1 else 'ENTRY'
    database.save_vehicle_event(f'OD02AB{1000+i//2}', role, role+'_GATE_1', .93, .85,
        review_status='pending' if i % 7 == 1 else 'confirmed',
        event_time=(datetime.now().astimezone()-timedelta(hours=i*6)).isoformat())
"""
    subprocess.run([sys.executable, "-c", code], input=PASSWORD, text=True, cwd=work,
                   env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def inspect_page(url):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as tool:
        browser = tool.chromium.launch(channel=os.getenv("BROWSER_CHANNEL", "msedge"))
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(20000)
        page.goto(url)
        page.get_by_label("Username", exact=True).wait_for()
        page.screenshot(path=OUTPUT / "login.png")
        page.get_by_label("Username", exact=True).fill("demo")
        page.get_by_label("Passphrase", exact=True).fill(PASSWORD)
        page.get_by_role("button", name="Sign in", exact=True).click()
        main = page.locator('[data-testid="stMain"]')
        sidebar = page.locator('[data-testid="stSidebar"]')
        try:
            for i, (label, title) in enumerate(PAGES):
                if i:
                    sidebar.get_by_text(label, exact=True).click()
                main.get_by_text(title, exact=True).first.wait_for()
                for width in (1440, 390):
                    page.set_viewport_size({"width": width, "height": 960})
                    page.wait_for_timeout(1000)
                    if width == 390 and sidebar.get_attribute("aria-expanded") == "true":
                        sidebar.get_by_role("button", name="Close sidebar").click()
                        page.wait_for_timeout(400)
                    page.screenshot(path=OUTPUT / f"{width}-{i}.png")
                    overflow = main.evaluate("el => el.scrollWidth - el.clientWidth")
                    print(label, width, "overflow", overflow, flush=True)
                    assert overflow <= 1 and not page.locator('[data-testid="stException"]').count()
                page.set_viewport_size({"width": 1440, "height": 960})
                page.wait_for_timeout(400)
                if sidebar.get_attribute("aria-expanded") == "false":
                    page.get_by_role("button", name="Open sidebar").click()
        except Exception:
            page.screenshot(path=OUTPUT / "error.png")
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    smoke(setup=seed, inspect_page=inspect_page)
