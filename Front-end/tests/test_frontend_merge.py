"""Guards the merge of the ASLT_kyi-branch (donations) Front-end into main.

The donations Front-end was copied into a separate folder and needs to land in
main without losing either side: the newer admin donation UI from main and the
donor tree/receipt work from the donations branch.
"""

import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")

LOCAL_REF = re.compile(r'(?:src|href)="(/[^"]+)"')
SKIP_PREFIXES = ("/api/", "//")
SKIP_SUFFIXES = (".mp4",)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8", errors="replace")


def local_refs(rel):
    for ref in LOCAL_REF.findall(read(rel)):
        if ref.startswith(SKIP_PREFIXES) or ref.endswith(SKIP_SUFFIXES):
            continue
        if "?" in ref or "#" in ref:
            ref = re.split(r"[?#]", ref, maxsplit=1)[0]
        # App routes such as /home or /login have no file extension to check.
        if "." not in ref.rsplit("/", 1)[-1]:
            continue
        yield ref


def ref_to_path(ref):
    if ref.startswith("/admin-dashboard/"):
        return ROOT / "HTML" / "Admin" / ref[len("/admin-dashboard/"):]
    return ROOT / ref.lstrip("/")


class FrontendMergeTests(unittest.TestCase):
    @unittest.skipUnless(NODE, "Node.js is required to check script syntax")
    def test_admin_accuracy_and_donation_scripts_parse(self):
        for script in ("HTML/Admin/js/app.js", "js/donations.js"):
            with self.subTest(script=script):
                result = subprocess.run(
                    [NODE, "--check", str(ROOT / script)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_no_conflict_markers_in_web_sources(self):
        suffixes = {".html", ".js", ".css"}
        offenders = []
        for path in ROOT.rglob("*"):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            if "__pycache__" in path.parts or "node_modules" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "<<<<<<< " in text or ">>>>>>> " in text:
                offenders.append(str(path.relative_to(ROOT)))
        self.assertEqual(offenders, [], "unresolved merge markers")

    def test_donations_branch_features_are_present(self):
        self.assertTrue((ROOT / "js" / "tree_view.js").is_file())
        self.assertTrue((ROOT / "js" / "inform_notice.js").is_file())
        self.assertTrue((ROOT / "assets" / "images" / "tree_stage_1.png").is_file())

        dashboard = read("user_homepage/main_dashboard.html")
        self.assertIn("rank-switch", dashboard, "donor leaderboard redesign missing")
        self.assertIn("noti-modal", dashboard, "dashboard notifications modal missing")

        donation_page = read("user_homepage/donation.html")
        self.assertIn("giving-pay-card", donation_page, "donor payment card missing")
        self.assertIn("/js/tree_view.js", donation_page)

        donations_js = read("js/donations.js")
        self.assertIn("SignrestInform", donations_js, "donor notice helper missing")
        self.assertIn("receipt-preview", donations_js, "donor receipt preview missing")

        donations_css = read("css/donations.css")
        self.assertIn(".giving-pay-card", donations_css)
        self.assertIn(".log-open", donations_css)

    def test_main_admin_features_are_preserved(self):
        self.assertTrue((ROOT / "HTML" / "Admin" / "css" / "inbox.css").is_file())
        self.assertTrue((ROOT / "HTML" / "Admin" / "css" / "portal-theme.css").is_file())
        for image in ("Donation_Details_Card.jpg", "logout_card_bg_remove.png",
                      "noti_card_bg_remove.png"):
            self.assertTrue((ROOT / "assets" / "images" / image).is_file(), image)

        shell = read("HTML/Admin/admin_shell.html")
        self.assertIn('popovertarget="admin-inbox"', shell)
        self.assertIn('<dialog id="logout-dialog"', shell)
        self.assertIn("/admin-dashboard/css/inbox.css", shell)

        admin_donations = read("HTML/Admin/donations.html")
        self.assertIn("giving-tab", admin_donations, "admin donation tabs missing")

        donations_js = read("js/donations.js")
        self.assertIn("donorIdentity", donations_js, "admin donation identity missing")
        self.assertIn("primaryActions", donations_js, "admin tag actions missing")

        realtime = read("js/account_realtime.js")
        self.assertIn("admin-inbox", realtime, "admin inbox popover path missing")
        self.assertIn("signrest:open-notifications", realtime, "dashboard modal path missing")

        donations_css = read("css/donations.css")
        self.assertIn(".notification-card", donations_css)

    def test_replaced_notification_page_stays_deleted(self):
        self.assertFalse((ROOT / "user_homepage" / "notification.html").exists())
        self.assertNotIn("/user_homepage/notification.html", read("user_homepage/main_dashboard.html"))

    def test_local_references_resolve(self):
        pages = [
            "user_homepage/main_dashboard.html",
            "user_homepage/donation.html",
            "user_homepage/profile.html",
            "HTML/Admin/admin_shell.html",
            "HTML/Admin/donations.html",
        ]
        missing = []
        for page in pages:
            for ref in local_refs(page):
                if not ref_to_path(ref).exists():
                    missing.append(f"{page} -> {ref}")
        self.assertEqual(missing, [], "broken local references")


if __name__ == "__main__":
    unittest.main()
