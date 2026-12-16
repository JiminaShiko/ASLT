import os
from pathlib import Path
import sys
from flask import Flask, jsonify, redirect, request, send_from_directory, session
from flask_cors import CORS
from werkzeug.middleware.proxy_fix import ProxyFix

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config.database.db_connection import get_db_connection  # noqa: E402
from config.environment import load_environment  # noqa: E402
from admin.accuracy import admin_accuracy_bp  # noqa: E402
from admin.overview import admin_overview_bp  # noqa: E402
from admin.profile import admin_profile_bp  # noqa: E402
from admin.user_management import (  # noqa: E402
    REMEMBER_SESSION_LIFETIME,
    admin_users_bp,
    end_current_session,
    ensure_user_management_schema,
    session_guard,
)
from admin.quiz_router import admin_quiz_bp, ensure_admin_quiz_schema  # noqa: E402
from admin.materials import admin_materials_bp  # noqa: E402
from admin.cursor_settings import admin_cursor_settings_bp, ensure_profile_cover_schema  # noqa: E402
from login_signup_pages.forgot_password_process import forgot_password_bp  # noqa: E402
from login_signup_pages.google_auth import google_bp  # noqa: E402
from login_signup_pages.login_process import ensure_login_columns, login_bp  # noqa: E402
from login_signup_pages.signup_process import ensure_auth_tables, signup_bp  # noqa: E402
from login_signup_pages.profile_process import profile_bp  # noqa: E402
from agent_mail import agent_mail_bp  # noqa: E402
from user.api import api_bp as translation_api_bp  # noqa: E402
from user.text_to_sign import text_to_sign_bp  # noqa: E402
from cursor_effects_process import cursor_bp, ensure_cursor_pointer_schema  # noqa: E402
from user.contact import contact_bp
from user.donations import donations_bp, ensure_donation_schema, start_notification_cleanup
from user.feedback import ensure_feedback_schema, feedback_bp
from user.learning import learning_bp  # noqa: E402
from user.profile_borders import profile_borders_bp, ensure_profile_border_schema
from user.profile_routes import user_profile_bp  # noqa: E402
from user.search_history import history_bp  # noqa: E402

PROJECT_ROOT = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "Front-end"
LOGIN_PAGES_DIR = FRONTEND_DIR / "login_signup_pages"
HTML_DIR = FRONTEND_DIR / "HTML"
ADMIN_DIR = FRONTEND_DIR / "HTML" / "Admin"
load_environment()

app = Flask(__name__)

# Shared session cookie from a local static server (e.g. Live Server) needs these origins.
CORS(
    app,
    supports_credentials=True,
    origins=[
        "http://127.0.0.1:5500", "http://localhost:5500",
        "http://127.0.0.1:8000", "http://localhost:8000",
        "http://127.0.0.1:3000", "http://localhost:3000",
    ],
)

app.register_blueprint(translation_api_bp)
app.register_blueprint(text_to_sign_bp)
app.register_blueprint(agent_mail_bp)

app.secret_key = os.getenv("SECRET_KEY", "dev-fallback-secret-key")
# Lifetime of the cookie written for a "Remember me" login (server-side row matches it).
app.permanent_session_lifetime = REMEMBER_SESSION_LIFETIME

# Required behind Render's reverse proxy so HTTPS and cookies resolve correctly.
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

app.register_blueprint(signup_bp)
app.register_blueprint(login_bp)
app.register_blueprint(forgot_password_bp)
app.register_blueprint(google_bp)
app.register_blueprint(profile_bp)
app.register_blueprint(admin_overview_bp)
app.register_blueprint(admin_accuracy_bp)
app.register_blueprint(admin_profile_bp)
app.register_blueprint(admin_users_bp)
app.register_blueprint(admin_quiz_bp)
app.register_blueprint(admin_materials_bp)
app.register_blueprint(admin_cursor_settings_bp)
app.register_blueprint(profile_borders_bp)
app.register_blueprint(cursor_bp)
app.register_blueprint(learning_bp)
app.register_blueprint(donations_bp)
app.register_blueprint(contact_bp)
app.register_blueprint(feedback_bp)
app.register_blueprint(user_profile_bp)
app.register_blueprint(history_bp)


LOOPBACK_ADDRESSES = {"127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost"}


def _translation_auth_bypassed() -> bool:
    """Dev escape hatch: ASLT_TRANSLATION_NO_AUTH=1 skips login for loopback only."""
    flag = os.getenv("ASLT_TRANSLATION_NO_AUTH", "").strip().lower()
    if flag not in {"1", "true", "yes"}:
        return False
    return request.remote_addr in LOOPBACK_ADDRESSES


@app.before_request
def enforce_server_side_sessions():
    return session_guard()


@app.before_request
def require_login_for_translation_api():
    # CORS preflights carry no cookies; they must pass.
    if request.method == "OPTIONS":
        return None
    if (request.blueprint in {"asl_translation_api", "text_to_sign_api", "search_history_api"}
            and not session.get("user_email")):
        if _translation_auth_bypassed():
            return None
        return jsonify({"error": "Authentication required."}), 401


# Schema migrations must run before any request touches `users`.
ensure_auth_tables()
ensure_login_columns()
ensure_user_management_schema()
ensure_admin_quiz_schema()
ensure_profile_cover_schema()
ensure_profile_border_schema()
ensure_cursor_pointer_schema()
ensure_donation_schema()
ensure_feedback_schema()
# The AI logging SQL files (001-005) were applied once. They do not run at
# startup any more, so the server opens faster. To apply them again by hand:
#   python -m config.database.ai_migrations   (from the Backend folder)
start_notification_cleanup()


@app.route("/")
def index():
    return send_from_directory(HTML_DIR, "Landing_page.html")


@app.route("/landing-demo")
def landing_demo():
    # Keep old preview links pointed at the now-promoted landing page.
    return redirect("/#hero")


@app.route("/ranking-demo")
def ranking_demo():
    # Keep old preview links pointed at the now-promoted ranking page.
    return redirect("/ranking.html")


@app.route("/login")
def login_signup_view():
    # A "remember me" session should take the user straight in instead of showing the
    # form again. ?switch=1 opts out (log in as someone else).
    if session.get("user_id") and not request.args.get("switch"):
        if (session.get("user_role") or "").lower() == "admin":
            return redirect("/admin-dashboard")
        if not session.get("profile_completed"):
            return redirect("/profile-setup")
        return redirect("/home")
    return send_from_directory(LOGIN_PAGES_DIR, "login_page.html")


@app.route("/forgot-password")
def forgot_password_view():
    return send_from_directory(LOGIN_PAGES_DIR, "forgot_password.html")


@app.route("/verify-otp")
def verify_otp_view():
    return send_from_directory(LOGIN_PAGES_DIR, "otp_verify.html")


@app.route("/reset-password")
def reset_password_view():
    if not session.get("password_reset_verified_email"):
        return redirect("/forgot-password")
    return send_from_directory(LOGIN_PAGES_DIR, "password_reset.html")


@app.route("/signup")
def signup_view():
    # "switch" means: this visitor is signing up as someone new, so end any remembered
    # session first instead of sending them back to their own dashboard.
    if request.args.get("switch"):
        end_current_session("logout")
        session.clear()
    elif session.get("user_id"):
        if (session.get("user_role") or "").lower() == "admin":
            return redirect("/admin-dashboard")
        if not session.get("profile_completed"):
            return redirect("/profile-setup")
        return redirect("/home")
    return send_from_directory(LOGIN_PAGES_DIR, "login_page.html")


@app.get("/api/auth/flash")
@app.get("/api/auth/oauth-flash")
def consume_auth_flash():
    message = session.pop("auth_error_message", None)
    mode = session.pop("auth_error_mode", "login")
    response = jsonify(message=message, mode=mode)
    response.cache_control.no_store = True
    return response


@app.route("/profile-setup")
def profile_setup_placeholder():
    if not session.get("user_email"):
        return redirect("/login")
    profile_form = LOGIN_PAGES_DIR / "profile_form.html"
    if profile_form.is_file():
        return send_from_directory(LOGIN_PAGES_DIR, "profile_form.html")
    return (
        f"<h2>Profile Setup (profile_form.html coming next)</h2>"
        f"<p>Logged in as {session.get('user_email')}</p>"
        f"<a href='/home'>Skip to Home Page</a>"
    )


@app.get("/ranking.html")
def public_ranking_page():
    return send_from_directory(HTML_DIR, "ranking.html")


@app.get("/about")
def public_about_page():
    return send_from_directory(HTML_DIR, "about.html")


@app.route("/home")
def user_home_view():
    if not session.get("user_email"):
        if request.args.get("page") == "donation" and request.args.get("donation", type=int):
            session["return_donation_id"] = request.args.get("donation", type=int)
        return redirect("/login")
    pending_donation = session.pop("return_donation_id", None)
    if pending_donation and not request.args:
        return redirect(f"/home?page=donation&donation={int(pending_donation)}")
    return send_from_directory(FRONTEND_DIR / "user_homepage", "main_dashboard.html")


@app.route("/user_homepage/<path:filename>")
def serve_user_homepage_files(filename):
    if not session.get("user_email"):
        return redirect("/login")
    return send_from_directory(FRONTEND_DIR / "user_homepage", filename)


# The public landing page previews these clips and its quiz letters before anyone signs in.
PUBLIC_DEMO_MEDIA = {"word/hello.mp4", "word/thanks.mp4"} | {
    f"alphabet/{letter}.png" for letter in "BEKLMNVW"
}


@app.route("/text_to_sign_demo/<path:filename>")
def serve_text_to_sign_demo_media(filename):
    if not session.get("user_email") and filename not in PUBLIC_DEMO_MEDIA:
        return redirect("/login")
    return send_from_directory(FRONTEND_DIR / "text_to_sign_demo", filename)


@app.route("/api/user/me", methods=["GET"])
def get_current_user():
    user_id = session.get("user_id")
    user_email = session.get("user_email")
    if not user_id and not user_email:
        return jsonify({"authenticated": False}), 401

    username = session.get("username")
    profile_photo = session.get("profile_photo")
    role = session.get("user_role", "user")

    conn = None
    cur = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        if user_id:
            cur.execute(
                "SELECT user_id, email, username, profile_photo, role FROM users WHERE user_id = %s",
                (user_id,),
            )
        else:
            cur.execute(
                "SELECT user_id, email, username, profile_photo, role FROM users WHERE email = %s",
                (user_email,),
            )
        row = cur.fetchone()

        if row:
            user_id = row[0]
            user_email = row[1]
            username = row[2] or username
            profile_photo = row[3] or profile_photo
            role = row[4] or role
            session["user_id"] = user_id
            session["username"] = username
            session["profile_photo"] = profile_photo
            session["user_email"] = user_email
            session["user_role"] = role
    except Exception as err:
        print(f"[Current User Sync Error]: {err}")
    finally:
        if cur:
            cur.close()
        if conn:
            conn.close()

    display_name = username or (user_email.partition("@")[0] if user_email else "User")

    return jsonify(
        {
            "authenticated": True,
            "user_id": user_id,
            "email": user_email,
            "username": display_name,
            "profile_photo": profile_photo,
            "role": role,
            "profile_completed": bool(username),
        }
    ), 200


@app.route("/admin-dashboard")
def admin_dashboard_placeholder():
    if not session.get("user_email") or session.get("user_role") != "admin":
        return redirect("/login")
    return redirect("/admin-dashboard/")


ADMIN_SIDEBAR_SLOT = '<div id="adminSidebarHost"></div>'
ADMIN_SHELL_FILE = "admin_shell.html"
# Runs while the page is parsed, so a collapsed sidebar stays collapsed instead
# of flashing open on every admin page change.
ADMIN_SIDEBAR_BOOT = (
    "<script>try{if(localStorage.getItem('signrest-admin-sidebar')==='collapsed')"
    "document.getElementById('app').classList.add('collapsed')}catch(e){}</script>"
)

# Embedded pages use the sidebar and header mounted by the shared shell.
ADMIN_EMBED_STYLE = """<style id="admin-embed-style">
.app > .main,.main{margin-left:0 !important;width:100% !important}
.app{min-height:100vh}
.mobile-overlay{display:none !important}
</style>"""

ADMIN_EMBED_SCRIPT = """<script id="admin-embed-script">
(function () {
  if (window.parent === window) return;
  var origin = location.origin;
  var files = {overview: 'admin_dashboard', logs: 'accuracy', materials: 'materials', quiz: 'quiz_manager', donations: 'donations', feedback: 'feedback', users: 'user_management', profile: 'profile'};
  function post(message) { try { parent.postMessage(message, origin); } catch (error) {} }
  function navigateInside(href) {
    var url;
    try { url = new URL(href, location.href); } catch (error) { return false; }
    if (url.origin !== origin || url.pathname.indexOf('/admin-dashboard/') !== 0) return false;
    post({type: 'signrest-admin-page', path: url.pathname + url.search});
    return true;
  }
  document.addEventListener('click', function (event) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    var link = event.target && event.target.closest ? event.target.closest('a[href]') : null;
    if (!link) return;
    if (navigateInside(link.getAttribute('href'))) event.preventDefault();
  }, true);
  function syncShellControls() {
    window.collapseSidebar = function () { post({type: 'signrest-admin-sidebar', action: 'toggle'}); };
    window.closeMobile = function () { post({type: 'signrest-admin-sidebar', action: 'close'}); };
    if (typeof window.navigate === 'function' && !window.navigate.signrestShell) {
      var original = window.navigate;
      var wrapped = function (page, filter) {
        if (document.body.dataset.page === page || !files[page]) return original.apply(this, arguments);
        post({type: 'signrest-admin-page', path: '/admin-dashboard/' + files[page] + '.html' + (filter ? '?filter=' + filter : '')});
      };
      wrapped.signrestShell = true;
      window.navigate = wrapped;
    }
  }
  window.addEventListener('DOMContentLoaded', syncShellControls);
  window.addEventListener('load', syncShellControls);
})();
</script>"""


def _render_admin_embed(html: str) -> str:
    """Render the page content inside the shared admin shell."""
    html = html.replace(ADMIN_SIDEBAR_SLOT, "", 1)
    if "admin-embed-style" not in html:
        html = html.replace("</head>", ADMIN_EMBED_STYLE + "\n</head>", 1)
    if "admin-embed-script" not in html:
        html = html.replace("</body>", ADMIN_EMBED_SCRIPT + "\n</body>", 1)
    return html


def _render_admin_page(page: Path, embed: bool = False) -> str:
    """Inline the shared sidebar so it is part of the first paint.

    Every admin page is wrapped by the shell, so the sidebar is inlined once
    into that shell document instead of into each page.
    """
    html = page.read_text(encoding="utf-8")
    if embed:
        return _render_admin_embed(html)
    if ADMIN_SIDEBAR_SLOT not in html:
        return html
    sidebar_file = ADMIN_DIR / "admin_sidebar.html"
    if not sidebar_file.is_file():
        return html
    sidebar = sidebar_file.read_text(encoding="utf-8")
    html = html.replace(
        ADMIN_SIDEBAR_SLOT,
        '<div id="adminSidebarHost">' + sidebar + "</div>",
        1,
    )
    return html.replace(
        '<div class="app" id="app">',
        '<div class="app" id="app">' + ADMIN_SIDEBAR_BOOT,
        1,
    )


@app.route("/admin-dashboard/")
def serve_admin_root():
    return serve_admin_dashboard("admin_dashboard.html")


@app.route("/admin-dashboard/<path:filename>")
def serve_admin_dashboard(filename):
    if not session.get("user_email") or session.get("user_role") != "admin":
        return redirect("/login")

    try:
        page = (ADMIN_DIR / filename).resolve()
        page.relative_to(ADMIN_DIR.resolve())
    except (OSError, ValueError):
        return "Not Found", 404

    if page.is_file() and page.suffix.lower() == ".html":
        headers = {
            "Content-Type": "text/html; charset=utf-8",
            "Cache-Control": "no-store",
        }
        if request.args.get("embed"):
            return _render_admin_page(page, embed=True), 200, headers
        if filename == "admin_sidebar.html":
            return send_from_directory(ADMIN_DIR, filename)
        # All admin pages share the same sidebar and header within the shell.
        return _render_admin_page(ADMIN_DIR / ADMIN_SHELL_FILE), 200, headers
    return send_from_directory(ADMIN_DIR, filename)


@app.route("/api/admin/me")
def admin_profile():
    if not session.get("user_email"):
        return jsonify({"message": "Authentication required."}), 401
    if session.get("user_role") != "admin":
        return jsonify({"message": "Administrator access required."}), 403

    email = session["user_email"]
    display_name = (
        session.get("display_name")
        or session.get("full_name")
        or session.get("username")
        or email.partition("@")[0]
    )
    return jsonify({"name": display_name, "email": email})


@app.route("/<path:filename>")
def serve_login_page_assets(filename):
    target = LOGIN_PAGES_DIR / filename
    if target.is_file():
        return send_from_directory(LOGIN_PAGES_DIR, filename)
    return "Not Found", 404


# Falls back across .jpg/.png variants and the logo alias because assets differ per deploy.
@app.route("/assets/<path:filename>")
def serve_global_assets(filename):
    assets_dir = FRONTEND_DIR / "assets"
    target = assets_dir / filename
    if target.is_file():
        return send_from_directory(assets_dir, filename)

    if filename == "images/logo.png":
        return send_from_directory(assets_dir, "images/logo_bgremove.png")

    suffix = target.suffix.lower()
    fallback_name = None
    if suffix == ".jpg":
        fallback_name = filename[:-4] + ".png"
    elif suffix == ".png":
        fallback_name = filename[:-4] + ".jpg"

    if fallback_name:
        fallback = assets_dir / fallback_name
        if fallback.is_file():
            return send_from_directory(assets_dir, fallback_name)

    return "Not Found", 404


@app.route("/css/<path:filename>")
def serve_frontend_css(filename):
    return send_from_directory(FRONTEND_DIR / "css", filename)


@app.route("/js/<path:filename>")
def serve_frontend_js(filename):
    return send_from_directory(FRONTEND_DIR / "js", filename)


# The page's MediaPipe hand tracker runs the same .task file the Python
# detector uses, so only these whitelisted files are exposed.
MODEL_ASSETS = {
    "hand_landmarker.task":
        PROJECT_ROOT / "Model" / "asl_landmark_app" / "models" / "hand_landmarker.task",
}


@app.route("/models/<filename>")
def serve_model_asset(filename):
    path = MODEL_ASSETS.get(filename)
    if path is None or not path.is_file():
        return "Not Found", 404
    return send_from_directory(path.parent, path.name)


@app.route("/HTML/<path:filename>")
def serve_frontend_html(filename):
    if not session.get("user_email"):
        return redirect("/login")
    return send_from_directory(HTML_DIR, filename)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    if os.getenv("ASLT_TRANSLATION_NO_AUTH", "").strip().lower() in {"1", "true", "yes"}:
        print("[dev] ASLT_TRANSLATION_NO_AUTH is on: loopback requests skip the login check.")
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
