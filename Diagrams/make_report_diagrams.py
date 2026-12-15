"""Draw the report diagrams for Signrest (section 3.7, 3.9 and 3.11).

Run:  python Diagrams/make_report_diagrams.py
Outputs PNG files in Diagrams/Architecture, Diagrams/DFD, Diagrams/Sequence.

The figure is drawn at the final width used in the report (6.8 in), so the
font sizes below are the real font sizes in the document.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["Calibri", "DejaVu Sans"]
plt.rcParams["font.size"] = 7

# Colours (same blue palette as the report tables)
DARK = "#1F4E79"
MID = "#2E75B6"
EDGE = "#34495E"
TEXT = "#1A1A1A"
PROC_FC = "#DEEAF6"
PROC_EC = "#1F4E79"
ENT_FC = "#FFF2CC"
ENT_EC = "#BF9000"
STORE_FC = "#E2EFDA"
STORE_EC = "#548235"
EXT_FC = "#F2F2F2"
EXT_EC = "#7F7F7F"
NOTE_FC = "#FFF8E1"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def canvas(w, h, dpi=350):
    fig = plt.figure(figsize=(6.8, 6.8 * h / w), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc=PROC_FC, ec=PROC_EC, lw=1.2, fs=7,
        weight="normal", rounded=0.9, color=TEXT, ls="solid", z=3, align="center"):
    if rounded:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={rounded}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        )
    else:
        patch = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                          linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(patch)
    tx = x + w / 2 if align == "center" else x + 1.4
    ha = "center" if align == "center" else "left"
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color,
            fontweight=weight, linespacing=1.18, zorder=z + 1)
    return patch


def store(ax, x, y, w, h, text, fs=6.4):
    """DFD data store: open on the right side (Gane-Sarson style)."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=STORE_FC, edgecolor="none", zorder=3))
    ax.plot([x, x + w], [y + h, y + h], color=STORE_EC, lw=1.3, zorder=4)
    ax.plot([x, x], [y, y + h], color=STORE_EC, lw=1.3, zorder=4)
    ax.plot([x, x + w], [y, y], color=STORE_EC, lw=1.3, zorder=4)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=TEXT, linespacing=1.18, zorder=5)


def label(ax, x, y, text, fs=6.0, ha="center", va="bottom", color="#1F2D3D",
          box_pad=0.12, weight="normal", rotation=0, z=8):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color, rotation=rotation,
            fontweight=weight, linespacing=1.12, zorder=z, rotation_mode="anchor",
            bbox=dict(boxstyle=f"round,pad={box_pad}", facecolor="white",
                      edgecolor="none", alpha=0.88))


def arrow(ax, p1, p2, label_text=None, rad=0.0, ls="solid", color=EDGE, lw=1.15,
          double=False, head=8.5, fs=6.0, lx=None, ly=None, lha="center", lva="bottom",
          lrot=0, shrink=0.0, label_bbox=True):
    style = "<|-|>" if double else "-|>"
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle=style, mutation_scale=head, shrinkA=shrink, shrinkB=shrink,
        connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, linestyle=ls,
        zorder=6,
    )
    ax.add_patch(arr)
    if label_text:
        mx = (p1[0] + p2[0]) / 2 if lx is None else lx
        my = (p1[1] + p2[1]) / 2 if ly is None else ly
        if label_bbox:
            label(ax, mx, my, label_text, fs=fs, ha=lha, va=lva, rotation=lrot)
        else:
            ax.text(mx, my, label_text, ha=lha, va=lva, fontsize=fs, color="#1F2D3D",
                    rotation=lrot, zorder=8, rotation_mode="anchor", linespacing=1.12)
    return arr


def poly_arrow(ax, pts, label_text=None, ls="solid", color=EDGE, lw=1.15,
               double=False, fs=6.0, lx=None, ly=None, lha="center", lva="bottom",
               lrot=0, head=8.5):
    for i in range(len(pts) - 2):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                color=color, lw=lw, linestyle=ls, zorder=6, solid_capstyle="round")
    if double:
        ax.plot([pts[-2][0], pts[-1][0]], [pts[-2][1], pts[-1][1]],
                color=color, lw=lw, linestyle=ls, zorder=6)
        ax.add_patch(FancyArrowPatch(pts[1], pts[0], arrowstyle="-|>", mutation_scale=head,
                                     color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=6))
    arrow(ax, pts[-2], pts[-1], ls=ls, color=color, lw=lw, head=head)
    if label_text:
        mx = lx if lx is not None else pts[0][0] - 1.5
        my = ly if ly is not None else (pts[0][1] + pts[-1][1]) / 2
        label(ax, mx, my, label_text, fs=fs, ha=lha, va=lva, rotation=lrot)


# --------------------------------------------------------------------------
# 1. System architecture
# --------------------------------------------------------------------------
def architecture():
    W, H = 136, 92
    fig, ax = canvas(W, H)

    # --- Browser layer ---
    box(ax, 2, 74, 132, 16, "", fc="#F7FAFD", ec=DARK, lw=1.4, z=2)
    ax.text(68, 87.4, "Browser  (HTML, CSS and JavaScript)  -  served from the same origin as the API",
            ha="center", va="center", fontsize=7.4, color=DARK, fontweight="bold", zorder=6)
    bw, by, bh = 29.5, 75.6, 9.0
    bxs = (5, 37.5, 70, 102.5)
    box(ax, bxs[0], by, bw, bh, "Auth pages\n(login, sign-up, OTP)", fs=6.4)
    box(ax, bxs[1], by, bw, bh, "Translation page\n(live, photo, video, text to sign)", fs=6.4)
    box(ax, bxs[2], by, bw, bh, "Learning and\nleaderboard", fs=6.4)
    box(ax, bxs[3], by, bw, bh, "Admin\ndashboard", fs=6.4)

    # --- Flask layer ---
    box(ax, 2, 43, 132, 18, "", fc="#F7FAFD", ec=DARK, lw=1.4, z=2)
    ax.text(68, 59.0, "Flask server  (Backend/app.py)  -  blueprints for pages, JSON API and admin checks",
            ha="center", va="center", fontsize=7.4, color=DARK, fontweight="bold", zorder=6)
    fy, fh = 44.6, 11.6
    box(ax, bxs[0], fy, bw, fh, "Auth and session\nblueprint\n(OTP, Google login)", fs=6.3)
    box(ax, bxs[1], fy, bw, fh, "Translation API\n/api/live/*, /api/predict-*\n/api/text-to-sign, /api/tts", fs=6.1)
    box(ax, bxs[2], fy, bw, fh, "Admin API\n/api/admin/*\n(role check on every route)", fs=6.2)
    box(ax, bxs[3], fy, bw, fh, "Learning API\n/api/learning/*\n(quiz, practice)", fs=6.3)

    # Browser <-> Flask
    arrow(ax, (68, 74), (68, 61), double=True, lw=1.3, head=9)
    label(ax, 69.5, 68.6, "HTTPS (same origin): JPEG frames, uploaded files, typed text", fs=6.0, ha="left")
    label(ax, 69.5, 65.5, "JSON: text, confidence, top-3, signed media", fs=6.0, ha="left")

    # --- Bottom row boxes ---
    # AI pipeline
    box(ax, 2, 4, 62, 32, "", fc="#F7FAFD", ec=DARK, lw=1.4, z=2)
    ax.text(33, 33.6, "AI pipeline  (Model/, CPU only)", ha="center", va="center",
            fontsize=7.2, color=DARK, fontweight="bold", zorder=6)
    box(ax, 4.5, 21, 18.5, 8.6, "MediaPipe\n21 hand landmarks", fs=6.3)
    box(ax, 27, 21, 18.5, 8.6, "Feature builder\n71 features per hand", fs=6.3)
    box(ax, 49.2, 21, 12.3, 8.6, "Buffer\n(sequence)", fs=6.0)
    arrow(ax, (23, 25.3), (27, 25.3), lw=1.1, head=7)
    arrow(ax, (45.5, 25.3), (49.2, 25.3), lw=1.1, head=7)
    # models row
    box(ax, 4.5, 6.6, 18.5, 8.4, "Letter MLP\n(27 classes + J/Z motion)", fs=6.0)
    box(ax, 24.8, 6.6, 17.4, 8.4, "Number MLP\n(10 classes)", fs=6.1)
    box(ax, 44.0, 6.6, 17.5, 8.4, "Word model\n(CNN + BiGRU)", fs=6.1)
    # bus: features/buffer -> three models
    ax.plot([56, 56], [21, 17.2], color=EDGE, lw=1.1, zorder=6)
    ax.plot([13.7, 52.7], [17.2, 17.2], color=EDGE, lw=1.1, zorder=6)
    for mx in (13.7, 33.5, 52.7):
        arrow(ax, (mx, 17.2), (mx, 15.0), lw=1.1, head=7)
    label(ax, 32.8, 17.6, "class probabilities", fs=5.8)

    # MySQL
    box(ax, 67, 4, 28, 32, "", fc="#F7FAFD", ec=DARK, lw=1.4, z=2)
    ax.text(81, 33.6, "MySQL database", ha="center", va="center", fontsize=7.2,
            color=DARK, fontweight="bold", zorder=6)
    tables = ("users, sessions\n"
              "translations,\n"
              "prediction_items\n"
              "ai_models,\n"
              "model_class_accuracies\n"
              "sign_materials, quizzes,\n"
              "quiz results, feedback,\n"
              "donations, audit logs")
    ax.text(81, 18.8, tables, ha="center", va="center", fontsize=6.0, color=TEXT,
            linespacing=1.35, zorder=6)

    # External services
    box(ax, 98, 4, 36, 32, "", fc="#F7FAFD", ec=DARK, lw=1.4, z=2)
    ax.text(116, 33.6, "External services", ha="center", va="center", fontsize=7.2,
            color=DARK, fontweight="bold", zorder=6)
    ext = [
        "AgentMail + Svix\nOTP email and reply webhook",
        "Google OAuth\nsign in with Google",
        "Stripe Checkout\ncard donations",
        "Pusher Channels\nlive admin updates",
        "Cloudinary\nuploaded media and images",
    ]
    ey = 26.8
    for item in ext:
        box(ax, 100, ey, 32, 4.7, item, fc=EXT_FC, ec=EXT_EC, lw=0.9, fs=5.7, rounded=0.5)
        ey -= 5.2

    # Flask <-> pipeline / MySQL / external
    arrow(ax, (30, 43), (30, 36), double=True, lw=1.25, head=9)
    label(ax, 31.4, 39.2, "frame or file  /  text, top-3, confidence", fs=5.9, ha="left")
    arrow(ax, (81, 43), (81, 36), double=True, lw=1.25, head=9)
    label(ax, 82.4, 39.2, "read / write\nrecords", fs=5.9, ha="left")
    arrow(ax, (116, 43), (116, 36), double=True, lw=1.25, head=9)
    label(ax, 117.4, 39.2, "API calls\n(server-side keys)", fs=5.9, ha="left")

    out = ROOT / "Architecture" / "system_architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=350)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# 2. Context diagram (level 0 DFD)
# --------------------------------------------------------------------------
def context_dfd():
    W, H = 136, 84
    fig, ax = canvas(W, H)

    # central process
    box(ax, 47, 27, 42, 31, "0\nSignrest\nweb system", fc=PROC_FC, ec=PROC_EC,
        lw=1.7, fs=9.0, weight="bold", rounded=7)

    # external entities
    box(ax, 2, 28, 20, 29, "User\n(visitor, learner,\ndonor)", fc=ENT_FC, ec=ENT_EC,
        lw=1.3, fs=6.8, rounded=0, weight="normal")
    box(ax, 114, 28, 20, 29, "Admin", fc=ENT_FC, ec=ENT_EC, lw=1.3, fs=6.8, rounded=0)
    box(ax, 38, 69, 30, 10, "AgentMail + Svix\nOTP email", fc=ENT_FC, ec=ENT_EC,
        lw=1.3, fs=6.4, rounded=0)
    box(ax, 78, 69, 30, 10, "Google OAuth\nsign in with Google", fc=ENT_FC, ec=ENT_EC,
        lw=1.3, fs=6.4, rounded=0)
    box(ax, 4, 3, 34, 10, "Pusher Channels\nadmin live updates", fc=ENT_FC, ec=ENT_EC,
        lw=1.3, fs=6.4, rounded=0)
    box(ax, 44, 3, 34, 10, "Cloudinary\nuploaded media and images", fc=ENT_FC, ec=ENT_EC,
        lw=1.3, fs=6.4, rounded=0)
    box(ax, 84, 3, 34, 10, "Stripe Checkout\ncard donations", fc=ENT_FC, ec=ENT_EC,
        lw=1.3, fs=6.4, rounded=0)

    # User flows
    arrow(ax, (22, 51.5), (47, 51.5), lw=1.2)
    label(ax, 34.5, 53.0, "login, sign-up,\nOTP code", fs=6.0)
    arrow(ax, (22, 42.5), (47, 42.5), lw=1.2)
    label(ax, 34.5, 44.0, "JPEG frame, photo,\nvideo, typed text", fs=6.0)
    arrow(ax, (47, 33.5), (22, 33.5), lw=1.2)
    label(ax, 34.5, 35.0, "text, confidence,\nsign media, speech", fs=6.0)

    # Admin flows
    arrow(ax, (114, 46.5), (89, 46.5), lw=1.2)
    label(ax, 101.5, 48.0, "management actions", fs=6.0)
    arrow(ax, (89, 37.0), (114, 37.0), lw=1.2)
    label(ax, 101.5, 38.5, "overview, accuracy,\nsessions, donations", fs=6.0)

    # Top services
    arrow(ax, (60, 58), (52, 69), lw=1.2)
    label(ax, 52.0, 62.5, "OTP email", fs=6.0, ha="right")
    arrow(ax, (77, 58), (92, 69), double=True, lw=1.2)
    label(ax, 87.5, 62.5, "Google login\nand profile", fs=6.0, ha="left")

    # Bottom services
    arrow(ax, (49, 27), (30, 13), double=True, lw=1.2)
    label(ax, 34.5, 23.0, "session events /\nlive admin updates", fs=6.0, ha="right")
    arrow(ax, (62, 27), (61, 13), double=True, lw=1.2)
    label(ax, 59.5, 19.5, "uploaded media /\nmedia URL", fs=6.0, ha="right")
    arrow(ax, (86, 27), (103, 13), double=True, lw=1.2)
    label(ax, 105.0, 20.0, "checkout /\npayment webhook", fs=6.0, ha="left")

    out = ROOT / "DFD" / "context_diagram.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=350)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# 3. Level 1 DFD
# --------------------------------------------------------------------------
def level1_dfd():
    W, H = 156, 115
    fig, ax = canvas(W, H)

    # Entities
    box(ax, 2, 9, 14, 86, "User\n(visitor,\nlearner,\ndonor)", fc=ENT_FC, ec=ENT_EC,
        lw=1.3, fs=6.6, rounded=0)
    box(ax, 116, 89, 32, 12, "Admin", fc=ENT_FC, ec=ENT_EC, lw=1.3, fs=7.0, rounded=0)
    box(ax, 34, 104, 42, 8, "Email and Google sign-in\n(AgentMail, Google OAuth)", fc=ENT_FC,
        ec=ENT_EC, lw=1.3, fs=6.1, rounded=0)
    box(ax, 112, 3, 40, 17, "External services\nStripe: donations\nCloudinary: media\nPusher: admin live updates",
        fc=ENT_FC, ec=ENT_EC, lw=1.3, fs=5.8, rounded=0)

    # Processes
    box(ax, 34, 84, 32, 13, "1.0\nAuthentication and OTP", fs=6.5, rounded=1.6)
    box(ax, 34, 59, 32, 19, "2.0\nSign to text\n(live, photo, video)", fs=6.5, rounded=1.6)
    box(ax, 34, 36, 32, 14, "3.0\nText to sign and speech", fs=6.5, rounded=1.6)
    box(ax, 34, 9, 32, 15, "4.0\nLearning, quiz\nand ranking", fs=6.5, rounded=1.6)
    box(ax, 111, 47, 40, 26, "5.0\nAdmin management\nand reports", fs=6.7, rounded=1.6)

    # Data stores
    store(ax, 76, 84, 27, 10, "D1  users and sessions")
    store(ax, 76, 64, 27, 13, "D2  translations and\nprediction_items")
    store(ax, 76, 39, 27, 10, "D3  sign_materials")
    store(ax, 76, 11, 27, 11, "D4  quizzes and results")
    store(ax, 111, 27, 40, 11, "D5  ai_models and\nmodel_class_accuracies")

    # --- User flows (left gap x 16..34) ---
    arrow(ax, (16, 94), (34, 94), lw=1.15)
    label(ax, 25, 95.4, "sign-up, login, OTP", fs=5.8)
    arrow(ax, (34, 89.5), (16, 89.5), lw=1.15)
    label(ax, 25, 90.9, "session, OTP result", fs=5.8)

    arrow(ax, (16, 73), (34, 73), lw=1.15)
    label(ax, 25, 74.4, "frames, photo, video", fs=5.8)
    arrow(ax, (34, 67), (16, 67), lw=1.15)
    label(ax, 25, 68.4, "text, confidence, top-3", fs=5.8)

    arrow(ax, (16, 46), (34, 46), lw=1.15)
    label(ax, 25, 47.4, "typed text", fs=5.8)
    arrow(ax, (34, 40), (16, 40), lw=1.15)
    label(ax, 25, 41.4, "sign media, speech", fs=5.8)

    arrow(ax, (16, 19), (34, 19), lw=1.15)
    label(ax, 25, 20.4, "quiz answers", fs=5.8)
    arrow(ax, (34, 13), (16, 13), lw=1.15)
    label(ax, 25, 14.4, "score, ranking", fs=5.8)

    # --- Process <-> store (gap x 66..76) ---
    arrow(ax, (66, 91), (76, 89), double=True, lw=1.15)
    label(ax, 70.8, 92.2, "user\nrecords", fs=5.8)
    arrow(ax, (66, 68), (76, 70), double=True, lw=1.15)
    label(ax, 70.8, 72.4, "history", fs=5.8)
    arrow(ax, (66, 43), (76, 44), double=True, lw=1.15)
    label(ax, 70.8, 46.0, "media\nlookup", fs=5.8)
    arrow(ax, (66, 16), (76, 16), double=True, lw=1.15)
    label(ax, 70.8, 17.6, "quiz data", fs=5.8)

    # --- P1 <-> Email/Google ---
    arrow(ax, (55, 97), (55, 104), double=True, lw=1.15)
    label(ax, 56.2, 99.4, "OTP email / Google profile", fs=5.9, ha="left")

    # --- Admin <-> P5 ---
    arrow(ax, (132, 89), (132, 73), double=True, lw=1.15)
    label(ax, 133.4, 79.5, "management actions /\noverview and reports", fs=5.8, ha="left")

    # --- P5 <-> D5 ---
    arrow(ax, (126, 47), (126, 38), double=True, lw=1.15)
    label(ax, 127.4, 42.5, "accuracy data", fs=5.9, ha="left")

    # --- P5 <-> External services ---
    poly_arrow(ax, [(151, 60), (154, 60), (154, 11.5), (152, 11.5)], double=True, lw=1.15)
    label(ax, 155.2, 35.5, "uploads, live events", fs=5.8, ha="center", rotation=90)

    out = ROOT / "DFD" / "level_1_dfd.png"
    fig.savefig(out, dpi=350)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# 4. Sequence diagram (live letter session)
# --------------------------------------------------------------------------
def sequence():
    W, H = 160, 140
    fig, ax = canvas(W, H)

    heads = [
        (2, 14, "User"),
        (20, 36, "Browser\n(translation.js)"),
        (60, 36, "Flask API\n(user/api.py)"),
        (100, 30, "LiveSession\n+ AI pipeline"),
        (134, 24, "MySQL\ndatabase"),
    ]
    top = 128
    xs = {}
    for x, w, name in heads:
        box(ax, x, top, w, 11, name, fc="#EAF2FB", ec=DARK, lw=1.2, fs=6.5,
            weight="normal", rounded=0)
        cx = x + w / 2
        xs[name] = cx
        ax.plot([cx, cx], [top, 2], color="#7F8C9A", lw=0.9, linestyle=(0, (3, 2.5)), zorder=1)

    c_user = 9
    c_browser = 38
    c_flask = 78
    c_pipe = 115
    c_mysql = 146

    def msg(y, a, b, text, ls="solid", double=False, fs=5.9, lx=None, ly=None, lha="center",
            lva="bottom", lrot=0):
        arrow(ax, (a, y), (b, y), label_text=text, ls=ls, lw=1.05, head=7.2, fs=fs,
              lx=lx, ly=ly if ly is not None else y + 1.3, lha=lha, lva=lva, lrot=lrot)

    # Start session
    msg(121, c_browser, c_flask, "POST /api/live/start {settings}")
    msg(116, c_flask, c_pipe, "create LiveSession(settings)")
    msg(111, c_pipe, c_flask, "session ready", ls=(0, (4, 2)))
    msg(106, c_flask, c_browser, "session_id, state", ls=(0, (4, 2)))

    # Loop frame (starts right of the User lifeline)
    lx, ly, lw, lh = 24, 50, 132, 52
    ax.add_patch(Rectangle((lx, ly), lw, lh, facecolor="none", edgecolor=DARK, lw=1.1, zorder=2))
    ax.add_patch(FancyBboxPatch((lx, ly + lh - 7), 54, 7, boxstyle="round,pad=0,rounding_size=0.6",
                                facecolor="#EAF2FB", edgecolor=DARK, lw=1.0, zorder=3))
    ax.text(lx + 1.6, ly + lh - 3.5, "loop   every frame (late frames are dropped)",
            ha="left", va="center", fontsize=5.9, color=DARK, fontweight="bold", zorder=5)

    msg(88, c_browser, c_flask, "POST /api/live/frame {session_id, JPEG image, seq}")
    msg(81, c_flask, c_pipe, "process_frame(image, seq)")
    # self message on pipeline
    ax.add_patch(FancyArrowPatch((c_pipe + 2, 78.5), (c_pipe + 2, 72.5), arrowstyle="-|>",
                                 mutation_scale=7, connectionstyle="arc3,rad=-1.1",
                                 color=EDGE, lw=1.05, zorder=6))
    label(ax, c_pipe + 9, 75.5, "MediaPipe landmarks -> model\nvote over window; commit letter",
          fs=5.8, ha="left", va="center")
    msg(64, c_pipe, c_flask, "text, top-3, confidence, metrics", ls=(0, (4, 2)), lx=96.5, ly=65.3)
    msg(57, c_flask, c_browser, "JSON: text, top-3, confidence, metrics", ls=(0, (4, 2)), lx=58, ly=58.3)

    # Action keys
    msg(43, c_user, c_browser, "Space / Backspace / Clear", fs=5.8)
    msg(38, c_browser, c_flask, "POST /api/live/action {session_id, action}")
    msg(33, c_flask, c_browser, "updated text", ls=(0, (4, 2)))

    # Stop and save
    msg(27, c_user, c_browser, "Stop", fs=5.8)
    msg(22, c_browser, c_flask, "POST /api/live/stop {session_id}")
    msg(17, c_flask, c_pipe, "text, notes; close session")
    msg(12, c_flask, c_mysql, "record_translation(text, confidence, prediction_items)")
    msg(7.5, c_mysql, c_flask, "translation_id", ls=(0, (4, 2)), lx=112, ly=8.8)
    msg(3.2, c_flask, c_browser, "text, notes, translation_id", ls=(0, (4, 2)), lx=58, ly=4.4)

    out = ROOT / "Sequence" / "sequence_diagram.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=350)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for fn in (architecture, context_dfd, level1_dfd, sequence):
        path = fn()
        print("wrote", path)
