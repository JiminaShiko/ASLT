"""Inline, table-based presentation for Signrest's transactional emails."""

from html import escape


PALETTES = {
    "sage": ("#e2ecc8", "#69814b", "#2a482f"),
    "honey": ("#faeac1", "#a4773d", "#523a20"),
    "peach": ("#f5dfcc", "#a86f55", "#533825"),
}


def mail_text(value: str) -> str:
    """Keep line breaks while escaping user-supplied plain text for HTML."""
    return "<br>".join(escape(line) for line in value.splitlines())


def render_woodland_email(
    title: str,
    section: str,
    body_html: str,
    *,
    footer: str = "",
    action: tuple[str, str] | None = None,
    tone: str = "sage",
) -> str:
    """Wrap an already-escaped HTML fragment in the shared email layout."""
    accent, edge, accent_ink = PALETTES[tone]
    heading = escape(title)
    button_html = ""
    if action:
        label, href = action
        button_html = f"""
          <table role="presentation" cellspacing="0" cellpadding="0" style="margin-top:20px">
            <tr><td bgcolor="{accent}" style="border:1px solid {edge};border-bottom:3px solid {edge};border-radius:10px">
              <a href="{escape(href, quote=True)}" style="display:inline-block;padding:10px 16px;color:{accent_ink};font-weight:bold;text-decoration:none">{escape(label)}</a>
            </td></tr>
          </table>"""
    footer_html = ""
    if footer:
        footer_html = f"""
        <tr><td style="padding:14px 22px;border-top:1px solid #e4dac0;background:#fbf1d9;color:#534c38;font-size:13px;line-height:1.55">{escape(footer)}</td></tr>"""

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{heading} | Signrest</title>
</head>
<body style="margin:0;padding:0;background:#edf1e3;color:#293d2c;font-family:Nunito,'Trebuchet MS',Arial,sans-serif">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" bgcolor="#edf1e3">
    <tr><td align="center" style="padding:24px 12px">
      <table role="presentation" width="100%" cellspacing="0" cellpadding="0" bgcolor="#fff9e9"
             style="max-width:560px;border:1px solid #bcad80;border-bottom:4px solid #a99463;border-radius:20px;overflow:hidden;text-align:left">
        <tr><td bgcolor="{accent}" style="padding:20px 22px;border-bottom:1px solid {edge};color:{accent_ink}">
          <p style="margin:0 0 10px;font-size:22px;font-weight:900;letter-spacing:-.5px">Signrest</p>
          <p style="margin:0 0 5px;font-size:12px;font-weight:bold;letter-spacing:1px;text-transform:uppercase">{escape(section)}</p>
          <h1 style="margin:0;font-size:26px;font-weight:900;line-height:1.2">{heading}</h1>
        </td></tr>
        <tr><td style="padding:21px 22px;color:#293d2c;font-size:16px;line-height:1.55;overflow-wrap:anywhere">
          {body_html}
          {button_html}
        </td></tr>
        {footer_html}
      </table>
    </td></tr>
  </table>
</body>
</html>"""
