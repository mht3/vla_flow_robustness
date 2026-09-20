"""The viewer's palette, title and HTML fragments; nothing else defines a colour."""

from __future__ import annotations

ACCENT = "#2b6cb0"
DANGER = "#a33"
MUTED = "#8a8f98"
INK = "#1a1d21"
OK = "#2f855a"

ACCENT_RGB = (43, 108, 176)
DANGER_RGB = (170, 51, 51)

PRODUCT = "vla-flow-robustness"
TITLE = "input perturbation"
BADGE = "IMAGE / CAMERA / SCENE PERTURBATION"
BLURB = "How image, camera and scene perturbations move pi0.5's action distribution."


def apply(server) -> None:
    """Theme a server. Call once, before any GUI element is added."""
    server.gui.configure_theme(
        titlebar_content={"buttons": ({"text": BADGE, "icon": None, "href": None},), "image": None},
        control_width="large", dark_mode=False, show_logo=False, show_share_button=False, brand_color=ACCENT_RGB,
    )


def heading(text: str) -> str:
    return (f"<div style='font-size:0.72rem;font-weight:700;letter-spacing:0.08em;color:{ACCENT};"
            f"text-transform:uppercase'>{text}</div>")


def banner(text: str, *, tone: str = "danger") -> str:
    colour = {"danger": DANGER, "ok": OK, "muted": MUTED, "accent": ACCENT}[tone]
    return (f"<div style='border-left:3px solid {colour};padding:4px 8px;font-size:0.75rem;font-weight:600;"
            f"color:{colour}'>{text}</div>")


def note(text: str) -> str:
    return f"<div style='font-size:0.68rem;color:{MUTED};font-style:italic'>{text}</div>"


def kv(rows: list[tuple[str, str]]) -> str:
    """A key/value table. Fixed layout at 100% width keeps long values inside the dock instead of off-screen."""
    cells = "".join(
        f"<tr><td style='color:{MUTED};padding-right:10px;vertical-align:top;overflow-wrap:anywhere'>{k}</td>"
        f"<td style='font-family:ui-monospace,monospace;color:{INK};overflow-wrap:anywhere'>{v}</td></tr>"
        for k, v in rows
    )
    return ("<table style='font-size:0.72rem;border-collapse:collapse;width:100%;table-layout:fixed'>"
            f"<colgroup><col style='width:42%'><col style='width:58%'></colgroup>{cells}</table>")
