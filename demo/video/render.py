"""Render the TRON demos to MP4, frame by frame.

Not a screen recording: a headless Chrome page runs on a fake clock, and
every frame the clock moves exactly 1/FPS of a second (Playwright's clock
drives timers, requestAnimationFrame and performance.now; CSS animations
and transitions are paused and stepped to the same time). Every frame is
rendered completely however slow the machine is, then encoded with ffmpeg
(H.264, yuv420p, faststart: what LinkedIn, iPhones and browsers play).

The demo pages are not modified. This script lays a "video layout" over
them (hides the page chrome, keeps the stage, caption and progress) and
adds a title card and a closing card (demo/video/card.html).

Needs: pip install playwright imageio-ffmpeg, and Google Chrome installed.

    python demo/video/render.py --kind demo  --page demo/tron-playground.html --out demo/video/tron-demo-4x5.mp4
    python demo/video/render.py --kind setup --page demo/tron-setup.html      --out demo/video/tron-setup-4x5.mp4
    add --format 16x9 for a 1920x1080 landscape version.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
FPS = 30

FORMATS = {
    # CSS viewport, device scale factor -> 1080x1350 / 1920x1080 pixels
    "4x5": ((540, 675), 2),
    "16x9": ((1280, 720), 1.5),
}

# How long each part runs, in seconds.
TIMING = {
    "demo": {"intro": 3.2, "main": 61.0 + 3.0, "outro": 5.0},   # story scenes total 61s
    "setup": {"intro": 3.4, "main": 65.5 + 0.3, "outro": 5.0},  # 7 scenes, 65.5s
}

# Video layout laid over each page. Pages are left untouched on disk.
LAYOUT_CSS = {
    "demo": """
      html,body{overflow:hidden!important}
      .plug,.hint,footer,.modes,#spSkip,#spPlay,#controls,#stRawBox{display:none!important}
      .wrap{padding-block:22px 18px!important;gap:14px!important}
      .storybar{min-height:0}
      .stats{grid-template-columns:repeat(3,minmax(0,1fr))!important;gap:8px!important}
      .stat{padding:10px 12px!important}
      .stat .v{font-size:1.3rem!important}
      .stat .k{font-size:.68rem!important}
      .top::after{content:"Live simulation";font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:#8a95b6}
    """,
    "setup": """
      html,body{overflow:hidden!important}
      .manual,footer,.fb-note,.top .ghost,#play,.count,.ncaps{display:none!important}
      .wrap{padding-block:22px 18px!important;gap:14px!important}
      .storybar{min-height:0}
      .top::after{content:"Pilot setup";font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:#8a95b6}
    """,
}
LAYOUT_CSS_BY_FORMAT = {
    ("setup", "4x5"): ".stage{height:446px!important}",
    ("setup", "16x9"): ".wrap{max-width:1020px!important}.stage{aspect-ratio:auto!important;height:500px!important;min-height:0!important}",
    ("demo", "16x9"): ".wrap{max-width:1000px!important}.stats{grid-template-columns:repeat(5,minmax(0,1fr))!important}",
}

# Fade from black at the start of a part and to black at its end.
FADE_JS = """
(dur) => {
  const s = document.createElement('style');
  s.textContent = `#vfade{position:fixed;inset:0;background:#090d1a;z-index:99999;pointer-events:none;
    animation:vin .5s ease-out forwards, vout .5s ease-in ${dur - 0.5}s forwards}
    @keyframes vin{from{opacity:1}to{opacity:0}} @keyframes vout{from{opacity:0}to{opacity:1}}`;
  document.head.appendChild(s);
  const d = document.createElement('div'); d.id = 'vfade'; document.body.appendChild(d);
}
"""

# Step every CSS animation/transition to the video clock. An animation first
# seen at time t starts at t.
SYNC_JS = """
(t) => {
  if (!window.__vstart) window.__vstart = new WeakMap();
  for (const a of document.getAnimations()) {
    if (!window.__vstart.has(a)) { window.__vstart.set(a, t); a.pause(); }
    a.currentTime = (t - window.__vstart.get(a)) * 1000;
  }
}
"""


# The videos are for marketing: they show the install step without the
# source repository's address (the closing card says screens are simplified).
SCRUB = [
    ('"tron-client[worker] @ git+https://github.com/StarkX-cloud/tron-client"', '"tron-client[worker]"'),
    ("git+https://github.com/StarkX-cloud/tron-client", "tron-client"),
]


def wrap_artifact_source(src: Path, out: Path) -> Path:
    """A page in artifact shape (no <html>/<head>) becomes a full document,
    always written as a fresh copy with SCRUB applied."""
    text = src.read_text(encoding="utf-8")
    for old, new in SCRUB:
        text = text.replace(old, new)
    if "github.com/StarkX-cloud" in text:
        sys.exit(f"{src} still mentions the GitHub repository after scrubbing")
    if text.lstrip().lower().startswith("<!doctype"):
        out.write_text(text, encoding="utf-8")
        return out
    marker = '<div class="wrap'
    head, body = text.split(marker, 1)
    out.write_text('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                   '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
                   + head + '</head>\n<body>\n' + marker + body + '\n</body>\n</html>\n', encoding="utf-8")
    return out


def render_part(browser, url, seconds, viewport, dpr, css, emit, label):
    ctx = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]},
                              device_scale_factor=dpr, reduced_motion="no-preference")
    page = ctx.new_page()
    page.clock.install(time=0)
    # An installed fake clock still flows in real time; pause it so time
    # moves only when run_for steps it (otherwise every slow frame adds
    # real seconds to the page's clock and the story races ahead).
    page.clock.pause_at(1000)
    # And make sure performance.now(), which the pages time themselves
    # with, follows that same paused clock.
    page.add_init_script("(() => { const t0 = Date.now(); performance.now = () => Date.now() - t0; })()")
    # Web fonts come from Google Fonts; on a slow link "load" can take a
    # while. Wait for the document, then give the fonts a generous window.
    page.goto(url, wait_until="domcontentloaded", timeout=120_000)
    page.wait_for_load_state("load", timeout=120_000)
    page.evaluate("document.fonts.ready.then(() => true)")
    if css:
        page.add_style_tag(content=css)
    page.evaluate(FADE_JS, seconds)
    frames = int(round(seconds * FPS))
    t0 = time.time()
    clock_ms = 0
    for i in range(frames):
        t = i / FPS
        target_ms = round(i * 1000 / FPS)  # whole milliseconds, no drift
        if target_ms > clock_ms:
            page.clock.run_for(target_ms - clock_ms)
            clock_ms = target_ms
        page.evaluate(SYNC_JS, t)
        emit(page.screenshot(type="jpeg", quality=93))
        if i % (FPS * 5) == 0:
            print(f"  {label}: {t:5.1f}s / {seconds:.1f}s  ({time.time() - t0:.0f}s elapsed)", flush=True)
    ctx.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["demo", "setup"], required=True)
    ap.add_argument("--page", required=True, help="the built page (or its artifact-shaped source)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", choices=list(FORMATS), default="4x5")
    ap.add_argument("--seconds", type=float, help="override the main part's length (for quick checks)")
    args = ap.parse_args(argv)

    viewport, dpr = FORMATS[args.format]
    page_path = wrap_artifact_source(Path(args.page).resolve(), HERE / f"_{args.kind}_page.html")
    timing = dict(TIMING[args.kind])
    if args.seconds:
        timing["main"] = args.seconds
    css = LAYOUT_CSS[args.kind] + LAYOUT_CSS_BY_FORMAT.get((args.kind, args.format), "")
    card = (HERE / "card.html").resolve().as_uri()

    out = Path(args.out).resolve()
    ffmpeg = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
         "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)

    def emit(jpeg: bytes):
        ffmpeg.stdin.write(jpeg)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        render_part(browser, f"{card}?kind={args.kind}&card=intro", timing["intro"], viewport, dpr, "", emit, "intro")
        render_part(browser, page_path.as_uri(), timing["main"], viewport, dpr, css, emit, args.kind)
        render_part(browser, f"{card}?kind={args.kind}&card=outro", timing["outro"], viewport, dpr, "", emit, "outro")
        browser.close()

    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
