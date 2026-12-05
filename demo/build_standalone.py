"""Wrap the artifact-shaped playground page (no <html>/<head>/<body>, as the
artifact publisher expects) into a standalone HTML file that opens directly
in any browser, and the same page as docs/index.html for GitHub Pages.

    python demo/build_standalone.py <artifact-source.html>
    python demo/build_standalone.py <artifact-source.html> <demo-name> <docs-subdir>

The second form writes demo/<demo-name>.html and docs/<docs-subdir>/index.html
(used for the setup walkthrough: tron-setup / setup).
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text(encoding="utf-8")
marker = '<div class="wrap'
head, body = src.split(marker, 1)
out = (
    '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
    + head + '</head>\n<body>\n' + marker + body + '\n</body>\n</html>\n'
)
repo = Path(__file__).resolve().parent.parent
if len(sys.argv) >= 4:
    dests = (repo / "demo" / f"{sys.argv[2]}.html", repo / "docs" / sys.argv[3] / "index.html")
else:
    dests = (repo / "demo" / "tron-playground.html", repo / "docs" / "index.html")
for dest in dests:
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(out, encoding="utf-8")
    print(f"wrote {dest} ({len(out)} bytes)")
