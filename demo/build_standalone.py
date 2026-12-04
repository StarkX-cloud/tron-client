"""Wrap the artifact-shaped playground page (no <html>/<head>/<body>, as the
artifact publisher expects) into a standalone HTML file that opens directly
in any browser or can be attached and sent.

    python demo/build_standalone.py <artifact-source.html>
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text(encoding="utf-8")
head, body = src.split('<div class="wrap">', 1)
out = (
    '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
    + head + '</head>\n<body>\n<div class="wrap">' + body + '\n</body>\n</html>\n'
)
dest = Path(__file__).with_name("tron-playground.html")
dest.write_text(out, encoding="utf-8")
print(f"wrote {dest} ({len(out)} bytes)")
