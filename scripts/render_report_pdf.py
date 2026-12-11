#!/usr/bin/env python3
"""Render Ozkan_2026_BILGE_Clinical_Evaluation_Technical_Report.md into a publication-grade A4 academic PDF via pandoc + headless Chromium."""
import base64
import http.server
import re
import socketserver
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path("/Users/goktugozkan/.gemini/antigravity/scratch/bilge-clinical-eval")
REPORT_DIR = ROOT / "report"
MD_PATH = REPORT_DIR / "Ozkan_2026_BILGE_Clinical_Evaluation_Technical_Report.md"
HTML_PATH = Path("/tmp/bilge_report_build/index.html")
PDF_PATH = REPORT_DIR / "Ozkan_2026_BILGE_Clinical_Evaluation_Technical_Report.pdf"

CSS = """
@page {
  size: A4 portrait;
  margin: 12mm 13mm 13mm 13mm;
  @top-left {
    content: "Özkan (2026) · Independent Clinical Evaluation of Turkey's BİLGE LLM Family";
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.2pt;
    color: #5a6675;
    border-bottom: 0.5pt solid #d8dee6;
    padding-bottom: 2.5pt;
    width: 100%;
  }
  @bottom-left {
    content: "Built with Bilge (https://bilge.gov.tr/license) · Technical Report · Dec 11, 2026";
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.2pt;
    color: #5a6675;
  }
  @bottom-right {
    content: "Page " counter(page) " of " counter(pages);
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.2pt;
    color: #5a6675;
  }
}
@page :first {
  @top-left { content: none; border-bottom: none; }
}
* { box-sizing: border-box; hyphens: none; }
body {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 8.8pt;
  line-height: 1.36;
  color: #18202a;
  margin: 0;
  padding: 0;
}
h1 {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 14.5pt;
  line-height: 1.2;
  color: #0f2942;
  margin: 0 0 6pt 0;
  padding-bottom: 5pt;
  border-bottom: 2pt solid #0f2942;
  letter-spacing: -0.2pt;
}
h2 {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 10.5pt;
  color: #0f2942;
  margin: 9pt 0 4pt 0;
  padding-bottom: 2pt;
  border-bottom: 0.75pt solid #cfd8e3;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 9.2pt;
  color: #1e3a5f;
  margin: 7pt 0 3pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
p { margin: 0 0 4.8pt 0; text-align: justify; hyphens: none; }
ul, ol { margin: 2pt 0 5pt 0; padding-left: 15pt; }
li { margin-bottom: 2.5pt; text-align: justify; hyphens: none; }
a { color: #164e87; text-decoration: none; word-break: normal; overflow-wrap: break-word; }
code {
  font-family: Menlo, Consolas, monospace;
  font-size: 7.8pt;
  background: #f1f5f9;
  padding: 0.4pt 2pt;
  border-radius: 2pt;
  color: #0f2942;
}
blockquote {
  margin: 5pt 0 6pt 0;
  padding: 5pt 9pt;
  background: #f4f7fb;
  border-left: 2.5pt solid #164e87;
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 8pt;
  line-height: 1.34;
  color: #263445;
  break-inside: avoid;
}
blockquote p { text-align: left; margin-bottom: 2pt; }
blockquote p:last-child { margin-bottom: 0; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 5pt 0 7pt 0;
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 7.2pt;
  line-height: 1.24;
  break-inside: avoid;
  page-break-inside: avoid;
}
thead th {
  border-top: 1.2pt solid #0f2942;
  border-bottom: 0.8pt solid #0f2942;
  padding: 3.5pt 3.5pt;
  text-align: left;
  font-weight: 700;
  color: #0f2942;
  background: #f8fafc;
}
tbody td {
  padding: 3pt 3.5pt;
  border-bottom: 0.4pt solid #e2e8f0;
  vertical-align: top;
}
tbody tr:last-child td { border-bottom: 1.2pt solid #0f2942; }
tbody tr:nth-child(even) { background: #fbfcfe; }
figure, p:has(img) {
  margin: 5pt 0 7pt 0;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}
img {
  max-width: 92%;
  max-height: 175pt;
  height: auto;
  border: 0.5pt solid #dce3ec;
  border-radius: 2pt;
  display: block;
  margin: 0 auto 2.5pt auto;
}
figcaption {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 7.6pt;
  color: #475569;
  text-align: left;
  margin-top: 2pt;
  line-height: 1.28;
}
hr { border: none; border-top: 0.75pt solid #d8dee6; margin: 6pt 0; }
h2#references ~ p, h2#references ~ ol li {
  font-size: 7.7pt;
  line-height: 1.3;
  text-align: left;
  margin-bottom: 2.5pt;
}
"""


def inline_images(html: str, base_dir: Path) -> str:
    def repl(m):
        src = m.group(1)
        p = (base_dir / src).resolve()
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            return f'src="data:{mime};base64,{b64}"'
        return m.group(0)
    return re.sub(r'src="([^"]+)"', repl, html)


def main():
    assert MD_PATH.is_file(), f"Missing {MD_PATH}"
    body_html = subprocess.check_output(
        ["/opt/homebrew/bin/pandoc", "--from=gfm", "--to=html5", str(MD_PATH)],
        text=True,
    )
    body_html = inline_images(body_html, MD_PATH.parent)

    full_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Launch-Day Independent Clinical Evaluation of Turkey's BİLGE LLM Family</title>
<style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(full_html, encoding="utf-8")

    # Serve HTML via ephemeral localhost port so Chromium prints cleanly without file:// quirks
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(HTML_PATH.parent), **kwargs)
        def log_message(self, fmt, *args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/index.html"
        subprocess.run(["agent-browser", "--cdp", "http://127.0.0.1:9223", "open", url], check=True)
        time.sleep(1.5)
        subprocess.run(["agent-browser", "--cdp", "http://127.0.0.1:9223", "pdf", str(PDF_PATH)], check=True)
    finally:
        httpd.server_close()

    print("PDF_RENDERED:", PDF_PATH, "bytes=", PDF_PATH.stat().st_size)


if __name__ == "__main__":
    main()
