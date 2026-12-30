import re
import sys
from pathlib import Path

import streamlit

TITLE = "WR Scouting: find your next WR1"
DESCRIPTION = "Enter a college receiver and see which NFL player his profile matches."

url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501").rstrip("/")
index = Path(streamlit.__file__).parent / "static" / "index.html"
image = f"{url}/app/static/og.png"
tags = f"""<!-- meta -->
<meta name="description" content="{DESCRIPTION}">
<meta property="og:type" content="website">
<meta property="og:url" content="{url}">
<meta property="og:title" content="{TITLE}">
<meta property="og:description" content="{DESCRIPTION}">
<meta property="og:image" content="{image}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{TITLE}">
<meta name="twitter:description" content="{DESCRIPTION}">
<meta name="twitter:image" content="{image}">
<!-- /meta -->"""

html = re.sub(r"<!-- meta -->.*?<!-- /meta -->", "", index.read_text(), flags=re.S)
html = re.sub(r"<title>.*?</title>", f"<title>{TITLE}</title>", html)
index.write_text(html.replace("</head>", tags + "</head>"))
print(f"Added meta tags for {url}")
