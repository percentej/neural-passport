#!/bin/zsh
# Build paper/preprint.html (self-contained) and paper/preprint.pdf (via headless Chrome). Needs pandoc.
cd "$(dirname "$0")"
pandoc preprint.md -s --mathml --embed-resources -c style.css -o preprint.html
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf=preprint.pdf "file://$PWD/preprint.html" 2>/dev/null
ls -la preprint.html preprint.pdf
