# Fonts

Two families, subset to Latin and general punctuation and converted to WOFF2, so the page
looks like itself with no network — the same reason the icons are in-tree.

| file | family | weight | upstream |
| --- | --- | --- | --- |
| `manrope-{400,500,600,700}.woff2` | Manrope | 400–700 | https://github.com/googlefonts/manrope |
| `jetbrains-mono-{400,500}.woff2` | JetBrains Mono | 400, 500 | https://github.com/JetBrains/JetBrainsMono |

Both are under the SIL Open Font License 1.1. **`OFL.txt` must sit next to these files** — an
OFL distribution carries the licence text, and it is not something to reproduce from memory.
Copy it from either upstream repository (both ship the same text).

To rebuild the subsets:

```
pyftsubset Manrope-400.ttf --flavor=woff2 --no-hinting --desubroutinize \
  --layout-features=kern,liga,calt,tnum \
  --unicodes="U+0020-007E,U+00A0-00FF,U+0131,U+0152-0153,U+02C6,U+02DA,U+02DC,\
U+2000-206F,U+20AC,U+2122,U+2190-2193,U+2212,U+25A0-25FF" \
  --output-file=manrope-400.woff2
```

Manrope is the interface; JetBrains Mono is for anything read as a number, so a column of
them stays aligned. The pairing is the one the mockups in `models/mockup/v4` were reviewed at.
