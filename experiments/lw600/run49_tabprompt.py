"""Run 49, Part 1. Extract TAB's Appendix D (judge prompt) from the paper's HTML page, inside a CPU Modal container.

Run from the workspace root (with the Modal preamble):
    modal run experiments/lw600/run49_tabprompt.py
Writes (new files only, refuses to overwrite) in results/lw600/run49_judge/:
    TAB_appendixD_raw.txt, TAB_appendixD_prompt.txt, TAB_appendixD_meta.json
No API key is used.
"""
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

import modal

URL = "https://arxiv.org/html/2511.20507v1"
APP = "lw600-r49p"

app = modal.App(APP)
image = modal.Image.debian_slim(python_version="3.11").pip_install("beautifulsoup4==4.12.3")


def _norm(s):
    return re.sub(r"\s+", " ", s).strip()


def _blocks(a):  # a = the Appendix D <section>
    """Walk Appendix D in page order. Returns list of (kind, text, subsection_id)."""
    out = []
    sub = None

    def walk(el):
        nonlocal sub
        for ch in el.children:
            if not getattr(ch, "name", None):
                continue
            if ch.name == "section" and "ltx_subsection" in (ch.get("class") or []):
                sub = ch.get("id")
            if ch.name in ("h2", "h3", "h5"):
                out.append(("h", _norm(ch.get_text(" ")), sub))
            elif ch.name == "pre":
                out.append(("pre", ch.get_text().strip("\n"), sub))
            elif ch.name == "li":
                tag = ch.find("span", class_="ltx_tag_item")
                tagtxt = _norm(tag.get_text()) if tag else ""
                body = _norm(ch.get_text(" ").replace(tagtxt, "", 1)) if tag else _norm(ch.get_text(" "))
                out.append(("li", (tagtxt + " " + body).strip(), sub))
            elif ch.name == "p":
                out.append(("p", _norm(ch.get_text("")), sub))
            else:
                walk(ch)

    walk(a)
    return out


@app.function(image=image, cpu=0.25, timeout=120)
def extract():
    from bs4 import BeautifulSoup

    req = urllib.request.Request(URL, headers={"User-Agent": "lw600-r49p/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        html = r.read().decode("utf-8")
    soup = BeautifulSoup(html, "html.parser")
    a = soup.find("section", id="A4")
    if a is None or "Appendix D" not in a.find("h2").get_text(" "):
        raise RuntimeError("Appendix D section (id A4) not found")
    blocks = _blocks(a)

    raw_lines = [t for _, t, _ in blocks]
    raw = "\n".join(raw_lines) + "\n"

    # prompt = headings and content of D.1..D.4 (everything from the first subsection on); the appendix title and
    # its intro paragraph (about APROCSA) are not part of the prompt as the paper presents it.
    pl = []
    for kind, t, sub in blocks:
        if sub is None:
            continue
        pl.append((kind, t))
    # blank line before each heading, and before each 'Example:' / feature-name block is not added: join as printed
    lines = []
    for kind, t in pl:
        if kind == "h" and lines:
            lines.append("")
        lines.append(t)
    prompt = "\n".join(lines) + "\n"

    return {
        "url": URL,
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "html_bytes": len(html),
        "raw": raw,
        "prompt": prompt,
        "n_blocks": len(blocks),
    }


FEATURES = ["Anomia", "Abandoned utterances", "Empty speech", "Semantic paraphasias", "Phonemic paraphasias",
            "Neologisms", "Jargon", "Perseverations", "Stereotypies and automatisms",
            "Short and simplified utterances", "Omission of bound morphemes", "Omission of function words",
            "Paragrammatism", "False starts", "Retracing", "Conduite d’approche", "Meaning unclear",
            "Off-topic", "Overall communication impairment"]


@app.local_entrypoint()
def main():
    here = Path(__file__).resolve().parent
    outdir = here.parents[1] / "results" / "lw600" / "run49_judge"
    paths = {k: outdir / f"TAB_appendixD_{k}" for k in ("raw.txt", "prompt.txt", "meta.json")}
    for p in paths.values():
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    res = extract.remote()
    raw, prompt = res["raw"], res["prompt"]
    checks = {
        "features_in_prompt": {f: (f + '": ') in prompt or (f + ":") in prompt for f in FEATURES},
        "example_1": "Example 1:" in prompt,
        "example_2": "Example 2:" in prompt,
        "json_01_wording": "either 0 or 1" in prompt,
        "sections": [h for h in ("D.1", "D.2", "D.3", "D.4") if h in prompt],
    }
    paths["raw.txt"].write_text(raw, encoding="utf-8")
    paths["prompt.txt"].write_text(prompt, encoding="utf-8")
    meta = {
        "url": res["url"],
        "fetched_utc": res["fetched_utc"],
        "html_bytes": res["html_bytes"],
        "sha256_raw": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "sha256_prompt": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "chars_raw": len(raw),
        "chars_prompt": len(prompt),
        "checks": checks,
        "method": ("HTML parsed with BeautifulSoup. Appendix D is <section id='A4' class='ltx_appendix'> with four "
                   "<section class='ltx_subsection'> children (D.1 to D.4). Raw file = every heading (h2/h3/h5), "
                   "paragraph (<p>), <pre> block and list item in that section in page order, one per line, "
                   "whitespace inside a block collapsed to single spaces, curly quotes kept. Prompt file = the same "
                   "blocks from the first subsection heading (D.1) to the end, with a blank line before each "
                   "heading; the appendix title and its intro paragraph (about APROCSA) are left out. The paper "
                   "shows no placeholder for the text to be judged; D.3 uses the label 'Transcript Passage:'."),
    }
    paths["meta.json"].write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("sha256_prompt", "chars_prompt", "chars_raw")}, indent=1))
    print(json.dumps(checks, ensure_ascii=False, indent=1))
