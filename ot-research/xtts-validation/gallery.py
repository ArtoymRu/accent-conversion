"""Export only text 0 in both directions to a local, self-contained listening page."""
from base64 import b64encode
from html import escape

from common import C, P, directions, read
from fetch import digest


def main():
    head = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>XTTS · Matched examples</title>
<style>
body{font:17px/1.5 system-ui;background:#f6f5ef;color:#152d36;margin:3rem auto;padding:0 4%;max-width:960px}
h1{font:2.3em Georgia}h2{font:1.5em Georgia}main{display:grid;gap:2rem;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr))}
label{display:block;font-size:.9em;font-weight:600;margin:14px 0;border-top:1px solid #bfcdc8;padding-top:9px}
audio{display:block;width:100%;margin-top:5px}a{color:#086058}footer{font-size:.85em;margin-top:2em}
</style><h1>XTTS · Matched examples</h1>
Synthetic English speech for noncommercial research. Each column holds the text,
reference and GPT output fixed. The direction labels describe intended edits.
"""
    html = [head, f'<h2>“{escape(C["texts"][0])}”</h2><main>']
    for src, tgt, sp in directions():
        html.append(f"<section><h2>{sp} · {src} → {tgt}</h2>")
        for row in read("audio.csv"):
            if row["speaker"] != sp or int(row["text_id"]) != 0:
                continue
            wav = P/"audio"/(row["id"]+".wav")
            assert digest(wav) == row["wav_sha256"]
            audio = b64encode(wav.read_bytes()).decode()
            label = {"identity":"Identity", "centroid":"Centroid", "gaussian":"Gaussian OT",
                     "entropic":"Barycentric OT", "shrinkage":"Isotropic shrinkage"}[row["method"]]
            html.append(f'<label>{label} · λ = {row["strength"]}<audio controls preload="none" '
                        f'src="data:audio/wav;base64,{audio}"></audio></label>')
        html.append("</section>")
    html.append("""</main><footer>Generated using Coqui XTTS-v2.
<a href="https://coqui.ai/cpml.txt">Coqui Public Model License 1.0.0</a>
(<a href="https://huggingface.co/coqui/XTTS-v2/blob/6c2b0d75eae4b7047358e3b6bd9325f857d43f77/LICENSE.txt">archived terms</a>).
Adapted from Zhao et al., <a href="https://doi.org/10.21437/Interspeech.2018-1110">L2-ARCTIC</a>,
via <a href="https://huggingface.co/datasets/chikingsley/l2-arctic-manual-v5.0-16k">chikingsley</a>,
<a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>.
Synthetic examples do not represent statements by the speakers.</footer>
<script>document.addEventListener('play', e => document.querySelectorAll('audio').forEach(a => {
if(a !== e.target) a.pause()
}), true)</script></html>""")
    page = "\n".join(html)
    assert page.count("<audio ") == 18
    (P/"gallery.html").write_text(page)


if __name__ == "__main__":
    main()
