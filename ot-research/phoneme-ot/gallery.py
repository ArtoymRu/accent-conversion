"""Offline page pairing the first held-out sentence in both directions."""
import base64
from html import escape
import io
import re

import soundfile as sf

from panel import C, P, read, selected, sha


def main():
    html=["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phone-conditioned edits · Listening panel</title>
<style>
body{margin:2rem auto;padding:0 3%;max-width:1000px;font:16px/1.5 system-ui;color:#173043;background:#f9f8f2}
h1,h2{font-family:Georgia,serif;font-weight:normal}h1{font-size:2.2rem}h2{margin-bottom:.3em}
main{display:grid;gap:2rem;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr))}
label{display:block;border-top:1px solid #bbcacc;font-size:.92rem;font-weight:600;margin:1em 0;padding-top:.7em}
audio{display:block;width:100%;margin-top:.4em}a{color:#006957}footer{margin:2em 0;font-size:.9em}
</style><h1>One sentence, two voices</h1>
Compare each recording with its identity resynthesis before playing the edits.
The arrows indicate intended directions. The processed recordings are synthetic.
<main>"""]
    labels={"identity":"Identity resynthesis","global_centroid":"Global centroid","global_ot":"Global entropic OT",
            "phone_centroid":"Phone centroid","phone_ot":"Phone entropic OT","phone_shrink":"Phone shrinkage"}
    files=[]
    for g,s in C["held"].items():
        r=next(r for r in selected("test") if r["speaker"]==s)
        other=next(h for h in C["held"] if h!=g)
        html.append(f'<section><h2>{s} · {g} → {other}</h2><p>{escape(r["text"])}</p>')
        clips=[("Original recording",P/"real"/(r["key"]+".flac"))]
        for a in read("audio"):
            if a["key"]!=r["key"]:
                continue
            f=P/"audio"/(a["id"]+".wav")
            assert sha(f)==a["sha256"]
            clips.append((labels[a["method"]]+" · λ = "+a["strength"],f))
        for label,f in clips:
            data=f.read_bytes()
            files.append(data)
            mime="flac" if f.suffix==".flac" else "wav"
            html.append(f'<label>{label}<audio controls preload="none" src="data:audio/{mime};base64,'
                        f'{base64.b64encode(data).decode()}"></audio></label>')
        html.append("</section>")
    html.append("""</main><footer>Noncommercial research · Zhao et al.,
<a href="https://doi.org/10.21437/Interspeech.2018-1110">L2-ARCTIC</a> via
<a href="https://huggingface.co/datasets/chikingsley/l2-arctic-manual-v5.0-16k">chikingsley</a>.
Original 16 kHz derivative and WavLM/HiFi-GAN adaptations under
<a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>.
No endorsement by the speakers is implied.</footer>
<script>document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{
if(a!==e.target)a.pause()
}),true)</script></html>""")
    path=P/"listening.html"
    path.write_text("\n".join(html))
    embedded=re.findall('base64,([^"]+)',path.read_text())
    assert len(embedded)==len(files)==24
    for b,data in zip(embedded,files,strict=True):
        assert base64.b64decode(b,validate=True)==data
        y,sr=sf.read(io.BytesIO(data))
        assert sr==16000 and y.ndim==1 and len(y)>0
    print("Verified 24 embedded files",sha(path))


if __name__=="__main__":
    main()
