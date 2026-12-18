"""Record the machine constraints and digests of the inspected implementation."""
import importlib.metadata as md
import platform
from pathlib import Path
import shutil

from fetch import digest

print("Python", platform.python_version(), platform.machine(), platform.system())
for name in ("torch", "torchaudio", "coqui-tts", "transformers", "speechbrain",
             "numpy", "scipy", "onnxruntime", "pyarrow", "jiwer", "soundfile"):
    print(name, md.version(name))
for file in ("cpu.max", "memory.max"):
    p = Path("/sys/fs/cgroup") / file
    if p.is_file():
        print(file, p.read_text().strip())
print("nvidia-smi", shutil.which("nvidia-smi"))
for rel in ("tts/models/xtts.py", "tts/layers/xtts/gpt.py", "tts/layers/xtts/perceiver_encoder.py",
            "tts/layers/xtts/hifigan_decoder.py", "vocoder/models/hifigan_generator.py",
            "encoder/models/resnet.py"):
    p = md.distribution("coqui-tts").locate_file("TTS/" + rel)
    print(digest(p), rel)
