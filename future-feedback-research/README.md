# Can later feedback predict earlier accuracy?

[Results](RESULTS.md) · [Prospective plan](PREREGISTRATION.md) · [Evidence and source limitations](LITERATURE_REVIEW.md)

Run inside this directory in a Python 3.12 virtual environment on Linux.
Keep assertions enabled.

```sh
python -m pip install -r requirements.txt
python -B -m unittest
OPENBLAS_NUM_THREADS=1 python -B analyze.py
```

Analysis checks all model rows, regenerates deterministic synthetic data
and both figures, and prints the estimates. simulation.csv has integer
guesses, with true=1 for feedback. Shuffling the leaked guesses against
fixed targets implements the shuffled-target check in inverse order.

## Independent collection

Use a clean output directory with copies of collect.py and analyze.py,
without design.json or raw.jsonl. Download the frozen ONNX export once.

```sh
base=https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681
curl -fL "$base/tokenizer.json" -o /tmp/tokenizer.json
curl -fL "$base/onnx/model_quantized.onnx" -o /tmp/model_quantized.onnx
sha256sum -c <<'HASH'
0fab87142e3eb1fcacb881f8282e7473e62ad66920c347b81f088da6fda2da37  /tmp/model_quantized.onnx
7d27c493c729a66ecefc837280b05d948b1ed50d130eebdbf911b1b36cf38ed7  /tmp/tokenizer.json
HASH
python collect.py bench
python collect.py run
python -B analyze.py
```

Stop on checksum failure. Original download used main with these hashes.
design.json stores seconds per pair and locked N. Each initial call uses
empty KV tensors. The second recomputes the entire prompt with the
selected digit and new user message. No updates or shared conversation.
Digit softmax conditions on the ten allowed next tokens. It discards
probability of other continuations.

Every three LF-terminated raw.jsonl lines form one actual trial:

1. Zero-based ID, digit probabilities in order, argmax, monotonic ns.
2. SHA-256 of exact first line including LF, monotonic ns.
3. Target, feedback flag, time after assignment, SHA-256 of final-position
   follow-up logits, completion time.

Each line is flushed and fsynced. Separate OS CSPRNG draws via secrets
are independent of deterministic inference and simulations, sharing an OS
entropy service. New draws cannot be replayed. Local hashes and clocks
detect many accidental errors but cannot prove chronology against an
operator rewriting the log. No external timestamp or public registration.
