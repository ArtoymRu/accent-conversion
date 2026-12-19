# What SPARC takes as input

We ran the English model from [Berkeley Speech Group](https://github.com/Berkeley-Speech-Group/Speech-Articulatory-Coding/tree/d59139be64cdbd5a6cb76c73fda00af0d0e97e59) on CPU. All details below refer to that revision and [model_english_1500k.yaml](https://huggingface.co/cheoljun95/Speech-Articulatory-Coding/blob/2e6a07d4b35022d4366a2896a6293fe16aaed78a/model_english_1500k.yaml). The paper is [Cho et al., Coding Speech through Vocal Tract Kinematics](https://arxiv.org/abs/2406.12998). We did not need the ARTI-6 fallback.

## Encoding

* In `sparc/speech.py`, the single 16 kHz mono excerpt is standardized by subtracting its own mean and dividing by its population standard deviation. Its absolute recording gain is lost. An existing SpeechWave passes between submodules without further waveform scaling.
* In `inversion.py`, frozen WavLM Large returns hidden_states[9]. A fifth-order 10 Hz Butterworth filter runs forward and backward over each feature dimension. A fixed affine layer maps 1,024 channels to 12. Both ends of the utterance affect extraction. There is no streaming claim. No extra zero padding is enabled. With N input samples the 400-sample receptive field and 320-sample step give 1 + floor((N − 400)/320) frames.
* Every 20 ms, the six X/Y pairs in upstream README order are tongue dorsum, tongue blade, tongue tip, lower incisor, upper lip and lower lip. X is horizontal and Y is vertical in the midsagittal plane. The regression used a single talker’s MNGU0 electromagnetic articulography (EMA), downsampled from 200 Hz and standardized within utterance per the paper. The predictions are in that template space. They are estimates from contextual audio features, with no measurements of these speakers, no calibration in millimeters and no guarantee of anatomical independence.
* In `src_extractor.py`, full torchcrepe with Viterbi decoding uses 50–550 Hz and a 5 ms hop. Groups of four pitch estimates and four periodicities are averaged separately. The periodicity threshold is zero and loudness-based gating is off. Periodicity weights the speaker summary and pitch statistics. There is no separate decoder voicing mask. Low-confidence frames still supply a pitch number. Loudness is a mean absolute amplitude, computed by a 320-sample box filter on the rectified standardized wave with stride 320 and 160 samples of zero padding at each end.
* In `spk_encoder.py`, the periodicity-weighted average of WavLM hidden_states[0] over the common frames is mapped by Linear(1024,1024), GELU, dropout with probability zero, and Linear(1024,64). The utterance vector is used directly. There is no unit normalization or substitution of the verifier’s enrollment vector. Pitch and loudness estimates can have extra terminal frames. We crop to the shortest dynamic length exactly as `_match_and_cat` does. See [raw lengths](tables/encoding.csv).

## Decoding and controls

`SPARC.decode` concatenates 12 estimated coordinates, pitch in Hz and loudness in that order. A forward hook checks the complete float32 tensor [1,14,T] and speaker [1,64] against the intended arrays. A second hook checks (Hz − 50) × 0.01 immediately before the first convolution. We bypass `convert`, whose pitch transformation would confound the swaps. The pitch statistics and periodicity never enter the generator directly.

The conditional HiFi-GAN generator in `generator.py` and `block.py` starts at 512 channels with a seven-tap convolution. Four transposed convolutions use strides 8, 5, 4 and 2 and kernels 16, 10, 8 and 4. Each stage averages three residual branches (kernels 3, 7, 11 with dilations 1, 3, 5). Learned projections of the speaker vector scale and shift the residual activations at each dilation, shared over time. Leaky ReLU and a final tanh produce 320 waveform samples per frame at 16 kHz. The paper reports vocoder training on LibriTTS-R. No weights were fitted here.

| Intervention | Estimated positions | Time grid | F0 and loudness | Voice vector |
|---|---|---|---|---|
| Identity | Source | Source | Source | Source |
| Full swap | Donor | Donor | Donor | Source |
| Reciprocal | Source | Source | Source | Donor |
| Mixing | Source plus aligned donor | Source | Source | Source |
| Timing | Warped source | Donor | Warped source | Source |
| Prosody | Source | Source | Warped donor | Source |

These are supported combinations. The [report](REPORT.md) identifies which ran. Grid changes require resampling every varying channel. F0 and loudness can be passed separately in code, but the proposed prosody intervention changes both. Voicing has no independent switch. A fixed voice vector cannot remove talker information from habitual pitch, articulation, rhythm or recording conditions. The decoder can couple all these cues. Full swaps copy the donor’s utterance, including its errors and pauses.

## Availability and permissions

The upstream setup.py declares MIT, although this checkout has no standalone LICENSE. The [public SPARC model card](https://huggingface.co/cheoljun95/Speech-Articulatory-Coding/tree/2e6a07d4b35022d4366a2896a6293fe16aaed78a) declares MIT. Microsoft’s [UniLM repository](https://github.com/microsoft/unilm/blob/master/LICENSE) has an MIT license. The pinned [WavLM Large card](https://huggingface.co/microsoft/wavlm-large/tree/c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c) lacks an explicit license field. We make no blanket redistribution claim for these weights, upstream dependencies or training corpora. No model weights are included. [fetch_models.py](fetch_models.py) pins both repositories and checks the weight hashes before loading. Full CREPE weights in torchcrepe 0.0.23 had SHA-256 `133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986`. The optional PENN backend was disabled. See [reproduction](README.md) for dependencies and CPU instructions.
