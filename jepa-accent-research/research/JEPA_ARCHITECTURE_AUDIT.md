# What Speech-JEPA actually ships

[Base release at 11d06c8](https://huggingface.co/labhamlet/speech-jepa-base/tree/11d06c8e2193c390d4cbef888a56383c12796036) · [Author source at 9e5298f](https://github.com/labhamlet/SpeechJEPA/tree/9e5298f9f48be04ab8aeeed1e578936b758f2acf) · [Tensor inventory](../results/tlp01/checkpoint.csv) · [Training settings](https://huggingface.co/labhamlet/speech-jepa-base/blob/11d06c8e2193c390d4cbef888a56383c12796036/training_config.json) · [Checksums](../configs/tlp01.json)

## Two distributions of the model

The ordinary [Transformers class](https://huggingface.co/labhamlet/speech-jepa-base/blob/11d06c8e2193c390d4cbef888a56383c12796036/modeling_speech_jepa.py) returns hidden sequences. It has an optional SpecAugment replacement embedding and accepts explicit time indices. That path alone cannot run the pretrained predictor. The [separate extras](https://huggingface.co/labhamlet/speech-jepa-base/blob/11d06c8e2193c390d4cbef888a56383c12796036/jepa_pretraining_extras.safetensors) contain the complete EMA transformer, mask token and decoder. We read the tensors, loaded the teacher by a strict name conversion into the same transformer architecture and strictly loaded the decoder into the authors' actual Decoder1d. The repository we inspected uses speech_jepa rather than the wavjepa import from the card.

~~~mermaid
flowchart LR
  A[Speech] --> F[Shared convolution and projection]
  F --> M[Select visible positions]
  M --> S[Student RoPE encoder]
  S --> D[Scatter context and insert learned mask tokens]
  D --> P[Grouped temporal decoder]
  F --> T[Full EMA transformer]
  T --> N[Normalize each top FFN over valid time and average]
  N --> L[Masked mean squared error]
  P --> L
  S -. EMA update .-> T
~~~

* The [model config](https://huggingface.co/labhamlet/speech-jepa-base/blob/11d06c8e2193c390d4cbef888a56383c12796036/config.json) and loaded state give seven convolution stages of width 512, first-stage channelwise group normalization, kernels 10/3/3/3/3/2/2 and strides 5/2/2/2/2/2/2. Their combined stride is 320 samples and receptive field 400. Layer normalization, a projection and another normalization feed a 12-block post-norm bidirectional transformer with 768 channels, 12 heads, interleaved rotary Q/K positions and 3072-wide GELU feedforwards. Context packing preserves original indices.
* [Teacher and objective](https://github.com/labhamlet/SpeechJEPA/blob/9e5298f9f48be04ab8aeeed1e578936b758f2acf/speech_jepa/jepa.py#L228-L349) share the local front end. The EMA updates only the copied transformer. The saved schedule increases from 0.999 to 0.99999. Take the FFN output **before residual addition** from each of the final eight layers, normalize each channel over valid time with population variance and epsilon 1e-5, then average. Averaging exported hidden states would give another target. The recipe defaults to unreduced MSE averaged over dimensions and selected target positions. The saved config excludes the loss object. This identifies the code default, without proving the absence of a run-specific override.
* The [mask sampler](https://github.com/labhamlet/SpeechJEPA/blob/9e5298f9f48be04ab8aeeed1e578936b758f2acf/speech_jepa/masking.py) draws target groups, removes their union, filters short visible islands and resamples for sufficient context. The [recipe](https://github.com/labhamlet/SpeechJEPA/blob/9e5298f9f48be04ab8aeeed1e578936b758f2acf/configs/masker/LibriSpeechASR.yaml) specifies four groups, length ten, probability 0.15, minimum context five and cutoff 0.5. The released training JSON confirms packing but omits those sampler parameters. Historical sampler values and exact training commit are unconfirmed. The HF time-mask probability serves a different API.
* The [decoder](https://github.com/labhamlet/SpeechJEPA/blob/9e5298f9f48be04ab8aeeed1e578936b758f2acf/speech_jepa/modules.py#L176-L277) consumes contextualized tokens interleaved with a learned token, with valid positions defined per context–target union. Four width-384 grouped convolutions with kernel seven and sixteen groups rescale by the count of valid neighbors, followed by non-affine layer normalization and GELU, residuals where dimensions agree, then linear projection to 768. No added decoder positions. The convolutional radius is twelve positions, although the input context is global. [Independent invocation](../src/temporal.py) needs no trainer or gradients.

## Inference contract and discrepancies

Our [functional attempts](../results/logs/runs/tlp01-smoke-jepa/stderr.txt) and [retry](../results/logs/runs/tlp01-smoke-jepa2/stderr.txt) failed the numerical tolerance. We switched to the pinned author definitions, restricting execution to the reviewed decoder portion after hash verification. The [direct smoke test](../results/logs/runs/tlp01-smoke-direct/) checks exact repeatability of a strict reload on the same input. It does not prove bitwise equality of the full training stack. The encoder uses the release implementation with a full-length key mask instead of packed attention and retains original positions. The teacher uses the release transformer implementation with converted EMA weights. There was no independent run of the original training environment.

~~~mermaid
flowchart TD
 A[Original recording] --> B[Erase raw interval before normalization]
 B --> C[Convolution and exclusion of overlapping keys]
 C --> D[Visible states with original timing]
 D --> E[Author decoder or visible-only baselines]
 A --> F[Separate clean pass]
 F --> G[Target FFNs]
 E --> H[Score only hidden frames]
 G --> H
~~~

The raw interval is removed **before** processor and convolutional normalization. One adjacent token per side overlaps and is excluded. Prediction is bidirectional and knows duration. The clean reference itself incorporates context and per-utterance statistics. A good score might reflect shared boundaries or slow contextual components instead of recovery of missing linguistic information. The [smoke records](../results/tlp01/smoke_jepa.csv) include a raw-sample substitution test, repeated on [HuBERT](../results/tlp01/smoke_hubert.csv). Temporal features are available without annotation or retraining. The separate decoder is usable on CPU. Wall times in the [registry](../EXPERIMENT_REGISTRY.csv) include model loading. Decoder-only rows in fit.csv measure reading cached outputs.

## Attribution

[Prior art](LITERATURE_REVIEW.md) puts this recipe very close to data2vec 2.0. A useful checkpoint-specific test would manipulate context availability and positions while holding the actual student, EMA targets and released head fixed. Isolate what survives an acoustic deletion, a matched context swap or a change in gap width. Only a controlled pretraining ablation could isolate the objective itself. A supervised attribute head on mean vectors cannot establish that distinction.
