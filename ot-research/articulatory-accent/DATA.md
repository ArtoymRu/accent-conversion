# English speech panel and redistribution

All recordings contain English speech. Accent group means the native-language field in a corpus. The small panel cannot represent entire countries, regions or language communities. Speakers are distinct archive IDs. Reusing the same voice in another direction does not increase the sample size.

## Speech Accent Archive

Steven Weinberger (2015), [Speech Accent Archive](https://accent.gmu.edu/), George Mason University. The audio source is the [PRiSM / changelinglab snapshot and license notice](https://huggingface.co/datasets/changelinglab/speechaccentarchive-pr/blob/00a47d76d3a4f476cd6275fc10dc34f7ca635f6b/README.md). Archive recordings and their adaptations in this study are distributed for noncommercial use under [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/). Preserve attribution and share alike. [HamdanXI](https://huggingface.co/datasets/HamdanXI/speech-accent-archive/tree/fa4b0f790fc3c78768aa481d41b7d54e2889e985) supplied lookup metadata only. We checked filename, native language and numeric ID, requiring the US country field for English. Each test passage is a mono 16 kHz excerpt of the last sentence. The enrollment excerpt is the opening passage of that same recording. It contains different words, but shares the recording session and channel. No independently recorded second session exists here.

| L1 | Held speakers and country field | Separate accent reference speakers |
|---|---|---|
| US English | english10, english7 (USA) | english6, english9, english1, english5 |
| Russian | russian5, russian11 (Russia) | russian2, russian3, russian1, russian9 |
| Spanish | spanish13 (Colombia), spanish6 (Peru) | spanish5, spanish7, spanish1, spanish2 |
| French | french12 (Canada), french9 (Martinique) | french3, french6, french7, french8 |
| Hindi | hindi6, hindi3 (India) | hindi4, hindi5, hindi1, hindi2 |

We reused the [prior partitions and screening criteria](../selective-accentflow/DATA.md) for four groups and applied the same selector to Hindi in archive shard 3. The metadata join found 10 Hindi IDs. In each sex and language stratum the first two eligible IDs in numeric order provide the middle passage for prototype construction. The third provides the two held excerpts. There is no fitted accent mapping. The archive repeats one paragraph, so different passages are not independent prompts collected in different sessions.

The prior [CTC alignment code](../selective-accentflow/force.py) and [canonical script](stella.txt) give 65 ordered final-sentence phone anchors from frozen XLS-R TIMIT emissions. Eligibility requires greedy phone error ≤55%, at least 42% of forced spans with a matching argmax per block, and a 3–13 s final excerpt. All held anchor positions were checked against the corresponding frame arrays. The gallery uses adjacent midpoint boundaries with limited context at the two ends. Long pauses, deletions and substitutions can make individual positions unreliable. The canonical labels describe intended text. They are neither human measurements of pronunciation nor a record of ASR phone predictions. The ASR readout here uses words.

## L2-ARCTIC

Zhao, Sonsaat, Silpachai, Lucic, Chukharev-Hudilainen, Levis and Gutierrez-Osuna (2018), [L2-ARCTIC](https://doi.org/10.21437/Interspeech.2018-1110). The [16 kHz derivative](https://huggingface.co/datasets/chikingsley/l2-arctic-manual-v5.0-16k/tree/b7261545bc4e4a02910e9c85c659eb866e00db7a) and [original forced tiers](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/tree/cc02fd37197966e5de11ad737f7affd577c61992) come via chikingsley. L2-ARCTIC excerpts and adaptations are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). SVBI (Hindi) and NJS (Spanish) read arctic_a0095. Each has five different enrollment recordings. Blind playback uses the first of those five. [Prior alignment records](../selective-accentflow/tables/alignment.csv) include PCM and tier hashes. For each clip 44/44 matched phone midpoints agree within 40 ms of the corresponding corrected tier. Shared tier history limits independence. These two additional identities remain separate from the archive throughout.

## What is included

The offline gallery contains measured PCM in FLAC, including natural test passages and one natural voice reference per speaker. Changes comprise channel mixing, resampling, excerpting, and the SPARC processing identified in the gallery. Loudness matching affects playback only. No endorsement by the speakers or corpus authors is implied. Keep credits and the applicable license with downloaded material.

[Panel](tables/panel.csv) records exact IDs, cut times, PCM digests and alignment checks. The alignment column means span support on SAA and corrected-tier midpoint agreement on L2. [References](tables/references.csv) lists the waveform digests used for enrollment and training-speaker prototypes. The identity verifier is SpeechBrain VoxCeleb ECAPA, the accent encoder is CommonAccent ECAPA, recognition uses greedy Whisper base.en and predicted quality uses UTMOS22 strong ONNX. [Evaluator source pins](../xtts-validation/sources.json) and [digests](../selective-accentflow/logs/assets.sha256) are shared with the prior infrastructure. The new audit checked the evaluator and [phone model](../selective-accentflow/logs/phone.sha256) files. No external research results or historical performance numbers enter these tables.
