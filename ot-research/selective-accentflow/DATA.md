# Data, access and attribution

The two experiments use separate recording domains, speaker offsets,
phone statistics and evaluation prototypes. Native language is the
corpus label for English speech. It is an imperfect proxy for accent.
Speaker identity here means a distinct corpus ID with separate audio.
We cannot verify personal identity across publications.

## L2-ARCTIC

Zhao, Sonsaat, Silpachai, Lucic, Chukharev-Hudilainen, Levis and
Gutierrez-Osuna, [L2-ARCTIC](https://doi.org/10.21437/Interspeech.2018-1110),
Interspeech 2018. The [16 kHz FLAC derivative](https://huggingface.co/datasets/chikingsley/l2-arctic-manual-v5.0-16k/tree/b7261545bc4e4a02910e9c85c659eb866e00db7a)
and original [forced TextGrids](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/tree/cc02fd37197966e5de11ad737f7affd577c61992)
come via chikingsley. L2 recordings and adaptations in this research
gallery use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
The prior model and data manifests pin the files. New retrieval checks
ZIP member CRCs. tables/alignment.csv records waveform and TextGrid hashes.

| L1 | Fitting speakers | Held out |
|---|---|---|
| Hindi | ASI, RRBI, TNI | SVBI |
| Chinese | BWC, TXHC, LXC | NCC |
| Spanish | EBVS, ERMS, MBMPS | NJS |

For each L1 the first two training IDs above are men and the third is a
woman. All three test voices are women. The manual derivative supplies
the L1, speaker, sex and transcript. We verify these against the chosen
lists and the repository speaker table. Repartition across the derivative's
files using settings.json. Index into sorted common prompts lasting ≥2 s.
The prior alignment checks compare words to the transcript and matched
canonical midpoints to manual corrections. Remove whole prompts on any
word mismatch or <80% agreement within 40 ms. Median agreement can be high
because the corrected tiers share the original alignment. Keep 20 fitting
and seven calibration prompts per training speaker, four separate pilot
prompts for each of EBVS and MBMPS and five enrollment prompts per held
voice. Test on arctic_a0095, a0096 and a0097 for every held speaker.
Those prompts appeared in the previous study for SVBI and NCC, so this
panel is not an independent replication of that study.

## Speech Accent Archive (SAA)

Steven Weinberger, [Speech Accent Archive](https://accent.gmu.edu/),
2015, George Mason University. Source recordings via
[PRiSM / changelinglab](https://huggingface.co/datasets/changelinglab/speechaccentarchive-pr/tree/00a47d76d3a4f476cd6275fc10dc34f7ca635f6b)
([Bharadwaj et al.](https://arxiv.org/abs/2601.14046)). The pinned
[license notice](https://huggingface.co/datasets/changelinglab/speechaccentarchive-pr/blob/00a47d76d3a4f476cd6275fc10dc34f7ca635f6b/README.md)
specifies [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/).
The SAA excerpts and their adaptations are released on those terms.
All redistributed audio is for noncommercial use with attribution.
Changes comprise mono conversion, resampling to 16 kHz, sentence cuts,
and WavLM / HiFi-GAN resynthesis with the edits named in the player.
The natural reference clips retain their unedited 16 kHz PCM. No speaker
endorsement is implied.

The official site and the Kaggle endpoint returned proxy 403s. The mirror
documents preserved IDs, a single reading and 1,242 files. We independently
joined file stems to [HamdanXI's metadata snapshot](https://huggingface.co/datasets/HamdanXI/speech-accent-archive/tree/fa4b0f790fc3c78768aa481d41b7d54e2889e985)
using the native-language field and filename, requiring a distinct numeric
ID and FLAC hash. We use the latter snapshot for lookup only. Its card
does not specify audio redistribution terms. Metadata candidates numbered
579 English, 162 Spanish, 63 French and 48 Russian. Exact joins in the
licensed snapshot yielded 120 US English (country field usa), 70 Spanish,
43 French and 31 Russian. We stopped dataset search there. No Common Voice
material was needed. The acquisition took place within the 25-minute cap.

The initial rate assertion caught exceptions to the advertised 44.1 kHz.
The retry used header-specific polyphase resampling (including 22.05, 32
and 48 kHz). See logs/archive-rate-check.log and logs/archive.log.
Keep 16–37 s recordings with RMS between .008 and .3 and <.1% samples at
absolute amplitude ≥.999. Within each L1 and sex, use ascending numeric
suffix among valid aligned recordings. The first two supply training data
and the third is held out. Numeric speaker IDs and cut times are recorded
in [passages.csv](tables/passages.csv).

| L1 | Train women | Train men | Held woman | Held man |
|---|---|---|---|---|
| English | english6, english9 | english1, english5 | english10 | english7 |
| Russian | russian2, russian3 | russian1, russian9 | russian5 | russian11 |
| French | french3, french6 | french7, french8 | french12 | french9 |
| Spanish | spanish5, spanish7 | spanish1, spanish2 | spanish13 | spanish6 |

**Alignment.** The passage has no verified time tiers in this mirror.
stella.txt specifies a common canonical reading. We force-align it to
the [frozen TIMIT XLS-R recognizer](https://huggingface.co/vitouphy/wav2vec2-xls-r-300m-timit-phoneme/tree/efb7ae9b88f13db0d42eac8cedbba19739e2a278)
using the maximum likelihood CTC path. AO shares the recognizer's AA
symbol. Assign each frame the nearest phone span's midpoint within
four frames, leaving larger gaps unedited. Force-align once on the original
and fix the boundaries for all versions. The screen requires greedy phone
edit rate ≤.55, a matching frame argmax inside ≥42% of forced spans in
each block, and a final block lasting 3–13 s. These checks share the model
and cannot certify phone boundaries. Forced labels do not describe the
actual pronunciation. No human phonetic transcriptions were used as
canonical labels.

The first block through “store” supplies speaker calibration or enrollment.
Only training speakers' middle block from “Six spoons” through “kids” enters
fitting. Test speakers supply “She can scoop” through “station”. Thus the
fit and test segments have different words in context, while all SAA tests
share the same final sentence. Enrollment comes from the same recording as
test and can capture channel cues. The source voices supply all three SAA
directions, and the target references give two distinct voices per L1.
