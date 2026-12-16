# Contextual surprise in Speech-JEPA

[Current report](results/SURPRISE_REPORT.md) · [Protocol](research/SURPRISE_PROTOCOL.md) · [Literature review](research/SURPRISE_LITERATURE_REVIEW.md) · [Five figures](results/surprise/figures/) · [Replay](REPRODUCE.md#voe-replay)

**NO-GO.** Speaker swaps increased fixed-target error in a 12-event pilot. The head tied nearest-frame discrimination and missed the acoustic, boundary and reference controls. The experiment stopped before expansion. Earlier research directions remain closed.

---

# Global and local speech information

[Development report](results/GEOMETRY_REPORT.md) · [Protocol](research/GEOMETRY_PROTOCOL.md) · [Literature screen](research/GEOMETRY_LITERATURE_REVIEW.md) · [Four figures](results/geometry/figures/) · [Replay](REPRODUCE.md#geo-replay)

**NO-GO.** Speech-JEPA Base has a large shared offset. Corpus centering recovers the clean cosine score while the allocation of phone and speaker readouts misses the prespecified thresholds. GEO-03 was not triggered. This closes the direction.

---

# Acoustic invariance and temporal selectivity of Speech-JEPA

[Earlier report](results/INVARIANCE_REPORT.md) · [Protocol](research/INVARIANCE_PROTOCOL.md) · [InsideSSL review](research/INVARIANCE_LITERATURE_REVIEW.md) · [Reproduce](REPRODUCE.md#invariance--frozen-development-runs)

The 48-recording development study failed its predictive invariance gate. Mask geometry affects fidelity, and clean frame discrimination changes sharply with layer. No external confirmation, new training or TLP-07 test access. [Recovery status](RESUME.md) supersedes previous local availability claims for this checkout.

---

# Controllable Speech Representations · JEPA-inspired predictive learning

> Research roadmap — hypothesis-driven, CPU-first, reproducible. Not a claim of a completed method or established novelty.

**Working question:** Can a lightweight conditional latent predictor change a speech attribute while preserving linguistic content and other speaker characteristics better than distribution matching alone?

The long-term motivation is controllable speech-to-speech translation: preserve the individual characteristics of a speaker while selectively changing language, accent, prosody or emotion. Accent is the first test case, not the entire research agenda.

[Research journal](results/research_journal.md) · [Earlier five-way comparison](results/extended/experiment_report.md) · [Paused checkpoint](results/pause.md) · [Resume](RESUME.md) · [Reproduction protocol](REPRODUCE.md) · [Sources and licenses](SOURCES.md)

**[Research workflow and diagrams](WORKFLOW.md)** — experimental protocol, decision gates, collaboration and handoff.

## Private artifacts on Hugging Face

GitHub holds the code, logs and numerical results. The private Hugging Face Storage Bucket `ArtemRu/jepa-accent-artifacts` holds model weights and cached speech features. Use one runtime secret named **`HF_TOKEN`** for access across Work sessions. [Set up access and restore the snapshot](RESUME.md#hugging-face-storage). Public result checks run without a token.

## Historical checkpoint · Calibrated context conditioning

[Conditional prediction report](results/CONDITIONAL_PREDICTION_REPORT.md) · [Registry](EXPERIMENT_REGISTRY.csv) · [Frozen amendment](research/TLP07_AMENDMENT.md)

TLP-07 completed twelve fixed-budget fits on 144 recordings and validation on 36 recordings with disjoint speakers/texts. Correct-context conditioning failed 12 of 27 predefined checks. Blind-interior NMSE was 1.0001 versus 0.9999 for the original constant prediction, with velocity cosine 0.0021 and negligible variance. The direct-head comparison passed, but does not establish useful conditioning: the unchanged original predictor also beats that weak direct head. No test tuning or rescue search ran. The 48 genuinely new final-test recordings remain sealed; TLP-08 and the two-source mechanism are NOT RUN.

All numerical and artifact checks passed. Existing and new private arrays/heads remain local pending explicit authorization for the signed S3 transfer used by the private HF bucket. Immutable stages and restoration instructions are in RESUME.md. The older verified snapshot and paused five-encoder comparison are unchanged.

[Earlier predictive mechanism report](results/PREDICTIVE_MECHANISM_REPORT.md) preserves TLP-03–06, including failed external-transfer and mask-seeding gates. No original method, independent attribute control or translation is established.

## Earlier experiment · CLP-01

[Verified pilot report and figures](results/conditional/REPORT.md) · [Literature review](research/LITERATURE_REVIEW.md) · [Method and gate](research/METHOD.md) · [Next test](research/NEXT_STEPS.md) · [Reproduce](REPRODUCE.md#clp-01)

The conditional predictor with text discrimination passed the pilot gate on Speech-JEPA. HuBERT retrieved more sentences in absolute terms. The control rates differ, and neither measurement establishes audible conversion or preserved speaker identity. CLP-02 subsequently tested a linear predictor with the same loss. The earlier full-panel encoder sweep remains paused.

## Research direction

The initial study treats Speech-JEPA as a frozen feature extractor and compares it with HuBERT, WavLM, data2vec and MFCC. This is a useful baseline, but not the intended main contribution.

```mermaid
flowchart LR
    X[Source speech] --> E[Frozen encoder]
    E --> Z[Speech embedding]
    Z --> T[Centroid shift or OT]
    A[Target accent] --> T
    T --> O[Transformed embedding]
```

The proposed next stage learns a conditional prediction in representation space rather than merely matching marginal distributions.

```mermaid
flowchart LR
    X[Source speech] --> E[Frozen encoder]
    E --> Z[Source latent]
    Z --> P[Lightweight conditional predictor]
    A[Target attribute] --> P
    P --> H[Predicted latent]
    Y[Matched target utterance] --> F[Frozen target encoder]
    F --> R[Target latent]
    H --> L[Training objective]
    R --> L
    Z --> C[Content preservation constraint]
    H --> C
```

A minimal candidate is a residual predictor: **z_hat = z + g_theta(z, a_target)**. Start with utterance-level embeddings and a small MLP or low-rank linear map. A two-layer 768–256–768 MLP has approximately 394k parameters before conditioning. A frozen encoder plus supervised predictor is JEPA-inspired, not automatically a new JEPA architecture. Investigate whether the predictive objective itself adds value before making stronger claims.

The target utterance has the same transcript but generally a different speaker. These are weakly paired observations, not true same-speaker counterfactuals. Do not claim speaker preservation or causal disentanglement from this supervision alone.

## What the experiments tell us so far

Full matched panel: 24 speakers, six L1 groups, 87 exact shared transcripts, 2,088 recordings. Only JEPA and HuBERT have completed full-panel per-encoder analysis; the five-way comparison is unfinished.

| Speech-JEPA, state 6, full panel | Target L1 prediction | Prompt retrieval R@1 |
|---|---:|---:|
| Identity | 9.54% | 17.60% |
| Centroid shift | 77.54% | 16.53% |
| Gaussian OT | 74.16% | 15.44% |
| Entropic OT | 99.49% | 3.70% |

Source: [paused numerical outputs](results/pause.md). Similar retrieval degradation occurs with HuBERT. This motivates a content-preserving objective, but does not prove that speech intelligibility is degraded: retrieval is a latent-space proxy. Target classifier success alone is not evidence of successful accent conversion. L1 is also only a proxy for accent.

## Hypotheses and decisive experiments

- H1: conditional prediction improves the target-attribute/content trade-off over identity, centroid shift and OT.
- H2: predictive speech representations offer an advantage over conventional frozen encoders under identical predictors, data and parameter budgets. A negative result is acceptable.
- H3 (later): the transformed representations can support controllable waveform synthesis without unacceptable content or speaker degradation.

Use the same speaker-disjoint splits, add held-out prompt evaluation, and fit all preprocessing and hyperparameters on training/validation data only. Compare a conditional linear map, residual MLP, and content-preserving objective against existing baselines. Include shuffled-pair/label controls, independent evaluation probes, multiple seeds and speaker-level uncertainty. Report trade-off curves rather than optimizing target accuracy alone. Avoid choosing layers on the test set.

Primary endpoints: target attribute score and matched-prompt retrieval on held-out speakers and prompts. Speaker verification is a guardrail; phoneme probing is optional diagnostic work, not the research objective. Report results in latent space as such. Waveform claims require synthesis, ASR/intelligibility, speaker similarity and perceptual accent evaluation.

## Roadmap and resource gates

```mermaid
flowchart TD
    A[Finish and preserve baseline] --> B[Focused literature and novelty review]
    B --> C[CPU conditional predictor pilot]
    C --> D{Robust improvement over baselines?}
    D -->|No| E[Diagnose or pivot]
    D -->|Yes| F[Validate across encoders and splits]
    F --> G{Evidence supports synthesis?}
    G -->|Yes| H[Small decoder or synthesis experiment]
    G -->|No| E
```

1. Preserve caches outside Git and finish missing baseline encoders when feasible. Do not restart an active job or assume the original host still exists.
2. Review current literature on conditional latent prediction, speech JEPA, attribute editing and accent conversion. Verify exact checkpoint provenance. Novelty is not yet established.
3. Train inexpensive predictors on cached vectors; use a small pilot before scaling. Record actual runtime and memory.
4. Scale only if the pilot improves the trade-off robustly. Do not expand phoneme analysis or architecture complexity without a specific hypothesis.
5. Consider synthesis and broader attributes only after evidence supports the core method.

Potential paper framing: *Conditional Latent Prediction for Controllable Speech Representations*. INTERSPEECH, ICASSP and ASRU are candidate venues, not promises of acceptance. A stronger ML contribution would require demonstrating generality beyond this accent dataset.

## Research principles

- Scientific question first; JEPA and OT are tools, not mandatory conclusions.
- Prefer a small decisive experiment over a large benchmark without a hypothesis.
- No fabricated results, selective reporting or claims beyond the evaluated setting.
- Preserve raw numerical outputs, commands, split indices, seeds, source hashes, failures and independent recomputation.
- CPU-first; no paid compute or large-scale training without explicit approval.
- Keep raw audio, weights and large caches outside Git; respect licenses and maintain private backups.
- Keep the research journal current and distinguish planned, running, completed and independently verified work.

---

## Historical baseline implementation and protocol

The original README follows below for reproducibility. Its older 128-prompt configuration describes the original planned workflow, not the later audited 87-prompt matched panel. For the current real-speech workflow use REPRODUCE.md and RESUME.md.

[Paused checkpoint and recovery](results/pause.md)

## Real L2-ARCTIC experiments

[Six-group report](results/extended/experiment_report.md) · [Run ledger](results/logs/execution.csv) · [Command logs](results/logs/runs/) · [Independent checks](results/extended/verification.csv.gz)

The [real-speech workflow](REPRODUCE.md) uses the same annotated speech files for Speech-JEPA, HuBERT, WavLM, data2vec and MFCC. The [journal](results/research_journal.md) follows the experiment from the pilot onward. See [source terms](SOURCES.md) before downloading data or loading model code.

---

[Research journal](results/research_journal.md) · [Real-speech protocol](REPRODUCE.md) · [Pilot results](results/pilot/model_comparison.csv)

# Speech-JEPA и оптимальный транспорт для переноса акцента

Эксперимент проверяет, как меняется распределение представлений речи при переносе между группами L1. Метка первого языка служит приближением акцента. Энкодеры заморожены. Результат преобразования — вектор в пространстве PCA. Синтез речи, сохранность личности и разборчивость требуют отдельных экспериментов.

## Быстрый запуск

Выполняйте команды из этой папки в Python 3.12. Первый запуск работает без GPU, корпуса и весов.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
python run.py --config configs/acoustic.json --model mfcc
```

Первый запуск проверяет весь анализ на искусственных векторах. Последняя команда читает [таблицу из основного репозитория](../accent_l2/outputs/exploratory_analysis/acoustic/acoustic_features_raw.csv). Для воспроизведения нужны обе папки. Взяты 13 MFCC, по 24 строки без повторов на каждого из 24 дикторов, seed 17. Индексы строк отсчитываются от нуля без заголовка. В исходной таблице нет идентификаторов фраз, поэтому здесь применимы только непарные метрики. Индекс 0 для MFCC обозначает единственный вход.

## Результаты пилота

[Акустический эксперимент](results/acoustic/mfcc/) · [Синтетическая проверка](results/pilot/synthetic/) · [Проверка весов](results/checkpoints.csv)

Для MFCC средняя сбалансированная точность по 4 разбиениям равна 24,31% при случайном уровне 16,67%. Диапазон от 15,28% до 39,58% показывает зависимость от выбора дикторов.

| Метод | Энергетическая статистика ↓ | Доля предсказаний целевого L1 ↑ |
|---|---:|---:|
| Без изменений | 3,218 | 15,14% |
| Сдвиг центроидов | 2,970 | 57,53% |
| Gaussian OT | 3,700 | 51,01% |

Сдвиг центроидов опередил OT по энергетической статистике во всех четырёх разбиениях. В четвёртом разбиении исходные векторы оказались ближе к цели, чем оба преобразования. Вывод ограничен этой выборкой MFCC. Проверка энкодеров на тестовом сигнале не измеряет качество переноса акцента.

![Сравнение преобразований MFCC](results/acoustic/mfcc/transport.png)

## L2-ARCTIC и замороженные энкодеры

Получите корпус через [страницу авторов](https://psi.engr.tamu.edu/l2-arctic-corpus/) после ознакомления с CC BY-NC 4.0. Распакуйте как L2-ARCTIC/ABA/wav/arctic_a0001.wav и аналогично для остальных. Общие имена файлов определяют пары фраз. Проверьте [источники и лицензии](SOURCES.md), особенно код Speech-JEPA, который исполняется с явным флагом.

```bash
python -m pip install -r speech.txt
python check_models.py --trust-jepa
python run.py --root ../L2-ARCTIC --model jepa --trust-jepa
for model in hubert wavlm data2vec
do
  python run.py --root ../L2-ARCTIC --model "$model"
done
```

Для полной серии добавьте к каждому вызову run.py параметр --config configs/study.json. Пилот выбирает 16 общих фраз, 8 дикторов с арабским и мандаринским L1 и состояния 0, 6, 12. Полная серия использует 128 фраз, 24 диктора, 6 групп и состояния 0–12. Состояние 0 соответствует входу трансформера. Для всех моделей используется один набор фраз при одинаковом конфиге и корпусе.

Аудио усредняется по каналам, пересчитывается в 16 кГц и обрабатывается штатным процессором чекпойнта. Усредняем по времени каждый скрытый слой отдельно, по одной записи без дополнения тишиной. Кэш хранит все слои. Ключ включает SHA-256 аудио, ревизию весов, версию обработки, Torch, Transformers и тип устройства. После изменения обработки обновите версию в src/encoders.py. Используется CUDA при наличии. Для контрольного запуска использованы Python 3.12 и torch 2.10.0+cpu. На GPU допускаются численные различия.

## Colab

Скопируйте jepa-accent-research и L2-ARCTIC в корень MyDrive, выберите GPU и откройте [01](notebooks/01_extract_embeddings.ipynb). Для эксперимента MFCC также нужна соседняя папка accent_l2 с исходной таблицей. По умолчанию запускается синтетический пример. Выберите модели, конфиг и после проверки кода установите trust_jepa=True для JEPA. Веса загружаются из Hugging Face, кэш векторов и результаты остаются на Drive. В [02](notebooks/02_linear_probing.ipynb), [03](notebooks/03_latent_geometry.ipynb) и [04](notebooks/04_optimal_transport.ipynb) укажите тот же config и models. Эти ноутбуки читают CSV без повторного инференса. Для акустического опыта выберите config='acoustic' и models=['mfcc'].

## Протокол

- В каждом из четырёх разбиений отложен один диктор каждого L1. Пол отложенных дикторов совпадает внутри разбиения. Предложения общие между обучением и тестом. Проверяется перенос на новых дикторов при знакомых текстах.
- PCA обучается на тренировочных дикторах. Координаты делятся на корень из средней сохранённой дисперсии. Логистическая регрессия предсказывает L1. Silhouette вычисляется на тестовых векторах и может отражать личность диктора.
- Для каждой направленной пары групп сдвиг равен разности тренировочных центроидов. Gaussian OT дополнительно преобразует центрированные векторы симметричной положительно определённой матрицей A, для которой A Σs A = Σt. К обеим выборочным ковариациям добавлено 0,1 I. Это точное квадратичное OT для гауссовских аппроксимаций.
- energy = 2 mean d(X,Y) − mean d(X,X) − mean d(Y,Y), евклидово расстояние, включая диагонали. Меньше означает более близкие распределения. target_rate использует один и тот же обученный классификатор. displacement измеряет RMS изменения координат. Для общих фраз paired_rmse измеряет ошибку относительно целевого диктора, retrieval — долю совпадений фраз при поиске ближайшего целевого вектора.
- Сначала усредняем по направлениям внутри разбиения, затем по разбиениям. Диапазон на графиках показывает минимум и максимум, не доверительный интервал. Разбиения пересекаются по обучающим дикторам. Для выбора лучшего слоя потребуется отдельная валидация.

В results/<конфиг>/<модель>/ находятся metrics.csv по направлениям, probe.csv без повторов классификации, folds.csv, summary.csv и run.csv с параметрами. Для реальных данных добавляются samples.csv и splits.csv. Графики сохраняются в векторном PDF и PNG 400 dpi. Повторный запуск заменяет результаты с тем же именем. Для независимого прогона задайте --out. Перед публикацией проверяйте права на производные данные и не добавляйте в Git исходное аудио и кэш.
