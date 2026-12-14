# Источники и проверка моделей

Проверено 14 декабря 2026 г. Ревизии Hub и SHA-256 весов зафиксированы в [models.json](configs/models.json). На этапе выбора проверены списки файлов, карточки моделей, источники лицензий и доступные публикации. Затем скачаны веса по ревизиям и сверены с x-linked-etag. [Протокол CPU](results/checkpoints.csv) получен с локальными снимками этих ревизий. Для повторной загрузки и проверки используйте python check_models.py --trust-jepa. Проверочный сигнал — секунда синусоиды 44,1 кГц. Сами веса и корпус не распространяются.

| Релиз | Основание для лицензии | Первоисточник |
|---|---|---|
| [Speech-JEPA Base](https://huggingface.co/labhamlet/speech-jepa-base/tree/11d06c8e2193c390d4cbef888a56383c12796036) | BSD-3-Clause в карточке | [Код и описание авторов](https://github.com/labhamlet/SpeechJEPA). Отдельная статья именно для этих весов не подтверждена. [data2vec 2.0](https://arxiv.org/abs/2212.07525) описывает метод, на который ссылаются авторы декодера. |
| [HuBERT Base LS960](https://huggingface.co/facebook/hubert-base-ls960/tree/dba3bb02fda4248b6e082697eee756de8fe8aa8a) | Apache-2.0 в карточке | [Hsu et al., HuBERT](https://arxiv.org/abs/2106.07447) |
| [WavLM Base](https://huggingface.co/microsoft/wavlm-base/tree/efa81aae7ff777e464159e0f877d54eac5b84f81) | Карточка ссылается на [UniSpeech LICENSE](https://github.com/microsoft/UniSpeech/blob/main/LICENSE), CC BY-SA 3.0. Отдельная метка лицензии Hub отсутствует. | [Chen et al., WavLM](https://arxiv.org/abs/2110.13900) |
| [data2vec Audio Base](https://huggingface.co/facebook/data2vec-audio-base/tree/1f5a6404ec3d696d09d505c66b828124b70d50c8) | Apache-2.0 в карточке | [Baevski et al., data2vec](https://arxiv.org/abs/2202.03555) |

Speech-JEPA загружает пользовательский код. Перед запуском ознакомьтесь с [конфигурацией](https://huggingface.co/labhamlet/speech-jepa-base/blob/11d06c8e2193c390d4cbef888a56383c12796036/configuration_speech_jepa.py) и [реализацией](https://huggingface.co/labhamlet/speech-jepa-base/blob/11d06c8e2193c390d4cbef888a56383c12796036/modeling_speech_jepa.py). Выбран базовый энкодер без адаптации к ASR.

[Zhao et al., L2-ARCTIC, Interspeech 2018](https://www.isca-archive.org/interspeech_2018/zhao18b_interspeech.html). Состав расширенного корпуса, группы L1, пол и [условия доступа CC BY-NC 4.0](https://psi.engr.tamu.edu/l2-arctic-corpus/) взяты со страницы PSI Lab. Акустическая таблица из этого репозитория взята из коммита a3328a8cd099a7878e3d7646a96f87e6b9b2ad1b.

Формула гауссовского транспорта и её вывод приведены в [Peyré & Cuturi, Computational Optimal Transport, §2](https://arxiv.org/abs/1803.00567).

## Real speech extension

- [Corpus derivative, chikingsley, manual v5 16k](https://huggingface.co/datasets/chikingsley/l2-arctic-manual-v5.0-16k/tree/b7261545bc4e4a02910e9c85c659eb866e00db7a). Adapted metadata and text from L2-ARCTIC v5, Zhao et al. (2018), CC BY-NC 4.0. Scripted manual rows only, with 16 kHz FLAC and normalized perceived phone labels. Release, transformations, attribution and restrictions in [REPRODUCE.md](REPRODUCE.md).
- [Cuturi (2013), Sinkhorn distances](https://arxiv.org/abs/1306.0895), [Pooladian & Niles-Weed, Entropic estimation of optimal transport maps](https://arxiv.org/abs/2109.12004).
- [Gretton et al., A Kernel Two-Sample Test](https://jmlr.org/papers/v13/gretton12a.html), [Facco et al., TwoNN](https://doi.org/10.1038/s41598-017-11873-y), [McInnes et al., UMAP](https://arxiv.org/abs/1802.03426).
