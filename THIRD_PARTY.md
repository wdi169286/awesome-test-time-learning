# Third-party research and assets

Original collection text, orchestration scripts and author-written experiment
code are provided under the root MIT license. That license does not relicense
third-party papers, software, pretrained models, benchmark images or annotations.

| Resource | Acquisition / identity | Terms |
| --- | --- | --- |
| Fewshot-TTT, TPT, TDA | Official repositories and exact commits in `experiments/official_sources.lock.json` | Each upstream repository's terms apply; sources are downloaded, not vendored here. |
| Qwen checkpoints | Official Hugging Face distributions and revisions in `experiments/model_assets.lock.json` | Model publishers' licenses apply. |
| CLIP | Official downloader; checkpoint hashes retained | OpenAI CLIP terms apply. |
| RoboMME environment and policy | Official benchmark/policy repositories and recurrent-TTT checkpoint | Simulator, policy, checkpoint and asset terms remain separate. |
| Image and language benchmarks | Original publisher links in the catalog and experiment bindings | Follow each dataset's use and redistribution terms. |
| Published measurements | Source URL, locator, metric, reference and caveat in the extraction records | Attribution remains with the original authors. |

This repository distributes author-run numerical observations and identity-only
bindings for verification. It contains no third-party paper PDFs, pretrained
weights or dataset image archives. Dataset content is acquired separately.
Historical source and environment records retain original filesystem labels for
provenance; portable launchers resolve new asset locations explicitly.
