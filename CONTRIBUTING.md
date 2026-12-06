# Contributing

Contributions should improve the accuracy and usability of the collection.
Please keep the distinction between an implemented mechanism and the evidence
supporting its task or recursive benefit.

## Add or correct a reference

1. Add a record to both `data/papers.csv` and `data/papers.json`, using a stable, unique `id`.
2. Provide the primary paper URL, full title and bibliographic year. Link an official implementation only when its connection to the paper is established.
3. Choose one primary navigation group. Record non-exclusive learning goals and method variants separately when needed.
4. State the update, prediction/control interface and evaluation scope in one concise sentence. Mark source preparation, boundary comparisons and benchmark references explicitly.
5. Add the BibTeX entry to `references.bib` and update `docs/catalog.md`. Record new inspection evidence in `review/sources.csv`; state the inspected version and coverage.

## Report an experimental issue

Include the code revision, frozen protocol, environment, checkpoint identity,
command, affected observation unit and a minimal error trace. Preserve original
records and use a distinct output directory for each rerun. Link externally
distributed model and dataset assets to their official publishers.

Before opening a pull request:

```bash
python scripts/update_manifest.py
python scripts/validate_repository.py
python scripts/replay_results.py
python scripts/replay_e5a.py
```

The numerical replay requires `requirements-replay.txt`; the integrity check
uses only the Python standard library. The manifest updater checks the release
boundary before replacing hashes. Maintainers review changes to frozen protocols
and original observations separately from documentation corrections.
