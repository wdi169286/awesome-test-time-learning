# Executing the frozen studies

Python 3.11 and Linux/CUDA are the model-execution target. CPU result replay is
portable and separate. Environment package records are in `environments/`.

The core model overlay is pinned in `requirements-models.txt`. Install PyTorch
for the appropriate CUDA driver first, then the model requirements. Official
TPT dependencies include its CLIP implementation, `ftfy`, `regex`, `tqdm`,
`torchvision`, `PyYAML` and `Pillow`. RoboMME additionally requires the official
simulator and policy environments described below.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/requirements-models.txt
python scripts/prepare_official_sources.py --base runtime/main
python scripts/prepare_model_assets.py --base runtime/main --clip
python scripts/run_experiment.py --base runtime/main --study all --plan
```

The asset command uses the recorded model revisions and verifies configuration
hashes and the available original weight hashes in `model_assets.lock.json`.
It downloads CLIP ViT-B/32 through OpenAI's official CLIP downloader to
`runtime/main/weights/ViT-B-32.pt`, or pass `--clip-checkpoint`. RN50 uses the
same official downloader. Qwen checkpoints use their official Hugging Face
distributions; bound original identities/hashes are in each raw job's model
and source bindings. Oxford-IIIT Pet and CIFAR use torchvision's original
test distributions; CIFAR-10.1 comes from the benchmark's official repository.
The frozen code records cohort eligibility and disjoint development identities.

Start with the separate pilot for the selected study, using a different base:

```sh
python scripts/prepare_official_sources.py --base runtime/pilot
python scripts/run_experiment.py --base runtime/pilot --study e2-vision --pilot --clip-checkpoint /path/to/ViT-B-32.pt
python scripts/run_experiment.py --base runtime/main --study e1
```

`--study` selects `e1`, `e2-language`, `e2-vision`, `e3-language`, `e3-vision`,
`e3-read`, `e4-text`, `e4-vision` or `e4-robot`. `all` is sequential and includes
the robot arm, so its official environment/server must be available. Original
parameters and seed counts come from `code/ch8_study/protocol.json`. A run refuses to overwrite observations. The launcher makes
only recorded filesystem-path substitutions in a separate runtime copy.

## Robot policy and simulator

Use the official [RoboMME](https://github.com/RoboMME/robomme_benchmark) environment and
the [MME-VLA policy](https://huggingface.co/Yinpei/mme_vla_suite) recurrent-TTT
checkpoint `recurrent-ttt-context/79999` and the
[policy implementation](https://github.com/RoboMME/robomme_policy_learning), revision
`5db4d53ddb98c7f80cab08792dd53d985d712ab1` for the checkpoint. The original raw source bindings
and execution audit record the simulator/policy commits and checkpoint hashes.
The exact benchmark and policy commits are in `model_assets.lock.json`.
`--robot-root` specifies the directory with `benchmark/`, `policy/` and
`checkpoints/` in the original official layout. Run `robot_server.py` in the
policy's JAX environment using the path-only wrapper below, and execute the residual actor in the simulator
environment, sharing the local websocket port (`--robot-port`). Both scripts
and the isolated episode worker are included. Policy observations follow the
official benchmark interface. The completed 1,668 episodes can be replayed from records
without reinstalling the simulator.

```sh
python scripts/serve_robot.py --robot-root /path/to/robot_environment --out runtime/robot_server --port 18444
```

## E4 context and the additional VSR cohort

The `followup` package provides the E4 contextual reference and source admissions.
The `followup_v2` package provides the additional seed-7201 VSR cohort. Its protocol is distinct from the three-seed AG News/TREC/VSR study:

```sh
python scripts/run_followup.py --root runtime/e5a --protocol experiments/protocols/e5a_vision_selected.json -- tests
python scripts/run_followup.py --root runtime/e5a --protocol experiments/protocols/e5a_vision_selected.json -- prepare --modality vision
python scripts/run_followup.py --root runtime/e5a --protocol experiments/protocols/e5a_vision_selected.json -- qualify --modality vision
python scripts/run_followup.py --root runtime/e5a --protocol experiments/protocols/e5a_vision_selected.json -- calibrate --modality vision
python scripts/run_followup.py --root runtime/e5a --protocol experiments/protocols/e5a_vision_selected.json -- e5a --modality vision --seed 7201 --feedback verified
```

Qualification/admission must pass before protected transfer. Use all declared
seeds and feedback arms for a formal estimate. Model revisions, data identities,
candidate order, optimizer settings and analysis endpoints are protocol-bound.
Source-development observations select candidates before protected evaluation.

## Complete analysis

`code/ch8_study/analyze.py` can regenerate every grouped endpoint
from `results/raw/main/`, using the frozen NumPy interval implementation. The
default `scripts/replay_results.py` recomputes the principal paired contrasts
and checks the frozen-context comparison. `scripts/replay_e5a.py` verifies the 24 registered generator lineages and all paired mean/SD estimates.
`scripts/replay_reliability.py` verifies the six AG News/VSR reliability jobs and
the NLL decomposition. The additional VSR cohort uses `scripts/replay_e5a_7201.py`.

## Three-seed evidence reliability and generator transfer

The exact implementations are in `code/registered_studies/supplement_v3/` and
its pinned `followup_v2` dependency. The configuration is
`experiments/protocols/evidence_reliability_and_generator_transfer.json`.
The released observations use seeds 8201–8203, Qwen3-4B and Qwen2.5-VL-3B.

`python -m supplement_v3 --root RUN_ROOT COMMAND` exposes preparation, official
model verification, source-only calibration, reliability (`A`), generator
evolution and transfer (`B`), and analysis. Add `code/registered_studies` to
`PYTHONPATH`. The runtime root contains `protocol.json`, the prepared cohort,
and official model asset manifests. Model and dataset revisions are pinned in
the configuration, and the released `prepared/` records specify all identities
and image hashes. Inference uses the original external datasets and weights.
The [record inventory](../provenance/registered_results.json) binds the release
to 240 reliability units and 1,368 generator-transfer units.
