# AI Agent Guidelines for the Learning Loop Node Library

`learning_loop_node` is the **public Python library** every node uses to talk to the
[Learning Loop](https://learning-loop.ai). Four node types build on it: Trainer, Detector,
Annotator and Converter. It is published to PyPI, so its public surface is an API that the
Learning Loop backend and every node repository depends on — `../yolov5_node` is the public one.

For coding standards see [CONTRIBUTING.md](CONTRIBUTING.md). [README.md](README.md) documents the
environment variables, the node types and how to write a node against them.

## Layout

- `learning_loop_node/` — the library itself: `node.py` and `rest.py` for the shared node
  machinery, `trainer/`, `detector/`, `annotation/` for the per-type base logic, `data_classes/`
  and `enums/` for the wire types, `loop_communication.py` and `data_exchanger.py` for the
  loop-facing HTTP and socket.io traffic.
- `learning_loop_node/tests/` — `annotator`, `detector`, `trainer` and `general` suites.
- `mock_trainer/`, `mock_detector/`, `mock_annotator/` — reference implementations with their own
  tests. They are what `loop`'s CI runs against, so they are also the best template for a new node.
- `demo_segmentation_tool/` — a worked annotator example.

## Architecture

Every node is a `FastAPI` subclass (`node.py`): its lifespan connects to the loop and starts a
`repeat_loop` that calls the subclass' `on_repeat` every `repeat_loop_cycle_sec` (5 s) — that loop,
not an event handler, is what drives status reporting, model updates and training continuation.
Subclasses implement `on_startup`, `on_shutdown`, `on_repeat` and `register_sio_events`.

Nodes communicate with the loop via one or both of two channels:
- `LoopCommunicator` (httpx and login cookies) for the REST API
-  A socket.io client for status updates and loop-issued commands.
A `DataExchanger` sits on top of the communicator to move images and model zips

- **Trainer** — `TrainerLogicGeneric._training_loop` is a state machine over `TrainerState`
  (`enums/trainer.py`): download data → download base model → train → sync confusion matrix →
  upload model and its training results (`trainer/training_results.py`) → cleanup. `_perform_state` wraps each step: an
  ordinary exception records the error and rewinds to the previous state (retried after a growing
  wait), a `CriticalError` jumps to `ReadyForCleanup`. Every transition is persisted through
  `LastTrainingIO`, so `try_continue_run_if_incomplete` resumes an interrupted training after a
  restart. The loop starts a training via the `begin_training` sio event, whose acknowledgement is
  a `SocketResponse` (`ensure_socket_response` wraps every handler): the trainer confirms the
  training or refuses it with an error, and a refused training has set nothing up. Every trainer
  declares the hyperparameters it accepts (`provided_hyperparameters`); `trainer/hyperparameters.py`
  resolves the sent values when a training begins or resumes, and a value that does not fit fails a
  new training rather than refusing it. The loop's
  `stop_training` (`stop`) acts only in `TrainingRunning` and does nothing in any other state;
  `abort_training` (`abort`) cancels the task in any state, as a shutdown does. `TrainerLogic`
  stops a running training by ending its training process, so the remaining states upload the
  model; a training process that fails after a stop is not retried but winds down with the model
  it has. Before that process has started, and in a trainer without one, a stop aborts. A
  concrete `TrainerLogic` implements `_train`, `_detect`, `_get_new_best_training_state`,
  `_on_metrics_published`, `_get_latest_model_files` and `_clear_training_data`; `TrainerLogic` adds an `Executor` for
  trainers that shell out to a training process. `trainer/training_slot.py` is the right to use
  the GPU when several trainers share one (`TRAINING_SLOT_LOCK`, an `flock` on a mounted file):
  `begin_training` takes it before setting anything up and refuses the training if a sibling holds
  it, `_run` releases it after the state machine, and `state` reports `blocked` while a sibling holds
  it and there is no training. Only a training resumed after a restart waits for the slot, since
  nobody is there to hear a refusal; it reports `waiting_for_slot`, never `blocked`: the loop ends a
  training on `blocked` just as on `idle`, because a waiting sibling usually grabs the freed slot
  before the finished trainer's next status report. Without the variable the slot is always free.
  A training never detects. Detecting is a job of its own, an **inference** (`data_classes/inference.py`):
  the loop starts it with `begin_inference` (`inference_uuid`, `model_uuid`, optional `conf_threshold`
  that replaces the model's, and the `hyperparameters` and `model_variant` of the model's training, which
  `self.hyperparameters` returns while the inference runs) and ends it with `abort_inference`. A node runs either one training or one
  inference, each refuses the other, and an inference takes the training slot too. `_inference_loop`
  goes `initialized` → `detecting` → `detected` → `detection_uploading` → `ready_for_cleanup` through the
  same `_perform_state`; `_do_detections` asks the loop which images to detect
  (`GET .../inferences/{uuid}/image_ids`), so the node never decides that itself, saves the detections in
  numbered files (`InferenceIO`) and uploads them only after all are detected. `TrainerLogic._do_detections`
  downloads the model into the inference folder and calls the node's `_detect` per batch; a
  `TrainerLogicGeneric` subclass without an `Executor` implements `_do_detections` itself. A cancelled
  `Executor.wait` terminates its process, so an aborted job leaves nothing running on the GPU. `LastInferenceIO` keeps the
  inference on disk, so a restart resumes it; an abort deletes it and its folder, and detections already
  uploaded stay in the loop. The status names the running inference in `inference_id`.
- **Detector** — Detectors are rolled out on user machines and thus kept very simple -> `needs_login=False, needs_sio=False`. In the loop have few non-destructive capabilities and sio has shown to cause traffic spikes when trying to reconnect on bad connections.
  It *hosts* a socket.io server for its own clients and polls
  `/{org}/projects/{project}/deployment/target` over REST in `on_repeat` instead. `_DetectorState`
  (`_Initializing` / `_Updating` / `_ActiveDetector`) models the model swap: download to
  `models/<version>`, build a `DetectorLogic` through the factory, then swap atomically so the old
  model keeps serving until the new one is ready (unless `EXCLUSIVE_MODEL_BUILD` frees VRAM first).
  `OperationMode` gates whether updates may happen at all. Detections flow through
  `RelevanceFilter`, which writes selected images to the `Outbox` on disk; a separate upload process
  drains it.
- **Annotator** — thin: it forwards the loop frontend's `handle_user_input` events into
  `AnnotatorLogic` and keeps a per-frontend history.

`trainer/subprocess.py`, `trainer/batch_size.py` and `trainer/metrics.py` hold the parts of a
trainer that are not framework-specific. `iterator_cpu_bound` runs a training generator in a
spawned process and yields its progress through a `maxsize=1` queue, so the event loop stays
responsive, CUDA state stays out of the node process, and the training can never run more than
one item ahead of the bookkeeping. `find_batch_size` probes for the largest batch that fits,
around a `fits` predicate the trainer supplies — none of it imports torch, so a node brings its
own way of running a step. It ports the `binsearch` mode of Lightning's `BatchSizeFinder`: it
doubles until a size does not fit and then bisects between it and the last that did. Lightning's
own margin on the result is left out, because the probe already reserves `SAFETY_MARGIN`.
`macro_f1` scores the confusion matrix
`_get_new_best_training_state` returns.

`trainer/validation_set.py` decides which images a training selects its models on. A node always
selects on `Training.val_images()`, which falls back to the test images when the training has no
`val` images, and reads `Training.test_images()` only for the counts it reports. A node reads its
splits through these accessors and never filters `image_data` on `set` itself. `_prepare` fails a
training when one of them is empty; a node that filters them further needs to check its own sets.

`compute_validation_set` is a hyperparameter the library reads itself, like `max_batch_size`, so neither
counts as undeclared; a trainer lists `COMPUTE_VALIDATION_SET_HYPERPARAMETER` among its own so the loop
offers it as a switch.

`trainer/cuda.py` is the one exception to that framework independence, and holds everything
about a batch-size probe that torch has to answer. `limit_cuda_memory` turns a `--vram-limit-gb`
setting into the cap that holds the process to it and remembers it as the budget a probe in the
same process measures against (`usable_memory_bytes`), so no probe takes the value as a parameter;
capping an allocator has no NVML equivalent.

`measure_batch_size` is what every trainer calls, whatever shape its hyperparameters have: it
takes the requested size as an `int`, so a node parsing into a dataclass enters the same door as
one keeping a dict. `max_batch_size` — the hyperparameter named by the `REQUESTED_BATCH_SIZE`
constant and read through `requested_batch_size`, so every node agrees on the spelling — is the
largest batch the training may use, and it is measured rather than trusted: a size that fits is
used as named, whether or not it is a power of two, and one that does not becomes the largest
size below it that does. A training that starts small beats one that runs out of memory partway
through. The settled size is returned and **not** stored anywhere the next measurement
would read it: a trainer reports it as `batch_size`, never under `max_batch_size`, because the
node saves the hyperparameters with the training (`LastTrainingIO`) and a training resumed after a
restart reads them back — it would otherwise take its first run's measurement as its bound instead
of measuring again. The loop does not hand reported values to a later training: it builds each one
from the project configuration and the job's override, taking only `resolution` from a base
training.

The trainer hands `measure_batch_size` a factory for a `ProbeStep`, not a built step: the library
checks for a card, reserves the safety margin, builds the step, searches, calls its `release` and
holds the only reference to it, so the throwaway model cannot stay on the card for a training
that follows in the same process. A step implements `train_step` and `val_step`, both abstract, so
no node can leave out a part of the training cycle. A trial is `steps_per_trial` training steps
(`DEFAULT_STEPS_PER_TRIAL`, 4) followed by one validation step, and a size fits only if all of
them do: some trainings reach their peak only after the first step. `on_out_of_memory` is how a
step that builds a throwaway model drops an optimizer's gradients after a failed trial, and
`release` how one that moved the real model aside puts it back. `minimum` is for a step that
cannot run on a single sample at all — BatchNorm over a 1x1 feature map, or a training whose
validation halves the batch. It is tried as named and wins over a smaller requested size, with a
warning.

`probe_batch_size` is the same probe for a pass with no requested size — a detection pass, bounded
by how many images there are — and takes a plain callable and a limit. Both probes try the
bound they are given as named. A node does not compose `reserve_margin`, `measured_fits`
and `find_batch_size` itself; they are the pieces both are built from. `measured_fits`
is where an out-of-memory failure is told from a bug — both arrive as the same exception types,
and a probe that confuses them reports the smallest batch size as the card's fault.

A trainer that probes opts into the budget flag with `node_parser(vram_limit=True)`, which adds
`--vram-limit-gb` / `VRAM_LIMIT_GB`. The cap does not survive a spawn, so a script the trainer
spawns declares the same flag with `add_vram_limit_argument`, and the node passes the value on
explicitly; that script calls `limit_cuda_memory` itself.

It imports torch, the package does **not** declare it, and only a trainer imports the module — so
the library keeps working where nothing trains. Its unit test installs a stand-in under the name
`torch`, which covers the arithmetic, the guards and the search; whether the cap holds, and what
a real step costs, can only be seen on a card.

`trainer/dataloader.py` decides how many dataloader workers a training runs. A trainer opts in
with `node_parser(dataloader_workers=True)` (`--dataloader-workers` / `DATALOADER_WORKERS`,
defaulting to what the CPUs available to the container allow) and passes the value on to its
loaders, and to a script it spawns, as it does the VRAM limit.

`helpers/entrypoint.py` holds what every node's `main.py` repeats: `node_parser` builds a
configargparse parser with `--host`/`--port`, `run_node` starts uvicorn. A setting is a flag
*and* an environment variable from one declaration — `--conf-threshold` reads
`CONF_THRESHOLD`. The exception is `--host`/`--port`, which read `NODE_HOST`/`NODE_PORT`: the
bare `HOST` already means the loop's address, and a node adopting it would hand it to uvicorn
and fail to bind. A node that used to require a prefix passes `legacy_env_prefix`, and the
prefixed names keep working with a warning.

`detector/postprocess.py` and `detector/geometry.py` hold the parts of a detector that do *not*
depend on the model: confidence filtering, per-class NMS, box/point clipping, and turning
predictions into the loop's dataclasses. A node should import them rather than write its own —
every node repository had grown its own drifting copy, which is why they live here. Note the two
containers: `to_image_metadata` builds what a **detector** node reports, `to_detections` what a
**trainer**'s auto-detection pass reports. Both go through one routine, so the two paths cannot
drift apart again.

A detector filters at `model_info.conf_threshold`. `_build_and_swap_detector` hands the factory
the node's `conf_threshold` there when one is set (`--conf-threshold`, declared by
`node_parser(conf_threshold=True)`);

All node state lives under `GLOBALS.data_folder` (`DATA_FOLDER`, default `/data`): `uuids.json`
(the node uuid is derived from its name and reused across restarts), `models/` plus the
`current_model` symlink, `outbox/`, and the per-project training folders.

## Running and testing

The `unit` suite is self-contained — no Learning Loop, no credentials, no network — so it is the
one to run while iterating, and the one CI gates the others on:

```bash
python -m pytest learning_loop_node/tests/unit -v
```

Every other suite talks to a real Learning Loop instance and reads its credentials from a local
`.env` (`LOOP_HOST`, `LOOP_USERNAME`, `LOOP_PASSWORD`). Without a reachable loop those cannot pass —
do not treat their failure as a regression you introduced.

```bash
./run_tests.sh              # all suites
./run_tests.sh <filter>     # passed to pytest as -k
```

Each suite carries its own `pytest.ini` (that is where `asyncio_mode = auto` comes from), so always
run pytest with a path inside one suite — a bare `pytest` from the repository root picks up no
config and the async tests error out:

```bash
python -m pytest learning_loop_node/tests/trainer -v                     # one suite
python -m pytest learning_loop_node/tests/trainer/test_errors.py -v      # one file
python -m pytest learning_loop_node/tests/trainer -v -k <test_name>      # one test
```

An autouse fixture repoints `GLOBALS.data_folder` at `/tmp/learning_loop_lib_data` and wipes it
around every test, so tests never touch `/data`. The suites that talk to the loop generate and
delete their own projects there (`general` per test, `detector` and `trainer` once per session
through `test_helper.suite_project`); the detector suite starts the node in a forked uvicorn
process on `GLOBALS.detector_port`. A suite that creates a project on the loop declares its bare
name in `test_helper.py` and builds the real name with `test_helper.project_name`, so every CI job
gets its own copy and the cleanup step can sweep it. Other repositories sweep their own test
projects by calling `.github/workflows/cleanup-test-projects.yml` with their bare names.

There is no `.pre-commit-config.yaml` here and no ruff in the project environment. Lint with:

```bash
uvx ruff check .
```

A clean tree already reports several hundred ruff findings, so a clean run is not a reachable goal.
Compare the count on the files you touched, before and after.

`.github/workflows/pytest.yml` runs the suites (the `unit` job first, without secrets),
`publish.yml` releases to PyPI on a tagged release.

## Working in this repository

- **This is a library — declaring a dependency is part of its API.** Before removing or loosening
  one, grep every consuming repository checked out beside this one for the package: a consumer that
  imports it without declaring it inherits it from here and breaks when it goes away.
- **Renaming or reshaping anything exported** breaks those repositories. Say so in the pull request
  and check whether a companion change is needed there.
- Bump `version` in `pyproject.toml` for a release; the trainer nodes pin the library version in
  their image tags (`A.B.C-nlvX.Y.Z`).
