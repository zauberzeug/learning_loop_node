import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from ...data_classes import Context, Detections, Hyperparameter, ModelInformation
from ...enums import TrainerState
from ...globals import GLOBALS
from ...trainer.exceptions import TrainingRefusedError
from ...trainer.trainer_node import TrainerNode
from ..test_helper import condition
from ..trainer.testing_trainer_logic import TestingTrainerLogic

# pylint: disable=protected-access

CONTEXT = Context(organization='zauberzeug', project='demo')
INFERENCE_ID = 'c3a1e7f0-2d4b-4c8e-9f1a-5b6d7e8f9a0b'
MODEL_ID = '6f1c7a52-4b1e-4e0a-9d3f-2b8c5e7a9d10'
IMAGE_IDS = ['image-1', 'image-2', 'image-3']


class DetectingTrainer(TestingTrainerLogic):
    """Detects one empty result per image and remembers the model information it was given."""
    __test__ = False

    def __init__(self) -> None:
        super().__init__()
        self.inference_batch_size = 2
        self.model_informations: list[ModelInformation] = []

    async def _detect(self, model_information: ModelInformation, images: list[str],
                      model_folder: str) -> list[Detections]:
        self.model_informations.append(model_information)
        return [Detections(image_id=Path(image).stem) for image in images]


async def test_an_inference_detects_the_listed_images_uploads_them_and_is_cleared(trainer: DetectingTrainer):
    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})
    status = trainer.generate_status_for_loop('trainer', 'test')
    assert status.inference_id == INFERENCE_ID
    assert status.context == CONTEXT

    await condition(lambda: not trainer.inference_active, timeout=10, interval=0.05)

    trainer.node.data_exchanger.fetch_inference_image_uuids.assert_awaited_once_with(INFERENCE_ID)
    trainer.node.data_exchanger.download_model.assert_awaited_once()
    assert sorted(_uploaded_image_ids(trainer)) == IMAGE_IDS
    assert trainer.node.loop_communicator.post.await_args.args[0] == '/zauberzeug/projects/demo/detections'
    assert trainer.state == TrainerState.Idle
    assert trainer.generate_status_for_loop('trainer', 'test').inference_id is None
    assert not trainer.last_inference_io.exists()
    assert not os.path.exists(f'{GLOBALS.data_folder}/zauberzeug/demo/inferences/{INFERENCE_ID}')
    assert not trainer.training_slot.held


async def test_the_trainer_may_restart_after_an_inference(trainer: DetectingTrainer):
    trainer._may_restart = Mock()  # type: ignore[method-assign]  # exits with RESTART_AFTER_TRAINING

    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})
    await condition(lambda: not trainer.inference_active, timeout=10, interval=0.05)

    trainer._may_restart.assert_called_once_with()


async def test_the_inference_threshold_replaces_the_models(trainer: DetectingTrainer):
    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID, 'conf_threshold': 0.05})
    await condition(lambda: not trainer.inference_active, timeout=10, interval=0.05)

    assert {info.conf_threshold for info in trainer.model_informations} == {0.05}


async def test_without_a_threshold_the_model_keeps_its_own(trainer: DetectingTrainer):
    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})
    await condition(lambda: not trainer.inference_active, timeout=10, interval=0.05)

    assert {info.conf_threshold for info in trainer.model_informations} == {0.3}


async def test_an_inference_without_images_downloads_and_uploads_nothing(trainer: DetectingTrainer):
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(return_value=[])

    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})
    await condition(lambda: not trainer.inference_active, timeout=10, interval=0.05)

    trainer.node.data_exchanger.download_model.assert_not_awaited()
    trainer.node.loop_communicator.post.assert_not_awaited()
    assert not trainer.errors.errors


@pytest.mark.parametrize('config', [
    {'model_uuid': MODEL_ID},
    {'inference_uuid': INFERENCE_ID},
    {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID, 'conf_threshold': 1.5},
    {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID, 'conf_threshold': 'high'},
])
async def test_an_invalid_inference_is_rejected_and_sets_nothing_up(trainer: DetectingTrainer, config: dict):
    with pytest.raises(ValueError):
        await trainer.begin_inference(CONTEXT.organization, CONTEXT.project, config)

    assert not trainer.inference_active
    assert not trainer.last_inference_io.exists()
    assert not trainer.training_slot.held


async def test_an_inference_is_refused_while_a_training_runs(trainer: DetectingTrainer):
    trainer._init_new_training(CONTEXT, {'categories': [], 'training_number': 1, 'model_variant': '',
                                         'hyperparameters': {}})

    with pytest.raises(TrainingRefusedError):
        await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                      {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})
    assert not trainer.inference_active


async def test_a_training_is_refused_while_an_inference_runs(trainer: DetectingTrainer):
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(side_effect=OSError('loop unreachable'))
    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})

    with pytest.raises(TrainingRefusedError):
        await trainer.begin_training(CONTEXT.organization, CONTEXT.project,
                                     {'categories': [], 'training_number': 1, 'model_variant': '',
                                      'hyperparameters': {}})
    with pytest.raises(TrainingRefusedError):
        await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                      {'inference_uuid': 'another', 'model_uuid': MODEL_ID})
    await trainer.abort_inference()


async def test_an_aborted_inference_leaves_nothing_behind(trainer: DetectingTrainer):
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(side_effect=OSError('loop unreachable'))
    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})
    await condition(lambda: trainer.errors.has_error_for('detecting'), timeout=5, interval=0.05)

    await trainer.abort_inference()

    assert not trainer.inference_active
    assert trainer.state == TrainerState.Idle
    assert not trainer.last_inference_io.exists()
    assert not os.path.exists(f'{GLOBALS.data_folder}/zauberzeug/demo/inferences/{INFERENCE_ID}')
    assert not trainer.training_slot.held


async def test_a_stop_or_an_abort_of_a_training_leaves_the_inference_alone(trainer: DetectingTrainer):
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(side_effect=OSError('loop unreachable'))
    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})

    await trainer.stop()
    await trainer.abort()

    assert trainer.inference_active
    await trainer.abort_inference()


async def test_an_inference_interrupted_by_a_restart_is_resumed(trainer: DetectingTrainer):
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(side_effect=OSError('loop unreachable'))
    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID, 'conf_threshold': 0.5})
    await condition(lambda: trainer.errors.has_error_for('detecting'), timeout=5, interval=0.05)
    trainer.shutdown_event.set()
    await trainer.abort_inference()  # as a shutdown does: the inference stays on disk
    assert trainer.last_inference_io.exists()

    trainer.shutdown_event.clear()
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(return_value=IMAGE_IDS)
    assert await trainer.try_continue_run_if_incomplete()
    assert trainer.inference.id == INFERENCE_ID
    await condition(lambda: not trainer.inference_active, timeout=10, interval=0.05)

    assert {info.conf_threshold for info in trainer.model_informations} == {0.5}
    assert sorted(_uploaded_image_ids(trainer)) == IMAGE_IDS


async def test_a_training_ends_after_its_model_upload_without_detecting(trainer: DetectingTrainer):
    trainer._init_new_training(CONTEXT, {'categories': [], 'training_number': 1, 'model_variant': '',
                                         'hyperparameters': {}})
    trainer.training.training_state = TrainerState.TrainModelUploaded

    trainer._begin_training_task()
    await condition(lambda: trainer._training is None, timeout=5, interval=0.05)

    trainer.node.data_exchanger.download_model.assert_not_awaited()
    trainer.node.loop_communicator.post.assert_not_awaited()


@pytest.mark.parametrize('state', [TrainerState.Detecting, TrainerState.Detected, TrainerState.DetectionUploading])
async def test_a_training_saved_while_detecting_ends_after_a_restart(trainer: DetectingTrainer, state: TrainerState):
    """An older node detected at the end of a training; a training it saved in one of those states just ends."""
    trainer._init_new_training(CONTEXT, {'categories': [], 'training_number': 1, 'model_variant': '',
                                         'hyperparameters': {}})
    trainer.training.training_state = state
    trainer.last_training_io.save(trainer.training)
    trainer._training = None

    assert await trainer.try_continue_run_if_incomplete()
    await condition(lambda: trainer._training is None, timeout=5, interval=0.05)

    assert not trainer.last_training_io.exists()
    trainer.node.loop_communicator.post.assert_not_awaited()


async def test_an_inference_runs_with_the_hyperparameters_of_its_models_training(trainer: DetectingTrainer,
                                                                                 monkeypatch: pytest.MonkeyPatch):
    declared = [Hyperparameter(name='detect_nms_iou_thres', type='float', default=0.45),
                Hyperparameter(name='resolution', type='int', default=832, default_by_variant={'large': 1280})]
    monkeypatch.setattr(DetectingTrainer, 'provided_hyperparameters', property(lambda _: declared))
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(side_effect=OSError('loop unreachable'))

    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID, 'model_variant': 'large',
                                   'hyperparameters': {'detect_nms_iou_thres': '0.6', 'epochs': 3}})

    assert trainer.hyperparameters == {'detect_nms_iou_thres': 0.6, 'resolution': 1280, 'epochs': 3}
    assert trainer.last_inference_io.load().hyperparameters == trainer.hyperparameters
    await trainer.abort_inference()


async def test_a_misfit_hyperparameter_of_the_model_stays_as_it_is_and_the_others_are_coerced(
        trainer: DetectingTrainer, monkeypatch: pytest.MonkeyPatch):
    declared = [Hyperparameter(name='flip', type='bool', default=True),
                Hyperparameter(name='detect_nms_iou_thres', type='float', default=0.45, minimum=0, maximum=1)]
    monkeypatch.setattr(DetectingTrainer, 'provided_hyperparameters', property(lambda _: declared))
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(side_effect=OSError('loop unreachable'))

    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID,
                                   'hyperparameters': {'flip': 'false', 'detect_nms_iou_thres': 1.5}})

    assert trainer.hyperparameters == {'flip': False, 'detect_nms_iou_thres': 1.5}
    await trainer.abort_inference()


async def test_an_inference_whose_setup_fails_holds_nothing(trainer: DetectingTrainer,
                                                            monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(trainer.last_inference_io, 'save', Mock(side_effect=OSError('disk full')))

    with pytest.raises(OSError):
        await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                      {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})

    assert not trainer.inference_active
    assert not trainer.training_slot.held


async def test_an_aborted_inference_may_restart_the_trainer(trainer: DetectingTrainer):
    trainer._may_restart = Mock()  # type: ignore[method-assign]  # exits with RESTART_AFTER_TRAINING
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(side_effect=OSError('loop unreachable'))
    await trainer.begin_inference(CONTEXT.organization, CONTEXT.project,
                                  {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})
    await condition(lambda: trainer.errors.has_error_for('detecting'), timeout=5, interval=0.05)

    await trainer.abort_inference()  # waiting for the retry, outside of any state

    trainer._may_restart.assert_called_with()


def _uploaded_image_ids(trainer: DetectingTrainer) -> list[str]:
    return [d['image_id'] for call in trainer.node.loop_communicator.post.await_args_list for d in call.kwargs['json']]


@pytest.fixture(name='trainer')
async def trainer_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[DetectingTrainer]:
    """A trainer whose loop lists three images and serves a model with a confidence threshold of 0.3."""
    monkeypatch.setattr(GLOBALS, 'data_folder', str(tmp_path))
    trainer = DetectingTrainer()
    node = TrainerNode(name='test', trainer_logic=trainer, uuid='NODE-000-0000-0000-0000-000000000000')
    node.send_status = AsyncMock()  # type: ignore[method-assign]

    async def download_model(target_folder: str, *_) -> list[str]:
        model = {'id': MODEL_ID, 'host': None, 'organization': 'zauberzeug', 'project': 'demo', 'version': '1.1',
                 'conf_threshold': 0.3}
        with open(f'{target_folder}/model.json', 'w') as f:
            json.dump(model, f)
        return [f'{target_folder}/model.json']

    async def download_images(image_ids: list[str], image_folder: str) -> None:
        for image_id in image_ids:
            Path(image_folder, f'{image_id}.jpg').write_bytes(b'')

    exchanger = node.data_exchanger
    exchanger.fetch_inference_image_uuids = AsyncMock(return_value=IMAGE_IDS)  # type: ignore[method-assign]
    exchanger.download_model = AsyncMock(side_effect=download_model)  # type: ignore[method-assign]
    exchanger.download_images = AsyncMock(side_effect=download_images)  # type: ignore[method-assign]
    node.loop_communicator.post = AsyncMock(return_value=AsyncMock(status_code=200))  # type: ignore[method-assign]
    yield trainer
    await trainer.abort_inference()
    await node.loop_communicator.shutdown()
