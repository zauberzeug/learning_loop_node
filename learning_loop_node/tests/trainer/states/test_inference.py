"""An inference against the suite's project on a real loop: model 1.1 is downloaded and the detections uploaded.

The loop lists an inference's images only for an inference it created, so these tests list the project's images.
"""
import asyncio
from unittest.mock import AsyncMock

from ....data_classes import BoxDetection, Context, Detections, Inference
from ....enums import TrainerState
from ....helpers.misc import create_project_folder
from ....trainer.io_helpers import InferenceIO
from ...test_helper import TRAINER_PROJECT, condition, get_dummy_detections, project_name
from ..testing_trainer_logic import TestingTrainerLogic

# pylint: disable=protected-access

PROJECT = project_name(TRAINER_PROJECT)
MODEL_ID = '00000000-0000-0000-0000-000000000011'  # model 1.1, the same id in every generated project
INFERENCE_ID = '1a2b3c4d-0000-4000-8000-000000000001'


async def test_an_inference_detects_and_uploads(test_initialized_trainer: TestingTrainerLogic):
    trainer = _without_training(test_initialized_trainer)
    image_ids = await _list_project_images(trainer)
    assert image_ids

    await trainer.begin_inference('zauberzeug', PROJECT, {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})
    await condition(lambda: not trainer.inference_active, timeout=30, interval=0.05)

    assert not trainer.errors.errors
    trainer.node.data_exchanger.fetch_inference_image_uuids.assert_awaited_with(INFERENCE_ID)
    assert not trainer.last_inference_io.exists()


async def test_a_model_that_cannot_be_downloaded_keeps_the_inference_waiting(test_initialized_trainer: TestingTrainerLogic):
    trainer = _without_training(test_initialized_trainer)
    await _list_project_images(trainer)

    await trainer.begin_inference('zauberzeug', PROJECT, {'inference_uuid': INFERENCE_ID,
                                                          'model_uuid': '00000000-0000-0000-0000-000000000000'})
    await condition(lambda: trainer.errors.has_error_for('detecting'), timeout=10, interval=0.05)

    assert trainer.inference.state == TrainerState.Initialized
    assert trainer.last_inference_io.load().state == TrainerState.Initialized
    await trainer.abort_inference()


async def test_the_detections_are_uploaded_file_by_file(test_initialized_trainer: TestingTrainerLogic):
    trainer = _without_training(test_initialized_trainer)
    image_ids = await _list_project_images(trainer)
    _set_up_inference(trainer)
    detection = Detections(image_id=image_ids[0], box_detections=[
        BoxDetection(category_name='some_category_name', x=1, y=2, width=30, height=40, model_name='1.2',
                     confidence=.99, category_id=None)])
    trainer.inference_io.save_detections([detection] * 3, 0)
    trainer.inference_io.save_detections([detection] * 2, 1)

    await trainer.inference_io.upload_detections()

    assert trainer.inference_io.load_detections_upload_file_index() == 2
    assert trainer.inference_io.load_detection_upload_progress() == 0


async def test_an_upload_the_loop_refuses_is_retried(test_initialized_trainer: TestingTrainerLogic):
    trainer = _without_training(test_initialized_trainer)
    _set_up_inference(trainer, project='some_bad_project', state=TrainerState.Detected)
    trainer.inference_io.save_detections([get_dummy_detections()])

    await trainer._perform_state('upload_detections', TrainerState.DetectionUploading, TrainerState.ReadyForCleanup,
                                 trainer.inference_io.upload_detections)

    assert trainer.errors.has_error_for('upload_detections')
    assert trainer.inference.state == TrainerState.Detected


async def test_an_inference_can_be_aborted_while_uploading(test_initialized_trainer: TestingTrainerLogic):
    trainer = _without_training(test_initialized_trainer)
    _set_up_inference(trainer, state=TrainerState.Detected)
    trainer.inference_io.save_detections([get_dummy_detections()] * 500)
    upload = asyncio.Event()

    async def slow_post(*_args, **_kwargs):
        upload.set()
        await asyncio.sleep(10)
    trainer.node.loop_communicator.post = slow_post  # type: ignore[method-assign]
    trainer._begin_inference_task()
    await asyncio.wait_for(upload.wait(), timeout=5)

    await trainer.abort_inference()

    assert not trainer.inference_active
    assert not trainer.last_inference_io.exists()


def _without_training(trainer: TestingTrainerLogic) -> TestingTrainerLogic:
    trainer._training = None
    trainer._active_training_io = None
    return trainer


async def _list_project_images(trainer: TestingTrainerLogic) -> list[str]:
    """Let the trainer's inference list the images of the suite's project."""
    trainer.node.data_exchanger.set_context(Context(organization='zauberzeug', project=PROJECT))
    image_ids = await trainer.node.data_exchanger.fetch_image_uuids()
    trainer.node.data_exchanger.fetch_inference_image_uuids = AsyncMock(  # type: ignore[method-assign]
        return_value=image_ids)
    return image_ids


def _set_up_inference(trainer: TestingTrainerLogic, *, project: str = PROJECT,
                      state: TrainerState = TrainerState.Initialized) -> None:
    """An inference as `begin_inference` sets it up, in `state`, without starting its task."""
    context = Context(organization='zauberzeug', project=project)
    inference = Inference.generate_inference(create_project_folder(context), context,
                                             {'inference_uuid': INFERENCE_ID, 'model_uuid': MODEL_ID})
    inference.state = state
    trainer._inference = inference
    trainer._inference_io = InferenceIO(inference.inference_folder, trainer.node.loop_communicator, context)
    trainer.last_inference_io.save(inference)
