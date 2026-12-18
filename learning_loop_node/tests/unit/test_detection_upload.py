from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx
import pytest

from ...data_classes import (
    BoxDetection,
    ClassificationDetection,
    Context,
    Detections,
    Point,
    PointDetection,
    SegmentationDetection,
    Shape,
)
from ...enums import TrainerState
from ...globals import GLOBALS
from ...loop_communication import LoopCommunicator
from ...trainer.io_helpers import ActiveTrainingIO
from ...trainer.trainer_node import TrainerNode
from ..test_helper import serve_fake_loop
from ..trainer.testing_trainer_logic import TestingTrainerLogic

# pylint: disable=protected-access

CONTEXT = Context(organization='zauberzeug', project='demo')
DETECTIONS_PATH = f'/api/{CONTEXT.organization}/projects/{CONTEXT.project}/detections'
DETECTION_KEYS = ('box_detections', 'point_detections', 'segmentation_detections', 'classification_detections')


async def test_detections_without_anything_found_post_nothing_and_the_upload_completes(
        training_io: ActiveTrainingIO, loop: _FakeLoop):
    training_io.save_detections(_detections([False] * 250), 0)
    training_io.save_detections(_detections([False] * 3, start=250), 1)

    await training_io.upload_detetions()

    assert not loop.batches
    assert training_io.load_detections_upload_file_index() == 2
    assert training_io.load_detection_upload_progress() == 0


async def test_a_batch_posts_only_the_detections_that_found_something(training_io: ActiveTrainingIO, loop: _FakeLoop):
    detections = _detections([i % 2 == 1 for i in range(150)])
    training_io.save_detections(detections)

    await training_io.upload_detetions()

    assert loop.batches == [_found(detections[:100]), _found(detections[100:])]
    assert [len(batch) for batch in loop.batches] == [50, 25]
    assert loop.stored == _found(detections)


async def test_a_mask_a_point_or_a_classification_alone_is_posted(training_io: ActiveTrainingIO, loop: _FakeLoop):
    empty = _detections([False] * 6)
    empty[1].segmentation_detections = [SegmentationDetection(category_name='weed', shape=Shape(points=[Point(x=1, y=2)]),
                                                              model_name='1.2', confidence=.9, category_id='weed-id')]
    empty[3].point_detections = [PointDetection(category_name='weed', x=1, y=2, model_name='1.2', confidence=.9,
                                                category_id='weed-id')]
    empty[4].classification_detections = [ClassificationDetection(category_name='weed', model_name='1.2',
                                                                  confidence=.9, category_id='weed-id')]
    training_io.save_detections(empty)

    await training_io.upload_detetions()

    assert loop.batches == [[str(empty[i].image_id) for i in (1, 3, 4)]]


async def test_a_resumed_upload_resends_no_stored_batch(training_io: ActiveTrainingIO, loop: _FakeLoop,
                                                        caplog: pytest.LogCaptureFixture):
    first = _detections([i % 2 == 0 for i in range(100)])
    skipped = _detections([False] * 100, start=100)
    last = _detections([i % 3 == 0 for i in range(100)], start=200)
    training_io.save_detections(first + skipped + last)
    loop.answers = [200, 500]

    with pytest.raises(Exception, match='HTTP 500'):
        await training_io.upload_detetions()
    assert training_io.load_detection_upload_progress() == 200

    restarted = ActiveTrainingIO(training_io.training_folder, training_io.loop_communicator, CONTEXT)
    with caplog.at_level(logging.INFO):
        await restarted.upload_detetions()
    assert 'uploaded the 34 non-empty of 100 Detections' in caplog.messages
    await restarted.upload_detetions()  # as after another restart

    assert loop.batches == [_found(first), _found(last), _found(last)]
    assert loop.stored == _found(first + last)
    assert restarted.load_detections_upload_file_index() == 1
    assert restarted.load_detection_upload_progress() == 0


async def test_a_training_whose_model_found_nothing_moves_on_to_the_cleanup(trainer: TestingTrainerLogic,
                                                                             loop: _FakeLoop):
    trainer.active_training_io.save_detections(_detections([False] * 120))

    await trainer._perform_state('upload_detections', TrainerState.DetectionUploading, TrainerState.ReadyForCleanup,
                                 trainer.active_training_io.upload_detetions)

    assert trainer.training.training_state == TrainerState.ReadyForCleanup
    assert not trainer.errors.has_error_for('upload_detections')
    assert trainer.node.last_training_io.load().training_state == TrainerState.ReadyForCleanup
    assert not loop.batches


@pytest.fixture(name='loop')
def loop_fixture() -> _FakeLoop:
    return _FakeLoop()


@pytest.fixture(name='training_io')
async def training_io_fixture(tmp_path: Path, loop: _FakeLoop) -> AsyncIterator[ActiveTrainingIO]:
    communicator = LoopCommunicator()
    await serve_fake_loop(communicator, loop.handle)
    yield ActiveTrainingIO(str(tmp_path), communicator, CONTEXT)
    await communicator.shutdown()


@pytest.fixture(name='trainer')
async def trainer_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                          loop: _FakeLoop) -> AsyncIterator[TestingTrainerLogic]:
    """A trainer whose training has detected; its uploads go to the fake loop."""
    monkeypatch.setattr(GLOBALS, 'data_folder', str(tmp_path))
    trainer = TestingTrainerLogic()
    node = TrainerNode(name='test', trainer_logic=trainer, uuid='NODE-000-0000-0000-0000-000000000000')
    trainer._init_new_training(CONTEXT, {'categories': [], 'training_number': 0, 'model_variant': '',
                                         'hyperparameters': {}})
    trainer.training.training_state = TrainerState.Detected
    node.last_training_io.save(trainer.training)
    await serve_fake_loop(node.loop_communicator, loop.handle)
    yield trainer
    await node.loop_communicator.shutdown()


def _detections(found: Sequence[bool], start: int = 0) -> list[Detections]:
    """The Detections of consecutive images, one box where the model found something and nothing elsewhere."""
    return [Detections(image_id=f'00000000-0000-4000-8000-{start + i:012d}',
                       box_detections=[BoxDetection(category_name='weed', x=1, y=2, width=3, height=4,
                                                    model_name='1.2', confidence=.9, category_id='weed-id')]
                       if f else [])
            for i, f in enumerate(found)]


def _found(detections: list[Detections]) -> list[str]:
    """The image ids of the Detections that found something."""
    return [str(d.image_id) for d in detections if len(d)]


class _FakeLoop:
    """
    Stand in for the loop's detections endpoint.

    Like the loop, it answers a batch without any detection with 400; every other batch gets the next status
    in `answers`, or 200 once they run out. `batches` records the image ids of every posted batch, `stored`
    those of the batches answered with 200.
    """

    def __init__(self) -> None:
        self.answers: list[int] = []
        self.batches: list[list[str]] = []
        self.stored: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ('POST', DETECTIONS_PATH), request.url
        payload = json.loads(request.content)
        image_ids = [entry['image_id'] for entry in payload]
        self.batches.append(image_ids)
        if not any(entry[key] for entry in payload for key in DETECTION_KEYS):
            return httpx.Response(400, json={'detail': 'All detections must have the same model version'})
        status = self.answers.pop(0) if self.answers else 200
        if status == 200:
            self.stored += image_ids
        return httpx.Response(status, json='OK' if status == 200 else {'detail': 'database unavailable'})
