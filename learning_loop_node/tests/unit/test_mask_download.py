"""The ground-truth masks a trainer downloads with its training data, from a fake loop."""
import io
import logging
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from PIL import Image

from ...data_classes import Context
from ...data_classes.training import mask_filename
from ...data_exchanger import DataExchanger
from ...enums import TrainerState
from ...globals import GLOBALS
from ...loop_communication import LoopCommunicator
from ...trainer.downloader import TrainingsDownloader
from ...trainer.trainer_node import TrainerNode
from ..trainer.testing_trainer_logic import TestingTrainerLogic

# pylint: disable=protected-access

CONTEXT = Context(organization='zauberzeug', project='demo')
TRAINING_NUMBER = 7
WITH_MASK = '3f2b8c5e-7a9d-4e0a-9d3f-6f1c7a524b1e'
ALSO_WITH_MASK = '5e7a9d3f-2b8c-4e0a-9d10-6f1c7a524b1e'
WITHOUT_MASK = '9d106f1c-7a52-4b1e-8e0a-2b8c5e7a9d3f'
FROM_AN_OLDER_LOOP = '7a524b1e-9d10-4f1c-8e0a-3f2b8c5e7a9d'  # its JSON has no `mask_updated` at all
MASK_UPDATED = '2026-12-17T21:00:00.123456'
CHANGED_MASK_UPDATED = '2026-12-18T08:30:00.654321'


class FakeLoop:
    """Serves the images of a training, their JSON and the masks it is given, and records every path asked for."""

    def __init__(self, images: list[dict]) -> None:
        self.images = images
        self.masks: dict[str, tuple[int, bytes]] = {}
        self.missing_images: set[str] = set()  # their JSON is served, the image itself is not
        self.requested: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix(f'/api/{CONTEXT.organization}/projects/{CONTEXT.project}')
        self.requested.append(path)
        if path == f'/trainings/{TRAINING_NUMBER}/image_ids':
            return httpx.Response(200, json={'image_ids': [image['id'] for image in self.images]})
        if path == '/images':
            ids = request.url.params['ids'].split(',')
            return httpx.Response(200, json={'images': [image for image in self.images if image['id'] in ids]})
        image_id, resource = path.removeprefix('/images/').split('/')
        if resource == 'main' and image_id not in self.missing_images:
            return httpx.Response(200, content=_jpeg())
        if resource == 'mask' and image_id in self.masks:
            status, content = self.masks[image_id]
            return httpx.Response(status, content=content)
        return httpx.Response(404, text='not found')

    @property
    def mask_requests(self) -> list[str]:
        return sorted(path for path in self.requested if path.endswith('/mask'))


async def test_only_the_images_with_a_mask_get_their_mask_downloaded(tmp_path: Path):
    loop = FakeLoop([_image(WITH_MASK, MASK_UPDATED), _image(WITHOUT_MASK, None),
                     _image_of_an_older_loop(FROM_AN_OLDER_LOOP)])
    loop.masks[WITH_MASK] = (200, _png())

    image_data, skipped = await _download(loop, tmp_path)

    assert loop.mask_requests == [f'/images/{WITH_MASK}/mask']
    assert _files(tmp_path / 'masks') == [_mask_name(WITH_MASK)]
    assert (tmp_path / 'masks' / _mask_name(WITH_MASK)).read_bytes() == _png()
    assert [image['id'] for image in image_data] == [WITH_MASK, WITHOUT_MASK, FROM_AN_OLDER_LOOP]
    assert skipped == 0


async def test_a_training_without_masks_downloads_exactly_what_it_did_before(tmp_path: Path):
    images = [_image(WITHOUT_MASK, None), _image_of_an_older_loop(FROM_AN_OLDER_LOOP)]
    before = FakeLoop(images)
    image_data_before, _ = await _download(before, tmp_path / 'before', with_masks=False)

    after = FakeLoop(images)
    image_data_after, _ = await _download(after, tmp_path / 'after')

    assert after.requested == before.requested
    assert not after.mask_requests
    assert image_data_after == image_data_before
    assert not (tmp_path / 'after' / 'masks').exists()


@pytest.mark.parametrize('content', [
    pytest.param(lambda: b'no png at all', id='garbage'),
    pytest.param(lambda: _png(mode='RGB'), id='three channels'),
    pytest.param(lambda: _png()[:-30], id='truncated'),
    pytest.param(lambda: _jpeg(mode='L'), id='a jpeg'),
])
async def test_an_image_with_an_invalid_mask_is_skipped(tmp_path: Path, caplog: pytest.LogCaptureFixture,
                                                        content: Callable[[], bytes]):
    loop = FakeLoop([_image(WITH_MASK, MASK_UPDATED), _image(ALSO_WITH_MASK, MASK_UPDATED)])
    loop.masks[WITH_MASK] = (200, content())
    loop.masks[ALSO_WITH_MASK] = (200, _png())

    with caplog.at_level(logging.ERROR):
        image_data, skipped = await _download(loop, tmp_path)

    assert _files(tmp_path / 'masks') == [_mask_name(ALSO_WITH_MASK)]
    assert f'Invalid mask for image {WITH_MASK}' in caplog.text
    assert [image['id'] for image in image_data] == [ALSO_WITH_MASK]
    assert skipped == 1


@pytest.mark.parametrize('status', [404, 500])
async def test_an_image_whose_mask_the_loop_does_not_serve_is_skipped(tmp_path: Path, caplog: pytest.LogCaptureFixture,
                                                                      status: int):
    loop = FakeLoop([_image(WITH_MASK, MASK_UPDATED), _image(ALSO_WITH_MASK, MASK_UPDATED)])
    loop.masks[WITH_MASK] = (status, b'gone')
    loop.masks[ALSO_WITH_MASK] = (200, _png())

    with caplog.at_level(logging.WARNING):
        image_data, skipped = await _download(loop, tmp_path)

    assert _files(tmp_path / 'masks') == [_mask_name(ALSO_WITH_MASK)]
    assert f'bad status code {status}' in caplog.text
    assert '1 of 2 masks could not be downloaded' in caplog.text
    assert [image['id'] for image in image_data] == [ALSO_WITH_MASK]
    assert skipped == 1


async def test_a_training_fails_when_none_of_its_masks_could_be_downloaded(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch):
    loop = FakeLoop([_image(WITH_MASK, MASK_UPDATED), _image(ALSO_WITH_MASK, MASK_UPDATED),
                     _image(WITHOUT_MASK, None, image_set='test')])
    loop.masks[WITH_MASK] = (500, b'down')

    trainer, _ = await _prepare_training(MaskTrainer(), tmp_path, monkeypatch, loop)

    assert trainer.training.training_state == TrainerState.ReadyForCleanup
    assert trainer.errors.errors['prepare'] == 'none of the 2 masks could be downloaded'


async def test_a_failed_download_among_cached_masks_skips_only_its_image(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch):
    await _prepare_training(MaskTrainer(), tmp_path, monkeypatch)  # caches the mask of WITH_MASK
    loop = FakeLoop([_image(WITH_MASK, MASK_UPDATED), _image(ALSO_WITH_MASK, MASK_UPDATED),
                     _image(WITHOUT_MASK, None, image_set='test')])
    loop.masks[ALSO_WITH_MASK] = (500, b'down')

    trainer, _ = await _prepare_training(MaskTrainer(), tmp_path, monkeypatch, loop)

    assert trainer.training.training_state == TrainerState.DataDownloaded
    assert not trainer.errors.has_error_for('prepare')
    assert loop.mask_requests == [f'/images/{ALSO_WITH_MASK}/mask']
    assert trainer.training.image_ids() == [WITH_MASK, WITHOUT_MASK]
    assert trainer.training.skipped_image_count == 1


async def test_a_mask_that_is_already_there_is_not_downloaded_again(tmp_path: Path):
    loop = FakeLoop([_image(WITH_MASK, MASK_UPDATED), _image(ALSO_WITH_MASK, MASK_UPDATED)])
    loop.masks[ALSO_WITH_MASK] = (200, _png())
    (tmp_path / 'masks').mkdir()
    (tmp_path / 'masks' / _mask_name(WITH_MASK)).write_bytes(_png())

    image_data, _ = await _download(loop, tmp_path)

    assert loop.mask_requests == [f'/images/{ALSO_WITH_MASK}/mask']
    assert _files(tmp_path / 'masks') == sorted([_mask_name(WITH_MASK), _mask_name(ALSO_WITH_MASK)])
    assert len(image_data) == 2


async def test_a_changed_mask_is_downloaded_again_and_replaces_the_old_one(tmp_path: Path):
    (tmp_path / 'masks').mkdir()
    (tmp_path / 'masks' / _mask_name(WITH_MASK)).write_bytes(_png(value=0))
    loop = FakeLoop([_image(WITH_MASK, CHANGED_MASK_UPDATED)])
    loop.masks[WITH_MASK] = (200, _png())

    await _download(loop, tmp_path)

    assert loop.mask_requests == [f'/images/{WITH_MASK}/mask']
    assert _files(tmp_path / 'masks') == [_mask_name(WITH_MASK, CHANGED_MASK_UPDATED)]
    assert (tmp_path / 'masks' / _mask_name(WITH_MASK, CHANGED_MASK_UPDATED)).read_bytes() == _png()


async def test_the_mask_of_an_image_that_has_none_anymore_is_deleted(tmp_path: Path):
    (tmp_path / 'masks').mkdir()
    (tmp_path / 'masks' / _mask_name(WITH_MASK)).write_bytes(_png())
    (tmp_path / 'masks' / _mask_name(WITHOUT_MASK)).write_bytes(_png())
    (tmp_path / 'masks' / _mask_name(FROM_AN_OLDER_LOOP)).write_bytes(_png())  # an image of another training
    loop = FakeLoop([_image(WITH_MASK, MASK_UPDATED), _image(WITHOUT_MASK, None)])

    await _download(loop, tmp_path)

    assert not loop.mask_requests
    assert _files(tmp_path / 'masks') == sorted([_mask_name(WITH_MASK), _mask_name(FROM_AN_OLDER_LOOP)])


async def test_a_mask_of_an_image_that_failed_to_download_is_not_requested(tmp_path: Path):
    loop = FakeLoop([_image(WITH_MASK, MASK_UPDATED), _image(ALSO_WITH_MASK, MASK_UPDATED)])
    loop.masks[WITH_MASK] = (200, _png())
    loop.masks[ALSO_WITH_MASK] = (200, _png())
    loop.missing_images.add(ALSO_WITH_MASK)

    image_data, skipped = await _download(loop, tmp_path)

    assert loop.mask_requests == [f'/images/{WITH_MASK}/mask']
    assert [image['id'] for image in image_data] == [WITH_MASK]
    assert skipped == 1


def test_the_mask_filename_does_not_depend_on_how_the_loop_writes_zero_microseconds():
    assert mask_filename(_image(WITH_MASK, '2026-12-17T21:00:00')) == \
        mask_filename(_image(WITH_MASK, '2026-12-17T21:00:00.000000')) == f'{WITH_MASK}_20261217T210000000000.png'
    assert mask_filename(_image(WITHOUT_MASK, None)) is None
    assert mask_filename(_image_of_an_older_loop(FROM_AN_OLDER_LOOP)) is None


async def test_a_trainer_that_asks_for_masks_finds_them_at_their_mask_path(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch):
    trainer, loop = await _prepare_training(MaskTrainer(), tmp_path, monkeypatch)

    with_mask, without_mask = trainer.training.image_data or []
    assert trainer.training.masks_folder == f'{trainer.training.project_folder}/masks'
    assert trainer.training.mask_path(with_mask) == f'{trainer.training.masks_folder}/{_mask_name(WITH_MASK)}'
    assert Path(trainer.training.mask_path(with_mask) or '').read_bytes() == _png()
    assert trainer.training.mask_path(without_mask) is None
    assert loop.mask_requests == [f'/images/{WITH_MASK}/mask']
    assert trainer.training.image_ids() == [WITH_MASK, WITHOUT_MASK]


async def test_a_later_training_of_the_project_downloads_no_mask_again(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch):
    await _prepare_training(MaskTrainer(), tmp_path, monkeypatch)
    trainer, loop = await _prepare_training(MaskTrainer(), tmp_path, monkeypatch)

    assert not loop.mask_requests
    assert Path(trainer.training.mask_path((trainer.training.image_data or [])[0]) or '').read_bytes() == _png()


async def test_a_trainer_that_does_not_ask_for_masks_gets_none_even_in_a_project_with_masks(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert TestingTrainerLogic.downloads_masks is False
    trainer, loop = await _prepare_training(TestingTrainerLogic(), tmp_path, monkeypatch)

    assert not loop.mask_requests
    assert not Path(trainer.training.masks_folder).exists()
    assert trainer.training.image_ids() == [WITH_MASK, WITHOUT_MASK]


class MaskTrainer(TestingTrainerLogic):
    """A trainer that asks for masks, as a segmentation trainer does."""
    __test__ = False
    downloads_masks = True


async def _prepare_training(trainer: TestingTrainerLogic, folder: Path, monkeypatch: pytest.MonkeyPatch,
                            loop: FakeLoop | None = None) -> tuple[TestingTrainerLogic, FakeLoop]:
    """Perform the prepare state as `_training_loop` does, by default for two images, the first of which has a mask."""
    monkeypatch.setattr(GLOBALS, 'data_folder', str(folder))
    node = TrainerNode(name='test', trainer_logic=trainer, uuid='NODE-000-0000-0000-0000-000000000000')
    trainer._init_new_training(CONTEXT, {'categories': [], 'training_number': TRAINING_NUMBER, 'model_variant': '',
                                         'hyperparameters': {}})
    if loop is None:
        loop = FakeLoop([_image(WITH_MASK, MASK_UPDATED, image_set='train'),
                         _image(WITHOUT_MASK, None, image_set='test')])
        loop.masks[WITH_MASK] = (200, _png())
    await _serve(node.loop_communicator, loop)
    try:
        await trainer._perform_state('prepare', TrainerState.DataDownloading, TrainerState.DataDownloaded,
                                     trainer._prepare)
    finally:
        await node.loop_communicator.shutdown()
    return trainer, loop


async def _download(loop: FakeLoop, folder: Path, *, with_masks: bool = True) -> tuple[list[dict], int]:
    communicator = LoopCommunicator()
    await _serve(communicator, loop)
    downloader = TrainingsDownloader(DataExchanger(CONTEXT, communicator), TRAINING_NUMBER)
    try:
        if with_masks:
            return await downloader.download_training_data(str(folder / 'images'), str(folder / 'masks'))
        return await downloader.download_training_data(str(folder / 'images'))
    finally:
        await communicator.shutdown()


async def _serve(communicator: LoopCommunicator, loop: FakeLoop) -> None:
    """Point the communicator at the fake loop, already logged in."""
    await communicator.shutdown()
    communicator.async_client = httpx.AsyncClient(base_url=communicator.base_url, cookies={'session': 'logged-in'},
                                                  transport=httpx.MockTransport(loop.handle))


def _image(image_id: str, mask_updated: str | None, *, image_set: str = 'train') -> dict:
    """The image JSON of the loop."""
    return {'id': image_id, 'set': image_set, 'width': 8, 'height': 6, 'box_annotations': [],
            'mask_updated': mask_updated}


def _image_of_an_older_loop(image_id: str) -> dict:
    """The image JSON of a loop that knows no masks."""
    image = _image(image_id, None)
    del image['mask_updated']
    return image


def _png(*, mode: str = 'L', value: int = 255) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, (8, 6), value if mode == 'L' else (value, value, value)).save(buffer, format='PNG')
    return buffer.getvalue()


def _mask_name(image_id: str, mask_updated: str = MASK_UPDATED) -> str:
    return mask_filename(_image(image_id, mask_updated)) or ''


def _jpeg(*, mode: str = 'RGB') -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, (8, 6)).save(buffer, format='JPEG')
    return buffer.getvalue()


def _files(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())
