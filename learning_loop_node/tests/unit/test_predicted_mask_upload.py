"""The masks a detector predicted, which its outbox sends with their images to a fake loop."""
import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from aiohttp import BodyPartReader, web
from aiohttp.test_utils import TestServer

from ...data_classes import BoxDetection, CaptureMetadata, ImageMetadata, ImagesMetadata, ModelInformation
from ...detector.detector_logic import DetectorLogic, MaskDetectorLogic
from ...detector.detector_node import DetectorNode
from ...detector.outbox import Outbox
from ...globals import GLOBALS
from ...helpers import background_tasks
from ..test_helper import pixels, png

# pylint: disable=protected-access,redefined-outer-name

UPLOAD_PATH = '/api/zauberzeug/projects/demo/images'
VERSION = '1.2'
MASK = png(np.full((6, 8), 128))
OTHER_MASK = png(np.full((6, 8), 64))
BAD = 255  # the first pixel of an image whose mask `_BadMaskDetector` spoils
FILENAME = re.compile(r'image_(?P<identifier>.+?)(?P<suffix>\.json|\.jpg|\.prediction\.[0-9.]+\.png)')


@dataclass(kw_only=True, slots=True)
class Part:
    name: str
    filename: str
    content: bytes


class FakeLoop:
    """Takes the image uploads of the outbox and answers 422 to every one that holds an image of a refused source."""

    def __init__(self) -> None:
        self.url = ''
        self.refused_sources: set[str] = set()
        self.requests: list[list[Part]] = []
        self.answers: list[int] = []

    async def handle(self, request: web.Request) -> web.Response:
        parts = []
        async for part in await request.multipart():
            assert isinstance(part, BodyPartReader)
            parts.append(Part(name=part.name or '', filename=part.filename or '', content=bytes(await part.read())))
        self.requests.append(parts)
        sources = {json.loads(part.content)['source'] for part in parts if part.filename.endswith('.json')}
        self.answers.append(422 if sources & self.refused_sources else 200)
        return web.Response(status=self.answers[-1])


@pytest.fixture
async def fake_loop() -> AsyncIterator[FakeLoop]:
    loop = FakeLoop()
    app = web.Application()
    app.router.add_post(UPLOAD_PATH, loop.handle)
    async with TestServer(app, host='127.0.0.1') as server:
        loop.url = str(server.make_url(UPLOAD_PATH))
        yield loop


@pytest.fixture
def outbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_loop: FakeLoop) -> Outbox:
    _set_up_environment(tmp_path, monkeypatch)
    outbox = Outbox()
    outbox.target_uri = fake_loop.url
    return outbox


async def test_a_predicted_mask_is_stored_beside_its_image_and_sent_with_it(outbox: Outbox, fake_loop: FakeLoop):
    await outbox.save(_image(), ImageMetadata(source='camera'), predicted_masks={VERSION: MASK, '1.10': OTHER_MASK})

    [stored] = _stored(outbox)
    assert sorted(stored) == ['.jpg', '.json', '.prediction.1.10.png', '.prediction.1.2.png']
    assert stored['.prediction.1.2.png'] == MASK and stored['.prediction.1.10.png'] == OTHER_MASK

    await outbox.upload()

    assert fake_loop.answers == [200]
    [parts] = _items(fake_loop.requests[0]).values()
    identifier = _identifier(parts[0].filename)
    assert [(part.name, part.filename) for part in parts] == [
        ('files', f'image_{identifier}.json'), ('files', f'image_{identifier}.jpg'),
        ('files', f'image_{identifier}.prediction.1.10.png'), ('files', f'image_{identifier}.prediction.1.2.png')]
    assert [part.content for part in parts] == [stored['.json'], stored['.jpg'], OTHER_MASK, MASK]
    assert not os.listdir(f'{outbox.path}/normal'), 'the masks are deleted with their uploaded image'


async def test_an_image_without_masks_is_sent_as_before_even_beside_one_with_masks(outbox: Outbox, fake_loop: FakeLoop):
    await outbox.save(_image(), ImageMetadata(source='without'))
    await outbox.save(_image(), ImageMetadata(source='with'), predicted_masks={VERSION: MASK})
    stored = {json.loads(files['.json'])['source']: files for files in _stored(outbox)}

    await outbox.upload()

    assert fake_loop.answers == [200]
    items = _items(fake_loop.requests[0])
    identifier = _identifier(items['without'][0].filename)
    assert [(part.name, part.filename, part.content) for part in items['without']] == [
        ('files', f'image_{identifier}.json', stored['without']['.json']),
        ('files', f'image_{identifier}.jpg', stored['without']['.jpg'])]
    assert [_suffix(part.filename) for part in items['with']] == ['.json', '.jpg', '.prediction.1.2.png']


async def test_the_bisection_on_422_still_works_with_mask_files_present(outbox: Outbox, fake_loop: FakeLoop):
    masks = {source: png(np.full((6, 8), value)) for source, value in (('a', 10), ('b', 20), ('c', 30), ('d', 40))}
    for source, mask in masks.items():
        await outbox.save(_image(), ImageMetadata(source=source), predicted_masks={VERSION: mask})
    fake_loop.refused_sources = {'b'}

    await outbox.upload()

    requests = [_items(request) for request in fake_loop.requests]
    assert sorted(requests[0]) == ['a', 'b', 'c', 'd']
    for request in requests:
        for source, parts in request.items():
            assert [_suffix(part.filename) for part in parts] == ['.json', '.jpg', '.prediction.1.2.png']
            assert parts[2].content == masks[source]
    answered = list(zip(requests, fake_loop.answers, strict=True))
    assert sorted(source for request, answer in answered if answer == 200 for source in request) == ['a', 'c', 'd']
    assert [list(request) for request, answer in answered if answer == 422 and len(request) == 1] == [['b']]
    assert not outbox.get_upload_folders()
    assert not os.listdir(f'{outbox.path}/normal'), 'the refused image is dropped with its mask'


async def test_the_masks_of_an_image_the_full_outbox_drops_are_deleted_with_it(outbox: Outbox):
    outbox.MAX_UPLOAD_LENGTH = 1
    await outbox.save(_image(), ImageMetadata(source='older'), predicted_masks={VERSION: MASK})
    await outbox.save(_image(), ImageMetadata(source='newer'), predicted_masks={VERSION: OTHER_MASK})

    assert [json.loads(files['.json'])['source'] for files in _stored(outbox)] == ['newer']
    assert [Path(path).read_bytes() for path in _files(outbox) if path.endswith('.png')] == [OTHER_MASK]


async def test_a_mask_array_is_encoded_as_png_when_it_is_saved(outbox: Outbox):
    await outbox.save(_image(), ImageMetadata(), predicted_masks={VERSION: _mask(77)})

    [stored] = _stored(outbox)
    assert np.array_equal(pixels(stored[f'.prediction.{VERSION}.png']), _mask(77))


@pytest.mark.parametrize('predicted_masks', [{'../1.2': MASK}, {'1.2/x': MASK}, {'latest': MASK}, {'': MASK},
                                             {VERSION: 'no bytes'}, {VERSION: np.zeros((6, 8, 3), dtype=np.uint8)},
                                             {VERSION: np.zeros((6, 8), dtype=np.uint16)}])
async def test_a_predicted_mask_needs_a_model_version_and_png_bytes_or_a_mask_array(outbox: Outbox,
                                                                                    predicted_masks: dict):
    with pytest.raises(ValueError):
        await outbox.save(_image(), predicted_masks=predicted_masks)
    assert not _files(outbox)


@pytest.mark.parametrize('autoupload, uploaded', [('all', True), ('filtered', True), ('disabled', False)])
async def test_a_detector_that_predicts_masks_uploads_them_with_its_autoupload(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, autoupload: Literal['all', 'filtered', 'disabled'],
        uploaded: bool):
    node = await _node(tmp_path, monkeypatch, _MaskDetector)

    await node.get_detections(_image(128), [], autoupload=autoupload)
    await _settle()

    masks = [pixels(files[f'.prediction.{VERSION}.png']) for files in _stored(node.outbox)]
    assert [mask.tolist() for mask in masks] == ([_mask(128).tolist()] if uploaded else [])


async def test_each_image_of_a_batch_gets_its_own_predicted_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    node = await _node(tmp_path, monkeypatch, _MaskDetector)

    await node.get_batch_detections([_image(10), _image(20)],
                                    [CaptureMetadata(source='first'), CaptureMetadata(source='second')],
                                    autoupload='all')
    await _settle()

    stored = {json.loads(files['.json'])['source']: files for files in _stored(node.outbox)}
    masks = {source: pixels(files[f'.prediction.{VERSION}.png']).tolist() for source, files in stored.items()}
    assert masks == {'first': _mask(10).tolist(), 'second': _mask(20).tolist()}


@pytest.mark.parametrize('bad_mask, reason', [
    (np.full((6, 9), 128, dtype=np.uint8), "shape (6, 9) instead of the image's (6, 8)"),
    (np.full((8, 6), 128, dtype=np.uint8), "shape (8, 6) instead of the image's (6, 8)"),
    (np.full((7, 8), 128, dtype=np.uint8), "shape (7, 8) instead of the image's (6, 8)"),
    (np.full((6, 8, 3), 128, dtype=np.uint8), "shape (6, 8, 3) instead of the image's (6, 8)"),
    (np.full((6, 8), 128, dtype=np.uint16), 'uint16 instead of uint8'),
    (np.full((6, 8), 0.5, dtype=np.float32), 'float32 instead of uint8'),
    (MASK, 'bytes instead of an array'),
], ids=['wider', 'transposed', 'taller', 'rgb', '16 bit', 'float', 'png bytes'])
async def test_a_mask_that_does_not_fit_its_image_is_dropped_and_the_image_uploaded_without_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bad_mask: object,
        reason: str):
    monkeypatch.setattr(_BadMaskDetector, 'bad_mask', bad_mask)
    node = await _node(tmp_path, monkeypatch, _BadMaskDetector)
    caplog.clear()

    await node.get_detections(_image(BAD), [], source='single', autoupload='filtered')
    await node.get_batch_detections([_image(BAD), _image(20)],
                                    [CaptureMetadata(source='bad'), CaptureMetadata(source='good')],
                                    autoupload='all')
    await _settle()

    stored = {json.loads(files['.json'])['source']: files for files in _stored(node.outbox)}
    assert {source: sorted(files) for source, files in stored.items()} == {
        'single': ['.jpg', '.json'], 'bad': ['.jpg', '.json'], 'good': ['.jpg', '.json', '.prediction.1.2.png']}
    assert np.array_equal(pixels(stored['good']['.prediction.1.2.png']), _mask(20))
    assert all(json.loads(stored[source]['.json'])['box_detections'] for source in ('single', 'bad'))
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert len(errors) == 2
    assert all(reason in error and f'model {VERSION}' in error for error in errors)
    assert 'source single' in errors[0] and 'source bad' in errors[1]


async def test_a_batch_with_a_mask_fewer_than_images_raises_and_stores_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    node = await _node(tmp_path, monkeypatch, _OneMaskShortDetector)

    with pytest.raises(ValueError, match='got 1 predicted masks for 2 images'):
        await node.get_batch_detections([_image(10), _image(20)], [CaptureMetadata(), CaptureMetadata()],
                                        autoupload='all')
    await _settle()

    assert not _files(node.outbox)


async def test_a_detector_without_masks_stores_what_it_did_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    node = await _node(tmp_path, monkeypatch, _BoxDetector)

    await node.get_detections(_image(), [], autoupload='all')
    await node.get_batch_detections([_image()], [CaptureMetadata()], autoupload='filtered')
    await _settle()

    assert [sorted(files) for files in _stored(node.outbox)] == [['.jpg', '.json'], ['.jpg', '.json']]


async def test_a_caller_of_upload_images_can_include_predicted_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    node = await _node(tmp_path, monkeypatch, _BoxDetector)

    await node.upload_images(images=[_image(), _image()],
                             images_metadata=ImagesMetadata(items=[ImageMetadata(source='with'),
                                                                   ImageMetadata(source='without')]),
                             predicted_masks=[{VERSION: MASK, '1.3': OTHER_MASK}, {}])
    with pytest.raises(ValueError):
        await node.upload_images(images=[_image()], predicted_masks=[{VERSION: MASK}, {}])

    stored = {json.loads(files['.json'])['source']: files for files in _stored(node.outbox)}
    assert {source: sorted(files) for source, files in stored.items()} == {
        'with': ['.jpg', '.json', '.prediction.1.2.png', '.prediction.1.3.png'], 'without': ['.jpg', '.json']}
    assert stored['with']['.prediction.1.2.png'] == MASK and stored['with']['.prediction.1.3.png'] == OTHER_MASK


async def test_the_socketio_upload_takes_predicted_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    node = await _node(tmp_path, monkeypatch, _BoxDetector)
    upload = node.sio.handlers['/']['upload']
    image = {'format': 'jpeg', 'bytes': _jpeg()}

    assert await upload('sid', {'image': image, 'metadata': {'source': 'sio'}, 'predicted_masks': {VERSION: MASK}}) \
        == {'status': 'OK'}
    assert 'error' in await upload('sid', {'image': image, 'predicted_masks': {'../1.2': MASK}})

    [stored] = _stored(node.outbox)
    assert stored['.jpg'] == _jpeg() and stored['.prediction.1.2.png'] == MASK


class _BoxDetector(DetectorLogic):
    """Finds an uncertain box in every image, which the relevance filter uploads."""

    def __init__(self, model_info: ModelInformation) -> None:
        pass

    def evaluate(self, image: np.ndarray) -> ImageMetadata:
        return ImageMetadata(box_detections=[_uncertain_box()])

    def batch_evaluate(self, images: list[np.ndarray]) -> ImagesMetadata:
        return ImagesMetadata(items=[self.evaluate(image) for image in images])


class _MaskDetector(_BoxDetector, MaskDetectorLogic):
    """Also predicts a mask of the image's size whose value is the image's first pixel."""

    def evaluate_with_mask(self, image: np.ndarray) -> tuple[ImageMetadata, np.ndarray]:
        return self.evaluate(image), _mask(image[0, 0, 0], image.shape[:2])

    def batch_evaluate_with_masks(self, images: list[np.ndarray]) -> tuple[ImagesMetadata, list[np.ndarray]]:
        return self.batch_evaluate(images), [self.evaluate_with_mask(image)[1] for image in images]


class _BadMaskDetector(_MaskDetector):
    """Predicts `bad_mask` for an image whose first pixel is `BAD`, and a fitting mask for any other."""
    bad_mask: Any = None

    def evaluate_with_mask(self, image: np.ndarray) -> tuple[ImageMetadata, np.ndarray]:
        detections, mask = super().evaluate_with_mask(image)
        return detections, self.bad_mask if image[0, 0, 0] == BAD else mask


class _OneMaskShortDetector(_MaskDetector):
    """Predicts one mask fewer than it gets images in a batch."""

    def batch_evaluate_with_masks(self, images: list[np.ndarray]) -> tuple[ImagesMetadata, list[np.ndarray]]:
        all_detections, masks = super().batch_evaluate_with_masks(images)
        return all_detections, masks[:-1]


class _Factory:
    model_format = 'mocked'

    def __init__(self, logic: type[_BoxDetector]) -> None:
        self.logic = logic

    async def build(self, model_info: ModelInformation) -> _BoxDetector:
        return self.logic(model_info)


async def _node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logic: type[_BoxDetector]) -> DetectorNode:
    """A detector node whose model has the version `VERSION`, without a loop."""
    _set_up_environment(tmp_path, monkeypatch)
    model_folder = tmp_path / 'models' / VERSION
    model_folder.mkdir(parents=True)
    model_info = ModelInformation(id='some-model', host='', organization='zauberzeug', project='demo', version=VERSION)
    (model_folder / 'model.json').write_text(json.dumps(asdict(model_info)))
    node = DetectorNode(name='test', detector_factory=_Factory(logic))
    await node._build_and_swap_detector(str(model_folder))
    return node


def _set_up_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(GLOBALS, 'data_folder', str(tmp_path))
    monkeypatch.setenv('LOOP_ORGANIZATION', 'zauberzeug')
    monkeypatch.setenv('LOOP_PROJECT', 'demo')


async def _settle() -> None:
    """Wait for the uploads the node started in the background."""
    await asyncio.gather(*background_tasks.running_tasks)


def _uncertain_box() -> BoxDetection:
    return BoxDetection(category_name='weed', category_id='weed-id', confidence=0.5, x=1, y=1, width=2, height=2,
                        model_name=VERSION)


def _image(value: int = 0) -> np.ndarray:
    return np.full((6, 8, 3), value, dtype=np.uint8)


def _mask(value: int, shape: tuple[int, ...] = (6, 8)) -> np.ndarray:
    return np.full(shape, value, dtype=np.uint8)


def _jpeg() -> bytes:
    return b'\xff\xd8 stored as it came'


def _stored(outbox: Outbox) -> list[dict[str, bytes]]:
    """The files of every image in the outbox, by what follows `image_{identifier}` in their names."""
    stored = []
    for folder in outbox.get_upload_folders():
        prefix = f'image_{os.path.basename(folder)}'
        stored.append({name.removeprefix(prefix): Path(folder, name).read_bytes() for name in os.listdir(folder)})
    return stored


def _files(outbox: Outbox) -> list[str]:
    return sorted(str(path) for path in Path(outbox.path).rglob('*') if path.is_file())


def _items(request: list[Part]) -> dict[str, list[Part]]:
    """The parts of a request by the source of their image, in the order they were sent."""
    by_identifier: dict[str, list[Part]] = {}
    for part in request:
        by_identifier.setdefault(_identifier(part.filename), []).append(part)
    return {_source(parts): parts for parts in by_identifier.values()}


def _identifier(filename: str) -> str:
    return _filename(filename)['identifier']


def _suffix(filename: str) -> str:
    return _filename(filename)['suffix']


def _filename(filename: str) -> re.Match:
    match = FILENAME.fullmatch(filename)
    assert match, f'{filename} is no file of an outbox image'
    return match


def _source(parts: list[Part]) -> str:
    return next(json.loads(part.content)['source'] for part in parts if part.filename.endswith('.json'))
