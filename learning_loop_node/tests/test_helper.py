import asyncio
import contextlib
import io
import os
import shutil
import time
import zipfile
from collections.abc import Callable, Coroutine, Generator
from glob import glob

import httpx
import numpy as np
import pytest
from PIL import Image

from ..data_classes import BoxDetection, ClassificationDetection, Detections, PointDetection
from ..data_classes.image_metadata import ImageMetadata
from ..loop_communication import LoopCommunicator

TEST_PROJECT_SUFFIX = 'LOOP_TEST_PROJECT_SUFFIX'
DELETE_TIMEOUT = 75  # outlasts the loop's own 60 s limit

# the projects the suites create and delete on the loop; cleanup_test_projects sweeps exactly these
GENERAL_PROJECT = 'pytest_nodelib_general'
MOCK_TRAINER_PROJECT_1 = 'pytest_mock_trainer_test1'
MOCK_TRAINER_PROJECT_2 = 'pytest_mock_trainer_test2'
DETECTOR_PROJECT = 'pytest_nodelib_detector'
TRAINER_PROJECT = 'pytest_nodelib_trainer'
MOCK_DETECTOR_PROJECT = 'pytest_mock_detector'
TEST_PROJECTS = (GENERAL_PROJECT, MOCK_TRAINER_PROJECT_1, MOCK_TRAINER_PROJECT_2,
                 DETECTOR_PROJECT, TRAINER_PROJECT, MOCK_DETECTOR_PROJECT)

# the generator gives every project the models 1.1 and 1.2 with the same fixed ids; detectors deploy 1.1
SUITE_PROJECT_CONFIGURATION = {
    'inbox': 0, 'annotate': 0, 'review': 0, 'complete': 3, 'image_style': 'beautiful',
    'box_categories': 2, 'point_categories': 2, 'segmentation_categories': 1, 'thumbs': False, 'tags': 0,
    'trainings': 1, 'box_detections': 3, 'box_annotations': 0, 'deployment_target': True}


def project_name(name: str) -> str:
    """Append `LOOP_TEST_PROJECT_SUFFIX` if set; CI sets it per job."""
    suffix = os.environ.get(TEST_PROJECT_SUFFIX)
    return f'{name}_{suffix}' if suffix else name


_timed_out_deletes: set[str] = set()


async def delete_project(loop_communicator: LoopCommunicator, project: str, *, keep_images: bool = False) -> None:
    """
    Delete `zauberzeug/<project>` if it exists, or fail the test saying why.

    After a timeout, a later call for the same project fails at once without sending another delete. `keep_images`
    only applies to a bare name.
    """
    path = f'/zauberzeug/projects/{project}'
    if project in _timed_out_deletes:
        pytest.fail(f'deleting {path} on {loop_communicator.host} timed out before, not sending another delete',
                    pytrace=False)
    keep_images = keep_images and not os.environ.get(TEST_PROJECT_SUFFIX)
    try:
        response = await loop_communicator.delete(path + ('?keep_images=true' if keep_images else ''),
                                                  timeout=DELETE_TIMEOUT)
    except httpx.TimeoutException:
        _timed_out_deletes.add(project)
        pytest.fail(f'deleting {path} on {loop_communicator.host} took longer than {DELETE_TIMEOUT} s', pytrace=False)
    if response.status_code not in (200, 404):
        pytest.fail(f'deleting {path} on {loop_communicator.host} answered {response.status_code}: {response.text}',
                    pytrace=False)


@contextlib.contextmanager
def suite_project(project: str) -> Generator[None, None, None]:
    """
    Generate `zauberzeug/<project>` for the block and delete it afterwards.

    Runs on an event loop of its own, so a session-scoped fixture needs no session-scoped event loop.
    """
    _run_on_own_loop(_generate_project(project))
    try:
        yield
    finally:
        _run_on_own_loop(_delete_project(project))


async def _generate_project(project: str) -> None:
    loop_communicator = LoopCommunicator()
    try:
        await delete_project(loop_communicator, project)
        await asyncio.sleep(1)
        response = await loop_communicator.post('/zauberzeug/projects/generator',
                                                json={'project_name': project, **SUITE_PROJECT_CONFIGURATION})
        assert response.status_code == 200, f'generating {project} answered {response.status_code}: {response.text}'
    finally:
        await loop_communicator.shutdown()


async def _delete_project(project: str) -> None:
    loop_communicator = LoopCommunicator()
    try:
        await delete_project(loop_communicator, project)
    finally:
        await loop_communicator.shutdown()


def _run_on_own_loop(coroutine: Coroutine) -> None:
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(coroutine)
    finally:
        loop.close()


def get_files_in_folder(folder: str):
    files = [entry for entry in glob(f'{folder}/**/*', recursive=True) if os.path.isfile(entry)]
    files.sort()
    return files


async def get_latest_model_id(project: str) -> str:
    lc = LoopCommunicator()
    response = await lc.get(f'/zauberzeug/projects/{project}/trainings')
    await lc.shutdown()

    assert response.status_code == 200
    trainings = response.json()
    return trainings['charts'][0]['data'][0]['model_id']


def unzip(file_path, target_folder):
    shutil.rmtree(target_folder, ignore_errors=True)
    os.makedirs(target_folder)
    with zipfile.ZipFile(file_path, 'r') as zip_:
        zip_.extractall(target_folder)


async def condition(c_condition: Callable, *, timeout: float = 1.0, interval: float = 0.1):
    start = time.time()
    while not c_condition():
        if time.time() > start + timeout:
            raise TimeoutError(f'condition {c_condition} took longer than {timeout}s')
        await asyncio.sleep(interval)


def update_attributes(obj, **kwargs) -> None:
    if isinstance(obj, dict):
        _update_attribute_dict(obj, **kwargs)
    else:
        _update_attribute_class_instance(obj, **kwargs)


def _update_attribute_class_instance(obj, **kwargs) -> None:
    for key, value in kwargs.items():
        if hasattr(obj, key):
            setattr(obj, key, value)
        else:
            raise ValueError(f"Object of type '{type(obj)}' does not have a property '{key}'.")


def _update_attribute_dict(obj: dict, **kwargs) -> None:
    for key, value in kwargs.items():
        obj[key] = value


async def serve_fake_loop(communicator: LoopCommunicator,
                          handler: Callable[[httpx.Request], httpx.Response]) -> None:
    """Route the communicator's requests to `handler`, already logged in."""
    await communicator.shutdown()
    communicator.async_client = httpx.AsyncClient(base_url=communicator.base_url, cookies={'session': 'logged-in'},
                                                  transport=httpx.MockTransport(handler))


def get_dummy_detections() -> Detections:
    return Detections(
        box_detections=[
            BoxDetection(category_name='some_category_name', x=1, y=2, height=3, width=4,
                         model_name='some_model', confidence=.42, category_id='some_id')],
        point_detections=[
            PointDetection(category_name='some_category_name_2', x=10, y=12,
                           model_name='some_model', confidence=.42, category_id='some_id_2')],
        classification_detections=[
            ClassificationDetection(category_name='some_category_name_4', model_name='some_model',
                                    confidence=.42, category_id='some_id_4')])


async def image_size(loop_communicator: LoopCommunicator, project: str, image_id: str) -> tuple[int, int]:
    """The width and height of an image of `zauberzeug/<project>`, read from the image itself."""
    response = await loop_communicator.get(f'/zauberzeug/projects/{project}/images/{image_id}/main')
    assert response.status_code == 200, f'downloading image {image_id} answered {response.status_code}'
    with Image.open(io.BytesIO(response.content)) as image:
        return image.size


def png(mask: np.ndarray) -> bytes:
    """An 8-bit greyscale PNG of the mask, as the loop stores masks."""
    buffer = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8)).save(buffer, format='PNG')
    return buffer.getvalue()


def pixels(png_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(png_bytes)) as image:
        return np.array(image)


def get_dummy_metadata() -> ImageMetadata:
    detections = get_dummy_detections()
    return ImageMetadata(box_detections=detections.box_detections,
                         point_detections=detections.point_detections,
                         classification_detections=detections.classification_detections)


async def put_mask(loop_communicator: LoopCommunicator, project: str, image_id: str, mask: bytes) -> None:
    """Store `mask` as the ground-truth mask of an image of `zauberzeug/<project>`."""
    await loop_communicator.ensure_login()
    # NOTE: LoopCommunicator.put sends files from paths under the field `files`; the loop expects `file`
    response = await loop_communicator.async_client.put(
        f'/api/zauberzeug/projects/{project}/images/{image_id}/mask', files={'file': ('mask.png', mask, 'image/png')})
    assert response.status_code == 200, \
        f'storing the mask of {image_id} answered {response.status_code}: {response.text}'


async def delete_mask(loop_communicator: LoopCommunicator, project: str, image_id: str) -> None:
    response = await loop_communicator.delete(f'/zauberzeug/projects/{project}/images/{image_id}/mask')
    assert response.status_code == 200, \
        f'deleting the mask of {image_id} answered {response.status_code}: {response.text}'
