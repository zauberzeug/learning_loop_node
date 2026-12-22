import asyncio
import os
import shutil
from uuid import uuid4

import numpy as np
import pytest
from PIL import Image

from ...data_classes import ImageMetadata
from ...detector.outbox import Outbox
from ...globals import GLOBALS
from ...loop_communication import LoopCommunicator
from ..test_helper import DETECTOR_PROJECT, pixels, png, project_name

PROJECT = project_name(DETECTOR_PROJECT)

# pylint: disable=redefined-outer-name


@pytest.fixture()
async def test_outbox():
    os.environ['LOOP_ORGANIZATION'] = 'zauberzeug'
    os.environ['LOOP_PROJECT'] = PROJECT
    shutil.rmtree(f'{GLOBALS.data_folder}/outbox', ignore_errors=True)
    test_outbox = Outbox()

    yield test_outbox

    await test_outbox.set_mode('stopped')
    shutil.rmtree(test_outbox.path, ignore_errors=True)


@pytest.fixture(autouse=True, scope='session')
async def fix_upload_bug(suite_loop_project):  # pylint: disable=unused-argument
    """ This is a workaround for an upload bug that causes the SECOND upload to fail on the CI server. """
    os.environ['LOOP_ORGANIZATION'] = 'zauberzeug'
    os.environ['LOOP_PROJECT'] = PROJECT
    shutil.rmtree(f'{GLOBALS.data_folder}/outbox', ignore_errors=True)
    test_outbox = Outbox()

    await test_outbox.set_mode('continuous_upload')
    await test_outbox.save(get_test_image())
    await asyncio.sleep(6)
    assert await wait_for_outbox_count(test_outbox, 0, timeout=15), 'File was not cleared even though outbox should be in continuous_upload'
    assert test_outbox.upload_counter == 1

    await test_outbox.save(get_test_image())
    await asyncio.sleep(6)
    # assert await wait_for_outbox_count(test_outbox, 0, timeout=90), 'File was not cleared even though outbox should be in continuous_upload'
    # assert test_outbox.upload_counter == 2

    await test_outbox.set_mode('stopped')
    shutil.rmtree(test_outbox.path, ignore_errors=True)


@pytest.mark.asyncio
async def test_set_outbox_mode(test_outbox: Outbox):
    await test_outbox.set_mode('stopped')
    await test_outbox.save(get_test_image())
    assert await wait_for_outbox_count(test_outbox, 1)
    await asyncio.sleep(6)
    assert await wait_for_outbox_count(test_outbox, 1), 'File was cleared even though outbox should be stopped'

    await test_outbox.set_mode('continuous_upload')
    assert await wait_for_outbox_count(test_outbox, 0, timeout=15), 'File was not cleared even though outbox should be in continuous_upload'
    assert test_outbox.upload_counter == 1


async def test_a_predicted_mask_is_stored_as_the_prediction_of_its_model(test_outbox: Outbox):
    tag = f'predicted_mask_{uuid4().hex[:8]}'
    image = np.random.default_rng().integers(0, 256, (300, 600, 3), dtype=np.uint8)  # no duplicate the loop drops
    mask = np.tile(np.linspace(0, 255, 600, dtype=np.uint8), (300, 1))
    loop_communicator = LoopCommunicator()
    try:
        response = await loop_communicator.get(f'/zauberzeug/projects/{PROJECT}/models')
        assert response.status_code == 200, response.text
        model = response.json()['models'][0]

        await test_outbox.save(image, ImageMetadata(tags=[tag]), predicted_masks={model['version']: png(mask)})
        await test_outbox.upload()
        assert test_outbox.upload_counter == 1, 'the loop did not take the image with its mask'

        response = await loop_communicator.get(f'/zauberzeug/projects/{PROJECT}/data?state=all&tags={tag}')
        assert response.status_code == 200, response.text
        [image_id] = response.json()['image_ids']
        response = await loop_communicator.get(f'/zauberzeug/projects/{PROJECT}/images/{image_id}/mask/{model["id"]}')
        assert response.status_code == 200, response.text
        assert np.array_equal(pixels(response.content), mask)
    finally:
        await loop_communicator.shutdown()

# ------------------------------ Helper functions --------------------------------------


def get_test_image() -> np.ndarray:
    img = Image.new('RGB', (600, 300), color=(73, 109, 137))  # type: ignore
    # convert img to np array
    return np.array(img)


async def wait_for_outbox_count(outbox: Outbox, count: int, timeout: int = 10) -> bool:
    for _ in range(timeout):
        if len(outbox.get_upload_folders()) == count:
            return True
        await asyncio.sleep(1)
    return False
