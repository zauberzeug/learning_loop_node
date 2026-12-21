import asyncio
import os
from pathlib import Path

import numpy as np

from ....data_classes import Context
from ....enums import TrainerState
from ....trainer.trainer_logic import TrainerLogic
from ...test_helper import TRAINER_PROJECT, delete_mask, image_size, pixels, png, project_name, put_mask
from ..state_helper import assert_training_state, create_active_training_file
from ..testing_trainer_logic import TestingTrainerLogic

# pylint: disable=protected-access

GENERATED_TRAINING = 1  # the training every generated project has; the loop lists its images for the download
PROJECT = project_name(TRAINER_PROJECT)


def trainer_has_prepare_error(trainer: TrainerLogic):
    return trainer.errors.has_error_for('prepare')


async def test_preparing_is_successful(test_initialized_trainer: TestingTrainerLogic):
    trainer = test_initialized_trainer
    create_active_training_file(trainer, training_number=GENERATED_TRAINING)
    trainer._init_from_last_training()

    await trainer._perform_state('prepare', TrainerState.DataDownloading, TrainerState.DataDownloaded, trainer._prepare)
    assert trainer_has_prepare_error(trainer) is False
    assert trainer.training.training_state == TrainerState.DataDownloaded
    assert trainer.node.last_training_io.load() == trainer.training


async def test_preparing_downloads_the_mask_of_every_image_that_has_one(test_initialized_trainer: TestingTrainerLogic):
    trainer = test_initialized_trainer
    trainer.downloads_masks = True
    create_active_training_file(trainer, training_number=GENERATED_TRAINING)
    trainer._init_from_last_training()
    trainer.node.data_exchanger.set_context(trainer.training.context)
    image_id = (await trainer.node.data_exchanger.fetch_training_image_uuids(GENERATED_TRAINING))[0]
    loop_communicator = trainer.node.loop_communicator
    width, height = await image_size(loop_communicator, PROJECT, image_id)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[:height // 2, :width // 3] = 255
    await put_mask(loop_communicator, PROJECT, image_id, png(mask))
    try:
        await trainer._perform_state('prepare', TrainerState.DataDownloading, TrainerState.DataDownloaded,
                                     trainer._prepare)
    finally:
        await delete_mask(loop_communicator, PROJECT, image_id)

    assert trainer_has_prepare_error(trainer) is False
    image = next(image for image in trainer.training.image_data or [] if image['id'] == image_id)
    mask_path = trainer.training.mask_path(image)
    assert mask_path is not None
    assert os.listdir(trainer.training.masks_folder) == [Path(mask_path).name]
    assert np.array_equal(pixels(Path(mask_path).read_bytes()), mask)
    assert all((image['mask_updated'] is not None) == (image['id'] == image_id)
               for image in trainer.training.image_data or [])


async def test_abort_preparing(test_initialized_trainer: TestingTrainerLogic):
    trainer = test_initialized_trainer
    create_active_training_file(trainer, training_number=GENERATED_TRAINING)
    trainer._init_from_last_training()

    trainer._begin_training_task()
    await assert_training_state(trainer.training, TrainerState.DataDownloading, timeout=1, interval=0.001)

    await trainer.abort()
    await asyncio.sleep(0.1)

    assert trainer._training is None  # pylint: disable=protected-access
    assert trainer.node.last_training_io.exists() is False


async def test_request_error(test_initialized_trainer: TestingTrainerLogic):
    trainer = test_initialized_trainer
    create_active_training_file(trainer, context=Context(
        organization='zauberzeug', project='some_bad_project'))
    trainer._init_from_last_training()

    _ = asyncio.get_running_loop().create_task(trainer._run())
    await assert_training_state(trainer.training, TrainerState.DataDownloading, timeout=3, interval=0.001)
    await assert_training_state(trainer.training, TrainerState.Initialized, timeout=10, interval=0.001)

    assert trainer_has_prepare_error(trainer)
    assert trainer._training is not None  # pylint: disable=protected-access
    assert trainer.training.training_state == TrainerState.Initialized
    assert trainer.node.last_training_io.load() == trainer.training
