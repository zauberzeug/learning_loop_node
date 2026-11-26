from glob import glob
from unittest.mock import AsyncMock

# pylint: disable=protected-access,redefined-outer-name,unused-argument
import pytest
from learning_loop_node.data_classes import Context, Inference
from learning_loop_node.globals import GLOBALS
from learning_loop_node.helpers.misc import create_project_folder
from learning_loop_node.tests import test_helper
from learning_loop_node.trainer.io_helpers import InferenceIO
from learning_loop_node.trainer.trainer_node import TrainerNode

from ..mock_trainer_logic import MockTrainerLogic

PROJECT = test_helper.project_name(test_helper.MOCK_TRAINER_PROJECT_1)


@pytest.mark.usefixtures('setup_test_project1')
async def test_all():
    assert_image_count(0)
    assert GLOBALS.data_folder == '/tmp/learning_loop_lib_data'

    latest_model_id = await test_helper.get_latest_model_id(project=PROJECT)

    trainer = MockTrainerLogic(model_format='mocked')
    node = TrainerNode(name='test', trainer_logic=trainer)
    context = Context(organization='zauberzeug', project=PROJECT)
    trainer._node = node
    # the loop lists an inference's images only for an inference it created; these are the project's images
    node.data_exchanger.set_context(context)
    image_ids = await node.data_exchanger.fetch_image_uuids()
    node.data_exchanger.fetch_inference_image_uuids = AsyncMock(return_value=image_ids)
    inference = Inference.generate_inference(create_project_folder(context), context,
                                             {'inference_uuid': '798bfbf1-8948-2ea9-32fb-3571b6748bca',
                                              'model_uuid': latest_model_id})
    trainer._inference = inference
    trainer._inference_io = InferenceIO(inference.inference_folder, node.loop_communicator, context)

    await trainer._do_detections()
    detections = trainer.inference_io.load_detections()

    assert_image_count(10)  # TODO This assert fails frequently on Drone
    assert len(detections) == 10  # detections run on 10 images
    for img in detections:
        assert len(img.box_detections) == 1
        assert len(img.point_detections) == 1
        assert len(img.segmentation_detections) == 1


def assert_image_count(value: int):
    images_folder = f'{GLOBALS.data_folder}/zauberzeug/{PROJECT}'
    files = glob(f'{images_folder}/**/*.*', recursive=True)
    files = [file for file in files if file.endswith('.jpg')]
    assert len(files) == value
