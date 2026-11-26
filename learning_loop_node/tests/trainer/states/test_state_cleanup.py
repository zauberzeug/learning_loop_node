from ..state_helper import create_active_training_file
from ..testing_trainer_logic import TestingTrainerLogic

# pylint: disable=protected-access


async def test_cleanup_successfull(test_initialized_trainer: TestingTrainerLogic):
    trainer = test_initialized_trainer
    create_active_training_file(trainer, training_state='ready_for_cleanup')
    trainer._init_from_last_training()

    assert trainer.node.last_training_io.exists() is True

    await trainer._clear_training()

    assert trainer._training is None
    assert trainer.node.last_training_io.exists() is False
