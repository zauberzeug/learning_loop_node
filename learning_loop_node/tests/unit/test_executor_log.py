from pathlib import Path
from types import SimpleNamespace

from ...trainer.executor import Executor
from ...trainer.trainer_logic import TrainerLogic

# pylint: disable=protected-access

OUT_OF_MEMORY = 'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 208.00 MiB.'


async def test_the_process_log_leaves_out_what_earlier_processes_wrote(tmp_path: Path):
    await _run(tmp_path, 'echo first')
    executor = await _run(tmp_path, 'echo second')

    assert executor.get_process_log_by_lines() == ['second\n']
    assert executor.get_log_by_lines() == ['first\n', 'second\n']


async def test_the_process_log_can_be_limited_to_its_last_lines(tmp_path: Path):
    await _run(tmp_path, 'echo first')
    executor = await _run(tmp_path, 'echo second; echo third')

    assert executor.get_process_log_by_lines(tail=1) == ['third\n']
    assert executor.get_process_log_by_lines(tail=5) == ['second\n', 'third\n']


async def test_the_process_log_is_the_whole_log_before_a_process_was_started(tmp_path: Path):
    await _run(tmp_path, 'echo first')

    assert Executor(str(tmp_path)).get_process_log_by_lines() == ['first\n']


async def test_the_process_log_is_empty_without_a_log_file(tmp_path: Path):
    assert Executor(str(tmp_path)).get_process_log_by_lines() == []


async def test_a_training_that_ran_out_of_memory_is_reported(tmp_path: Path):
    executor = await _run(tmp_path, f'echo "{OUT_OF_MEMORY}"')

    assert _reported_error(executor) == 'graphics card is out of memory'


async def test_a_retried_training_is_not_blamed_for_the_failure_of_the_one_before(tmp_path: Path):
    await _run(tmp_path, f'echo "{OUT_OF_MEMORY}"')
    executor = await _run(tmp_path, 'echo "Resuming training"')

    assert _reported_error(executor) is None


async def _run(folder: Path, script: str) -> Executor:
    executor = Executor(str(folder))
    await executor.start(f"/bin/bash -c '{script}'")
    await executor.wait()
    return executor


def _reported_error(executor: Executor) -> str | None:
    return TrainerLogic._get_executor_error_from_log(SimpleNamespace(_executor=executor))  # type: ignore[arg-type]
