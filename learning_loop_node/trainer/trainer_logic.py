import asyncio
import json
import logging
import os
from abc import abstractmethod
from dataclasses import replace
from datetime import datetime
from typing import Coroutine, List, Optional

from dacite import from_dict

from ..data_classes import Detections, ModelInformation, TrainingError
from ..enums import TrainerState
from ..helpers.misc import images_for_ids, is_valid_uuid4
from .executor import Executor
from .trainer_logic_generic import TrainerLogicGeneric


logger = logging.getLogger(__name__)


class TrainerLogic(TrainerLogicGeneric):

    def __init__(self, model_format: str) -> None:
        """This class is the base class for all trainers that use an executor to run training processes.
        The executor is used to run the training process in a separate process."""

        super().__init__(model_format)
        self._detection_progress: Optional[float] = None
        self._executor: Optional[Executor] = None
        self._process_started: bool = False
        self.start_training_task: Optional[Coroutine] = None
        self.inference_batch_size = self._environment_vars.inference_batch_size

    # ---------------------------------------- IMPLEMENTED ABSTRACT PROPERTIES ----------------------------------------

    @property
    def detection_progress(self) -> Optional[float]:
        return self._detection_progress

    # ---------------------------------------- PROPERTIES ----------------------------------------

    @property
    def executor(self) -> Executor:
        assert self._executor is not None, 'executor must be set, call `run_training` first'
        return self._executor

    # ---------------------------------------- IMPLEMENTED ABSTRACT MEHTODS ----------------------------------------

    async def _train(self) -> None:
        previous_state = TrainerState.TrainModelDownloaded
        error_key = 'run_training'
        self._executor = Executor(self.training.training_folder)
        self._process_started = False
        self._stop_requested = False
        self.training.training_state = TrainerState.TrainingRunning

        try:
            await self._start_training()
            self._process_started = True
            last_sync_time = datetime.now()

            while True:
                await asyncio.sleep(0.1)
                if not self.executor.is_running():
                    break
                if (datetime.now() - last_sync_time).total_seconds() > 5:
                    last_sync_time = datetime.now()
                    if self._get_executor_error_from_log():
                        break
                    self.errors.reset(error_key)
                    try:
                        await self._sync_training()
                    except asyncio.CancelledError:
                        logging.warning('CancelledError in run_training')
                        raise
                    except Exception:
                        logging.error('Error in sync_confusion_matrix (this error is ignored)')

            if error := self._get_executor_error_from_log():
                raise TrainingError(cause=error)

            # NOTE: This is problematic, because the return code is not 0 when executor was stoppen e.g. via self.stop()
            # if self.executor.return_code != 0:
            #     raise TrainingError(cause=f'Executor returned with error code: {self.executor.return_code}')

        except TrainingError as e:
            logging.exception('Exception in trainer_logic._train')
            if self._stop_requested:
                # ending the process may be what failed it; a stopped training must not start over, and the
                # wind-down uploads the model it has (or ends with a CriticalError if there is none)
                logging.warning('Training process failed after a stop (%s), winding down with its model', e.cause)
                return
            self.training.training_state = previous_state
            raise
        finally:
            self._process_started = False
            # shield so the subprocess is stopped even when the task is cancelled (e.g. on abort())
            if self._executor and self._executor.is_running():
                await asyncio.shield(self.executor.stop_and_wait())

    async def _do_detections(self) -> None:
        """Detect the images the loop lists for the inference with its model and save the detections in batches.

        The inference's confidence threshold, if it has one, replaces the model's. Without images nothing is
        downloaded and an empty batch is saved. The model goes into the inference folder, which the clean-up removes.
        """
        inference = self.inference
        self._detection_progress = 0.0
        self.node.data_exchanger.set_context(inference.context)
        image_ids = await self.node.data_exchanger.fetch_inference_image_uuids(inference.id)
        if not image_ids:
            logger.info('inference %s has no images', inference.id)
            self.inference_io.save_detections([], 0)
            return

        model_folder = f'{inference.inference_folder}/model'
        os.makedirs(model_folder, exist_ok=True)
        logger.info('downloading model %s to %s', inference.model_uuid, model_folder)
        await self.node.data_exchanger.download_model(model_folder, inference.context, inference.model_uuid,
                                                      self.model_format)
        with open(f'{model_folder}/model.json', 'r') as f:
            model_information = from_dict(data_class=ModelInformation, data=json.load(f))
        if inference.conf_threshold is not None:
            model_information = replace(model_information, conf_threshold=inference.conf_threshold)
        self._detection_progress = 0.1

        logger.info('downloading %d images', len(image_ids))
        await self.node.data_exchanger.download_images(image_ids, inference.images_folder)
        self._detection_progress = 0.42

        images = await asyncio.get_event_loop().run_in_executor(None, images_for_ids, set(image_ids),
                                                                inference.images_folder)
        if not images:
            self.inference_io.save_detections([], 0)
        num_images = len(images)

        for idx, i in enumerate(range(0, num_images, self.inference_batch_size)):
            self._detection_progress = 0.5 + (i/num_images)*0.5
            batch_images = images[i:i+self.inference_batch_size]
            batch_detections = await self._detect(model_information, batch_images, model_folder)
            self.inference_io.save_detections(batch_detections, idx)

    # ---------------------------------------- METHODS ----------------------------------------

    async def _start_training(self):
        self.start_training_task = None  # NOTE: this is used i.e. by tests
        if self._can_resume():
            self.start_training_task = self._resume()
        else:
            base_model_uuid_is_none = self.training.base_model_uuid is None
            base_model_uuid_is_valid = is_valid_uuid4(self.training.base_model_uuid)
            if not base_model_uuid_is_none and not base_model_uuid_is_valid:
                logging.warning('base_model_uuid is not a valid uuid4: %s\n Starting training from scratch.',
                                self.training.base_model_uuid)
            if not base_model_uuid_is_valid:
                self.start_training_task = self._start_training_from_scratch()
            else:
                self.start_training_task = self._start_training_from_base_model()
        await self.start_training_task

    # ---------------------------------------- OVERWRITTEN METHODS ----------------------------------------

    async def _stop_running_training(self) -> None:
        """End the training process; before it has started, abort."""
        if not self._process_started:
            await super()._stop_running_training()
            return
        self._stop_requested = True
        if self._executor and self._executor.is_running():
            await self.executor.stop_and_wait()

    # ---------------------------------------- ABSTRACT METHODS ----------------------------------------

    @abstractmethod
    async def _start_training_from_base_model(self) -> None:
        """Should be used to start a training on executer, e.g. self.executor.start(cmd)."""

    @abstractmethod
    async def _start_training_from_scratch(self) -> None:
        """Should be used to start a training from scratch on executer, e.g. self.executor.start(cmd).
        NOTE base_model_id is now accessible via self.training.base_model_id 
        the id of a pretrained model provided by self.provided_pretrained_models."""

    @abstractmethod
    def _can_resume(self) -> bool:
        """Override this method to return True if the trainer can resume training."""

    @abstractmethod
    async def _resume(self) -> None:
        """Is called when self.can_resume() returns True.
        One may resume the training on a previously trained model stored by self.on_model_published(basic_model)."""

    def _get_executor_error_from_log(self) -> Optional[str]:
        """Reports what went wrong to the Learning Loop by reading self.executor's log.

        The default recognises the CUDA failures every trainer hits. Override to add messages a
        particular training framework produces, and call super() to keep these. Read them from
        `get_process_log_by_lines`: the log also holds the output of the processes a retry follows,
        and a message found there ends the retry.
        """
        if self._executor is None:
            return None
        for line in self._executor.get_process_log_by_lines(tail=50):
            if 'CUDA out of memory' in line:
                return 'graphics card is out of memory'
            if 'CUDA error: invalid device ordinal' in line:
                return 'graphics card not found'
        return None

    @abstractmethod
    async def _detect(self, model_information: ModelInformation, images: List[str], model_folder: str) -> List[Detections]:
        """Called to run detections on a list of images."""
