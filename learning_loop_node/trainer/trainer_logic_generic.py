import asyncio
import json
import logging
import shutil
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Coroutine, Dict, List, Optional

from fastapi.encoders import jsonable_encoder

from ..data_classes import (
    Context,
    Errors,
    Hyperparameter,
    Inference,
    PretrainedModel,
    Training,
    TrainingOut,
    TrainingStateData,
    TrainingStatus,
)
from ..enums import TrainerState
from ..helpers.misc import (
    create_project_folder,
    delete_all_training_folders,
    is_valid_uuid4,
)
from . import training_results
from .downloader import TrainingsDownloader
from .exceptions import CriticalError, HyperparameterMismatchError, NodeNeedsRestartError, TrainingRefusedError
from .hyperparameters import for_variant, resolve, warn_about_undeclared
from .io_helpers import ActiveTrainingIO, EnvironmentVars, InferenceIO, LastInferenceIO, LastTrainingIO
from .training_slot import TrainingSlot, training_slot_from_env
from .validation_set import assign_validation_set

if TYPE_CHECKING:
    from .trainer_node import TrainerNode

BASE_RETRY_DELAY = 5  # seconds before the first retry of a failed state
MAX_RETRY_DELAY = 300  # seconds

logger = logging.getLogger('learning_loop_node.trainer_logic_generic')


def _retry_delay(failures: int) -> float:
    """The wait before the next attempt of a state that has failed `failures` times in a row."""
    return min(BASE_RETRY_DELAY * 2 ** min(failures - 1, 16), MAX_RETRY_DELAY)


class TrainerLogicGeneric(ABC):

    def __init__(self, model_format: str, training_slot: TrainingSlot | None = None) -> None:

        # NOTE: model_format is used in the file path for the model on the server:
        # It acts as a key for list of files (cf. _get_latest_model_files)
        # '/{context.organization}/projects/{context.project}/models/{model_id}/{model_format}/file'
        self.model_format: str = model_format
        self.errors = Errors()
        self._state_failures: Dict[str, int] = {}  # failed attempts in a row, by error key
        self._stop_requested: bool = False  # set by a trainer that stopped its training process; not kept on restart

        self.training_task: Optional[asyncio.Task] = None
        self.shutdown_event: asyncio.Event = asyncio.Event()

        self._node: Optional['TrainerNode'] = None  # type: ignore
        self._last_training_io: Optional[LastTrainingIO] = None  # type: ignore

        self._training: Optional[Training] = None
        self._active_training_io: Optional[ActiveTrainingIO] = None

        # an inference is a job of its own, never run beside a training
        self.inference_task: asyncio.Task | None = None
        self._last_inference_io: LastInferenceIO | None = None
        self._inference: Inference | None = None
        self._inference_io: InferenceIO | None = None

        self._environment_vars = EnvironmentVars()
        self.training_slot = training_slot or training_slot_from_env()

    # ---------------------------------------- PROPERTIES TO AVOID CHECKING FOR NONE ----------------------------------------

    @property
    def node(self) -> 'TrainerNode':
        assert self._node is not None, 'node should be set by TrainerNode before initialization'
        return self._node

    @property
    def last_training_io(self) -> LastTrainingIO:
        assert self._last_training_io is not None, 'last_training_io should be set by TrainerNode before initialization'
        return self._last_training_io

    @property
    def active_training_io(self) -> ActiveTrainingIO:
        assert self._active_training_io is not None, 'active_training_io must be set, call `init` first'
        return self._active_training_io

    @property
    def training(self) -> Training:
        assert self._training is not None, 'training must be initialized, call `init` first'
        return self._training

    @property
    def last_inference_io(self) -> LastInferenceIO:
        assert self._last_inference_io is not None, 'last_inference_io should be set by TrainerNode before initialization'
        return self._last_inference_io

    @property
    def inference(self) -> Inference:
        assert self._inference is not None, 'no inference is active'
        return self._inference

    @property
    def inference_io(self) -> InferenceIO:
        assert self._inference_io is not None, 'no inference is active'
        return self._inference_io

    @property
    def hyperparameters(self) -> Dict[str, Any]:
        """The hyperparameters of the training, or while an inference runs those of its model's training."""
        if self._inference is not None:
            return self._inference.hyperparameters
        assert self._training is not None, 'Training should have data'
        return self._training.hyperparameters

    # ---------------------------------------- PROPERTIES ----------------------------------------

    @property
    def training_context(self) -> Optional[Context]:
        if self.training_active:
            return self.training.context
        return None

    @property
    def training_active(self) -> bool:
        """_training and _active_training_io are set in 'init_new_training' or 'init_from_last_training'.
        """
        return self._training is not None and self._active_training_io is not None

    @property
    def inference_active(self) -> bool:
        return self._inference is not None and self._inference_io is not None

    @property
    def state(self) -> str:
        """Returns the current state of the training.

        Without a training or an inference the state is `idle`, or `blocked` while a sibling node holds the training
        slot. A job resumed after a restart reports `waiting_for_slot` until it gets the slot: it has a job, so it is
        never `blocked`. An inference reports its own states (`initialized`, `detecting`, `detected`,
        `detection_uploading`, `ready_for_cleanup`).
        """
        if self.inference_active:
            if not self.training_slot.held:
                return TrainerState.WaitingForSlot.value
            return self.inference.state
        if not self.training_active:
            return TrainerState.Blocked.value if self.training_slot.taken_by_sibling else TrainerState.Idle.value
        if not self.training_slot.held:
            return TrainerState.WaitingForSlot.value
        if self.training.training_state is None:
            return TrainerState.Idle.value
        return self.training.training_state

    @property
    def training_uptime(self) -> Optional[float]:
        """Lifetime of the current training or inference, from its initialization."""
        if self.inference_active:
            return time.time() - self.inference.start_time
        if self.training_active:
            return time.time() - self.training.start_time
        return None

    @property
    def hyperparameters_for_state_sync(self) -> Optional[Dict]:
        """Used in sync_confusion_matrix and send_status to provide information about the training configuration.
        """
        if self._training:
            return self._training.hyperparameters
        return None

    @property
    def general_progress(self) -> Optional[float]:
        """Represents the progress for different states, should run from 0 to 100 for each state.
        Note that training_progress and detection_progress need to be implemented in the specific trainer.
        """
        if self.inference_active:
            return self.detection_progress if self.inference.state == TrainerState.Detecting else None
        if not self.training_active:
            return None

        t_state = self.training.training_state
        if t_state == TrainerState.DataDownloading:
            return self.node.data_exchanger.progress
        if t_state == TrainerState.TrainingRunning:
            return self.training_progress

        return None

    # ---------------------------------------- ABSTRACT PROPERTIES ----------------------------------------

    @property
    @abstractmethod
    def training_progress(self) -> Optional[float]:
        """Represents the training progress."""
        raise NotImplementedError

    @property
    @abstractmethod
    def detection_progress(self) -> Optional[float]:
        """Represents the progress of an inference's `detecting` state."""
        raise NotImplementedError

    @property
    @abstractmethod
    def model_architecture(self) -> Optional[str]:
        """Returns the architecture name of the model if available"""
        raise NotImplementedError

    @property
    @abstractmethod
    def provided_pretrained_models(self) -> List[PretrainedModel]:
        """Returns the list of provided pretrained models.
        The names of the models will come back as model_uuid_or_name in the training details.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def provided_hyperparameters(self) -> list[Hyperparameter]:
        """Returns the hyperparameters this trainer accepts; an empty list leaves them unchecked."""
        raise NotImplementedError

    # ---------------------------------------- METHODS ----------------------------------------

    # NOTE: Trainings are started by the Learning Loop via the begin_training event
        # or by the trainer itself via try_continue_run_if_incomplete.
        # The trainer will then initialize a new training object and start the training loop.
        # Initializing a new training object will create the folder structure for the training.
        # The training loop will then run through the states of the training.

    def generate_status_for_loop(self, trainer_uuid: str, trainer_name: str) -> TrainingStatus:

        status = TrainingStatus(id=trainer_uuid,
                                name=trainer_name,
                                state=self.state,
                                errors={},
                                uptime=self.training_uptime,
                                progress=self.general_progress)

        status.pretrained_models = self.provided_pretrained_models
        status.hyperparameters = self.provided_hyperparameters
        status.architecture = self.model_architecture

        if self._training:
            status.errors = self.errors.errors
            status.context = self.training_context
        elif self._inference:
            status.errors = self.errors.errors
            status.context = self._inference.context
            status.inference_id = self._inference.id

        return status

    async def try_continue_run_if_incomplete(self) -> bool:
        """Tries to continue a training or an inference that was not finished.
        """
        if self.training_active or self.inference_active:
            return False
        if self.last_training_io.exists():
            self._init_from_last_training()
            logger.info('found incomplete training, continuing now.')
            self._begin_training_task()
            return True
        if self.last_inference_io.exists():
            self._inference = self.last_inference_io.load()
            self._inference_io = InferenceIO(self._inference.inference_folder, self.node.loop_communicator,
                                             self._inference.context)
            logger.info('found incomplete inference %s, continuing now.', self._inference.id)
            self._begin_inference_task()
            return True
        return False

    def _init_from_last_training(self) -> None:
        """Initializes a new training object from the last training saved on disc via last_training_io.

        The hyperparameters are resolved again, since the training may have been saved before this trainer declared
        them. If one no longer fits, the training continues with the values it was saved with, since it already runs
        with them.
        """
        self._training = self.last_training_io.load()
        assert self._training is not None and self._training.training_folder is not None, 'could not restore training folder'
        try:
            declared = for_variant(self.provided_hyperparameters, self._training.model_variant)
            self._training.hyperparameters = resolve(declared, self._training.hyperparameters)
        except CriticalError as e:
            logger.warning('restored training does not fit the declared hyperparameters, continuing with the saved '
                           'values: %s', e)
        logger.info('restored training: \n%s', self._training)
        self._active_training_io = ActiveTrainingIO(
            self._training.training_folder, self.node.loop_communicator, self._training.context)

    async def begin_training(self, organization: str, project: str, training_config: Dict) -> None:
        """Called on `begin_training` event from the Learning Loop.

        The hyperparameters are resolved and the training slot is taken before anything is set up, so a refused
        training leaves the previous training folders in place.

        :raise TrainingRefusedError: if a training or an inference is active or a sibling node holds the training slot.
        :raise HyperparameterMismatchError: if a hyperparameter does not fit its declaration.
        """
        self._refuse_if_busy()
        training_config = self._with_resolved_hyperparameters(training_config)
        context = Context(organization=organization, project=project)
        self.training_slot.claim(self._slot_claim(context, training_config.get('training_number')))
        try:
            self._init_new_training(context, training_config)
        except Exception:
            self.training_slot.release()
            raise
        self._begin_training_task()

    async def begin_inference(self, organization: str, project: str, inference_config: Dict) -> None:
        """Called on `begin_inference` event from the Learning Loop: detect the images the loop lists for the inference
        with the model `model_uuid`, at `conf_threshold` if one is given, and upload the detections.
        `hyperparameters` and `model_variant` are those of the model's training; while the inference runs,
        `self.hyperparameters` returns them, resolved like a training's.

        The training slot is taken before anything is set up, so a refused inference leaves nothing behind.

        :raise TrainingRefusedError: if a training or an inference is active or a sibling node holds the training slot.
        :raise ValueError: if the config lacks the inference or model uuid or has an invalid confidence,
            hyperparameters or model variant.
        """
        self._refuse_if_busy()
        context = Context(organization=organization, project=project)
        self.training_slot.claim(self._inference_slot_claim(context, inference_config.get('inference_uuid')))
        try:
            inference = Inference.generate_inference(create_project_folder(context), context, inference_config)
        except Exception:
            self.training_slot.release()
            raise
        inference.hyperparameters = self._resolved_for_inference(inference.hyperparameters, inference.model_variant)
        self._inference = inference
        self._inference_io = InferenceIO(inference.inference_folder, self.node.loop_communicator, context)
        self.last_inference_io.save(inference)
        logger.info('new inference initialized: %s', inference)
        self._begin_inference_task()

    def _resolved_for_inference(self, received: dict[str, Any], variant: str | None) -> dict[str, Any]:
        """The hyperparameters of the model's training, with the declared defaults for the ones it did not report.

        A value that no longer fits its declaration is kept: the model was trained with it.
        """
        if not self.provided_hyperparameters:
            return dict(received)
        declared = for_variant(self.provided_hyperparameters, variant) if variant else self.provided_hyperparameters
        try:
            return resolve(declared, received)
        except CriticalError as e:
            logger.warning('the hyperparameters of the model do not fit the declared ones, keeping them: %s', e)
            return {**resolve(declared, {}), **received}

    def _refuse_if_busy(self) -> None:
        """:raise TrainingRefusedError: if a training or an inference is active."""
        if self.training_active:
            raise TrainingRefusedError(f'training {self.training.id} is still active')
        if self.inference_active:
            raise TrainingRefusedError(f'inference {self.inference.id} is still active')

    def _with_resolved_hyperparameters(self, training_config: dict) -> dict:
        """Returns ``training_config`` with its hyperparameters resolved against the declared ones.

        A config without a hyperparameters dict or a model variant is returned as it is, for
        ``Training.generate_training`` to reject.

        :raise HyperparameterMismatchError: if a hyperparameter does not fit its declaration.
        """
        received = training_config.get('hyperparameters')
        variant = training_config.get('model_variant')
        if not self.provided_hyperparameters or not isinstance(received, dict) or not isinstance(variant, str):
            return training_config
        declared = for_variant(self.provided_hyperparameters, variant)
        try:
            resolved = resolve(declared, received)
        except CriticalError as e:
            raise HyperparameterMismatchError(str(e)) from e
        warn_about_undeclared(declared, received)
        return {**training_config, 'hyperparameters': resolved}

    def _begin_training_task(self) -> None:
        # NOTE: Task object is used to potentially cancel the task
        self.training_task = asyncio.get_event_loop().create_task(self._run())

    def _begin_inference_task(self) -> None:
        self.inference_task = asyncio.get_event_loop().create_task(self._run_inference())

    def _init_new_training(self, context: Context, training_config: Dict) -> None:
        """Called on `begin_training` event from the Learning Loop.
        Note that training_config needs the entries 'categories', 'model_variant' and 'training_number',
        but also the hyperparameter entries.
        'base_model_uuid' is optional if the training is continued from a previous training.
        """
        project_folder = create_project_folder(context)
        if not self._environment_vars.keep_old_trainings:
            delete_all_training_folders(project_folder)
        self._training = Training.generate_training(project_folder, context, training_config)

        self._active_training_io = ActiveTrainingIO(
            self._training.training_folder, self.node.loop_communicator, context)
        logger.info('new training initialized: %s', self._training)

    async def _run(self) -> None:
        """Called on `begin_training` event from the Learning Loop. 
        Either via `begin_training` or `try_continue_run_if_incomplete`.
        """
        self.errors.reset_all()
        self._state_failures.clear()
        try:
            await self.training_slot.wait_for(self._slot_claim(self.training.context, self.training.training_number))
            await self._training_loop()
        except asyncio.CancelledError:
            if not self.shutdown_event.is_set():
                logger.info('CancelledError in _run - training task was cancelled but not by shutdown event')
                self.training.training_state = TrainerState.ReadyForCleanup
                self.last_training_io.save(self.training)
                await self._clear_training()
                self._may_restart()
            else:
                logger.info('CancelledError in _run - shutting down')
        except Exception:
            logger.exception('(Ignored) exception in trainer_logic._run:')
        finally:
            self._training = None
            self.training_slot.release()

    def _slot_claim(self, context: Context, training_number: Any) -> str:
        return f'node {self.node.uuid}, training #{training_number} of {context.organization}/{context.project}'

    async def _run_inference(self) -> None:
        """Run the inference's states; started by `begin_inference` or `try_continue_run_if_incomplete`.

        An aborted inference is cleared, one ended by a shutdown stays on disk to be resumed.
        """
        self.errors.reset_all()
        self._state_failures.clear()
        try:
            await self.training_slot.wait_for(self._inference_slot_claim(self.inference.context, self.inference.id))
            await self._inference_loop()
        except asyncio.CancelledError:
            if not self.shutdown_event.is_set():
                logger.info('inference task was cancelled but not by shutdown event, cleaning up')
                await self._clear_inference()
            else:
                logger.info('CancelledError in _run_inference - shutting down')
        except Exception:
            logger.exception('(Ignored) exception in trainer_logic._run_inference:')
        finally:
            self._inference = None
            self._inference_io = None
            self.training_slot.release()

    def _inference_slot_claim(self, context: Context, inference_id: Any) -> str:
        return f'node {self.node.uuid}, inference {inference_id} of {context.organization}/{context.project}'

    # ---------------------------------------- TRAINING STATES ----------------------------------------

    async def _training_loop(self) -> None:
        """Cycle through the training states until the training is finished or 
        a critical error occurs (asyncio.CancelledError or CriticalError).
        """
        assert self.training_active

        while self._training is not None:
            tstate = self.training.training_state
            await asyncio.sleep(0.6)  # Note: Required for pytests!

            if tstate == TrainerState.Initialized:  # -> DataDownloading -> DataDownloaded
                await self._perform_state('prepare', TrainerState.DataDownloading, TrainerState.DataDownloaded, self._prepare)
            elif tstate == TrainerState.DataDownloaded:  # -> TrainModelDownloading -> TrainModelDownloaded
                await self._perform_state('download_model', TrainerState.TrainModelDownloading, TrainerState.TrainModelDownloaded, self._download_model)
            elif tstate == TrainerState.TrainModelDownloaded:  # -> TrainingRunning -> TrainingFinished
                await self._perform_state('run_training', TrainerState.TrainingRunning, TrainerState.TrainingFinished, self._train)
            elif tstate == TrainerState.TrainingFinished:  # -> ConfusionMatrixSyncing -> ConfusionMatrixSynced
                await self._perform_state('sync_confusion_matrix', TrainerState.ConfusionMatrixSyncing, TrainerState.ConfusionMatrixSynced, self._sync_training)
            elif tstate == TrainerState.ConfusionMatrixSynced:  # -> TrainModelUploading -> TrainModelUploaded
                await self._perform_state('upload_model', TrainerState.TrainModelUploading, TrainerState.TrainModelUploaded, self._upload_model)
            elif tstate == TrainerState.ReadyForCleanup:  # -> Idle (RESTART or _training = None)
                await self._clear_training()
                self._may_restart()
            else:
                # TrainModelUploaded; also a training saved by an older node in one of the detection states it ran
                # after the upload: a training no longer detects, an inference does
                self.training.training_state = TrainerState.ReadyForCleanup
                self.last_training_io.save(self.training)

    async def _inference_loop(self) -> None:
        """Cycle through the inference states until the inference is cleared."""
        assert self.inference_active

        while self._inference is not None:
            state = self.inference.state
            await asyncio.sleep(0.6)  # Note: Required for pytests!

            if state == TrainerState.Initialized:  # -> Detecting -> Detected
                await self._perform_state('detecting', TrainerState.Detecting, TrainerState.Detected, self._do_detections)
            elif state == TrainerState.Detected:  # -> DetectionUploading -> ReadyForCleanup
                await self._perform_state('upload_detections', TrainerState.DetectionUploading,
                                          TrainerState.ReadyForCleanup, self.inference_io.upload_detections)
            elif state == TrainerState.ReadyForCleanup:  # -> Idle (RESTART or _inference = None)
                await self._clear_inference()
                self._may_restart()
            else:
                logger.warning('inference %s is in the unexpected state %s, ending it', self.inference.id, state)
                self.inference.state = TrainerState.ReadyForCleanup

    async def _perform_state(self, error_key: str, state_during: TrainerState, state_after: TrainerState, action: Callable[[], Coroutine], reset_early=False):
        '''
        Perform a state of the training or the inference and handle errors.
        - If the training is aborted, the CancelledError moves it to ReadyForCleanup; on shutdown it is re-raised.
        - States can raise a CriticalError indicating that there is no point in retrying the state.
        - If any other error occurs, the error is stored in the errors object and the state is reset to the previous state.
          The state is retried after a wait until the training is aborted.
        '''

        if failures := self._state_failures.get(error_key):
            await asyncio.sleep(_retry_delay(failures))
        await asyncio.sleep(0.1)
        logger.info('Performing state: %s', state_during)
        previous_state = self._job_state
        self._job_state = state_during
        await asyncio.sleep(0.1)
        if reset_early:
            self.errors.reset(error_key)

        try:
            await action()

        except asyncio.CancelledError:
            if self.shutdown_event.is_set():
                logger.info('CancelledError in %s - shutdown event set', state_during)
                raise
            logger.info('CancelledError in %s - cleaning up', state_during)
            self._job_state = TrainerState.ReadyForCleanup
        except CriticalError as e:
            logger.error('CriticalError in %s - Exception: %s', state_during, e)
            self.errors.set(error_key, str(e))
            self._job_state = TrainerState.ReadyForCleanup
        except NodeNeedsRestartError:
            logger.error('Node Restart Requested')
            sys.exit(0)
        except Exception as e:
            print('Error in %s - Exception: %s', state_during, e, flush=True)
            self.errors.set(error_key, str(e))
            logger.exception('Error in %s - Exception: %s', state_during, e)
            self._state_failures[error_key] = self._state_failures.get(error_key, 0) + 1
            self._job_state = previous_state
            return
        else:
            logger.info('Successfully finished state: %s', state_during)
            if not reset_early:
                self.errors.reset(error_key)
            self._job_state = state_after

        self._state_failures.pop(error_key, None)
        if self._inference is not None:
            self.last_inference_io.save(self._inference)
        else:
            self.last_training_io.save(self.training)

    @property
    def _job_state(self) -> str:
        """The state of the inference, if one runs, else of the training."""
        if self._inference is not None:
            return self._inference.state
        return self.training.training_state

    @_job_state.setter
    def _job_state(self, state: str) -> None:
        if self._inference is not None:
            self._inference.state = state
        else:
            self.training.training_state = state

    async def _prepare(self) -> None:
        """Downloads the images the loop chose for the training to the images_folder and saves their annotations
        to training.data.image_data.
        Moves part of the train images to `val` if `compute_validation_set` asks for it (see `validation_set`).
        A malformed `upload_examples` or `upload_logs` ends the training here, before it has run.
        """
        training_results.check_hyperparameters(self.training.hyperparameters)
        self.node.data_exchanger.set_context(self.training.context)
        downloader = TrainingsDownloader(self.node.data_exchanger, self.training.training_number)
        image_data, skipped_image_count = await downloader.download_training_data(self.training.images_folder)
        assign_validation_set(image_data, self.training.hyperparameters)

        self.training.image_data = image_data
        self.training.skipped_image_count = skipped_image_count
        for set_name, images in (('train', self.training.train_images()),
                                 ('test', self.training.test_images()),
                                 ('validation', self.training.val_images())):
            if not images:
                raise CriticalError(f'The training has no {set_name} images')

    async def _download_model(self) -> None:
        """If training is continued, the model is downloaded from the Learning Loop to the training_folder.
        The downloaded model.json file is renamed to base_model.json because a new model.json will be created during training.
        """
        base_model_uuid = self.training.base_model_uuid
        base_model_uuid_is_none = base_model_uuid is None
        base_model_uuid_is_valid = is_valid_uuid4(base_model_uuid)

        if not base_model_uuid_is_none and not base_model_uuid_is_valid:
            logger.warning(
                'base model uuid was provided but was not valid (base_model_uuid: %s).\nSkipping download and starting training from scratch.', base_model_uuid)
            return

        if base_model_uuid_is_none:
            logger.info('No base model provided (base_model_uuid: %s).\nStarting training from scratch.', base_model_uuid)
            return

        logger.info('loading model from Learning Loop')
        logger.info('downloading model %s as %s', base_model_uuid, self.model_format)
        assert base_model_uuid is not None
        await self.node.data_exchanger.download_model(self.training.training_folder, self.training.context, base_model_uuid, self.model_format)
        shutil.move(f'{self.training.training_folder}/model.json',
                    f'{self.training.training_folder}/base_model.json')

    async def _sync_training(self) -> None:
        """Syncronizes the training with the Learning Loop via the update_training endpoint.
        NOTE: This stage sets the errors explicitly because it may be used inside the training stage.
        """
        if not self.node.sio_client or not self.node.sio_client.connected:
            raise ConnectionError('SocketIO client is not connected')

        error_key = 'sync_confusion_matrix'
        try:
            new_best_model = self._get_new_best_training_state()
            if new_best_model:
                sets = [image['set'] for image in self.training.image_data or []]
                new_training = TrainingOut(trainer_id=self.node.uuid,
                                           trainer_name=self.node.name,
                                           confusion_matrix=new_best_model.confusion_matrix,
                                           train_image_count=sets.count('train') + sets.count('val'),
                                           test_image_count=sets.count('test'),
                                           hyperparameters=self.hyperparameters_for_state_sync,
                                           best_epoch=new_best_model.epoch)
                await asyncio.sleep(0.1)  # NOTE needed for tests.

                result = await self.node.sio_client.call('update_training', (
                    self.training.context.organization, self.training.context.project, jsonable_encoder(new_training)))
                if isinstance(result,  dict) and result['success']:
                    logger.info('successfully updated training %s', asdict(new_training))
                    self._on_metrics_published(new_best_model)
                else:
                    raise Exception(f'Error for update_training: Response from loop was : {result}')
        except Exception as e:
            logger.exception('Error during confusion matrix syncronization')
            self.errors.set(error_key, str(e))
            raise
        self.errors.reset(error_key)

    async def _upload_model(self) -> None:
        """Uploads the latest model and then its training results to the Learning Loop.
        The results never fail the state (see `training_results`).
        """
        new_model_uuid = await self._upload_model_return_new_model_uuid(self.training.context)
        logger.info('Successfully uploaded model and received new model id: %s', new_model_uuid)
        await training_results.upload_results(self.training, model_uuid=new_model_uuid, node_name=self.node.name,
                                              node_uuid=self.node.uuid, get_results=self._get_training_results,
                                              stop_requested=self._stop_requested,
                                              data_exchanger=self.node.data_exchanger)

    async def _upload_model_return_new_model_uuid(self, context: Context) -> str:
        """Upload model files, usually pytorch model (.pt) hyp.yaml and the converted .wts file.
        Note that with the latest trainers the conversion to (.wts) is done by the trainer.
        The conversion from .wts to .engine is done by the detector (needs to be done on target hardware).
        Note that trainer may train with different classes, which is why we send an initial model.json file.
        A format the loop already stores counts as uploaded.
        The model UUID is kept beside the upload progress, so a retry after a restart still knows it.

        :return: The new model UUID.
        :raise CriticalError: If the latest model files cannot be obtained,
            or the model is uploaded but its UUID is unknown.
        :raise ModelUploadFailedError: If the loop could not store a model file; the state is retried.
        """

        files = await self._get_latest_model_files()
        if files is None or len(files) == 0:
            raise CriticalError('Could not get latest model files. Training might have failed.')

        if isinstance(files, List):
            files = {self.model_format: files}
        assert isinstance(files, Dict), f'can only upload model as list or dict, but was {files}'

        already_uploaded_formats = self.active_training_io.load_model_upload_progress()

        for file_format in [f for f in files if f not in already_uploaded_formats]:
            _files = files[file_format] + [self._dump_model_json()]
            assert len([f for f in _files if 'model.json' in f]) == 1, "model.json must be included exactly once"

            model_uuid = await self.node.data_exchanger.upload_model_get_uuid(context, _files, self.training.training_number, file_format)
            if model_uuid is not None:
                self.active_training_io.save_uploaded_model_uuid(model_uuid)

            already_uploaded_formats.append(file_format)
            self.active_training_io.save_model_upload_progress(already_uploaded_formats)

        try:
            return self.active_training_io.load_uploaded_model_uuid()
        except FileNotFoundError as e:
            raise CriticalError('The model is uploaded, but the loop never answered with its id') from e

    def _dump_model_json(self) -> str:
        """Dump the categories and the trainer's model metadata to a json file and return its path."""
        content = None
        if self._training:
            content = {'categories': [asdict(c) for c in self._training.categories],
                       **{key: value for key, value in self._get_model_metadata().items() if value is not None}}
        json_path = '/tmp/model.json'
        with open(json_path, 'w') as f:
            json.dump(content, f)
        return json_path

    async def _clear_training(self):
        """Clears the training data after a training has finished.
        """
        await self._clear_training_data(self.training.training_folder)
        self.last_training_io.delete()

        await self.node.send_status()
        self._training = None

    async def _clear_inference(self) -> None:
        """Deletes the inference's folder and its file after it has finished or was aborted; the images stay."""
        shutil.rmtree(self.inference.inference_folder, ignore_errors=True)
        self.last_inference_io.delete()
        await self.node.send_status()  # the last report with the inference, and its errors if it failed
        self._inference = None
        self._inference_io = None

    # ---------------------------------------- OTHER METHODS ----------------------------------------

    async def on_shutdown(self) -> None:
        self.shutdown_event.set()
        await self.abort()
        await self.abort_inference()

    async def stop(self) -> None:
        """Stop a running training but keep its model. In every other state a stop does nothing."""
        if not self.training_active or self.training.training_state != TrainerState.TrainingRunning:
            logger.info('Received stop in state %s. This is ignored.', self.training.training_state if self.training_active else None)
            return
        await self._stop_running_training()

    async def _stop_running_training(self) -> None:
        """End the running training so it winds down with its model. This base class cannot, so it aborts."""
        await self.abort()

    async def abort(self):
        """Abort the training: cancel the task immediately and discards in-progress model.
        """
        if not self.training_active:
            return
        if self.training_task:
            logger.info('aborting training task')
            if self.training_task.cancel():
                try:
                    await self.training_task
                except asyncio.CancelledError:
                    pass
                logger.info('aborted training task')
                self._may_restart()

    async def abort_inference(self) -> None:
        """Abort the inference: cancel its task and drop the detections it has not uploaded yet."""
        if not self.inference_active or not self.inference_task:
            return
        logger.info('aborting inference task')
        if self.inference_task.cancel():
            try:
                await self.inference_task
            except asyncio.CancelledError:
                pass
            logger.info('aborted inference task')

    def _may_restart(self) -> None:
        """If the environment variable RESTART_AFTER_TRAINING is set, the trainer will restart after a training or an
        inference.
        """
        if self._environment_vars.restart_after_training:
            logger.info('restarting')
            sys.exit(0)
        else:
            logger.info('not restarting')
    # ---------------------------------------- ABSTRACT METHODS ----------------------------------------

    @abstractmethod
    async def _train(self) -> None:
        """Should be used to execute a training.
        At this point, images are already downloaded to the images_folder and annotations are saved in training.data.image_data.
        If a training is continued, the model is already downloaded.
        The model should be synchronized with the Learning Loop via self._sync_confusion_matrix() every now and then.
        asyncio.CancelledError should be catched and re-raised.
        """
        raise NotImplementedError

    @abstractmethod
    async def _do_detections(self) -> None:
        """Should be used to infer the detections of the inference's images with its model and save them to drive.
        inference_io.save_detections(...) should be used to store the detections.
        asyncio.CancelledError should be catched and re-raised.
        """
        raise NotImplementedError

    @abstractmethod
    def _get_new_best_training_state(self) -> Optional[TrainingStateData]:
        """Is called frequently by `_sync_training` during training to check if a new "best" model is availabe.
        Returns None if no new model could be found. Otherwise TrainingStateData(confusion_matrix, meta_information).
        `confusion_matrix` contains a dict of all classes:
            - The classes must be identified by their uuid, not their name.
            - For each class a dict with tp, fp, fn is provided (true positives, false positives, false negatives).
        `meta_information` can hold any data which is helpful for self._on_metrics_published to store weight file etc for later upload via self.get_model_files
        `epoch` is the epoch number of the best model.
        """
        raise NotImplementedError

    @abstractmethod
    def _on_metrics_published(self, training_state_data: TrainingStateData) -> None:
        """Called after the metrics corresponding to TrainingStateData have been successfully send to the Learning Loop.
        Receives the TrainingStateData object which was returned by self._get_new_best_training_state. 
        If above function returns None, this function is not called.
        The respective files for this model should be stored so they can be later uploaded in get_latest_model_files.
        """
        raise NotImplementedError

    @abstractmethod
    async def _get_latest_model_files(self) -> Dict[str, List[str]]:
        """Called when the Learning Loop requests to backup the latest model for the training.
        This function is used to __generate and gather__ all files needed for transfering the actual data from the trainer node to the Learning Loop.
        In the simplest implementation this method just renames the weight file (e.g. stored in TrainingStateData.meta_information) into a file name like latest_published_model

        The function should return a list of file paths which describe the model per format.
        These files must contain all data neccessary for the trainer to resume a training (eg. weight file, hyperparameters, etc.)
        and will be stored in the Learning Loop unter the format of this trainer.
        Note: by convention the weightfile should be named "model.<extension>" where extension is the file format of the weightfile.
        For example "model.pt" for pytorch or "model.weights" for darknet/yolo.

        If a trainer can also generate other formats (for example for an detector),
        a dictionary mapping format -> list of files can be returned.

        If the function returns an empty dict, something went wrong and the model upload will be skipped.
        """
        raise NotImplementedError

    def _get_training_results(self, training_folder: Path) -> dict[str, list[Path]]:
        """Called when the model is uploaded. Returns the result files of the training by part, stored beside the model.
        The parts are `core` (always uploaded) and `examples` and `logs` (uploaded only if `upload_examples` and
        `upload_logs` are true); see `training_results`. Directories go in as a whole. Name only results, never the
        dataset. Default: no results, and nothing is uploaded.
        """
        return {}

    def _get_model_metadata(self) -> dict[str, Any]:
        """Return the values the trainer determined for this model, to be merged into its model.json.

        Called when the files of `_get_latest_model_files` are uploaded.
        The keys must be fields of `ModelInformation` (e.g. `conf_threshold`) so detectors can read them.
        A value of `None` is left out of the file.
        """
        return {}

    @abstractmethod
    async def _clear_training_data(self, training_folder: str) -> None:
        """Called after a training has finished. Deletes all data that is not needed anymore after a training run. 
        This can be old weightfiles or any additional files.
        """
        raise NotImplementedError
