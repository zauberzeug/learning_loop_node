import time
from dataclasses import dataclass, field
from typing import Any

from ..enums import TrainerState
from ..helpers.misc import create_image_folder, create_inference_folder
from .general import Context


@dataclass(kw_only=True, slots=True)
class Inference:
    """A run of a model over the images the loop chose, done by a trainer node between its trainings.

    The loop lists the images under the inference's uuid; the node only detects and uploads them.
    """
    id: str  # the loop's inference uuid
    context: Context

    project_folder: str
    images_folder: str  # shared with the trainings of the project, so images are downloaded once
    inference_folder: str  # f'{project_folder}/inferences/{id}'

    model_uuid: str
    conf_threshold: float | None = None  # None: the model's own
    # the hyperparameters of the model's training, which hold the trainer's settings for detecting, and its variant
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    model_variant: str | None = None
    state: str = TrainerState.Initialized.value  # Initialized -> Detecting -> Detected -> DetectionUploading -> ReadyForCleanup

    start_time: float = field(default_factory=time.time)

    @classmethod
    def generate_inference(cls, project_folder: str, context: Context, data: dict[str, Any]) -> 'Inference':
        """The inference `begin_inference` describes with `data`, in its own folder of the project.

        :raise ValueError: if `data` lacks the inference uuid or the model uuid, or has an invalid confidence,
            hyperparameters or model variant.
        """
        if not isinstance(data.get('inference_uuid'), str) or not data['inference_uuid']:
            raise ValueError('inference_uuid missing or not a str')
        if not isinstance(data.get('model_uuid'), str) or not data['model_uuid']:
            raise ValueError('model_uuid missing or not a str')
        conf_threshold = data.get('conf_threshold')
        if conf_threshold is not None:
            if isinstance(conf_threshold, bool) or not isinstance(conf_threshold, (int, float)) \
                    or not 0 <= conf_threshold <= 1:
                raise ValueError(f'conf_threshold must be a number from 0 to 1, not {conf_threshold!r}')
            conf_threshold = float(conf_threshold)
        hyperparameters = data.get('hyperparameters') or {}
        if not isinstance(hyperparameters, dict):
            raise ValueError('hyperparameters must be a dict')
        model_variant = data.get('model_variant')
        if model_variant is not None and not isinstance(model_variant, str):
            raise ValueError('model_variant must be a str')
        inference_id = data['inference_uuid']
        return Inference(id=inference_id,
                         context=context,
                         project_folder=project_folder,
                         images_folder=create_image_folder(project_folder),
                         inference_folder=create_inference_folder(project_folder, inference_id),
                         model_uuid=data['model_uuid'],
                         conf_threshold=conf_threshold,
                         hyperparameters=hyperparameters,
                         model_variant=model_variant)
