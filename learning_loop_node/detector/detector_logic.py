from typing import List, Protocol, runtime_checkable

import numpy as np

from ..data_classes import ImageMetadata, ImagesMetadata, ModelInformation


class DetectorLogicFactory(Protocol):
    """Protocol for building DetectorLogic instances.

    The factory controls how the detector is constructed — implementations
    can build synchronously or offload heavy work to a thread pool.
    `model_info.conf_threshold` is the confidence the detector filters at.
    """
    @property
    def model_format(self) -> str: ...

    async def build(self, model_info: ModelInformation) -> 'DetectorLogic': ...


class DetectorLogic(Protocol):
    """Protocol for detector implementations.

    Implementations receive the ModelInformation via their constructor (called by the
    DetectorLogic factory in DetectorNode) and are free to store or ignore it.
    """

    def evaluate(self, image: np.ndarray) -> ImageMetadata:
        """Evaluate the image and return the detections.

        Called by the detector node when an image should be evaluated (REST or SocketIO).
        The resulting detections should be stored in the ImageMetadata.
        Tags stored in the ImageMetadata will be uploaded to the learning loop.
        """
        ...

    def batch_evaluate(self, images: List[np.ndarray]) -> ImagesMetadata:
        """Evaluate a batch of images and return the detections.

        The resulting detections per image should be stored in the ImagesMetadata.
        Tags stored in the ImagesMetadata will be uploaded to the learning loop.
        """
        ...


@runtime_checkable
class MaskDetectorLogic(DetectorLogic, Protocol):
    """A detector logic that also predicts a mask of each image.

    The detector node calls these methods instead of `evaluate` and `batch_evaluate`. A mask is a uint8 array of the
    image's height and width whose values 0-255 are the confidence that a pixel is foreground. The node uploads it with
    its image as the prediction of the active model whenever it uploads the image, encoded as PNG only then; it never
    sends it to its clients. A mask of another type or shape is dropped with an error log, and its image is uploaded
    without it.
    """

    def evaluate_with_mask(self, image: np.ndarray) -> tuple[ImageMetadata, np.ndarray]:
        """Evaluate the image like `evaluate` and return its predicted mask as well."""
        ...

    def batch_evaluate_with_masks(self, images: list[np.ndarray]) -> tuple[ImagesMetadata, list[np.ndarray]]:
        """Evaluate a batch of images like `batch_evaluate` and return a predicted mask per image as well."""
        ...
