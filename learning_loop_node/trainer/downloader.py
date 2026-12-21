import logging
import os

from ..data_classes.training import mask_filename
from ..data_exchanger import DataExchanger
from .exceptions import CriticalError

logger = logging.getLogger(__name__)


class TrainingsDownloader():

    def __init__(self, data_exchanger: DataExchanger, training_number: int):
        self.data_exchanger = data_exchanger
        self.training_number = training_number

    async def download_training_data(self, image_folder: str,
                                     mask_folder: str | None = None) -> tuple[list[dict], int]:
        """Download the images the loop chose for the training, with their annotations.

        With a `mask_folder`, the ground-truth masks of the images that have one are downloaded there as well (see
        `download_masks`). An image whose mask could not be downloaded is skipped like one that could not be
        downloaded itself, so every image returned with a `mask_updated` has its mask.
        """
        image_ids = await self.data_exchanger.fetch_training_image_uuids(self.training_number)
        image_data, skipped_image_count = await self.download_images_and_annotations(image_ids, image_folder)
        if mask_folder is not None:
            missing = await self.download_masks(image_data, mask_folder)
            image_data = [image for image in image_data if image['id'] not in missing]
            skipped_image_count += len(missing)
        return (image_data, skipped_image_count)

    async def download_images_and_annotations(self, image_ids: list[str], image_folder: str) -> tuple[list[dict], int]:
        image_data = await self.data_exchanger.download_images_data(image_ids)
        await self.data_exchanger.download_images(image_ids, image_folder)
        logger.info('filtering corrupt images')  # download only safes valid images
        valid_image_data: list[dict] = []
        skipped_image_count = 0
        for i in image_data:
            if os.path.isfile(f'{image_folder}/{i["id"]}.jpg'):
                valid_image_data.append(i)
            else:
                skipped_image_count += 1
        logger.info('Done downloading image data for %s images.', len(image_data))
        return (valid_image_data, skipped_image_count)

    async def download_masks(self, image_data: list[dict], mask_folder: str) -> set[str]:
        """Download the ground-truth masks of the images that have one to `mask_folder` and return the ids of the
        images whose mask could not be downloaded.

        A mask already there in its current version (see `mask_filename`) is not downloaded again. Every other file of
        these images is deleted: a mask's older versions, and the mask of an image that has none anymore.

        :raises CriticalError: If the images have masks and every one of them had to be downloaded and failed. A mask
            already there counts as usable, so a single failed download among cached masks only skips its image.
        """
        filenames = {image['id']: filename for image in image_data if (filename := mask_filename(image)) is not None}
        if not filenames:
            return set()
        os.makedirs(mask_folder, exist_ok=True)
        image_ids = {image['id'] for image in image_data}
        present = set()
        for filename in os.listdir(mask_folder):
            image_id = filename.split('_', 1)[0]
            if image_id in image_ids and filename != filenames.get(image_id):
                os.remove(f'{mask_folder}/{filename}')
            else:
                present.add(filename)

        new = {image_id: f'{mask_folder}/{filename}' for image_id, filename in filenames.items()
               if filename not in present}
        logger.info('Downloading %s of %s masks, the others are already there', len(new), len(filenames))
        await self.data_exchanger.download_masks(new)

        missing = {image_id for image_id, path in new.items() if not os.path.isfile(path)}
        if len(missing) == len(filenames):
            raise CriticalError(f'none of the {len(filenames)} masks could be downloaded')
        if missing:
            logger.warning('%s of %s masks could not be downloaded', len(missing), len(filenames))
        return missing
