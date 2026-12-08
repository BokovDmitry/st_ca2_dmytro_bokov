import random

import matplotlib.image as mpimg
import numpy as np

from src.augmentor import random_augment
from src.preprocessor import img_preprocess_no_imread


def batch_generator(image_paths, steering_angles, batch_size, is_training):
    while True:
        batch_img = []
        batch_steering = []
        for i in range(batch_size):
            random_index = random.randint(0, len(image_paths)-1)
            if is_training:
                im, steering = random_augment(image_paths[random_index], steering_angles[random_index])
            else:
                im = mpimg.imread(image_paths[random_index])
                steering = steering_angles[random_index]

            img = img_preprocess_no_imread(im)
            batch_img.append(img)
            batch_steering.append(steering)
        yield(np.asarray(batch_img), np.asarray(batch_steering))