import numpy as np
import ntpath
import os

import pandas as pd

from src.config import correction, datadir, tracks


def load_data():
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
    logs = []
    for track in tracks:
        data = pd.read_csv(os.path.join(datadir, track, 'driving_log.csv'), names=columns)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        data['center'] = data['center'].apply(path_leaf)
        data['left'] = data['left'].apply(path_leaf)
        data['right'] = data['right'].apply(path_leaf)
        data['track'] = track
        logs.append(data)
    return pd.concat(logs, ignore_index=True)


def path_leaf(path):
    head, tail = ntpath.split(path)
    return tail

def load_steering_img(datadir, data):
    image_path = []
    steerings = []
    for i in range(len(data)):
        indexed_data = data.iloc[i]
        img_dir = os.path.join(datadir, indexed_data['track'], 'IMG')
        center, left, right = indexed_data['center'], indexed_data['left'], indexed_data['right']
        steering = float(indexed_data['steering'])

        image_path.append(os.path.join(img_dir, center.strip()))
        steerings.append(steering)
        image_path.append(os.path.join(img_dir, left.strip()))
        steerings.append(steering + correction)
        image_path.append(os.path.join(img_dir, right.strip()))
        steerings.append(steering - correction)
    image_paths = np.asarray(image_path)
    steerings = np.asarray(steerings)
    return image_paths, steerings