import ntpath
import os

import pandas as pd

from src.config import datadir, tracks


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