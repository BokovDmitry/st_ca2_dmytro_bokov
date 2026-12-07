import cv2
import matplotlib.image as mpimg
import numpy as np


def apply_preprocessing(X_train, X_valid):
    X_train = np.array(list(map(img_preprocess, X_train)))
    X_valid = np.array(list(map(img_preprocess, X_valid)))
    return X_train, X_valid


def img_preprocess(img):
    img = mpimg.imread(img)
    return img_preprocess_no_imread(img)


def img_preprocess_no_imread(img):
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3,3), 0)
    img = cv2.resize(img, (200, 66))
    img = img/255
    return img