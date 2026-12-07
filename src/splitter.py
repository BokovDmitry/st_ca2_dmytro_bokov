from sklearn.model_selection import train_test_split

from src.config import datadir
from src.loader import load_steering_img


def split_data(data):
    image_paths, steerings = load_steering_img(datadir, data)
    X_train, X_valid, y_train, y_valid = train_test_split(image_paths, steerings, test_size=0.2, random_state=77)
    print(f"Training: {len(X_train)}, Validation: {len(X_valid)}")
    return X_train, X_valid, y_train, y_valid, image_paths