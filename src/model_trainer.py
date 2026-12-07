import os

import matplotlib.pyplot as plt
import numpy as np



def train_and_test_model(model, X_train, y_train, X_valid, y_valid, model_name):
    print(f"Loss if the car always drove straight: {np.mean(y_valid**2):.4f}")
    history = model.fit(X_train, y_train, epochs=100, validation_data=(X_valid, y_valid), batch_size=100, verbose=1, shuffle=1)
    os.makedirs('models', exist_ok=True)
    model.save(f'models/{model_name}.keras')
    plot_loss(history, model_name)


def plot_loss(history, model_name):
    plt.figure()
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.legend(['training', 'validation'])
    plt.title(f'Loss - {model_name}')
    plt.xlabel('Epoch')
    os.makedirs('plots', exist_ok=True)
    plt.savefig(f'plots/{model_name}_loss.png')