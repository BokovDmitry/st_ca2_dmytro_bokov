import numpy as np
from src import loader, data_explorer, balancer, splitter, preprocessor, model_trainer
from src.model import nvidia_model

np.random.seed(0)

def main():
    data = loader.load_data()
    data_explorer.summarise_data(data)
    bins, centre = data_explorer.bin_and_plot_data(data)
    balanced_data = balancer.balance_data(data, bins)
    data_explorer.plot_balanced_data(balanced_data, centre)
    data_explorer.summarise_data(balanced_data)

    X_train, X_valid, y_train, y_valid, image_paths = splitter.split_data(balanced_data)
    data_explorer.plot_validation_training_distribution(y_train, y_valid)

    data_explorer.show_original_and_preprocessed_sample_image(image_paths)
    data_explorer.display_augmented_and_original(X_train, y_train)
    X_train, X_valid = preprocessor.apply_preprocessing(X_train, X_valid)

    model = nvidia_model()
    model.summary()

    model_trainer.train_and_test_model(model, X_train, y_train, X_valid, y_valid, 'v0_basic_nvidia')

if __name__ == "__main__":
    main()
