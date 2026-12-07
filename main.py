import numpy as np
from src import loader, data_explorer, balancer, splitter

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

if __name__ == "__main__":
    main()
