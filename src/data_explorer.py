import matplotlib.pyplot as plt
import numpy as np

from src.config import num_bins, samples_per_bin

def bin_and_plot_data(data):
    hist, bins = np.histogram(data['steering'], num_bins)
    print(bins)
    centre = (bins[:-1] + bins[1:])*0.5
    plt.bar(centre, hist, width=0.05)
    plt.title('Steering before balancing')
    plt.xlabel('Steering')
    plt.ylabel('Number of frames')
    plt.show()
    return bins, centre

def plot_balanced_data(balanced_data, centre):
    hist, _ = np.histogram(balanced_data['steering'], num_bins)
    plt.bar(centre, hist, width=0.05)
    plt.plot((np.min(balanced_data['steering']), np.max(balanced_data['steering'])), (samples_per_bin, samples_per_bin))
    plt.title('Steering after balancing')
    plt.xlabel('Steering')
    plt.ylabel('Number of frames')
    plt.show()

def summarise_data(data):
    print(f"Frames per track:\n{data['track'].value_counts()}")
    print(f"Total: {len(data)} frames, {len(data) * 3} images from 3 cameras")
    print(data[['steering', 'throttle', 'reverse', 'speed']].describe())