from pathlib import Path

datadir = Path(__file__).resolve().parents[1] / 'data'
tracks = ['track1', 'track2']

num_bins = 25
samples_per_bin = 500

correction = 0.2