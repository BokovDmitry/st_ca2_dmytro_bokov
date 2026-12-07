from src import loader, data_explorer

def main():
    data = loader.load_data()
    print(data.head())
    print(data.shape)
    print(data.dtypes)
    print(data['track'].value_counts())
    data_explorer.summarise_data(data)
    bins, centre = data_explorer.bin_and_plot_data(data)

if __name__ == "__main__":
    main()
