from src import loader

def main():
    data = loader.load_data()
    print(data.head())
    print(data.shape)
    print(data.dtypes)
    print(data['track'].value_counts())

if __name__ == "__main__":
    main()
