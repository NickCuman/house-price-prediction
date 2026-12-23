import pandas as pd


def load_data(path):
    df = pd.read_csv(path, sep=",")

    print("Dati:", df.shape)

    return df