import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import preprocessing

seed = 42

def clean_data(df):
    df = df.dropna()

    print("Shape dopo dropna:", df.shape)

    print("Colonne:", df.columns.tolist())
    print("\n")
    print("Prime cinque righe di dati:\n", df.head())

    return df

def prepare_features(df):

    #Separa il target dalle features:
    #Y = prezzo (terza colonna)
    #X = features (dalla quarta colonna in poi)

    #Prima trasformo tutto in un NumpyArray e poi prendo Y e X che a sua volta sono anche loro array

    # Rimuove gli headers e mantiene solamente i valori
    data = df.values    #trasformo tutto il dataframe pandas in un unico NumpyArray

    # Numero di campioni
    m = df.shape[0]

    print("Numero di campioni:", m)

    # Target Y: terza colonna, cioè il prezzo
    Y = data[:m, 2]     #estraggo parte dell'array

    # Features X: dalla quarta colonna in poi
    X = data[:m, 3:]    #estraggo parte dell'array

    # Nomi delle features
    feature_names = df.columns[3:]  #features_name è invece un pandas che contiene i nomi delle colonne

    # Dimensioni di X e Y
    print("X shape:", X.shape)
    print("Y shape:", Y.shape)

    # Descrizione delle features
    print(
        "\nDescrizione delle features:\n",
        pd.DataFrame(
            X,  #prendo X array e lo converto temporaneamente in un DataFrame
            columns=feature_names,  #dò i nomi alle colonne
            dtype=float     #forzo i valori di X come numeri decimali
        ).describe()    #.describe() calcola alcune statistiche per ogni features
    )

    return X, Y, feature_names, m

def calculate_split_sizes(m):

    m_train = int(2. / 3. * m)
    m_val = int((m - m_train) / 2.)
    m_test = m - m_train - m_val

    print("Quantitativo di dati per il training:", m_train)
    print("Quantitativo di dati per validation:", m_val)
    print("Quantitativo di dati per il test:", m_test)

    return m_train, m_val, m_test

def split_set(X, Y, m, m_train, m_val, m_test):
    X_train_and_val, X_Test, Y_train_and_val, Y_Test = train_test_split(X, Y, test_size=m_test / m, random_state=seed)
    X_train, X_val, Y_train, Y_val = train_test_split(X_train_and_val, Y_train_and_val, test_size=m_val / (m_train + m_val), random_state=seed)

    return (X_train_and_val,
            X_Test,
            Y_train_and_val,
            Y_Test,
            X_train,
            X_val,
            Y_train,
            Y_val
        )

def scale_data(X_train, X_val, X_Test, X_train_and_val):
    scaler = preprocessing.StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_Test_Scaled = scaler.transform(X_Test)
    X_train_and_val_scaled = scaler.transform(X_train_and_val)

    return X_train_scaled, X_val_scaled, X_Test_Scaled, X_train_and_val_scaled