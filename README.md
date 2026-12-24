# House Price Prediction – Comparazione di modelli di Machine Learning 

Click for: 
🇬🇧[![English](https://img.shields.io/badge/English-README_EN-1565C0?style=plastic)](README_EN.md)

Questo progetto, inizialmente sviluppato e testato utilizzando Jupyter Notebook e successivamente organizzato in moduli Python, si concentra sulla previsione dei prezzi degli immobili attraverso l'applicazione di diversi algoritmi di Machine Learning.

I modelli considerati sono:

- Linear Regression
- LASSO
- RIDGE
- Neural Network
- XGBoost

I modelli vengono addestrati e valutati attraverso un processo strutturato che comprende la preparazione dei dati, l'ottimizzazione degli iperparametri tramite K-Fold Cross-Validation e la valutazione delle prestazioni su dati non utilizzati durante l'addestramento.

Lo scopo finale è individuare il modello con le migliori capacità predittive e verificarne la capacità di generalizzazione su un dataset indipendente.

## 1. Struttura del progetto

```text
house_pricing_prediction/
│
├── main.py
├── requirements.txt
├── test_experiments.ipynb
├── README.md
├── README_EN.md
├── .gitignore
│
├── dataset/
│   ├── train_set_kc_house_data.csv
│   └── test_set_kc_house_data.csv
│
└── src/
    ├── data.py
    ├── evaluation.py
    ├── models.py
    └── preprocessing.py
```

### 1.1 **main.py**

File principale che contiene il flusso principale del progetto:

1) caricamento dei dati;

2) preprocessing con suddivisione dei dati;

3) ottimizzazione degli iperparametri tramite k-fold cross-validation;

4) addestramento dei modelli;

5) valutazione dei modelli sul test set;

6) selezione del modello migliore;

7) valutazione finale del modello selezionato su un secondo dataset indipendente.

## 1.2 **data.py**
Contiene la funzione `load_data()`, che permette di leggere un file CSV e restituire i dati sotto forma di DataFrame.

## 1.3 **preprocessing.py**

Il preprocessing dei dati prevede le seguenti operazioni:

- pulizia e preparazione del dataset;

- estrazione delle feature e della variabile target;

- suddivisione dei dati in training set, validation set e test set;

- applicazione dello scaling alle feature dei modelli che lo richiedono: lo scaler viene calcolato utilizzando esclusivamente i dati di training e successivamente applicato ai validation set e test set, evitando così il data leakage.

## 1.4 **models.py**

Contiene le funzioni relative ai diversi modelli utilizzati nel progetto. Per ciascun modello sono definite:

- la funzione per la k-fold cross-validation;

- la funzione per la creazione del modello a partire dai parametri specificati.
Ad esempio, per il modello Ridge sono presenti `k_fold_cross_validation_RIDGE(...)` e `create_Ridge(params)` dove `params` sono i parametri della funzione trovati con k-fold.

## 1.5 **evaluation.py**

Per la valutazione delle prestazioni dei modelli vengono utilizzate diverse metriche, principalmente messe a disposizione dalla libreria scikit-learn (sklearn). Queste metriche permettono di analizzare l'accuratezza delle predizioni da differenti punti di vista.

Le metriche considerate sono:

| Metrica | Nome completo | Descrizione |
|---|---|---|
| **R²** | R-squared | Misura la capacità del modello di spiegare la variabilità dei dati. |
| **MAE** | Mean Absolute Error | Misura l'errore medio assoluto tra valori predetti e osservati. |
| **RMSE** | Root Mean Squared Error | Misura la radice dell'errore quadratico medio, penalizzando maggiormente gli errori più grandi. |
| **MAPE** | Mean Absolute Percentage Error | Misura l'errore medio assoluto espresso in percentuale. |
| **95° percentile dell'errore assoluto** | 95th Percentile Absolute Error | Indica il valore al di sotto del quale si trova il 95% degli errori assoluti. |
Le metriche MAE, RMSE e MAPE sono calcolate utilizzando le funzioni 
`_mean_absolute_error_`, `_mean_squared_error_` e `_mean_absolute_percentage_error_` disponibili nella libreria sklearn.metrics.

Per R², valori più elevati indicano migliori prestazioni, mentre per MAE, RMSE, MAPE e 95° percentile dell'errore assoluto valori più bassi indicano un errore di predizione inferiore.

## 2. Notebook originale

Il file `test_experiments.ipynb` contiene la versione iniziale del progetto, sviluppata interamente all'interno di un unico Jupyter Notebook.

Durante lo sviluppo, il codice è stato successivamente riorganizzato in diversi moduli Python, con l'obiettivo di migliorare l'organizzazione, la leggibilità e la manutenibilità del progetto.

L'implementazione modulare, eseguita tramite `main.py`, rappresenta la **versione definitiva** del progetto.


## 3. **Dataset**
Il progetto utilizza il dataset King County House Sales, originariamente disponibile su Kaggle (https://www.kaggle.com/harlfoxem/housesalesprediction). I dati, forniti durante un corso universitario, contengono informazioni sulle compravendite immobiliari registrate nella contea di King, negli Stati Uniti, tra maggio 2014 e maggio 2015.
Il dataset originale è distribuito con licenza CC0 (Public Domain). I file utilizzati nel progetto sono stati forniti durante il corso universitario e mantengono come riferimento la fonte originale.

Il dataset principale (`train_set_kc_house_data`) è composto da una variabile target Y e 18 features X, tra cui l'anno di costruzione dell'immobile, il numero di piani e altre caratteristiche delle abitazioni.

Viene suddiviso in:

- _Training + Validation_: utilizzato per l'addestramento dei modelli e la selezione degli iperparametri tramite K-Fold Cross-Validation.

- _Test_: mantenuto separato durante la fase di addestramento e utilizzato per confrontare le prestazioni dei modelli.

Dopo aver selezionato il modello migliore, viene utilizzato un secondo dataset indipendente (`test_set_kc_house_data`) per valutarne le prestazioni su dati non utilizzati nelle fasi precedenti.

## 4. Preprocessing
La fase di _preprocessing_ si occupa della preparazione dei dati prima dell'addestramento dei modelli.

In particolare, vengono effettuate le operazioni di pulizia e preparazione del dataset, la separazione delle variabili esplicative (X) dalla variabile target (Y) e la suddivisione dei dati nei diversi set necessari per l'addestramento e la valutazione dei modelli.

Il dataset principale viene quindi organizzato in _training set_, _validation set_ e _test set_, mantenendo quest'ultimo separato durante le fasi di addestramento e selezione degli iperparametri.

## 5. **Scaling**
Lo scaling delle feature viene effettuato utilizzando `preprocessing.StandardScaler()` per i modelli che ne traggono beneficio, come Linear Regression, LASSO, Ridge e Neural Network.

Per evitare il data leakage, lo scaler viene sempre calcolato esclusivamente sui dati utilizzati per il training. Durante la k-fold cross-validation, per ogni fold lo scaler viene adattato (fit) solamente sui dati di training del fold e successivamente applicato ai dati di validation del fold. In questo modo, le informazioni contenute nei dati di validation non vengono utilizzate durante il processo di training.

Al termine della cross-validation, dopo la selezione degli iperparametri, il modello viene riaddestrato sui dati di training e lo scaler viene utilizzato per trasformare i dati di test. Lo scaler non viene mai adattato utilizzando il test set.

XGBoost non richiede lo scaling delle feature e viene quindi addestrato utilizzando i dati non scalati.

Nel caso in cui il modello migliore sia un modello che richiede scaling, il secondo dataset indipendente viene trasformato utilizzando lo scaler precedentemente ottenuto dai dati di training. Lo scaler non viene nuovamente addestrato sul secondo dataset.

## 6. **Esecuzione**
Per eseguire il progetto, posizionarsi nella directory principale del progetto e lanciare:

`python main.py`

Il file main.py contiene il punto di ingresso del programma:

`if __name__ == "__main__"`:
    `main()`

Questa istruzione fa sì che `main()` venga eseguita quando main.py viene eseguito direttamente.

## 7. **Dipendenze**
Le principali librerie utilizzate nel progetto sono:

- numpy
- pandas
- scikit-learn
- xgboost

Le dipendenze possono essere installate tramite:

``` bash
pip install -r requirements.txt`
```

dove `requirements.txt` contiene l'elenco delle librerie necessarie.

## 8. Installazione e riproduzione del progetto
Per riprodurre il progetto è possibile scaricare il repository direttamente da GitHub oppure clonarlo utilizzando Git.

**1. Scaricare il repository**

- **Clonare il repository**

Aprire il terminale e utilizzare il comando:
``` bash
git clone <URL_DEL_REPOSITORY>
```
dove <URL_DEL_REPOSITORY> deve essere sostituito dall'url vero e proprio.

- **Scaricare il repository**

In alternativa, è possibile scaricare il repository selezionando Code → Download ZIP direttamente dalla pagina GitHub.

**2. Accedere alla directory del progetto**
``` bash
cd house-price-prediction
```

**3. Installare le dipendenze**

Assicurarsi di avere Python installato e installare le librerie necessarie tramite:
``` bash
pip install -r requirements.txt
```

**4. Eseguire il progetto**

Dalla directory principale del progetto, eseguire:
``` bash
python main.py
```

## 9. **Risultati**
### 9.1 Confronto dei modelli
Dopo la fase di addestramento e ottimizzazione degli iperparametri tramite K-Fold Cross-Validation, i cinque modelli vengono confrontati utilizzando il test set del dataset principale.
Le prestazioni, come scritto in precedenza nella sezione 1.5, vengono valutate attraverso le metriche R², MAE, RMSE, MAPE e 95° percentile dell'errore assoluto.

La tabella seguente riassume i risultati ottenuti:

Il modello migliore viene selezionato sulla base del valore di Test Error, calcolato come (1 - R^2). Un valore più basso indica una maggiore capacità predittiva del modello.
In base ai risultati ottenuti, XGBoost risulta il modello con le migliori prestazioni, presentando un Test Error pari a 0.124 e un R² pari a 0.876.
È importante sottolineare che il risultato è rimasto invariato anche considerando le altre metriche di valutazione: XGBoost ha mantenuto le prestazioni migliori indipendentemente dalla metrica utilizzata per il confronto. Questo conferma la solidità del risultato e la maggiore capacità predittiva del modello rispetto alle alternative analizzate.

| Modello | R² | MAE (€) | RMSE (€) | MAPE (%) | P95 (€) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 0.707 | 119,922.792 | 186,764.918 | 24.027 | 322,598.032 |
| LASSO | 0.713 | 117,899.360 | 184,827.069 | 23.489 | 322,136.864 |
| RIDGE | 0.710 | 118,387.445 | 185,805.239 | 23.596 | 328,962.729 |
| Neural Network | 0.802 | 98,778.191 | 153,823.719 | 19.320 | 319,946.957 |
| **XGBoost** | **0.876** | **66,081.016** | **121,696.341** | **12.142** | **231,076.447** |

Il modello migliore viene selezionato sulla base del valore di Test Error, calcolato come (1 - R^2). Un valore più basso indica una maggiore capacità predittiva del modello.
In base ai risultati ottenuti, **XGBoost risulta il modello con le migliori prestazioni**, presentando un Test Error pari a 0.124 e un R² pari a 0.876.

**NOTA:** È importante sottolineare che il risultato è rimasto invariato anche considerando le altre metriche di valutazione: XGBoost ha mantenuto le prestazioni migliori indipendentemente dalla metrica utilizzata per il confronto. Questo conferma la solidità del risultato e la maggiore capacità predittiva del modello rispetto alle alternative analizzate.

### 9.2 Valutazione su un dataset indipendente
Dopo aver individuato XGBoost come modello con le migliori prestazioni sul test set del dataset principale, il modello viene valutato su un secondo dataset indipendente (`test_set_kc_house_data.csv`).

Questo ulteriore passaggio permette di verificare la capacità di generalizzazione del modello su dati non utilizzati durante le fasi di preprocessing, addestramento e selezione degli iperparametri.

Per garantire una valutazione coerente, vengono mantenute le stesse operazioni di preprocessing e, nel caso di modelli che richiedono lo scaling, viene riutilizzato lo scaler precedentemente adattato sui dati di training.
Le prestazioni vengono misurate utilizzando le stesse metriche adottate nel confronto iniziale: R², MAE, RMSE e MAPE.

I risultati sono:

| Modello     | Test Error |        R² |        MAE (€) |        RMSE (€) |   MAPE (%) |
|-------------|-----------:|----------:|---------------:|----------------:|-----------:|
| **XGBoost** |  **0.126** | **0.874** | **70,161.852** | **121,236.087** | **13.496** |

I risultati ottenuti sul dataset indipendente confermano le buone capacità di generalizzazione del modello XGBoost. Il modello raggiunge un R² pari a 0.874, con un MAE di circa 70.162 € e un RMSE di circa 121.236 €.

Le prestazioni risultano complessivamente in linea con quelle ottenute sul test set del dataset principale, evidenziando una buona capacità del modello di effettuare previsioni anche su dati non utilizzati durante le fasi precedenti del progetto.

