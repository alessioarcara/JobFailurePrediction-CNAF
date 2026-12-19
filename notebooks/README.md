# Notebook

Cinque notebook, numerati nell'ordine in cui è stato fatto il lavoro. Ognuno si apre dicendo cosa
fa e a quale parte della tesi corrisponde, e conserva gli output dell'ultima esecuzione. Ognuno
si chiude con la sezione "Appunti di lavoro": le note e le scalette scritte strada facendo.

| Notebook | Cosa fa | Dati | Tesi |
| --- | --- | --- | --- |
| [01_exploratory_analysis](01_exploratory_analysis.ipynb) | Tasso di fallimento e tipo di errore per coda, job e runtime per ora, sottomissioni giornaliere, distribuzione dei runtime, nomi dei job | Database `htm`, settembre–dicembre 2021 | Capitolo 2 |
| [02_zombie_prediction_first_hour](02_zombie_prediction_first_hour.ipynb) | Previsione dei job zombie dalla prima ora: XGBoost su ATLAS, poi anomaly detection con autoencoder, KDE e Isolation Forest | Database `htm`, settembre 2021 | Capitolo 4, "Prima ora" |
| [03_timevae_data_augmentation](03_timevae_data_augmentation.ipynb) | Variational autoencoder addestrato sui job zombie per generarne di sintetici; salva `models/vae_decoder` | `zombie_jobs.parquet` | Capitolo 3, "Tecniche di bilanciamento dei dati" |
| [04_zombie_prediction_first_day](04_zombie_prediction_first_day.ipynb) | Previsione dei job zombie dalle prime 24 ore: FCN, ResNet, CNN-GRU, Transformer, poi XGBoost | Database `htmnew`, marzo–aprile 2023 | Capitolo 4, "Prime 24 ore" |
| [05_thesis_figures](05_thesis_figures.ipynb) | Le figure della tesi: grafici sui dati del 2023, illustrazioni con dati fittizi, t-test di XGBoost contro il classificatore dummy | Database `htmnew`, marzo 2023 | Figure |

Le funzioni che importano sono nel pacchetto [`jobzombie`](../jobzombie). I notebook 01 e 02 sono
stati scritti con versioni precedenti di quelle funzioni, quindi due chiamate
(`util.preprocess_text`, `eval_model(..., thr=...)`) non esistono più. Dopo il riordino i notebook
non sono stati rieseguiti: manca l'accesso al database.

## Differenze rispetto alla tesi

Per i risultati fa fede il PDF della tesi. I notebook sono lo stato del lavoro al momento
dell'ultimo commit, che non è la configurazione finale.

- **Prima ora** (notebook 02): corrisponde. L'output di XGBoost su ATLAS dà precisione 0.72,
  recall 0.53 e F1 0.80, come nel capitolo 4.
- **Prime 24 ore** (notebook 04): non corrisponde. Il Transformer ha 2 teste, 2 blocchi e 32 unità,
  mentre la tesi riporta 4 teste, 1 blocco e 96 unità; la rete ricorrente usa GRU, mentre la tesi
  parla di LSTM; il test set è il 21–28 aprile 2023, mentre la tesi usa un holdout sul 13–31 marzo.
  Gli output salvati sono quindi diversi dalle tabelle della tesi.
- **t-test** (notebook 05): ci sono solo i cinque F1 di settembre 2021, scritti a mano. Il codice
  del classificatore dummy e della nested cross-validation non è nella repository, e manca il
  confronto sul 2023.
- **RAPIDS** (notebook 01): il conteggio delle parole nei nomi dei job usa `cudf`, che l'extra
  `notebooks` non installa.
- **Etichetta zombie**: la tesi indica 7 giorni per i job local; il codice li etichetta quando
  entrano nel settimo giorno, cioè oltre i 6 giorni di esecuzione.

## archive/

Bozze e prove, conservate per completezza: non servono per seguire la tesi.

| Notebook | Cos'è |
| --- | --- |
| [runtime_prediction_draft](archive/runtime_prediction_draft.ipynb) | Prima idea del tirocinio, prevedere quanto durerà un job. Mai eseguito fino in fondo: non ha risultati |
| [autoencoder_draft](archive/autoencoder_draft.ipynb) | Bozza precedente della sezione sugli autoencoder del notebook 02 |
| [zombie_labelling_draft](archive/zombie_labelling_draft.ipynb) | Bozza precedente dell'etichetta zombie e della trasformazione tabellare del notebook 02 |
| [first_day_autoencoder_sketches](archive/first_day_autoencoder_sketches.ipynb) | Architetture di autoencoder abbozzate nel notebook 04 e mai eseguite |
| [exploratory_scratch](archive/exploratory_scratch.ipynb) | Query e grafici non conclusi, dalla coda del notebook 01 |
| [snapshot_format](archive/snapshot_format.ipynb) | Primo sguardo a uno snapshot del batch system, con il significato delle colonne |
| [predictor_prototype](archive/predictor_prototype.ipynb) | Tempi del predittore con pandas e con dask |
| [slides_plot](archive/slides_plot.ipynb) | Un grafico fatto per le slide |
| [psql_scratch](archive/psql_scratch.ipynb) | Sessioni `psql` incollate |
