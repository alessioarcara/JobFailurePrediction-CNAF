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
