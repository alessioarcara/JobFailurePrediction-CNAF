# Il database del CNAF e gli snapshot

Cosa leggono le query di [`jobzombie/queries.py`](../jobzombie/queries.py) e com'è fatto il file
che legge il predittore. Ricavato dagli appunti presi durante il tirocinio; gli altri appunti sono
in [internship.md](internship.md). Un `?` indica una colonna il cui significato non è mai stato
documentato.

Sono stati usati due database: `htm`, con i dati del 2021, e `htmnew`, con i dati dal 13 marzo al
1 aprile 2023. In `htmnew` le tabelle `hj_recent` e `htjob_recent` contengono le righe più recenti
di `hj` e `htjob`.

## Tabella `hj`: monitoraggio

Una riga per ogni job in esecuzione, ogni tre minuti.

| Colonna | Tipo | Significato |
| --- | --- | --- |
| `ts` | integer | Istante del campionamento, in epoche (secondi dal 1/1/1970) |
| `jobid`, `idx` | bigint, integer | Identificativo del job |
| `queue` | varchar(32) | Coda / gruppo |
| `hn` | varchar(32) | Host dove gira il job |
| `js` | integer | Stato: 1 pending (in coda), 2 running, 3 rimosso, 4 finito, 5 "sospeso" (vale come rimosso) |
| `nc` | integer | Numero di core usati dal job |
| `hsj` | double | Potenza in HS06 di un core della macchina dove gira il job |
| `hsm` | double | Potenza totale in HS06 della macchina dove gira il job |
| `cpt` | bigint | CPU time in secondi: user time più system time |
| `rt` | bigint | Runtime in secondi: conta anche l'I/O e le attese |
| `owner` | varchar(60) | Utente unix che esegue il job |
| `rss` | double | Memoria RAM usata dal job, in KB |
| `swp` | double | Memoria swap usata dal job, in KB |
| `sn` | varchar(40) | Macchina da cui è stato sottomesso il job |
| `disk` | double | Disco in uso dal job, in GB |

## Tabella `htjob`: accounting

Una riga per job, scritta quando termina.

| Colonna | Tipo | Significato |
| --- | --- | --- |
| `jobid`, `idx` | integer | Identificativo del job |
| `username` | varchar(80) | Utente della coda / gruppo |
| `queue` | varchar(80) | Coda / gruppo |
| `fromhost` | varchar(80) | Macchina da cui è stato sottomesso il job |
| `jobname` | varchar(80) | Nome del job |
| `exechosts` | varchar(255) | Host dove ha girato il job |
| `submittimeepoch` | integer | Istante di sottomissione, in epoche |
| `starttimeepoch` | integer | Istante di inizio, in epoche |
| `eventtimeepoch` | integer | Istante di fine, in epoche |
| `completionepoch` | integer | Istante di fine, in epoche |
| `stime` | integer | System time, in secondi |
| `utime` | integer | User time, in secondi |
| `runtime` | integer | Wall time, in secondi |
| `maxrmem` | integer | Massima memoria RAM usata, in KB |
| `maxrswap` | bigint | Massima memoria swap usata, in KB |
| `numprocessors` | integer | Numero di core usati dal job |
| `gpu` | integer | 1 se è stata usata una GPU, 0 altrimenti |
| `userrdn` | varchar(255) | Distinguished name dell'utente in un registro |
| `jobstatus` | integer | Stato, come `js` in `hj` |
| `exitstatus` | integer | ? |
| `chargedasap`, `resreq`, `hostfactor`, `bljobid`, `clientid`, `ceid`, `userfqan`, `voname` | | ? |

Un job è fallito quando `jobstatus != 4 OR exitstatus != 0`: è la definizione usata dalle query.

## Tabella `hm`: host

Lo stato di ogni host nel tempo.

| Colonna | Tipo | Significato |
| --- | --- | --- |
| `ts` | timestamptz | Istante del campionamento |
| `hn` | varchar(30) | Host |
| `cpus` | integer | Tempo di utilizzo della CPU |
| `memavail`, `memtot` | integer | Memoria RAM disponibile e totale della macchina, in KB |
| `swapfree`, `swaptot` | integer | Memoria swap disponibile e totale della macchina, in KB |
| `disk`, `gpfs_check`, `cpu1_t`, `cpu2_t`, `syst_t`, `peripheral_t`, `condorload_avg`, `totload_avg`, `selfage` | | ? |

## Grandezze derivate

- Efficienza del job: `cpu time / (run time × numero di core)`, tra 0 e 1.
- CPU time e wall time normalizzati: `tempo / 3600 × HS06`.

## Snapshot

Il predittore in [`jobzombie/predictor.py`](../jobzombie/predictor.py) non legge il database ma i
file che il batch system scrive ogni tre minuti, `jobs_<epoch>.gz`: una riga per ogni job in
esecuzione o terminato da poco, 18 campi separati da spazi, in quest'ordine.

| # | Nome nel codice | Significato |
| --- | --- | --- |
| 1 | `job_id` | `<jobid>.<idx>` |
| 2 | `queue` | Coda / gruppo |
| 3 | `job_type` | `grid` o `local` |
| 4 | `hn` | Host dove gira il job |
| 5 | `just_started` | `true` se il job è iniziato da meno di 3 minuti |
| 6 | `just_finished` | 0 se il job è finito da meno di 3 minuti, 1 altrimenti |
| 7 | `js` | Stato, come in `hj` |
| 8 | `nc` | Numero di core usati dal job |
| 9 | `hsj` | Potenza in HS06 di un core della macchina |
| 10 | `hsm` | Potenza totale in HS06 della macchina |
| 11 | `cpt` | CPU time in secondi |
| 12 | `rt` | Secondi trascorsi dall'inizio del job |
| 13 | `owner` | Utente unix che esegue il job |
| 14 | `ram` | Memoria RAM usata dal job, in GB |
| 15 | `img` | Memoria totale usata dal job: RAM, swap e pagine |
| 16 | `ts` | Istante di inizio del job, in epoche |
| 17 | `sn` | Macchina da cui è stato sottomesso il job |
| 18 | `disk` | Disco in uso dal job, in GB |

Nel campione di `data/sample/snapshots` i campi 4 e 13 sono pseudonimi.
