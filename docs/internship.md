# Appunti del tirocinio

Note prese durante il tirocinio al CNAF, tra il 2022 e il 2023, convertite dai documenti Pages e
Word originali. Lo schema del database, che era uno di quei documenti, è in
[database.md](database.md). Nomi utente, ruoli del database e indirizzi delle macchine sono
sostituiti da segnaposto.

## Domande per il correlatore

- Nella query che unisce `hj` e `htjob` il join è fatto anche su `queue` (`j.queue = jd.queue`):
  possono quindi esistere job con lo stesso id in `hj` e `htjob` ma con `queue` diverse?

## SQL e pandas

Si può eseguire una parte dell'elaborazione dei dati in SQL prima di passarli a pandas. Quali
operazioni conviene eseguire in SQL e quali in pandas?

- pandas lavora in RAM, per cui conviene effettuare in SQL le operazioni che riducono a monte il
  volume dei dati importati: join tra tabelle, selezione di colonne specifiche, creazione di nuove
  feature con attributi calcolati. Un RDBMS esegue queste operazioni con grande efficienza.
- Una volta importati i dati d'interesse, si usano pandas e altre librerie Python per le
  elaborazioni più complesse: applicare trasformazioni arbitrarie ai valori, estrarre parole dai
  testi, e così via. Alcune sono possibili anche in SQL, tramite estensioni specifiche dei DBMS.
- Psycopg è l'adattatore di PostgreSQL per Python.

## Comandi Linux utili

La macchina virtuale di sviluppo si raggiunge passando dal bastion del CNAF:

```bash
ssh <utente>@bastion.cnaf.infn.it
ssh rocky@<ip-della-vm>
```

In un solo comando, con `ProxyJump` (provato, non funzionava):

```bash
ssh -o "ProxyJump <utente>@bastion.cnaf.infn.it" rocky@<ip-della-vm>
```

- `-o` passa un'opzione nel formato del file di configurazione: serve per le opzioni che non
  hanno un flag proprio. L'elenco completo è in `ssh_config(5)`.
- `ProxyJump` è il modo consigliato per saltare da un host all'altro: il traffico che attraversa
  gli host intermedi resta cifrato da un capo all'altro.

Per cambiare utente:

```bash
sudo su - <utente>
sudo su - postgres
```

`su - username` apre una nuova sessione di login per quell'utente. Il sistema non chiede la
password, perché un superutente può diventare qualunque altro utente.

Un alias per aprire il tunnel verso Jupyter sulla porta 8888:

```bash
alias jlml='ssh -o "ProxyJump <utente>@bastion.cnaf.infn.it" -L 127.0.0.1:8888:127.0.0.1:8888 rocky@<ip-della-vm>'
```

Gli alias sono scorciatoie personalizzate per eseguire un comando dalla riga di comando.
`history` mostra i comandi usati dall'inizio della sessione.

## psql

[psql](https://www.postgresql.org/docs/current/app-psql.html) è il front-end a terminale di
PostgreSQL.

| Meta-comando | Cosa fa |
| --- | --- |
| `\?` | Mostra l'aiuto |
| `\l [pattern]`, `\l+` | Elenca i database del server con nome, proprietario, codifica e privilegi di accesso; con un pattern, solo quelli il cui nome corrisponde |
| `\c dbname` | Connette l'utente al database |
| `\d` | Elenca tabelle, viste e sequenze |
| `\dt` | Elenca le tabelle |
| `\dv` | Elenca le viste del database corrente |
| `\d NAME` | Descrive una tabella, vista, sequenza o indice |
| `\x` | Attiva la visualizzazione espansa, utile quando l'output di una query ha molte colonne |
| `\q` | Esce da psql |

Nel prompt, `#` indica che l'utente della sessione è un superutente del database, `>` che non lo è.
`SET ROLE <ruolo>;` imposta il ruolo corrente della sessione SQL.

Esempio di `\d` su una tabella:

```
htm=> \d hj
                                   Table "public.hj"
 Column |         Type          | Collation | Nullable |            Default
--------+-----------------------+-----------+----------+--------------------------------
 id     | bigint                |           | not null | nextval('hj_id_seq'::regclass)
 ts     | integer               |           |          |
 jobid  | bigint                |           |          |
 idx    | integer               |           |          |
 queue  | character varying(32) |           |          |
 hn     | character varying(32) |           |          |
 js     | integer               |           |          |
```

### Template database

Quando si crea un nuovo database in Postgres, lo si basa su un database già presente nel cluster.
[`template1` e `template0`](https://www.postgresql.org/docs/current/manage-ag-templatedbs.html)
sono database di sistema che esistono in ogni cluster appena creato. Di default viene copiato
`template1`, che è quindi il "modello" da cui nascono i nuovi database. `template0` contiene solo
gli oggetti standard predefiniti dalla versione di PostgreSQL e non va mai modificato dopo
l'inizializzazione del cluster.

## Comandi Docker utili

Avvio del container Jupyter con TensorFlow e GPU:

```bash
#!/bin/bash
PORT=8888
DATA=/home/<utente>/data
NOTEBOOKS=/home/<utente>/notebooks
SDP_NOTEBOOKS=/home/<utente>/ambiente-sdp/notebooks

docker run -d \
   -p ${PORT}:8888 \
   -v "${DATA}":/home/jovyan/data \
   -v "${NOTEBOOKS}":/home/jovyan/notebooks \
   -v "${SDP_NOTEBOOKS}":/home/jovyan/sdp_notebooks \
   --gpus 'all' \
   --user "$(id -u)" --group-add users \
jupyter/tensorflow-notebook
```

```bash
docker ps                                  # container in esecuzione
docker exec -it <id-container> /bin/bash   # shell dentro il container
jupyter server list                        # indirizzo e token del server Jupyter
```
