# KB Framework — Analisi della Qualità di una Knowledge Base

KB Framework è un'applicazione web locale per valutare la qualità dei contenuti e della segmentazione di una Knowledge Base a partire da documenti PDF.

Genera i frammenti di testo (chunk) con diverse strategie, calcola indicatori quantitativi e qualitativi e permette di esplorare i risultati tramite grafici interattivi, tabelle ispezionabili, storico delle esecuzioni e un assistente conversazionale integrato (Koby).

## Funzionalità principali

1. **Qualità dei contenuti** (/contents)
      - Copertura tematica (Cp): raggruppa i chunk tramite clustering nello spazio degli embedding e verifica quanto sono rappresentate le aree tematiche emerse o gli argomenti attesi configurati dall'utente.
      - Ridondanza (R): individua chunk quasi duplicati tramite similarità coseno, raccoglie i cluster di duplicazione e include una numeric guard per evitare di confondere testi simili con valori numerici diversi.
      - Coerenza informativa (C): seleziona coppie candidate ad alta similarità e utilizza un modello LLM locale (tramite Ollama) per rilevare eventuali contraddizioni.
      - Visualizzazione 3D e diagnostica: proiezione PCA tridimensionale dei chunk, archi di similarità/conflitto e analisi di sensibilità al variare della soglia.
2. **Qualità della segmentazione** (/segmentation)
      - Distribuzione delle lunghezze (Sl): misura la quota di chunk troppo corti o troppo lunghi e mostra l'istogramma delle lunghezze.
      - Troncamento e autonomia (St): rileva segnali euristici di taglio (frasi o parole spezzate, parentesi/virgolette non chiuse) e, opzionalmente, classifica un campione casuale tramite LLM (autonomo, parziale, ambiguo) con stima dell'intervallo di confidenza di Wilson al 95%.
      - Indice sintetico (S): combina i precedenti secondo i pesi configurati.
3. **Monitoraggio storico, ricerca e assistente**
      - Monitoraggio storico (/): grafico temporale della mediana dei tre indicatori di contenuto (Cp, 100% - R, C) per singola Knowledge Base.
      - Ricerca globale: ricerca full-text istantanea nei chunk generati (chunks_*.jsonl) con evidenziazione delle occorrenze.
      - Assistente Koby: chat widget in streaming basata su Ollama per esplorare e interpretare i risultati delle analisi.

## Requisiti

- Python 3.10+ e dipendenze elencate in requirements.txt.
- Documenti sorgente in formato PDF dentro dataset/.
- Ollama in esecuzione locale (facoltativo: necessario solo per il giudice LLM di coerenza, la classificazione dei chunk nella segmentazione e la chat Koby).

## Installazione

- Linux / macOS
```bash
      python3 -m venv venv
      source venv/bin/activate
      python3 -m pip install --upgrade pip
      pip install -r requirements.txt     
```

- Windows (PowerShell)
```bash
      python3 -m venv venv
      .\venv\Scripts\Activate.ps1
      python3 -m pip install --upgrade pip
      pip install -r requirements.txt
```

## Avvio rapido
- Inserire i PDF da analizzare nella cartella dataset/.
- Generare i chunk (supporta fixed, recursive, semantic):
```bash
      python3 chunker.py
```
- (Facoltativo) Analisi esplorativa offline del dataset e dei chunk:
```bash
      python3 monitoring.py
``` 
- Avviare l'applicazione web:
```bash
      cd src
      python3 app.py
```
      
- Aprire ```http://127.0.0.1:5000``` nel browser.

## Fase di validazione

Sono stati confrontati `chunks_semantic.jsonl` con i dataset di validazione per copertura, ridondanza, coerenza (a) e q. della segmentazione (b). Dalla directory principale:

```bash
python3 compare_validating.py
python3 compare_segmentation.py
```

Lo script riutilizza gli argomenti attesi in `attesi.txt` e giudica al massimo N coppie candidate per ciascun file. I risultati vengono salvati in `output/validation_comparison/` e `output/segmentation_comparison/`.

## Struttura del progetto

```text
proof-concept-quality/
├── dataset/            # dataset
├── output/
│   ├── chunks_*jsonl         # ground-truth
│   ├── chunks_val_*jsonl     # file di validazione, uno per metrica
│   ├── segmentation_comparison
│   ├── validation_comparison
│   └── analysis/             # risultati dell'analisi del dataset
├── src/
│   ├── static/               # file statici: CSS, JS e immagini
│   │   ├── css/
│   │   ├── javascript/
│   │   └── images/
│   ├── templates/            # pagine HTML
│   ├── output/               # database 
│   │   └── sqlite
│   ├── utils.py              # configurazioni, prompt, utilities
│   ├── judgement.py          # integrazione con Ollama (LLM-as-a-Judge)
│   ├── graph.py              # dimensionality reduction (pca), grafici
│   ├── database.py           # gestione persistenza con SQLite
│   ├── segmentation.py       # metriche per la qualità della segmentazione (S, Sl, St)
│   ├── content.py            # similarità, ridondanza, numeric guard, candidati alla coerenza
│   ├── coverage.py           # clustering, copertura tematica
│   ├── service.py            # orchestrazione pipeline di analisi
│   └── app.py                # server web Flask, api REST
├── chunks.py           # estrazione del testo dai pdf e generazione dei chunk (salva chunks_*.jsonl)
├── monitoring.py       # analisi del dataset
├── generate_degraded.py      # generazione dataset di validazione
├── compare_validating.py     # script validazione (a)
├── compare_segmentation.py   # script validazione (b)
├── README.md
├── LICENSE
└── requirements.txt
```

## Variabili d'ambiente opzionali

| Variabile | Default | Descrizione |
| :--- | :--- | :--- |
| KB_OUTPUT_DIR | ./output | Cartella in cui leggere i chunk e salvare database/risultati |
| OLLAMA_URL | ```http://localhost:11434``` | Endpoint del server Ollama locale |
| KB_CHAT_MODEL | qwen2.5:1.5b | Modello Ollama usato per il paradigma LLM-as-a-Judge |
| KB_LLM_CHAT | llama3.1:8b | Modello Ollama per la conversazione |
| FLASK_DEBUG | 0 | Impostare a 1 per avviare Flask in modalità debug |

## Note operative

- Primo avvio: il caricamento iniziale di un modello di embedding (es. sentence-transformers/all-mpnet-base-v2) richiede il download dei pesi da Hugging Face.
- Utilizzo senza Ollama: se Ollama non è attivo, Copertura, Ridondanza e Lunghezze/Euristiche di segmentazione funzionano regolarmente; solo la valutazione LLM di Coerenza e la classificazione campionaria di Troncamento vengono saltate.

