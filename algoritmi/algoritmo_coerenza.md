# Algoritmo per Coerenza Informativa

## Input

- $P_\tau$: lista completa e già ordinata dei candidati prodotti dall'algoritmo di ridondanza. Ogni elemento contiene gli indici dei chunk $(i, j)$, i rispettivi ID, la similarità, l'indicatore `cross_doc` e l'indicatore `numeric_diff`.
- $X=(x_1, \ldots, x_N)$: testi dei chunk, indicizzati con gli indici presenti in $P_\tau$.
- $N_{eff}$: numero di chunk validi, usato come denominatore per la metrica basata sui chunk.
- $M_{max} = 100$: massimo numero di coppie da inviare al giudice. Se è nullo o falso, non si applica il limite.
- `modello_giudice`: modello Ollama da usare (Se non è specificato, il giudizio LLM non viene eseguito).
- `url_ollama`: endpoint del servizio Ollama (default `OLLAMA_URL`).
- `timeout = 120`: timeout in secondi per la chiamata del giudice.

## Output

- `C_pairs`: quota di coppie contraddittorie tra le coppie con verdetto valido.
- `coerenza = Coh = 1 - C_pairs`: indice di coerenza a livello di coppia.
- `C_chunks`: quota di chunk validi coinvolti in almeno una contraddizione.
- `coerenza_chunks = 1 - C_chunks`: indice complementare a livello di chunk.
- `conflicts`: coppie classificate come `contraddizione`, ordinate per similarità decrescente.
- `candidates`: candidati con verdetto, spiegazione e stato di valutazione.
- Metriche di processo: coppie valide, risposte non valide, contraddizioni, chunk coinvolti, candidati totali e quota dei candidati effettivamente giudicati.

## Etichette del giudice

Il giudice restituisce un oggetto JSON con `relazione` e `spiegazione`. Le sole relazioni ammesse sono:

- `contraddizione`: affermazioni incompatibili sullo stesso oggetto e nelle stesse condizioni. 
- `equivalente`: i testi esprimono lo stesso concetto.
- `complementare`: informazioni diverse ma compatibili sullo stesso argomento.
- `non correlato`: testi su argomenti distinti.

## Pseudocodice

```text
Coerenza informativa (LLM-as-a-Judge)

1.  N_candidati <- |P_tau|
2.  Se M_max è attivo:
3.      P_giudice <- primi M_max elementi di P_tau
4.  Altrimenti:
5.      P_giudice <- P_tau
6.  Verdetti <- []

7.  Se modello_giudice non è specificato:
8.      Non chiamare il giudice; i risultati di coerenza restano non calcolati
9.      return (candidati e metriche non valutate)

10. Se N_candidati = 0:
11.     Imposta C_pairs=0, coerenza=1, C_chunks=0, coerenza_chunks=1 e conteggi a zero
12.     return (risultato)

13. Per ogni coppia p in P_giudice, in sequenza:
14.     testo_a <- X[p.i]
15.     testo_b <- X[p.j]
16.     Invia al modello il prompt di sistema e i due testi, richiedendo JSON con temperatura 0 e schema vincolato
17.     Se il servizio non è raggiungibile o il modello non è disponibile:
18.         Interrompi le chiamate successive e conserva i verdetti già ottenuti
19.     Altrimenti, analizza la risposta:
20.         Accetta JSON valido, oppure prova a estrarre un oggetto JSON dalla risposta testuale
21.         Leggi `relazione` (o l'alias `relation`) e `spiegazione`
22.         Normalizza la relazione e gli alias riconosciuti
23.         Se JSON o relazione non sono validi:
24.             relazione <- "invalid"
25.         Aggiungi alla lista dei verdetti la coppia, la relazione e la spiegazione

26. Validi <- verdetti con relazione diversa da "invalid" e None
27. Contraddizioni <- elementi di Validi con relazione = "contraddizione"
28. Chunk_contraddittori <- unione degli indici i e j delle coppie in Contraddizioni
29. n_validi <- |Validi|
30. Se n_validi > 0:
31.     C_pairs <- |Contraddizioni| / n_validi
32.     coerenza <- 1 - C_pairs
33. Altrimenti:
34.     C_pairs <- None
35.     coerenza <- None
36. Se N_eff > 0:
37.     C_chunks <- |Chunk_contraddittori| / N_eff
38.     coerenza_chunks <- 1 - C_chunks
39. Altrimenti:
40.     C_chunks <- None
41.     coerenza_chunks <- None
42. n_invalidi <- numero di verdetti - n_validi
43. quota_giudicata <- n_validi / N_candidati, se N_candidati > 0, altrimenti None
44. Ordina Contraddizioni per similarità decrescente
45. return (metriche, contraddizioni e candidati con i relativi verdetti)
```
