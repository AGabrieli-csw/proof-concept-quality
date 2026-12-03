# Algoritmo per Ridondanza e Selezione dei Candidati alla Coerenza

## Input

- `chunks`: sequenza di $N$ chunk; ciascun elemento contiene almeno testo, ID del chunk e ID del documento.
- $E \in \mathbb{R}^{N \times d}$: matrice degli embedding dei testi (norma L2). La riga $i$ corrisponde al chunk $i$.
- $\tau_{rid} = 0.92$: soglia di similarità per considerare una coppia come arco di ridondanza.
- $\tau_{coe} = 0.85$: soglia minima di similarità per includere una coppia tra i candidati alla verifica di coerenza.
- $l_{frag} = 40$: lunghezza minima di contenuto alfanumerico; i chunk sotto soglia sono marcati come frammenti e non partecipano al confronto.
- `NumericGuard = vero`: se attivo, esclude dalla ridondanza le coppie che non contengono lo stesso insieme di numeri.
- `max_judge_pairs = 100`: massimo numero di candidati selezionati da passare al giudice (un valore nullo o falso non applica il limite).
- `block_size = None`: dimensione dei blocchi per il calcolo delle similarità (se non specificata viene determinata in base a $N$).

Per ogni chunk $i$, il documento $doc_i$ è codificato come indice in `doc_names` e la posizione $pos_i$ è estratta dall'ID del chunk. Il contenuto è misurato contando i caratteri alfanumerici, senza spazi o punteggiatura.

## Output

- $R$: quota dei chunk validi che appartengono a un gruppo di ridondanza.
- `G`: gruppi di chunk connessi da coppie sopra la soglia di ridondanza; i gruppi restituiti hanno almeno due elementi.
- `P_tau`: lista completa delle coppie candidate alla coerenza, ordinata per priorità.
- `P_giudice`: `P_tau` limitato a `max_judge_pairs` elementi, (se il limite è attivo).
- Metriche aggiuntive: numero di chunk validi, numero di gruppi, dimensioni dei gruppi, coppie intra/inter documento e similarità del vicino valido più simile.

## Pseudocodice

```text
Ridondanza e selezione dei candidati

1.  Per ogni chunk i:
2.      testo[i] <- chunks[i].text
3.      id[i] <- chunks[i].chunk_id
4.      doc[i] <- indice del documento di chunks[i]
5.      pos[i] <- posizione estratta da id[i]
6.      frammento[i] <- contenuto_alfanumerico(testo[i]) < l_frag
7.  N_eff <- numero di chunk per cui frammento[i] = falso
8.  Se N_eff < 4: return error

9.  soglie_rid <- ordina_insieme({0.80, 0.85, 0.90, 0.92, 0.95, 0.98, 0.99} \/ {tau_rid})
10. soglia_coppie <- min(min(soglie_rid), tau_coe)
11. P_valid <- []
12. vicino[i] <- -1 per ogni chunk i

13. Per ciascun blocco di righe di E, da start a stop:
14.     S <- E[start:stop] * trasposta(E)
15.     Per ogni riga i del blocco e ogni chunk j:
16.         non_valida <- (i = j) \/ (doc[i] = doc[j] /\ |pos[i] - pos[j]| = 1) \/ frammento[i] \/ frammento[j]
17.         Se non_valida:
18.             S[i, j] <- -1
19.     vicino[i] <- massimo di S[i, :]
20.     Aggiungi a P_valid le coppie (i, j, S[i, j]) | j > i e S[i, j] >= soglia_coppie

21. Se NumericGuard è attivo:
22.     Per ogni coppia (i, j, sim) in P_valid:
23.         mantieni la coppia per la ridondanza solo se numeri(testo[i]) = numeri(testo[j])
24. Altrimenti:
25.     Mantieni tutte le coppie di P_valid per la ridondanza
26. P_rid <- coppie mantenute con sim >= tau_rid

27. G <- componenti connesse degli archi (i, j) in P_rid, calcolate su N chunk
28. R <- somma delle dimensioni dei gruppi in G / N_eff
29. ridondanza_rate <- somma(|g| - 1 per g in G) / N_eff

30. P_tau <- lista vuota
31. Per ogni coppia (i, j, sim) in P_valid con sim >= tau_coe:
32.     Se parole(testo[i]) e parole(testo[j]) sono diverse:
33.         cross_doc <- (doc[i] != doc[j])
34.         nums_i <- numeri(testo[i])
35.         nums_j <- numeri(testo[j])
36.         numeric_diff <- (nums_i non è vuoto e nums_j non è vuoto e nums_i != nums_j)
37.         Aggiungi a P_tau (i, j, id[i], id[j], sim, cross_doc, numeric_diff)
38. Ordina P_tau per cross_doc decrescente,	poi numeric_diff decrescente, poi sim decrescente
39. Se max_judge_pairs è attivo:
40.     P_giudice <- primi max_judge_pairs elementi di P_tau
41. Altrimenti:
42.     P_giudice <- P_tau
43. return (R, ridondanza_rate, G, P_tau, P_giudice, vicino)
```
