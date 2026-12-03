# Algoritmo per Monitoraggio Storico del CCR

## Scopo

Aggregazione delle tre metriche già calcolate per ogni esecuzione della Knowledge Base. Rappresenta nel tempo sia i valori singoli sia un indicatore sintetico (CCR): Usa i valori salvati per i run completati.

## Input

- `run`: esecuzione salvata con identificativo, nome della KB, data di creazione, stato, copertura, ridondanza e coerenza.
- `cp_kb` ($C$): copertura tematica della KB, memorizzata tra 0 e 1.
- `redundancy_r` ($R$): quota di chunk appartenenti a gruppi di quasi-duplicati, memorizzata tra 0 e 1.
- `coherence` ($H$): coerenza a livello di coppia, memorizzata tra 0 e 1.
- `limite = 500`: numero massimo di run completati letti dal database, complessivo per tutte le KB.

La metrica di ridondanza viene trasformata nella qualità complementare $Q_R=1-R$: valori più alti indicano meno ridondanza.

## Output

- Elenco delle KB disponibili.
- Per ogni run incluso: ID, KB, data, tre metriche in percentuale e CCR in percentuale.
- Numero di run esclusi per ciascuna KB perché almeno una delle tre metriche non è disponibile.
- KB selezionata inizialmente nel grafico: quella dell'ultimo punto incluso; se non ci sono punti, la prima KB disponibile (se esiste).

## Pseudocodice

```text
Monitoraggio storico CCR

1.  Nomi_KB <- leggi tutte le KB presenti nei run, ordinate dal run più recente
2.  Run <- leggi al massimo 500 run con stato "done", ordinati dal più recente al meno recente
3.  Inverti Run per ottenere l'ordine cronologico crescente
4.  Punti <- []
5.  Esclusi_per_KB <- {}

6.  Per ogni run r in Run:
7.      C <- r.cp_kb
8.      R <- r.redundancy_r
9.      H <- r.coherence
10.     Se C, R o H non sono disponibili:
11.         Esclusi_per_KB[r.kb_name] <- Esclusi_per_KB[r.kb_name] + 1
12.         continue
13.     Copertura_pct <- 100 * C
14.     Qualita_ridondanza_pct <- 100 * (1 - R)
15.     Coerenza_pct <- 100 * H
16.     CCR <- 100 * C * (1 - R) * H
17.     Aggiungi a Punti:
            ID, nome KB, data, metriche percentuali e CCR

18.  Se Punti non è vuota:
19.      KB_predefinita <- KB dell'ultimo punto in Punti
20.  Altrimenti se Nomi_KB non è vuota:
21.      KB_predefinita <- prima KB in Nomi_KB
22.  Altrimenti:
23.      KB_predefinita <- None

24.  return (Nomi_KB, KB_predefinita, Punti, Esclusi_per_KB)

25.  Nel grafico, per la KB selezionata:
26.      mostra CCR, copertura, qualità della ridondanza e coerenza
27.      usa ID e data del run sull'asse temporale
28.      mostra come valore corrente il CCR dell'ultimo punto della KB
```

## Formula dell'indice

Poiché le metriche sono normalizzate tra 0 e 1:
$$CCR = C \cdot (1-R) \cdot H$$

Nel payload della route i singoli indicatori sono convertiti in percentuale. La formula equivalente applicata alle percentuali è:

$$CCR_{\%} = \frac{C_{\%} \cdot Q_{R,\%} \cdot H_{\%}}{100^2}$$

Il prodotto rende l'indice penalizzante: un valore basso in una dimensione riduce il CCR anche se gli altri valori sono alti. Il CCR è un indicatore sintetico per seguire le run nel tempo; non sostituisce la lettura delle tre metriche individuali.
