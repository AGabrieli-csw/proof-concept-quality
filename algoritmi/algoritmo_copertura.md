# Algoritmo per la Copertura Tematica

## Input

- $E \in \mathbb{R}^{N \times d}$: embedding dei chunk (norma L2); la riga $i$ rappresenta il chunk $i$.
- $C \in \mathbb{R}^{N \times 3}$: coordinate 3D dei chunk, usate per calcolare i centroidi da visualizzare.
- $X=(x_1, \ldots, x_N)$: testi dei chunk, usati per estrarre le parole chiave dei cluster.
- $I=(id_1, \ldots, id_N)$: identificativi dei chunk, usati nei risultati relativi ai temi attesi.
- $D \in \mathbb{N}^N$: indice del documento di appartenenza di ogni chunk.
- `nomi_documenti`: elenco dei nomi dei documenti; `nomi_documenti[D[i]]` restituisce il nome associato al chunk $i$.
- $F \in \{\mathrm{vero}, \mathrm{falso}\}^N$: maschera dei frammenti non validi. $F_i=\mathrm{vero}$ indica un chunk più corto della lunghezza minima configurata.
- $K_{in} = 0$: numero di cluster richiesto. Un valore minore o uguale a zero attiva la selezione automatica.
- $K_{max} = 12$: limite massimo considerato nella scansione del numero di cluster.
- $s_{min} = \mathrm{None}$: quota minima per classificare un cluster come coperto; se non specificata, è $0.5/K$.
- $T_{att} = \mathrm{None}$: tassonomia opzionale nel formato `{area: [tema_1, tema_2, ...]}`.
- `modello_embedding`: modello usato per codificare i temi attesi (default `EMBEDDING`).
- $t_{cov}=0.55$: soglia di similarità coseno per considerare coperto un tema atteso.

Gli array associati ai chunk ($E$, $C$, $X$, $I$, $D$ e $F$) devono avere lunghezza $N$ e lo stesso ordinamento.

## Output

- Numero di cluster selezionato, quote e stati dei cluster, parole chiave, bilanciamento e dettagli per cluster.
- Copertura complessiva della tassonomia e copertura per area, se sono forniti temi attesi.
- Etichette dei cluster per tutti i chunk: $-1$ per quelli esclusi e l'indice del cluster per quelli validi.
- Profilo della scansione Silhouette, conservato nell'output anche quando $K_{in}$ è esplicito.

## Pseudocodice

```text
Calcolo della copertura tematica

1.  indici_validi <- indici i con F[i] = falso
2.  n <- numero di indici_validi
3.  Se n < 4: return error
4.  E_valid, C_valid, X_valid, I_valid, D_valid <- filtra E, C, X, I, D usando indici_validi

5.  k_min <- 3 se n >= 6, altrimenti 2
6.  k_max_scan <- max(k_min, min(K_max, n - 1))
7.  Per k da k_min a k_max_scan:
8.      modello_k <- KMeans(E_valid, k, n_init=5, random_state=0)
9.      silhouette[k] <- SilhouetteScore(E_valid, modello_k.labels)
10. k_auto <- k corrispondente alla silhouette massima, se disponibile

11. Se K_in <= 0:
12.     Se k_auto è disponibile:
13.         K <- k_auto
14.     Altrimenti:
15.         K <- max(2, min(3, n - 1))
16. Altrimenti:
17.     K <- max(2, min(K_in, n - 1))

18. modello <- KMeans(E_valid, K, n_init=10, random_state=0)
19. labels, centroidi <- modello.labels, modello.cluster_centers
20. Riordina i cluster per cardinalità decrescente e aggiorna labels
21. Per ogni cluster non vuoto k:
22.     quota[k] <- numero di chunk assegnati a k / n
23.     soglia_cluster <- s_min se specificata, altrimenti 0.5 / K
24.     stato[k] <- "coperta" se quota[k] >= soglia_cluster, altrimenti "sottorappresentata"
25.     keyword[k] <- fino a 5 termini con TF-IDF medio più alto nei testi assegnati a k
26. bilanciamento <- entropia normalizzata delle quote non nulle: -somma(quota[k] * ln(quota[k])) / ln(K)
27. Calcola densità dei cluster, centroidi 3D e distribuzione per documento usando E_valid, C_valid e D_valid

28. Se T_att contiene almeno un tema atteso:
29.     coppie <- tutte le coppie (area, tema) definite in T_att
30.     E_temi <- Encode(temi delle coppie, modello_embedding)
31.     similarita <- E_temi * trasposta(E_valid)
32.     Per ogni coppia (area, tema):
33.         valore_massimo <- massima similarità del tema con un chunk valido
34.         coperto[area, tema] <- valore_massimo >= t_cov
35.         chunk_migliore[area, tema] <- ID del chunk con similarità massima
36.     copertura_KB <- temi coperti / numero totale di temi attesi
37.     Per ogni area:
38.         copertura_area[area] <- temi coperti nell'area / temi attesi nell'area
39. Altrimenti:
40.     copertura_KB, copertura_area <- None

41. labels_completi <- vettore di N valori inizializzato a -1
42. labels_completi[indici_validi] <- labels
43. return (risultati dei cluster, coperture tematiche, labels_completi, profilo Silhouette)
```
