# TP8 — Recommandation de films (CSC 8607 – Introduction au deep learning)

---

## Exercice 0 — Mise en place

![Sortie de ex0.sh](captures/ex0_check_env.png)

torch 2.14.1, faiss 1.14.3 (CPU), numpy 2.2.6, sur une NVIDIA L4. FAISS et PyTorch donnent le même top-10 pour 100 % des requêtes.

---

## Exercice 1 — Préparer MovieLens-1M

![Journal de ex1.sh](captures/ex1_statistiques.png)

**1. Statistiques :**

| | Toutes les notes | Notes ≥ 4 (`data_r4`) |
|---|---|---|
| Utilisateurs | 6 040 | 6 038 |
| Films | 3 706 | 3 533 |
| Interactions | 1 000 209 | 575 281 |
| Densité | 0,0447 | 0,0270 |
| Interactions par utilisateur (min / médiane / max) | 20 / 96 / 2 314 | 1 / 58 / 1 435 |
| Part des 20 % de films les plus vus | 0,652 | 0,728 |
| Interactions consécutives à la même seconde | 0,532 | 0,430 |
| Deux derniers films à la même date | 0,421 | 0,315 |

20 % des films font 65 % des interactions, donc recommander les films populaires marche déjà un peu. Il faut vraiment personnaliser pour faire mieux.

**2. Dates identiques :** 53 % des interactions consécutives ont la même date, et 42 % des utilisateurs ont leurs deux derniers films ex aequo. La date est celle de la note : les gens notent plusieurs films à la suite. « Le dernier film vu » est donc en partie arbitraire. Le départage déterministe permet d'avoir toujours le même découpage. Pour un modèle séquentiel, une partie de l'ordre est artificielle (triée par identifiant).

**3. Seuil ≥ 4 :** on perd 42 % des interactions. Sans seuil, un positif veut dire « a regardé », avec le seuil « a aimé », donc l'évaluation ne mesure pas la même chose. Je garde toutes les notes : on a plus de données, et choisir de regarder un film montre déjà un intérêt.

---

## Exercice 2 — Évaluer correctement, et la baseline popularité

![Journal de ex2.sh](captures/ex2_baselines.png)

**1. Popularité sur tout le catalogue :**

| Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---|---|---|
| 0,0353 | 0,0173 | 0,0636 | 0,0244 |

**2. Avec 100 négatifs :** HR@10_s100 = 0,436, contre 0,035 sur tout le catalogue. Il suffit d'être dans les 10 premiers sur 101 films au lieu de ~3 700, donc un film classé vers la 300ᵉ place compte souvent comme un succès. En plus les négatifs tirés au hasard sont surtout des films peu connus, faciles à battre.

**3. Sans filtrer les films déjà vus :** le Recall@10 tombe à 0,016. Les films populaires déjà vus prennent des places dans le top-10 alors qu'ils ne peuvent pas être la bonne réponse.

**4. Modèle constant :** 0 si les ex aequo comptent contre le modèle (cible dernière), 1 s'ils sont ignorés (cible première). Il faut donc les compter contre le modèle, sinon un modèle qui n'a rien appris est parfait. En vrai ça peut arriver avec des représentations effondrées ou une sigmoïde saturée.

**5. Biais :** popularité moyenne 0,416, couverture 0,053, ΔGAP +2,84 (niche), +1,66 (divers), +1,03 (blockbuster). Tout le monde reçoit des films plus populaires que son profil, surtout la niche.

---

## Exercice 3 — Two-Tower, négatifs in-batch et FAISS

**1. Test de la perte :**

![Test de la perte](captures/ex3_test_perte.png)

| Cas | Perte |
|---|---|
| utilisateur = film | 0,049 |
| vecteurs indépendants | 6,931 |
| tous égaux | 6,238 (log B = log 512 = 6,238) |
| un film deux fois | 0,0 |
| logQ uniforme | 0,049 |

- **Utilisateur = film :** le positif a un logit de 10, les négatifs autour de 0, donc la perte est presque nulle.
- **Vecteurs indépendants :** au-dessus de log B, car les similarités varient un peu et sont multipliées par 10 (τ = 0,1). Quelques négatifs ont par hasard un grand score et augmentent le dénominateur.
- **Tous égaux :** softmax uniforme, donc log B.
- **Un film deux fois :** le doublon est masqué, il ne reste que le positif.
- **logQ uniforme :** on enlève la même constante partout, rien ne change.

**2. Les quatre runs :**

![Journal de ex3.sh](captures/ex3_journal_1.png)
![Journal de ex3.sh (fin)](captures/ex3_journal_2.png)

| Run | R@10 | NDCG@10 | HR@10_s100 | Pop. moy. | Couverture | ΔGAP N / D / B | Meilleure ép. | Durée (min) |
|---|---|---|---|---|---|---|---|---|
| popularité | 0,0353 | 0,0173 | 0,436 | 0,416 | 0,053 | +2,84 / +1,66 / +1,03 | — | — |
| sm | 0,0434 | 0,0204 | 0,520 | 0,049 | 0,996 | -0,88 / -0,74 / -0,47 | 5 | 0,46 |
| sm-logq | 0,0790 | 0,0394 | **0,701** | 0,195 | 0,563 | +0,13 / +0,25 / +0,27 | 16 | 0,54 |
| sm-logq-feat | **0,0823** | **0,0409** | 0,694 | 0,193 | 0,582 | +0,14 / +0,24 / +0,25 | 20 | 0,87 |
| sm-logq-t05 | 0,0775 | 0,0375 | 0,666 | 0,181 | 0,660 | +0,05 / +0,17 / +0,20 | 18 | 0,47 |

![TensorBoard : NDCG@10 de validation](captures/ex3_tb_ndcg_val.png)

**3. Effet de logQ :** le NDCG@10 double presque (0,020 → 0,039) et la popularité moyenne passe de 0,049 à 0,195. Les films populaires sont souvent dans le batch, donc ils servent trop souvent de négatifs et sont trop repoussés. logQ corrige ça. Par contre on perd sur les films peu vus (R@20_tail de 0,105 à 0,053).

**4. Effet des features :** R@20_tail passe de 0,053 à 0,057, et le Recall@20 ne change pas. Elles n'aident donc presque pas en moyenne. Elles servent surtout au cold-start : un film peu vu partage son genre et son année avec d'autres films.

**5. FAISS :**

![Journal de ex3b.sh](captures/ex3b_faiss.png)

Les listes sont identiques à PyTorch pour 100 % des utilisateurs. Latence : 101 µs par requête en lot, 0,297 ms pour une requête seule. Il faut k = 2 323 voisins (10 + 2 313), car un utilisateur a déjà vu 2 313 films et on filtre après la recherche. C'est coûteux : on renvoie presque les deux tiers du catalogue pour tout le monde. L'index exact suffit pour 3 706 films, mais avec dix millions il faudrait 2 700 fois plus de calculs par requête.

**6. Bonus IVF** (nlist = 64) :

| nprobe | Rappel de l'index | µs par requête |
|---|---|---|
| 1 | 0,418 | 2,8 |
| 2 | 0,632 | 2,7 |
| 4 | 0,822 | 2,8 |
| 8 | 0,932 | 2,6 |
| 16 | 0,984 | 2,5 |
| 64 | 1,000 | 6,7 |

Je choisirais nprobe = 16 : 98,4 % des vrais voisins, et 2,7 fois plus rapide que de visiter les 64 cellules.

---

## Exercice 4 — Pointwise, pairwise, listwise

![Journal de ex4.sh](captures/ex4_journal.png)

**1. Moyenne et écart-type sur 3 graines :**

| Perte | NDCG@10 | Recall@10 | Pop. moyenne | HR@10_s100 |
|---|---|---|---|---|
| BCE | 0,0317 ± 0,0017 | 0,0662 ± 0,0035 | 0,223 | 0,665 ± 0,009 |
| BPR | 0,0312 ± 0,0006 | 0,0630 ± 0,0008 | 0,170 | 0,652 ± 0,002 |
| softmax | 0,0206 ± 0,0002 | 0,0437 ± 0,0020 | 0,048 | 0,526 ± 0,005 |
| softmax + logQ | **0,0396 ± 0,0002** | **0,0810 ± 0,0017** | 0,195 | **0,699 ± 0,002** |

L'écart entre les pertes est plus grand que l'écart entre les graines, sauf entre BCE et BPR, qui sont trop proches pour les départager.

**2. Nombre de négatifs :** 1 pour BCE et BPR, jusqu'à 1 023 pour la softmax in-batch. Plus de négatifs donne un meilleur gradient, d'où la première place de softmax + logQ. Mais sans logQ la softmax est la pire, car ses négatifs sont biaisés vers les films populaires.

**3. Paires faciles (BPR) :**

![TensorBoard : paires faciles de BPR](captures/ex4_tb_easy_frac.png)

Elles passent de 0,09 à 0,35 puis ne bougent plus. Le modèle apprend vite à battre un film tiré au hasard, et ces paires ne donnent presque plus de gradient, comme les triplets faciles de la séance 7. Remède : des négatifs plus difficiles (garder le meilleur score parmi plusieurs tirages, ou tirer selon la popularité).

**4. Avec 100 négatifs :** le classement est le même, mais les écarts sont écrasés : softmax + logQ bat BCE de 25 % en NDCG@10 et de seulement 5 % en HR@10_s100. Comme le disent Krichene et Rendle (2020), cette métrique regarde mal le haut du classement et l'ordre n'est pas garanti.

---

## Exercice 5 — SASRec

![Journal de ex5.sh (début)](captures/ex5_journal_1.png)
![Journal de ex5.sh (fin du run ce)](captures/ex5_journal_2.png)
![Journal de ex5.sh (fin)](captures/ex5_journal_3.png)

**1. Comparaison :**

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | Pop. moy. | Couverture |
|---|---|---|---|---|---|---|
| popularité | 0,0353 | 0,0173 | 0,0636 | 0,0244 | 0,416 | 0,053 |
| meilleur Two-Tower (sm-logq-feat) | 0,0823 | 0,0409 | 0,1386 | 0,0551 | 0,193 | 0,582 |
| SASRec (ce) | **0,3250** | **0,1893** | **0,4313** | **0,2162** | 0,129 | 0,692 |
| SASRec (shuffled) | 0,0727 | 0,0358 | 0,1214 | 0,0481 | 0,190 | 0,695 |

![TensorBoard : NDCG@10 de validation de SASRec](captures/ex5_tb_ndcg_val.png)

SASRec est très loin devant (4,6 fois le NDCG@10 du meilleur Two-Tower), avec des films moins populaires et une meilleure couverture.

**2. Ordre mélangé :** le NDCG@10 tombe de 0,189 à 0,036, donc environ 90 % du gain sur la popularité vient de l'ordre. Mais comme 53 % des dates sont identiques, une partie de cet ordre vient de la façon de noter les films et pas du visionnage.

**3. Masque de remplissage (`padmask`) :** la perte à l'époque 1 est la même que `ce` (7,663), mais le Recall@10 de test est de 0,009 contre 0,325 (avec une seule époque au lieu de 200). D'après `test_padmask.py`, il n'y a pas de NaN en entraînement, mais en évaluation toute la séquence complétée à gauche est à NaN. La première position ne voit qu'elle-même et elle est masquée, donc la softmax n'a aucune clé. Les utilisateurs avec moins de 200 films (environ 74 %) ont donc des scores NaN et sont comptés comme ratés.

Sans la dernière ligne de `rank_of_target`, ce serait l'inverse : les comparaisons avec NaN sont fausses, le rang vaudrait -1, et ces utilisateurs compteraient comme des succès (Recall@10 d'au moins 0,74).

**4. FAISS avec SASRec :** les listes sont identiques à PyTorch pour 100 % des utilisateurs. `IndexFlatIP` calcule juste le produit scalaire, sans besoin de vecteurs normalisés, et c'est le score avec lequel SASRec est entraîné.

---

## Rapport final

![Résultats (summarize.py)](captures/summarize_resultats.png)

**1. Tableau général** (leave-last-out, graine 0) :

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | Pop. moy. | Couverture | ΔGAP N / D / B | Durée (min) |
|---|---|---|---|---|---|---|---|---|---|
| popularité | 0,0353 | 0,0173 | 0,0636 | 0,0244 | 0,436 | 0,416 | 0,053 | +2,84 / +1,66 / +1,03 | — |
| Two-Tower sm | 0,0434 | 0,0204 | 0,0808 | 0,0297 | 0,520 | 0,049 | 0,996 | -0,88 / -0,74 / -0,47 | 0,46 |
| Two-Tower sm-logq | 0,0790 | 0,0394 | 0,1387 | 0,0544 | 0,701 | 0,195 | 0,563 | +0,13 / +0,25 / +0,27 | 0,54 |
| Two-Tower sm-logq-feat | 0,0823 | 0,0409 | 0,1386 | 0,0551 | 0,694 | 0,193 | 0,582 | +0,14 / +0,24 / +0,25 | 0,87 |
| Two-Tower sm-logq-t05 | 0,0775 | 0,0375 | 0,1358 | 0,0521 | 0,666 | 0,181 | 0,660 | +0,05 / +0,17 / +0,20 | 0,47 |
| BCE | 0,0695 | 0,0334 | 0,1174 | 0,0453 | 0,675 | 0,222 | 0,489 | +0,45 / +0,42 / +0,39 | 0,56 |
| BPR | 0,0632 | 0,0307 | 0,1132 | 0,0432 | 0,654 | 0,170 | 0,586 | -0,05 / +0,08 / +0,16 | 0,56 |
| SASRec (ce) | 0,3250 | 0,1893 | 0,4313 | 0,2162 | 0,828 | 0,129 | 0,692 | -0,21 / -0,17 / -0,18 | 1,18 |
| SASRec (shuffled) | 0,0727 | 0,0358 | 0,1214 | 0,0481 | 0,686 | 0,190 | 0,695 | +0,01 / +0,22 / +0,29 | 1,09 |
| SASRec (padmask) | 0,0091 | 0,0045 | 0,0157 | 0,0062 | 0,097 | 0,166 | 0,054 | +1,10 / +0,08 / -0,52 | 0,01 |

**2. Biais de popularité :** la popularité et BCE amplifient pour tous les groupes, surtout la niche. Softmax + logQ amplifie un peu, BPR est presque neutre, et la softmax sans logQ fait l'inverse (-0,88 pour la niche). Le meilleur en NDCG, SASRec, n'est pas le plus proche de 0 (c'est BPR), mais il n'amplifie pas la popularité et garde une bonne couverture (0,69).

**3. Coupure temporelle globale :**

![Journal de ex6.sh](captures/ex6_journal_1.png)
![Journal de ex6.sh (fin)](captures/ex6_journal_2.png)

523 utilisateurs de validation et 1 180 de test, dont 171 sans historique d'entraînement (14,5 %).

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | Pop. moy. | Couverture |
|---|---|---|---|---|---|---|---|
| popularité | **0,0568** | **0,0309** | **0,0949** | **0,0405** | 0,481 | 0,340 | 0,040 |
| Two-Tower (sm-logq) | 0,0398 | 0,0193 | 0,0746 | 0,0280 | 0,456 | 0,143 | 0,608 |
| SASRec | 0,0559 | 0,0269 | **0,0949** | 0,0367 | **0,559** | 0,103 | 0,456 |

Le classement change : la popularité passe devant SASRec en NDCG@10, et le Two-Tower est dernier. En leave-last-out, le film de test est souvent noté juste après les précédents, donc plus facile à deviner, et le modèle voit des interactions du futur. La coupure globale reflète mieux un déploiement, car on entraîne sur le passé pour prédire le futur.

Pour un utilisateur sans historique d'entraînement, le Two-Tower a un embedding jamais entraîné, donc il recommande au hasard. SASRec lit les films vus depuis T_val et peut quand même recommander.

**4. Métriques échantillonnées :** non, le classement change. En leave-last-out, sm-logq-t05 passe de la 4ᵉ à la 6ᵉ place. Avec la coupure globale, HR@10_s100 met SASRec nettement premier (0,559 contre 0,481) alors que la popularité est devant en NDCG@10 sur tout le catalogue.

**5. Recommandation (10 millions d'articles, 50 ms) :**

- **Retrieval :** Two-Tower avec features et historique récent, softmax in-batch + logQ, index approximatif (HNSW ou IVF), quelques centaines de candidats.
- **Ranking :** un modèle plus lourd sur ces candidats, entraîné en BCE sur les clics.
- **Fin :** enlever les déjà vus, ajouter de la diversité, et la popularité pour les nouveaux utilisateurs.
- **Évaluation :** coupure temporelle globale, tout le catalogue, plusieurs graines, popularité comme baseline, puis test A/B.
- **Autres mesures :** couverture, ΔGAP par groupe, rappel sur les films peu vus, latence.
