# TP7 — Représentations contrastives (CSC 8607 – Introduction au deep learning)

---

## Exercice 1 — Pré-entraîner SimCLR sans étiquettes

**Test de la perte :**

![Test des pertes](captures/ex1_test_losses.png)

| Cas | Perte |
|---|---|
| deux vues identiques | 1,569 |
| vues indépendantes | 6,356 |
| toutes égales | 6,236 (log(2N−1) = log(511) = 6,236) |

- **Vues identiques :** le positif a un logit de 1/τ = 5, les négatifs sont autour de 0, donc la perte est faible.
- **Vues indépendantes :** le modèle ne peut pas retrouver le positif, on est proche du hasard (log 511).
- **Toutes égales :** softmax uniforme, donc exactement log(2N − 1).

![Journal de ex1.sh](captures/ex1_journal.png)

La perte initiale est de 6,900, proche de log(1023) ≈ 6,93 : au début le réseau ne distingue pas le positif des négatifs.

**Taille de la matrice des logits (N = 512) :** 1024 × 1024, soit environ 4,2 Mo en fp32, avec 1022 négatifs par ancre. C'est négligeable par rapport au pic mesuré (2,64 Go), qui vient surtout des activations du ResNet-18.

**Courbes TensorBoard :**

![Courbes TensorBoard de simclr_e30](captures/ex1_courbes.png)

Le run a duré 9,8 min. La perte descend de 5,45 à 3,08 et le k-NN monte de 0,66 à 0,780. Ça progresse encore un peu à la fin, donc plus d'époques aideraient. Le temps par époque varie à cause du nœud partagé.

**Faux négatifs :** environ 1 négatif sur 10 est de la même classe que l'ancre (~100 sur 1022). C'est peu gênant, car chacun pèse peu dans le dénominateur.

**Si on ne masque pas la diagonale :** s_ii = 1 est toujours le plus grand logit. La probabilité du positif ne peut pas dépasser environ 1/2 et le modèle apprend moins bien.

---

## Exercice 2 — Évaluer les représentations

![Résultats (summarize.py)](captures/summarize_resultats.png)

**100 % des étiquettes, espace h :**

| Encodeur | k-NN | Sonde linéaire |
|---|---|---|
| aléatoire | 0,390 | 0,426 |
| mon SimCLR (30 ép.) | 0,780 | 0,811 |
| enseignant ép. 10 | 0,669 | 0,732 |
| enseignant ép. 25 | 0,703 | 0,759 |
| enseignant ép. 50 | 0,726 | 0,770 |
| enseignant ép. 100 | 0,714 | 0,775 |
| enseignant ép. 200 | 0,750 | 0,796 |
| enseignant ép. 500 | 0,875 | 0,889 |
| supervisé (30 ép.) | 0,927 | 0,927 |

La tête du supervisé donne 0,926, comme la sonde (0,927) : c'est déjà une couche linéaire sur h.

**En fonction des époques :**

![Précision en fonction des époques](captures/ex2_courbe_epoques.png)

La précision monte lentement jusqu'à 200 époques, puis fait un saut à 500 (k-NN 0,750 → 0,875), quand le taux d'apprentissage arrive à 0. C'est aussi pour ça que mon run de 30 époques (0,780) bat le checkpoint 25 de l'enseignant (0,703) : mon cosinus est allé au bout.

**Sonde sur h et sur z :**

| Encodeur | Étiquettes | Sonde sur h | Sonde sur z |
|---|---|---|---|
| mon SimCLR | 100 % | 0,811 | 0,761 |
| mon SimCLR | 10 % | 0,774 | 0,742 |
| mon SimCLR | 1 % | 0,689 | 0,653 |
| enseignant ép. 500 | 10 % | 0,873 | 0,864 |
| enseignant ép. 500 | 1 % | 0,807 | 0,796 |

h est toujours meilleur que z. La tête de projection devient invariante aux augmentations et perd des informations utiles, comme la couleur.

**Budget égal :**

| Définition | SimCLR (30 ép.) | Supervisé (30 ép.) |
|---|---|---|
| Époques | 30 | 30 |
| Images traitées par le réseau | 2 vues × 50 000 × 30 = 3 M | 50 000 × 30 = 1,5 M |
| Temps GPU | 9,8 min (H100 NVL) | 3,8 min (L4) |
| Précision (sonde) | 0,811 | 0,927 |

Avec toutes les étiquettes, le supervisé est meilleur quelle que soit la définition du budget.

**Peu d'étiquettes :**

| Encodeur | 10 % des étiquettes | 1 % des étiquettes |
|---|---|---|
| SimCLR enseignant (500 ép.), sonde sur h | 0,873 | 0,807 |
| mon SimCLR (30 ép.), sonde sur h | 0,774 | 0,689 |
| supervisé entraîné sur 10 % (tête) | 0,646 | — |

Avec 10 % des étiquettes, le SimCLR de l'enseignant fait 23 points de plus que le supervisé, et le mien est aussi devant. Le pré-entraînement est utile quand on a beaucoup d'images mais peu d'étiquettes.

**Encodeur aléatoire :** il fait 0,39 et pas 0,10, car même avec des poids aléatoires les convolutions gardent les couleurs et les textures.

---

## Exercice 3 — Température et augmentations

**Six runs** (10 époques, N = 256) :

| Run | k-NN | Alignement | Uniformité | Perte finale | epoch_s |
|---|---|---|---|---|---|
| abl-ref (τ = 0,2) | **0,702** | 0,357 | -3,697 | 2,697 | 20,6 |
| abl-tau005 (τ = 0,05) | 0,676 | 0,377 | -3,443 | 0,713 | 14,1 |
| abl-tau05 (τ = 0,5) | 0,670 | 0,280 | -3,292 | 4,680 | 20,5 |
| abl-tau1 (τ = 1) | 0,623 | 0,239 | -2,793 | 5,433 | 21,9 |
| abl-nocolor | 0,459 | 0,160 | -3,843 | 2,017 | 8,4 |
| abl-nocrop | 0,433 | 0,020 | -3,925 | 1,604 | 11,7 |

**Température :** τ = 0,2 est la meilleure. Si τ est grand, tous les négatifs ont le même poids et l'uniformité se dégrade. Si τ est trop petit (0,05), la perte se concentre sur les négatifs les plus proches, qui sont souvent des faux négatifs. On ne peut pas comparer les pertes entre températures, car τ change l'échelle des logits.

**Augmentations :** sans couleur, le k-NN tombe à 0,459 : le réseau compare juste les histogrammes de couleurs. Sans recadrage c'est pire (0,433), car les deux vues sont presque identiques. Pourtant la perte est plus basse dans les deux cas : une perte basse ne veut pas dire une bonne représentation.

**10 époques vs 500 :** le classement pourrait changer avec un long entraînement. Pour vérifier il faudrait environ 5 h de GPU.

**Pour aller plus loin (ex3bis) :**

| Run | Batch | Accum. | k-NN | Perte initiale | epoch_s | Pic mémoire |
|---|---|---|---|---|---|---|
| abl-b64 | 64 | 1 | 0,697 | 4,84 | 24,0 | 0,82 Go |
| abl-b64-acc4 | 64 | 4 | 0,694 | 4,84 | 19,4 | 0,87 Go |
| abl-ref | 256 | 1 | 0,702 | 6,22 | 20,6 | 1,42 Go |

L'accumulation ne remplace pas un grand batch : les négatifs viennent du micro-batch, donc on en a toujours 126 au lieu de 510. À 10 époques l'écart reste petit.

**Durée d'une époque :** les runs avec moins d'augmentations sont 2 fois plus rapides, donc c'est le chargement des données sur CPU qui limite.

---

## Exercice 4 — Recherche d'images sur CUB-200

**Test des pertes :** (capture dans l'exercice 1)

| Test | Résultat |
|---|---|
| triplet aléatoire | 0,353 (ancres actives : 1,0) |
| triplet classes séparées | 0,0 |
| ArcFace | 13,42 (gradient fini : True) |

Pour des classes séparées, d_ap = 0 et d_an = √2, donc la marge est respectée et la perte est nulle.

**Recall@k sur le test (classes 101-200) :**

| Méthode | R@1 | R@2 | R@4 | R@8 |
|---|---|---|---|---|
| imagenet | 0,478 | 0,606 | 0,733 | 0,839 |
| triplet | 0,466 | 0,591 | 0,711 | 0,819 |
| arcface | **0,495** | **0,619** | 0,730 | 0,831 |

ArcFace gagne 1,7 point sur imagenet, le triplet fait un peu moins bien. L'entraînement apporte peu.

**Courbes :**

![Courbes CUB : perte et ancres actives](captures/ex4_courbes_train.png)
![Courbes CUB : Recall@k de validation](captures/ex4_courbes_val.png)

Les deux pertes n'ont pas la même échelle, on ne peut pas les comparer. La meilleure époque est la 10 pour le triplet et la 5 pour ArcFace. Les ancres actives restent à 1 pendant 8 époques puis baissent à 0,71 : de plus en plus de triplets respectent la marge et ne donnent plus de gradient.

**Classes d'entraînement / validation / test :**

| Méthode | R@1 classes d'entraînement | R@1 validation | R@1 test |
|---|---|---|---|
| imagenet | 0,610 | 0,864 | 0,478 |
| triplet | 0,805 | 0,861 | 0,466 |
| arcface | 0,877 | 0,869 | 0,495 |

Le R@1 monte beaucoup sur les classes vues mais presque pas sur les nouvelles : c'est du sur-apprentissage. Il faut donc des classes de validation à part pour choisir l'époque.

**Recouvrement avec ImageNet :** des images de test ont peut-être été vues au pré-entraînement, donc les chiffres sont peut-être trop optimistes, surtout pour imagenet. Il faudrait retirer ces images.

**Seconde graine et marge (ex4bis) :**

| Run | best_epoch | R@1 val | R@1 test |
|---|---|---|---|
| triplet (graine 0) | 10 | 0,861 | 0,466 |
| triplet-s1 (graine 1) | 5 | 0,871 | 0,468 |
| arcface (graine 0, m = 0,3) | 5 | 0,869 | 0,495 |
| arcface-s1 (graine 1, m = 0,3) | 3 | 0,875 | 0,483 |
| arcface-m05 (graine 0, m = 0,5) | 3 | 0,861 | 0,473 |

L'écart entre ArcFace et le triplet (3,0 et 1,5 points) est un peu plus grand que l'écart entre graines, mais deux graines ne suffisent pas pour être sûr. On garde m = 0,3, meilleure en validation.

**Taux d'apprentissage plus faible :**

| Run | lr encodeur | R@1 test | R@1 classes d'entraînement |
|---|---|---|---|
| imagenet | — | 0,478 | 0,610 |
| triplet | 1e-4 | 0,466 | 0,805 |
| triplet-lr3e5 | 3e-5 | 0,477 | 0,744 |
| arcface | 1e-4 | 0,495 | 0,877 |
| arcface-lr3e5 | 3e-5 | **0,504** | 0,874 |

Avec 3·10⁻⁵ c'est un peu mieux (0,504 pour ArcFace, le meilleur résultat), car on abîme moins les poids ImageNet. Ce qui limite surtout, c'est le peu de données.

---

## Exercice 5 — Visualiser et analyser les échecs

**CIFAR-10** (PCA en 3D) :

![Projector aléatoire](captures/ex5_cifar_random.png)
![Projector aléatoire : voisins d'un avion](captures/ex5_cifar_random_voisins.png)
![Projector mon SimCLR](captures/ex5_cifar_simclr.png)
![Projector SimCLR enseignant](captures/ex5_cifar_teacher.png)
![Projector supervisé](captures/ex5_cifar_sup.png)

- **Aléatoire :** les images sont regroupées par couleur, pas par classe.
- **Mon SimCLR :** les animaux d'un côté, les véhicules de l'autre, mais les animaux restent mélangés.
- **SimCLR de l'enseignant :** la PCA ne montre que 16,8 % de la variance, mais on voit quelques groupes séparés.
- **Supervisé :** c'est le plus net, avec des amas bien séparés.

On voit en plus que ce sont surtout les animaux qui sont confondus entre eux, ce que les chiffres ne disaient pas.

**CUB (20 premières espèces de test) :**

![Projector CUB triplet](captures/ex5_cub_triplet.png)
![Projector CUB ArcFace](captures/ex5_cub_arcface.png)

ArcFace a quelques groupes plus serrés que le triplet, ce qui va dans le sens de son meilleur R@1, mais la différence est faible.

**Cas d'échec :**

![Échecs triplet](failures_triplet.png)
![Échecs ArcFace](failures_arcface.png)

Cadre bleu : requête, vert : même espèce, rouge : autre espèce. La bonne espèce est souvent dans les 5 voisins, juste pas en premier.

| Catégorie | Exemples | Remède |
|---|---|---|
| Espèces très proches | triplet lignes 1, 2, 6, 7 ; ArcFace lignes 1, 6, 8 | images en plus haute résolution |
| Pose ou cadrage | triplet ligne 4 | plus d'augmentations, boîtes englobantes |
| Arrière-plan dominant | triplet ligne 3 ; ArcFace ligne 3 | recadrer sur l'oiseau |
| Couleurs semblables | ArcFace ligne 4 | plus de données |
| Mâle / femelle différents | ArcFace ligne 7 | plusieurs prototypes par espèce |
| Occultation | triplet ligne 8 ; ArcFace lignes 2, 5 | random erasing |

**Limites de t-SNE et UMAP :** la taille des amas et les distances entre eux ne veulent pas dire grand-chose, et le résultat dépend des hyperparamètres.

---

## Rapport final

**Encodeurs CIFAR-10 (espace h) :**

| Encodeur | k-NN (100 %) | Sonde 100 % | Sonde 10 % | Sonde 1 % | Coût GPU |
|---|---|---|---|---|---|
| aléatoire | 0,390 | 0,426 | 0,377 | 0,265 | 0 |
| mon SimCLR (30 ép.) | 0,780 | 0,811 | 0,774 | 0,689 | 9,8 min (H100 NVL) |
| SimCLR enseignant (500 ép.) | 0,875 | 0,889 | 0,873 | 0,807 | 51 min (GPU entier) |
| supervisé 100 % (30 ép.) | 0,927 | 0,927 | — | — | 3,8 min (L4) |
| supervisé 10 % (30 ép.) | — | — | 0,653 | — | 0,7 min (L4) |

**Configurations CUB (test) :**

| Config | Graine | best_epoch | R@1 | R@2 | R@4 | R@8 |
|---|---|---|---|---|---|---|
| imagenet | — | — | 0,478 | 0,606 | 0,733 | 0,839 |
| triplet | 0 | 10 | 0,466 | 0,591 | 0,711 | 0,819 |
| triplet-s1 | 1 | 5 | 0,468 | 0,596 | 0,722 | 0,813 |
| triplet-lr3e5 | 0 | 10 | 0,477 | 0,608 | 0,734 | 0,837 |
| arcface | 0 | 5 | 0,495 | 0,619 | 0,730 | 0,831 |
| arcface-s1 | 1 | 3 | 0,483 | 0,607 | 0,723 | 0,821 |
| arcface-m05 | 0 | 3 | 0,473 | 0,600 | 0,722 | 0,821 |
| arcface-lr3e5 | 0 | 15 | 0,504 | 0,636 | 0,747 | 0,842 |

Chaque entraînement CUB prend environ 1,5 min.

**Analyse :** SimCLR converge lentement : il faut des centaines d'époques. La température et la distorsion de couleur sont essentielles. Sur CUB, l'entraînement apprend surtout les classes vues et n'améliore que de 1 à 3 points les classes nouvelles.

**Recommandation :**

- **Un million d'images, 5 000 annotées :** pré-entraînement auto-supervisé, car avec peu d'étiquettes il bat nettement le supervisé (0,873 contre 0,646 avec 10 %). Mais il coûte cher en GPU. Si les images ressemblent à ImageNet, partir d'un modèle ImageNet est plus simple.
- **Recherche de produits similaires :** un backbone pré-entraîné, puis un fine-tuning avec ArcFace et un petit taux d'apprentissage (notre meilleur R@1, 0,504). C'est peu coûteux, mais il faut un identifiant par produit et des produits de validation à part.
