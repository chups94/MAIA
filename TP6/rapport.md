# TP6 — Accélérer un ResNet (CSC 8607 – Introduction au deep learning)

---

## Exercice 0 — Mise en place

![Sortie de check_env.py](captures/ex0_check_env.png)

**1.** Sortie de `check_env.py` :

- GPU : NVIDIA H100 NVL (GPU entier, pas un MIG)
- Mémoire totale : 95 321 Mio (≈ 93 Go)
- CPU alloués : 4
- Drapeaux CPU : avx512f, avx512_vnni, avx512_bf16 (pas d'AMX)
- Versions : Python 3.10.21, torch 2.14.1 (CUDA 13.0), torchvision 0.29.2, torchao 0.18.0
- Données : 12 894 images d'entraînement et 500 de validation (raw et small)

Remarque : au départ, l'environnement avait un ancien torch (2.5.1 installé par conda) qui ne supportait pas la H100 (sm_90) et n'avait pas l'API `fp32_precision`. J'ai dû le mettre à jour vers torch 2.14.1 et torchvision 0.29.2.

**2.** Avec seulement 4 CPU, le chargement des images risque d'être le goulot d'étranglement. Le décodage des JPEG et les augmentations se font sur le CPU, et on ne peut avoir que 3 workers (le 4e CPU sert au processus principal). Le GPU risque donc d'attendre les données, d'autant plus qu'ici on a une H100 entière, beaucoup plus rapide qu'un MIG.

---

## Exercice 1 — Mesure de référence

![Résultats de ex1.sh](captures/ex1_resultats.png)

**1.** Résultats :

| Mesure | Débit (img/s) | Pic mémoire (Go) | Temps d'une époque (s) |
|---|---|---|---|
| ref-synth | 725,4 | 5,95 | — |
| ref-raw | 724,9 | 5,95 | 22,6 |

**2.** Estimation du pic mémoire de ref-synth (fp32, batch 64) :

- Poids : 23,5 M × 4 octets = 94 Mo
- Gradients : 94 Mo
- États d'AdamW (2 moments) : 2 × 94 = 188 Mo
- Activations : 64 × 84 Mo ≈ 5,4 Go

**Total estimé ≈ 5,75 Go.** La mesure donne 5,95 Go, donc l'estimation est très proche (≈ 3 % d'écart).

Le petit écart vient de l'espace de travail (workspace) que cuDNN utilise pour les convolutions, de tampons temporaires pendant le backward et du fait que les 84 Mo d'activations par image sont une approximation. L'allocateur de PyTorch arrondit aussi les tailles des blocs.

**3.** ref-async montre que le retour de l'appel prend 22,6 ms alors que le pas dure réellement 86,8 ms. Le GPU est asynchrone : la fonction Python rend la main dès que les noyaux sont lancés, pas quand ils sont finis. Sans `torch.cuda.synchronize()`, on mesure seulement le temps de lancement : ici on trouverait 64 / 0,0226 ≈ 2 830 img/s au lieu de 64 / 0,0868 ≈ 740 img/s, soit un débit 3,8 fois trop grand.

**4.** Le batch maximal en fp32 est de 1 128. Le cours annonçait « de l'ordre de 120 », mais pour un MIG 1g.12gb (≈ 12 Go). Ici on a eu une H100 NVL entière avec ≈ 93 Go : (93 − 0,4) / 0,084 ≈ 1 100 images, ce qui correspond bien à la mesure. Le calcul du cours est donc juste, c'est la mémoire disponible qui est environ 8 fois plus grande.

**5.** ref-raw (724,9 img/s) atteint 99,9 % du débit de ref-synth (725,4 img/s). En fp32 pur, le GPU est assez lent pour que 3 workers arrivent à suivre : c'est le calcul qui limite, pas les données. Mais dès qu'on accélérera le calcul (bf16, compile…), le chargement des images risque de devenir le goulot. Le temps d'époque (22,6 s, soit ≈ 570 img/s) est un peu moins bon que le débit mesuré, à cause du démarrage de l'itération sur le DataLoader et du dernier batch.

Remarque : `ex1` a tourné trois fois. Une fois avec l'ancien torch (723,8 img/s en synthétique, batch maximal de 1 120), puis deux fois avec torch 2.14.1 (732,8 puis 725,4 img/s en synthétique). Les valeurs données ici sont celles du dernier passage, qui sont aussi celles de `results_bench.csv`.

---

## Exercice 2 — Chargement des données et profilage

![Résultats de ex2.sh](captures/ex2_resultats.png)

**1.** Débits :

| Configuration | Débit (img/s) |
|---|---|
| raw-w0 | 174,4 |
| raw-w1 | 335,6 |
| raw-w2 | 594,0 (min 479,8, max 708,3) |
| raw-w3 | 715,6 |
| raw-w3-nopin | 618,4 |
| small-w0 | 300,9 |
| small-w3 | 714,4 |

**2.** Le débit augmente avec le nombre de workers, car plusieurs images sont décodées en parallèle : ×1,9 avec 1 worker, ×3,4 avec 2 et ×4,1 avec 3 par rapport à 0 worker. Avec 3 workers on plafonne vers 715 img/s, presque le débit synthétique (725,4) : le GPU devient la limite. On ne peut pas dépasser 3 workers utiles avec 4 CPU, car le processus principal utilise déjà un CPU (lancement des noyaux GPU, copies). Au-delà, les workers se partageraient les mêmes cœurs et n'iraient pas plus vite.

**3.** Sans pin_memory, le débit passe de 715,6 à 618,4 img/s, soit 14 % de moins. `pin_memory` place les batchs dans de la mémoire « verrouillée » (non paginable) côté CPU. La copie vers le GPU est alors plus rapide et peut être asynchrone (`non_blocking=True`), en parallèle du calcul. Sans elle, PyTorch doit d'abord recopier le batch dans une zone verrouillée, et la copie bloque.

**4.** La copie small est déjà redimensionnée à 256 px de côté court : les fichiers sont beaucoup plus petits, donc le décodage JPEG et le redimensionnement sont bien plus rapides (small-w0 va 1,7 fois plus vite que raw-w0). Le modèle voit quasiment les mêmes images (toujours un crop 224 × 224), seuls les crops sont faits sur une image de plus basse résolution, donc un peu moins de détails.

**5.** Estimation du temps de décodage avec 1/D_w0 ≈ t_d + 1/D_synth (D_synth = 725,4 img/s) :

- raw : t_d = 1/174,4 − 1/725,4 = 5,73 − 1,38 = **4,36 ms/image**
- small : t_d = 1/300,9 − 1/725,4 = 3,32 − 1,38 = **1,94 ms/image**

Un worker fournit environ 1/t_d images/s, soit **≈ 230 img/s pour raw** et **≈ 515 img/s pour small**. Avec 3 workers, on fournit au maximum 3/t_d img/s : **≈ 690 img/s pour raw** et **≈ 1 540 img/s pour small**. Dès que le GPU ira plus vite que ça, les 3 workers ne suffiront plus. En fp32 (≈ 725 img/s) on est déjà à la limite pour raw, mais il reste de la marge pour small.

(raw-w1 mesure en fait 335 img/s, plus que 230 : avec 0 worker, le processus principal fait aussi d'autres choses en série, comme les copies, donc t_d est un peu surestimé.)

**6.** Traces Perfetto :

![Trace raw-w3, côté CPU](captures/trace_raw_w3_cpu.png)

![Trace raw-w3, côté GPU](captures/trace_raw_w3_gpu.png)

raw-w3 : **limité par le calcul**. Côté GPU, la ligne du flux CUDA (stream 7) est remplie de noyaux sans trou visible : le GPU travaille en continu. Côté CPU, le thread principal lance les noyaux de chaque `ProfilerStep` en peu de temps puis attend, et la trace se termine par un long `cudaDeviceSynchronize` (≈ 150 ms) : le CPU a de l'avance et attend que le GPU finisse son travail. Le chargement des données n'est donc pas le goulot en fp32, ce qui colle avec le débit (98,6 % du synthétique).

![Trace small-w3, côté CPU](captures/trace_small_w3_cpu.png)

![Trace small-w3, côté GPU](captures/trace_small_w3_gpu.png)

small-w3 : **limité par le calcul** aussi. La trace ressemble beaucoup à celle de raw-w3 : la ligne stream 7 du GPU est remplie sans trou, le thread principal lance vite les noyaux de chaque step puis attend, et la trace finit par un long `cudaDeviceSynchronize` (≈ 140 ms). On ne voit pas de long bloc d'attente du DataLoader. En fp32, le GPU est le goulot pour les deux sources d'images, ce qui explique que raw-w3 et small-w3 aient le même débit (≈ 715 img/s). La différence entre raw et small n'apparaît que quand le GPU va plus vite (bf16, compile) ou avec moins de workers.

**7.** Avec la meilleure configuration, raw-w3 (715,6 img/s) ou small-w3 (714,4 img/s), on atteint environ 98,5 % du débit synthétique (725,4 img/s). En fp32, les deux sont équivalentes car c'est le GPU qui limite ; la différence apparaîtra quand le calcul sera accéléré (exercice 3).

---

## Exercice 3 — Précision mixte, channels_last et torch.compile

![Résultats de ex3.sh](captures/ex3_resultats.png)

**1.** Tableau des mesures (cl = channels_last) :

| Configuration | Données | Débit (img/s) | min – max | Pic mémoire (Go) | Compilation (s) |
|---|---|---|---|---|---|
| fp32-synthetic | synth | 724,8 | 723,6 – 729,0 | 5,95 | — |
| tf32-synthetic | synth | 1 666,3 | 1 637,8 – 1 674,3 | 5,93 | — |
| bf16-synthetic | synth | 1 993,4 | 1 993,3 – 1 994,0 | 3,29 | — |
| bf16-cl-synthetic | synth | 2 514,4 | 2 511,8 – 2 521,3 | 3,29 | — |
| bf16-cl-compile-synthetic | synth | 4 266,4 | 4 025,5 – 4 313,1 | 3,07 | 48,7 |
| bf16-cl-raw-w1 | raw | 213,6 | 202,1 – 336,1 | 3,29 | — |
| bf16-cl-compile-raw-w1 | raw | 269,2 | 222,7 – 325,6 | 3,07 | 5,6 |
| bf16-cl-raw-w3 | raw | 1 948,0 | 729,8 – 2 008,9 | 3,29 | — |
| bf16-cl-compile-raw-w3 | raw | 1 877,0 | 1 722,0 – 1 982,1 | 3,07 | 6,1 |
| bf16-cl-small-w1 | small | 329,4 | 321,9 – 333,9 | 3,29 | — |
| bf16-cl-compile-small-w1 | small | 335,4 | 332,6 – 345,0 | 3,07 | 3,3 |
| bf16-cl-small-w3 | small | 1 876,7 | 1 161,8 – 2 543,2 | 3,29 | — |
| bf16-cl-compile-small-w3 | small | 1 852,8 | 1 659,5 – 3 286,2 | 3,07 | 5,7 |

**2.** fp32-synthetic donne 724,8 img/s et ref-synth 725,4 img/s, pour exactement la même configuration : l'écart relatif est de 0,1 %. Une autre exécution d'`ex1` (même configuration, avant de relancer le job) avait donné 732,8 img/s, soit environ 1 % d'écart. Les mesures ont donc une incertitude de l'ordre de 1 %, un écart plus petit que ça entre deux configurations n'est pas significatif. Ici les gains mesurés (×1,2 à ×2,3) sont bien plus grands, donc on peut les comparer.

**3.** Facteurs de gain en synthétique :

- TF32 : 1 666,3 / 724,8 = **×2,30** — les convolutions et les matmul utilisent les Tensor Cores au lieu des cœurs fp32 classiques. La mémoire ne change pas (les tenseurs restent en fp32).
- bf16 : 1 993,4 / 1 666,3 = **×1,20** — Tensor Cores en bf16, et deux fois moins d'octets pour les activations, donc moins de trafic mémoire (le pic passe de 5,93 à 3,29 Go).
- channels_last : 2 514,4 / 1 993,4 = **×1,26** — le format NHWC est celui préféré par les Tensor Cores, ça évite des transpositions avant et après chaque convolution.
- compile : 4 266,4 / 2 514,4 = **×1,70** — fusion des opérations élémentaires (BatchNorm, ReLU, addition résiduelle) en un seul noyau, donc moins d'allers-retours en mémoire et moins de lancements de noyaux.

Au total on passe de 724,8 à 4 266,4 img/s, soit **×5,9** sur le calcul seul.

**4.** Avec les vraies données, on est très loin du débit synthétique :

- Avec 1 worker : 214 img/s (raw) et 329 img/s (small), contre 2 514 / 4 266 img/s en synthétique. L'estimation de l'exercice 2 le prévoyait : un worker fournit environ 230 img/s en raw et 510 img/s en small, donc c'est le chargement qui limite.
- Avec 3 workers : environ 1 850 – 1 950 img/s pour raw comme pour small, compile ou pas. C'est plus que ce que prévoyait mon estimation pour raw (≈ 690 img/s), qui était trop pessimiste (avec 0 worker, le processus principal fait aussi les copies et le collate en série, donc t_d était surestimé). Mais on reste à environ 45 % du débit synthétique avec compile : le goulot est toujours le CPU (chargement et préparation des batchs).

compile ne rapporte quasiment rien quand le chargement limite (1 877 contre 1 948 img/s en raw, 1 853 contre 1 877 en small, l'écart est dans le bruit). Il accélère seulement la partie GPU, qui attend déjà les données. C'est la loi d'Amdahl : si la partie accélérée n'est pas celle qui limite, le temps total ne change pas.

La dispersion est très grande quand le CPU limite : raw-w1 va de 202 à 336 img/s, small-w3 de 1 162 à 2 543 img/s. Ces mesures dépendent du CPU, partagé avec les autres jobs du nœud, alors qu'en synthétique (GPU seul) l'écart min – max est très faible.

**5.** Dans le cours, on raisonnait sur un MIG 1g.12gb (≈ 1/7 de H100). Ici on a eu une H100 entière, ce qui rend le problème encore plus visible. Pour alimenter le meilleur débit (≈ 4 270 img/s), il faudrait 4 270 × t_d workers : environ 4 270 × 4,36 ms ≈ **19 workers en raw** et 4 270 × 1,94 ms ≈ **8 workers en small** (et plutôt une vingtaine si on se base sur les ≈ 300 img/s par worker mesurés). Les 30 cœurs d'un nœud arcadia suffiraient pour un seul GPU, mais pas si plusieurs GPU du nœud sont utilisés en même temps.

**6.** Temps de compilation : 48,7 s pour la première, puis 5,6 – 6,1 – 3,3 – 5,7 s pour les suivantes. Les compilations suivantes sont environ 10 fois plus rapides car Inductor réutilise son cache (les noyaux déjà générés pour ce modèle sont stockés sur le disque).

Nombre d'itérations pour amortir : t_pas sans compile = 64 / 2 514,4 = 25,5 ms, avec compile = 64 / 4 266,4 = 15,0 ms, donc on gagne 10,5 ms par pas.

- Sans cache : 48,7 s / 10,5 ms ≈ **4 600 pas**
- Avec le cache : ≈ 5 s / 10,5 ms ≈ **480 pas**

Pour deux époques (2 × 201 = 402 pas), compile n'est pas rentable, même avec le cache. Et avec les vraies données, il ne fait gagner aucun temps par pas (question 4), donc il ne sera jamais rentabilisé tant que le chargement limite. J'ai donc lancé `train.py` sans `--compile`.

**7.** Batch maximal bf16 : 2 200, contre 1 128 en fp32, soit un rapport de **×1,95**. C'est presque le ×2 prévu par le cours, car les activations (qui prennent presque toute la mémoire) sont deux fois plus petites en bf16. Le rapport est un peu en dessous de 2 car les poids, les gradients et les états d'AdamW restent en fp32, et autocast garde certaines opérations en fp32.

**8.** Entraînement avec `train.py` (bf16, channels_last, sans compile, small, 3 workers) :

![Entraînement train.sh](captures/train_resultats.png)

| Époque | Temps (s) | Débit (img/s) | Top-1 val |
|---|---|---|---|
| 0 | 15,6 | 826 | 0,986 |
| 1 | 11,5 | 1 121 | 0,998 |

Meilleur top-1 de validation : **99,8 %** (modèle enregistré dans `best.pth`). Le modèle est pré-entraîné sur ImageNet et ces 10 classes en font partie, donc il atteint presque 100 % en deux époques.

La première époque est plus lente car elle inclut le démarrage des workers du DataLoader et la mise en route du GPU (cuDNN teste les algorithmes de convolution au début, allocation de la mémoire). Elle aurait été encore plus lente avec `torch.compile` (compilation dans la 1re époque).

En comparant la 2e époque (11,5 s) à ref-raw (22,6 s), on obtient une accélération totale de **×2,0**. C'est bien moins que le ×5,9 du calcul seul : le débit de l'époque (1 121 img/s) est limité par le chargement des données avec 3 workers, pas par le GPU.

---

## Exercice 4 — Entraînement multi-GPU avec DDP sous SLURM

![Log NCCL et résultats DDP](captures/ex4_resultats.png)

**1.** NCCL utilise le transport **NET/Socket** (`Using network Socket`, `NET/IB : No device found`), c'est-à-dire du TCP classique sur l'interface `ens18`, pas d'InfiniBand. L'all-reduce de 102 Mo dure **879,3 ms**, avec un débit algorithmique de **0,12 Go/s** et un débit par lien de **0,12 Go/s** (avec 2 processus les deux sont égaux, car 2(N−1)/N = 1). En Gbit/s : 0,12 × 8 ≈ **0,93 Gbit/s**, ce qui correspond à un réseau **Ethernet 1 Gbit/s**, très lent pour du calcul distribué.

**2.** Mesures DDP :

| Tag | Batch effectif | Temps par pas (ms) | Débit (img/s) | S | E |
|---|---|---|---|---|---|
| l4-x1 | 64 | 137,6 | 465,3 | 1 | 1 |
| l4-x2 | 128 | 865,4 | 147,9 | 0,32 | 0,16 |
| l4-x2-bf16hook | 128 | 463,2 | 276,3 | 0,59 | 0,30 |
| l4-x1-accum8 | 512 | 1 043,1 | 490,8 | 1 | 1 |
| l4-x2-accum8-bf16hook | 1 024 | 1 365,0 | 750,2 | 1,53 | 0,76 |

(S = D2/D1 par rapport à la référence à 1 GPU de même accumulation, E = S/2)

Sans accumulation, utiliser 2 GPU est **plus lent** qu'un seul (S = 0,32) : la communication coûte beaucoup plus cher que le calcul.

**3.** Estimation de la communication :

- t_c pour 94 Mo : t_c = 94 / 102 × 879,3 ≈ **810 ms**
- t1 = 137,6 ms. Sans recouvrement : t1 + t_c = 947,6 ms. Recouvrement parfait : max(t1, t_c) = 810 ms. Mesuré : **865,4 ms**, entre les deux.
- Durée cachée par le recouvrement : t_rec = t1 + t_c − T2 = 947,6 − 865,4 ≈ **82 ms**. DDP envoie les gradients des dernières couches pendant que le backward continue sur les premières, ce qui cache environ 82 ms de communication.

**4.** `--bf16-hook` compresse les gradients en bf16 avant l'all-reduce : on envoie deux fois moins d'octets, donc t_c passe à environ 405 ms. Le temps par pas passe de 865,4 à 463,2 ms (×1,87 plus rapide). On retrouve bien le modèle : 137,6 + 405 − 82 ≈ 461 ms. Le risque est de perdre en précision sur les gradients (bf16 n'a que 8 bits de mantisse : arrondis, petits gradients écrasés), ce qui peut gêner la convergence.

**5.** La loi d'Amdahl suppose une partie séquentielle fixe et une partie parfaitement parallélisable qui se divise par le nombre de GPU. Ici, chaque GPU fait autant de calcul qu'avant (même batch par processus), et on ajoute une communication qui n'existe pas sur 1 GPU, qui dépend du réseau et de la taille du modèle, et qui est en partie recouverte par le calcul : ce n'est pas une fraction fixe du travail.

Prédiction avec T2 ≈ k·t1 + t_c − t_rec, k = 8, t_c divisé par 2 (bf16) et k·t1 = 1 043,1 ms (mesure l4-x1-accum8) : T2 ≈ 1 043,1 + 405 − 82 ≈ **1 366 ms**. Mesuré : **1 365,0 ms**. La prédiction est quasiment exacte : avec l'accumulation, on ne communique qu'une fois tous les 8 micro-batchs, donc le coût de communication est réparti sur 8 fois plus de calcul et on obtient enfin une accélération (S = 1,53).

**6.** Le DDP multi-nœuds devient rentable quand le temps de calcul par pas est grand devant le temps de communication (ici t_c ≈ 810 ms contre t1 ≈ 138 ms, donc il faut au moins plusieurs fois plus de calcul par pas). Deux leviers :

- L'accumulation de gradients : on communique une fois tous les k micro-batchs. Prix : batch effectif plus grand (1 024 ici), moins de mises à jour par époque, il faut réajuster le taux d'apprentissage.
- La compression des gradients (bf16) : deux fois moins d'octets à envoyer. Prix : perte de précision sur les gradients.

(On peut aussi prendre un meilleur réseau comme InfiniBand, à 100 Gbit/s et plus, mais ça coûte cher.)

**7.** Avec AdamW, on augmente le taux d'apprentissage en racine carrée : lr × √k (√2 pour 128, √16 = 4 pour 1 024, par rapport à 64). Avec SGD, on applique la règle linéaire : lr × k (×2 et ×16), avec un warm-up au début pour éviter de diverger.

**8.**

- Même graine : tous les processus partent des mêmes poids, sinon chaque GPU entraînerait un modèle différent et la moyenne des gradients n'aurait pas de sens. Données différentes : sinon chaque GPU calcule le même gradient et le 2e GPU ne sert à rien.
- Sans `sampler.set_epoch(epoch)`, le mélange serait le même à chaque époque : les données passeraient toujours dans le même ordre.
- Sans `model.no_sync()`, DDP ferait un all-reduce à chaque micro-batch au lieu d'un seul tous les 8 : le résultat serait le même mais avec 8 fois plus de communication, donc environ 8 × 405 ms de plus par pas.

---

## Exercice 5 — Quantification int8 sur CPU

![Résultats de ex5.sh](captures/ex5_resultats.png)

**1.** Résultats de calib200 (4 threads, batch 1, 500 images de validation) :

| Variante | Taille (Mo) | Latence (ms) | Premier appel (s) | Top-1 | accord_fp32 | ecart_logits |
|---|---|---|---|---|---|---|
| fp32-eager | 94,3 | 46,95 | 0,0 | 0,996 | 1,000 | 0 |
| fp32 (compilé) | 94,3 | 29,77 | 32,7 | 0,996 | 1,000 | 0 |
| bf16 (compilé) | 47,2 | 11,73 | 5,1 | 0,998 | 0,998 | 0,0215 |
| int8 (compilé) | 23,9 | 11,17 | 4,9 | 0,992 | 0,996 | 0,0991 |

**2.** Le rapport fp32 / int8 vaut 94,3 / 23,9 = **3,95**, presque 4 mais pas exactement. Les poids des convolutions et de la couche fc passent en int8 (1 octet au lieu de 4), mais certains tenseurs restent en fp32 : les biais, et les échelles et zéros de quantification (un par canal de sortie). Les BatchNorm ont été repliées dans les convolutions, donc elles n'ajoutent rien.

On ne prend pas le `state_dict` du modèle converti car `convert_pt2e` garde aussi les anciens poids fp32, qui ne servent plus. Le `state_dict` compterait donc les deux versions et surestimerait la taille. `weights_mb` ne compte que les tenseurs vraiment lus par le graphe (nœuds `get_attr`).

**3.** Latences : fp32-eager 46,95 ms, fp32 compilé 29,77 ms, bf16 11,73 ms, int8 11,17 ms.

Il faut comparer l'int8 au fp32 compilé car `torch.compile` apporte déjà à lui seul un gain de ×1,58 (fusion des opérations). Si on comparait à fp32-eager, on trouverait ×4,2 et on attribuerait à l'int8 un gain qui vient en partie du compilateur. Le vrai gain de l'int8 est donc de 29,77 / 11,17 = **×2,7**.

Ce gain vient des instructions du CPU relevées à l'exercice 0 : **avx512_vnni** accélère les produits scalaires en int8 et **avx512_bf16** ceux en bf16, ce qui explique que bf16 soit presque aussi rapide que l'int8 (×2,5). Le CPU n'a pas d'AMX, sinon le gain aurait sans doute été plus grand.

**4.** L'int8 fait passer le top-1 de 99,6 % à 99,2 %, soit 2 images de plus mal classées sur 500. Le top-1 ne suffit pas à juger : avec 10 classes faciles, il est proche de 100 % et ne bouge presque pas. accord_fp32 (99,6 %) et ecart_logits (0,099, contre 0,022 pour bf16) montrent mieux que l'int8 s'éloigne plus du modèle fp32 que bf16.

Comparaison de la calibration :

| Calibration | top-1 | accord_fp32 | ecart_logits |
|---|---|---|---|
| 200 images | 0,992 | 0,996 | 0,0991 |
| 10 images | 0,996 | 1,000 | 0,0963 |

La calibration sert à estimer les plages de valeurs (min / max) des activations, pour choisir les échelles de quantification. Ici, 10 images donnent même un résultat très légèrement meilleur que 200, mais l'écart est minuscule (2 images sur 500) et dans le bruit. Les 10 images sont prises régulièrement dans le jeu (une par classe), et la tâche est facile, donc elles suffisent à estimer les plages. Avec plus d'images, le max observé peut être plus grand (valeurs extrêmes rares), ce qui élargit la plage et réduit un peu la précision pour les valeurs courantes.

**5.** Comparaison 1 thread / 4 threads :

| Variante | 1 thread (ms) | 4 threads (ms) | Accélération |
|---|---|---|---|
| fp32 compilé | 72,45 | 29,77 | ×2,4 |
| int8 | 21,22 | 11,17 | ×1,9 |

L'accélération n'est pas proportionnelle au nombre de threads (pas ×4). Avec un batch de 1, les opérations sont petites, et le coût de répartition et de synchronisation entre threads pèse. C'est encore plus vrai pour l'int8, dont les calculs sont déjà rapides. Pour le déploiement, il vaut mieux traiter plusieurs requêtes en parallèle avec 1 ou 2 threads chacune, plutôt qu'une requête à la fois avec beaucoup de threads.

**6.** La quantification dynamique ne quantifie que les poids des couches Linear (et LSTM) ; les activations sont quantifiées à la volée pendant l'exécution. Un ResNet est composé presque uniquement de convolutions et n'a qu'une seule couche Linear (fc, 2048 × 10), qui représente une part négligeable du calcul. La quantification dynamique n'aurait donc presque aucun effet.

---

## Rapport final

**Tableau comparatif :**

| Configuration | Matériel | Données | Débit (img/s) | Pic mémoire (Go) | Époque (s) |
|---|---|---|---|---|---|
| ref-raw (référence, fp32, 3 workers) | H100 NVL | raw | 724,9 | 5,95 | 22,6 |
| ref-synth (fp32) | H100 NVL | synth | 725,4 | 5,95 | — |
| tf32 | H100 NVL | synth | 1 666,3 | 5,93 | — |
| bf16 + channels_last | H100 NVL | synth | 2 514,4 | 3,29 | — |
| bf16 + cl + compile | H100 NVL | synth | 4 266,4 | 3,07 | — |
| bf16 + cl, 3 workers | H100 NVL | raw | 1 948,0 | 3,29 | — |
| bf16 + cl, 3 workers | H100 NVL | small | 1 876,7 | 3,29 | — |
| train.py (bf16 + cl, 2e époque) | H100 NVL | small | 1 121 | — | 11,5 |
| DDP l4-x1 (bf16 + cl) | 1 × L4 | synth | 465,3 | — | — |
| DDP l4-x2 | 2 × L4 | synth | 147,9 | — | — |
| DDP l4-x2-bf16hook | 2 × L4 | synth | 276,3 | — | — |
| DDP l4-x1-accum8 | 1 × L4 | synth | 490,8 | — | — |
| DDP l4-x2-accum8-bf16hook | 2 × L4 | synth | 750,2 | — | — |

| Inférence (CPU, 4 threads, batch 1) | Taille (Mo) | Latence (ms) | Top-1 |
|---|---|---|---|
| fp32 compilé | 94,3 | 29,77 | 0,996 |
| bf16 compilé | 47,2 | 11,73 | 0,998 |
| int8 compilé | 23,9 | 11,17 | 0,992 |

**Écart à l'accélération idéale en DDP :** les données sont synthétiques, donc le chargement ne joue aucun rôle ici. Presque tout l'écart vient de la communication : un all-reduce des gradients prend t_c ≈ 810 ms sur l'Ethernet 1 Gbit/s, contre t1 = 137,6 ms de calcul par pas, et seulement ≈ 82 ms sont recouverts par le backward. La synchronisation entre processus (le plus lent impose le rythme) pèse très peu : le modèle T2 ≈ k·t1 + t_c − t_rec, qui ne la prend pas en compte, prédit 1 366 ms pour l4-x2-accum8-bf16hook et on mesure 1 365 ms. Les deux L4 sont identiques et font exactement le même calcul, donc aucun processus n'attend l'autre de façon notable.

**Recommandation :**

- **Entraînement :** un seul GPU (H100) en bf16 + channels_last, avec les images redimensionnées (small), pin_memory et autant de workers que possible. Le calcul n'est plus le goulot : avec 3 workers on plafonne vers 1 900 img/s alors que le GPU peut en traiter 4 270. Il faudrait donc surtout plus de CPU par GPU (une dizaine de workers en small). `torch.compile` ne vaut le coup que pour un entraînement long (plusieurs milliers de pas) et si le chargement suit. Le DDP sur plusieurs nœuds L4 n'est pas rentable avec ce réseau à 1 Gbit/s, sauf avec une forte accumulation de gradients et la compression bf16 (et alors il faut adapter le taux d'apprentissage).
- **Déploiement sur CPU :** la variante int8 compilée : 4 fois plus petite que le fp32 (23,9 Mo), 2,7 fois plus rapide que le fp32 compilé, pour une perte de précision négligeable (99,2 % contre 99,6 %). Si la taille compte moins, bf16 est une bonne alternative : presque aussi rapide (11,7 ms) et plus proche du fp32.
