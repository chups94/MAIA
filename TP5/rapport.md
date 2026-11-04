# TP5 — Image Captioning avec RNN et Attention sur ResNet (CSC 8607 – Introduction au deep learning)

Fichiers : `dataset.py`, `text_utils.py`, `model.py`, `train.py`.

---

## Mise en place sur le cluster

On vérifie que les données sont bien présentes sur le cluster : les images Flickr30k, le fichier de légendes `results_20130124.token` et le fichier Word2Vec (3,4 Go).

![Accès aux datasets sur le cluster](captures/01_acces_datasets_cluster.png)

On réserve ensuite un GPU avec `srun` (il faut donner un `--job-name`, sinon le job est rejeté). On obtient une NVIDIA L4 avec 23 Go de mémoire. Au début `torch.cuda.is_available()` renvoyait `False` à cause de l'environnement Python, une fois réglé le script tourne bien sur `cuda` (voir capture de l'entraînement plus bas).

![Réservation d'un GPU NVIDIA L4](captures/02_reservation_GPU_NVIDIA_L4.png)

---

## Exercice 1 — Chargement des données et Embeddings

Dans `dataset.py` on complète : `Resize((224, 224))`, `ToTensor()`, `transform=transform`, un split 80 % / 20 %, `shuffle=True` pour le train et `shuffle=False` pour le test.

**Pourquoi redimensionner en 224×224 ?**

- Pour pouvoir regrouper les images en batch : il faut des tenseurs de même taille, et les images Flickr30k n'ont pas toutes la même résolution.
- C'est la taille utilisée pour pré-entraîner ResNet sur ImageNet, donc les filtres sont adaptés à cette échelle.
- On obtient toujours une grille de caractéristiques fixe de 7×7 en sortie, ce qui est nécessaire pour le module d'attention.

`text_utils.py` construit le vocabulaire à partir des légendes et garde seulement les mots qui existent dans Word2Vec, avec leurs vecteurs de dimension 300. On obtient 23 461 mots dans les légendes et un vocabulaire final de 20 226 mots (visible sur la capture de l'entraînement).

---

## Exercice 2 — Extraction de caractéristiques et Transfer Learning

On garde `list(resnet_pretrained.children())[:-2]` pour retirer l'`AdaptiveAvgPool2d` et la couche `Linear`, puis on met `param.requires_grad = False`.

**Pourquoi geler les poids du ResNet ?**

- Raison matérielle : ResNet50 a environ 23 M de paramètres. En les gelant, on ne calcule pas et on ne stocke pas leurs gradients (ni les états d'Adam), donc ça prend beaucoup moins de mémoire GPU et l'entraînement va plus vite.
- Raison algorithmique : le ResNet est déjà bien entraîné sur ImageNet et extrait de bonnes caractéristiques. Au début, le LSTM est aléatoire et renvoie de gros gradients qui risqueraient d'abîmer ces poids (oubli de ce qui a été appris). Ça limite aussi le surapprentissage, vu qu'on a seulement ~25 000 images d'entraînement.

On met aussi `model.cnn.eval()` dans la boucle pour que les BatchNorm du ResNet ne mettent pas à jour leurs statistiques.

**Taille de sortie pour une entrée (32, 3, 224, 224) :**

**(32, 2048, 7, 7)** : 2048 canaux en sortie du dernier bloc de ResNet50, et la résolution est divisée par 32 (224 / 32 = 7).

---

## Exercice 3 — Module d'Attention et LSTM personnalisé

Dans `AttentionModule` on complète avec `torch.cat(..., dim=1)` (concaténation sur les canaux), `F.softmax` sur les 49 régions et `torch.sum` deux fois (sur W puis H) pour la somme pondérée.

Dans `LSTMWithAttention` : `sigmoid` pour les portes `i_t`, `f_t`, `o_t`, `tanh` pour le candidat `g_t`, puis `c_t = f_t * c_t + i_t * g_t` et `h_t = o_t * tanh(c_t)`.

**À quoi correspond `context_vector` ?**

C'est un résumé de l'image (vecteur de taille 2048) qui correspond aux régions sur lesquelles le modèle « regarde » pour prédire le mot actuel, calculé comme une moyenne des 49 régions pondérée par les poids d'attention.

Ça résout le problème du goulot d'étranglement du Seq2Seq de base : là-bas toute l'image est compressée dans un seul vecteur fixe donné au début, alors qu'ici le décodeur peut aller chercher une zone différente de l'image à chaque mot.

---

## Exercice 4 — Modèle global et boucle d'entraînement

Dans `ImageCaptioningModel` la couche finale est `nn.Linear(lstm_hidden_dim, vocab_size)`. Dans `train.py` on complète avec `optimizer.zero_grad`, `loss.backward()`, `optimizer.step()` et `scheduler.step()`.

Hyperparamètres : Adam, `lr = 0.001`, `StepLR(step_size=5, gamma=0.1)`, 15 époques, `hidden_size = 512`, batch de 32.

### Entraînement

On lance `python -u train.py` sur le nœud GPU. Il y a 795 batchs par époque. La loss d'entraînement part de 8,58 et descend rapidement vers 5,5 dès la première moitié de la première époque.

![Training loss pendant la première époque](captures/03_training_loss_premiere_epoque.png)

L'entraînement des 15 époques a pris environ 19 minutes. Voici la validation loss et la prédiction affichée à chaque époque :

![Validation loss et prédictions sur 15 époques](captures/04_validation_loss_et_predictions_15_epoques.png)

Courbes TensorBoard (avec smoothing 0,6 puis sans smoothing) :

![TensorBoard loss et learning rate](captures/05_tensorboard_loss_et_learning_rate.png)

![TensorBoard loss et learning rate sans smoothing](captures/06_tensorboard_loss_et_learning_rate_sans_smoothing.png)

Résultats :

| Époque | Validation loss |
|---|---|
| 1 | 4,8637 |
| 4 | **4,3007** (meilleure) |
| 10 | 4,3767 |
| 15 | 4,3945 |

La train loss finit à 2,56 alors que la validation loss remonte un peu après l'époque 4 : le modèle commence à surapprendre. Ça ne vient pas des embeddings, qui sont bien gelés (voir remarques sur le code). Ça vient plutôt du décodeur, qui a beaucoup de paramètres par rapport aux données : la couche `fc_out` à elle seule fait 512 × 20 226 ≈ 10 M de paramètres. En plus on n'utilise que la première des 5 légendes de chaque image (`captions[0]`), donc le modèle voit toujours la même phrase pour une image et finit par l'apprendre par cœur.

### Question 1 — Prédictions à l'époque 1 vs époque 10

Image de test : des personnes qui font de la plongée dans une piscine.

- Époque 1 : `two men are standing in in the in with people are in in in in in in in`
- Époque 10 : `two men are scuba underwater with pool pool with them are in is in underwater scuba in underwater underwater`

À l'époque 1 le début de phrase est correct (« two men are standing ») mais ensuite le modèle répète « in », le mot le plus fréquent. Il a appris la structure générale d'une légende mais pas le contenu de l'image.

À l'époque 10 le vocabulaire est beaucoup plus lié à l'image : « scuba », « underwater », « pool ». Le contenu s'améliore donc, mais la syntaxe reste mauvaise : il y a encore beaucoup de répétitions (« pool pool », « underwater underwater ») et la phrase n'est pas grammaticale. Entre l'époque 10 et 15 la prédiction ne change presque plus.

Remarques :

- Ces prédictions sont faites avec le vrai mot précédent en entrée (teacher forcing), ce n'est pas une vraie génération mot par mot.
- La target n'a pas de « a », « and », « of » car ces mots ne sont pas dans Word2Vec, ils sont donc supprimés par `tokenize`. Les phrases ne peuvent pas être parfaitement correctes. Elle est aussi coupée à 19 mots (`max_length=20`).

### Question 2 — Impact du StepLR

Le LR vaut 0,001 pendant les 5 premières époques, puis 1e-4, puis 1e-5 (capture TensorBoard). Sur la courbe de train loss on voit une baisse nette à chaque fois que le LR est divisé par 10 (vers les steps 4 000 et 8 000), puis la courbe devient plus lisse.

Si on gardait `lr = 0.001` constant, sur les dernières époques le modèle continuerait à faire des pas trop grands : la loss oscillerait autour du minimum sans arriver à descendre plus bas, et la courbe resterait bruitée.

Avec Adam, le pas est normalisé par la moyenne des gradients au carré (comme RMSProp), donc la taille du pas reste à peu près égale au LR même quand les gradients deviennent petits près du minimum. Le momentum peut en plus faire dépasser le minimum. Le seul moyen de faire des pas plus petits en fin d'entraînement est donc de baisser le LR, c'est pour ça que la décroissance est utile avec Adam.

---

## Remarques sur le code

- `model.py` : `import math` était indenté dans la classe `AttentionModule`, donc `math` n'était pas accessible dans `LSTMWithAttention.init_weights` (NameError). Je l'ai remonté en haut du fichier avec les autres imports.
- `train.py` : `tokenize`, `untokenize`, `word2idx`, `idx2word` et l'embedding sont dans `text_utils.py` (l'embedding s'appelle `pretrained_embeddings`), pas dans `dataset.py`. J'ai corrigé l'import et ajouté les `print` (device, loss par batch, validation loss) qu'on voit dans les captures.
- `text_utils.py` (fourni) : `emb_layer.requires_grad = False` ne gèle pas les poids de l'embedding, car `requires_grad` doit être mis sur le paramètre et pas sur le module. On le corrige dans `train.py` avec `pretrained_embeddings.weight.requires_grad = False`, donc les vecteurs Word2Vec ne sont pas modifiés pendant l'entraînement.
