# Lab 3 – Deep Learning : Sequence Models & Transformers (NLP arabe)

**Université Abdelmalek Essaadi – FST Tanger – Département Génie Informatique**
**Master MBD – Deep Learning – Pr. ELAACHAK Lotfi**
**Étudiant(e) :** AATAR KARIMA

## Contenu du dépôt
| Fichier | Description |
|---|---|
| `Lab3_DeepLearning_NLP_Arabe.ipynb` | Notebook complet exécuté (Google Colab, GPU) |
| `dataset_arabic_scores.csv` | Dataset `text, score` (score de pertinence de 0 à 10) |
| `results_part1.csv` | Métriques des 4 modèles sur le jeu de test |

## Partie 1 – Score de pertinence de textes arabes

### 1. Collecte des données
- Sources : API de Wikipédia arabe et `requests` + `BeautifulSoup` (fonction `scrape_url` pour d'autres sites).
- Sujet : **الذكاء الاصطناعي** (intelligence artificielle), avec des pages proches (apprentissage automatique, vision par ordinateur, science des données…) et éloignées (sport, cuisine, histoire…) pour obtenir des scores variés.
- Découpage en paragraphes de 40 à 90 mots, suppression des doublons, filtrage des textes non arabes.
- Dix pages sur vingt ont échoué (réponse non JSON, probablement limitation de requêtes). Résultat final : **774 textes**.

### 2. Score de pertinence
Similarité cosinus TF-IDF (n-grammes de caractères) entre chaque texte et une requête de mots-clés du sujet, ramenée sur 0 à 10 (pas de 0,5).
Moyenne ≈ 3,4 ; minimum 0 ; maximum 10.
Ce score est une approximation automatique, pas une annotation humaine.

| Text | Score |
|---|---|
| Texte arabe 1 | 10.0 |
| Texte arabe 2 | 7.5 |
| … | … |

### 3. Prétraitement NLP
- Suppression des diacritiques et du tatweel ; normalisation (أ إ آ → ا, ى → ي, ة → ه) ; suppression des caractères non arabes.
- Tokenisation, suppression des stop words (NLTK), stemming ISRI (lemmatisation `qalsadi` disponible).
- Filtre : au moins 8 tokens par texte (moyenne : 39 tokens).
- Vocabulaire de **1 705 mots** (fréquence ≥ 2), longueur fixe de 64 tokens avec padding.
- Discrétisation du score en 3 classes : faible (< 3,5), moyen (< 6,5), élevé (≥ 6,5), soit 421 / 242 / 111 textes.
- Découpage stratifié : 70 % entraînement, 15 % validation, 15 % test.

### 4. Modèles
RNN, BiRNN, GRU et LSTM en PyTorch (embedding 100, 1 couche), multi-tâche :
- tête de **régression** (score 0 à 10, perte MSE) ;
- tête **modèle de langage** (perte CrossEntropy, coefficient 0,1) pour la perplexité et le BLEU.

Grid search sur `lr` ∈ {1e-3, 3e-3}, `hid` ∈ {64, 128}, `dropout` ∈ {0,3 ; 0,5}, 15 epochs, sélection sur le MAE de validation.

### 5. Résultats (jeu de test)
| Modèle | MAE | RMSE | R² | Accuracy | F1 macro | Perplexité | BLEU | lr | hid | dropout |
|---|---|---|---|---|---|---|---|---|---|---|
| RNN | 1,139 | 1,506 | 0,556 | 0,684 | 0,596 | 581,4 | 0,020 | 0,003 | 128 | 0,3 |
| BiRNN | 1,143 | 1,606 | 0,495 | 0,684 | 0,555 | 425,6 | 0,035 | 0,003 | 64 | 0,3 |
| GRU | 1,055 | 1,407 | 0,613 | 0,709 | 0,638 | 463,9 | 0,021 | 0,003 | 64 | 0,3 |
| **LSTM** | **1,007** | **1,376** | **0,629** | **0,726** | **0,679** | 471,6 | 0,020 | 0,003 | 128 | 0,5 |

### 6. Analyse
- **LSTM et GRU** surpassent le RNN simple sur toutes les métriques de régression et de classification : leurs portes limitent la disparition du gradient. Le **LSTM** est le meilleur (MAE 1,007 ; R² 0,63 ; F1 0,68).
- Le **BiRNN** n'améliore pas la prédiction du score (RNN simple sans portes), mais obtient la meilleure perplexité et le meilleur BLEU, car il exploite le contexte gauche et droit. Cette comparaison n'est pas strictement équivalente : il prédit un mot central, les autres le mot suivant.
- Les valeurs de **BLEU** sont très faibles pour tous les modèles (≈ 0,02 à 0,035) ; il sert ici d'indicateur relatif.
- **Limites** : petit corpus déséquilibré, score automatique, un seul découpage et une seule graine. Les écarts entre modèles restent indicatifs.

## Partie 2 – Génération de texte avec GPT-2
- Modèle : `aubmindlab/aragpt2-base` (135 M de paramètres) via 🤗 `transformers` (successeur de `pytorch-transformers`). GPT-2 original étant anglais, une version arabe a été choisie.
- Dataset de fine-tuning : 128 textes arabes pertinents (score ≥ 6), soit 81 blocs de 128 tokens.
- Entraînement : 3 epochs, AdamW, `lr = 5e-5`. Perte : 7,66 → 5,16 ; perplexité : 2 115 → 174.
- Génération : `top_k=50`, `top_p=0.95`, `temperature=0.8`, `repetition_penalty=1.2`, `no_repeat_ngram_size=3`.

**Exemple (prompt : « الذكاء الاصطناعي هو »)** :
> الذكاء الاصطناعي هو نموذجًا من نماذج الذكاء الصناعي التي تشكل خوارزمية معالجة البيانات في مجالات التعلم العميق أو ما يسمى بنماذج البيانات الضخمة …

**Observation** : le texte est fluide et dans le bon domaine, mais contient parfois des affirmations inventées (acronymes, dates). Un corpus plus grand et plus d'epochs seraient nécessaires pour un usage réel.

## Synthèse personnelle
Ce lab m'a permis de parcourir toute la chaîne d'un projet NLP en arabe, de la collecte des données à la génération de texte.

- **Données** : la qualité des données et du prétraitement compte autant que l'architecture. L'arabe demande une normalisation spécifique, et le stemmer ISRI, très agressif, réduit le vocabulaire (1 705 mots) mais rend les mots peu lisibles.
- **Modèles** : les architectures à portes (LSTM, GRU) sont nettement plus robustes que le RNN simple ; le contexte bidirectionnel aide la modélisation du langage (perplexité, BLEU) mais pas la prédiction du score avec un RNN simple.
- **Métriques** : il faut les interpréter avec prudence (BLEU très faible, perplexité non strictement comparable entre modèles unidirectionnels et bidirectionnel).
- **GPT-2** : le fine-tuning d'un modèle pré-entraîné donne un texte fluide avec peu de données, mais sans garantie de véracité.

## Exécution
1. Ouvrir `Lab3_DeepLearning_NLP_Arabe.ipynb` dans Google Colab (Runtime → GPU).
2. *Run all* : le notebook génère `dataset_arabic_scores.csv`, `results_part1.csv` et le modèle `gpt2-finetuned/`.
