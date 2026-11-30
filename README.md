# Lab 3 – Deep Learning : Sequence Models & Transformers (NLP arabe)

**Master MBD – FST Tanger – Pr. ELAACHAK Lotfi**
**Étudiant(e) :** AATAR KARIMA

## Contenu du dépôt
| Fichier | Description |
|---|---|
| `Lab3_DeepLearning_NLP_Arabe.ipynb` | Notebook complet (Colab / Kaggle) |
| `dataset_arabic_scores.csv` | Dataset `Text, Score` (0–10) généré par le notebook |
| `results_part1.csv` | Métriques des 4 modèles |

## Partie 1 – Classification / score de pertinence
1. **Collecte** : API Wikipédia arabe + `requests`/`BeautifulSoup` (sujet : *الذكاء الاصطناعي*), découpage en paragraphes de 40–90 mots.
2. **Score** : similarité cosinus TF-IDF avec une requête de mots-clés, mise à l'échelle sur 0–10.
3. **Prétraitement** : suppression des diacritiques/tatweel, normalisation (أ إ آ → ا, ى → ي, ة → ه), tokenisation, stop words (NLTK), stemming (ISRI) ou lemmatisation (qalsadi), vocabulaire, padding, discrétisation du score en 3 classes.
4. **Modèles** : RNN, BiRNN, GRU, LSTM (PyTorch), grid search sur `lr`, `hid`, `dropout`.
5. **Évaluation** : MAE, RMSE, R², Accuracy, F1, perplexité, BLEU.

### Résultats
_Coller ici le tableau `results_part1.csv` et les graphiques._

| Modèle | MAE | RMSE | R² | Accuracy | F1 | Perplexité | BLEU |
|---|---|---|---|---|---|---|---|
| RNN | | | | | | | |
| BiRNN | | | | | | | |
| GRU | | | | | | | |
| LSTM | | | | | | | |

**Analyse :** _…_

## Partie 2 – GPT-2
- Modèle : `aubmindlab/aragpt2-base` (🤗 `transformers`), fine-tuné sur les textes pertinents (3 epochs, lr 5e-5, blocs de 128 tokens).
- Génération : `top_k=50`, `top_p=0.95`, `temperature=0.8`.

**Exemples générés :**
> _prompt → texte généré_

## Synthèse personnelle
_Ce que j'ai appris durant ce lab…_

## Exécution
Ouvrir le notebook dans Google Colab (GPU) → *Run all*.
