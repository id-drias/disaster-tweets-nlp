# Disaster Tweets – NLP with a fine-tuned transformer

Predicting which tweets are about a real disaster and which only use words like "fire" or "ablaze" in another sense ([Kaggle: Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started)). 7,613 labelled tweets for training, 3,263 to predict. Metric: F1 score.

**Kaggle score: 0.83604** (F1, public leaderboard) with a blend of fine-tuned RoBERTa (70%) and TF-IDF + logistic regression (30%).

## Results

5-fold cross-validation, with the decision threshold tuned on the out-of-fold predictions:

| Model | CV F1 | Threshold |
|---|---|---|
| TF-IDF + logistic regression | 0.7752 | 0.46 |
| RoBERTa (fine-tuned) | 0.8057 | 0.51 |
| **Blend (70% RoBERTa + 30% TF-IDF)** | **0.8069** | **0.43** |

## What the data shows

- 43% of the training tweets are about real disasters.
- Keywords can be very telling or very misleading. Among keywords used in at least 20 tweets: *wreckage*, *debris* and *derailment* are real disasters 100% of the time, while *aftershock* (0%), *body bags* (2%), *ruin* (3%) and *blazing* (3%) almost never are.
- 18 tweets appear several times with contradictory labels (55 rows). They were set to their majority label before training.

## Approach

1. **Exploration** of tweets, keywords and lengths
2. **Label cleaning:** majority vote on contradictory duplicates
3. **Text preparation:** HTML codes decoded, links replaced by "http", keyword added at the start of each tweet
4. **Baseline:** TF-IDF (word 1–2-grams + character 2–5-grams) + logistic regression
5. **RoBERTa-base fine-tuned** with 5-fold cross-validation on a T4 GPU: 3 epochs, learning rate 2e-5 with warmup and linear decay, mixed precision. In each fold, the epoch with the lowest validation loss is kept, and test predictions are averaged over the 5 fold models.
6. **Blend weight and decision threshold** chosen on the out-of-fold predictions

Runtime: about 10 minutes on a Kaggle T4 GPU.

## What I learned

- **Context matters in text.** The pretrained transformer beats TF-IDF by 0.03 F1 (0.7752 → 0.8057), because the same word can signal a disaster or not depending on the sentence.
- **Different models still complement each other:** adding 30% of the TF-IDF model improves the blend slightly (0.8069).
- **F1 depends on the threshold:** the best threshold for the blend is 0.43, not the default 0.50.
- **Fine-tuning on 6,000 tweets is noisy:** the best epoch was 1, 2 or 3 depending on the fold, so selecting the checkpoint on validation loss matters.
- **Data quality comes first:** the training set contains contradictory labels, which also limits how high cross-validation can go.
- **CV and leaderboard differ in level** (0.807 vs 0.836), so CV was used to compare models and choose settings, not to predict the exact leaderboard score.

## Next steps

- Try a model pretrained on tweets (cardiffnlp/twitter-roberta-base) or a larger one (roberta-large)
- Average several random seeds per fold to reduce fine-tuning noise
- Lower learning rate with more epochs and early stopping

## Repository

- `disaster-tweets-nlp.ipynb`: the full notebook with outputs and charts, committed automatically from Kaggle.

## Tools

Python · PyTorch · Hugging Face Transformers · scikit-learn · pandas · Matplotlib · Kaggle Notebooks (GPU)
