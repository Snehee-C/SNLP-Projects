# SNLP Projects

Assignments from my Speech and Natural Language Processing course at NMIMS (2024). It starts with bag-of-words and spam filters and works up to fine-tuned transformers, semantic search and topic modelling. Each folder is a self-contained notebook (or a few) with its dataset.

| # | What I built | Data |
|---|---|---|
| 1 | Text preprocessing and a spam classifier | [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset/data) |
| 2 | Bag of Words, Word2Vec and Skip-gram embeddings | [IMDB 50k reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews/data) |
| 3a | Sentiment with RNN and LSTM in PyTorch | IMDB |
| 3b | A date parser using regex only, no libraries | `date_parser_testcases.csv` (included) |
| 5 | Fine-tuning a transformer for review classification | IMDB |
| 6a | Question answering with a token-level IoU metric | [SQuAD](https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset) |
| 6b | NER with DeBERTa for PII detection | [Learning Agency Lab PII competition](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/overview) |
| 7a | Matching new support queries to resolved ones (fuzzy search, BoW + TF-IDF, cosine similarity) | included |
| 7b | Matching names across two messy lists | included |
| 8 | Semantic search: bi-encoders trained with cosine similarity, contrastive and multiple-negatives ranking loss, plus a cross-encoder | [Quora Question Pairs](https://www.kaggle.com/competitions/quora-question-pairs/overview) |
| 9 | Topic modelling with LSA, LDA, NMF and BERTopic | [NIPS papers](https://www.kaggle.com/datasets/benhamner/nips-papers/data) |

## Running

Everything is Jupyter notebooks in Python. The usual suspects are needed: `pandas`, `scikit-learn`, `torch`, `transformers`, `sentence-transformers`, `gensim`, `bertopic`. The transformer notebooks are much happier on a GPU (Colab or Kaggle works fine).

Some datasets (SQuAD, Quora, the PII competition) are too big to include, so grab them from the Kaggle links above.

On Windows, enable long paths before cloning (`git config --global core.longpaths true`), since some folder names are long.
