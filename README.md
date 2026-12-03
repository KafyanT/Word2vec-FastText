# Отчёт: Word2Vec + FastText + Logistic Regression

Код: [`word2vec_fasttext_colab.py`](word2vec_fasttext_colab.py).

## Задача

Ранжирование объявлений внутри поискового запроса (`query_id`) по вероятности контакта с продавцом (`item_contact`). Метрика — NDCG@10, усреднённая по запросам с хотя бы одним положительным примером.

## Метод

Два текстовых baseline на основе dense-эмбеддингов:

**Признак:** `query_text + " " + item_title`, токенизация `text.lower().split()`.

**Обучение моделей:** Word2Vec и FastText обучаются на корпусе из всех текстов train + test (`~8M` документов). Обучение на полном корпусе стандартно для эмбеддинг-моделей — target не используется, утечки нет.

**Параметры:**

| Параметр | Значение |
|----------|---------|
| `vector_size` | 100 |
| `window` | 5 |
| `min_count` | 2 |
| `epochs` | 5 |
| `seed` | 42 |

**Эмбеддинг документа:** mean pooling векторов токенов. OOV: Word2Vec пропускает токены, FastText инферирует через символьные n-граммы — преимущество для редких слов и опечаток.

**Классификатор:** Logistic Regression (`saga`, `C=1.0`, `max_iter=500`), обучается на dense-матрице эмбеддингов.

**Ранжирование:** объявления внутри запроса сортируются по убыванию `predict_proba[:, 1]`.

## Валидация

5-фолдовый CV по `query_id`: запросы **с хотя бы одним позитивом** случайно распределяются по фолдам (`np.random.default_rng(42).integers(0, 5, n_pos_queries)`), все строки запроса попадают в один фолд — утечки таргета нет. Фолды назначены так же, как в основном ноутбуке и в TF-IDF эксперименте.

## Результаты

> Числа получены запуском `word2vec_fasttext_colab.py` в Google Colab.

### Word2Vec + LogReg

| Фолд | NDCG@10 |
|------|---------|
| 0 | — |
| 1 | — |
| 2 | — |
| 3 | — |
| 4 | — |
| **OOF** | **—** |

### FastText + LogReg

| Фолд | NDCG@10 |
|------|---------|
| 0 | — |
| 1 | — |
| 2 | — |
| 3 | — |
| 4 | — |
| **OOF** | **—** |

## Сравнение методов

Все модели на одних и тех же фолдах (OOF, 5 фолдов):

| Модель | OOF NDCG@10 |
|--------|------------|
| TF-IDF + LogReg | 0.4524 |
| **Word2Vec + LogReg** | **—** |
| **FastText + LogReg** | **—** |
| LightGBM lambdarank, все признаки | 0.5244 |

## Сохранённые модели

После запуска скрипта в Google Drive появятся:

- `word2vec_ad_ranking.model` — Word2Vec (gensim)
- `fasttext_ad_ranking.model` — FastText (gensim)

Загрузка для дальнейшего использования:

```python
from gensim.models import Word2Vec, FastText
w2v = Word2Vec.load(f'{DRIVE}/word2vec_ad_ranking.model')
ft  = FastText.load(f'{DRIVE}/fasttext_ad_ranking.model')
```

## Выводы

*(Заполнить после запуска.)*

**Возможные улучшения:**
- Увеличить `vector_size` до 200–300.
- Увеличить `epochs` до 10–20.
- Использовать предобученные русскоязычные эмбеддинги (RusVectōrēs, ruBERT).
- Добавить TF-IDF-взвешивание при mean pooling.
- Объединить TF-IDF и W2V/FT признаки через `scipy.sparse.hstack`.
