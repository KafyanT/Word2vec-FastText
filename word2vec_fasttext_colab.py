# Colab script — запускать в Google Colab, не как обычный Python-скрипт.
# pip install -q pyarrow polars gensim

import gc

import numpy as np
import polars as pl
from google.colab import drive
from gensim.models import FastText, Word2Vec
from sklearn.linear_model import LogisticRegression

drive.mount('/content/drive')

DRIVE     = '/content/drive/MyDrive'
SEED      = 42
N_FOLDS   = 5
VEC_SIZE  = 100
WINDOW    = 5
MIN_COUNT = 2
EPOCHS    = 5
TARGET    = 'item_contact'

CORPUS_FILE = '/tmp/w2v_corpus.txt'


# scan_parquet читает только нужные колонки без загрузки item_description
train_cols = ['query_id', 'item_id', 'query_text', 'item_title', TARGET]
test_cols  = ['query_id', 'item_id', 'query_text', 'item_title']

train = pl.scan_parquet(f'{DRIVE}/train-dset.parquet').select(train_cols).collect()
test  = pl.scan_parquet(f'{DRIVE}/test-dset-small.parquet').select(test_cols).collect()

print(f'train: {train.shape},  positive rate: {train[TARGET].mean():.4f}')
print(f'test:  {test.shape}')


def make_text(df: pl.DataFrame) -> pl.Series:
    return df['query_text'].fill_null('') + ' ' + df['item_title'].fill_null('')


# Корпус: train + test тексты. W2V/FT не используют target → утечки нет.
all_texts = pl.concat([make_text(train), make_text(test)])
with open(CORPUS_FILE, 'w', encoding='utf-8') as f:
    for text in all_texts:
        f.write(' '.join(text.lower().split()) + '\n')
print(f'Корпус записан: {len(all_texts):,} текстов → {CORPUS_FILE}')
del all_texts; gc.collect()


print('\nОбучаю Word2Vec...')
w2v = Word2Vec(
    corpus_file=CORPUS_FILE,
    vector_size=VEC_SIZE, window=WINDOW, min_count=MIN_COUNT,
    workers=1, epochs=EPOCHS, seed=SEED,
)
print(f'Word2Vec: словарь {len(w2v.wv):,} слов')

print('\nОбучаю FastText...')
ft = FastText(
    corpus_file=CORPUS_FILE,
    vector_size=VEC_SIZE, window=WINDOW, min_count=MIN_COUNT,
    workers=1, epochs=EPOCHS, seed=SEED,
)
print(f'FastText: словарь {len(ft.wv):,} слов')


def embed(texts: pl.Series, model, size: int = VEC_SIZE) -> np.ndarray:
    """Mean pooling. OOV: W2V пропускает, FastText инферирует через символьные n-граммы.

    Для FastText `token in model.wv` возвращает False для OOV — поэтому guard убран:
    gensim FastText не бросает KeyError для OOV, а возвращает n-gram вектор.
    """
    is_ft = isinstance(model, FastText)
    result = np.zeros((len(texts), size), dtype=np.float32)
    for i, text in enumerate(texts):
        tokens = text.lower().split()
        if is_ft:
            vecs = [model.wv[t] for t in tokens]
        else:
            vecs = [model.wv[t] for t in tokens if t in model.wv]
        if vecs:
            result[i] = np.mean(vecs, axis=0)
    return result


def compute_ndcg(df: pl.DataFrame, pred_col: str = 'pred',
                 label_col: str = TARGET, k: int = 10) -> float:
    """Средний NDCG@k по запросам с хотя бы одним позитивом.

    Реализация соответствует ndcg_at_k из основного ноутбука:
    один tie-вектор rng.random(df.height) для всего df до группировки.
    """
    tie = np.random.default_rng(SEED).random(df.height)
    df  = df.with_columns(pl.Series('_tie', tie))
    scores = []
    for _, grp in df.group_by('query_id'):
        labels = grp[label_col].to_numpy()
        if labels.sum() == 0:
            continue
        preds = grp[pred_col].to_numpy()
        ties  = grp['_tie'].to_numpy()
        idx   = np.lexsort((ties, -preds))[:k]
        gains = labels[idx].astype(float)
        disc  = np.log2(np.arange(2, len(gains) + 2))
        dcg   = (gains / disc).sum()
        ideal = np.sort(labels)[::-1][:k].astype(float)
        idcg  = (ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()
        if idcg > 0:
            scores.append(dcg / idcg)
    assert scores, 'нет запросов с позитивами в переданной выборке'
    return float(np.mean(scores))


# Fold assignment — то же что в основном ноутбуке:
# только запросы с хотя бы одним позитивом, тот же SEED
pos_query_ids = (train
    .group_by('query_id')
    .agg(pl.col(TARGET).sum().alias('n_pos'))
    .filter(pl.col('n_pos') > 0)
    .select('query_id')
    .sort('query_id'))

unique_q = pos_query_ids['query_id'].to_numpy()
fold_arr = np.random.default_rng(SEED).integers(0, N_FOLDS, len(unique_q))

fold_df = pl.DataFrame({'query_id': unique_q,
                        'fold': fold_arr.astype(np.int8)})
train = train.with_row_index('_row').join(fold_df, on='query_id', how='left')
# Запросы без позитивов получают fold=null → всегда в train, никогда в val


def run_cv(model, model_name: str):
    """5-фолдовый CV с LogReg на mean-pooled эмбеддингах.

    Эмбеддинги вычисляются один раз для всего train, затем слайсятся по фолдам
    (numpy view, без копирования) — пик памяти: один массив 7.8M×100×4 байт (~3.1 ГБ).
    """
    print(f'  Вычисляю эмбеддинги train ({train.height:,} строк)...')
    X_all = embed(make_text(train), model)
    rows  = train['_row'].to_numpy()

    preds_arr = np.zeros(train.height, dtype=np.float64)
    fold_scores = []

    for fold in range(N_FOLDS):
        tr_mask  = (train['fold'].is_null() | (train['fold'] != fold)).to_numpy()
        val_mask = (train['fold'] == fold).to_numpy()

        X_tr, y_tr = X_all[tr_mask],  train[TARGET].to_numpy()[tr_mask]
        X_val       = X_all[val_mask]

        lr = LogisticRegression(C=1.0, max_iter=500, solver='saga', random_state=SEED)
        lr.fit(X_tr, y_tr)
        assert lr.classes_[1] == 1, f'classes_={lr.classes_}'

        val_preds = lr.predict_proba(X_val)[:, 1]
        preds_arr[rows[val_mask]] = val_preds

        val_df = train.filter(pl.col('fold') == fold).with_columns(pl.Series('pred', val_preds))
        score  = compute_ndcg(val_df)
        fold_scores.append(score)
        print(f'  Fold {fold}: NDCG@10 = {score:.4f}')

    del X_all; gc.collect()

    # OOF = compute_ndcg на полном train (не среднее фолдов)
    train_pred = train.with_columns(pl.Series('pred', preds_arr))
    oof = compute_ndcg(train_pred)
    print(f'\n{model_name} OOF NDCG@10 = {oof:.4f}  '
          f'(mean folds = {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f})')
    return oof, fold_scores


print('\n=== Word2Vec + LogReg ===')
w2v_oof, w2v_folds = run_cv(w2v, 'Word2Vec')

print('\n=== FastText + LogReg ===')
ft_oof, ft_folds = run_cv(ft, 'FastText')


# Сохранение моделей в Drive
w2v.save(f'{DRIVE}/word2vec_ad_ranking.model')
ft.save(f'{DRIVE}/fasttext_ad_ranking.model')
print('\nМодели сохранены в Google Drive:')
print(f'  {DRIVE}/word2vec_ad_ranking.model')
print(f'  {DRIVE}/fasttext_ad_ranking.model')


def make_submit(model, slug: str):
    X_full = embed(make_text(train), model)
    X_test = embed(make_text(test),  model)

    lr = LogisticRegression(C=1.0, max_iter=500, solver='saga', random_state=SEED)
    lr.fit(X_full, train[TARGET].to_numpy())
    assert lr.classes_[1] == 1

    scores = lr.predict_proba(X_test)[:, 1]
    del X_full, X_test; gc.collect()

    solution = (test
        .select(['query_id', 'item_id'])
        .with_columns(pl.Series('score', scores))
        .sort(['query_id', 'score'], descending=[False, True])
        .select(['query_id', 'item_id'])
    )

    assert solution.height == test.height, 'часть строк test потеряна в solution'
    assert solution.is_duplicated().sum() == 0, 'дублирующиеся пары в solution'

    out = f'{DRIVE}/solution_{slug}_logreg.csv'
    solution.write_csv(out)
    print(f'Сабмит {slug}: {out}  ({solution.height:,} строк)')
    return solution


sol_w2v = make_submit(w2v, 'word2vec')
sol_ft  = make_submit(ft,  'fasttext')
