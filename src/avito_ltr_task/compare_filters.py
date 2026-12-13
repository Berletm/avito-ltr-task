from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from avito_ltr_task.validation import grouped_split
from avito_ltr_task.metrics import ndcg_per_search
from avito_ltr_task.semantic import load_scores
from avito_ltr_task.predict_c2 import BASE_FEATURES, add_query_features, read_c1

source = Path('auxillaries/train.csv.gz')
types = dict(search_id='string', item_id='string', day='int8', target='int8')
with pd.read_csv(source, usecols=[*types,*BASE_FEATURES], dtype=types, chunksize=100000) as reader:
    valid = grouped_split(pd.concat(reader,ignore_index=True))['validation']
valid = valid.loc[valid.groupby('search_id').target.transform('max')>0]
frame = add_query_features(valid).join(pd.concat(read_c1(source,valid.index)))
score = pd.Series(load_scores(source)[frame.index],index=frame.index)
groups = score.groupby(frame.search_id,sort=False)
frame['semantic_similarity'] = score
frame['semantic_rank'] = groups.rank(ascending=False)
frame['semantic_percentile'] = groups.rank(pct=True)
frame['semantic_from_max'] = score - groups.transform('max')
frame['semantic_from_mean'] = score - groups.transform('mean')
scores = {}
for name in ['c2','c2_positive','c2_informative']:
    model = CatBoostRanker().load_model(f'.cache/{name}.cbm')
    scores[name] = ndcg_per_search(frame,model.predict(frame[model.feature_names_]))
table = pd.DataFrame(scores)
print(len(table),table.mean())
table.to_csv('.cache/per_search.csv')
rng = np.random.default_rng(42)
for a,b in [('c2_informative','c2_positive'),('c2_informative','c2'),('c2_positive','c2')]:
    delta = (table[a]-table[b]).to_numpy()
    boot = np.concatenate([rng.choice(delta,(100,len(delta))).mean(axis=1) for _ in range(200)])
    p = (1 + (np.abs(boot-delta.mean())>=abs(delta.mean())).sum())/(len(boot)+1)
    print(a,b,delta.mean(),np.quantile(boot,[.025,.975]),p)
