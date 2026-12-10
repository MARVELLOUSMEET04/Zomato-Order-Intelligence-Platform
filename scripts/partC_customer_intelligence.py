"""Reproduce Part C from the repository root."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
FEATURES = ['monthly_orders', 'avg_order_value_inr', 'promo_share', 'late_night_share']
ANOMALY_FEATURES = ['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load']


def table(frame, digits=6):
    return frame.to_markdown(index=False, floatfmt=f'.{digits}f')


def dunn_index(distances, labels):
    same = labels[:, None] == labels[None, :]
    return distances[~same].min() / distances[same].max()


class Recommender:
    def __init__(self, ratings, restaurant_ids):
        self.global_mean = ratings.rating.mean()
        self.means = ratings.groupby('user_id').rating.mean()
        self.items = np.array(sorted(restaurant_ids))
        self.item_index = {item: i for i, item in enumerate(self.items)}
        self.rated = {u: dict(zip(g.restaurant_id, g.rating)) for u, g in ratings.groupby('user_id')}
        centered = ratings.copy()
        centered['centered'] = centered.rating - centered.user_id.map(self.means)
        matrix = centered.pivot(index='user_id', columns='restaurant_id', values='centered').reindex(columns=self.items).fillna(0)
        self.similarity = cosine_similarity(matrix.to_numpy().T)

    def predict(self, user, item):
        if user not in self.rated:
            return self.global_mean
        mean = self.means.loc[user]
        candidates = [(self.similarity[self.item_index[item], self.item_index[j]], j, rating)
                      for j, rating in self.rated[user].items() if j != item]
        neighbors = sorted((v for v in candidates if v[0] > 0), key=lambda v: (-v[0], v[1]))[:10]
        if not neighbors:
            return mean
        return mean + sum(sim * (rating - mean) for sim, _, rating in neighbors) / sum(abs(sim) for sim, _, _ in neighbors)

    def recommend(self, user, count=5):
        known = self.rated.get(user, {})
        scores = [(int(i), float(self.predict(user, i))) for i in self.items if i not in known]
        return sorted(scores, key=lambda v: (-round(v[1], 6), v[0]))[:count]


def metrics(name, flags, truth):
    p, r, f, _ = precision_recall_fscore_support(truth, flags, average='binary', zero_division=0)
    return {'Method': name, 'Flagged': int(flags.sum()), 'True positives': int((flags & truth).sum()),
            'Precision': p, 'Recall': r, 'F1': f}


def main():
    customers = pd.read_csv(DATA / 'customers.csv')
    x = StandardScaler().fit_transform(customers[FEATURES])
    distances = squareform(pdist(x))
    models = {k: KMeans(n_clusters=k, n_init=10, random_state=42).fit(x) for k in range(2, 8)}
    scores = pd.DataFrame([{'K': k, 'Within-cluster sum of squares': m.inertia_, 'Dunn index': dunn_index(distances, m.labels_)} for k, m in models.items()])
    model = models[3]
    profiles = customers.assign(segment=model.labels_).groupby('segment')[FEATURES].mean()
    sizes = pd.Series(model.labels_).value_counts().sort_index()
    # Names follow the observed profiles, not the arbitrary K-Means label numbers.
    high_promo = profiles.promo_share.idxmax()
    night = profiles.late_night_share.idxmax()
    low = next(i for i in profiles.index if i not in (high_promo, night))
    names = {high_promo: ('Frequent promotion seekers', 'Offer a targeted loyalty reward after a repeat order.'),
             night: ('High-value late-night diners', 'Offer a late-night bundle with participating restaurants.'),
             low: ('Occasional value diners', 'Send a modest second-order incentive to encourage another order.')}
    profiles.insert(0, 'Size', sizes)
    profiles.insert(0, 'Name', [names[i][0] for i in profiles.index])
    profiles['Action'] = [names[i][1] for i in profiles.index]
    profiles = profiles.reset_index().rename(columns={'segment': 'Segment'})
    pca = PCA().fit(x)
    variances = pca.explained_variance_ratio_
    assert abs(variances.sum() - 1) < 1e-6
    coordinates = pca.transform(model.cluster_centers_)[:, :2]
    pcs = pd.DataFrame({'Component': np.arange(1, 5), 'Explained variance ratio': variances})
    centroids = pd.DataFrame({'Segment': np.arange(3), 'PC1': coordinates[:, 0], 'PC2': coordinates[:, 1]})

    orders = pd.concat([pd.read_csv(DATA / 'train.csv'), pd.read_csv(DATA / 'test.csv')], ignore_index=True)
    assert orders.order_id.is_unique
    inputs = orders[ANOMALY_FEATURES].fillna(orders[ANOMALY_FEATURES].median())
    values = inputs.order_value_inr
    z = (values - values.mean()).abs() / values.std(ddof=0) > 3
    q1, q3 = values.quantile([.25, .75]); iqr = q3 - q1
    iqr_flags = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
    forests = {c: IsolationForest(contamination=c, random_state=42).fit_predict(inputs) == -1 for c in (.005, .01, .02)}
    truth_ids = set(pd.read_csv(DATA / 'anomaly_truth.csv').order_id)
    truth = orders.order_id.isin(truth_ids).to_numpy()
    part_a_skew = pd.read_csv(DATA / 'train_imputed.csv').order_value_inr.skew()
    anomaly = pd.DataFrame([metrics('Absolute z > 3', z.to_numpy(), truth), metrics('1.5 x IQR', iqr_flags.to_numpy(), truth), metrics('Isolation Forest (0.01)', forests[.01], truth)])
    sensitivity = pd.DataFrame([metrics(f'{c:.3f}', flags, truth) for c, flags in forests.items()]).rename(columns={'Method': 'Contamination'})

    ratings = pd.read_csv(DATA / 'interactions.csv')
    assert not ratings.duplicated(['user_id', 'restaurant_id']).any()
    users, items = ratings.user_id.unique(), ratings.restaurant_id.unique()
    sparsity = 1 - len(ratings) / (len(users) * len(items))
    train, test = train_test_split(ratings, test_size=.2, random_state=42)
    rec = Recommender(train, items)
    predictions = np.array([rec.predict(row.user_id, row.restaurant_id) for row in test.itertuples()])
    baseline = mean_squared_error(test.rating, np.full(len(test), rec.global_mean)) ** .5
    rmse = mean_squared_error(test.rating, predictions) ** .5
    full = Recommender(ratings, items)
    recommendations = []
    for user in (1, 2, 3):
        ranked = full.recommend(user)
        assert len(ranked) == 5 and not (set(i for i, _ in ranked) & set(full.rated[user]))
        assert ranked == sorted(ranked, key=lambda v: (-round(v[1], 6), v[0]))
        recommendations += [{'User': user, 'Rank': rank, 'Restaurant': item, 'Predicted rating': score} for rank, (item, score) in enumerate(ranked, 1)]
    assert rmse < baseline
    # Explicitly test both fallback paths and a similarity tie at the neighbour cutoff.
    assert rec.predict(-1, int(items[0])) == rec.global_mean
    probe = Recommender(pd.DataFrame([(1, i, 1 if i == 11 else 3) for i in range(1, 12)] + [(2, 12, 3)], columns=['user_id', 'restaurant_id', 'rating']), range(1, 13))
    probe.similarity[probe.item_index[12], :] = 1
    assert np.isclose(probe.predict(1, 12), probe.means.loc[1] + sum(probe.rated[1][i] - probe.means.loc[1] for i in range(1, 11)) / 10)
    probe.similarity[probe.item_index[12], :] = 0
    assert probe.predict(1, 12) == probe.means.loc[1]
    probe.predict = lambda user, item: 4.0000004 if item == 2 else 4.0
    assert [item for item, _ in probe.recommend(999, 3)] == [1, 2, 3]

    text = f'''# Part C - Customer intelligence

## Customer segmentation

StandardScaler fitted to all {len(customers):,} customers; Euclidean K-Means uses 10 initialisations and seed 42. Dunn is the minimum point-to-point distance across clusters divided by the maximum point-to-point distance within any cluster, on standardized features.

{table(scores)}

Choose K=3: the largest reduction after K=2 is to K=3 ({scores.loc[0, 'Within-cluster sum of squares'] - scores.loc[1, 'Within-cluster sum of squares']:.2f}); later reductions are much smaller. Dunn also peaks at K=3 ({scores.loc[1, 'Dunn index']:.6f}), supporting the elbow and more separated groups.

{table(profiles, 3)}

PCA is fitted to the same standardized features. The first {np.searchsorted(np.cumsum(variances), .95) + 1} components retain at least 95% of variance.

{table(pcs, 9)}

Centroids are the chosen standardized K-Means centers transformed by PCA:

{table(centroids)}

PCA captures linear variance, so it can miss nonlinear customer structure. The first two coordinates omit the remaining variance and can conceal separation present in other components.

## Anomaly detection

The {len(orders):,} clean Part A train and test orders are combined; missing numeric inputs are filled with medians calculated on the combined orders. The z-score uses the population standard deviation; the IQR fences are {q1 - 1.5 * iqr:.2f} and {q3 + 1.5 * iqr:.2f} INR. Truth IDs are used only for scoring; {truth.sum()} of {len(truth_ids)} truth IDs occur in the cleaned orders.

{table(anomaly)}

Isolation Forest uses the five specified numeric features and seed 42. Contamination changes the decision threshold.

{table(sensitivity)}

Recommend the z-score rule for this labeled dataset: it flags {int(anomaly.loc[0, 'Flagged'])} orders with precision {anomaly.loc[0, 'Precision']:.3f}, recall {anomaly.loc[0, 'Recall']:.3f}, and F1 {anomaly.loc[0, 'F1']:.3f}, exceeding the other methods. Z-scores can fail on strongly skewed values, and many extremes can inflate the mean and standard deviation, masking anomalies. Part A's imputed training basket-value skewness is {part_a_skew:.6f}, so strong skew is present, but the perfect recall here does not demonstrate masking. Monitor performance on future labeled orders as the distribution changes.

## Restaurant recommendations

The {len(users):,} by {len(items):,} user-restaurant matrix has {len(ratings):,} observed ratings and sparsity {sparsity:.6%}. A random 20% rating holdout (seed 42) leaves {len(train):,} training and {len(test):,} test ratings. User means and cosine similarities of user-mean-centered restaurant columns (unrated entries set to zero) are fitted on training ratings only.

| Predictor | Held-out RMSE |
|:--|--:|
| Global training mean | {baseline:.6f} |
| Item-based | {rmse:.6f} |

The item-based method has lower RMSE on this split. At {sparsity:.2%} sparsity, few shared ratings support each similarity, limiting its reliability despite the improvement.

For a target restaurant, take at most 10 positively similar restaurants the user rated, ordering equal similarities by smaller restaurant ID. Add their similarity-weighted centered ratings divided by the sum of absolute similarities to the user's training mean; use that mean with no positive neighbor and the global training mean for a user with no training ratings. No rating clipping is applied.

The following lists refit on all ratings, exclude every already-rated restaurant, and sort predicted scores after rounding to six decimals, breaking ties by smaller restaurant ID.

{table(pd.DataFrame(recommendations))}

Recommender assertions passed: exclusion and final ordering for all three lists, smaller-ID neighbor tie-breaking at the ten-neighbor cutoff, rounded-score tie-breaking, and both fallback paths.
'''
    (ROOT / 'reports/partC_customer_intelligence.md').write_text(text, encoding='utf-8')
    print(f'Part C: K=3; anomaly F1 IQR={anomaly.loc[1, "F1"]:.6f}; RMSE baseline={baseline:.6f}, item={rmse:.6f}; recommender assertions passed.')


if __name__ == '__main__':
    main()
