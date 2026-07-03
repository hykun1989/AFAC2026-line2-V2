"""Test the full Qwen experiment agent loop."""
import sys, json, math, time
from collections import Counter
import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from afac2026.experiment_agent import (
    diagnose, design_experiment, generate_report,
    ExperimentLog, DiagnosisResult, BudgetController,
)
from afac2026.recommendation import (
    _build_models, _build_item_feature_bridge, _build_feature_bridge_index,
    _item_feature_index, _score_user, _sparsify_validation, _split_seq,
)

# Load data
train = pd.read_csv('data/A推荐/train.csv')
test = pd.read_csv('data/A推荐/test.csv')
item = pd.read_csv('data/A推荐/item.csv')
user = pd.read_csv('data/A推荐/user.csv')

seed = 2026
rng = np.random.default_rng(seed)
valid_mask = np.zeros(len(train), dtype=bool)
valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
inner = train.loc[~valid_mask].reset_index(drop=True)
valid = train.loc[valid_mask].reset_index(drop=True)
sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on='uid', how='left')

models = _build_models(inner, user)
bridge_data = _build_item_feature_bridge(inner, item)
models['feature_bridge'] = _build_feature_bridge_index(item, bridge_data['feature_value_to_target'])
models['item_lookup'] = bridge_data['item_lookup']
models['item_cols'] = bridge_data['item_cols']

top_items = [iid for iid, _ in models['popularity'].most_common()]
all_items = item['iid'].tolist()
seen = set(top_items)
top_items.extend([iid for iid in all_items if iid not in seen])
item_index = _item_feature_index(item)
target_items = models['target_items']

def ndcg(pred, target_iid):
    try:
        return 1.0 / math.log2(pred.index(target_iid) + 2)
    except ValueError:
        return 0.0

def evaluate_config(weights_dict):
    """Evaluate a config (supports both simple and cold/history format)."""
    scores = []
    for row in sparse_valid.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        w = weights_dict['cold'] if (not raw and 'cold' in weights_dict) else (
            weights_dict['history'] if 'history' in weights_dict else weights_dict
        )
        pred = _score_user(row, models, item, item_index, top_items, 10, w)
        scores.append(ndcg(pred, row.target_iid))
    return float(np.mean(scores))

# Current best config
best_config = {
    'weights': {
        'last': 2.0, 'seq': 1.0, 'count': 0.7, 'seen_self': 16.0,
        'user': 0.25, 'user_pair': 0.1, 'user_group': 0.15,
        'item_feature': 0.02, 'pop': 0.4, 'signature': 2.0, 'diffusion': 0.0,
        'item_feature_bridge': 0.0, 'bucket_pop': 0.0,
    }
}

baseline_score = evaluate_config(best_config['weights'])
print(f'Baseline score: {baseline_score:.4f}')

# Run 3 rounds of Qwen-guided experiments
history = []
budget = BudgetController(max_daily=10, max_total=30)

for round_id in range(1, 4):
    print(f'\n=== Round {round_id} ===')

    # 1. Create experiment log from previous round
    log = ExperimentLog(
        round=round_id,
        task='recommendation',
        config=best_config,
        local_scores={'sparse_history_validation_ndcg_at_10': baseline_score},
        runtime_seconds=95.0,
        errors=[],
    )

    # 2. Diagnose
    data_stats = {
        'cold_start_pct': 0.351, 'test_avg_seq_len': 12.3, 'test_median_seq_len': 3,
        'train_avg_seq_len': 103.7, 'target_items': 235, 'catalog': 2156,
    }
    diag = diagnose(log, data_stats)
    print(f'  Diagnosis: {diag.diagnosis[:100]}')
    print(f'  Suggested: {diag.suggested_features}')

    # 3. Design
    design = design_experiment(diag, 'recommendation')
    print(f'  Design: {design.rationale[:100]}')

    # 4. Build config from Qwen's suggestions
    c = design.config
    new_weights = {
        'last': c.get('last_weight', best_config['weights']['last']),
        'seq': c.get('seq_weight', best_config['weights']['seq']),
        'count': c.get('count_weight', best_config['weights']['count']),
        'seen_self': c.get('seen_self_weight', best_config['weights']['seen_self']),
        'user': c.get('user_weight', best_config['weights']['user']),
        'user_pair': c.get('user_pair_weight', best_config['weights'].get('user_pair', 0.1)),
        'user_group': c.get('user_group_weight', best_config['weights']['user_group']),
        'item_feature': c.get('item_feature_weight', best_config['weights']['item_feature']),
        'pop': c.get('pop_weight', best_config['weights']['pop']),
        'signature': c.get('signature_weight', best_config['weights']['signature']),
        'diffusion': c.get('diffusion_weight', best_config['weights'].get('diffusion', 0.0)),
        'item_feature_bridge': 0.0,
        'bucket_pop': 0.0,
    }

    print(f'  New weights: last={new_weights["last"]:.1f} seq={new_weights["seq"]:.1f} '
          f'pop={new_weights["pop"]:.2f} user={new_weights["user"]:.2f} '
          f'feat={new_weights["item_feature"]:.2f} diff={new_weights["diffusion"]:.1f}')

    # 5. Evaluate
    score = evaluate_config(new_weights)
    print(f'  Score: {score:.4f} (delta: {score - baseline_score:+.4f})')

    # 6. Record
    history.append({
        'round': round_id, 'config': new_weights, 'score': score,
        'diagnosis': diag.diagnosis, 'rationale': design.rationale,
    })

    if score > baseline_score:
        best_config['weights'] = new_weights
        baseline_score = score
        print(f'  => NEW BEST!')
        budget.record_submission(new_weights, score, None)
    else:
        print(f'  => no improvement')

# Final summary
print(f'\n=== Summary ===')
print(f'Best score: {baseline_score:.4f}')
for h in history:
    delta = h['score'] - 0.4763
    print(f'  Round {h["round"]}: {h["score"]:.4f} ({delta:+.4f})')
    print(f'    Config: last={h["config"]["last"]:.1f} seq={h["config"]["seq"]:.1f} '
          f'pop={h["config"]["pop"]:.2f} feat={h["config"]["item_feature"]:.2f} '
          f'diff={h["config"]["diffusion"]:.1f}')

print('\nDone!')
