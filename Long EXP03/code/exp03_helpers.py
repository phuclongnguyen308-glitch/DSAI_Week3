"""Helper cho EXP03 (Explainable AI) - Handover của Phú cho Long.
Nguyên tắc: dùng đúng pipeline, split, seed và hyperparameter của Protocol v1. KHÔNG chạy lại tìm hyperparameter,
KHÔNG dùng Test để chọn gì. Test chỉ dùng để giải thích/đánh giá mô hình đã khóa.

Dùng:
    from exp03_helpers import *
    sc = get_scenarios(seed=42, model='DT')      # dict 4 kịch bản: Original, A, B1, B2
    sc['Original']['est'], sc['Original']['eval_sets']['full']['X'] ...
"""
import json, os
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SEEDS = [42, 123, 2024, 2025, 2026]
TARGET_RAW, TARGET, CUTOFF = 'Reached.on.Time_Y.N', 'Late_Delivery', 3136
SELECTED_MODEL = 'DT'   # mô hình chính theo Protocol v1 (xem Model_Selection_Record.md); RF chỉ là bổ sung có ghi rõ
CAT = ['Warehouse_block', 'Mode_of_Shipment', 'Product_importance', 'Gender']
FS = {'FS1': ['Warehouse_block', 'Mode_of_Shipment', 'Customer_care_calls', 'Customer_rating', 'Cost_of_the_Product',
              'Prior_purchases', 'Product_importance', 'Gender', 'Discount_offered', 'Weight_in_gms']}
FS['FS2'] = [f for f in FS['FS1'] if f not in ('Customer_care_calls', 'Customer_rating')]
FS['FS3'] = [f for f in FS['FS2'] if f not in ('Prior_purchases', 'Gender')]
FS['FS2_A'] = [f for f in FS['FS2'] if f not in ('Discount_offered', 'Weight_in_gms')]
assert [len(FS[k]) for k in ('FS1', 'FS2', 'FS3', 'FS2_A')] == [10, 8, 6, 6]

_BP = None
def _best_params_table():
    global _BP
    if _BP is None:
        _BP = pd.read_csv(os.path.join(ROOT, 'reference', 'best_params_all_configs.csv'))
    return _BP

def load_data(seed):
    """Trả về (train, test) đúng split của Protocol v1. Có cột ID chỉ để lọc dòng, KHÔNG đưa vào mô hình."""
    df = pd.read_csv(os.path.join(ROOT, 'data', 'Train.csv')).rename(columns={TARGET_RAW: TARGET})
    sp = pd.read_csv(os.path.join(ROOT, 'splits', f'split_seed_{seed}.csv'))
    tr = df[df.ID.isin(sp[sp.set == 'train'].ID)].reset_index(drop=True)
    te = df[df.ID.isin(sp[sp.set == 'test'].ID)].reset_index(drop=True)
    assert len(tr) == 8799 and len(te) == 2200 and set(tr.ID).isdisjoint(te.ID)
    return tr, te

def _prep(features, scale):
    cat = [f for f in features if f in CAT]; num = [f for f in features if f not in CAT]
    steps = [('imp', SimpleImputer(strategy='median'))] + ([('sc', StandardScaler())] if scale else [])
    return ColumnTransformer([('num', Pipeline(steps), num),
                              ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                                                ('ohe', OneHotEncoder(handle_unknown='ignore'))]), cat)])

def make_pipe(model, features, seed):
    clf = {'LR': LogisticRegression(max_iter=2000, random_state=seed), 'DT': DecisionTreeClassifier(random_state=seed),
           'RF': RandomForestClassifier(random_state=seed, n_jobs=1)}[model]
    return Pipeline([('prep', _prep(features, model == 'LR')), ('clf', clf)])

def get_params(model, fs, sub, seed):
    t = _best_params_table()
    r = t[(t.model == model) & (t.fs == fs) & (t.train_subset == sub) & (t.seed == seed)]
    assert len(r) == 1, f'không tìm thấy params cho {model}|{fs}|{sub}|{seed}'
    return json.loads(r.iloc[0].best_params)

def fit_config(model, fs, sub, seed, use_saved=True):
    """Trả về pipeline đã huấn luyện cho cấu hình (model, fs, sub) và seed.
    sub = 'full' (toàn bộ Train) hoặc 'B' (chỉ Train có ID >= 3136).
    Seed 42: nạp file joblib đã lưu. Seed khác: huấn luyện lại với đúng hyperparameter đã chọn từ CV (không search lại);
    kết quả tái lập đúng (đã kiểm tra bằng verify_reproduction())."""
    path = os.path.join(ROOT, 'models', f'{model}_{fs}_{sub}_seed{seed}.joblib')
    if use_saved and os.path.exists(path):
        return joblib.load(path)
    tr, _ = load_data(seed)
    trn = tr if sub == 'full' else tr[tr.ID >= CUTOFF].reset_index(drop=True)
    pipe = make_pipe(model, FS[fs], seed)
    pipe.set_params(**{'clf__' + k: v for k, v in get_params(model, fs, sub, seed).items()})
    return pipe.fit(trn[FS[fs]], trn[TARGET])

def feature_names(pipe):
    """Tên đặc trưng sau tiền xử lý (cột one-hot dạng 'cat__Warehouse_block_A')."""
    return list(pipe.named_steps['prep'].get_feature_names_out())

def _scope(df, fs, post_only):
    d = df[df.ID >= CUTOFF].reset_index(drop=True) if post_only else df.reset_index(drop=True)
    return dict(X=d[FS[fs]], y=d[TARGET].values, ID=d.ID.values, pos_rate=float(d[TARGET].mean()), n=len(d))

def get_scenarios(seed=42, model=SELECTED_MODEL):
    """4 kịch bản theo yêu cầu của Thầy. Mỗi kịch bản: est (pipeline đã fit), train (dữ liệu nền cho SHAP, chỉ Train),
    eval_sets (Test; 'full' = toàn bộ Test, 'post' = Test ID >= 3136).
      Original: FS2, huấn luyện toàn bộ Train      -> đánh giá cả 'full' và 'post'
      A       : FS2_A (bỏ Discount, Weight), toàn bộ Train -> đánh giá cả 'full' và 'post'
      B1      : MÔ HÌNH Original, chỉ đánh giá 'post'      (không cần fit thêm)
      B2      : FS2, huấn luyện chỉ Train ID >= 3136, đánh giá 'post'
    So sánh B1 và B2 trên CÙNG Test 'post' (yêu cầu của Thầy)."""
    tr, te = load_data(seed)
    tr_post = tr[tr.ID >= CUTOFF].reset_index(drop=True)
    orig = fit_config(model, 'FS2', 'full', seed)
    A = fit_config(model, 'FS2_A', 'full', seed)
    B2 = fit_config(model, 'FS2', 'B', seed)
    return {
        'Original': dict(est=orig, fs='FS2', train=_scope(tr, 'FS2', False),
                         eval_sets={'full': _scope(te, 'FS2', False), 'post': _scope(te, 'FS2', True)}),
        'A':        dict(est=A, fs='FS2_A', train=_scope(tr, 'FS2_A', False),
                         eval_sets={'full': _scope(te, 'FS2_A', False), 'post': _scope(te, 'FS2_A', True)}),
        'B1':       dict(est=orig, fs='FS2', train=_scope(tr, 'FS2', False),
                         eval_sets={'post': _scope(te, 'FS2', True)}),
        'B2':       dict(est=B2, fs='FS2', train=_scope(tr_post, 'FS2', False),
                         eval_sets={'post': _scope(te, 'FS2', True)}),
    }

def verify_reproduction(model='DT', seeds=SEEDS, tol=1e-9):
    """Kiểm tra mô hình tái lập đúng: so sánh xác suất dự đoán với reference/all_test_predictions.csv.gz."""
    ref = pd.read_csv(os.path.join(ROOT, 'reference', 'all_test_predictions.csv.gz'))
    out = []
    for s in seeds:
        _, te = load_data(s)
        for fs, sub in (('FS2', 'full'), ('FS2_A', 'full'), ('FS2', 'B')):
            est = fit_config(model, fs, sub, s)
            r = ref[(ref.seed == s) & (ref.config == f'{model}|{fs}|{sub}')].set_index('ID')
            d = te[te.ID.isin(r.index)].reset_index(drop=True)
            p = est.predict_proba(d[FS[fs]])[:, 1]
            diff = float(np.max(np.abs(p - r.loc[d.ID, 'proba_late'].values)))
            out.append(dict(seed=s, config=f'{model}|{fs}|{sub}', n=len(d), max_abs_diff=diff, ok=diff <= tol))
    return pd.DataFrame(out)
