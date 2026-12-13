"""Бета-биномиальный тест изменения PSI между двумя условиями по счётам ридов.

Модель: num ~ BetaBinomial(denom, p, rho) отдельно для каждого условия.
H0: p одинаково в обоих условиях; H1: свой p в каждом условии.
LRT ~ chi2_1 асимптотически. rho — общая для всех событий (у одной пары
реплик пер-событийная rho не идентифицируема), оценивается профильным MLE
в два прохода (второй проход — по нулевым событиям, чтобы реальные
изменения не раздували оценку дисперсии).
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln, betaln, polygamma, expit
from scipy.optimize import minimize_scalar
import statsmodels.api as sm

PSEUDO_K = 0.5
PSEUDO_N = 1.0


def _bb_ll(k, n, eta, rho):
    """Поэлементный log-likelihood бета-биномиального распределения.
    k, n: массивы одинаковой формы; eta broadcast к их форме
    (если у eta на одну ось меньше — добавляется последняя)."""
    c = (1.0 - rho) / rho
    eta = np.asarray(eta, dtype=float)
    if eta.ndim < np.asarray(k).ndim:
        eta = eta[..., None]
    p = expit(eta)
    a, b = p * c, (1.0 - p) * c
    return (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
            + betaln(k + a, n - k + b) - betaln(a, b))


def _fit_eta(k, n, eta0, rho, max_iter=100, tol=1e-10):
    """Векторизованный MLE общего eta по наблюдениям последней оси.

    k, n: (..., m); eta0: (...) — один параметр на всё сечение.
    Newton с защитой: при d2 > 0 (не вогнутая область) — градиентный шаг,
    плюс backtracking line search. Возвращает eta формы (...).
    """
    c = (1.0 - rho) / rho
    eta = np.array(eta0, dtype=float, copy=True)
    ll = _bb_ll(k, n, eta[..., None], rho).sum(-1)
    for _ in range(max_iter):
        p = expit(eta)[..., None]
        a = p * c
        b = (1.0 - p) * c
        # d ll / d eta = p(1-p) * c * G,
        # G = psi(k+a) - psi(n-k+b) - psi(a) + psi(b)
        G = (polygamma(0, k + a) - polygamma(0, n - k + b)
             - polygamma(0, a) + polygamma(0, b))
        dll = (p * (1.0 - p) * c * G).sum(-1)
        # dG/dp = c * [psi'(k+a) + psi'(n-k+b) - psi'(a) - psi'(b)]
        Gp = c * (polygamma(1, k + a) + polygamma(1, n - k + b)
                  - polygamma(1, a) - polygamma(1, b))
        d2 = (p * (1.0 - p) * c
              * ((1.0 - 2.0 * p) * G + p * (1.0 - p) * Gp)).sum(-1)
        with np.errstate(divide='ignore', invalid='ignore'):
            delta = np.where(d2 < 0, -dll / d2, dll)  # Newton или градиентный шаг
        delta = np.nan_to_num(delta, nan=0.0, posinf=2.0, neginf=-2.0)
        delta = np.clip(delta, -2.0, 2.0)
        # backtracking line search: ll должен не убывать
        eta_new = eta + delta
        ll_new = _bb_ll(k, n, eta_new[..., None], rho).sum(-1)
        ok = ll_new >= ll - 1e-12
        for _ in range(12):
            if ok.all():
                break
            delta = np.where(ok, delta, delta * 0.5)
            eta_new = eta + delta
            ll_new = _bb_ll(k, n, eta_new[..., None], rho).sum(-1)
            ok = ll_new >= ll - 1e-12
        moved = ok & (np.abs(delta) > tol)
        eta = np.where(ok, eta_new, eta)
        ll = np.where(ok, ll_new, ll)
        if not moved.any():
            break
    return eta


def _start_eta(k, n):
    """Стартовые значения: logit пула-доли с псевдосчётом."""
    p = (k.sum(-1) + PSEUDO_K) / (n.sum(-1) + PSEUDO_N)
    return np.log(p / (1.0 - p))


def _profile_nll_rho_matrix(logit_rho, K, N):
    """Профильный negative log-lik H0 для оценки общей rho (матричная форма)."""
    rho = float(expit(logit_rho))
    eta = _fit_eta(K, N, _start_eta(K, N), rho)
    return -_bb_ll(K, N, eta[:, None], rho).sum()


def estimate_rho_matrix(K, N, null_mask=None):
    """Глобальная rho профильным MLE под H0; K, N — (n_events, m) матрицы.
    null_mask — булева маска событий, по которым оценивать (второй проход)."""
    if null_mask is not None:
        K, N = K[null_mask], N[null_mask]
    opt = minimize_scalar(_profile_nll_rho_matrix, bounds=(-14.0, 0.0),
                          args=(K, N), method='bounded',
                          options={'xatol': 1e-3})
    return float(expit(opt.x))


def estimate_rho(k_no, n_no, k_chx, n_chx, null_mask=None):
    """Глобальная rho для одной пары наблюдений на событие (m=1)."""
    return estimate_rho_matrix(np.stack([k_no, k_chx], axis=1),
                               np.stack([n_no, n_chx], axis=1),
                               null_mask=null_mask)


def test_dpsi_replicates(counts, cond_map, event_col='event_id',
                         sample_col='sample_id', num_col='num',
                         den_col='denom', min_denom=20.0,
                         alpha=0.05, reestimate_rho=True):
    """Бета-биномиальный LRT на репликат-уровне + BH.

    Модель: каждая реплика — бета-биномиальное наблюдение со своим (num, denom);
    p общее для репликов одного условия; rho — общая овердисперсия
    (межрепликовая вариабельность), оценивается глобально в два прохода.
    H0: p одинаково в обоих условиях; H1: свой p в каждом условии.

    counts   : длинный формат (event_col, sample_col, num_col, den_col)
    cond_map : dict sample_id -> 0/1 (0 = контроль, 1 = эксперимент)
    min_denom: минимальная СУММА denom по репликам в каждом условии

    Возвращает (results, rho): dpsi = pooled PSI условия 2 - условия 1.
    При одном образце на условие вырождается в обычный тест (m=1).
    """
    c = counts.copy()
    c['cond'] = c[sample_col].map(cond_map)
    unknown = c.loc[c['cond'].isna(), sample_col].unique()
    if len(unknown):
        raise ValueError(f'образцы без условия в cond_map: {list(unknown)[:5]}')

    K = c.pivot(index=event_col, columns=sample_col, values=num_col)
    N = c.pivot(index=event_col, columns=sample_col, values=den_col)
    cond = K.columns.to_series().map(cond_map).to_numpy()

    # события, представленные во всех образцах
    complete = K.notna().all(axis=1) & N.notna().all(axis=1)
    n_dropped = int((~complete).sum())
    if n_dropped:
        print(f'пропущено событий с неполным набором образцов: {n_dropped}')
    K, N = K[complete], N[complete]

    # фильтр покрытия по сумме репликов в каждом условии
    n1 = N.loc[:, cond == 0].sum(axis=1)
    n2 = N.loc[:, cond == 1].sum(axis=1)
    keep = (n1 >= min_denom) & (n2 >= min_denom)
    K, N = K[keep], N[keep]
    event_index = K.index

    K = K.to_numpy(float) + 0.5     # псевдосчёт против сепарации
    N = N.to_numpy(float) + 1.0
    m1, m2 = int((cond == 0).sum()), int((cond == 1).sum())

    # --- два прохода оценки rho ---
    rho = estimate_rho_matrix(K, N)
    eta0 = _fit_eta(K, N, _start_eta(K, N), rho)
    ll0 = _bb_ll(K, N, eta0[:, None], rho).sum(1)
    # предварительные p для отбора нулевых событий
    e1t = _fit_eta(K[:, cond == 0], N[:, cond == 0], eta0, rho)
    e2t = _fit_eta(K[:, cond == 1], N[:, cond == 1], eta0, rho)
    ll1t = (_bb_ll(K[:, cond == 0], N[:, cond == 0], e1t, rho).sum(1)
            + _bb_ll(K[:, cond == 1], N[:, cond == 1], e2t, rho).sum(1))
    p_tmp = stats.chi2.sf(np.maximum(2 * (ll1t - ll0), 0), 1)
    if reestimate_rho and (p_tmp > 0.5).sum() >= 100:
        rho = estimate_rho_matrix(K, N, null_mask=(p_tmp > 0.5))

    # --- финальный LRT ---
    eta0 = _fit_eta(K, N, _start_eta(K, N), rho)
    ll0 = _bb_ll(K, N, eta0[:, None], rho).sum(1)
    e1 = _fit_eta(K[:, cond == 0], N[:, cond == 0], eta0, rho)
    e2 = _fit_eta(K[:, cond == 1], N[:, cond == 1], eta0, rho)
    ll1 = (_bb_ll(K[:, cond == 0], N[:, cond == 0], e1, rho).sum(1)
           + _bb_ll(K[:, cond == 1], N[:, cond == 1], e2, rho).sum(1))
    lr = np.maximum(2 * (ll1 - ll0), 0)
    p = stats.chi2.sf(lr, 1)

    # эффект: pooled PSI по условиям (без псевдосчёта)
    K_raw, N_raw = K - 0.5, N - 1.0
    psi1 = K_raw[:, cond == 0].sum(1) / N_raw[:, cond == 0].sum(1)
    psi2 = K_raw[:, cond == 1].sum(1) / N_raw[:, cond == 1].sum(1)

    out = pd.DataFrame({
        'psi_1': psi1, 'psi_2': psi2, 'dpsi': psi2 - psi1,
        'lr': lr, 'p': p, 'n_rep_1': m1, 'n_rep_2': m2,
        'denom_1': N_raw[:, cond == 0].sum(1),
        'denom_2': N_raw[:, cond == 1].sum(1),
    }, index=event_index)
    out['padj'] = sm.stats.multipletests(out['p'], method='fdr_bh')[1]
    out['significant'] = out['padj'] < alpha
    return out, rho


def bb_lrt(k_no, n_no, k_chx, n_chx, rho):
    """LRT-тест H0: p_no = p_chx при фиксированной rho.
    Возвращает (lr, p_value, eta_h0, [eta_no, eta_chx])."""
    k0 = np.stack([k_no, k_chx], axis=1)
    n0 = np.stack([n_no, n_chx], axis=1)
    eta0 = _fit_eta(k0, n0, _start_eta(k0, n0), rho)
    ll0 = _bb_ll(k0, n0, eta0[:, None], rho).sum(1)
    e1 = _fit_eta(k_no[:, None], n_no[:, None], eta0, rho)
    e2 = _fit_eta(k_chx[:, None], n_chx[:, None], eta0, rho)
    ll1 = _bb_ll(k_no, n_no, e1, rho) + _bb_ll(k_chx, n_chx, e2, rho)
    lr = np.maximum(2.0 * (ll1 - ll0), 0.0)
    return lr, stats.chi2.sf(lr, 1), eta0, np.stack([e1, e2], axis=1)


def test_dpsi(counts, num_1, den_1, num_2, den_2,
              event_col='event_id', min_denom=20.0, dpsi_cutoff=0.1,
              alpha=0.05, reestimate_rho=True):
    """Бета-биномиальный тест dpsi + поправка BH.

    counts : DataFrame; строки могут быть событие x эксперимент —
             счёты суммируются по event_col (достаточные статистики для p).
    num_1/den_1 : колонки числителя/знаменателя в условии 1 (референс, напр. no_chx)
    num_2/den_2 : то же для условия 2 (напр. chx)
    min_denom   : минимальный denom в каждом условии (после суммирования)
    dpsi_cutoff : порог биологического эффекта для итогового пула
    reestimate_rho : второй проход оценки rho по нулевым событиям (p>0.5)

    Возвращает (results, rho): DataFrame с колонками
    psi_1, psi_2, dpsi, lr, p, padj, significant; индекс — event_col.
    """
    agg = counts.groupby(event_col).agg(
        k1=(num_1, 'sum'), n1=(den_1, 'sum'),
        k2=(num_2, 'sum'), n2=(den_2, 'sum'))
    agg = agg[(agg['n1'] >= min_denom) & (agg['n2'] >= min_denom)]
    agg = agg[~((agg['k1'] == 0) & (agg['k2'] == 0))]

    # псевдосчёт против сепарации (k=0 или k=n): стабилизирует MLE
    k1 = agg['k1'].to_numpy(float) + PSEUDO_K
    n1 = agg['n1'].to_numpy(float) + PSEUDO_N
    k2 = agg['k2'].to_numpy(float) + PSEUDO_K
    n2 = agg['n2'].to_numpy(float) + PSEUDO_N

    # --- проход 1: rho по всем событиям ---
    rho = estimate_rho(k1, n1, k2, n2)
    _, p, _, _ = bb_lrt(k1, n1, k2, n2, rho)

    # --- проход 2: уточнение rho по нулевым событиям ---
    if reestimate_rho and (p > 0.5).sum() >= 100:
        rho2 = estimate_rho(k1, n1, k2, n2, null_mask=(p > 0.5))
        rho_used = rho2
    else:
        rho_used = rho
    lr, p, _, _ = bb_lrt(k1, n1, k2, n2, rho_used)

    out = pd.DataFrame({
        'psi_1': agg['k1'] / agg['n1'],
        'psi_2': agg['k2'] / agg['n2'],
        'dpsi': agg['k2'] / agg['n2'] - agg['k1'] / agg['n1'],
        'lr': lr, 'p': p,
        'denom_1': agg['n1'], 'denom_2': agg['n2'],
    }, index=agg.index)
    out['padj'] = sm.stats.multipletests(out['p'], method='fdr_bh')[1]
    out['significant'] = ((out['padj'] < alpha)
                          & (out['dpsi'].abs() > dpsi_cutoff))
    return out, rho_used
