"""Pooled BB tests for the 'Clean significance with b-binom' notebook section.

Definitions are also inserted directly into dpsi_cleaned.ipynb so that section
is self-contained. Source: test_bb_dpsi in dpsi_distributions.ipynb (cell 24).
The regression variant is an exploratory dispersion-covariate model, not an
estimator of biological replicate variation from already pooled counts.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln, betaln, digamma, polygamma, expit, logit
from scipy.optimize import minimize_scalar, minimize
from statsmodels.stats.multitest import multipletests

# Векторизованный MLE среднего PSI; перенесён из исходной pooled BB-функции.
def _pbb_ll(k, n, eta, rho):
    c = (1 - rho) / rho
    p = expit(eta)
    a, b = p * c, (1 - p) * c
    return (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
            + betaln(k + a, n - k + b) - betaln(a, b))

def _pbb_start_eta(k, n):
    p = np.clip(k.sum(axis=-1) / n.sum(axis=-1), 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))

def _pbb_fit_eta(k, n, eta0, rho, max_iter=100, tol=1e-8):
    c = (1 - rho) / rho
    eta = np.clip(np.array(eta0, dtype=float, copy=True), -25, 25)
    ll = _pbb_ll(k, n, eta[..., None], rho).sum(axis=-1)

    for _ in range(max_iter):
        p = expit(eta)[..., None]
        a, b = p * c, (1 - p) * c
        G = (polygamma(0, k + a) - polygamma(0, n - k + b)
             - polygamma(0, a) + polygamma(0, b))
        grad = (p * (1 - p) * c * G).sum(axis=-1)
        Gp = c * (polygamma(1, k + a) + polygamma(1, n - k + b)
                  - polygamma(1, a) - polygamma(1, b))
        hess = (p * (1 - p) * c
                * ((1 - 2 * p) * G + p * (1 - p) * Gp)).sum(axis=-1)

        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(hess < 0, -grad / hess, grad)
        step = np.clip(np.nan_to_num(step, nan=0.0, posinf=2.0, neginf=-2.0), -2, 2)

        eta_new = np.clip(eta + step, -25, 25)
        ll_new = _pbb_ll(k, n, eta_new[..., None], rho).sum(axis=-1)
        ok = ll_new >= ll - 1e-12

        for _ in range(12):
            if ok.all():
                break
            step = np.where(ok, step, step * 0.5)
            eta_new = np.clip(eta + step, -25, 25)
            ll_new = _pbb_ll(k, n, eta_new[..., None], rho).sum(axis=-1)
            ok = ll_new >= ll - 1e-12

        moved = ok & (np.abs(eta_new - eta) > tol)
        eta = np.where(ok, eta_new, eta)
        ll = np.where(ok, ll_new, ll)
        if not moved.any():
            break

    return eta


def _pbb_fit_ll(k, n, rho):
    """Профильный LL и MLE среднего PSI: один параметр p на строку."""
    rho = np.broadcast_to(np.asarray(rho, float), (len(k),))
    rr = rho[:, None]  # broadcasting только по наблюдениям, не по событиям
    eta = _pbb_fit_eta(k, n, _pbb_start_eta(k, n), rr)
    ll = _pbb_ll(k, n, eta[:, None], rr).sum(axis=1)
    return ll, expit(eta)


def _pbb_constant_rho(k, n, logit_bounds):
    """Одна rho на сравнение: profile MLE под H0 с отдельным p каждого события."""
    def objective(z):
        return -_pbb_fit_ll(k, n, expit(z))[0].sum()
    fit = minimize_scalar(objective, bounds=logit_bounds, method='bounded',
                          options={'xatol': 1e-3})
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError('Не сошлась оценка общей rho.')
    return float(expit(fit.x))


def _pbb_lrt(k, n, rho):
    """Одна и та же rho в H0/H1. Под H1 по одному pooled наблюдению на условие."""
    ll0, p0 = _pbb_fit_ll(k, n, rho)
    ll1, p1 = _pbb_fit_ll(k[:, :1], n[:, :1], rho)
    ll2, p2 = _pbb_fit_ll(k[:, 1:], n[:, 1:], rho)
    lr = 2*(ll1 + ll2 - ll0)
    if not np.isfinite(lr).all() or (lr < -1e-5).any():
        raise RuntimeError('Некорректный LRT: проверьте оптимизацию средних PSI.')
    lr = np.maximum(lr, 0)
    return lr, stats.chi2.sf(lr, 1), p0, p1, p2


def _pbb_regression_rho(k, n, initial_rho, logit_bounds):
    """Дисперсионная регрессия по покрытию; profile likelihood H0 по ВСЕМ событиям.

    x = стандартизованный log гармонического pooled покрытия двух условий.
    rho_i = lo + (hi-lo)*expit(b0+b1*x_i). Такой link сохраняет 0<rho<1.
    p_i под H0 оценивается отдельно для каждого события, а не регрессируется.
    Не подгоняем OLS к p-value, |dpsi| или индивидуальной 'известной rho'.
    Реальные эффекты могут входить в оценку шума: этот вариант не является
    исправлением отбора p>0.5 и не восстанавливает межрепликовую вариабельность.
    """
    coverage = 2/(1/n[:, 0] + 1/n[:, 1])
    logcoverage = np.log(coverage)
    center, scale = float(logcoverage.mean()), float(logcoverage.std())
    if scale < 1e-10 or len(k) < 20:
        warnings.warn('Для slope rho недостаточно вариации покрытия/событий; используется общая rho.')
        return np.full(len(k), initial_rho), {'reg_intercept': np.nan,
            'reg_slope': 0., 'reg_logcov_center': center, 'reg_logcov_scale': scale,
            'reg_fallback': True}
    X = np.column_stack([np.ones(len(k)), (logcoverage-center)/scale])
    lo, hi = expit(logit_bounds[0]), expit(logit_bounds[1])
    z0 = logit(np.clip((initial_rho-lo)/(hi-lo), 1e-6, 1-1e-6))

    def objective(beta):
        s = expit(X @ beta)
        rho = lo+(hi-lo)*s
        ll, p = _pbb_fit_ll(k, n, rho)
        c = (1-rho)/rho
        a, b = (p*c)[:, None], ((1-p)*c)[:, None]
        # dLL/dc при фиксированном MLE p; envelope theorem для profile LL.
        score_c = (p[:, None]*(digamma(k+a)-digamma(a))
                   + (1-p)[:, None]*(digamma(n-k+b)-digamma(b))
                   - digamma(n+c[:, None])+digamma(c[:, None])).sum(axis=1)
        dc_dlinear = -(hi-lo)*s*(1-s)/rho**2
        gradient = -(X.T @ (score_c*dc_dlinear))/len(k)
        return -ll.mean(), gradient

    fit = minimize(objective, np.array([z0, 0.]), jac=True, method='L-BFGS-B',
                   bounds=[(-20, 20), (-5, 5)],
                   options={'maxiter': 100, 'ftol': 1e-9, 'gtol': 1e-5})
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f'Регрессия rho не сошлась: {fit.message}')
    if abs(fit.x[1]) > 4.99:
        warnings.warn('Slope регрессии rho достиг границы ±5; интерпретировать осторожно.')
    rho = lo+(hi-lo)*expit(X @ fit.x)
    return rho, {'reg_intercept': float(fit.x[0]), 'reg_slope': float(fit.x[1]),
        'reg_logcov_center': center, 'reg_logcov_scale': scale, 'reg_fallback': False}


# Бета-биномиальная модель для pooled числителей k и знаменателей n.
# 1) Скрытая доля Q ~ Beta(a, b); условно K | Q ~ Binomial(n, Q).
# 2) Параметризуем Beta средним p и дополнительной дисперсией rho:
#       c = a+b = (1-rho)/rho; a = p*c; b = (1-p)*c.
#    Тогда E[Q]=p, Var(Q)=rho*p*(1-p),
#    Var(K)=n*p*(1-p)*(1+(n-1)*rho).
#    a/b НЕ равны num+0.5 и denom-num+0.5: это не Beta posterior биномиальной доли.
# 3) Для заданной rho p находится максимизацией BB likelihood. Под H0 у события
#    один p на оба условия, под H1 — разные p1/p2. Это fitted p, а не обязательно k/n.
#    Выводимый эффект отдельно: dpsi = k2/n2 - k1/n1, без псевдосчётов.
# 4) two_pass: общая rho MLE под H0 -> предварительные p -> новая общая rho
#    по p>0.5, если событий >=min_null_events -> LRT всех событий и BH.
#    Это прежний исследовательский метод; большой p не доказывает нулевой эффект.
# 5) regression: вместо второго прохода — profile BB-регрессия rho от покрытия
#    по всем тестируемым событиям. Она не измеряет потерянную при пулировании
#    дисперсию реплик и не гарантирует лучшую калибровку.
# 6) Всё считается РАЗДЕЛЬНО для каждого comparison (рак / RSF-сравнение).
#    Фильтры: denom>=min_denom в обоих условиях; полностью нулевые/единичные
#    события не тестируются. BH только по tested=True, остальные padj=NaN.
#    Порог эффекта влияет лишь на significant, не на семью BH.
# 7) Дробные счёты: gamma/beta-функции вычисляются, но точной дискретной
#    вероятностной моделью такой likelihood уже не является. Флаг разрешает
#    приближение, а не исправляет его. Неопределённость rho в chi2_1 не учтена.
def test_pooled_bb_dpsi(
    prepared, rho_method='two_pass', min_denom=20., alpha=.05,
    dpsi_cutoff=0., min_null_events=1000, null_p_threshold=.5,
    allow_fractional_counts=False, logit_rho_bounds=(-10., logit(.95)),
):
    """Вернуть (results, diagnostics) для стандартизованной pooled таблицы.

    Требуются event_id, comparison, num_1, denom_1, num_2, denom_2.
    Дубли не суммируются: вход уже pooled. Формулы/ограничения описаны выше.
    Границы rho и min_null_events по умолчанию соответствуют test_bb_dpsi
    из dpsi_distributions, а не другой версии test_dpsi из scripts.
    """
    required = ['comparison', 'event_id', 'num_1', 'denom_1', 'num_2', 'denom_2']
    missing = set(required)-set(prepared.columns)
    if missing:
        raise ValueError(f'Отсутствуют колонки: {sorted(missing)}')
    if rho_method not in {'two_pass', 'regression'}:
        raise ValueError("rho_method: 'two_pass' или 'regression'.")
    if not 0 < alpha < 1 or min_denom <= 0 or dpsi_cutoff < 0 or min_null_events < 2:
        raise ValueError('Некорректные пороги.')
    if not 0 < null_p_threshold < 1 or not logit_rho_bounds[0] < logit_rho_bounds[1]:
        raise ValueError('Некорректный порог p или границы logit-rho.')
    d = prepared.copy().reset_index(drop=True)
    if d[['comparison', 'event_id']].isna().any().any() or d.duplicated(['comparison', 'event_id']).any():
        raise ValueError('Нужна одна pooled строка на event_id/comparison без пустых идентификаторов.')
    cols = ['num_1', 'denom_1', 'num_2', 'denom_2']
    v = d[cols].to_numpy(float)
    if not np.isfinite(v).all() or (v < 0).any() or (v[:, 0] > v[:, 1]).any() or (v[:, 2] > v[:, 3]).any():
        raise ValueError('Требуются конечные 0<=num<=denom; очистите пропуски только в счётах.')
    if not np.allclose(v, np.round(v), atol=1e-8, rtol=0):
        if not allow_fractional_counts:
            raise ValueError('Дробные счёты: задайте allow_fractional_counts=True для приближения.')
        warnings.warn('Дробные pooled счёты: p/padj исследовательские, калибровка не гарантирована.')
    for col in ['p', 'padj', 'significant']:
        if col in d:
            d = d.rename(columns={col: col+'_previous'})
    d['psi_1'] = np.divide(v[:, 0], v[:, 1], out=np.full(len(d), np.nan), where=v[:, 1]>0)
    d['psi_2'] = np.divide(v[:, 2], v[:, 3], out=np.full(len(d), np.nan), where=v[:, 3]>0)
    d['dpsi'] = d.psi_2-d.psi_1
    covered = (d.denom_1>=min_denom) & (d.denom_2>=min_denom)
    informative = ~(((d.num_1==0)&(d.num_2==0))
                    | ((d.num_1==d.denom_1)&(d.num_2==d.denom_2)))
    d['tested'] = covered & informative
    d['filter_status'] = np.where(~covered, 'low_coverage', np.where(~informative, 'uninformative', 'tested'))
    for col in ['lr', 'p', 'padj', 'rho', 'rho_initial', 'p_initial',
                'psi_h0', 'psi_fit_1', 'psi_fit_2', 'beta_a_h0', 'beta_b_h0',
                'beta_a_1', 'beta_b_1', 'beta_a_2', 'beta_b_2']:
        d[col] = np.nan
    d['significant'] = False
    d['rho_method'] = rho_method
    rows = []
    for comparison, g in d.groupby('comparison', sort=False):
        idx = g.index[g.tested]
        report = {'comparison': comparison, 'events': len(g), 'tested': len(idx),
                  'low_coverage': int((g.filter_status=='low_coverage').sum()),
                  'uninformative': int((g.filter_status=='uninformative').sum()),
                  'significant': 0, 'rho_method': rho_method,
                  'rho_initial': np.nan, 'rho_min': np.nan, 'rho_median': np.nan,
                  'rho_max': np.nan, 'second_pass_used': False, 'null_events': 0}
        if len(idx)<2:
            d.loc[idx, 'tested'] = False
            d.loc[idx, 'filter_status'] = 'insufficient_events_for_rho'
            report['tested'] = 0
            rows.append(report)
            continue
        k = d.loc[idx, ['num_1', 'num_2']].to_numpy(float)
        n = d.loc[idx, ['denom_1', 'denom_2']].to_numpy(float)
        initial = _pbb_constant_rho(k, n, logit_rho_bounds)
        p_initial = _pbb_lrt(k, n, initial)[1]
        null = p_initial > null_p_threshold
        report.update(rho_initial=initial, null_events=int(null.sum()))
        if rho_method=='two_pass':
            rho = initial
            if null.sum()>=min_null_events:
                rho = _pbb_constant_rho(k[null], n[null], logit_rho_bounds)
                report['second_pass_used'] = True
            rho = np.full(len(idx), rho)
        else:
            rho, regression = _pbb_regression_rho(k, n, initial, logit_rho_bounds)
            report.update(regression)
        lr, p, p0, p1, p2 = _pbb_lrt(k, n, rho)
        for col, values in {'lr': lr, 'p': p, 'rho': rho, 'rho_initial': initial,
                            'p_initial': p_initial, 'psi_h0': p0,
                            'psi_fit_1': p1, 'psi_fit_2': p2}.items():
            d.loc[idx, col] = values
        concentration = (1-rho)/rho
        d.loc[idx, 'beta_a_h0'] = p0*concentration
        d.loc[idx, 'beta_b_h0'] = (1-p0)*concentration
        for suffix, pp in [('1', p1), ('2', p2)]:
            d.loc[idx, 'beta_a_'+suffix] = pp*concentration
            d.loc[idx, 'beta_b_'+suffix] = (1-pp)*concentration
        d.loc[idx, 'padj'] = multipletests(p, method='fdr_bh')[1]
        d.loc[idx, 'significant'] = (d.loc[idx, 'padj']<alpha) & (d.loc[idx, 'dpsi'].abs()>dpsi_cutoff)
        report.update(significant=int(d.loc[idx, 'significant'].sum()),
                      rho_min=float(rho.min()), rho_median=float(np.median(rho)), rho_max=float(rho.max()))
        rows.append(report)
    return d, pd.DataFrame(rows)


def _pbb_unique_counts(d):
    """Не складывать повторно уже pooled счёты из размноженных аннотациями строк."""
    cols = ['event_id', 'comparison', 'num_1', 'denom_1', 'num_2', 'denom_2']
    d = d.drop_duplicates(cols).copy()
    if d.duplicated(['event_id', 'comparison']).any():
        raise ValueError('Разные pooled счёты одного event_id/comparison: проверьте дубли, не суммируйте их автоматически.')
    return d.reset_index(drop=True)


# TCGA уже pooled: одна строка на событие/рак, четыре столбца счётов.
# Норма = условие 1, опухоль = условие 2; dpsi=опухоль-норма.
# Не группируем только по event_id: иначе смешались бы разные раки.
# Не суммируем строки повторно. Из annotation-merge допускаются только
# точные повторы тех же счётов, которые удаляются, а не складываются.
# Мета не нужна; cohort/experiment уже задаёт рак.
def prepare_tcga_pooled(tcga_dpsi):
    """Подготовить исходную pooled TCGA таблицу, НЕ patient-level таблицу."""
    group = 'cohort' if 'cohort' in tcga_dpsi else 'experiment'
    required = ['event_id', group, 'normal_num', 'normal_denom', 'tumor_num', 'tumor_denom']
    if not set(required)<=set(tcga_dpsi.columns):
        raise ValueError(f'TCGA: нужны колонки {required}.')
    if 'clinical_case_id' in tcga_dpsi:
        raise ValueError('Patient-level вход: сначала отдельно суммируйте пары по event_id/cohort.')
    d = tcga_dpsi[required].rename(columns={'normal_num': 'num_1', 'normal_denom': 'denom_1',
                                          'tumor_num': 'num_2', 'tumor_denom': 'denom_2'}).copy()
    d['cohort'] = d[group].astype('string').str.replace(r'^TCGA-', '', regex=True)
    d['comparison'] = d.cohort
    d['condition_1'], d['condition_2'] = 'normal', 'tumor'
    return _pbb_unique_counts(d)


# RSF в исходной таблице wide: event_id и столбцы siLUC1_num/denom,
# siLUC1_chx_num/denom, siQKI_num/denom и т.д. Это УЖЕ суммы реплик.
# Из каждой пары префиксов собираем длинную таблицу с num_1/denom_1,
# num_2/denom_2. Контроль=1, эксперимент=2; направление всегда exp-control.
# 13 сравнений: CHX в LUC1, 6 KD без CHX и 6 KD с CHX.
# Никаких усреднений PSI и повторного суммирования готовых pooled счётов.
# Мета не нужна: условие определяется именами столбцов.
def prepare_rsf_pooled(rsf_dpsi, comparisons=None):
    """Подготовить wide TCGA/kd_dpsi/rsf_dpsi.tsv; не файл готовых p/padj."""
    if comparisons is None:
        kd = ['siQKI', 'siPTBP1', 'siILF2', 'siSRSF3', 'siRBFOX2', 'siHNRNPU']
        comparisons = [('siLUC1_chx', 'siLUC1')]+[(x, 'siLUC1') for x in kd]+[(x+'_chx', 'siLUC1_chx') for x in kd]
    parts = []
    for experiment, control in comparisons:
        src = [control+'_num', control+'_denom', experiment+'_num', experiment+'_denom']
        if not {'event_id', *src}<=set(rsf_dpsi.columns):
            raise ValueError(f'RSF: нужны event_id и {src}; используйте исходную wide таблицу, не rsfrbp_results*.')
        d = rsf_dpsi[['event_id', *src]].rename(columns=dict(zip(src, ['num_1', 'denom_1', 'num_2', 'denom_2']))).copy()
        d['comparison'] = experiment+'_vs_'+control
        d['condition_1'], d['condition_2'] = control, experiment
        d['rbp_kd'] = experiment.removesuffix('_chx').removeprefix('si')
        d['is_chx'] = experiment.endswith('_chx')
        parts.append(d)
    if not parts:
        raise ValueError('Нет сравнений RSF.')
    return _pbb_unique_counts(pd.concat(parts, ignore_index=True))


# Пулирование TCGA ещё на один уровень: сумма счётов по ракам, одна строка
# на event_id. Сначала проверяем уникальность event_id/рак, чтобы annotation-
# merge не задвоил покрытие. Разные счёты одного event_id/рака — ошибка.
# Затем складываем num/denom, logFC берём медианой по ракам, аннотации — first.
# Это pooled ΔPSI всех раков, а не медиана ΔPSI и не cancer-specific тест.
def prepare_tcga_across_cohorts(tcga_dpsi):
    """Подготовить одну общую BB-семью по pooled TCGA с аннотациями и median logFC."""
    cohort = 'cohort' if 'cohort' in tcga_dpsi else 'experiment'
    counts = ['tumor_num', 'tumor_denom', 'normal_num', 'normal_denom']
    required = ['event_id', cohort, 'logFC', *counts]
    if not set(required)<=set(tcga_dpsi.columns):
        raise ValueError(f'Для общего TCGA пула нужны {required}.')
    if 'clinical_case_id' in tcga_dpsi:
        raise ValueError('Ожидаются уже pooled строки событие–рак, не patient-level таблица.')
    d = tcga_dpsi.copy()
    keys = ['event_id', cohort]
    if d[keys].isna().any().any():
        raise ValueError('Пустые event_id или названия рака.')
    unique_counts = d[[*keys, *counts]].drop_duplicates()
    if unique_counts.duplicated(keys).any():
        raise ValueError('Конфликтующие pooled счёты одного event_id/рака: устраните дубли перед общим пулированием.')
    v = unique_counts[counts].to_numpy(float)
    if (not np.isfinite(v).all() or (v<0).any()
            or (v[:, 0]>v[:, 1]).any() or (v[:, 2]>v[:, 3]).any()):
        raise ValueError('Требуются конечные 0<=num<=denom в обоих условиях.')
    annotation_cols = [c for c in ['gene_id', 'event_type', 'event_compl', 'src',
                                  'src_simple', 'gene_class'] if c in d]
    # Каждый рак даёт одно значение logFC; точные повторы аннотации не меняют вес.
    unique_meta = d[[*keys, 'logFC', *annotation_cols]].drop_duplicates()
    by_cohort = unique_meta.groupby(keys, as_index=False, observed=True).agg(
        {'logFC': 'median', **{c: 'first' for c in annotation_cols}})
    per_cohort = unique_counts.merge(by_cohort, on=keys, validate='one_to_one')
    pooled = per_cohort.groupby('event_id', as_index=False, observed=True).agg(
        {**{c: 'sum' for c in counts}, 'logFC': 'median',
         **{c: 'first' for c in annotation_cols}, cohort: 'nunique'})
    pooled = pooled.rename(columns={cohort: 'n_cohorts'})
    pooled['comparison'] = 'TCGA_all_cohorts'
    pooled['condition_1'], pooled['condition_2'] = 'normal', 'tumor'
    for source, target in [('normal_num', 'num_1'), ('normal_denom', 'denom_1'),
                            ('tumor_num', 'num_2'), ('tumor_denom', 'denom_2')]:
        pooled[target] = pooled[source]
    # denom уже общий счёт, включающий num. Поэтому НЕ прибавляем num ещё раз.
    n1, n2 = pooled.normal_denom.to_numpy(float), pooled.tumor_denom.to_numpy(float)
    pooled['normal_psi'] = np.divide(pooled.normal_num, n1, out=np.full(len(pooled), np.nan), where=n1>0)
    pooled['tumor_psi'] = np.divide(pooled.tumor_num, n2, out=np.full(len(pooled), np.nan), where=n2>0)
    pooled['dpsi'] = pooled.tumor_psi-pooled.normal_psi
    pooled['det'] = pooled.tumor_num*pooled.normal_denom-pooled.tumor_denom*pooled.normal_num
    pooled['exp'] = pooled.tumor_denom*pooled.normal_denom
    return pooled
