#!/usr/bin/env python3
"""Reproduce the calculations of 'What Is an Oil Report Worth? A Worked Example'.

This is a finite decision model, not a backtest or a market forecast. All returns,
probabilities, information prices and error rates are constructed inputs.
Requirements: Python >=3.10, numpy, scipy.
Run: python recompute.py --output results.json

In the output, 'demand' is the contraction report. The blocks named v2_extensions,
v3_extensions and v4_extensions group successive additions: sensitivity to the error
rates and early public news; fee ceilings against competing offers; and the bond fund.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, brentq

CAPITAL = 1_000_000.0
# Columns: oil producers outside the affected region; airlines.
# Rows: export shortfall/no contraction, shortfall/contraction,
#       adequate exports/no contraction, adequate exports/contraction.
# Returns are NET of the assumed trading costs. Cash earns zero in this example.
RETURNS = np.array([[.22, -.14], [-.02, -.38], [-.02, .18], [-.26, -.06]])
PRIOR = np.array([.28, .07, .52, .13])
SUPPLY_STATE = np.array([True, True, False, False])
DEMAND_STATE = np.array([False, True, False, True])

@dataclass
class Allocation:
    weights: np.ndarray
    expected_log_growth: float
    gross_certainty_equivalent: float
    expected_gross_return: float
    optimality_gap_bound: float


def check_probability(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.shape != (4,) or np.any(~np.isfinite(p)) or np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError('Expected four non-negative probabilities summing to one.')
    return p


def feasible_vertices(cap: float) -> np.ndarray:
    """Vertices of {0 <= w_i <= cap, w_1 + w_2 <= 1} for 0.5 <= cap <= 1."""
    if not 0.5 <= cap <= 1:
        raise ValueError('This script handles caps between 50% and 100%.')
    if cap == 1:
        return np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    return np.array([[0, 0], [cap, 0], [cap, 1 - cap], [1 - cap, cap], [0, cap]], dtype=float)


def allocate(p: np.ndarray, returns: np.ndarray = RETURNS, cap: float = .6) -> Allocation:
    """Maximise expected log wealth over the same long-only financed portfolios.

    Each risky basket is capped (60% by default); weights sum to at most 100%;
    cash is the remainder. The objective is concave, so the first-order gap
    bound below bounds the shortfall of the computed objective value from the
    optimum. When the posterior gives positive probability to two states with
    linearly independent returns, the objective is strictly concave and the
    optimal weights are unique. This certifies the numerical answer within the
    stated decision model, not its calibration.
    """
    p = check_probability(p)
    r = np.asarray(returns, dtype=float)
    vertices = feasible_vertices(cap)
    if r.shape != (4, 2) or not np.all(np.isfinite(r)):
        raise ValueError('The return matrix must have shape (4, 2).')
    if np.min(1 + vertices @ r.T) <= 0:
        raise ValueError('Every feasible portfolio must have positive terminal wealth.')
    def objective(w):
        return -float(p @ np.log1p(r @ w))
    def gradient(w):
        return -(p / (1 + r @ w)) @ r
    answers = []
    for start in ([.3, .3], *vertices[1:].tolist()):
        result = minimize(objective, start, jac=gradient, method='SLSQP',
                          bounds=[(0, cap)] * 2,
                          constraints=[{'type': 'ineq', 'fun': lambda w: 1 - w.sum(),
                                        'jac': lambda w: -np.ones(2)}],
                          options={'ftol': 2e-15, 'maxiter': 300})
        if result.success:
            answers.append(result)
    if not answers:
        raise RuntimeError('Portfolio optimiser did not converge.')
    result = min(answers, key=lambda x: x.fun)
    w = result.x
    if min(w) < -1e-9 or max(w) > cap + 1e-9 or w.sum() > 1 + 1e-9:
        raise AssertionError('Infeasible allocation.')
    # Concavity: F(v)-F(w) <= grad F(w) dot (v-w). Linear max is at a vertex.
    g = -gradient(w)
    gap = max(0.0, float(np.max((vertices - w) @ g)))
    if gap > 5e-9:
        raise AssertionError(f'Excessive certified log-utility gap: {gap}')
    return Allocation(w, -result.fun, float(np.exp(-result.fun)),
                      float(1 + p @ (r @ w)), gap)


def binary_channel(target: np.ndarray, sensitivity: float, specificity: float) -> np.ndarray:
    """Row-stochastic kernel; columns are warning, no warning."""
    if not (0 <= sensitivity <= 1 and 0 <= specificity <= 1):
        raise ValueError('Sensitivity and specificity must lie in [0,1].')
    yes = np.where(target, sensitivity, 1 - specificity)
    return np.column_stack((yes, 1 - yes))


def combine_independent(k1: np.ndarray, k2: np.ndarray) -> np.ndarray:
    """Combine reports ONLY under conditional independence given the full state."""
    return np.column_stack([k1[:, i] * k2[:, j]
                            for i, j in product(range(k1.shape[1]), range(k2.shape[1]))])


def evaluate_channel(p: np.ndarray, k: np.ndarray, fee: float = 0,
                     capital: float = CAPITAL, cap: float = .6,
                     returns: np.ndarray = RETURNS) -> dict:
    p = check_probability(p)
    k = np.asarray(k, dtype=float)
    if k.ndim != 2 or k.shape[0] != 4 or np.any(k < 0) or not np.allclose(k.sum(1), 1):
        raise ValueError('Channel must be a 4 by m row-stochastic matrix.')
    if not (0 <= fee < capital):
        raise ValueError('Information fee must be funded from positive initial capital.')
    ps = p @ k
    u = 0.0
    outcomes = []
    for s, prob in enumerate(ps):
        if prob <= 1e-15:
            continue
        posterior = p * k[:, s] / prob
        a = allocate(posterior, returns, cap=cap)
        u += prob * a.expected_log_growth
        outcomes.append({'message': s, 'probability': float(prob),
                         'posterior': posterior.tolist(),
                         'shortfall_probability': float(posterior[SUPPLY_STATE].sum()),
                         'contraction_probability': float(posterior[DEMAND_STATE].sum()),
                         'weights_producers_airlines_cash': [*a.weights.tolist(), float(1-a.weights.sum())],
                         'expected_log_growth': a.expected_log_growth,
                         'optimality_gap_bound': a.optimality_gap_bound})
    g0 = allocate(p, returns, cap=cap).expected_log_growth
    return {'fee': fee, 'capital': capital, 'kernel': k.tolist(),
            'gross_expected_log_growth': float(u),
            'gross_wealth_ce': capital * float(np.exp(u)),
            'net_wealth_ce': (capital-fee) * float(np.exp(u)),
            'reservation_price_vs_no_report': capital * float(-np.expm1(g0-u)),
            'outcomes': outcomes}


def run() -> dict:
    no_report = np.ones((4, 1))
    supply = binary_channel(SUPPLY_STATE, .8, .8)
    detailed = binary_channel(SUPPLY_STATE, .9, .9)
    demand = binary_channel(DEMAND_STATE, .8, .8)
    perfect_supply = binary_channel(SUPPLY_STATE, 1, 1)
    channels = {
        'no_report': evaluate_channel(PRIOR, no_report),
        'supply_80': evaluate_channel(PRIOR, supply, 8000),
        'supply_90': evaluate_channel(PRIOR, detailed, 30000),
        'demand_80': evaluate_channel(PRIOR, demand, 5000),
        'supply_and_demand_80': evaluate_channel(PRIOR, combine_independent(supply, demand), 13000),
        'perfect_supply': evaluate_channel(PRIOR, perfect_supply),
    }
    # An exact duplicate of the first report does not improve its value.
    duplicate = np.column_stack([supply[:, 0], np.zeros(4), np.zeros(4), supply[:, 1]])
    dup = evaluate_channel(PRIOR, duplicate)
    assert abs(dup['gross_wealth_ce']-channels['supply_80']['gross_wealth_ce']) < 1e-5
    # Demand is useful in isolation but has zero gross incremental value here.
    assert channels['demand_80']['reservation_price_vs_no_report'] > 0
    assert abs(channels['supply_and_demand_80']['gross_wealth_ce']-
               channels['supply_80']['gross_wealth_ce']) < 1e-5
    assert channels['supply_90']['gross_wealth_ce'] > channels['supply_80']['gross_wealth_ce']
    assert channels['supply_90']['net_wealth_ce'] < channels['supply_80']['net_wealth_ce']

    # Same target with weaker validated error rates.
    accuracy_values = {str(a): evaluate_channel(PRIOR, binary_channel(SUPPLY_STATE, a, a))
                       ['reservation_price_vs_no_report'] for a in [.5, .55, .6, .7, .8, .9, 1]}
    cutoff = brentq(lambda a: evaluate_channel(PRIOR, binary_channel(SUPPLY_STATE, a, a))
                     ['reservation_price_vs_no_report'] - 8000, .5, .8, xtol=1e-10)

    # Optional extension: a follow-up sold only as an add-on to the first report.
    # It is independently generated conditional on the state, before any trade.
    followup_fee = 2200.0
    remaining = CAPITAL - 8000
    followups = []
    selected_u = 0.0
    for first in channels['supply_80']['outcomes']:
        post = np.array(first['posterior'])
        second = evaluate_channel(post, supply, followup_fee, remaining)
        stop = np.log(remaining) + allocate(post).expected_log_growth
        buy = np.log(remaining-followup_fee) + second['gross_expected_log_growth']
        selected_u += first['probability'] * max(stop, buy)
        followups.append({'first_message': first['message'],
                          'followup_maximum_fee': second['reservation_price_vs_no_report'],
                          'buy_followup_at_2200': bool(buy > stop), 'outcomes': second['outcomes']})
    sequential = {'followup_fee': followup_fee, 'branches': followups,
                  'net_wealth_ce': float(np.exp(selected_u))}

    # Verify finite-menu selection and the geometric-mean/price identity.
    menu = {k: v['net_wealth_ce'] for k,v in channels.items() if k != 'perfect_supply'}
    best = max(menu, key=menu.get)
    assert best == 'supply_80'
    for name, item in channels.items():
        c = item['reservation_price_vs_no_report']
        assert abs((CAPITAL-c)*np.exp(item['gross_expected_log_growth'])-
                   channels['no_report']['net_wealth_ce']) < 1e-5
    v2_extensions_cache = v2_extensions(channels)
    return {'assumptions': {'prior': PRIOR.tolist(), 'returns_net': RETURNS.tolist(),
             'capital': CAPITAL, 'risky_basket_cap': .6, 'objective': 'expected natural log of terminal wealth',
             'cash_return': 0, 'prices_fixed_until_initial_reports_arrive': True,
             'finite_model_not_empirical_results': True},
            'channels': channels, 'accuracy_reservation_prices': accuracy_values,
            'minimum_symmetric_accuracy_for_fee_8000': cutoff,
            'best_single_purchase_or_bundle': best, 'optional_followup_extension': sequential,
            'v2_extensions': v2_extensions_cache,
            'v3_extensions': v3_extensions(channels, sequential, v2_extensions_cache),
            'v4_extensions': v4_extensions(channels),
            'max_first_order_gap': max(o['optimality_gap_bound'] for item in channels.values() for o in item['outcomes']),
            'checks_passed': True}


def price_ceiling(g_without: float, g_with: float, capital: float = CAPITAL) -> float:
    """Largest fee, paid from capital before investing, that leaves expected log wealth unchanged."""
    return capital * float(-np.expm1(g_without - g_with))


def v2_extensions(channels: dict) -> dict:
    g0 = channels['no_report']['gross_expected_log_growth']
    g_supply = channels['supply_80']['gross_expected_log_growth']
    supply = binary_channel(SUPPLY_STATE, .8, .8)
    out = {}

    # 1. Upper bounds from resolving each uncertainty perfectly (oracles, not products).
    perfect_c = evaluate_channel(PRIOR, binary_channel(DEMAND_STATE, 1, 1))
    perfect_all = evaluate_channel(PRIOR, np.eye(4))
    g_ps = channels['perfect_supply']['gross_expected_log_growth']
    out['oracle_bounds'] = {
        'perfect_supply': channels['perfect_supply']['reservation_price_vs_no_report'],
        'perfect_contraction': perfect_c['reservation_price_vs_no_report'],
        'perfect_full_state': perfect_all['reservation_price_vs_no_report'],
        'perfect_contraction_after_perfect_supply_fee_free':
            price_ceiling(g_ps, perfect_all['gross_expected_log_growth']),
        'full_state_weights': [o['weights_producers_airlines_cash'] for o in perfect_all['outcomes']]}
    assert perfect_all['reservation_price_vs_no_report'] > channels['perfect_supply']['reservation_price_vs_no_report']

    # 2. Same overall accuracy (80%), different split of errors between the two export states.
    split = {}
    for sens in (1.0, .9, .8, .7, .6):
        spec = (.8 - .35 * sens) / .65
        split[f'sensitivity={sens:.2f}, specificity={spec:.4f}'] = evaluate_channel(
            PRIOR, binary_channel(SUPPLY_STATE, sens, spec))['reservation_price_vs_no_report']
    out['overall_accuracy_80_error_split'] = split

    # 3. Reliability uncertain: 60% or 80% with equal probability, independent of the state.
    mixture = .5 * binary_channel(SUPPLY_STATE, .6, .6) + .5 * binary_channel(SUPPLY_STATE, .8, .8)
    mix_value = evaluate_channel(PRIOR, mixture)['reservation_price_vs_no_report']
    assert abs(mix_value - evaluate_channel(PRIOR, binary_channel(SUPPLY_STATE, .7, .7))
               ['reservation_price_vs_no_report']) < 1e-6
    out['reliability_60_or_80_single_report'] = mix_value

    # 4. Contraction-report reliability and its value after the supply report.
    def incremental(acc: float, cap: float = .6) -> float:
        joint = evaluate_channel(PRIOR, combine_independent(supply, binary_channel(DEMAND_STATE, acc, acc)), cap=cap)
        alone = evaluate_channel(PRIOR, supply, cap=cap)
        return price_ceiling(alone['gross_expected_log_growth'], joint['gross_expected_log_growth'], CAPITAL - 8000)
    inc = {str(a): incremental(a) for a in (.8, .82, .85, .9, 1.0)}
    lo, hi = .8, .82
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if incremental(mid) > 1e-6 else (mid, hi)
    out['contraction_reliability_incremental_value_after_supply'] = inc
    out['contraction_reliability_where_incremental_value_turns_positive'] = hi
    out['incremental_contraction_value_by_cap'] = {str(c): incremental(.8, c) for c in (.5, .6, .7, .75, .8, 1.0)}
    out['joint_weights_with_85pct_contraction_report'] = [
        o['weights_producers_airlines_cash'] for o in evaluate_channel(
            PRIOR, combine_independent(supply, binary_channel(DEMAND_STATE, .85, .85)))['outcomes']]
    # The same pair at 80% with no concentration limit: the limit hides the effect of the second report.
    out['joint_weights_without_concentration_limit'] = [
        o['weights_producers_airlines_cash'] for o in evaluate_channel(
            PRIOR, combine_independent(supply, binary_channel(DEMAND_STATE, .8, .8)), cap=1.0)['outcomes']]
    # Why the 60% limit binds in every branch of the 80% pair: partial derivatives at the limit.
    derivs = []
    for o in channels['supply_and_demand_80']['outcomes']:
        post = np.array(o['posterior'])
        w = np.array(o['weights_producers_airlines_cash'][:2])
        derivs.append(((post / (1 + RETURNS @ w)) @ RETURNS).tolist())
    out['joint_branch_partial_derivatives_at_optimum'] = derivs

    # 4b. Highest price at which the 90% report would beat the 80% report at 8,000.
    g90 = channels['supply_90']['gross_expected_log_growth']
    out['supply_90_break_even_fee_vs_supply_80_at_8000'] = CAPITAL - (CAPITAL - 8000) * float(np.exp(g_supply - g90))

    # 5. The initial menu with no concentration limit (cap 100%, still no borrowing or shorting).
    menu = {}
    for name, k, fee in (('supply_80', supply, 8000), ('supply_90', binary_channel(SUPPLY_STATE, .9, .9), 30000),
                         ('demand_80', binary_channel(DEMAND_STATE, .8, .8), 5000),
                         ('supply_and_demand_80', combine_independent(supply, binary_channel(DEMAND_STATE, .8, .8)), 13000)):
        e = evaluate_channel(PRIOR, k, fee, cap=1.0)
        menu[name] = {'net_wealth_ce': e['net_wealth_ce'], 'maximum_fee': e['reservation_price_vs_no_report']}
    menu['no_report'] = {'net_wealth_ce': evaluate_channel(PRIOR, np.ones((4, 1)), cap=1.0)['net_wealth_ce']}
    out['menu_without_concentration_limit'] = menu
    out['best_without_concentration_limit'] = max(menu, key=lambda n: menu[n]['net_wealth_ce'])

    # 6. Pre-emption: before delivery, the export state becomes public with probability rho,
    #    independent of the state. Prices then reprice so that a fraction phi of the
    #    information in the news is removed from expected returns. The fee is paid at order.
    expected = PRIOR @ RETURNS
    pre = {}
    for phi in (.5, 1.0):
        news = 0.0
        for mask in (SUPPLY_STATE, ~SUPPLY_STATE):
            p_s = PRIOR[mask].sum()
            post = np.where(mask, PRIOR, 0) / p_s
            cond = post @ RETURNS
            jump = (1 + cond) / (1 + expected + (1 - phi) * (cond - expected)) - 1
            r_new = (1 + RETURNS) / (1 + jump) - 1
            news += p_s * allocate(post, r_new).expected_log_growth
        for rho in (.25, .5):
            wait_free = rho * news + (1 - rho) * g0
            with_report = rho * news + (1 - rho) * g_supply
            ceiling = price_ceiling(max(g0, wait_free), with_report)
            closed_form = CAPITAL * float(-np.expm1(-(1 - rho) * (g_supply - g0)))
            if wait_free >= g0:
                assert abs(ceiling - closed_form) < 1e-6
            pre[f'phi={phi}, rho={rho}'] = {
                'maximum_fee': ceiling,
                'net_wealth_ce_at_8000': (CAPITAL - 8000) * float(np.exp(with_report)),
                'wealth_ce_invest_now': CAPITAL * float(np.exp(g0)),
                'wealth_ce_wait_without_report': CAPITAL * float(np.exp(wait_free))}
    out['preemption_by_public_news'] = pre

    # 7. Follow-up whose message repeats the first report's with probability c,
    #    and follow-up when the common reliability is 60% or 100% (equally likely).
    def followup(kernels: list) -> dict:
        remaining = CAPITAL - 8000
        u = 0.0
        ceilings = []
        for s, first in enumerate(channels['supply_80']['outcomes']):
            post = np.array(first['posterior'])
            stop = allocate(post).expected_log_growth
            second = evaluate_channel(post, kernels[s], 0, remaining)['gross_expected_log_growth']
            ceilings.append(price_ceiling(stop, second, remaining))
            u += first['probability'] * max(np.log(remaining) + stop, np.log(remaining - 2200) + second)
        return {'ceiling_after_warning': ceilings[0], 'ceiling_after_all_clear': ceilings[1],
                'net_wealth_ce_of_policy': float(np.exp(u))}
    fu = {}
    for c in (0.0, .2, .3):
        ks = []
        for s in range(2):
            copy = np.zeros((4, 2)); copy[:, s] = 1
            ks.append(c * copy + (1 - c) * supply)
        fu[f'repeat_probability={c}'] = followup(ks)
    ks = []
    for s in range(2):
        rows = np.zeros((4, 2))
        for a in (.6, 1.0):
            k = binary_channel(SUPPLY_STATE, a, a)
            rows += .5 * k[:, [s]] * k
        ks.append(rows / rows.sum(1, keepdims=True))
    fu['reliability_60_or_100'] = followup(ks)
    out['followup_dependence'] = fu

    # 8. Complementary records: each independent of the state, jointly equal to the 80% report.
    record_x = np.full((4, 2), .5)
    pair = np.zeros((4, 4))
    for x in range(2):
        for warn in range(2):
            y = x if warn == 0 else 1 - x
            pair[:, 2 * x + y] += .5 * supply[:, warn]
    record_y = np.column_stack([pair[:, 0] + pair[:, 2], pair[:, 1] + pair[:, 3]])
    out['complementary_records'] = {
        'record_x_alone': evaluate_channel(PRIOR, record_x)['reservation_price_vs_no_report'],
        'record_y_alone': evaluate_channel(PRIOR, record_y)['reservation_price_vs_no_report'],
        'both_records': evaluate_channel(PRIOR, pair)['reservation_price_vs_no_report']}
    # 9. Robustness of the decision not to add the contraction report: perturb every entry of
    #    the return table by an independent uniform amount of up to +/-1 or +/-3 percentage
    #    points (fixed seed), and recompute its incremental value after the supply report.
    rng = np.random.default_rng(20261102)
    pert = {}
    for scale in (.01, .03):
        incs, best_supply = [], 0
        for _ in range(200):
            r = RETURNS + rng.uniform(-scale, scale, RETURNS.shape)
            alone = evaluate_channel(PRIOR, supply, returns=r)
            both = evaluate_channel(PRIOR, combine_independent(supply, binary_channel(DEMAND_STATE, .8, .8)),
                                    returns=r)
            incs.append(price_ceiling(alone['gross_expected_log_growth'], both['gross_expected_log_growth'],
                                      CAPITAL - 8000))
            nets = {'supply_80': (CAPITAL - 8000) * np.exp(alone['gross_expected_log_growth']),
                    'supply_90': (CAPITAL - 30000) * np.exp(evaluate_channel(
                        PRIOR, binary_channel(SUPPLY_STATE, .9, .9), returns=r)['gross_expected_log_growth']),
                    'demand_80': (CAPITAL - 5000) * np.exp(evaluate_channel(
                        PRIOR, binary_channel(DEMAND_STATE, .8, .8), returns=r)['gross_expected_log_growth']),
                    'both': (CAPITAL - 13000) * np.exp(both['gross_expected_log_growth']),
                    'none': CAPITAL * np.exp(allocate(PRIOR, r).expected_log_growth)}
            best_supply += max(nets, key=nets.get) == 'supply_80'
        incs = np.array(incs)
        pert[f'plus_minus_{scale}'] = {'draws': 200, 'share_with_increment_below_1_euro': float(np.mean(incs < 1)),
                                       'largest_increment': float(incs.max()),
                                       'share_where_supply_80_remains_best': best_supply / 200}
    out['return_perturbations_contraction_increment'] = pert
    return out


def v3_extensions(channels: dict, sequential: dict, v2_extensions_cache: dict) -> dict:
    """Calculations added for article v3. Nothing here changes a v1 or v2 output."""
    g0 = channels['no_report']['gross_expected_log_growth']
    g80 = channels['supply_80']['gross_expected_log_growth']
    g90 = channels['supply_90']['gross_expected_log_growth']
    gc = channels['demand_80']['gross_expected_log_growth']
    supply = binary_channel(SUPPLY_STATE, .8, .8)
    out = {}

    # 1. Maximum fee for the standalone 80% supply report, measured against each
    #    alternative that the investor could choose instead. The alternative is
    #    valued after its own fee; the ceiling k solves ln(B-k)+g80 = ln(CE_alt).
    alternatives = {
        'invest_without_report': CAPITAL * float(np.exp(g0)),
        'contraction_80_at_5000': (CAPITAL - 5000) * float(np.exp(gc)),
        'supply_90_at_30000': (CAPITAL - 30000) * float(np.exp(g90)),
    }
    ceilings = {name: CAPITAL - ce / float(np.exp(g80)) for name, ce in alternatives.items()}
    assert abs(ceilings['invest_without_report'] -
               channels['supply_80']['reservation_price_vs_no_report']) < 1e-6
    out['supply_80_ceiling_by_alternative'] = ceilings
    out['supply_80_ceiling_against_best_alternative'] = min(ceilings.values())
    out['binding_alternative'] = min(ceilings, key=ceilings.get)
    assert out['binding_alternative'] == 'supply_90_at_30000'

    # 2. Symmetric accuracy a supply report priced at 8,000 needs to beat each alternative.
    def g_sym(a: float) -> float:
        return evaluate_channel(PRIOR, binary_channel(SUPPLY_STATE, a, a))['gross_expected_log_growth']
    out['symmetric_accuracy_needed_at_8000'] = {
        name: brentq(lambda a: np.log(CAPITAL - 8000) + g_sym(a) - np.log(ce), .5, .9, xtol=1e-12)
        for name, ce in alternatives.items()}

    # 3. The same comparison when the optional follow-up (2,200, offered only with the
    #    first report, bought before trading) is part of the package. The follow-up
    #    decision is re-optimised for each initial fee because its fee is fixed in euros.
    def package_log_value(k: float) -> float:
        total = 0.0
        for first in channels['supply_80']['outcomes']:
            post = np.array(first['posterior'])
            stop = np.log(CAPITAL - k) + allocate(post).expected_log_growth
            second = evaluate_channel(post, supply)['gross_expected_log_growth']
            buy = np.log(CAPITAL - k - 2200) + second
            total += first['probability'] * max(stop, buy)
        return total
    assert abs(float(np.exp(package_log_value(8000))) - sequential['net_wealth_ce']) < 1e-6
    out['package_with_followup_ceiling_by_alternative'] = {
        name: brentq(lambda k: package_log_value(k) - np.log(ce), 0, 60000, xtol=1e-8)
        for name, ce in alternatives.items()}

    # 4. A 90% contraction report after the 80% supply report, at 5,000.
    pair90 = evaluate_channel(PRIOR, combine_independent(supply, binary_channel(DEMAND_STATE, .9, .9)), 13000)
    out['contraction_90_after_supply'] = {
        'incremental_ceiling_after_supply_at_8000': price_ceiling(
            g80, pair90['gross_expected_log_growth'], CAPITAL - 8000),
        'pair_net_ce_at_13000': pair90['net_wealth_ce'],
        'supply_80_alone_net_ce_at_8000': channels['supply_80']['net_wealth_ce'],
        'gain_from_adding_it': pair90['net_wealth_ce'] - channels['supply_80']['net_wealth_ce']}
    assert out['contraction_90_after_supply']['gain_from_adding_it'] > 0

    # 5. Perfect-information bounds do not rank purchasable reports: the 60% supply
    #    report at 8,000 versus the 80% contraction report at 5,000.
    s60 = evaluate_channel(PRIOR, binary_channel(SUPPLY_STATE, .6, .6), 8000)
    out['bound_ranking_counterexample'] = {
        'supply_60_net_ce_at_8000': s60['net_wealth_ce'],
        'contraction_80_net_ce_at_5000': channels['demand_80']['net_wealth_ce']}
    assert s60['net_wealth_ce'] < channels['demand_80']['net_wealth_ce']

    # 6. Exact counts for the v2 perturbation design (same seed, same draws).
    rng = np.random.default_rng(20261102)
    both80 = combine_independent(supply, binary_channel(DEMAND_STATE, .8, .8))
    pert = {}
    for scale in (.01, .03):
        incs, winners = [], {}
        for _ in range(200):
            r = RETURNS + rng.uniform(-scale, scale, RETURNS.shape)
            ga = evaluate_channel(PRIOR, supply, returns=r)['gross_expected_log_growth']
            gb = evaluate_channel(PRIOR, both80, returns=r)['gross_expected_log_growth']
            incs.append(max(0.0, price_ceiling(ga, gb, CAPITAL - 8000)))
            nets = {'supply_80': (CAPITAL - 8000) * np.exp(ga),
                    'supply_90': (CAPITAL - 30000) * np.exp(evaluate_channel(
                        PRIOR, binary_channel(SUPPLY_STATE, .9, .9), returns=r)['gross_expected_log_growth']),
                    'demand_80': (CAPITAL - 5000) * np.exp(evaluate_channel(
                        PRIOR, binary_channel(DEMAND_STATE, .8, .8), returns=r)['gross_expected_log_growth']),
                    'both': (CAPITAL - 13000) * np.exp(gb),
                    'none': CAPITAL * np.exp(allocate(PRIOR, r).expected_log_growth)}
            best = max(nets, key=nets.get)
            winners[best] = winners.get(best, 0) + 1
        a = np.array(incs)
        pert[f'plus_minus_{scale}'] = {
            'draws': 200, 'increment_at_least_1_euro': int((a >= 1).sum()),
            'increment_above_0_0001_euro': int((a > 1e-4).sum()),
            'largest_increment': float(a.max()), 'increment_99th_percentile': float(np.quantile(a, .99)),
            'increment_below_5000_in_every_draw': bool(a.max() < 5000), 'best_initial_offer': winners}
    out['return_perturbations_exact_counts'] = pert

    # 7. Why the zero increment holds in a neighbourhood: at the 60% limit each active
    #    bound has a strictly signed derivative (strict complementary slackness).
    margins = []
    for o in channels['supply_and_demand_80']['outcomes']:
        post = np.array(o['posterior'])
        w = np.array(o['weights_producers_airlines_cash'][:2])
        grad = (post / (1 + RETURNS @ w)) @ RETURNS
        # At (0.6, 0): need d1 > 0 (upper bound active) and d2 < 0 (lower bound active).
        # At (0, 0.6): need d1 < 0 and d2 > 0.
        signed = [grad[0], -grad[1]] if w[0] > .5 else [-grad[0], grad[1]]
        margins.append({'weights': w.tolist(), 'signed_margins': [float(x) for x in signed]})
    out['joint_branch_strict_margins'] = margins
    out['smallest_strict_margin'] = min(min(m['signed_margins']) for m in margins)
    assert out['smallest_strict_margin'] > 0

    # 8. Public news with phi = 1: repricing removes the conditional expected-return
    #    advantage, yet waiting without the report is still worth slightly more than
    #    investing at once, because the conditional return distributions still differ.
    v2pre = v2_extensions_cache['preemption_by_public_news']
    out['public_news_value_of_waiting_without_report'] = {
        key: item['wealth_ce_wait_without_report'] - item['wealth_ce_invest_now']
        for key, item in v2pre.items()}

    # 9. False alarms concentrated in demand-driven declines. The report still warns in
    #    80% of shortfall states and in 20% of adequate-export states on average, but its
    #    false alarms fall more often in the contraction row (row 4) than in row 3.
    fa = {}
    for in_row4 in (.2, .6, 1.0):
        in_row3 = (.13 - .13 * in_row4) / .52
        warn = np.array([.8, .8, in_row3, in_row4])
        e = evaluate_channel(PRIOR, np.column_stack([warn, 1 - warn]), 8000)
        fa[f'false_alarm_row3={in_row3:.3f}, row4={in_row4:.1f}'] = {
            'maximum_fee_vs_no_report': e['reservation_price_vs_no_report'],
            'net_wealth_ce_at_8000': e['net_wealth_ce']}
    out['false_alarms_concentrated_in_contraction'] = fa
    return out


# --- Version 4: a third asset -------------------------------------------------
# A fund of long-dated government bonds, net of costs: +15% in a contraction and
# -6% otherwise, whatever happens to oil exports. Its prior expected return is -1.8%.
BOND_GAIN, BOND_LOSS = .15, -.06


def with_bond(gain: float = BOND_GAIN, loss: float = BOND_LOSS) -> np.ndarray:
    return np.column_stack([RETURNS, np.where(DEMAND_STATE, gain, loss)])


def vertices_n(n: int, cap: float = .6) -> np.ndarray:
    """Vertices of {0 <= w_i <= cap, sum w_i <= 1} when only one asset can sit at the cap."""
    assert .5 < cap < 1
    points = [np.zeros(n)]
    for i in range(n):
        points.append(cap * np.eye(n)[i])
        points += [cap * np.eye(n)[i] + (1 - cap) * np.eye(n)[j] for j in range(n) if j != i]
    return np.array(points)


def allocate_n(p: np.ndarray, returns: np.ndarray, cap: float = .6) -> tuple[np.ndarray, float]:
    """The problem solved by allocate(), for any number of assets under the same limits."""
    vertices = vertices_n(returns.shape[1], cap)
    if np.min(1 + vertices @ returns.T) <= 0:
        raise ValueError('Every feasible portfolio must have positive terminal wealth.')
    value = lambda w: float(p @ np.log1p(returns @ w))
    slope = lambda w: (p / (1 + returns @ w)) @ returns
    gap = lambda w: float(np.max((vertices - w) @ slope(w)))
    best = max(vertices, key=value)
    if gap(best) > 1e-13:
        for start in (best, np.full(returns.shape[1], .3), *vertices[1:]):
            res = minimize(lambda w: -value(w), start, jac=lambda w: -slope(w), method='SLSQP',
                           bounds=[(0, cap)] * returns.shape[1],
                           constraints=[{'type': 'ineq', 'fun': lambda w: 1 - w.sum(),
                                         'jac': lambda w: -np.ones(len(w))}],
                           options={'ftol': 2e-15, 'maxiter': 300})
            w = np.clip(res.x, 0, cap)
            w = w / max(1.0, w.sum())
            if value(w) > value(best):
                best = w
            if gap(best) < 1e-9:
                break
    if gap(best) > 5e-9:
        raise AssertionError(f'Excessive first-order gap: {gap(best)}')
    return best, value(best)


def growth_n(k: np.ndarray, returns: np.ndarray) -> tuple[float, list]:
    """Expected optimised log growth with channel k, and the portfolio after each message."""
    total, branches = 0.0, []
    for s, prob in enumerate(PRIOR @ k):
        if prob > 1e-15:
            w, g = allocate_n(PRIOR * k[:, s] / prob, returns)
            total += prob * g
            branches.append({'probability': float(prob), 'weights': w.tolist(), 'cash': float(1 - w.sum())})
    return float(total), branches


def v4_extensions(channels: dict) -> dict:
    supply = binary_channel(SUPPLY_STATE, .8, .8)
    detailed = binary_channel(SUPPLY_STATE, .9, .9)
    contraction = binary_channel(DEMAND_STATE, .8, .8)
    left = CAPITAL - 8000
    bond = with_bond()
    out = {'bond_fund': {'contraction': BOND_GAIN, 'otherwise': BOND_LOSS,
                         'prior_expected_return': float(PRIOR @ bond[:, 2])}}

    # 1. The menu, when the investor may also hold the bond fund.
    offers = {'no_report': (np.ones((4, 1)), 0), 'supply_80': (supply, 8000), 'supply_90': (detailed, 30000),
              'demand_80': (contraction, 5000),
              'supply_and_demand_80': (combine_independent(supply, contraction), 13000),
              'supply_90_and_demand_80': (combine_independent(detailed, contraction), 35000)}
    menu = {}
    for name, (k, fee) in offers.items():
        g, branches = growth_n(k, bond)
        g2, _ = growth_n(k, RETURNS)
        menu[name] = {'fee': fee, 'net_wealth_ce_with_bond_fund': (CAPITAL - fee) * float(np.exp(g)),
                      'net_wealth_ce_without_bond_fund': (CAPITAL - fee) * float(np.exp(g2)), 'branches': branches}
        if name in channels:
            assert abs(menu[name]['net_wealth_ce_without_bond_fund'] - channels[name]['net_wealth_ce']) < 1e-4
    out['menu'] = menu
    for name in ('no_report', 'supply_80', 'supply_90'):
        assert max(b['weights'][2] for b in menu[name]['branches']) < 1e-9
    best = max(menu, key=lambda n: menu[n]['net_wealth_ce_with_bond_fund'])
    assert best == 'supply_and_demand_80'
    out['best_offer_with_bond_fund'] = best
    out['gain_over_supply_80_alone'] = (menu[best]['net_wealth_ce_with_bond_fund']
                                        - menu['supply_80']['net_wealth_ce_with_bond_fund'])

    # 2. Value of the contraction report after the supply report, by its reliability.
    def increment(k: np.ndarray, returns: np.ndarray) -> float:
        return max(0.0, price_ceiling(growth_n(supply, returns)[0],
                                      growth_n(combine_independent(supply, k), returns)[0], left))
    out['contraction_report_value_after_supply'] = {
        f'{a:.2f}': {'without_bond_fund': increment(binary_channel(DEMAND_STATE, a, a), RETURNS),
                     'with_bond_fund': increment(binary_channel(DEMAND_STATE, a, a), bond)}
        for a in np.round(np.arange(.5, 1.0001, .02), 2)}
    for a in (.85, .95):
        k = binary_channel(DEMAND_STATE, a, a)
        out['contraction_report_value_after_supply'][f'{a:.2f}'] = {
            'without_bond_fund': increment(k, RETURNS), 'with_bond_fund': increment(k, bond)}
    out['reliability_at_which_value_reaches_5000'] = {
        name: brentq(lambda a: increment(binary_channel(DEMAND_STATE, a, a), r) - 5000, .7, .95, xtol=1e-6)
        for name, r in (('without_bond_fund', RETURNS), ('with_bond_fund', bond))}

    # The same report when the supply report in the order has another accuracy, at the same 8,000 fee.
    def after_supply(s: float, returns: np.ndarray) -> float:
        first = binary_channel(SUPPLY_STATE, s, s)
        return max(0.0, price_ceiling(growth_n(first, returns)[0],
                                      growth_n(combine_independent(first, contraction), returns)[0], left))
    out['contraction_report_value_by_supply_accuracy'] = {
        f'{s:.4f}': {'without_bond_fund': after_supply(s, RETURNS), 'with_bond_fund': after_supply(s, bond)}
        for s in np.round(np.arange(.5, 1.0001, .0125), 4)}
    out['supply_accuracy_above_which_value_is_below_5000_without_bond_fund'] = brentq(
        lambda s: after_supply(s, RETURNS) - 5000, .6, .75, xtol=1e-5)

    # 3. Other bond-fund returns, and the gain at which the report is just worth 5,000.
    out['value_by_bond_returns'] = {f'gain={g:.2f}, loss={l:.2f}': increment(contraction, with_bond(g, l))
                                    for g in (.08, .10, .12, .15) for l in (-.04, -.05, -.06, -.07)}
    out['bond_gain_at_which_value_reaches_5000'] = brentq(
        lambda g: increment(contraction, with_bond(g)) - 5000, .08, .15, xtol=1e-7)

    # 4. Perfect knowledge of the contraction, with the bond fund allowed.
    g0 = growth_n(np.ones((4, 1)), bond)[0]
    out['bounds_with_bond_fund'] = {
        name: price_ceiling(g0, growth_n(k, bond)[0]) for name, k in
        (('perfect_supply', binary_channel(SUPPLY_STATE, 1, 1)),
         ('perfect_contraction', binary_channel(DEMAND_STATE, 1, 1)), ('perfect_full_state', np.eye(4)))}

    # 5. All twelve returns perturbed independently (fixed seed). Two separate questions: is the
    #    contraction report still worth more than 5,000 after the supply report, and does the fund
    #    still stay out of the portfolio with no report and after either answer of the supply report?
    def unheld(returns: np.ndarray, prior: np.ndarray = PRIOR) -> bool:
        beliefs = [prior] + [prior * supply[:, s] / (prior @ supply[:, s]) for s in range(2)]
        return bool(max(allocate_n(q, returns)[0][2] for q in beliefs) < 1e-7)

    rng = np.random.default_rng(20261223)
    out['return_perturbations'] = {}
    for scale in (.01, .02):
        with_b, without_b, out_of_portfolio = [], [], []
        for _ in range(200):
            r = bond + rng.uniform(-scale, scale, bond.shape)
            with_b.append(increment(contraction, r))
            without_b.append(increment(contraction, r[:, :2]))
            out_of_portfolio.append(unheld(r))
        a, b, c = np.array(with_b), np.array(without_b), np.array(out_of_portfolio)
        out['return_perturbations'][f'plus_minus_{scale}'] = {
            'draws': 200, 'above_5000_with_bond_fund': int((a > 5000).sum()),
            'above_5000_without_bond_fund': int((b > 5000).sum()),
            'fund_not_held_before_a_contraction_warning': int(c.sum()),
            'both_conditions': int(((a > 5000) & c).sum()),
            'larger_with_bond_fund': int((a > b).sum()),
            'range_with_bond_fund': [float(a.min()), float(a.max())], 'largest_without_bond_fund': float(b.max())}

    # 6. The same two questions when the probability of a contraction changes (shortfall kept at 35%).
    out['by_contraction_probability'] = {}
    for q in np.round(np.arange(.10, .3001, .01), 2):
        prior = np.array([.35 * (1 - q), .35 * q, .65 * (1 - q), .65 * q])
        def growth(k: np.ndarray) -> float:
            return sum(m * allocate_n(prior * k[:, s] / m, bond)[1] for s, m in enumerate(prior @ k))
        out['by_contraction_probability'][f'{q:.2f}'] = {
            'value': max(0.0, price_ceiling(growth(supply), growth(combine_independent(supply, contraction)), left)),
            'fund_not_held_before_a_contraction_warning': unheld(bond, prior)}

    # 7. Most to pay for the 80% supply report with the fund permitted and every other offer available.
    ce = {n: menu[n]['net_wealth_ce_with_bond_fund'] for n in menu}
    alternative = max(ce[n] for n in ('no_report', 'supply_90', 'demand_80', 'supply_90_and_demand_80'))
    with_it = max(CAPITAL - alternative / (ce['supply_80'] / (CAPITAL - 8000)),
                  CAPITAL - alternative / (ce['supply_and_demand_80'] / (CAPITAL - 13000)) - 5000)
    out['supply_80_ceiling_with_bond_fund_against_best_alternative'] = with_it

    # 8. Two baskets and cash: maximum fee for the 80%/20% supply report by the share of its false
    #    alarms that falls in contractions, with the average error rates unchanged.
    out['ceiling_by_share_of_false_alarms_in_contractions'] = {}
    for share in np.round(np.arange(.2, 1.0001, .05), 2):
        warn = np.array([.8, .8, (1 - share) * .13 / .52, share * .13 / .13])
        out['ceiling_by_share_of_false_alarms_in_contractions'][f'{share:.2f}'] = price_ceiling(
            channels['no_report']['gross_expected_log_growth'],
            growth_n(np.column_stack([warn, 1 - warn]), RETURNS)[0])

    # 9. Other buyers: before the investor trades, prices come to reflect the report's own
    #    message with probability rho (independent of state and message), and the investor
    #    can infer it. Repricing removes a fraction phi of the message's effect on expected returns.
    prior_mean = PRIOR @ RETURNS
    base = channels['no_report']['gross_expected_log_growth']
    g80 = channels['supply_80']['gross_expected_log_growth']
    out['report_message_reaches_market'] = {}
    for phi in (.5, 1.0):
        known, expected_jump = 0.0, np.zeros(2)
        for s, prob in enumerate(PRIOR @ supply):
            post = PRIOR * supply[:, s] / prob
            mean = post @ RETURNS
            jump = (1 + mean) / (1 + prior_mean + (1 - phi) * (mean - prior_mean))
            expected_jump += prob * (jump - 1)
            known += prob * allocate(post, (1 + RETURNS) / jump - 1).expected_log_growth
        # If prices are not expected to rise before delivery, no early purchase can help a log investor.
        assert expected_jump.max() < 1e-12
        for rho in (.25, .5, 1.0):
            wait = rho * known + (1 - rho) * base
            assert wait >= base
            out['report_message_reaches_market'][f'phi={phi}, rho={rho}'] = {
                'maximum_fee': price_ceiling(wait, rho * known + (1 - rho) * g80),
                'expected_price_change': expected_jump.tolist(),
                'gain_from_waiting_without_report': CAPITAL * float(np.exp(wait) - np.exp(base))}

    # 10. Public news of the export state with probability 1/2: does the 80% supply report at 8,000
    #     still beat the 80% contraction report at 5,000 delivered at once?
    out['even_chance_of_news'] = {}
    for phi in (.5, 1.0):
        known, expected_jump = 0.0, np.zeros(2)
        for event in (SUPPLY_STATE, ~SUPPLY_STATE):
            prob = PRIOR[event].sum()
            post = np.where(event, PRIOR, 0) / prob
            mean = post @ RETURNS
            jump = (1 + mean) / (1 + prior_mean + (1 - phi) * (mean - prior_mean))
            expected_jump += prob * (jump - 1)
            known += prob * allocate(post, (1 + RETURNS) / jump - 1).expected_log_growth
        assert expected_jump.max() < 1e-12
        out['even_chance_of_news'][f'phi={phi}'] = {
            'expected_price_change': expected_jump.tolist(),
            'supply_80_net_wealth_ce': (CAPITAL - 8000) * float(np.exp(.5 * known + .5 * g80)),
            'supply_80_maximum_fee': price_ceiling(.5 * known + .5 * base, .5 * known + .5 * g80),
            'demand_80_net_wealth_ce': channels['demand_80']['net_wealth_ce']}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('numerical_results.json'))
    args = parser.parse_args()
    data = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8', newline='\n')
    for name, result in data['channels'].items():
        print(f'{name:25s} net CE {result["net_wealth_ce"]:,.2f}; maximum fee {result["reservation_price_vs_no_report"]:,.2f}')
    print('All checks passed. Maximum first-order gap:', data['max_first_order_gap'])
    print('Results:', args.output.resolve())

if __name__ == '__main__':
    main()
