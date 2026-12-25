"""santa accept: decide whether a measured change is faster, slower or undecided, with a stated confidence (N39).

Paired runs (before and after interleaved, so drift hits both): an exact two-sided sign test on the pairs and a
bootstrap 95% interval for the median after/before ratio. Tied pairs (equal measurements) carry no sign and are
dropped from the test. With --family N (N candidates tried for the same goal) the test's alpha is alpha / N
(Bonferroni; `holm` does the step-down version for a list). Verdicts:

  ACCEPT        p < alpha, the interval below 1, and the median gain at least --min-gain (default 1%);
  REJECT        p < alpha and the interval above 1;
  NOT WORTH IT  the effect is real or bounded but smaller than --min-gain: the interval lies inside
                1 +- min-gain, or the test is significant with a median gain under min-gain;
  UNDECIDED     anything else, with pairs_needed: how many pairs would reach p < alpha if the observed share of
                faster pairs holds (None when no direction is seen).

Unpaired samples: an exact two-sided rank test (Mann-Whitney) over all splits.

Two more modes (perf-book requests, AI-assisted (Claude), human review required):

  santa accept seq   --before .. --after ..   Wald's sequential probability ratio test on the signs of the
                     pairs, read in order: it stops at the first pair where the evidence for "faster" (share of
                     faster pairs p1, default 0.85) or "slower" (1 - p1) against "no change" (0.5) crosses
                     log((1 - beta) / (alpha / 2)), or for "no direction" when both cross log(beta / (1 - alpha / 2)).
                     alpha is split because there are two ways to be wrong: with each side at alpha, no change at
                     all gave a verdict of faster or slower 8.6% of the time at 5%. With p1 = 0.85, alpha 0.05,
                     beta 0.2, seven faster pairs in a row stop it. A stop for
                     "faster" is then held to --min-gain like the fixed test (ACCEPT or NOT WORTH IT).
  santa accept power --gain 0.01 --noise s   pairs a sign test needs to see a gain with power 0.8, where s is
                     the spread (standard deviation) of the per-pair after/before ratio, or estimated from a
                     pilot run with --before/--after (1.4826 x the MAD of the ratios); also the SPRT's average
                     stopping point at that gain.
"""
import argparse
import os
import itertools
import random
import statistics
import sys
from math import comb


def sign_p(wins, n):
    k = max(wins, n - wins)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def least_pairs(alpha=0.05):
    """The fewest pairs for which an all-one-way result reaches p < alpha."""
    n = 1
    while sign_p(n, n) >= alpha:
        n += 1
    return n


def bootstrap_median(r, B=20000, seed=1):
    rnd = random.Random(seed)
    m = sorted(statistics.median([rnd.choice(r) for _ in r]) for _ in range(B))
    return m[int(0.025 * B)], m[int(0.975 * B)]


def pairs_needed(wins, n, alpha=0.05, cap=10000):
    """Pairs for a sign test at p < alpha if the share of faster pairs stays at wins / n (ties excluded):
    the least m with sign_p(ceil(m * share), m) < alpha; None if no direction is seen."""
    if n == 0 or 2 * wins == n:
        return None
    k = max(wins, n - wins)
    share = k / n
    # where a normal approximation puts it, then an exact scan from half that: the p-value is not monotone in
    # m (the ceiling), so the least m must be scanned for, but nowhere near from 1. The old scan from m = 1
    # with exact big-integer sums took minutes for shares near one half (job 4103: 14 of 25).
    z = 1.959964 if alpha >= 0.05 else 2.241403 if alpha >= 0.025 else 2.497705 if alpha >= 0.0125 else 3.0
    start = max(1, int((z / (2 * share - 1)) ** 2 / 2))
    for m in range(1, cap + 1) if start < 64 else range(start, cap + 1):
        if tail_lt(-(-m * k // n), m, alpha):
            if start >= 64 and m == start:          # the estimate was not low enough: scan below it too
                return pairs_needed_scan(k, n, alpha, start)
            return m
    return None


def pairs_needed_scan(k, n, alpha, upto):
    for m in range(1, upto + 1):
        if tail_lt(-(-m * k // n), m, alpha):
            return m
    return upto


def tail_lt(j, m, alpha):
    """sign_p(j, m) < alpha, in floats (log space), exact only when within a hair of alpha"""
    from math import lgamma, log, exp
    j = max(j, m - j)
    lt = lgamma(m + 1) - lgamma(j + 1) - lgamma(m - j + 1) - m * log(2)
    t, s = exp(lt), 0.0
    for i in range(j, m + 1):
        s += t
        t *= (m - i) / (i + 1)
    p = min(1.0, 2 * s)
    if abs(p - alpha) < 1e-9 * alpha:
        return sign_p(j, m) < alpha
    return p < alpha


def holm(ps, alpha=0.05):
    """Holm's step-down test over a family of p-values: [True if rejected (significant)] in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out = [False] * len(ps)
    for k, i in enumerate(order):
        if ps[i] < alpha / (len(ps) - k):
            out[i] = True
        else:
            break
    return out


def numbers(text):
    """measurements: comma-separated, or a file of numbers"""
    if os.path.isfile(text):
        text = ','.join(open(text).read().replace(',', ' ').split())
    try:
        return [float(x) for x in text.split(',')]
    except ValueError:
        raise SystemExit(f'santa accept: neither numbers with commas between them nor a file: {text[:60]}')


def paired(before, after, alpha=0.05, min_gain=0.01, family=1):
    if any(x <= 0 for x in list(before) + list(after)):
        raise ValueError('every measurement must be positive; a zero is under the timer\'s resolution: time more work '
                         'per measurement')
    r = [a / b for a, b in zip(after, before)]
    signed = [x for x in r if x != 1]
    ties = len(r) - len(signed)
    wins = sum(x < 1 for x in signed)
    a = alpha / max(1, family)
    p = sign_p(wins, len(signed)) if signed else 1.0
    lo, hi = bootstrap_median(r)
    med = statistics.median(r)
    g = min_gain
    if g > 0 and lo > 1 - g and hi < 1 + g:
        v = 'NOT WORTH IT'
    elif p < a and hi < 1:
        v = 'ACCEPT' if med <= 1 - g else 'NOT WORTH IT'
    elif p < a and lo > 1:
        v = 'REJECT'
    else:
        v = 'UNDECIDED'
    return {'verdict': v, 'n': len(r), 'ties': ties, 'median_ratio': med, 'ci95': (lo, hi), 'p': p,
            'alpha': a, 'min_gain': g, 'faster_pairs': wins,
            'pairs_needed': pairs_needed(wins, len(signed), a) if v == 'UNDECIDED' else None}


def rank_p(x, y):
    allv = list(x) + list(y)
    n = len(x)
    obs = sum(1 for a in x for b in y if a < b)
    mid = len(x) * len(y) / 2
    hit = tot = 0
    for idx in itertools.combinations(range(len(allv)), n):
        xs = [allv[i] for i in idx]
        ys = [allv[i] for i in range(len(allv)) if i not in idx]
        u = sum(1 for a in xs for b in ys if a < b)
        tot += 1
        hit += abs(u - mid) >= abs(obs - mid)
    return hit / tot


def unpaired(base, variant, alpha=0.05):
    ratio = statistics.median(variant) / statistics.median(base)
    p = rank_p(variant, base)
    floor_p = 2 / comb(len(base) + len(variant), len(base))
    v = 'ACCEPT' if ratio < 1 and p < alpha else 'REJECT' if ratio > 1 and p < alpha else 'UNDECIDED'
    return {'verdict': v, 'median_ratio': ratio, 'p': p, 'least_possible_p': floor_p}


def sprt(before, after, alpha=0.05, beta=0.2, p1=0.85, min_gain=0.01):
    """Wald's SPRT on pair signs (ties skipped), in the order given: the pair it stops at and the verdict"""
    from math import log
    up, down = log((1 - beta) / (alpha / 2)), log(beta / (1 - alpha / 2))      # two-sided: the sides share alpha
    wf, ws = log(p1 / 0.5), log((1 - p1) / 0.5)          # a faster pair under "faster"; the same under "slower"
    lf = ls = 0.0                                        # log likelihood ratios: faster vs none, slower vs none
    trail = []
    r = [a / b for a, b in zip(after, before)]
    for i, x in enumerate(r, 1):
        if x == 1:
            continue
        lf += wf if x < 1 else ws
        ls += ws if x < 1 else wf
        trail.append(round(lf, 3))
        if lf >= up or ls >= up or (lf <= down and ls <= down):
            break
    else:
        i = len(r)
    seen = r[:i]
    med = statistics.median(seen)
    if lf >= up:
        v = 'ACCEPT' if med <= 1 - min_gain else 'NOT WORTH IT'
    elif ls >= up:
        v = 'REJECT'
    elif lf <= down and ls <= down:
        v = 'NO CHANGE'
    else:
        v = 'CONTINUE'
    return {'verdict': v, 'stopped_at': i, 'of': len(r), 'median_ratio': med, 'llr_faster': lf, 'llr_slower': ls,
            'bound': up, 'p1': p1, 'trail': trail}


def _phi(z):
    from math import erf, sqrt
    return 0.5 * (1 + erf(z / sqrt(2)))


def noise_of(before, after):
    r = [a / b for a, b in zip(after, before)]
    m = statistics.median(r)
    return 1.4826 * statistics.median(abs(x - m) for x in r), m


def power(gain, noise, alpha=0.05, want=0.8, cap=100000, p1=0.85, beta=0.2):
    """pairs a two-sided sign test needs for power `want` when each pair is faster with probability
    q = Phi(gain / noise); and the SPRT's expected stopping point (Wald's approximation) at that q"""
    from math import log, lgamma, exp
    q = _phi(gain / noise) if noise > 0 else 1.0
    out = {'gain': gain, 'noise': noise, 'q_faster_pair': q}
    n_need = None
    n = 1
    while n <= cap:
        # least k with sign_p(k, n) < alpha, then P(Binom(n, q) >= k)
        k = next((k for k in range((n + 1) // 2, n + 1) if tail_lt(k, n, alpha)), None)
        if k is not None:
            if q >= 1:
                pw = 1.0
            else:
                pw = sum(exp(lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1) + j * log(q) + (n - j) * log(1 - q))
                         for j in range(k, n + 1))
            if pw >= want:
                n_need = n
                break
        n = n + 1 if n < 200 else int(n * 1.02) + 1
    out['pairs_fixed'] = n_need
    up, down = log((1 - beta) / (alpha / 2)), log(beta / (1 - alpha / 2))      # two-sided: the sides share alpha
    wf, ws = log(p1 / 0.5), log((1 - p1) / 0.5)
    drift = q * wf + (1 - q) * ws
    out['sprt_mean_pairs'] = (up / drift) if drift > 0 else None
    if out['sprt_mean_pairs'] is None:
        out['note'] = f'at q = {q:.3f} the SPRT tuned for p1 = {p1} drifts to "no direction"; lower --p1 toward q'
    return out


def main_seq(argv):
    ap = argparse.ArgumentParser(prog='santa accept seq')
    ap.add_argument('--before', required=True); ap.add_argument('--after', required=True)
    ap.add_argument('--alpha', type=float, default=0.05); ap.add_argument('--beta', type=float, default=0.2)
    ap.add_argument('--p1', type=float, default=0.85, help='share of faster pairs under "faster" (default 0.85)')
    ap.add_argument('--min-gain', type=float, default=0.01)
    a = ap.parse_args(argv)
    res = sprt(numbers(a.before), numbers(a.after), a.alpha, a.beta,
               a.p1, a.min_gain)
    print(f"verdict={res['verdict'].replace(' ', '_')} stopped_at={res['stopped_at']} of={res['of']} "
          f"median_ratio={res['median_ratio']:.4g} llr_faster={res['llr_faster']:.3f} bound={res['bound']:.3f}")
    return 0


def main_power(argv):
    ap = argparse.ArgumentParser(prog='santa accept power')
    ap.add_argument('--gain', type=float, required=True, help='the gain to detect, 0.01 = 1%%')
    ap.add_argument('--noise', type=float, help='standard deviation of the per-pair after/before ratio')
    ap.add_argument('--before'); ap.add_argument('--after')
    ap.add_argument('--alpha', type=float, default=0.05); ap.add_argument('--power', type=float, default=0.8)
    ap.add_argument('--family', type=int, default=1)
    a = ap.parse_args(argv)
    s = a.noise
    if s is None:
        if not (a.before and a.after):
            ap.error('give --noise or a pilot run (--before and --after)')
        s, _ = noise_of(numbers(a.before), numbers(a.after))
        print(f'noise from the pilot: {s:.4g} (1.4826 x MAD of the pair ratios)')
    res = power(a.gain, s, a.alpha / max(1, a.family), a.power)
    sm = res['sprt_mean_pairs']
    print(f"gain {a.gain:.3%}, noise {s:.4g}: a pair is faster with probability {res['q_faster_pair']:.3f}; "
          f"fixed sign test needs {res['pairs_fixed']} pairs for power {a.power}; "
          f"SPRT stops after about {sm:.1f} pairs on average" if sm else res.get('note', ''))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['seq']:
        return main_seq(argv[1:])
    if argv[:1] == ['power']:
        return main_power(argv[1:])
    ap = argparse.ArgumentParser(prog='santa accept', description=__doc__.split('\n\n')[0])
    ap.add_argument('--before', required=True, help='the measurements, with commas between them, or a file of them')
    ap.add_argument('--after', required=True)
    ap.add_argument('--unpaired', action='store_true')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--min-gain', type=float, default=0.01, help='smallest gain worth keeping (default 0.01 = 1%%)')
    ap.add_argument('--family', type=int, default=1, help='candidates tried for this goal (alpha / N)')
    a = ap.parse_args(argv)
    b = numbers(a.before)
    c = numbers(a.after)
    res = unpaired(b, c, a.alpha) if a.unpaired else paired(b, c, a.alpha, a.min_gain, a.family)
    print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}'.replace(' ', '_') for k, v in res.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
