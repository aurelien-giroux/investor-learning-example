"""Every number used in the main article's schematic example (shares, cash, government bonds).

One uncertain event, a contraction, has probability 20%. Expected return is the criterion.
Run: python principles.py
"""
from fractions import Fraction as Q

PRIOR = Q(1, 5)
RETURNS = {"shares": (Q(8, 100), Q(-8, 100)), "cash": (Q(0), Q(0)), "bonds": (Q(-5, 100), Q(15, 100))}
NARROW, WIDE = ("shares", "cash"), ("shares", "cash", "bonds")


def expected(asset, q):
    calm, contraction = RETURNS[asset]
    return (1 - q) * calm + q * contraction


def best(menu, q):
    return max(menu, key=lambda a: expected(a, q))


def messages(accuracy, prior=PRIOR):
    """(probability, posterior) of a warning and of an all-clear, for equal accuracy in both states."""
    a = Q(accuracy)
    warn = prior * a + (1 - prior) * (1 - a)
    return ((warn, prior * a / warn), (1 - warn, prior * (1 - a) / (1 - warn)))


def value(menu, accuracy):
    """Value of a report, before its price, as a share of capital."""
    return sum(p * expected(best(menu, q), q) for p, q in messages(accuracy)) - expected(best(menu, PRIOR), PRIOR)


def two_reports(menu, accuracy, other=None):
    """Value of two reports whose errors are independent given the state."""
    a, total = Q(accuracy), Q(0)
    b = a if other is None else Q(other)
    for x in (a, 1 - a):
        for y in (b, 1 - b):
            contraction, calm = PRIOR * x * y, (1 - PRIOR) * (1 - x) * (1 - y)
            p = contraction + calm
            if not p:
                continue
            total += p * expected(best(menu, contraction / p), contraction / p)
    return total - expected(best(menu, PRIOR), PRIOR)


def boundary(first, second):
    """Probability of a contraction at which two investments have the same expected return."""
    a, b = RETURNS[first], RETURNS[second]
    return (a[0] - b[0]) / ((a[0] - b[0]) - (a[1] - b[1]))


def evidence_needed(q):
    """Likelihood ratio that moves the prior to q, and the equal accuracy that supplies it."""
    ratio = (q / (1 - q)) / (PRIOR / (1 - PRIOR))
    return ratio, ratio / (1 + ratio)


def fee_share(menu, accuracy):
    """Maximum upfront fee divided by initial capital against investing unaided."""
    base = 1 + expected(best(menu, PRIOR), PRIOR)
    gain = value(menu, accuracy)
    return gain / (base + gain)


def break_even(menu, fee):
    """Minimum symmetric accuracy to cover a positive fee in this example."""
    if not 0 < fee <= fee_share(menu, 1):
        raise ValueError("fee must be positive and no higher than perfect information justifies")
    base = 1 + expected(best(menu, PRIOR), PRIOR)
    floor = evidence_needed(boundary("shares", "cash" if menu == NARROW else "bonds"))[1]
    return floor + (1 - floor) * base * fee / ((1 - fee) * value(menu, 1))


def false_alarm_limit():
    """Limit for the example's fixed 75% detection rate and 0.5% upfront fee."""
    fee = Q(1,200)
    foregone = (1 + expected('shares',PRIOR))*fee/(1-fee)
    gain = expected('bonds',1)-expected('shares',1)
    loss = expected('shares',0)-expected('bonds',0)
    return (PRIOR*Q(3,4)*gain-foregone)/((1-PRIOR)*loss)


def value_at(menu, prior, detection, false_alarm):
    """Value of a report at any prior and for any pair of error rates, before its price, as a share of capital."""
    best_return = lambda calm, contraction: max(calm * RETURNS[a][0] + contraction * RETURNS[a][1] for a in menu)
    return (best_return((1 - prior) * false_alarm, prior * detection)
            + best_return((1 - prior) * (1 - false_alarm), prior * (1 - detection)) - best_return(1 - prior, prior))


def detection_needed(menu, false_alarm, fee):
    """Smallest detection rate at which a report covers an upfront fee, for a given false-alarm rate."""
    other = "cash" if menu == NARROW else "bonds"
    gain = expected(other, 1) - expected("shares", 1)
    loss = expected("shares", 0) - expected(other, 0)
    cost = (1 + expected("shares", PRIOR)) * fee / (1 - fee)
    return (cost + (1 - PRIOR) * false_alarm * loss) / (PRIOR * gain)


if __name__ == "__main__":
    pc = lambda x: f"{100 * float(x):.2f}%"
    print("expected returns at the prior:", {a: pc(expected(a, PRIOR)) for a in RETURNS})
    for name, pair in (("shares/cash", ("shares", "cash")), ("shares/bonds", ("shares", "bonds"))):
        q = boundary(*pair)
        ratio, acc = evidence_needed(q)
        print(f"boundary {name}: {pc(q)}; likelihood ratio needed {float(ratio):.3f}; accuracy needed {pc(acc)}")
    for a in ("3/4", "9/10"):
        print(f"report right {a}:", [(pc(p), pc(q), best(NARROW, q), best(WIDE, q)) for p, q in messages(a)],
              "value narrow", pc(value(NARROW, a)), "value wide", pc(value(WIDE, a)))
    q = messages("3/4")[0][1]
    print("after a warning from the 75% report:", {a: pc(expected(a, q)) for a in RETURNS})
    print("two 75% reports, narrow list:", pc(two_reports(NARROW, "3/4")), " wide list:", pc(two_reports(WIDE, "3/4")))
    print("perfect report: narrow", pc(value(NARROW, 1)), "wide", pc(value(WIDE, 1)))
    print("probability of two warnings at 75%:", pc(PRIOR * Q(3, 4)**2 + (1-PRIOR) * Q(1, 4)**2))
    for menu in (NARROW, WIDE):
        print(menu, "upfront fee ceiling for 75%:", f"{float(fee_share(menu, '3/4')):.5%}")
        print("accuracy at a 0.5% upfront fee:", pc(break_even(menu, Q(1, 200))))
        print("extra gross gain of 65% after 85%:", f"{float(two_reports(menu, '17/20', '13/20') - value(menu, '17/20')):.3%}")
    hit, false_alarm = PRIOR*Q(3,4), (1-PRIOR)*Q(1,4)
    advantage = [expected("bonds", q)-expected("shares", q) for q in (1,0)]
    print("counts per 100 (hits, false alarms, all-clears)", *[100*x for x in (hit,false_alarm,1-hit-false_alarm)])
    print("return differences, conditional on contraction and no contraction:", *map(pc,advantage))
    print("gross gain over shares",pc(hit*advantage[0]+false_alarm*advantage[1]))
    print("always-clear accuracy",pc(1-PRIOR))
    print("expected shares loss after a 90% warning",pc(-expected("shares",messages("9/10")[0][1])))
    q1 = messages("17/20")[0][1]
    print("after an 85% warning, then a 65% all-clear:",pc(q1),pc(messages("13/20",q1)[1][1]))
    b = false_alarm_limit()
    print("Maximum false-alarm rate at the quoted fee:",pc(b),"or",float(80*b),"in 80")
    print("Contraction probabilities at the limit:",pc(Q(15)/(15+80*b)),pc(Q(5)/(5+80*(1-b))))
    for menu in (NARROW, WIDE):
        useful = [k for k in range(1001) if value_at(menu, Q(k, 1000), Q(3, 4), Q(1, 4)) > 0]
        peak = max(range(1001), key=lambda k: value_at(menu, Q(k, 1000), Q(3, 4), Q(1, 4)))
        print(menu, "75% forecast useful for priors from", useful[0] / 10, "to", useful[-1] / 10, "%, most at", peak / 10, "%")
        start, end = detection_needed(menu, 0, Q(1, 200)), detection_needed(menu, 1, Q(1, 200))
        print("detection needed at a 0.5% fee:", pc(start), "without false alarms, plus", round(float(end - start), 3), "points per point of false alarms")
