"""Draw the three figures of the main article from principles.py. Run: python figures.py OUTPUT_DIR"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from principles import *

BLUE, ORANGE, GREY = "#338ced", "#e76624", "#8a8f98"
FIGURE = 'class="principle" style="width:auto;max-width:480px;margin:2em auto"'
BOLD = 'font-weight="600"'


def pct(q):
    return f"{round(100 * float(q))}%"


def text(x, y, s, anchor="start", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{" " + extra if extra else ""}>{s}</text>'


def path(points, colour, width=3, extra=""):
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{" " + extra if extra else ""}/>'


def figure(name, width, height, title, desc, marks, caption):
    return "\n".join([f"<figure {FIGURE}>",
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="{name}-t {name}-d" style="width:100%;height:auto;display:block;font:14px system-ui,sans-serif" fill="currentColor">',
        f'<title id="{name}-t">{title}</title>', f'<desc id="{name}-d">{desc}</desc>', *marks, "</svg>",
        f'<figcaption style="text-align:left">{caption}</figcaption>', "</figure>"]) + "\n"


def rule(x0, y0, x1, y1, extra='opacity=".6"'):
    return f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="currentColor" {extra}/>'


def value_by_prior():
    """Gross gain of the 75% forecast for each mandate, above what the investor buys without it.

    Each dashed line leads from a peak to the probability at which that unaided purchase changes."""
    x = lambda q: 104 + 234 * float(q)
    y = lambda v: 212 - 40 * 100 * float(v)
    held = boundary("shares", "bonds")
    out = [text(4, 16, "Forecast gain as a share of capital", extra=BOLD), rule(x(0), 40, x(0), y(0)), rule(x(0), y(0), x(1), y(0))]
    out += [text(96, y(h / 100) + 5, f"{h}%", "end") for h in (0, 2, 4)]
    strips = (("with bonds", WIDE, held, "bonds", ORANGE, (Q(13, 82), Q(39, 62)), ""),
              ("without bonds", NARROW, Q(1, 2), "cash", BLUE, (Q(1, 4), Q(3, 4)), 'stroke-dasharray="7 5"'))
    out.append(text(4, 244, "Unaided choice", extra=BOLD))
    for k, (name, menu, cut, other, colour, (start, end), dash) in enumerate(strips):
        top = 256 + 34 * k
        out.append(rule(x(cut), y(value_at(menu, cut, Q(3, 4), Q(1, 4))), x(cut), top + 26, 'stroke-width="1.5" stroke-dasharray="3 4" opacity=".7"'))
        out.append(path([(x(q), y(value_at(menu, q, Q(3, 4), Q(1, 4)))) for q in (start, cut, end)], colour, 3, dash))
        out += [text(98, top + 17, name, "end", 'font-size="12.5"'),
                f'<rect x="{x(0):.1f}" y="{top}" width="{x(cut) - x(0) - 1:.1f}" height="26" fill="currentColor" fill-opacity=".10"/>',
                f'<rect x="{x(cut) + 1:.1f}" y="{top}" width="{x(1) - x(cut) - 1:.1f}" height="26" fill="{colour}" fill-opacity=".30"/>',
                text((x(0) + x(cut)) / 2, top + 18, "shares", "middle"), text((x(cut) + x(1)) / 2, top + 18, other, "middle")]
    out += [text(x(.44), y(.0355), "with bonds", extra=BOLD), text(x(.67), y(.0150), "without", extra=BOLD), text(x(.67), y(.0150)+17, "bonds", extra=BOLD)]
    out += [text(x(q)+(-5 if q==held else 5 if q==Q(1,2) else 0), 342, pct(q), "middle") for q in (Q(0), held, Q(1, 2), Q(1))]
    out.append(text(x(Q(1, 2)) - 18, 368, "Initial probability of a contraction", "middle"))
    return figure("prior", 360, 376, "Value of the same forecast as initial beliefs vary",
        "With bonds the gain is highest, above 4% of capital, at an initial probability of 36.1%, where the investor would change from shares to bonds without the forecast. Without bonds it is highest, at 2%, at 50%, where the investor would change from shares to cash. The gains coincide at 50%. Between 50% and 75% the gain without bonds is higher.",
        out, "The forecaster is right 75% of the time in each state. The bars show which investment would be chosen without the forecast under each mandate.")


def second_opinion():
    """The estimates attainable with the candidate report, for each state of the existing evidence."""
    from interaction import intervals, P, X, Y
    x = lambda q: 114 + 224 * float(q)
    held, half = boundary("shares", "bonds"), Q(1, 2)
    out = [text(4, 16, "What the 75% service can still change", extra=BOLD)]
    out += [rule(x(cut), start, x(cut), end, 'stroke-width="1.5" stroke-dasharray="5 4" opacity=".7"') for cut in (held, half) for start,end in ((36,71),(92,137),(158,236))]
    rows = (("consulted", "alone"), ("90% service", "warns"), ("90% service", "gives all-clear"))
    for i, ((lo, hi), label) in enumerate(zip(intervals(P, X, Y), rows)):
        y = 64 + 66 * i
        out += [text(101, y - 3, label[0], "end", 'font-size="13"'), text(101, y + 14, label[1], "end", 'font-size="13"')]
        out.append(rule(x(lo), y, x(hi), y, 'stroke-width="3"'))
        out += [f'<circle cx="{x(q):.1f}" cy="{y}" r="5.5" fill="{c}"/>' for q, c in ((lo, BLUE), (hi, ORANGE))]
        out += [text(x(lo) + (2 if i == 2 else 0), y + 22, pct(lo), "middle"), text(x(hi) + (14 if i == 2 else 0), y + 22, pct(hi), "middle")]
    out += [rule(x(0), 236, x(1), 236)] + [text(x(q)+(-6 if q==held else 6 if q==half else 0), 256, pct(q), "middle") for q in (Q(0), held, half, Q(1))]
    out += [text(100, 276, "threshold for", "end"), text(x(held) + 9, 276, "bonds", "end", BOLD), text(x(half) - 5, 276, "cash", extra=BOLD)]
    out.append(text(x(half) - 18, 304, "Probability of a contraction", "middle"))
    return figure("evidence", 360, 312, "Which decision can the 75% service change?",
        "Alone, the service moves the probability to 8% or 43% and crosses only the threshold for buying bonds, 36.1%. After a warning from the 90% service it moves the probability to 43% or 87% and crosses only the threshold for keeping cash, 50%. After an all-clear from the 90% service both probabilities are below 8% and no threshold is crossed.",
        out, "Each line joins the estimates that follow an all-clear, on the left, and a warning, on the right. The forecast has value under a given mandate only if at least one line extends to both sides of the relevant threshold.")


def forecasters_worth_paying():
    """Error rates at which the investor would pay 0.5% of capital, with three forecasters of the article."""
    fee = Q(1, 200)
    x = lambda b: 46 + 735 * float(b)
    y = lambda d: 278 - 226 * float(d)
    out = [text(4, 16, "When a forecast is worth 0.5% of capital", extra=BOLD), text(4, 40, "Contractions announced, %")]
    for menu, colour in ((WIDE, ORANGE), (NARROW, BLUE)):
        start = detection_needed(menu, 0, fee)
        slope = detection_needed(menu, 1, fee) - start
        corners = " ".join(f"{x(b):.1f},{y(d):.1f}" for b, d in ((0, start), ((1 - start) / slope, 1), (0, 1)))
        out.append(f'<polygon points="{corners}" fill="{colour}" fill-opacity=".35"/>')
    out += [f'<line x1="{x(0):.1f}" x2="{x(.40):.1f}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="currentColor" opacity=".6"/>',
            f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{y(0):.1f}" y2="{y(1):.1f}" stroke="currentColor" opacity=".6"/>']
    out += [text(39, y(k) + 5, f"{round(100 * k)}", "end") for k in (0, .5, 1)]
    out += [text(x(k), 302, f"{round(100 * k)}", "middle") for k in (0, .2, .4)]
    out.append(text(x(.2), 330, "False alarms in other periods, %", "middle"))
    out += [text(x(0) + 7, y(.62), "both", extra=BOLD),
            text(x(.155), y(.62), "only with", "middle", BOLD), text(x(.145), y(.62) + 17, "bonds", "middle", BOLD), text(x(.30), y(.36), "neither", "middle", BOLD)]
    for b, d, label, dx, dy in ((Q(1, 10), Q(9, 10), "right 90%", -68, 22), (Q(1, 4), Q(3, 4), "right 75%", -72, -7), (0, 0, "right 80%, never warns", 12, -9)):
        out += [f'<circle cx="{x(b):.1f}" cy="{y(d):.1f}" r="5.5" fill="currentColor"/>', text(x(b) + dx, y(d) + dy, label)]
    return figure("rates", 360, 338, "Which forecasters are worth 0.5% of capital",
        "Each point is a forecaster, described by the share of contractions announced and the share of other periods with a false alarm. The 90% service earns its fee under both mandates. The service right 75% of the time in each state is worth the fee only if bonds are allowed. One who never issues a warning is right 80% of the time and finds no buyer.",
        out, "Each point gives a forecaster’s detection and false-alarm rates. The labels give overall accuracy at a 20% probability of a contraction.")


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for n, s in (("fig1", value_by_prior()), ("fig2", forecasters_worth_paying()), ("fig3", second_opinion())):
        assert "\n\n" not in s
        (out / f"{n}.html").write_text(s, encoding="utf-8", newline="\n")
