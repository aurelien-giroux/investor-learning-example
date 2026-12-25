"""Generate the article's figure from the results of recompute.py.
Run python figure.py results.json figure.html
"""
import sys, json
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["v4_extensions"]
points = sorted((float(a), v) for a, v in data["contraction_report_value_by_supply_accuracy"].items())
xs = lambda a: 46 + 580 * (a - .5)
ys = lambda v: 238 - 196 * v / 30000


def text(x, y, s, anchor="start", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{" " + extra if extra else ""}>{s}</text>'


out = ['<figure class="info-value" style="width:auto;max-width:480px;margin:2em auto">',
       '<svg viewBox="0 0 360 298" role="img" aria-labelledby="fees-t fees-d" style="width:100%;height:auto;display:block;font:14px system-ui,sans-serif" fill="currentColor">',
       '<title id="fees-t">Value of the contraction report for different accuracies of the supply report</title>',
       '<desc id="fees-d">For an investor with €1 million. Without the bond fund, the value of the contraction report stays near €20,000 while the supply report is right less than about 55% of the time, then falls steeply and reaches zero at about 78%. With the fund it falls from about €28,000 and levels off near €6,000, above the price of €5,000.</desc>',
       text(4, 16, "Value of the contraction report", extra='font-weight="600"')]
for v in (0, 10000, 20000, 30000):
    out.append(text(38, ys(v) + 5, "€0" if v == 0 else f"€{v // 1000}k", "end"))
limit = data["supply_accuracy_above_which_value_is_below_5000_without_bond_fund"]
out += [text(xs(a), 262, f"{100 * a:.0f}%", "middle") for a in (.5, limit, 1.)]
out.append(f'<line x1="{xs(limit):.1f}" x2="{xs(limit):.1f}" y1="{ys(5000):.1f}" y2="{ys(0) + 5:.1f}" stroke="currentColor" stroke-width="1.5" stroke-dasharray="5 4" opacity=".7"/>')
out += [text(xs(.75), 290, "How often the supply report is right", "middle"),
        f'<line x1="{xs(.5):.1f}" x2="{xs(1):.1f}" y1="{ys(0):.1f}" y2="{ys(0):.1f}" stroke="currentColor" opacity=".6"/>',
        f'<line x1="{xs(.5):.1f}" x2="{xs(.5):.1f}" y1="{ys(30000):.1f}" y2="{ys(0):.1f}" stroke="currentColor" opacity=".6"/>',
        f'<line x1="{xs(.5):.1f}" x2="{xs(1):.1f}" y1="{ys(5000):.1f}" y2="{ys(5000):.1f}" stroke="currentColor" stroke-width="1.5" stroke-dasharray="6 4" opacity=".7"/>',
        text(xs(.5) + 4, ys(5000) + 18, "€5,000")]
for key, colour in (("without_bond_fund", "#338ced"), ("with_bond_fund", "#e76624")):
    line = " ".join(f"{xs(a):.1f},{ys(v[key]):.1f}" for a, v in points)
    out.append(f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>')
out += [text(xs(.70), ys(14500), "with bonds", extra='font-weight="600"'), text(xs(1), ys(0) - 9, "without bonds", "end", 'font-weight="600"')]
out += ["</svg>", '<figcaption style="text-align:left">The €8,000 supply report leaves €992,000 to invest. The dashed line marks the fee for the contraction report, which is right 80% of the time in each state.</figcaption>', "</figure>"]
Path(sys.argv[2]).write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
