# Calculations for two essays on choosing what to learn

These programs produce the numbers and figures of two essays by Aurélien Giroux:

- [What Should an Investor Learn?](https://aurelien-giroux.github.io/blog-finance/p/what-should-an-investor-learn/) → `general_argument/`
- [What Is an Oil Report Worth? A Worked Example](https://aurelien-giroux.github.io/blog-finance/p/what-is-an-oil-report-worth/) → `oil_report/`

All inputs are constructed. No market data or network access is needed, and nothing here is a trading recommendation.

## Running the programs

Python 3.10 or later. `general_argument` uses only the standard library.

```sh
python -m pip install -r requirements.txt

cd general_argument
python principles.py          # the numbers of the small example
python interaction.py         # exact thresholds and nested mandates
python figures.py figures     # the three figures of the main essay

cd ../oil_report
python recompute.py --output results.json
python independent_check.py   # same results from a separate optimiser; rewrites independent_check.json
python certificate.py         # exact rational verification of the oil decisions
python double_warning.py      # exact switching threshold after two warnings
python dependence.py          # joint errors with the same individual forecasts
python figure.py results.json figure.html
```

`results.json` and `independent_check.json` contain the reference results. Small numerical differences between installations are normal.

## Values to look for

| Quantity | Value |
|---|---:|
| Report right 75% of the time, shares and cash only | 0 |
| Same report, bonds allowed, gross expected gain | 0.85% of capital |
| Maximum upfront fee for that report | 0.805% of capital |
| Break-even accuracy at a 0.5% fee, shares and cash | 86.58% |
| Same, with bonds allowed | 72.84% |
| Highest false-alarm rate with 75% detection, bonds allowed and a 0.5% fee | 28.11% |
| Highest fee for the 80% oil supply report, against no report | €38,269 |
| Same, against the competing offers | €15,001 |
| Highest additional fee for the contraction report, bond fund not allowed | €0 |
| Same, bond fund allowed | €8,100 |

The interaction printed by each program is the gain from using both reports less the sum of their individual gains relative to investing unaided. The main example measures expected return. The oil example measures expected log return. An upfront fee is a separate calculation. With the original shares and bonds, the two forecasts change from complements to substitutes as the mandate widens. The additional construction in `interaction.py` chooses its own asset returns to show how the sign can change for arbitrary informative, conditionally independent, finite forecasts with full support about a binary event.

## Licence and citation

The code and its reference outputs are released under the [MIT licence](LICENSE). The two essays and their published illustrations are not covered by it.

If you use this work, please cite the corresponding essay by Aurélien Giroux.
