# External data

Public series used by the pipeline, kept here so that rebuilds are identical (decision 6 of the build plan). Nothing in this folder comes from the Lending Club file.

## US Treasury par yield curve, 2012–2014

| File | Content |
| --- | --- |
| `treasury_par_yield_curve_2012.csv` | Daily par yields, every trading day of 2012 (250 days) |
| `treasury_par_yield_curve_2013.csv` | The same for 2013 (250 days) |
| `treasury_par_yield_curve_2014.csv` | The same for 2014 (250 days) |

- **Publisher.** U.S. Department of the Treasury, "Daily Treasury Par Yield Curve Rates", in percent, for maturities from 1 month to 30 years.
- **Retrieved.** 2026-12-10, as CSV from the Treasury's download endpoint:
  `https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv`
  for 2013 and 2014. The 2012 request timed out repeatedly, so 2012 was downloaded month by month (`.../daily-treasury-rates.csv/all/2012MM?type=daily_treasury_yield_curve&field_tdr_date_value_month=2012MM&page&_format=csv`) and the twelve files were joined. All three files were rewritten with the rows sorted by date, newest first, and without quotes around the column names; no value was changed.
- **What Treasury says about them** (read on the Treasury's Daily Treasury Rates page, 2026-12-10): "These par yields are derived from indicative, bid-side market price quotations (not actual transactions)", obtained "by the Federal Reserve Bank of New York at or near 3:30 PM each trading day". Yields before December 2021 come from the earlier spline method, whose rates "remain official".
- **Check.** The 3-year yield on 31 December 2014 is 1.10%.
- **Use.** Stage 5 (`scripts/build_loss_pricing.py`) averages each month's daily yields at 1, 2, 3 and 5 years and uses them as the funding curve of the loans issued that month.

## US Treasury par yield curve, 2008, 2019 and 2022

| File | Content |
| --- | --- |
| `treasury_par_yield_curve_2008.csv` | Daily par yields, every trading day of 2008 (251 days) |
| `treasury_par_yield_curve_2019.csv` | The same for 2019 (250 days) |
| `treasury_par_yield_curve_2022.csv` | The same for 2022 (249 days) |

- **Publisher.** As above.
- **Retrieved.** 2026-12-11, from the same download endpoint, one request per year. The files were rewritten without quotes around the column names; their rows already ran newest first; no value was changed.
- **Columns.** The maturities offered differ by year: a 2-month yield from 2019 (`2 Mo`) and a 4-month yield in 2022 (`4 Mo`, empty on its first days). The 1-, 2-, 3- and 5-year yields that the pipeline uses are present on every day.
- **Method.** The 2008 and 2019 yields come from Treasury's earlier method, those of 2022 from the current one (see the note above).
- **Check.** The 3-year yield on the last trading day of each year is 1.00% (31 December 2008), 1.62% (31 December 2019) and 4.22% (30 December 2022). Its mean over each year, 2.24%, 1.94% and 3.05%, equals the annual mean of FRED's daily 3-year series (`DGS3`), computed on 2026-12-11.
- **Use.** Stage 8 (`scripts/build_volatile_years.py`) uses them as Stage 5 uses those of 2012–2014, for loans whose issue months are moved into 2008, 2019 and 2022.

## Charge-off rates of US commercial banks

| File | Series |
| --- | --- |
| `COROCLACBS.csv` | Charge-Off Rate on Other Consumer Loans, All Commercial Banks |
| `CORCACBS.csv` | Charge-Off Rate on Consumer Loans, All Commercial Banks |

- **Publisher.** Board of Governors of the Federal Reserve System, release "Charge-Off and Delinquency Rates on Loans and Leases at Commercial Banks", distributed by FRED (Federal Reserve Bank of St. Louis). Percent, seasonally adjusted, quarterly: 1985 Q1 to 2026 Q3, 167 quarters, none missing.
- **Definition.** FRED's notes: "Charge-off rates are annualized, net of recoveries." The Federal Reserve's page on the release (https://www.federalreserve.gov/releases/chargeoff/about.htm, read on 2026-12-11; its footer gives a last update of May 2, 2011) defines the rate as a quarter's net charge-offs, "gross charge-offs minus recoveries", over the average loans outstanding in the quarter, multiplied by 400 to give an annual rate. The page splits consumer loans into credit card loans and other loans; it does not list what the other loans include.
- **Retrieved.** 2026-12-11, as CSV from `https://fred.stlouisfed.org/graph/fredgraph.csv?id=COROCLACBS` (and `id=CORCACBS`), kept byte for byte as downloaded. The series pages read on the same day (updated 1 December 2026) show the same latest values, 1.35% and 2.62% for 2026 Q3.
- **Check.** Their means over 2012–2014 are 0.886% (other consumer loans) and 2.208% (all consumer loans). The highest quarter of other consumer loans is 2009 Q2, at 3.36%.
- **Use.** Stage 8 anchors its scenarios on `COROCLACBS`: a calendar month's expected default rate of exposure is the unmoved rate times the series in its quarter over its 2012–2014 mean. `CORCACBS` is the anchor of the sensitivity.

## Unemployment rate

| File | Series |
| --- | --- |
| `UNRATE.csv` | Unemployment Rate, monthly, January 1948 to November 2026 (947 months) |

- **Publisher.** U.S. Bureau of Labor Statistics, release "Employment Situation" (Current Population Survey), distributed by FRED. Percent, seasonally adjusted. FRED's notes: "The unemployment rate represents the number of unemployed as a percentage of the labor force."
- **Retrieved.** 2026-12-11, as CSV from `https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE`, kept byte for byte as downloaded. The value for October 2025 is empty in the download. The series page read on the same day (updated 4 December 2026) shows the same latest value, 4.0% for November 2026.
- **Use.** Stage 8 averages the three months of each quarter, leaving out quarters with an empty month, and regresses the anchor on it over 1985–2019, for 2020 as unemployment implies.
