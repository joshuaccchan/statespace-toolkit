# Tutorials

Each tutorial takes a question that arises in applied work with state space models and answers
it using real macroeconomic and financial data. It explains the methods in the papers linked
below and illustrates how the modeling choices affect the results.

Each tutorial comes with two main MATLAB scripts. Run `build.m` to reproduce every number and
figure on the page, or use `your_data.m` to apply the methods to your own data.

| Tutorial | Code | Paper |
|---|---|---|
| [Which Unobserved Components Model Should I Use for Inflation?](uc_specification/) | `ssm.models.uc`, `ssm.models.uc_forecast`, `ssm.simulate_states`, `ssm.ksc_rw_h0`, `ssm.ksc_rw_diffuse`, `ssm.ksc_ar1_mean`, `ssm.diffmat`, `ssm.surform`, `ssm.tnormrnd`; the archive `chan_koop_potter2013_jbes_trendbound` | [Chan (2013)](https://doi.org/10.1016/j.jeconom.2013.05.003), [Chan, Koop and Potter (2013)](https://doi.org/10.1080/07350015.2012.741549), [Chan, Clark and Koop (2018)](https://doi.org/10.1111/jmcb.12452), [Stock and Watson (2007)](https://doi.org/10.1111/j.1538-4616.2007.00014.x) |
| [Which Parameters of a GDP Nowcasting Model Should Vary over Time?](midas_nowcast/) | `ssm.models.tvp_midas`, `ssm.midas_basis`, `ssm.simulate_states`, `ssm.restrict`, `ssm.ksc_rw_diffuse`, `ssm.diffmat`, `ssm.surform`, `ssm.shaded_band` | [Chan, Poon and Zhu (2026)](https://doi.org/10.1016/j.jeconom.2025.106090) |
| [Which Stochastic Volatility Model Forecasts Best?](sv_volatility/) | `ssm.models.sv`, `ssm.models.sv_forecast`, `ssm.ksc_ar1_mean`, `ssm.ksc_rw_diffuse`, `ssm.sv_params`, `ssm.nu_studentt`, `ssm.ma_params` | [Chan and Grant (2016)](https://doi.org/10.1016/j.eneco.2015.12.003), [Chan (2013)](https://doi.org/10.1016/j.jeconom.2013.05.003), [Patton (2011)](https://doi.org/10.1016/j.jeconom.2010.03.034) |

If you use these methods in your research, please cite the relevant papers.
[`CITING.md`](../CITING.md) provides full references, BibTeX entries and links to working
papers and replication packages where available.

The tutorials of this repository and of
[bvar-toolkit](https://github.com/joshuaccchan/bvar-toolkit/tree/main/tutorials) are listed
together, grouped by topic, at [joshuachan.org/tutorials](https://joshuachan.org/tutorials/).
