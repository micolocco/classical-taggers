# Correlation estimators in the bootstrap comparison

Notes for `correlation_estimators.py`, which is used by `bootstrap_combine_tagger.py` (per-event correlations between
the two combinations) and `bootstrap_results.py` (correlations between the bootstrap replicas). Sources are given as
[author year] and listed at the end.

## 1. Where correlations enter

|              | per event                                                                 | per replica                                                                  |
|--------------|---------------------------------------------------------------------------|------------------------------------------------------------------------------|
| correlates   | P(B) or ω of the v0 and v1 combinations, event by event, in every bootstrap sample | one quantity (tagging power, p0, ...) of v0 and v1 across the bootstrap samples |
| computed in  | `combination_correlations` (bootstrap_combine_tagger.py)                  | `replica_correlations` (bootstrap_results.py)                                 |
| estimators   | Pearson, Spearman, Kendall τ_b, Gaussian rank, distance correlation, information coefficient, correlation ratio η (both directions), `allevents_correlation` | Pearson, Spearman, Kendall τ_b, Gaussian rank, biweight midcorrelation |
| output       | columns `correlation[_<estimator>]`, `mistag_correlation[_<estimator>]`, `allevents_correlation`; plots `<column>/distribution.pdf`, `correlation/estimators.pdf`, `mistag_correlation/estimators.pdf` | `summary.csv` columns `bootstrap_rho_<estimator>[_unc]`, `implied_rho_<estimator>[_unc]`; plot `<quantity>/difference_estimators.pdf` |

All estimators are compared on one scale, their **gaussian equivalent** (`gaussian_equivalent`): the Pearson ρ of a
bivariate normal distribution with the same value of the estimator. For bivariate normal data all gaussian equivalents
agree; *how* they disagree shows in which way the data is not bivariate normal (section 3).

- `difference_estimators.pdf` is `difference.pdf` plus one gaussian per estimator, with the mean of the difference and
  the width the estimator implies. Its ρ has the same meaning as the best-fit ρ (correlation of the 'unc' uncertainties).
- `estimators.pdf`: filled markers are the gaussian equivalents ± their standard deviation over the bootstrap samples,
  open markers the raw estimator values. The right column gives the difference to Pearson ± its standard deviation over
  the bootstrap samples. That standard deviation is much smaller than the error bars, because all estimators are
  computed on the same events, so use it to judge whether an estimator really differs from Pearson.

## 2. Which correlation is the right one?

### Replica level: Pearson is exact for the width of the difference

Var(b − a) = Var(a) + Var(b) − 2 Cov(a, b) holds for any joint distribution. With the sample Pearson r,
s_a² + s_b² − 2 r s_a s_b is exactly the variance of the per-sample difference, and no linearity assumption is involved.
The other estimators can only be (i) a robust estimate of the same ρ if a few replicas are outliers (e.g. a failed
calibration fit), or (ii) a sign that the replicas are not bivariate normal. In case (ii), a single gaussian (sandwich or
fit) does not describe the difference well. By the central limit theorem, replicas of smooth statistics are close to
bivariate normal [Efron & Tibshirani 1993], so all estimators should agree.

`replica_correlations` converts each estimator into the width of the difference it implies,
σ² = s_a² + s_b² − 2ρ s_a s_b, and then into the correlation of the 'unc' uncertainties with `fitted_correlation`, like
the gaussian fit. The uncertainties come from resampling the replicas (`--n_resample`).

Results from the existing bootstraps (10 000 replicas):

- **Bd2JpsiKst**: for every quantity all five estimators agree within 0.006, inside their uncertainties
  (0.006–0.011). E.g. TagPow_Cali: 0.604 / 0.602 / 0.600 / 0.604 / 0.602 (Pearson / Spearman / Kendall /
  Gaussian rank / biweight).
- **Bs2DsPi**: the same, except for DilSq_Cali and EffMis_Cali. There the rank and robust estimators are 0.003–0.011
  above Pearson. For DilSq_Cali this is significant, since the uncertainty of the difference is only 0.001–0.003. It is
  not caused by a few extreme replicas, as removing the 4 replicas beyond 5σ moves Pearson by only 0.001. Instead the v0
  distribution has mildly heavy tails (11 replicas beyond 4σ, about 0.6 expected for a gaussian), which are presumably
  less correlated than the core.
- In both decays, the implied 'unc' correlations of the estimators differ by at most 0.013 for any quantity, while
  they lie 0.07–0.52 below the sandwich ones (e.g. Bd2JpsiKst TagPow_Cali 0.59 vs 0.76, p0 0.40 vs 0.92). **The
  bootstrap–sandwich discrepancy is not caused by using Pearson.**

### Per-event level: it depends on what the number is used for

**Correlation of two measurements.** Take a small asymmetry A, measured with a per-event likelihood ∝ 1 + A dᵢ yᵢ. Here
yᵢ = ±1 is the observable and dᵢ = q_tag (1 − 2ωᵢ) the signed dilution, with d = 0 if untagged. The estimator is then
Âₖ = Σᵢ dₖᵢ yᵢ / Σᵢ dₖᵢ², with Var(Âₖ) = 1 / Σᵢ dₖᵢ² = 1 / (N ε⟨D²⟩). If both combinations are used on the same
events,

```
Cov(Â₁, Â₂) = Σᵢ d₁ᵢ d₂ᵢ / (Σᵢ d₁ᵢ² Σᵢ d₂ᵢ²)   ⇒   ρ(Â₁, Â₂) = Σᵢ d₁ᵢ d₂ᵢ / √(Σᵢ d₁ᵢ² Σᵢ d₂ᵢ²)
```

This is `allevents_correlation`, an uncentred Pearson correlation of the signed dilutions over all events. It equals
Pearson when the mean dilution is ≈ 0, as for a flavour-symmetric sample. It is linear by construction, whether or not
the two P(B) are linearly related, because the estimators are linear in dᵢ. Assumptions: small A, calibrated dilutions,
and no sWeights. With sWeights wᵢ every sum would get a factor wᵢ²; the existing correlations are unweighted as well.

`diluted_correlation` = r_both · N_both / N_union instead counts every event tagged by only one combination as fully
uncorrelated, whatever its dilution. lhcb_ftcalib treats events with calibrated ω ≥ 0.5 as untagged
(`ctagged = (omega < 0.5)` in `TaggingData.py`), and how many events cross 0.5 depends on the calibration fitted in each
bootstrap sample. In the existing bootstraps, the fraction of events tagged by only one combination is therefore
0.23 ± 0.02 (range 0.21–0.33) for Bd2JpsiKst and 0.31 ± 0.04 (0.26–0.64) for Bs2DsPi. For Bd2JpsiKst it correlates at
−0.98 with the calibrated tagging efficiency of v1. As a result, the bootstrap spread of `diluted_correlation` is 3–6 times
that of `correlation` (0.011 vs 0.004 for Bd2JpsiKst, 0.024 vs 0.004 for Bs2DsPi). Events near ω = 0.5 have d ≈ 0, so
they hardly change `allevents_correlation`.

**Similarity of the outputs.** To describe how similar the outputs of both combinations are, rather than to propagate
uncertainties, any estimator of section 4 is valid. The non-linear ones show dependence that Pearson misses.

**Nominal Bd2JpsiKst sample** (test run of the new `combination_correlations`; gaussian equivalents, events tagged by
both, v1 bootstrapped with v0 as comparison):

|         | Pearson | Spearman | Kendall | Gauss. rank | dCor  | r_I   | η(v0\|v1) | η(v1\|v0) |
|---------|---------|----------|---------|-------------|-------|-------|-----------|-----------|
| P(B)    | 0.635   | 0.611    | 0.633   | 0.628       | 0.634 | 0.675 | 0.636     | 0.639     |
| mistags | 0.550   | 0.454    | 0.458   | 0.440       | 0.555 | 0.509 | 0.552     | 0.557     |

- E[y|x] is close to linear: η exceeds |Pearson| by at most 0.003 for P(B) and 0.008 for the mistags, so at most
  1 % and 3 % of the explained variance is non-linear.
- The dependence is not gaussian. Under a gaussian copula, Pearson could not exceed the Gaussian rank correlation
  (section 3), and Spearman and Kendall would agree after conversion. For the mistags the estimators differ by up to
  0.11, so a single "correlation of the mistags" depends strongly on the estimator.
- `allevents_correlation` = 0.620 vs `diluted_correlation` = 0.491.

## 3. Does agreement of Pearson, Spearman and Gaussian rank mean the relation is linear?

No; my original statement was too strong. Precisely:

1. **Inside a model it is true.** Assume a gaussian copula: x = f(z₁) and y = g(z₂), with (z₁, z₂) bivariate normal with
   correlation ρ and f, g increasing (e.g. probabilities from a latent gaussian score). Then:
   - Spearman, Kendall and Gaussian rank depend only on ρ: ρ_S = (6/π) arcsin(ρ/2) and τ = (2/π) arcsin ρ
     [Kruskal 1958], and the Gaussian rank correlation estimates ρ itself [Klaassen & Wellner 1997].
   - |Pearson(x, y)| ≤ |ρ|, with equality only if f and g are linear, i.e. if x and y are bivariate normal. This is the
     maximal correlation property of the bivariate normal [Gebelein 1941; Lancaster 1957; Rényi 1959]. Sketch: with
     Mehler's expansion, corr(f(z₁), g(z₂)) = Σₖ aₖbₖρᵏ / √(Σₖaₖ² Σₖbₖ²) for the Hermite coefficients aₖ, bₖ of f and g,
     which reaches |ρ| only if all terms with k ≥ 2 vanish.
   - So within this model, Pearson = Gaussian rank ⇔ bivariate normal ⇒ E[y|x] linear.
2. **The three numbers cannot test the model.**
   - Toy E (y = x² + noise): Pearson, Spearman, Kendall and Gaussian rank are all ≈ 0.000 and agree perfectly, yet y
     is almost a function of x (η(y|x) = 0.93).
   - Toy F: they agree within 0.02, but 18 % of the explained variance of y is non-linear (η² − r² = 0.07).
3. **Disagreement is informative.**
   - Pearson below the rank estimators, while these agree with each other: non-normal margins or a monotone non-linear
     relation (toy B, which is how saturating probabilities behave), or outliers (toy D; the biweight separates the two).
   - Rank estimators that disagree after conversion: dependence that is not gaussian (toy C, t copula). Kendall still
     gives ρ for every elliptical distribution [Lindskog et al. 2003].
4. **Test linearity directly with the correlation ratio.** η²(y|x) ≥ r², with equality if and only if E[y|x] is linear
   [K. Pearson 1905; Blakeman 1905; Fisher 1925]. This is why both η directions are stored for the per-event
   correlations. The visual equivalent is a profile of y in bins of x.

Toys with n = 2·10⁵, seed 1, ρ = 0.6 where it applies. All values are gaussian equivalents; dCor and r_I are unsigned.

| toy                                         | Pearson | Spearman | Kendall | Gauss. rank | biweight | dCor  | r_I   | η(y\|x) | η(x\|y) |
|---------------------------------------------|---------|----------|---------|-------------|----------|-------|-------|---------|---------|
| A bivariate normal                          | 0.600   | 0.600    | 0.600   | 0.600       | 0.600    | 0.600 | 0.602 | 0.600   | 0.599   |
| B gaussian copula, margins 1/(1 + e^(−3z))  | 0.550   | 0.602    | 0.602   | 0.602       | 0.554    | 0.574 | 0.600 | 0.568   | 0.568   |
| C bivariate t, ν = 3                        | 0.605   | 0.578    | 0.598   | 0.584       | 0.552    | 0.597 | 0.639 | 0.568   | 0.567   |
| D as A, plus 0.1 % outliers around (8, −8)  | 0.504   | 0.595    | 0.596   | 0.582       | 0.600    | 0.596 | 0.610 | 0.566   | 0.565   |
| E y = x² + 0.5 ε                            | −0.001  | 0.000    | 0.000   | 0.000       | 0.001    | 0.523 | 0.894 | 0.926   | 0.022   |
| F y = 0.6 x + 0.8 ε + 0.2 (x² − 1)          | 0.577   | 0.566    | 0.569   | 0.560       | 0.566    | 0.591 | 0.624 | 0.636   | 0.591   |

## 4. The estimators

### Pearson `pearson`
r = Σ(x − x̄)(y − ȳ) / √(Σ(x − x̄)² Σ(y − ȳ)²) [Pearson 1895]. Gaussian equivalent: itself.
- \+ The covariance is what error propagation needs (section 2). It is the efficient estimator for normal data, and
  Fisher's z = artanh r has variance ≈ 1/(n − 3) [Fisher 1915; Fisher 1921].
- − It measures only the linear part of the dependence (toys B, E). It changes under monotone transformations such as a
  calibration, and its attainable range depends on the margins [Embrechts et al. 2002]. Its influence function is
  unbounded: 0.1 % outliers move it from 0.60 to 0.50 (toy D) [Devlin et al. 1975]. Very different data can give the
  same r [Anscombe 1973].
- Further reading: [Rodgers & Nicewander 1988].

### Spearman ρ_S `spearman`
Pearson correlation of the ranks [Spearman 1904]. Gaussian equivalent: 2 sin(πρ_S/6), exact only for a gaussian copula
[Kruskal 1958] (toy C).
- \+ Invariant under monotone transformations of either variable; bounded influence [Croux & Dehon 2010]; O(n log n).
- − Sees only monotone dependence (toy E). For normal data, its independence test has an asymptotic relative efficiency of
  9/π² ≈ 0.91 relative to Pearson [Kendall & Gibbons 1990]. Fisher-z variance ≈ (1 + ρ_S²/2)/(n − 3)
  [Bonett & Wright 2000].

### Kendall τ_b `kendall`
(concordant − discordant pairs) / number of pairs, with the τ_b correction for ties [Kendall 1938; Kendall 1945];
O(n log n) [Knight 1966]. Gaussian equivalent: sin(πτ/2), exact for **every elliptical distribution**, not only the
normal [Lindskog et al. 2003] (toy C: 0.598).
- \+ Simple meaning: P(concordant) − P(discordant). The most robust of the rank correlations, and almost as efficient
  as Spearman [Croux & Dehon 2010]. Handles ties.
- − Sees only monotone dependence. The raw value is numerically smaller than r and needs the conversion. Fisher-z
  variance ≈ 0.437/(n − 4) [Fieller et al. 1957].
- Further reading for both rank correlations: [Kendall & Gibbons 1990].

### Gaussian rank (normal scores) `gaussrank`
Pearson correlation of the normal scores Φ⁻¹(rank/(n + 1)) [van der Waerden 1952; Boudt et al. 2012]. It estimates the
gaussian copula ρ directly, whatever the margins.
- \+ Asymptotically as efficient as Pearson for normal data [Klaassen & Wellner 1997]. Invariant under monotone
  transformations. Breakdown point above 12 % [Boudt et al. 2012].
- − Exact only for a gaussian copula (toy C: 0.584). Its influence function is unbounded, though it grows slowly
  (toy D: 0.582) [Boudt et al. 2012].

### Biweight midcorrelation `biweight` (replicas only)
Pearson correlation around the medians, with every value weighted by Tukey's biweight (1 − u²)², where
u = (x − median) / (9 MAD) [Mosteller & Tukey 1977; Wilcox 2012]; the formula follows [Langfelder & Horvath 2012]. For
normal data it is about 1 % below ρ because the biweight is not linear. The gaussian equivalent therefore inverts the
exact bivariate-normal curve (`biweight_bivariate_normal`, computed with gaussian quadrature).
- \+ A robust Pearson on the raw scale. Pearson ≠ biweight means a few replicas drive Pearson (toy D: 0.504 vs 0.600),
  while Pearson ≠ the rank estimators can also come from non-normal margins.
- − Not invariant under monotone transformations; depends on the constant c = 9. Not used per event: P(B) and ω are
  bounded, so there are no outliers.

### Correlation ratio η `eta_given_this`, `eta_given_compare` (per event only)
η²(y|x) = Var(E[y|x]) / Var(y), with E[y|x] estimated as the mean of y in 100 bins of x with equal numbers of events
[K. Pearson 1905]. η ≥ |r|, with equality if and only if E[y|x] is linear [Blakeman 1905; Fisher 1925; Kendall & Stuart].
η = |ρ| for normal data. η is not symmetric, so both directions are stored ('this' = labels[1], 'compare' = labels[0]).
- \+ Direct test of linearity: η² − r² is the share of the variance of y explained by the non-linear part of E[y|x].
- − Only the conditional mean is tested. The binning limits the resolution to about 0.001 here (toy A). With heavy tails
  the wide outer bins make η too small (toy C: 0.568 < 0.605); P(B) and ω are bounded, so this does not matter here.

### Distance correlation `dcor` (per event only)
Correlation of the double-centred matrices of pairwise distances [Székely, Rizzo & Bakirov 2007]; it is 0 if and only if
x and y are independent. Gaussian equivalent: inverts dCor² = (ρ arcsin ρ + √(1 − ρ²) − ρ arcsin(ρ/2) − √(4 − ρ²) + 1)
/ (1 + π/3 − √3) of the bivariate normal [Székely et al. 2007] (checked with toy A), with the sign of Pearson.
- \+ Sees any dependence, including non-monotone (toy E: 0.52, where all rank measures give 0). No tuning. Computed
  exactly in O(n log² n) with a merge-sort scheme in the spirit of [Huo & Székely 2016; Chaudhuri & Hu 2019], about 1 s
  for 3·10⁵ events instead of an n × n matrix.
- − No sign; not invariant under monotone transformations (toy B: 0.574, between Pearson and the copula ρ); a less
  intuitive scale. It equals HSIC with a distance-induced kernel [Sejdinovic et al. 2013].
- Further reading: [Székely & Rizzo 2009; Székely & Rizzo 2023].

### Information coefficient r_I `infocoef` (per event only)
r_I = √(1 − e^(−2I)) of the mutual information I [Linfoot 1957]. I is estimated with the k-nearest-neighbour estimator
(k = 3) of [Kraskov et al. 2004] on the normal scores. For normal data I = −½ ln(1 − ρ²) [Cover & Thomas 2006], so
r_I = |ρ|. I is invariant under monotone transformations, so r_I = |ρ| for every gaussian copula (toy B: 0.600).
- \+ The most general measure: 0 if and only if x and y are independent, on the |ρ| scale, and free of the margins.
- − An estimate with bias and variance: a small positive bias for weak dependence (toy A: 0.602), and k-NN estimators
  underestimate very strong dependence [Gao et al. 2015]. No sign; about 1 s for 3·10⁵ events. It exceeds |ρ| if the
  dependence is stronger than gaussian (toy C, t copula: 0.639).
- − k-NN estimators need distinct points. Events drawn several times by the bootstrap would be each other's nearest
  neighbours: without countermeasure r_I rose from 0.67 to 0.97 on bootstrap samples of Bd2JpsiKst. Therefore only
  the distinct events of a sample are used, about 63 % of them. The bootstrap spread of r_I is then that of a
  subsample without replacement, about 25 % smaller than a true bootstrap spread (√(1/0.632 − 1) ≈ 0.76).

### Not implemented, for further reading
- Chatterjee's ξ [Chatterjee 2021]: asymmetric and → 1 if and only if y is a function of x, but has low power for
  monotone or linear relations [Shi et al. 2022].
- Hoeffding's D [Hoeffding 1948]: a rank test of independence that also sees non-monotone dependence.
- HSIC [Gretton et al. 2005]: kernel dependence measure; the distance correlation is a special case
  [Sejdinovic et al. 2013].
- MIC [Reshef et al. 2011]: its equitability claim is disputed, and it has low power [Kinney & Atwal 2014;
  Simon & Tibshirani 2014].
- φ coefficient / Cohen's κ of the tag decisions [Yule 1912; Cohen 1960]: agreement of the decisions only.
- Copulas and the pitfalls of linear correlation in general: [Embrechts et al. 2002; Nelsen 2006].

## References
- Anscombe, F. J. (1973). Graphs in statistical analysis. *The American Statistician* 27(1), 17–21.
- Blakeman, J. (1905). On tests for linearity of regression in frequency distributions. *Biometrika* 4(3), 332–350.
- Bonett, D. G., Wright, T. A. (2000). Sample size requirements for estimating Pearson, Kendall and Spearman correlations. *Psychometrika* 65(1), 23–28.
- Boudt, K., Cornelissen, J., Croux, C. (2012). The Gaussian rank correlation estimator: robustness properties. *Statistics and Computing* 22(2), 471–483.
- Chatterjee, S. (2021). A new coefficient of correlation. *Journal of the American Statistical Association* 116(536), 2009–2022.
- Chaudhuri, A., Hu, W. (2019). A fast algorithm for computing distance correlation. *Computational Statistics & Data Analysis* 135, 15–24.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement* 20(1), 37–46.
- Cover, T. M., Thomas, J. A. (2006). *Elements of Information Theory*, 2nd ed. Wiley.
- Croux, C., Dehon, C. (2010). Influence functions of the Spearman and Kendall correlation measures. *Statistical Methods & Applications* 19(4), 497–515.
- Devlin, S. J., Gnanadesikan, R., Kettenring, J. R. (1975). Robust estimation and outlier detection with correlation coefficients. *Biometrika* 62(3), 531–545.
- Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Embrechts, P., McNeil, A., Straumann, D. (2002). Correlation and dependence in risk management: properties and pitfalls. In M. Dempster (ed.), *Risk Management: Value at Risk and Beyond*, Cambridge University Press, 176–223.
- Fieller, E. C., Hartley, H. O., Pearson, E. S. (1957). Tests for rank correlation coefficients. I. *Biometrika* 44(3/4), 470–481.
- Fisher, R. A. (1915). Frequency distribution of the values of the correlation coefficient in samples from an indefinitely large population. *Biometrika* 10(4), 507–521.
- Fisher, R. A. (1921). On the "probable error" of a coefficient of correlation deduced from a small sample. *Metron* 1, 3–32.
- Fisher, R. A. (1925). *Statistical Methods for Research Workers*. Oliver & Boyd.
- Gao, S., Ver Steeg, G., Galstyan, A. (2015). Efficient estimation of mutual information for strongly dependent variables. *Proceedings of AISTATS*, PMLR 38, 277–286.
- Gebelein, H. (1941). Das statistische Problem der Korrelation als Variations- und Eigenwertproblem und sein Zusammenhang mit der Ausgleichsrechnung. *ZAMM* 21(6), 364–379.
- Gretton, A., Bousquet, O., Smola, A., Schölkopf, B. (2005). Measuring statistical dependence with Hilbert-Schmidt norms. *Algorithmic Learning Theory*, LNCS 3734, 63–77.
- Hoeffding, W. (1948). A non-parametric test of independence. *Annals of Mathematical Statistics* 19(4), 546–557.
- Huo, X., Székely, G. J. (2016). Fast computing for distance covariance. *Technometrics* 58(4), 435–447.
- Kendall, M. G. (1938). A new measure of rank correlation. *Biometrika* 30(1/2), 81–93.
- Kendall, M. G. (1945). The treatment of ties in ranking problems. *Biometrika* 33(3), 239–251.
- Kendall, M. G., Gibbons, J. D. (1990). *Rank Correlation Methods*, 5th ed. Edward Arnold.
- Kendall, M. G., Stuart, A. *The Advanced Theory of Statistics*, Vol. 2: Inference and Relationship. Griffin.
- Kinney, J. B., Atwal, G. S. (2014). Equitability, mutual information, and the maximal information coefficient. *PNAS* 111(9), 3354–3359.
- Klaassen, C. A. J., Wellner, J. A. (1997). Efficient estimation in the bivariate normal copula model: normal margins are least favourable. *Bernoulli* 3(1), 55–77.
- Knight, W. R. (1966). A computer method for calculating Kendall's tau with ungrouped data. *Journal of the American Statistical Association* 61(314), 436–439.
- Kraskov, A., Stögbauer, H., Grassberger, P. (2004). Estimating mutual information. *Physical Review E* 69, 066138.
- Kruskal, W. H. (1958). Ordinal measures of association. *Journal of the American Statistical Association* 53(284), 814–861.
- Lancaster, H. O. (1957). Some properties of the bivariate normal distribution considered in the form of a contingency table. *Biometrika* 44(1/2), 289–292.
- Langfelder, P., Horvath, S. (2012). Fast R functions for robust correlations and hierarchical clustering. *Journal of Statistical Software* 46(11), 1–17.
- Lindskog, F., McNeil, A., Schmock, U. (2003). Kendall's tau for elliptical distributions. In G. Bol et al. (eds.), *Credit Risk: Measurement, Evaluation and Management*, Physica-Verlag, 149–156.
- Linfoot, E. H. (1957). An informational measure of correlation. *Information and Control* 1(1), 85–89.
- Mosteller, F., Tukey, J. W. (1977). *Data Analysis and Regression*. Addison-Wesley.
- Nelsen, R. B. (2006). *An Introduction to Copulas*, 2nd ed. Springer.
- Pearson, K. (1895). Notes on regression and inheritance in the case of two parents. *Proceedings of the Royal Society of London* 58, 240–242.
- Pearson, K. (1905). On the general theory of skew correlation and non-linear regression. *Drapers' Company Research Memoirs*, Biometric Series II. Dulau & Co.
- Rényi, A. (1959). On measures of dependence. *Acta Mathematica Academiae Scientiarum Hungaricae* 10, 441–451.
- Reshef, D. N. et al. (2011). Detecting novel associations in large data sets. *Science* 334(6062), 1518–1524.
- Rodgers, J. L., Nicewander, W. A. (1988). Thirteen ways to look at the correlation coefficient. *The American Statistician* 42(1), 59–66.
- Sejdinovic, D., Sriperumbudur, B., Gretton, A., Fukumizu, K. (2013). Equivalence of distance-based and RKHS-based statistics in hypothesis testing. *Annals of Statistics* 41(5), 2263–2291.
- Shi, H., Drton, M., Han, F. (2022). On the power of Chatterjee's rank correlation. *Biometrika* 109(2), 317–333.
- Simon, N., Tibshirani, R. (2014). Comment on "Detecting novel associations in large data sets" by Reshef et al. arXiv:1401.7645.
- Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology* 15(1), 72–101.
- Székely, G. J., Rizzo, M. L., Bakirov, N. K. (2007). Measuring and testing dependence by correlation of distances. *Annals of Statistics* 35(6), 2769–2794.
- Székely, G. J., Rizzo, M. L. (2009). Brownian distance covariance. *Annals of Applied Statistics* 3(4), 1236–1265.
- Székely, G. J., Rizzo, M. L. (2023). *The Energy of Data and Distance Correlation*. CRC Press.
- van der Waerden, B. L. (1952). Order tests for the two-sample problem and their power. *Indagationes Mathematicae* 14, 453–458.
- Wilcox, R. R. (2012). *Introduction to Robust Estimation and Hypothesis Testing*, 3rd ed. Academic Press.
- Yule, G. U. (1912). On the methods of measuring association between two attributes. *Journal of the Royal Statistical Society* 75(6), 579–652.
