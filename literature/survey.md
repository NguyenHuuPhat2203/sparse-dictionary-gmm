# Literature survey: household behaviour mining on London smart meters with sparse dictionary learning and GMM

Scope: Low Carbon London (LCL) half-hourly household data -> daily 48-point curves -> non-negative sparse dictionary ("activity atoms") -> (a) GMM clustering vs k-means on raw profiles, (b) classification of ACORN group / tariff, (c) association rules over active atoms + context.
Every source below was checked against a primary page (DOI resolver, publisher/JMLR/NeurIPS/Nature/Springer, dblp, official dataset page). BibTeX is in `../latex/references.bib` (CrossRef/doi.org content negotiation where a DOI exists). "Abstract-level" means only the abstract/landing page was read.

## 0. Course textbook
- [han2022datamining](han2022datamining.md) (2022): Han, Pei, Tong, Data Mining: Concepts and Techniques, 4th ed. (syllabus reference [1]); cited for standard methods (boxplot outlier rule, classifier evaluation). Publisher page only, no DOI.

## 1. Smart meter data analytics (reviews)
- [wang2019review](wang2019review.md) (2019): application-oriented review: load analysis, forecasting, management; privacy as a trend.

## 2. Load profiling and household segmentation by clustering
- [chicco2012clustering](chicco2012clustering.md) (2012): overview of clustering for load patterns plus validity indices; outlier-isolating methods do best.
- [ward1963hierarchical](ward1963hierarchical.md) (1963): Ward's agglomerative hierarchical clustering (minimum increase of the within-group sum of squares); the third clustering algorithm (E3f). Metadata only.
- [kwac2014household](kwac2014household.md) (2014): segmentation via a load-shape dictionary encoding, five lifestyle segmentations (closest prior art).
- [mcloughlin2015clustering](mcloughlin2015clustering.md) (2015): segment before aggregating; dimension reduction.
- [rhodes2014clustering](rhodes2014clustering.md) (2014): k-means seasonal profiles for 103 Austin homes, links to survey answers.
- [haben2016analysis](haben2016analysis.md) (2016): finite mixture model clustering, ten groups, bootstrap reliability test.

## 3. Sparse coding / dictionary learning on load data
- [wang2017sparse](wang2017sparse.md) (2017): K-SVD on load profiles (Irish data), partial usage patterns, SVM on codes.
- [yu2016sparse](yu2016sparse.md) (2016): sparse-code features improve household load forecasting (5,000 households).
- [kolter2010energy](kolter2010energy.md) (2010) and [elhamifar2015energy](elhamifar2015energy.md) (2015): sparse coding / dictionaries for appliance disaggregation (NILM).

## 4. Sparse coding / dictionary learning methods
- [olshausen1996emergence](olshausen1996emergence.md) (1996): origin of learned sparse codes.
- [aharon2006ksvd](aharon2006ksvd.md) (2006): K-SVD.
- [mairal2010online](mairal2010online.md) (2010): online dictionary learning, NMF, sparse PCA.
- [hoyer2004nmf](hoyer2004nmf.md) (2004): NMF with sparseness constraints (non-negative + sparse atoms).
- [tibshirani1996lasso](tibshirani1996lasso.md) (1996), [efron2004lars](efron2004lars.md) (2004): L1 coding and LARS solver.

## 5. GMM / model-based clustering
- [dempster1977em](dempster1977em.md) (1977): EM.
- [fraley2002modelbased](fraley2002modelbased.md) (2002): model-based clustering, covariance structures, BIC (abstract-level only; see its notes).
- [fraley2007bayesian](fraley2007bayesian.md) (2007): MAP/priors against singular covariances.
- [schwarz1978bic](schwarz1978bic.md) (1978): BIC.
- [biernacki2000icl](biernacki2000icl.md) (2000): ICL criterion for choosing the number of clusters (used in E3).
- [hathaway1985constrained](hathaway1985constrained.md) (1985): unconstrained normal-mixture ML is ill-posed; constrained formulation (E3b discussion).
- [pedregosa2011sklearn](pedregosa2011sklearn.md) (2011): scikit-learn (software used for every model).

## 6. Inferring household characteristics and privacy
- [beckel2014revealing](beckel2014revealing.md) (2014): 18 characteristics from 4,232 Irish households, >70% accuracy for many.
- [viegas2016classification](viegas2016classification.md) (2016): cluster then classify new customers using survey + meter data.
- [hopf2018enhancing](hopf2018enhancing.md) (2018): 133 features incl. weather, Random Forest, up to 95% accuracy.
- [molina2010private](molina2010private.md) (2010): meter data leaks household activities (privacy).
- [beis2018dapf](beis2018dapf.md) (2018): GB rules: half-hourly data only with opt-in consent; marketing use needs explicit consent.

## 7. Association rule mining
- [agrawal1994fast](agrawal1994fast.md) (1994): Apriori family.
- [han2000mining](han2000mining.md) (2000): FP-growth.
- [fan2015temporal](fan2015temporal.md) (2015): temporal association rules on building energy data.
- [singh2019mining](singh2019mining.md) (2019): frequent pattern mining on household smart meter data.

## 8. LCL dataset and dynamic time-of-use trial
- [ukpn2022smartmeter](ukpn2022smartmeter.md): official London Datastore page.
- [jeanmidev2019kaggle](jeanmidev2019kaggle.md): Kaggle mirror (ACORN details, Dark Sky weather).
- [schofield2015ukds7857](schofield2015ukds7857.md): UK Data Service user guide for the trial data.
- [schofield2014a3](schofield2014a3.md): LCL Report A3 (trial analysis, ACORN grouping).
- [caci2024acorn](caci2024acorn.md): ACORN classification (CACI).

## 9. Clustering validation and stability
- [rousseeuw1987silhouettes](rousseeuw1987silhouettes.md) (1987): silhouette.
- [hubert1985comparing](hubert1985comparing.md) (1985): adjusted Rand index.
- [vonluxburg2010stability](vonluxburg2010stability.md) (2010): clustering stability.

## Gaps / what has not been done
Claims are limited to the sources above; "not found" means not found among them, not a proof of absence.
1. Sparse dictionary learning of load curves (Wang 2017, Yu 2016) used K-SVD without a non-negativity constraint and evaluated compression, SME-vs-residential classification or forecasting; none of the read abstracts evaluates ACORN-group classification from sparse codes.
2. Clustering studies in this set use k-means (Rhodes) or a mixture model on hand-chosen attributes (Haben); we found none clustering households with a GMM on learned sparse codes, and none comparing that to k-means on raw profiles.
3. Household-characteristic inference (Beckel, Hopf) uses hand-crafted features on Irish CER or other data; learned sparse-atom features are not compared. The abstracts do not report LCL; ACORN prediction is not found.
4. Association rules on smart meter data (Singh 2019) focus on appliance co-occurrence; rules over learned behavioural atoms plus weekday/season/temperature context were not found.
5. GMM issues on sparse, near-degenerate features (singular covariances, choice of K by BIC, stability) are covered by general statistics (Fraley and Raftery, von Luxburg) but not by the energy papers read.
6. LCL-specific: the dToU price response is analysed in the trial reports (Schofield 2014) but mining behavioural atoms and ACORN structure from the 2011-2014 data is not covered there.

## Facts about the LCL dataset
Only numbers read on the cited pages are listed.

| Fact | Value | Source (URL) |
|---|---|---|
| Households | 5,567 (London households in the UKPN-led LCL project) | https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d ; https://doc.ukdataservice.ac.uk/doc/7857/mrdoc/pdf/7857_userguide.pdf |
| Date range | November 2011 to February 2014; trial year 2013; many households ~6 months before and ~2 months after | same two pages |
| Interval / unit | half-hourly; kWh per half hour | London Datastore page |
| Size | ~167 million rows; CSV ~10 GB unzipped; zip 764.54 MB | London Datastore page |
| Provider | UK Power Networks (lead partner); trial design/analysis Imperial College London; retail tariff by EDF Energy | London Datastore page; UKDS user guide |
| Licence | Creative Commons Attribution (London Datastore); Kaggle field: "Database: Open Database, Contents: (c) Original Authors"; UKDS release is Safeguarded Access, registration required, no third-party sharing | London Datastore page; https://www.kaggle.com/api/v1/datasets/view/jeanmidev/smart-meters-in-london ; UKDS user guide |
| Sample | recruited as balanced sample representative of Greater London; CACI Acorn used to steer recruitment | London Datastore page; UKDS user guide |
| dToU households | ~1,100 (Datastore); 1,122 in group D, 4,545 in group N (UKDS); after validation in UKDS release: 1,025 D and 4,173 N | London Datastore page; UKDS user guide |
| dToU prices | High 67.20p/kWh, Normal 11.76p/kWh, Low 3.99p/kWh; all non-ToU customers on flat 14.228p/kWh | London Datastore page (UKDS gives GBP0.6720/0.1176/0.0390) |
| dToU period | throughout calendar year 2013; trial day starts 5am | London Datastore page; UKDS user guide |
| Price signalling | day ahead, via smart-meter In-Home Display (IHD) or SMS text message | London Datastore page; UKDS user guide |
| Events | 93 supply-balancing events; constraint-management events at weekday 7-10am and 5-11pm peaks, weekend 10am-2pm | UKDS user guide |
| Tariff schedule | provided in the Datastore as Tariffs.xlsx (2013) | London Datastore page |
| ACORN groups | LCL report A3 defines Affluent = Acorn groups A-E, Comfortable = F-J, Adversity = K-Q (three socio-economic classes); Kaggle `informations_households.csv` holds each household's acorn group and tariff | https://spiral.imperial.ac.uk/server/api/core/bitstreams/b056b88a-d7bd-4cd6-b486-e50620e2e6b6/content ; Kaggle API description |
| Missing data | no more than 3.4% missing in any half-hour period, mean 0.17% (sd 0.11%) in 2013; median 1 hour missing per household, 80% of households under 10 hours; no structure discernible | UKDS user guide; Report A3 (URL above) |
| Cleansing in A3 | removed households with non-standard tariffs (e.g. Economy 7), multiple meters, incomplete trial year, or >50 hours missing (11% excluded); dTOU group then 922 households | Report A3 |
| Kaggle mirror files | 19 files: informations_households.csv, halfhourly_dataset.zip, daily_dataset.zip (min/max/mean/median/sum/std and count per day), acorn_details.csv, weather_daily_darksky.csv, weather_hourly_darksky.csv | Kaggle API description |
| Weather | collected by the Kaggle uploader from the Dark Sky API for London (not part of the official UKPN release) | Kaggle API description |
| Timestamps (UKDS release) | GMT stamp at the end of each half-hour | UKDS user guide |
| Survey data | appliance survey 1,870 (group N) + 990 (group D) submissions; attitudes survey 714 (group D) | UKDS user guide |

Unverified items (not found on any page read; check in the data itself): the literal "Null" strings in consumption columns of the Datastore/Kaggle CSV; the exact spelling and number of ACORN labels in Kaggle's `Acorn`/`Acorn_grouped` columns (the 'Affluent/Comfortable/Adversity' grouping is verified only for report A3); whether Kaggle timestamps are GMT or local time; the unusual-ownership survey question was omitted from the UKDS release because of validity concerns (UKDS user guide).
