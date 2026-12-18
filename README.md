# Defensive Threat Funneling (DTF)

[Launch Live Dashboard](https://dtf-analytics-m8ejy2ykydea46rrzsuhdb.streamlit.app/)

**Analytics Cup 2.0 Â· Basketball Â· Brian Lawrence**

Good defense is not limited to steals, blocks and contested shots. It can also reshape where the ball handler moves, which actions become available and how valuable the resulting location is. DTF is a tracking-based framework for studying that process before a shot occurs.

## Method

Using SkillCorner's 2025â€“26 Liga Endesa ACB data, I synchronized tracking with dynamic events, normalized attacking direction and sampled the tracking at 5 Hz. The analysis contains 91,918 ball-handler observations across ten games. The primary movement study evaluates 5,918 non-overlapping, two-second continuing-touch windows using five game-grouped folds.

**1. Value the floor.** Expected shot value (ESV) combines estimated make probability and shot value. Free-throw rewards and other terminal outcomes are handled separately. I estimate a 10 Ã— 5 spatial expected-threat (xT) surface from carry, transfer and terminal transitions:

`V = r + M V`

Transition and terminal rewards are discounted by elapsed time using a four-second half-life; two-, six- and eight-second alternatives test sensitivity. Fold-specific reward models and transition estimates use training games only.

**2. Measure funneling.** Offensive-only models use position, velocity and clock context. Defense-aware models additionally observe nearest and second-nearest defender distance, pressure, defensive angle, lane occupancy and closing velocity. Logistic regression, random forest and XGBoost predict the next-location distribution over 50 cells.

`DTF = (p_off âˆ’ p_def) Â· V`

Positive DTF means that incorporating defensive information lowers the predicted destination threat. Unlike displacement alone, the statistic values the entire redistribution of probability, and not simply the most probable endpoint. Three classifiers form an equal-weight consensus.

**3. Personalize the threat.** Regional shooting profiles, shrunk toward league averages, modify scoring rewards while retaining population transition dynamics. Personalized DTF (PDTF) replaces the population surface with an attacker-specific surface. PSA = PDTF âˆ’ DTF quantifies the resulting valuation adjustment.

**4. Measure complementary effects.** The action model separately predicts continuation, pass, shot, turnover and stoppage over two seconds. Shot quality suppression (SQS) compares shot value at observed defender distance with a contextual reference distance. These modules address different outcomes and are intentionally not combined into a single rating.

## Results

| Evaluation | Held-out result |
|---|---|
| Movement endpoint prediction | XGBoost with defense: 7.02 ft mean error, vs. 10.95 ft constant velocity (35.9% reduction) |
| Destination distribution | Defense-aware random forest log loss 2.018 vs. 2.465 spatial-frequency baseline |
| Action prediction | Defense-aware XGBoost log loss 0.827 vs. 0.926 contextual baseline |
| Consensus DTF | âˆ’0.000573 discounted expected points; game-cluster 95% interval [âˆ’0.001309, +0.000147] |
| Personalization | 1,250 directly detected individual-interaction windows; mean absolute PSA 0.000944 |
| Shot quality suppression | Tight pressure: +0.04864 expected points per shot, based on 428 of 1,257 reliable-reference shots |

Adding defensive information improves predictive performance, but the aggregate funneling estimate is close to zero and its uncertainty interval crosses zero. Cross-model disagreement is substantial: only 52.8% of windows share a unanimous DTF direction. Personalized estimates produce small overall adjustments. The useful output is therefore a contextual diagnostic, not a universal defensive score.

## Coaching application

The Streamlit explorer shows offensive and defense-aware probability maps, contributions to DTF, pressure-stratified action shifts, personalized values, shot quality and coverage-aware defender profiles. Seventy illustrative tactical cases connect the metrics to individual tracking windows. Coaches can investigate which predicted movement options change and whether those options lead to more or less valuable locations.

## Reproduce and run

**Instant public demo (no competition data needed):**

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app automatically opens a demonstration with published aggregate findings and a clearly labelled fictional interactive example if local research exports are absent. It does not load actual tracking, fitted models or player profiles in this mode.

**Full research mode:**

The repository separates the research workflow from the reusable metric functions and dashboard. The original notebook is available without embedded outputs; the portable replay notebook adapts the paths and removes runtime-recovery diagnostics.

1. Obtain the authorized SkillCorner dataset, including real Git LFS tracking files.
2. Follow [REPRODUCE.md](REPRODUCE.md) to regenerate the exports with `python scripts/reproduce.py --data-dir /path/to/authorized-dataset`, or run the portable notebook interactively.
3. Install the dashboard dependencies and launch:

```bash
python -m pip install -r requirements-dashboard.txt
python -m unittest discover -s tests -v
python scripts/verify_artifacts.py
python -m streamlit run app.py
```

Set `DTF_RESEARCH_DIR` to the generated `final_research` directory when using a non-default location. The dashboard runs locally against research exports and does not train models. Thirteen numerical unit tests (including four synthetic demo checks), artifact checks and the local application launch passed on the original exports. The adapted replay has not yet been independently rerun end-to-end.

## Limitations and open-source potential

Ten games cannot support definitive defender rankings. Defensive features are observational; offensive-only predictions are not hypothetical undefended outcomes. Continuing-touch selection, nearest-defender attribution, reference-distance choice, model disagreement and tracking uncertainty constrain interpretation. Season aggregates used for personalization may include held-out observations, so personalization is retrospective. Rare turnovers remain difficult to predict. The xT model values chance-level transitions rather than a full possession-level EPV process.

The reusable grid, Bellman solver and probability-difference metrics offer a starting point for a broader open-source defensive analytics toolkit. Future work should test more games, alternative grids, team-level attribution and strictly prospective personalization.

## Data and references

- [SkillCorner basketball open-data repository](https://github.com/SkillCorner/opendata-basketball)
- [Karun Singh â€” Introducing Expected Threat](https://karun.in/)
- [Cervone et al. â€” A Multiresolution Stochastic Process Model for Predicting Basketball Possession Outcomes](https://arxiv.org/abs/1408.0777)

The project is independently developed using the provided data. Competition datasets, derived row-level exports and model checkpoints are excluded from this source repository. The project license does not grant rights to third-party data.

