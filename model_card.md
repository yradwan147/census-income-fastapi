# Model Card — Census Income Classifier

## Model details
- **Architecture:** scikit-learn `RandomForestClassifier`
  (`n_estimators=200`, `max_depth=14`, `min_samples_leaf=4`, `random_state=42`).
- **Training script:** `starter/train_model.py`. Loads `data/census_clean.csv`,
  splits 80/20, processes categorical features with one-hot encoding and the
  label with `LabelBinarizer`, fits the random forest, and pickles
  `model/{model.pkl, encoder.pkl, lb.pkl}`.
- **Owner:** Yousef Radwan (built for the Udacity ML DevOps Nanodegree, Course 4).
- **Version:** v1.0 (May 2026).

## Intended use
- **Primary use:** demonstration of an ML pipeline with FastAPI deployment;
  given a US-census record, predict whether the individual earns above or below
  $50 000 per year.
- **Out-of-scope:** any high-stakes decision (lending, hiring, benefits) —
  the model encodes biases from the original UCI Adult dataset and was not
  built for production decisions.

## Training data
- Source: UCI Adult / Census Income dataset (`data/census.csv`, cleaned to
  `data/census_clean.csv` — column-name whitespace stripped).
- Size: 32 561 records × 14 features.
- Categorical features: `workclass, education, marital-status, occupation,
  relationship, race, sex, native-country`.
- Continuous features: `age, fnlgt, education-num, capital-gain,
  capital-loss, hours-per-week`.
- Label: `salary` (`>50K` / `<=50K`).

## Evaluation data
- 20% random holdout from the same dataset (random_state=42), processed with
  the encoder fitted on the training fold.

## Metrics
On the held-out 20% test split:
- **Precision:** 0.792
- **Recall:** 0.565
- **F1:** 0.660

Per-slice metrics for every value of every categorical feature are written
to `slice_output.txt` by the training script. Highlights:
- The model performs best on majority slices (e.g. `race=White`,
  `native-country=United-States`).
- Performance is noticeably weaker on small slices and on slices known to be
  under-represented in the training data — a known limitation of this dataset.

## Ethical considerations
The Adult/Census Income dataset contains protected-class attributes (`race`,
`sex`, `native-country`). The classifier's accuracy varies meaningfully
across these slices (see `slice_output.txt`). Do **not** deploy this model
for any decision affecting individuals.

## Caveats and recommendations
- The label (`>50K`) is from 1994 dollars — train data, not 2026.
- The cleaned CSV strips leading whitespace from column names and values; if
  you regenerate the dataset, run `train_model.py` again so encoder/LB stay
  in sync.
- For a more robust model, consider fairness-aware reweighting or post-hoc
  calibration on the protected slices.
