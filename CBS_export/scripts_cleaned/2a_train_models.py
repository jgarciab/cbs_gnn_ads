s# %%
"""
This script imputes, scales, and normalizes data to feed into machine learning (ML) models.
It performs the following steps:
    1. Load raw sample data.
    2. Compute additional variables (e.g. log transforms).
    3. Preprocess features with a ColumnTransformer pipeline.
    4. Impute missing values and adjust columns.
    5. Compute descriptive statistics.
    6. Group features into thematic sets.
    7. Define functions for model training and hyperparameter tuning.
    8. Train and save several ML models.
    9. Prepare data for mediation analysis.

"""

# %%
# =============================================================================
# Section 1: Imports and Setup
# =============================================================================
import os
import pickle
from typing import Any, Dict, List, Tuple, Union, Optional

import numpy as np
import pandas as pd
import polars as pl

# Modeling and evaluation packages
import optuna
from optuna.visualization import (
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_contour,
    plot_param_importances,
    plot_slice,
    plot_edf,
)
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (accuracy_score, classification_report,
                             matthews_corrcoef, roc_auc_score, log_loss,
                             average_precision_score)
from sklearn.model_selection import (train_test_split, cross_val_score)
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import (StandardScaler, OneHotEncoder, MinMaxScaler,
                                   QuantileTransformer)
from sklearn.compose import ColumnTransformer

# Custom modules
import config as f

# %%
# =============================================================================
# Section 2: Data Preprocessing & Feature Engineering
# =============================================================================
# Load the sample data from the parquet file.
df_sample_p = pd.read_parquet(f.path_sample_model)

# Create a new column: log transform of school urbanity.
df_sample_p["log_school_urbanity"] = np.log(df_sample_p["school_urbanity"])
print(df_sample_p.head())

# Define feature groups.
categorical_features: List[str] = [
    "ind_univ_advies_cat",
    "ind_migration_background",
    "gem_gemeente",
    "school_denominatie",
]
continuous_features: List[str] = [
    "ind_cito_score",
    "school_class_size",
    "school_mean_class_size",
    "log_school_urbanity",
]
# These features will be scaled to 0-1 (e.g. ranks).
other_features: List[str] = [
    "grandparents_n_known",
    "house_n_income",
    "siblings_n_known",
    "ind_birth_year",
    "ind_migration_generation",
]
# These features will be passed through without modification.
identity_features: List[str] = [
    "neig_mean_income_rank",
    "neig_std_income_rank",
    "school_mean_income_rank",
    "school_std_income_rank",
    "school_mean_parents_with_income",
    "school_mean_wpogewicht",
    "school_std_wpogewicht",
    "house_mean_income_rank",
    "house_sum_income_rank",
    "grandparents_same_gemeente",
    "grandparents_max_income_rank",
    "grandparents_min_income_rank",
    "parent_father_known",
    "parent_mother_known",
    "parent_father_income_rank",
    "parent_mother_income_rank",
    "parent_father_educ_univ",
    "parent_mother_educ_univ",
    "ind_test_taken",
    "ind_wpogewicht",
    "ind_sbo",
    "ind_disability_binary",
    "ind_gender_male",
    "neig_mean_educ",
    "neig_std_educ",
]

# Define a preprocessing pipeline using ColumnTransformer.
pipe_preprocessing = ColumnTransformer(
    transformers=[
        ("continuous", StandardScaler(), continuous_features),
        (
            "categorical",
            OneHotEncoder(handle_unknown="infrequent_if_exist", drop="if_binary", min_frequency=0.005),
            categorical_features,
        ),
        ("minmax", MinMaxScaler(), other_features),
        ("other", "passthrough", identity_features),
    ],
    sparse_threshold=0,
)

# Fit and transform the data.
values = pipe_preprocessing.fit_transform(df_sample_p)
df_sample_p_proc = pd.DataFrame(values, columns=pipe_preprocessing.get_feature_names_out())

# Add outcome and identifier columns.
df_sample_p_proc["ind_outcome"] = df_sample_p["ind_outcome"]
df_sample_p_proc["RINPERSOON"] = df_sample_p["RINPERSOON"]
df_sample_p_proc["RINPERSOONS"] = df_sample_p["RINPERSOONS"]

# Clean up column names.
df_sample_p_proc.columns = [_.replace("__", "_") for _ in df_sample_p_proc.columns]

# Save preprocessed data.
df_sample_p_proc.to_parquet(f.path_sample_for_models_preproc, index=False)

# %%
# =============================================================================
# Section 3: Data Imputation (for consistency between models)
# =============================================================================
# Load the preprocessed data.
df_sample_p_proc = pd.read_parquet(f.path_sample_for_models_preproc)

# Impute and create missingness indicators for parental education.
df_sample_p_proc["other_parent_educ_univ"] = df_sample_p_proc[
    ["other_parent_father_educ_univ", "other_parent_mother_educ_univ"]
].max(axis=1)
df_sample_p_proc["other_parent_educ_univ_missing"] = np.isnan(
    df_sample_p_proc["other_parent_educ_univ"]
).astype(int)
df_sample_p_proc["other_parent_educ_univ"] = df_sample_p_proc["other_parent_educ_univ"].fillna(0)

# Impute missing parental education for father and mother.
df_sample_p_proc["other_parent_father_educ_univ_missing"] = np.isnan(
    df_sample_p_proc["other_parent_father_educ_univ"]
).astype(int)
df_sample_p_proc["other_parent_mother_educ_univ_missing"] = np.isnan(
    df_sample_p_proc["other_parent_mother_educ_univ"]
).astype(int)
df_sample_p_proc["other_parent_father_educ_univ"] = df_sample_p_proc[
    "other_parent_father_educ_univ"
].fillna(0)
df_sample_p_proc["other_parent_mother_educ_univ"] = df_sample_p_proc[
    "other_parent_mother_educ_univ"
].fillna(0)

# Impute missing continuous test scores.
df_sample_p_proc["continuous_ind_cito_score_missing"] = np.isnan(
    df_sample_p_proc["continuous_ind_cito_score"]
).astype(int)
df_sample_p_proc["continuous_ind_cito_score"] = df_sample_p_proc[
    "continuous_ind_cito_score"
].fillna(0)

# Fill in a few other columns with few missing values.
for col in [
    "other_ind_wpogewicht",
    "other_ind_gender_male",
    "other_house_mean_income_rank",
    "other_house_sum_income_rank",
    "minmax_house_n_income",
    "minmax_ind_birth_year",
    "minmax_ind_migration_generation",
    "other_school_std_wpogewicht",
    "other_school_mean_wpogewicht",
    "other_school_std_income_rank",
    "other_school_mean_income_rank",
    "other_school_mean_parents_with_income",
    "other_neig_std_educ",
    "other_neig_mean_educ",
    "other_neig_mean_income_rank",
    "other_neig_std_income_rank",
]:
    df_sample_p_proc[col] = df_sample_p_proc[col].fillna(0)

# Save imputed and processed data.
df_sample_p_proc.to_parquet(f.path_sample_for_models_preproc_imp, index=False)

# Load and show a preview.
df_sample_p_proc = pd.read_parquet(f.path_sample_for_models_preproc_imp)
print(df_sample_p_proc.head())

# %%
# =============================================================================
# Section 4: Descriptive Statistics
# =============================================================================
descriptive = df_sample_p_proc.describe(percentiles=[0.01, 0.5, 0.99]).T
descriptive["n"] = df_sample_p_proc.count(axis=0)
print(descriptive[["n", "mean", "std", "min", "1%", "50%", "99%", "max"]].sort_values(by="n"))

# %%
# =============================================================================
# Section 5: Group Features into Sets for Modeling
# =============================================================================
zero_p: List[str] = [
    "minmax_ind_birth_year",
    "minmax_ind_migration_generation",
    "other_ind_disability_binary",
    "other_ind_gender_male",
    "other_ind_sbo",
]
nuclear_p: List[str] = [
    "other_ind_wpogewicht",
    "other_parent_father_known",
    "other_parent_mother_known",
    "minmax_siblings_n_known",
    "other_parent_father_income_rank",
    "other_parent_mother_income_rank",
    "other_parent_father_educ_univ",
    "other_parent_mother_educ_univ",
    "other_parent_father_educ_univ_missing",
    "other_parent_mother_educ_univ_missing",
]
household_p: List[str] = [
    "minmax_house_n_income",
    "other_house_mean_income_rank",
    "other_house_sum_income_rank",
]
extended_p: List[str] = [
    "minmax_grandparents_n_known",
    "other_grandparents_same_gemeente",
    "other_grandparents_max_income_rank",
    "other_grandparents_min_income_rank",
]
school_p: List[str] = [
    "continuous_school_class_size",
    "continuous_school_mean_class_size",
    "other_school_mean_wpogewicht",
    "other_school_std_wpogewicht",
    "continuous_log_school_urbanity",
    "other_school_mean_parents_with_income",
    "other_school_mean_income_rank",
    "other_school_std_income_rank",
]
neig_p: List[str] = [
    "other_neig_mean_educ",
    "other_neig_std_educ",
    "other_neig_mean_income_rank",
    "other_neig_std_income_rank",
]

# %%
# =============================================================================
# Section 6: Model Training & Hyperparameter Tuning Functions
# =============================================================================
def create_preds(
    layers: Dict[str, List[str]],
    f_tuning: Any,
    path_predictions: str,
    n_trials: int = 100,
) -> None:
    """
    Create predictions incrementally by training models for each context layer.

    Parameters
    ----------
    layers : dict
        Dictionary mapping layer names to lists of variable names.
    f_tuning : function
        Hyperparameter tuning function that returns best parameters and a final model.
    path_predictions : str
        Path to save the predictions.
    n_trials : int, optional
        Number of trials for hyperparameter tuning (default is 100).

    Returns
    -------
    None
    """
    # List of features (across layers).
    all_vars: List[str] = []
    predictions: List[Any] = []
    predictions_prob: List[Any] = []
    d_best_params: Dict[str, Any] = {}
    
    for name_layer, var_list in layers.items():
        all_vars += var_list
        print(f"Current variables: {all_vars}")
        y = df_sample_p_proc["ind_outcome"]
        X = df_sample_p_proc[all_vars]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=64
        )
        best_params, final_model = f_tuning(X_train, y_train, name_layer, n_trials)
        d_best_params[name_layer] = best_params
        final_model.fit(X_train, y_train)
        
        # Evaluate the model.
        y_pred = final_model.predict(X_test)
        print(classification_report(y_test, y_pred))
        print("--" * 50)
        
        # Print feature importances.
        if isinstance(final_model, LogisticRegression):
            importances = sorted(zip(final_model.coef_[0], all_vars))[::-1]
            for imp in importances:
                print(f"{imp[1]}: {imp[0]}")
        else:
            result = permutation_importance(
                final_model, X_test, y_test, n_repeats=10, random_state=64, scoring="neg_log_loss"
            )
            importances = sorted(zip(result.importances_mean, all_vars))[::-1]
            for imp in importances:
                print(f"{imp[1]}: {imp[0]}")
                
        predictions.append(y_pred)
        predictions_prob.append(final_model.predict_proba(X_test))
    
    # Assemble prediction DataFrame.
    X_test["outcome"] = y_test
    for layer_name in layers.keys():
        X_test[layer_name] = predictions.pop(0)
    for layer_name in layers.keys():
        X_test[f"{layer_name}_prob"] = predictions_prob.pop(0)[:, 1]
    
    # Create a baseline prediction.
    baseline = np.random.rand(len(X_test))
    X_test["baseline"] = (baseline > np.mean(y_train)).astype(int)
    X_test["baseline_prob"] = baseline
    X_test = X_test.sort_index()
    print(d_best_params)
    X_test.to_parquet(path_predictions, index=False)


def hyperparameter_tuning_lm(
    X_train: pd.DataFrame, y_train: pd.Series, name_layer: str, n_trials: int = 100
) -> Tuple[Any, LogisticRegression]:
    """
    Dummy hyperparameter tuning for linear models.
    Returns default LogisticRegression with no penalty.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    name_layer : str
        Name of the feature layer.
    n_trials : int, optional
        Number of trials for tuning (unused here).

    Returns
    -------
    tuple
        Empty best parameters and a LogisticRegression model.
    """
    return "", LogisticRegression(penalty=None)


def hyperparameter_tuning_boost(
    X_train: pd.DataFrame, y_train: pd.Series, name_layer: str, n_trials: int = 100, viz: bool = False,
) -> Tuple[Dict[str, Any], HistGradientBoostingClassifier]:
    """
    Tune hyperparameters for a HistGradientBoostingClassifier using optuna.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    name_layer : str
        Name of the feature layer.
    n_trials : int, optional
        Number of optuna trials (default is 100).

    Returns
    -------
    tuple
        Best parameters dictionary and a fitted HistGradientBoostingClassifier model.
    """
    def objective(trial: optuna.Trial) -> float:
        learning_rate = trial.suggest_float("learning_rate", 0.01, 1)
        max_iter = trial.suggest_int("max_iter", 50, 200)
        max_leaf_nodes = trial.suggest_int("max_leaf_nodes", 2, 50)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 100)
        max_depth = trial.suggest_int("max_depth", 1, 20)
        model = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            max_depth=max_depth,
            random_state=42,
            scoring="neg_log_loss",
        )
        scores = cross_val_score(model, X_train, y_train, scoring="neg_log_loss")
        return np.mean(scores)
    
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    
    if viz:
        # Save visualization figures.
        for viz_func in [
            plot_optimization_history,
            plot_parallel_coordinate,
            plot_contour,
            plot_param_importances,
            plot_slice,
            plot_edf,
        ]:
            fig = viz_func(study)
            fig.write_image(f"{f.path_results}/hyperparameter_optuna/boost_{name_layer}_{viz_func.__name__}.png")
            fig.show()
    
    final_model = HistGradientBoostingClassifier(**study.best_params, random_state=42)
    final_model.fit(X_train, y_train)
    return study.best_params, final_model


def hyperparameter_tuning_rf(
    X_train: pd.DataFrame, y_train: pd.Series, name_layer: str, n_trials: int = 100
) -> Tuple[Dict[str, Any], RandomForestClassifier]:
    """
    Tune hyperparameters for a RandomForestClassifier using optuna.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    name_layer : str
        Name of the feature layer.
    n_trials : int, optional
        Number of optuna trials (default is 100).

    Returns
    -------
    tuple
        Best parameters dictionary and a fitted RandomForestClassifier model.
    """
    def objective(trial: optuna.Trial) -> float:
        max_features = trial.suggest_float("max_features", 0, 1)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 100)
        max_depth = trial.suggest_int("max_depth", 1, 50)
        model = RandomForestClassifier(
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            max_depth=max_depth,
            random_state=42,
        )
        scores = cross_val_score(model, X_train, y_train, scoring="neg_log_loss")
        return np.mean(scores)
    
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    
    for viz_func in [
        plot_optimization_history,
        plot_parallel_coordinate,
        plot_contour,
        plot_param_importances,
        plot_slice,
        plot_edf,
    ]:
        fig = viz_func(study)
        fig.write_image(f"{f.path_results}/hyperparameter_optuna/rf_{name_layer}_{viz_func.__name__}.png")
        fig.show()
    
    final_model = RandomForestClassifier(**study.best_params, random_state=42)
    final_model.fit(X_train, y_train)
    return study.best_params, final_model


# Define feature layers.
layers: Dict[str, List[str]] = dict(
    zip(
        ["zero_p", "nuclear_p", "household_p", "extended_p", "school_p", "neig_p"],
        [zero_p, nuclear_p, household_p, extended_p, school_p, neig_p],
    )
)

# %%
# =============================================================================
# Section 7: Train Models and Save Predictions
# =============================================================================
f.path_predictions_linear = "../data_final/sample_test_predictions_linear.parquet"
create_preds(layers, hyperparameter_tuning_lm, f.path_predictions_linear)

f.path_predictions_boost = "../data_final/sample_test_predictions_imp.parquet"
create_preds(layers, hyperparameter_tuning_boost, f.path_predictions_boost)

# The random forest tuning is commented out below.
# f.path_predictions_rf = "../data_final/sample_test_predictions_rf.parquet"
# create_preds(layers, hyperparameter_tuning_rf, f.path_predictions_rf)

# %%
# =============================================================================
# Section 8: Save Final Models
# =============================================================================
# Example: Train and save a boosting model for school features.
y = df_sample_p_proc["ind_outcome"]
X = df_sample_p_proc[school_p]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=64
)
final_model = HistGradientBoostingClassifier(**hyperparameter_tuning_boost(X_train, y_train, "school")[0], random_state=42)
final_model.fit(X_train, y_train)
import joblib
joblib.dump(final_model, "../data_processing/hist_boosting_school.joblib")

# Train and save a boosting model for nuclear features.
X = df_sample_p_proc[nuclear_p]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=64
)
final_model = HistGradientBoostingClassifier(**hyperparameter_tuning_boost(X_train, y_train, "nuclear")[0], random_state=42)
final_model.fit(X_train, y_train)
joblib.dump(final_model, "../data_processing/hist_boosting_nuclear.joblib")

# Save test variables for later use.
X = pd.concat([df_sample_p_proc, df_sample_p.drop(columns=["RINPERSOON", "RINPERSOONS", "ind_outcome"])], axis=1)
y = np.zeros(len(X))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=64
)
X_test.to_parquet("../data_final/sample_test_vars.parquet", index=False)
df_index = pd.DataFrame(X_train.index)
df_index.to_csv(f.path_sample_model_index_cv, index=False)
df_sample_p_proc.loc[X_train.index, ["RINPERSOON", "RINPERSOONS"]].to_parquet(
    f.path_sample_model_index_rinpersoon, index=False
)

# %%
# =============================================================================
# Section 9: Prepare Data for Mediation Analysis
# =============================================================================
# Merge school information for mediation.
df_sample_p_proc = df_sample_p_proc.merge(
    pd.read_parquet("../data_processing/sample_education_outcome_family_migration.parquet", columns=["RINPERSOON", "WPOBRIN_crypt", "WPOBRINVEST"]),
    on="RINPERSOON"
)
df_sample_p_proc["school"] = df_sample_p_proc[["WPOBRIN_crypt", "WPOBRINVEST"]].apply(lambda x: "_".join(x), axis=1)
print(len(df_sample_p_proc["school"].unique()))

# Create a linear model for mediation analysis.
from sklearn.model_selection import cross_val_score
layers = dict(
    zip(
        ["zero_p", "nuclear_p", "household_p", "extended_p", "school_p", "neig_p"],
        [zero_p, nuclear_p, household_p, extended_p, school_p, neig_p],
    )
)
df_sample_p_proc["other_parent_educ"] = df_sample_p_proc[
    ["other_parent_father_educ_univ", "other_parent_mother_educ_univ"]
].max(axis=1)
vars_study = zero_p + nuclear_p + household_p + extended_p + school_p + ["other_parent_educ"]
y = df_sample_p_proc["ind_outcome"]
X = df_sample_p_proc[vars_study]
model = LogisticRegression()
print(cross_val_score(model, X, y, scoring="roc_auc"))
model.fit(X, y)
print(sorted(zip(model.coef_[0], vars_study + ["educ"])))

# Select a subset of variables based on importance.
vars_study = [
    "other_ind_sbo",
    "minmax_siblings_n_known",
    "other_ind_disability_binary",
    "other_ind_gender_male",
    "other_ind_wpogewicht",
    "other_parent_father_known",
    "other_house_sum_income_rank",
    "other_school_mean_income_rank",
    "minmax_ind_birth_year",
    "other_parent_educ",
]
X = df_sample_p_proc[vars_study]
model = LogisticRegression()
print(cross_val_score(model, X, y, scoring="roc_auc"))
model.fit(X, y)
print(sorted(zip(model.coef_[0], vars_study + ["educ"])))
df_sample_p_proc[vars_study + ["ind_outcome", "school"]].to_parquet(
    "../data_processing/data_mediation.parquet", index=False
)

# %%
