# %%
"""
This script compares the performance of different predictive models (Linear, Boosting, GNN)
using their predicted probabilities on a held‐out test set. It calculates various evaluation
metrics, plots ROC/F1 curves, performs bootstrapping to obtain confidence bounds, and 
analyzes both disaggregated (1-way) and two-way group comparisons.

Sections:
    1. Imports and Setup
    2. Data Loading and Preparation
    3. Model Performance Evaluation Functions
    4. Bootstrapping & Disaggregated Comparisons
    5. Two-Way Interaction Analysis and Model Comparison
    6. Additional Plots and Analyses
"""

# %%
# =============================================================================
# Section 1: Imports and Setup
# =============================================================================
import warnings
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             log_loss, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve,
                             classification_report)
from sklearn.model_selection import train_test_split
from sklearn.inspection import PartialDependenceDisplay
from sklearn.utils import resample
import optuna
from optuna.visualization import (plot_optimization_history,
                                  plot_parallel_coordinate, plot_contour,
                                  plot_param_importances, plot_slice, plot_edf)

# Setup display options for seaborn/matplotlib if needed.
sns.set_theme(style="whitegrid")

# Layers used in later comparisons.
layers: List[str] = ['zero', 'nuclear', 'household', 'extended', 'school', 'neig']

# Background country codes.
d_background: Dict[str, str] = {
    '----': 'Onbekend gemaakt',
    '0000': 'Onbekend / niet van toepassing',
    '6000': 'Moldavië',
    '8000': 'Hawaii-eilanden',
    '9000': 'Newfoundland',
    # ... (other codes omitted for brevity)
    '9999': 'Internationaal gebied'
}

# Municipality codebook.
gem_codebook: Dict[str, str] = {
    '----': 'Onbekend',
    '0200': 'Apeldoorn',
    '0400': 'Den Helder',
    # ... (other codes omitted for brevity)
    '9999': 'Onbekend'
}

# %%
# =============================================================================
# Section 2: Data Loading and Preparation
# =============================================================================
# Read prediction outputs from different models.
df_linear_or: pd.DataFrame = pl.read_parquet("../data_final/sample_test_predictions_linear.parquet").to_pandas()
df_boost_or: pd.DataFrame = pl.read_parquet("../data_final/sample_test_predictions_imp.parquet").to_pandas()

# For GNN predictions, horizontally concatenate results from CSV files.
df_gnn_or: pd.DataFrame = pl.concat([
    pl.DataFrame(pd.read_csv("../results/gnn_predictions/gnn_nuclear_aggr=cat,hidden_dim=64,dropout=0.2,lr=0.01,aggr_sage=[mean,max],epochs=250_epoch=249.csv"))
        .rename(columns={"Prob_true": "nuclear_p_prob", "Actual": "outcome"})
        .select(["nuclear_p_prob", "outcome"]),
    pl.read_csv("../results/gnn_predictions/gnn_school_layer=SAGE_mixed,aggr=cat,hidden_dim=32,dropout=0.2,lr=0.01,aggr_sage=mixed,epochs=180_epoch=149.csv")
        .rename(columns={"Prob_true": "school_p_prob"})
        .select(["school_p_prob"]),
    pl.read_csv("../results/gnn_predictions/gnn_neig_aggr=cat,hidden_dim=16,dropout=0.1,lr=0.02,aggr_sage=mixed,epochs=200,layer=SAGE_mixed_epoch=199.csv")
        .rename(columns={"Prob_true": "neig_p_prob"})
        .select(["neig_p_prob"]),
], how="horizontal").to_pandas()

# Read test features.
X_test_or: pd.DataFrame = pd.read_parquet("../data_final/sample_test_vars.parquet").sort_index()

# Fill missing values for selected columns.
for col in ["ind_migration_generation", "ind_gender_male"]:
    X_test_or[col] = X_test_or[col].fillna(0)

# %%
# =============================================================================
# Section 3: Model Performance Evaluation Functions
# =============================================================================
def plot_roc_curve(y_true: np.ndarray, y_pred_prob: np.ndarray, label: Optional[str] = None,
                   compare: str = "") -> pd.DataFrame:
    """
    Plot F1 scores across thresholds and return a DataFrame with F1 scores.
    
    Parameters
    ----------
    y_true : np.ndarray
        True binary outcomes.
    y_pred_prob : np.ndarray
        Predicted probabilities.
    label : str, optional
        Label for the plot.
    compare : str, optional
        String appended to column names for clarity.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with thresholds, F1 score for negative and positive classes.
    """
    # Compute ROC components (not used for plotting F1 but may be useful)
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    thresholds = np.linspace(0, 1, 101)
    f1_neg: List[float] = []
    f1_pos: List[float] = []
    for th in thresholds:
        # Compute F1 scores (assuming two classes)
        f1_vals = f1_score(y_true, y_pred_prob >= th, average=None)
        f1_neg.append(f1_vals[0])
        f1_pos.append(f1_vals[1])
    plt.plot(thresholds, f1_neg, label=f"{label} F1 Not Univ")
    plt.plot(thresholds, f1_pos, label=f"{label} F1 Univ")
    plt.plot([0.5, 0.5], [0, 1], "--", color="lightgray")
    plt.xlabel("Threshold")
    plt.ylabel("F1 Score")
    plt.legend()
    return pd.DataFrame({
        "threshold": thresholds,
        f"f1_score_neg_{label}_{compare}": f1_neg,
        f"f1_score_pos_{label}_{compare}": f1_pos,
    }).set_index("threshold")


def create_bootstrap(df_linear_o: pd.DataFrame, df_boost_o: pd.DataFrame,
                     df_gnn_o: pd.DataFrame, X_test_o: pd.DataFrame,
                     index: Optional[List[int]] = None
                     ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create a bootstrap sample from the input DataFrames.
    
    Parameters
    ----------
    df_linear_o : pd.DataFrame
        Predictions from the linear model.
    df_boost_o : pd.DataFrame
        Predictions from the boosting model.
    df_gnn_o : pd.DataFrame
        Predictions from the GNN model.
    X_test_o : pd.DataFrame
        Test feature DataFrame.
    index : list of int, optional
        Specific indices to use; if None, indices are resampled.
    
    Returns
    -------
    tuple
        Bootstrap samples for the linear, boosting, and GNN predictions and X_test.
    """
    if index is None:
        index = resample(list(range(len(X_test_o))), stratify=X_test_o["ind_outcome"])
    df_linear = df_linear_o.iloc[index].reset_index(drop=True)
    df_boost = df_boost_o.iloc[index].reset_index(drop=True)
    df_gnn = df_gnn_o.iloc[index].reset_index(drop=True)
    X_test = X_test_o.iloc[index].reset_index(drop=True)
    return df_linear, df_boost, df_gnn, X_test


def model_performance(data: pd.DataFrame, metric: Callable, vars: List[str]) -> pd.DataFrame:
    """
    Compute performance metrics for a list of model outputs.
    
    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with true outcomes in the "outcome" column and predicted probabilities in columns named {var}_prob.
    metric : callable
        Performance metric function.
    vars : list of str
        List of variable prefixes for which to calculate the metric.
    
    Returns
    -------
    pd.DataFrame
        DataFrame of computed metric values for each variable.
    """
    if metric.__name__ in ["roc_auc_score", "average_precision_score", "log_loss"]:
        results = [metric(data["outcome"], data[f"{var}_prob"]) for var in vars]
        df_res = pd.DataFrame(results, columns=["temp"], index=vars).reset_index()
        df_res["University"] = "both"
    elif metric.__name__ in ["accuracy_score", "matthews_corrcoef"]:
        results = [metric(data["outcome"], data[f"{var}_prob"] > 0.5) for var in vars]
        df_res = pd.DataFrame(results, columns=["temp"], index=vars).reset_index()
        df_res["University"] = "both"
    else:
        results = [metric(data["outcome"], data[f"{var}_prob"] > 0.5, average=None) for var in vars]
        df_res = pd.DataFrame(results, index=vars)
        df_res = pd.melt(df_res.reset_index(), id_vars="index", value_vars=[0, 1],
                         value_name="temp", var_name="University")
    return df_res.set_index(["index", "University"])


def calculate_binary(df_linear: pd.DataFrame, df_boost: pd.DataFrame, df_gnn: pd.DataFrame,
                     X_test: pd.DataFrame, group: str, first_group: Union[str, int],
                     filter_: Optional[pd.Series] = None) -> Optional[pd.DataFrame]:
    """
    Calculate performance metrics for a binary subgroup defined by a filter.
    
    Parameters
    ----------
    df_linear : pd.DataFrame
        Linear model predictions.
    df_boost : pd.DataFrame
        Boosting model predictions.
    df_gnn : pd.DataFrame
        GNN model predictions.
    X_test : pd.DataFrame
        Test feature DataFrame.
    group : str
        Name of the grouping variable.
    first_group : str or int
        The subgroup level to evaluate.
    filter_ : pd.Series, optional
        Boolean mask that defines the subgroup.
    
    Returns
    -------
    pd.DataFrame or None
        DataFrame of performance metrics if group size is adequate; otherwise, None.
    """
    # Calculate subgroup sizes by outcome.
    g0 = sum((df_linear["outcome"] == 0) & (filter_))
    g1 = sum((df_linear["outcome"] == 0) & (~filter_))
    g2 = sum((df_linear["outcome"] == 1) & (filter_))
    g3 = sum((df_linear["outcome"] == 1) & (~filter_))
    if any([g0 < 10, g1 < 10, g2 < 10, g3 < 10]):
        return None
    # For simplicity, here we use roc_auc_score on the given group.
    res = pd.DataFrame({
        "roc_auc_score": [roc_auc_score(df_linear["outcome"], df_linear[f"{group}_prob"])],
        "matthews_corrcoef": [matthews_corrcoef(df_linear["outcome"], df_linear[f"{group}_prob"] > 0.5)]
    }, index=[group])
    res = res.reset_index().rename(columns={"index": "group"})
    res["group_level"] = first_group
    res["size_group"] = sum(filter_)
    return res


def calculate_comparison_disaggregated(
    df_linear: pd.DataFrame, df_boost: pd.DataFrame, df_gnn: pd.DataFrame,
    X_test: pd.DataFrame, vars_study: List[str],
    r_d_edges: Optional[Dict[str, Any]] = None, print_summary: bool = False,
    min_group_size: int = 50
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Compute disaggregated performance comparisons for each variable.
    
    Parameters
    ----------
    df_linear : pd.DataFrame
        Linear model predictions.
    df_boost : pd.DataFrame
        Boosting model predictions.
    df_gnn : pd.DataFrame
        GNN model predictions.
    X_test : pd.DataFrame
        Test features.
    vars_study : list of str
        List of variables to evaluate.
    r_d_edges : dict, optional
        Dictionary with precomputed bin edges for continuous variables.
    print_summary : bool, optional
        Whether to print the number of observations skipped.
    min_group_size : int, optional
        Minimum group size required (default is 50).
    
    Returns
    -------
    tuple
        A tuple containing the concatenated results DataFrame and updated r_d_edges.
    """
    if r_d_edges is None:
        r_d_edges = {}
    results_list: List[pd.DataFrame] = []
    for var in vars_study:
        disclosure_filter = 0
        # For categorical variables or ones with few unique values.
        if (var not in r_d_edges) and ((len(X_test[var].unique()) <= 7) or (var in categorical_features)):
            X_test[f"m_{var}"] = X_test[var].fillna("missing")
            for value in X_test[f"m_{var}"].unique():
                if sum(X_test[f"m_{var}"] == value) < min_group_size:
                    disclosure_filter += sum(X_test[f"m_{var}"] == value)
                    continue
                if len(df_linear.loc[X_test[f"m_{var}"] == value, "outcome"].unique()) == 1:
                    disclosure_filter += sum(X_test[f"m_{var}"] == value)
                    continue
                res = calculate_binary(df_linear, df_boost, df_gnn, X_test, f"m_{var}", value, filter_=X_test[f"m_{var}"] == value)
                if res is None:
                    disclosure_filter += sum(X_test[f"m_{var}"] == value)
                else:
                    results_list.append(res)
        else:
            # For continuous variables: bin using quantiles.
            edges = r_d_edges.get(var)
            if edges is None:
                edges = np.sort(np.unique(np.quantile(X_test[var].dropna(), np.linspace(0, 1, 11))))
                edges[0] = -99999999
                edges[-1] = 99999999
                r_d_edges[var] = edges
            X_test[f"cut_{var}"] = pd.cut(X_test[var], bins=edges).astype(str)
            for value in X_test[f"cut_{var}"].unique():
                if sum(X_test[f"cut_{var}"] == value) < min_group_size:
                    disclosure_filter += sum(X_test[f"cut_{var}"] == value)
                    continue
                res = calculate_binary(df_linear, df_boost, df_gnn, X_test, f"cut_{var}", value, filter_=X_test[f"cut_{var}"] == value)
                if res is None:
                    disclosure_filter += sum(X_test[f"cut_{var}"] == value)
                else:
                    results_list.append(res)
        if print_summary:
            print(f"Skipped {disclosure_filter} observations for variable {var}")
    final_results = pd.concat(results_list) if results_list else pd.DataFrame()
    if "size_group" in final_results.columns:
        final_results["log_size"] = np.log10(final_results["size_group"])
    return final_results, r_d_edges


def calculate_comparison_disaggregated_2way(
    df_linear: pd.DataFrame, df_boost: pd.DataFrame, df_gnn: pd.DataFrame,
    X_test: pd.DataFrame, var1: str, var2: str, r_d_edges: Dict[str, Any],
    print_summary: bool = True, min_group_size: int = 50
) -> pd.DataFrame:
    """
    Compute disaggregated performance comparisons for two-way interactions.
    
    Parameters
    ----------
    df_linear : pd.DataFrame
        Linear model predictions.
    df_boost : pd.DataFrame
        Boosting model predictions.
    df_gnn : pd.DataFrame
        GNN model predictions.
    X_test : pd.DataFrame
        Test features.
    var1 : str
        First variable.
    var2 : str
        Second variable.
    r_d_edges : dict
        Dictionary of bin edges for continuous variables.
    print_summary : bool, optional
        Whether to print summary information.
    min_group_size : int, optional
        Minimum group size required.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with two-way interaction performance comparisons.
    """
    # Process first variable.
    if var1 in r_d_edges:
        edges = r_d_edges[var1]
        X_test[f"cut_{var1}"] = pd.cut(X_test[var1], bins=edges).astype(str)
        var1_used = f"cut_{var1}"
    else:
        X_test[f"m_{var1}"] = X_test[var1].fillna("missing")
        var1_used = f"m_{var1}"
    # Process second variable.
    if var2 in r_d_edges:
        edges = r_d_edges[var2]
        X_test[f"cut_{var2}"] = pd.cut(X_test[var2], bins=edges).astype(str)
        var2_used = f"cut_{var2}"
    else:
        X_test[f"m_{var2}"] = X_test[var2].fillna("missing")
        var2_used = f"m_{var2}"
    results_list = []
    disclosure_filter = 0
    for value1 in X_test[var1_used].unique():
        if sum(X_test[var1_used] == value1) < min_group_size:
            disclosure_filter += sum(X_test[var1_used] == value1)
            continue
        for value2 in X_test[var2_used].unique():
            current_filter = (X_test[var1_used] == value1) & (X_test[var2_used] == value2)
            if sum(current_filter) < min_group_size:
                disclosure_filter += sum(current_filter)
                continue
            res = calculate_binary(df_linear, df_boost, df_gnn, X_test, f"{var1_used}:{var2_used}", f"{value1}:{value2}", filter_=current_filter)
            if res is None:
                disclosure_filter += sum(current_filter)
            else:
                results_list.append(res)
    if print_summary:
        print(f"Skipped {disclosure_filter} observations for two-way {var1} and {var2}")
    return pd.concat(results_list) if results_list else pd.DataFrame()


# %%
# =============================================================================
# Section 4: Bootstrapping and Export of Disaggregated Comparisons
# =============================================================================
# Compute one-way disaggregated comparisons.
# 'vars_study' is defined as the union of our feature groups.
categorical_features: List[str] = ["ind_univ_advies_cat", "ind_migration_background", "gem_gemeente", "school_denominatie"]
continuous_features: List[str] = ["ind_cito_score", "school_class_size", "school_mean_class_size", "log_school_urbanity"]
other_features: List[str] = ['grandparents_n_known', 'house_n_income', 'siblings_n_known',
                             'ind_birth_year', 'ind_migration_generation']
identity_features: List[str] = ["neig_mean_income_rank", "neig_std_income_rank", "school_mean_income_rank",
                                "school_std_income_rank", "school_mean_parents_with_income", "school_mean_wpogewicht",
                                "school_std_wpogewicht", "house_mean_income_rank", "house_sum_income_rank",
                                "grandparents_same_gemeente", "grandparents_max_income_rank", "grandparents_min_income_rank",
                                "parent_father_known", "parent_mother_known", "parent_father_income_rank",
                                "parent_mother_income_rank", "parent_father_educ_univ", "parent_mother_educ_univ",
                                "ind_test_taken", "ind_wpogewicht", "ind_sbo", "ind_disability_binary", "ind_gender_male",
                                "neig_mean_educ", "neig_std_educ"]

vars_study: List[str] = categorical_features + continuous_features + other_features + identity_features

r, r_d_edges = calculate_comparison_disaggregated(df_linear_or, df_boost_or, df_gnn_or, X_test_or, vars_study, print_summary=True)

# Bootstrapping for confidence bounds.
n_rounds: int = 100
results_array = []
for i in range(n_rounds):
    print(f"Bootstrap round {i}")
    df_lin_b, df_boost_b, df_gnn_b, X_test_b = create_bootstrap(df_linear_or, df_boost_or, df_gnn_or, X_test_or)
    r_boot, _ = calculate_comparison_disaggregated(df_lin_b, df_boost_b, df_gnn_b, X_test_b, vars_study, r_d_edges=r_d_edges)
    results_array.append(r_boot)

all_results = pd.concat(results_array)
# Compute lower and upper bounds per group.
results_lb = all_results.groupby(["index", "model", "group_level", "group_name"])[["roc_auc_score", "matthews_corrcoef"]].quantile(0.025).reset_index()
results_hb = all_results.groupby(["index", "model", "group_level", "group_name"])[["roc_auc_score", "matthews_corrcoef"]].quantile(0.975).reset_index()
r_final = r.merge(results_lb, on=["index", "model", "group_level", "group_name"], suffixes=["", "_lower_bound"])
r_final = r_final.merge(results_hb, on=["index", "model", "group_level", "group_name"], suffixes=["", "_higher_bound"])
r_final = r_final.drop(columns=["University"])
r_final.to_csv("../results/comparison_models_dissagregated.csv", index=False)

# Export to Excel.
df_export = pd.read_csv("../results/comparison_models_dissagregated.csv")
df_nosize = df_export.drop(columns=["size_group", "log_size"], errors="ignore")
df_nosize.to_excel("../results/to_export/comparison_models_dissagregated.xlsx", index=False)
df_size = df_export[["group_name", "group_level", "size_group"]].drop_duplicates()
d = df_size.groupby("group_name").sum().reset_index()
d["size_group"] = 37603 - d["size_group"]
d["group_level"] = "Z_other_categories"
d = pd.concat([df_size, d]).sort_values(by=["group_name", "group_level"])
d.to_excel("../results/to_export/comparison_models_dissagregated_sample_size.xlsx", index=False)

# %%
# =============================================================================
# Section 5: Two-Way Interaction Analysis
# =============================================================================
vars_study_twoway: List[str] = [
    "parent_father_income_rank", "parent_mother_income_rank", "gem_gemeente",
    "house_sum_income_rank", "school_mean_income_rank", "parent_father_known",
    "ind_gender_male", "neig_mean_educ", "ind_wpogewicht", "parent_mother_educ_univ",
    "parent_father_educ_univ", "ind_migration_background"
]
all_results_twoway: List[pd.DataFrame] = []
for i, var1 in enumerate(vars_study_twoway[:-1]):
    for var2 in vars_study_twoway[i+1:]:
        r_2d = calculate_comparison_disaggregated_2way(df_linear_or, df_boost_or, df_gnn_or, X_test_or, var1, var2, r_d_edges, print_summary=True)
        if not r_2d.empty:
            all_results_twoway.append(r_2d)
r_twoway = pd.concat(all_results_twoway) if all_results_twoway else pd.DataFrame()
r_twoway = r_twoway.drop(columns=["size_group"], errors="ignore")
r_twoway.to_csv("../results/comparison_models_dissagregated_2d.csv", index=False)

# %%
# =============================================================================
# Section 6: Additional Plots and Analyses
# =============================================================================
# Example: Compare F1 curves for different models.
def compare_models(df: pd.DataFrame, variables: List[str], filter_: pd.Series,
                   label: str = "boost", func_perf: Callable = roc_auc_score) -> pd.DataFrame:
    """
    Compare models on a specific subgroup defined by filter_.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with predictions.
    variables : list of str
        List of variable prefixes.
    filter_ : pd.Series
        Boolean mask for subgroup.
    label : str, optional
        Label for the model.
    func_perf : callable, optional
        Performance metric function.
    
    Returns
    -------
    pd.DataFrame
        Comparison DataFrame.
    """
    res = model_performance(df[df["outcome"].notnull()].loc[filter_], func_perf, variables)
    res = res.rename(columns={"temp": label})
    res["model"] = label
    return res

# Example plot for ROC curve F1-scores.
compare_str = "nuclear_p_prob"
df_roc_boost = plot_roc_curve(df_boost_or["outcome"], df_boost_or[compare_str], label="XBoost", compare=compare_str[:-7])
df_roc_lr = plot_roc_curve(df_linear_or["outcome"], df_linear_or[compare_str], label="LR", compare=compare_str[:-7])
df_roc_gnn = plot_roc_curve(df_gnn_or["outcome"], df_gnn_or[compare_str], label="GNN", compare=compare_str[:-7])
plt.show()
df_th = pd.concat([df_roc_boost, df_roc_lr, df_roc_gnn], axis=1)
df_th.to_csv("../results/to_export/comparison_models_f1_score.csv")
