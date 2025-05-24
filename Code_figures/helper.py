import pandas as pd
import numpy as np
import pylab as plt
import seaborn as sns
from typing import List
import matplotlib
from typing import Optional, Dict
import textalloc as ta
from config import *
import re
from scipy.stats import norm

# =============================================================================
# Section 4: F1 curves (~ROC)
# =============================================================================
def plot_roc_curve(
    df: pd.DataFrame, model: str, layer: str, color: str
) -> pd.DataFrame:
    """
    Plot F1 scores across thresholds

    Parameters
    ----------
    pd.DataFrame
        DataFrame with thresholds, F1 score for negative and positive classes.
    model
        Model name (XBoost, LR, GNN)
    layer
        Layer name (nuclear, school, neig)
    color
        Color of the line

    Returns
    -------
    None
        Plots the F1 scores for the given model and layer.
    """
    # Plot F1 scores
    plt.plot(
        df["threshold"],
        df[f"f1_score_pos_{model}_{layer}"],
        label=f"{model}: F1 university",
        color=color,
    )
    plt.plot(
        df["threshold"],
        df[f"f1_score_neg_{model}_{layer}"],
        "--",
        label=f"{model}: F1 not university",
        color=color,
    )
    plt.plot([0.5, 0.5], [0, 1], "--", color="lightgray")
    plt.xlabel("Threshold")
    plt.ylabel("F1 Score")
    plt.legend()


def compare_models_roc_curve(
    df_comparison_roc: pd.DataFrame,
    path_figures: str,
    layer: str,
    palette: Optional[List[str]] = None,
) -> None:
    """
    Compare models using ROC curves

    Parameters
    ----------
    df: pd.DataFrame
        DataFrame with thresholds, F1 score for negative and positive classes.
    layer: str
        Layer name (nuclear, school, neig)
    path_figures: str
        Path to save the figures
    palette: List[str]
        List of colors for the models

    Returns
    -------
    None
        Saves the figure to the specified path.
    """
    if palette is None:
        palette = ["#3d348b", "#e6af2e", "#a65628", "#191716"]

    plt.figure(figsize=(6, 4))
    plot_roc_curve(df_comparison_roc, "LR", layer, color=palette[1])
    plot_roc_curve(df_comparison_roc, "XBoost", layer, color=palette[2])
    plot_roc_curve(df_comparison_roc, "GNN ", layer, color=palette[0])
    # Move legend outside plot
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.75))
    plt.grid()
    plt.savefig(path_figures + f"roc_curve_{layer}.pdf", bbox_inches="tight")


def plot_model_comparison(
    layers_studied: List[str],
    df_comparison_models: pd.DataFrame,
    var: str = "matthews_corrcoef",
    legend: Optional[bool] = True,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = "Model comparison",
) -> None:
    """
    Plot model comparison for different layers,
    annotated with their point estimates.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    layer = len(layers_studied)
    layers_names = []
    layer_ticks = []
    left_offset = 0 if var == "matthews_corrcoef" else 0.5

    group_level = "both"
    for layer_name, data in (
        df_comparison_models.loc[
            df_comparison_models.index.get_level_values(1) == group_level
        ]
        .dropna(subset=var)
        .groupby("index", sort=False)
    ):
        if layer_name not in layers_studied:
            continue

        layers_names.append(layer_name)
        layer -= 1

        # -- random‐choice special case --
        if layer_name == "Random Choice":
            model_name = "Boost"
            data = data.reset_index()
            data_model = data.loc[data["Model"] == model_name]

            # plot CI line
            ax.plot(
                [data_model[f"{var}_lb"], data_model[f"{var}_ub"]],
                [layer, layer],
                color="darkgray",
                zorder=9,
            )
            # draw bar
            bar = ax.barh(
                y=layer,
                width=data_model[var] - left_offset,
                height=0.25,
                color="darkgray",
                left=left_offset,
            )
            # ★ annotate
            w = bar[0].get_width()
            y0 = bar[0].get_y() + bar[0].get_height()/2
            ax.text(left_offset + w + 0.01, y0,
                    f"{data_model[var].values[0]:.3f}",
                    va="center", fontsize=8)

        # -- all other models grouped --
        else:
            offset = 0.75
            for model_name, data_model in data.groupby("Model", sort=False):
                offset -= 0.25

                # CI line
                ax.plot(
                    [data_model[f"{var}_lb"], data_model[f"{var}_ub"]],
                    [layer + offset, layer + offset],
                    color="darkgray",
                    zorder=9,
                )
                # bar
                bar = ax.barh(
                    y=layer + offset,
                    width=data_model[var] - left_offset,
                    height=0.25,
                    color=model_to_palette[model_name],
                    label=model_name if layer_name == "+Neighborhood" else None,
                    left=left_offset
                )
                # ★ annotate
                w = bar[0].get_width()
                y0 = bar[0].get_y() + bar[0].get_height()/2
                ax.text(left_offset + w + 0.01, y0,
                        f"{data_model[var].values[0]:.3f}",
                        va="center", fontsize=8)

        # build y‐ticks
        if layer_name in ["Demographics", "+Household", "+Extended family"]:
            layer_ticks.append(layer + 0.375)
            layer += 0.25
        elif layer_name == "Random Choice":
            layer_ticks.append(layer)
        else:
            layer_ticks.append(layer + 0.25)

    ax.grid(axis="x")
    sns.despine(left=True)

    # axes labels
    label = {
        "f1_score": "F1 score",
        "matthews_corrcoef": "Matthews correlation coefficient"
    }.get(var, var)
    univ = {"0": "Not university", "1": "University", "both": "All"}[group_level]
    ax.set_xlabel(f"{label} ({univ})")
    ax.set_yticks(layer_ticks, layers_names)

    if legend:
        ax.legend(loc="center left", bbox_to_anchor=(-0.3, 1.5),
                  ncol=3, title="Model")
    ax.set_title(title, ha="left")



def plot_dissagregated_var_ci(r: pd.DataFrame, 
                           group: str, 
                           d_variable_descriptions_cleaned: Dict[str, Dict[str, str]], 
                           color: str = "#2C2C2C", 
                           var_study: str = "matthews_corrcoef", 
                           ax: Optional[plt.Axes] = None, 
                           ylim_min: float = -0.01, 
                           ylim_max: float = 0.401,
                           min_group_size: int = 100) -> None:
    """
    Plots disaggregated variable analysis for a given group.

    Args:
        r (pd.DataFrame): The DataFrame containing the disaggregated results.
        group (str): The name of the group to analyze and plot. This should match one of the group names in the dataset.
        d_variable_descriptions_cleaned (Dict[str, Dict[str, str]]): A dictionary containing variable descriptions.
        model_to_palette (Dict[str, str]): A dictionary mapping model names to their respective colors.
        
    Returns:
        rp: pd.DataFrame: The filtered DataFrame for the specified group.
    """
    var_clean = re.sub(r"^(m_)|(cut_)|(log_)", "", group)
    var_clean = d_variable_descriptions_cleaned[var_clean]["short"]

    rp = r.loc[(r["group_name"]==group) ]
    rp = rp.loc[rp["size_group"] > min_group_size]

    # Update the limits if out of bounds
    min_ = rp[var_study+"_lower_bound"].min()
    if min_ < ylim_min:
        ylim_min = min_ - 0.01
        
    max_ = rp[var_study+"_higher_bound"].max()
    if max_ > ylim_max:
        ylim_max = max_ + 0.01


    if group[0] == "c":
        rp["income_level"] = rp["group_level"].str.split(",").str[1].str.replace("]", "").astype(float)
        v = rp["income_level"].sort_values(ascending=False).dropna().values
        add = (v[1]-v[-1])*0.1
        add = (v[1]-v[2])
        
        
        rp["income_level"] = rp["income_level"].replace(99999999, v[1]+add)
        rp = rp.sort_values(by="income_level")
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 4))
        
        ax.plot(rp["income_level"], rp[var_study], marker=".", color=color)
        ax.fill_between(rp["income_level"], rp[var_study+"_lower_bound"], rp[var_study+"_higher_bound"], alpha=0.2, color=color)

        # Plot missing
        missing = rp.loc[rp["group_level"]=="missing"]
        if not missing.empty:
            ax.scatter(v[-1] - add, missing[var_study], color=color)
        
            # Plot confidence intervals for missing
            ax.fill_betweenx(missing[var_study+"_lower_bound"], v[-1] - add, missing[var_study+"_higher_bound"], alpha=0.2, color=color)
        
        

    if group[0] == "m":
        #replace missing wiht -1
        rp = rp.sort_values(by="group_level")
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(rp["group_level"].nunique()*1.5, 4)) 

        # Annotate the bar on top
        sns.barplot(data=rp, x="group_level", y=var_study, color="darkgray", ax=ax)

        # Annotate each bar
        for container in ax.containers:
            # Add annotations for each bar
            ax.bar_label(container, fmt="%.2f         ", label_type="edge", fontsize=10, color="gray", zorder=9,)
        
        x_locs = [patch.get_x() + patch.get_width()/2 for patch in ax.patches]
        y_vals = rp[var_study].values
        lower = rp[var_study + "_lower_bound"].values
        upper = rp[var_study + "_higher_bound"].values
        yerr = [y_vals - lower, upper - y_vals]
        
        ax.errorbar(
            x=x_locs,
            y=y_vals,
            fmt='o',  
            yerr=yerr,
            markeredgecolor='none',
            markerfacecolor='black',
            ecolor=color,
            capsize=5,
            lw=1.5,
            alpha=0.5,
        )


    ax.set_xlabel(var_clean)
    ax.set_ylabel("MCC")
    ax.set_ylim(ylim_min, ylim_max)

    plt.grid()
    
    return rp

def plot_dissagregated_var(r: pd.DataFrame, 
                           group: str, 
                           d_variable_descriptions_cleaned: Dict[str, Dict[str, str]], 
                           model_to_palette: Dict[str, str], 
                           var_plot: str = "MCC", 
                           ax: Optional[plt.Axes] = None, 
                           ylim_min: float = -0.01, 
                           ylim_max: float = 0.401,
                           min_group_size: int = 100,
                           models_to_plot: List[str] = ["Boost", "Linear", "GNN"]) -> None:
    """
    Plots disaggregated variable analysis for a given group.

    Args:
        r (pd.DataFrame): The DataFrame containing the disaggregated results.
        group (str): The name of the group to analyze and plot. This should match one of the group names in the dataset.
        d_variable_descriptions_cleaned (Dict[str, Dict[str, str]]): A dictionary containing variable descriptions.
        model_to_palette (Dict[str, str]): A dictionary mapping model names to their respective colors.
        
    Returns:
        rp: pd.DataFrame: The filtered DataFrame for the specified group.
    """
    var_clean = re.sub(r"^(m_)|(cut_)|(log_)", "", group)
    var_clean = d_variable_descriptions_cleaned[var_clean]["short"]

    rp = r.loc[(r["group_name"]==group) ]
    rp = rp.loc[rp["size_group"] > min_group_size]

    # Update the limits if out of bounds
    min_ = rp[["Boost", "Linear", "GNN"]].min().min()
    if min_ < ylim_min:
        ylim_min = min_ - 0.01
        
    max_ = rp[["Boost", "Linear", "GNN"]].max().max()
    if max_ > ylim_max:
        ylim_max = max_ + 0.01


    if group[0] == "c":
        rp["income_level"] = rp["group_level"].str.split(",").str[1].str.replace("]", "").astype(float)
        v = rp["income_level"].sort_values(ascending=False).dropna().values
        add = (v[1]-v[-1])*0.1
        add = (v[1]-v[2])
        
        
        rp["income_level"] = rp["income_level"].replace(99999999, v[1]+add)
        rp = rp.sort_values(by="income_level")
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 4))
        
        for model in models_to_plot:
            ax.plot(rp["income_level"], rp[model], marker=".", color=model_to_palette[model], label=model)
      

        # Plot missing
        missing = rp.loc[rp["group_level"]=="missing"]
        if not missing.empty:
            for model in models_to_plot:
                if model == "Boost":
                    extra_add = -add/10
                elif model == "Linear":
                    extra_add = 0
                elif model == "GNN":
                    extra_add = add/10
                
                #ax.plot(rp["income_level"], rp[model], marker=".", color=model_to_palette[model], label=model)
                ax.scatter(v[-1] - add +extra_add, missing[model], color=model_to_palette[model])
        

    if group[0] == "m":
        #replace missing wiht -1
        rp = rp.sort_values(by="group_level")
        
        # Melt moddels to use seaborn
        rp = pd.melt(rp, id_vars=["group_level"], value_vars=models_to_plot, var_name="model", value_name=var_plot)
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(rp["group_level"].nunique()*1.5, 4)) 

        # Annotate the bar on top
        sns.barplot(data=rp, x="group_level", y=var_plot, hue="model", 
                    hue_order=[_ for _ in ["Linear","Boost","GNN"] if _ in models_to_plot], 
                    palette=model_to_palette, ax=ax, legend=False)

        # Annotate each bar
        for container in ax.containers:
            # Add annotations for each bar
            ax.bar_label(container, fmt="%.2f", label_type="edge", fontsize=10, color="gray")
        # plt.bar(rp["group_level"], rp["Boost"], color=model_to_palette["Boost"], label="Boost")
        # plt.bar(rp["group_level"], rp["Linear"], color=model_to_palette["Linear"], label="Linear")
        # plt.bar(rp["group_level"], rp["GNN"], color=model_to_palette["GNN"], label="GNN")


    ax.set_xlabel(var_clean)
    ax.set_ylabel(var_plot)
    ax.set_ylim(ylim_min, ylim_max)

    plt.grid()
    
    return rp



# =============================================================================
# Section 5: Plotting
# =============================================================================
def plot2d(df_disaggregation_2d, var0, var, layer="neig_p", var_study="matthews_corrcoef", ax=None, var_plot="delta1"):
    """
    Plot 2D disaggregation for a given variable and layer.

    Parameters
    ----------
    df_disaggregation_2d : pd.DataFrame
        DataFrame containing disaggregation data.
    var0 : str
        First variable to disaggregate.
    var : str
        Second variable to disaggregate.
    layer : str, optional
        Layer to disaggregate, by default "neig_p".
    """


    x = df_disaggregation_2d.loc[df_disaggregation_2d["group_name"].str.contains(var0)]
    x = x.loc[x["index"] == layer]
    
    x = x.loc[x["group_name"].str.contains(var)]

    if x.empty:
        return
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(2+0.1*len(x), 3))

    if var0 in x["group_name"].values[0].split(":")[0]:
        fv = 0
    else:
        fv = 1
    
    x = pd.pivot_table(x, values=var_study, index=["group_level"], columns="model")
    
    x["delta_a"] = x["Boost"]-x["Linear"]
    x["delta_b"] = x["GNN"]-x["Boost"]

    x["delta1"] = x["GNN"]-x["Linear"]
    #x["delta2"] = 0
            
    # Melt so deltas are in the same column
    #x = pd.melt(x.reset_index(), id_vars=["group_level"], value_vars=["delta1", "delta2"])
    x = x.reset_index()
    
    x[var0] = x["group_level"].str.split(":").str[fv]
    x[var] = x["group_level"].str.split(":").str[1-fv]

    if var[0] == "m":
        g = sns.barplot(data=x, x=var, y=var_plot, hue=var0,
                ax=ax, palette=["#275268", "#6BA7C7"])
        
        
    else:
        x[var] = x[var].str.split(",").str[1].str.replace("]", "").astype(float)
        v = x[var].sort_values().drop_duplicates().values

        add = (v[-2]-v[0])/10
        x[var] = x[var].replace(99999999, v[-2]+add)
        

        #plot delta
        g = sns.lineplot(data=x, x=var, y=var_plot, hue=var0,
                ax=ax, palette=["#275268", "#6BA7C7"])
        
 
    ax.grid(axis="y")
    #Plot horizontal line at 0
    ax.axhline((1.24+0.84)/100, color="darkgray", linestyle="--", linewidth=2, zorder=0)
    if x[var_plot].max() > 0.15:
        ymax = 0.25
    else:
        ymax = 0.15
    ax.set_ylim(min([-0.005, x[var_plot].min()]), ymax)
    
    sns.move_legend(g, "upper center")
    sns.despine(left=True, bottom=True)
    plt.ylabel("Prediction gap")
    return "okay"


## Compare two correlation coefficients


def fisher_z(r):
    """Apply Fisher's z-transformation to a correlation coefficient r."""
    return 0.5 * np.log((1 + r) / (1 - r))

def se(size_group):
    """Standard error of the Fisher-transformed correlation."""
    return 1 / np.sqrt(size_group - 3)

def compare_zs(r1, n1, r2, n2):
    """
    Compare two correlation coefficients (e.g. MCC values) using Fisher's z-test.
    
    Parameters:
    - r1: MCC for group 1
    - n1: sample size of group 1
    - r2: MCC for group 2
    - n2: sample size of group 2

    Returns:
    - z_stat: the z statistic for the difference
    - p_value: two-tailed p-value
    """
    z1 = fisher_z(r1)
    z2 = fisher_z(r2)
    se1 = se(n1)
    se2 = se(n2)
    z_stat = (z1 - z2) / np.sqrt(se1**2 + se2**2)
    p_value = 2 * (1 - norm.cdf(abs(z_stat)))
    return z_stat, p_value
