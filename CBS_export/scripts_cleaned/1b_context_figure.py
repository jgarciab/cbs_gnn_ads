# %%
import pandas as pd
import netcbs_new as netcbs
import polars as pl
import numpy as np

import config as f


def create_educ_levels(lev, c="parent"):
    if lev == 9999:
        return "missing"
    elif (lev >= 3212) and (c=="parent"):
        return "postg"
    elif lev > 3000:
        return "bachelor"
    elif lev > 2000:
        return "sec"
    elif np.isnan(lev):
        return "missing"
    else:
        return "prim"


# %%
## Read sample
data = (pl.read_parquet(f.path_sample_step4)
            .select(["RINPERSOONS", "RINPERSOON", "WPOADVIESVO", "OPLNIVSOI2021AGG4HBmetNIRWO", "sum_house_income", "max_income_father", "max_income_mother"])
)
data.head()

# %%


## Add parental education
df_educ, meta = f.read_file_current_version(f.path_max_education, 2023, folder="2023")

df_educ = df_educ.loc[df_educ["RINPERSOONS"] == "R"]
df_educ["OPLNIVSOI2021AGG4HBmetNIRWO"] = df_educ["OPLNIVSOI2021AGG4HBmetNIRWO"].replace("", np.nan).astype(float)
df_educ["OPLNIVSOI2021AGG4HGmetNIRWO"] = df_educ["OPLNIVSOI2021AGG4HGmetNIRWO"].replace("", np.nan).astype(float)
df_educ = df_educ.loc[:, ["RINPERSOON", "OPLNIVSOI2021AGG4HBmetNIRWO", "OPLNIVSOI2021AGG4HGmetNIRWO"]]
df_educ.columns = ["RINPERSOON", "educ_b", "educ_g"]
df_educ["RINPERSOONS"] = "R"



query = "[educ_b, educ_g] -> Family[301] -> Sample"
df_sample_educ_f = netcbs.transform(
    query,
    df_sample=data,
    df_agg=df_educ,
    year=2011,
    agg_funcs=["min", "max", "count"]
    )

# Show statistics of number of children with 0,1,2 parents with info
df_sample_educ_f["count_educ_b"].value_counts()

# %%
# Add child characteristics
df_sample_test = pd.merge(df_sample_educ_f.to_pandas(), df_educ, on=["RINPERSOON"])

# Add education level
df_sample_test["educ_b"] = df_sample_test["educ_b"].astype(float).apply(create_educ_levels, c="child")
df_sample_test["educ_g"] = df_sample_test["educ_g"].astype(float).apply(create_educ_levels, c="child")
df_sample_test["educ_b2"] = df_sample_test["educ_b"] == "bachelor" # completing univ
df_sample_test["educ_g2"] = df_sample_test["educ_g"] == "bachelor" # completing univ
df_sample_test["max_educ_b"] = df_sample_test["max_educ_b"].map(create_educ_levels)


# Income level
df_sample_test["sum_house_income_cut"] = pd.qcut(df_sample_test["sum_house_income"], q=10, labels=False)


# Controlling by type of advies
low_advies = ["10", "21", "27", "23", "20", "31", "25", "22", "35", "30", "33", "34","26", "32", "24"]
low_with_option = ["29","28","37", "36"]
mid_advies = ["50","42", "40","43", "41","51"]
mid_with_option = ["53","52","45", "44"]
highest_advies = ["70","61","60"]


df_sample_test["advies"] = df_sample_test["WPOADVIESVO"].map(lambda x: 
                                                              "high"   if x in highest_advies else 
                                                             ("mid_wo" if x in mid_with_option else 
                                                             ("mid"    if x in mid_advies else
                                                             ("low_wo" if x in low_with_option else
                                                             ("low"    if x in low_advies else 
                                                              np.nan)))))

df_sample_test["sum_house_income_cut"] = df_sample_test["sum_house_income_cut"].fillna(-1)

# %%
# By income
x = pd.crosstab([df_sample_test["educ_g"], df_sample_test["educ_b"]], df_sample_test["sum_house_income_cut"])
x = x.loc[["prim", "sec", "bachelor"], :]
x.to_excel("../results/to_export2/attainment_by_parent_income.xlsx")
x

# %%
# By education
x = pd.crosstab([df_sample_test["advies"], df_sample_test["educ_b2"]], df_sample_test["max_educ_b"])
x.to_excel("../results/to_export2/attainment_by_advies_and_parent_educ.xlsx")
x



# %%
# By income and education
x = pd.crosstab([df_sample_test["advies"], df_sample_test["educ_b2"]], df_sample_test["sum_house_income_cut"])
x.loc["low_wo", [1]] = np.nan
x.loc[["low", "low_wo", "mid", "mid_wo"], [-1]] = np.nan
x.to_excel("../results/to_export2/attainment_by_advies_and_parent_income.xlsx")
x

# %%
df_sample_test["Share completing college (%)"] = df_sample_test["educ_b2"] * 100

# %%
import seaborn as sns
import pylab as plt
sns.catplot(kind="bar", data=df_sample_test, x="advies", y="Share completing college (%)", hue="max_educ_b", aspect=1.6, hue_order=["prim","sec","bachelor","postg"], order=["low", "mid","low_wo","mid_wo","high"], palette="Blues")
plt.ylim(0, 80.1)
plt.tight_layout()
plt.savefig("../results/to_export2/attainment_by_advies_and_education.pdf")

# %%
df_sample_test.loc[(df_sample_test["advies"] == "low_wo") & (df_sample_test["sum_house_income_cut"].isin([1])), "Share completing college (%)"] = np.nan
df_sample_test.loc[(df_sample_test["advies"].isin(["low", "low_wo", "mid", "mid_wo"])) & (df_sample_test["sum_house_income_cut"].isin([-1])), "Share completing college (%)"] = np.nan


# %%
import seaborn as sns



sns.catplot(kind="bar", data=df_sample_test, x="advies", y="Share completing college (%)", hue="sum_house_income_cut", aspect=2, 
            hue_order=range(-1,10), order=["low", "mid","low_wo","mid_wo","high"], palette="Blues")
plt.ylim(0,80.1)

plt.tight_layout()
plt.savefig("../results/to_export2/attainment_by_advies_and_income.pdf")

# %%


# %%



