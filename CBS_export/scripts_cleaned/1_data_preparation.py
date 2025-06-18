# %%
"""
This script processes education, income, and family data from multiple sources.
It reads and merges all needed files, computes descriptive statistics, and prepares 
data for graph neural network modeling.

Sections:
	0: Imports & Setup
	1: Create Sample (Children Leaving Primary School)
	2: Add Outcome Variable and Save Sample
	3: Test Outcome Differences (Obtained and Attended)
	4: Convert BO Education Data to Parquet
	5: Convert Income and Education to Parquet & Sanity Checks
	6: Process Education Data for 2013 and Compute Missingness
	7: Process Income Data and Merge with Education Data
	8: Add Alive/Living Flag and Gemeente Information
	9: Process Historical Address Data (Registration Data) with Polars
	10: Create Variables at Different Levels (Education, Income, Family, School)
	11: Prepare Data for Modeling
	12: Compute Summary Statistics and Correlations
	13: Plotting Example – Mother Income vs. Outcome
	14: Prepare Data for Graph Neural Network (GNN)
	13: Network Statistics


"""

# %%
# ===============================
# Section 0: Imports & Setup
# ===============================
import os
import pickle
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import pylab as plt
import polars as pl
import torch
from sklearn.preprocessing import MinMaxScaler
from torch_geometric.data import HeteroData

# Custom modules
import config as f
import netcbs_new as netcbs_new
import netcbs

# %%
# ===============================
# Section 1: Create Sample (children leaving primary school)
# ===============================
# Read education data for 2010 and 2011.
df_educ, meta = f.read_file_current_version(f.path_bo_education, 2010)
df_educ1, meta = f.read_file_current_version(f.path_bo_education, 2011)

# Filter out observations without a valid RINPERSOON in 2011.
df_educ_f1 = df_educ1.loc[df_educ1["RINPERSOON"] != ""]

# Keep only 8th grade students (WPOLEERJAAR == " 8") with a valid RINPERSOON,
# then merge with 2011 data to check that they are no longer in primary school.
df_educ_f = (
    df_educ.loc[(df_educ["WPOLEERJAAR"] == " 8") & (df_educ["RINPERSOON"] != "")]
    .merge(
        df_educ_f1[["RINPERSOON", "RINPERSOONS"]],
        on=["RINPERSOON", "RINPERSOONS"],
        how="left",
        indicator=True,
    )
)

# Print merge statistics.
print(df_educ_f["_merge"].value_counts())  # e.g., shows number of matched vs. left_only

# Keep only rows that appear only in the left file (i.e. those not in primary in 2011)
df_educ_f = (
    df_educ_f.loc[df_educ_f["_merge"] == "left_only"]
    .drop(columns="_merge")
    .loc[:, f.vars_education]
)

# %%
# ===============================
# Section 2: Add Outcome Variable and Save Sample
# ===============================
# Read outcome data from the 2023 education file with selected columns.
df_outcome, meta = f.read_file_current_version(
    f.path_max_education,
    2023,
    folder="2023",
    usecols=[
        "RINPERSOON",
        "RINPERSOONS",
        "OPLNRHB",
        "OPLNRHG",
        "OPLNIVSOI2021AGG4HBmetNIRWO",
        "OPLNIVSOI2021AGG4HGmetNIRWO",
    ],
)
# Merge outcome with the sample.
df_educ_f = pd.merge(df_educ_f, df_outcome, how="left", indicator=True)

# Print merge statistics.
print(df_educ_f["_merge"].value_counts())  # e.g., shows number of matched vs. left_only

# Save the resulting sample as a Parquet file.
df_educ_f.to_parquet(f.path_sample_step1, index=False)


# %%
# ===============================
# Section 2b: Process Historical Address Data (Registration Data) with Polars
# ===============================
# Compute registration time (days living in each address) for persons living in NL in 2010.
df_reg = (
    pl.scan_csv(
        f.path_gba_adres_object,
        separator=";",
        schema_overrides={"RINPERSOON": pl.String},
    )
    .filter(pl.col("GBADATUMEINDEADRESHOUDING") > 20100000)
    .with_columns([pl.lit(20100101).alias("min_date"), pl.lit(20231231).alias("max_date")])
    .with_columns(
        [
            pl.max_horizontal("min_date", "GBADATUMAANVANGADRESHOUDING").alias("min_date"),
            pl.min_horizontal("max_date", "GBADATUMEINDEADRESHOUDING").alias("max_date"),
        ]
    )
    .with_columns(
        [
            pl.col("min_date").cast(pl.String).str.strptime(pl.Date, "%Y%m%d").alias("start_date"),
            pl.col("max_date").cast(pl.String).str.strptime(pl.Date, "%Y%m%d").alias("end_date"),
        ]
    )
    .select(
        [
            "RINPERSOON",
            "RINPERSOONS",
            (pl.lit(1) + (pl.col("end_date") - pl.col("start_date")).dt.total_days()).alias("reg_time"),
        ]
    )
    .group_by(["RINPERSOON", "RINPERSOONS"])
    .sum()
    .collect()
)
print(df_reg)

# Join registration time to the sample from step 1.
df_sample = (
    pl.read_parquet(f.path_sample_step1)
    .join(df_reg, on=["RINPERSOON", "RINPERSOONS"], how="left")
)
print(df_sample.head())

# Filter the sample: keep observations with a valid outcome ("_merge" == "both") and with reg_time > 12 years.
print("Number of students", df_sample.shape[0])
df_sample = df_sample.filter(pl.col("_merge") == "both")
print("and with outcome available", df_sample.shape[0])
df_sample = df_sample.filter(pl.col("reg_time") > 12 * 365)
print("and living at least 12 years in NLD", df_sample.shape[0])
df_sample.write_parquet(f.path_sample_step2)

# Number of students 194017
# and with outcome available 189283
# and living at least 12 years in NLD 188011

# %%
# ===============================
# Section 3: Test Outcome Differences (Obtained and Attended)
# ===============================
# Create a crosstab to test differences between education outcomes.
ct = pd.crosstab(
    df_educ_f["OPLNIVSOI2021AGG4HBmetNIRWO"].str[:2],
    df_educ_f["OPLNIVSOI2021AGG4HGmetNIRWO"].str[:2],
)
print(ct)

# %%
# ===============================
# Section 4: Convert BO Education Data to Parquet
# ===============================
# Read education data for 2010 with selected variables.
df_educ, meta = f.read_file_current_version(
    f.path_bo_education, 2010, usecols=f.vars_education
)
# Convert selected columns from strings to float.
for col in [
    "WPOGEWICHT",
    "WPOUITSLAGEINDTOETS",
    "WPOVERBLIJFSJRBO",
    "WPOVERBLIJFSJRSBO",
    "WPOVERBLIJFSJRINST",
    "WPOGROEPSGROOTTE",
]:
    df_educ[col] = df_educ[col].replace("", np.nan).astype(float)

# Save the processed BO education data.
df_educ.to_parquet(f.path_bo_file10, index=False)

# %%
# ===============================
# Section 5: Convert Income and Education to Parquet & Sanity Checks
# ===============================
# Read background (age) data for 2010.
df_back, meta = f.read_file_current_version(f.path_background, folder="2010", year=2010)
df_back = df_back.loc[df_back["RINPERSOON"] != ""]
print(df_back.shape)

# Read background data for 2023 with same columns.
df_back23, meta = f.read_file_current_version(
    f.path_background, folder="2023", year=2023, usecols=list(df_back.columns)
)
df_back23 = df_back23.loc[df_back23["RINPERSOON"] != ""]
print(df_back23.shape)

# Sanity check: Ensure migration information is consistent between 2010 and 2023.
df_test = pd.merge(
    df_back,
    df_back23,
    on=["RINPERSOON", "RINPERSOONS"],
    how="inner",
    validate="1:1",
)
for col in df_back.columns:
    if col not in {"RINPERSOON", "RINPERSOONS"}:
        equal_counts = (df_test[f"{col}_x"] == df_test[f"{col}_y"]).value_counts().to_dict()
        print(col, equal_counts, equal_counts.get(True, 0) / len(df_test))
    else:
        print(col)

# %%
# ===============================
# Section 6: Process Education Data for 2013 and Compute Missingness
# ===============================
# Read education data for 2013.
df_educ, meta = f.read_file_current_version(
    f.path_max_education,
    2013,
    folder="2013",
    usecols=[
        "RINPERSOON",
        "RINPERSOONS",
        "OPLNRHB",
        "OPLNRHG",
        "OPLNIVSOI2016AGG4HBMETNIRWO",
        "OPLNIVSOI2016AGG4HGMETNIRWO",
    ],
)
df_educ = df_educ.loc[df_educ["RINPERSOON"] != ""]

# Merge education data with background (age) data.
df_educ = pd.merge(df_back, df_educ, on=["RINPERSOON", "RINPERSOONS"], how="outer", validate="1:1")

# Merge additional 2023 education data.
df_educ = pd.merge(
    df_educ,
    (
        f.read_file_current_version(
            f.path_max_education,
            2023,
            folder="2023",
            usecols=[
                "RINPERSOON",
                "RINPERSOONS",
                "OPLNRHB",
                "OPLNRHG",
                "OPLNIVSOI2021AGG4HBmetNIRWO",
                "OPLNIVSOI2021AGG4HGmetNIRWO",
            ],
        )[0]
        .query("RINPERSOON != ''")
    ),
    on=["RINPERSOON", "RINPERSOONS"],
    how="outer",
    indicator=True,
    validate="1:1",
)

# Display a sample of the merged education data.
print(df_educ.head())

# Compute descriptive statistics on missing attainment.
df_test = df_educ.copy()
df_test["m_13"] = df_test["OPLNIVSOI2016AGG4HBMETNIRWO"].fillna("9") == "9"
df_test["m_23"] = (
    (df_test["OPLNIVSOI2021AGG4HBmetNIRWO"].fillna("9") == "9")
    & (df_test["OPLNIVSOI2016AGG4HBMETNIRWO"].fillna("9") == "9")
)
df_test["year"] = df_test["GBAGEBOORTEJAAR"].astype(float)
print(np.sum(np.isnan(df_test["year"])), len(df_test))

df_test_agg = df_test.groupby("year")[["m_13", "m_23"]].mean()
plt.plot(df_test_agg.index, df_test_agg["m_13"], label="2013")
plt.plot(df_test_agg.index, df_test_agg["m_23"], label="2023")
plt.legend()
plt.show()

# Create and save a summary table.
x = pd.concat(
    [
        df_test.groupby("year")[["m_13", "m_23"]].sum(),
        df_test.groupby("year")[["m_13", "m_23"]].count(),
    ],
    axis=1,
)
x = x.loc[x.min(1) >= 1000]
x = x.loc[1920:]
x.columns = ["attainment_missing_13", "attainment_missing_23", "total_13", "total_23"]
x.to_excel(f"{f.path_results}/to_export/missing_education.xlsx")
print(x)

# Analyze recovery of educational attainment in 2023 for those missing in 2013.
df_test_miss = df_test.loc[df_test["m_13"]].copy()
df_test_miss.loc[:, "OPLNIVSOI2021AGG4HBmetNIRWO"] = (
    df_test_miss["OPLNIVSOI2021AGG4HBmetNIRWO"].fillna("9").str[0]
)
df_test_miss = df_test_miss.groupby(["year", "OPLNIVSOI2021AGG4HBmetNIRWO"]).count().reset_index()
df_test_miss["sum"] = df_test_miss.groupby("year")["GBAGEBOORTEJAAR"].transform("sum")
for edu_type, data in df_test_miss.groupby("OPLNIVSOI2021AGG4HBmetNIRWO"):
    if edu_type == "9":
        continue
    plt.plot(data["year"], data["GBAGEBOORTEJAAR"] / data["sum"], label=str(edu_type))
plt.legend()
plt.show()

# %%
# ===============================
# Section 7: Process Income Data and Merge with Education Data
# ===============================
# Read income data for 2011 and convert missing values.
df_income, meta = f.read_file_current_version(f.path_income, 2011, usecols=f.var_income)
df_income = df_income.replace(9999999999, np.nan)

# Merge the education and income data.
df_total = pd.merge(
    df_educ, df_income, how="left", validate="1:1", on=["RINPERSOON", "RINPERSOONS"]
)
df_total.to_parquet(f.path_full_income_ed, index=False)

# %%
# ===============================
# Section 8: Add Alive/Living Flag and Gemeente Information
# ===============================
# Read gemeente object file and a sample row to inspect metadata.
f.path_gemeente_object = "G:/BouwenWonen/VSLGTAB"
_, meta = f.read_file_current_version(
    f.path_gemeente_object, "20", usecols=["SOORTOBJECTNUMMER", "RINOBJECTNUMMER", "gem2010"], n_rows=1
)
print(meta)

# Read the full gemeente data.
df_gemeente, meta = f.read_file_current_version(
    f.path_gemeente_object, "20", usecols=["SOORTOBJECTNUMMER", "RINOBJECTNUMMER", "gem2010"]
)
# Read address data and filter for those living in NL in 2010.
df_add = (
    pl.scan_csv(
        f.path_gba_adres_object,
        separator=";",
        schema_overrides={"RINPERSOON": pl.String, "RINPERSOONS": pl.String,
                        "SOORTOBJECTNUMMER": pl.String, "RINOBJECTNUMMER": pl.String,
                        "GBADATUMEINDEADRESHOUDING": pl.String},
       )
    .select(["RINPERSOON", "RINPERSOONS", "SOORTOBJECTNUMMER", "RINOBJECTNUMMER", "GBADATUMEINDEADRESHOUDING"])
    .filter(pl.col("GBADATUMEINDEADRESHOUDING") > "20100000")
    .unique(subset=["RINPERSOONS", "RINPERSOON"])
    .collect()
    .to_pandas()
)

# Merge with gemeente info and add alive flag.
df_add = pd.merge(df_add, df_gemeente, how="left")
df_add["LIVE2010"] = 1
df_add.to_parquet(f.path_alive_gemeente, index=False)
print(df_add.shape)


# %%
# ===============================
# Section 10a: Add registration time
# ===============================
# Read the sample with registration time.
df_sample = pl.read_parquet(f.path_sample_step2)
print(df_sample.head())

# Merge education, income, and alive/gemeente data.
df_full = (
    pl.scan_parquet(f.path_full_income_ed)
    .select(
        [
            "RINPERSOON",
            "RINPERSOONS",
            "GBAGENERATIE",
            "GBAGESLACHT",
            "GBAGEBOORTEJAAR",
            "GBAHERKOMSTGROEPERING",
            "INPBELI",
            "INPPINK",
            "INPT5210WW",
            "OPLNIVSOI2016AGG4HBMETNIRWO",
            "OPLNIVSOI2021AGG4HBmetNIRWO",
        ]
    )
    .join(pl.scan_parquet(f.path_alive_gemeente), on=["RINPERSOON", "RINPERSOONS"], how="left")
    .with_columns(
        pl.col("GBAGENERATIE").replace("-", None).cast(pl.Float32),
        pl.col("GBAGEBOORTEJAAR").replace("-", None).cast(pl.Float32),
        pl.col("INPPINK").replace("-", None).cast(pl.Float32),
        (pl.col("GBAGESLACHT") == "1").cast(pl.Float32).alias("gender_male"),
    )
    .with_columns(
        (
            pl.when(pl.col("GBAGEBOORTEJAAR") > 1980)
            .then(pl.col("OPLNIVSOI2016AGG4HBMETNIRWO").str.slice(0, 1) == "3")
            .otherwise(pl.col("OPLNIVSOI2021AGG4HBmetNIRWO").str.slice(0, 1) == "3")
        )
        .cast(pl.Float32)
        .alias("attainment_3")
    )
    .collect()
)
# Add rank for income.
df_full = df_full.with_columns(
    (pl.col("INPBELI").rank().cast(pl.Float64) / pl.col("INPBELI").count()).alias("INPBELI_rank")
)
print(df_full.head())
df_full.write_parquet(f.path_df_full)

# %%
# ===============================
# Section 10: Create Variables at Different Levels (Education, Income, Family, School)
# ===============================
# Read the sample with registration time.

# Process school-level data from BO registration.
df_bo = pl.scan_parquet(f.path_bo_file10).filter(pl.col("RINPERSOON") != "")
query = "[INPBELI, GBAGENERATIE, INPPINK] -> Family[301] -> Sample"
df_bo_parents = netcbs.transform(
    query,
    df_sample=df_bo,
    df_agg=df_full,
    year=2011,
    agg_funcs=[pl.mean, pl.sum, pl.count],
)
df_bo_parents = df_bo_parents.with_columns(
    (pl.col("sum_INPBELI").rank().cast(pl.Float64) / pl.col("sum_INPBELI").count()).alias("sum_INPBELI_rank")
)
print(df_bo_parents["count_INPBELI"].value_counts())

# Add gemeente info and population count.
df_bo_parents = (
    df_bo_parents.join(
        df_full.select(["RINPERSOON", "RINPERSOONS", "gem2010"]),
        on=["RINPERSOON", "RINPERSOONS"],
        how="left",
    )
    .join(
        df_full.group_by("gem2010").count().sort(by="count"),
        on=["gem2010"],
        how="left",
    )
)

# Get schoolmate information.
query = "[WPOGEWICHT, sum_INPBELI, sum_INPBELI_rank, mean_INPPINK, one] -> Schoolmates[all] -> Sample"
df_sample_s = netcbs.transform(
    query,
    df_sample=df_sample,
    df_agg=df_bo_parents.with_columns(pl.lit(1).alias("one")),
    year=2011,
    agg_funcs=[pl.mean, pl.sum, pl.std],
)
print(df_sample_s.head())

# Calculate school characteristics.
agg_funcs = [pl.mean, pl.std, pl.count]
var_aggs = [
    "WPOGEWICHT",
    "WPOGROEPSGROOTTE",
    "mean_INPBELI",
    "mean_GBAGENERATIE",
    "count",
    "mean_INPPINK",
]
df_school_vars = (
    df_bo_parents.group_by(["WPOBRIN_crypt", "WPOBRINVEST", "WPODENOMINATIE"])
    .agg(
        [
            agg_func(agg_col).alias(f"{agg_func.__name__}_{agg_col}")
            for agg_func in agg_funcs
            for agg_col in var_aggs
        ]
    )
    .select(
        [
            "WPOBRIN_crypt",
            "WPOBRINVEST",
            "WPODENOMINATIE",
            "mean_WPOGEWICHT",
            "std_WPOGEWICHT",
            pl.col("mean_mean_INPBELI").alias("mean_income"),
            pl.col("std_mean_INPBELI").alias("std_income"),
            pl.col("mean_WPOGROEPSGROOTTE").alias("mean_class_size"),
            pl.col("mean_count").alias("urbanity"),
            pl.col("mean_mean_INPPINK").alias("mean_parents_with_income"),
        ]
    )
)
df_school_vars.write_parquet(f.path_schools_var)
print(df_school_vars)

# Process nuclear family and extended family variables (siblings, parental education/income, grandparents).
query = "[n_siblings] -> Family[306,307,319] -> Sample"
df_sample_sib = netcbs.transform(
    query,
    df_sample=df_sample_s,
    df_agg=df_full.with_columns(pl.col("LIVE2010").alias("n_siblings")),
    year=2011,
    agg_funcs=[pl.count],
)
# Process parental information.
query = "[educ_b_father, income_father, income_father_rank, known_father] -> Family[301] -> Sample"
df_sample_sib_par = netcbs.transform(
    query,
    df_sample=df_sample_sib,
    df_agg=(
        df_full.filter(pl.col("GBAGESLACHT") == "1")
        .with_columns(
            pl.col("OPLNIVSOI2021AGG4HBmetNIRWO").str.slice(0, 2).alias("educ_b_father"),
            pl.col("INPBELI").alias("income_father"),
            pl.col("INPBELI_rank").alias("income_father_rank"),
            pl.col("LIVE2010").alias("known_father"),
        )
    ),
    year=2011,
    agg_funcs=[pl.max, pl.count],
)
query = "[educ_b_mother, income_mother, income_mother_rank, known_mother] -> Family[301] -> Sample"
df_sample_sib_par = netcbs.transform(
    query,
    df_sample=df_sample_sib_par,
    df_agg=(
        df_full.filter(pl.col("GBAGESLACHT") == "2")
        .with_columns(
            pl.col("OPLNIVSOI2021AGG4HBmetNIRWO").str.slice(0, 2).alias("educ_b_mother"),
            pl.col("INPBELI").alias("income_mother"),
            pl.col("INPBELI_rank").alias("income_mother_rank"),
            pl.col("LIVE2010").alias("known_mother"),
        )
    ),
    year=2011,
    agg_funcs=[pl.max, pl.count],
)
df_sample_sib_par = df_sample_sib_par.with_columns(
    (pl.col("count_educ_b_father") + pl.col("count_educ_b_mother")).alias("count_educ_b")
)

# Extended family: grandparents.
query = "[grandparent_INPBELI, grandparent_INPBELI_rank, grandparent_alive] -> Family[303] -> Sample"
df_sample_sib_par_gr = netcbs.transform(
    query,
    df_sample=df_sample_sib_par,
    df_agg=df_full.with_columns(
        pl.col("INPBELI").alias("grandparent_INPBELI"),
        pl.col("INPBELI_rank").alias("grandparent_INPBELI_rank"),
        pl.col("LIVE2010").alias("grandparent_alive"),
    ),
    year=2010,
    agg_funcs=[pl.min, pl.max, pl.count],
)
f.path_sample_step3 = "../data_processing/sample_education_outcome_family.parquet"
df_sample_sib_par_gr.write_parquet(f.path_sample_step3)

# Check grandparents' gemeente.
path_family = netcbs.format_path("Family[303]", "2010", cbsdata_path="G:/Bevolking")[0]
print(path_family)
df_grandparents_gem = (
    pl.scan_csv(
        path_family, separator=";", schema_overrides={"RINPERSOON": pl.String, "RINPERSOONRELATIE": pl.String}
    )
    .filter(pl.col("RELATIE") == 303)
    .collect()
    .join(
        df_sample.select(["RINPERSOON", "RINPERSOONS"]),
        on=["RINPERSOON", "RINPERSOONS"],
        how="right",
    )
    .join(
        df_full.select(["RINPERSOON", "RINPERSOONS", "gem2010"]),
        on=["RINPERSOON", "RINPERSOONS"],
        how="left",
    )
    .join(
        df_full.select(["RINPERSOON", "RINPERSOONS", "gem2010"]),
        left_on=["RINPERSOONRELATIE", "RINPERSOONSRELATIE"],
        right_on=["RINPERSOON", "RINPERSOONS"],
        how="left",
    )
)
df_grandparents_gem = (
    df_grandparents_gem.with_columns((pl.col("gem2010") == pl.col("gem2010_right")).alias("grandparents_same_gemeente"))
    .group_by(["RINPERSOON", "RINPERSOONS"])
    .agg([pl.mean("grandparents_same_gemeente")])
)
df_sample_sib_par_gr = df_sample_sib_par_gr.join(df_grandparents_gem, on=["RINPERSOON", "RINPERSOONS"], how="left")
df_sample_sib_par_gr.write_parquet(f.path_sample_step3)

# Housemates.
query = "[house_income, house_income_rank] -> Housemates[401] -> Sample"
df_sample_sib_par_gr = netcbs.transform(
    query,
    df_sample=df_sample_sib_par_gr,
    df_agg=df_full.select(
        "RINPERSOON",
        "RINPERSOONS",
        pl.col("INPBELI").alias("house_income"),
        pl.col("INPBELI_rank").alias("house_income_rank"),
        pl.col("attainment_3").alias("neig_educ"),
    ),
    year=2011,
    agg_funcs=[pl.sum, pl.mean, pl.std, pl.count],
)
df_sample_sib_par_gr = df_sample_sib_par_gr.with_columns(
    (pl.col("sum_house_income").rank().cast(pl.Float64) / pl.col("sum_house_income").count()).alias("sum_house_income_rank")
)
df_sample_sib_par_gr.write_parquet(f.path_sample_step3)

# %%
# ===============================
# Section 10c: Create Variables at Different Levels (Education, Income, Family, School)
# ===============================
import os
import pickle
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import pylab as plt
import polars as pl
import torch
from sklearn.preprocessing import MinMaxScaler
from torch_geometric.data import HeteroData

# Custom modules
import config as f
import netcbs_new as netcbs_new
import netcbs

df_full = pl.read_parquet(f.path_df_full)

# Final sample: join with additional individual characteristics.
df_sample_final = pl.read_parquet(f.path_sample_step3)
df_sample_final = df_sample_final.join(
    df_full.select(["RINPERSOON", "RINPERSOONS", "GBAGENERATIE", "GBAGESLACHT", "GBAGEBOORTEJAAR", "GBAHERKOMSTGROEPERING", "gem2010"]),
    on=["RINPERSOON", "RINPERSOONS"],
    how="left",
)
print(df_sample_final.shape)

# Neighbors.
query = "[neig_income, neig_income_rank, neig_educ] -> Neighbors[101] -> Sample"
df_sample_final = netcbs_new.transform(
    query,
    df_sample=df_sample_final,
    df_agg=df_full.select(
        "RINPERSOON",
        "RINPERSOONS",
        pl.col("INPBELI").alias("neig_income"),
        pl.col("INPBELI_rank").alias("neig_income_rank"),
        pl.col("attainment_3").alias("neig_educ"),
    ),
    year=2011,
    agg_funcs=["mean", "stddev_samp"],
)
f.path_sample_step4 = "../data_processing/sample_education_outcome_family_migration.parquet"
df_sample_final.write_parquet(f.path_sample_step4)
print(df_sample_final.head())

# %%
# ===============================
# Section 11: Prepare Data for Modeling
# ===============================
# Merge with school-level variables.
df_schools = pl.read_parquet(f.path_schools_var)
df_schools = df_schools.select(
    ["WPOBRIN_crypt", "WPOBRINVEST", "WPODENOMINATIE", "mean_class_size", "urbanity", "mean_parents_with_income"]
)
df_sample_final_n = df_sample_final.join(
    df_schools,
    on=["WPOBRIN_crypt", "WPOBRINVEST", "WPODENOMINATIE"],
    how="left",
    validate="m:1",
)
print(df_sample_final_n.columns)


df_sample_p = df_sample_final_n.select([
    "RINPERSOONS",
    "RINPERSOON",
    pl.col("GBAGENERATIE").alias("ind_migration_generation"),
    pl.col("GBAGESLACHT").alias("ind_gender"),
    (pl.col("GBAGESLACHT") == "1").cast(pl.Int8).alias("ind_gender_male"),
    pl.col("GBAGEBOORTEJAAR").alias("ind_birth_year"),
    pl.col("GBAHERKOMSTGROEPERING").alias("ind_migration_background"),
    pl.col("gem2010").alias("gem_gemeente"),
    pl.col("WPOSOORTIND").alias("ind_disability"),
    (pl.col("WPOSOORTIND") != "").cast(pl.Int8).alias("ind_disability_binary"),
    pl.col("WPOTYPEPO").alias("ind_type_education"),
    (pl.col("WPOTYPEPO") == "SBO").cast(pl.Int8).alias("ind_sbo"),
    (pl.col("OPLNIVSOI2021AGG4HBmetNIRWO").str.slice(0, 1) == "3").cast(pl.Int8).alias("ind_outcome"),
    pl.col("WPOADVIESVO").alias("ind_univ_advies_cat"),
    pl.col("WPOADVIESVO").is_in({"28", "29", "36", "37", "44", "45", "52", "53", "60", "61", "70"}).cast(pl.Int8).alias("ind_univ_advies"),
    pl.col("WPOGEWICHT").replace("", None).cast(pl.Float32).alias("ind_wpogewicht"),
    pl.when((pl.col("WPOCODEEINDTOETS") != "01")).then(None).otherwise(pl.col("WPOUITSLAGEINDTOETS")).alias("ind_cito_score"),
    (pl.col("WPOCODEEINDTOETS") != "").cast(pl.Int8).alias("ind_test_taken"),
    pl.col("count_n_siblings").fill_null(0).alias("siblings_n_known"),
    (pl.col("max_educ_b_father").str.slice(0, 1) == "3").cast(pl.Int8).alias("parent_father_educ_univ"),
    (pl.col("max_educ_b_mother").str.slice(0, 1) == "3").cast(pl.Int8).alias("parent_mother_educ_univ"),
    pl.col("max_educ_b_father").alias("parent_father_educ"),
    pl.col("max_educ_b_mother").alias("parent_mother_educ"),
    pl.col("max_income_father").fill_null(0).alias("parent_father_income"),
    pl.col("max_income_mother").fill_null(0).alias("parent_mother_income"),
    pl.col("max_income_father_rank").fill_null(0).alias("parent_father_income_rank"),
    pl.col("max_income_mother_rank").fill_null(0).alias("parent_mother_income_rank"),
    pl.col("count_known_father").fill_null(0).alias("parent_father_known"),
    pl.col("count_known_mother").fill_null(0).alias("parent_mother_known"),
    pl.col("count_grandparent_alive").fill_null(0).alias("grandparents_n_known"),
    pl.col("min_grandparent_INPBELI_rank").fill_null(0).alias("grandparents_min_income_rank"),
    pl.col("max_grandparent_INPBELI_rank").fill_null(0).alias("grandparents_max_income_rank"),
    pl.col("min_grandparent_INPBELI").fill_null(0).alias("grandparents_min_income"),
    pl.col("max_grandparent_INPBELI").fill_null(0).alias("grandparents_max_income"),
    pl.col("grandparents_same_gemeente").fill_null(0),
    pl.col("mean_house_income").alias("house_mean_income"),
    pl.col("sum_house_income").alias("house_sum_income"),
    pl.col("mean_house_income_rank").alias("house_mean_income_rank"),
    pl.col("sum_house_income_rank").alias("house_sum_income_rank"),
    pl.col("count_house_income").alias("house_n_income"),
    pl.col("WPOGROEPSGROOTTE").str.replace(r"\s", "").cast(pl.Int8).alias("school_class_size"),
    pl.col("WPODENOMINATIE").alias("school_denominatie"),
    pl.col("mean_class_size").alias("school_mean_class_size"),
    pl.col("urbanity").alias("school_urbanity"),
    pl.col("mean_WPOGEWICHT").alias("school_mean_wpogewicht"),
    pl.col("std_WPOGEWICHT").alias("school_std_wpogewicht"),
    pl.col("mean_sum_INPBELI").alias("school_mean_income"),
    pl.col("std_sum_INPBELI").alias("school_std_income"),
    pl.col("mean_sum_INPBELI_rank").alias("school_mean_income_rank"),
    pl.col("std_sum_INPBELI_rank").alias("school_std_income_rank"),
    pl.col("mean_mean_INPPINK").alias("school_mean_parents_with_income"),
    pl.col("mean_neig_income").alias("neig_mean_income"),
    pl.col("stddev_samp_neig_income").alias("neig_std_income"),
    pl.col("mean_neig_income_rank").alias("neig_mean_income_rank"),
    pl.col("stddev_samp_neig_income_rank").alias("neig_std_income_rank"),
    pl.col("mean_neig_educ").alias("neig_mean_educ"),
    pl.col("stddev_samp_neig_educ").alias("neig_std_educ"),
])
df_sample_p = df_sample_p.to_pandas()

# Convert cito score to numeric.
df_sample_p["ind_cito_score"] = df_sample_p["ind_cito_score"].replace("", np.nan).astype(float)
df_sample_p.to_parquet(f.path_sample_model, index=False)
print(df_sample_p)

# %%
# ===============================
# Section 12: Compute Summary Statistics and Correlations
# ===============================
def norm_number(number: Union[float, int]) -> str:
    """
    Format a number to 4 significant digits and add commas if the number is an integer.
    
    Parameters
    ----------
    number : float or int
        The number to format.
    
    Returns
    -------
    str
        The formatted number as a string.
    """
    rounded = float(format(number, ".4g"))
    if rounded.is_integer():
        return format(int(rounded), ",")
    return format(number, ".4g")


# Compute descriptive statistics.
descriptive = df_sample_p.describe(percentiles=[0.01, 0.1, 0.5, 0.9, 0.99]).T
for var in ["mean", "std", "1%", "10%", "50%", "90%", "99%"]:
    descriptive[var] = descriptive[var].apply(norm_number)
descriptive["n"] = df_sample_p.count(axis=0)
descriptive["n_cat"] = df_sample_p.apply(lambda x: len(set(x.dropna())), axis=0)
descriptive = descriptive[["n_cat", "n", "mean", "std", "1%", "10%", "50%", "90%", "99%"]]
descriptive.loc[descriptive["n_cat"] > 10, "n_cat"] = "Cont"
print(descriptive)
descriptive.to_csv("../results/to_export/variables_stats.csv")

# Compute correlation table.
corr_table = df_sample_p.corr(numeric_only=True)
corr_table.to_csv("../results/to_export/variables_corr.csv")

# Export summary statistics to Excel.
pd.read_csv("../results/to_export/variables_stats.csv", index_col=0).to_excel("../results/to_export/variables_stats.xlsx")
pd.read_csv("../results/to_export/variables_corr.csv", index_col=0).to_excel("../results/to_export/variables_corr.xlsx")

# Spearman correlation for variables with "rank".
corr_spearman = df_sample_p.corr(method="spearman", numeric_only=True)
corr_spearman = corr_spearman.loc[[col for col in corr_spearman.columns if "rank" in col]]
corr_spearman = corr_spearman.loc[:, [col.rsplit("_", 1)[0] for col in corr_spearman.index]]
print(corr_spearman)

# %%
# ===============================
# Section 13: Plotting Example - Mother Income vs. Outcome
# ===============================
import pylab as plt

# Load data using polars.
df_sample_p = pl.read_parquet(f.path_sample_model)
n_bins = 60
var = "parent_mother_income"
edges = np.sort(np.unique(np.quantile(df_sample_p.select(var).drop_nulls(), np.linspace(0, 1, n_bins + 7))))
edges[0] = -99999999
edges[-1] = 99999999

df_sample_p = df_sample_p.with_columns(
    df_sample_p[var].cut(edges).fill_null("missing").alias("cut_" + var),
    pl.lit(1).alias("n")
)
x_plot = df_sample_p.group_by(["cut_" + var, "parent_father_known"]).agg(pl.sum("ind_outcome"), pl.count("n")).to_pandas()
d_rank = dict(
    zip(
        x_plot.sort_values(by="cut_parent_mother_income").drop_duplicates(subset="cut_parent_mother_income")[
            "cut_parent_mother_income"
        ].values,
        range(1, n_bins + 1),
    )
)
x_plot["rank"] = (100 / n_bins) * x_plot["cut_parent_mother_income"].map(d_rank)
print(sum(x_plot["n"] < 10))
x_plot.to_csv("../results/summary_mother_income_father_known.csv", index=False)
for g, data in x_plot.groupby("parent_father_known"):
    data = data.sort_values(by="rank")
    display(data.tail())
    plt.plot(data["rank"], data["ind_outcome"] / data["n"])
plt.show()

# Pivot table and export to Excel.
df_plot = pd.read_csv("../results/summary_mother_income_father_known.csv").rename(
    columns={"n": "sample_size", "ind_outcome": "n_university"}
)
df_plot = df_plot.loc[df_plot["n_university"] >= 10]
a = pd.pivot_table(
    df_plot,
    values=["sample_size", "n_university"],
    index=["cut_parent_mother_income", "rank"],
    columns="parent_father_known",
)
a = a.sort_values(by="rank")
a.to_excel("../results/to_export/summary_mother_income_father_known.xlsx")
print(a)
print(a.sum())
print(a.sort_values(by=("n_university", 0)))

# %%
# ===============================
# Section 15: Prepare Data for Graph Neural Network (GNN)
# ===============================
from torch_geometric.data import HeteroData

def get_relations(
    sample: pl.DataFrame, link: str, year: str = "2011", collect: bool = True
) -> pl.DataFrame:
    """
    Retrieve and join relational data based on a given link.
    
    Parameters
    ----------
    sample : pl.DataFrame
        The sample data containing the identifier column "RINPERSOON".
    link : str
        The relation query string, e.g., "Schoolmates[all]".
    year : str, optional
        The reference year for the relation (default is "2011").
    collect : bool, optional
        Whether to call .collect() on the lazy frame (default is True).
    
    Returns
    -------
    pl.DataFrame
        The joined dataframe containing "RINPERSOON" and "RINPERSOONRELATIE".
    """
    # Create path and types using netcbs.
    path_edgelist, types = netcbs.format_path(link, year, cbsdata_path="G:/Bevolking")
    df = (
        pl.scan_csv(
            path_edgelist,
            separator=";",
            schema_overrides={"RINPERSOON": pl.String, "RINPERSOONRELATIE": pl.String},
        )
        .select(["RINPERSOON", "RINPERSOONRELATIE", "RELATIE"])
        .filter(pl.col("RELATIE").is_in(set(types)))
    )
    # Join relational data with the sample.
    df = (
        pl.LazyFrame(sample)
        .join(df, how="left", on="RINPERSOON")
        .select(["RINPERSOON", "RINPERSOONRELATIE"])
    )
    if collect:
        df = df.collect()
        print("Network merged", len(df))
    return df

# Map child identifiers to new numeric IDs.
dl_chlid = pl.read_parquet(f.path_sample_model).select(["RINPERSOON"])
dl_chlid_anti = dl_chlid.select(pl.col("RINPERSOON").alias("RINPERSOONRELATIE"))
child_rins = dl_chlid["RINPERSOON"].to_numpy()
d_child_rin_id = dict(zip(child_rins, range(len(child_rins))))
with open("../data_processing/d_child_rin_id.pickle", "wb+") as file:
    pickle.dump(d_child_rin_id, file)

# Save edge data for schoolmates.
(get_relations(dl_chlid, "Schoolmates[all]")
    .join(
        dl_chlid.select(pl.col("RINPERSOON").alias("RINPERSOONRELATIE")),
        on="RINPERSOONRELATIE",
        how="semi",
    )
    .with_columns(
        [
            pl.col("RINPERSOON").replace_strict(d_child_rin_id).alias("src"),
            pl.col("RINPERSOONRELATIE").replace_strict(d_child_rin_id).alias("tgt"),
        ]
    )
    .write_parquet("../data_processing/edges_schoolmates.parquet")
)

# Child --> neighbor --> child.
df_rel = get_relations(dl_chlid, "Neighbors[101]")
df_rel = df_rel.join(
    dl_chlid.select(pl.col("RINPERSOON").alias("RINPERSOONRELATIE")),
    on="RINPERSOONRELATIE",
    how="semi",
)
print("Removed non-sample", len(df_rel))
(df_rel.with_columns(
    [
        pl.col("RINPERSOON").replace_strict(d_child_rin_id).alias("src"),
        pl.col("RINPERSOONRELATIE").replace_strict(d_child_rin_id).alias("tgt"),
    ]
).write_parquet("../data_processing/edges_neig_schoolmates.parquet"))

# Parent relations.
edges_parents = get_relations(dl_chlid, "Family[301]")
print(edges_parents.shape)
dl_parents = edges_parents.select(pl.col("RINPERSOONRELATIE").alias("RINPERSOON"))
edges_grandparents = get_relations(dl_parents, "Family[301]")
print(edges_grandparents.shape)
edges_neig = (
    get_relations(dl_parents, "Neighbors[101]")
    .join(dl_chlid_anti, on="RINPERSOONRELATIE", how="anti")
)
print(edges_neig.shape)

# Create a mapping for parent nodes.
dl_full = pl.read_parquet(f.path_df_full)
av_rins = set(dl_full["RINPERSOON"])
persons_rin = np.unique(
    np.concatenate(
        [
            edges_parents["RINPERSOONRELATIE"].drop_nulls().to_numpy(),
            edges_grandparents["RINPERSOONRELATIE"].drop_nulls().to_numpy(),
            edges_neig["RINPERSOONRELATIE"].drop_nulls().to_numpy(),
        ]
    )
)
persons_rin = [r for r in persons_rin if r in av_rins]
d_parent_rin_id = dict(zip(persons_rin, range(len(persons_rin))))
with open("../data_processing/d_parent_rin_id.pickle", "wb+") as file:
    pickle.dump(d_parent_rin_id, file)

# Convert edge files to numeric IDs for PyTorch.
(edges_parents.with_columns(
    [
        pl.col("RINPERSOON").replace_strict(d_child_rin_id).alias("src"),
        pl.col("RINPERSOONRELATIE").replace_strict(d_parent_rin_id, default=None).alias("tgt"),
    ]
)
.drop_nulls()
.write_parquet("../data_processing/edges_parents.parquet"))

(edges_grandparents.with_columns(
    [
        pl.col("RINPERSOON").replace_strict(d_parent_rin_id, default=None).alias("src"),
        pl.col("RINPERSOONRELATIE").replace_strict(d_parent_rin_id, default=None).alias("tgt"),
    ]
)
.drop_nulls()
.write_parquet("../data_processing/edges_grandparents.parquet"))

(edges_neig.with_columns(
    [
        pl.col("RINPERSOON").replace_strict(d_parent_rin_id, default=None).alias("src"),
        pl.col("RINPERSOONRELATIE").replace_strict(d_parent_rin_id, default=None).alias("tgt"),
    ]
)
.drop_nulls()
.write_parquet("../data_processing/edges_neig.parquet"))

# Create hetero-data for PyTorch Geometric.
with open("../data_processing/d_parent_rin_id.pickle", "rb+") as file:
    d_parent_rin_id = pickle.load(file)
with open("../data_processing/d_child_rin_id.pickle", "rb+") as file:
    d_child_rin_id = pickle.load(file)

dl_child = (
    pl.read_parquet(f.path_sample_for_models_preproc_imp)
    .with_columns(pl.col("RINPERSOON").replace_strict(d_child_rin_id).alias("ID"))
)

# Requires running the first few cells of notebook 2 (sorry!)
# Add train/test split.
df_train = pl.read_parquet(f.path_sample_model_index_rinpersoon)
dl_child = dl_child.join(
    df_train.with_columns(pl.lit("train").alias("train")),
    how="left",
    on=["RINPERSOON", "RINPERSOONS"],
)
dl_child = dl_child.with_columns(pl.col("train").fill_null("test"))
print(dl_child.head())

# Transform person data.
dl_full = pl.read_parquet(f.path_df_full)
mm_scaler = MinMaxScaler()
by = mm_scaler.fit_transform(dl_full.select("GBAGEBOORTEJAAR"))
dl_full = (
    dl_full.with_columns(
        pl.Series("birth_year", by.reshape(-1)),
        pl.col("RINPERSOON").replace_strict(d_parent_rin_id, default=None).alias("ID"),
    )
    .drop_nulls(subset=["ID"])
    .sort(by="ID")
)
dl_full = dl_full.select(
    [
        "RINPERSOON",
        "ID",
        pl.col("GBAGENERATIE").fill_null(0),
        pl.col("birth_year").fill_nan(0),
        (pl.col("GBAGESLACHT") == "1").cast(pl.Float32).fill_null(0.5).alias("gender_male"),
        pl.col("attainment_3").fill_null(0),
        pl.col("attainment_3").is_null().cast(pl.Float32).alias("attainment3_mssing"),
        pl.col("INPBELI_rank").fill_null(0),
        pl.col("INPBELI_rank").is_null().cast(pl.Float32).alias("income_missing"),
    ]
)
print(dl_full.select(["GBAGENERATIE", "birth_year", "gender_male", "attainment_3", "attainment3_mssing", "INPBELI_rank", "income_missing"]).count().to_pandas().T)

# Child data processing.
cols_keep = [
    "minmax_ind_birth_year",
    "minmax_ind_migration_generation",
    "other_ind_gender_male",
    "other_ind_disability_binary",
    "other_ind_wpogewicht",
    "other_ind_sbo",
    "minmax_siblings_n_known",
    "other_parent_father_known",
    "other_parent_mother_known",
    "minmax_house_n_income",
    "other_house_mean_income_rank",
    "other_house_sum_income_rank",
    "minmax_grandparents_n_known",
    "other_grandparents_same_gemeente",
    "continuous_school_class_size",
    "continuous_school_mean_class_size",
    "continuous_log_school_urbanity",
    "other_school_mean_parents_with_income",
]
print(dl_child.select(cols_keep).count().to_pandas().T)

# Create hetero data.
data = HeteroData()
data["child"].x = dl_child.select(cols_keep).to_torch().float()
data["child"].y = dl_child["ind_outcome"].to_torch().float()

torch.manual_seed(2025)
train_test = (dl_child["train"] == "train").to_torch()
val_split = torch.rand(len(train_test)) < 0.2

data["child"].final_train_mask = (train_test == 1).bool()
data["child"].final_test_mask = (train_test == 0).bool()
data["child"].train_mask = ((train_test == 1) & val_split).bool()
data["child"].test_mask = ((train_test == 1) & ~val_split).bool()
data["child"].rinpersoon = dl_child["RINPERSOON"].to_numpy()

data["person"].x = dl_full.select(
    ["GBAGENERATIE", "birth_year", "gender_male", "attainment_3", "attainment3_mssing", "INPBELI_rank", "income_missing"]
).to_torch().float()
data["person"].rinpersoon = dl_full["RINPERSOON"].to_numpy()

# Read and process edge files, then assign to hetero data.
d = pl.read_parquet("../data_processing/edges_schoolmates.parquet", columns=["src", "tgt"])
d = pl.concat([d, d.select(pl.col("tgt").alias("src"), pl.col("src").alias("tgt"))]).unique(maintain_order=True)
data["child", "school", "child"].edge_index = torch.tensor(d.to_numpy().T, dtype=torch.long)

d = pl.read_parquet("../data_processing/edges_neig_schoolmates.parquet", columns=["src", "tgt"])
d = pl.concat([d, d.select(pl.col("tgt").alias("src"), pl.col("src").alias("tgt"))]).unique(maintain_order=True)
data["child", "neig", "child"].edge_index = torch.tensor(d.to_numpy().T, dtype=torch.long)

d = pl.read_parquet("../data_processing/edges_parents.parquet", columns=["src", "tgt"]).drop_nulls()
data["child", "child_of", "person"].edge_index = torch.tensor(d.to_numpy().T, dtype=torch.long)
data["person", "parent_of", "child"].edge_index = data["child", "child_of", "person"].edge_index.flip(0)

d = pl.read_parquet("../data_processing/edges_grandparents.parquet", columns=["src", "tgt"])
d = pl.concat([d, d.select(pl.col("tgt").alias("src"), pl.col("src").alias("tgt"))]).unique(maintain_order=True).drop_nulls()
data["person", "parent_or_child", "person"].edge_index = torch.tensor(d.to_numpy().T, dtype=torch.long)

d = pl.read_parquet("../data_processing/edges_neig.parquet", columns=["src", "tgt"])
d = pl.concat([d, d.select(pl.col("tgt").alias("src"), pl.col("src").alias("tgt"))]).unique(maintain_order=True).drop_nulls()
data["person", "neig", "person"].edge_index = torch.tensor(d.to_numpy().T, dtype=torch.long)

# Test missingness.
print(np.sum(np.isnan(data["person"].x.numpy()), 0))

# Save final heterodata.
with open("../data_final/data_final_gnn.pickle", "wb+") as file:
    pickle.dump(data, file)

# %%
# ===============================
# Section 16: Network Statistics
# ===============================
def summarize_statistics(data: HeteroData) -> Dict[Any, Any]:
    """
    Compute descriptive statistics for each edge type in the heterogeneous graph.
    
    Parameters
    ----------
    data : HeteroData
        The heterogeneous graph data.
    
    Returns
    -------
    dict
        A dictionary mapping each edge type to its network statistics.
    """
    summary: Dict[Any, Any] = {}
    for edge_type in data.edge_types:
        edge_index = data[edge_type].edge_index
        source_nodes = edge_index[0].tolist()
        target_nodes = edge_index[1].tolist()

        source_connections = np.bincount(source_nodes)
        target_connections = np.bincount(target_nodes)

        num_connections_source = len(set(source_nodes))
        num_connections_target = len(set(target_nodes))

        avg_connections_per_source = np.mean(source_connections)
        std_connections_per_source = np.std(source_connections)
        avg_connections_per_target = np.mean(target_connections)
        std_connections_per_target = np.std(target_connections)

        summary[edge_type] = {
            "total_connections": edge_index.shape[1],
            "unique_source_nodes": num_connections_source,
            "unique_target_nodes": num_connections_target,
            "average_connections_per_source": avg_connections_per_source,
            "std_connections_per_source": std_connections_per_source,
            "average_connections_per_target": avg_connections_per_target,
            "std_connections_per_target": std_connections_per_target,
        }
    return summary

net_summary = summarize_statistics(data)
pd.DataFrame(net_summary).T.to_csv("../results/to_export/network_stats.csv")

# %%
