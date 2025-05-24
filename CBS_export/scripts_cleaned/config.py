"""
Configuration file for data processing.

This module contains:
    - A function to read the current version of a SPSS file.
    - Path configurations for raw data, intermediate data, and results.
    - Lists of variable names for education and income datasets.
"""

import os
from typing import Optional, Tuple, Any, List

import pyreadstat


def read_file_current_version(
    path: str,
    year: int,
    folder: str = "",
    usecols: Optional[List[str]] = None,
    n_rows: int = -1,
) -> Optional[Tuple[Any, Any]]:
    """
    Read the newest version of the SPSS file in a specified folder.

    The function iterates over all files in the given directory and returns the
    data and metadata from the first file whose filename contains the specified year
    and that is in SAV format.

    Parameters
    ----------
    path : str
        The base directory path where the files are located.
    year : int
        The year to search for in the file names.
    folder : str, optional
        A subfolder within the base path (default is an empty string).
    usecols : List[str], optional
        A list of column names to read from the file. If None, all columns are read.
    n_rows : int, optional
        The number of rows to read from the file (default is -1, meaning all rows).

    Returns
    -------
    Optional[Tuple[Any, Any]]
        A tuple containing the dataframe and metadata as returned by
        pyreadstat.read_sav, or None if no matching file is found.

    Notes
    -----
    The file is assumed to be in SAV format. Only the first matching file is read.
    """
    directory = os.path.join(path, folder)
    # Loop over each file in the target directory.
    for file in os.listdir(directory):
        if str(year) in file:
            file_path = os.path.join(directory, file)
            print(file_path)
            # Check if the file is a SAV file.
            if "SAV" in file.upper():
                return pyreadstat.read_sav(
                    file_path, encoding="latin1", usecols=usecols, row_limit=n_rows
                )
    # Return None if no file matching the criteria was found.
    return None


# ================================
# Raw Files Paths
# ================================

path_bo_education = "G:/Onderwijs/INSCHRWPOTAB"
path_income = "G:/InkomenBestedingen/INPATAB"
path_max_education = "G:/Onderwijs/HOOGSTEOPLTAB/"

path_gba_adres_object = "G:/Bevolking/GBAADRESOBJECTBUS/geconverteerde data/GBAADRESOBJECT2023BUSV1.csv"
path_background = "G:/Bevolking/GBAPERSOONTAB"
path_gemeente_object = "G:/BouwenWonen/VSLGTAB"

# ================================
# Results Directory
# ================================

path_results = "../results/"

# ================================
# Intermediate Data File Paths (for quick recovery)
# ================================

path_bo_file10 = "../data_processing/bo_file_2010.parquet"
path_full_income_ed = "../data_processing/full_covariates.parquet"
path_alive_gemeente = "../data_processing/full_alive_gemeente.parquet"  # easier to merge later
path_full_income_ed_gem = "../data_processing/full_covariates_gemeente.parquet"
path_schools_var = "../data_processing/school_vars.parquet"

path_sample_step1 = "../data_processing/sample_education_outcome.parquet"  # sample of students in 8th grade (2010) not in 2011
path_sample_step2 = "../data_processing/sample_education_outcome_f.parquet"  # those with outcome available and living in NL for 12 years
path_sample_step3 = "../data_processing/sample_education_outcome_family.parquet"  # adding family characteristics
path_sample_step4 = "../data_processing/sample_education_outcome_family_migration.parquet"  # adding family characteristics

# ================================
# Data for Training Models
# ================================

path_sample_model_index_rinpersoon = "../data_processing/sample_for_models_index_rinpersoon.parquet"
path_sample_model = "../data_final/sample_for_models.parquet"  # starting data
path_sample_for_models_preproc = "../data_final/sample_for_models_preproc_small.parquet"  # transformed data
path_sample_for_models_preproc_imp = "../data_final/sample_for_models_preproc_small_imp.parquet"  # imputed data

# ================================
# Data for the Entire Population and Results
# ================================

path_df_full = "../data_processing/df_full.parquet"

path_predictions = "../data_final/sample_test_predictions.parquet"  # predictions from ML models

# ================================
# Variables from Files
# ================================

# Variables used for education files.
vars_education = [
    "RINPERSOONS",         # Soort rinpersoon
    "RINPERSOON",          # Samen met RINPERSOONS identificeert dit de persoon
    # 'ONDERWIJSNR_crypt': Encrypted education number (together with RINPERSOONS='O' identifies a person),
    "WPOBRIN_crypt",       # Encrypted BRIN code (institution code)
    "WPOBRINVEST",         # Establishment number
    # 'WPOVOORSCODE': Pre-school program,
    # 'WPOVOORSMND': Number of pre-school months,
    # 'WPOVROEGSCODE': Early school program,
    "WPOADVIESVO",         # Secondary education advice (50% missing, likely correlated with outcome)
    # 'WPOBRINBEG_crypt': Encrypted education beginning code,
    "WPOGEWICHT",          # Weight
    "WPOCODEEINDTOETS",    # Type of final test
    # 'WPODATEINDTOETS': Date of final test,
    "WPOUITSLAGEINDTOETS", # Result of final test
    "WPOGEWICHTCODE",      # Weighting regulation provided by the school
    # 'WPOLEERJAAR': School year,
    "WPOSOORTIND",         # Type of educational indication (e.g., for visually impaired students)
    "WPOVERBLIJFSJRBO",    # Years spent in BO (primary education)
    "WPOVERBLIJFSJRSBO",    # Years spent in SBO (special education)
    # 'WPOVERBLIJFSJRSO': Years spent in SO,
    # 'WPOVERBLIJFSJRVSO': Years spent in VSO,
    "WPOVERBLIJFSJRINST",  # Years spent at the institution
    "WPOTYPEPO",           # Type of primary education
    "WPOGROEPSGROOTTE",    # Group size
    # 'WPOVROEGSMND': Early school months (incomplete),
    "WPODENOMINATIE",      # Denomination (religious affiliation)
    # 'WPOOPLNR': Education number (same as WPOTYPEPO)
]

# Variables used for income files.
var_income = [
    "RINPERSOONS",  # Identifier (together with RINPERSOON)
    "RINPERSOON",   # Identifier (together with RINPERSOONS)
    # 'RINPERSOONSHKW': Identifies the main income earner in a household,
    # 'RINPERSOONHKW': Identifies the main income earner,
    # 'INPAINV3400P': Investment deduction (in euros),
    # 'INPAMEE4420P': Accompaniment deduction (in euros),
    # 'INPAMKB2078P': SME profit exemption (in euros),
    # 'INPASAR2076P': Starter deduction for disability (in euros),
    # 'INPASPE2072P': R&D deduction (in euros),
    # 'INPASTA2074P': Strike deduction (in euros),
    # 'INPAVBV2079P': Availability exemption (from 2010) (in euros),
    # 'INPAVWI6110P': Exempted profit components (excluding SME exemption) (in euros),
    "INPAZLF4240P",  # Self-employed deduction (in euros)
    "INPBELI",       # Taxable income (in euros)
    "INPEMEZ",       # Economic independence of the person
    "INPEMFO",       # Financial independence of the person
    # 'INPIMPINK': Source type for personal income,
    # 'INPIMPZELF': Source type for self-employed income,
    # 'INPKKCODE': Indicator for purchasing power mutation,
    "INPKKGEM",      # Average purchasing power of the person (previous year/current year)
    # 'INPKKMUT': Purchasing power mutation (percentage),
    # 'INPP100PBRUT': Percentile groups for gross personal income,
    # 'INPP100PPERS': Percentile groups for personal income,
    # 'INPP100PPRIM': Percentile groups for primary personal income,
    "INPPERSBRUT",   # Gross personal income (in euros)
    "INPPERSINK",    # Personal income (in euros)
    "INPPERSPRIM",   # Primary personal income (in euros)
    # 'INPPG410WW': Employer’s WW premium (in euros),
    # 'INPPG610WAO': Employer’s disability premium (in euros),
    # 'INPPG710PEN': Employer’s pension premium (in euros),
    # 'INPPG810ZFW': Employer’s ZFW/Zvw premium (in euros),
    # 'INPPH570ZWP': Private insurance premium for disability (in euros),
    # 'INPPH670AOP': Extra occupational disability pension premium (in euros),
    # 'INPPH770OUP': Private insurance premium for old-age/partner (in euros),
    # 'INPPH780OUV': National insurance premium (AOW/ANW) (in euros),
    # 'INPPH790LLP': Amount saved in the life course account (in euros),
    # 'INPPH865ZFW': ZFW/Zvw premium to the health insurer (in euros),
    # 'INPPH868ZTS': Healthcare allowance (in euros),
    # 'INPPH880ZKV': AWBZ premium (in euros),
    # 'INPPI440WW': WW premium by the benefits agency (in euros),
    # 'INPPI640WAO': Disability premium by the benefits agency (in euros),
    # 'INPPI840ZFW': ZFW premium on income insurance by the benefits agency (in euros),
    "INPPINK",       # Indicator for a person with income
    # 'INPPN400WW': WW premium for an employee (in euros),
    # 'INPPN700PEN': Pension premium for an employee (in euros),
    # 'INPPN800ZFW': ZFW/Zvw premium for an employee (in euros),
    # 'INPPO830ZFW': ZFW/Zvw premium on social security benefits (in euros),
    # 'INPPOSHHK': Position in the household relative to the main income earner,
    # 'INPPS850ZFW': ZFW/Zvw premium on social security benefits (in euros),
    # 'INPPV420WW': WW premium on income insurance (in euros),
    # 'INPPV820ZFW': ZFW/Zvw premium on income insurance (in euros),
    # 'INPPZ860ZFW': ZFW/Zvw premium on other income (in euros),
    # 'INPSBIDGA2008VJJJJ': Economic activity of the director-majority shareholder,
    # 'INPSBIMEE2008VJJJJ': Economic activity of a working family member,
    # 'INPSBIOVE2008VJJJJ': Economic activity of other self-employed,
    # 'INPSBIZLF2008VJJJJ': Economic activity of the self-employed,
    "INPSECJ",       # Socio-economic category on an annual basis
    # 'INPSZHVZLFGEMJJJJ': Municipality of the main self-employed establishment,
    # 'INPT1000WER': Wage of an employee (in euros),
    # 'INPT1020AMB': Wage of a civil servant (in euros),
    # 'INPT1030DGN': Wage of a director-majority shareholder (in euros),
    # 'INPT1040NAT': Wage in kind (in euros),
    # 'INPT1060OVE': Income from other labor (in euros),
    # 'INPT1068ZVW': Employer-paid ZVW-premium (in euros),
    "INPT2070WIN",  # Income from own business (in euros)
    "INPT3080REN",  # Interest on bank deposits (in euros)
    "INPT3100OBL",  # Income from bonds (in euros)
    "INPT3110DAB",  # Dividends from substantial interest (in euros)
    "INPT3120DIV",  # Other dividends (in euros)
    "INPT3140HEW",  # Income from own home (in euros)
    "INPT3150ONG",  # Other income from real estate (in euros)
    "INPT3160OVB",  # Income from other assets (in euros)
    # 'INPT3170RBW': Mortgage interest for own home (in euros),
    # 'INPT3180RST': Student loan interest (in euros),
    # 'INPT3190RBS': Interest on other debts (in euros),
    "INPT5210WW",   # WW benefit (in euros)
    "INPT5220WA",   # Waiting benefit (in euros)
    "INPT5230ZW",   # ZW benefit (in euros)
    "INPT5240AO",   # Disability benefit (income insurance) (in euros)
    "INPT5250AOP",  # Private insurance benefit for sickness/disability (in euros)
    "INPT5260AOW",  # AOW benefit (in euros)
    "INPT5270AWW",  # ANW benefit (in euros)
    "INPT5280PEN",  # Pension and annuity benefit (in euros)
    # 'INPT5288ZVW': Employer-paid ZVW-premium on benefits (in euros),
    # 'INPT5290LLP': Amount drawn from the life course account (in euros),
    "INPT6290ABW",  # ABW/WWB benefit (in euros)
    "INPT6300DIV",  # Benefit from IOAW, IOAZ, Wajong, BBZ, war and resistance pension (in euros)
    # 'INPT6318ZVW': Employer-paid ZVW-premium on social security benefits (in euros),
    # 'INPT6320KB': Child benefit (in euros),
    # 'INPT6325KGB': Child-related budget and child allowance (in euros),
    "INPT6330STU",  # Study grant (in euros)
    "INPT7340HRS",  # Housing allowance and rent subsidy (in euros)
    "INPT7350REW",  # National contribution for own home (in euros)
    "INPT7360TSK",  # Other study cost allowance (in euros)
    "INPT8370ONT",  # Received income transfers (in euros)
    # 'INPTYPDGA': Type of director-majority shareholder,
    # 'INPTYPMEE': Type of working family member,
    # 'INPTYPOVE': Type of other self-employed,
    "INPTYPZLF",   # Type of self-employed
    # 'INPV0390BET': Paid income transfers (in euros),
    "INPV3900INK",  # Income tax (in euros)
    "INPYBIT2410P", # Foreign income from current employment (in euros)
    "INPYBIV2420P", # Foreign income from previous employment (in euros)
]
