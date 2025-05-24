# %%
"""
This script compares the performance of various predictive models (Linear, Boosting, GNN)
by analyzing their outputs on a test sample. It also performs bootstrapping to estimate 
confidence intervals, investigates two-way interactions, and explores partial dependence 
plots and correlations between embeddings and original features.

Sections:
    1. Imports and Setup
    2. Data Loading and Preparation
    3. Model Performance Evaluation Functions
    4. Bootstrapping and Disaggregated Comparisons
    5. Two-Way Interaction Analysis
    6. Partial Dependence and Embedding Correlations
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
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             log_loss, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.inspection import PartialDependenceDisplay
from sklearn.utils import resample

import config as f  # Custom configuration file with paths etc.
import joblib

# Suppress specific polars warnings
warnings.simplefilter("ignore", category=pl.CategoricalRemappingWarning)

# %%
# =============================================================================
# Section 2: Data Loading and Preparation
# =============================================================================
# List of layer names used later.
layers: List[str] = ['zero', 'nuclear', 'household', 'extended', 'school', 'neig']

# Dictionary mapping background codes to readable names.
d_background = {'----': 'Onbekend gemaakt', '0000': 'Onbekend / niet van toepassing', '6000': 'Moldavië', '8000': 'Hawaii-eilanden', '9000': 'Newfoundland', '5100': 'Macedonië', '5010': 'België', '6010': 'Venezuela', '8010': 'Cabinda', '9010': 'Madagaskar', '5110': 'Sint Maarten', '5020': 'Etiopië', '6020': 'Mauritanië', '7020': 'Pakistan', '8020': 'Puerto Rico', '9020': 'Portugees Guinee', '5030': 'Ivoorkust', '6030': 'Nederland', '7030': 'Britse Maagdeneilanden', '8030': 'Dominica', '9030': 'Nederlands Indië', '5040': 'Cyprus', '6040': 'Niger', '7040': 'Guinee', '8040': 'Gilberteilanden', '5050': 'Zaïre', '6050': 'Oezbekistan', '7050': 'Portugal', '9050': 'Duits Oostafrika', '5060': 'Comoren', '6060': 'Sint Helena', '7060': 'Palestina', '9060': 'Sabah', '5070': 'Mozambique', '7070': 'Brits Indië', '9070': 'Oem el Koewein', '5080': 'Johnston', '7080': 'Siam', '5090': 'Selangor', '9090': 'Vanuatu', '5001': 'Canada', '6001': 'Burundi', '7001': 'Uganda', '8001': 'Guam', '9001': 'Nyasaland', '5101': 'Timor Leste', '5011': 'Botswana', '6011': 'IJsland', '7011': 'Nederlandse Antillen (oud)', '8011': 'Canton en Enderbury', '5111': 'Zuid-Soedan', '5021': 'Chili', '6021': 'Kyrgyzstan', '7021': 'Senegal', '8021': 'Papua-Nieuwguinea', '5031': 'Burma', '6031': 'Kambodja', '7031': 'Tanzania', '8031': 'Zimbabwe', '9031': 'Brits Guyana', '5041': 'Australisch Nieuwguinea', '6041': 'Haïti', '7041': 'Maldiven', '8041': 'Panamakanaalzone', '9041': 'Aden', '5051': 'Kroatië', '6051': 'Sierra Leone', '7051': 'Oman', '9051': 'Zanzibar', '5061': 'Falklandeilanden', '6061': 'Tristan Da Cunha', '9061': 'Aboe Dhabi', '5071': 'Pitcairneilanden', '7071': 'Noordrhodesië', '9071': 'Oostenrijk-Hongarije', '5081': 'Kedah', '9081': 'Oeroendi', '5091': 'Sikkim', '7091': 'Spaanse Sahara', '9091': 'Niue', '5002': 'Frankrijk', '6002': 'Finland', '7002': 'Kenya', '8002': 'Amerikaans Samoa', '5102': 'Servië en Montenegro', '5012': 'Iran', '6012': 'Liechtenstein', '7012': 'Zuidjemen', '8012': 'Christmaseiland', '5112': 'Gazastrook en Westelijke Jordaanoever', '5022': 'Marokko', '6022': 'China', '8022': 'Solomoneilanden', '9022': 'Duits Zuidwestafrika', '5032': 'Monaco', '6032': 'Fiji', '7032': 'El Salvador', '8032': 'Doebai', '5042': 'Brunei', '6042': 'Jordanië', '7042': 'Thailand', '8042': 'Saint Kitts-Nevis-Anguilla', '9042': 'Zuidarabische Federatie', '5052': 'Taiwan', '6052': 'Brits Honduras', '7052': 'Mongolië', '9052': 'Ceylon', '5062': 'Frans Guyana', '6062': 'Westsamoa', '7062': 'Brits Westindië', '9062': 'Adjman', '5072': 'Guinee Bissau', '7072': 'Zuidrhodesië', '9072': 'Portugees Oost Afrika', '5082': 'Kelantan', '7082': 'Brits Oostafrika', '9082': 'Roeanda-Oeroendi', '5092': 'Sint Vincent en de Grenadinen', '7092': 'Caymaneilanden', '9092': 'Spaans Noordafrika', '5003': 'Zwitserland', '6003': 'Griekenland', '7003': 'Malta', '8003': 'Midway', '9003': 'Eritrea', '5103': 'Servië', '5013': 'Nieuwzeeland', '6013': 'Somalia', '8013': 'Cocoseilanden', '9013': 'Kongo Brazzaville', '5113': 'Republiek Noord-Macedonië', '5023': 'Togo', '6023': 'Afganistan', '7023': 'Dahomey', '8023': 'Benin', '9023': 'Namibië', '5033': 'Colombia', '6033': 'Bahama-eilanden', '7033': 'Sri Lanka', '8033': 'Nieuwehebriden', '5043': 'Irak', '6043': 'Turkije', '7043': 'Libanon', '8043': 'Belau', '9043': 'Equatoriaalguinee', '5053': 'Rusland', '6053': 'Canarische eilanden', '7053': 'Samoa', '9053': 'Muscat en Oman', '5063': 'Frans Somaliland', '6063': 'Toerkmenistan', '7063': 'Portugees Afrika', '9063': 'Basoetoland', '5073': 'Réunion', '7073': 'Saarland', '9073': 'Portugees West Afrika', '5083': 'Malakka', '7083': 'Brits Noordborneo', '5093': 'Spitsbergen', '7093': 'Caicoseilanden', '9093': 'Westelijke Sahara', '5004': 'Rhodesië', '6004': 'Guatemala', '7004': 'Barbados', '8004': 'Ryukyueilanden', '5104': 'Montenegro', '5014': 'Zuidafrika', '6014': 'Verenigde Staten van Amerika', '7014': 'Egypte', '8014': 'Faeröer', '9014': 'Leewardeilanden', '5024': 'Ghana', '6024': 'Indonesië', '7024': 'Bulgarije', '8024': 'Viëtnam', '5034': 'Albanië', '6034': 'Israël', '7034': 'Soedan', '8034': 'Kanaaleilanden', '1234': 'Nederland (asielzoekerscentra)', '5044': 'Mauritius', '6044': 'Trinidad en Tobago', '7044': 'Italië', '8044': 'Republiek van Palau', '9044': 'Spaans Guinee', '5054': 'Armenië', '6054': 'Frans Polynesië', '7054': 'Verenigde Arabische Emiraten', '9054': 'Trucial Oman', '5064': 'Gilbert- en Ellice-eilanden', '6064': 'Georgië', '7064': 'Letland', '9064': 'Bechuanaland', '5074': 'Saint Pierre en Miquelon', '7074': 'Frans Indo China', '9074': 'Sjardja', '5084': 'Mayotte', '7084': 'Bangladesh', '9084': 'Goa', '5094': 'Trengganu', '7094': 'Turkseilanden', '9094': 'Micronesia', '5005': 'Malawi', '6005': 'Nigeria', '7005': 'Andorra', '8005': 'Wake', '9005': 'Ifni', '5105': 'Kosovo', '5015': 'Denemarken', '6015': 'Bolivia', '7015': 'Argentinië', '8015': 'Montserrat', '9015': 'Windwardeilanden', '5025': 'Laos', '6025': 'Guyana', '8025': 'Kaapverdië', '5035': 'Kameroen', '6035': 'Nepal', '7035': 'Japan', '8035': 'Man', '5045': 'Vaticaanstad', '6045': 'Joegoslavië', '7045': 'Koeweit', '8045': 'Antigua en Barbuda', '5055': 'Ascension', '6055': 'Gibraltar', '7055': 'Tibet', '9055': 'Indo China', '5065': 'Groenland', '6065': 'Bosnië-Herzegovina', '7065': 'Estland', '9065': 'Foedjaira', '5075': 'Seychellen en Amiranten', '7075': 'Brits Westborneo', '9075': 'Straits Settlements', '5085': 'Negri Sembilan', '7085': 'Duitse Democratische Republiek', '9085': 'Dantzig', '5095': 'Aruba', '7095': 'Brits Territorium in Antarctica', '9095': 'Svalbardeilanden', '5006': 'Cuba', '6006': 'Libië', '7006': 'Mexico', '8006': 'Pacific eilanden', '9006': 'Brits Kameroen', '5106': 'Bonaire', '5016': 'Noordjemen', '6016': 'Australië', '7016': 'Lesotho', '8016': 'Norfolk', '9016': "Frans gebied van Afars en Issa's", '5026': 'Angola', '6026': 'Noordviëtnam', '7026': 'Maleisië', '8026': 'Seychellen', '5036': 'Zuidviëtnam', '6036': 'Zuidkorea', '7036': 'Hongkong', '8036': 'Anguilla', '9036': 'Swaziland', '5046': 'Kashmir', '6046': 'Bovenvolta', '7046': 'India', '5056': 'Azoren', '6056': 'Portugees Timor', '9056': 'Marshalleilanden', '5066': 'Guadeloupe', '6066': 'Tsjechië', '7066': 'Litouwen', '9066': 'Frans Kameroen', '5076': 'Tonga', '7076': 'Goudkust', '9076': 'Abessinië', '5086': 'Pahang', '9086': 'Centrafrika', '5096': 'Burkina Faso', '7096': 'Brits Territorium in de Indische Oceaan', '5007': 'Suriname', '6007': 'Ierland', '7007': 'Costa Rica', '9007': 'Kaiser Wilhelmsland', '5107': 'Curaçao', '5017': 'Hongarije', '6017': 'Jamaica', '7017': 'Honduras', '8017': 'Belize', '9017': 'Phoenixeilanden', '5027': 'Filipijnen', '6027': 'Noorwegen', '7027': 'Dominicaanse Republiek', '8027': 'Kiribati', '9027': 'Brits Somaliland', '5037': 'Singapore', '6037': 'Spanje', '7037': 'Panama', '8037': 'Saint Kitts-Nevis', '9037': 'Katar', '5047': 'Myanmar', '6047': 'Algerije', '7047': 'Roemenië', '9047': 'Verenigde Arabische Republiek', '5057': 'Bahrein', '6057': 'Tadzjikistan', '7057': 'Nauru', '9057': 'Sarawak', '5067': 'Kaapverdische Eilanden', '6067': 'Slowakije', '7067': 'Brits Afrika', '9067': 'Johore', '5077': 'Wallis en Futuna', '7077': 'Ras-El-Cheima', '9077': 'Frans West Afrika', '5087': 'Perak', '7087': 'Madeira-eilanden', '9087': 'Djibouti', '5097': 'Azerbajdsjan', '7097': 'Cookeilanden', '5008': 'Tunesië', '6008': 'Brazilië', '7008': 'Gambia', '8008': 'Grenada', '9008': 'Kongo', '5108': 'Saba', '5018': 'Saoediarabië', '6018': 'Luxemburg', '7018': 'Nicaragua', '8018': 'Tasmanië', '5028': 'Zambia', '6028': 'San Marino', '7028': 'Polen', '8028': 'Tuvalu', '9028': 'Italiaans Somaliland', '5038': 'Paraguay', '6038': 'Oekraine', '7038': 'Uruguay', '8038': 'Antigua', '9038': 'Eswatini', '5048': 'Jemen', '6048': 'Gabon', '7048': 'Tsjechoslowakije', '9048': 'Bermuda', '5058': 'Bhutan', '6058': 'Britse Salomons-eilanden', '7058': 'Nederlands Nieuwguinea', '9058': 'Brits Borneo', '5068': 'Macau', '6068': 'Federale Republiek Joegoslavië', '7068': 'Belgisch Congo', '9068': 'Korea', '5078': 'Zuidwest Afrika', '9078': 'Frans Equatoriaal Afrika', '5088': 'Perlis', '7088': 'Amerikaanse Maagdeneilanden', '9088': 'Transjordanië', '5098': 'Belarus (Wit-Rusland)', '7098': 'Tokelau-eilanden', '5009': 'Oostenrijk', '6009': 'Rwanda', '7009': 'Syrië', '8009': 'Marianen', '9009': 'Kongo Kinshasa', '5109': 'Sint Eustatius', '5019': 'Liberia', '6019': 'Tsjaad', '8019': 'Turks- en Caicoseilanden', '5029': 'Mali', '6029': 'Duitsland', '7029': 'Rusland (oud)', '8029': 'Sint Lucia', '5039': 'Zweden', '6039': 'Grootbrittannië', '7039': 'Ecuador', '8039': 'Sint Vincent', '5049': 'Slovenië', '6049': 'Noordkorea', '7049': 'Peru', '9049': 'Sovjetunie', '5059': 'Britse Antillen', '6059': 'São Tomé en Principe', '7059': 'Tanganyika', '5069': 'Martinique', '6069': 'Democratische Republiek Congo', '9069': 'Labuan', '5079': 'Frans Indië', '7079': 'Frans Congo', '5089': 'Portugees Indië', '7089': 'Australische Salomonseilanden', '9089': 'Bondsrepubliek Duitsland', '5099': 'Kazachstan', '7099': 'Nieuwcaledonië', '9999': 'Internationaal gebied'}

# Municipality codebook.
gem_codebook = {'----': 'Onbekend', '0200': 'Apeldoorn', '0400': 'Den Helder', '0600': 'Rozenburg', '1700': 'Twenterand', '0010': 'Delfzijl', '0310': 'De Bilt', '0610': 'Sliedrecht', '0710': 'Wûnseradiel', '0420': 'Medemblik', '0620': 'Vianen', '0820': 'Nuenen, Gerwen en Nederwetten', '0230': 'Elburg', '0530': 'Hellevoetsluis', '1730': 'Tynaarlo', '0040': 'Slochteren', '0140': 'Littenseradiel', '0340': 'Rhenen', '1640': 'Leudal', '1740': 'Neder-Betuwe', '0840': 'Rucphen', '0050': 'Zeewolde', '0150': 'Deventer', '0450': 'Uitgeest', '0060': 'Ameland', '0160': 'Hardenberg', '0860': 'Veghel', '0070': 'Franekeradeel', '0370': 'Beemster', '0770': 'Eersel', '0870': 'Werkendam', '0080': 'Leeuwarden', '0180': 'Staphorst', '0580': 'Oostflakkee', '1680': 'Aa en Hunze', '0880': 'Wormerland', '0090': 'Smallingerland', '0590': 'Papendrecht', '1690': 'De Wolden', '0301': 'Zutphen', '0501': 'Brielle', '1701': 'Westerveld', '0311': 'Breukelen', '0511': 'Goedereede', '0611': 'Cromstrijen', '1711': 'Echt-Susteren', '0221': 'Doesburg', '0321': 'Houten', '1621': 'Lansingerland', '1721': 'Bernheze', '0331': 'Lopik', '0431': 'Oostzaan', '0531': 'Hendrik-Ido-Ambacht', '1731': 'Midden-Drenthe', '0141': 'Almelo', '0241': 'Groesbeek', '0441': 'Schagen', '1641': 'Maasgouw', '0051': 'Skarsterlân', '0351': 'Woudenberg', '0451': 'Uithoorn', '1651': 'Eemsmond', '0851': 'Steenbergen', '0951': 'Nuth', '0361': 'Alkmaar', '0861': 'Veldhoven', '0171': 'Noordoostpolder', '0571': 'Nieuw-Lekkerland', '1671': 'Maasdonk', '1771': 'Geldrop-Mierlo', '0971': 'Stein', '0081': 'Leeuwarderadeel', '0281': 'Tiel', '0381': 'Bussum', '1581': 'Utrechtse Heuvelrug', '1681': 'Borger-Odoorn', '0881': 'Onderbanken', '0981': 'Vaals', '0091': 'Sneek', '0491': 'Bergambacht', '1891': 'Dantumadiel', '0202': 'Arnhem', '0302': 'Nunspeet', '0402': 'Hilversum', '0502': 'Capelle aan den IJssel', '1702': 'Sint Anthonis', '0312': 'Bunnik', '0412': 'Niedorp', '0512': 'Gorinchem', '0612': 'Spijkenisse', '0022': 'Leek', '0222': 'Doetinchem', '0622': 'Vlaardingen', '1722': 'Ferwerderadiel', '0232': 'Epe', '0432': 'Opmeer', '0532': 'Stede Broec', '0632': 'Woerden', '0342': 'Soest', '0542': 'Krimpen aan den IJssel', '0642': 'Zwijndrecht', '1742': 'Rijssen-Holten', '1842': 'Midden-Delfland', '0252': 'Heumen', '0352': 'Wijk bij Duurstede', '1652': 'Gemert-Bakel', '0852': 'Waterland', '0262': 'Lochem', '0362': 'Amstelveen', '0462': 'Wieringen', '0762': 'Deurne', '0962': 'Schinnen', '0072': 'Harlingen', '1672': 'Rijnwoude', '0772': 'Eindhoven', '0082': 'Lemsterland', '0282': 'Ubbergen', '0482': 'Alblasserdam', '0882': 'Landgraaf', '0392': 'Haarlem', '1892': 'Zuidplas', '0003': 'Appingedam', '0203': 'Barneveld', '0303': 'Dronten', '0503': 'Delft', '0603': 'Rijswijk', '0703': 'Reimerswaal', '0213': 'Brummen', '0313': 'Bunschoten', '0513': 'Gouda', '0613': 'Albrandswaard', '0523': 'Hardinxveld-Giessendam', '0623': 'Vlist', '1723': 'Alphen-Chaam', '0823': 'Oirschot', '0233': 'Ermelo', '0333': 'Maarssen', '0733': 'Lingewaal', '0243': 'Harderwijk', '0643': 'Nederlek', '0743': 'Asten', '0053': 'Winsum', '0153': 'Enschede', '0353': 'IJsselstein', '0453': 'Velsen', '0553': 'Lisse', '0653': 'Gaasterlân-Sleat', '0753': 'Best', '0063': 'het Bildt', '0163': 'Hellendoorn', '0263': 'Maasdriel', '0363': 'Amsterdam', '0463': 'Wieringermeer', '1663': 'De Marne', '0173': 'Oldenzaal', '0273': 'Putten', '0373': 'Bergen (NH.)', '0473': 'Zandvoort', '1773': 'Olst-Wijhe', '0873': 'Woensdrecht', '0083': 'Menaldumadeel', '0183': 'Tubbergen', '0383': 'Castricum', '0683': 'Wymbritseradiel', '1783': 'Westland', '1883': 'Sittard-Geleen', '0983': 'Venlo', '0093': 'Terschelling', '0193': 'Zwolle', '0293': 'Westervoort', '0393': 'Haarlemmerliede en Spaarnwoude', '0693': 'Graafstroom', '0893': 'Bergen (L.)', '0104': 'Nijefurd', '0304': 'Neerijnen', '0504': 'Dirksland', '0014': 'Groningen', '0114': 'Emmen', '0214': 'Buren', '0614': 'Westvoorne', '1714': 'Sluis', '0024': 'Loppersum', '0424': 'Muiden', '1724': 'Bergeijk', '0824': 'Oisterwijk', '0034': 'Almere', '0534': 'Hillegom', '1734': 'Overbetuwe', '0244': 'Hattem', '0344': 'Utrecht', '0644': 'Ouderkerk', '0744': 'Baarle-Nassau', '0844': 'Schijndel', '0944': 'Mook en Middelaar', '0654': 'Borsele', '0064': 'Bolsward', '0164': 'Hengelo', '0364': 'Andijk', '0664': 'Goes', '0074': 'Heerenveen', '0274': 'Renkum', '1674': 'Roosendaal', '1774': 'Dinkelland', '0874': 'Woudrichem', '0184': 'Urk', '0384': 'Diemen', '0484': 'Alphen aan den Rijn', '0584': 'Oud-Beijerland', '1684': 'Cuijk', '0784': 'Gilze en Rijen', '1884': 'Kaag en Braassem', '0984': 'Venray', '0294': 'Winterswijk', '0394': 'Haarlemmermeer', '0694': 'Liesveld', '0794': 'Helmond', '1894': 'Peel en Maas', '0994': 'Valkenburg aan de Geul', '0005': 'Bedum', '0305': 'Abcoude', '0405': 'Hoorn', '0505': 'Dordrecht', '1705': 'Lingewaard', '0905': 'Eijsden', '0015': 'Grootegast', '0415': 'Landsmeer', '0715': 'Terneuzen', '0815': 'Mill en Sint Hubert', '0025': 'Marum', '0225': 'Druten', '0425': 'Naarden', '1525': 'Teylingen', '0335': 'Montfoort', '1735': 'Hof van Twente', '0935': 'Maastricht', '0345': 'Veenendaal', '0545': 'Leerdam', '0845': 'Sint-Michielsgestel', '0055': 'Boarnsterhim', '0355': 'Zeist', '1655': 'Halderberge', '0755': 'Boekel', '0855': 'Tilburg', '1955': 'Montferland', '0265': 'Millingen aan de Rijn', '0365': 'Graft-De Rijp', '0765': 'Pekela', '0865': 'Vught', '0965': 'Simpelveld', '0175': 'Ommen', '0275': 'Rheden', '0375': 'Beverwijk', '0575': 'Noordwijk', '0085': 'Ooststellingwerf', '0285': 'Voorst', '0385': 'Edam-Volendam', '0585': 'Binnenmaas', '1685': 'Landerd', '0785': 'Goirle', '0395': 'Harenkarspel', '0595': 'Reeuwijk', '1695': 'Noord-Beveland', '1895': 'Oldambt', '0995': 'Lelystad', '0106': 'Assen', '0406': 'Huizen', '0606': 'Schiedam', '1706': 'Cranendonck', '0216': 'Culemborg', '0416': 'Langedijk', '0716': 'Tholen', '1916': 'Leidschendam-Voorburg', '0226': 'Duiven', '0626': 'Voorschoten', '0826': 'Oosterhout', '1926': 'Pijnacker-Nootdorp', '0236': 'Geldermalsen', '0736': 'De Ronde Venen', '0936': 'Margraten', '0246': 'Heerde', '0546': 'Leiden', '0846': 'Sint-Oedenrode', '0946': 'Nederweert', '0056': 'Zuidhorn', '0356': 'Nieuwegein', '0556': 'Maassluis', '0756': 'Boxmeer', '0856': 'Uden', '0166': 'Kampen', '0366': 'Anna Paulowna', '0766': 'Dongen', '0866': 'Waalre', '0376': 'Blaricum', '0476': 'Zijpe', '0576': 'Noordwijkerhout', '1676': 'Schouwen-Duiveland', '1876': 'Bronckhorst', '0086': 'Opsterland', '1586': 'Oost Gelre', '0786': 'Grave', '0986': 'Voerendaal', '0096': 'Vlieland', '0196': 'Rijnwaarden', '0296': 'Wijchen', '0396': 'Heemskerk', '1696': 'Wijdemeren', '0796': "'s-Hertogenbosch", '1896': 'Zwartewaterland', '0007': 'Bellingwedde', '0307': 'Amersfoort', '1507': 'Horst aan de Maas', '0707': 'Zederik', '0907': 'Gennep', '0017': 'Haren', '0317': 'Eemnes', '0417': 'Laren', '0617': 'Strijen', '0717': 'Veere', '0917': 'Heerlen', '0327': 'Leusden', '0627': 'Waddinxveen', '0037': 'Stadskanaal', '0437': 'Ouder-Amstel', '0537': 'Katwijk', '0637': 'Zoetermeer', '0737': 'Tytsjerksteradiel', '0047': 'Veendam', '0147': 'Borne', '0547': 'Leiderdorp', '0847': 'Someren', '0457': 'Weesp', '0757': 'Boxtel', '0957': 'Roermond', '0267': 'Nijkerk', '1667': 'Reusel-De Mierden', '0867': 'Waalwijk', '0177': 'Raalte', '0277': 'Rozendaal', '0377': 'Bloemendaal', '0677': 'Hulst', '0777': 'Etten-Leur', '0687': 'Middelburg', '1987': 'Menterwolde', '0197': 'Aalten', '0297': 'Zaltbommel', '0397': 'Heemstede', '0497': 'Bodegraven', '0597': 'Ridderkerk', '0797': 'Heusden', '0308': 'Baarn', '0608': 'Schoonhoven', '1708': 'Steenwijkerland', '0808': 'Lith', '0018': 'Hoogezand-Sappemeer', '0118': 'Hoogeveen', '0518': "'s-Gravenhage", '0718': 'Vlissingen', '0228': 'Ede', '1728': 'Bladel', '0828': 'Oss', '0928': 'Kerkrade', '0638': 'Zoeterwoude', '0738': 'Aalburg', '0938': 'Meerssen', '0048': 'Vlagtwedde', '0148': 'Dalfsen', '0448': 'Texel', '0748': 'Bergen op Zoom', '0848': 'Son en Breugel', '0058': 'Dongeradeel', '0158': 'Haaksbergen', '0358': 'Aalsmeer', '0458': 'Schermer', '1658': 'Heeze-Leende', '0758': 'Breda', '0858': 'Valkenswaard', '0168': 'Losser', '0268': 'Nijmegen', '0568': 'Bernisse', '0668': 'West Maas en Waal', '0478': 'Zeevang', '0678': 'Kapelle', '0088': 'Schiermonnikoog', '0388': 'Enkhuizen', '0588': 'Korendijk', '0788': 'Haaren', '0888': 'Beek', '0988': 'Weert', '0098': 'Weststellingwerf', '0398': 'Heerhugowaard', '0498': 'Drechterland', '1598': 'Koggenland', '0798': 'Hilvarenbeek', '0998': 'Buitenland', '0009': 'Ten Boer', '0109': 'Coevorden', '0209': 'Beuningen', '1509': 'Oude IJsselstreek', '1709': 'Moerdijk', '0809': 'Loon op Zand', '0119': 'Meppel', '1719': 'Drimmelen', '0329': 'Loenen', '0629': 'Wassenaar', '1729': 'Gulpen-Wittem', '0339': 'Renswoude', '0439': 'Purmerend', '0059': 'Achtkarspelen', '0459': 'Wervershoof', '0559': 'Middelharnis', '1659': 'Laarbeek', '1859': 'Berkelland', '0269': 'Oldebroek', '0569': 'Nieuwkoop', '1669': 'Roerdalen', '0079': 'Kollumerland en Nieuwkruisland', '0279': 'Scherpenzeel', '0479': 'Zaanstad', '0579': 'Oegstgeest', '0779': 'Geertruidenberg', '0879': 'Zundert', '0189': 'Wierden', '0289': 'Wageningen', '0489': 'Barendrecht', '0589': 'Oudewater', '0689': 'Giessenlanden', '0889': 'Beesel', '0299': 'Zevenaar', '0399': 'Heiloo', '0499': 'Boskoop', '0599': 'Rotterdam', '1699': 'Noordenveld', '0899': 'Brunssum', '9999': 'Onbekend'}

# Read prediction outputs from different models.
df_linear_or: pd.DataFrame = pl.read_parquet("../data_final/sample_test_predictions_linear.parquet").to_pandas()
df_boost_or: pd.DataFrame = pl.read_parquet("../data_final/sample_test_predictions_imp.parquet").to_pandas()

# For GNN predictions, we horizontally concatenate predictions from three CSV files.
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

# Read test variables.
X_test_or: pd.DataFrame = pd.read_parquet("../data_final/sample_test_vars.parquet").sort_index()
print(pd.crosstab(X_test_or["ind_outcome"], df_boost_or["outcome"]))

# Fill missing values for selected features.
for col in ["ind_migration_generation", "ind_gender_male"]:
    X_test_or[col] = X_test_or[col].fillna(0)

# %%
# =============================================================================
# Section 3: Model Performance Evaluation Functions
# =============================================================================
def plot_roc_curve(y_true: np.ndarray, y_pred_prob: np.ndarray, label: Optional[str] = None,
                   compare: str = "") -> pd.DataFrame:
    """
    Plot F1 scores across thresholds and return a DataFrame with threshold vs F1 scores.
    
    Parameters
    ----------
    y_true : np.ndarray
        True binary outcomes.
    y_pred_prob : np.ndarray
        Predicted probabilities.
    label : str, optional
        Label for the plot.
    compare : str, optional
        Additional string to add to column names.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with thresholds, f1 score for negative and positive classes.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    # Create a set of thresholds.
    thresholds = np.linspace(0, 1, 101)
    f1_neg: List[float] = []
    f1_pos: List[float] = []
    for th in thresholds:
        # Compute F1 scores for both classes.
        f1_vals = f1_score(y_true, y_pred_prob >= th, average=None)
        f1_neg.append(f1_vals[0])
        f1_pos.append(f1_vals[1])
    plt.plot(thresholds, f1_neg, label=f"{label} F1 Not univ")
    plt.plot(thresholds, f1_pos, label=f"{label} F1 Univ")
    plt.plot([0.5, 0.5], [0, 1], "--", color="lightgray")
    plt.xlabel("Threshold")
    plt.ylabel("F1 score")
    plt.legend()
    return pd.DataFrame({
        "threshold": thresholds,
        f"f1_score_neg_{label}_{compare}": f1_neg,
        f"f1_score_pos_{label}_{compare}": f1_pos,
    }).set_index("threshold")


def create_boostrap(df_linear_o: pd.DataFrame, df_boost_o: pd.DataFrame, df_gnn_o: pd.DataFrame,
                     X_test_o: pd.DataFrame, index: Optional[List[int]] = None
                     ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create a bootstrap sample from the provided data.
    
    Parameters
    ----------
    df_linear_o : pd.DataFrame
        Linear model predictions.
    df_boost_o : pd.DataFrame
        Boosting model predictions.
    df_gnn_o : pd.DataFrame
        GNN model predictions.
    X_test_o : pd.DataFrame
        Test variables.
    index : list of int, optional
        Specific indices to use. If None, resample the indices.
    
    Returns
    -------
    tuple
        A tuple of four DataFrames (bootstrap samples for linear, boost, GNN predictions and X_test).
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
    Compute model performance for a set of features using the given metric.
    
    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with columns "outcome" and predicted probability columns.
    metric : callable
        Performance metric function.
    vars : list of str
        List of variable name prefixes to compute performance for.
    
    Returns
    -------
    pd.DataFrame
        A DataFrame with performance scores per variable prefix.
    """
    if metric.__name__ in ["roc_auc_score", "average_precision_score", "log_loss"]:
        r = [metric(data["outcome"], data[f"{var}_prob"]) for var in vars]
        r = pd.DataFrame(r, columns=["temp"], index=vars)
        r["University"] = "both"
        r = r.reset_index()
    elif metric.__name__ in ["accuracy_score", "matthews_corrcoef"]:
        r = [metric(data["outcome"], data[f"{var}_prob"] > 0.5) for var in vars]
        r = pd.DataFrame(r, columns=["temp"], index=vars)
        r["University"] = "both"
        r = r.reset_index()
    else:
        r = [metric(data["outcome"], data[f"{var}_prob"] > 0.5, average=None) for var in vars]
        r = pd.DataFrame(r)
        r.index = vars
        r = pd.melt(r.reset_index(), id_vars="index", value_vars=[0, 1],
                    value_name="temp", var_name="University")
    return r.set_index(["index", "University"])


def calculate_binary(df_linear: pd.DataFrame, df_boost: pd.DataFrame, df_gnn: pd.DataFrame,
                     X_test: pd.DataFrame, group: str, first_group: Union[str, int],
                     filter_: Optional[pd.Series] = None) -> Optional[pd.DataFrame]:
    """
    Calculate performance metrics for a specific binary grouping.
    
    Parameters
    ----------
    df_linear : pd.DataFrame
        Predictions from the linear model.
    df_boost : pd.DataFrame
        Predictions from the boosting model.
    df_gnn : pd.DataFrame
        Predictions from the GNN model.
    X_test : pd.DataFrame
        Test variables.
    group : str
        The name of the grouping variable.
    first_group : str or int
        The group level to evaluate.
    filter_ : pd.Series, optional
        Boolean filter defining the group.
    
    Returns
    -------
    pd.DataFrame or None
        DataFrame with performance metrics or None if group size is too small.
    """
    g0 = sum((df_linear["outcome"] == 0) & (filter_))
    g1 = sum((df_linear["outcome"] == 0) & (~filter_))
    g2 = sum((df_linear["outcome"] == 1) & (filter_))
    g3 = sum((df_linear["outcome"] == 1) & (~filter_))
    if any([g0 < 10, g1 < 10, g2 < 10, g3 < 10]):
        return None
    r = pd.concat([
        model_performance(df_linear, metric=roc_auc_score, vars=[group]),
        model_performance(df_boost, metric=roc_auc_score, vars=[group]),
        model_performance(df_gnn, metric=roc_auc_score, vars=[group])
    ], axis=1)
    r.columns = ["Linear", "Boost", "GNN"]
    return r.reset_index().set_index(["index", "University"])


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
        Predictions from the linear model.
    df_boost : pd.DataFrame
        Predictions from the boosting model.
    df_gnn : pd.DataFrame
        Predictions from the GNN model.
    X_test : pd.DataFrame
        Test variables.
    vars_study : list of str
        List of variables to evaluate.
    r_d_edges : dict, optional
        Dictionary of bin edges for continuous variables.
    print_summary : bool, optional
        Whether to print summary information.
    min_group_size : int, optional
        Minimum group size required.
    
    Returns
    -------
    tuple
        A tuple of the concatenated results DataFrame and the updated r_d_edges.
    """
    if r_d_edges is None:
        r_d_edges = {}
    all_results: List[pd.DataFrame] = []
    for var in vars_study:
        disclosure_filter = 0
        # For categorical or variables with few unique values.
        if (r_d_edges.get(var) is None) and ((len(X_test[var].unique()) <= 7) or (var in categorical_features)):
            X_test[f"m_{var}"] = X_test[var].fillna("missing")
            for value in X_test[f"m_{var}"].unique():
                if sum(X_test[f"m_{var}"] == value) < min_group_size:
                    disclosure_filter += sum(X_test[f"m_{var}"] == value)
                    continue
                if len(df_linear.loc[X_test[f"m_{var}"] == value, "outcome"].unique()) == 1:
                    disclosure_filter += sum(X_test[f"m_{var}"] == value)
                    continue
                r = calculate_binary(df_linear, df_boost, df_gnn, X_test, f"m_{var}", value,
                                     filter_=X_test[f"m_{var}"] == value)
                if r is None:
                    disclosure_filter += sum(X_test[f"m_{var}"] == value)
                else:
                    all_results.append(r)
        else:
            # Continuous variables: bin using quantiles.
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
                r = calculate_binary(df_linear, df_boost, df_gnn, X_test, f"cut_{var}", value,
                                     filter_=X_test[f"cut_{var}"] == value)
                if r is None:
                    disclosure_filter += sum(X_test[f"cut_{var}"] == value)
                else:
                    all_results.append(r)
        if print_summary:
            print(f"Skipped {disclosure_filter} observations for variable {var}")
    result_df = pd.concat(all_results) if all_results else pd.DataFrame()
    if "size_group" in result_df.columns:
        result_df["log_size"] = np.log10(result_df["size_group"])
    return result_df, r_d_edges


def calculate_comparison_disaggregated_2way(
    df_linear: pd.DataFrame, df_boost: pd.DataFrame, df_gnn: pd.DataFrame,
    X_test: pd.DataFrame, var1: str, var2: str, r_d_edges: Dict[str, Any],
    print_summary: bool = True, min_group_size: int = 50
) -> pd.DataFrame:
    """
    Compute performance comparisons for two-way interactions.
    
    Parameters
    ----------
    df_linear : pd.DataFrame
        Linear model predictions.
    df_boost : pd.DataFrame
        Boosting model predictions.
    df_gnn : pd.DataFrame
        GNN model predictions.
    X_test : pd.DataFrame
        Test variables.
    var1 : str
        First variable.
    var2 : str
        Second variable.
    r_d_edges : dict
        Dictionary with bin edges.
    print_summary : bool, optional
        Whether to print summary info.
    min_group_size : int, optional
        Minimum required group size.
    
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
    all_results = []
    disclosure_filter = 0
    for value1 in X_test[var1_used].unique():
        if sum(X_test[var1_used] == value1) < min_group_size:
            disclosure_filter += sum(X_test[var1_used] == value1)
            continue
        for value2 in X_test[var2_used].unique():
            filter_ = (X_test[var1_used] == value1) & (X_test[var2_used] == value2)
            if sum(filter_) < min_group_size:
                disclosure_filter += sum(filter_)
                continue
            r = calculate_binary(df_linear, df_boost, df_gnn, X_test, f"{var1_used}:{var2_used}", f"{value1}:{value2}", filter_=filter_)
            if r is None:
                disclosure_filter += sum(filter_)
            else:
                all_results.append(r)
    if print_summary:
        print(f"Skipped {disclosure_filter} observations for two-way {var1} and {var2}")
    return pd.concat(all_results) if all_results else pd.DataFrame()


# %%
# =============================================================================
# Section 4: Bootstrapping and Disaggregated Comparisons
# =============================================================================
# Calculate disaggregated comparisons for all study variables.
vars_study: List[str] = categorical_features + continuous_features + other_features + identity_features
r, r_d_edges = calculate_comparison_disaggregated(df_linear_or, df_boost_or, df_gnn_or, X_test_or, vars_study, print_summary=True)
print(r)

# Bootstrapping to obtain confidence bounds.
n_rounds: int = 100
results_array = np.zeros((r.shape[0], r.shape[1] - 3, n_rounds))
for i in range(n_rounds):
    print(f"Bootstrap round {i}")
    df_linear_b, df_boost_b, df_gnn_b, X_test_b = create_boostrap(df_linear_or, df_boost_or, df_gnn_or, X_test_or)
    r_boot, _ = calculate_comparison_disaggregated(df_linear_b, df_boost_b, df_gnn_b, X_test_b, vars_study, r_d_edges=r_d_edges)
    results_array[:, :, i] = r_boot[list(r_boot.columns)[3:]].to_numpy()
results_lb = r.groupby(["index", "model", "group_level", "group_name"])[["roc_auc_score", "matthews_corrcoef"]].agg(lambda x: np.quantile(x, 0.025))
results_hb = r.groupby(["index", "model", "group_level", "group_name"])[["roc_auc_score", "matthews_corrcoef"]].agg(lambda x: np.quantile(x, 0.975))
r = pd.merge(r, results_lb, on=["index", "model", "group_level", "group_name"], suffixes=["", "_lower_bound"])
r = pd.merge(r, results_hb, on=["index", "model", "group_level", "group_name"], suffixes=["", "_higher_bound"])
r = r.drop(columns=["University"])
r.to_csv("../results/comparison_models_dissagregated.csv", index=False)

# %%
# Export to Excel for easier reporting.
df_export = pd.read_csv("../results/comparison_models_dissagregated.csv")
df_nosize = df_export.drop(columns=["size_group", "log_size"])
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
all_results_twoway = []
for i, var1 in enumerate(vars_study_twoway[:-1]):
    for var2 in vars_study_twoway[i+1:]:
        r_2d = calculate_comparison_disaggregated_2way(df_linear_or, df_boost_or, df_gnn_or, X_test_or, var1, var2, r_d_edges, print_summary=True)
        if not r_2d.empty:
            all_results_twoway.append(r_2d)
r_twoway = pd.concat(all_results_twoway)
r_twoway = r_twoway.drop(columns=["size_group"])
r_twoway.to_csv("../results/comparison_models_dissagregated_2d.csv", index=False)

# %%
# Bootstrapping for two-way interactions (this may take many hours)
n_rounds = 50
all_results_twoway_rounds = []
for i in range(n_rounds):
    print(f"Two-way bootstrap round {i}")
    df_linear_b, df_boost_b, df_gnn_b, X_test_b = create_boostrap(df_linear_or, df_boost_or, df_gnn_or, X_test_or)
    for i, var1 in enumerate(vars_study_twoway[:-1]):
        for var2 in vars_study_twoway[i+1:]:
            r2 = calculate_comparison_disaggregated_2way(df_linear_b, df_boost_b, df_gnn_b, X_test_b, var1, var2, r_d_edges, print_summary=False)
            if not r2.empty:
                all_results_twoway_rounds.append(r2)
all_results_twoway_all = pd.concat(all_results_twoway_rounds)
all_results_twoway_all = all_results_twoway_all.drop(columns=["size_group"])
lb_twoway = all_results_twoway_all.groupby(["index", "University", "model", "group_name", "group_level"]).agg(lambda x: np.quantile(x, 0.025))
hb_twoway = all_results_twoway_all.groupby(["index", "University", "model", "group_name", "group_level"]).agg(lambda x: np.quantile(x, 0.975))
r2 = pd.merge(r_twoway, lb_twoway, how="left", on=["index", "University", "model", "group_name", "group_level"], suffixes=["", "_lower_bound"])
r2 = pd.merge(r2, hb_twoway, how="left", on=["index", "University", "model", "group_name", "group_level"], suffixes=["", "_higher_bound"])
r2 = r2.drop(columns=["University"])
for col in ["roc_auc_score", "matthews_corrcoef", "roc_auc_score_lower_bound", "matthews_corrcoef_lower_bound", "roc_auc_score_higher_bound", "matthews_corrcoef_higher_bound"]:
    r2[col] = r2[col].round(4)
r2.to_excel("../results/to_export/comparison_models_dissagregated_2d.xlsx", index=False)

# %%
# =============================================================================
# Section 6: Partial Dependence and Embedding Correlation Analyses
# =============================================================================
def create_partial_dependencies(df_sample_p_proc: pl.DataFrame, X_test_or: pl.DataFrame,
                                hist_model: Any) -> pd.DataFrame:
    """
    Generate partial dependence displays from a given model.
    
    Parameters
    ----------
    df_sample_p_proc : pl.DataFrame
        The original sample data (imputed).
    X_test_or : pl.DataFrame
        The test set.
    hist_model : Any
        The fitted model with an attribute feature_names_in_.
    
    Returns
    -------
    pd.DataFrame
        Concatenated partial dependence results.
    """
    display_obj = PartialDependenceDisplay.from_estimator(
        hist_model,
        X_test_or.select(hist_model.feature_names_in_).to_pandas(),
        hist_model.feature_names_in_,
        percentiles=(0, 1),
        grid_resolution=50,
        n_jobs=-1,
        response_method="predict_proba",
        method="brute",
    )
    plt.clf()
    results_list = []
    for i, var in enumerate(hist_model.feature_names_in_):
        if len(X_test_or[var].unique()) < 20:
            v_unique = X_test_or[var].to_pandas().unique()
            v_counts = df_sample_p_proc[var].to_pandas().value_counts().sort_index().reset_index()
            v_counts = v_counts[v_counts[var].isin(v_unique)]
            v_counts = v_counts.rename(columns={var: "value"})
        else:
            bins = list(display_obj.pd_results[i]["values"][0])
            bins[0] = -9999999
            bins.append(9999999)
            v_counts = pd.cut(df_sample_p_proc[var], bins).value_counts().reset_index()
            v_counts = v_counts.rename(columns={"index": "value"})
        v_counts["pred_prob_university"] = display_obj.pd_results[i]["average"][0]
        v_counts["variable"] = var
        v_counts = v_counts.loc[v_counts["count"] >= (10 / v_counts["pred_prob_university"])]
        results_list.append(v_counts)
    return pd.concat(results_list)

# Load preprocessed data as a Polars DataFrame.
df_sample_p_proc: pl.DataFrame = pl.read_parquet(f.path_sample_for_models_preproc_imp)

## School model
# Load the school boosting model.
hist_model = joblib.load("../data_processing/hist_boosting_school")

# Compute partial dependence results using the helper function.
results_school = create_partial_dependencies(df_sample_p_proc, X_test_or, hist_model)
results_school.to_csv("../results/to_export/partial_dependency_school.csv", index=False)
print(results_school.head())

# Convert CSV to Excel for easier reporting.
df_school = pd.read_csv("../results/to_export/partial_dependency_school.csv")
# Create a DataFrame with "other" (missing) category:
d_school = df_school.groupby("variable").sum()["count"].reset_index()
d_school["count"] = 188011 - d_school["count"]
d_school["value"] = "Z_other_categories"
d_school["pred_prob_university"] = ""
# Concatenate and sort.
df_school_export = pd.concat([df_school, d_school]).sort_values(by=["variable", "value"])
df_school_export = df_school_export.rename(columns={"value": "group_level", "variable": "group_name"})
df_school_export.to_excel("../results/to_export/comparison_partial_dependency_school.xlsx", index=False)
print(df_school_export.head(10))

# %%
## Nuclear model
hist_model_nuclear = joblib.load("../data_processing/hist_boosting_nuclear.joblib")
results_nuclear = create_partial_dependencies(df_sample_p_proc, X_test_or, hist_model_nuclear)
results_nuclear.to_csv("../results/partial_dependency_nuclear.csv", index=False)
print(results_nuclear.head())

# Convert CSV to Excel.
df_nuclear = pd.read_csv("../results/partial_dependency_nuclear.csv")
d_nuclear = df_nuclear.groupby("variable").sum()["count"].reset_index()
d_nuclear["count"] = 188011 - d_nuclear["count"]
d_nuclear["value"] = "Z_other_categories"
d_nuclear["pred_prob_university"] = ""
df_nuclear_export = pd.concat([df_nuclear, d_nuclear]).sort_values(by=["variable", "value"])
df_nuclear_export = df_nuclear_export.rename(columns={"value": "group_level", "variable": "group_name"})
df_nuclear_export.to_excel("../results/to_export/comparison_partial_dependency_nuclear.xlsx", index=False)
print(df_nuclear_export.head(10))

# %%
# Plot partial dependence curves for the school model using a wide range of thresholds.
plt.figure(figsize=(20, 30))
ax = plt.gca()
display_obj = PartialDependenceDisplay.from_estimator(
    hist_model,
    X_test_or.select(hist_model.feature_names_in_).to_pandas(),
    hist_model.feature_names_in_,
    percentiles=(0.01, 0.99),
    grid_resolution=50,
    n_jobs=-1,
    ax=ax,
    response_method="predict_proba",
    method="brute"
)
plt.tight_layout()
plt.show()

# %%
# Plot partial dependence for selected features: father income.
data = X_test_or.select(hist_model.feature_names_in_).to_pandas()
plt.figure(figsize=(20, 30))
ax = plt.gca()
# Here we plot partial dependence for each feature paired with 'other_parent_father_income_rank',
# excluding that variable and "other_ind_sbo".
display_obj = PartialDependenceDisplay.from_estimator(
    hist_model,
    data,
    [("other_parent_father_income_rank", feat) for feat in hist_model.feature_names_in_ if feat not in ["other_parent_father_income_rank", "other_ind_sbo"]],
    percentiles=(0.01, 0.99),
    grid_resolution=50,
    n_jobs=-1,
    ax=ax
)
plt.tight_layout()
plt.show()

# %%
# Apply quantile-based binning (using pd.qcut) for features and then plot partial dependence.
data = X_test_or.select(hist_model.feature_names_in_).to_pandas()
for var in hist_model.feature_names_in_:
    # Exclude a specific variable from quantile binning.
    if var != "other_parent_father_known":
        data[var] = pd.qcut(data[var], 10, duplicates="drop").apply(lambda x: x.mid)
plt.figure(figsize=(20, 50))
ax = plt.gca()
display_obj = PartialDependenceDisplay.from_estimator(
    hist_model,
    data,
    [("other_parent_father_known", feat) for feat in hist_model.feature_names_in_ if feat != "other_parent_father_known"],
    percentiles=(0.01, 0.99),
    categorical_features=hist_model.feature_names_in_,
    grid_resolution=50,
    n_jobs=-1,
    ax=ax,
    response_method="predict_proba",
    method="brute"
)
plt.tight_layout()
plt.show()

# %%
# Compare partial dependence displays for subgroups defined by 'other_parent_father_known'
data = X_test_or.select(hist_model.feature_names_in_).to_pandas()
filter_father_known = data["other_parent_father_known"] == 1
# Compute partial dependence for observations where father is not known.
mp1 = PartialDependenceDisplay.from_estimator(
    hist_model,
    data.loc[~filter_father_known],
    ["other_parent_mother_income_rank"],
    percentiles=(0, 1),
    method="brute"
)
plt.clf()
# Compute partial dependence for observations where father is known.
mp2 = PartialDependenceDisplay.from_estimator(
    hist_model,
    data.loc[filter_father_known],
    ["other_parent_mother_income_rank"],
    percentiles=(0, 1),
    method="brute"
)
plt.clf()
ax = plt.subplot()
mp1.plot(ax=ax, line_kw={"color": "gray"})
mp2.plot(ax=mp1.axes_, line_kw={"color": "tomato"})
plt.ylim(0, 0.6)
plt.show()


def pca_emb(path: str, label: str, thr: float = 0.95) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Perform PCA on embeddings and return transformed embeddings and variance ratios.
    
    Parameters
    ----------
    path : str
        Path to the saved embeddings.
    label : str
        Label to append to column names.
    thr : float, optional
        Threshold of cumulative explained variance (default: 0.95).
    
    Returns
    -------
    tuple
        A tuple of the PCA-transformed embeddings DataFrame and the explained variance ratios.
    """
    emb = joblib.load(path)
    if isinstance(emb, list):
        emb = [e for e in emb if e.shape[0] == len(df_sample_p_proc)][-1]
    emb_df = pd.DataFrame(emb)
    from sklearn.decomposition import PCA
    pca = PCA()
    emb_transformed = pca.fit_transform(emb_df)
    top_n = np.searchsorted(np.cumsum(pca.explained_variance_ratio_), thr) + 1
    emb_transformed = emb_transformed[:, :top_n]
    emb_transformed_df = pd.DataFrame(emb_transformed, columns=[f"{i}_{label}" for i in range(top_n)])
    return emb_transformed_df, pca.explained_variance_ratio_[:top_n]


def get_corr_embedding(c_series: pd.Series, th_corr: float = 0.1) -> pd.Series:
    """
    Return the tail of a sorted correlation series where absolute correlation exceeds a threshold.
    
    Parameters
    ----------
    c_series : pd.Series
        Correlation series.
    th_corr : float, optional
        Threshold for filtering (default: 0.1).
    
    Returns
    -------
    pd.Series
        Filtered correlation series.
    """
    c_series = c_series.sort_values(ascending=False)
    return c_series[c_series.abs() > th_corr]


def get_corr(emb: pd.DataFrame, var_explained: np.ndarray, th_corr: float = 1E-6) -> pd.DataFrame:
    """
    Calculate the correlations between the original sample and the embeddings.
    
    Parameters
    ----------
    emb : pd.DataFrame
        DataFrame containing embeddings.
    var_explained : np.ndarray
        Explained variance ratios for the PCA components.
    th_corr : float, optional
        Minimum correlation threshold (default: 1E-6).
    
    Returns
    -------
    pd.DataFrame
        DataFrame of correlations with variance explained and sample size.
    """
    merged = pd.concat([df_sample_p_proc.to_pandas(), emb], axis=1)
    corr = merged.corr(numeric_only=True)
    res = pd.concat([get_corr_embedding(corr[col], th_corr=th_corr) for col in emb.columns], axis=1)
    res.loc["variance_explained", :] = var_explained
    res.loc["n", :] = len(df_sample_p_proc)
    return res

# %%
# =============================================================================
# Section 7: Embedding Analysis
# =============================================================================
# Sanity check: determine which layer of embeddings to use.
from sklearn.linear_model import LogisticRegression
emb_list = joblib.load("../data_final/emb_neig.joblib")
for i, emb_ in enumerate(emb_list):
    print(f"Layer {i} shape: {emb_.shape}")
    if emb_.shape[0] == len(df_sample_p_proc):
        emb_df = pd.DataFrame(emb_)
        pca = PCA()
        emb_transformed = pca.fit_transform(emb_df)
        top_n = np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.96) + 1
        emb_df_reduced = emb_df.iloc[:, :top_n]
        model_lr = LogisticRegression(C=np.inf)
        model_lr.fit(emb_df_reduced, df_sample_p_proc["ind_outcome"])
        auc_val = roc_auc_score(df_sample_p_proc["ind_outcome"], model_lr.predict_proba(emb_df_reduced)[:, 1])
        print(f"Top {top_n} AUC: {auc_val:.4f}")

# Perform PCA on each embedding type and compute correlations.
emb_nuclear, var_exp1 = pca_emb("../data_final/emb_nuclear.joblib", label="nuclear")
emb_school, var_exp2 = pca_emb("../data_final/emb_school_cat.joblib", label="school")
emb_neig, var_exp3 = pca_emb("../data_final/emb_neig.joblib", label="neig")
emb_combined = pd.concat([emb_nuclear, emb_school, emb_neig], axis=1)
res_corr = get_corr(emb_combined, np.concatenate([var_exp1, var_exp2, var_exp3]))
res_corr.to_csv("../results/to_export/correlations_embeddings.csv")
