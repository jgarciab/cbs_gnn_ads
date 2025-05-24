import seaborn as sns
import matplotlib
import os

# change the default colors and behavior of the plot
custom_params = {"axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False, "axes.spines.bottom": False,
                 "lines.linewidth": 1.5, "grid.color": "lightgray", "legend.frameon": False, "xtick.labelcolor": "#484848", 
                 "ytick.labelcolor": "#484848", "xtick.color": "#484848", "ytick.color": "#484848","text.color": "#484848", 
                 "axes.labelcolor": "#484848", "axes.titlecolor":"#484848", "figure.figsize": [5,3],
                 "axes.titlelocation":"left","xaxis.labellocation":"left","yaxis.labellocation":"bottom"}

palette = ["#3d348b","#e6af2e","#a65628", "#191716"] #use your favourite colours
sns.set_theme(context='paper', style='white', palette=palette, font_scale=1.3, color_codes=True, rc=custom_params)
matplotlib.rcParams['svg.fonttype'] = "none" # Set to 'none' to use Type 1 fonts
matplotlib.rcParams['pdf.fonttype'] = 42 #truetype
# Path of data
path_data = "../CBS_export/"
path_figures = "../Figures/"
path_tables = "../Tables/"
path_overleaf = '/Users/garci061/Dropbox/Apps/Overleaf/2024_ads_gnn'

# Make paths
for path in [path_figures, path_tables]:
    if not os.path.exists(path):
        os.makedirs(path)

if not os.path.exists(path_figures + "dissaggregation"):
    os.makedirs(path_figures + "dissaggregation")

if not os.path.exists(path_figures + "predictability"):
    os.makedirs(path_figures + "predictability")

# Layers used in later comparisons.
layers = ['zero', 'nuclear', 'household', 'extended', 'school', 'neig']

# Colors of each model
model_to_palette = {"GNN": palette[0], "LR": palette[1], "Linear": palette[1], "Boost": palette[2]}

# Background country codes.
d_background = {'----': 'Onbekend gemaakt', '0000': 'Onbekend / niet van toepassing', '6000': 'Moldavië', '8000': 'Hawaii-eilanden', '9000': 'Newfoundland', '5100': 'Macedonië', '5010': 'België', '6010': 'Venezuela', '8010': 'Cabinda', '9010': 'Madagaskar', '5110': 'Sint Maarten', '5020': 'Etiopië', '6020': 'Mauritanië', '7020': 'Pakistan', '8020': 'Puerto Rico', '9020': 'Portugees Guinee', '5030': 'Ivoorkust', '6030': 'Nederland', '7030': 'Britse Maagdeneilanden', '8030': 'Dominica', '9030': 'Nederlands Indië', '5040': 'Cyprus', '6040': 'Niger', '7040': 'Guinee', '8040': 'Gilberteilanden', '5050': 'Zaïre', '6050': 'Oezbekistan', '7050': 'Portugal', '9050': 'Duits Oostafrika', '5060': 'Comoren', '6060': 'Sint Helena', '7060': 'Palestina', '9060': 'Sabah', '5070': 'Mozambique', '7070': 'Brits Indië', '9070': 'Oem el Koewein', '5080': 'Johnston', '7080': 'Siam', '5090': 'Selangor', '9090': 'Vanuatu', '5001': 'Canada', '6001': 'Burundi', '7001': 'Uganda', '8001': 'Guam', '9001': 'Nyasaland', '5101': 'Timor Leste', '5011': 'Botswana', '6011': 'IJsland', '7011': 'Nederlandse Antillen (oud)', '8011': 'Canton en Enderbury', '5111': 'Zuid-Soedan', '5021': 'Chili', '6021': 'Kyrgyzstan', '7021': 'Senegal', '8021': 'Papua-Nieuwguinea', '5031': 'Burma', '6031': 'Kambodja', '7031': 'Tanzania', '8031': 'Zimbabwe', '9031': 'Brits Guyana', '5041': 'Australisch Nieuwguinea', '6041': 'Haïti', '7041': 'Maldiven', '8041': 'Panamakanaalzone', '9041': 'Aden', '5051': 'Kroatië', '6051': 'Sierra Leone', '7051': 'Oman', '9051': 'Zanzibar', '5061': 'Falklandeilanden', '6061': 'Tristan Da Cunha', '9061': 'Aboe Dhabi', '5071': 'Pitcairneilanden', '7071': 'Noordrhodesië', '9071': 'Oostenrijk-Hongarije', '5081': 'Kedah', '9081': 'Oeroendi', '5091': 'Sikkim', '7091': 'Spaanse Sahara', '9091': 'Niue', '5002': 'Frankrijk', '6002': 'Finland', '7002': 'Kenya', '8002': 'Amerikaans Samoa', '5102': 'Servië en Montenegro', '5012': 'Iran', '6012': 'Liechtenstein', '7012': 'Zuidjemen', '8012': 'Christmaseiland', '5112': 'Gazastrook en Westelijke Jordaanoever', '5022': 'Marokko', '6022': 'China', '8022': 'Solomoneilanden', '9022': 'Duits Zuidwestafrika', '5032': 'Monaco', '6032': 'Fiji', '7032': 'El Salvador', '8032': 'Doebai', '5042': 'Brunei', '6042': 'Jordanië', '7042': 'Thailand', '8042': 'Saint Kitts-Nevis-Anguilla', '9042': 'Zuidarabische Federatie', '5052': 'Taiwan', '6052': 'Brits Honduras', '7052': 'Mongolië', '9052': 'Ceylon', '5062': 'Frans Guyana', '6062': 'Westsamoa', '7062': 'Brits Westindië', '9062': 'Adjman', '5072': 'Guinee Bissau', '7072': 'Zuidrhodesië', '9072': 'Portugees Oost Afrika', '5082': 'Kelantan', '7082': 'Brits Oostafrika', '9082': 'Roeanda-Oeroendi', '5092': 'Sint Vincent en de Grenadinen', '7092': 'Caymaneilanden', '9092': 'Spaans Noordafrika', '5003': 'Zwitserland', '6003': 'Griekenland', '7003': 'Malta', '8003': 'Midway', '9003': 'Eritrea', '5103': 'Servië', '5013': 'Nieuwzeeland', '6013': 'Somalia', '8013': 'Cocoseilanden', '9013': 'Kongo Brazzaville', '5113': 'Republiek Noord-Macedonië', '5023': 'Togo', '6023': 'Afganistan', '7023': 'Dahomey', '8023': 'Benin', '9023': 'Namibië', '5033': 'Colombia', '6033': 'Bahama-eilanden', '7033': 'Sri Lanka', '8033': 'Nieuwehebriden', '5043': 'Irak', '6043': 'Turkije', '7043': 'Libanon', '8043': 'Belau', '9043': 'Equatoriaalguinee', '5053': 'Rusland', '6053': 'Canarische eilanden', '7053': 'Samoa', '9053': 'Muscat en Oman', '5063': 'Frans Somaliland', '6063': 'Toerkmenistan', '7063': 'Portugees Afrika', '9063': 'Basoetoland', '5073': 'Réunion', '7073': 'Saarland', '9073': 'Portugees West Afrika', '5083': 'Malakka', '7083': 'Brits Noordborneo', '5093': 'Spitsbergen', '7093': 'Caicoseilanden', '9093': 'Westelijke Sahara', '5004': 'Rhodesië', '6004': 'Guatemala', '7004': 'Barbados', '8004': 'Ryukyueilanden', '5104': 'Montenegro', '5014': 'Zuidafrika', '6014': 'Verenigde Staten van Amerika', '7014': 'Egypte', '8014': 'Faeröer', '9014': 'Leewardeilanden', '5024': 'Ghana', '6024': 'Indonesië', '7024': 'Bulgarije', '8024': 'Viëtnam', '5034': 'Albanië', '6034': 'Israël', '7034': 'Soedan', '8034': 'Kanaaleilanden', '1234': 'Nederland (asielzoekerscentra)', '5044': 'Mauritius', '6044': 'Trinidad en Tobago', '7044': 'Italië', '8044': 'Republiek van Palau', '9044': 'Spaans Guinee', '5054': 'Armenië', '6054': 'Frans Polynesië', '7054': 'Verenigde Arabische Emiraten', '9054': 'Trucial Oman', '5064': 'Gilbert- en Ellice-eilanden', '6064': 'Georgië', '7064': 'Letland', '9064': 'Bechuanaland', '5074': 'Saint Pierre en Miquelon', '7074': 'Frans Indo China', '9074': 'Sjardja', '5084': 'Mayotte', '7084': 'Bangladesh', '9084': 'Goa', '5094': 'Trengganu', '7094': 'Turkseilanden', '9094': 'Micronesia', '5005': 'Malawi', '6005': 'Nigeria', '7005': 'Andorra', '8005': 'Wake', '9005': 'Ifni', '5105': 'Kosovo', '5015': 'Denemarken', '6015': 'Bolivia', '7015': 'Argentinië', '8015': 'Montserrat', '9015': 'Windwardeilanden', '5025': 'Laos', '6025': 'Guyana', '8025': 'Kaapverdië', '5035': 'Kameroen', '6035': 'Nepal', '7035': 'Japan', '8035': 'Man', '5045': 'Vaticaanstad', '6045': 'Joegoslavië', '7045': 'Koeweit', '8045': 'Antigua en Barbuda', '5055': 'Ascension', '6055': 'Gibraltar', '7055': 'Tibet', '9055': 'Indo China', '5065': 'Groenland', '6065': 'Bosnië-Herzegovina', '7065': 'Estland', '9065': 'Foedjaira', '5075': 'Seychellen en Amiranten', '7075': 'Brits Westborneo', '9075': 'Straits Settlements', '5085': 'Negri Sembilan', '7085': 'Duitse Democratische Republiek', '9085': 'Dantzig', '5095': 'Aruba', '7095': 'Brits Territorium in Antarctica', '9095': 'Svalbardeilanden', '5006': 'Cuba', '6006': 'Libië', '7006': 'Mexico', '8006': 'Pacific eilanden', '9006': 'Brits Kameroen', '5106': 'Bonaire', '5016': 'Noordjemen', '6016': 'Australië', '7016': 'Lesotho', '8016': 'Norfolk', '9016': "Frans gebied van Afars en Issa's", '5026': 'Angola', '6026': 'Noordviëtnam', '7026': 'Maleisië', '8026': 'Seychellen', '5036': 'Zuidviëtnam', '6036': 'Zuidkorea', '7036': 'Hongkong', '8036': 'Anguilla', '9036': 'Swaziland', '5046': 'Kashmir', '6046': 'Bovenvolta', '7046': 'India', '5056': 'Azoren', '6056': 'Portugees Timor', '9056': 'Marshalleilanden', '5066': 'Guadeloupe', '6066': 'Tsjechië', '7066': 'Litouwen', '9066': 'Frans Kameroen', '5076': 'Tonga', '7076': 'Goudkust', '9076': 'Abessinië', '5086': 'Pahang', '9086': 'Centrafrika', '5096': 'Burkina Faso', '7096': 'Brits Territorium in de Indische Oceaan', '5007': 'Suriname', '6007': 'Ierland', '7007': 'Costa Rica', '9007': 'Kaiser Wilhelmsland', '5107': 'Curaçao', '5017': 'Hongarije', '6017': 'Jamaica', '7017': 'Honduras', '8017': 'Belize', '9017': 'Phoenixeilanden', '5027': 'Filipijnen', '6027': 'Noorwegen', '7027': 'Dominicaanse Republiek', '8027': 'Kiribati', '9027': 'Brits Somaliland', '5037': 'Singapore', '6037': 'Spanje', '7037': 'Panama', '8037': 'Saint Kitts-Nevis', '9037': 'Katar', '5047': 'Myanmar', '6047': 'Algerije', '7047': 'Roemenië', '9047': 'Verenigde Arabische Republiek', '5057': 'Bahrein', '6057': 'Tadzjikistan', '7057': 'Nauru', '9057': 'Sarawak', '5067': 'Kaapverdische Eilanden', '6067': 'Slowakije', '7067': 'Brits Afrika', '9067': 'Johore', '5077': 'Wallis en Futuna', '7077': 'Ras-El-Cheima', '9077': 'Frans West Afrika', '5087': 'Perak', '7087': 'Madeira-eilanden', '9087': 'Djibouti', '5097': 'Azerbajdsjan', '7097': 'Cookeilanden', '5008': 'Tunesië', '6008': 'Brazilië', '7008': 'Gambia', '8008': 'Grenada', '9008': 'Kongo', '5108': 'Saba', '5018': 'Saoediarabië', '6018': 'Luxemburg', '7018': 'Nicaragua', '8018': 'Tasmanië', '5028': 'Zambia', '6028': 'San Marino', '7028': 'Polen', '8028': 'Tuvalu', '9028': 'Italiaans Somaliland', '5038': 'Paraguay', '6038': 'Oekraine', '7038': 'Uruguay', '8038': 'Antigua', '9038': 'Eswatini', '5048': 'Jemen', '6048': 'Gabon', '7048': 'Tsjechoslowakije', '9048': 'Bermuda', '5058': 'Bhutan', '6058': 'Britse Salomons-eilanden', '7058': 'Nederlands Nieuwguinea', '9058': 'Brits Borneo', '5068': 'Macau', '6068': 'Federale Republiek Joegoslavië', '7068': 'Belgisch Congo', '9068': 'Korea', '5078': 'Zuidwest Afrika', '9078': 'Frans Equatoriaal Afrika', '5088': 'Perlis', '7088': 'Amerikaanse Maagdeneilanden', '9088': 'Transjordanië', '5098': 'Belarus (Wit-Rusland)', '7098': 'Tokelau-eilanden', '5009': 'Oostenrijk', '6009': 'Rwanda', '7009': 'Syrië', '8009': 'Marianen', '9009': 'Kongo Kinshasa', '5109': 'Sint Eustatius', '5019': 'Liberia', '6019': 'Tsjaad', '8019': 'Turks- en Caicoseilanden', '5029': 'Mali', '6029': 'Duitsland', '7029': 'Rusland (oud)', '8029': 'Sint Lucia', '5039': 'Zweden', '6039': 'Grootbrittannië', '7039': 'Ecuador', '8039': 'Sint Vincent', '5049': 'Slovenië', '6049': 'Noordkorea', '7049': 'Peru', '9049': 'Sovjetunie', '5059': 'Britse Antillen', '6059': 'São Tomé en Principe', '7059': 'Tanganyika', '5069': 'Martinique', '6069': 'Democratische Republiek Congo', '9069': 'Labuan', '5079': 'Frans Indië', '7079': 'Frans Congo', '5089': 'Portugees Indië', '7089': 'Australische Salomonseilanden', '9089': 'Bondsrepubliek Duitsland', '5099': 'Kazachstan', '7099': 'Nieuwcaledonië', '9999': 'Internationaal gebied'}
# Municipality codebook.
d_gem_codebook = {'----': 'Onbekend', '0200': 'Apeldoorn', '0400': 'Den Helder', '0600': 'Rozenburg', '1700': 'Twenterand', '0010': 'Delfzijl', '0310': 'De Bilt', '0610': 'Sliedrecht', '0710': 'Wûnseradiel', '0420': 'Medemblik', '0620': 'Vianen', '0820': 'Nuenen, Gerwen en Nederwetten', '0230': 'Elburg', '0530': 'Hellevoetsluis', '1730': 'Tynaarlo', '0040': 'Slochteren', '0140': 'Littenseradiel', '0340': 'Rhenen', '1640': 'Leudal', '1740': 'Neder-Betuwe', '0840': 'Rucphen', '0050': 'Zeewolde', '0150': 'Deventer', '0450': 'Uitgeest', '0060': 'Ameland', '0160': 'Hardenberg', '0860': 'Veghel', '0070': 'Franekeradeel', '0370': 'Beemster', '0770': 'Eersel', '0870': 'Werkendam', '0080': 'Leeuwarden', '0180': 'Staphorst', '0580': 'Oostflakkee', '1680': 'Aa en Hunze', '0880': 'Wormerland', '0090': 'Smallingerland', '0590': 'Papendrecht', '1690': 'De Wolden', '0301': 'Zutphen', '0501': 'Brielle', '1701': 'Westerveld', '0311': 'Breukelen', '0511': 'Goedereede', '0611': 'Cromstrijen', '1711': 'Echt-Susteren', '0221': 'Doesburg', '0321': 'Houten', '1621': 'Lansingerland', '1721': 'Bernheze', '0331': 'Lopik', '0431': 'Oostzaan', '0531': 'Hendrik-Ido-Ambacht', '1731': 'Midden-Drenthe', '0141': 'Almelo', '0241': 'Groesbeek', '0441': 'Schagen', '1641': 'Maasgouw', '0051': 'Skarsterlân', '0351': 'Woudenberg', '0451': 'Uithoorn', '1651': 'Eemsmond', '0851': 'Steenbergen', '0951': 'Nuth', '0361': 'Alkmaar', '0861': 'Veldhoven', '0171': 'Noordoostpolder', '0571': 'Nieuw-Lekkerland', '1671': 'Maasdonk', '1771': 'Geldrop-Mierlo', '0971': 'Stein', '0081': 'Leeuwarderadeel', '0281': 'Tiel', '0381': 'Bussum', '1581': 'Utrechtse Heuvelrug', '1681': 'Borger-Odoorn', '0881': 'Onderbanken', '0981': 'Vaals', '0091': 'Sneek', '0491': 'Bergambacht', '1891': 'Dantumadiel', '0202': 'Arnhem', '0302': 'Nunspeet', '0402': 'Hilversum', '0502': 'Capelle aan den IJssel', '1702': 'Sint Anthonis', '0312': 'Bunnik', '0412': 'Niedorp', '0512': 'Gorinchem', '0612': 'Spijkenisse', '0022': 'Leek', '0222': 'Doetinchem', '0622': 'Vlaardingen', '1722': 'Ferwerderadiel', '0232': 'Epe', '0432': 'Opmeer', '0532': 'Stede Broec', '0632': 'Woerden', '0342': 'Soest', '0542': 'Krimpen aan den IJssel', '0642': 'Zwijndrecht', '1742': 'Rijssen-Holten', '1842': 'Midden-Delfland', '0252': 'Heumen', '0352': 'Wijk bij Duurstede', '1652': 'Gemert-Bakel', '0852': 'Waterland', '0262': 'Lochem', '0362': 'Amstelveen', '0462': 'Wieringen', '0762': 'Deurne', '0962': 'Schinnen', '0072': 'Harlingen', '1672': 'Rijnwoude', '0772': 'Eindhoven', '0082': 'Lemsterland', '0282': 'Ubbergen', '0482': 'Alblasserdam', '0882': 'Landgraaf', '0392': 'Haarlem', '1892': 'Zuidplas', '0003': 'Appingedam', '0203': 'Barneveld', '0303': 'Dronten', '0503': 'Delft', '0603': 'Rijswijk', '0703': 'Reimerswaal', '0213': 'Brummen', '0313': 'Bunschoten', '0513': 'Gouda', '0613': 'Albrandswaard', '0523': 'Hardinxveld-Giessendam', '0623': 'Vlist', '1723': 'Alphen-Chaam', '0823': 'Oirschot', '0233': 'Ermelo', '0333': 'Maarssen', '0733': 'Lingewaal', '0243': 'Harderwijk', '0643': 'Nederlek', '0743': 'Asten', '0053': 'Winsum', '0153': 'Enschede', '0353': 'IJsselstein', '0453': 'Velsen', '0553': 'Lisse', '0653': 'Gaasterlân-Sleat', '0753': 'Best', '0063': 'het Bildt', '0163': 'Hellendoorn', '0263': 'Maasdriel', '0363': 'Amsterdam', '0463': 'Wieringermeer', '1663': 'De Marne', '0173': 'Oldenzaal', '0273': 'Putten', '0373': 'Bergen (NH.)', '0473': 'Zandvoort', '1773': 'Olst-Wijhe', '0873': 'Woensdrecht', '0083': 'Menaldumadeel', '0183': 'Tubbergen', '0383': 'Castricum', '0683': 'Wymbritseradiel', '1783': 'Westland', '1883': 'Sittard-Geleen', '0983': 'Venlo', '0093': 'Terschelling', '0193': 'Zwolle', '0293': 'Westervoort', '0393': 'Haarlemmerliede en Spaarnwoude', '0693': 'Graafstroom', '0893': 'Bergen (L.)', '0104': 'Nijefurd', '0304': 'Neerijnen', '0504': 'Dirksland', '0014': 'Groningen', '0114': 'Emmen', '0214': 'Buren', '0614': 'Westvoorne', '1714': 'Sluis', '0024': 'Loppersum', '0424': 'Muiden', '1724': 'Bergeijk', '0824': 'Oisterwijk', '0034': 'Almere', '0534': 'Hillegom', '1734': 'Overbetuwe', '0244': 'Hattem', '0344': 'Utrecht', '0644': 'Ouderkerk', '0744': 'Baarle-Nassau', '0844': 'Schijndel', '0944': 'Mook en Middelaar', '0654': 'Borsele', '0064': 'Bolsward', '0164': 'Hengelo', '0364': 'Andijk', '0664': 'Goes', '0074': 'Heerenveen', '0274': 'Renkum', '1674': 'Roosendaal', '1774': 'Dinkelland', '0874': 'Woudrichem', '0184': 'Urk', '0384': 'Diemen', '0484': 'Alphen aan den Rijn', '0584': 'Oud-Beijerland', '1684': 'Cuijk', '0784': 'Gilze en Rijen', '1884': 'Kaag en Braassem', '0984': 'Venray', '0294': 'Winterswijk', '0394': 'Haarlemmermeer', '0694': 'Liesveld', '0794': 'Helmond', '1894': 'Peel en Maas', '0994': 'Valkenburg aan de Geul', '0005': 'Bedum', '0305': 'Abcoude', '0405': 'Hoorn', '0505': 'Dordrecht', '1705': 'Lingewaard', '0905': 'Eijsden', '0015': 'Grootegast', '0415': 'Landsmeer', '0715': 'Terneuzen', '0815': 'Mill en Sint Hubert', '0025': 'Marum', '0225': 'Druten', '0425': 'Naarden', '1525': 'Teylingen', '0335': 'Montfoort', '1735': 'Hof van Twente', '0935': 'Maastricht', '0345': 'Veenendaal', '0545': 'Leerdam', '0845': 'Sint-Michielsgestel', '0055': 'Boarnsterhim', '0355': 'Zeist', '1655': 'Halderberge', '0755': 'Boekel', '0855': 'Tilburg', '1955': 'Montferland', '0265': 'Millingen aan de Rijn', '0365': 'Graft-De Rijp', '0765': 'Pekela', '0865': 'Vught', '0965': 'Simpelveld', '0175': 'Ommen', '0275': 'Rheden', '0375': 'Beverwijk', '0575': 'Noordwijk', '0085': 'Ooststellingwerf', '0285': 'Voorst', '0385': 'Edam-Volendam', '0585': 'Binnenmaas', '1685': 'Landerd', '0785': 'Goirle', '0395': 'Harenkarspel', '0595': 'Reeuwijk', '1695': 'Noord-Beveland', '1895': 'Oldambt', '0995': 'Lelystad', '0106': 'Assen', '0406': 'Huizen', '0606': 'Schiedam', '1706': 'Cranendonck', '0216': 'Culemborg', '0416': 'Langedijk', '0716': 'Tholen', '1916': 'Leidschendam-Voorburg', '0226': 'Duiven', '0626': 'Voorschoten', '0826': 'Oosterhout', '1926': 'Pijnacker-Nootdorp', '0236': 'Geldermalsen', '0736': 'De Ronde Venen', '0936': 'Margraten', '0246': 'Heerde', '0546': 'Leiden', '0846': 'Sint-Oedenrode', '0946': 'Nederweert', '0056': 'Zuidhorn', '0356': 'Nieuwegein', '0556': 'Maassluis', '0756': 'Boxmeer', '0856': 'Uden', '0166': 'Kampen', '0366': 'Anna Paulowna', '0766': 'Dongen', '0866': 'Waalre', '0376': 'Blaricum', '0476': 'Zijpe', '0576': 'Noordwijkerhout', '1676': 'Schouwen-Duiveland', '1876': 'Bronckhorst', '0086': 'Opsterland', '1586': 'Oost Gelre', '0786': 'Grave', '0986': 'Voerendaal', '0096': 'Vlieland', '0196': 'Rijnwaarden', '0296': 'Wijchen', '0396': 'Heemskerk', '1696': 'Wijdemeren', '0796': "'s-Hertogenbosch", '1896': 'Zwartewaterland', '0007': 'Bellingwedde', '0307': 'Amersfoort', '1507': 'Horst aan de Maas', '0707': 'Zederik', '0907': 'Gennep', '0017': 'Haren', '0317': 'Eemnes', '0417': 'Laren', '0617': 'Strijen', '0717': 'Veere', '0917': 'Heerlen', '0327': 'Leusden', '0627': 'Waddinxveen', '0037': 'Stadskanaal', '0437': 'Ouder-Amstel', '0537': 'Katwijk', '0637': 'Zoetermeer', '0737': 'Tytsjerksteradiel', '0047': 'Veendam', '0147': 'Borne', '0547': 'Leiderdorp', '0847': 'Someren', '0457': 'Weesp', '0757': 'Boxtel', '0957': 'Roermond', '0267': 'Nijkerk', '1667': 'Reusel-De Mierden', '0867': 'Waalwijk', '0177': 'Raalte', '0277': 'Rozendaal', '0377': 'Bloemendaal', '0677': 'Hulst', '0777': 'Etten-Leur', '0687': 'Middelburg', '1987': 'Menterwolde', '0197': 'Aalten', '0297': 'Zaltbommel', '0397': 'Heemstede', '0497': 'Bodegraven', '0597': 'Ridderkerk', '0797': 'Heusden', '0308': 'Baarn', '0608': 'Schoonhoven', '1708': 'Steenwijkerland', '0808': 'Lith', '0018': 'Hoogezand-Sappemeer', '0118': 'Hoogeveen', '0518': "'s-Gravenhage", '0718': 'Vlissingen', '0228': 'Ede', '1728': 'Bladel', '0828': 'Oss', '0928': 'Kerkrade', '0638': 'Zoeterwoude', '0738': 'Aalburg', '0938': 'Meerssen', '0048': 'Vlagtwedde', '0148': 'Dalfsen', '0448': 'Texel', '0748': 'Bergen op Zoom', '0848': 'Son en Breugel', '0058': 'Dongeradeel', '0158': 'Haaksbergen', '0358': 'Aalsmeer', '0458': 'Schermer', '1658': 'Heeze-Leende', '0758': 'Breda', '0858': 'Valkenswaard', '0168': 'Losser', '0268': 'Nijmegen', '0568': 'Bernisse', '0668': 'West Maas en Waal', '0478': 'Zeevang', '0678': 'Kapelle', '0088': 'Schiermonnikoog', '0388': 'Enkhuizen', '0588': 'Korendijk', '0788': 'Haaren', '0888': 'Beek', '0988': 'Weert', '0098': 'Weststellingwerf', '0398': 'Heerhugowaard', '0498': 'Drechterland', '1598': 'Koggenland', '0798': 'Hilvarenbeek', '0998': 'Buitenland', '0009': 'Ten Boer', '0109': 'Coevorden', '0209': 'Beuningen', '1509': 'Oude IJsselstreek', '1709': 'Moerdijk', '0809': 'Loon op Zand', '0119': 'Meppel', '1719': 'Drimmelen', '0329': 'Loenen', '0629': 'Wassenaar', '1729': 'Gulpen-Wittem', '0339': 'Renswoude', '0439': 'Purmerend', '0059': 'Achtkarspelen', '0459': 'Wervershoof', '0559': 'Middelharnis', '1659': 'Laarbeek', '1859': 'Berkelland', '0269': 'Oldebroek', '0569': 'Nieuwkoop', '1669': 'Roerdalen', '0079': 'Kollumerland en Nieuwkruisland', '0279': 'Scherpenzeel', '0479': 'Zaanstad', '0579': 'Oegstgeest', '0779': 'Geertruidenberg', '0879': 'Zundert', '0189': 'Wierden', '0289': 'Wageningen', '0489': 'Barendrecht', '0589': 'Oudewater', '0689': 'Giessenlanden', '0889': 'Beesel', '0299': 'Zevenaar', '0399': 'Heiloo', '0499': 'Boskoop', '0599': 'Rotterdam', '1699': 'Noordenveld', '0899': 'Brunssum', '9999': 'Onbekend'}

d_school_type = {
    "ABZ": "Algemeen bijzonder",
    "ASF": "Antroposofisch",
    "BAP": "Baptistisch",
    "EVA": "Evangelisch",
    "EVB": "Evangelische broedergemeenschap",
    "EVL": "Evangelisch-Luthers",
    "GER": "Gereformeerd",
    "GEV": "Gereformeerd vrijgemaakt",
    "HIN": "Hindoeïstisch",
    "HUM": "Humanistisch",
    "IC": "Interconfessioneel",
    "ISL": "Islamitisch",
    "JOL": "Joods liberaal",
    "JOO": "Joods",
    "JOR": "Joods orthodox",
    "NH": "Nederlands hervormd",
    "NIS": "Nederlands-Israelitisch",
    "OKA": "Oud-katholiek",
    "OPB": "Openbaar",
    "PC": "Protestants-Christelijk",
    "PCE": "Protestants-Christelijk/Evangelisch",
    "PCR": "Protestants Christelijk/Reformatorisch",
    "REF": "Reformatorisch",
    "REM": "Remonstrants",
    "RK": "Rooms-Katholiek",
    "RST": "Overige",
    "RYK": "Rijks",
    "SCA": "Samenwerking PC, RK, Alg. Bijz.",
    "SCH": "Samenwerking Opb., PC, RK, Alg. Bijz.",
    "SOA": "Samenwerking Opb., Alg. Bijz.",
    "SOC": "Samenwerking Opb., PC, RK",
    "SOP": "Samenwerking Opb., PC",
    "SOR": "Samenwerking Opb., RK",
    "SPA": "Samenwerking PC, Alg. Bijz.",
    "SPH": "Samenwerking Opb., PC, Alg. Bijz.",
    "SPR": "Samenwerking PC, RK",
    "SRA": "Samenwerking RK, Alg. Bijz.",
    "SRH": "Samenwerking Opb., RK, Alg. Bijz.",
}



d_layer_to_name = ({"baseline": "Random Choice", 
        "zero_p": "Demographics", 
        "nuclear_p": "+Nuclear family", 
        "household_p": "+Household",
        "extended_p": "+Extended family",
        "school_p": "+School", 
        "neig_p": "+Neighborhood"})




d_variable_descriptions_cleaned = {
    "ind_birth_year": {
        "short": "Birth year",
        "long": "Year the student was born. Used to control for cohort effects and age-related variation in outcomes."
    },
    "ind_migration_generation": {
        "short": "Migration generation",
        "long": "Indicates whether the student is first-, second-, or third-generation migrant."
    },
    "ind_disability_binary": {
        "short": "Disability indicator",
        "long": "Binary variable indicating whether the student has a recorded disability in administrative records."
    },
    "ind_gender_male": {
        "short": "Gender (male)",
        "long": "Binary indicator for male students (1=male, 0=female)."
    },
    "ind_sbo": {
        "short": "Special education (SBO)",
        "long": "Binary variable indicating whether the student attended special primary education (SBO), often for learning or behavioral difficulties."
    },
    "ind_wpogewicht": {
        "short": "WPO weight",
        "long": "Indicator for eligibility for weighted student funding, based on socio-economic disadvantage."
    },
    "parent_father_known": {
        "short": "Father known",
        "long": "Indicator for whether the father's identity is known in the population registry."
    },
    "parent_mother_known": {
        "short": "Mother known",
        "long": "Indicator for whether the mother's identity is known in the population registry."
    },
    "siblings_n_known": {
        "short": "Number of siblings",
        "long": "Number of known full or half siblings based on registry data."
    },
    "parent_father_income_rank": {
        "short": "Father's income rank",
        "long": "Rank of the father's income within the national income distribution."
    },
    "parent_mother_income_rank": {
        "short": "Mother's income rank",
        "long": "Rank of the mother's income within the national income distribution."
    },
    "parent_father_educ_univ": {
        "short": "Father univ. degree",
        "long": "Indicator for whether the father completed a university degree."
    },
    "parent_mother_educ_univ": {
        "short": "Mother univ. degree",
        "long": "Indicator for whether the mother completed a university degree."
    },
    "parent_father_educ_univ_missing": {
        "short": "Father education missing",
        "long": "Indicator for missing data on whether the father completed university."
    },
    "parent_mother_educ_univ_missing": {
        "short": "Mother education missing",
        "long": "Indicator for missing data on whether the mother completed university."
    },
    "house_n_income": {
        "short": "Number of earners",
        "long": "Number of household members with income in the same year as the child’s primary school graduation."
    },
    "house_mean_income_rank": {
        "short": "Mean household income rank",
        "long": "Mean income rank of all household members, indicating economic resources in the household."
    },
    "house_sum_income_rank": {
        "short": "Total household income rank",
        "long": "Sum of income ranks of all household members, reflecting total economic capital."
    },
    "grandparents_n_known": {
        "short": "Known grandparents",
        "long": "Number of grandparents identified in the registry."
    },
    "grandparents_same_gemeente": {
        "short": "Grandparents in municipality",
        "long": "Indicator for whether at least one grandparent lives in the same municipality as the child."
    },
    "grandparents_max_income_rank": {
        "short": "Max grandparent income rank",
        "long": "Maximum income rank observed among all known grandparents."
    },
    "grandparents_min_income_rank": {
        "short": "Min grandparent income rank",
        "long": "Minimum income rank observed among all known grandparents."
    },
    "school_class_size": {
        "short": "Class size",
        "long": "Number of students in the child’s specific class in grade 8 of primary school."
    },
    "school_mean_class_size": {
        "short": "Average class size",
        "long": "Mean class size across all classes in the student’s school."
    },
    "school_mean_wpogewicht": {
        "short": "Mean WPO weight (s)",
        "long": "Average socio-economic disadvantage indicator (WPO weight) among students in the same school."
    },
    "school_std_wpogewicht": {
        "short": "std. WPO weight (s)",
        "long": "Standard deviation of WPO weight among students in the school, capturing heterogeneity."
    },
    "school_urbanity": {
        "short": "School urbanicity",
        "long": "Average municipality size of the students in the school."
    },
    "school_mean_parents_with_income": {
        "short": "Share income reported (s)",
        "long": "Average share of students in the school with at least one parent earning income."
    },
    "school_mean_income_rank": {
        "short": "Mean income rank (s)",
        "long": "Mean income rank of students' parents at the school level."
    },
    "school_std_income_rank": {
        "short": "std. income rank (s)",
        "long": "Standard deviation of parental income rank among all students in the school."
    },
    "neig_mean_educ": {
        "short": "Mean education (n)",
        "long": "Average level of educational attainment in the neighborhood."
    },
    "neig_std_educ": {
        "short": "std. education (n)",
        "long": "Variation in educational attainment within the neighborhood."
    },
    "neig_mean_income_rank": {
        "short": "Mean income rank (n)",
        "long": "Average income rank of all individuals living in the same neighborhood."
    },
    "neig_std_income_rank": {
        "short": "std. income rank (n)",
        "long": "Standard deviation of income rank in the neighborhood, indicating inequality."
    },
    "grandparents_max_income": {
        "short": "Max grandparent income",
        "long": "Maximum observed income among all known grandparents of the student."
    },
    "grandparents_min_income": {
        "short": "Min grandparent income",
        "long": "Minimum observed income among all known grandparents of the student."
    },
    "house_mean_income": {
        "short": "Mean household income",
        "long": "Average income of all household members, reflecting household-level economic resources."
    },
    "house_sum_income": {
        "short": "Total household income",
        "long": "Sum of income across all household members, capturing total economic capital available in the household."
    },
    "neig_mean_income": {
        "short": "Mean income rank (n)",
        "long": "Average income level among residents of the student's neighborhood."
    },
    "neig_std_income": {
        "short": "std. income rank (n)",
        "long": "Standard deviation of income among neighborhood residents, reflecting economic inequality."
    },
    "parent_father_income": {
        "short": "Father's income",
        "long": "Income of the student's father as recorded in tax or benefit registers."
    },
    "parent_mother_income": {
        "short": "Mother's income",
        "long": "Income of the student's mother as recorded in tax or benefit registers."
    },
    "school_mean_income": {
        "short": "Mean income (s)",
        "long": "Average parental income among students attending the same school."
    },
    "school_std_income": {
        "short": "std. income (s)",
        "long": "Standard deviation of parental income among students in the same school, capturing economic diversity within the school context."
    },
    "ind_migration_background": {
        "short": "Migration background",
        "long": "Indicator for the migration background of the student."    
    },
}

d_variable_descriptions_cleaned.update({"ind_test_taken": {
        "short": "Type of test taken",
        "long": "Type of test taken."
    },
    "ind_univ_advies_cat": {
        "short": "University advice",
        "long": "University advice."
    },
    "ind_cito_score": {
        "short": "Cito score",
        "long": "Cito score."
    },
    "school_denominatie": {
        "short": "School denomination",
        "long": "School denomination."
    },
    "gem_gemeente": {
        "short": "Municipality",
        "long": "Municipality."
    }})