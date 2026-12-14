"""歐洲五大聯賽（英超、德甲、西甲、意甲、法甲）跨源隊名標準化與香港粵語譯名對照。

統一對接：
- football-data.co.uk（如 Man United, Ath Bilbao, Ein Frankfurt, Paris SG）
- ESPN Soccer API（如 Manchester United, Athletic Club, Eintracht Frankfurt, Paris Saint-Germain）
- 香港馬會／粵語足球常用譯名
"""

from __future__ import annotations

import re
import unicodedata

# canonical_key -> (zh_hk_name, [aliases...])
TEAM_REGISTRY: dict[str, tuple[str, list[str]]] = {
    # === 英超 (EPL) ===
    "arsenal": ("阿仙奴", ["Arsenal", "Arsenal FC"]),
    "aston_villa": ("阿士東維拉", ["Aston Villa", "Aston Villa FC"]),
    "bournemouth": ("般尼茅夫", ["Bournemouth", "AFC Bournemouth"]),
    "brentford": ("賓福特", ["Brentford", "Brentford FC"]),
    "brighton": ("白禮頓", ["Brighton", "Brighton & Hove Albion", "Brighton and Hove Albion"]),
    "burnley": ("般尼", ["Burnley", "Burnley FC"]),
    "chelsea": ("車路士", ["Chelsea", "Chelsea FC"]),
    "coventry": ("高雲地利", ["Coventry", "Coventry City"]),
    "crystal_palace": ("水晶宮", ["Crystal Palace"]),
    "everton": ("愛華頓", ["Everton", "Everton FC"]),
    "fulham": ("富咸", ["Fulham", "Fulham FC"]),
    "hull": ("侯城", ["Hull", "Hull City"]),
    "ipswich": ("葉士域治", ["Ipswich", "Ipswich Town"]),
    "leeds": ("列斯聯", ["Leeds", "Leeds United"]),
    "leicester": ("李斯特城", ["Leicester", "Leicester City"]),
    "liverpool": ("利物浦", ["Liverpool", "Liverpool FC"]),
    "luton": ("盧頓", ["Luton", "Luton Town"]),
    "man_city": ("曼城", ["Man City", "Manchester City"]),
    "man_united": ("曼聯", ["Man United", "Manchester United", "Man Utd", "Manchester Utd"]),
    "newcastle": ("紐卡素", ["Newcastle", "Newcastle United"]),
    "nottm_forest": ("諾定咸森林", ["Nott'm Forest", "Nottingham Forest", "Nottm Forest"]),
    "sheffield_utd": ("錫菲聯", ["Sheffield United", "Sheffield Utd"]),
    "southampton": ("修咸頓", ["Southampton"]),
    "sunderland": ("新特蘭", ["Sunderland", "Sunderland AFC"]),
    "tottenham": ("熱刺", ["Tottenham", "Tottenham Hotspur", "Spurs"]),
    "west_ham": ("韋斯咸", ["West Ham", "West Ham United"]),
    "wolves": ("狼隊", ["Wolves", "Wolverhampton Wanderers", "Wolverhampton"]),

    # === 德甲 (BUNDESLIGA) ===
    "augsburg": ("奧格斯堡", ["Augsburg", "FC Augsburg"]),
    "bayern_munich": ("拜仁慕尼黑", ["Bayern Munich", "FC Bayern Munich", "Bayern"]),
    "bochum": ("波琴", ["Bochum", "VfL Bochum"]),
    "darmstadt": ("達斯泰特", ["Darmstadt", "SV Darmstadt 98"]),
    "dortmund": ("多蒙特", ["Dortmund", "Borussia Dortmund"]),
    "ein_frankfurt": ("法蘭克福", ["Ein Frankfurt", "Eintracht Frankfurt", "Frankfurt"]),
    "elversberg": ("艾華斯堡", ["Elversberg", "SV Elversberg"]),
    "fc_koln": ("科隆", ["FC Koln", "FC Cologne", "1. FC Köln", "Koln", "Cologne"]),
    "freiburg": ("弗賴堡", ["Freiburg", "SC Freiburg"]),
    "hamburg": ("漢堡", ["Hamburg", "Hamburg SV", "Hamburger SV"]),
    "heidenheim": ("海登咸", ["Heidenheim", "1. FC Heidenheim"]),
    "hoffenheim": ("賀芬咸", ["Hoffenheim", "TSG Hoffenheim"]),
    "holstein_kiel": ("基爾", ["Holstein Kiel", "Kiel"]),
    "leverkusen": ("利華古遜", ["Leverkusen", "Bayer Leverkusen"]),
    "mainz": ("緬恩斯", ["Mainz", "Mainz 05", "1. FSV Mainz 05"]),
    "mgladbach": ("慕遜加柏", ["M'gladbach", "Borussia Mönchengladbach", "Borussia Monchengladbach", "Gladbach"]),
    "paderborn": ("柏達邦", ["Paderborn", "SC Paderborn 07"]),
    "rb_leipzig": ("RB萊比錫", ["RB Leipzig", "Leipzig"]),
    "schalke_04": ("史浩克04", ["Schalke 04", "FC Schalke 04", "Schalke"]),
    "st_pauli": ("聖保利", ["St Pauli", "FC St. Pauli", "St. Pauli"]),
    "stuttgart": ("史特加", ["Stuttgart", "VfB Stuttgart"]),
    "union_berlin": ("柏林聯", ["Union Berlin", "1. FC Union Berlin"]),
    "werder_bremen": ("雲達不萊梅", ["Werder Bremen", "Bremen"]),
    "wolfsburg": ("禾夫斯堡", ["Wolfsburg", "VfL Wolfsburg"]),

    # === 西甲 (LALIGA) ===
    "alaves": ("艾拉維斯", ["Alaves", "Alavés", "Deportivo Alavés"]),
    "almeria": ("艾美利亞", ["Almeria", "UD Almería"]),
    "ath_bilbao": ("畢爾包", ["Ath Bilbao", "Athletic Club", "Athletic Bilbao"]),
    "ath_madrid": ("馬德里體育會", ["Ath Madrid", "Atlético Madrid", "Atletico Madrid"]),
    "barcelona": ("巴塞隆拿", ["Barcelona", "FC Barcelona"]),
    "betis": ("貝迪斯", ["Betis", "Real Betis"]),
    "cadiz": ("卡迪斯", ["Cadiz", "Cádiz"]),
    "celta": ("切爾達", ["Celta", "Celta Vigo"]),
    "elche": ("艾爾切", ["Elche", "Elche CF"]),
    "espanol": ("愛斯賓奴", ["Espanol", "Espanyol", "RCD Espanyol"]),
    "getafe": ("基達菲", ["Getafe", "Getafe CF"]),
    "girona": ("基羅納", ["Girona", "Girona FC"]),
    "granada": ("格蘭納達", ["Granada", "Granada CF"]),
    "la_coruna": ("拉科魯尼亞", ["La Coruna", "Deportivo", "Deportivo La Coruña", "Deportivo La Coruna"]),
    "las_palmas": ("拉斯彭馬斯", ["Las Palmas", "UD Las Palmas"]),
    "leganes": ("雷加利斯", ["Leganes", "Leganés"]),
    "levante": ("利雲特", ["Levante", "Levante UD"]),
    "malaga": ("馬拉加", ["Malaga", "Málaga", "Málaga CF"]),
    "mallorca": ("馬略卡", ["Mallorca", "RCD Mallorca"]),
    "osasuna": ("奧沙辛拿", ["Osasuna", "CA Osasuna"]),
    "real_madrid": ("皇家馬德里", ["Real Madrid"]),
    "santander": ("桑坦德", ["Santander", "Racing Santander", "Racing de Santander"]),
    "sevilla": ("西維爾", ["Sevilla", "Sevilla FC"]),
    "sociedad": ("皇家蘇斯達", ["Sociedad", "Real Sociedad"]),
    "valencia": ("華倫西亞", ["Valencia", "Valencia CF"]),
    "valladolid": ("華拉度列", ["Valladolid", "Real Valladolid"]),
    "vallecano": ("華歷簡奴", ["Vallecano", "Rayo Vallecano"]),
    "villarreal": ("維拉利爾", ["Villarreal", "Villarreal CF"]),

    # === 意甲 (SERIEA) ===
    "atalanta": ("阿特蘭大", ["Atalanta"]),
    "bologna": ("博洛尼亞", ["Bologna"]),
    "cagliari": ("卡利亞里", ["Cagliari"]),
    "como": ("科木", ["Como", "Como 1907"]),
    "cremonese": ("克雷莫納", ["Cremonese"]),
    "empoli": ("安玻里", ["Empoli"]),
    "fiorentina": ("費倫天拿", ["Fiorentina"]),
    "frosinone": ("費辛隆尼", ["Frosinone"]),
    "genoa": ("熱拿亞", ["Genoa"]),
    "inter": ("國際米蘭", ["Inter", "Internazionale", "Inter Milan"]),
    "juventus": ("祖雲達斯", ["Juventus"]),
    "lazio": ("拉素", ["Lazio"]),
    "lecce": ("萊切", ["Lecce"]),
    "milan": ("AC米蘭", ["Milan", "AC Milan"]),
    "monza": ("蒙沙", ["Monza", "AC Monza"]),
    "napoli": ("拿玻里", ["Napoli"]),
    "parma": ("帕爾馬", ["Parma"]),
    "pisa": ("比薩", ["Pisa"]),
    "roma": ("羅馬", ["Roma", "AS Roma"]),
    "salernitana": ("沙蘭力坦拿", ["Salernitana"]),
    "sassuolo": ("薩斯索羅", ["Sassuolo"]),
    "torino": ("拖連奴", ["Torino"]),
    "udinese": ("烏甸尼斯", ["Udinese"]),
    "venezia": ("威尼斯", ["Venezia"]),
    "verona": ("維羅納", ["Verona", "Hellas Verona"]),

    # === 法甲 (LIGUE1) ===
    "angers": ("昂熱", ["Angers", "Angers SCO"]),
    "auxerre": ("歐塞爾", ["Auxerre", "AJ Auxerre"]),
    "brest": ("比斯特", ["Brest", "Stade Brestois"]),
    "clermont": ("克萊蒙特", ["Clermont", "Clermont Foot"]),
    "le_havre": ("勒哈弗爾", ["Le Havre", "Le Havre AC"]),
    "le_mans": ("勒芒", ["Le Mans", "Le Mans FC"]),
    "lens": ("朗斯", ["Lens", "RC Lens"]),
    "lille": ("里爾", ["Lille", "LOSC Lille"]),
    "lorient": ("羅連安特", ["Lorient", "FC Lorient"]),
    "lyon": ("里昂", ["Lyon", "Olympique Lyonnais"]),
    "marseille": ("馬賽", ["Marseille", "Olympique de Marseille"]),
    "metz": ("梅斯", ["Metz", "FC Metz"]),
    "monaco": ("摩納哥", ["Monaco", "AS Monaco"]),
    "montpellier": ("蒙彼利埃", ["Montpellier"]),
    "nantes": ("南特", ["Nantes", "FC Nantes"]),
    "nice": ("尼斯", ["Nice", "OGC Nice"]),
    "paris_fc": ("巴黎FC", ["Paris FC"]),
    "paris_sg": ("巴黎聖日耳門", ["Paris SG", "Paris Saint-Germain", "PSG"]),
    "reims": ("蘭斯", ["Reims", "Stade de Reims"]),
    "rennes": ("雷恩", ["Rennes", "Stade Rennais"]),
    "st_etienne": ("聖伊天", ["St Etienne", "Saint-Étienne", "AS Saint-Étienne"]),
    "strasbourg": ("斯特拉斯堡", ["Strasbourg", "RC Strasbourg"]),
    "toulouse": ("圖盧茲", ["Toulouse", "Toulouse FC"]),
    "troyes": ("特魯瓦", ["Troyes", "ESTAC Troyes"]),

    # === 歐洲主流／歐聯／英冠／意乙／全球常見跨源對齊 ===
    "goztepe": ("高士提比", ["Goztepe", "Goztep", "Göztepe", "Göztepe SK"]),
    "kasimpasa": ("卡森柏沙", ["Kasimpasa", "Kasımpaşa"]),
    "viborg": ("域堡", ["Viborg", "Viborg FF"]),
    "sonderjyske": ("桑德捷斯基", ["Sonderjyske", "SønderjyskE", "Sonderjyske Fodbold", "Sønderjyske Fodbold"]),
    "feyenoord": ("飛燕諾", ["Feyenoord", "Feyenoord Rotterdam"]),
    "sporting_cp": ("士砵亭", ["Sporting CP", "Sp Lisbon", "Sporting Lisbon", "Sporting"]),
    "club_brugge": ("布魯日", ["Club Brugge", "Club Brugge KV"]),
    "galatasaray": ("加拉塔沙雷", ["Galatasaray", "Galatasaray SK"]),
    "aek_athens": ("AEK雅典", ["AEK Athens", "AEK"]),
    "slavia_prague": ("布拉格斯拉維亞", ["Slavia Prague", "SK Slavia Prague", "Slavia Praha"]),
    "viking": ("維京", ["Viking", "Viking FK"]),
    "sabah_fk": ("沙巴", ["Sabah FK", "Sabah"]),
    "blackburn": ("布力般流浪", ["Blackburn", "Blackburn Rovers"]),
    "norwich": ("諾域治", ["Norwich", "Norwich City"]),
    "millwall": ("米禾爾", ["Millwall", "Millwall FC"]),
    "qpr": ("昆士柏流浪", ["QPR", "Queens Park Rangers"]),
    "swansea": ("史雲斯", ["Swansea", "Swansea City"]),
    "bolton": ("保頓", ["Bolton", "Bolton Wanderers"]),
    "west_brom": ("西布朗", ["West Brom", "West Bromwich Albion"]),
    "cardiff": ("卡迪夫城", ["Cardiff", "Cardiff City"]),
    "wrexham": ("域斯咸", ["Wrexham", "Wrexham AFC"]),
    "charlton": ("查爾頓", ["Charlton", "Charlton Athletic"]),
    "birmingham": ("伯明翰", ["Birmingham", "Birmingham City"]),
    "watford": ("屈福特", ["Watford", "Watford FC"]),
    "middlesbrough": ("米杜士堡", ["Middlesbrough", "Middlesbrough FC"]),
    "sampdoria": ("森多利亞", ["Sampdoria", "UC Sampdoria"]),
    "modena": ("摩德納", ["Modena", "Modena FC"]),
    "benevento": ("賓尼雲圖", ["Benevento", "Benevento Calcio"]),
    "padova": ("帕多瓦", ["Padova", "Calcio Padova"]),
    "carrarese": ("卡拉雷斯", ["Carrarese", "Carrarese Calcio"]),
    "vicenza": ("維琴察", ["Vicenza", "LR Vicenza"]),
    "mantova": ("曼托瓦", ["Mantova", "Mantova 1911"]),
    "ascoli": ("阿斯科利", ["Ascoli", "Ascoli Calcio"]),
    "juve_stabia": ("史達比亞", ["Juve Stabia", "SS Juve Stabia"]),
    "al_hilal": ("希拉爾", ["Al Hilal", "Al-Hilal", "Al Hilal SFC"]),
    "al_nassr": ("艾納斯", ["Al Nassr", "Al-Nassr", "Al Nassr FC"]),
    "al_ahli": ("吉達艾阿里", ["Al Ahli", "Al-Ahli", "Al Ahli Saudi"]),
    "al_gharafa": ("艾加拉法", ["Al Gharafa", "Al-Gharafa"]),
    "shabab_al_ahli": ("沙比阿爾阿里", ["Shabab Al Ahli", "Shabab Al-Ahli"]),
    "porto": ("波圖", ["Porto", "FC Porto"]),
    "lask": ("寧斯", ["LASK", "LASK Linz"]),
    "psv_eindhoven": ("PSV燕豪芬", ["PSV", "PSV Eindhoven"]),
    "bodo_glimt": ("波杜基林特", ["Bodo/Glimt", "Bodø/Glimt", "Bodo Glimt"]),
    "fenerbahce": ("費倫巴治", ["Fenerbahce", "Fenerbahçe", "Fenerbahce SK"]),
    "slovan_bratislava": ("施洛雲", ["Slovan Bratislava", "SK Slovan Bratislava"]),
    "shakhtar_donetsk": ("薩克達", ["Shakhtar", "Shakhtar Donetsk", "FC Shakhtar Donetsk"]),
    "derby": ("打比郡", ["Derby", "Derby County"]),
    "bristol_city": ("布里斯托城", ["Bristol City"]),
    "lincoln": ("林肯城", ["Lincoln", "Lincoln City"]),
    "stoke": ("史篤城", ["Stoke", "Stoke City"]),
    "preston": ("普雷斯頓", ["Preston", "Preston North End"]),
    "portsmouth": ("樸茨茅夫", ["Portsmouth"]),
    "palermo": ("巴勒莫", ["Palermo"]),
    "catanzaro": ("卡坦沙羅", ["Catanzaro"]),
    "cesena": ("切塞納", ["Cesena"]),
    "sudtirol": ("南蒂羅爾", ["Sudtirol", "Südtirol"]),
    "castellon": ("卡斯迪隆", ["Castellon", "Castellón", "CD Castellón"]),
    "andorra": ("FC安道爾", ["Andorra", "FC Andorra"]),
    "eibar": ("伊巴", ["Eibar", "SD Eibar"]),
    "tenerife": ("特內里費", ["Tenerife", "CD Tenerife"]),
    # === 日本聯賽／天皇盃跨源對齊 ===
    "machida_zelvia": ("町田澤維亞", ["Machida", "Machida Zelvia", "FC Machida Zelvia"]),
    "tokyo_verdy": ("東京綠茵", ["Verdy", "Tokyo Verdy", "Tokyo Verdy 1969"]),
    "kyoto_sanga": ("京都不死鳥", ["Kyoto", "Kyoto Sanga", "Kyoto Sanga FC"]),
    "sanfrecce_hiroshima": ("廣島三箭", ["Hiroshima", "Sanfrecce Hiroshima"]),
    "fagiano_okayama": ("岡山綠雉", ["Okayama", "Fagiano Okayama"]),
    "kashiwa_reysol": ("柏雷素爾", ["Kashiwa", "Kashiwa Reysol"]),
    "urawa_reds": ("浦和紅鑽", ["Urawa", "Urawa Reds", "Urawa Red Diamonds"]),
    "gamba_osaka": ("大阪飛腳", ["Gamba Osaka"]),
    "kashima_antlers": ("鹿島鹿角", ["Kashima", "Kashima Antlers"]),
    "cerezo_osaka": ("大阪櫻花", ["Cerezo Osaka"]),
    "vissel_kobe": ("神戶勝利船", ["Vissel Kobe", "Kobe"]),
    "shimizu_s_pulse": ("清水心跳", ["Shimizu", "Shimizu S-Pulse", "Shimizu S Pulse"]),
    "kawasaki_frontale": ("川崎前鋒", ["Kawasaki", "Kawasaki Frontale"]),
    "yokohama_f_marinos": ("橫濱水手", ["Yokohama F Marinos", "Yokohama F.Marinos", "Yokohama F. Marinos"]),
    "yokohama_fc": ("FC橫濱", ["Yokohama FC", "FC Yokohama"]),
    "fc_tokyo": ("FC東京", ["FC Tokyo"]),
    # === 歐霸／歐協聯／歐洲次級聯賽跨源對齊 ===
    "sint_truiden": ("聖圖爾登", ["Sint Truiden", "Sint-Truiden", "Sint Truidense", "St Truiden", "St. Truiden"]),
    "ajax": ("阿積士", ["Ajax", "AFC Ajax", "Ajax Amsterdam"]),
    "gent": ("真特", ["Gent", "AA Gent", "KAA Gent"]),
    "nec_nijmegen": ("奈梅亨", ["NEC", "NEC Nijmegen", "Nijmegen"]),
    "twente": ("川迪", ["Twente", "FC Twente"]),
    "olympiacos": ("奧林比亞高斯", ["Olympiacos", "Olympiakos"]),
    "salzburg": ("薩爾斯堡", ["Salzburg", "RB Salzburg", "FC Red Bull Salzburg"]),
    "sturm_graz": ("格拉茨", ["Sturm Graz", "SK Sturm Graz"]),
    "copenhagen": ("哥本哈根", ["Copenhagen", "FC Copenhagen", "F.C. København", "FC Kobenhavn", "f_c_k_benhavn"]),
    "lugano": ("盧加諾", ["Lugano", "FC Lugano"]),
    "midtjylland": ("米迪蘭特", ["Midtjylland", "FC Midtjylland"]),
    "nordsjaelland": ("洛斯查蘭特", ["Nordsjaelland", "FC Nordsjaelland", "FC Nordsjælland", "fc_nordsj_lland"]),
    "thun": ("杜安", ["Thun", "FC Thun"]),
    "agf_aarhus": ("阿侯斯", ["AGF", "AGF Aarhus", "Aarhus"]),
    "hearts": ("赫斯", ["Hearts", "Heart of Midlothian"]),
    "brann": ("白蘭恩", ["Brann", "SK Brann"]),
    "braga": ("布拉加", ["Braga", "SC Braga", "Sp Braga"]),
    "mjallby": ("米贊比", ["Mjallby", "Mjällby", "Mjallby AIF", "Mjällby AIF"]),
    "kups": ("古比斯", ["KuPS", "KuPS Kuopio"]),
    "cska_sofia": ("索菲亞中央陸軍", ["CSKA Sofia", "PFC CSKA Sofia"]),
    "kairat": ("卡拉特", ["Kairat", "Kairat Almaty"]),
    "universitatea_craiova": ("CS卡拉奧華大學", ["Universitatea Craiova", "CS Universitatea Craiova", "U Craiova"]),
    "hapoel_beer_sheva": ("比亞斯華夏普爾", ["Hapoel Beer Sheva", "Hapoel Be'er Sheva", "hapoel_be_er"]),
    "sheffield_wednesday": ("錫周三", ["Sheffield Wednesday", "Sheff Wednesday", "Sheffield Wed"]),
    "az_alkmaar": ("阿爾克馬爾", ["AZ", "AZ Alkmaar"]),
    "club_brugge": ("布魯日", ["Club Brugge", "Bruges", "Club Brugge KV", "Club Bruges"]),
    "estrela": ("艾馬多拉", ["Estrela", "Estrela Amadora", "Amadora", "CF Estrela", "Estrela da Amadora"]),
    "chiba": ("千葉市原", ["Chiba", "JEF United", "JEF United Chiba", "JEF United Ichihara-Chiba", "JEF Utd Chiba", "jef_united_ichihara_chiba"]),
    "wolfsberger_ac": ("禾夫斯貝加", ["Wolfsberger", "Wolfsberger AC", "RZ Pellets WAC", "WAC"]),
    "groningen": ("格羅寧根", ["Groningen", "FC Groningen"]),
    "guimaraes": ("甘馬雷斯", ["Guimaraes", "Vitoria Guimaraes", "Vitoria de Guimaraes", "Vitória SC", "Vitoria SC", "vitoria_de_guimaraes"]),
    "lask": ("寧斯", ["LASK", "LASK Linz"]),
    "austria_vienna": ("奧地利維也納", ["Austria Vienna", "Austria Wien", "FK Austria Wien", "FK Austria Vienna"]),
    "union_sg": ("聖基萊斯聯", ["Union SG", "Union Saint Gilloise", "Union Saint-Gilloise", "Union St Gilloise", "Union St.-Gilloise", "St Gilloise", "St. Gilloise"]),
    "sanfrecce_hiroshima": ("廣島三箭", ["Sanfrecce Hiroshima", "Hiroshima"]),
    "kashima_antlers": ("鹿島鹿角", ["Kashima Antlers", "Kashima"]),
    "kyoto_sanga": ("京都不死鳥", ["Kyoto Sanga", "Kyoto Sanga FC", "Kyoto"]),
    "avispa_fukuoka": ("福岡黃蜂", ["Avispa Fukuoka", "Fukuoka"]),
    "v_varen_nagasaki": ("長崎成功丸", ["V-Varen Nagasaki", "V Varen Nagasaki", "Nagasaki"]),
    "fagiano_okayama": ("岡山綠雉", ["Fagiano Okayama", "Okayama"]),
    "kashiwa_reysol": ("柏雷素爾", ["Kashiwa Reysol", "Kashiwa"]),
    "urawa_reds": ("浦和紅鑽", ["Urawa Reds", "Urawa Red Diamonds", "Urawa"]),
    "machida_zelvia": ("町田澤維亞", ["Machida Zelvia", "FC Machida Zelvia", "Machida"]),
    "gamba_osaka": ("大阪飛腳", ["Gamba Osaka"]),
    "cerezo_osaka": ("大阪櫻花", ["Cerezo Osaka"]),
    "tokyo_verdy": ("東京綠茵", ["Tokyo Verdy"]),
    "guadalajara": ("瓜達拉哈拉", ["Guadalajara", "CD Guadalajara", "Chivas", "Guadalajara Chivas", "Chivas Guadalajara"]),
}


def _strip_accents_and_punct(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    no_acc = "".join(ch for ch in norm if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", no_acc.lower()).strip()
    return cleaned


_ALIAS_MAP: dict[str, str] = {}
_ZH_NAME_MAP: dict[str, str] = {}

for _canon, (_zh, _aliases) in TEAM_REGISTRY.items():
    _ZH_NAME_MAP[_canon] = _zh
    _ALIAS_MAP[_strip_accents_and_punct(_canon)] = _canon
    _ALIAS_MAP[_strip_accents_and_punct(_zh)] = _canon
    for _al in _aliases:
        _ALIAS_MAP[_strip_accents_and_punct(_al)] = _canon


def canonical_team_id(name: str) -> str:
    """將 football-data、ESPN 或中文隊名轉為統一標準 ID。"""
    key = _strip_accents_and_punct(name)
    if key in _ALIAS_MAP:
        return _ALIAS_MAP[key]
    # 回退：標準化為 snake_case，確保未知升班馬亦能穩定對齊
    return re.sub(r"\s+", "_", key) or "unknown_team"


def team_display_zh(team_id_or_name: str) -> str:
    """回傳球隊之香港粵語標準顯示名稱。"""
    cid = canonical_team_id(team_id_or_name)
    if cid in _ZH_NAME_MAP:
        return _ZH_NAME_MAP[cid]
    return team_id_or_name
