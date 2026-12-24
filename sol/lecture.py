# -*- coding: utf-8 -*-
"""La lecture d'un essai AVANT l'analyseur de l'écran : quelle colonne est quoi, et dans quelle unité elle est écrite.

Ce fichier n'est PAS une copie de l'écran Streamlit (sol/base.py, sol/theorie.py, sol/imports.py et sol/rigidite.py le
sont, et ne se modifient pas) : il porte ce que le SITE ajoute, après le second audit du 23/12/2026
(docs/sol/RIGIDITE_SOL_MOTEUR.md § 13).

L'analyseur (sol/imports.py) prend toujours la profondeur en m, qc en MPa, fs en kPa (en MPa dans un GEF) et Rf en %.
L'unité écrite entre parenthèses y est effacée, celle de #COLUMNINFO lue puis oubliée : un essai en kg/cm² rendait un k dix
fois trop grand, sans un mot. Et une colonne y est reconnue au DÉBUT de son titre, dans l'ordre d'une table : le rapport de
frottement (« Friction ratio (%) », « Wrijvingsgetal (%) ») passait pour le frottement fs, l'effort total (« Qt (kN) »)
écrit avant qc pour qc.

Ici, l'essai est RÉÉCRIT aux colonnes et aux unités de l'analyseur, qui le lit ensuite comme avant :

  1. ``titre`` : l'en-tête d'une colonne se lit MOT PAR MOT. Un mot est un NOM (_NOMS, en français, anglais, néerlandais et
     allemand : ce qui se lit — profondeur, pointe, frottement… — et ce qui ne se lit jamais — u2, température, inclinaison,
     numéro…), une UNITÉ connue, ou un mot sans valeur (« moyen », un type de cône). Un mot qui a la FORME d'une unité et que
     ce module ne connaît pas est refusé avec son nom : la supposer rendait un k plausible et faux. Aucune unité écrite : elle
     est supposée, et l'aperçu le dit.
  2. ``colonnes`` : la colonne de chaque grandeur, à son titre ; l'unité tranche : une colonne en % n'est jamais fs, une colonne
     en kN n'est jamais qc, « Qt » sans unité non plus.
  3. ``preparer`` (tableau collé, CSV, TXT, tableau d'un laboratoire) et ``preparer_gef`` : le texte réécrit, et ce qu'il faut
     en DIRE — les unités converties ou supposées, fs tiré de Rf, une colonne au titre inconnu prise à sa place.
  4. ``plausible`` : les bornes physiques d'un essai au cône, pour l'unité que rien n'écrit.

Bibliothèque standard seule.
"""
import csv
import io
import re
import unicodedata

from . import imports as SI
from . import qc_seul as Q

# ------------------------------------------------------------------ 1. un en-tête, mot par mot : les unités
PRESSIONS = {"mpa": ("MPa", 1.0), "mn/m2": ("MN/m²", 1.0), "n/mm2": ("N/mm²", 1.0), "kpa": ("kPa", 1.0e-3), "kn/m2": ("kN/m²", 1.0e-3),
             "bar": ("bar", 0.1), "dan/cm2": ("daN/cm²", 0.1), "kg/cm2": ("kg/cm²", 0.0980665), "t/m2": ("t/m²", 0.00980665)}      # en MPa
LONGUEURS = {"m": ("m", 1.0), "cm": ("cm", 0.01), "mm": ("mm", 0.001)}                                                     # en m
EFFORTS = ("kn", "mn", "n", "dan", "kg", "t")
SYNONYMES = {**dict.fromkeys(("metre", "metres", "meter", "meters", "mtre", "mtres"), "m"), "bars": "bar",
             **{f"{a}m{b}": f"{u}m" for a, u in (("centi", "c"), ("milli", "m")) for b in ("etre", "etres", "eter", "eters", "tre", "tres")}, **dict.fromkeys(("megapascal", "megapascals"), "mpa"),
             **dict.fromkeys(("kilopascal", "kilopascals"), "kpa"), **dict.fromkeys(("pct", "percent", "pourcent", "procent", "prozent"), "%")}
_FORCE, _LONG = r"(?:kn|mn|dan|dn|hn|n|kgf|kg|kp|tonnes?|tonf|tons?|tf|t|gf|g|lbf|lbs?|kips?)", r"(?:mm|cm|dm|m|inch|in|ft)"
# des unités que ce module ne convertit pas : refusées partout, jamais supposées ; de même tout mot de la FORME « lb/ft² », « cm² »
AUTRES = frozenset("pa hpa gpa dapa mbar dbar hbar kbar millibar decibar kilobar pascal pascals hectopascal psi ksi psf ksf tsf atm ata torr mmhg mce mws mv "
                   "mh2o cmh2o mmh2o ft feet foot pieds inch inches pouces".split())
FORME = re.compile(rf"[a-zµ°%]{{1,6}}/[a-zµ]{{1,6}}\d?|{_LONG}[23]")
# … et, entre parenthèses ou dans une ligne d'unités, tout mot de quatre lettres au plus, sauf un nom et ceux-ci, qui n'ont pas de valeur
SANS_VALEUR = re.compile(r"moy|avg|mean|med|gem|mitt|max|min|net|nett|brut|raw|corr?|korr|gec|mes|meas|filt|cpt\w?|type|unit|en|in|par|per|pro|de|du|des|la|le|au|a|"
                         r"to|of|the|and|et|ou|or|van|von|der|den|ca|est|ref|non|sans|na|nvt|so|[a-z]{1,4}\d+[a-z]?")
PAS_UNE_PRESSION = re.compile(r"-|°.?|deg|grad|c|k|m?v|ma|s|sec|min|h|\w+/(?:s|min|h|\w+3)")       # une température, une tension, un temps, un poids volumique…
_NOMBRE = re.compile(r"[x×*]?\d[\d.,x×*^e⁰¹²³⁴⁵⁶⁷⁸⁹-]*")

# ------------------------------------------------------------------ … et les noms
# (grandeur, rang, motif cherché dans les mots du titre) ; le PREMIER motif trouvé nomme la colonne ; le rang départage deux colonnes
# du même nom. "" : une grandeur que ce module ne lit jamais ; « cote », « n° » : de même, faute de mieux (``_a_leur_place``)
_FROTT, _POINTE = r"(?:frott\w*|frict\w*|\w*wrijving\w*|\w*reibung\w*|kleef\w*)", r"(?:\w*pointe|cones?|cne|conus\w*|konus\w*|kegel\w*|tip|spits\w*|spitze\w*)"
_RATIO = r"(?:ratio|rapport|verhouding|verhaltnis|getal)"
_NOMS = [(g, rang, re.compile(rf"(?<![\w°])(?:{motif})(?![\w°])")) for g, rang, motif in (
    ("", 0, r"u\d|pore\w*|poren\w*|pori\w*|interstit\w*|\w*water\w*|\w*wasser\w*|eau|piezo\w*|hydro\w*|temp|\w*temp\w*rat\w*|\w*inclin\w*|\w*helling\w*|\w*neigung\w*|"
            r"tilt|\w*hoek|\w*winkel|angle|area|aire|\w*oppervlak\w*|vitesse|vit|speed|velocity|rate|\w*snelheid|\w*geschwindigkeit|time|temps|tijd|zeit|heure|date|datum|"
            r"zone|type|sbt\w*|ic|bq|q[ct]1?n\w*|qn\w*|sigma\w*|σ\w*|gamma\w*|γ\w*|nkt|su|cu|qst|rt|^[uitvn]$"),
    ("z", 0, r"prof|profond\w*|profund\w*|depth|\w*diepte|\w*tiefe"),
    ("rf", 0, rf"rf|fs? q[ct]|wrijvingsgetal|wrijvingsverh\w*|\w*reibungsverh\w*|reibungszahl|kleefgetal|{_FROTT}.*{_RATIO}|{_RATIO}.*{_FROTT}"),
    ("fs", 0, r"fs"),
    ("fs", 1, rf"{_FROTT}|sleeve|manchon|lateral\w*|flocal"),
    ("qc", 0, r"qc\w*"),
    ("qt", 2, r"qt"),
    ("qc", 1, rf"{_POINTE}|rp|ckd|\w*sondeerweerstand|puntweerstand|penetration resist\w*|\w*eindringwiderstand|indringings?weerstand"),
    ("cote", 0, r"cote|taw|dng|ngf|nap|nhn|niveau|level|hoogte|elevation|altitude|hohe|hoehe|hhe|peil"),
    ("z", 1, r"z"),
    ("z", 2, r"\w*lengte|\w+laenge|\w+lange|longueur|length|penetration|^d$"),
    ("n°", 0, r"n°|no|nr|num\w*|number|index|ligne|rij|zeile|row|mesure|meting|messung|point"))]
_CORRIGE, _TOTAL = re.compile(r"(?:ge)?[ck]orr\w*"), re.compile(r"tot\w*|gesamt\w*|efforts?|forces?|\w*kracht\w*|\w*kraft\w*")
NATURES = {"z": "longueur", "qc": "pression", "fs": "pression", "rf": "rapport"}
BASES = {"z": "m", "qc": "MPa", "fs": "kPa", "rf": "%"}                                # ce que l'analyseur lit
FACTEURS = {"z": 1.0, "qc": 1.0, "fs": 1.0e-3, "rf": 1.0}                              # … dans les unités de PRESSIONS et de LONGUEURS
ATTENDUES = {"z": "m, cm ou mm", "qc": "MPa, MN/m², N/mm², kPa, bar, kg/cm² ou t/m²", "fs": "kPa, MPa, bar, kg/cm² ou t/m²", "rf": "%"}
QC_MAX = 60.0          # MPa : un cône ne mesure pas la moitié d'un essai au-dessus (le refus vient avant)
EXEMPLE = "ex. «\u00a0Profondeur (m) ; qc (MPa) ; fs (kPa)\u00a0»"


def _plat(mot) -> str:
    """Un mot en minuscules, sans accent, « cm² » écrit « cm2 ». Un fichier de Windows relu en UTF-8 perd ses accents et ses
    exposants : « kg/cm\ufffd » → « kg/cm2 », « N\ufffd » → « n° », « c\ufffdne » → « cne »."""
    t = "".join(c for c in unicodedata.normalize("NFKD", str(mot)).lower() if not unicodedata.combining(c))
    t = re.sub(r"(?<=m)\ufffd(?![a-z])", "2", re.sub(r"^n\ufffd", "n°", t))
    return t.replace("\ufffd", "").replace("\u2212", "-").replace("^", "")


def _connue(mot):
    """(nature, libellé, facteur) de l'unité qu'est ce mot — « Kg/cm² », « kgf/cm^2 », « kg/cm2 » sont la même —, ou None."""
    u = SYNONYMES.get(_plat(mot), _plat(mot))
    u = re.sub(r"^(?:kgf|kp)(?=/|$)", "kg", re.sub(r"^(?:tonnes?|tonf|tons?|tf)(?=/|$)", "t", u))
    if u in PRESSIONS:
        return ("pression",) + PRESSIONS[u]
    if u in LONGUEURS:
        return ("longueur",) + LONGUEURS[u]
    return ("effort", u, None) if u in EFFORTS else ("rapport", "%", 1.0) if u == "%" else None


def _nature(u):
    return u[0] if u else None


def _mots(texte, seule: bool = False) -> list:
    """[(mot, entre parenthèses ?)] d'un en-tête. Une unité composée n'y fait qu'un mot, comme on l'ait écrite (« kg / cm² », « kN·m⁻² »,
    « kg par cm² ») ; un nom et son unité collés, un nombre et son unité en font deux (« qckPa », « 100kPa ») ; partout ailleurs la
    barre sépare deux mots (« m/TN », « qc/MPa »). ``seule`` : la case d'une ligne d'unités, lue comme une parenthèse."""
    t = re.sub(r"(?i)\bn/a\b", " ", re.sub(r"\s", " ", str(texte)))
    t = re.sub(rf"(?i)(?<![a-z])(qc|qt|fs|rf)(?=(?:[mk]?pa|bars?|%|psi|tsf|kn|mn)(?![a-z])|{_FORCE} ?/)", r"\1 ", t)
    t = re.sub(rf"(?i)(?<![a-z])({_FORCE})(?: ?[.·⋅] ?| )({_LONG}) ?\^? ?(?:[-−] ?2|⁻²)", "\\1\0\\2²", t)
    t = re.sub(rf"(?i)(?<![a-z])({_FORCE})(?: ?/ ?| par | per | pro )(?:sq\.? ?)?({_LONG})(?: ?\^ ?|)([23²³\ufffd]?)(?![a-z])",
               lambda m: f"{m[1]}\0{m[2]}" + ("²" if "sq" in m[0].lower() else m[3]), t)
    t = re.sub(r"(?i)(?<![a-z\d.,^])(\d[\d.,]*)(?=[a-zµ°%])", r"\1 ", t)
    out, dedans = [], seule
    for bout in re.split(r"([()\[\]{}<>])", t):
        if bout and bout in "()[]{}<>":
            dedans = seule or bout in "([{<"
        else:
            out += [(m.strip(".").replace("\0", "/") or m, dedans) for m in re.split(r"[ _;:=|/'’\"]+|,(?!\d)|(?<!\d),", bout) if m.strip(".") or m == "."]
    return out


def _unite(mots: list, g=None):
    """L'unité écrite dans ces mots, pour une colonne de la grandeur ``g`` : (nature, libellé, facteur) ; ("inconnue", ce qui est
    écrit, None) si ce module ne la connaît pas, s'il y en a deux, ou si un nombre la multiplie (« 10^5 Pa ») ; None si aucune n'est
    écrite. Une lettre seule n'en est une qu'entre parenthèses (« fs n »), sauf « m » pour une profondeur ; « M2 » est un type de
    cône, « 10 cm² » sa section."""
    lues, formes, courts = {}, [], []
    for i, (mot, dedans) in enumerate(mots):
        p, u = _plat(mot), _connue(mot)
        voisins = [mots[k][0] for k in (i - 1, i + 1) if 0 <= k < len(mots) and mots[k][1] == dedans]
        fois = any((_NOMBRE.fullmatch(v) and v != "1") or v in ("x", "×", "*") for v in voisins)
        if g == "z":                                                                # (« m sous TN », « m-mv » : une longueur, le reste sans valeur)
            u = _connue("m") if p.startswith("m-") else u if _nature(u) == "longueur" else None
            if u is None:
                formes += [mot] if p in AUTRES or p in ("dm", "km") or [_plat(m) for m, d in mots if d] == ["in"] == [p] else []
                continue
        elif u is None and re.fullmatch(rf"{_LONG}[23]", p) and (fois or mot == "M2"):
            continue
        if u and (dedans or len(p) > 1 or p == "%" or g == "z"):
            if fois and _nature(u) != "longueur":
                return ("inconnue", _multiple(mots, i), None)
            lues[u[1]] = (u, mot)
        elif u is None and (p in AUTRES or FORME.fullmatch(p) or (p == "-" and [m for m, d in mots if d] == ["-"])):
            formes.append(_multiple(mots, i) if fois else mot)
        elif u is None and dedans and re.fullmatch(r"[^\W\d]{1,4}|°.?", p) and not SANS_VALEUR.fullmatch(p) and not _TOTAL.fullmatch(p) and (len(p) == 1 or not _nom(p)):
            courts.append(mot)
    if len(lues) > 1 or (lues and formes):
        return ("inconnue", " et ".join([m for _u, m in lues.values()] + formes)[:30], None)
    return next((u for u, _m in lues.values()), None) or (("inconnue", (formes + courts)[0][:20], None) if formes or courts else None)


def _multiple(mots: list, i: int) -> str:
    """L'unité de rang ``i`` telle qu'elle est écrite, avec les nombres qui la multiplient : « 10^5 Pa », « MPa x 1000 »."""
    a = b = i
    nombre = lambda k: 0 <= k < len(mots) and mots[k][1] == mots[i][1] and (mots[k][0] in ("x", "×", "*") or _NOMBRE.fullmatch(mots[k][0]))      # noqa: E731
    while nombre(a - 1):
        a -= 1
    while nombre(b + 1):
        b += 1
    return " ".join(m for m, _d in mots[a:b + 1])[:20]


def _nom(mots: str):
    """(grandeur, rang) du premier motif trouvé dans ces mots plats, ou None."""
    return next(((g, rang) for g, rang, motif in _NOMS if motif.search(mots)), None)


def titre(texte) -> dict:
    """Un en-tête de colonne : ``g`` sa grandeur (_NOMS ; None : aucun nom connu), ``rang``, ``u`` son unité, ``total`` (un effort, un
    total : jamais lu, sauf écrit en pression), ``texte``. Les mots entre parenthèses ne nomment la colonne qu'à défaut des autres
    (« Rf (fs/qc) », « Pression (u2) ») ; sans mot connu, le début du titre, comme l'analyseur (« Zcorr »)."""
    mots, brut = _mots(texte), str(texte).strip()
    plats = [[_plat(m) for m, d in mots if d == dedans and not (_connue(m) and len(mots) > 1) and _plat(m) not in ("en", "in")] for dedans in (False, True)]
    lu = _nom(" ".join(plats[0])) or _nom(" ".join(plats[1]))
    if lu is None:
        lu = next(((g, 9) for g, cles in SI._ENTETES.items() if _plat(brut).startswith(tuple(map(_plat, cles)))), (None, 9))
    u = _unite(mots, lu[0])
    if _nature(u) == "pression" and lu[0] in ("n°", "cote"):                          # (« Résistance au point (MPa) »)
        lu = (None, 9)
    tous = plats[0] + plats[1]
    return {"g": lu[0], "rang": lu[1] + any(map(_CORRIGE.fullmatch, tous)), "u": u, "total": any(map(_TOTAL.fullmatch, tous)), "texte": brut}


# ------------------------------------------------------------------ 2. les colonnes
def _nombres(ligne) -> int:
    return sum(Q._nombre(c) is not None for c in ligne)


def _ligne_unites(ligne: list):
    """{colonne : unité} si chaque case de cette ligne est une unité (elle COMMENCE par elle : « m sous TN », « en MPa »), ou vide
    (« — », « ? ») ; sinon None."""
    out = {}
    for j, case in enumerate(ligne):
        if re.search(r"\w|%|°", case):
            mots = _mots(case, True)
            tete = [m for m in mots if not SANS_VALEUR.fullmatch(_plat(m[0])) and not _NOMBRE.fullmatch(m[0])][:1]
            nom = _nom(" ".join(_plat(m) for m, _d in mots if not _connue(m)))
            out[j] = _unite(mots)
            if out[j] is None or not tete or _unite(tete) is None or (nom and nom[0] not in ("", "cote")):
                return None
    return out or None


def _accorder(du_titre, de_la_ligne):
    """L'unité d'une colonne : celle de son titre, à défaut celle de la ligne d'unités ; deux unités différentes sont refusées."""
    if du_titre is None or (_nature(du_titre) == "inconnue" and _nature(de_la_ligne) not in (None, "inconnue")):
        return de_la_ligne
    deux = de_la_ligne and "inconnue" not in (du_titre[0], de_la_ligne[0]) and du_titre[1] != de_la_ligne[1]
    return ("inconnue", f"{du_titre[1]} et {de_la_ligne[1]}", None) if deux else du_titre


def _entete(ls: list, i, largeur: int):
    """(titres, rang de la première mesure) de la ligne de titres ``i`` (-1 : aucune). Les lignes de texte qui la suivent la
    complètent : la suite des titres, ou leurs unités ; une ligne d'unités peut aussi la précéder."""
    textes = [ls[i][j] if 0 <= i and j < len(ls[i]) else "" for j in range(largeur)]
    unites, d = (_ligne_unites(ls[i - 1]) or {}) if i > 0 else {}, i + 1
    while d < len(ls) and not _nombres(ls[d]):
        us = _ligne_unites(ls[d])
        if us:
            unites = us
        elif i >= 0 and d <= i + 2:
            textes = [f"{t} {ls[d][j]}" if j < len(ls[d]) else t for j, t in enumerate(textes)]
        d += 1
    titres = [titre(t) for t in textes]
    return [dict(t, u=_accorder(t["u"], unites.get(j))) for j, t in enumerate(titres)], d


def colonnes(titres: list, cote=None, libre: bool = True):
    """({grandeur : (colonne, unité)}, [pourquoi une colonne n'est pas qc]) des titres reconnus. L'unité tranche entre fs et Rf ; une
    colonne d'une autre nature (un effort en kN, un total) est écartée, « Qt » sans unité aussi. ``cote`` : la colonne des cotes
    d'un laboratoire ; dans un FICHIER (``libre`` faux), son « D » n'est pas lu ici : l'écran le reprend comme un tableau collé."""
    choix, ecartes = {}, []
    for j, t in enumerate(titres):
        g, u = {"qt": "qc"}.get(t["g"], t["g"]), t["u"]
        if g not in NATURES or j == cote or (cote is not None and not libre and t["rang"] == 2 and re.match(r"d\b", _plat(t["texte"]))):
            continue
        h = {"pression": "fs", "rapport": "rf"}.get(_nature(u), g) if g in ("fs", "rf") else g
        if _nature(u) not in (None, "inconnue", NATURES[h]) or (u is None and (t["g"] == "qt" or (h != "z" and t["total"]))):
            if g == "qc":
                ecartes.append(f"«\u00a0{t['texte'][:40]}\u00a0» " + ("n'est pas une pression" if u else "sans unité peut être un effort"))
            continue
        cle = (_nature(u) == "inconnue", h != g, t["rang"], j)
        if h not in choix or cle < choix[h][0]:
            choix[h] = (cle, j, u)
    return {g: (j, u) for g, (_cle, j, u) in choix.items()}, ecartes


def _croit(lignes: list, j: int, pas: bool = False) -> bool:
    """La colonne ``j`` est-elle une profondeur ? Au moins cinq nombres, jamais décroissants ; ``pas`` : d'un pas constant."""
    z = [abs(v) for v in (Q._nombre(l[j]) for l in lignes if j < len(l)) if v is not None]
    e = [b - a for a, b in zip(z, z[1:])]
    return len(z) >= 5 and min(e) >= 0 and sum(x > 0 for x in e) >= 0.9 * len(e) and not (pas and max(e) - min(e) > 1e-6)


def _a_leur_place(titres: list, cols: dict, lignes: list, cote) -> list:
    """Complète ``cols`` quand la profondeur ou qc n'a pas de titre connu (un tableau COLLÉ) : les colonnes au titre inconnu, dans
    l'ordre de l'écran — profondeur, qc, fs. La profondeur est la première qui croît, d'abord parmi celles écrites en m, cm ou mm ;
    qc et fs, les suivantes écrites en pression ou sans unité. Rend [(grandeur, titre)] ; ValueError si la profondeur manque, ou
    si la première ne fait que numéroter les lignes d'un tableau où une autre croît aussi."""
    libres = [j for j, t in enumerate(titres) if j != cote and t["g"] in (None, "cote") and (not t["total"] or _nature(t["u"]) == "pression") and _nombres([l[j] for l in lignes if j < len(l)]) >= 5]
    places = []
    if "z" not in cols:
        zs = sorted((_nature(titres[j]["u"]) != "longueur", titres[j]["g"] == "cote", j) for j in libres if _nature(titres[j]["u"]) in (None, "longueur")
                    and _croit(lignes, j) and j < cols.get("qc", (len(titres),))[0])
        if not zs:
            raise ValueError(f"pas de colonne de profondeur ({EXEMPLE})")
        z = zs[0][2]
        if titres[z]["u"] is None and _numero(lignes, z) and any(_croit(lignes, j, True) for j in libres if j > z):
            raise ValueError(f"deux colonnes peuvent être la profondeur : écrire leurs titres ({EXEMPLE})")
        cols["z"] = (z, titres[z]["u"])
        places.append(("z", titres[z]["texte"]))
    for g in ("qc", "fs"):
        j = next((j for j in libres if titres[j]["g"] is None and j not in [c for c, _u in cols.values()] and (g == "qc" or j > cols["qc"][0])
                  and (_nature(titres[j]["u"]) in (None, "pression") or (_nature(titres[j]["u"]) == "inconnue" and not PAS_UNE_PRESSION.fullmatch(_plat(titres[j]["u"][1]))))), None)
        if g not in cols and j is not None and "rf" not in cols:
            cols[g] = (j, titres[j]["u"])
            places.append((g, titres[j]["texte"]))
        elif "qc" not in cols:
            break
    return places


def _numero(lignes: list, j: int) -> bool:
    """La colonne ``j`` ne fait-elle que compter les lignes (1, 2, 3…) ?"""
    v = [Q._nombre(l[j]) for l in lignes if j < len(l)]
    v = [x for x in v if x is not None]
    return len(v) >= 5 and all(b - a == 1.0 for a, b in zip(v, v[1:]))


def _verifier(cols: dict) -> dict:
    """Les colonnes retenues : une unité inconnue est REFUSÉE avec son nom — sauf celle de fs ou de Rf quand l'autre suffit."""
    out = dict(cols)
    for g, autre in (("fs", "rf"), ("rf", "fs")):
        if g in out and autre in out and _nature(out[g][1]) == "inconnue" and _nature(out[autre][1]) != "inconnue":
            del out[g]
    for g, (_j, u) in out.items():
        if _nature(u) == "inconnue":
            raise ValueError(f"unité de {({'z': 'la profondeur', 'rf': 'Rf'}).get(g, g)} non reconnue : «\u00a0{u[1]}\u00a0» (attendu : {ATTENDUES[g]})")
    return out


# ------------------------------------------------------------------ 3. le tableau, le fichier GEF
def _debut(ls: list) -> int:
    """Le rang de la première mesure : la première de cinq lignes de suite à deux nombres au moins ; à défaut, la première telle ligne."""
    n = [_nombres(l) >= 2 for l in ls]
    return next((i for i in range(len(n)) if all(n[i:i + 5]) and len(n) >= i + 5), n.index(True) if True in n else len(n))


def _virgule_separe(ls: list) -> bool:
    """La virgule sépare-t-elle des COLONNES, ou des décimales ? Des colonnes si un nombre y porte un point (ou sa virgule entre
    guillemets). Sinon tous sont entiers : c'est douteux si une case en porte deux (des colonnes séparées par des espaces), si l'un
    commence par un zéro (« 02 »), si une ligne en a plus que de titres, ou si le premier ne croît pas."""
    d = _debut(ls)
    corps, nombres = ls[d:], [c.strip() for l in ls[d:] for c in l if Q._nombre(c) is not None]
    if any(re.search(r"[.,]", c) for c in nombres):
        return True
    titres = max((sum(bool(c.strip()) for c in l) for l in ls[:d]), default=0)
    return not (any(re.search(r"\d\s+[-+]?\d", c) for l in corps for c in l) or any(re.match(r"[-+]?0\d", c) for c in nombres) or not _croit(corps, 0)
                or (titres > 1 and max(map(_nombres, corps), default=0) > titres))


def _grilles(texte: str) -> list:
    """Les découpages du texte en colonnes (au moins deux), dans l'ordre des séparateurs de l'analyseur. ValueError si une virgule
    douteuse est seule à en donner un : l'analyseur lisait « 0,2,2,02 » z = 0, qc = 2."""
    lus = [(sep, [l for l in csv.reader(io.StringIO(texte), delimiter=sep) if any(c.strip() for c in l)]) for sep in (";", "\t", ",", "|")]
    lus = [(sep, ls) for sep, ls in lus if max(map(len, ls), default=0) >= 2]
    surs = [ls for sep, ls in lus if sep != "," or _virgule_separe(ls)]
    if len(surs) < len(lus) and not any(_nombres(l) >= 2 for ls in surs for l in ls):
        raise ValueError("colonnes non séparées : les séparer par des points-virgules ou des tabulations")
    return surs


def _lire_tableau(grilles: list, cote, libre: bool):
    """(lignes, rang de la première mesure, colonnes, [(grandeur, titre) prise à sa place]) ; None s'il n'y a ni titre ni unité.
    D'abord le découpage et la ligne de titres qui nomment la profondeur ET qc, avec le plus de grandeurs. Sinon, dans un tableau
    collé, la ligne au-dessus des mesures qui a le plus de noms connus (ou une ligne d'unités seule), complétée à sa place."""
    mieux, ecartes = None, []
    for ls in grilles:
        for i in range(min(max(15, _debut(ls)), len(ls))):
            titres, d = _entete(ls, i, max(map(len, ls)))
            cols, non = colonnes(titres, cote, libre)
            if {"z", "qc"} <= set(cols):
                if mieux is None or len(cols) > len(mieux[2]):
                    mieux = (ls, d, cols, [])
                break
            ecartes += non if "z" in cols else []
    if mieux:
        return mieux
    if libre and grilles:
        ls = max(grilles, key=lambda g: sum(_nombres(l) >= 2 for l in g))
        d = _debut(ls)
        rangs = {i: sum(titre(c)["g"] is not None for c in ls[i]) for i in range(d) if not _nombres(ls[i]) and sum(bool(c.strip()) for c in ls[i]) >= 2 and not _ligne_unites(ls[i])}
        unites = [i for i in range(d) if _ligne_unites(ls[i])]
        if not rangs and not unites:
            if _numero(ls[d:], 0) and _croit(ls[d:], 1, True) and max(map(_nombres, ls[d:]), default=0) > 2:
                raise ValueError(f"deux colonnes peuvent être la profondeur : écrire leurs titres ({EXEMPLE})")
            return None
        i = max(rangs, key=lambda k: (rangs[k], k)) if rangs else unites[0] - 1
        titres, _d = _entete(ls, i, max(map(len, ls))) if rangs else ([dict(titre(""), u=_ligne_unites(ls[i + 1]).get(j)) for j in range(max(map(len, ls)))], d)
        cols, non = colonnes(titres, cote, libre)
        places = _a_leur_place(titres, cols, ls[d:], cote)
        if "qc" in cols:
            return ls, d, cols, places
        ecartes = non
    # (dans un fichier, l'analyseur reconnaîtrait au DÉBUT de leur titre des colonnes que la lecture vient d'écarter)
    if libre and grilles or ecartes or any({"z", "qc"} <= set(SI._devine_colonnes(l)) for ls in grilles for l in ls[:15]):
        raise ValueError(f"pas de colonne de résistance de pointe qc ({ATTENDUES['qc']})" + (f" : {ecartes[0]}" if ecartes else ""))
    return None


def _case(ligne: list, j: int, facteur: float) -> str:
    """Une case du tableau réécrit : le nombre, converti ; un texte tel quel (l'analyseur compte sa ligne comme ignorée)."""
    brut = ligne[j] if j < len(ligne) else ""
    v = Q._nombre(brut)
    if v is None:
        return re.sub(r'[;\r\n"]+', " ", brut).strip()
    return repr(v) if facteur == 1.0 else f"{v * facteur:.10g}"


RIEN = {"converties": [], "supposees": [], "rf": False, "places": []}


def _dires(cols: dict, gef: bool = False, places=()) -> dict:
    """Ce que l'aperçu doit dire de la lecture : ``converties`` [(grandeur, unité écrite, unité lue)], ``supposees`` [(grandeur,
    unité)] — rien n'est écrit —, ``rf`` : fs est tiré de Rf, ``places`` [(grandeur, titre)] : une colonne au titre inconnu, prise à
    sa place. Un GEF donne fs en MPa (sa norme) ou en kPa : rien à dire."""
    out = {"converties": [], "supposees": [], "rf": "rf" in cols and "fs" not in cols, "places": [(g, t) for g, t in places if t]}
    for g in ("z", "qc", "fs", "rf"):
        if g not in cols or (g == "rf" and "fs" in cols):
            continue
        u = cols[g][1]
        if u is None:
            out["supposees"] += [(g, "MPa" if gef and g == "fs" else BASES[g])] if g != "z" else []
        elif u[2] != FACTEURS[g] and not (gef and g == "fs" and u[2] == 1.0):
            out["converties"].append((g, u[1], BASES[g]))
    return out


def preparer(texte: str, libre: bool = True) -> dict:
    """Un tableau (collé, CSV, TXT) réécrit « Profondeur (m) ; qc (MPa) ; fs (kPa) ; Rf (%) » pour l'analyseur de l'écran.
    ``libre`` : un tableau COLLÉ, où l'écran lit aussi des colonnes sans titre, dans leur ordre ; sinon un FICHIER, que
    l'analyseur refuse sans titres de profondeur et de qc.

    Rend ``texte``, ``reconnu`` et ``surface`` (le tableau d'un laboratoire et la cote de son terrain :
    qc_seul.preparer_colle), et ce que l'aperçu doit dire (``_dires``). ValueError : une unité inconnue, pas de colonne de qc
    (« Qt (kN) » est un effort), un séparateur douteux."""
    texte = re.sub(r"\r\n?", "\n", texte)                                # (un « \r » seul, d'un vieux Mac, faisait tomber le lecteur CSV)
    lab = Q.preparer_colle(texte)
    lu = _lire_tableau(_grilles(texte), lab.get("cote"), libre)
    if lu is None:                                                       # ni titre ni unité : l'analyseur lit seul
        return dict(lab, **dict(RIEN, supposees=[("qc", "MPa"), ("fs", "kPa")]))
    lignes, debut, cols, places = lu[0], lu[1], _verifier(lu[2]), lu[3]
    facteurs = {g: u[2] / FACTEURS[g] if u else 1.0 for g, (_j, u) in cols.items()}
    if libre and lab["reconnu"] and set(cols) == {"z", "qc"} and (cols["z"][0], cols["qc"][0]) == (0, lab["qc"]) and set(facteurs.values()) == {1.0}:
        return dict(lab, **_dires(cols, places=places))                  # le tableau courant d'un laboratoire, en MPa : déjà prêt
    noms = [g for g in ("z", "qc", "fs", "rf") if g in cols]
    propre = [";".join({"z": "Profondeur (m)", "qc": "qc (MPa)", "fs": "fs (kPa)", "rf": "Rf (%)"}[g] for g in noms)]
    propre += [";".join(_case(l, cols[g][0], facteurs[g]) for g in noms) for l in lignes[debut:]]
    return dict(lab, texte="\n".join(propre), **_dires(cols, places=places))


def preparer_gef(texte: str) -> dict:
    """Un fichier GEF : l'unité d'une colonne est le deuxième champ de #COLUMNINFO. Une colonne écrite dans une autre unité que
    celle de l'analyseur (m, MPa pour qc ET pour fs, %) est convertie dans les données, où la valeur « vide » d'une colonne
    reste ce qu'elle est ; sinon le texte est rendu tel quel. Rend ``texte`` et ce que l'aperçu doit dire (``_dires``)."""
    coupe = re.split(r"(#EOH\s*=?\s*)", texte, maxsplit=1, flags=re.IGNORECASE)
    seps, vides, infos = {}, {}, {}
    for ligne in coupe[0].splitlines():                                  # (les lignes que SI.parse_gef lit, lues de même)
        m = re.match(r"\s*#\s*([A-Za-z]+)\s*=\s*(.*)", ligne)
        mot, val = (m.group(1).upper(), m.group(2).strip()) if m else ("", "")
        p = [x.strip() for x in val.split(",")]
        try:
            if mot in ("COLUMNSEPARATOR", "RECORDSEPARATOR"):
                seps[mot] = val[:1] or None
            elif mot == "COLUMNINFO" and len(p) >= 4:
                infos[SI._GEF_QTY.get(int(float(p[3])))] = (int(p[0]), p[1])
            elif mot == "COLUMNVOID" and len(p) >= 2:
                vides[int(p[0])] = float(p[1])
        except ValueError:
            pass
    cols = {}
    for g, info in (("z", infos.get("z_corr") or infos.get("z_brut")), ("qc", infos.get("qc")), ("fs", infos.get("fs")), ("rf", infos.get("rf"))):
        if info:
            u = (_unite(_mots(info[1], True), g) or ("inconnue", info[1][:20], None)) if info[1] not in ("", "-") else None
            cols[g] = (info[0], u if _nature(u) in (None, NATURES[g]) else ("inconnue", info[1][:20], None))
    if len(coupe) != 3 or not {"z", "qc"} <= set(cols):                  # (l'analyseur le refuse, avec sa raison)
        return dict(RIEN, texte=texte)
    cols = _verifier(cols)
    facteurs = {j: u[2] for j, u in cols.values() if u and u[2] != 1.0}
    if not facteurs:
        return dict({"texte": texte}, **_dires(cols, gef=True))
    sep, corps, out = seps.get("COLUMNSEPARATOR"), coupe[2].replace(seps.get("RECORDSEPARATOR") or "\n", "\n"), []
    for ligne in corps.splitlines():
        champs = [c for c in ligne.strip().split(sep) if c != ""] if sep else re.split(r"[;,\s]+", ligne.strip())
        for j, k in facteurs.items():
            v = Q._nombre(champs[j - 1]) if j <= len(champs) else None
            if v is not None and not (j in vides and abs(v - vides[j]) < 1e-9):
                champs[j - 1] = f"{v * k:.10g}"
        out.append((sep or " ").join(champs))
    return dict({"texte": coupe[0] + "#EOH=\n" + "\n".join(out) + "\n"}, **_dires(cols, gef=True))


# ------------------------------------------------------------------ 4. ce qu'un essai au cône peut mesurer
def plausible(points) -> dict:
    """Ces mesures sont-elles celles d'un cône dans un sol ? ``qc_haut`` : la moitié des qc dépasse ``QC_MAX`` ; ``rf`` : le
    rapport de frottement MÉDIAN (%, None sans frottement) ; ``rf_hors`` : il sort des bornes physiques que l'analyseur
    annonce (SI.RF_MIN_PLAUSIBLE, SI.RF_MAX_PLAUSIBLE) sans les employer."""
    qcs = sorted(p[1] for p in points)
    rfs = sorted(p[2] / (p[1] * 1000.0) * 100.0 for p in points if p[2] is not None and p[2] > 0 and p[1] > Q.QC_NUL)
    rf = rfs[len(rfs) // 2] if rfs else None
    return {"qc_haut": bool(qcs) and qcs[len(qcs) // 2] > QC_MAX, "rf": rf,
            "rf_hors": rf is not None and not SI.RF_MIN_PLAUSIBLE <= rf <= SI.RF_MAX_PLAUSIBLE}
