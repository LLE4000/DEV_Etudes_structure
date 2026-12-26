# -*- coding: utf-8 -*-
"""LA RÈGLE DU POINT DÉCIMAL (lot DH, classe 4 ; plan G2 et K4.x) — écrite UNE fois, nommée par les gardes qui la
lisent : l'écran, le routeur et le moteur (tests/test_point_decimal.py ; elle sert aussi de juge aux saisies relues) ET
les notes (tests/test_point_decimal_notes.py, par tests/outils_notes/juge_point.py, qui l'importe depuis le lot DH,
étape 2, 17/12/2026 : avant, le juge des notes avait ses propres marqueurs). Ses CAS sont rejoués par les deux gardes.

Un nombre que l'œil lit s'écrit à la française : « 1,35 », « −1,50 ». Tout « chiffres.chiffres » est donc une FAUTE,
SAUF quand un MARQUEUR dit que ce n'est pas un nombre mais un renvoi ou un nom :
- un renvoi de norme, après « § », « tableau(x) » (ou « Table » de la norme anglaise), « tab. », « fig(ure)(s) »,
  « annexe », « clause(s) », « art. », « expression(s) », « équation(s) » — seul ou en liste (« § 6.3.2.2, 6.3.3 et
  6.3.4 », « tableaux 3.3 ANB et 3.4 ANB », « tableaux 4.3, 4.3N, 4.4N ») ; une liste s'ARRÊTE au premier nombre suivi
  d'une UNITÉ (« fig. 4.1 et 2.5 m » : 2,5 m est un nombre) ; après une NORME, suivi de son ALINÉA ou de « ANB »
  (« EN 1993-1-5, 6.1(1) », « NBN EN 1992-1-1 ANB 3.3 ANB » ; « EN 1990 1.35 », « selon EN 1993-1-1, 1.00 » sont des
  fautes) ; un alinéa « (1) » ou « ANB » ne sont des marqueurs qu'après une norme (« k = 1.5 (2) », « portée 6.5 ANB »
  sont des fautes) ; le numéro d'une expression seul entre parenthèses, s'il est dans la liste NOMMÉE des expressions que
  le site cite (``EXPRESSIONS_NOMMEES``) ou après « expression » (« (6.61) » ; « valeur (0.85) » est une faute), mais pas
  à la place d'une VALEUR — après « = », après une grandeur et son unité, ou suivi d'une unité (« k = (6.1) »,
  « e = 12 mm (7.2) », « charge (6.2) kN » sont des fautes) — resserrements des constats de relecture des 16 et
  17/12/2026 ;
- une EXPRESSION de combinaison de l'EN 1990 (6.10 à 6.16) après « combinaison(s) » ou suivie de « a », « b », « a/b »
  (« Combinaisons 6.10 6.10a/b ») ;
- une CLASSE DE BOULON (4.6 à 12.9) près de boulon, vis, tige, classe, précontraint, HR, HV, d'un diamètre « M20 », de
  « f ub », dans une liste de classes, ou seule dans son texte (la valeur d'un menu des classes) ;
- un numéro de VERSION (« version 1.0 ») ;
- un PRODUIT NOMMÉ dont le nom porte un point (``PRODUITS`` : chacun écrit ici, avec sa raison).
Ne sont pas des nombres : un numéro à plusieurs points (« 4.5.3.2 »), un nombre collé à une lettre AVANT lui
(« v1.2 », « E1.P2 »), au trait d'union d'un NOM d'au moins deux lettres (« Apache-2.0 ») — « x-1.25 » et « 0-1.5 m »
se lisent (constat de relecture du 16/12/2026).
SONT des fautes, en particulier : une désignation de profilé (« CHS 114.3x6.3 » : la décision du 16/12/2026 écrit
« CHS 114,3×6,3 »), un nombre après « Ø » ou « / » (« Ø12.5 », « f_vw,d/1.5 »), un nombre collé à son unité (« 2.5mm »),
le signe moins de Python (« -1.50 »).
"""
import re

# les produits du commerce dont le NOM porte un point (aucun aujourd'hui) : nom → raison
PRODUITS = {
    "Wolff 7534.16": "une grue à tour du constructeur Wolff : « 7534.16 » est le NOM du modèle (carnet d'essai du Prix des grues)",
}
CLASSES_BOULONS = {"4.6", "4.8", "5.6", "5.8", "6.8", "8.8", "10.9", "12.9"}
_MOTS_REF = (r"§§?|[Tt]ab\.|[Tt]ableaux?|TABLEAUX?|[Tt]ables?|[Ff]ig\.|[Ff]igures?|[Aa]nnexes?|[Cc]lauses?|[Aa]rt\.|[Aa]rticles?|"
             r"[Ee]xpressions?|[ÉéEe]quations?|[Éé]q\.|[Cc]hapitres?")
# une référence, et la liste qui la suit (« § 4.5.1, 4.5.2 et 4.5.3 », « tableaux 3.3 ANB et 3.4 ANB »)
_REF_AVANT = re.compile(r"(?:" + _MOTS_REF + r")\s*(?:[\d.]+[a-zA-Z]?(?:\([^)]*\))*(?:\s*ANB)?\s*(?:,|et|à|ou|;|/|-|–)\s*)*$")
_BOULON = re.compile(r"(boulon|vis\b|tiges?\b|classe|précontraint|\bHR\b|\bHV\b|\bM\d{1,2}\b)", re.I)
# une LISTE de classes de boulons (« 0,6 pour 4.6, 5.6, 8.8 ») : une autre classe à côté, séparée par une virgule
_LISTE_CLASSES = re.compile(r"(?:^|[\s,;]|pour\s)(?:4\.6|4\.8|5\.6|5\.8|6\.8|8\.8|10\.9|12\.9)\s?[,;]\s?$|^\s?[,;]\s?(?:4\.6|4\.8|5\.6|5\.8|6\.8|8\.8|10\.9|12\.9)\b")
# les expressions de combinaison de l'EN 1990 (§ 6.4.3.2 à 6.5.3)
EXPRESSIONS_EN1990 = {"6.10", "6.11", "6.12", "6.13", "6.14", "6.15", "6.16"}
# les numéros d'EXPRESSION que le site cite seuls entre parenthèses (« (6.61) »), nommés ici avec leur norme ; un autre
# nombre seul entre parenthèses est un nombre (« valeur retenue (0.85) »)
EXPRESSIONS_NOMMEES = {
    "4.1": "EN 1993-1-8, la résistance d'un cordon d'angle (méthode directionnelle)",
    "6.1": "EN 1993-1-1, le critère élastique",
    "6.2": "EN 1993-1-1, l'interaction linéaire des sollicitations",
    "6.32": "EN 1995-1-1, la contrainte critique de flexion",
    "6.33": "EN 1995-1-1, la vérification au déversement",
    "6.34": "EN 1995-1-1, le coefficient k_crit",
    "6.47": "EN 1992-1-1, la résistance au poinçonnement sans armatures",
    "6.56": "EN 1993-1-1, le coefficient de déversement",
    "6.61": "EN 1993-1-1, l'interaction de flexion composée et de flambement (axe y)",
    "6.62": "EN 1993-1-1, l'interaction de flexion composée et de flambement (axe z)",
    "7.2": "EN 1993-1-5, le critère de voilement η1",
    # (le registre refondu du 16/12/2026 : les numéros que le site cite seuls, après leur §, relus un à un)
    "3.1": "EN 1992-1-1 § 3.1.2, la résistance moyenne du béton à l'âge t",
    "3.2": "EN 1992-1-1 § 3.1.2, le coefficient de durcissement β_cc(t)",
    "3.6": "EN 1993-1-8 § 3.9.1, la résistance au glissement",
    "3.8": "EN 1993-1-8 § 3.9.2, le glissement sous traction et cisaillement combinés ((3.8a), (3.8b))",
    "6.29": "EN 1993-1-1 § 6.2.8, l'interaction de la flexion et de l'effort tranchant",
    "6.30": "EN 1993-1-1 § 6.2.8, l'interaction de la flexion et de l'effort tranchant",
    "6.36": "EN 1993-1-1 § 6.2.9.1, le moment résistant réduit par l'effort normal",
    "6.41": "EN 1993-1-1 § 6.2.9.1, la flexion déviée avec effort normal",
    "6.42": "EN 1993-1-1 § 6.2.9.2, le critère des sections de classe 3",
    "6.63": "EN 1992-1-1 § 6.7, la force de compression localisée",
    "5.7": "EN 1992-1-2 § 5.3.2, la durée de résistance au feu d'un poteau",
    **{e: "EN 1990, une combinaison d'actions" for e in EXPRESSIONS_EN1990},
}
# une UNITÉ juste après un nombre : il n'est pas un renvoi (une liste de renvois s'arrête là)
# (une espace l'en sépare : « 4.3N » d'un tableau de l'annexe nationale n'est pas « 4,3 N »)
_UNITES = r"(?:[kMGmcµ]?(?:N|Pa|W|J)(?:·?m)?|mm[²³]?|cm[²³]?|m[²³]?|km|kg|t|%|‰|°C?|h|s|j|rad|mrad)(?:/[\wµ²³]+)?"
_UNITE_APRES = re.compile(r"[\s\u00a0\u202f]" + _UNITES + r"(?![\w])")
# (relecture du 17/12/2026) un numéro NOMMÉ entre parenthèses À LA PLACE D'UNE VALEUR n'est pas un renvoi : après « = »
# (« k = (6.1) »), après une grandeur et son unité (« e = 12 mm (7.2) »), ou suivi d'une unité (« charge (6.2) kN »)
_VALEUR_AVANT = re.compile(r"(?:=|\d(?:[.,]\d+)?[\s\u00a0\u202f]?" + _UNITES + r")[\s\u00a0\u202f]*\($")
# … et une UNITÉ après sa parenthèse (« charge (6.2) kN »), mais pas un SYMBOLE INDICÉ que la parenthèse précède : « (6.61) N Ed »
# — N, M, V… y sont l'effort, pas l'unité (batterie du 17/12/2026 : l'écran du choix de profilé, « Flexion composée et
# flambement (6.61) N Ed »)
_UNITE_VALEUR_APRES = re.compile(r"[\s\u00a0\u202f]" + _UNITES + r"(?![\w])(?![\s\u00a0\u202f_,]*(?:Ed|Rd|Rk|Sd|cr|pl|el|eff|b,|c,|t,)(?![a-z]))")
# (une norme : son sigle, un Eurocode abrégé « EC2 », ou un numéro d'Eurocode seul, « 1993-1-5 », que la coupure d'une ligne
#  a séparé de son « EN »)
_NORME_PRES = re.compile(r"\b(?:EN|NBN|ISO|DIN|NF|prEN|EC\d)\b|\b199\d-\d+(?:-\d+)?\b")
# le PREMIER nombre après un marqueur (« § 5.3 », « fig. 4.1 ») est le renvoi lui-même, quoi qu'il suive : « § 5.3 N Ed »
# (N_Ed n'est pas une unité) ; la liste qui suit, elle, s'arrête au premier nombre suivi d'une unité
_PREMIER = re.compile(r"(?:" + _MOTS_REF + r")\s*$")
_EXPRESSION_AVANT = re.compile(r"(?:[Ee]xpressions?|[ÉéEe]quations?|[Éé]q\.)\s*\($")
# la fenêtre du contexte d'une faute : AVANT caractères avant le nombre, APRES après
AVANT, APRES = 40, 25
NOMBRE = re.compile(r"(?<![A-Za-z0-9_.])(?<![A-Za-z]{2}-)([-−]?)(\d+)\.(\d+)(?![\d]|\.\d)")


def contexte(texte: str, debut: int, fin: int) -> str:
    """Le CONTEXTE de ``texte[debut:fin]`` : la fenêtre de ``AVANT`` caractères avant, ``APRES`` après, la chose lue
    entre « ⟦ » et « ⟧ ». Celui d'un nombre lu par ``lus`` ; les gardes des notes le prennent dans le texte ENTIER d'une
    faute (``tests/outils_notes/texte_entier.py``)."""
    av = texte[max(0, debut - 60):debut]
    ap = texte[fin:fin + 30]
    return (av[-AVANT:] + "⟦" + texte[debut:fin] + "⟧" + ap[:APRES]).replace("\n", " ")


# une DÉSIGNATION de profilé écrite au point (« 114.3x6.3 ») : un nombre collé à « x » ou « × » et à un chiffre
_DESIGNATION = re.compile(r"\d[x×]⟦|⟧[x×]\d")
DESIGNATION = "désignation de profilé écrite au point (« 114.3x6.3 »)"


def mots_autour(ctx: str) -> str:
    """Le CONTEXTE d'une faute en MOTS (``ctx`` : celui de ``contexte``) — quatre mots avant, trois après (un mot coupé
    par la fenêtre est ôté), chaque suite de chiffres écrite « # », celles de la chose lue comprises : une valeur qui
    bouge, un résultat voisin qui change ou gagne un chiffre ne changent pas la faute — c'est la PLACE qui est fautive.
    Une règle, une source : l'identité d'une faute du point du moteur (``tests/test_point_decimal.py``) et celle d'une
    faute des notes (``tests/outils_notes/juge_point.py``, ``juge_sans_taux.py``) — lot DH, étape 3 (P0)."""
    norm = lambda s: re.sub(r"\d+", "#", re.sub(r"\s+", " ", s))  # noqa: E731
    i, j = ctx.index("⟦"), ctx.index("⟧")
    av, n, ap = ctx[:i], ctx[i + 1:j], ctx[j + 1:]
    mots_av = norm(av).split(" ")
    if len(av) >= AVANT:                          # (la fenêtre a pu couper le premier mot)
        mots_av = mots_av[1:]
    mots_ap = norm(ap).split(" ")
    if len(ap) >= APRES:                          # (et le dernier)
        mots_ap = mots_ap[:-1]
    gauche = " ".join(mots_av[-5:]) if mots_av and mots_av[-1] == "" else " ".join(mots_av[-4:])
    droite = " ".join(mots_ap[:4]) if mots_ap and mots_ap[0] == "" else " ".join(mots_ap[:3])
    return f"{gauche.lstrip()}⟦{norm(n)}⟧{droite.rstrip()}"


def identite(ctx: str) -> str:
    """L'identité d'une faute du POINT par son contexte : ses mots autour (``mots_autour``) — sauf une DÉSIGNATION de
    profilé (« 114.3x6.3 ») : une seule identité, ``DESIGNATION`` (K4.7 : une fonction les écrit toutes)."""
    return DESIGNATION if _DESIGNATION.search(ctx) else mots_autour(ctx)


def lus(texte: str) -> list:
    """Les nombres à point de ``texte``, avec leur PLACE : [(début, fin, nombre, contexte, sorte)] ; sorte « faute » ou le
    marqueur qui l'excuse ; ``texte[début:fin]`` est le nombre (son signe compris). Le juge des notes
    (tests/outils_notes/juge_point.py) lit cette place pour classer une ligne (une faute qui a la FORME d'une référence)."""
    out = []
    texte = texte or ""
    # (le « x » d'une désignation entre deux chiffres — « 114.3x6.3 » — n'est pas une lettre qui ferait un nom : le
    #  nombre qui le suit est lu ; même longueur, mêmes positions)
    lu = re.sub(r"(?<=\d)[xX](?=\d)", "×", texte)
    for m in NOMBRE.finditer(lu):
        n = m.group(0)
        av = texte[max(0, m.start() - 60):m.start()]
        ap = texte[m.end():m.end() + 30]
        ctx = contexte(texte, m.start(), m.end())
        corps = m.group(2) + "." + m.group(3)
        sorte = "faute"
        unite = bool(_UNITE_APRES.match(ap))
        norme = bool(_NORME_PRES.search(av))
        # (relecture du 17/12/2026) après une NORME, seul un nombre suivi de son ALINÉA ou de « ANB » est un renvoi (la forme
        #  de tous les renvois relus) : « EN 1990 1.35 », « selon EN 1993-1-1, 1.00 » sont des nombres
        if _PREMIER.search(av) or (not unite and (_REF_AVANT.search(av) or (norme and re.match(r"\(\d+\)|\s?ANB\b", ap)))):
            sorte = "renvoi de norme"
        elif av.endswith("(") and re.match(r"[a-z]{0,2}\)", ap) and (corps in EXPRESSIONS_NOMMEES or _EXPRESSION_AVANT.search(av)) \
                and not _VALEUR_AVANT.search(av) and not _UNITE_VALEUR_APRES.match(ap[ap.index(")") + 1:]):
            sorte = "numéro d'expression"
        elif corps in EXPRESSIONS_EN1990 and (re.search(r"[Cc]ombinaisons?\s*$", av) or re.match(r"[ab](?:/[ab])?(?![\w])", ap)):
            sorte = "numéro d'expression"
        elif re.search(r"\b[Vv]ersions?\s*$", av):
            sorte = "numéro de version"
        elif corps in CLASSES_BOULONS and texte.strip() == n:
            sorte = "classe de boulon"
        elif corps in CLASSES_BOULONS and (_BOULON.search(av[-40:]) or _BOULON.search(ap[:30]) or re.match(r"\s?f\s?_?ub\b", ap)
                                           or _LISTE_CLASSES.search(av[-14:]) or _LISTE_CLASSES.match(ap[:14])):
            sorte = "classe de boulon"
        elif any(i.start() <= m.start() < i.end() for p in PRODUITS for i in re.finditer(re.escape(p), texte)):
            sorte = "produit nommé"
        out.append((m.start(), m.end(), n, ctx, sorte))
    return out


def points(texte: str) -> list:
    """Les nombres à point de ``texte`` : [(nombre, contexte, sorte)] ; sorte « faute » ou le marqueur qui l'excuse."""
    return [(n, c, s) for _i, _j, n, c, s in lus(texte)]


def fautes(texte: str) -> list:
    """[(nombre, contexte)] des fautes seules."""
    return [(n, c) for n, c, s in points(texte) if s == "faute"]


# les cas de la règle elle-même (la suite les rejoue : un marqueur oublié ou une faute excusée rougit)
CAS = [
    ("direction (1.00 ; 0.00), M_x = 1.00 kNm", ["1.00", "0.00", "1.00"]),
    ("M_x = -1.50 kNm", ["-1.50"]),
    ("avec γG = 1.35 et γQ = 1.5 (P-2)", ["1.35", "1.5"]),
    ("0:0.5 ; 1:0.25", ["0.5", "0.25"]),
    ("1.764;1.354;1.636", ["1.764", "1.354", "1.636"]),
    ("Lisses intermédiaires · CHS 114.3x6.3", ["114.3", "6.3"]),
    ("Ø12.5 · f vw,d /1.5 = 138.6 N/mm² · gorge 2.5mm", ["12.5", "1.5", "138.6", "2.5"]),
    ("EN 1993-1-8 §4.5.3.2 et § 6.3.2.2, 6.3.3", []),
    ("tableaux 3.3 ANB et 3.4 ANB", []),
    ("EN 1993-1-5, 6.1(1)", []),
    ("l'expression (6.61) et (6.10a)", []),
    ("boulons 8.8 non précontraints · classe 10.9 · M20 4.6", []),
    ("α v = 0,6 pour 4.6, 5.6, 8.8 ; 0,5 pour 4.8, 5.8, 6.8, 10.9 · kN 4.6 f ub 400", []),
    ("version v1.2 · Apache-2.0 · charge E1.P2", []),
    ("fig. 4.1 · annexe B.2 · art. 3.2", []),
    ("1,35 · −1,50 · 12 500", []),
    ("niveau 2 : Table 6.7, interaction linéaire", []),
    ("EN 1992-1-1:2005 §4.4.1 (tableaux 4.3, 4.3N, 4.4N) ; NBN EN 1992-1-1 ANB", []),
    ("Combinaisons 6.10 6.10a/b Âme de classe 1", []),
    ("Combinaisons 1.35·G + 1.5·Q", ["1.35", "1.5"]),
    ("écran de référence : Streamlit, version 1.0", []),
    ("8.8", []),
    ("4.3N", ["4.3"]),
    ("Wolff 7534.16 clear (max. 40m HSC) · Wolff 12.5 · Wolff 7534.16 clear (> 40m HSC)", ["12.5"]),
    # (constat de relecture du 16/12/2026 : ce que la règle excusait par construction)
    ("valeur retenue (0.85)", ["0.85"]),
    ("k = 1.5 (2)", ["1.5"]),
    ("M Ed = 22.75 (1)", ["22.75"]),
    ("portée 6.5 ANB", ["6.5"]),
    ("voir fig. 4.1 et 2.5 m de débord", ["2.5"]),
    ("§ 6.2 ; 1.5 kN", ["1.5"]),
    ("0-1.5 m", ["1.5"]),
    ("x-1.25", ["1.25"]),
    ("flexion composée (6.61), (6.62) ; l'expression (9.9)", []),
    # (le registre refondu du 16/12/2026 : des renvois que la règle resserrée prenait pour des nombres)
    ("MSB P5 §5.3 N Ed /n = 4", []),
    ("l_b,rqd — éq. (8.3) ; équation (8.4)", []),
    ("espacement libre minimal EC2 8.2(2) = max(Ø", []),
    ("1993-1-5, 6.1(1)) — 37 %", []),
    ("EN 1992-1-1 §6.7 (6.63), ELU ; §3.1.2 · (3.2) ; § 6.2.8 (6.30)", []),
    ("NBN EN 1993-1-1 § 6.2.9.1 (6.41) (M y,Ed / M N,y,Rd)", []),
    ("rotation d'extrémité ? (8.2)", ["8.2"]),
    ("une note du 2026-12-16 : k = 1.5 (2)", ["1.5"]),
    ("NBN EN 1992-1-1 ANB 3.3 ANB", []),
    # (lot DH, étape 2, 17/12/2026 : les cas du juge des notes, qui lit maintenant cette règle — une seule règle, une
    #  seule liste de cas)
    ("γQ = 1.5 sur les charges variables", ["1.5"]),
    ("longueur L = 4.50m entre appuis", ["4.50"]),
    ("un engin de 2.5t", ["2.5"]),
    ("combinaison 6.10a, expression (6.10b)", []),
    ("EN 1993-1-8 § 6.2.4 et tableau 3.4", []),
    ("boulons M20 8.8 et 10.9", []),
    ("version v2.1 · 16.12.2026", []),
    ("CHS 48.3x2.5", ["48.3", "2.5"]),
    # (relecture du 17/12/2026) deux formes que la règle excusait et qui sont de VRAIS nombres : un nombre juste après une
    #  norme, sans alinéa ni « ANB » ; un numéro nommé entre parenthèses à la place d'une valeur
    ("EN 1990 1.35", ["1.35"]),
    ("selon EN 1993-1-1, 1.00", ["1.00"]),
    ("NBN EN 1992-1-1 ANB 1.5", ["1.5"]),
    ("k = (6.1)", ["6.1"]),
    ("β = (3.2) — valeur du bureau", ["3.2"]),
    ("e = 12 mm (7.2)", ["7.2"]),
    ("charge (6.2) kN", ["6.2"]),
    ("Flexion composée et flambement (6.61) N Ed = 40,5 kN", []),
    ("(6.62) M y,Ed : 59,3 kN·m", []),
    # (… et les renvois relus du corpus des notes, qui le restent)
    ("η1 de (7.2) plastique (EN 1993-1-5), en information : 39,9 % (charge à 3,00 m)", []),
    ("hypothèse de contact non établie : ss = 0 dans (6.10) (verdict) ; avec contact, FRd = 248,9 kN", []),
    ("kcrit = 1,000 — λrel,m ≤ 0,75 : pas de réduction (6.34)", []),
    ("npl avec γM0 : (6.61) 0,694 ; (6.62) 0,514 — à confirmer.", []),
    ("ELU, NBN EN 1990 (6.10) ; k_mod de l'action la plus courte (§3.1.3(2))", []),
    ("Espacement libre minimal — EC2 8.2(2), pour Ø20 et un granulat de 20 mm", []),
]
