# -*- coding: utf-8 -*-
"""UNE GRANDEUR, UNE ÉCRITURE PAR ÉCRAN (lot DH, étape 5, S3, 6 ; reliquat 61 c) : la lecture des « symbole = valeur unité » d'une
réponse, dans tout ce que l'œil lit (panneaux, vues, dessins, tableaux, fenêtres, champs), et la règle : la même grandeur — même
symbole, même unité, même valeur — ne s'y écrit que d'UNE façon (« 52,5 » et « 52,50 », « VEd » et « V_Ed », « kNm » et « kN·m » sur
la même page se lisent comme deux nombres, deux symboles, deux unités).

``lectures(html)`` rend [(symbole, valeur, unité, contexte)] : l'indice d'un symbole est marqué par « _ » qu'il soit écrit par <sub>
ou par un tspan abaissé d'un dessin ; un champ de saisie se lit « symbole = valeur unité » (sa ligne : le symbole ou le libellé, le
champ, son unité) ; une cellule de tableau qui suit celle de son symbole aussi. ``ecritures(reponse)`` les rassemble par grandeur ;
``doubles(reponse)`` ne garde que celles qui se lisent de deux façons."""
import html as _html
import re

from api_web import commun as C

_IND = re.compile(r"<sub\b[^>]*>(.*?)</sub\s*>", re.S | re.I)
_EXP = re.compile(r"<sup\b[^>]*>(.*?)</sup\s*>", re.S | re.I)
_TSPAN_IND = re.compile(r"""<tspan\b[^>]*\bdy=["']\+?\.?\d[^"']*["'][^>]*>([^<]{1,16})</tspan\s*>""", re.S | re.I)
_ENLEVER = re.compile(r"<(style|script|option|textarea|title)\b[^>]*>.*?</\1\s*>", re.S | re.I)
_CHAMP = re.compile(r'<input\b([^>]*)>(?:<span class="u">(.*?)</span>)?', re.S)
_VALEUR = re.compile(r'\bvalue="([^"]*)"')
_CELLULE = re.compile(r"</?(?:td|th|tr|div|p|li|h\d|text|table|section|summary|details|button|svg|g|br)\b[^>]*>", re.I)
_BLANCS = re.compile(r"[ \t\r\n\u00a0\u200b]+")
UNITES = ("kN·m/m", "kNm/m", "kN/m²", "kN/m³", "kN/m2", "kN/m", "kN·m", "kNm", "kN/cm²", "kN", "N/mm²", "N/mm2", "N/mm", "N·m", "N", "MPa", "GPa", "kPa",
          "mm²/m", "cm²/m", "mm²", "mm³", "mm⁴", "mm", "cm²", "cm³", "cm⁴", "cm⁶", "cm", "m²", "m³", "m/m", "m", "kg/m³", "kg/m²", "kg/m", "kg", "°C", "°", "%",
          "‰", "jours", "j", "h")
_U = "|".join(re.escape(u) for u in UNITES)
_GR = "Α-Ωα-ωϕϵ"
SYMBOLE = rf"(?<![\w{_GR}′'/·^_.])((?:[A-Za-z{_GR}ØøΔ]|[Δδ][A-Za-z])[′']?(?:[A-Z][A-Za-z0-9]{{0,3}}|[A-Za-z0-9]{{1,2}})?(?:_[\w{_GR},.;′'⊥∥/+\-−]+)?)"
VALEUR = r"([−\-]?\d{1,3}(?:[\u202f ]\d{3})+(?:,\d+)?|[−\-]?\d+(?:,\d+)?)"
# ce qui suit la valeur : ni le reste d'une expression (« γ_c = 1 · 30 / 1,5 »), ni une condition (« k = 1 si h_p ≥ … »), ni l'expression
# d'une formule avant son résultat (« k = 1 (T ≥ 20 °C) = 1,000 »)
_SUITE = r"(?! ?[·×/+−^] ?[\d(√πA-Za-zα-ω|]| si\b| ?\([^()|]*\) =| =)"
_FIN = rf"(?![\d,.]*\d)[\u202f ]*({_U})?(?![\w²³⁴·/]){_SUITE}"
_EGAL = re.compile(SYMBOLE + r"\s*(?:=|\|)\s*\+?" + VALEUR + _FIN)              # (« N +80 kN » : le sens de l'effort, écrit)
_SUIVI = re.compile(SYMBOLE + r" \+?" + VALEUR + rf"(?![\d,.]*\d)[\u202f ]*({_U})(?![\w²³⁴·/]){_SUITE}")          # « R 35 kN », la bande d'un en-tête
_OPERE = re.compile(r"[/×+√(]\s*(?:\| )?$|[−-] $")
_DEVANT = re.compile(r"([^\s|·]+) ?· ?$")


# Un même fragment (un panneau, une fenêtre) revient d'un pas à l'autre : ce qu'on y lit est gardé par son empreinte
_LUS = {}


def _une_fois(f):
    def g(h: str):
        k = (f.__name__, len(h), hash(h))
        if k not in _LUS:
            _LUS[k] = f(h)
        return _LUS[k]
    return g


def _expression(avant: str) -> bool:
    """Le symbole FINIT-il une expression (« α_cc · f_ck / γ_c = 1 · 30 / 1,5 ») ? Un point médian SÉPARE aussi deux grandeurs
    (« 0,5 kN/m · q_v = … », « S235 · L = … ») : il ne multiplie que derrière un symbole."""
    if _OPERE.search(avant):
        return True
    m = _DEVANT.search(avant)
    return bool(m and m.group(1) not in UNITES and re.fullmatch(SYMBOLE, m.group(1)))


def _symbole(mot: str, avant: str) -> bool:
    """Un mot français de deux ou trois lettres (« de 0,60 m »), l'unité du nombre d'avant (« 1,00 m | 1,00 ») ne sont pas des
    symboles ; « tp », « fub » en sont (``C.SYMBOLES``)."""
    if mot in UNITES and re.search(r"\d[\u202f ]?$", avant):
        return False
    return not (len(mot) > 1 and re.fullmatch(r"[a-z]+", mot)) or mot in C.SYMBOLES


def aplatir(h: str) -> str:
    """Le texte d'un fragment, indices et exposants marqués (« _ », « ^ »), un champ lu « valeur unité », une cellule bornée par « | »."""
    h = _ENLEVER.sub(" ", h or "")
    h = _IND.sub(lambda m: "_" + re.sub(r"<[^>]+>", "", m.group(1)).strip(), h)
    h = _EXP.sub(lambda m: "^" + re.sub(r"<[^>]+>", "", m.group(1)).strip(), h)
    h = _TSPAN_IND.sub(lambda m: "_" + m.group(1).strip(), h)

    def champ(m):
        if re.search(r'type="(?:checkbox|radio|file|hidden|range)"', m.group(1)):
            return " "
        v = _VALEUR.search(m.group(1))
        v = re.sub(r"^-(?=[\d,])", "\u2212", v.group(1)) if v else ""          # (un champ garde le « - » du clavier : la même valeur)
        return f" | {v} {re.sub(r'<[^>]+>', '', m.group(2) or '')} | "
    h = _CHAMP.sub(champ, h)
    h = _CELLULE.sub(" | ", h)
    h = re.sub(r"</?tspan\b[^>]*>", "", h)
    h = re.sub(r"<[^>]+>", " ", h)
    t = _BLANCS.sub(" ", _html.unescape(h))
    t = re.sub(r" (_)", r"\1", t)
    return re.sub(r"(?: ?\| ?)+", " | ", t)


def _nombre(v: str) -> float:
    return float(v.replace("\u202f", "").replace(" ", "").replace("−", "-").replace(",", ".")) + 0.0


# une LIGNE DE CALCUL (« f_cm = f_ck + 8 = 30 + 8 = 38,00 MPa ») : son résultat est la valeur de son PREMIER symbole. La lecture mot à mot
# ne la voyait pas (le symbole n'est pas suivi de sa valeur) : « 38,00 MPa » se lisait sous « f_cm = 38 MPa » sans que rien ne rougisse
_LIGNE_FX = re.compile(r'<div class="fx[^"]*"><span class="s">(.*?)</span>(?=\s*<span class="e)(.*?)</div>', re.S)
_RES_FX = re.compile(r'<span class="(?:r|chip \w+)">(.*?)</span>', re.S)
_SEUL = re.compile(rf"\s*{VALEUR}[\u202f\u00a0 ]*({_U})?\s*$")


def _lignes_fx(h: str) -> list:
    """[(symbole, valeur, unité, contexte)] des résultats des lignes de calcul d'un fragment."""
    out = []
    for m in _LIGNE_FX.finditer(h or ""):
        sym, res = aplatir(m.group(1)).strip(" |"), _RES_FX.findall(m.group(2))
        v = _SEUL.match(aplatir(res[-1]).strip(" |")) if res else None
        if v and re.fullmatch(SYMBOLE, sym):
            out.append((sym, v.group(1), v.group(2) or "", f"ligne de calcul : {sym} = … = {aplatir(res[-1]).strip(' |')}"))
    return out


@_une_fois
def lectures(h: str) -> list:
    t = aplatir(h)
    out = _lignes_fx(h)
    for r in (_EGAL, _SUIVI):
        for m in r.finditer(t):
            avant = t[max(0, m.start() - 24):m.start()]
            if _symbole(m.group(1), avant) and not _expression(avant):
                out.append((m.group(1), m.group(2), m.group(3) or "", t[max(0, m.start() - 30):m.end() + 20]))
    return out


_ACCENTS = str.maketrans("éèàùêç", "eeauec")


def _cle(sym: str, unite: str) -> tuple:
    """La grandeur sans son écriture : les lettres du symbole (« σ_éq » et « σ_eq » : la même), l'unité sans son point."""
    return re.sub(r"[_,.;\s]", "", sym).translate(_ACCENTS), unite.replace("·", "").replace("MPa", "N/mm²")


# ce qu'une réponse porte et que l'œil ne lit pas : l'état, le fichier rendu, le journal, le résumé (sa pastille est dite ailleurs), la
# clé d'une vue, les réglages d'une rubrique, la fiche « à joindre à la note », le document de l'éditeur
NON_LUS = frozenset(("etat", "fichier", "carnet", "trace", "resume", "cle", "params", "fiche", "editeur"))


def fragments(rep) -> list:
    """[(chemin, html)] de tout ce que l'écran compose d'une réponse. Une vue qui a son en-tête (« entete ») n'écrit ni son titre ni sa
    légende (js/etabli.js : ``titreVue``) : ils ne sont que l'infobulle de l'en-tête. Une vue sans <svg> est un TABLEAU, pas un dessin :
    « /vues/3/tableau » (« déduit de qc et fs », sous un tableau du sol, échappait aux règles sous le nom de dessin)."""
    out = []

    def visite(v, ch):
        if isinstance(v, dict):
            for k, x in v.items():
                if k not in NON_LUS and not (k in ("titre", "legende") and v.get("entete") and "svg" in v):
                    visite(x, f"{ch}/{k}")
        elif isinstance(v, list):
            for i, x in enumerate(v):
                visite(x, f"{ch}/{i}")
        elif isinstance(v, str) and v.strip():
            out.append((ch[:-3] + "tableau" if re.fullmatch(r"/vues/\d+/svg", ch) and "<svg" not in v else ch, v))
    visite(rep, "")
    return out


def ecritures(rep) -> dict:
    """{(symbole, unité, valeur): {(symbole écrit, valeur écrite, unité écrite): [contexte, …]}}."""
    out = {}
    for ch, h in fragments(rep):
        for sym, val, uni, ctx in lectures(h):
            s, u = _cle(sym, uni)
            # (l'espace fine et l'espace insécable d'un millier se lisent pareil : « 7 860 »)
            out.setdefault((s, u, _nombre(val)), {}).setdefault((sym, val.replace(" ", "\u202f"), uni), []).append(f"{ch} : …{ctx}…")
    return out


def doubles(rep) -> dict:
    return {k: v for k, v in ecritures(rep).items() if len(v) > 1}


# ====================================================================== le symbole BRUT (« VEd », « fub »)
_UNITE_BRUTE = re.compile(r"(?<![A-Za-z])([kM]?N(?:m|mm|cm))(?![A-Za-z])")


@_une_fois
def bruts(h: str) -> list:
    """[(symbole, contexte)] des symboles sans leur indice d'un fragment (« VEd » pour V_Ed) : la règle de l'écran elle-même,
    ``commun.indices`` — ce qu'elle changerait encore est brut ; et une unité de moment sans son point (« kNm/m » : kN·m/m)."""
    t = aplatir(h)
    unites = [(m.group(1), t[max(0, m.start() - 40):m.end() + 24]) for m in _UNITE_BRUTE.finditer(t)]
    exp = t.replace("²", "\x01").replace("³", "\x02").replace("⁰", "\x03")
    return unites + [(m.group(0), t[max(0, m.start() - 40):m.end() + 24]) for m in C._JETON.finditer(exp) if C._est_symbole(m.group(1), m.group(2))]


# Et, sans la liste de l'écran (``commun.SYMBOLES`` : un symbole qu'elle ne connaît pas, « Mmax », « FT,Rd(rangée) », échappait aux
# deux — reprise du 24/12/2026) : le MÊME symbole écrit avec ET sans son indice sur un écran. Un nom (« H2 », « L1 ») ou un mot court
# français (« et », « de ») n'est un symbole que contre une égalité
_INDEXE = re.compile(rf"(?<!\w)([A-Za-z{_GR}])_(\w+(?:,\w+)*)")
_NU = re.compile(rf"(?<![\w^,.'′/-])([A-Za-z{_GR}][A-Za-z0-9{_GR}]{{1,5}}(?:,[A-Za-z0-9]{{1,4}})?)(?![\w'’])")
_MOTS_COURTS = frozenset("de du et en la le les au ou un une des sur par est pas max min mm cm kN ex sa se si ne on à tu es ce nu ma va as".split())


def deux_notations(rep) -> list:
    """[(mot nu, symbole indexé, chemin, contexte)] du même symbole lu des deux façons dans une réponse, hors des dessins (ils ont leur juge)."""
    textes = [(ch, aplatir(h)) for ch, h in fragments(rep) if not re.match(r"/vues/\d+/svg", ch)]
    connus = {m.group(1) + m.group(2): m.group(0) for _ch, t in textes for m in _INDEXE.finditer(t)}
    out = []
    for ch, t in textes:
        for m in _NU.finditer(t):
            mot = m.group(1)
            if mot not in connus:
                continue
            egal = re.match(r" ?[=≤≥]", t[m.end():m.end() + 3]) or re.search(r"[=≤≥] ?$", t[max(0, m.start() - 3):m.start()])
            if egal or not (mot in _MOTS_COURTS or len(mot) == 2 and mot.islower() or re.fullmatch(r"[A-Z]\d+", mot)):
                out.append((mot, connus[mot], ch, t[max(0, m.start() - 40):m.end() + 24]))
    return out


_TIRET = re.compile(r"(?<![\w/.\-])([^\W\d_]{1,3}[\u0300-\u036f]*['′]?_[\w,;⊥∥]*[\w⊥∥])")


@_une_fois
def tirets(h: str) -> list:
    """[(symbole, contexte)] des tirets bas VISIBLES (« d = h − y_G ») : un symbole de la notation interne posé dans la page sans être
    composé (``commun.symb_math`` : y<sub>G</sub>). Les attributs (une infobulle, un chemin) ne sont pas lus ici."""
    if "_" not in (h or ""):
        return []
    t = _html.unescape(re.sub(r"<[^>]+>", " ", _ENLEVER.sub(" ", h)))
    return [(m.group(1), _BLANCS.sub(" ", t[max(0, m.start() - 60):m.end() + 30])) for m in _TIRET.finditer(t)]


# la garde a AUSSI sa propre lecture, qui n'appelle pas la règle de l'écran : à la reprise du 24/12/2026, « 42,5/68438 » et « 63,82/1870 »
# restaient collés parce que la règle prenait « 5/ » pour le jour d'une date — et la garde, qui ne lisait que par elle, ne voyait rien.
# Est pris dans une FORMULE un nombre collé qui suit une opération, une égalité, une parenthèse, ou que suit une opération et un
# nombre, une puissance ; n'en sont pas une date (« 10/11/2026 »), une norme (« DIN 1025/1026 »), les dimensions collées d'un nom
# (« 1000×443 »), une année entre parenthèses (« (2025) »)
_OPERE_AVANT = re.compile(r"[=/×+−√<>≤≥] ?$|\((?=\d)$|\($")
_OPERE_APRES = re.compile(r"^ ?[/×+] ?\d|^[²³⁴]|^ ?= ?[−\d]")
_COLLE = re.compile(r"(?<![\d.,\u202f\w§-])(\d{4,})(?![\d\u202f:\w-])")
_PAS_FORMULE = re.compile(r"(?<![\d,])\d{1,2}/(?:\d{1,2}/)?$|[A-Z]{2,} ?(?:\d+/)*$|\d×$")


def colles(t: str) -> list:
    """[(début, fin)] des nombres d'au moins quatre chiffres collés DANS une formule, lus sans la règle de l'écran."""
    out = []
    for m in _COLLE.finditer(t):
        avant, apres = t[max(0, m.start() - 14):m.start()], t[m.end():m.end() + 6]
        annee = re.fullmatch(r"(?:19|20)\d\d", m.group(1)) and (avant.endswith("(") or apres.startswith(")") or _PAS_FORMULE.search(avant))
        if not annee and not re.search(r"[A-Z]{2,} ?(?:\d+/)*$|\d×$", avant) and not apres.startswith("×") \
                and (_OPERE_AVANT.search(avant) or _OPERE_APRES.match(apres)):
            out.append((m.start(), m.end()))
    return out


@_une_fois
def sans_milliers(h: str) -> list:
    """[(nombre, contexte)] des nombres d'au moins quatre chiffres écrits SANS séparateur de milliers (« 0,04 × 1000 × 200 = 8 000 mm² »
    se lisait de deux façons sur la même ligne) : ce que la règle de l'écran, ``commun.milliers``, grouperait encore (elle laisse une
    norme, une désignation, une date), et ce que la garde lit collé dans une formule sans passer par elle (``colles``)."""
    t = aplatir(h)
    lieux = {m.span(1) for m in C._GRAND.finditer(t) if C._se_groupe(t, m)} | set(colles(t))
    return [(t[a:b], t[max(0, a - 40):b + 24]) for a, b in sorted(lieux)]


# Dans un min() ou un max(), un argument se sépare par « ; » : la virgule est décimale. Quatre écrans écrivaient « max(1 017 − 24,5 ×
# 0,45 − 1 004, 515,29 − … » (« 1 004,515 » ?), les autres et les notes « max(… ; …) » (24/12/2026). Lu sans la règle de l'écran
# (``commun.arguments``) : une virgule suivie d'un espace DANS les parenthèses d'un min ou d'un max.
_VIRGULE = re.compile(r"(?<!\w)(?:max|min) ?\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*?,\s")


@_une_fois
def virgules(h: str) -> list:
    """[contexte] des arguments d'un min ou d'un max séparés par une virgule."""
    t = aplatir(h)
    return [t[max(0, m.start() - 12):m.end() + 24] for m in _VIRGULE.finditer(t)] if "max" in t or "min" in t else []


# ====================================================================== une valeur CALCULÉE aux décimales d'une saisie
_TROP = re.compile(r"(?<![\d,.\w])(\d{1,3}(?:[\u202f ]\d{3})+|\d+),(\d{3,})(?!\d|,\d)")
_FACTEURS = (1, 10, 100, 1000, 1e4, 1e6, .1, .01, .001, 1e-4, 1e-6, .5, 2)


def saisies(etat) -> set:
    """Les nombres de l'état (ce qui est tapé), à chaque facteur d'unité, en clés comparables : ``trop_precises`` ne juge pas une
    saisie relue, ni sa moitié, ni son double."""
    out = set()

    def visite(v, prof=0):
        if prof > 14 or isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            out.add(float(v))
        elif isinstance(v, str):
            if len(v) < 40:
                out.update(float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", v))
        elif isinstance(v, dict):
            for x in v.values():
                visite(x, prof + 1)
        elif isinstance(v, (list, tuple)):
            for x in v:
                visite(x, prof + 1)
    visite(etat)
    return {f"{abs(x) * f:.7g}" for x in out for f in _FACTEURS}


def terme(t: str, i: int, j: int) -> bool:
    """Le nombre ``t[i:j]`` est-il un TERME d'une formule écrite avec ses valeurs (« 44,463 / 58,025 = 76,6 % ») ? Un terme garde
    les chiffres qu'il faut pour refaire le calcul à la main (cinq chiffres significatifs, voulus) ; un RÉSULTAT (« = 10,729 j »),
    une valeur seule dans sa case ou sa phrase, non."""
    # (« |1,8686| × 10⁶ / 11250 » : une valeur absolue au milieu d'une formule)
    return bool(re.search(r"[×/+√(·^]\s*$|[−-]\s*$", t[max(0, i - 4):i]) or re.match(r"\s*(?:\| ?)?(?:[×/+−)^²³]|·\s*10|·\s*[\d(√])", t[j:j + 8]))


@_une_fois
def longs(h: str) -> list:
    """[(nombre, contexte, clé comparable)] des RÉSULTATS d'un fragment écrits avec trois décimales au moins ET cinq chiffres
    significatifs au moins, qui ne sont ni le terme d'une formule (``terme``), ni REPRIS tels quels comme terme d'une autre."""
    t = aplatir(h)
    lus = [(m, bool(terme(t, m.start(), m.end()))) for m in _TROP.finditer(t)]
    termes = {m.group(0) for m, est_terme in lus if est_terme}
    out = []
    for m, est_terme in lus:
        ent, dec = re.sub(r"\D", "", m.group(1)), m.group(2)
        if not est_terme and m.group(0) not in termes and len((ent + dec).lstrip("0")) >= 5:
            out.append((m.group(0), t[max(0, m.start() - 40):m.end() + 24], f"{float(ent + '.' + dec):.7g}"))
    return out


def trop_precises(h: str, connues: set) -> list:
    """``longs``, ceux qui ne sont pas une saisie de l'état (« 95,0018 », « 1 028,571 ») : un résultat ne porte jamais les
    décimales d'une saisie."""
    return [(nb, ctx) for nb, ctx, cle in longs(h) if cle not in connues]
