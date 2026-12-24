# -*- coding: utf-8 -*-
"""La rubrique « BOULONS » de la Bibliothèque Acier (api_web/biblio_acier.py ; docs/site/BIBLIOTHEQUES.md § 2.3,
révision du 01/12/2026). Le moteur est acier/boulonnerie.py (les cotes, la vérification du tableau 3.4, le glissement
du §3.9) sur les fonctions des moteurs d'assemblage (acier/resistances.py : F_t,Rd, F_v,Rd, F_p,C) et leur
bibliothèque (acier/donnees/bibliotheques.json) : ce fichier CHOISIT parmi ce qu'ils nomment, COMPOSE les phrases et
FORMATE les nombres ; les dessins sont dans api_web/dessin_biblio_boulon.py.

L'écran :
- la barre : « Classiques | Précontraints » (Classiques au départ), le plan de cisaillement (dans le filetage ou dans
  la tige : il change F_v,Rd), le tableau montré (« Résistances » : la matrice ; « Dimensions » ; « Classes ») ;
- le cadre : la MATRICE diamètre × classe (le diamètre en ligne, la classe 4.6 · 5.6 · 8.8 · 10.9 en colonne ; en
  précontraint, celles du système : 8.8 et 10.9 en HR, 10.9 en HV) — un clic sur une case choisit le boulon ET la
  classe, js/biblio.js surligne la ligne, la colonne et la case (``axes="lc"``) ; à côté, la FICHE de la case : la vue de
  côté cotée et la vue de tête, les deux résistances et leurs hypothèses, A, A_s, f_yb, f_ub, la référence produit, puis
  l'outil « Vérifier un boulon » (classiques : les trois contrôles du tableau 3.4) ou « Résistance au glissement » (précontraints : §3.9) ;
- « Agrandir la fiche » (le volet) : les deux vues en grand, TOUTES les cotes avec leur source ou la raison d'un
  « non renseignée », les résistances et leurs formules, les contrôles, les sources.

Les adresses d'avant (``?rubrique=boulons&boulon=M20&classe=10.9&vue=classes``) se relisent telles quelles : ``boulon``,
``classe`` et ``vue`` gardent leurs noms et leurs valeurs (« boulons » est la matrice, « classes » le tableau des
classes).
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

from acier import bibliotheques as BQ
from acier import boulonnerie as BO
from acier.soudures import criteres as CR

from . import biblio_acier as BA
from . import biblio_beton as BB
from . import commun as C
from . import dessin_biblio_boulon as DBB

NBSP = C.NBSP
MODES = (("classiques", "Classiques"), ("precontraints", "Précontraints"))
VUES = (("boulons", "Résistances"), ("dimensions", "Dimensions"), ("classes", "Classes"))
PLANS = (("filet", "dans le filetage"), ("tige", "dans la tige"))
BOULON_DEFAUT, CLASSE_DEFAUT = "M16", "8.8"
LONGUEUR_DEFAUT = 80.0
LONGUEUR_MIN, LONGUEUR_MAX = 10.0, 500.0
EFFORT_MAX_TXT = 24                  # un effort illisible est gardé tel quel (borné) dans le champ et l'adresse
# le texte imposé (demande du propriétaire, § 4 « Boulons précontraints »), MOT POUR MOT
TEXTE_PRECONTRAINT = ("Un boulon précontraint est serré de façon contrôlée pour comprimer les pièces. Le frottement entre "
                      "leurs faces reprend le cisaillement jusqu'au glissement. On le choisit notamment lorsqu'un glissement "
                      "de l'assemblage est à limiter en service ou à l'ELU.")
APTITUDE = ("L'aptitude à la précontrainte dépend de l'ensemble vis-écrou-rondelles et de sa mise en œuvre, en plus de la "
            "classe mécanique {}.")            # (les classes du système choisi : « 8.8 ou 10.9 », « 10.9 »)
LEVIER = "F<sub>t,Ed</sub> inclut l'effet de levier quand il existe (§6.2.4)."
LIEN_ASSEMBLAGES = "assemblages"
# les vérifications que le module Assemblages fait et que ce verdict ne couvre pas (ses contrôles, ses règles)
AUTRES_CLASSIQUES = (
    "pression diamétrale F<sub>b,Rd</sub> (tableau 3.4)", "pinces et entraxes (tableau 3.3)",
    "poinçonnement B<sub>p,Rd</sub> (tableau 3.4)", "arrachement de bloc (§3.10.2)",
    "répartition des efforts dans le groupe (excentrement, assemblages longs §3.8)")
AUTRES_PRECONTRAINTS = {
    "B": ("à l'ELU : cisaillement F<sub>v,Ed</sub> ≤ F<sub>v,Rd</sub> (mode « Classiques ») et pression diamétrale "
          "F<sub>v,Ed</sub> ≤ F<sub>b,Rd</sub>", "en traction : F<sub>t,Ed</sub> ≤ F<sub>t,Rd</sub> et poinçonnement "
          "B<sub>p,Rd</sub>", "pinces et entraxes (tableau 3.3)"),
    "C": ("pression diamétrale F<sub>v,Ed</sub> ≤ F<sub>b,Rd</sub>", "section nette ΣF<sub>v,Ed</sub> ≤ N<sub>net,Rd</sub> "
          "(§3.4.1(1) c)", "en traction : F<sub>t,Ed</sub> ≤ F<sub>t,Rd</sub> et poinçonnement B<sub>p,Rd</sub>",
          "pinces et entraxes (tableau 3.3)"),
}
SOURCE_BQ = "d, d_0, A, A_s, d_m, d_w ; f_yb, f_ub, α_v : la bibliothèque des moteurs d'assemblage"
SOURCE_RS = ("EN 1993-1-8:2005 tableau 3.4 : F_t,Rd, F_v,Rd par les fonctions des moteurs d'assemblage ; l'interaction "
             "traction-cisaillement du tableau 3.4 ; γ_M2 des assemblages (ANB)")
# (le nom du paquet s'écrit « bd-warehouse » à l'écran : « bd_warehouse » y deviendrait un indice — pip lit les deux)
SOURCE_COTES = ("Cotes : la bibliothèque des assemblages, et ce que deux tables publiées donnent identique (bd-warehouse 0.4.0, BOSL2 ; "
                "relevé du 01/12/2026) ; sinon « non renseignée »")
SOURCE_GLISSEMENT = ("EN 1993-1-8:2005 §3.9 (F_p,C, F_s,Rd, réduction 0,8 · F_t,Ed) ; γ_M3 = 1,25 et γ_M3,ser = 1,10, ceux des "
                     "moteurs d'assemblage ; k_s = 1,0 pour un trou normal (tableau 3.6)")


# ================================================================================================ les nombres
def kn(x: Optional[float]) -> str:
    """Une résistance ou un effort RÉSULTAT en kN : deux décimales (94,08 ; 141,12)."""
    return C.fr(x, 2)


def saisi(x: Optional[float]) -> str:
    """Un nombre SAISI, écrit tel qu'il a été donné (47,04 ; 98,784 ; 0)."""
    return C.nb(x, 6) if x is not None else ""


def coef(x: Optional[float]) -> str:
    """Un coefficient (γ, k_s, μ) : deux décimales au moins (1,10 ; 1,00 ; 0,30), davantage s'il en a (0,325)."""
    if x is None:
        return ""
    return C.fr(x, 2) if abs(x * 100 - round(x * 100)) < 1e-9 else C.nb(x, 4)


def eta_txt(eta: Optional[float]) -> str:
    """Un taux η (sans unité) : trois décimales, et ASSEZ pour que le nombre écrit et le verdict se lisent ensemble —
    η > 1 s'écrit toujours au-dessus de 1 (1,0003, jamais « 1,000 ») ; η ≤ 1 ne s'écrit jamais au-dessus (arrondi demi
    vers l'extérieur sur la valeur binaire exacte, celui des moteurs)."""
    if eta is None:
        return "—"
    if math.isinf(eta):
        return "∞"
    nd = 3
    while nd < 16 and eta > 1.0 and float(C._fixe(eta, nd)) <= 1.0:
        nd += 1
    return C.fr(eta, nd)


def pct_txt(eta: Optional[float]) -> str:
    """Le même taux en pour cent (une décimale, davantage près de 100 % : la même règle)."""
    if eta is None:
        return "—"
    if math.isinf(eta):
        return "∞ %"
    x, nd = eta * 100.0, 1
    while nd < 14 and eta > 1.0 and float(C._fixe(x, nd)) <= 100.0:
        nd += 1
    return f"{C.fr(x, nd)}{NBSP}%"


# ================================================================================================ les paramètres
def _effort(L: BB.Lecture, cle: str) -> Tuple[Optional[float], str]:
    """Un effort PAR BOULON (kN) : (valeur, texte du champ). Vide → None (en attente) ; 0 est un effort ; un texte qui
    n'est pas un nombre positif ou nul → None, gardé tel quel dans le champ et l'adresse, et dit."""
    v = L.brut.get(cle)
    if v is None or (isinstance(v, str) and not v.strip()):
        L.out[cle] = None
        return None, ""
    x = C.lire_nombre(v)
    if x is None or x < 0:
        t = str(v).strip()[:EFFORT_MAX_TXT]
        L._dit(cle, f"« {t} » n'est pas un effort par boulon (un nombre positif ou nul, en kN) : le verdict reste en attente")
        L.out[cle] = t
        return None, t
    L.out[cle] = x
    return x, saisi(x)


def lire(params: Optional[Dict]) -> Tuple[BB.Lecture, Dict]:
    """Les paramètres de la rubrique relus (chaque illisible reprend son défaut, et le dit) : ``r`` porte les valeurs du
    calcul, ``L.out`` ce que l'adresse garde (les choix des deux modes : on passe de l'un à l'autre sans les perdre)."""
    L = BB.Lecture(params)
    noms = [b["n"] for b in BQ.DB["boulons"]]
    classes = [c["n"] for c in BQ.DB["classes"]]
    mode = L.choix("mode", tuple(k for k, _ in MODES), "classiques")
    pre = mode == "precontraints"
    boulon = L.choix("boulon", noms, BOULON_DEFAUT)
    systeme = L.choix("systeme", tuple(BO.SYSTEMES_PRECONTRAINTS), BO.SYSTEME_DEFAUT)
    # en mode précontraint, les classes du système choisi (HR : 8.8 et 10.9 ; HV : 10.9 seulement) ; une autre classe de la
    # bibliothèque est dite, et celle qui est retenue avec elle — de 8.8 à 10.9, F_p,C monte de 25 %
    brut, permises = L.brut.get("classe"), list(BO.CLASSES_PRECONTRAINTES[systeme]) if pre else classes
    defaut = CLASSE_DEFAUT if CLASSE_DEFAUT in permises else permises[0]
    if brut in classes and brut not in permises:
        norme, sys_ = BO.SYSTEMES_PRECONTRAINTS[systeme]
        L._dit("classe", (f"{brut} n'existe pas en {sys_} ({norme} : {' ou '.join(permises)})" if brut in BO.CLASSES_PRECONTRAINTES[BO.SYSTEME_DEFAUT]
                          else f"{brut} n'est pas précontraignable (8.8 ou 10.9, EN 1993-1-8 §3.1.2)") + f" : {defaut} retenue")
        L.brut = dict(L.brut, classe=defaut)
    classe = L.choix("classe", permises, defaut)
    vue = L.choix("vue", tuple(k for k, _ in VUES), "boulons")
    plan = L.choix("plan", tuple(k for k, _ in PLANS), "filet")
    vis = L.choix("vis", tuple(BO.VIS), BO.VIS_DEFAUT)
    longueur = L.nombre("longueur", LONGUEUR_DEFAUT, LONGUEUR_MIN, LONGUEUR_MAX)
    Fv, Fv_t = _effort(L, "Fv")
    Ft, Ft_t = _effort(L, "Ft")
    categorie = L.choix("categorie", tuple(BO.CATEGORIES), "B")
    trou = L.choix("trou", tuple(BO.TROUS), BO.TROU_DEFAUT)
    ks_saisi = L.nombre("ks", None, 0.1, 1.0, vide=None)
    ks = BO.TROUS[trou][1] if BO.TROUS[trou][1] is not None else ks_saisi
    mu = L.nombre("mu", None, 0.01, 1.0, vide=None)
    nf = L.nombre("nf", 1, 1, 4, entier=True)
    Fvg, Fvg_t = _effort(L, "Fvg")
    Ftg, Ftg_t = _effort(L, "Ftg")
    r = {"mode": mode, "pre": pre, "boulon": boulon, "classe": classe, "vue": vue, "plan": plan, "vis": vis, "longueur": float(longueur),
         "Fv": Fv, "Ft": Ft, "Fv_t": Fv_t, "Ft_t": Ft_t, "categorie": categorie, "trou": trou, "ks": ks, "ks_saisi": ks_saisi,
         "mu": mu, "nf": nf, "Fvg": Fvg, "Ftg": Ftg, "Fvg_t": Fvg_t, "Ftg_t": Ftg_t, "systeme": systeme}
    return L, r


# ================================================================================================ les briques
def _champ(cle: str, libelle: str, valeur: str, unite: str = "", vide: str = "", aide: str = "", cls: str = "") -> str:
    """Un champ numérique du cadre (js/biblio.js règle son paramètre au changement, comme ceux de la barre)."""
    u = f'<span class="u">{unite}</span>' if unite else ""
    ph = f' placeholder="{C.esc(vide)}"' if vide else ""
    t = f' title="{C.esc(aide)}"' if aide else ""
    return (f'<label class="bbl-c{(" " + cls) if cls else ""}"{t}><span class="bbl-cl">{libelle}</span><span class="field">'
            f'<input data-param="{C.esc(cle)}" inputmode="decimal" value="{C.esc(valeur)}"{ph} autocomplete="off">{u}</span></label>')


def _seg(cle: str, libelle: str, valeur: str, options: Sequence[Tuple[str, str]]) -> str:
    """Des segments du cadre, nommés (un ``<div>`` : un ``<label>`` renverrait un clic au premier bouton)."""
    return f'<div class="bbl-c"><span class="bbl-cl">{libelle}</span>{BB._segments(cle, valeur, options)}</div>'


def _statut(cls: str, texte: str) -> str:
    return f'<span class="status {cls}"><span class="dot"></span>{texte}</span>'


def _resistances(r: Dict, nom: str, classe: str) -> Dict:
    return BO.resistances(nom, classe, CR.GAMMA_M2, r["plan"])


# ================================================================================================ les tableaux
def _matrice(r: Dict, classes: Sequence[str]) -> str:
    """La matrice diamètre × classe. Classiques : F_v,Rd (en gras) et F_t,Rd dans chaque case ; précontraints : F_p,C, et
    F_s,Rd quand les données du glissement sont complètes. Chaque case porte le boulon ET la classe qu'un clic règle."""
    pre = r["pre"]
    cl = {c["n"]: c for c in BQ.DB["classes"]}
    if pre:
        tete = (f'<th colspan="{len(classes)}" title="F_p,C = 0,7 · f_ub · A_s (§3.9.1) ; F_s,Rd : catégorie {r["categorie"]}, '
                f'μ, n et k_s de la fiche">F<sub>p,C</sub> · F<sub>s,Rd</sub> · kN</th>')
    else:
        tete = (f'<th colspan="{len(classes)}" title="un plan de cisaillement {dict(PLANS)[r["plan"]]}, γ_M2 = {C.nb(CR.GAMMA_M2, 2)} '
                f'(tableau 3.4)">F<sub>v,Rd</sub> · F<sub>t,Rd</sub> · kN</th>')
    th1 = f'<tr class="r1"><th class="nm" rowspan="2">Boulon<span class="u">A<sub>s</sub> · mm²</span></th>{tete}</tr>'
    th2 = '<tr class="r2">' + "".join(f'<th class="k" title="classe {c} : f_yb = {C.fr(cl[c]["fyb"], 0)} MPa, f_ub = {C.fr(cl[c]["fub"], 0)} MPa">'
                                      f'<b>{c}</b><small>f<sub>ub</sub> {C.fr(cl[c]["fub"], 0)}</small></th>' for c in classes) + "</tr>"
    corps = ""
    for b in BQ.DB["boulons"]:
        n = b["n"]
        on = ' class="on"' if n == r["boulon"] else ""
        cases = ""
        for c in classes:
            sel = {"boulon": n, "classe": c}
            cur = "cur" if (n == r["boulon"] and c == r["classe"]) else ""
            if pre:
                fp = BO.precontrainte(n, c, r["systeme"])
                g = BO.glissement(r["categorie"], fp, r["ks"], r["nf"], r["mu"], None, r["Ftg"])
                bas = kn(g["Fs_Rd"]) if g["Fs_Rd"] is not None else "—"
                cases += BB._td(f'<b>{kn(fp)}</b><small>{bas}</small>', sel, cur, f"{n} {c} : F_p,C = {kn(fp)} kN ; F_s,Rd = {bas} kN")
            else:
                x = _resistances(r, n, c)
                cases += BB._td(f'<b>{kn(x["Fv_Rd"])}</b><small>{kn(x["Ft_Rd"])}</small>', sel, cur,
                                f"{n} {c} : F_v,Rd = {kn(x['Fv_Rd'])} kN ; F_t,Rd = {kn(x['Ft_Rd'])} kN")
        corps += f'<tr{on}><th class="nm">{C.esc(n)}<small>{C.fr(b["As"], 0) if b["As"] == int(b["As"]) else C.fr(b["As"], 1)}</small></th>{cases}</tr>'
    return BB._tableau(th1 + th2, corps, "bib-boulons bbl-mat", axes="lc")


def _cellule_cote(x: Dict, sel: Dict, cur: bool = False) -> str:
    if x["valeur"] is None:
        return BB._td("n.r.", sel, "vide" + (" cur" if cur else ""), f"{x['nom']} : non renseignée — {x['raison']}")
    return BB._td(C.nb(x["valeur"], 2), sel, "cur" if cur else "", f"{x['nom']} — {x['source']}")


def _dimensions(r: Dict) -> str:
    """Le tableau des dimensions (une ligne par boulon) : celles de la bibliothèque des assemblages et les cotes du
    système choisi (ou « n.r. ») ; un clic choisit le boulon (la classe reste)."""
    exemple = BO.cotes(r["boulon"], r["vis"], r["pre"])
    cles = [c["cle"] for c in exemple if c["cle"] != "b"]
    bq = {"A": ("A", "mm²", "section de la tige lisse"), "As": ("A_s", "mm²", "section résistante dans le filetage")}
    th = '<tr><th class="nm">Boulon</th>'
    for c in exemple:
        if c["cle"] == "b":
            continue
        unite = "mm"
        th += BB._th(c["symbole"], unite, f"{c['nom']} ({c['piece']})")
        if c["cle"] == "d0":
            th += "".join(BB._th(s, u, t) for s, u, t in bq.values())
    th += "</tr>"
    corps = ""
    for b in BQ.DB["boulons"]:
        n = b["n"]
        on = ' class="on"' if n == r["boulon"] else ""
        sel = {"boulon": n}
        cs = {c["cle"]: c for c in BO.cotes(n, r["vis"], r["pre"])}
        cases = ""
        for cle in cles:
            cases += _cellule_cote(cs[cle], sel)
            if cle == "d0":
                cases += BB._td(C.fr(b["A"], 1), sel) + BB._td(C.fr(b["As"], 1), sel, "cur" if n == r["boulon"] else "")
        corps += f'<tr{on}><th class="nm">{C.esc(n)}</th>{cases}</tr>'
    return BB._tableau(th, corps, "bib-boulons bbl-dim", axes="l")


def _classes(r: Dict) -> str:
    """Le tableau des classes : f_yb, f_ub, α_v dans le filetage et dans la tige ; un clic choisit la classe (le boulon
    reste). En précontraint, seules celles du système choisi se choisissent (HR : 8.8 et 10.9 ; HV : 10.9)."""
    th = ('<tr><th class="nm">Classe</th>' + BB._th("f_yb", "MPa", "limite d'élasticité du boulon") + BB._th("f_ub", "MPa", "résistance ultime du boulon")
          + BB._th("α_v", "filetage", "coefficient du cisaillement, plan dans le filetage (tableau 3.4)")
          + BB._th("α_v", "tige", "coefficient du cisaillement, plan dans la tige lisse (tableau 3.4) : 0,6 pour toute classe") + "</tr>")
    corps = ""
    for x in BQ.DB["classes"]:
        n = x["n"]
        if r["pre"] and n not in BO.CLASSES_PRECONTRAINTES[r["systeme"]]:
            pourquoi = f"pas en {BO.SYSTEMES_PRECONTRAINTS[r['systeme']][1]}" if n in BO.CLASSES_PRECONTRAINTES[BO.SYSTEME_DEFAUT] else "non précontraignable"
            corps += (f'<tr class="hors"><th class="nm">{C.esc(n)}<small>{pourquoi}</small></th>'
                      + "".join(f'<td class="vide">{v}</td>' for v in (C.fr(x["fyb"], 0), C.fr(x["fub"], 0), C.nb(x["av"], 2), C.nb(BO.ALPHA_V_TIGE, 2))) + "</tr>")
            continue
        on = ' class="on"' if n == r["classe"] else ""
        sel = {"classe": n}
        corps += (f'<tr{on}><th class="nm">{C.esc(n)}</th>{BB._td(C.fr(x["fyb"], 0), sel)}{BB._td(C.fr(x["fub"], 0), sel, "cur" if n == r["classe"] else "")}'
                  f'{BB._td(C.nb(x["av"], 2), sel)}{BB._td(C.nb(BO.ALPHA_V_TIGE, 2), sel)}</tr>')
    return BB._tableau(th, corps, "bib-classes bbl-cla", axes="l")


# ================================================================================================ la fiche
def _valeurs(r: Dict, x: Dict, fp: Optional[float]) -> str:
    """Les valeurs clés de la fiche : A, A_s, f_yb, f_ub, les deux résistances et leurs hypothèses (ou F_p,C)."""
    plan = dict(PLANS)[r["plan"]]
    petites = [("A", f"{C.fr(x['A'], 1)}{NBSP}mm²", "section de la tige lisse"), ("A_s", f"{C.fr(x['As'], 1)}{NBSP}mm²", "section résistante dans le filetage"),
               ("f_yb", f"{C.fr(x['fyb'], 0)}{NBSP}MPa", "limite d'élasticité du boulon"), ("f_ub", f"{C.fr(x['fub'], 0)}{NBSP}MPa", "résistance ultime du boulon")]
    res = [("F_t,Rd", f"{kn(x['Ft_Rd'])}{NBSP}kN", f"traction : 0,9 · f<sub>ub</sub> · A<sub>s</sub> / γ<sub>M2</sub>, γ<sub>M2</sub> = {C.fr(x['gamma_M2'], 2)}"),
           ("F_v,Rd", f"{kn(x['Fv_Rd'])}{NBSP}kN", f"cisaillement, 1 plan {plan} : α<sub>v</sub> = {C.nb(x['alpha_v'], 2)}, "
                                                    f"{C.symb_math(x['aire_nom'])} = {C.fr(x['aire'], 1)}{NBSP}mm²")]
    if r["pre"]:
        res.insert(0, ("F_p,C", f"{kn(fp)}{NBSP}kN", "précontrainte : 0,7 · f<sub>ub</sub> · A<sub>s</sub>"))
    return ('<dl class="bbl-v">' + "".join(f'<div title="{C.esc(t)}"><dt>{C.symb_math(s)}</dt><dd>{v}</dd></div>' for s, v, t in petites)
            + "".join(f'<div class="res"><dt>{C.symb_math(s)}</dt><dd><b>{v}</b><small>{h}</small></dd></div>' for s, v, h in res) + "</dl>")


def _serie(r: Dict) -> str:
    if r["pre"]:
        norme, sys_ = BO.SYSTEMES_PRECONTRAINTS[r["systeme"]]
        return f"Ensemble précontraignable {norme} ({sys_}) · {BO.FILETAGE}"
    v = BO.VIS[r["vis"]]
    return f"{v[0]} ({v[1]}) · écrou {BO.ECROU[0]} · rondelle {BO.RONDELLE[0]} · {BO.FILETAGE}"


# les mots de l'outil « Vérifier un boulon » ; la rubrique « Résistance des barres » emploie le MÊME outil pour une tige
# filetée (api_web/biblio_barres.py, ``SUJET_TIGE``) : un composant, ses mots changent
SUJET_BOULON = {"titre": "Vérifier un boulon", "par": "par boulon", "PAR": "PAR BOULON", "ok": "Boulon conforme", "nok": "Boulon non conforme",
                "seul": "Ce verdict ne porte que sur le boulon", "aide_v": "effort de cisaillement par boulon, sur son plan, ELU",
                "aide_t": "effort de traction par boulon, ELU, effet de levier compris"}


def _verifier(r: Dict, x: Dict, sujet: Optional[Dict] = None) -> Tuple[str, Dict]:
    """L'outil « Vérifier un boulon » (classiques) : les deux efforts par boulon, les trois contrôles du tableau 3.4
    séparés avec leurs valeurs substituées, le taux gouvernant et un verdict limité au boulon. ``sujet`` : ses mots
    (``SUJET_BOULON`` par défaut ; une tige filetée a les siens)."""
    s = SUJET_BOULON if sujet is None else sujet
    v = BO.verifier(r["Fv"], r["Ft"], x["Fv_Rd"], x["Ft_Rd"])
    Fv, Ft = r["Fv"], r["Ft"]
    c = {k["cle"]: k for k in v["controles"]}
    fvr, ftr = kn(x["Fv_Rd"]), kn(x["Ft_Rd"])

    def ligne(cle: str, nom: str, formule: str, valeurs: str) -> str:
        """Un contrôle sur deux lignes : son nom, η et le verdict ; puis la formule et ses valeurs remplacées."""
        k = c[cle]
        etat = "att" if k["eta"] is None else ("ok" if k["ok"] else "nok")
        verdict = "en attente" if k["eta"] is None else ("≤ 1 · vérifié" if k["ok"] else "&gt; 1 · dépassé")
        gov = " gov" if v["gouvernant"] == cle else ""
        return (f'<tr class="{etat}{gov}" data-controle="{cle}"><th>{nom}</th><td class="eta">{eta_txt(k["eta"])}</td><td class="vd">{verdict}</td></tr>'
                f'<tr class="fo {etat}{gov}"><td colspan="3"><span>{formule}</span>{" <span class=va>= " + valeurs + "</span>" if valeurs else ""}</td></tr>')
    i1 = None if Fv is None else Fv / x["Fv_Rd"]
    i2 = None if Ft is None else Ft / (BO.K_VT * x["Ft_Rd"])
    k14 = C.nb(BO.K_VT, 2)
    lignes = (ligne("cisaillement", "Cisaillement", "F<sub>v,Ed</sub> / F<sub>v,Rd</sub>", f"{saisi(Fv)} / {fvr}" if Fv is not None else "")
              + ligne("traction", "Traction", "F<sub>t,Ed</sub> / F<sub>t,Rd</sub>", f"{saisi(Ft)} / {ftr}" if Ft is not None else "")
              + ligne("interaction", "Interaction", f"F<sub>v,Ed</sub> / F<sub>v,Rd</sub> + F<sub>t,Ed</sub> / ({k14} · F<sub>t,Rd</sub>)",
                      f"{saisi(Fv)} / {fvr} + {saisi(Ft)} / ({k14} × {ftr}) = {eta_txt(i1)} + {eta_txt(i2)}" if (Fv is not None and Ft is not None) else ""))
    noms = {"cisaillement": "cisaillement", "traction": "traction", "interaction": "interaction"}
    if v["etat"] == "attente":
        manque = " et ".join(m for m, e in (("F<sub>v,Ed</sub>", Fv), ("F<sub>t,Ed</sub>", Ft)) if e is None)
        verdict = (f'{_statut("c", "En attente")}<span>Saisir {manque} ({s["par"]}, en kN ; 0 est admis) : le verdict attend les deux '
                   "efforts.</span>")
    else:
        niv = C.niveau(v["eta"])
        txt = s["ok"] if v["etat"] == "ok" else s["nok"]
        verdict = (f'{_statut(niv, txt)}<span>Taux gouvernant : <b>{eta_txt(v["eta"])}</b> ({pct_txt(v["eta"])}), '
                   f'{noms[v["gouvernant"]]}.</span>')
    autres = "".join(f"<li>{a}</li>" for a in AUTRES_CLASSIQUES)
    # le verdict d'abord (il se voit sans faire défiler la fiche), puis les trois contrôles séparés
    ctl = f'<div class="bbl-vd">{verdict}</div><table class="bbl-ctl"><tbody>{lignes}</tbody></table>'
    v["html_controles"] = ctl
    html_ = (f'<section class="bbl-outil" aria-label="{s["titre"]}"><div class="bbl-oh">{C.icon("calculator")}<b>{s["titre"]}</b>'
             f'<span>EN 1993-1-8:2005, tableau 3.4 · 1 plan {dict(PLANS)[r["plan"]]} · efforts {s["PAR"]}, même combinaison ELU</span></div>'
             f'<div class="bbl-in">{_champ("Fv", "F<sub>v,Ed</sub>", r["Fv_t"], "kN", "à saisir", s["aide_v"])}'
             f'{_champ("Ft", "F<sub>t,Ed</sub>", r["Ft_t"], "kN", "à saisir", s["aide_t"])}</div>'
             f'<p class="bbl-note">{LEVIER}</p>'
             f'{ctl}'
             f'<details class="bbl-autres"><summary>{s["seul"]} : les autres vérifications de l\'assemblage</summary>'
             f'<ul>{autres}</ul><a class="btn sm" href="{LIEN_ASSEMBLAGES}">{C.icon("arrow-up-right")}<span>Ouvrir le module Assemblages</span></a></details></section>')
    return html_, v


def _glissement(r: Dict, x: Dict, fp: float) -> Tuple[str, Dict]:
    """L'outil « Résistance au glissement » (précontraints) : la catégorie, le trou (k_s), μ, n, les efforts de l'état
    limite de la catégorie ; F_p,C, le coefficient partiel, F_s,Rd (avec la réduction sous traction), le taux, le
    statut — « À compléter » tant qu'une donnée de frottement ou de géométrie manque."""
    cat = r["categorie"]
    g = BO.glissement(cat, fp, r["ks"], r["nf"], r["mu"], r["Fvg"], r["Ftg"])
    ser = ",ser" if cat == "B" else ""
    gam = f"γ<sub>M3{ser}</sub>"
    Fv_s, Ft_s = f"F<sub>v,Ed{ser}</sub>", f"F<sub>t,Ed{ser}</sub>"
    Fs_s = f"F<sub>s,Rd{ser}</sub>"
    trous = [(k, (f"{t} (k_s = {coef(ks)})" if ks is not None else t)) for k, (t, ks) in BO.TROUS.items()]
    champs = (_seg("categorie", "Catégorie", cat, (("B", "B · ELS"), ("C", "C · ELU")))
              + f'<label class="bbl-c"><span class="bbl-cl">Trou</span>{BB._select("trou", r["trou"], trous)}</label>'
              + (_champ("ks", "k<sub>s</sub>", saisi(r["ks_saisi"]), "", "tableau 3.6", "k_s du tableau 3.6 de l'EN 1993-1-8 pour ce trou")
                 if BO.TROUS[r["trou"]][1] is None else "")
              + _champ("mu", "μ", saisi(r["mu"]), "", "à saisir", "coefficient de glissement du traitement justifié des surfaces")
              + _champ("nf", "n", saisi(r["nf"]), "plan" + ("s" if (r["nf"] or 0) > 1 else ""), "", "nombre de plans de frottement")
              + _champ("Fvg", Fv_s, r["Fvg_t"], "kN", "à saisir", f"effort de cisaillement par boulon, {BO.CATEGORIES[cat]}")
              + _champ("Ftg", Ft_s, r["Ftg_t"], "kN", "à saisir", f"traction concomitante par boulon, {BO.CATEGORIES[cat]} (0 sans traction)"))
    ks_txt = coef(g["k_s"]) if g["k_s"] is not None else "k<sub>s</sub>"
    mu_txt = coef(g["mu"]) if g["mu"] is not None else "μ"
    n_txt = saisi(g["n"]) if g["n"] is not None else "n"
    lignes = [(f"F<sub>p,C</sub>", "précontrainte", "0,7 · f<sub>ub</sub> · A<sub>s</sub>",
               f"0,7 × {C.fr(x['fub'], 0)} × {C.nb(x['As'], 1)} / 1000", f"{kn(fp)}{NBSP}kN"),
              (gam, f"coefficient partiel, catégorie {cat} ({BO.CATEGORIES[cat]})", "EN 1993-1-8 tableau 2.1", "", coef(g["gamma"]))]
    if g["etat"] == "completer":
        lignes.append((Fs_s, "résistance au glissement", f"k<sub>s</sub> · n · μ · F<sub>p,C</sub> / {gam}", "", "à compléter"))
    else:
        lignes.append((Fs_s, "sans traction", f"k<sub>s</sub> · n · μ · F<sub>p,C</sub> / {gam}",
                       f"{ks_txt} × {n_txt} × {mu_txt} × {kn(fp)} / {coef(g['gamma'])}", f"{kn(g['Fs_Rd_0'])}{NBSP}kN"))
        if r["Ftg"]:
            red = C.nb(BO.K_GLISSEMENT_TRACTION, 2)
            lignes.append((Fs_s, f"avec {Ft_s} = {saisi(r['Ftg'])} kN", f"k<sub>s</sub> · n · μ · (F<sub>p,C</sub> − {red} · {Ft_s}) / {gam}",
                           f"{ks_txt} × {n_txt} × {mu_txt} × ({kn(fp)} − {red} × {saisi(r['Ftg'])}) / {coef(g['gamma'])}", f"{kn(g['Fs_Rd'])}{NBSP}kN"))
    if g["eta"] is not None:
        lignes.append(("η", "taux", f"{Fv_s} / {Fs_s}", f"{saisi(r['Fvg'])} / {kn(g['Fs_Rd'])}", eta_txt(g["eta"])))
    corps = "".join(f'<tr><th>{s}</th><td class="nm">{n}</td><td class="eta">{val}</td></tr>'
                    f'<tr class="fo"><td colspan="3"><span>{f}</span>{" <span class=va>= " + v + "</span>" if v else ""}</td></tr>'
                    for s, n, f, v, val in lignes)
    if g["etat"] == "completer":
        manque = ", ".join(C.symb_math(m) for m in g["manques"])
        verdict = f'{_statut("c", "À compléter")}<span>Donnée de frottement ou de géométrie manquante : {manque}.</span>'
    elif g["etat"] == "attente":
        manque = " et ".join(s for s, e in ((Fv_s, r["Fvg"]), (Ft_s, r["Ftg"])) if e is None)
        verdict = f'{_statut("c", "En attente")}<span>Saisir {manque} (par boulon, en kN ; 0 est admis).</span>'
    else:
        niv = C.niveau(g["eta"])
        verdict = (f'{_statut(niv, "Glissement vérifié" if g["etat"] == "ok" else "Glissement non vérifié")}'
                   f'<span>Taux : <b>{eta_txt(g["eta"])}</b> ({pct_txt(g["eta"])}), catégorie {cat} ({BO.CATEGORIES[cat]}).</span>')
    autres = "".join(f"<li>{a}</li>" for a in AUTRES_PRECONTRAINTS[cat])
    ctl = f'<div class="bbl-vd">{verdict}</div><table class="bbl-ctl bbl-gl"><tbody>{corps}</tbody></table>'
    g["html_controles"] = ctl
    html_ = (f'<section class="bbl-outil" aria-label="Résistance au glissement"><div class="bbl-oh">{C.icon("calculator")}<b>Résistance au glissement</b>'
             f'<span>EN 1993-1-8:2005 §3.9 · catégorie {cat} ({BO.CATEGORIES[cat]})</span></div>'
             f'<div class="bbl-in">{champs}</div>'
             f'{ctl}'
             f'<details class="bbl-autres"><summary>Les autres vérifications requises (tableau 3.2) et l\'assemblage</summary>'
             f'<ul>{autres}</ul><a class="btn sm" href="{LIEN_ASSEMBLAGES}">{C.icon("arrow-up-right")}<span>Ouvrir le module Assemblages</span></a></details></section>')
    return html_, g


COURT = "L courte pour ce serrage : les pièces sont tracées à 0,6·d (convention de dessin)."


def marquage(r: Dict) -> List[str]:
    """Le MARQUAGE de la tête (la vue de dessus), comme sur une vraie tête de vis : la désignation et la classe choisies
    — la case de la matrice — et, pour un ensemble précontraint, la marque de son système (HR, HV) devant la classe."""
    return [r["boulon"], f'{r["systeme"].upper()} {r["classe"]}' if r["pre"] else r["classe"]]


def _legende_cote(r: Dict, cotes: List[Dict]) -> str:
    """La légende de la vue de côté agrandie : la longueur, le plan, les conventions du dessin (``DBB.serrage``)."""
    S = DBB.serrage(cotes, r["longueur"])
    notes = [f'L = {C.nb(r["longueur"], 1)} mm', f'plan de cisaillement {dict(PLANS)[r["plan"]]}', "pièces serrées coupées au droit du trou",
             "vis filetée jusque sous la tête (ISO 4017)" if (r["vis"] == "4017" and not r["pre"])
             else "partie filetée tracée en schéma (longueur filetée b non renseignée)"]
    if S["court"]:
        notes.append("L courte pour ce serrage : pièces tracées à 0,6·d")
    if S["rompu"]:
        notes.append("grande épaisseur serrée rompue (la cote L reste vraie)")
    return "Vue de côté — " + " ; ".join(notes)


def _fiche_html(r: Dict, x: Dict, cotes: List[Dict], outil: str, fp: Optional[float]) -> str:
    """La fiche de la case choisie, à côté de la matrice : en-tête, options du dessin, les deux vues, les valeurs, la
    référence, l'outil."""
    nom, classe = r["boulon"], r["classe"]
    schema = DBB.proportions(cotes)["schema"]
    opts = ""
    if r["pre"]:
        opts += _seg("systeme", "Système", r["systeme"], [(k, f"{v[0]} · {v[1][-2:]}") for k, v in BO.SYSTEMES_PRECONTRAINTS.items()])
    else:
        opts += _seg("vis", "Vis", r["vis"], [(k, v[0]) for k, v in BO.VIS.items()])
    opts += _champ("longueur", "L", C.nb(r["longueur"], 1), "mm", "", "longueur sous tête de la vis (le dessin et la référence)")
    avert = ""
    if not r["pre"] and r["vis"] == "4017" and r["plan"] == "tige":
        avert = (f'<div class="bib-av">{C.icon("triangle-alert")}<span>Une vis ISO 4017 est filetée jusque sous la tête : son plan de '
                 "cisaillement passe dans le filetage. F<sub>v,Rd</sub> est calculé ici pour un plan dans la tige, comme demandé.</span></div>")
    # (précontraints) le texte imposé et l'aptitude de l'ensemble, en tête de la fiche, sur toute sa largeur
    aptitude = APTITUDE.format(" ou ".join(BO.CLASSES_PRECONTRAINTES[r["systeme"]]))
    intro = (f'<div class="bbl-intro"><p class="bbl-txt">{TEXTE_PRECONTRAINT}</p><p class="bbl-note">{aptitude}</p></div>'
             if r["pre"] else "")
    nr = list(dict.fromkeys(c["symbole"] for c in cotes if c["valeur"] is None and c["cle"] != "b"))
    note = (f'<p class="bbl-schema">Schéma : {", ".join(C.symb_math(s) for s in nr)} non renseignée{"s" if len(nr) > 1 else ""} '
            f'pour ce système, tracée{"s" if len(nr) > 1 else ""} aux proportions de principe (le détail : « Agrandir la fiche »).</p>') if schema else ""
    if DBB.serrage(cotes, r["longueur"])["court"]:
        note += f'<p class="bbl-schema">{COURT}</p>'
    return (f'<aside class="bbl-f" aria-label="Fiche du boulon">'
            f'<div class="bbl-fh"><div><b>{C.esc(nom)} · classe {C.esc(classe)}</b><span>{C.esc(_serie(r))}</span></div>'
            f'<button type="button" class="btn sm" data-pourquoi="1">{C.icon("maximize-2")}<span>Agrandir la fiche</span></button></div>'
            f'{intro}<div class="bbl-fc"><div class="bbl-fd"><div class="bbl-fo">{opts}</div>'
            f'<figure class="bbl-cote">{DBB.vue_cote("bbl_cote", cotes, r["longueur"], r["vis"], r["plan"])}</figure>'
            f'<figure class="bbl-tete">{DBB.vue_tete("bbl_tete", cotes, marquage=marquage(r))}</figure>{note}</div>'
            f'<div class="bbl-fx">{_valeurs(r, x, fp)}'
            f'<p class="bbl-ref"><b>Référence</b> {C.esc(BO.reference(nom, classe, r["vis"], r["longueur"], r["pre"], r["systeme"]))}</p>'
            f'{avert}{outil}</div></div></aside>')


# ================================================================================================ « Agrandir la fiche »
def _cotes_table(cotes: List[Dict]) -> str:
    lignes = ""
    for c in cotes:
        if c["valeur"] is None:
            val, regle = "non renseignée", C.esc(c["raison"])
            cls = ' class="nr"'
        else:
            val, regle, cls = f'{C.nb(c["valeur"], 2)} <span class="u">mm</span>', C.symb_math(c["source"]), ""
        lignes += (f'<tr{cls}><td class="s">{C.symb_math(c["symbole"])}</td><td class="nm">{C.esc(c["nom"])} <small>({C.esc(c["piece"])})</small></td>'
                   f'<td class="n">{val}</td><td class="rg">{regle}</td></tr>')
    return f'<table class="bib-pq-t bbl-cotes"><tbody>{lignes}</tbody></table>'


def _pourquoi(r: Dict, x: Dict, cotes: List[Dict], termes: List[Dict], controles: str, sources: Sequence[str]) -> str:
    nom, classe = r["boulon"], r["classe"]
    marque = marquage(r)
    des = (f'<div class="bbl-pq-des"><figure>{DBB.vue_cote("bbl_cote_g", cotes, r["longueur"], r["vis"], r["plan"], grand=True)}'
           f'<figcaption>{C.esc(_legende_cote(r, cotes))}</figcaption></figure>'
           f'<figure>{DBB.vue_tete("bbl_tete_g", cotes, grand=True, marquage=marque)}'
           f'<figcaption>Vue de tête — marquage « {C.esc(" · ".join(marque))} » ; tige d et trou d<sub>0</sub> en tirets (cachés)</figcaption></figure></div>')
    t = ""
    for x_ in termes:
        vt = C.esc(BB._valeur_txt(x_["valeur"], x_.get("unite", ""), 2))
        u = f' <span class="u">{C.esc(x_.get("unite", ""))}</span>' if x_.get("unite") else ""
        maj = ' class="maj"' if x_["nom"].isupper() else ""
        t += (f'<tr{maj}><td class="s">{C.symb_math(x_["symbole"])}</td><td class="nm">{C.esc(x_["nom"].capitalize() if x_["nom"].isupper() else x_["nom"])}</td>'
              f'<td class="n">{vt}{u}</td><td class="rg">{C.esc(x_["regle"])}</td></tr>')
    src = BB._sources(*BA._symboles(sources))
    return (BA._tete_fiche(f"{C.esc(nom)} · classe {C.esc(classe)} — fiche complète", C.esc(_serie(r)))
            + f'<div class="bib-pq-b">{des}<h4 class="bbl-h">Toutes les cotes</h4>{_cotes_table(cotes)}'
            f'<p class="bbl-ref"><b>Référence</b> {C.esc(BO.reference(nom, classe, r["vis"], r["longueur"], r["pre"], r["systeme"]))}</p>'
            f'<h4 class="bbl-h">Résistances</h4><table class="bib-pq-t"><tbody>{t}</tbody></table>'
            f'{controles}<div class="bib-pq-s">{src}</div></div>')


# ================================================================================================ la rubrique
def rendre(params: Optional[Dict], hote: str = "page") -> Dict:
    L, r = lire(params)
    p = L.out
    nom, classe = r["boulon"], r["classe"]
    classes = list(BO.CLASSES_PRECONTRAINTES[r["systeme"]]) if r["pre"] else [c["n"] for c in BQ.DB["classes"]]
    x = _resistances(r, nom, classe)
    cotes = BO.cotes(nom, r["vis"], r["pre"])
    fp = BO.precontrainte(nom, classe, r["systeme"]) if r["pre"] else None
    # la barre : le mode, le plan de cisaillement (classiques : il change F_v,Rd), le tableau montré
    barre = BB._barre(BA._bloc("Boulons", BB._segments("mode", r["mode"], MODES))
                      + ("" if r["pre"] else BA._bloc("Plan de cisaillement", BB._segments("plan", r["plan"], PLANS),
                                                      "un plan : dans le filetage (A_s, α_v de la classe) ou dans la tige lisse (A, α_v = 0,6) — tableau 3.4"))
                      + BA._bloc("Tableau", BB._segments("vue", r["vue"], VUES)))
    if r["vue"] == "dimensions":
        table = _dimensions(r)
    elif r["vue"] == "classes":
        table = _classes(r)
    else:
        table = _matrice(r, classes)
    if r["pre"]:
        outil, res = _glissement(r, x, fp)
    else:
        outil, res = _verifier(r, x)
    legende = ("Une case : F<sub>p,C</sub> (en gras) et F<sub>s,Rd</sub> pour les données du glissement de la fiche. Un clic choisit le boulon et la classe."
               if r["pre"] else
               f"Une case : F<sub>v,Rd</sub> (en gras, 1 plan {dict(PLANS)[r['plan']]}) et F<sub>t,Rd</sub>, γ<sub>M2</sub> = {C.nb(CR.GAMMA_M2, 2)}. "
               "Un clic choisit le boulon et la classe.") if r["vue"] == "boulons" else (
        "Une ligne choisit le boulon ; « n.r. » : cote non renseignée pour ce système (le détail au survol)." if r["vue"] == "dimensions"
        else "Une ligne choisit la classe.")
    tableau = (f'<div class="bbl"><div class="bbl-g"><div class="bbl-t">{table}<p class="bbl-leg">{legende}</p></div>'
               f'{_fiche_html(r, x, cotes, outil, fp)}</div></div>')
    # la justification (« Agrandir la fiche ») et la fiche figée
    termes = [
        {"symbole": "d", "nom": "diamètre nominal", "valeur": float(BO.boulon(nom)["d"]), "unite": "mm", "regle": "bibliotheques.json"},
        {"symbole": "A", "nom": "section de la tige lisse", "valeur": x["A"], "unite": "mm²", "regle": "bibliotheques.json"},
        {"symbole": "A_s", "nom": "section résistante dans le filetage", "valeur": x["As"], "unite": "mm²", "regle": "bibliotheques.json"},
        {"symbole": "f_yb", "nom": f"limite d'élasticité, classe {classe}", "valeur": x["fyb"], "unite": "MPa", "regle": "bibliotheques.json"},
        {"symbole": "f_ub", "nom": f"résistance ultime, classe {classe}", "valeur": x["fub"], "unite": "MPa", "regle": "bibliotheques.json"},
        {"symbole": "α_v", "nom": f"coefficient du cisaillement, plan {dict(PLANS)[r['plan']]}", "valeur": x["alpha_v"], "unite": "",
         "regle": "classe (bibliotheques.json), tableau 3.4" if r["plan"] == "filet" else "0,6 pour toute classe, tableau 3.4"},
        {"symbole": "γ_M2", "nom": "coefficient partiel des assemblages", "valeur": CR.GAMMA_M2, "unite": "", "regle": "ANB"},
        {"symbole": "F_t,Rd", "nom": "RÉSISTANCE À LA TRACTION", "valeur": x["Ft_Rd"], "unite": "kN",
         "regle": f"0,9 · f_ub · A_s / γ_M2 = 0,9 × {C.fr(x['fub'], 0)} × {C.nb(x['As'], 1)} / {C.nb(CR.GAMMA_M2, 2)} — tableau 3.4"},
        {"symbole": "F_v,Rd", "nom": "RÉSISTANCE AU CISAILLEMENT PAR PLAN", "valeur": x["Fv_Rd"], "unite": "kN",
         "regle": f"α_v · f_ub · {x['aire_nom']} / γ_M2 = {C.nb(x['alpha_v'], 2)} × {C.fr(x['fub'], 0)} × {C.nb(x['aire'], 1)} / {C.nb(CR.GAMMA_M2, 2)} "
                  f"— tableau 3.4"},
    ]
    sources = [SOURCE_BQ, SOURCE_RS, SOURCE_COTES] + ([SOURCE_GLISSEMENT] if r["pre"] else [])
    if r["pre"]:
        termes.append({"symbole": "F_p,C", "nom": "PRÉCONTRAINTE", "valeur": fp, "unite": "kN",
                       "regle": f"0,7 · f_ub · A_s = 0,7 × {C.fr(x['fub'], 0)} × {C.nb(x['As'], 1)} / 1000 — §3.9.1(2), acier/resistances.Fp_C"})
        termes.append({"symbole": "γ_M3,ser" if r["categorie"] == "B" else "γ_M3", "nom": f"coefficient partiel du glissement, catégorie {r['categorie']}",
                       "valeur": res["gamma"], "unite": "", "regle": "les moteurs d'assemblage (g_M3s, g_M3) — EN 1993-1-8 tableau 2.1"})
        if res["Fs_Rd"] is not None:
            red = C.nb(BO.K_GLISSEMENT_TRACTION, 2)
            termes.append({"symbole": "F_s,Rd,ser" if r["categorie"] == "B" else "F_s,Rd", "nom": "RÉSISTANCE AU GLISSEMENT", "valeur": res["Fs_Rd"], "unite": "kN",
                           "regle": f"k_s · n · μ · (F_p,C − {red} · F_t,Ed) / γ_M3 = {coef(res['k_s'])} × {saisi(res['n'])} × {coef(res['mu'])} × "
                                    f"({kn(fp)} − {red} × {saisi(r['Ftg'] or 0.0)}) / {coef(res['gamma'])} — §3.9, acier/boulonnerie.Fs_Rd"})
    else:
        for k in res["controles"]:
            if k["eta"] is not None:
                termes.append({"symbole": "η", "nom": f"contrôle : {k['cle']}", "valeur": k["eta"], "unite": "",
                               "regle": ("≤ 1 · vérifié" if k["ok"] else "> 1 · dépassé") + " — tableau 3.4"})
    # les contrôles et le verdict tels que la fiche les montre (sans les champs), repris dans « Agrandir la fiche »
    controles = (f'<h4 class="bbl-h">{"Glissement" if r["pre"] else "Vérification du boulon"}</h4>'
                 f'<div class="bbl-pq-ctl">{res["html_controles"]}</div>')
    # la bande : F_v,Rd (classiques) ; F_s,Rd ou F_p,C (précontraints)
    if r["pre"]:
        if res["Fs_Rd"] is not None:
            val, unite, sym, nomv = kn(res["Fs_Rd"]), "kN", f"F<sub>s,Rd{',ser' if r['categorie'] == 'B' else ''}</sub>", "résistance au glissement"
        else:
            val, unite, sym, nomv = "—", "kN", f"F<sub>s,Rd{',ser' if r['categorie'] == 'B' else ''}</sub>", "résistance au glissement : à compléter (" + ", ".join(res["manques"]) + ")"
        phrase = (f"{C.esc(nom)} classe {C.esc(classe)} · F<sub>p,C</sub> = {kn(fp)}{NBSP}kN · catégorie {r['categorie']} "
                  f"({BO.CATEGORIES[r['categorie']]}), γ<sub>M3{',ser' if r['categorie'] == 'B' else ''}</sub> = {coef(res['gamma'])}"
                  + (f" · μ = {coef(r['mu'])}" if r["mu"] is not None else "") + f" · {saisi(r['nf'])} plan{'s' if (r['nf'] or 0) > 1 else ''} de frottement")
        fiche_val = res["Fs_Rd"]
        fiche_sym = "F_s,Rd"
    else:
        val, unite, sym, nomv = kn(x["Fv_Rd"]), "kN", "F<sub>v,Rd</sub>", f"résistance au cisaillement, 1 plan {dict(PLANS)[r['plan']]}"
        phrase = (f"{C.esc(nom)} classe {C.esc(classe)} · F<sub>t,Rd</sub> = {kn(x['Ft_Rd'])}{NBSP}kN · F<sub>v,Rd</sub> = {kn(x['Fv_Rd'])}{NBSP}kN "
                  f"(α<sub>v</sub> = {C.nb(x['alpha_v'], 2)}, {C.symb_math(x['aire_nom'])} = {C.fr(x['aire'], 1)}{NBSP}mm²) · "
                  f"d<sub>0</sub> = {C.fr(BO.boulon(nom)['d0'], 0)}{NBSP}mm · γ<sub>M2</sub> = {C.nb(CR.GAMMA_M2, 2)}")
        fiche_val = x["Fv_Rd"]
        fiche_sym = "F_v,Rd"
    # le verdict de l'outil, quand il est rendu, aussi dans la bande (elle reste à l'écran quand la fiche défile)
    if res["etat"] in ("ok", "nok"):
        quoi = "glissement" if r["pre"] else "boulon"
        phrase += (f" · <b>{'vérifié' if res['etat'] == 'ok' else 'non vérifié'} ({quoi})</b> : η = {eta_txt(res['eta'])}"
                   + ("" if r["pre"] else f", {res['gouvernant']}"))
    bande = BA._bande(val, unite, sym, nomv, phrase, bouton=("maximize-2", "Agrandir la fiche"))
    pourquoi = _pourquoi(r, x, cotes, termes, controles, sources)
    fiche = BA._fiche(f"Boulon {nom} {classe}" + (" précontraint" if r["pre"] else ""), fiche_sym, fiche_val, "kN", p, termes,
                      [BB._texte_brut(s) for s in BA._symboles(sources)], texte=val, phrase=phrase)
    return {"titre": "Boulons", "barre": barre, "tableau": tableau, "bande": bande, "pourquoi": pourquoi,
            "sources": BB._sources(*BA._symboles(sources)), "fiche": fiche, "params": p, "message": L.message()}
