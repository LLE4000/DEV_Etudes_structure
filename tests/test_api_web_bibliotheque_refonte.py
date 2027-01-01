# -*- coding: utf-8 -*-
"""La REFONTE du 01/12/2026 de la Bibliothèque Béton armé (docs/site/BIBLIOTHEQUES.md § 2.2, révision du 01/12/2026),
vérifiée en Python ordinaire. Le contrat commun des rubriques (une case allumée, chaque case rallume la sienne, les
valeurs des moteurs, l'échappement) reste dans tests/test_api_web_bibliotheque.py ; ici, ce que la refonte change :

1. La barre (révision du 31/12/2026) : au-dessus d'un tableau, ce qui en ouvre UN AUTRE et ce qui CHERCHE dedans — rien
   d'autre. Les autres cas de la case cliquée (α_cc et γ_c, γ_s, conditions et part recouverte, base par élément ou par
   mètre) sont dans sa FICHE, tous écrits d'avance, chacun à un clic ; ce qui sert rarement est replié dans « Options » /
   « Hypothèses » (le bouton compte ce qui s'écarte du défaut) ; un nombre hors du tableau se saisit dans sa dernière
   colonne ; un fabricant unique se nomme sans menu.
2. Le tableau choisit : chaque case cliquable porte ce qu'elle règle, la régler l'allume, et la bande dit la valeur
   ÉCRITE dans la case (matrice et fiche concordent) — sur TOUTES les cases des tableaux touchés.
3. La recette de la demande (§ 6) : C30/37 → f_cd 20,0 MPa ; treillis 10/10/100/100 → 785 mm²/m par sens ; 3Ø16 →
   603 mm², Ø12 à 15 cm → 754 mm²/m ; poutre R 30 combinaison 1 → b_min 80 puis a 25 ; Ø 16 C30/37 → 572 calculés,
   580 retenus ; SP 200-4X → 51 kN·m, 42,5 kN·m/m.
4. La base de chaque valeur des bétons (tabulée, calculée, historique) ; les données clés à côté du résultat ; le
   détail du téléphone sous la ligne choisie.
5. Les adresses : les anciennes (paramètres d'une commande retirée compris) rouvrent la même sélection ; l'ancienne
   convention d'un paramètre est lue avant la nouvelle (l'espacement : une clé de colonne, puis un nombre de cm) ; le
   passage d'une vue à l'autre garde les choix encore pertinents ; l'aller-retour par l'adresse rend le même écran.
6. La note : les fiches de chaque vue se relisent strictement (api_web/fiches.relire) ; les cibles ne changent pas.
7. Les pictogrammes des rubriques (Béton armé et Acier) : dessinés pour le métier, au gabarit des icônes du site, tous
   différents ; le menu et la carte de l'accueil montrent les mêmes (une source, api_web/icones.py).
8. Mutations : chacune fait rougir un contrôle ci-dessus.

    /usr/bin/python3.12 tests/test_api_web_bibliotheque_refonte.py
"""
import html
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import biblio_beton as B  # noqa: E402
from api_web import biblio_enrobages as BE  # noqa: E402
from api_web import biblio_hourdis as H  # noqa: E402
from api_web import fiches as FI  # noqa: E402
from api_web import poutre as PO  # noqa: E402
from api_web import routeur as R  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


VAL = re.compile(r'<b class="bib-val">(.*?)<small>(.*?)</small></b>', re.S)
CASES = re.compile(r'<td([^>]*)data-sel="([^"]*)"[^>]*>(.*?)</td>', re.S)
OPT = re.compile(r'<details class="bib-plus bib-opt" data-garde="([^"]+)">(.*?)</details>', re.S)
DETAIL = re.compile(r'<tr class="bib-det">(.*?)</tr>', re.S)


def texte(h: str) -> str:
    """Le texte que l'œil lit : les balises dans un mot (<sub>, <i>, <small>) tombent, les autres séparent."""
    h = re.sub(r"</?(sub|i|small)[^>]*>", "", h)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h)).replace(" ", " ").replace(" ", " ")).strip()


def valeur(o) -> str:
    m = VAL.search(o["bande"])
    return texte(m.group(1)).replace(" ", "") if m else None


def barre(o) -> tuple:
    """(les paramètres de la barre HORS des menus repliés, {menu: ses paramètres})."""
    menus = {g: re.findall(r'data-param="([^"]+)"', c) for g, c in OPT.findall(o["barre"])}
    hors = re.findall(r'data-param="([^"]+)"', OPT.sub("", o["barre"]))
    return hors, menus


def cases(o):
    """[(classes, paramètres, texte)] des cases cliquables du tableau."""
    out = []
    for attrs, sel, contenu in CASES.findall(o["tableau"]):
        m = re.search(r'class="([^"]*)"', attrs)
        out.append(((m.group(1) if m else "").split(), json.loads(html.unescape(sel)), texte(contenu)))
    return out


def allumee(o):
    c = [x for x in cases(o) if "cur" in x[0]]
    return c[0] if len(c) == 1 else None


def en_adresse(p: dict) -> dict:
    """Les paramètres tels que js/bibliotheque.js les écrit dans l'adresse puis les relit : des chaînes, sans « memoire »."""
    return {k: ("true" if v is True else "false" if v is False else str(v)) for k, v in p.items() if v is not None and v != "" and k != "memoire"}


# ============================================================================================ 1. la barre
print("=== 1 · La barre : ce qui en sort, ce qui reste, ce qui se replie")
ATTENDU = (
    # (rubrique, paramètres, au-dessus du tableau (hors menus), {menu: ses paramètres}, ce que règlent les cas de la fiche)
    ("betons", {}, ["groupe"], {}, {"alpha_cc", "gamma_c", "grandeur"}),
    ("betons", {"groupe": "bureau"}, ["groupe"], {}, set()),
    ("aciers", {}, ["vue"], {}, {"gamma_s", "grandeur"}),
    ("aciers", {"vue": "treillis"}, ["vue"], {}, set()),
    ("sections", {}, ["mode", "As_req"], {}, set()),
    ("sections", {"mode": "nappe"}, ["mode", "As_req"], {}, set()),
    ("enrobages", {}, ["onglet"], {}, set()),
    ("enrobages", {"onglet": "tableaux"}, ["onglet", "vue"], {}, set()),
    ("enrobages", {"onglet": "tableaux", "vue": "feu", "feu": "R60"}, ["onglet", "vue", "element", "appuis"], {}, set()),
    ("enrobages", {"onglet": "tableaux", "vue": "feu", "feu": "R60", "element": "dalle"}, ["onglet", "vue", "element", "portee"], {}, set()),
    ("enrobages", {"onglet": "tableaux", "vue": "feu", "feu": "R60", "element": "voile"}, ["onglet", "vue", "element", "porteur"], {}, set()),
    ("enrobages", {"onglet": "tableaux", "vue": "feu", "feu": "R60", "element": "poteau"}, ["onglet", "vue", "element"], {}, set()),
    ("ancrages", {}, ["grandeur"], {"options": ["fyk", "sollicitation", "forme", "c_d", "taux", "p", "soude"]}, {"conditions", "grandeur", "rho1"}),
    ("ancrages", {"grandeur": "l0"}, ["grandeur"], {"options": ["fyk", "sollicitation", "forme", "c_d", "taux", "p", "soude"]}, {"conditions", "grandeur", "rho1"}),
    ("hourdis", {}, ["vue", "profil", "M_Ed", "V_Ed", "chape"], {}, {"base", "grandeur"}),
    ("hourdis", {"vue": "gamme"}, ["vue", "M_Ed", "V_Ed", "chape"], {}, {"base", "carac"}),
)
CHERCHE = {"As_req", "M_Ed", "V_Ed", "chape"}              # ce qui CHERCHE dans le tableau ; le reste en ouvre un autre
TABLE_CAS = re.compile(r'<table class="bib-cas".*?</table>', re.S)
CAS = re.compile(r'<button type="button" data-sel="([^"]*)" aria-pressed="(true|false)">(.*?)</button>', re.S)


def cas_fiche(o) -> list:
    """[(paramètres réglés, choisie, texte)] des cas que la fiche de la case choisie écrit d'avance."""
    return [(json.loads(html.unescape(s)), p == "true", texte(t)) for x in TABLE_CAS.findall(o["bande"]) for s, p, t in CAS.findall(x)]


def ecarts_barres() -> list:
    out = []
    for r, p, dans, menus, fiche in ATTENDU:
        o = B.consulter(r, p)
        hors, m = barre(o)
        regles = {k for s, _, _ in cas_fiche(o) for k in s}
        if hors != dans or m != menus or regles != fiche or (regles - {"grandeur"}) & set(hors):
            out.append((r, p, hors, m, sorted(regles)))
    return out


def choix_sans_tableau() -> list:
    """Les choix de la barre qui n'ouvrent PAS un autre tableau : pour chaque valeur proposée et non choisie, le tableau que
    l'œil lit (ses textes) doit changer. Ce qui cherche (CHERCHE) allume des cases, il n'est pas de ceux-là."""
    out = []
    for r, p, *_ in ATTENDU:
        o = B.consulter(r, p)
        for cle, corps in re.findall(r'<div class="seg" data-param="([^"]+)">(.*?)</div>', OPT.sub("", o["barre"]), re.S):
            for v in re.findall(r'<button type="button" data-valeur="([^"]*)"', corps):
                if texte(B.consulter(r, {**o["params"], cle: html.unescape(v)})["tableau"]) == texte(o["tableau"]):
                    out.append((r, p, cle, v))
    return out


chk(f"les barres de {len(ATTENDU)} vues : ce qui ouvre un autre tableau et ce qui cherche dedans, dans l'ordre ; ce qui sert rarement replié ; les autres cas dans la fiche, jamais aux deux endroits",
    not ecarts_barres(), ecarts_barres()[:3])
chk("chaque choix d'une barre ouvre bien un AUTRE tableau (chaque valeur proposée essayée : ce qui se lit change) ; ce qui reste ne fait que chercher",
    not choix_sans_tableau() and {x for _, _, h, _, _ in ATTENDU for x in h} - CHERCHE == {"groupe", "vue", "mode", "onglet", "element", "appuis", "portee", "porteur", "profil", "grandeur"},
    choix_sans_tableau()[:4])
FICHES = (("betons", {}), ("betons", {"classe": "C50/60", "alpha_cc": "0.85", "gamma_c": "1.2"}), ("betons", {"grandeur": "Ecm"}), ("aciers", {}),
          ("aciers", {"nuance": "B400C", "grandeur": "eps_yd", "gamma_s": "1.5"}), ("ancrages", {}), ("ancrages", {"grandeur": "l0", "phi": "25", "classe": "C40/50", "conditions": "mediocres"}),
          ("ancrages", {"sollicitation": "compression", "taux": "0.5", "fyk": "400"}), ("hourdis", {}), ("hourdis", {"variante": "SP 200-4X", "base": "metre"}),
          ("hourdis", {"vue": "gamme"}), ("hourdis", {"vue": "gamme", "profil": "SP 265", "carac": "M_plage"}))


def ecarts_fiche() -> list:
    """Chaque cas écrit par la fiche, cliqué : la valeur en grand est celle qu'il écrit, lui seul s'allume, et la case du
    tableau se lit pour ce cas (elle commence par la même valeur) — sauf σ_sd/f_yd réduit (« Options ») : le tableau des
    ancrages reste à la pleine contrainte, la fiche seule dit la longueur du taux saisi."""
    out = []
    for r, p in FICHES:
        o = B.consulter(r, p)
        for sel, _, t in cas_fiche(o):
            x = B.consulter(r, {**o["params"], **sel})
            lus = [u for _, on, u in cas_fiche(x) if on]
            c = allumee(x)
            v = t.replace(" ", "")
            if valeur(x) != v or lus != [t] or x["message"] or not c or not (p.get("taux") or c[2].replace(" ", "").startswith(v)):
                out.append((r, p, sel, t, valeur(x), lus, c and c[2]))
    return out


_nf = sum(len(cas_fiche(B.consulter(r, p))) for r, p in FICHES)
chk(f"les {_nf} cas écrits par la fiche de {len(FICHES)} sélections (f_cd et ses quatre couples, f_yd et ε_yd, l_bd et les quatre l_0, par élément et par mètre) : cliquer un cas donne la "
    "valeur qu'il écrit, l'allume, LUI, et la case du tableau se lit pour lui", _nf >= 60 and not ecarts_fiche(), (_nf, ecarts_fiche()[:3]))
o = B.consulter("sections", {"mode": "nappe"})
chk("sections, par mètre : l'espacement n'est plus un menu (ses colonnes sont dans le tableau) mais une saisie libre — la dernière colonne, « autre » —, vide tant qu'une colonne est choisie",
    '<select data-param="espacement"' not in o["barre"] + o["tableau"] and 'data-param="espacement"' not in o["barre"]
    and re.search(r'<b>autre</b><div class="field"><input data-param="espacement" inputmode="decimal" value=""', o["tableau"]) is not None)
o = B.consulter("hourdis", {})
chk("hourdis : un seul fabricant — son nom, son édition et la page avec le résultat, sans menu à choix unique ; les profils en pastilles en vue « Profil »",
    'data-param="fabricant"' not in o["barre"] and re.search(r"Ergon 2018, p. \d+", texte(o["bande"])) is not None
    and re.search(r'<div class="seg" data-param="profil">(<button[^>]*>[^<]+</button>){7}</div>', o["barre"]) is not None)
n_hyp = lambda p: (re.search(r'class="bib-opt-n"[^>]*>(\d+)</b>', B.consulter("enrobages", p)["tableau"]) or [None, "0"])[1]  # noqa: E731
n_opt = lambda p: (re.search(r'class="bib-opt-n"[^>]*>(\d+)</b>', B.consulter("ancrages", p)["barre"]) or [None, "0"])[1]  # noqa: E731
chk("« Hypothèses » (enrobages) compte ce qui s'écarte du défaut : 0, puis 100 ans → 1, puis S5 imposée, granulat 40 → 3",
    n_hyp({}) == "0" and n_hyp({"duree": "100"}) == "1" and n_hyp({"duree": "100", "classe_structurale": "S5", "dg": "40"}) == "3")
chk("« Options » (ancrages) compte ce qui s'écarte du défaut : 0, puis σ_sd/f_yd 0,5 → 1, puis c_d, p, barre soudée → 4",
    n_opt({}) == "0" and n_opt({"taux": "0.5"}) == "1" and n_opt({"taux": "0.5", "c_d": "40", "p": "5", "soude": "1"}) == "4")
o = B.consulter("ancrages", {"sollicitation": "compression"})
chk("ancrages, barre comprimée : « crochet · coude » grisé avec sa raison (α1 = 1), c_d et p disent qu'ils sont sans effet",
    re.search(r'<button type="button" disabled title="en compression[^"]*" data-valeur="courbe">', o["barre"]) is not None
    and o["barre"].count("sans effet en compression") == 2)

# ============================================================================================ 2. le tableau choisit
print("\n=== 2 · Chaque case règle sa sélection, l'allume, et la bande dit ce que la case écrit")
VUES_TABLEAUX = (("betons", {}), ("betons", {"groupe": "bureau"}), ("betons", {"alpha_cc": "0.85", "gamma_c": "1.2"}),
                 ("aciers", {}), ("aciers", {"gamma_s": "1.5"}), ("aciers", {"vue": "treillis"}),
                 ("sections", {}), ("sections", {"mode": "nappe"}), ("hourdis", {"vue": "gamme"}), ("hourdis", {"base": "metre"}))


def ecarts_cases() -> list:
    """Chaque case cliquable : régler ce qu'elle porte (comme js/biblio.js) allume CETTE case — sa place dans le tableau,
    pas seulement des paramètres égaux — et la valeur en grand est le texte de la case cliquée."""
    out = []
    for r, p in VUES_TABLEAUX:
        base = B.consulter(r, p)
        for i, (cls, sel, t) in enumerate(cases(base)):
            o = B.consulter(r, {**base["params"], **sel})
            lues = cases(o)
            places = [j for j, x in enumerate(lues) if "cur" in x[0]]
            if places != [i]:
                out.append((r, sel, "allumée", places[:2]))
            elif (valeur(o) or "").replace("★", "") != t.replace(" ", "").replace("★", "") and "calc." not in lues[i][2]:
                out.append((r, sel, "bande ≠ case", valeur(o), t))
    return out


_ec = ecarts_cases()
_n = sum(len(cases(B.consulter(r, p))) for r, p in VUES_TABLEAUX)
chk(f"les {_n} cases de dix vues (bétons EN et bureau, aciers et treillis, sections barres et nappe, gamme des hourdis, variantes par mètre) : régler une case l'allume, ELLE, "
    "et la valeur en grand est celle qu'elle écrit (matrice et fiche concordent)", _n > 500 and not _ec, _ec[:3])
o = B.consulter("betons", {"classe": "C35/45", "grandeur": "Ecm"})
chk("bétons : la case [C35/45 ; E_cm] choisit la classe ET la valeur — 34 GPa, « module d'élasticité sécant », base « calculée » ; la table se surligne sur ses deux axes (data-axes « lc »)",
    valeur(o) == "34" and "module d'élasticité sécant" in o["bande"] and '<span class="bib-base">calculée</span>' in o["bande"]
    and '<table class="bib-tab bib-betons" data-axes="lc">' in o["tableau"] and o["params"]["grandeur"] == "Ecm")
o = B.consulter("sections", {"d": "16", "n": "15"})
chk("sections : 15 barres, saisies dans la dernière colonne et calculées par le moteur — 15Ø16 = 3 016 mm², la case de cette colonne allumée, la ligne Ø 16 gardée, « pas une case du tableau du bureau » dit",
    valeur(o) == "3016" and allumee(o) is not None and allumee(o)[2] == "3 016" and '<tr class="on"><th class="nm"' in o["tableau"] and "n'est pas une case du tableau" in o["bande"], (valeur(o), o["message"]))
_th = re.search(r'<tr class="on"><th class="nm" data-sel="([^"]+)"', o["tableau"])
chk("sections : l'en-tête de la ligne règle le Ø SEUL (il garde le nombre saisi hors du tableau)", _th is not None and json.loads(html.unescape(_th.group(1))) == {"d": 16}
    and B.consulter("sections", {**o["params"], **json.loads(html.unescape(_th.group(1))), "d": 20})["params"]["n"] == 15)

# ============================================================================================ 3. la recette
print("\n=== 3 · La recette de la demande (§ 6)")
o = B.consulter("betons", {"classe": "C30/37", "grandeur": "fcd", "alpha_cc": "1", "gamma_c": "1.5"})
chk("bétons, C30/37, α_cc = 1, γ_c = 1,5 → f_cd = 20,0 MPa, la case f_cd allumée", valeur(o) == "20,0" and allumee(o)[2] == "20,0")
o = B.consulter("aciers", {"vue": "treillis", "treillis": "10/10/100/100"})
chk("aciers, treillis 10/10/100/100 → A_s ≈ 785 mm²/m dans CHAQUE sens (la bande et ses données clés), sa masse, sa source (la liste des treillis du bureau)",
    valeur(o) == "785" and texte(o["bande"]).count("785") >= 2 and "12,33" in o["bande"] and B.SOURCE_TREILLIS.split(" (")[0] in o["sources"]
    and "Ø<sub>l</sub>/Ø<sub>t</sub>/e<sub>l</sub>/e<sub>t</sub>" in o["sources"], (valeur(o), o["sources"][:200]))
o1, o2 = B.consulter("sections", {"d": "16", "n": "3"}), B.consulter("sections", {"mode": "nappe", "d": "12", "espacement": "e15"})
chk("sections, 3Ø16 → 603 mm² ; Ø12 tous les 150 mm → 754 mm²/m — la case allumée et la bande disent le même nombre, la masse avec son unité",
    valeur(o1) == "603" and allumee(o1)[2] == "603" and valeur(o2) == "754" and allumee(o2)[2] == "754"
    and "kg/m</small>" in o1["bande"] and "kg/m²</small>" in o2["bande"])
o = B.consulter("enrobages", {"onglet": "tableaux", "vue": "feu", "feu": "R30", "appuis": "simples", "b": "80"})
_cles = [texte(x) for x in re.findall(r'<div class="bib-cle">(.*?)</div>', o["bande"], re.S)]
chk("enrobages, poutre sur appuis simples, R 30, combinaison 1 : la case écrit « b_min 80 » PUIS « a 25 », chaque cote légendée ; la bande les donne dans cet ordre ; l'extrait garde 80/25",
    allumee(o)[2] == "bmin 80 a 25" and [i for i, x in enumerate(_cles) if x.startswith("bmin 80")] == [i - 1 for i, x in enumerate(_cles) if x.startswith("a 25")]
    and o["fiche"]["extrait"]["lignes"][0][1] == "80/25", (allumee(o), _cles))
o = B.consulter("ancrages", {"phi": "16", "classe": "C30/37", "fyk": "500", "conditions": "bonnes", "sollicitation": "traction", "forme": "droit", "taux": "1"})
chk("ancrages, Ø 16 · C30/37 · B500 · bonnes · tendue · droite · taux 1 : la case allumée dit 580 retenus et 572 calculés ; la bande 580, « retenue », avec la longueur calculée et son arrondi au cm supérieur",
    allumee(o)[2] == "580572 calc." and valeur(o) == "580" and re.search(r"572 ?mm ?calculée", texte(o["bande"])) is not None and "cm supérieur" in o["bande"]
    and '<span class="bib-base">retenue</span>' in o["bande"], texte(o["bande"])[:400])
o = B.consulter("ancrages", {"grandeur": "l0", "taux": "0.5"})
chk("ancrages : le recouvrement garde ses options (σ_sd/f_yd 0,5 relu, « Options · 1 ») ; ses quatre parts recouvertes sont dans la fiche",
    o["params"]["taux"] == 0.5 and n_opt({"grandeur": "l0", "taux": "0.5"}) == "1" and {s.get("rho1") for s, _, _ in cas_fiche(o)} == {None, 20.0, 33.0, 50.0, 100.0},
    [s for s, _, _ in cas_fiche(o)])
og = B.consulter("hourdis", {"vue": "gamme", "profil": "SP 200"})
_bt = re.search(r'<button type="button" class="btn" data-sel="([^"]+)">', og["bande"])
op = B.consulter("hourdis", {**og["params"], **json.loads(html.unescape(_bt.group(1)))})
ov = B.consulter("hourdis", {**op["params"], "variante": "SP 200-4X", "grandeur": "M_Rd"})
_cas_sp = {(s["grandeur"], s["base"]): t for s, _, t in cas_fiche(ov)}
chk("hourdis, Gamme → SP 200 → « Variantes du SP 200 » → SP 200-4X : M_Rd = 51 kN·m par élément, 42,5 kN·m/m à 1,2 m, sans couche ; la valeur avec couche (66) et la plage (51–134) nommées à part",
    op["params"]["vue"] == "profil" and op["params"]["profil"] == "SP 200" and valeur(ov) == "51" and "sans couche" in ov["bande"]
    and (_cas_sp["M_Rd", "element"], _cas_sp["M_Rd", "metre"], _cas_sp["M_Rd_chape", "element"]) == ("51", "42,5", "66")
    and "avec couche" in texte(TABLE_CAS.search(ov["bande"]).group(0)) and "51–134" in ov["bande"] and "plage du SP 200" in ov["bande"], _cas_sp)
og2 = B.consulter("hourdis", {"vue": "gamme", "carac": "M_plage"})
chk("hourdis, Gamme : la plage M_Rd du profil se choisit, elle se dit « plage, pas une résistance » ; l'en-tête la nomme « Plage de la gamme »",
    valeur(og2) == "51–134" and "plage, pas une résistance" in og2["bande"] and "Plage de la gamme" in og2["tableau"] and allumee(og2)[2] == "51–134")
chk("hourdis, Profil : l'en-tête sépare « Résistance de la variante » et « Avec couche »", "Résistance de la variante</th>" in B.consulter("hourdis", {})["tableau"]
    and ">Avec couche</th>" in B.consulter("hourdis", {})["tableau"])

# ============================================================================================ 4. base, données clés, détail
print("\n=== 4 · La base de chaque valeur, les données clés, le détail du téléphone")
o = B.consulter("betons", {"classe": "C30/37"})
_reg = [li["regle"] for li in o["fiche"]["lignes"]]
chk("bétons : chaque ligne de la fiche commence par sa base — tabulée (f_ck, f_ck,cube), calculée (relations du tableau 3.1, f_cd, f_ctd), historique (bureau)",
    all(r_.split(" · ")[0] in ("tabulée", "calculée", "historique") for r_ in _reg) and _reg[0].startswith("tabulée") and _reg[2].startswith("calculée")
    and sum(r_.startswith("historique") for r_ in _reg) == 6, _reg[:3])
ob = B.consulter("betons", {"classe": "C30/37", "groupe": "bureau", "grandeur": "tau_1"})
chk("bétons, méthode du bureau : la valeur choisie (τ_adm,I) est dite « historique », la phrase la présente à l'ELS",
    '<span class="bib-base">historique</span>' in ob["bande"] and "ELS" in ob["bande"] and ob["fiche"]["symbole"] == "τ_adm,I")
manque = []
for r, p in (("betons", {}), ("aciers", {}), ("aciers", {"vue": "treillis"}), ("sections", {}), ("enrobages", {}), ("enrobages", {"onglet": "tableaux"}),
             ("ancrages", {}), ("hourdis", {}), ("hourdis", {"vue": "gamme"})):
    o = B.consulter(r, p)
    d = DETAIL.findall(o["tableau"])
    sel_ok = r == "enrobages" and p.get("onglet") != "tableaux"            # « Calcul » : pas de tableau à sélection
    if ('<dl class="bib-cles">' in o["bande"]) == ("gamme" in p.values()):     # (la gamme : h et g sont des colonnes, juste au-dessus)
        manque.append((r, p, "données clés"))
    if not sel_ok and (len(d) != 1 or 'data-pourquoi="1"' not in d[0] or "data-sel" in d[0]
                       or not re.search(r'<tr class="on">.*?</tr><tr class="bib-det">', o["tableau"], re.S)):
        manque.append((r, p, "détail", len(d)))
chk("chaque rubrique : les données clés dans la bande (sauf la gamme des hourdis, dont les colonnes les écrivent déjà) ; sous la ligne choisie, UNE ligne de détail (« Détail » ouvre la justification ; rien à régler dessus)",
    not manque, manque)
chk("le détail ne vient qu'avec une sélection : le tableau du feu sans durée n'en a pas",
    not DETAIL.findall(B.consulter("enrobages", {"onglet": "tableaux", "vue": "feu"})["tableau"]))

# ============================================================================================ 5. les adresses
print("\n=== 5 · Les adresses : anciennes, ancienne convention, passages entre vues, aller-retour")
ANCIENNES = (
    ("betons", {"classe": "C50/60", "groupe": "ec2", "alpha_cc": "0.85", "gamma_c": "1.2"}, "35,4", "35,4"),
    ("betons", {"classe": "C25/30", "groupe": "bureau"}, None, None),
    ("aciers", {"nuance": "B400C", "gamma_s": "1.5", "vue": "nuances", "treillis": "10/10/100/100"}, "266,7", "266,7"),
    ("aciers", {"nuance": "B500B", "gamma_s": "1.15", "vue": "treillis", "treillis": "8/8/150/150"}, "335", "335"),
    ("sections", {"mode": "barres", "d": "16", "n": "3", "espacement": "e15", "As_req": "0"}, "603", "603"),
    ("sections", {"mode": "nappe", "d": "10", "n": "4", "espacement": "e15"}, "524", "524"),
    ("sections", {"mode": "nappe", "d": "12", "espacement": "n4"}, "452", "452"),
    ("ancrages", {"grandeur": "lbd", "phi": "25", "classe": "C40/50", "fyk": "500", "conditions": "bonnes"}, "740", None),
    ("hourdis", {"fabricant": "ergon_2018", "vue": "gamme", "profil": "SP 320", "carac": "Ix"}, None, None),
    ("enrobages", {"vue": "feu", "feu": "R60", "b": "300"}, None, None),
)
mauvaises = []
for r, p, v, cur in ANCIENNES:
    o = B.consulter(r, p)
    a = allumee(o)
    if o["message"] or (v is not None and valeur(o) != v) or (cur is not None and (not a or a[2] != cur)):
        mauvaises.append((r, p, valeur(o), a and a[2], o["message"]))
    if r != "enrobages" and any(str(o["params"].get(k)) != str(x) for k, x in p.items() if k not in ("alpha_cc", "gamma_c", "gamma_s", "As_req")):
        mauvaises.append((r, p, "paramètres", {k: o["params"].get(k) for k in p}))
chk(f"{len(ANCIENNES)} anciennes adresses (dont les paramètres des commandes retirées : classe, nuance, treillis, Ø, espacement, profil, fabricant) rouvrent la même rubrique et la même sélection, sans message",
    not mauvaises, mauvaises[:3])
o = B.consulter("enrobages", {"vue": "feu", "feu": "R60", "b": "300"})
chk("enrobages : l'ancien « vue=feu » (d'avant les onglets) ouvre « Tableaux · Feu », la case de b = 300 allumée", o["params"]["onglet"] == "tableaux" and allumee(o) is not None)
# l'ancienne convention de l'espacement d'abord (la clé de colonne), puis la nouvelle (un nombre de cm)
esp = {x: B.consulter("sections", {"mode": "nappe", "d": "12", "espacement": x}) for x in ("e15", "15", "15,0", "25", "16.7", "16,7", "abc", "0", "1_5", "150")}
chk("l'espacement : la clé de colonne « e15 » (l'ancienne convention) est lue d'abord ; un nombre de cm ÉGAL à une colonne est cette colonne (« 15 », « 15,0 » → e15 ; « 25 » → n4)",
    esp["e15"]["params"]["espacement"] == "e15" and esp["15"]["params"]["espacement"] == "e15" and esp["15,0"]["params"]["espacement"] == "e15"
    and esp["25"]["params"]["espacement"] == "n4" and not any(esp[k]["message"] for k in ("e15", "15", "15,0", "25")))
chk("l'espacement libre (la saisie hors matrice) : 16,7 cm n'est PAS la colonne 100/6 (audit PBA-05) — 677 mm²/m, l'adresse garde 16.7, la dernière colonne porte la saisie et s'allume",
    esp["16.7"]["params"]["espacement"] == 16.7 and esp["16,7"]["params"]["espacement"] == 16.7 and valeur(esp["16.7"]) == "677" and allumee(esp["16.7"]) is not None
    and allumee(esp["16.7"])[2] == "677" and 'data-param="espacement" inputmode="decimal" value="16,7"' in esp["16.7"]["tableau"], allumee(esp["16.7"]))
chk("un espacement illisible (« abc », « 1_5 »), nul ou au-delà de 100 cm : refusé, la colonne 15 cm reprise, le message le dit",
    all(esp[k]["params"]["espacement"] == "e15" and "espacement" in (esp[k]["message"] or "") for k in ("abc", "0", "1_5", "150")))
PASSAGES = (
    ("betons", {"classe": "C45/55", "alpha_cc": "0.85", "grandeur": "Ecm"}, {"groupe": "bureau"}, {"groupe": "ec2"}, ("classe", "alpha_cc")),
    ("aciers", {"nuance": "B400A", "grandeur": "eps_yd", "treillis": "6/6/100/100", "grandeur_t": "masse"}, {"vue": "treillis"}, {"vue": "nuances"},
     ("nuance", "grandeur", "treillis", "grandeur_t")),
    ("sections", {"d": "20", "n": "7", "espacement": "e30"}, {"mode": "nappe"}, {"mode": "barres"}, ("d", "n", "espacement")),
    ("hourdis", {"profil": "SP 265", "base": "metre", "M_Ed": "120"}, {"vue": "gamme"}, {"vue": "profil"}, ("profil", "base", "M_Ed")),
    ("enrobages", {"element": "voile", "feu": "R90", "porteur": "1", "e": "180"}, {"onglet": "tableaux", "vue": "feu"}, {"onglet": "calcul"}, ("element", "feu", "porteur", "e")),
)
perdus = []
for r, p, vers, retour, gardes in PASSAGES:
    a = B.consulter(r, p)
    b_ = B.consulter(r, {**en_adresse(a["params"]), **vers})
    c_ = B.consulter(r, {**en_adresse(b_["params"]), **retour})
    if any(c_["params"].get(k) != a["params"].get(k) for k in gardes) or b_["message"] or c_["message"]:
        perdus.append((r, {k: (a["params"].get(k), c_["params"].get(k)) for k in gardes}, b_["message"], c_["message"]))
chk("le passage d'une vue à l'autre et retour garde les choix encore pertinents (classe et α_cc ; nuance, treillis et leurs colonnes ; Ø, n, espacement ; profil, base, M_Ed ; élément, durée, porteur, épaisseur), sans message",
    not perdus, perdus[:3])
ob = B.consulter("betons", {"grandeur": "fcd", "groupe": "bureau"})
chk("bétons : la valeur d'une autre vue (f_cd en « méthode du bureau ») reprend en silence le défaut de la vue (α_b) ; une valeur inconnue est dite",
    ob["params"]["grandeur"] == "alpha_b" and ob["message"] is None and "grandeur" in (B.consulter("betons", {"grandeur": "zz"})["message"] or ""))
AR = (("betons", {"classe": "C70/85", "grandeur": "eps_cu2", "gamma_c": "1.2"}), ("betons", {"groupe": "bureau", "classe": "C40/50", "grandeur": "mu_a400"}),
      ("aciers", {"vue": "treillis", "treillis": "12/12/150/150", "grandeur_t": "ast"}), ("aciers", {"nuance": "B500C", "grandeur": "k"}),
      ("sections", {"mode": "nappe", "d": "14", "espacement": "33.3", "As_req": "500"}), ("sections", {"d": "25", "n": "12"}),
      ("ancrages", {"grandeur": "l0", "phi": "32", "classe": "C45/55", "rho1": "33", "taux": "0.8", "soude": "1"}),
      ("hourdis", {"vue": "gamme", "carac": "V_plage", "profil": "SPZ 500", "base": "metre"}), ("hourdis", {"profil": "SP 400", "variante": "SP 400-9", "grandeur": "M_Rd_chape"}))
ecarts_ar = []
for r, p in AR:
    o = B.consulter(r, p)
    o2 = B.consulter(r, en_adresse(o["params"]))
    if (o2["tableau"], o2["bande"], o2["barre"]) != (o["tableau"], o["bande"], o["barre"]) or o2["message"] or o["message"]:
        ecarts_ar.append((r, p, o["message"], o2["message"]))
chk(f"l'aller-retour par l'adresse ({len(AR)} sélections faites au tableau) rend le même écran (barre, tableau, bande), sans message", not ecarts_ar, ecarts_ar[:3])

# ============================================================================================ 6. la note
print("\n=== 6 · La note : fiches relues strictement, cibles inchangées")
refus = []
for r, p in (("betons", {"grandeur": "Ecm"}), ("betons", {"groupe": "bureau", "classe": "C60/75"}), ("betons", {"groupe": "bureau", "grandeur": "tau_2"}),
             ("aciers", {"grandeur": "k", "nuance": "B500C"}), ("aciers", {"vue": "treillis"}), ("aciers", {"grandeur": "classe"}),
             ("sections", {"mode": "nappe", "espacement": "16.7"}), ("sections", {"n": "15"}), ("sections", {"As_req": "650"}),
             ("ancrages", {"grandeur": "l0"}), ("hourdis", {"vue": "gamme", "carac": "M_plage"}), ("hourdis", {"grandeur": "M_Rd_chape"}),
             ("enrobages", {"onglet": "tableaux", "vue": "feu", "feu": "R30", "b": "80"})):
    o = B.consulter(r, p, "note")
    for sorte in ("fiche", "extrait"):
        try:
            FI.relire({**o["fiche"], "id": "j1", "sorte": sorte, "bibliotheque": "beton", "rubrique": r, "date": "2026-12-01"})
        except ValueError as x:
            refus.append((r, p, sorte, str(x)))
    if "<span" in o["fiche"]["titre"] or "&lt;" in o["fiche"]["texte"]:
        refus.append((r, p, "titre ou texte balisé", o["fiche"]["titre"], o["fiche"]["texte"]))
chk("les fiches « Inclure dans la note » de treize sélections (valeur choisie, bureau sans valeur, treillis, espacement libre, plage…) se relisent strictement, en texte",
    not refus, refus[:3])
e = PO.nouvel_etat()
assert PO.modifier(e, ["beton"], "C25/30") is None
rb = json.loads(R.traiter(json.dumps({"module": "poutre", "action": "bibliotheque", "etat": e, "rubrique": "betons", "params": {"grandeur": "Ecm"}})))
ra = json.loads(R.traiter(json.dumps({"module": "poutre", "action": "bibliotheque", "etat": e, "rubrique": "aciers", "params": {"vue": "treillis"}})))
chk("dans une note de poutre : choisir E_cm ne change pas la cible des bétons (la classe C25/30 de la poutre) ; la vue des treillis garde celle de la nuance (B500)",
    rb["ok"] and rb["cibles"][0]["valeur"] == "C25/30" and rb["fiche"]["symbole"] == "E_cm" and ra["ok"] and ra["cibles"][0]["valeur"] == 500, (rb.get("cibles"), ra.get("cibles")))

# ---- une NOTE DE POUTRE rejouée par le routeur : la sélection se fait AU TABLEAU (les paramètres d'une case), « Utiliser
# cette valeur » écrit par « modifier », le moteur des poutres reçoit la classe, la nuance et l'enrobage ; « Inclure dans la
# note » met les fiches dans la note PDF (pdftotext)
import subprocess  # noqa: E402
import tempfile  # noqa: E402

from api_web import note_poutre as NP  # noqa: E402
from beton.poutre import entree as PE  # noqa: E402
from beton.poutre import moteur as PM  # noqa: E402


def req(**k):
    return json.loads(R.traiter(json.dumps(k)))


def case_de(o, **voulu):
    """Les paramètres de LA case du tableau qui porte ``voulu`` (ce qu'un clic enverrait)."""
    return next(s for _c, s, _t in cases(o) if all(s.get(k) == v for k, v in voulu.items()))


en = PO.nouvel_etat()
r0 = req(module="poutre", action="bibliotheque", etat=en, rubrique="betons")
r1 = req(module="poutre", action="bibliotheque", etat=en, rubrique="betons", params={**r0["params"], **case_de(r0, classe="C35/45", grandeur="Ecm")})
c1 = r1["cibles"][0]
en = req(module="poutre", action="modifier", etat=en, chemin=c1["chemin"], valeur=c1["valeur"])["etat"]
a0 = req(module="poutre", action="bibliotheque", etat=en, rubrique="aciers")
a1 = req(module="poutre", action="bibliotheque", etat=en, rubrique="aciers", params={**a0["params"], **case_de(a0, nuance="B400B", grandeur="fyd")})
c2 = a1["cibles"][0]
en = req(module="poutre", action="modifier", etat=en, chemin=c2["chemin"], valeur=c2["valeur"])["etat"]
g0 = req(module="poutre", action="bibliotheque", etat=en, rubrique="enrobages")
c3 = g0["cibles"][0]
en = req(module="poutre", action="modifier", etat=en, chemin=c3["chemin"], valeur=c3["valeur"])["etat"]
mat = PM.materiaux(PE.normaliser(en["poutres"][0]))
chk(f"note de poutre rejouée : la case [C35/45 ; E_cm] puis « Utiliser » → le moteur des poutres reçoit C35/45 (f_ck 35 MPa, f_ck,cube 45) ; la case [B400B ; f_yd] → f_yk 400 "
    f"(f_yd du bureau 266,7 MPa, γ_s 1,5) ; l'enrobage de la bibliothèque (c_nom {c3['valeur']} cm) — les trois écrits par « modifier »",
    en["poutres"][0]["beton"] == "C35/45" and mat["fck"] == 35.0 and mat["fck_cube"] == 45.0 and en["poutres"][0]["fyk"] == 400 and abs(mat["fyd"] - 400 / 1.5) < 1e-9
    and en["poutres"][0]["enrobage"] == c3["valeur"] and c1["possible"] and c2["possible"], ({k: mat[k] for k in ("beton", "fck", "fyk", "fyd")}, en["poutres"][0]["enrobage"]))
s0 = req(module="poutre", action="bibliotheque", etat=en, rubrique="sections")
s1 = req(module="poutre", action="bibliotheque", etat=en, rubrique="sections", params={**s0["params"], **case_de(s0, d=16, n=3)})
for o_, sorte, rub in ((r1, "extrait", "betons"), (s1, "fiche", "sections"), (g0, "fiche", "enrobages")):
    en = req(module="poutre", action="fiches", etat=en, quoi="ajouter", fiche={**o_["fiche"], "sorte": sorte, "rubrique": rub, "bibliotheque": "beton"})["etat"]
fd, chemin_pdf = tempfile.mkstemp(suffix=".pdf")
os.close(fd)
try:
    with open(chemin_pdf, "wb") as f_:
        f_.write(NP.pdf(json.loads(json.dumps(en)), {"nom_projet": "Essai", "indice": "A", "date": "01/12/2026"}))
    txt_pdf = re.sub(r"\s+", " ", subprocess.run(["pdftotext", "-layout", chemin_pdf, "-"], capture_output=True, text=True, check=True).stdout)
finally:
    os.remove(chemin_pdf)
chk("note PDF : les trois fiches incluses s'y lisent — « Béton C35/45 » avec E_cm = 34 GPa (l'extrait du tableau 3.1, la case choisie), « Armatures 3Ø16 » = 603 mm², l'enrobage ; la base des valeurs (« calculée · ») imprimée",
    "Justifications de la bibliothèque" in txt_pdf and "Béton C35/45" in txt_pdf and "Armatures 3Ø16" in txt_pdf and "603" in txt_pdf and "34" in txt_pdf
    and "calculée ·" in txt_pdf and "3 fiches" in txt_pdf, txt_pdf[-600:])

# ============================================================================================ 7. les pictogrammes
print("\n=== 7 · Les pictogrammes des rubriques : dessinés pour le métier, une source pour le menu et l'accueil")
from api_web import biblio_acier as A  # noqa: E402
from api_web.icones import ICONES  # noqa: E402
sys.path.insert(0, os.path.join(RACINE, "site", "web"))
import construire as SW  # noqa: E402  (le générateur du site : la carte de l'accueil)

# le gabarit des icônes du site (Lucide : 24 × 24, trait currentColor, extrémités et jonctions arrondies)
GABARIT = ('<svg class="i" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
           'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">')
# les icônes génériques d'avant (couches, curseurs, grille, bouclier, ancre de marine, immeuble ; filtre, engrenage)
GENERIQUES = {"layers", "sliders-horizontal", "grid-2x2", "shield-check", "anchor", "building-2", "list-filter", "settings"}
# (01/12/2026, le test SUIT : la rubrique « Barres » de l'Acier et son pictogramme, une tige filetée et son écrou)
PICTOS = {"beton": ("eprouvette-cube", "barre-ha", "section-armee", "enrobage-coin", "ancrage-crochet", "dalle-alveolee"),
          "acier": ("profil-i", "courbe-contrainte", "boulon-hexagonal", "tige-filetee")}
SVG = re.compile(r'<svg class="i".*?</svg>', re.S)


def ecarts_pictos() -> list:
    """Les rubriques des bibliothèques Béton armé et Acier dont l'icône n'est pas un pictogramme du métier au gabarit du
    site : au moins deux tracés, rien d'externe ni de texte."""
    out = []
    for k, mod in (("beton", B), ("acier", A)):
        noms = tuple(r[3] for r in mod.RUBRIQUES)
        if noms != PICTOS[k] or GENERIQUES & set(noms):
            out.append((k, "noms", noms))
        for n in noms:
            s = ICONES.get(n, "")
            corps = s[len(GABARIT):-len("</svg>")] if s.startswith(GABARIT) and s.endswith("</svg>") else None
            if (corps is None or len(re.findall(r"<(path|rect|circle|ellipse|line|polyline|polygon)\b", corps)) < 2
                    or re.search(r"href|url\(|<image|<use|<text|<script|<style|<foreignObject|https?:", corps)):
                out.append((k, n, "gabarit"))
    return out


def ecarts_menus_accueil() -> list:
    """Le menu de chaque bibliothèque montre ses pictogrammes dans l'ordre de ses rubriques, et la carte de l'accueil
    (site/web/construire.py) montre les MÊMES : une source, le registre où C.icon les trouve."""
    out = []
    cartes = {k: SW._carte_bibliotheque(fam, k, t, rub) for fam, _n, _m in SW.MS.FAMILLES for k, t, rub in SW._bibliotheques_de(fam)}
    for k, mod in (("beton", B), ("acier", A)):
        attendu = [ICONES[r[3]] for r in mod.RUBRIQUES]
        if SVG.findall(mod.menu()) != attendu:
            out.append((k, "menu"))
        if SVG.findall(cartes.get(k, "")) != attendu:
            out.append((k, "accueil"))
    return out


chk("les 10 rubriques des bibliothèques Béton armé (6) et Acier (4) ont chacune leur pictogramme du métier, au gabarit des icônes du site "
    "(24 × 24, trait currentColor, extrémités et jonctions arrondies, rien d'externe) — plus aucune icône générique",
    not ecarts_pictos(), ecarts_pictos()[:4])
chk("les 10 pictogrammes sont tous différents", len({ICONES[n] for v in PICTOS.values() for n in v}) == 10)
chk("le menu de chaque bibliothèque et la carte de l'accueil montrent les MÊMES dessins, dans l'ordre des rubriques (une source)",
    not ecarts_menus_accueil(), ecarts_menus_accueil())

# ============================================================================================ 8. mutations
print("\n=== 8 · Mutations : chacune fait rougir un contrôle ci-dessus")


class Abime:
    """Remplace un attribut d'un module le temps d'un bloc."""

    def __init__(self, mod, **attrs):
        self.mod, self.attrs, self.avant = mod, attrs, {}

    def __enter__(self):
        for k, v in self.attrs.items():
            self.avant[k] = getattr(self.mod, k)
            setattr(self.mod, k, v)

    def __exit__(self, *_):
        for k, v in self.avant.items():
            setattr(self.mod, k, v)


_td = B._td
with Abime(B, _td=lambda texte_, sel=None, cls="", titre="": _td(texte_, {k: v for k, v in sel.items() if k != "grandeur"} if sel else sel, cls, titre)):
    chk("mutation « une case des bétons ne règle plus la valeur » : la case cliquée n'est plus celle qui s'allume", bool(ecarts_cases()))
with Abime(B, _cles=lambda items: ""):
    chk("mutation « plus de données clés » : le contrôle des données clés rougit",
        any('<dl class="bib-cles">' not in B.consulter(r, {})["bande"] for r in ("betons", "ancrages", "hourdis")))
with Abime(B, _detail=lambda n, c: ""):
    chk("mutation « plus de détail sous la ligne choisie » : le contrôle du détail rougit", not DETAIL.findall(B.consulter("betons", {})["tableau"]))
with Abime(BE, _variante_feu=lambda p, el: ""):
    chk("mutation « les appuis quittent la barre du feu » : le contrôle des barres rougit", bool(ecarts_barres()))
_esp = B._espacement


def _sans_ancienne(L):
    """L'espacement lu SANS l'ancienne convention (la clé de colonne) : « e15 » devient illisible."""
    L.brut = {**L.brut, "espacement": L.brut.get("espacement") if str(L.brut.get("espacement", ""))[:1] not in ("e", "n") else "abc"}
    return _esp(L)


with Abime(B, _espacement=_sans_ancienne):
    chk("mutation « l'ancienne convention de l'espacement n'est plus lue » : l'ancienne adresse espacement=e15 donne un message",
        bool(B.consulter("sections", {"mode": "nappe", "d": "10", "espacement": "e15"})["message"]))
_bo = H._barre
with Abime(H, _barre=lambda L, cat, p: '<select data-param="fabricant"><option>Ergon</option></select>' + _bo(L, cat, p)):
    chk("mutation « le menu à choix unique du fabricant revient » : le contrôle des barres rougit", bool(ecarts_barres()))
_texte_comb = BE._texte_comb


def _ordre_hier(comb, sorte, sd="b<sub>min</sub>"):
    h, tx = _texte_comb(comb, sorte, sd)
    m = re.match(r'(<span class="c-b">.*?</span>)(<span class="c-a">.*</span>)$', h)
    return (m.group(2) + m.group(1) if m else h), tx


with Abime(BE, _texte_comb=_ordre_hier):
    o = B.consulter("enrobages", {"onglet": "tableaux", "vue": "feu", "feu": "R30", "appuis": "simples", "b": "80"})
    chk("mutation « la case écrit a avant b_min » : la case de la recette ne se lit plus « b_min 80 a 25 »", allumee(o)[2] != "bmin 80 a 25", allumee(o))
_lu, _cas = B._lu, B._cas
with Abime(B, _lu=lambda t: B._segments("gamma_c", 1.5, B.GAMMAS_C) + _lu(t)):
    chk("mutation « γ_c, que la fiche donne déjà, revient au-dessus du tableau » : le contrôle des barres rougit", bool(ecarts_barres()))
with Abime(B, _cas=lambda *a, **k: ""):
    chk("mutation « la fiche perd ses cas » : le contrôle des barres rougit", bool(ecarts_barres()))
with Abime(B, _cas=lambda titre, coin, colonnes, lignes: _cas(titre, coin, colonnes, [(t, a, [(v, z[1], on) for (v, _s, on), z in zip(c, c[::-1])]) for t, a, c in lignes])):
    chk("mutation « un cas de la fiche règle un autre cas que celui qu'il écrit » : le contrôle des cas rougit", bool(ecarts_fiche()))
with Abime(B, RUBRIQUES=tuple((k, t, st, "layers" if k == "betons" else ic) for k, t, st, ic in B.RUBRIQUES)):
    chk("mutation « Bétons reprend l'icône générique des couches » : le contrôle des pictogrammes rougit", bool(ecarts_pictos()))
with Abime(SW, ICONES={**ICONES, "eprouvette-cube": ICONES["layers"]}):
    chk("mutation « la carte de l'accueil lit une autre copie des icônes » : le contrôle menu = accueil rougit", bool(ecarts_menus_accueil()))
chk("après les mutations, la rubrique est revenue (f_cd 20,0 ; espacement e15 relu sans message)",
    valeur(B.consulter("betons", {})) == "20,0" and B.consulter("sections", {"mode": "nappe", "espacement": "e15"})["message"] is None)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
