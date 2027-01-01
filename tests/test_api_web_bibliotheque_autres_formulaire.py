# -*- coding: utf-8 -*-
"""Les DEUX VUES de la Bibliothèque Autres — « Formulaire » et « Calculer » — et les FICHES (api_web/biblio_formulaire.py,
biblio_poutres_fiches.py, biblio_plaques_fiches.py, biblio_sections_fiche.py ; docs/site/BIBLIOTHEQUE_AUTRES.md § 9).

    /usr/bin/python3.12 tests/test_api_web_bibliotheque_autres_formulaire.py

Ce que la suite prouve :
  1. la VUE : Poutres et Plaques s'ouvrent sur le Formulaire sans donnée de calcul ; une ANCIENNE adresse (qui porte des
     données de calcul) ouvre Calculer ; « vue » explicite d'abord ; Sections s'ouvre sur son constructeur ;
  2. la SAISIE GARDÉE : du calcul à une fiche et retour, le calculateur rend le même écran ;
  3. chaque fiche se lit SANS SAISIE : schéma, validité, conventions, légende, formules symboliques AVANT l'exemple, et
     chaque ligne « = valeurs » de son exemple se RECALCULE et redonne le résultat écrit ;
  4. « Ouvrir ce cas dans le calculateur » règle appuis, charges et rigidité : le calculateur redonne l'exemple de la
     fiche ; « Formules de ce cas » ouvre la fiche du cas actif ;
  5. la RECETTE de la demande (§ 6) lue à l'écran ; HTML bien formé ; mutations.
"""
import html
import json
import math
import os
import re
import sys
from html.parser import HTMLParser

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)

from api_web import biblio_autres as A  # noqa: E402
from api_web import biblio_formulaire as FO  # noqa: E402
from api_web import routeur as R  # noqa: E402
from rdm import formulaire_plaques as FPL  # noqa: E402
from rdm import formulaire_poutres as FP  # noqa: E402

OK, KO = [], []
NBSP, FINE = " ", " "


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:340]}"))


def texte(h):
    return html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<sub>(.*?)</sub>", r"_\1", h or ""))).replace(NBSP, " ").replace(FINE, "")


def nombre(t):
    return float(t.replace(FINE, "").replace(NBSP, "").replace(" ", "").replace("−", "-").replace(",", "."))


def valeur(o):
    """La valeur de la bande du calculateur (une fiche n'en a plus depuis le 31/12/2026 : ``lig`` la lit dans son exemple)."""
    m_ = re.search(r'<b class="bib-val">(.*?)<small>(.*?)</small></b>', o["bande"], re.S)
    return (texte(m_.group(1)), texte(m_.group(2))) if m_ else (None, None)


_SUP = {"²": "**2", "³": "**3", "⁴": "**4", "⁵": "**5"}


def evaluer(expr):
    """Une expression « = valeurs » de la feuille, évaluée ICI (× ÷ puissances, racines, virgule décimale) — sans le
    moteur : la valeur écrite doit sortir de ces nombres-là."""
    s = texte(expr).replace(" ", "").replace("−", "-").replace("×", "*").replace(",", ".")
    for k, v in _SUP.items():
        s = s.replace(k, v)
    s = s.replace("^", "**").replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    s = re.sub(r"√(\d+(?:\.\d+)?)", r"math.sqrt(\1)", s).replace("√(", "math.sqrt(")
    if not re.fullmatch(r"[0-9+\-*/().mathsqr]+", s):
        raise ValueError(f"expression non numérique : {s[:60]}")
    return eval(s, {"math": math})                       # noqa: S307 — une expression arithmétique écrite par le moteur


def lignes(o):
    out = []
    for cle, c in re.findall(r'<tr data-terme="([^"]*)"[^>]*>(.*?)</tr>', o["tableau"], re.S):
        va = re.search(r'<span class="va">= (.*?)</span>', c, re.S)
        val = re.search(r'<td class="v"><b>(.*?)</b>(?:' + NBSP + r'<span class="u">(.*?)</span>)?', c, re.S)
        fo = re.search(r'<span class="fo">(.*?)</span>', c, re.S)
        out.append((cle, texte(fo.group(1)) if fo else "", va.group(1) if va else "", texte(val.group(1)), texte(val.group(2) or "")))
    return out


def formules_fausses(o):
    faux, vues = [], 0
    for cle, _fo, va, val, _u in lignes(o):
        if not va or va.startswith("min(") or va.startswith("contrôle"):
            continue
        try:
            x = evaluer(va)
            v = nombre(val)
        except Exception as ex:                          # noqa: BLE001
            faux.append((cle, "illisible", texte(va)[:60], str(ex)[:40]))
            continue
        vues += 1
        nd = len(val.split(",")[1]) if "," in val else 0
        if abs(x - v) > 0.6 * 10 ** -nd + 3e-3 * abs(v):
            faux.append((cle, round(x, 5), v, texte(va)[:80]))
    return faux, vues


def sels(o, zone="tableau"):
    return [json.loads(html.unescape(x)) for x in re.findall(r'data-sel="([^"]+)"', o[zone])]


def suivre(o, sel):
    """Le clic sur un bouton qui porte ``sel`` : js/biblio.js FUSIONNE ces paramètres dans ceux de la rubrique."""
    return dict(o["params"], **sel)


def lig(o, cle):
    return next((x for x in lignes(o) if x[0] == cle), None)


CALC = {"vue": "calculer"}
POUTRES = [k for k in FP.FICHES]
PLAQUES = list(FPL.CODES) + ["generale"]

# ================================================================================================ 1 · la vue
print("=== 1 · La vue : Formulaire au départ, Calculer pour une ancienne adresse")
o = A.consulter("poutres", None)
chk("Poutres sans paramètre : le FORMULAIRE, la fiche « Deux appuis · charge ponctuelle », variante centrée ; l'adresse le dit (vue, fiche, var)",
    o["params"] == {"vue": "formulaire", "fiche": "appuis_P", "var": "milieu"} and "Deux appuis · charge ponctuelle" in texte(o["tableau"]) and o["message"] is None,
    o["params"])
op = A.consulter("plaques", {})
chk("Plaques sans paramètre : le Formulaire, la fiche des quatre appuis", op["params"] == {"vue": "formulaire", "fiche": "AAAA"}, op["params"])
os_ = A.consulter("sections", {})
chk("Sections sans paramètre : l'ÉDITEUR (Calculer) — refonte 7/8, le harnais suit", os_["params"]["vue"] == "calculer" and "data-sq-editeur" in os_["tableau"], os_["params"].get("vue"))
on = re.search(r'<div class="seg rdm-vues" data-param="vue"[^>]*>(.*?)</div>', o["barre"], re.S)
chk("les deux onglets « Formulaire » et « Calculer » sont en tête de la barre, l'onglet ouvert allumé (aria-pressed)",
    on is not None and texte(on.group(1)).split() == ["Formulaire", "Calculer"] and 'class="on" data-valeur="formulaire" aria-pressed="true"' in on.group(1)
    and o["barre"].index("rdm-vues") < 200, o["barre"][:200])
ANCIENS = [("poutres", {"modele": "continue", "nt": 3}), ("poutres", {"n": 2, "t2": "P", "a2": 2}), ("poutres", {"g": "f"}), ("poutres", {"L1": "8"}),
           ("plaques", {"bx0": "E"}), ("plaques", {"a": 3}), ("plaques", {"mat": "beton"}), ("sections", {"n": 1, "k1": "plat"})]
mal = [(r_, p) for r_, p in ANCIENS if A.consulter(r_, p)["params"].get("vue") != "calculer" or "rdm-fo" in A.consulter(r_, p)["tableau"]]
chk(f"{len(ANCIENS)} ANCIENNES adresses (données de calcul, sans « vue ») ouvrent Calculer, l'écran d'avant", not mal, mal)
oc = A.consulter("poutres", {"modele": "continue", "nt": 3, "fiche": "appuis_q"})
chk("« vue » explicite d'abord, puis une fiche demandée (même avec des données de calcul) ouvre le Formulaire",
    A.consulter("poutres", {"vue": "formulaire", "modele": "continue"})["params"]["vue"] == "formulaire" and oc["params"]["vue"] == "formulaire"
    and oc["params"]["fiche"] == "appuis_q")
ox = A.consulter("poutres", {"vue": "<script>", "fiche": "xx"})
chk("une vue ou une fiche inconnue : le message le dit, la fiche par défaut s'ouvre, rien de brut dans la page",
    "« vue » ignorée" in (ox["message"] or "") and "« fiche » ignorée" in (ox["message"] or "") and ox["params"]["fiche"] == "appuis_P"
    and "<script>" not in ox["tableau"] + ox["barre"] + ox["bande"], ox["message"])

# ================================================================================================ 2 · la saisie gardée
print("\n=== 2 · La saisie gardée d'une vue à l'autre")
saisie = {"modele": "enc_app", "L1": "7,5", "n": 2, "t1": "q", "v1": 12, "t2": "P", "v2": 30, "a2": 2.5, "rig": "libre", "E": 200000, "I": 5000, "x": 3, "g": "f"}
c1 = A.consulter("poutres", saisie)
f1 = A.consulter("poutres", suivre(c1, {"vue": "formulaire", "fiche": "bi_enc_q", "var": None}))
f2 = A.consulter("poutres", suivre(f1, {"fiche": "continue_4_q"}))
c2 = A.consulter("poutres", suivre(f2, {"vue": "calculer"}))
gardes = {k: f2["params"].get(k) for k in saisie}
chk("calcul → fiche → autre fiche → calcul : la saisie (modèle, portée, deux charges, rigidité, section lue, grandeur) traverse les fiches telle "
    "quelle, et le calculateur rend EXACTEMENT le même écran",
    all(str(f2["params"].get(k)) == str(c1["params"][k]) for k in saisie) and c2["tableau"] == c1["tableau"] and c2["bande"] == c1["bande"]
    and c2["barre"] == c1["barre"], gardes)
chk("dans Calculer, la fiche ouverte en dernier reste dans l'adresse (le retour au Formulaire la retrouve)",
    c2["params"]["fiche"] == "continue_4_q" and A.consulter("poutres", suivre(c2, {"vue": "formulaire"}))["params"]["fiche"] == "continue_4_q")
pg = FO.garder({"v1": "x" * 500, "n": True, "t1": ["a"], "inconnu": 3, "L1": 6}, lambda k: k in ("v1", "n", "t1", "L1"))
chk("seuls des nombres et des textes bornés (80 caractères) de CALCUL traversent le Formulaire", pg == {"v1": "x" * 80, "L1": 6}, pg)
sp = A.consulter("plaques", {"vue": "formulaire", "fiche": "EEEE", "a": 3, "b": 2, "bx0": "L", "mat": "alu"})
chk("plaques : la saisie traverse aussi (a, b, bords, matériau)", {k: sp["params"].get(k) for k in ("a", "b", "bx0", "mat")} == {"a": 3, "b": 2, "bx0": "L", "mat": "alu"},
    sp["params"])

# ================================================================================================ 3 · les fiches de poutres
print("\n=== 3 · Les fiches de poutres : lisibles sans saisie, symbole avant chiffre, chaque valeur recalculée")
pb, total = [], 0
for fid in POUTRES:
    for var in [v[0] for v in FP.FICHES[fid]["variantes"]] or [None]:
        of = A.consulter("poutres", {"fiche": fid, "var": var})
        faux, vues = formules_fausses(of)
        total += vues
        t = texte(of["tableau"])
        manque = [k for k in ("Domaine de validité", "Convention de signes", "Légende", "Exemple numérique", "Lien direct", "Ouvrir ce cas dans le calculateur",
                              "Imprimer la fiche") if k not in t]
        if faux or of["message"] or manque or "fo-svg" not in of["tableau"] or vues < 4:
            pb.append((fid, var, faux[:2], of["message"], manque, vues))
chk(f"{len(POUTRES)} fiches de poutres, variantes comprises : schéma coté, domaine de validité, convention de signes, légende, exemple numérique, lien "
    f"direct, boutons ; les {total} lignes « = valeurs » de leurs exemples redonnent le résultat écrit", not pb and total > 120, pb[:3])
ofp = A.consulter("poutres", {"fiche": "appuis_P", "var": "milieu"})
t = texte(ofp["tableau"])
chk("deux appuis · charge centrée : R_A = R_B = P/2, M_max = P·L/4, w_max = P·L³/(48·E·I), θ_A = P·L²/(16·E·I) — immédiatement, dans le bloc « Charge "
    "centrée »", all(k in t for k in ("Charge centrée · a = b = L/2", "R_A=P/2", "M_max=P·L/4", "w_max=P·L³/(48·E·I)", "θ_A=P·L²/(16·E·I)")),
    t[t.find("Charge centrée"):][:300])
chk("… et la charge à la distance a par TRONÇON, chacun avec son domaine : AC « 0 ≤ x ≤ a », CB « a ≤ x ≤ L », V, M, θ, w dans chacun",
    "Tronçon AC · 0 ≤ x ≤ a" in t and "Tronçon CB · a ≤ x ≤ L" in t and t.count("V(x)=") == 2 and t.count("w(x)=") == 2 and "θ(x)=" in t)
chk("la formule SYMBOLIQUE précède l'exemple numérique (les blocs de formules, puis « Exemple numérique »)",
    t.index("Valeurs immédiates") < t.index("Par tronçon") < t.index("Exemple numérique"))
L_ = {c: v for c, _f, _va, v, _u in lignes(ofp)}
chk("recette · fiche « deux appuis, 6 m, 20 kN au milieu, IPE 300 » : R_A = R_B = 10,00 kN, M_max = 30,00 kN·m, w_max = 5,13 mm, avec I_y = 8 356,5 cm⁴ "
    "et E = 210 000 MPa écrits dans les données de l'exemple",
    [L_.get(f"ex_{i}") for i in range(4)] == ["10,00", "10,00", "30,00", "5,13"] and "I_y = 8356,5 cm⁴" in t and "E = 210000 MPa" in t, L_)
ofa = A.consulter("poutres", {"fiche": "appuis_P", "var": "a"})
La = {f: v for _c, f, _va, v, _u in lignes(ofa)}
chk("recette · charge excentrée (a = 2 m) : R_A = P·b/L = 13,33 kN, R_B = P·a/L = 6,67 kN, M_max = P·a·b/L = 26,67 kN·m",
    La.get("P·b/L") == "13,33" and La.get("P·a/L") == "6,67" and La.get("P·a·b/L") == "26,67", La)
o2 = A.consulter("poutres", {"fiche": "continue_2_q"})
t2 = texte(o2["tableau"])
chk("recette · fiche « 3 appuis / 2 travées », 2 × 6 m sous 10 kN/m : réactions 22,50 / 75,00 / 22,50 kN, moment sur l'appui central −45,00 kN·m, "
    "moments de travée POSITIFS 25,31 kN·m ; les coefficients exacts 3/8, 5/4, −1/8",
    [lig(o2, k)[3] for k in ("R_A", "R_B", "R_C")] == ["22,50", "75,00", "22,50"] and lig(o2, "M_B")[3:] == ("−45,00", "kN·m")
    and lig(o2, "Mt1")[3] == "25,31" and all(x in t2 for x in ("3/8", "5/4", "−1/8")), [lig(o2, k) for k in ("R_A", "R_B", "M_B", "Mt1")])
o4 = A.consulter("poutres", {"fiche": "continue_4_q"})
t4 = texte(o4["tableau"])
chk("recette · fiche « 5 appuis / 4 travées », 4 × 6 m sous 10 kN/m : réactions 23,57 / 68,57 / 55,71 / 68,57 / 23,57 kN ; coefficients 11/28, 8/7, 13/14, "
    "−3/28, −1/14 ; contrôles d'équilibre Σ R = 240,00 kN et Σ R·x = 2 880,00 kN·m",
    [lig(o4, f"R_{k}")[3] for k in "ABCDE"] == ["23,57", "68,57", "55,71", "68,57", "23,57"] and all(x in t4 for x in ("11/28", "8/7", "13/14", "−3/28", "−1/14"))
    and lig(o4, "eqV")[3] == "240,00" and lig(o4, "eqM")[3] == "2880,00", [lig(o4, k) for k in ("eqV", "eqM")])
chk("poutres continues : la méthode (trois moments, travées égales) et les formules par travée sont écrites ; la fiche distingue la méthode générale "
    "(équations de compatibilité, renvoi au calculateur)", "M_A·L_1 + 2·M_B·(L_1 + L_2) + M_C·L_2" in t4 and "M_A + 4·M_B + M_C" in t4
    and "V_g − q·x" in t4 and "méthode générale" in t4 and "le calculateur résout les équations de compatibilité" in t4)
og = A.consulter("poutres", {"fiche": "generale"})
tg = texte(og["tableau"])
chk("méthode générale : superposition, travée isostatique (table), paramètres initiaux ⟨x − a⟩, équations de compatibilité ; l'exemple de deux travées "
    "inégales (M_B = −48,75 kN·m) ; le calculateur s'y ouvre", all(k in tg for k in ("Superposition", "⟨x − a⟩", "trois moments", "compatibilité", "P·a·b·(L + b)/(6·L)"))
    and lig(og, "g0")[3:] == ("−48,75", "kN·m") and any(d.get("vue") == "calculer" and d.get("L2") == 7.0 for d in sels(og)), lig(og, "g0"))
# le choix visuel : trois étapes ; chaque bouton mène à une fiche connue
ch = [d for d in sels(ofp) if "fiche" in d and "vue" not in d]
chk("le choix visuel : schéma d'appuis (7, dont 3 appuis / 2 travées et 5 appuis / 4 travées), chargement, variante (centrée, à la distance a) ; chaque "
    "bouton mène à une fiche du moteur", ofp["tableau"].count('class="fo-etape"') == 3 and all(d["fiche"] in FP.FICHES for d in ch)
    and {d["fiche"] for d in ch} >= {"appuis_P", "console_P", "enc_app_q", "bi_enc_q", "continue_2_q", "continue_4_q", "continue_3_q", "appuis_q"}
    and "3 appuis · 2 travées" in t and "5 appuis · 4 travées" in t, sorted({d["fiche"] for d in ch}))

# ================================================================================================ 4 · ouvrir dans le calculateur, formules de ce cas
print("\n=== 4 · « Ouvrir ce cas dans le calculateur » et « Formules de ce cas »")
ATTENDU = {("appuis_P", "milieu"): ("M", "30,00"), ("appuis_P", "a"): ("M", "26,67"), ("appuis_q", None): ("M", "45,00"), ("console_P", "bout"): ("M", "−30,00"),
           ("enc_app_q", None): ("M", "−45,00"), ("bi_enc_P", "milieu"): ("M", "15,00"), ("continue_2_q", None): ("M", "−45,00"),
           ("continue_4_q", None): ("R", "68,57"), ("generale", None): ("M", "−48,75")}
pb = []
for (fid, var), (g, att) in ATTENDU.items():
    of = A.consulter("poutres", dict(saisie, vue="formulaire", fiche=fid, var=var))
    sel = next(d for d in sels(of) if d.get("vue") == "calculer")
    oc = A.consulter("poutres", dict(suivre(of, sel), g=g))
    if valeur(oc)[0] != att or oc["params"]["vue"] != "calculer" or oc["params"]["n"] != 1 or oc["message"]:
        pb.append((fid, var, valeur(oc), oc["params"].get("n"), oc["message"]))
chk(f"{len(ATTENDU)} fiches → « Ouvrir ce cas dans le calculateur », depuis une saisie de DEUX charges : le calculateur s'ouvre sur l'exemple de la fiche "
    "(une charge, les portées, la rigidité) et redonne sa valeur (30,00 ; 26,67 ; 45,00 ; −30,00 ; −45,00 ; 15,00 ; −45,00 ; 68,57 ; −48,75)", not pb, pb)
oc = A.consulter("poutres", suivre(ofp, next(d for d in sels(ofp) if d.get("vue") == "calculer")))
ocf = A.consulter("poutres", dict(oc["params"], g="f"))
chk("recette · depuis la fiche centrée, le calculateur dit R_A = R_B = 10,00 kN, M_max = 30,00 kN·m et la flèche 5,13 mm (IPE 300, axe fort)",
    valeur(oc) == ("30,00", "kN·m") and "R_A = 10,00 · R_B = 10,00" in texte(oc["tableau"]) and valeur(ocf) == ("5,13", "mm"), (valeur(oc), valeur(ocf)))
CAS_ACTIF = [({}, ("appuis_q", None)), ({"t1": "P"}, ("appuis_P", "milieu")), ({"t1": "P", "a1": 2}, ("appuis_P", "a")),
             ({"modele": "console", "t1": "P", "a1": 6}, ("console_P", "bout")), ({"modele": "bi_enc", "t1": "P", "a1": 1}, ("bi_enc_P", "a")),
             ({"modele": "continue", "nt": 4}, ("continue_4_q", None)), ({"modele": "continue", "nt": 2, "L2": 5}, ("generale", None)),
             ({"n": 2, "t2": "P"}, ("generale", None)), ({"t1": "tri"}, ("generale", None)), ({"t1": "q", "a1": 1}, ("generale", None)),
             ({"t1": "C"}, ("generale", None))]
mal = []
for p, (fid, var) in CAS_ACTIF:
    oc = A.consulter("poutres", dict(p, vue="calculer"))
    d = next((x for x in sels(oc) if x.get("vue") == "formulaire"), None)
    if not d or d.get("fiche") != fid or d.get("var") != var or "Formules de ce cas" not in texte(oc["tableau"]):
        mal.append((p, d))
chk(f"« Formules de ce cas », dans l'en-tête des résultats du calculateur : {len(CAS_ACTIF)} cas actifs → la fiche qui les décrit (ponctuelle centrée ou à "
    "la distance a, console au bout, continue à travées égales) ; plusieurs charges, triangle, charge partielle, couple, travées inégales → la méthode générale",
    not mal, mal)
pl = [(code, valeur(A.consulter("plaques", suivre(A.consulter("plaques", {"fiche": code}), next(d for d in sels(A.consulter("plaques", {"fiche": code}))
                                                                                                if d.get("vue") == "calculer"))))) for code in FPL.CODES]
chk("plaques : « Ouvrir ce cas dans le calculateur » règle la plaque de l'exemple et ses bords — 8,73 mm (4 appuis), 2,59 mm (4 encastrés), …, comme la fiche",
    dict(pl)["AAAA"] == ("8,73", "mm") and dict(pl)["EEEE"] == ("2,59", "mm") and all(v == lig(A.consulter("plaques", {"fiche": c}), "w_max")[3:] for c, v in pl), pl)
fc = [(b, next((d.get("fiche") for d in sels(A.consulter("plaques", dict(b, vue="calculer"))) if d.get("vue") == "formulaire"), None))
      for b in ({"bx0": "E", "bxa": "E", "by0": "E", "byb": "E"}, {"byb": "L"}, {"bx0": "E", "by0": "E"}, {"bx0": "E", "byb": "L"}, {"bx0": "L"})]
chk("plaques : « Formules de ce cas » → la fiche du préréglage (4 encastrés, 3 appuis + 1 libre, 2 encastrés adjacents) ; un cas refusé, ou d'autres bords "
    "→ la méthode générale et les cas non calculables", [f for _b, f in fc] == ["EEEE", "AAAL", "EAEA", "generale", "generale"], fc)
osf = A.consulter("sections", {"vue": "formulaire"})
osc = A.consulter("sections", suivre(osf, next(d for d in sels(osf) if d.get("vue") == "calculer" and d.get("d"))))
iy_sc = re.search(r'data-sq-res="Iy"[^>]*><span class="sq-l">.*?</span><span class="sq-v">([^<]*)</span>', osc["editeur"]["resultats"])
chk("sections : la fiche « Formules de section » ouvre l'exemple de référence dans l'ÉDITEUR (son document v2 dans l'adresse) — I_y = 5 502,24 cm⁴ "
    "(frontière exacte ; 5 502,47 avec les congés en segments de l'ancien constructeur) ; l'éditeur porte « Formules de section » dans son menu ⋯",
    iy_sc is not None and texte(iy_sc.group(1)) == "5502,24" and "vue=formulaire&amp;fiche=formules" in os_["tableau"], iy_sc and iy_sc.group(1))

# ================================================================================================ 5 · plaques et sections
print("\n=== 5 · Les fiches des plaques et la fiche « Formules de section »")
pb, total = [], 0
for code in PLAQUES:
    of = A.consulter("plaques", {"fiche": code})
    faux, vues = formules_fausses(of)
    total += vues
    t = texte(of["tableau"])
    bords = all(f"{c} · " in t for c in ("x = 0", "x = a", "y = 0", "y = b"))
    if faux or of["message"] or not bords or "D=E·t³/(12·(1 − ν²))" not in t.replace(" = ", "=") and code != "generale":
        pb.append((code, faux[:2], of["message"], bords))
chk(f"{len(PLAQUES)} fiches de plaques : les QUATRE BORDS nommés sur le dessin (x = 0, x = a, y = 0, y = b), D = E·t³/(12·(1 − ν²)) ; les {total} lignes "
    "« = valeurs » de leurs exemples se recalculent", not pb and total > 30, (pb[:3], total))
oa = A.consulter("plaques", {"fiche": "AAAA"})
ta = texte(oa["tableau"])
chk("fiche 4 appuis : a, b, t, E, ν, q, axes, hypothèses (plaque mince, petites flèches), w = α·q·L⁴/D, M = β·q·L², L = min(a ; b), Navier et Lévy avec "
    "leur référence, le point de lecture, la table des coefficients (6 rapports, ν = 0,3), le domaine 0,1 ≤ a/b ≤ 10",
    all(k in ta for k in ("épaisseur constante", "coefficient de Poisson", "Petites flèches", "α·q·L⁴/D", "β·q·L²", "min(a ; b)", "Navier", "Lévy", "tableau 8",
                         "Point de lecture", "0,1 ≤ a/b ≤ 10")) and oa["tableau"].count("<tr", oa["tableau"].index("fo-tab-p")) >= 7)
chk("recette · plaque 2,00 × 1,50 m, 10 mm, acier, 5 kN/m² : 8,73 mm sur quatre appuis, AVEC l'alerte de domaine (au-delà de t/2) dans la fiche ; "
    "2,59 mm sur quatre encastrés", lig(oa, "w_max")[3:] == ("8,73", "mm") and "dépasse t/2" in ta
    and lig(A.consulter("plaques", {"fiche": "EEEE"}), "w_max")[3:] == ("2,59", "mm"), lig(oa, "w_max"))
te = texte(A.consulter("plaques", {"fiche": "EAEA"})["tableau"])
tl = texte(A.consulter("plaques", {"fiche": "AAAL"})["tableau"])
chk("le point de lecture quand le maximum n'est pas au centre : deux encastrés adjacents (position par rapport, colonne x/a ; y/b), trois appuis + un libre "
    "(milieu du bord libre)", "n'est PAS au centre" in te and "x/a ; y/b" in te and "MILIEU DU BORD LIBRE" in tl)
tgp = texte(A.consulter("plaques", {"fiche": "generale"})["tableau"])
chk("fiche « Autres bords » : Lévy 17, superposition 9, NON CALCULABLES 55 sur 81, la raison, aucune valeur approchée ; le domaine et ses alertes",
    "17 combinaisons" in tgp and "9 combinaisons" in tgp and "55 combinaisons" in tgp and "sans valeur approchée" in tgp and "Petites flèches" in tgp)
osf_t = texte(osf["tableau"])
chk("fiche « Formules de section » : Green, aire et centre de gravité, Huygens-Steiner, axes principaux, modules ; formes simples contre le moteur ; "
    "la torsion dite (méthode ou « non calculé » et sa raison) ; l'exemple HEA 200 + plat 220 × 12 en document v2, au moteur exact — A = 80,23 cm², "
    "I_y = 5 502,24 cm⁴ (5 502,47 avant : congés en segments)",
    all(k in osf_t for k in ("Green", "Σ A_i·y_i / Σ A_i", "I_y,i + A_i·(z_i − z_G)²", "√(((I_y − I_z)/2)² + I_yz²)", "b·h³/12", "centre de cisaillement",
                             "non calculé", "Saint-Venant")) and lig(osf, "A")[3] == "80,23" and lig(osf, "Iy")[3:] == ("5502,24", "cm⁴"), (lig(osf, "A"), lig(osf, "Iy")))
chk("les intégrales de Green écrivent l'indice composé en indice — z<sub>k+1</sub> —, jamais « z_{k+1} » brut (vu sur une capture, 01/12/2026)",
    "z<sub>k+1</sub>" in osf["tableau"] and "y<sub>k+1</sub>" in osf["tableau"] and "_{" not in osf["tableau"],
    re.findall(r".{20}_\{.{8}", osf["tableau"])[:2])
ex8 = {d["d"] for d in sels(osf) if d.get("vue") == "calculer" and d.get("d")}
from api_web import biblio_sections as BS_  # noqa: E402
from rdm import section_exemples as EX_  # noqa: E402
evid = BS_.encoder(EX_.exemple("plat_perce"))
ov = A.consulter("sections", {"vue": "calculer", "d": evid})
chk("les huit exemples de l'éditeur s'ouvrent depuis la fiche (leur document v2) ; le plat percé s'ouvre dans l'éditeur, sans signalement",
    {BS_.encoder(EX_.exemple(k)) for k in EX_.CLES} <= ex8 and ov["params"]["vue"] == "calculer"
    and not [x for x in ov["editeur"]["signalements"] if x["niveau"] != "information"], len(ex8))
chk("les dessins des fiches ne se cliquent pas (rien ne changerait la saisie gardée) : aucun data-glisser, aucun bord cliquable",
    all("data-glisser" not in A.consulter(r_, {"vue": "formulaire"})["tableau"] for r_ in A.CLES)
    and 'role="button"' not in A.consulter("plaques", {"fiche": "EEEE"})["tableau"])

# ================================================================================================ 6 · le HTML, l'impression
print("\n=== 6 · Le HTML tient, l'impression, l'adresse")
VIDES = {"input", "br", "path", "circle", "rect", "col", "ellipse", "img", "hr"}


class Pile(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.pile, self.fautes = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in VIDES:
            self.pile.append(tag)

    def handle_endtag(self, tag):
        if tag in VIDES:
            return
        if not self.pile or self.pile[-1] != tag:
            self.fautes.append((tag, self.pile[-3:]))
        else:
            self.pile.pop()


mal, n_sel = [], 0
TOUTES = [("poutres", {"fiche": f, "var": v}) for f in POUTRES for v in ([x[0] for x in FP.FICHES[f]["variantes"]] or [None])] + \
         [("plaques", {"fiche": c}) for c in PLAQUES] + [("sections", {"vue": "formulaire"})]
for rub, p in TOUTES:
    o_ = A.consulter(rub, p)
    for zone in ("barre", "tableau", "bande", "pourquoi", "sources"):
        pi = Pile()
        pi.feed(o_[zone])
        if pi.fautes or pi.pile:
            mal.append((rub, p, zone, pi.fautes[:1], pi.pile[:3]))
    for x in re.findall(r'data-sel="([^"]+)"', o_["tableau"] + o_["bande"]):
        n_sel += isinstance(json.loads(html.unescape(x)), dict)
    if 'class="cur' in o_["tableau"] or "rdm-imp" not in o_["tableau"] or "data-imprimer" not in o_["tableau"] or "data-copier" not in o_["tableau"] \
            or o_["bande"]:
        mal.append((rub, p, "imprimer / lien / cur / bande"))
chk(f"{len(TOUTES)} fiches : HTML bien formé, les {n_sel} data-sel en JSON, l'en-tête d'impression, « Imprimer la fiche » et « Lien direct » (data-copier) ; "
    "aucune classe « cur » dans le cadre, aucune bande dessous", not mal and n_sel > 200, (mal[:3], n_sel))


def ordre(tab):
    """L'ORDRE d'une fiche (retour du propriétaire, 01/12/2026 : « je ne vois pas les formules ») : le schéma, les FORMULES,
    le bloc REPLIÉ (domaine, convention, légende : fermé — hidden, aria-expanded « false »), l'exemple numérique s'il y en
    a un. None si tout y est ; sinon ce qui manque."""
    tab = tab[max(0, tab.find('<article class="fo-fiche"')):]                  # la fiche seule (le choix visuel la précède)
    i_fig = tab.find('class="rdm-dessin fo-dessin"')
    i_f = min([m_.start() for m_ in re.finditer(r'class="fo-(?:f|tab)[" ]', tab)] or [-1])
    i_rep = tab.find('class="fo-repli"')
    i_ex = tab.find('class="fo-s fo-ex"')
    c_ = re.search(r'<div class="fo-repli-c"[^>]*>', tab)
    ferme = bool(c_) and " hidden" in c_.group(0) and 'data-replier="1" aria-expanded="false"' in tab
    bon = 0 <= i_fig < i_f < i_rep and (i_ex < 0 or i_rep < i_ex) and ferme and "fo-flux" in tab
    return None if bon else (i_fig, i_f, i_rep, i_ex, ferme)


ordres = [(rub, p, ordre(A.consulter(rub, p)["tableau"])) for rub, p in TOUTES]
ordres = [x for x in ordres if x[2]]
chk(f"{len(TOUTES)} fiches : le schéma, puis les FORMULES (à côté du schéma au PC : .fo-flux), puis le domaine, la convention et la légende "
    "REPLIÉS (fermés à l'écran), puis l'exemple numérique", not ordres, ordres[:3])
t_rep = texte(A.consulter("poutres", {"fiche": "appuis_q"})["tableau"])
chk("le bloc replié garde tout : domaine de validité, convention de signes, légende (P, q, L, E·I…) — il s'imprime en entier",
    all(k in t_rep for k in ("Domaine de validité, convention de signes, légende", "Domaine de validité", "Convention de signes", "Légende", "M(x) > 0 quand")),
    t_rep[t_rep.find("Domaine de validité, convention"):][:200])
li = re.search(r'data-copier="([^"]+)"', A.consulter("poutres", {"fiche": "continue_4_q"})["tableau"]).group(1)
chk("le lien direct d'une fiche est une adresse relative de la page, sans la saisie : « bibliotheque-autres?rubrique=poutres&fiche=continue_4_q »",
    html.unescape(li) == "bibliotheque-autres?rubrique=poutres&fiche=continue_4_q", li)
for rub, p in (("poutres", {"fiche": "bi_enc_P", "var": "a"}), ("plaques", {"fiche": "EAEA"}), ("sections", {"vue": "formulaire"})):
    rr = json.loads(R.traiter(json.dumps({"action": "consulter", "bibliotheque": "autres", "rubrique": rub, "params": p})))
    rr2 = json.loads(R.traiter(json.dumps({"action": "consulter", "bibliotheque": "autres", "rubrique": rub, "params": rr["params"]})))
    chk(f"{rub} {p} : le routeur rend la fiche, et ses paramètres relus (l'adresse rechargée) redonnent la MÊME fiche",
        rr["ok"] and rr2["ok"] and rr2["tableau"] == rr["tableau"] and rr2["params"] == rr["params"], rr.get("erreur"))

# ================================================================================================ 7 · mutations
print("\n=== 7 · Mutations")
memo = FP.FICHES["appuis_P"]["particulier"]["milieu"]
try:
    FP.FICHES["appuis_P"]["particulier"]["milieu"] = (memo[0], tuple(dict(q, f="P·L/5") if q["sym"] == "M_max" else q for q in memo[1]))
    om = A.consulter("poutres", {"fiche": "appuis_P"})
    chk("mutation « M_max = P·L/5 » dans le moteur des fiches : la fiche est REFUSÉE (« Fiche refusée »), aucune valeur fausse affichée",
        "Fiche refusée" in texte(om["tableau"]) and om["bande"] == "" and "30,00" not in om["tableau"] and "24,00" not in om["tableau"], texte(om["tableau"])[:200])
finally:
    FP.FICHES["appuis_P"]["particulier"]["milieu"] = memo
memo_v = FO.vue_lue
try:
    FO.vue_lue = lambda brut, est_calcul, defaut: ("formulaire", None)
    chk("mutation « toute adresse ouvre le Formulaire » : une ancienne adresse de calcul ne retrouve plus son écran — le contrôle 1 la voit",
        A.consulter("poutres", {"modele": "continue", "nt": 3})["params"]["vue"] == "formulaire")
finally:
    FO.vue_lue = memo_v
memo_g = FO.garder
try:
    FO.garder = lambda brut, est_calcul: {}
    f_ = A.consulter("poutres", suivre(c1, {"vue": "formulaire", "fiche": "appuis_q"}))
    c_ = A.consulter("poutres", suivre(f_, {"vue": "calculer"}))
    chk("mutation « la saisie n'est pas gardée » : le retour au calculateur perd la saisie — le contrôle 2 la voit", c_["tableau"] != c1["tableau"])
finally:
    FO.garder = memo_g
memo_r = FO.repli
try:
    FO.repli = lambda titre, contenu, cle="hyp": memo_r(titre, contenu, cle).replace(" hidden>", ">")
    chk("mutation « le bloc du domaine, de la convention et de la légende est ouvert à l'écran » : le contrôle de l'ordre la voit",
        ordre(A.consulter("poutres", {"fiche": "console_q"})["tableau"]) is not None)
    FO.repli = lambda titre, contenu, cle="hyp": ""
    chk("mutation « le domaine, la convention et la légende ont disparu » : le contrôle de l'ordre la voit",
        ordre(A.consulter("plaques", {"fiche": "EEEE"})["tableau"]) is not None)
finally:
    FO.repli = memo_r
memo_mf = FO.mf
try:
    FO.mf = FO.m                                                     # les indices composés laissés bruts
    chk("mutation « l'indice composé laissé entre accolades » : « z_{k+1} » réapparaît dans la fiche des sections — le contrôle la voit",
        "_{" in A.consulter("sections", {"vue": "formulaire"})["tableau"])
finally:
    FO.mf = memo_mf
memo_x = FO.flux
try:
    FO.flux = lambda figure, formules: figure                       # les formules perdues : le schéma seul
    chk("mutation « le schéma sans ses formules » : le contrôle de l'ordre la voit", ordre(A.consulter("poutres", {"fiche": "bi_enc_q"})["tableau"]) is not None)
finally:
    FO.flux = memo_x
chk("après les mutations, tout est revenu (30,00 kN·m ; une ancienne adresse ouvre Calculer ; l'ordre des fiches)", lig(A.consulter("poutres", {}), "ex_2")[3] == "30,00"
    and A.consulter("poutres", {"modele": "continue"})["params"]["vue"] == "calculer" and ordre(A.consulter("poutres", {"fiche": "console_q"})["tableau"]) is None)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
