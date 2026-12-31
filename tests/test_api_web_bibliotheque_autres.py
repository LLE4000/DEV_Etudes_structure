# -*- coding: utf-8 -*-
"""La BIBLIOTHÈQUE « AUTRES » du site (api_web/biblio_autres.py et ses trois outils : biblio_poutres, biblio_plaques,
biblio_sections ; docs/site/BIBLIOTHEQUE_AUTRES.md).

    /usr/bin/python3.12 tests/test_api_web_bibliotheque_autres.py

Ce que la suite prouve :
  1. le CONTRAT des bibliothèques (la même porte que Béton armé et Acier), par le routeur ;
  2. CHAQUE FORMULE AFFICHÉE SE RECALCULE : pour chaque ligne de chaque feuille de calcul, l'expression « = valeurs » est
     relue ici, évaluée, et comparée au résultat écrit à côté d'elle — sur des dizaines de cas des trois outils ;
  3. l'écran dit ce que le moteur calcule (bande, résultats), ne demande que ce qui sert (ν vient du matériau), REFUSE ce
     qui n'est pas pris en charge sans afficher de valeur, et dit ce qui n'est pas calculé ;
  4. les gestes : chaque bouton porte des paramètres lisibles, ajouter / retirer / dupliquer rendent un état cohérent, les
     pièces qui se glissent disent ce que le geste règle ;
  5. échappement, paramètres illisibles, mutations.
"""
import html
import json
import math
import os
import re
import sys

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)

from api_web import biblio_autres as A  # noqa: E402
from api_web import biblio_plaques as BPL  # noqa: E402
from api_web import biblio_poutres as BPO  # noqa: E402
from api_web import biblio_sections as BS  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ancien_biblio_sections as BSA  # noqa: E402  (l'ancien écran : ses adresses)
from rdm import section_exemples as EX  # noqa: E402
from rdm import section_libre as SL  # noqa: E402
from api_web import routeur as R  # noqa: E402
from rdm import plaques as PL  # noqa: E402
from rdm import poutres as P  # noqa: E402

OK, KO = [], []
NBSP, FINE = " ", " "


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:340]}"))


def req(**k):
    return json.loads(R.traiter(json.dumps(k)))


def texte(h):
    return html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<sub>(.*?)</sub>", r"_\1", h or ""))).replace(NBSP, " ").replace(FINE, "")


def nombre(t):
    """« −1 105,88 » → −1105.88 (le nombre tel que l'écran l'écrit)."""
    return float(t.replace(FINE, "").replace(NBSP, "").replace(" ", "").replace("−", "-").replace(",", "."))


def valeur(o):
    m_ = re.search(r'<b class="bib-val">(.*?)<small>(.*?)</small></b>', o["bande"], re.S)
    return (texte(m_.group(1)), texte(m_.group(2))) if m_ else (None, None)


_SUP = {"²": "**2", "³": "**3", "⁴": "**4", "⁵": "**5"}


def evaluer(expr):
    """L'expression « = valeurs » d'une ligne de feuille, évaluée : × ÷ puissances, racines, virgule décimale."""
    s = texte(expr).replace(" ", "").replace("−", "-").replace("×", "*").replace(",", ".")
    for k, v in _SUP.items():
        s = s.replace(k, v)
    s = s.replace("^", "**").replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    s = re.sub(r"√(\d+(?:\.\d+)?)", r"math.sqrt(\1)", s).replace("√(", "math.sqrt(")
    if not re.fullmatch(r"[0-9+\-*/().mathsqr]+", s):
        raise ValueError(f"expression non numérique : {s[:60]}")
    return eval(s, {"math": math})                       # noqa: S307 — une expression arithmétique écrite par le moteur


def lignes(o):
    """[(clé, formule générale, valeurs, résultat, unité)] de la feuille de calcul."""
    out = []
    for cle, c in re.findall(r'<tr data-terme="([^"]*)"[^>]*>(.*?)</tr>', o["tableau"], re.S):
        va = re.search(r'<span class="va">= (.*?)</span>', c, re.S)
        val = re.search(r'<td class="v"><b>(.*?)</b>(?:' + NBSP + r'<span class="u">(.*?)</span>)?', c, re.S)
        fo = re.search(r'<span class="fo">(.*?)</span>', c, re.S)
        out.append((cle, texte(fo.group(1)) if fo else "", va.group(1) if va else "", texte(val.group(1)), texte(val.group(2) or "")))
    return out


def formules_fausses(o):
    """Les lignes dont « = valeurs » ne redonne pas le résultat écrit (à une demi-unité du dernier chiffre et 3 ‰ près)."""
    faux, vues = [], 0
    for cle, _fo, va, val, _u in lignes(o):
        if not va or va.startswith("min(") or va.startswith("contrôle"):
            continue
        if cle == "rapport":                             # (lot DH, étape 5 : « 6 000 / 9,62 = L/624 », le rapport publié, recalculé lui aussi)
            val = val.removeprefix("L/").removeprefix("> ")
        try:
            x = evaluer(va)
            v = nombre(val)
        except Exception as ex:                          # noqa: BLE001 — toute ligne illisible est une faute
            faux.append((cle, "illisible", texte(va)[:60], str(ex)[:40]))
            continue
        vues += 1
        nd = len(val.split(",")[1]) if "," in val else 0
        if abs(x - v) > 0.6 * 10 ** -nd + 3e-3 * abs(v):
            faux.append((cle, round(x, 5), v, texte(va)[:80]))
    return faux, vues


# (le 01/12/2026, Poutres et Plaques s'ouvrent sur le FORMULAIRE quand l'adresse ne porte aucune donnée de calcul — demande du
#  propriétaire ; le calculateur « par défaut » se demande donc par sa vue : le test SUIT, il ne change pas ce qu'il contrôle)
CALC = {"vue": "calculer"}


def sels(o, zone="tableau"):
    return [json.loads(html.unescape(x)) for x in re.findall(r'data-sel="([^"]+)"', o[zone])]


# ================================================================================================ 1 · le contrat
print("=== 1 · Le contrat des bibliothèques")
chk("la bibliothèque se déclare : clé « autres », page « bibliotheque-autres », trois rubriques (Poutres, Plaques, Sections) avec une icône chacune",
    A.BIBLIOTHEQUE == "autres" and A.PAGE == "bibliotheque-autres" and A.CLES == ("poutres", "plaques", "sections")
    and all(ic in __import__("api_web.icones", fromlist=["ICONES"]).ICONES for _, _, _, ic in A.RUBRIQUES), A.RUBRIQUES)
CLES = {"rubrique", "bibliotheque", "titre", "barre", "tableau", "bande", "pourquoi", "sources", "fiche", "params", "message"}
for rub in A.CLES:
    o = A.consulter(rub, None)
    if rub == "sections":
        # (l'éditeur de section, refonte 7/8 : le contrat plus « editeur » ; ni bande, ni sources, ni « Pourquoi ? » — la note
        #  PDF et le volet Détails les portent ; spec RS2 § 12.3 — le contrôle SUIT ce changement voulu)
        chk("sections : les onze clés du contrat et « editeur », la coque de l'éditeur, barre, bande et sources vides, aucun message",
            set(o) == CLES | {"editeur"} and o["rubrique"] == rub and o["bibliotheque"] == "autres" and o["message"] is None and "data-sq-editeur" in o["tableau"]
            and o["barre"] == o["bande"] == o["sources"] == "" and o["fiche"] is None, set(o) ^ (CLES | {"editeur"}))
    else:
        # (31/12/2026 : une fiche de formules n'a plus de bande — elle répétait un résultat de son propre exemple)
        chk(f"{rub} : les onze clés du contrat, des fragments HTML non vides (aucune bande sous une fiche), aucun message par défaut, la rubrique nommée",
            set(o) == CLES and o["rubrique"] == rub and o["bibliotheque"] == "autres" and o["message"] is None and len(o["tableau"]) > 2000
            and o["bande"] == "" and "bib-src" in o["sources"] and "bib-pq-h" in o["pourquoi"] and o["fiche"] is None, set(o) ^ CLES)
    rr = req(action="consulter", bibliotheque="autres", rubrique=rub, params=o["params"])
    chk(f"{rub} : le routeur rend la même rubrique, relisible en JSON, et les paramètres relus redonnent le même écran",
        rr["ok"] and rr["rubrique"] == rub and rr["tableau"] == o["tableau"] and rr["bande"] == o["bande"] and json.dumps(rr))
m0 = A.menu("plaques")
chk("le menu : trois entrées, celle qui est ouverte allumée", m0.count("data-rubrique=") == 3 and 'class="bib-m on" data-rubrique="plaques"' in m0)
o = A.consulter("torsion", None)
chk("une rubrique inconnue ouvre la première, et le message le dit", o["rubrique"] == "poutres" and "torsion" in (o["message"] or ""))
try:
    A.consulter("poutres", None, "ailleurs")
    chk("un hôte inconnu est refusé", False)
except ValueError:
    chk("un hôte inconnu est refusé", True)

# ================================================================================================ 2 · poutres
print("\n=== 2 · Poutres : chaque formule affichée se recalcule")
CAS_POUTRES = [
    CALC, {"modele": "console", "L1": "3"}, {"modele": "enc_app"}, {"modele": "bi_enc"}, {"modele": "continue"}, {"modele": "continue", "nt": 3},
    {"t1": "P", "a1": 2}, {"t1": "P"}, {"t1": "tri"}, {"t1": "tri", "s1": "decroissante"}, {"modele": "console", "t1": "P", "a1": 2, "L1": 3},
    {"modele": "console", "t1": "tri", "s1": "decroissante"}, {"modele": "enc_app", "t1": "P"}, {"modele": "enc_app", "t1": "P", "a1": 1.5},
    {"modele": "bi_enc", "t1": "P"}, {"modele": "bi_enc", "t1": "P", "a1": 2}, {"t1": "q", "v1": -10},
    {"n": 3, "t1": "q", "a1": 1, "b1": 4, "t2": "P", "a2": 2, "t3": "C", "a3": 4.5},
    {"modele": "enc_app", "n": 3, "t1": "tri", "a1": 1, "b1": 4, "t2": "P", "a2": 2, "v2": -7, "t3": "C", "a3": 4.5, "rig": "bois"},
    {"modele": "bi_enc", "n": 2, "t1": "tri", "s1": "decroissante", "a1": 0.5, "b1": 5, "t2": "q", "v2": 3, "rig": "sans"},
    {"modele": "console", "n": 3, "t1": "q", "a1": 1, "b1": 2.5, "t2": "C", "a2": 2, "t3": "tri", "L1": 3, "rig": "libre"},
    {"modele": "continue", "nt": 4, "L1": 4, "L2": 5, "L3": 3.5, "L4": 6, "n": 4, "t1": "q", "a1": 1, "b1": 11, "t2": "P", "v2": 25, "a2": 6.5, "t3": "C", "v3": 15,
     "a3": 4, "t4": "tri", "v4": 8, "a4": 9, "s4": "decroissante", "x": 7.3},
    {"modele": "continue", "nt": 5, "L1": 3, "rig": "acier", "fam": "HEA", "axe": "z"}, {"n": 0},
    # (24/12/2026) des cornières, libres (la flexion déviée) et tenues latéralement
    {"fam": "L", "profil": "L 100x100x10", "L1": 3, "v1": 3}, {"fam": "LI", "profil": "L 150x90x10", "axe": "z", "modele": "continue", "nt": 2, "L1": 3, "v1": 1.5},
    {"fam": "L", "profil": "L 20x20x3", "L1": 1, "v1": 0.1, "n": 2, "t2": "P", "v2": 0.05}, {"fam": "LI", "lat": "tenue", "modele": "enc_app", "t1": "P", "a1": 1.5},
]
total, pb = 0, []
for p in CAS_POUTRES:
    o = A.consulter("poutres", p)
    faux, vues = formules_fausses(o)
    total += vues
    if faux or o["message"]:
        pb.append((p, faux[:2], o["message"]))
chk(f"{len(CAS_POUTRES)} poutres (cinq modèles, quatre charges, superpositions, quatre rigidités) : les {total} expressions « = valeurs » de leurs feuilles "
    "redonnent le résultat écrit à côté d'elles", not pb and total > 250, pb[:2])
o = A.consulter("poutres", CALC)
sol = P.resoudre("appuis", [6.0], [{"type": "q", "v": 10.0, "a": 0.0, "b": 6.0}], 210000.0 * 8356.11 * 1e-5)
chk("par défaut : deux appuis, 6 m, q = 10 kN/m, IPE 300 — la bande dit M_max = 45,00 kN·m (q·L²/8, à la main) et σ = M/W_el = 80,8 MPa",
    valeur(o) == ("45,00", "kN·m") and "80,8" in texte(o["bande"]) and "x = 3,00 m" in texte(o["bande"]), (valeur(o), texte(o["bande"])[:120]))
li = {c: (fo, va, val, u) for c, fo, va, val, u in lignes(o)}
chk("par défaut : un CAS D'ÉCOLE — la feuille écrit q·L/2, q·L²/8, 5·q·L⁴/384/(E·I) et leurs valeurs ; la flèche 9,62 mm est celle du moteur",
    li["M_max"][0] == "q·L²/8" and li["R_A"][0] == "q·L/2" and li["EIf_max"][0] == "(5·q·L⁴/384)/(E·I)" and "Formulaire · deux appuis" in texte(o["tableau"])
    and abs(nombre(li["EIf_max"][2]) - sol.extremes["EIf_max"][0] / sol.EI * 1000) < 0.006, li.get("EIf_max"))
from acier.profiles import catalogue as KA  # noqa: E402

fiche_ipe = KA.par_nom()["IPE 300"]
chk("par défaut : I_y et W_el,y de l'IPE 300 sont LUS au catalogue de la Bibliothèque Acier (8 356 cm⁴, 557 cm³) et dits dans les hypothèses",
    "IPE 300" in texte(o["tableau"]) and "8356,5 cm⁴" in texte(o["tableau"]) and "557,1 cm³" in texte(o["tableau"])
    and abs(fiche_ipe["Iy"] - 8356.5) < 0.06 and abs(fiche_ipe["Wel_y"] - 557.1) < 0.06, texte(o["tableau"])[texte(o["tableau"]).find("Rigidité"):][:160])
o2 = A.consulter("poutres", {"n": 2, "t2": "P", "a2": 2})
chk("deux charges : plus de cas d'école — la feuille montre la SUPERPOSITION (travée isostatique charge par charge, paramètres initiaux, section d'extremum)",
    "Formulaire ·" not in texte(o2["tableau"]) and "Travée isostatique" in texte(o2["tableau"]) and "Paramètres initiaux" in texte(o2["tableau"])
    and "Moment maximal en travée" in texte(o2["tableau"]))
s2 = P.resoudre("appuis", [6.0], [{"type": "q", "v": 10.0, "a": 0.0, "b": 6.0}, {"type": "P", "v": 20.0, "a": 2.0}])
chk("deux charges : la bande dit le moment maximal du moteur et son abscisse", abs(nombre(valeur(o2)[0]) - s2.extremes["M_max"][0]) < 0.006
    and f"x = {s2.extremes['M_max'][1]:.2f}".replace(".", ",") in texte(o2["bande"]), valeur(o2))
oc = A.consulter("poutres", {"modele": "continue", "nt": 3, "L1": 4, "L2": 5, "L3": 4, "n": 2, "t1": "q", "t2": "P", "a2": 6.5})
tx = texte(oc["tableau"])
chk("poutre continue : les trois moments sont écrits appui par appui, le tranchant d'une travée intérieure s'appelle V_Bd (et non R_B, la réaction de l'appui)",
    "Clapeyron" in tx and "M_A·L_1 + 2·M_B·(L_1 + L_2) + M_C·L_2" in tx and "V_Bd" in tx and "tranchant à droite de B" in tx)
chk("poutre continue : la bande nomme le moment SUR APPUI quand c'est lui le plus grand", "sur l'appui" in texte(oc["bande"]) and valeur(oc)[0].startswith("−"), texte(oc["bande"])[:90])
os_ = A.consulter("poutres", {"rig": "sans", "g": "f"})
chk("sans rigidité : aucune donnée E ou I demandée, la flèche est donnée × E·I (kN·m³) et l'écran le dit",
    valeur(os_)[1] == "kN·m³" and 'data-param="E"' not in os_["barre"] and 'data-param="profil"' not in os_["barre"] and "choisir une rigidité" in texte(os_["bande"]))
# (24/12/2026) une CORNIÈRE libre latéralement fléchit aussi de côté (rdm/flexion_deviee ; à la main et par fibres dans
# tests/test_rdm_flexion_deviee.py) ; l'écran la calculait avec I_y et W_el,y, sans dire qu'il la supposait tenue
CORN = {"vue": "calculer", "L1": 3, "v1": 3, "fam": "L", "profil": "L 100x100x10"}
ocl = {g: A.consulter("poutres", dict(CORN, g=g)) for g in ("f", "M")}
oct_ = {g: A.consulter("poutres", dict(CORN, g=g, lat="tenue")) for g in ("f", "M")}
chk("L 100×100×10, 3 m, 3 kN/m : LIBRE par défaut — flèche 13,01 mm, latérale 7,63 mm, σ = 170,5 MPa ; I = I_y − I_yz²/I_z = 115,84 cm⁴ et W = 19,80 cm³ "
    "sont dans la feuille, l'hypothèse dit « libre latéralement » et le centre de cisaillement",
    valeur(ocl["f"]) == ("13,01", "mm") and "flèche latérale 7,63 mm" in texte(ocl["f"]["bande"]) and "σ = 170,5 MPa" in texte(ocl["M"]["bande"])
    and ocl["f"]["params"]["lat"] == "libre" and {c: v for c, _f, _v, v, _u in lignes(ocl["f"])}.get("Idev") == "115,84"
    and "libre latéralement" in texte(ocl["f"]["tableau"]) and "centre de cisaillement" in texte(ocl["f"]["tableau"]), (texte(ocl["f"]["bande"])[:140], texte(ocl["M"]["bande"])[:140]))
chk("… TENUE latéralement : le calcul d'avant (8,53 mm ; 137,1 MPa), dit comme tel dans l'hypothèse, sans flèche latérale",
    valeur(oct_["f"]) == ("8,53", "mm") and "σ = 137,1 MPa" in texte(oct_["M"]["bande"]) and "tenue latéralement sur toute sa longueur" in texte(oct_["f"]["tableau"])
    and "flèche latérale" not in texte(oct_["f"]["tableau"] + oct_["f"]["bande"]), texte(oct_["f"]["bande"])[:140])
b150 = texte(A.consulter("poutres", dict(CORN, fam="LI", profil="L 150x90x10"))["barre"])
chk("les axes d'une cornière ne sont ni « fort » ni « faible » : « parallèle à l'aile de … » ; un IPE garde les siens et n'a pas ce réglage",
    "axe fort" not in texte(ocl["f"]["barre"]) and "y (parallèle à l'aile de 90)" in b150 and "z (parallèle à l'aile de 150)" in b150
    and "y (parallèle à une aile)" in texte(ocl["f"]["barre"]) and "y (axe fort)" in texte(o["barre"]) and 'data-param="lat"' not in o["barre"], b150[-200:])


def tenues_non_dites(rendre=A.consulter):
    """Les profilés à I_yz ≠ 0 que l'écran calcule avec I_y ou W_el,y seuls SANS dire qu'il les suppose tenus latéralement :
    la classe de l'erreur, sur toutes les cornières du catalogue, les deux axes et les deux réglages."""
    faux = []
    for p in KA.profils():
        if abs(p["Iyz"]) <= 1e-9 * (p["Iy"] + p["Iz"]):
            continue
        for axe in ("y", "z"):
            for lat in ("libre", "tenue"):
                _L, oo = BPO.lire({"rig": "acier", "fam": p["famille"], "profil": p["nom"], "axe": axe, "lat": lat})
                sol_ = P.resoudre("appuis", [6.0], [{"type": "q", "v": 1.0, "a": 0.0, "b": 6.0}], oo["EI"])
                dit = "tenue latéralement" in texte(" ".join(rendre_hyp(sol_, oo)))
                seul = abs(oo["I"] / p["I" + axe] - 1.0) < 1e-6 or abs(oo["W"] / p["Wel_" + axe] - 1.0) < 1e-6
                if seul != dit or dit != (lat == "tenue"):
                    faux.append((p["nom"], axe, lat, oo["I"], dit))
    return faux


from acier.profiles import catalogue as KA  # noqa: E402

rendre_hyp = BPO._hypotheses
faux = tenues_non_dites()
chk("les 233 cornières × 2 axes × 2 réglages : un calcul fait avec I_y et W_el,y seuls porte toujours la mention « tenue latéralement », un calcul libre jamais",
    not faux, faux[:3])
memo_libre = BPO.FD.libre
try:
    BPO.FD.libre = lambda p, axe: {"I": p["I" + axe], "W": p["Wel_" + axe], "lateral": 0.0, "y": 0.0, "z": 0.0}
    faux = tenues_non_dites()
    chk(f"mutation « une cornière libre calculée avec I_y et W_el,y » : vue ({len(faux)} cas)", len(faux) == 466, faux[:2])
finally:
    BPO.FD.libre = memo_libre
ob = A.consulter("poutres", {"rig": "bois"})
chk("section bois : classe et section du module bois (C24, E_0,mean = 11 000 MPa), I = b·h³/12 écrit, flèche instantanée dite",
    "E_0,mean = 11000 MPa" in texte(ob["tableau"]) and "b·h³/12" in texte(ob["tableau"]) and "ni fluage" in texte(ob["tableau"]), texte(ob["tableau"])[:0])
# la gestion des charges : b absent = toute la poutre ; ajouter, retirer
chk("une charge sur toute la poutre n'écrit pas b dans l'adresse : elle SUIT la portée quand on la change",
    "b1" not in o["params"] and "b1" not in A.consulter("poutres", {"L1": 8})["params"]
    and abs(nombre(valeur(A.consulter("poutres", {"L1": 8}))[0]) - 80.0) < 0.006)
o3 = A.consulter("poutres", {"n": 3, "t1": "q", "a1": 1, "b1": 4, "t2": "P", "a2": 2, "t3": "C", "a3": 4.5})
ret = [d for d in sels(o3) if d.get("n") == 2]
apres = A.consulter("poutres", dict(o3["params"], **ret[1]))
chk("« Retirer la charge 2 » : il reste deux charges, la troisième a pris son rang (couple en 4,5 m), aucune clé de la charge 3 ne reste",
    len(ret) == 3 and apres["params"]["n"] == 2 and apres["params"]["t2"] == "C" and apres["params"]["a2"] == 4.5 and "t3" not in apres["params"], apres["params"])
aj = [d for d in sels(o3) if d.get("n") == 4]
chk("« + Charge » : quatre boutons (répartie, triangle, ponctuelle, couple) ; à huit charges, plus aucun",
    sorted(d["t4"] for d in aj) == ["C", "P", "q", "tri"] and not [d for d in sels(A.consulter("poutres", {"n": 8})) if d.get("n") == 9])
gl = [json.loads(html.unescape(x)) for x in re.findall(r'data-glisser="([^"]+)"', o3["tableau"])]
chk("chaque charge se GLISSE : le dessin dit ce que le geste règle (a et b d'une charge répartie, a d'une ponctuelle), l'échelle, le pas, les bornes 0 … L",
    [sorted(g["x"]) for g in gl] == [["a1", "b1"], ["a2"], ["a3"]] and all(g["min"] == 0 and g["max"] == 6 and g["ech"] > 10 and g["pas"] == 0.05 for g in gl), gl)
oa = A.consulter("poutres", {"a1": 5, "b1": 2})
# (lot DH, étape 5 : le message nomme la charge et le champ — « charge 1, début » —, plus la clé de l'adresse, « a1 »)
chk("a ≥ b : la charge est remise sur toute la poutre, et le message le dit", "« charge 1, début » remis à 0, la fin au bout de la poutre" in (oa["message"] or "")
    and oa["params"]["a1"] == 0.0 and "b1" not in oa["params"], oa["message"])
ox = A.consulter("poutres", {"profil": '<script>alert(1)</script>', "modele": "<b>", "v1": "dix", "L1": "-4"})
chk("paramètres piégés ou illisibles : défauts repris, message dit, rien de brut dans la page",
    "<script>" not in ox["tableau"] + ox["barre"] + ox["bande"] and ox["params"]["modele"] == "appuis" and ox["params"]["v1"] == 10.0 and ox["params"]["L1"] == 0.1
    and "« modele » ignoré" in ox["message"] and "« charge 1 » ignoré : « dix »" in ox["message"] and "« L_1 » ramené dans 0,1 à 200" in ox["message"], ox["message"])
chk("le volet dit les conventions de signe, les hypothèses, la méthode et ce qui n'est pas traité (porte-à-faux, appuis élastiques, effort tranchant)",
    all(k in texte(o["pourquoi"]) for k in ("Conventions de signe", "fibre inférieure", "Euler-Bernoulli", "trois moments", "Porte-à-faux", "aucune intégration numérique")))
of_ = A.consulter("poutres", {"v1": 400, "g": "f"})
chk("flèche au-delà de L/100 : l'écran avertit que l'on sort des petites déformations", "L/100" in texte(of_["bande"]) and "bib-av" in of_["bande"])
# (relecture du 24/12/2026) une cornière libre peut fléchir PLUS de côté que dans le plan de la charge. L 200×100×10, 10 m, axe y : à 1,3 kN/m,
# 96,9 mm (L/103) et 131,5 mm de côté (L/76). La flèche de côté atteint L/100 = 100 mm à 1,3·100/131,46 = 0,989 kN/m
coin = lambda q, lat="libre": texte(A.consulter("poutres", {"L1": 10, "v1": q, "fam": "LI", "profil": "L 200x100x10", "axe": "y", "lat": lat, "g": "f"})["bande"])          # noqa: E731
DEHORS = "supérieure à L/100 : hors du domaine des petites déformations"
chk("cornière libre : l'avertissement regarde aussi la flèche latérale — 1,3 et 0,99 kN/m : « Flèche latérale supérieure à L/100 » ; 0,98 : rien ; 1,4 (104,4 mm) : « Flèche supérieure à L/100 » ; "
    "tenue latéralement à 1,3 : rien (66,2 mm)",
    [("Flèche latérale " + DEHORS in coin(q), "Flèche " + DEHORS in coin(q)) for q in (0.98, 0.99, 1.3, 1.4)] == [(False, False), (True, False), (True, False), (False, True)]
    and "flèche latérale 131,46 mm" in coin(1.3) and DEHORS not in coin(1.3, "tenue"), coin(1.3))

# ================================================================================================ 3 · plaques
print("\n=== 3 · Plaques")
CAS_PLAQUES = [CALC, {"bx0": "E", "bxa": "E", "by0": "E", "byb": "E"}, {"byb": "L", "q": -3}, {"by0": "E", "byb": "L", "mat": "beton", "t": 200, "a": 5, "b": 4},
               {"bx0": "E", "by0": "E", "mat": "autre", "nu": 0.25, "E": 70000}, {"bx0": "L"}, {"bx0": "E", "bxa": "E", "mat": "alu", "t": 6, "a": 0.8, "b": 1.6},
               {"bx0": "L", "bxa": "L"}, {"bx0": "E", "bxa": "E", "by0": "E", "a": 3, "b": 1.2},
               # (24/12/2026) le moment principal gouverne : trois appuis et un long bord libre, acier, béton, charge vers le haut
               {"byb": "L", "a": 2, "b": 0.4, "t": 30, "q": 200}, {"byb": "L", "a": 4, "b": 1.2, "t": 120, "q": 10, "mat": "beton"},
               {"bx0": "L", "a": 0.5, "b": 4, "t": 40, "q": -20, "mat": "alu"}, {"by0": "L", "byb": "L", "mat": "autre", "nu": 0, "E": 12000}]
total, pb = 0, []
for p in CAS_PLAQUES:
    o = A.consulter("plaques", p)
    faux, vues = formules_fausses(o)
    total += vues
    if faux or o["message"]:
        pb.append((p, faux[:2], o["message"]))
chk(f"{len(CAS_PLAQUES)} plaques (Lévy, superposition, bords libres, quatre matériaux) : les {total} expressions de leurs feuilles redonnent le résultat écrit",
    not pb and total > 60, pb[:2])
o = A.consulter("plaques", CALC)
res = PL.calculer(2.0, 1.5, dict(zip(PL.COTES, "AAAA")), 5.0, 210000.0, 0.3, 10.0)
# (lot DH, étape 5, décision 7 bis : un résultat à quatre chiffres, « 19,23 » — « 19,231 » avait les décimales d'une saisie)
chk("par défaut : 2 × 1,5 m, 10 mm, acier, quatre appuis — la bande dit la flèche du moteur ; D = E·t³/(12·(1 − ν²)) = 19,23 kN·m (à la main)",
    abs(nombre(valeur(o)[0]) - res["w_max"]["valeur"] * 1000) < 0.006 and valeur(o)[1] == "mm" and abs(210000 * 1000 / (12 * 0.91) * 1e-6 - 19.2308) < 1e-4
    and dict((c, v) for c, _f, _v, v, _u in lignes(o))["D"] == "19,23", valeur(o))
# (étape 5 : « ν = 0,3 », comme le champ d'un matériau saisi et le « 0,3² » de la ligne D ; avant, « 0,30 »)
chk("le coefficient de Poisson n'est PAS demandé pour l'acier, le béton ni l'aluminium (il vient du matériau, écrit comme hypothèse) ; « autre » le demande avec E",
    all('data-param="nu"' not in A.consulter("plaques", {"mat": k})["barre"] for k in ("acier", "beton", "alu"))
    and 'data-param="nu"' in A.consulter("plaques", {"mat": "autre"})["barre"] and "ν = 0,3 (" in texte(o["tableau"]) and "EN 1993-1-1" in texte(o["tableau"]))
ob = A.consulter("plaques", {"mat": "beton", "t": 200, "a": 5, "b": 4})
D_b = 32836.568 * 200.0 ** 3 / (12 * (1 - 0.04)) * 1e-6
chk(f"béton C30/37 : E_cm = 32 837 MPa (le tableau 3.1 le donne en GPa), ν = 0,2 ; D = {D_b:.0f} kN·m à la main — la feuille l'écrit",
    abs(nombre(dict((c, v) for c, _f, _v, v, _u in lignes(ob))["D"]) - D_b) < 0.5 and "ν = 0,2 (" in texte(ob["tableau"]) and "E = 32837 MPa" in texte(ob["tableau"]),
    dict((c, v) for c, _f, _v, v, _u in lignes(ob)).get("D"))
ref = A.consulter("plaques", {"bx0": "E", "byb": "L"})
chk("bord libre sans deux voisins appuyés : le cas est REFUSÉ — la raison est écrite, aucune valeur dans la bande, aucune feuille, le dessin et les bords restent",
    "rdm-refus" in ref["tableau"] and "n'est pas prise en charge" in texte(ref["tableau"]) and "Lévy" in texte(ref["tableau"]) and valeur(ref)[0] == "—"
    and "rdm-fc" not in ref["tableau"] and "rdm-svg-plaque" in ref["tableau"] and 'data-param="byb"' in ref["tableau"] and "Aucune valeur approchée" in texte(ref["tableau"]))
cyc = {d2["by0"] for d2 in sels(o) if list(d2) == ["by0"]} | {d2["by0"] for d2 in sels(A.consulter("plaques", {"by0": "E"})) if list(d2) == ["by0"]} \
    | {d2["by0"] for d2 in sels(A.consulter("plaques", {"by0": "L"})) if list(d2) == ["by0"]}
chk("un clic sur un bord du dessin passe à la condition suivante : appui simple → encastré → libre → appui simple", cyc == {"E", "L", "A"}, cyc)
chk("les quatre bords ont leur menu (le téléphone n'a pas à viser un trait) et cinq préréglages",
    all(f'data-param="{k}"' in o["tableau"] for k in ("bx0", "bxa", "by0", "byb")) and len([d2 for d2 in sels(o) if set(d2) == {"bx0", "bxa", "by0", "byb"}]) == 5)
oe = A.consulter("plaques", {"bx0": "E", "bxa": "E", "by0": "E", "byb": "E", "a": 1, "b": 1, "q": 1})
chk("plaque carrée encastrée : l'écran affiche α = 0,00127 et β = −0,0513 au bord, comparables au tableau 35 de Timoshenko",
    "0,00127" in texte(oe["tableau"]) and "−0,0513" in texte(oe["tableau"]) and "superposition de Timoshenko" in texte(oe["tableau"]))
chk("plaque appuyée : la feuille donne l'écart de convergence et la comparaison à la double série de Navier",
    "moitié des termes" in texte(o["tableau"]) and "Navier" in texte(o["tableau"]))
og = A.consulter("plaques", {"q": 50})
chk("flèche > t/2 : l'écran avertit (hors petites flèches) ; plaque épaisse aussi",
    "petites flèches" in texte(og["bande"]) and "épaisse" in texte(A.consulter("plaques", {"t": 300})["bande"]))
chk("la bande peut dire le plus grand moment ou la contrainte (un clic sur la ligne des résultats)",
    valeur(A.consulter("plaques", {"g": "M"}))[1] == "kN·m/m" and valeur(A.consulter("plaques", {"g": "sigma"}))[1] == "MPa"
    and abs(nombre(valeur(A.consulter("plaques", {"g": "sigma"}))[0]) - res["sigma_max"]) < 0.06)


# (24/12/2026) le moment de TORSION : M_max est le plus grand moment PRINCIPAL. À la main (tests/test_rdm_plaques.py, en-tête) :
# trois appuis et un bord libre, 2 × 0,4 m, t = 30 mm, 200 kN/m² → 18,11 kN·m/m et 120,7 MPa (l'écran disait 10,28 et 68,5)
def rangs(o):
    """[(symbole, nom, nombre, unité)] du tableau des résultats, dans l'ordre."""
    out = []
    for sy, nm, v in re.findall(r'<tr[^>]*class="rdm-r[^>]*><th>(.*?)</th><td class="nm">(.*?)</td><td class="v"><b>(.*?)</b>', o["tableau"], re.S):
        out.append((texte(sy), texte(nm.replace("<br>", " · ")), nombre(texte(v)), texte(o["tableau"].split(f"<b>{v}</b>", 1)[1].split("</td>", 1)[0]).strip()))
    return out


LONG = {"vue": "calculer", "byb": "L", "a": 2, "b": 0.4, "t": 30, "q": 200}
om, os2 = A.consulter("plaques", dict(LONG, g="M")), A.consulter("plaques", dict(LONG, g="sigma"))
rg = rangs(om)
chk("trois appuis, un bord libre, 2 × 0,4 m, 30 mm, 200 kN/m² : la bande dit M_max = 18,11 kN·m/m, « plus grand moment principal », en x = 0,21 m, "
    "y = 0,34 m, et σ_max = 120,7 MPa (von Mises : 194,6 MPa)",
    valeur(om) == ("18,11", "kN·m/m") and "plus grand moment principal" in texte(om["bande"]) and "en x = 0,21 m, y = 0,34 m" in texte(om["bande"])
    and valeur(os2) == ("120,7", "MPa") and "von Mises : 194,6 MPa" in texte(os2["bande"]), (texte(om["bande"])[:140], texte(os2["bande"])[:160]))
chk("… les résultats portent M_xy (16,85), M_max, les deux forces de coin (33,71 kN vers le bas : coin à tenir ; 31,91 kN vers le haut) et σ_vM ; pas "
    "d'armatures pour l'acier", [x[2] for x in rg if x[0] in ("M_xy", "M_max", "R", "σ_max", "σ_vM")] == [16.85, 18.11, 33.71, 31.91, 120.7, 194.6]
    and "vers le bas : coin à tenir · x = 0 et x = a, y = 0" in [x[1] for x in rg if x[0] == "R"][0] and "armatures" not in texte(om["tableau"]), rg)
ob2 = A.consulter("plaques", {"vue": "calculer", "byb": "L", "a": 4, "b": 1.2, "t": 120, "q": 10, "mat": "beton", "g": "M"})
rb = {x[0]: x for x in rangs(ob2)}
chk("dalle en béton, bord libre de 4 m : M_max = 5,11 kN·m/m et les moments des armatures, |M_x| + |M_xy| = 6,30 et |M_y| + |M_xy| = 4,87 ; pas de von Mises",
    rb["M_max"][2] == 5.11 and rb["|M_x| + |M_xy|"][2] == 6.30 and rb["|M_y| + |M_xy|"][2] == 4.87 and "Mises" not in texte(ob2["tableau"] + ob2["bande"]), rb)
oa2 = A.consulter("plaques", {"mat": "autre"})
chk("« autre » matériau : ni von Mises ni armatures (rien ne dit que c'est un métal ou une dalle)", not re.search("Mises|armatures", texte(oa2["tableau"])))
o4 = A.consulter("plaques", CALC)
chk("quatre appuis : la force de coin se dit « aux quatre coins », vers le bas ; quatre encastrements : aucune ; flexion cylindrique (deux bords libres, "
    "ν = 0) : ni torsion ni force de coin",
    [(x[1]) for x in rangs(o4) if x[0] == "R"] == ["force de coin vers le bas : coin à tenir · aux quatre coins"]
    and not [x for x in rangs(A.consulter("plaques", {"bx0": "E", "bxa": "E", "by0": "E", "byb": "E"})) if x[0] == "R"]
    and not [x for x in rangs(A.consulter("plaques", {"by0": "L", "byb": "L", "mat": "autre", "nu": 0})) if x[0] in ("R", "M_xy")], rangs(o4))


def moments_au_dessus(rendre=A.consulter):
    """Les écrans dont un moment écrit (kN·m/m, hors les sommes des armatures) dépasse le M_max écrit : la classe de l'erreur
    corrigée le 24/12/2026, sur tous les jeux de bords calculés et trois formes de plaque."""
    faux = []
    for code in ("".join(x) for x in __import__("itertools").product("AEL", repeat=4)):
        try:
            PL.classer(dict(zip(PL.COTES, code)))
        except PL.NonPrisEnCharge:
            continue
        for a_, b_ in ((4, 1), (1, 3)):
            rr = rangs(rendre("plaques", dict(zip(("bx0", "bxa", "by0", "byb"), code), vue="calculer", a=a_, b=b_, t=20, q=30)))
            mm = next(abs(x[2]) for x in rr if x[0] == "M_max")
            faux += [(code, a_, b_, x[0], x[2], mm) for x in rr if x[3] == "kN·m/m" and abs(x[2]) > mm + 0.0051]
    return faux


faux = moments_au_dessus()
chk("les 26 jeux de bords × 2 formes : aucun moment écrit à l'écran, torsion comprise, ne dépasse le M_max écrit", not faux, faux[:3])
memo_pl = PL.principal
try:
    PL.principal = lambda c: max(c["Mx"], c["My"], key=abs)
    faux = moments_au_dessus()
    chk(f"mutation « M_max pris sur |M_x| et |M_y| seuls » : la torsion écrite dépasse M_max, vu ({faux[:1]})", len(faux) >= 2, faux)
finally:
    PL.principal = memo_pl
chk("le volet dit les hypothèses (Kirchhoff, petites flèches, coins maintenus), la méthode et ce qui n'est pas pris en charge",
    all(k in texte(o["pourquoi"]) for k in ("Kirchhoff", "coins MAINTENUS", "Lévy", "superposition", "Non pris en charge", "éléments finis") if k != "éléments finis"))

# ================================================================================================ 4 · sections
# (refonte, partie 7/8 : la rubrique est l'ÉDITEUR de section — api_web/biblio_sections.py, le moteur exact rdm/section_* ;
#  ses contrôles détaillés sont dans tests/test_api_web_biblio_sections_editeur.py. Ici : la porte de la bibliothèque, les
#  anciennes adresses et ce que l'ancien écran disait, rendu par l'éditeur — le harnais SUIT l'écran, voir le commit.)
print("\n=== 4 · Sections (l'éditeur)")


def res_sq(o):
    """{clé : texte} des résultats de l'éditeur (data-sq-res, rose data-sq-w)."""
    h = o["editeur"]["resultats"]
    out = {k: texte(v) for k, v in re.findall(r'data-sq-res="([^"]+)"[^>]*><span class="sq-l">.*?</span><span class="sq-v">([^<]*)</span>', h)}
    out.update({f"W:{k}": texte(v) for k, v in re.findall(r'data-sq-w="([^"]+)"[^>]*><span class="sq-l">.*?</span><span class="sq-v">([^<]*)</span>', h)})
    return out


CAS_SECTIONS = [{}] + [BSA._jeu(els) for _nom, els in BSA.EXEMPLES] + [
    {"n": 3, "k3": "poly", "sel": 3}, {"n": 3, "k3": "rond", "v3": "1", "sel": 3}, {"n": 2, "y2": 0, "z2": 50},
    {"n": 1, "k1": "profil", "f1": "L", "p1": "L 150x90x10", "r1": 30}, {"n": 1, "k1": "profil", "f1": "UPN", "p1": "UPN 200", "m1": "1", "r1": 90},
    {"n": 2, "k1": "plat", "b1": 300, "h1": 20, "k2": "profil", "f2": "IPE", "p2": "IPE 200", "c2": "bas", "cc2": 0}]
pb = []
for p in CAS_SECTIONS:
    o = A.consulter("sections", p)
    if not o.get("editeur") or (p and not o["editeur"]["document"]["objets"]) or (o["message"] and "illisible" in o["message"]):
        pb.append((str(p)[:80], o["message"]))
chk(f"{len(CAS_SECTIONS)} sections, anciennes adresses comprises (profilés, plats, ronds, polygones, coupes, miroirs, rotations, évidements) : "
    "chacune s'ouvre dans l'éditeur, relue", not pb, pb[:2])
o = A.consulter("sections", {})
chk("adresse VIDE : une section vide, l'éditeur ouvert sur le choix de la première pièce (voulu : cahier, spec § 2.6 — l'ancien écran chargeait "
    "HEA 200 + plat)", not o["editeur"]["document"]["objets"] and 'data-sq-etat="vide"' in o["tableau"] and o["params"] == {"vue": "calculer", "d": ""}, o["params"])
DEFAUT = BSA._jeu(BSA.EXEMPLES[0][1])
od_ = A.consulter("sections", DEFAUT)
A1, I1, A2, I2 = 53.8345, 3692.36, 26.4, 22.0 * 1.2 ** 3 / 12
zG = A2 * 10.1 / (A1 + A2)
Iy_main = I1 + A1 * zG ** 2 + I2 + A2 * (10.1 - zG) ** 2
iy = nombre(res_sq(od_).get("Iy", "nan"))
chk(f"l'ancienne adresse par défaut (HEA 200 + plat 220 × 12) : I_y = {iy:.2f} cm⁴ à la frontière EXACTE ; recalculé ici à la main avec les A et I "
    f"du catalogue (congés en 36 segments) : {Iy_main:.2f} — écart {abs(iy - Iy_main) / Iy_main:.1e} ≤ 10⁻⁴ (l'ancien écran disait 5 502,47)",
    abs(iy - Iy_main) / Iy_main < 1e-4 and abs(iy - 5502.24) < 0.006, (iy, Iy_main))
ops = texte(od_["editeur"]["resultats"])
chk("le volet Opérations dit chaque pièce et son effet réel (le tableau de Huygens-Steiner de la note)", "HEA 200" in ops and "Plat 220 × 12" in ops and "+53,83" in ops, ops[:200])
chk("ce qui n'est pas calculé est DIT, avec sa raison (I_t, I_w des pièces qui se touchent)", "non calculé" in ops, ops[ops.find("I_t"):ops.find("I_t") + 120])
ov = A.consulter("sections", {"n": 2, "y2": 0, "z2": 50})
chk("deux éléments qui se recouvrent : la zone commune compte UNE fois (« déjà comptés » sur la ligne de l'opération)",
    "déjà comptés" in texte(ov["editeur"]["resultats"]), texte(ov["editeur"]["resultats"])[:300])
oh = A.consulter("sections", {"n": 2, "k1": "plat", "b1": 100, "h1": 100, "k2": "rond", "d2": 40, "v2": "1", "y2": 50, "z2": 0})
chk("un évidement à cheval sur le bord n'enlève que son intersection, et le dit (« hors matière »)", "hors matière" in texte(oh["editeur"]["resultats"]))
opp = A.consulter("sections", BSA._jeu(dict(BSA.EXEMPLES)["Plat percé"]))
v = res_sq(opp)
chk("plat percé 200 × 20, deux trous de 22 en COUPE : A = (200 − 44)·20 = 31,20 cm², I_y = 156·20³/12 = 10,40 cm⁴, "
    "I_z = 20·200³/12 − 2·(20·22³/12 + 440·50²) = 1 109,78 cm⁴",
    abs(nombre(v["A"]) - 31.20) < 0.006 and abs(nombre(v["Iy"]) - 156 * 20 ** 3 / 12 / 1e4) < 0.006
    and abs(nombre(v["Iz"]) - (20 * 200 ** 3 / 12 - 2 * (20 * 22 ** 3 / 12 + 440 * 50 ** 2)) / 1e4) < 0.006, v)
avertis = {k: [s_["code"] for s_ in A.consulter("sections", {"d": BS.encoder(EX.exemple(k))})["editeur"]["signalements"] if s_["niveau"] != "information"]
           for k in EX.CLES}
chk("aucun des huit exemples ne s'ouvre sur un signalement", not any(avertis.values()), {k: v for k, v in avertis.items() if v})
ox = A.consulter("sections", {"n": "trois", "k1": "<img>", "p1": "<script>", "y1": "ici", "sel": 99})
tout = ox["tableau"] + json.dumps(ox["editeur"], ensure_ascii=False)
chk("paramètres piégés ou illisibles : rien de brut dans la page", "<script>" not in tout and "<img>" not in tout)

# ================================================================================================ 5 · tout se relit
print("\n=== 5 · Les gestes se relisent, le HTML tient")
from html.parser import HTMLParser  # noqa: E402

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


mal, n_sel, n_gl = [], 0, 0
for rub, cas in (("poutres", CAS_POUTRES), ("plaques", CAS_PLAQUES + [{"bx0": "E", "byb": "L"}]), ("sections", CAS_SECTIONS)):
    for p in cas:
        o = A.consulter(rub, p)
        for zone in ("barre", "tableau", "bande", "pourquoi", "sources"):
            pi = Pile()
            pi.feed(o[zone])
            if pi.fautes or pi.pile:
                mal.append((rub, zone, pi.fautes[:1], pi.pile[:3]))
        for x in re.findall(r'data-sel="([^"]+)"', o["tableau"]):
            n_sel += isinstance(json.loads(html.unescape(x)), dict)
        for x in re.findall(r'data-glisser="([^"]+)"', o["tableau"]):
            g = json.loads(html.unescape(x))
            n_gl += g["ech"] > 0 and g["pas"] > 0 and ("x" in g or "y" in g)
chk(f"sur tous les cas : chaque fragment est du HTML bien formé (balises appariées), les {n_sel} data-sel et les {n_gl} data-glisser sont du JSON lisible",
    not mal and n_sel > 400 and n_gl > 30, mal[:3])      # (Sections : l'éditeur n'a ni data-sel ni data-glisser — ses gestes sont les siens)
chk("aucun champ du cadre ne porte la classe « cur » (js/biblio.js y ramènerait le défilement du cadre)", all('class="cur' not in A.consulter(r_, None)["tableau"] for r_ in A.CLES))
chk("Poutres et Plaques portent « Imprimer la feuille », l'en-tête d'impression (titre, moteur daté) et leurs hypothèses (Sections : sa note PDF)",
    all("data-imprimer" in A.consulter(r_, CALC)["bande"] and "rdm-imp" in A.consulter(r_, CALC)["tableau"] and A.VERSION in A.consulter(r_, CALC)["tableau"]
        and "rdm-hyp" in A.consulter(r_, CALC)["tableau"] for r_ in ("poutres", "plaques")))

# ================================================================================================ 6 · mutations
print("\n=== 6 · Mutations")
memo = BPO.ECOLE["appuis_q"]
try:
    BPO.ECOLE["appuis_q"] = (memo[0], [(k, f.replace("q·L²/8", "q·L²/10")) for k, f in memo[1]])
    faux, _ = formules_fausses(A.consulter("poutres", CALC))
    chk("mutation « formule de formulaire fausse à l'écran (q·L²/10) » : la relecture des formules la voit (le résultat, lui, vient du moteur)",
        [f[0] for f in faux] == ["M_max"], faux)
finally:
    BPO.ECOLE["appuis_q"] = memo
orig = P.resoudre
try:
    def faux_moteur(*a, **k):
        s_ = orig(*a, **k)
        s_.extremes["M_max"] = (s_.extremes["M_max"][0] * 1.1, s_.extremes["M_max"][1])
        return s_
    P.resoudre = faux_moteur
    chk("mutation « le moteur rend un autre moment » : la bande suit le moteur (l'écran ne recalcule rien)", valeur(A.consulter("poutres", {"n": 2, "t2": "P", "a2": 2}))[0] != valeur(o2)[0])
finally:
    P.resoudre = orig
memo_m = BPL.MAT["acier"]
try:
    BPL.MAT["acier"] = (210000.0, 0.0, "essai")
    chk("mutation « ν de l'acier mis à 0 » : D et la flèche changent, l'hypothèse écrite aussi (une seule source : le matériau)",
        # (étape 5, E3 — la suite SUIT : ν s'écrit comme le champ d'un matériau saisi, « ν = 0 » ; avant « ν = 0,00 »)
        "ν = 0 (essai)" in texte(A.consulter("plaques", CALC)["tableau"]) and valeur(A.consulter("plaques", CALC))[0] != "8,73")
finally:
    BPL.MAT["acier"] = memo_m
orig_c = SL.calculer_modele
try:
    def double_iy(doc, *a_, **k_):
        r_, m_ = orig_c(doc, *a_, **k_)
        return dict(r_, Iy=r_["Iy"] * 2) if r_.get("ok") else r_, m_
    SL.calculer_modele = double_iy
    chk("mutation « le moteur double I_y » : l'éditeur montre ce que le moteur rend (il ne recalcule rien)", res_sq(A.consulter("sections", DEFAUT)).get("Iy") == "11004,48",
        res_sq(A.consulter("sections", DEFAUT)).get("Iy"))
finally:
    SL.calculer_modele = orig_c
chk("après les mutations, tout est revenu (45,00 kN·m ; 8,73 mm ; 5 502,24 cm⁴)",
    valeur(A.consulter("poutres", CALC))[0] == "45,00" and valeur(A.consulter("plaques", CALC))[0] == "8,73" and res_sq(A.consulter("sections", DEFAUT)).get("Iy") == "5502,24")

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
