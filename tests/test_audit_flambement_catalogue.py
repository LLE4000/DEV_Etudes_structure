# -*- coding: utf-8 -*-
"""Audit du 28/11/2026 — Flambement, Choix de profilé, Catalogue des profilés, Bibliothèque Acier : un contrôle par
constat corrigé (FC-01 à FC-18), sur un cas chiffré, l'ANCIEN et le NOUVEAU résultat écrits dans son intitulé. Chaque
contrôle rougit quand on retire sa correction (essai fait sur une copie du fichier, puis remis : rapport de l'audit).
Ne sont PAS corrigés, ce sont des choix du bureau : FC-04 (la lecture de « 1.000 », docs/acier/FLAMBEMENT_MOTEUR.md
§ 8) et FC-11 (l'angle α des tubes ronds et carrés, en parité avec l'écran Streamlit, docs/acier/CATALOGUE_MOTEUR.md
§ 10) ; de FC-15, seule la fenêtre de calcul change (la fiche garde l'écriture de l'écran Streamlit).

    /usr/bin/python3.12 tests/test_audit_flambement_catalogue.py
"""
import copy
import html
import json
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from acier import materiaux as MA  # noqa: E402
from acier.barre import ec3_classe as BC  # noqa: E402
from acier.choix_profil import calcul as CPC  # noqa: E402
from acier.choix_profil import moteur as CPM  # noqa: E402
from acier.flambement import entree as EN  # noqa: E402
from acier.flambement import moteur as MO  # noqa: E402
from acier.flambement import section as SE  # noqa: E402
from acier.profiles import catalogue as CAT  # noqa: E402
from acier.profiles import familles as FA  # noqa: E402
from acier.profiles import geometrie as G  # noqa: E402
from api_web import catalogue as AC  # noqa: E402
from api_web import commun as C  # noqa: E402
from api_web import flambement as F  # noqa: E402
from api_web import routeur as R  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def req(**k):
    return json.loads(R.traiter(json.dumps(k)))


def texte(h):
    """Le texte d'un fragment HTML (balises ôtées, entités rendues, espaces fines et insécables en blancs)."""
    return html.unescape(re.sub(r"<[^>]+>", "", h)).replace(" ", " ").replace("\xa0", " ")


def doc(*chemin):
    with open(os.path.join(RACINE, *chemin), encoding="utf-8") as fh:
        return fh.read()


def plat(t):
    return " ".join(t.split())


P = CAT.par_nom()
BARRE0 = EN.nouvelle_barre("P1")                     # HEA 200, S235, 500 kN, 4 m, bi-articulée


def barre(**k):
    b = copy.deepcopy(BARRE0)
    b.update(k)
    return b


def ecran(*barres, actif=0):
    """La réponse de l'écran du flambement pour une note de ces barres."""
    return req(module="flambement", action="calculer", etat={"version": 1, "barres": list(barres), "actif": actif})


# ====================================================================== FC-01 · la vérification gouvernante à égalité
print("\n=== FC-01 · à égalité de taux, la plus petite résistance gouverne ===")
r = MO.verifier(barre(N=0.0))
lim = {v["cle"]: round(v["limite"], 1) for v in r["verifications"]}
chk("FC-01 · HEA 200 S235 de 4 m, N_Ed = 0 : gouvernante z-z, N_b,z,Rd = 794,0 kN (avant : y-y, la première des trois taux nuls, "
    # (BARR-03, 24/12/2026 — le harnais suit : la ligne du flambement par torsion, N_b,T,Rd = 977,2 kN sur 4 m, ne gouverne pas ici)
    "1 110,6 kN)", r["gouvernant"] == "z" and lim == {"y": 1110.6, "z": 794.0, "T": 977.2, "section": 1265.1}, (r["gouvernant"], lim))
e = ecran(barre(N=0.0))
# (25/12/2026 — la suite SUIT l'écran refait : le mot est dans la tête ; ce qui gouverne est UNE ligne. Lot 3 : c'est la ligne du tableau,
#  sous le filet bleu — elle ne se redit plus dans un cadre au-dessus)
_gov = re.findall(r'<div class="el vc gov"[^>]*>(.*?)</div></div>', e["resultat"], re.S)
verdict = texte(_gov[0]) if len(_gov) == 1 else ""
chk("FC-01 · … et l'écran : la ligne qui gouverne est « Flambement z-z · N_Ed 0 ≤ N_b,z,Rd 794,0 kN », résumé « flambement z-z » (avant : "
    "« autour de y-y … 1 110,6 kN »)", "Flambement z-z" in verdict and "794,0 kN" in verdict and "1 110,6" not in verdict
    and e["resume"]["gouvernant"].endswith("flambement z-z"), (verdict, e["resume"]))
r = MO.verifier(barre(L=0.1))
chk("FC-01 · HEA 200 de 0,1 m (χ = 1 sur les deux axes, trois résistances de 1 265,1 kN) : la résistance de la section gouverne "
    "(avant : « Flambement autour de y-y »)", r["gouvernant"] == "section"
    and len({round(v["limite"], 6) for v in r["verifications"]}) == 1, [(v["cle"], v["taux"], v["limite"]) for v in r["verifications"]])
rng = random.Random(28112026)
noms = SE.noms()
ecarts = []
for _ in range(300):
    nom = rng.choice(noms)
    b = barre(profil=nom, nuance=rng.choice(list(F.NUANCES)), N=rng.choice((10.0, 150.0, 800.0, 3000.0)), L=rng.choice((0.5, 2.0, 5.0, 9.0)))
    b["axes"]["z"]["maintiens"] = rng.choice((0, 0, 1, 2))
    r = MO.verifier(b)
    if r["statut"] == MO.IMPOSSIBLE:
        continue
    t = sorted(((v["taux"], v["cle"]) for v in r["verifications"]), reverse=True)
    if t[0][0] - t[1][0] > 1e-9 * t[0][0] and (r["gouvernant"] != t[0][1] or r["taux_max"] != t[0][0]):
        ecarts.append((nom, r["gouvernant"], t))
chk("FC-01 · 300 barres tirées au sort à N_Ed > 0 : hors égalité, la gouvernante et η_max restent ceux du plus grand taux", not ecarts, ecarts[:2])

# ====================================================================== FC-02 · le résumé de la note
print("\n=== FC-02 · le résumé d'une note dont une barre est « Calcul impossible » ===")
for actif in (0, 1):
    e = ecran(barre(), barre(nom="P2", profil="HL 920x970"), actif=actif)
    chk(f"FC-02 · note {{HEA 200, HL 920x970}}, barre ouverte P{actif + 1} : résumé « Calcul impossible », niveau x, comme le statut "
        "de la note (avant : « Conforme » 63 %, niveau p) ; le taux reste celui de la barre la plus chargée (63)",
        e["resume"]["niveau"] == "x" and e["resume"]["statut"] == "Calcul impossible" and e["resume"]["taux"] == 63
        and "Calcul impossible" in e["statut_html"], (e["resume"], e["statut_html"]))
e = ecran(barre(), barre(nom="P2", N=5000.0))
chk("FC-02 · note {500 kN, 5 000 kN} : résumé « Non conforme », niveau r (inchangé)", e["resume"]["niveau"] == "r" and e["resume"]["statut"] == "Non conforme",
    e["resume"])

# ====================================================================== FC-03 · le c/t des creux formés à froid
print("\n=== FC-03 · c/t d'un creux formé à froid : largeur plate, et le b − 3t de l'EC3 dit ===")
lignes = {li["cle"]: li for _t, ls in AC.formules(P["RHS 200x100x8 (froid)"]) for li in ls}
chk("FC-03 · RHS 200x100x8 formé à froid, fenêtre : c_f/t_f = 7,50 (largeur plate) DIT, « (b − 3t)/t = 9,50 » et « (h − 3t)/t = 22,00 » "
    "(EN 1993-1-5 §4.4(2)) écrits sur ses lignes (avant : 7,50 et 20,00 sous « tab. 5.2 », sans un mot)",
    lignes["cf_tf"]["res"] == "7,50" and "(b − 3t)/t = 9,50" in lignes["cf_tf"]["note"] and "largeur plate" in lignes["cf_tf"]["note"]
    and "(h − 3t)/t = 22,00" in lignes["cw_tw"]["note"], (lignes["cf_tf"], lignes["cw_tw"]))
fen = texte(AC.fenetre_fiche(P["RHS 200x100x8 (froid)"]))
chk("FC-03 · … la note est écrite dans la fenêtre de la fiche", "(b − 3t)/t = 9,50" in fen and "(h − 3t)/t = 22,00" in fen, fen[fen.find("Parois"):][:400])
chaud = {li["cle"]: li for _t, ls in AC.formules(P["RHS 200x100x8"]) for li in ls}
chk("FC-03 · RHS 200x100x8 fini à chaud (r_ext = 1,5·t : la largeur plate EST b − 3t) : aucune note", not chaud["cf_tf"]["note"] and not chaud["cw_tw"]["note"])
s350 = {li["cle"]: li for _t, ls in AC.formules(P["SHS 350x350x10 (froid)"]) for li in ls}
eps460 = math.sqrt(235.0 / 460.0)
sec = MO.verifier(barre(profil="SHS 350x350x10 (froid)", nuance="S460", N=3000.0, L=6.0))["section"]
chk("FC-03 · SHS 350x350x10 formé à froid en S460 : le catalogue écrit 30,00 ≤ 42ε = 30,02 (classe 3) ; la ligne dit (b − 3t)/t = 32,00, "
    "la classe 4 que prend le Flambement", s350["cf_tf"]["res"] == "30,00" and 30.0 <= 42 * eps460 < 32.0 and "(b − 3t)/t = 32,00" in s350["cf_tf"]["note"]
    and sec["classe"] == 4, (s350["cf_tf"], 42 * eps460, sec["classe"]))
chk("FC-03 · l'aide des colonnes c_f/t_f et c_w/t_w (catalogue, Bibliothèque, écran Streamlit) dit « (b − 3t)/t » pour les formés à froid "
    "(avant : « paroi b (creux) — EN 1993-1-1 Tab. 5.2 » seul)", "(b − 3t)/t" in CAT.AIDE_COLONNES["cf_tf"] and "(h − 3t)/t" in CAT.AIDE_COLONNES["cw_tw"]
    and "EN 10219" in CAT.AIDE_COLONNES["cf_tf"], (CAT.AIDE_COLONNES["cf_tf"], CAT.AIDE_COLONNES["cw_tw"]))
bib = req(action="consulter", bibliotheque="acier", rubrique="profils", params={"familles": "RHS-F", "profil": "RHS 200x100x8 (froid)"})
chk("FC-03 · Bibliothèque Acier, fiche du RHS 200x100x8 formé à froid : la même note (une source : api_web/catalogue.formules)",
    bib.get("ok") and "(b − 3t)/t = 9,50" in texte(bib["pourquoi"]), bib.get("erreur"))

# ====================================================================== FC-05 · une note abîmée
print("\n=== FC-05 · des « barres » qui ne sont pas une liste ===")
for abime in ("x", "abîmé", {"P1": {}}, 5):
    out = req(module="flambement", action="calculer", etat={"barres": abime})
    chk(f"FC-05 · note {{'barres': {abime!r}}} : REFUSÉE, « barres » nommé (avant : ok, une note neuve HEA 200 en silence)",
        out.get("ok") is False and "« barres » doit être une liste" in out.get("erreur", ""), out.get("erreur") or out.get("resume"))
for neuve in ({"barres": []}, {"barres": None}, {"version": 1}):
    out = req(module="flambement", action="calculer", etat=neuve)
    chk(f"FC-05 · note {neuve} : une note NEUVE (inchangé)", out.get("ok") and out["etat"] == F.nouvel_etat(), out.get("erreur"))

# ====================================================================== FC-06 · la fiche du moteur « Choix de profil »
print("\n=== FC-06 · acier/choix_profil n'est plus le moteur du site ===")
imports = [n for n in sorted(os.listdir(os.path.join(RACINE, "api_web"))) if n.endswith(".py")
           and re.search(r"acier\.choix_profil|acier import choix_profil", doc("api_web", n))]
fiche_cp = plat(doc("docs", "acier", "CHOIX_PROFIL_MOTEUR.md"))
chk("FC-06 · aucun fichier api_web/*.py n'importe acier.choix_profil ; la fiche le dit en tête et renvoie au module Barres (avant : "
    "« le module du site » api_web/profil.py)", not imports and "Le site ne le charge plus" in fiche_cp[:1500]
    and "docs/acier/BARRES_ACIER.md" in fiche_cp[:1500] and "## 8. Historique" in fiche_cp, imports)

# ====================================================================== FC-07 · f_y des parois épaisses (Choix de profil)
print("\n=== FC-07 · Choix de profil : f_y réduite dès 16 mm (option a de l'ANB) ===")


def avert(nom, acier="S235"):
    el = CPM.EN.nouvel_element()
    el.update(familles=[nom.split()[0]], My=100.0, acier=acier, profil=nom)
    return {a["code"]: a["message"] for a in CPM.verifier(el)["avertissements"]}


a = avert("HEB 300")
chk("FC-07 · HEB 300 S235 (t_f = 19 mm) : « fy_epaisseur » dit 225 N/mm² (tableau 3.3 ANB, 16 < t ≤ 40 mm), +4,4 % (avant : aucun avertissement)",
    "225 N/mm²" in a.get("fy_epaisseur", "") and "4,4 %" in a["fy_epaisseur"] and "16 < t ≤ 40 mm" in a["fy_epaisseur"], a.get("fy_epaisseur"))
a = avert("HD 400x592.0", "S355")
chk("FC-07 · HD 400x592.0 S355 (t_f = 72,3 mm) : 325 N/mm² (avant : 335, la copie FY_EPAIS du tableau 3.1)", "325 N/mm²" in a.get("fy_epaisseur", "")
    and "335" not in a["fy_epaisseur"], a.get("fy_epaisseur"))
chk("FC-07 · HEA 200 (t_f = 10 mm) : aucun avertissement (inchangé)", "fy_epaisseur" not in avert("HEA 200"))
t_max = {n: max(CPC.profil(n).get("tf") or 0.0, CPC.profil(n).get("tw") or 0.0) for n in CPC._profils()}
n16 = sum(1 for t in t_max.values() if MA.fy("S235", t) < 235.0)
chk(f"FC-07 · {n16} des {len(t_max)} profilés de l'écran ont une f_y réduite en S235 (avant : l'avertissement en couvrait 39, ceux de plus de 40 mm) ; "
    "la fiche le dit (D3)", n16 == 162 and sum(1 for t in t_max.values() if t > 40.0) == 39 and "162 profilés" in fiche_cp
    and not hasattr(CPM, "FY_EPAIS"), n16)

# ====================================================================== FC-08 · les cornières de la bibliothèque des assemblages
print("\n=== FC-08 · cornières inégales : la limite dite, la bibliothèque croisée ===")
DB = json.loads(doc("acier", "donnees", "bibliotheques.json"))
profiles_md = plat(doc("docs", "acier", "PROFILES.md"))
absentes, divergentes = [], []
for x in DB["cornieres"]:
    q = P.get("L " + x["n"][1:])
    if q is None:
        absentes.append(x["n"])
    elif any(abs(float(x[k]) - q["dims"][kc]) > 1e-9 for k, kc in (("a1", "h"), ("a2", "b"), ("t", "t"), ("r", "r1"))):
        divergentes.append(x["n"])
nommees = re.findall(r"absente[s]? du catalogue : ([^.;]+)", profiles_md)
chk(f"FC-08 · les {len(DB['cornieres'])} cornières de la bibliothèque des assemblages : {len(DB['cornieres']) - len(absentes)} au catalogue, mêmes "
    f"dimensions ; l'absente, {', '.join(absentes)}, est NOMMÉE dans PROFILES.md § 7 avec la limite « pas de cornière inégale sous "
    "100x65 » (avant : aucun test ne croisait les cornières, la fiche taisait la limite)",
    absentes == ["L100x75x8"] and not divergentes and nommees and "L100x75x8" in nommees[0]
    and "pas de cornière inégale sous L 100x65" in profiles_md
    and min((q["dims"]["h"], q["dims"]["b"]) for q in P.values() if q["famille"] == "LI") == (100.0, 65.0), (absentes, divergentes, nommees))

# ====================================================================== FC-09 · b − 3t : deux copies liées
print("\n=== FC-09 · la largeur de paroi b − 3t : deux copies NOMMÉES et liées ===")
src_se = doc("acier", "flambement", "section.py")
chk(f"FC-09 · acier/flambement/section.B_MOINS_3T = acier/barre/ec3_classe.B_MOINS_3T = {SE.B_MOINS_3T:g} (avant : deux copies que rien ne liait) ; "
    "la copie du flambement nomme l'autre", SE.B_MOINS_3T == BC.B_MOINS_3T == 3.0 and "acier/barre/ec3_classe.B_MOINS_3T" in src_se,
    (SE.B_MOINS_3T, BC.B_MOINS_3T))

# ====================================================================== FC-10 · d_ame des IPN
print("\n=== FC-10 · « d âme » des IPN : la valeur conventionnelle dite ===")


def ame_droite(q):
    """Le plus long segment vertical du contour exact sur la face de l'âme (x = t_w/2), mm."""
    best = 0.0
    for ring in FA.contours(q["famille"], q["dims"]):
        for i in range(len(ring)):
            (y0, z0), (y1, z1) = ring[i], ring[(i + 1) % len(ring)]
            if abs(y0 - y1) < 1e-9 and abs(abs(y0) - q["tw"] / 2) < 1e-6:
                best = max(best, abs(z1 - z0))
    return best


ecart_ipn = sorted((q["d_ame"] - ame_droite(q)) / q["d_ame"] * 100 for q in P.values() if q["famille"] == "IPN")
aide = CAT.AIDE_COLONNES["d_ame"]
chk(f"FC-10 · IPN 200 : d âme = 162,4 mm, l'âme droite du contour exact {C.fr(ame_droite(P['IPN 200']), 1)} mm ; sur les {len(ecart_ipn)} IPN, "
    f"{C.fr(ecart_ipn[0], 1)} à {C.fr(ecart_ipn[-1], 1)} % — l'aide le dit (avant : « hauteur droite de l'âme entre congés » seul) ; IPE 300 : 0 %",
    P["IPN 200"]["d_ame"] == 162.4 and round(ame_droite(P["IPN 200"]), 1) == 159.1 and "IPN" in aide and "1,3 à 2,3 %" in aide
    and f"{C.fr(ecart_ipn[0], 1)} à {C.fr(ecart_ipn[-1], 1)} %" == "1,3 à 2,3 %" and abs(ame_droite(P["IPE 300"]) - P["IPE 300"]["d_ame"]) < 1e-6, aide)

# (FC-11, l'angle α des tubes ronds et carrés, n'est PAS corrigé : écrire « — » à l'écran rompt la parité de la fiche, du
#  tableau et de la comparaison avec l'écran Streamlit — tests/test_catalogue_moteur.py, bout à bout. Choix du bureau :
#  docs/acier/CATALOGUE_MOTEUR.md § 10.)

# ====================================================================== FC-12 · « 63 tubes »
print("\n=== FC-12 · le nombre de tubes qui changent de classe avec b − 3t ===")


def classe(ct, fy):
    e = math.sqrt(235.0 / fy)
    return 1 if ct <= 33 * e else 2 if ct <= 38 * e else 3 if ct <= 42 * e else 4


froids = [q for q in CAT.profils() if FA.FAMILLES[q["famille"]].get("norme_creux") == "EN 10219" and q.get("cw_tw") is not None]
couples = {(q["nom"], fy) for q in froids for fy in (235, 275, 355, 460)
           if max(classe(q["cf_tf"], fy), classe(q["cw_tw"], fy)) != max(classe((q["b"] - 3 * q["t"]) / q["t"], fy), classe((q["h"] - 3 * q["t"]) / q["t"], fy))}
n_tubes = len({n for n, _ in couples})
fl_md, def_md = plat(doc("docs", "acier", "FLAMBEMENT_MOTEUR.md")), plat(doc("docs", "site", "DEFAUTS_STREAMLIT.md"))
# (les écrits peuvent CITER l'ancien nombre entre guillemets ; ce qui ne doit plus s'y lire, c'est l'affirmation d'avant)
anciennes = (("Effet : **63 tubes**", fl_md), ("63 tubes changent de classe", def_md), ("63 tubes une classe trop bas", plat(src_se)))
chk(f"FC-12 · recompte : {len(couples)} couples tube × nuance, {n_tubes} tubes ; FLAMBEMENT_MOTEUR.md, DEFAUTS_STREAMLIT.md et "
    "acier/flambement/section.py le disent (avant : « 63 tubes », introuvable)", len(couples) == 72 and n_tubes == 57
    and all(a not in t for a, t in anciennes)
    and all(f"{len(couples)} couples tube × nuance" in t and f"{n_tubes} tubes" in t for t in (fl_md, def_md, plat(src_se))), (len(couples), n_tubes))

# ====================================================================== FC-13 · les rubriques de l'écran du flambement
print("\n=== FC-13 · la fiche nomme les rubriques de l'écran ===")
rub = re.findall(r'<span class="n">(\d)</span><span class="tt">([^<]+)</span>', F.formulaire(F.nouvel_etat(), MO.verifier(BARRE0)))
chk(f"FC-13 · les cinq rubriques {[t for _, t in rub]} sont nommées au § 7 de FLAMBEMENT_MOTEUR.md (avant : « 5 Méthode », l'écran dit "
    "« Hypothèses »)", len(rub) == 5 and all(f"{n} {t}" in fl_md for n, t in rub) and "5 Méthode (γ_M0" not in fl_md, rub)

# ====================================================================== FC-14 · N_Ed et ses milliers
print("\n=== FC-14 · N_Ed groupé comme les résistances ===")
e = ecran(barre(profil="SHS 350x350x10 (froid)", N=12500.0))
partout = texte(e["resultat"] + e["volets"])
chk("FC-14 · SHS 350x350x10 formé à froid, N_Ed = 12 500 kN : « 12 500 kN » au verdict, aux lignes, dans la fenêtre (avant : « 12500 kN » à côté "
    "de « 2 942,5 kN »)", "NEd = 12 500 kN" in partout and "NEd 12 500 > Nb,z,Rd 2 942,5 kN" in partout and "12 500 / 2 942,5" in partout
    and "12500" not in partout, re.findall(r"NEd[^·]{0,40}", partout)[:4])
e2 = ecran(barre(N=12500.0), barre(nom="P2"))
vue = next(v for v in e2["vues"] if v["cle"] == "note")["svg"]
chk("FC-14 · la vue « Toutes les barres » : 12 500 (avant : 12500) ; le champ garde la saisie (« 12 500 », C.num, inchangé)",
    '<td class="n">12 500</td>' in vue and 'data-chemin="N" data-sorte="nombre" inputmode="decimal" value="12 500"' in e2["donnees"], vue[:300])

# ====================================================================== FC-15 · le signe moins dans la fenêtre du catalogue
print("\n=== FC-15 · y_s négatif : « − », pas « - » ===")
ys = next(li for _t, ls in AC.formules(P["UPN 200"]) for li in ls if li["cle"] == "y_s")
fen = texte(AC.fenetre_fiche(P["UPN 200"]))
fic = texte(AC._table_fiche(P["UPN 200"], []))
# (lot DH, étape 5, reliquat 57 — le contrôle suit : la fiche gardait « -40,2 », écrite par CAT.formater ; il écrit « − » lui-même,
#  et les deux écrans qui le lisent avec lui)
chk("FC-15 · UPN 200 : y_s = « −40,2 mm » dans la fenêtre de calcul ET dans la fiche (avant : « -40,2 », un trait d'union)",
    ys["res"] == "−40,2 mm" and "−40,2 mm" in fen and "-40,2" not in fen and "−40,2" in fic and "-40,2" not in fic
    and CAT.formater(P["UPN 200"]["y_s"], "y_s") == "−40,2", (ys["res"], CAT.formater(P["UPN 200"]["y_s"], "y_s")))

# ====================================================================== FC-16 · le sélecteur au-delà de 999 %
print("\n=== FC-16 · le sélecteur écrit « > 999 % » ===")
etat = {"version": 1, "barres": [barre(N=1e5)], "actif": 0}
s = req(module="flambement", action="selecteur", etat=etat, role="profil")["html"]
ligne_hea = re.search(r'<button class="pk-row[^>]*data-choix="HEA 200".*?</button>', s).group(0)
t_hea = MO.verifier(barre(N=1e5))["taux_max"]
chk(f"FC-16 · HEA 200, N_Ed = 100 000 kN (η = {C.fr(t_hea * 100, 0)} %) : la ligne du sélecteur écrit « > 999 % », la valeur exacte au survol "
    "(avant : « 999 % », comme une barre à 999 %)", "&gt;\xa0999\xa0%" in ligne_hea and f'title="{C.fr(C.pct(t_hea), 0)}\xa0%"' in ligne_hea
    and ">999\xa0%<" not in ligne_hea, ligne_hea[-200:])

# ====================================================================== FC-17 · la norme de I_t des tubes formés à froid
print("\n=== FC-17 · I_t d'un creux formé à froid : EN 10219-2 annexe B ===")
it_f = next(li for _t, ls in AC.formules(P["RHS 200x100x8 (froid)"]) for li in ls if li["cle"] == "It")
it_c = next(li for _t, ls in AC.formules(P["RHS 200x100x8"]) for li in ls if li["cle"] == "It")
calc = FA.calculer("RHS-F", P["RHS 200x100x8 (froid)"]["dims"])
chk("FC-17 · RHS 200x100x8 formé à froid : la fenêtre cite « EN 10219-2 annexe B » (avant : « EN 10210-2 ») ; fini à chaud : « EN 10210-2 » ; "
    "le moteur de sections écrit « Bredt, EN 10219-2 annexe B » (le fichier livré suivra à sa prochaine transcription)",
    "(EN 10219-2 annexe B)" in it_f["parts"][1] and "(EN 10210-2 annexe B)" in it_c["parts"][1] and calc["methode_It"] == "Bredt, EN 10219-2 annexe B"
    and FA.calculer("RHS", P["RHS 200x100x8"]["dims"])["methode_It"] == "Bredt, EN 10210-2 annexe B", (it_f["parts"][1], calc["methode_It"]))

# ====================================================================== FC-18 · l'erreur de Saint-Venant au pas t/20
print("\n=== FC-18 · Saint-Venant au pas t/20 : l'erreur mesurée, écrite partout la même ===")
j20 = G.torsion_saint_venant([G.contour_rectangle(100.0, 10.0)], 10.0 / FA.PAS_RELATIF)
j_ex = FA._torsion_rectangle(100.0, 10.0)
err = (j20 / j_ex - 1.0) * 100
err_c = (G.torsion_saint_venant([G.cercle(20.0)], 20.0 / FA.PAS_RELATIF) / (math.pi * 20.0 ** 4 / 2) - 1.0) * 100
src_fa = doc("acier", "profiles", "familles.py")
chk(f"FC-18 · rectangle 100 × 10 au pas t/20 : I_t à +{C.fr(err, 2)} % de la série exacte (≤ 0,2 %), cercle de 20 mm au pas R/20 : "
    f"+{C.fr(err_c, 2)} % ; le commentaire de PAS_RELATIF et PROFILES.md § 2 disent « +0,12 % » (avant : le commentaire disait « ≈ 0,5 % », "
    "la fiche « ≈ +0,1 % »)", 0.0 < err <= 0.2 and C.fr(err, 2) == "0,12" and 0.0 < err_c <= 0.1 and "≈ 0,5 %)" not in src_fa
    and "+0,12 %" in src_fa and "+0,12 % au pas t/20" in profiles_md and "+0,05 % sur le cercle" in profiles_md, (err, err_c))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
