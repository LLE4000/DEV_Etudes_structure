# -*- coding: utf-8 -*-
"""La note A3 paysage des assemblages (PROTOTYPE NA1, non branché au site) — ``acier/assemblages/note_a3.py`` et
l'adaptateur du plat d'âme sur poteau (``acier/assemblages/poutre_poteau/plat_ame_poteau/note_a3.py``).

Chaque garantie rougit si on la retire :
  1. LES TROIS COLONNES : ``trois_colonnes`` découpe « A = B = C = D » en (« A = B », « = C », « = D ») sans
     réécrire un caractère (les trois morceaux, rejoints, redonnent la chaîne) ; elle REFUSE (None) ce qui ne se
     découpe pas proprement (premier membre qui n'est pas un symbole, relation ≤ / >, dernier membre qui n'est pas un
     résultat) ; les 75 chaînes de substitution des doubles cornières poutre–poutre (``formules.rendre``) se
     découpent toutes, et leur troisième colonne est leur résultat.
  2. LE DÉVELOPPEMENT d'une vérification en texte (``developper``) : chaque valeur reste avec SON symbole ; la valeur
     d'une relation n'est pas collée au bout de son second membre ; la dernière ligne redit les Ed, Rd et le taux de
     ``formules.textes`` ; sans les taux, plus aucun pourcentage.
  3. AUCUNE VÉRIFICATION RETIRÉE : sur le cas par défaut du site (routeur : « nouveau », puis le type) et sur
     l'exemple BM5 (20 vérifications actives : l'ancienne note A4 en retirait 11), chaque vérification ACTIVE de R a
     son bloc, dans l'ordre de la synthèse, et chaque vérification inactive est nommée (« sans objet ») ; aucun
     débordement ; le texte du PDF porte chaque titre, chaque taux (ou aucun, sans les taux) et le récapitulatif.

Lancement : python3 tests/test_note_a3.py
"""
import json
import os
import re
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.formats import pct  # noqa: E402
from acier.assemblages import note_a3 as A3  # noqa: E402
from acier.assemblages.poutre_poteau.plat_ame_poteau import formules, note_a3 as NA3, synthese  # noqa: E402
from api_web import assemblages as A, routeur  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


def rejoint(tc):
    return " ".join(x for x in tc if x)


# ------------------------------------------------------------------ 1. les trois colonnes
print("1. Les trois colonnes")
CAS = [
    ("Fv,Rd = αv·fub·A/γM2 = 0,6 × 800 × 245/1,25/10³ = 94,08 kN",
     ("Fv,Rd = αv·fub·A/γM2", "= 0,6 × 800 × 245/1,25/10³", "= 94,08 kN")),
    ("F = √(Fx² + Fy²) = √(78,7² + 61,3²) = 99,8 kN", ("F = √(Fx² + Fy²)", "= √(78,7² + 61,3²)", "= 99,8 kN")),
    ("Fv,Rd = αv·fub·A/γM2 = 94,08 kN", ("Fv,Rd = αv·fub·A/γM2", "", "= 94,08 kN")),
    ("z = 50,0 mm", ("z", "", "= 50,0 mm")),
    ("VRd,g = hp·tp·fy/(1,27·√3·γM0)", ("VRd,g = hp·tp·fy/(1,27·√3·γM0)", "", "")),
    ("η = 41,16 kN / 94,08 kN = 43,7 %", ("η", "= 41,16 kN / 94,08 kN", "= 43,7 %")),
    ("M = min(a = 2 ; b) = 3,0 kNm", ("M = min(a = 2 ; b)", "", "= 3,0 kNm")),          # « = » entre parenthèses
]
for chaine, attendu in CAS:
    tc = A3.trois_colonnes(chaine)
    chk("« " + chaine + " » → " + " | ".join(attendu), tc == attendu, str(tc))
    chk("  … rejointe, la chaîne est intacte", tc is not None and rejoint(tc) == chaine)
for chaine in ["Sans objet si hp ≥ 2,73·z ET MEd = 0", "qx = NEd/(2ℓ) ≤ fu/(√3·βw·γMu)·a = 314 N/mm",
               "hp = 290 ≥ 2,73·z = 136,5 mm", "VEd·z + |MEd| = 6,25 kNm", "cas 1 = 701 kN",
               "Fz = VEd/n = 125/4 = Sans objet"]:
    chk("refusée (ne se découpe pas proprement) : « " + chaine + " »", A3.trois_colonnes(chaine) is None)

# les chaînes « A = B = C = D » existantes : les substitutions des doubles cornières poutre–poutre
import importlib  # noqa: E402
FDC = importlib.import_module("acier.assemblages.poutre_poutre.doubles_cornieres.formules")
el = A.nouvel_assemblage("doubles_cornieres", "A1")
R_dc = A._bilan(A.CONFIGS["doubles_cornieres"], el)["R"]
n = propres = res_ok = 0
for c in R_dc.checks:
    if not c.active:
        continue
    for ligne in (FDC.lignes(R_dc, c) or []):
        for s in ligne:
            ch = FDC.rendre(s)
            n += 1
            tc = A3.trois_colonnes(ch)
            propres += bool(tc and rejoint(tc) == ch)
            res_ok += bool(tc and tc[2] == "= " + FDC.morceaux(s)[1])
chk("doubles cornières : au moins 70 chaînes de substitution relues", n >= 70, str(n))
chk("doubles cornières : toutes se découpent et se rejoignent à l'identique", propres == n, f"{propres}/{n}")
chk("doubles cornières : la 3e colonne est le résultat de la substitution (morceaux)", res_ok == n, f"{res_ok}/{n}")


# ------------------------------------------------------------------ l'état du site
def etat_pa(exemple=None):
    """Le cas par défaut du site pour ce type : « nouveau », puis le type (et un exemple publié s'il est donné)."""
    r = json.loads(routeur.traiter(json.dumps({"module": "assemblages", "action": "nouveau"})))
    r = json.loads(routeur.traiter(json.dumps({"module": "assemblages", "action": "modifier", "etat": r["etat"],
                                               "chemin": ["type"], "valeur": "plat_ame_poteau"})))
    if exemple:
        r = json.loads(routeur.traiter(json.dumps({"module": "assemblages", "action": "modifier", "etat": r["etat"],
                                                   "chemin": ["exemple"], "valeur": exemple})))
    e = r["etat"]
    el = e["assemblages"][e["actif"]]
    return A._bilan(A._cfg(el), el)["R"]


R = etat_pa()

# ------------------------------------------------------------------ 2. le développement
print("2. Le développement d'une vérification en texte")
don, lignes, fin, nd = A3.developper(formules.textes(R, R.ck["bv"]), "Cisaillement du groupe")
par_g = {L.gauche: L for L in lignes if isinstance(L, A3.Ligne)}
chk("bv : Fv,Rd = αv·fub·A/γM2 porte SA valeur (94,08 kN)", par_g.get("Fv,Rd = αv·fub·A/γM2") is not None
    and par_g["Fv,Rd = αv·fub·A/γM2"].droite == "= 94,08 kN")
chk("bv : Fz et Fx (« avec … et … ») sont des lignes avec leur valeur",
    par_g.get("Fz = VEd/n + MS·xmax/Ip", A3.Ligne("")).droite == "= 31,25 kN"
    and par_g.get("Fx = |NEd|/n + MS·ymax/Ip", A3.Ligne("")).droite == "= 26,79 kN")
ordre = [L.gauche.split(" = ")[0] for L in lignes if isinstance(L, A3.Ligne)]
chk("bv : Fz et Fx avant F,Ed (l'ordre de lecture)", ordre.index("Fz") < ordre.index("F,Ed") and ordre.index("Fx") < ordre.index("F,Ed"), str(ordre))
chk("bv : les valeurs sans définition sont les données (z, MS, Ip, βLf)",
    all(x in don for x in ("z = 50,0 mm", "MS = 6,25 kNm", "Ip = 24500 mm²", "βLf = 1,000")), don)
eta_txt = formules.textes(R, R.ck["bv"])[-1]
chk("bv : la dernière ligne redit Ed / Rd et le taux de formules.textes",
    fin.gras and fin.milieu == "= " + eta_txt.split(" = ")[1] and fin.droite == "= " + pct(R.ck["bv"].eta, 1),
    f"{fin} / {eta_txt}")
_d, lignes_p, fin_p, _n = A3.developper(formules.textes(R, R.ck["pdL"]), "Pression diamétrale")
tabs = [x for x in lignes_p if isinstance(x, A3.Tableau)]
chk("pdL : les deux directions font UN tableau (vertical, horizontal)",
    len(tabs) == 1 and [l[0] for l in tabs[0].lignes] == ["vertical", "horizontal"], str(tabs))
chk("pdL : la formule de η rejoint la dernière ligne", fin_p.gauche.startswith("η = √["), fin_p.gauche)
_d, _l, fin_s, _n = A3.developper(formules.textes(R, R.ck["bv"]), "Cisaillement du groupe", sans_taux=True)
chk("sans les taux : « sollicitant : … » | « résistant : … », aucun %",
    fin_s.milieu.startswith("sollicitant : ") and fin_s.droite.startswith("résistant : ")
    and "%" not in fin_s.milieu + fin_s.droite, str(fin_s))
# la valeur d'une relation n'est pas collée au bout de son second membre (wT, exemple BM5)
R5 = etat_pa("BM5")
don_t, lignes_t, _f, nd_t = A3.developper(formules.textes(R5, R5.ck["wT"]), "Tying – cordons")
chk("wT : « qx = NEd/(2ℓ) ≤ … » imprimée sans valeur au bout, la valeur reste dans les données",
    any(L.gauche == "qx = NEd/(2ℓ) ≤ fu/(√3·βw·γMu)·a" and L.pleine for L in lignes_t if isinstance(L, A3.Ligne))
    and "qx = 314 N/mm" in don_t and nd_t, f"{don_t} / {nd_t}")


# ------------------------------------------------------------------ 3. aucune vérification retirée
print("3. Aucune vérification retirée")


def pdf_texte(chemin):
    with pymupdf.open(chemin) as doc:
        return [p.get_text() for p in doc], [(p.rect.width, p.rect.height) for p in doc]


tmp = tempfile.mkdtemp(prefix="note_a3_")
for nom, RR, pages_max in (("défaut", R, 1), ("BM5", R5, 2)):
    actives = [k for _c, _t, items in synthese.TABLES for k, _l in items if RR.ck.get(k) is not None and RR.ck[k].active]
    inactives = [c for c in RR.checks if not c.active]
    for sans in (False, True):
        tag = f"{nom}, {'sans' if sans else 'avec'} les taux"
        chemin = os.path.join(tmp, f"{nom}_{sans}.pdf")
        NA3.generer_note_a3(RR, {"nom_projet": "Exemple", "partie": "A1", "sans_taux": sans}, chemin=chemin)
        n3 = NA3.derniere_note
        chk(f"{tag} : chaque vérification active a son bloc, dans l'ordre de la synthèse ({len(actives)})",
            n3.blocs_imprimes == actives, f"{n3.blocs_imprimes} ≠ {actives}")
        chk(f"{tag} : toutes les vérifications de R sont actives ou nommées « sans objet »",
            len(actives) + len(inactives) == len(RR.checks))
        chk(f"{tag} : aucun débordement", NA3.derniers_avertissements == [], str(NA3.derniers_avertissements))
        textes, tailles = pdf_texte(chemin)
        chk(f"{tag} : A3 paysage, {pages_max} page(s) au plus", len(tailles) <= pages_max
            and all(abs(w - 1190.55) < 1 and abs(h - 841.89) < 1 for w, h in tailles), str(tailles))
        tout = re.sub(r"\s+", " ", " ".join(textes))
        manque = [synthese.court(RR.ck[k]) for k in actives if synthese.court(RR.ck[k]) not in tout]
        chk(f"{tag} : chaque titre est dans le PDF", not manque, str(manque))
        chk(f"{tag} : le récapitulatif et chaque nom « sans objet »", "Récapitulatif" in tout
            and all(synthese.court(c) in tout for c in inactives), [synthese.court(c) for c in inactives if synthese.court(c) not in tout])
        if sans:
            chk(f"{tag} : aucun pourcentage", "%" not in tout, re.findall(r".{30}%", tout)[:3])
        else:
            taux = [pct(RR.ck[k].eta, 1) for k in actives]
            chk(f"{tag} : chaque taux est écrit", all(t in tout for t in taux))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, info)
sys.exit(1 if KO else 0)
