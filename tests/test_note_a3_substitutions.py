# -*- coding: utf-8 -*-
"""Les VALEURS REMPLACÉES et les LIMITES des notes A3 des assemblages — écrites par le moteur de chaque type
(``<type>/developpement.py``, contrat : ``acier/note_a3/developpement.py``, le gabarit partagé des notes acier),
prouvées ici par l'évaluateur INDÉPENDANT partagé (``tests/note_a3_evaluateur.py`` : les autres modules du gabarit
l'appellent sur leurs cas).

Quatre variantes : doubles cornières poutre–poutre et sur poteau, plat d'âme poutre–poutre et sur poteau. Pour
chacune : le cas par défaut, les exemples publiés et les calculs à la main des bancs (``benchmark.BENCH`` et
``VALID``), et les cas gelés des suites du moteur (tests/ref_plat_ame.json, ref_fpc.json, ref_dcc.json,
ref_doubles_cornieres.json, et les 31 cas du corrigé acier/reference/reference_double_corniere.json, sur SON
matériau) ; et des CAS DE COUVERTURE pour les chemins que ceux-là n'ouvrent pas (assemblage long, section ABCD
réduite, deux files et grugeage court, cornières soudées en chaînage) — chacun contrôle qu'il ouvre le sien, et chaque
vérification de chaque moteur est développée au moins une fois.

Chaque garantie rougit si on la retire :
  1. SUBSTITUTIONS : la colonne « valeurs remplacées » de chaque ligne (``developpement.colonnes(s)[1]``), relue
     comme un lecteur la lit — virgule décimale, ×, /, √, ², ³, 10³, 10⁶, |…|, π, min(… ; …) — et ÉVALUÉE par
     l'évaluateur de ce fichier (indépendant du moteur), redonne le résultat du moteur à l'arrondi d'affichage près :
     l'écart ne dépasse pas l'effet de l'arrondi des nombres imprimés (chaque nombre déplacé d'un demi-chiffre de
     son impression, quatre chiffres significatifs) plus un demi-chiffre du résultat affiché.
  2. CHAQUE VÉRIFICATION ACTIVE a son développement : une ligne « où / quoi », des lignes, et une dernière ligne dont
     le sollicitant, le résistant et le taux sont ceux du moteur (``c.Ed``, ``c.Rd``, ``c.eta``, à l'identique) ;
     au moins une substitution, sauf les critères sans formule (gorge minimale), nommés.
  3. COHÉRENCE : un symbole écrit dans une substitution porte la valeur imprimée par sa propre ligne.
  4. LIMITES : chaque limite (fy/γM0, fy/(√3·γM0), fu/γM2, αv·fub/γM2, fvw,d…) évaluée redonne la sienne.
  5. MUTATIONS : une substitution faussée d'un chiffre rougit — le premier chiffre (+1) du nombre le plus influent
     de chaque ligne, puis le premier chiffre (±4) de chaque résultat ; aucune ne passe. Un gabarit faussé (un
     facteur d'unité) et une valeur faussée (une aire) rougissent aussi.
  6. NE RIEN CHANGER : les fichiers du développement ne sont lus ni par l'écran ni par la note A4 (l'empreinte de
     calcul des modules du site et la référence gelée n'en dépendent pas) — le gabarit partagé (``acier/note_a3``),
     qui ne sert que les notes, les lit.

Lancement : /usr/bin/python3.12 tests/test_note_a3_substitutions.py (depuis la racine).
"""
import json
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

sys.path.insert(0, os.path.join(RACINE, "tests"))
from acier.note_a3 import developpement as D  # noqa: E402
import note_a3_evaluateur as EV  # noqa: E402
from acier.assemblages import materiau as MT  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres import (moteur as M_DC, benchmark as B_DC,  # noqa: E402
                                                               developpement as DV_DC)
from acier.assemblages.poutre_poutre.doubles_cornieres.parite import materiau_du_corrige  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import moteur as M_PA, benchmark as B_PA, developpement as DV_PA  # noqa: E402
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import (moteur as M_DCP, benchmark as B_DCP,  # noqa: E402
                                                                      developpement as DV_DCP)
from acier.assemblages.poutre_poteau.plat_ame_poteau import (moteur as M_PAP, benchmark as B_PAP,  # noqa: E402
                                                             developpement as DV_PAP)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{info}]" if info and not cond else ""))


# ======================================================================== les cas
def _gele(chemin, compute, cle="inp"):
    with open(chemin, encoding="utf-8") as fh:
        return [("gelé " + nom, compute(cas[cle])) for nom, cas in json.load(fh).items()]


def _bancs(moteur, banc):
    out = [("défaut", moteur.compute())]
    out += [(b["id"], moteur.compute(b["inp"], b.get("mat", MT.EXEMPLES))) for b in banc.BENCH]
    out += [(v["id"], moteur.compute(v["inp"], MT.EXEMPLES)) for v in banc.VALID]
    return out


def _corrige():
    with open("acier/reference/reference_double_corniere.json", encoding="utf-8") as fh:
        ref = json.load(fh)
    avant = MT.table_du_site
    MT.table_du_site = materiau_du_corrige(ref)
    try:
        return [("corrigé " + c["id"], M_DC.compute(c["inputs"])) for c in ref["cas"]]
    finally:
        MT.table_du_site = avant


# les CAS DE COUVERTURE : les branches que ni les bancs ni les cas gelés n'ouvrent (une vérification jamais active, un
# chemin du moteur jamais pris) — chacun dit ce qu'il doit ouvrir, et le §0 le contrôle
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import entrees as E_DCP  # noqa: E402
_LONG = dict(opt_blf="Oui", prof_S="IPE 600")
COUVERTURE = {
    "plat d'âme poutre–poutre": [
        ("assemblage long (βLf < 1)", M_PA, dict(_LONG, n1_u=7, p1_u=60, hp_u=440, prof_P="HEB 600", d_nt=0, l_n=0), "βLf"),
        ("plat long, section ABCD réduite", M_PA, dict(prof_S="IPE 400", d_nt=0, l_n=0, g_h=40, e2b_u=40, hp_u=290, n1_u=4,
                                                       p1_u=70, V_Ed=400, bp_u=140), "fort")],
    "plat d'âme sur poteau": [
        ("deux files, 2e file vérifiée", M_PAP, dict(d_nt=40, l_n=150, n2_u=2, p2_u=60, bp_u=160), "m2"),
        ("deux files, grugeage court", M_PAP, dict(d_nt=40, l_n=120, n2_u=2, p2_u=60, bp_u=160), "court"),
        ("plat long, ABCD réduite, assemblage long", M_PAP, dict(_LONG, g_h=40, e2b_u=40, n1_u=7, p1_u=60, hp_u=440, V_Ed=900,
                                                                 bp_u=140), "fort βLf")],
    "doubles cornières poutre–poutre": [
        ("deux files, grugeage court", M_DC, dict(n2S_u=2, p2_S=60, l_n=120, d_nt=50, corn_u="L150x90x10"), "court m2"),
        ("assemblage long (βLf < 1)", M_DC, dict(_LONG, n1S_u=7, p1S_u=60, n1P_u=7, p1P_u=60, LC_u=440, d_nt=0, l_n=0), "βLf")],
    "doubles cornières sur poteau": [
        ("deux files, 2e file vérifiée", M_DCP, dict(n2S_u=2, p2_S=60, d_nt=40, l_n=150, corn_u="L150x90x10"), "m2"),
        ("deux files, grugeage court", M_DCP, dict(n2S_u=2, p2_S=60, d_nt=40, l_n=120, corn_u="L150x90x10"), "court"),
        ("cornières soudées en chaînage", M_DCP, dict(fix_S=E_DCP.SOUDEE, fix_P=E_DCP.SOUDEE, nat_N=E_DCP.NAT_TYING, N_Ed=200),
         "wtS wtP"),
        ("assemblage long (βLf < 1)", M_DCP, dict(_LONG, n1S_u=7, p1S_u=60, n1P_u=7, p1P_u=60, LC_u=440), "βLf")],
}


def _ouvre(R, quoi):
    """Ce que le cas de couverture doit ouvrir est-il ouvert ?"""
    a = {c.key for c in R.checks if c.active}
    for q in quoi.split():
        if q == "βLf" and not min(R.get(k, 1) for k in ("bLf", "bLf_S", "bLf_P")) < 1:
            return False
        if q == "fort" and not (R.get("abcd") and R.abcd.fort and "abS" in a):
            return False
        if q == "court" and not R.get("court_N"):
            return False
        if q not in ("βLf", "fort", "court") and q not in a:
            return False
    return True


def _couverture(nom):
    out = []
    for titre, moteur, inp, quoi in COUVERTURE[nom]:
        R = moteur.compute(inp)
        chk(f"{nom} — couverture « {titre} » : ouvre {quoi}", _ouvre(R, quoi))
        out.append(("couverture " + titre, R))
    return out


VARIANTES = [
    ("plat d'âme poutre–poutre", DV_PA, lambda: _bancs(M_PA, B_PA) + _gele("tests/ref_plat_ame.json", M_PA.compute)),
    ("plat d'âme sur poteau", DV_PAP, lambda: _bancs(M_PAP, B_PAP) + _gele("tests/ref_fpc.json", M_PAP.compute)),
    ("doubles cornières poutre–poutre", DV_DC, lambda: (_bancs(M_DC, B_DC) + _corrige()
                                                        + _gele("tests/ref_doubles_cornieres.json", M_DC.compute))),
    ("doubles cornières sur poteau", DV_DCP, lambda: _bancs(M_DCP, B_DCP) + _gele("tests/ref_dcc.json", M_DCP.compute)),
]

# les vérifications dont la règle n'a pas de formule à remplacer (un critère : la gorge d'au moins 3 mm)
SANS_FORMULE = {"wa", "waS", "waP"}

BILAN = {}
ECHANTILLON = []        # (variante, cas, clé, Sub, Expression) — pour les mutations


TOUS = {}
for nom, DV, charger in VARIANTES:
    cas = charger() + _couverture(nom)
    TOUS[nom] = cas
    print(f"\n=== {nom} : {len(cas)} cas ===")
    BILAN[nom] = EV.verifier_developpements(nom, DV.developpement, cas, chk, SANS_FORMULE, ECHANTILLON)
    EV.verifier_limites(nom, DV.limites, cas, chk)
    toutes = {c.key for c in cas[0][1].checks}
    jamais = sorted(toutes - {c.key for _n, R in cas for c in R.checks if c.active})
    chk(f"{nom} : chaque vérification du moteur est développée au moins une fois ({len(toutes)})", not jamais, str(jamais))

print("\n=== 4. Évaluateur : il lit ce que le lecteur lit ===")
EV.lire(chk)

print("\n=== 5. Mutations : une substitution faussée d'un chiffre rougit ===")
EV.mutations(ECHANTILLON, chk)
# un gabarit faussé, une valeur faussée : la preuve les voit
R0 = M_PA.compute()
c0 = R0.ck["bv"]
s0 = next(s for s in D.substitutions(DV_PA.developpement(R0, c0)) if s.nom == "Fv,Rd")
faux_gabarit = D.Sub(s0.nom, "av*fub*A/g/100", s0.vals, s0.res, s0.unit)
faux_val = D.Sub(s0.nom, s0.template, dict(s0.vals, A=("A", 254)), s0.res, s0.unit)
rouges = [EV.rougit(s) for s in (faux_gabarit, faux_val)]
chk("un facteur d'unité oublié (/10² au lieu de /10³) et une aire faussée (254 au lieu de 245) rougissent", all(rouges),
    str(rouges))

print("\n=== 6. Ne rien changer : l'écran, l'API et la note A4 ne lisent pas le développement ===")
lecteurs = []
for racine in ("acier", "api_web", "modules", "site"):
    for d, _, fs in os.walk(racine):
        if "__pycache__" in d or os.sep + "moteur" in d.replace("site" + os.sep + "web" + os.sep + "moteur", os.sep + "moteur"):
            continue
        if os.path.normpath(d) == os.path.join("acier", "note_a3"):          # le gabarit partagé des notes
            continue
        for f in fs:
            if not f.endswith(".py") or f in ("developpement.py", "developpement_briques.py") or f.startswith("note_a3"):
                continue
            p = os.path.join(d, f)
            with open(p, encoding="utf-8") as fh:
                if re.search(r"\bdeveloppement(_briques)?\b", fh.read()):
                    lecteurs.append(p)
chk("aucun fichier de l'écran, de l'API ou de la note A4 n'importe les développements (la note A3 seule les lira)",
    not lecteurs, ", ".join(lecteurs))

print("\n=== Bilan par variante ===")
for nom, b in BILAN.items():
    print(f"  {nom} : {b['cles']} vérifications différentes, {b['developpements']} développements, "
          f"{b['lignes']} lignes de calcul, {b['substitutions']} substitutions prouvées")

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
