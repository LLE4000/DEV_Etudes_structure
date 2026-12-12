# -*- coding: utf-8 -*-
"""Les VALEURS REMPLACÉES et les LIMITES des notes A3 des assemblages — écrites par le moteur de chaque type
(``<type>/developpement.py``, contrat : ``acier/note_a3/developpement.py``, le gabarit partagé des notes acier),
prouvées ici par l'évaluateur INDÉPENDANT partagé (``tests/note_a3_evaluateur.py`` : les autres modules du gabarit
l'appellent sur leurs cas).

Six variantes : doubles cornières poutre–poutre et sur poteau, plat d'âme poutre–poutre et sur poteau, platine d'about
poutre–poutre et sur poteau. Pour chacune : le cas par défaut, les exemples publiés et les calculs à la main des bancs
(``benchmark.BENCH`` et ``VALID``), et les cas gelés des suites du moteur (tests/ref_plat_ame.json, ref_fpc.json,
ref_dcc.json, ref_doubles_cornieres.json, ref_platine_about.json, ref_pac.json, et les 31 cas du corrigé
acier/reference/reference_double_corniere.json, sur SON matériau) ; et des CAS DE COUVERTURE pour les chemins que
ceux-là n'ouvrent pas (assemblage long, section ABCD réduite, deux files et grugeage court, cornières soudées en
chaînage ; pour les platines : une rangée à l'ELU et en chaînage, deux rangées, glissement sous traction, la pression
diamétrale qui décide, les trois modes du tronçon en T et sa méthode 1, un bras de levier nul, une platine qui sort de
la poutre porteuse, l'âme du poteau sans résistance en chaînage) — chacun contrôle qu'il ouvre le sien (``CHEMINS``),
et chaque vérification de chaque moteur est développée au moins une fois.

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
from acier.assemblages.poutre_poutre.platine_about import (moteur as M_PL, benchmark as B_PL,  # noqa: E402
                                                          developpement as DV_PL)
from acier.assemblages.poutre_poteau.platine_about_poteau import (moteur as M_PLP, benchmark as B_PLP,  # noqa: E402
                                                                 developpement as DV_PLP, entrees as E_PLP)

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
    "platine d'about poutre–poutre": [
        ("assemblage long (βLf < 1)", M_PL, dict(_LONG, prof_P="HEB 650", n1_u=7, p1_u=60, hp_u=440, e1_u=40, d_nt=0, l_n=0,
                                                  V_Ed=500), "βLf"),
        ("une rangée, traction ELU, catégorie B", M_PL, dict(n1_u=1, hp_u=100, e1_u=50, N_Ed=60, cat="B"),
         "une-rangée glissement-tendu bvt ptT"),
        ("une rangée en chaînage", M_PL, dict(n1_u=1, hp_u=100, e1_u=50, N_Ed=150, nat_N=E_PLP.NAT_TYING),
         "une-rangée chaînage ptT wT"),
        ("deux rangées, platine mince, âme élancée", M_PL, dict(prof_S="IPE 600", prof_P="HEB 650", n1_u=2, p1_u=70,
                                                               hp_u=150, e1_u=40, tp_u=6, N_Ed=40),
         "deux-rangées pression-décide âme-élancée"),
        ("p3 = 35 mm : méthode 1 du tronçon en T", M_PL, dict(p3_u=35, N_Ed=60), "méthode-1 mode-2"),
        ("p3 = 18 mm : boulons sur le cordon", M_PL, dict(p3_u=18, N_Ed=60), "bras-nul"),
        ("bp = p3 : pince latérale nulle", M_PL, dict(bp_u=90, N_Ed=60), "n-nul"),
        ("platine de 30 mm : mode 3", M_PL, dict(tp_u=30, p3_u=60, N_Ed=60), "mode-3"),
        ("platine qui sort de la poutre porteuse", M_PL, dict(prof_P="HEA 200"), "débordante vlP")],
    "platine d'about sur poteau": [
        ("assemblage long (βLf < 1)", M_PLP, dict(_LONG, n1_u=7, p1_u=60, hp_u=440, e1_u=40, V_Ed=500), "βLf"),
        ("une rangée, traction ELU, catégorie C", M_PLP, dict(n1_u=1, hp_u=100, e1_u=50, N_Ed=60, cat="C", classe="10.9"),
         "une-rangée glissement-tendu bvt tfP"),
        ("une rangée en chaînage", M_PLP, dict(n1_u=1, hp_u=100, e1_u=50, N_Ed=150, nat_N=E_PLP.NAT_TYING),
         "une-rangée chaînage tfP wT"),
        ("deux rangées, grugée, VEd fort", M_PLP, dict(prof_S="IPE 300", d_nt=60, l_n=160, n1_u=2, p1_u=70, hp_u=150, e1_u=40,
                                                       z_C=70, p3_u=90, bp_u=150, tp_u=6, V_Ed=300, N_Ed=40),
         "deux-rangées pression-décide réduction vgS"),
        ("IPE 600 grugée : âme élancée", M_PLP, dict(prof_S="IPE 600", d_nt=50, l_n=160, z_C=60), "âme-élancée"),
        ("p3 = 60 mm : méthode 1 de l'aile", M_PLP, dict(p3_u=60, N_Ed=60), "aile-méthode-1"),
        ("p3 = 15 mm : bras nuls", M_PLP, dict(p3_u=15, N_Ed=60), "bras-nul aile-bras-nul"),
        ("bp = p3 : pince latérale nulle", M_PLP, dict(bp_u=140, N_Ed=60), "n-nul"),
        ("platine de 30 mm : mode 3", M_PLP, dict(tp_u=30, p3_u=60, N_Ed=60), "mode-3"),
        ("âme du poteau en chaînage, p3 ≈ d2", M_PLP, dict(appui=E_PLP.APPUI_AME, n1_u=1, hp_u=100, e1_u=50, p3_u=207.9,
                                                         bp_u=290, N_Ed=150, nat_N=E_PLP.NAT_TYING), "âme-nulle"),
        ("âme du poteau en chaînage, p3 > d2", M_PLP, dict(appui=E_PLP.APPUI_AME, p3_u=210, bp_u=290, N_Ed=150,
                                                          nat_N=E_PLP.NAT_TYING), "âme-hors")],
}


def _actif(R, cle):
    c = R.ck.get(cle) if "ck" in R else None
    return bool(c is not None and c.active)


def _deux_m_n(m, n, ew):
    return 2 * m * n - ew * (m + n)


# les chemins qu'un cas de couverture dit ouvrir (un mot de ``quoi`` qui n'est pas une clé de vérification)
CHEMINS = {
    "βLf": lambda R: min(R.get(k, 1) for k in ("bLf", "bLf_S", "bLf_P")) < 1,
    "fort": lambda R: bool(R.get("abcd") and R.abcd.fort and _actif(R, "abS")),
    "court": lambda R: bool(R.get("court_N")),
    "une-rangée": lambda R: R.n_1 == 1,
    "deux-rangées": lambda R: R.n_1 == 2,
    "chaînage": lambda R: bool(R.tying),
    "glissement-tendu": lambda R: _actif(R, "gl") and R.Ft_Ed > 0,
    "pression-décide": lambda R: R.branche_g.startswith("n·"),
    "âme-élancée": lambda R: _actif(R, "stN") and R.el_N > R.lim_N,
    "réduction": lambda R: _actif(R, "mN") and R.rho_N < 1,
    "méthode-1": lambda R: _actif(R, "ptT") and R.m_T > 1e-6 and _deux_m_n(R.m_T, R.nT, R.ew_T) <= 0,
    "bras-nul": lambda R: _actif(R, "ptT") and R.m_T <= 1e-6,
    "n-nul": lambda R: _actif(R, "ptT") and R.nT <= 1e-6,
    "mode-2": lambda R: _actif(R, "ptT") and R.FT_Rd == R.FT2,
    "mode-3": lambda R: _actif(R, "ptT") and R.FT_Rd == R.FT3,
    "débordante": lambda R: R.e1b_P < 0,
    "aile-méthode-1": lambda R: _actif(R, "tfP") and R.m_fP > 1e-6 and _deux_m_n(R.m_fP, R.n_fP, R.ew_fP) <= 0,
    "aile-bras-nul": lambda R: _actif(R, "tfP") and R.m_fP <= 1e-6,
    "âme-nulle": lambda R: _actif(R, "ahP") and R.FRd_ame <= 0 and R.p_3 < R.libre_droit,
    "âme-hors": lambda R: _actif(R, "ahP") and R.p_3 >= R.libre_droit,
}


def _ouvre(R, quoi):
    """Ce que le cas de couverture doit ouvrir est-il ouvert ? (une clé de vérification active, ou un chemin nommé)"""
    a = {c.key for c in R.checks if c.active}
    return all(CHEMINS[q](R) if q in CHEMINS else q in a for q in quoi.split())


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
    ("platine d'about poutre–poutre", DV_PL, lambda: _bancs(M_PL, B_PL) + _gele("tests/ref_platine_about.json", M_PL.compute)),
    ("platine d'about sur poteau", DV_PLP, lambda: _bancs(M_PLP, B_PLP) + _gele("tests/ref_pac.json", M_PLP.compute)),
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
