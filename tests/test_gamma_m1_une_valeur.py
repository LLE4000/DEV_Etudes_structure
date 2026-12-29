# -*- coding: utf-8 -*-
"""γM1 : UNE valeur pour l'annexe belge dans tout le site (audit croisé du 24/12/2026 ;
docs/assemblages/ECARTS_ET_CORRECTIONS.md § 11).

Avant : les barres, le flambement et le choix de profilé prenaient 1,00 (« lu sur le texte ») ; le plat d'âme, le plat sur
poteau et le joint par éclisses 1,10, de mémoire — toutes deux sous le nom de la même annexe. Clause : NBN EN 1993-1-1
ANB:2018, 6.1(1)B. La valeur lue sur le texte l'emporte : 1,00.

Recalcul à la main du plat LONG (HEB 600, IPE 500, plat S355 de 300 × 6, première file à zp = 90 + 50 = 140 mm > tp/0,15 = 40,
VEd = 150 kN ; déversement du SCI P358, Check 3, χLT de l'EN 1993-1-1 (6.56), αLT = 0,76) :
    λ̄LT = 2,8·√(140 × 300/(1,5 × 6²)) / (π·√(210 000/355)) = 78,09/76,41 = 1,022
    Φ = 0,5·[1 + 0,76·(1,022 − 0,2) + 1,022²] = 1,335 ;  χLT = 1/(1,335 + √(1,335² − 1,022²)) = 0,456
    Mb,Rd = Wel·χLT·fy/(0,6·γM1) = 90 000 × 0,456 × 355/(0,6 × 1,00) = 24,28 kNm   (22,08 avec 1,10)
    MEd = 150 × 0,140 = 21,0 kNm : 86,5 %   (95,1 % avec 1,10)
Le verdict peut changer : HEA 700, IPE 400, plat S355 de 260 × 5, jeu 150, 4 M20 au pas de 60, VEd = 50,3 kN — 104,8 % « non
vérifié » avec 1,10, 95,3 % « vérifié » avec 1,00.

1. la relation : tous les défauts du site valent la table des barres, et les trois assemblages la LISENT (changer la table les
   change) ; aucun texte offert à la lecture n'écrit plus 1,10 sous le nom de l'annexe ;
2. l'effet, contre le recalcul ; 3. une note enregistrée garde sa valeur, et ne la dit plus « ANB ».

(27/12/2026, migration vers le seul site, étape 3 : le choix de profilé — acier/choix_profil, le moteur du seul écran
Streamlit — et les textes de l'onglet « Méthode », que seul Streamlit montrait, sont retirés avec l'application ; ils
sortent de la relation du point 1, qui porte sur ce que le site offre à la lecture.)

    /usr/bin/python3.12 tests/test_gamma_m1_une_valeur.py
"""
import importlib
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.chdir(RACINE)

from acier.assemblages import gamma_m1 as GM  # noqa: E402
from acier.assemblages.poutre_poteau.plat_ame_poteau import entrees as EPP, note_a3 as NPP  # noqa: E402
from acier.assemblages.poutre_poutre.eclisses import entrees as EEC, moteur as MEC, note_a3 as NEC  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import entrees as EPA, moteur as PLA, note_a3 as NPA  # noqa: E402
from acier.barre import parametres as PA  # noqa: E402
from acier.flambement import entree as FLE  # noqa: E402
from api_web import assemblages as A  # noqa: E402
from note_a3_lue import lire  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:500]}]" if info and not cond else ""), flush=True)


def pres(a, b, tol):
    return a is not None and abs(a - b) <= tol


# ====================================================================== 1. la relation
print("=== une seule valeur, une seule source ===")
TABLE = PA.jeu({})["gamma_M1"]
defauts = {"barres (table)": PA.valeur("gamma_M1"), "flambement": FLE.nouvelle_barre()["gamma_M1"],
           **{f"assemblage {cle}": cfg.E.defaults()["gamma_M1"] for cle, cfg in A.CONFIGS.items() if "gamma_M1" in cfg.E.defaults()}}
chk("la valeur de l'annexe belge est 1,00, « lue sur le texte » (6.1(1)B)",
    TABLE == 1.0 and PA.PARAMETRES["gamma_M1"]["statut"] == PA.POINTE and "ANB:2018, 6.1(1)B" in PA.PARAMETRES["gamma_M1"]["source"])
chk("avant 1,10 au plat d'âme, au plat sur poteau et aux éclisses ; après, tous les défauts du site valent la table",
    {"assemblage plat_ame", "assemblage plat_ame_poteau", "assemblage eclisses"} <= set(defauts)
    and all(v == TABLE for v in defauts.values()), defauts)

PA.PARAMETRES["gamma_M1"]["valeur"] = 1.05                        # (la table changée pour l'essai, puis remise)
try:
    for m in (GM, EPA, EPP, EEC):
        importlib.reload(m)
    suivent = [m.defaults()["gamma_M1"] for m in (EPA, EPP, EEC)] + [m.CHAMPS["gamma_M1"]["h"] for m in (EPA, EPP, EEC)]
finally:
    PA.PARAMETRES["gamma_M1"]["valeur"] = TABLE
    for m in (GM, EPA, EPP, EEC):
        importlib.reload(m)
chk("les trois assemblages LISENT la table : 1,05 dans la table les met à 1,05, et leur aide le dit",
    suivent == [1.05] * 3 + ["NBN EN 1993-1-1 ANB:2018, 6.1(1)B (bâtiments) : 1,05."] * 3, suivent)

lus = {"aide plat d'âme": EPA.CHAMPS["gamma_M1"]["h"], "aide plat sur poteau": EPP.CHAMPS["gamma_M1"]["h"], "aide éclisses": EEC.CHAMPS["gamma_M1"]["h"]}
dit = re.compile(r"γM1\W{0,6}=?\W{0,3}1,10|ANB[^.;]{0,30}1,10")
chk("les aides disent 1,00 : plus aucune n'écrit 1,10 sous le nom de l'annexe",
    all(GM.AIDE == t for k, t in lus.items() if k.startswith("aide")) and GM.AIDE.endswith(" : 1,00.")
    and not [k for k, t in lus.items() if dit.search(t)], [k for k, t in lus.items() if dit.search(t)])

# ====================================================================== 2. l'effet
print("\n=== le plat long, contre le recalcul ===")


def Mb(hp, tp, zp, fy, gamma_M1):
    """La résistance au déversement du plat long refaite à part (kNm)."""
    lb = 2.8 * math.sqrt(zp * hp / (1.5 * tp ** 2)) / (math.pi * math.sqrt(210000 / fy))
    phi = 0.5 * (1 + 0.76 * (lb - 0.2) + lb * lb)
    chi = min(1.0, 1 / (phi + math.sqrt(phi * phi - lb * lb)))
    W = tp * hp ** 2 / 6
    return min(W * chi * fy / (0.6 * gamma_M1), W * fy) / 1e6


LONG = dict(profil_P="HEB 600", profil_S="IPE 500", d_nt=70, l_n=250, z_C=80, tp_u=6, g_h=90, e2b_u=50, bp_u=190, n1_u=4, p1_u=70,
            e1_u=45, hp_u=300, a_w=6, V_Ed=150)
R = PLA.compute(dict(EPA.defaults(), **LONG))
plt = R.ck["plt"]
chk("HEB 600 + IPE 500, plat de 300 × 6 : Mb,Rd 22,08 → 24,28 kNm ; MEd = 21,0 kNm ; 95,1 → 86,5 %",
    plt.active and pres(plt.Rd, Mb(300, 6, 140, 355, 1.0), 1e-9) and pres(plt.Rd, 24.28, 0.005) and pres(plt.Ed, 21.0, 1e-9)
    and pres(100 * plt.eta, 86.5, 0.05), (plt.Rd, plt.Ed, plt.eta))
BASCULE = dict(profil_P="HEA 700", profil_S="IPE 400", nuance_P="S355", nuance_S="S355", nuance_pl="S355", d_nt=70, l_n=310, z_C=80, tp_u=5, hp_u=260,
               g_h=150, e2b_u=50, bp_u=250, n1_u=4, p1_u=60, e1_u=40, boulon_u="M20", a_w=5, V_Ed=50.3)
avant, apres = PLA.compute(dict(EPA.defaults(), **BASCULE, gamma_M1=1.1)), PLA.compute(dict(EPA.defaults(), **BASCULE))
chk("HEA 700 + IPE 400, plat de 260 × 5, 50,3 kN : 104,8 % « non vérifié » → 95,3 % « vérifié »",
    pres(100 * avant.eta_max, 104.8, 0.05) and not avant.verified and pres(100 * apres.eta_max, 95.3, 0.05) and apres.verified
    and apres.gov.key == "plt" and pres(apres.ck["plt"].Rd, Mb(260, 5, 200, 355, 1.0), 1e-9), (avant.eta_max, apres.eta_max, apres.statut))
mince = [MEC.compute(dict(EEC.defaults(), tpe_s=8, e1b_s=60, **x)).ck["cce_f"].Rd for x in ({}, {"gamma_M1": 1.1})]
chk("joint par éclisses, couvre-joint comprimé de 8 mm : Nb,Rd 439,5 → 483,5 kN (× 1,10)",
    pres(mince[0], 483.48, 0.01) and pres(mince[0] / mince[1], 1.1, 1e-12), mince)

# ====================================================================== 3. les notes
print("\n=== une note enregistrée garde sa valeur ===")


def assemblage(cle, valeurs):
    el = A.nouvel_assemblage(cle)
    el["values"].update(valeurs)
    return el


ancienne = assemblage("plat_ame", dict(LONG, gamma_M1=1.1))
relue = A.normaliser({"version": 1, "assemblages": [ancienne], "actif": 0, "note_taux": True})["assemblages"][0]
R1 = A.moteur(A.CONFIGS["plat_ame"], relue["values"])
chk("une note du plat d'âme enregistrée avec 1,10 : relue, elle garde 1,10 et son résultat, 95,1 %",
    relue["values"]["gamma_M1"] == 1.1 and pres(100 * R1.ck["plt"].eta, 95.1, 0.05), (relue["values"]["gamma_M1"], R1.ck["plt"].eta))
# (29/12/2026, étape 5 : la mise en page A4 des notes d'assemblages est retirée — la suite SUIT.) Les deux contrôles qui
# suivent lisaient ``note.lignes_hypotheses`` (les trois lignes de l'en-tête A4). Ils lisent ce que le site imprime : les
# hypothèses de la note A3 et sa page. Pour γM0, que la note A3 n'écrit pas dans ses hypothèses (il se lit au tableau des
# limites : « fy/γM0 = 355/1,00 »), le premier contrôle lit les SEGMENTS que la note rend sobres (``segments_hypotheses``),
# où le nom de l'annexe se décide toujours, et un second lit la page. Constat laissé à la relecture norme par norme : la
# note A3 n'écrit plus l'origine « ANB » de γM0.
def formes(segments):
    return " | ".join(f for s in segments for f in (s if isinstance(s, tuple) else (s,)))


for cle, n3 in (("plat_ame", NPA), ("plat_ame_poteau", NPP), ("eclisses", NEC)):
    lues = []
    for x in ({}, {"gamma_M1": 1.1}):
        R_ = A.moteur(A.CONFIGS[cle], assemblage(cle, x)["values"])
        L = lire(n3, R_, {})
        lues.append((" ".join(n3.TYPE.hypotheses(R_)), L.calc, L.defauts()))
    (neuve, page_n, d_n), (vieille, page_v, d_v) = lues
    chk(f"{cle} · la note A3 écrit « γM1 = 1,00 (ANB) » (hypothèses et page) ; une valeur de 1,10 s'écrit « γM1 = 1,10 », sans le nom de l'annexe",
        "γM1 = 1,00 (ANB)" in neuve and page_n.count("γM1 = 1,00 (ANB)") == 1 and "γM1 = 1,10" in vieille and page_v.count("γM1 = 1,10") == 1
        and not any("1,10 (ANB)" in t_ for t_ in (vieille, page_v)) and "γM1 = 1,00" not in page_v and not d_n and not d_v,
        (neuve[-120:], vieille[-120:], d_n, d_v))

# (relecture du 24/12/2026) le même nom suivait un γM0 saisi, dans les autres notes, et les deux coefficients du flambement
for cle, chemin in (("doubles_cornieres_poteau", "poutre_poteau.doubles_cornieres_poteau"), ("platine_about", "poutre_poutre.platine_about"),
                    ("platine_about_poteau", "poutre_poteau.platine_about_poteau"), ("platine_beton", "pied_poteau.platine_beton.manuel")):
    note = importlib.import_module(f"acier.assemblages.{chemin}.note")
    n3 = importlib.import_module("acier.assemblages." + chemin.removesuffix(".manuel") + ".note_a3")
    dites, limites, pages = [], [], []
    for x in ({}, {"gamma_M0": 1.05}):
        R_ = A.moteur(A.CONFIGS[cle], assemblage(cle, x)["values"])
        dites.append(formes(note.segments_hypotheses(R_)))
        L = lire(n3, R_, {})
        pages.append(L.calc)
        limites.append((sorted(set(re.findall(r"/γM0 = [\d,]+/([\d,]+)", L.calc))), L.defauts()))
    chk(f"{cle} · segments d'hypothèses : « γM0 1,00 (ANB) » ; un γM0 saisi à 1,05 s'écrit « γM0 1,05 », sans le nom de l'annexe (avant : « 1,05 (ANB) »)",
        "γM0 1,00 (ANB)" in dites[0] and "γM0 1,05 · " in dites[1] and "1,05 (ANB)" not in dites[1], [d[-140:] for d in dites])
    chk(f"{cle} · note A3 : les limites lisent le γM0 du calcul (« fy/γM0 = …/1,00 » ; « …/1,05 » pour un γM0 saisi) et la page n'écrit jamais « 1,05 (ANB) »",
        limites == [(["1,00"], []), (["1,05"], [])] and "1,05 (ANB)" not in pages[1], limites)
from api_web import flambement as FL  # noqa: E402
rendus = []
for saisies in ((), (("gamma_M1", "1,1"),), (("gamma_M0", "1,05"),)):
    e = FL.nouvel_etat()
    for k, v in saisies:
        assert FL.modifier(e, [k], v) is None
    o = FL.resultat(FL.normaliser(e))
    rendus.append(re.sub(r"<[^>]+>", "", o["donnees"] + str(o["volets"])))
chk("flambement · « γM1 = 1,0 (ANB) » dans l'en-tête du calcul et « ANB » au résumé des hypothèses ; avec un γM1 à 1,1 ou un γM0 à 1,05, ni l'un ni l'autre",
    "γM1 = 1,0 (ANB)" in rendus[0] and "γM1 1,0 · ANB" in rendus[0] and "γM1 = 1,1" in rendus[1]
    and not any("(ANB)" in t or "· ANB" in t for t in rendus[1:]), [t[t.find("γM0"):][:80] for t in rendus])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:400])
sys.exit(1 if KO else 0)
