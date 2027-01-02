# -*- coding: utf-8 -*-
"""Les VALEURS REMPLACÉES et les LIMITES des notes A3 des assemblages — écrites par le moteur de chaque type
(``<type>/developpement.py``, contrat : ``acier/note_a3/developpement.py``, le gabarit partagé des notes acier),
prouvées ici par l'évaluateur INDÉPENDANT partagé (``tests/note_a3_evaluateur.py`` : les autres modules du gabarit
l'appellent sur leurs cas).

Neuf variantes : doubles cornières poutre–poutre et sur poteau, plat d'âme poutre–poutre et sur poteau, platine
d'about poutre–poutre et sur poteau, joint par éclisses, pied de poteau en vérification complète et en calcul manuel.
Pour chacune : le cas par défaut, les exemples publiés et les calculs à la main des bancs (``benchmark.BENCH`` et
``VALID`` ; le cas du bureau HEA 280 des éclisses, ``VAL-A`` ; ``CAS`` du calcul manuel), et les cas gelés des suites du
moteur (tests/ref_plat_ame.json, ref_fpc.json, ref_dcc.json, ref_doubles_cornieres.json, ref_platine_about.json,
ref_pac.json, et les 31 cas du corrigé acier/reference/reference_double_corniere.json, sur SON matériau ; pour les
éclisses et le pied de poteau, les cas de la référence gelée du site — tests/reference_refonte/cas.py —, leurs saisies
données au moteur, ``GELES``) ; et des CAS DE COUVERTURE pour les chemins que ceux-là n'ouvrent pas (assemblage long,
section ABCD réduite, deux files et grugeage court, cornières soudées en chaînage ; pour les platines : une rangée à
l'ELU et en chaînage, deux rangées, glissement sous traction, la pression diamétrale qui décide, les trois modes du
tronçon en T et sa méthode 1, un bras de levier nul, une platine qui sort de la poutre porteuse, l'âme du poteau sans
résistance en chaînage ; pour les éclisses : demi-plats intérieurs, catégories B et C, service, fourrure, une semelle
en compression ou en traction ; pour le pied de poteau : tige à crosse, tige scellée de l'ETA, profil creux, traction
ou compression seules, torsion, appui direct, rangées multiples, deux parois comprimées, une épaisseur requise
infinie, le bras de levier du cisaillement, la charnière droite 0,5·b ; pour le calcul manuel : le critère plastique,
l'appui sur toute la platine, une disposition libre, un tube rond, la pression diamétrale, les raidisseurs) — chacun
contrôle qu'il ouvre le sien (``CHEMINS``), et chaque vérification de chaque moteur est développée au moins une fois.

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
  7. CHAQUE CALCUL A SA LIGNE, IMPRIMÉE AVANT LUI (02/01/2027 — le propriétaire : « il n'y a pas le détail de toutes les
     lignes de calcul ») : des assemblages, du choix de profilé et des soudures, chaque valeur qu'un calcul reprend est
     écrite plus haut dans la note — la ligne qui la calcule, une phrase ou un tableau qui la donne. Les DONNÉES (la
     saisie, le catalogue, les tables) sont nommées une à une (``DONNEES``) : un nom de plus rougit, un nom de trop aussi.
     Une ligne ôtée, l'ordre des vérifications renversé rougissent. Et les lignes hors d'une vérification (efforts,
     distances, classe, groupe de cordons, flexion d'un joint…) s'évaluent comme les autres.

Lancement : /usr/bin/python3.12 tests/test_note_a3_substitutions.py (depuis la racine).
"""
import copy
import json
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

sys.path.insert(0, os.path.join(RACINE, "tests"))
from acier.note_a3 import developpement as D  # noqa: E402
import note_a3_evaluateur as EV  # noqa: E402
from acier.assemblages import note_a3_textes as TX_A  # noqa: E402
from acier.assemblages import materiau as MT  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres import (moteur as M_DC,  # noqa: E402
                                                               developpement as DV_DC)
from bancs_assemblages import doubles_cornieres as B_DC  # noqa: E402
from parite_double_corniere import corrige_lu, materiau_du_corrige  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import moteur as M_PA, developpement as DV_PA  # noqa: E402
from bancs_assemblages import plat_ame as B_PA  # noqa: E402
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import (moteur as M_DCP,  # noqa: E402
                                                                      developpement as DV_DCP)
from bancs_assemblages import doubles_cornieres_poteau as B_DCP  # noqa: E402
from acier.assemblages.poutre_poteau.plat_ame_poteau import (moteur as M_PAP,  # noqa: E402
                                                             developpement as DV_PAP)
from bancs_assemblages import plat_ame_poteau as B_PAP  # noqa: E402
from acier.assemblages.poutre_poutre.platine_about import (moteur as M_PL,  # noqa: E402
                                                          developpement as DV_PL)
from bancs_assemblages import platine_about as B_PL  # noqa: E402
from acier.assemblages.poutre_poteau.platine_about_poteau import (moteur as M_PLP,  # noqa: E402
                                                                 developpement as DV_PLP, entrees as E_PLP)
from bancs_assemblages import platine_about_poteau as B_PLP  # noqa: E402
from acier.assemblages.poutre_poutre.eclisses import (moteur as M_EC,  # noqa: E402
                                                      developpement as DV_EC, entrees as E_EC)
from bancs_assemblages import eclisses as B_EC  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import (moteur as M_PB,  # noqa: E402
                                                         developpement as DV_PB, entrees as E_PB)
from bancs_assemblages import platine_beton as B_PB  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton.manuel import (moteur as M_PM,  # noqa: E402
                                                                developpement as DV_PM)
from bancs_assemblages import platine_manuelle as B_PM  # noqa: E402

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
        ref = corrige_lu(json.load(fh))
    avant = MT.table_du_site
    MT.table_du_site = materiau_du_corrige(ref)
    try:
        return [("corrigé " + c["id"], M_DC.compute(c["inputs"])) for c in ref["cas"]]
    finally:
        MT.table_du_site = avant


# les CAS DE COUVERTURE : les branches que ni les bancs ni les cas gelés n'ouvrent (une vérification jamais active, un
# chemin du moteur jamais pris) — chacun dit ce qu'il doit ouvrir, et le §0 le contrôle
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import entrees as E_DCP  # noqa: E402
_LONG = dict(opt_blf="Oui", profil_S="IPE 600")
COUVERTURE = {
    "plat d'âme poutre–poutre": [
        ("assemblage long (βLf < 1)", M_PA, dict(_LONG, n1_u=7, p1_u=60, hp_u=440, profil_P="HEB 600", d_nt=0, l_n=0), "βLf"),
        ("plat long, section ABCD réduite", M_PA, dict(profil_S="IPE 400", d_nt=0, l_n=0, g_h=40, e2b_u=40, hp_u=290, n1_u=4,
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
        ("assemblage long (βLf < 1)", M_PL, dict(_LONG, profil_P="HEB 650", n1_u=7, p1_u=60, hp_u=440, e1_u=40, d_nt=0, l_n=0,
                                                  V_Ed=500), "βLf"),
        ("une rangée, traction ELU, catégorie B", M_PL, dict(n1_u=1, hp_u=100, e1_u=50, N_Ed=60, cat="B"),
         "une-rangée glissement-tendu bvt ptT"),
        ("une rangée en chaînage", M_PL, dict(n1_u=1, hp_u=100, e1_u=50, N_Ed=150, nat_N=E_PLP.NAT_TYING),
         "une-rangée chaînage ptT wT"),
        ("deux rangées, platine mince, âme élancée", M_PL, dict(profil_S="IPE 600", profil_P="HEB 650", n1_u=2, p1_u=70,
                                                               hp_u=150, e1_u=40, tp_u=6, N_Ed=40),
         "deux-rangées pression-décide âme-élancée"),
        ("p3 = 35 mm : méthode 1 du tronçon en T", M_PL, dict(p3_u=35, N_Ed=60), "méthode-1 mode-2"),
        ("p3 = 18 mm : boulons sur le cordon", M_PL, dict(p3_u=18, N_Ed=60), "bras-nul"),
        ("bp = p3 : pince latérale nulle", M_PL, dict(bp_u=90, N_Ed=60), "n-nul"),
        ("platine de 30 mm : mode 3", M_PL, dict(tp_u=30, p3_u=60, N_Ed=60), "mode-3"),
        ("platine qui sort de la poutre porteuse", M_PL, dict(profil_P="HEA 200"), "débordante vlP")],
    "platine d'about sur poteau": [
        ("assemblage long (βLf < 1)", M_PLP, dict(_LONG, n1_u=7, p1_u=60, hp_u=440, e1_u=40, V_Ed=500), "βLf"),
        ("une rangée, traction ELU, catégorie C", M_PLP, dict(n1_u=1, hp_u=100, e1_u=50, N_Ed=60, cat="C", classe_boulon="10.9"),
         "une-rangée glissement-tendu bvt tfP"),
        ("une rangée en chaînage", M_PLP, dict(n1_u=1, hp_u=100, e1_u=50, N_Ed=150, nat_N=E_PLP.NAT_TYING),
         "une-rangée chaînage tfP wT"),
        ("deux rangées, grugée, VEd fort", M_PLP, dict(profil_S="IPE 300", d_nt=60, l_n=160, n1_u=2, p1_u=70, hp_u=150, e1_u=40,
                                                       z_C=70, p3_u=90, bp_u=150, tp_u=6, V_Ed=300, N_Ed=40),
         "deux-rangées pression-décide réduction vgS"),
        ("IPE 600 grugée : âme élancée", M_PLP, dict(profil_S="IPE 600", d_nt=50, l_n=160, z_C=60), "âme-élancée"),
        ("p3 = 60 mm : méthode 1 de l'aile", M_PLP, dict(p3_u=60, N_Ed=60), "aile-méthode-1"),
        ("p3 = 15 mm : bras nuls", M_PLP, dict(p3_u=15, N_Ed=60), "bras-nul aile-bras-nul"),
        ("bp = p3 : pince latérale nulle", M_PLP, dict(bp_u=140, N_Ed=60), "n-nul"),
        ("platine de 30 mm : mode 3", M_PLP, dict(tp_u=30, p3_u=60, N_Ed=60), "mode-3"),
        ("âme du poteau en chaînage, p3 ≈ d2", M_PLP, dict(appui=E_PLP.APPUI_AME, n1_u=1, hp_u=100, e1_u=50, p3_u=207.9,
                                                         bp_u=290, N_Ed=150, nat_N=E_PLP.NAT_TYING), "âme-nulle"),
        ("âme du poteau en chaînage, p3 > d2", M_PLP, dict(appui=E_PLP.APPUI_AME, p3_u=210, bp_u=290, N_Ed=150,
                                                          nat_N=E_PLP.NAT_TYING), "âme-hors")],
}


# les cas GELÉS du joint par éclisses et du pied de poteau : ceux de la référence gelée du site
# (tests/reference_refonte/cas.py), leurs saisies données au moteur
_D1 = E_EC.combinaisons_defaut()
_MS = "EN 1993-1-8 : tronçon en T plastique (Mpl), console élastique"
GELES = {
    "joint par éclisses": [
        ("chargé près de 100 % (M = 95 kN·m)", dict(combis=[dict(_D1[0], M=95), _D1[1]])),
        ("semelles différentes, catégorie C, service vérifié", dict(sym="Non", dis_i=E_EC.DEUX, w_i=140, cat="C",
                                                                    classe_boulon="10.9", els="Oui")),
        ("traction N = 300 kN et compression N = −300 kN", dict(combis=[dict(_D1[0], N=300), dict(_D1[1], N=-300)])),
        ("pince trop courte (e1 = 20 mm)", dict(e1_s=20)),
        ("M = 400 kN·m, V = 300 kN", dict(combis=[dict(_D1[0], M=400, V=300), _D1[1]])),
        ("IPE 80", dict(profil_P="IPE 80"))],
    "pied de poteau (vérification complète)": [
        ("chargé près de 100 % (N = 1 610 kN)", dict(N_Ed=1610)),
        ("traction N = −100 kN", dict(N_Ed=-100))],
    "pied de poteau (calcul manuel)": [
        ("chargé près de 100 % (N = 1 770 kN)", dict(N_Ed=1770)),
        ("tige retirée", dict(tiges=E_PB.disposition_defaut()["tiges"][:3]))],
}


def _geles(nom, moteur):
    return [("gelé " + n, moteur.compute(u)) for n, u in GELES[nom]]


def _pied(moteur, banc, listes):
    """Le cas par défaut, et les exemples publiés du banc (``listes`` : ses listes), chacun sur son matériau."""
    out = [("défaut", moteur.compute())]
    for liste in listes:
        out += [(b["id"], moteur.compute(b["inp"], b.get("mat"))) for b in getattr(banc, liste)]
    return out


_ECL_DEUX = dict(sym="Non", dis_i=E_EC.DEUX, w_i=140, cat="C", classe_boulon="10.9", els="Oui")
COUVERTURE.update({
    "joint par éclisses": [
        ("demi-plats intérieurs, catégorie C, service", M_EC, _ECL_DEUX, "pdi_i cti_i cbi_i els_cj_s els_se_i els_ec els_am"),
        ("traction et compression", M_EC, dict(combis=[dict(nom="ELU 1", N=300, V=88, M=22.88),
                                                       dict(nom="ELU 2", N=-300, V=-35, M=-12)]), "cce_f cte_f abl"),
        ("catégorie B, fourrure, intérieur et extérieur", M_EC, dict(cat="B", classe_boulon="10.9", els="Oui", dis_s=E_EC.DEUX,
                                                                     t_fo=10), "catégorie-B fourrure gl_f gl_w cci_f"),
        ("demi-plats intérieurs seuls, une combinaison", M_EC, dict(dis_s=E_EC.INT, combis=[dict(nom="ELU", N=250, V=60, M=30)]),
         "pdi_f cti_f"),
        ("semelles différentes, rangées et colonnes nombreuses", M_EC,
         dict(sym="Non", dis_s=E_EC.INT, dis_i=E_EC.DEUX, nr_s=6, p1_s=60, nr_w=4, nc_w=3, hp_w=200, p1_w=50,
              combis=[dict(nom="ELU", N=-200, V=150, M=60)]), "cci_s cti_i")],
    "pied de poteau (vérification complète)": [
        ("épaisseur requise infinie", M_PB, dict(tp_u=90, N_Ed=1200, Mx_Ed=200), "tp-infini"),
        ("tige à crosse", M_PB, dict(typ_a=E_PB.TYPE_CROSSE, classe_boulon="4.6"), "crosse"),
        ("tige scellée (ETA), périmètre complet", M_PB, dict(typ_a=E_PB.TYPE_ETA, eta_tau=12, eta_k1=8.5,
                                                             perim=E_PB.PERIM_TOUT), "eta"),
        ("tige scellée (ETA), NRk,s et VRk,s de l'ETA", M_PB, dict(typ_a=E_PB.TYPE_ETA, eta_tau=12, eta_nrks=150,
                                                                  eta_vrks=80), "eta"),
        ("tige scellée (ETA), τRk,ucr donnée", M_PB, dict(typ_a=E_PB.TYPE_ETA, eta_tau=5, eta_tau_ucr=10, hef=160), "eta-ucr"),
        ("tige scellée (ETA), τRk,ucr non donnée, tractions inégales", M_PB, dict(typ_a=E_PB.TYPE_ETA, eta_tau=5, hef=150),
         "eta-basse"),
        ("tige scellée (ETA), pry-out par l'adhérence", M_PB, dict(typ_a=E_PB.TYPE_ETA, eta_tau=5, eta_tau_ucr=10, hef=200, Vy_Ed=100),
         "eta-pry"),
        ("profil creux", M_PB, dict(forme=E_PB.FORME_RHS, profil_c="Personnalisé", h_u=250, b_u=250, t_u=10, bp_u=450,
                                    lp_u=450, tp_u=20, w_x=350, w_y=350), "profil-creux"),
        ("traction seule", M_PB, dict(N_Ed=-200, Mx_Ed=0, My_Ed=0, Vy_Ed=0), "traction-seule"),
        ("compression seule", M_PB, dict(Mx_Ed=0, My_Ed=0, N_Ed=2000), "compression-seule"),
        ("torsion", M_PB, dict(T_Ed=5, Vx_Ed=20, Vy_Ed=30), "torsion"),
        ("torsion, les deux interactions sur deux tiges, bras de levier", M_PB,
         dict(ancr="M20", t_g=12, N_Ed=-100, Mx_Ed=5, My_Ed=20, T_Ed=30, Vx_Ed=20, Vy_Ed=40), "deux-tiges"),
        ("cônes séparés, trois tiges tendues", M_PB, dict(perim=E_PB.PERIM_TOUT, tp_u=40, a_w=10, hef=125, bc_u=2500, lc_u=2500, hc_u=1000,
                                                          N_Ed=50, Mx_Ed=30, My_Ed=20, Vy_Ed=10), "cones-separes"),
        ("tige scellée, béton non fissuré", M_PB, dict(perim=E_PB.PERIM_TOUT, typ_a=E_PB.TYPE_ETA, fiss=E_PB.NON, eta_tau=10, eta_k1=11, tp_u=30, a_w=10,
                                                       N_Ed=-200), "eta-nonf"),
        ("tiges scellées, cônes séparés par paires", M_PB, dict(perim=E_PB.PERIM_TOUT, typ_a=E_PB.TYPE_ETA, eta_tau=5, eta_tau_ucr=12, hef=125, tp_u=30,
                                                               a_w=10, w_x=300, w_y=450, lp_u=550, N_Ed=0, Mx_Ed=20, My_Ed=10, Vy_Ed=0), "cones-separes"),
        ("deux rangées au-delà de l'aile", M_PB, dict(perim=E_PB.PERIM_TOUT, profil_c="HEA 200", bp_u=300, lp_u=600, tp_u=30, ancr="M20", n_ay=6,
                                                      w_x=140, w_y=500, N_Ed=100, Mx_Ed=80, My_Ed=0), "rangées-au-nu"),
        ("appui direct", M_PB, dict(contact="Oui"), "appui-direct"),
        ("quatre rangées", M_PB, dict(n_ay=4, w_y=430, lp_u=600, N_Ed=100, Mx_Ed=150, My_Ed=0), "rangées-réparties"),
        ("arrachement, les deux côtés tendus, deux axes", M_PB, dict(N_Ed=-400, Mx_Ed=5, My_Ed=3, Vy_Ed=0), "deux-cotes"),
        ("arrachement, les deux côtés tendus, trois rangées", M_PB, dict(n_ay=3, N_Ed=-800, Mx_Ed=10, My_Ed=3, Vy_Ed=0), "deux-cotes"),
        ("arrachement, les deux côtés tendus, quatre rangées, au bord du cas", M_PB,
         dict(n_ay=4, w_y=430, lp_u=600, N_Ed=-700, Mx_Ed=10, My_Ed=0, Vy_Ed=0), "deux-cotes"),
        ("deux parois comprimées", M_PB, dict(N_Ed=1800, Mx_Ed=60, My_Ed=10), "deux-parois"),
        ("tiges entre les ailes", M_PB, dict(w_x=120, w_y=180), "entre-ailes"),
        ("platine étroite, tiges loin de l'aile : charnière droite 0,5·b", M_PB, dict(bp_u=400, lp_u=700, w_x=200, w_y=600,
                                                                                     N_Ed=100, Mx_Ed=120), "charnière-droite pt"),
        ("mortier mince : cisaillement sans bras de levier", M_PB, dict(ancr="M30", Vy_Ed=120, t_g=10, f_g=40),
         "sans-bras-de-levier")],
    "pied de poteau (calcul manuel)": [
        ("critère plastique", M_PM, dict(crit=_MS), "plastique"),
        ("appui sur toute la platine", M_PM, dict(appui="Toute la platine (platine rigide, comme les logiciels d'ancrage)"),
         "appui-plein ncp"),
        ("appui sur toute la platine, l'âme gouverne", M_PM,
         dict(appui=E_PB.APPUI_PLEIN, elems=[dict(E_PB.element_defaut(), profil="IPE 400")], bp_u=300, lp_u=580, ancr="M20",
              tiges=[dict(x=x, y=y) for x in (-110, 110) for y in (-250, 250)], N_Ed=1200, Mx_Ed=0, My_Ed=0, Vy_Ed=0), "ame-plein"),
        ("disposition libre, deux éléments, raidisseur, torsion", M_PM,
         dict(tiges=[dict(x=-215, y=-180), dict(x=210, y=-200), dict(x=-200, y=190), dict(x=180, y=210), dict(x=0, y=-215),
                     dict(x=40, y=205)],
              elems=[dict(E_PB.element_defaut(), x=-40, y=20), dict(E_PB.element_defaut(E_PB.TYPE_PLAT), b=150, t=12, x=160,
                                                                     y=-60, rot=90)],
              raid=[dict(x=110, y=165, dir="+y", L=60, t=10)], N_Ed=250, Mx_Ed=70, My_Ed=-45, Vx_Ed=30, Vy_Ed=20, T_Ed=5,
              xN=-40, yN=20), "raidisseurs torsion-groupe pb"),
        ("tube rond en traction", M_PM, dict(elems=[dict(E_PB.element_defaut(E_PB.TYPE_CHS), d=273, t=10)], N_Ed=-150,
                                              Mx_Ed=40, My_Ed=0, Vy_Ed=20), "tube-rond"),
        ("profil creux, critère plastique", M_PM, dict(elems=[dict(E_PB.element_defaut(E_PB.TYPE_RHS), h=250, b=250, t=10)],
                                                       N_Ed=100, Mx_Ed=80, My_Ed=20, Vy_Ed=60, crit=_MS), "plastique"),
        ("cisaillement seul : pression diamétrale", M_PM, dict(N_Ed=0, Mx_Ed=0, My_Ed=0, Vx_Ed=120, Vy_Ed=200, C_f=0), "pb"),
        ("raidisseurs le long des boulons", M_PM,
         dict(N_Ed=-100, Mx_Ed=0, My_Ed=0, Vy_Ed=0, crit=_MS,
              raid=[dict(x=130, y=145, dir="+y", L=100, t=10), dict(x=-130, y=145, dir="+y", L=100, t=10),
                    dict(x=130, y=-145, dir="−y", L=100, t=10), dict(x=-130, y=-145, dir="−y", L=100, t=10)]),
         "raidisseurs plastique")],
})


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
    # le joint par éclisses
    "catégorie-B": lambda R: str(R.u.cat) == "B",
    "fourrure": lambda R: any(g.bp < 1 for g in R.grp.values()),
    # le pied de poteau, vérification complète
    "tp-infini": lambda R: not math.isfinite(R.plaque["t_req"]),
    "crosse": lambda R: R.u.typ_a == E_PB.TYPE_CROSSE and _actif(R, "pull"),
    "eta": lambda R: bool(R.get("eta")) and _actif(R, "pull") and _actif(R, "cone"),
    "eta-ucr": lambda R: _actif(R, "pull") and R.pull["scr_par"] == "ucr",
    "eta-nonf": lambda R: _actif(R, "pull") and R.pull["scr_par"] == "nonf",
    "eta-pry": lambda R: _actif(R, "pry") and R.pryout["VRk"] == R.pryout["k8"] * R.pull_groupe["NRk"],
    "eta-basse": lambda R: _actif(R, "pull") and R.pull["scr_par"] == "tau",
    "profil-creux": lambda R: R.forme == "RHS" and _actif(R, "w") and _actif(R, "cfc"),
    "traction-seule": lambda R: R.u.N_Ed < 0 and not (R.u.Mx_Ed or R.u.My_Ed) and _actif(R, "fc1"),
    "compression-seule": lambda R: R.u.N_Ed > 0 and not (R.u.Mx_Ed or R.u.My_Ed) and _actif(R, "fc1"),
    "torsion": lambda R: abs(R.u.T_Ed) > 0 and _actif(R, "tv"),
    "deux-tiges": lambda R: _actif(R, "tvn") and R.levier_v and R.tige_ec3 is not R.tige_en,
    "cones-separes": lambda R: bool(R.cone.get("idx")) and _actif(R, "cone") and (not R.get("eta") or len(R.pull["idx"]) == 2),
    "rangées-au-nu": lambda R: _actif(R, "pts") and all(t["classe"] != "coin" for t in R.tiges),
    "appui-direct": lambda R: bool(R.get("appui_direct")) and _actif(R, "w"),
    "rangées-réparties": lambda R: _actif(R, "fc1") and len({round(t["y"], 3) for t in R.tiges if t["y"] < 0}) > 1,
    "deux-parois": lambda R: "béton comprimé (deux parois)" in R.branche1.values(),
    "deux-cotes": lambda R: _actif(R, "fc1") and "tiges des deux côtés tendues" in R.branche1.values() and R.MRd1["x+"] > 0,
    "entre-ailes": lambda R: any(r["classe"] == "int" for r in R.rangees),
    "charnière-droite": lambda R: any(r["droite"] for r in R.rangees),
    "sans-bras-de-levier": lambda R: _actif(R, "tv") and not R.levier_v,
    # le pied de poteau, calcul manuel
    "plastique": lambda R: not R.elastique and _actif(R, "ptl") and _actif(R, "pts"),
    "appui-plein": lambda R: bool(R.plein),
    "ame-plein": lambda R: bool(R.plein) and "âme" in R.console["nom"] and _actif(R, "pc") and _actif(R, "ncp"),
    "raidisseurs": lambda R: bool(R.raid),
    "torsion-groupe": lambda R: abs(R.T_G) > 0,
    "tube-rond": lambda R: any(s.get("n") is None for s in R.sections),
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
    ("joint par éclisses", DV_EC, lambda: _pied(M_EC, B_EC, ("BENCH", "VALID")) + _geles("joint par éclisses", M_EC)),
    ("pied de poteau (vérification complète)", DV_PB, lambda: (_pied(M_PB, B_PB, ("BENCH", "VALID"))
                                                               + _geles("pied de poteau (vérification complète)", M_PB))),
    ("pied de poteau (calcul manuel)", DV_PM, lambda: (_pied(M_PM, B_PM, ("CAS",))
                                                       + _geles("pied de poteau (calcul manuel)", M_PM))),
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
    # (lot DH, étape 4, K2.5) le développement que la note IMPRIME (``note_a3_textes.marquer`` : l'Ed saisi, l'interaction
    # marquée pour la note sans les taux) — l'évaluateur prouve aussi chaque quotient que la note sans les taux écrit à
    # la place d'un rapport (``D.substitutions`` : la forme ``sans`` d'une ligne marquée)
    BILAN[nom] = EV.verifier_developpements(nom, lambda R, c, DV=DV: TX_A.marquer(DV.developpement(R, c), c), cas, chk,
                                            SANS_FORMULE, ECHANTILLON)
    EV.verifier_limites(nom, DV.limites, cas, chk)
    toutes = {c.key for c in cas[0][1].checks}
    jamais = sorted(toutes - {c.key for _n, R in cas for c in R.checks if c.active})
    chk(f"{nom} : chaque vérification du moteur est développée au moins une fois ({len(toutes)})", not jamais, str(jamais))

# --- les CORNIÈRES D'APPUI (NA4 2/7) : le développement que le côté moteur des cornières écrit pour la note A3
# (acier/corniere/developpement.py) — le défaut, chaque chemin du moteur (historique, équilibre en A et en B, le pivot
# haut, l'ELU, la largeur d'appui, la poutre, le boulon traversant, ailes inégales, petite et grosse), une R_ELU saisie, et
# des tirages à graine fixe ; les chapitres sans verdict (largeur efficace, efforts par ancrage) évalués de même
import random  # noqa: E402
from acier.corniere import moteur as M_CO, developpement as DV_CO, formules as FO_CO  # noqa: E402


def _co(**kw):
    c = M_CO.nouvelle_corniere()
    c.update(kw)
    return c


CHEMINS_CO = [("défaut (A historique)", _co()), ("A équilibre", _co(mode="equilibre")), ("B", _co(configuration="B")),
              ("B, Y = 45, sans jeu", _co(configuration="B", Y=45, dy=0, dx=0, R=42.76)),
              ("A équilibre, pivot haut (S3 sous le pivot)", _co(mode="equilibre", yc=40)),
              ("ELU", _co(etat_limite="ELU", R=60)), ("ELU équilibre", _co(etat_limite="ELU", R=60, mode="equilibre")),
              ("largeur d'appui a = 100", _co(a=100)), ("B, u_V = 0, c = 10", _co(configuration="B", uV=0, yc=10, dx=0, dy=0)),
              ("ancrage bas, R_ELU saisie (la garde)", _co(Y=40, dy=0, dx=0, R=42.76, R_ELU=68.9)),
              ("poutre A", _co(support="poutre", support_haut=160, support_bas=120)),
              ("poutre B", _co(configuration="B", support="poutre", support_haut=160, support_bas=150, Y=45, dy=0)),
              ("traversant, deux rondelles", _co(type_ancrage="traversant", rondelles=2, profondeur=200)),
              ("inégale 150 horizontal", _co(profil="L 150x100x12", Y=65)),
              ("inégale 100 horizontal", _co(profil="L 150x100x12", aile_horizontale="B", Y=115, X=60, dx=15)),
              ("petite L 40×40×4", _co(profil="L 40x40x4", X=25, dx=5, Y=28, dy=2, d=8, R=4, L=200, n=2)),
              ("grosse L 250×250×35", _co(profil="L 250x250x35", X=150, dx=30, Y=180, dy=15, d=24, R=200, L=600, n=4, mode="equilibre")),
              # (NA5 4/4, relecture : le pivot y_c et le jeu Δy mettent 3 et ◉ dans une combinaison, 4 dans une autre)
              ("A équilibre, pivot y_c = 20, Δy = 5, u_V = 10", _co(profil="L 200x200x20", mode="equilibre", R=90, X=75, dx=5, Y=60, dy=5,
                                                                   a=120, n=4, d=20, yc=20, uV=10, aile_horizontale="B")),
              ("A équilibre, pivot y_c = 20, u_V = 0 (4 sous le pivot)", _co(profil="L 150x150x18", mode="equilibre", R=90, X=60, dx=5, Y=100,
                                                                              dy=10, a=200, n=2, d=10, yc=20, uV=0, support="poutre"))]
_rnd = random.Random(20261213)
CAS_CO = [(n, DV_CO.resultat(M_CO.verifier(c))) for n, c in CHEMINS_CO]
while len(CAS_CO) < len(CHEMINS_CO) + 120:
    c = _co(profil=_rnd.choice(["L 120x120x15", "L 150x100x12", "L 100x100x10", "L 80x80x8", "L 200x200x20"]),
            configuration=_rnd.choice("AB"), mode=_rnd.choice(["historique", "equilibre"]), etat_limite=_rnd.choice(["ELS", "ELU"]),
            R=_rnd.choice([10, 25, 35, 60]), dx=_rnd.choice([0, 5, 10]), dy=_rnd.choice([0, 5, 10]), a=_rnd.choice([None, 80, 120]),
            n=_rnd.choice([1, 2, 3, 4]), X=_rnd.choice([60, 75, 90]),
            # (NA5 4/4, relecture : sans eux, le pivot et la position de l'ancrage ne variaient jamais)
            Y=_rnd.choice([45, 60, 85, 100]), yc=_rnd.choice([0, 0, 5, 20]), uV=_rnd.choice([None, None, 0, 10]))
    try:
        CAS_CO.append((f"tirage {len(CAS_CO)}", DV_CO.resultat(M_CO.verifier(c))))
    except ValueError:                                  # hors domaine : le moteur refuse, rien à imprimer
        continue
print(f"\n=== cornières d'appui : {len(CAS_CO)} cas ===")
TOUS["cornières d'appui"] = CAS_CO
BILAN["cornières d'appui"] = EV.verifier_developpements("cornières d'appui", DV_CO.developpement, CAS_CO, chk, (), ECHANTILLON)
EV.verifier_limites("cornières d'appui", DV_CO.limites, CAS_CO, chk)
jamais = sorted({"S1", "S2", "S3", "S4", "max_h", "max_v", "nette"} - {c.key for _n, R in CAS_CO for c in R.checks if c.active})
chk("cornières d'appui : chaque vérification du moteur est développée au moins une fois (7)", not jamais, str(jamais))
faux_co, n_co = [], 0
for nc, R in CAS_CO:
    for s_ in DV_CO.lignes_largeur(R) + DV_CO.lignes_ancrages(R):
        if not isinstance(s_, D.Sub) or not s_.template:
            continue
        g_, m_, r_ = D.colonnes(s_)
        e_ = EV.Expression(m_)
        n_co += 1
        if abs(e_.valeur() - s_.res) > EV.tolerance(s_, e_):
            faux_co.append(f"{nc} : {g_} {m_} {r_}")
        else:
            ECHANTILLON.append(("cornières d'appui", nc, "sans verdict", s_, e_, EV.tolerance(s_, e_)))
chk(f"cornières d'appui : chaque valeur remplacée des chapitres sans verdict (largeur efficace, efforts par ancrage, compression "
    f"du mur, bords de la poutre), évaluée, redonne le résultat du moteur ({n_co} substitutions)", not faux_co and n_co > 1000,
    faux_co[:4])
gab = {f["cle"] for _n, R in CAS_CO for b in R.res["calcul"] for f in b["formules"]} - {"taux", "sigma_adm", "tau_adm",
                                                                                      "sigma_lim_ELU", "tau_lim_ELU"}
chk("cornières d'appui : chaque gabarit de formule du moteur (formules.GABARITS, hors les limites du chapitre 1 et les taux) est "
    "imprimé par au moins un cas", gab == set(FO_CO.GABARITS) - {"taux", "sigma_adm", "tau_adm", "sigma_lim_ELU", "tau_lim_ELU"},
    sorted(set(FO_CO.GABARITS) - gab))
negatifs = [nc for nc, R in CAS_CO for c in R.checks for s_ in D.substitutions(DV_CO.developpement(R, c))
            if s_.template and re.search(r"[+−] −\d", D.colonnes(s_)[1])]
chk("cornières d'appui : un terme négatif s'écrit par le signe de son opération (« 75 − 10 », jamais « 75 + −10 »)",
    not negatifs, negatifs[:3])

# --- (NA5, 13/12/2026) les TABLEAUX DES SECTIONS des cornières : chaque case se refait à la calculette depuis la formule
# de son en-tête et les valeurs de sa ligne (ou celles imprimées autour du tableau : données, chaîne commune, limites) ;
# les tableaux sont lus dans la Page que la note dessine (``note_a3_textes.page``), les substitutions derrière chaque case
# dans le côté moteur (``developpement_sections.ailes``) ; chaque case qui est une grandeur du moteur la porte
from acier.corniere import developpement_sections as DS_CO, note_a3_textes as TX_CO  # noqa: E402
from acier.note_a3.page import Ligne as LigneP, TableauCalcul  # noqa: E402

GRANDEURS_CO = {"s": "s", "t": "t", "b": "largeur", "W": "W", "A": "A", "M": "M", "σ": "sigma", "τ": "tau", "σéq": "sigma_eq",
                "η": "taux"}


def _texte_ligne(L):
    """Ce qu'un lecteur lit d'une ligne imprimée : « symbole = résultat unité » d'une ligne de calcul, le texte sinon."""
    if L.pleine or L.note or not L.resultat:
        return L.gauche
    return f"{L.gauche.split(' = ')[0]} = {L.resultat.lstrip('= ')} {L.unite}".strip()


def tableaux_co(nc, R, sans=False):
    """Les tableaux imprimés des sections d'un cas : [(étiquette, en-têtes, lignes, autour)] et le moteur de chaque case."""
    page = TX_CO.page(R.res, {"sans_taux": sans} if sans else {})
    blocs = {b.cle: b for g in page.groupes for b in g.blocs}
    lim = [L.sub for L in DV_CO.limites(R)]
    autour_lim = {L.nom: D.colonnes(L)[2].lstrip("= ").split(" ")[0] for L in lim}
    autour_lim["σadm"] = autour_lim.get("σadm", autour_lim.get("fy/γM0"))
    autour_lim["(fy/γM0)"] = autour_lim.get("fy/γM0")
    out, moteur = [], {}
    for a in DS_CO.ailes(R):
        b = blocs[a.cle]
        textes, k = [], 0
        for x in b.lignes:
            if isinstance(x, TableauCalcul):
                g = a.groupes[k]
                k += 1
                tag = f"{nc} · {a.cle} · {k}"
                autour = dict(autour_lim, **EV.valeurs_imprimees(textes))
                entetes = [(c.symbole, c.formule) for c in x.colonnes] + ([("η", x.taux.partition(" = ")[2])] if x.taux else [])
                lignes = []
                for rg, ln in zip(x.rangees, g.lignes):
                    cases = dict(zip([c.symbole for c in x.colonnes], rg.cellules))
                    subs = {c.symbole: ln.cellules[c.symbole] for c in x.colonnes}
                    if x.taux:
                        cases["η"], subs["η"] = rg.taux, ln.fin.eta
                    lignes.append((rg.etiquette, cases, subs))
                    moteur[(tag, rg.etiquette)] = ln.v
                out.append((tag, entetes, lignes, autour))
            elif isinstance(x, LigneP):
                textes.append(_texte_ligne(x))
    return out, moteur


def moteur_co(moteurs):
    def f(tag, etiq, sym):
        v = moteurs.get((tag, etiq))
        return None if v is None or sym not in GRANDEURS_CO else v[GRANDEURS_CO[sym]]
    return f


TABLEAUX_CO, MOTEURS_CO = [], {}
for nc, R in CAS_CO:
    for sans in (False, True):
        t_, m_ = tableaux_co(nc + (" · sans taux" if sans else ""), R, sans)
        TABLEAUX_CO += t_
        MOTEURS_CO.update(m_)
n_cases = EV.verifier_tableaux("cornières d'appui · tableaux des sections", TABLEAUX_CO, chk, moteur_co(MOTEURS_CO), ECHANTILLON)
print(f"--   {len(TABLEAUX_CO)} tableaux, {n_cases} cases prouvées")
chk("cornières d'appui · tableaux : chaque vérification active est une ligne d'un tableau, une seule fois",
    all(sorted(k_[1] for k_ in MOTEURS_CO if k_[0].startswith(nc + " · aile")) == sorted(
        DS_CO.ETIQUETTES[c.key] for c in R.checks if c.active) for nc, R in CAS_CO), "")


def rouge(mutant):
    """La preuve des tableaux voit-elle ``mutant`` (une liste de tableaux faussée) ? (ses contrôles rougissent)"""
    vus = []
    EV.verifier_tableaux("mutation", mutant, lambda n_, c_, i_="": vus.append(c_), moteur_co(MOTEURS_CO))
    return not all(vus)


t0_ = TABLEAUX_CO[0]
ent_faux = [(s_, f_.replace("b·t²/6", "b·t²/4")) for s_, f_ in t0_[1]]
lig_faux = [(e_, dict(c_, σ="1" + c_["σ"][1:] if c_["σ"][0] != "1" else "2" + c_["σ"][1:]), s_) for e_, c_, s_ in t0_[2]]
aut_faux = dict(t0_[3], R="53")
chk("cornières d'appui · tableaux, cassés exprès : un en-tête faux (W = b·t²/4), une case faussée de son premier chiffre, une "
    "donnée faussée (R = 53) — chacun rougit", rouge([(t0_[0], ent_faux, t0_[2], t0_[3])]) and rouge([(t0_[0], t0_[1], lig_faux,
                                                                                                        t0_[3])])
    and rouge([(t0_[0], t0_[1], t0_[2], aut_faux)]))

# (NA5 4/4, relecture) Le regroupement d'avant — les seules coupes CONSÉCUTIVES de même signature dans un tableau, une
# ligne de chaîne « déjà écrite dans ce chapitre » jamais réécrite, même redéfinie par un tableau intermédiaire — laissait
# le troisième tableau de l'aile verticale (◉, la combinaison de 3) sous les Y′ et H du deuxième (4, une autre
# combinaison) : la preuve le voit sur les cas du pivot
vrais_co = DS_CO.regrouper, DS_CO.ecrite


def _consecutives(lignes):
    groupes = []
    for ln in lignes:
        if groupes and groupes[-1].lignes[0].signature() == ln.signature():
            groupes[-1].lignes.append(ln)
        else:
            groupes.append(DS_CO.Groupe([ln]))
    return groupes


_ecrites_co = {}


def _deja_ecrite(courant, s):
    """La règle d'avant : une ligne écrite UNE FOIS dans le chapitre ne se réécrit plus, même redéfinie depuis."""
    vus_ = _ecrites_co.setdefault(id(courant), set())
    vus_.update(courant.values())
    return FO_CO.cle_identique(s) in vus_


DS_CO.regrouper = _consecutives
DS_CO.ecrite = _deja_ecrite
try:
    mutant_co = [x for nc, R in CAS_CO if "pivot y_c = 20" in nc for x in tableaux_co(nc, R)[0]]
finally:
    DS_CO.regrouper, DS_CO.ecrite = vrais_co
chk("cornières d'appui · tableaux, cassés exprès : le regroupement d'avant (coupes consécutives, chaîne « déjà écrite » "
    "jamais réécrite) — le tableau de ◉ lit les Y′ et H d'une autre combinaison, la preuve rougit",
    len(mutant_co) > len([x for nc, R in CAS_CO if "pivot y_c = 20" in nc for x in tableaux_co(nc, R)[0]]) and rouge(mutant_co))

# --- le CHOIX DE PROFILÉ (NA4 3/7) : le développement que le côté moteur des barres écrit pour la note A3
# (acier/barre/developpement.py), sur les formules que l'écran écrit (profil_resultat.formules_de) — le défaut, chaque
# option d'impression, les efforts imposés, les tubes, les continues, la console comprimée, l'âme (un raidisseur, une
# charge au droit d'un appui, une âme élancée), une nuance hors domaine, les barres R2 et PRS-C du lot C, et des tirages
# à graine fixe (profilé, portée, modèle, charges, maintiens, nuance, option)
from api_web import profil as P_PR, note_profil_page as PG_PR  # noqa: E402
from acier.barre import developpement as DV_PR, formules as FO_PR  # noqa: E402


def _pr(*saisies, impression="deux"):
    e_ = P_PR.etat_de([P_PR.barre_neuve()], impression=impression)
    for chemin_, valeur_ in saisies:
        if chemin_ == "profil":
            P_PR.choisir_section(e_, "profil", valeur_)
        else:
            assert P_PR.modifier(e_, chemin_.split("/"), valeur_) is None, (chemin_, valeur_)
    return e_


def _q_pr(v, a, b):
    return {"type": "q", "v": v, "a": a, "b": b, "niveau": None}


def _P_pr(v, a, ss=None):
    return {"type": "P", "v": v, "a": a, "ss": ss, "niveau": None}


def _r2():
    b = P_PR.barre_neuve("R2")
    b.update(poids_propre=False, maintiens=[], appuis={"mode": "poses", "ss": 100.0, "c": 0.0, "detail": None})
    b["cas"] = [dict(b["cas"][0], nom="G", charges=[_q_pr(2.42, 0.0, 6.0), _P_pr(10.0, 3.0, 100.0)]),
                dict(b["cas"][1], nom="Q", charges=[_P_pr(15.0, 3.0, 100.0)])]
    return P_PR.etat_de([b])


def _prsc():
    b = P_PR.barre_neuve("PRS-C")
    b.update(profil="PRS", prs={"b1": 300.0, "t1": 30.0, "hw": 1420.0, "tw": 25.0, "b2": 500.0, "t2": 50.0, "a": None, "bords": "oxycoupes",
                                "nom": None}, nuance="S235", travees=[28.0], poids_propre=True, niveau="haut",
             maintiens=[{"x": 28.0 * i / 9, "genre": "haut", "neglige": False} for i in range(1, 9)])
    b["cas"] = [dict(b["cas"][0], nom="E", nature="execution", psi0=1.0, charges=[_q_pr(23.2, 0.0, 28.0), _q_pr(2.25, 12.5, 15.5)])]
    return P_PR.etat_de([b])


EFF_PR = (("mode", "efforts"), ("efforts/elu/N", "400"), ("efforts/elu/My", "45"), ("efforts/elu/Vz", "30"), ("efforts/service/N", "290"),
          ("efforts/service/My", "32"), ("efforts/service/Vz", "21"))
CHEMINS_PR = [
    ("défaut", _pr()), ("ELS seule", _pr(impression="historique")), ("Eurocode 3 seul, une charge ponctuelle", _pr(("cas/1/charges/+", "P"), impression="ec3")),
    ("poteau en efforts imposés", _pr(("profil", "HEB 200"), *EFF_PR)), ("γM0 ≠ γM1", _pr(("profil", "HEB 200"), *EFF_PR, ("parametres/gamma_M0", "1.05"))),
    ("tube rectangulaire", _pr(("profil", "RHS 300x100x8"), *EFF_PR)), ("tube rond", _pr(("profil", "CHS 219.1x6.3"), *EFF_PR)),
    ("continue", _pr(("modele", "continue"), ("travees/+", 1))), ("sans effort", _pr(("mode", "efforts"))),
    ("console comprimée", _pr(("modele", "console"), ("travees/0", "3"), ("maintiens/0/-", "1"), ("cas/0/N", "50"))),
    ("poutre de reprise (raidisseur)", _pr(("profil", "HEB 300"), ("travees/0", "4"), ("appuis/ss", "200"), ("appuis/c", "0"), ("cas/0/charges/0/type", "P"),
                                          ("cas/0/charges/0/v", "300"), ("cas/1/charges/0/type", "P"), ("cas/1/charges/0/v", "180"),
                                          ("cas/0/charges/0/ss", "0"), ("cas/1/charges/0/ss", "0"), ("maintiens/0/x", "2"))),
    ("charge au droit d'un appui", _pr(("profil", "HEA 200"), ("modele", "continue"), ("travees/0", "5"), ("travees/1", "5"), ("appuis/ss", "80"),
                                       ("appuis/c", "20"), ("cas/0/charges/+", "P"), ("cas/0/charges/1/a", "5"), ("cas/0/charges/1/v", "20"),
                                       ("cas/0/charges/1/ss", "100"))),
    ("âme élancée", _pr(("profil", "IPE 750x134"), ("nuance", "S355"), ("travees/0", "8"), ("cas/0/charges/0/v", "60"))),
    ("S460, hors domaine de la méthode ELS", _pr(("nuance", "S460"))), ("R2", _r2()), ("PRS-C", _prsc())]
PROFILS_PR = ["IPE 200", "IPE 300", "IPE 400", "IPE 600", "HEA 200", "HEB 240", "HEM 200", "RHS 200x100x8", "SHS 150x150x8",
              "CHS 168.3x6.3"]


def _resultats_pr(e_):
    e_ = P_PR.normaliser(copy.deepcopy(e_))
    return [PG_PR.resultat_note(el, P_PR.calculer(el), e_["impression"]) for el in e_["elements"]]


_rnd_pr = random.Random(20261213)
CAS_PR = [(f"{n} · {i}", R) for n, e_ in CHEMINS_PR for i, R in enumerate(_resultats_pr(e_))]
while len(CAS_PR) < len(CHEMINS_PR) + 60:
    saisies = [("profil", _rnd_pr.choice(PROFILS_PR)), ("nuance", _rnd_pr.choice(["S235", "S275", "S355"])),
               ("travees/0", str(_rnd_pr.choice([3, 4.5, 6, 8, 10]))), ("cas/0/charges/0/v", str(_rnd_pr.choice([2, 5, 12, 25]))),
               ("cas/1/charges/0/v", str(_rnd_pr.choice([0, 5, 15])))]
    if _rnd_pr.random() < 0.3:
        saisies.append(("maintiens/0/-", "1"))
    if _rnd_pr.random() < 0.3:
        saisies += [("modele", "continue"), ("travees/+", 1)]
    elif _rnd_pr.random() < 0.2:
        saisies.append(("modele", _rnd_pr.choice(["bi_enc", "enc_app"])))
    if _rnd_pr.random() < 0.3:
        saisies.append(("cas/0/N", str(_rnd_pr.choice([20, 80, 200]))))
    if _rnd_pr.random() < 0.25:
        saisies = saisies[:1] + [("mode", "efforts"), ("efforts/elu/N", str(_rnd_pr.choice([0, 150, 500]))),
                                 ("efforts/elu/My", str(_rnd_pr.choice([10, 40, 90]))), ("efforts/elu/Vz", "30"),
                                 ("efforts/service/N", "100"), ("efforts/service/My", "25"), ("efforts/service/Vz", "20")]
    try:
        e_ = _pr(*saisies, impression=_rnd_pr.choice(["deux", "deux", "historique", "ec3"]))
        CAS_PR += [(f"tirage {len(CAS_PR)}", R) for R in _resultats_pr(e_)]
    except (AssertionError, ValueError, KeyError, TypeError):      # une saisie refusée, une barre refusée : un autre tirage
        continue
print(f"\n=== choix de profilé : {len(CAS_PR)} cas ===")
TOUS["choix de profilé"] = CAS_PR
BILAN["choix de profilé"] = EV.verifier_developpements("choix de profilé", DV_PR.developpement, CAS_PR, chk, (), ECHANTILLON)
EV.verifier_limites("choix de profilé", DV_PR.limites, CAS_PR, chk)
genres_pr = {re.sub(r"^A-L\d\d-", "A-", c.key) for _n, R in CAS_PR for c in R.checks if c.active}
ATTENDUS_PR = {"H-DEV", "H-EQ", "H-N-y", "H-N-z", "H-SIGMA", "E-My", "E-Vz", "E-Mb", "E-N", "E-NM", "E-Nb-y", "E-Nb-z", "E-661", "E-662",
               "A-EL", "A-F", "A-FM", "A-R", "A-Rb"}
chk(f"choix de profilé : chaque genre de vérification des chemins nommés est développé ({len(genres_pr)} genres)",
    ATTENDUS_PR <= genres_pr, sorted(ATTENDUS_PR - genres_pr))
gab_pr = {f["gabarit"] for _n, R in CAS_PR for c in R.checks if c.active for f in c.blocs}
facteurs = sorted({m_ for g_ in gab_pr & set(FO_PR.GABARITS) for m_ in re.findall(r"1e\d", FO_PR.GABARITS[g_][1])})
chk(f"choix de profilé : {len(gab_pr)} gabarits du moteur imprimés et prouvés, dont des facteurs d'unités {', '.join(facteurs)} "
    "(le kit les écrit 10, 10², 10³, 10⁴, 10⁵, 10⁶, 10⁸)", len(gab_pr) >= 80 and {"1e1", "1e2", "1e3", "1e4", "1e5"} <= set(facteurs),
    (len(gab_pr), facteurs))
interactions = [(nc, c.key) for nc, R in CAS_PR for c in R.checks if c.active and DV_PR.interaction(c)
                and not any(isinstance(x, D.Sub) and x.nom == DV_PR.SOMME for x in DV_PR.developpement(R, c).lignes)
                and not any(isinstance(x, D.Texte) and DV_PR.SOMME + " = " in x.texte for x in DV_PR.developpement(R, c).lignes)]
chk("choix de profilé : une interaction sans unité (≤ 1) écrit sa somme Σ, puis η (la somme, en pourcentage)", not interactions, interactions[:3])

# --- les SOUDURES (NA4 4/7) : le développement que le moteur des soudures écrit pour la note A3 (acier/soudures/developpement
# .py) — le C du bureau et ses variantes de l'écran (les exemples publiés : deux plats, le montant CHS, la règle du bureau, la
# méthode simplifiée), les gabarits C1 à C8, des chemins nommés qui ouvrent chaque écriture (joint long βLw < 1, torseur saisi
# en G, groupe en ligne, hors-plan, arcs, pleine pénétration, plafond de σ⊥ en convention interne, σ⊥ comprimé) et des
# tirages à graine fixe par les chemins de l'écran
from acier.soudures import developpement as DV_SO, etat as ET_SO  # noqa: E402
from api_web import commun as C_SO, soudures as S_SO  # noqa: E402


def _so_ecran(*saisies, base=None):
    e_ = base() if base else S_SO.etat_bureau()
    for ch_, v_ in saisies:
        m_ = S_SO.modifier(e_, ch_.split("/"), v_)
        assert not m_ or isinstance(m_, C_SO.Info), (ch_, v_, m_)
    return ET_SO.cas_actif(e_)


def _so_gabarit(cfg, params=None, efforts=None, methode=None):
    c_ = ET_SO.nouveau_cas(cfg)
    c_["params"].update(params or {})
    c_["efforts"].update(efforts or {})
    c_["methode"].update(methode or {})
    return c_


def _so(nc, cas_):
    return nc, DV_SO.resultat(cas_, ET_SO.verifier(copy.deepcopy(cas_)))


CAS_SO = [_so(n_, c_) for n_, c_ in (
    ("C du bureau", _so_ecran()), ("deux plats symétriques", _so_ecran(("deux_plats/mode", "symetrie"), ("efforts/Vy", "-65"))),
    ("montant CHS", _so_ecran(base=S_SO.etat_montant)), ("règle du bureau", _so_ecran(("methode/mode", "els"))),
    ("méthode simplifiée", _so_ecran(("methode/ec", "simplifiee"))), ("une passe", _so_ecran(("passes", "continue"))),
    ("montant incliné 30°", _so_ecran(("pose", "incline"), ("pose/angle", "30"), base=S_SO.etat_montant)),
    ("joint long (βLw = 0,8)", _so_gabarit("C1", {"L_rec": 1200.0, "a": 4.0, "frontaux": 0}, {"N": 600})),
    ("torseur saisi en G", _so_gabarit("C6", {"efforts_en": "G"}, {"N": 30, "Vz": 10, "T": 1})),
    ("groupe en ligne", _so_gabarit("C8", {"elements": _so_gabarit("C8")["params"]["elements"][:1]}, {"Vy": -20, "Mx": 3, "My": 0})),
    ("cercle et segment", _so_gabarit("C8", {"elements": [{"type": "arc", "xc": 0, "yc": 0, "r": 60, "ang1": 0, "ang2": 360, "a": 4, "cote": 1,
                                                           "troncons": {"n": 3, "l": 50}},
                                                          {"type": "segment", "x1": -120, "y1": -80, "x2": 120, "y2": -80, "a": 5, "cote": 1}]},
                                    {"N": 20, "Vx": 10, "Vy": -30, "Mx": 2, "Mz": 1})),
    ("profilé, six efforts", _so_gabarit("C5", {"profil": "HEA 200"}, {"N": -40, "Vz": 60, "Vy": 10, "My": -25, "Mz": 3, "T": 2})),
    ("pleine pénétration", _so_gabarit("C7", {"penetration": "partielle", "p": 6})),
    ("pleine pénétration, service", _so_gabarit("C7", None, None, {"mode": "els"})),
    ("plafond de σ⊥ en compression (convention interne)", _so_gabarit("C3", None, {"V": 60}, {"plafond_compression": True})),
    ("C3 ELS", _so_gabarit("C3", None, {"V": 40}, {"mode": "els"}))) + tuple((f"gabarit {g_}", _so_gabarit(g_)) for g_ in
                                                                              ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"))]
_rnd_so = random.Random(20261213)
_k_so = 0
while _k_so < 60:
    e_ = S_SO.nouvel_etat()
    pre_ = _rnd_so.choice(["c_gauche", "c_droit", "ligne", "paralleles", "rectangle", "cercle"])
    s_ = [("prereglage", pre_), ("a", str(_rnd_so.choice([3, 4, 5, 6, 8, 10, 12])))]
    if pre_ == "cercle":
        s_ += [("profil", _rnd_so.choice(["CHS 88.9x4", "CHS 114.3x5", "CHS 168.3x6.3"])), ("efforts/FX", str(_rnd_so.choice([-3, 1, 2.5, 8]))),
               ("position/z", str(_rnd_so.choice([200, 500, 1000])))]
    else:
        s_ += [("efforts/Vy", str(_rnd_so.choice([-80, -32.5, -10, 5, 40]))), ("position/e", str(_rnd_so.choice([0, 50, 120, 260])))]
        if _rnd_so.random() < 0.4:
            s_.append(("efforts/Vx", str(_rnd_so.choice([-20, 10, 30]))))
        if _rnd_so.random() < 0.3:
            s_.append(("efforts/N", str(_rnd_so.choice([-15, 10, 25]))))
    if _rnd_so.random() < 0.25:
        s_.append(("methode/ec", "simplifiee"))
    if _rnd_so.random() < 0.2:
        s_.append(("methode/mode", "els"))
    try:
        for ch_, v_ in s_:
            m_ = S_SO.modifier(e_, ch_.split("/"), v_)
            if m_ and not isinstance(m_, C_SO.Info):
                raise ValueError(m_)
    except ValueError:
        continue
    CAS_SO.append(_so(f"tirage {_k_so}", ET_SO.cas_actif(e_)))
    _k_so += 1
print(f"\n=== soudures : {len(CAS_SO)} cas ===")
TOUS["soudures"] = CAS_SO
# (lot DH, étape 3, P7) les cas et les tirages des soudures sont le CORPUS de leurs notes : chaque message et contrôle du moteur y
# est à la française dès le moteur (le contrôle de tests/test_soudures_francais.py, ``anglais`` : texte_fr n'y change rien)
import test_soudures_francais as TSF_  # noqa: E402
_au_point_so = TSF_.anglais([R_.res for _n, R_ in CAS_SO])
chk(f"soudures : chaque message et contrôle du moteur des {len(CAS_SO)} cas est à la française dès le moteur", not _au_point_so,
    _au_point_so[:3])
_n_ech = len(ECHANTILLON)
BILAN["soudures"] = EV.verifier_developpements("soudures", DV_SO.developpement, CAS_SO, chk, (), ECHANTILLON)
# (un taux sous 1 % — la contrainte σ⊥ presque nulle d'un tirage, « 0,6533/259,2 = 0,3 % » — ne montre pas, à une décimale, une
#  limite faussée d'un chiffre ; un résultat NUL de symétrie — Ixy d'un groupe symétrique, une somme de termes qui s'annulent —
#  ne se distingue pas, à l'arrondi de ses termes, d'un premier chiffre faussé : prouvés, ils ne font pas partie de
#  l'échantillon des mutations)
_hors = [x for x in ECHANTILLON[_n_ech:] if (x[3].nd == -1 and abs(x[3].res) < 0.01) or x[3].res == 0]
ECHANTILLON[_n_ech:] = [x for x in ECHANTILLON[_n_ech:] if not ((x[3].nd == -1 and abs(x[3].res) < 0.01) or x[3].res == 0)]
print(f"     soudures : {len(_hors)} taux sous 1 % ou résultats nuls prouvés, hors de l'échantillon des mutations")
EV.verifier_limites("soudures", DV_SO.limites, CAS_SO, chk)
LIGNES_SO = (DV_SO.lignes_groupe, DV_SO.lignes_transport, DV_SO.lignes_flux, DV_SO.lignes_gorge)     # (les chapitres sans verdict)
cles_so = {c.key for _n, R in CAS_SO for c in R.checks}
chk("soudures : chaque vérification est développée au moins une fois (comparaison, σ⊥, simplifiée, bureau, pièce)",
    cles_so == {"comparaison", "normale", "simplifiee", "els", "piece"}, sorted(cles_so))
chemins_so = {s_.nom.split(",")[0] if f_ is not DV_SO.lignes_groupe else s_.nom for _n, R in CAS_SO if R.checks
              for f_ in LIGNES_SO for s_ in f_(R) if isinstance(s_, D.Sub) and s_.template}
attendus_so = {"A", "xG", "yG", "Ix", "Iy", "Ixy", "J", "X", "Y", "b", "c", "k", "|q|", "|f|", "σ⊥", "τ⊥", "τ∥", "σ"}
chk("soudures : chaque écriture est imprimée par au moins un cas — A, G, Ix, Iy, Ixy, J ; X, Y ; b et c du hors-plan (et k d'un "
    "groupe en ligne) ; |q|, |f| d'un joint long ; σ⊥ (σ de la pièce), τ⊥, τ∥", attendus_so <= chemins_so, sorted(attendus_so - chemins_so))
negatifs_so = [nc for nc, R in CAS_SO for c in R.checks for s_ in D.substitutions(DV_SO.developpement(R, c))
               if s_.template and re.search(r"[+−] −\d|× −\d", D.colonnes(s_)[1])]
chk("soudures : un terme négatif s'écrit par le signe de son opération (« 0 − 293,4 », jamais « 0 + −293,4 »), un facteur négatif "
    "entre parenthèses (« 90 × (−90) »)", not negatifs_so, negatifs_so[:3])

print("\n=== 7. Chaque calcul a sa ligne, imprimée avant lui ===")
import importlib  # noqa: E402
from dataclasses import replace as remplacer  # noqa: E402
from acier.assemblages.pied_poteau.platine_beton import developpement_appui as AP_PB  # noqa: E402
from acier.barre import developpement_efforts as DE_PR, developpement_grandeurs as DG_PR  # noqa: E402
from acier.note_a3 import composer as CO  # noqa: E402
from acier.soudures import note_a3_textes as TX_SO  # noqa: E402


def chapitres_as(DV, R):
    """Une note d'assemblage : (ses premiers chapitres, ses groupes dans l'ordre d'impression, ses développements, ses informations)."""
    m = importlib.import_module(DV.__name__.replace(".manuel", "").rsplit(".", 1)[0] + ".note_a3")
    T = m.type_de(R) if hasattr(m, "type_de") else m.TYPE
    devs = {c.key: TX_A.developpement(T, R, c) for c in R.checks if c.active}
    avant = [L.sub for L in DV.limites(R)] + (TX_A.geometrie(T, R, devs.values()) if R.dist else [])
    avant += AP_PB.lignes(R) if ".platine_beton" in DV.__name__ else getattr(DV, "partage", lambda R: [])(R)
    return avant, TX_A.composition(T, R)[1], devs, [x for i in getattr(DV, "informations", lambda R: [])(R) for x in (i[3], *i[4])]


NOMS_EFFORTS = {"Réaction": "R", "Moment": "M", "Effort t": "V", "Force": "F", "Effort n": "N", "Flèche": "f", "E·I": "E·I"}


def chapitres_pr(R):
    """La note d'une barre, de même : chaque effort sous les noms que lui donnent la suite de son calcul (« R », « RA ») et les
    vérifications (« My,Ed »), la classe paroi par paroi, le contrôle élastique cité en fin de note."""
    efforts, ecrits, st = DE_PR.efforts(R, (R.r.get("statique") or {}).get("fleche"))
    zeros = DE_PR.nuls(R, st) if st else ""
    avant = []
    for e in efforts:
        for cas_, s_ in e.lignes:
            n_ = next(v for k, v in NOMS_EFFORTS.items() if (cas_ if cas_.startswith("E·I") else e.titre).startswith(k))
            avant += [remplacer(s_, nom=n_), *((n, s_.res) for n in e.formule.split(" = ")[:-1])]
    avant += [(s_, v) for _k, s_, v in ecrits] + [(n, 0) for nom, _r, noms in DE_PR.NULS if f"{nom} = 0" in zeros for n in noms]
    avant += [L.sub for L in DV_PR.limites(R)]
    avant += [DV_PR.sub(f) for _n, _e, fs, ct, lim, _c in DG_PR.classement(R) for f in (*fs, ct, *([lim] if lim else []))]
    ou, fs = DG_PR.elastique(R) or ("", [])
    return (avant, CO.reunir(PG_PR.groupes(R, False)), {c.key: DV_PR.developpement(R, c) for c in R.checks if c.active},
            [ou, *map(DV_PR.sub, fs)])


def chapitres_so(R):
    """La note d'un cas de soudure, de même : le groupe, le transport en G, la force par mm, les contraintes de la gorge."""
    return ([L.sub for L in DV_SO.limites(R)] + [x for f in LIGNES_SO for x in f(R)], TX_SO.groupes(R, False),
            {c.key: DV_SO.developpement(R, c) for c in R.checks}, [])


def imprime(avant, groupes, devs, apres, sens=1):
    """Ce que la note imprime, dans l'ordre : ses premiers chapitres, chaque vérification (son « où », ses lignes, son taux), la fin."""
    verifs = [b for b in CO.ordre(groupes)[::sens] if b.cle in devs]
    return [*avant, *(x for b in verifs for x in (b.ou, *EV.en_ordre(devs[b.cle]))), *apres]


# les données, qui n'ont pas de ligne : ce que l'utilisateur saisit, le catalogue, les tables, les coefficients et les nombres de la norme
POUTRES = ("A ; As ; NEd ; VEd ; b ; d ; d0 ; e1 ; fu ; fub ; fy ; h ; ks ; n1 ; p1 ; r ; tf ; αv ; γM0 ; γM2 ; γM2,net ; γM3 ; μ")
PIEDS = ("As ; Cf,d ; E ; Mx,Ed ; My,Ed ; NEd ; TEd ; Vx,Ed ; Vy,Ed ; a ; b0 ; b1 ; bc ; bp ; d ; fck ; fu ; fub ; fuk ; fy ; fyb ; fyk ; h0 ; "
         "h1 ; hc ; lc ; lp ; t ; tg ; tp ; x ; y ; αcc ; βj ; γM0 ; γM2 ; γc")
DONNEES = {
    "plat d'âme poutre–poutre": POUTRES + " ; "
        "0,8 ; 0,9 ; E ; MEd ; bp ; c ; dc,inf ; dc,sup ; e2,b ; fu,P ; fy,P ; fy,p ; gh ; hp ; n2 ; p2 ; tp ; tw ; twP ; zc ; βw ; γM1",
    "plat d'âme sur poteau": POUTRES + " ; "
        "0,8 ; 0,9 ; E ; MEd ; a ; bp ; c ; cas 1 ; cas 2 ; dc,inf ; dc,sup ; e2,b ; fu,P ; fy,P ; fy,p ; gh ; hP ; hp ; kser ; n2 ; p2 ; rP ; "
        "tf,P ; tp ; tw,P ; twP ; zc ; zp ; βw ; γM1 ; γM3,ser ; γMu",
    "doubles cornières poutre–poutre": POUTRES + " ; "
        "0,8 ; HEd ; MEd ; MEd,parasite ; bA ; bB ; c ; cas 1 ; cas 2 ; dc,inf ; dc,sup ; dm ; dw ; e2,b ; fu,P ; fu,c ; gA ; gh ; hP ; hc ; kser ; "
        "n2 ; p2 ; rc ; tc ; tw ; tw,P ; zc ; Δz ; βw ; γM3,ser ; ℓh",
    "doubles cornières sur poteau": POUTRES + " ; "
        "0,8 ; HEd ; MEd ; MEd,parasite ; bA ; bB ; bP ; c ; cas 1 ; cas 2 ; dc,inf ; dc,sup ; dm ; dw ; e2,b ; fu,P ; fu,c ; fy,P ; gA ; gh ; hP ; "
        "hc ; kser ; n2 ; p2 ; rP ; rc ; tc ; tw ; tw,P ; zc ; βw ; γM3,ser ; γMu ; ℓh",
    "platine d'about poutre–poutre": POUTRES + " ; "
        "0,9 ; a ; bp ; c ; dc,inf ; dc,sup ; dm ; dw ; fu,P ; fy,P ; hP ; hp ; kser ; p3 ; tp ; tw ; tw,P ; zp ; Δz ; βw ; γM3,ser ; γMu",
    "platine d'about sur poteau": POUTRES + " ; "
        "0,9 ; a ; bP ; bp ; c ; dc,inf ; dc,sup ; dm ; dw ; fu,P ; fy,P ; hP ; hp ; kser ; p3 ; rP ; tf,P ; tp ; tw ; tw,P ; βw ; γM3,ser ; γMu",
    "joint par éclisses": POUTRES + " ; "
        "E ; MEd ; bp ; bp,i ; e1,b ; e2 ; e2,b ; fy,nom ; g ; hp ; kELS ; n ; n2 ; ns ; ntrous ; p2 ; rangées du bloc ; tfo ; tp ; tp,i ; tw ; w ; "
        "x ; y ; γM1 ; γM3,ser",
    "pied de poteau (vérification complète)": PIEDS + " ; "
        "Lc ; NRk,s ; VRk,s ; b ; dh ; h ; hef ; tf ; tw ; wx ; wy ; x1 ; x2 ; xmax ; y1 ; y2 ; ymax ; ymin ; βw ; γMc ; η1 ; η2 ; τRk ; τRk,ucr",
    "pied de poteau (calcul manuel)": PIEDS + " ; "
        "L ; b2 ; b3 ; d0 ; h2 ; h3 ; ny ; x3 ; x4 ; xN ; xa ; xc ; y3 ; yN ; ya ; yc",
    "choix de profilé": "14 ; 2·t ; 33 ; 396 ; 42 ; 456 ; 50 ; 72 ; 9 ; A ; Av ; Av,z ; C1 ; C2 ; C3 ; Cd ; Cy ; E ; F ; G ; It ; Iw ; Iy ; Iz ; "
                        "Iω ; L ; LT ; Lcr,y ; Lcr,z ; Ld ; M ; Mcr,0 ; Mcr,c ; My ; My,Ed ; My|max ; Mz ; N ; NEd ; P ; R ; V ; Vz ; Wel,y ; "
                        "Wel,z ; Wpl ; Wpl,y ; Wpl,z ; Wy ; Wz ; a ; b ; b1 ; b2 ; bf ; bs ; c ; cf ; chanfrein ; cw ; d ; f ; fy ; fy,d ; "
                        "fy,f1 ; fy,p ; fy,w ; h ; hw ; iy ; iz ; kz ; kω ; l ; n ; nf ; nw ; q ; r ; s ; ss ; t ; t1 ; t2 ; tc ; tf ; ts ; tt ; "
                        "tw ; u ; x′ ; y ; z ; zg ; zj ; α ; αLT ; β ; γ ; γM0 ; γM1 ; η ; λcr ; λ̄LT,0 ; ψy",
    "soudures": "FX ; FY ; FZ ; Fn ; Fu ; Fx ; Fy ; Fz ; Leff ; Lj ; MX,R ; MY,R ; MZ,R ; Mn,R ; Mu,R ; Mx,R ; My,R ; Mz,R ; X1 ; X2 ; Y1 ; Y2 ; "
                "a ; dx ; dy ; eX ; eY ; eZ ; en ; eu ; ex ; ey ; ez ; fu ; fy ; fz ; g ; k ; n ; nX ; nY ; nZ ; nn ; nu ; nx ; ny ; nz ; tX ; "
                "tY ; tZ ; tn ; tu ; tx ; ty ; tz ; x ; xR − xG ; xm ; y ; yR − yG ; ym ; zR − zG ; βw ; γF ; γM0 ; γM2",
}
# … parmi elles, les efforts d'une barre : saisis s'ils sont imposés ; sinon calculés, chacun à sa ligne, sauf les valeurs par cas d'une barre
# hyperstatique (la légende du chapitre dit l'équation qui les donne)
EFFORTS = {"imposés": "My ; My,Ed ; Mz ; NEd ; P ; Vz", "isostatique": "F ; N ; P", "hyperstatique": "F ; M ; N ; R ; V ; f"}
NOTES_7 = {}
for nom, f_ in [*((n_, lambda R, DV=DV: chapitres_as(DV, R)) for n_, DV, _c in VARIANTES), ("choix de profilé", chapitres_pr),
                ("soudures", chapitres_so)]:
    notes = NOTES_7[nom] = [(nc, f_(R)) for nc, R in TOUS[nom] if R.checks]
    EV.verifier_lignes(nom, [(nc, "sans verdict", s_) for nc, x in notes for s_ in x[0] + x[3]], chk, ECHANTILLON)
    manques = [(nc, *m) for nc, x in notes for m in EV.sans_ligne(imprime(*x))]
    donnees = set(DONNEES[nom].split(" ; "))
    sans = sorted({m[2] for m in manques} ^ donnees)
    chk(f"{nom} : chaque valeur qu'un calcul reprend a sa ligne, imprimée avant lui ({len(notes)} notes) ; seules les données nommées n'en "
        f"ont pas ({len(donnees)})", not sans, [next((m for m in manques if m[2] == n_), (n_, "donnée qu'aucun calcul ne lit")) for n_ in sans][:6])

natures = {n_: set() for n_ in EFFORTS}
for (nc, x), R in zip(NOTES_7["choix de profilé"], [R for _n, R in TOUS["choix de profilé"] if R.checks]):
    st_ = DE_PR.efforts(R)[2]
    natures["imposés" if st_ is None else "isostatique" if st_.isostatique else "hyperstatique"] |= {m[1] for m in EV.sans_ligne(imprime(*x))}
efforts_ = set(" ; ".join(EFFORTS.values()).split(" ; "))
chk("choix de profilé : chaque réaction, moment, effort tranchant et flèche d'une barre isostatique a sa ligne ; un effort nul est dit, avec sa raison",
    {n_: natures[n_] & efforts_ for n_ in EFFORTS} == {n_: set(t.split(" ; ")) for n_, t in EFFORTS.items()},
    {n_: sorted((natures[n_] & efforts_) ^ set(t.split(" ; "))) for n_, t in EFFORTS.items()})
# une ligne oubliée, une vérification imprimée avant celle qu'elle reprend : le contrôle les voit
vues_, envers_ = {}, set()
for nom, notes in NOTES_7.items():
    donnees = set(DONNEES[nom].split(" ; "))
    page = imprime(*notes[0][1])
    vues_[nom] = sum(bool({m[1] for m in EV.sans_ligne(page[:k] + page[k + 1:])} - donnees) for k, s_ in enumerate(page) if isinstance(s_, D.Sub))
    envers_ |= {nom for _nc, x in notes if {m[1] for m in EV.sans_ligne(imprime(*x, sens=-1))} - donnees}
chk("… une seule ligne de calcul retirée d'une note : le contrôle la voit manquer (au moins quinze lignes de chaque note) ; les vérifications "
    "imprimées dans l'ordre inverse : il le voit aussi, sauf aux soudures (aucune n'y reprend une autre)",
    min(vues_.values()) >= 15 and set(NOTES_7) - envers_ == {"soudures"}, (vues_, sorted(set(NOTES_7) - envers_)))

print("\n=== 4. Évaluateur : il lit ce que le lecteur lit ===")
EV.lire(chk)
chk("« π² × 210000 × 8357/6000²/10⁵ » et « 2,5 × 10³/557,1 × 10 » (les facteurs d'unités du choix de profilé, NA4 3/7)",
    abs(EV.Expression("π² × 210000 × 8357/6000²/10⁵").valeur() - math.pi ** 2 * 210000 * 8357 / 6000 ** 2 / 1e5) < 1e-12
    and abs(EV.Expression("2,5 × 10³/557,1 × 10").valeur() - 2.5e3 / 557.1 * 10) < 1e-9)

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
            if not f.endswith(".py") or f.startswith(("developpement", "note_a3")):
                continue
            # la note A3 du choix de profilé (NA4 3/7) : sa page, et ses vues (13/12/2026 : elles écrivent leurs dessins avec
            # la règle des unités du kit, ``acier/note_a3/developpement.unites``)
            # … et le peintre des scènes (01/01/2027) : il ne dessine plus que des notes A3, et y écrit « kNm » par la même règle
            if os.path.join(d, f) in (os.path.join("api_web", "note_profil_page.py"), os.path.join("api_web", "note_profil_vues.py"),
                                      os.path.join("acier", "assemblages", "schemas_peintre.py")):
                continue
            p = os.path.join(d, f)
            with open(p, encoding="utf-8") as fh:
                # un IMPORT d'un développement (« from … import developpement », « import_module(… developpement) ») —
                # pas le mot : le paquet de la note des cornières DÉCLARE ses fichiers (api_web/note_corniere.FICHIERS, NA4)
                if re.search(r"^\s*(from\s+\S+\s+import\s+[^\n]*\bdeveloppement(_briques)?\b|import\s+\S*\bdeveloppement\b"
                             r"|from\s+\S*\bdeveloppement(_briques)?\s+import)|import_module\([^)]*developpement", fh.read(), re.M):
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
