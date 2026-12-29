# -*- coding: utf-8 -*-
"""Barres en acier (« Choix de profilé ») — les corrections de l'AUDIT DU 28/11/2026, une section par constat, chaque
contrôle sur un cas chiffré avec l'ANCIEN et le NOUVEAU résultat dans son intitulé. Chaque contrôle rougit quand on
retire la correction qu'il garde (essai fait à la main sur une copie du fichier, rapport de l'audit).

  BSF-01 (formules de section), F1, F2 — un tronçon « fourche – libre » (un débord, la partie extérieure d'une console
         tenue par un maintien complet) était un MÉCANISME : M_cr au hasard du maillage, ou aucun, lu « empêché » ;
  F3     — la bissection descendait jusqu'à λ = 0 (mille décompositions par moment critique) ;
  BSF-01 (formules de stabilité) — la longueur du flambement par TORSION était toujours u_z·L_z ;
  BSF-02 (section) — l'interaction (7.1) de l'EN 1993-1-5 avec les semelles EFFICACES ;
  BSF-06 (section) — l'aire de cisaillement d'un I soudé saisi ; BSF-09 — la courbe d'un caisson soudé ;
  BSF-03 (section) — la norme produit « M » jusqu'au calcul de la barre ;
  BSF-02, BSF-04, BSF-05, BSF-06 (stabilité) — la source de M_cr dans la note, un seul bloc « M_cr », (E.1) sans termes
         nuls, la décision n° 12 écrite ;
  F4 à F8, F10 à F12, F15 — H-EQ et le bruit de V, N_Ed ≥ N_cr, la traction, L_cr = 0, les bornes des efforts, l'ancienne
         courbe, les majuscules, « > 999 % », les efforts de calcul nuls ;
  BSF-07, BSF-08 — un import, une docstring.

    /usr/bin/python3.12 tests/test_audit_barres.py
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

from acier.barre import comparaison as CP  # noqa: E402
from acier.barre import ec3 as EC  # noqa: E402
from acier.barre import ec3_deversement as DV  # noqa: E402
from acier.barre import ec3_flambement as FL  # noqa: E402
from acier.barre import ec3_section as ES  # noqa: E402
from acier.barre import ecriture as W  # noqa: E402
from acier.barre import entree as EN  # noqa: E402
from acier.barre import formules as FO  # noqa: E402
from acier.barre import mcr as MC  # noqa: E402
from acier.barre import moteur as MO  # noqa: E402
from acier.barre import prs as PR  # noqa: E402
from acier.barre import resultat as RE  # noqa: E402
from acier.barre import section as SE  # noqa: E402
from acier.barre import statique as ST  # noqa: E402
from api_web import profil as P  # noqa: E402
from api_web import routeur as R  # noqa: E402

OK, KO = [], []
E_, G_ = 210000.0, 81000.0
AP = {"mode": "poses", "ss": 100.0, "c": 50.0, "detail": None}       # appuis saisis : l'âme décide, rien n'est bloqué


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not cond else ""))


def proche(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


def barre(**k):
    b = EN.nouvelle_barre("B")
    b.update(k)
    return b


def verif(r, id_, methode="ec3"):
    rr = r["methodes"][methode] if "methodes" in r and methode in r["methodes"] else r
    return next((v for v in rr["verifications"] if v["id"] == id_), None)


def taux(r, id_, methode="ec3"):
    v = verif(r, id_, methode)
    return None if v is None else v["taux"]


def req(**k):
    return json.loads(R.traiter(json.dumps(dict(module="profil", **k))))


def imposes(profil, Ly, Lz, Lc, elu, service, **k):
    return EN.normaliser(barre(profil=profil, mode="efforts", Lc=Lc, flambement={"y": {"L": Ly, "u": 1.0, "courbe": None},
                                                                                "z": {"L": Lz, "u": 1.0, "courbe": None}},
                               efforts={"elu": dict({x: 0.0 for x in EN.EFFORTS}, **elu),
                                        "service": dict({x: 0.0 for x in EN.EFFORTS}, **service)}, **k))


def main() -> int:
    s300 = SE.du_catalogue("IPE 300")
    EIz, EIw, GIt = E_ * s300["Iz"], E_ * s300["Iw"], G_ * s300["It"]

    # ================================================================== BSF-01 (section), F1, F2 : le tronçon fourche – libre
    print("BSF-01 (formules de section), F1, F2 — le M_cr d'un tronçon fourche – libre")
    # IPE 300 de 2 m, q = 4,05 N/mm sur la semelle haute (plan moyen, z = 144,65), 0,571 N/mm au centre, P = 37,5 kN au bout
    # sur la semelle haute ; valeur INDÉPENDANTE (solveur numpy/scipy à éléments d'Hermite du vérificateur, v′ bloqué ou
    # ressort de 10 à 10⁹ N·mm/rad à la fourche) : 107,877 kN·m
    L, z, q, qpp, Pb = 2000.0, 144.65, 4.05, 0.571, 37.5e3
    vus = []
    for n in (16, 31, 32, 33, 34, 48, 64):
        for appuis, Mf, xP in ((("fourche", "libre"), lambda x: -((q + qpp) * (L - x) ** 2 / 2 + Pb * (L - x)), L),
                               (("libre", "fourche"), lambda x: -((q + qpp) * x ** 2 / 2 + Pb * x), 0.0)):
            MC._GARDES.clear()
            r = MC.moment_critique(L, EIz, EIw, GIt, Mf, reparties=[(0.0, L, q, z), (0.0, L, qpp, 0.0)], ponctuelles=[(xP, Pb, z)],
                                   appuis=appuis, elements=n)
            vus.append((n, appuis[0], None if r["M_cr"] is None else round(r["M_cr"] / 1e6, 3)))
    chk("BSF-01 : IPE 300, 2 m, fourche – libre, 16 à 64 éléments, dans les deux sens — avant : 20,2 / 106,5 / 14,4 / 39,8 / None "
        "/ None / 16,7 kN·m (le hasard des arrondis) ; après : 107,877 kN·m partout (le solveur indépendant : 107,877)",
        all(m is not None and proche(m, 107.877, 1e-4) for _, _, m in vus), vus)

    def emb(b):
        MC._GARDES.clear()
        r = MO.verifier(b)
        return r, verif(r, "E-Mb")

    # F1 : IPE 300, débord gauche de 3 m, travée 4 m, P = 20 kN (G) au bout sur la semelle haute, sans poids propre
    cas_f1 = [{"nom": "G", "nature": "permanent", "N": 0.0, "charges": [{"type": "P", "v": 20.0, "a": 0.0, "ss": 100.0}]}]
    r_g, v_g = emb(barre(travees=[4.0], debords=[3.0, 0.0], maintiens=[], poids_propre=False, niveau="haut", appuis=AP, cas=cas_f1))
    cas_d = [{"nom": "G", "nature": "permanent", "N": 0.0, "charges": [{"type": "P", "v": 20.0, "a": 7.0, "ss": 100.0}]}]
    r_d, v_d = emb(barre(travees=[4.0], debords=[0.0, 3.0], maintiens=[], poids_propre=False, niveau="haut", appuis=AP, cas=cas_d))
    r_c, v_c = emb(barre(modele="console", travees=[3.0], maintiens=[], poids_propre=False, niveau="haut", appuis=AP,
                         cas=[{"nom": "G", "nature": "permanent", "N": 0.0, "charges": [{"type": "P", "v": 20.0, "a": 3.0, "ss": 100.0}]}]))
    chk("F1 : débord gauche de 3 m — avant : « Conforme », E-Mb 61,9 % sur la TRAVÉE, le débord « empêché » (M_cr None) ; après : "
        "E-Mb sur [0 ; 3] = 123,1 %, non conforme, au-dessus de la borne de la console encastrée (87,2 %, M_cr 163,7 kN·m)",
        v_g is not None and v_g["troncon"] == [0.0, 3.0] and proche(v_g["taux"], 1.2311, 1e-3) and v_g["taux"] >= v_c["taux"] - 1e-9
        and proche(v_c["taux"], 0.8718, 1e-3) and r_g["methodes"]["ec3"]["statut"] == RE.NOK,
        (v_g and (v_g["taux"], v_g["troncon"]), v_c and v_c["taux"]))
    chk("F1 : le miroir (débord droit) — avant : 61,9 % à gauche, 138,6 % à droite ; après : le même taux à 10⁻⁶ près (123,1 %)",
        v_d is not None and proche(v_d["taux"], v_g["taux"], 1e-6) and v_d["troncon"] == [4.0, 7.0], (v_d and v_d["taux"], v_g and v_g["taux"]))

    # BSF-01, cas (4) : 6 m + débord GAUCHE de 3 m, maintiens complets à 4…8 m, G = 3 kN/m sur 0–9 m, Q = 27 kN en 0
    def cas4(g, d, mts, xQ):
        return barre(travees=[6.0], debords=[g, d], appuis=AP, maintiens=[{"x": x, "genre": "complet"} for x in mts],
                     cas=[{"nom": "G", "nature": "permanent", "N": 0.0, "charges": [{"type": "q", "v": 3.0, "a": 0.0, "b": 9.0}]},
                          {"nom": "Q", "nature": "exploitation_A", "N": 0.0, "charges": [{"type": "P", "v": 27.0, "a": xQ}]}])
    r4, v4 = emb(cas4(3.0, 0.0, (4.0, 5.0, 6.0, 7.0, 8.0), 0.0))
    r4m, v4m = emb(cas4(0.0, 3.0, (1.0, 2.0, 3.0, 4.0, 5.0), 9.0))
    chk("BSF-01 cas (4) : avant : Eurocode 3 « ok », E-Mb 98,6 % sur [3 ; 4], le débord « empêché » sans maintien ; après : « nok », "
        "E-Mb sur [0 ; 3] = 206,9 % (à la main : λ̄_LT 1,2232, χ_LT 0,4657, M_b,Rd 68,77, M_Ed 142,29 kN·m → 2,069) ; miroir égal",
        v4 is not None and v4["troncon"] == [0.0, 3.0] and proche(v4["taux"], 2.069, 1e-3) and r4["methodes"]["ec3"]["statut"] == RE.NOK
        and v4m is not None and proche(v4m["taux"], v4["taux"], 1e-6), (v4 and (v4["taux"], v4["troncon"]), v4m and v4m["taux"]))

    # monotonie : console IPE 300 de 3 m, Q = 20 kN au bout, sans poids propre
    def console(mts):
        return emb(barre(modele="console", travees=[3.0], poids_propre=False, appuis=AP, maintiens=mts,
                         cas=[{"nom": "Q", "nature": "exploitation_A", "N": 0.0, "charges": [{"type": "P", "v": 20.0, "a": 3.0}]}]))[1]
    sans, avec = console([]), console([{"x": 1.5, "genre": "complet"}])
    chk("BSF-01 : un maintien complet ne peut pas aggraver le déversement — console de 3 m : avant 87,2 % sans maintien et 132,3 % "
        "avec un maintien à 1,5 m (M_cr de [1,5 ; 3] : 36,5 au lieu de 102,6 kN·m) ; après 96,9 % puis 63,7 %",
        sans is not None and avec is not None and avec["taux"] <= sans["taux"] and proche(avec["taux"], 0.6372, 2e-3), (sans and sans["taux"], avec and avec["taux"]))

    # F2 : travée 5 m + débord droit d, G = 8 kN/m sur le débord, poids propre, semelle haute, sans maintien ; le taux du débord
    # du solveur de la POUTRE ENTIÈRE (EF indépendant du vérificateur, continuité sur l'appui) : 22,2 / 35,7 / 52,7 % — le tronçon
    # isolé (le modèle écrit du module) est plus prudent, jamais moins
    t_f2 = []
    for d, avant, ef in ((2.0, 1.677, 0.222), (2.5, 0.403, 0.357), (3.0, 2.226, 0.527)):
        _, v = emb(barre(travees=[5.0], debords=[0.0, d], maintiens=[], appuis=AP,
                         cas=[{"nom": "G", "nature": "permanent", "N": 0.0, "charges": [{"type": "q", "v": 8.0, "a": 5.0, "b": 5.0 + d}]}]))
        t_f2.append((d, avant, ef, v and v["taux"]))
    chk("F2 : IPE 300, 5 m + débord de 2 / 2,5 / 3 m — avant : 167,7 / 40,3 / 222,6 % (non monotone) ; après : 25,2 / 40,3 / 59,6 %, "
        "croissant, et au-dessus du taux de la poutre entière (22,2 / 35,7 / 52,7 %)",
        all(t is not None and t >= ef for _, _, ef, t in t_f2) and all(a[3] < b[3] for a, b in zip(t_f2, t_f2[1:]))
        and proche(t_f2[-1][3], 0.5959, 2e-3), t_f2)

    # ================================================================== F3 : la bissection jusqu'à λ = 0
    print("F3 — un multiplicateur franchi dès λ → 0 : le signal « singulier », en quelques décompositions")
    appels = [0]

    def lire_singulier(lam):
        appels[0] += 1
        return 1, -1.0, 0                                    # toujours un pivot négatif : K n'est pas définie positive
    lam = MC._premier(lire_singulier, 1.0)
    chk(f"F3 : K singulière — avant : ~1 075 décompositions et λ = 0 lu « pas de déversement » ; après : {appels[0]} décompositions "
        "et le signal SINGULIER", lam == MC.SINGULIER and appels[0] < 100, (lam, appels[0]))
    orig, compte = MC._decomposition, [0]

    def compter(*a):
        compte[0] += 1
        return orig(*a)
    MC._decomposition = compter
    try:
        MC._GARDES.clear()
        MO.verifier(barre(debords=[1.0, 0.0], maintiens=[]))
    finally:
        MC._decomposition = orig
    # (sans le blocage de v′, le plancher de _premier seul : 280 décompositions ; sans les deux : 7 654)
    chk(f"F3 : barre neuve avec un débord de 1 m, sans maintien — avant : 7 654 décompositions (3 à 5 s) ; après : {compte[0]} (178)",
        compte[0] < 250, compte[0])

    # un tronçon SANS maintien dont aucun moment critique n'est trouvé : jamais « empêché », E-Mb non couvert
    critique = DV._critique
    DV._critique = lambda s, P_, tr, moment=None: {"M_cr": None, "lambda": None, "M_max": 1.0, "noeuds": 2, "singulier": True}
    try:
        r = EC.verifier({"section": s300, "nuance": "S235", "MyEd": 50e6, "axes": {"y": {"L": 6000.0}, "z": {"L": 6000.0}}})
    finally:
        DV._critique = critique
    v = verif(r, "E-Mb")
    chk("BSF-01 / F1 : M_cr introuvable sur un tronçon sans maintien — avant : « Déversement empêché par les maintiens », E-Mb retiré ; "
        "après : E-Mb « non couvert », l'alerte « mcr_introuvable »",
        v is not None and v["statut"] == RE.NON_COUVERT and any(a["code"] == "mcr_introuvable" for a in r["alertes"])
        and not any("empêché par les maintiens" in h for h in r["hypotheses"]), (v, r["hypotheses"]))

    # ================================================================== BSF-01 (stabilité) : la longueur du flambement par torsion
    print("BSF-01 (formules de stabilité) — L_T = la distance entre sections tenues en torsion")
    r = MO.verifier(imposes("IPE A 300", 8.0, 2.0, 8.0, {"N": 849.0}, {"N": 566.0}))
    T = r["methodes"]["ec3"]["grandeurs"]["flambement"]["T"]
    chk("BSF-01 : IPE A 300, L_y 8 m, L_z 2 m, L_c 8 m, N_Ed 849 kN — avant : « ok » (95 %), L_T = 2 m, N_cr,T 4 010 kN, pas d'E-Nb-T ; "
        "après : L_T = 8 m, N_cr,T 852,7 kN, E-Nb-T 150,4 % non conforme (à la main : λ̄_T 1,1324, χ 0,5161, N_b,T,Rd 564,3 kN)",
        T["Lcr"] == 8000.0 and proche(T["N_cr"] / 1e3, 852.7, 1e-3) and proche(taux(r, "E-Nb-T"), 1.504, 1e-3)
        and verif(r, "E-Nb-T")["statut"] == RE.NOK and any("L_T = 8,00 m" in h for h in r["methodes"]["ec3"]["hypotheses"]),
        (T["Lcr"], T["N_cr"], taux(r, "E-Nb-T")))
    r0 = MO.verifier(imposes("IPE A 300", 8.0, 2.0, None, {"N": 849.0}, {"N": 566.0}))
    chk("BSF-01 : L_c vide — L_T reste u_z·L_z = 2 m (avant comme après)",
        r0["methodes"]["ec3"]["grandeurs"]["flambement"]["T"]["Lcr"] == 2000.0, r0["methodes"]["ec3"]["grandeurs"]["flambement"]["T"]["Lcr"])
    rc = MO.verifier(barre(profil="IPE A 300", travees=[8.0], maintiens=[], poids_propre=False, appuis=AP,
                           flambement={"y": {"L": None, "u": 1.0, "courbe": None}, "z": {"L": 2.0, "u": 1.0, "courbe": None}},
                           cas=[{"nom": "G", "nature": "permanent", "N": 430.0, "charges": [{"type": "q", "v": 1.0, "a": 0.0, "b": 8.0}]}]))
    chk("BSF-01 : barre chargée IPE A 300 de 8 m sans maintien, L_z saisi 2 m, N_G 430 kN — avant : pas d'E-Nb-T (L_T = 2 m) ; "
        "après : L_T = le tronçon de 8 m, E-Nb-T 102,9 % non conforme",
        proche(taux(rc, "E-Nb-T"), 1.029, 2e-3) and verif(rc, "E-Nb-T")["statut"] == RE.NOK, taux(rc, "E-Nb-T"))

    # ================================================================== BSF-02 (section) : (7.1) avec les semelles efficaces
    print("BSF-02 (formules de section) — l'interaction (7.1) de l'EN 1993-1-5, semelles EFFICACES")
    prs = PR.section_prs(400, 12, 1200, 8, 400, 12, a=None, nuance="S355", bords="oxycoupes")
    r = ES.verifier({"section": prs, "nuance": "S355", "MyEd": 1950e6, "VzEd": 740e3})
    blocs = {f["cle"]: f["resultat"] for f in r["calcul"]}
    chk("BSF-02 : PRS 400×12 / 1200×8 / 400×12 S355, M 1 950 kN·m, V 740 kN — avant : aucune A-VbM (M_f,Rd brut 2 065 kN·m > M_Ed) ; "
        "après : A-VbM 107,0 % non conforme, M_f,Rd 1 591,4 et M_pl,Rd 2 837,3 kN·m (semelle comprimée ρ = 0,766)",
        verif(r, "A-VbM") is not None and proche(taux(r, "A-VbM"), 1.070, 1e-3) and verif(r, "A-VbM")["statut"] == RE.NOK
        and proche(blocs.get("M_f"), 1591.4, 1e-4) and proche(blocs.get("M_pl"), 2837.3, 1e-4), (taux(r, "A-VbM"), blocs.get("M_f"), blocs.get("M_pl")))
    prs2 = PR.section_prs(500, 10, 1500, 10, 500, 10, a=None, nuance="S235", bords="oxycoupes")
    vbw = verif(ES.verifier({"section": prs2, "nuance": "S235", "MyEd": 1850e6, "VzEd": 100e3}), "A-Vb")["limite"]
    r2 = ES.verifier({"section": prs2, "nuance": "S235", "MyEd": 1850e6, "VzEd": 0.95 * vbw * 1e3})
    chk("BSF-02 : PRS 500×10 / 1500×10 / 500×10 S235, M 1 850 kN·m, V = 0,95·V_bw,Rd — avant : A-VbM 94,3 % ; après : 113,6 %",
        proche(taux(r2, "A-VbM"), 1.136, 1e-3), taux(r2, "A-VbM"))
    b = barre(mode="efforts", prs={"b1": 400, "t1": 12, "hw": 1200, "tw": 8, "b2": 400, "t2": 12, "a": None, "bords": "oxycoupes"}, nuance="S355",
              efforts={"elu": {"N": 0.0, "My": 1950.0, "Mz": 0.0, "Vz": 740.0, "Vy": 0.0}, "service": {"N": 0.0, "My": 1300.0, "Mz": 0.0, "Vz": 500.0, "Vy": 0.0}},
              flambement={"y": {"L": 8.0, "u": 1.0, "courbe": None}, "z": {"L": 2.0, "u": 1.0, "courbe": None}})
    rm = MO.verifier(b)
    chk("BSF-02 : le même PRS par moteur.verifier (efforts imposés, bloc de l'âme) — avant : A-Vb seul ; après : A-VbM 107,0 %",
        proche(taux(rm["ame"], "A-VbM"), 1.070, 1e-3), taux(rm["ame"], "A-VbM"))

    # ================================================================== BSF-06 (section) : A_v,z d'un I soudé
    print("BSF-06 (formules de section) — A_v,z d'un I soudé saisi : η·h_w·t_w seul (6.2.6(3) d))")
    Iy = 2 * (300 * 50 ** 3 / 12 + 300 * 50 * 125.0 ** 2) + 20 * 200 ** 3 / 12
    Iz = 2 * 50 * 300 ** 3 / 12 + 200 * 20 ** 3 / 12
    si = SE.saisie("I", "soude_oxycoupe", h=300.0, b=300.0, tf=50.0, tw=20.0, r=0.0, A=34000.0, Iy=Iy, Iz=Iz, iy=math.sqrt(Iy / 34000.0),
                   iz=math.sqrt(Iz / 34000.0))
    av = ES.aires_cisaillement(si, 1.2)
    rv = ES.verifier({"section": si, "fy": 235.0, "VzEd": 100e3})
    chk("BSF-06 : I soudé 300×300, t_f 50, t_w 20 — avant : A_v,z 5 000 mm² (formule des laminés), V_pl,z,Rd 678,4 kN ; après : "
        "4 800 mm² = 1,2 × 200 × 20, comme le PRS de mêmes plats, V_pl,z,Rd 651,3 kN",
        proche(av["z"], 4800.0, 1e-9) and proche(verif(rv, "E-Vz")["limite"], 4800.0 * 235.0 / math.sqrt(3.0) / 1e3, 1e-9)
        and proche(av["z"], ES.aires_cisaillement(PR.section_prs(300, 50, 200, 20, 300, 50, bords="oxycoupes"), 1.2)["z"], 1e-9),
        (av["z"], verif(rv, "E-Vz")["limite"]))

    # ================================================================== BSF-09 : la courbe d'un caisson soudé
    print("BSF-09 — caisson soudé : la ligne « soudures épaisses » du tableau 6.2")

    def caisson(**k):
        return SE.saisie("tube_carre", "caisson", h=300.0, b=300.0, t=20.0, A=22400.0, Iy=2.9419e8, Iz=2.9419e8, iy=114.6, iz=114.6, **k)
    cs = {k_: (FL.courbes(caisson(**({"a": a} if a is not None else {})), "S355", 345.0)["y"]) for k_, a in (("a12", 12.0), ("a8", 8.0), ("sans", None))}
    mince = FL.courbes(SE.saisie("tube_rect", "caisson", h=300.0, b=200.0, t=8.0, A=7700.0, Iy=9e7, Iz=5e7, iy=108.0, iz=80.0), "S355", 355.0)["y"]
    chk("BSF-09 : caisson 300 × 300 × 20 (b/t = h/t = 15) — avant : courbe b sans condition ; après : a = 12 mm (> 0,5·t) → c, "
        "a = 8 mm → b, gorge non donnée → c (côté sûr) ; un caisson élancé (h/t = 37,5) reste b",
        cs == {"a12": "c", "a8": "b", "sans": "c"} and mince == "b", (cs, mince))
    rk = EC.verifier({"section": caisson(a=12.0), "nuance": "S355", "NEd": 4500e3, "axes": {"y": {"L": 8756.5}, "z": {"L": 8756.5}}})
    chk("BSF-09 : le même caisson, a = 12 mm, N_Ed 4 500 kN, L = 8,7565 m — avant : E-Nb-y 96,1 % « ok » (courbe b) ; après : 106,2 % non conforme",
        proche(taux(rk, "E-Nb-y"), 1.062, 1e-3) and verif(rk, "E-Nb-y")["statut"] == RE.NOK, taux(rk, "E-Nb-y"))

    # ================================================================== BSF-03 (section) : la norme produit « M »
    print("BSF-03 (formules de section) — la norme produit « M » jusqu'au calcul de la barre")
    rh = MO.verifier(barre(profil="HL 920x725", nuance="S420", norme_produit="M"))
    G = rh["methodes"]["ec3"]["grandeurs"]
    chk("BSF-03 : HL 920x725 S420 « M » — avant : f_y 370, f_u 520, tableau 3.4 ANB (S420N) ; après : f_y 380, f_u 480, tableau 3.5 ANB (S420M)",
        (G.get("fy"), G.get("fu"), G.get("norme_produit")) == (380.0, 480.0, "M") and "S420M" in (G.get("fy_source") or ""),
        (G.get("fy"), G.get("fu"), G.get("fy_source")))
    rr = MO.verifier(barre(profil="RHS 200x100x5", nuance="S420", norme_produit="M"))
    chk("BSF-03 : RHS 200x100x5 S420 « M » — avant : calculé en S420NH, « ok » ; après : refusé, « valeur à fournir »",
        rr["methodes"]["ec3"]["statut"] == RE.NON_COUVERT and "valeur à fournir" in (rr["methodes"]["ec3"].get("refus") or ""),
        (rr["methodes"]["ec3"]["statut"], rr["methodes"]["ec3"].get("refus")))

    # ================================================================== BSF-02, BSF-04, BSF-05, BSF-06 (stabilité) : M_cr écrit
    print("BSF-02, BSF-04, BSF-05, BSF-06 (formules de stabilité) — M_cr dans la note et à l'écran")
    heb = imposes("HEB 200", 5.0, 5.0, None, {"N": 400.0, "My": 45.0, "Vz": 30.0}, {"N": 290.0, "My": 32.0, "Vz": 21.0},
                  diagramme={"y": {"forme": "lineaire", "psi": 0.0}, "z": {"forme": "constant", "psi": 1.0}})
    ec = MO.verifier(heb)["methodes"]["ec3"]
    ec_s = MO.verifier(dict(heb, parametres={"mcr_retenu": "solveur"}))["methodes"]["ec3"]
    # (29/12/2026, migration, étape 5) ce contrôle lisait la phrase « Mcr : formule (E.1)… » de la note A4 des barres
    # (note_profil_page.propres_ec3), que la note A3 n'imprime plus : la fonction est retirée. Reste ce que le MOTEUR dit
    # avoir retenu ; ce que la note en écrit est tenu par BSF-04 ci-dessous et par tests/test_note_a3_relecture.py § 16
    retenus = (ec["grandeurs"]["deversement"]["mcr"]["retenu"], ec_s["grandeurs"]["deversement"]["mcr"]["retenu"])
    chk("BSF-02 (stabilité) : HEB 200, ψ = 0 — avant : la note écrit « M_cr : solveur » ; après : le moteur dit ce qu'il "
        "retient, la formule (E.1) par défaut (543,1 kN·m), le solveur sous le réglage « solveur »",
        retenus == ("annexe_E", "solveur"), retenus)
    E_mb = verif(ec, "E-Mb")
    noms = [b_ for b_ in ec["calcul"] if b_["cle"] in E_mb["formules"] and b_["symbole"] == "M_cr"]
    E_mb_s = verif(ec_s, "E-Mb")
    noms_s = [b_ for b_ in ec_s["calcul"] if b_["cle"] in E_mb_s["formules"] and b_["symbole"] == "M_cr"]
    chk("BSF-04 : un seul bloc « M_cr » dans E-Mb, celui qui entre dans λ̄_LT — avant : deux (586,2 du solveur puis 543,1 de la formule) ; "
        "après : 543,1 (le solveur s'écrit « M_cr,solveur ») ; réglage « solveur » : un seul, 586,2",
        len(noms) == 1 and proche(noms[0]["resultat"], 543.1, 1e-3) and any(b_["symbole"] == "M_cr,solveur" for b_ in ec["calcul"])
        and len(noms_s) == 1 and proche(noms_s[0]["resultat"], 586.15, 1e-3), ([(b_["symbole"], b_["resultat"]) for b_ in noms], len(noms_s)))
    e1 = next(b_ for b_ in ec["calcul"] if b_["cle"] == "M_cr_E1")
    ecrit = W.ecrire(e1)
    chk("BSF-05 : (E.1) sans termes nuls — avant : « (1 / 1)² … (0 × 0 − 0 × 0)² » et « G·I_t/N_cr,z·10 » ; après : le gabarit à deux "
        "termes « p_M_cr_E1_simple », relu 543,1 kN·m",
        e1["gabarit"] == "p_M_cr_E1_simple" and "0 × 0" not in ecrit["numerique"] and "(1 / 1)" not in ecrit["numerique"]
        and "·10" not in ecrit["litteral"] and W.relecture_juste(e1) and proche(e1["resultat"], 543.1, 1e-3), ecrit)
    nu = [k for k, (_, ex, _) in FO.GABARITS.items() if re.search(r"[*/]\s?10(?![0-9e.])", ex)]
    chk("BSF-05 : aucun gabarit ne porte un facteur d'unités nu « *10 » (la règle de formules.py : 1eN) — avant : p_M_cr_E1",
        not nu, nu)
    doc = open(os.path.join("docs", "acier", "BARRES_ACIER.md"), encoding="utf-8").read()
    p56 = doc[doc.index("### 5.6"):doc.index("### 5.7")]
    chk("BSF-06 (stabilité) : le § 5.6 écrit la décision n° 12 (formule par tronçon, domaine, garde de 2 %) — avant : « M_cr : "
        "numérique », « le solveur reste la référence » ; après : la règle et GARDE_FORMULE = 1,02",
        "DÉCISION BUREAU n° 12" in p56 and "GARDE_FORMULE" in p56 and "1,02" in p56 and DV.GARDE_FORMULE == 1.02
        and "Le solveur reste la référence" not in p56 and "M_cr : numérique" not in (DV.__doc__ or ""), "")

    # ================================================================== F4 : H-EQ et le bruit numérique de V
    print("F4 — H-EQ ne suit plus le bruit numérique de V")
    rq = MO.verifier(barre(profil="IPE 220", appuis=AP, maintiens=[{"x": 3.0, "genre": "complet"}]))
    vq = verif(rq, "H-EQ", "historique")
    case = next(li for li in rq["comparaison"] if li["sujet"] == "Cisaillement")["historique"]
    chk("F4 : barre neuve IPE 220 (V = −1,1·10⁻¹³ kN à mi-portée) — avant : H-EQ 209,0 % à x = 3 m, « Cisaillement » 209 % ; après : "
        "H-EQ 21,4 % à l'appui",
        vq is not None and vq["x"] in (0.0, 6.0) and proche(vq["taux"], 0.2143, 2e-3) and proche(case["taux"], vq["taux"], 1e-12), (vq and (vq["taux"], vq["x"])))

    # ================================================================== F5 : N_Ed ≥ N_cr dans la combinaison qui gouverne
    print("F5 — N_Ed ≥ N_cr : (6.61) ET (6.62) refusés dans la combinaison qui gouverne")
    r5 = MO.verifier(barre(maintiens=[], cas=[{"nom": "G", "nature": "permanent", "N": 200.0, "charges": [{"type": "q", "v": 5.0, "a": 0.0, "b": 6.0}]},
                                              {"nom": "Q", "nature": "exploitation_A", "N": 100.0, "charges": [{"type": "q", "v": 5.0, "a": 0.0, "b": 6.0}]}]))
    v662 = verif(r5, "E-662")
    fc = next(li for li in r5["comparaison"] if li["sujet"] == "Flexion composée")["ec3"]
    chk("F5 : N 420 kN > N_cr,z 347,6 kN sous 1,35·G + 1,5·Q — avant : E-662 136,1 % sous « 1,35·G », la comparaison « 136 % » ; après : "
        "E-662 refusé sans taux sous « 1,35·G + 1,5·Q », « N_Ed = 420,0 kN ≥ N_cr,z = 347,6 kN », la case sans taux",
        v662 is not None and v662["taux"] is None and v662["statut"] == RE.NOK and v662["combinaison"] == "1,35·G + 1,5·Q"
        and any("N_Ed = 420,0 kN ≥ N_cr,z = 347,6 kN" in m for m in v662["messages"]) and fc["taux"] is None and fc["statut"] == RE.NOK,
        (v662, fc))

    # ================================================================== F6 : traction et flexion, le texte du calcul
    print("F6 — traction et flexion : le message dit M/(φ_ed·W)")
    r6 = MO.verifier(imposes("HEB 200", 5.0, 5.0, 5.0, {"N": -405.0, "My": 27.0}, {"N": -300.0, "My": 20.0}))
    h6 = r6["methodes"]["historique"]
    msgs = [a["message"] for a in h6["alertes"] if a["code"] == "traction"]
    v6 = verif(r6, "H-SIGMA", "historique")
    chk("F6 : HEB 200, N_ser −300 kN, M_y 20 kN·m — avant : « σ = N/A + M/W » (73,5 N/mm²) pour un calcul en M/(φ_ed·W) (89,4 N/mm², "
        "57,1 %) et P_cr,y, P_cr,z dans la fenêtre ; après : « σ = |N|/A + M/(φ_ed·W) », sans P_cr",
        msgs == [HI_MOT()] and "M/(φ_ed·W)" in msgs[0] and proche(v6["taux"], 0.5706, 1e-3) and not any(k.startswith("P_cr") for k in v6["formules"]),
        (msgs, v6["formules"]))

    # ================================================================== F7 : L_cr = 0
    print("F7 — L_cr = 0 dit dans les deux méthodes")
    r7 = MO.verifier(imposes("HEB 200", 5.0, 0.0, 5.0, {"N": 420.0}, {"N": 300.0}))
    mot = RE.mot_axe_tenu("z", "z-z")
    chk("F7 : HEB 200, N 420 kN, L_z = 0 — avant : aucun mot, la ligne ELS titrée « Flambement, axe faible z-z » (φ = 1) ; après : "
        "« L_cr,z = 0 : axe z-z tenu en continu, flambement non vérifié » dans les deux méthodes, « Compression, axe z-z tenu »",
        mot in r7["methodes"]["ec3"]["hypotheses"] and mot in r7["methodes"]["historique"]["hypotheses"]
        and verif(r7, "H-N-z", "historique")["titre"] == "Compression, axe z-z tenu" and verif(r7, "E-Nb-z") is None,
        (r7["methodes"]["ec3"]["hypotheses"], verif(r7, "H-N-z", "historique")["titre"]))

    # ================================================================== F8 : les bornes des efforts et des charges
    print("F8 — une borne haute sur les efforts et les charges")
    neuf = req(action="nouveau")["etat"]
    imp = req(action="modifier", etat=neuf, chemin=["mode"], valeur="efforts")["etat"]
    essais = [(imp, ["efforts", "elu", "Vz"], "-1e200"), (imp, ["efforts", "elu", "N"], "1e20"), (neuf, ["cas", "0", "charges", "0", "v"], "1e300")]
    reps = [req(action="modifier", etat=e, chemin=c, valeur=v_) for e, c, v_ in essais]
    chk("F8 : V_z = −10²⁰⁰, N = 10²⁰, une charge de 10³⁰⁰ — avant : « OverflowError : (34, …) », « 99 999 999 999 999 983 616,0 kN » ; "
        "après : refusés en une ligne qui dit la borne (« au plus 1 000 000 en valeur absolue »)",
        all(x["ok"] and "au plus 1" in (x.get("message") or "") and "Overflow" not in json.dumps(x) for x in reps),
        [(x.get("message"), x.get("erreur")) for x in reps])

    # ================================================================== F10 : l'ancienne courbe
    print("F10 — la courbe d'une note de la version 1")
    anc = copy.deepcopy(P._ANCIENNE)
    anc["elements"][0]["courbe"] = "d"
    ra = req(action="calculer", etat=anc)
    el = P.normaliser(anc)["elements"][0]
    hyp = P.calculer(el)["methodes"]["ec3"]["hypotheses"]
    chk("F10 : HEB 200 de la version 1, courbe « d » choisie — avant : ignorée sans un mot (E-Nb-z 31,9 %, tableau 6.2) ; après : "
        "« Ancienne note : courbe « d » choisie, remplacée par le tableau 6.2 (b, c) », à l'écran et dans la note",
        ra["ok"] and any("courbe « d »" in h and "tableau 6.2 (b, c)" in h for h in hyp) and "courbe « d »" in json.dumps(ra, ensure_ascii=False),
        hyp)

    # ================================================================== F11, F12 : les majuscules, « > 999 % »
    print("F11, F12 — les majuscules et le plafond des taux")
    sel = req(action="selecteur", etat=neuf, role=P.ROLE)["html"]
    chk("F11 : le sélecteur — avant : « vérifiés par : ELS et eurocode 3 » ; après : « ELS et Eurocode 3 »",
        "ELS et Eurocode 3" in sel and "eurocode 3" not in sel, re.findall(r"vérifiés par[^<]*", sel))
    refus = {c: req(action="modifier", etat=imp, chemin=c.split("/"), valeur="abc").get("message") or "" for c in ("efforts/elu/N", "efforts/elu/My", "historique/Cd")}
    chk("F11 : les refus — avant : « n : », « my : », « c_d : » ; après : « N : « abc » … », « M_y : … », « C_d : … »",
        refus["efforts/elu/N"].startswith("Saisie refusée : N : ") and refus["efforts/elu/My"].startswith("Saisie refusée : M_y : ")
        and refus["historique/Cd"].startswith("Saisie refusée : C_d : "), refus)
    ligne = re.search(r'data-choix="IPE 80".*?<span class="nm">IPE 80</span>.*?</button>', sel, re.S)
    pastille = re.search(r'<span class="chip [^"]*"[^>]*>([^<]*)</span>', ligne.group(0)) if ligne else None
    chk("F12 : le sélecteur d'une note neuve — avant : IPE 80 « 999 % » (taux réel 3 436 %) ; après : la pastille « > 999 % », la valeur "
        "exacte au survol", pastille is not None and re.fullmatch(r"&gt;\s999\s%", pastille.group(1)) is not None, pastille and pastille.group(0))
    chk("F12 : la pastille d'un taux « à vérifier » — avant : « 999 % ? » pour 5 386 % ; après : « > 999 % ? » (88,4 % reste « 88 % ? »)",
        P._etat_taux(53.86) == "> 999 % ?" and P._etat_taux(0.884) == "88 % ?", (P._etat_taux(53.86), P._etat_taux(0.884)))

    # ================================================================== F15 : des efforts de calcul nuls
    print("F15 — efforts de calcul nuls, efforts de service saisis")
    b15 = imposes("HEB 200", 5.0, 5.0, 5.0, {}, {"N": 200.0, "My": 15.0, "Mz": 4.0})
    et = P.etat_de([dict(P.barre_neuve("P1"), **{k: v_ for k, v_ in b15.items() if k in P.CLES})])
    brut = P.calculer(et["elements"][0])
    deux = P.vue(brut, "deux")
    rs = P.resume_note(et, [deux])
    chk("F15 : HEB 200, service N 200 / M_y 15 / M_z 4, ELU nuls, la note montre les deux méthodes — avant : Eurocode 3 « ok » sans "
        "vérification, la note « Conforme 74 % » ; après : Eurocode 3 « bloqué », « Efforts de calcul (ELU) nuls … », le résumé n'est plus "
        "« Conforme »",
        deux["methodes"]["ec3"]["statut"] == RE.BLOQUE and deux["methodes"]["ec3"].get("refus") == MO.MOT_ELU_NULS and deux["statut"] == RE.BLOQUE
        and rs["statut"] != "Conforme" and next(li for li in deux["comparaison"] if li["sujet"] == "Flexion composée")["ec3"]["statut"] == RE.BLOQUE,
        (deux["methodes"]["ec3"]["statut"], rs))
    seule = P.vue(brut, "historique")
    chk("F15 : la même barre, la note n'imprime que la méthode ELS — rien à dire (les efforts de calcul ne sont pas demandés) ; le moteur rend "
        "ses deux méthodes telles quelles (le sélecteur, les anciennes notes les lisent)",
        seule["statut"] == brut["statut"] and brut["methodes"]["ec3"]["verifications"] == [] and brut["methodes"]["ec3"]["statut"] == RE.OK,
        (seule["statut"], brut["methodes"]["ec3"]["statut"]))

    # ================================================================== BSF-07, BSF-08
    print("BSF-07, BSF-08 — l'import de statique.py, la docstring de ec3_section.py")
    try:
        ST.troncons({"modele": "appuis", "travees": [6.0], "debords": [0.0, 0.0], "maintiens": [{"x": 7.0, "genre": "complet"}], "appuis": {}},
                    s300)
        quoi = "rien"
    except RE.Refus as e:
        quoi = f"Refus : {e}"
    except NameError as e:
        quoi = f"NameError : {e}"
    chk("BSF-07 : un maintien hors de la barre (statique.troncons appelé seul) — avant : NameError (FMT non importé) ; après : le refus "
        "prévu, « maintien à 7 m : hors de la barre »", quoi.startswith("Refus") and "hors de la barre" in quoi, quoi)
    dsec = ES.__doc__ or ""
    chk("BSF-08 : la docstring de ec3_section.py — avant : « n + M_Ed/M_pl,Rd ≤ 1 », « E-Vb rendue non couverte », « lots suivants » ; "
        "après : M_N,Rd = M_pl,Rd·(1 − n^1,7), « A-Vb », ec3_flambement et ec3_deversement",
        "(1 − n^1,7)" in dsec and "A-Vb" in dsec and "lots suivants" not in dsec and "n + M_Ed/M_pl,Rd" not in dsec, "")

    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom[:160], "|", str(info)[:300])
    return 1 if KO else 0


def HI_MOT() -> str:
    from acier.barre import historique as HI
    return HI.MOT_TRACTION


if __name__ == "__main__":
    sys.exit(main())
