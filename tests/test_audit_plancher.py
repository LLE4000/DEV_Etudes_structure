# -*- coding: utf-8 -*-
"""Charges sur plancher et catalogue des hourdis — les corrections de l'audit du 28/11/2026.

Une section par constat corrigé ; chaque contrôle écrit dans son intitulé l'ANCIEN et le NOUVEAU résultat, sur un cas
chiffré, et ROUGIT si l'on retire la correction (essai fait sur une copie du dépôt, une correction retirée à la fois :
docs/plancher/CHARGES_PLANCHER.md § 11). Un calcul qui lève (une correction retirée peut faire planter le cas) fait
rougir le contrôle qui l'appelle, nommé. Les constats NON corrigés (choix de modèle, cas gelés qui changeraient) sont
écrits dans le même document, avec leur effet mesuré.

Lancement : python3 tests/test_audit_plancher.py (depuis la racine).
"""
import json
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from plancher.charges import bibliotheque as BIB  # noqa: E402
from plancher.charges import etat as ET  # noqa: E402
from plancher.charges import methode as ME  # noqa: E402
from plancher.charges import modele as M  # noqa: E402
from plancher.charges import note as NT  # noqa: E402
from plancher.charges import note_a3_textes as TX  # noqa: E402
from plancher.charges import verification as V  # noqa: E402
from plancher.charges.parametres import Parametres  # noqa: E402
import api_web.plancher as W  # noqa: E402
import api_web.dessin_plancher as DP  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + ("" if cond else f"   [{info}]"))


def essai(nom, f):
    """Un contrôle dont le calcul peut lever : l'exception le fait rougir, sous son nom. ``f`` rend (condition, info)."""
    try:
        cond, info = f()
    except Exception as ex:  # noqa: BLE001
        cond, info = False, repr(ex)
    chk(nom, bool(cond), info)


def pres(a, b, tol=1e-3):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def ligne(res, fam, morceau=""):
    return next((v for v in res.get("verifications", []) if v["famille"] == fam and morceau in v["objet"]), {})


def calc(e):
    return W._calculer(e, W.PS._cas(e)).get("res") or {}


def etancon(P, x, y, *saisies):
    """Une note neuve du site (SP 200-4X par défaut) avec un étançon, puis des saisies."""
    e = W.nouvel_etat()
    W._faire(e, (["charges", "+"], "ponctuel"), (["charges", 0, "P"], P), (["charges", 0, "x"], x), (["charges", 0, "y"], y), *saisies)
    return e


def refus(r, mot):
    return (r.get("statut") == "refus" and mot in r.get("message", ""), r.get("message") or r.get("taux_max"))


# ------------------------------------------------------------------ F1 · filière sous la charge
print("\n=== F1 · une charge n'est répartie par une filière que si elle est SUR la filière ===")
H6 = M.Hourdis(nom="H", L=6.0, n_elements=5, g=0.0, q_presentes=0.0, M_Rd=90.0, V_Rd=95.0, I=1.0e-3, p_loc_adm=5.0)
E40 = M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 40.0)
UN = Parametres(gamma_G=1.0, gamma_Q=1.0)
essai("F1 · moteur, charge en x = 3,0, filière en travers posée en x = 0,5 : avant 12,9 % « ok » (réactions posées en x = 0,5) "
      "→ après REFUS « hors de la filière »",
      lambda: refus(V.verifier(H6, [E40], {"E": M.Filiere("F", 1e9, 1000.0, 235.0, 3.6, 0.5, 3.0)}, UN), "hors de la filière"))
essai("F1 · … la même filière SOUS la charge (x = 3,0) : trois tiers rigides, M = 13,33 kN·m, 22,2 % avant comme après",
      lambda: (lambda r: (pres(r["taux_max"], 20.0 / 90.0), r["taux_max"]))(
          V.verifier(H6, [E40], {"E": M.Filiere("F", 1e9, 1000.0, 235.0, 3.6, 3.0, 3.0)}, UN)))
essai("F1 · filière DANS le sens porteur posée en (0,6 ; 0,6) sous une charge en (3,0 ; 3,0) : avant 37,9 % (charge partie sur "
      "H1) → après REFUS",
      lambda: refus(V.verifier(H6, [E40], {"E": M.Filiere("F", 1e9, 1000.0, 235.0, 1.0, 0.6, 0.6, orientation="x")}, UN),
                    "hors de la filière"))
essai("F1 · filière dans le sens porteur en (0,6 ; 3,0) — bonne ordonnée, mais la charge en x = 3,0 n'est pas sur ses "
      "x ∈ [0,1 ; 1,1] : avant 37,9 % (charge posée sur la filière) → après REFUS",
      lambda: refus(V.verifier(H6, [E40], {"E": M.Filiere("F", 1e9, 1000.0, 235.0, 1.0, 0.6, 3.0, orientation="x")}, UN),
                    "hors de la filière"))


def f1_site():
    e = etancon("60", "3,6", "4,8", (["appuis", 0, "repartiteur"], "filiere:nouvelle"))
    t_sous = calc(e).get("taux_max")
    W._faire(e, (["filieres", 0, "x"], "0,5"))
    ok, info = refus(calc(e), "hors de la filière")
    # (24/12/2026, BOIS-22, le test SUIT : le poids de la filière compté, 33,72 kg/m × 3,60 m = 1,191 kN, un tiers sur H4 :
    #  1,35 × 0,397 × 7,2/4 = 0,965 kN·m sur 51 ; 189,62 → 191,51 %)
    return ok and pres(t_sous, 1.9151) and "Où compléter" in W.resultat(e)["resultat"], (t_sous, info)


essai("F1 · site, étançon de 60 kN en x = 3,6 sur une HEB 140 (191,5 % sous lui), filière déplacée en x = 0,5 : avant 106,4 % "
      "sans message → après REFUS nommé, avec « Où compléter »", f1_site)

# ------------------------------------------------------------------ PL-E04 · balayage : les filières suivent l'engin
print("\n=== PL-E04 · balayage : une filière qui ne porte que des appuis de l'engin le suit ===")


def mrt_sur_filieres():
    e = W.nouvel_etat()
    cs = W.PS._cas(e)
    ref = ET.ajouter_engin(e, cs, "Télescopique rotatif (type MRT 2150) · levage sur stabilisateurs", x=3.6, y=4.8)
    cs["charges"][0]["P"] = {k: 30.0 for k in cs["charges"][0]["P"]}
    for r_ in list(ET.construire(e, cs)[4]["empreintes"]):
        ET.regler_repartiteur(e, cs, r_, "type", "filiere")
    return e, cs, ref


def ple04():
    e, cs, ref = mrt_sur_filieres()
    pl_, ch_, rp_, pa_, _ = ET.construire(e, cs)
    b = V.balayer(pl_, ch_, rp_, ref, pa_)
    pt = next(p for p in b["points"] if abs(p["x"] - 2.35) < 1e-6)
    cs2 = dict(cs, charges=[dict(cs["charges"][0], x=2.35)], filieres=[dict(f, x=round(f["x"] - 1.25, 3)) for f in cs["filieres"]])
    direct = V.verifier(*ET.construire(e, cs2)[:4])
    ts = [p["taux"] for p in b["points"] if p["taux"] is not None]
    # (24/12/2026, BOIS-22, le test SUIT : le poids des quatre HEB 140 compté ; 128,00 → 129,67 %)
    return (pres(pt["taux"], direct["taux_max"], 1e-9) and pres(pt["taux"], 1.2967) and max(ts) - min(ts) > 1e-3,
            (pt, direct["taux_max"]))


essai("PL-E04 · MRT 2150 (4 × 30 kN) sur quatre HEB 140, point x = 2,35 du balayage : avant 132,5 % (filières restées en "
      "x = 1,25 / 5,95, enveloppe plate) → après 129,7 % = le calcul direct de l'engin ET de ses filières placés en 2,35", ple04)


def ple04_seul():
    e, _, _ = mrt_sur_filieres()
    W._faire(e, (["charges", 0, "x"], "2,35"))
    return refus(calc(e), "hors de la filière")


essai("PL-E04 · l'engin seul déplacé en x = 2,35, ses filières laissées en place : avant 132,5 % calculé sur les filières "
      "(pieds à 1,1 m d'elles) → après REFUS « hors de la filière »", ple04_seul)

# ------------------------------------------------------------------ F2 · plateau décalé : la charge reste sous la semelle
print("\n=== F2 · un plateau décalé ne déplace pas la charge ; une semelle hors du plateau est refusée ===")
TOLE = "plateau:Tôle acier S235 · 600 × 600 × 20"


def plateau(dx, dy, y="4,2", P="40", p_loc=None):
    e = etancon(P, "3,6", y, (["appuis", 0, "repartiteur"], TOLE))
    if p_loc:
        W._faire(e, (["plancher", "hourdis", "p_loc_adm"], p_loc))
    W.PS._cas(e)["repartiteurs"]["T1"].update(dx=dx, dy=dy)
    return e


essai("F2 · étançon de 40 kN en x = 3,6, tôle 600 décalée de Δx = −3,3 m (la semelle n'est plus sur la tôle) : avant 98,7 % "
      "« conforme » (charge posée en x = 0,30) → après REFUS « la semelle sort du plateau »",
      lambda: refus(calc(plateau(-3.3, 0.0)), "la semelle sort du plateau"))
essai("F2 · étançon en y = 4,5 (au bord de H4), tôle décalée de Δy = 0,2 m, semelle encore sur la tôle : avant 221,3 % (charge "
      "partagée H4/H5) → après 294,5 % = la tôle centrée",
      # (24/12/2026, BOIS-22, le test SUIT : le poids de la tôle compté, 56,5 kg = 0,554 kN, 1,35 × 0,554 × 7,2/4 = 1,347 kN·m
      #  sur 51 ; 291,86 → 294,50 %)
      lambda: (lambda r0, r2: (pres(r2.get("taux_max"), r0.get("taux_max"), 1e-9) and pres(r2.get("taux_max"), 2.9450),
                               (r2.get("taux_max"), r0.get("taux_max"))))(calc(plateau(0.0, 0.0, "4,5")), calc(plateau(0.0, 0.2, "4,5"))))



def f2_x():
    e = etancon("60", "1", "4,2", (["appuis", 0, "repartiteur"], "plateau:Tôle acier S235 · 800 × 800 × 20"))
    W.PS._cas(e)["repartiteurs"]["T1"]["dx"] = -0.325
    r = calc(e)
    h4 = next(x for x in r["elements"] if x["nom"] == "H4")
    # (lot DH, 16/12/2026, le test SUIT : M_Ed au zéro de l'effort tranchant et non plus sur la grille au pas L/60 —
    #  98,23 → 98,24 kN·m, +0,011 %)
    # (24/12/2026, BOIS-22, le test SUIT : le poids de la tôle compté, 100,5 kg = 0,986 kN en x = 1 ; en x_M = 1,588 m il ajoute
    #  1,35 × 0,986 × 1 × (7,2 − 1,588)/7,2 = 1,038 kN·m ; 98,24 → 99,28 kN·m, 192,6 → 194,7 %)
    return pres(h4["M_max"], 99.28, 1e-4) and pres(r["taux_max"], 1.9466), (h4["M_max"], r.get("taux_max"))


essai("F2 · étançon de 60 kN en x = 1,0, tôle 800 décalée de Δx = −0,325 m vers l'appui A : M_Ed de H4 avant 76,87 kN·m (150,7 %, "
      "charge rapprochée de l'appui) → après 99,28 kN·m (194,7 %) = la tôle centrée", f2_x)

# ------------------------------------------------------------------ PL-E02 · aire efficace centrée sur la semelle, bornée par le décalage
print("\n=== PL-E02 · l'aire efficace d'un plateau décalé est centrée sur la semelle, dans la tôle disponible ===")


def ple02():
    r = calc(plateau(0.2, 0.0, "4,2", "40", "5"))
    pl = ligne(r, "plateau")
    pt = next(p for p in r["patches"] if p["ref"] == "T1")
    mb = ligne(r, "local", "membrure")
    return (pt["x"] == 3.6 and pres(pl["a_eff"], 200.0) and pres(pl["b_eff"], 200.0) and pres(mb["E"], 40e3 / (200 * 200), 1e-6),
            (pt["x"], pl.get("a_eff"), pl.get("b_eff"), mb.get("E")))


essai("PL-E02 · tôle 600 × 600 décalée de Δx = 0,2 m, semelle 150 : avant charge posée en x = 3,80, aire 600 × 600, pression "
      "0,111 N/mm² sur la membrure → après charge en x = 3,60 (sous la semelle), bande c ≤ (600 − 2 × 200 − 150)/2 = 25 mm, aire "
      "200 × 200 mm, pression 1,000 N/mm²", ple02)


def ple02_plan():
    e = plateau(0.2, 0.0)
    c = W._calculer(e, W.PS._cas(e))
    pla = ET.contexte_dessin(e, W.PS._cas(e), c["res"], c["plancher"], c["index"])["plateaux"][0]
    return pla.get("x_eff") == 3.6 and pres(pla["x"], 3.8), pla


essai("PL-E02 · le plan : avant l'aire efficace dessinée au centre du plateau décalé (x = 3,80) → après sous la SEMELLE "
      "(x_eff = 3,60), le plateau à sa place", ple02_plan)

# ------------------------------------------------------------------ F3 · prédalle étayée : largeurs sur la portée de calcul
print("\n=== F3 · prédalle étayée : largeurs efficaces sur l'entraxe des étais, charge au-delà refusée ===")
P72 = M.Predalle(nom="P", L=7.2, largeur=9.6, h=0.20, d=0.17, As_inf=785, q_presentes=1.0, portee_etayee=3.6)
essai("F3 · L = 7,2, étais à 3,6, 30 kN en x = 3,0 : b_v,B = 0,35 + 0,5·(3,6 − 3,0) = 0,65 m ; V_B avant 21,11 kN/m (b_v,B de "
      "2,45 m sur la portée entière) → après 49,26 kN/m",
      lambda: (lambda v: (pres(v.get("E"), 25.0 / 0.65 + 10.8, 1e-6), v.get("E")))(
          ligne(V.verifier(P72, [M.Empreinte("E", 3.0, 1.2, 0.15, 0.15, 30.0)], {}), "tranchant")))
essai("F3 · … 30 kN en x = 5,0 > 3,6 : avant 46,7 % « attention » (moment négatif, R_B = 41,7 kN > P) → après REFUS nommé (P-8)",
      lambda: refus(V.verifier(P72, [M.Empreinte("E", 5.0, 1.2, 0.15, 0.15, 30.0)], {}), "au-delà de l'entraxe des étais"))
essai("F3 · entraxe des étais plus grand que la portée (8,0 > 7,2 m) : avant calculé sur 8,0 m → après REFUS",
      lambda: refus(V.verifier(M.Predalle(**{**P72.__dict__, "portee_etayee": 8.0}), [M.Empreinte("E", 3.0, 1.2, 0.15, 0.15, 30.0)], {}),
                    "plus grand que la portée"))

# ------------------------------------------------------------------ PL-E01 · prédalle étayée : la travée calculée
print("\n=== PL-E01 · prédalle étayée : seule la travée de A au premier étai est calculée ===")
P5 = M.Predalle(nom="P", L=5.0, largeur=9.6, h=0.20, d=0.17, q_presentes=0.0, portee_etayee=2.5)
essai("PL-E01 · L = 5, étais à 2,5, étançon de 40 kN en x = 3,75 : avant 80,2 % « Conforme, attention » (flexion = poids propre "
      "seul) → après REFUS nommé",
      lambda: refus(V.verifier(P5, [M.Empreinte("E", 3.75, 1.2, 0.15, 0.15, 40.0)], {}), "au-delà de l'entraxe des étais"))
essai("PL-E01 · … en x = 2,4, à 0,1 m de l'étai : V avant 29,52 kN/m (34,9 %) → après 102,25 kN/m (120,9 %), b_v,B = 0,40 m",
      lambda: (lambda v: (pres(v.get("E"), 38.4 / 0.40 + 6.25, 1e-6), v.get("E")))(
          ligne(V.verifier(P5, [M.Empreinte("E", 2.4, 1.2, 0.15, 0.15, 40.0)], {}), "tranchant")))
# (24/12/2026, CROI-10, les deux contrôles SUIVENT : γs = 1,5 par défaut, l'acier gouverne, × 1,5/1,15 ; 48,71 → 63,53 % et 118,24 → 154,22 %)
essai("PL-E01 · … k = 2,5 saisi, x = 1,25 : b_m sur la portée de calcul ; taux avant 39,4 % → après 63,5 % (γs = 1,5)",
      lambda: (lambda r: (pres(r.get("taux_max"), 0.6353), r.get("taux_max")))(
          V.verifier(P5, [M.Empreinte("E", 1.25, 1.2, 0.15, 0.15, 40.0)], {}, Parametres(k_flexion_heft240=2.5))))
# (24/12/2026, BOIS-22, le test SUIT : le poids de la HEB 200 compté, 61,3 kg/m × 3 m = 1,804 kN, réparti sur ses morceaux ;
#  116,44 → 118,24 %)
essai("PL-E01 · … HEB 200 de 3 m sous 80 kN : ressorts sur la portée de calcul ; avant 90,8 % « attention » → après 154,2 % non "
      "conforme (= la travée isolée de 2,5 m)",
      lambda: (lambda r: (pres(r.get("taux_max"), 1.5422) and r.get("statut") == "nok", r.get("taux_max")))(
          V.verifier(P5, [M.Empreinte("E", 1.25, 4.8, 0.15, 0.15, 80.0)], {"E": BIB.filiere_profil("HEB 200", 3.0, 1.25, 4.8, refs=["E"])})))

# ------------------------------------------------------------------ F4 · P-3 : la réaction reste entière sans voisin qui reçoive
print("\n=== F4 · P-3 : Σ réactions = Σ P, même quand aucun voisin ne reçoit de part ===")


def p3(etat_h, parts, n=8, ptr=0.7):
    h = M.Hourdis(nom="H", L=7.2, n_elements=n, g=0.0, q_presentes=0.0, M_Rd=120.0, V_Rd=90.0, p_loc_adm=5.0, etat=etat_h,
                  parts_annexe_C=parts)
    return V.verifier(h, [M.Empreinte("T", 1.0, min(4.2, h.B / 2), 0.15, 0.15, 100.0)], {},
                      Parametres(gamma_G=1, gamma_Q=1, part_tranchant_element=ptr))


def somme(r):
    s_ = sum(x["V_A"] + x["V_B"] for x in r["elements"])
    return pres(s_, 100.0, 1e-9), s_


for nom, args in (("hourdis posés", ("poses", {0: 0.5, 1: 0.25})), ("parts « 0:1 »", ("clavetes", {0: 1.0})),
                  ("parts « 0:0,5 ; 1:0 »", ("clavetes", {0: 0.5, 1: 0.0})), ("un seul élément", ("clavetes", {0: 0.5, 1: 0.25}, 1))):
    essai(f"F4 · part du tranchant 0,7, étançon de 100 kN, {nom} : Σ réactions avant 70 kN → après 100 kN",
          lambda a=args: somme(p3(*a)))
essai("F4 · … répartition active (« 0:0,5 ; 1:0,25 ») : 100 kN avant comme après", lambda: somme(p3("clavetes", {0: 0.5, 1: 0.25})))

# ------------------------------------------------------------------ PL-E03 · P-3 : le site dit la part appliquée
print("\n=== PL-E03 · P-3 sur le site : la fenêtre dit la part réellement appliquée ===")


def ple03():
    # (24/12/2026, recalcul 17 — le contrôle SUIT : la part du tranchant ne descend plus sous celle de l'élément chargé, donc 1 avec les parts « 0:1 »,
    #  et l'écran refuse 0,7 ; la même répartition sans voisin s'atteint avec UN élément et « 0:0,5 ; 1:0,25 » : même V_Ed, même ligne)
    e = W.nouvel_etat()
    W._faire(e, (["plancher", "hourdis", "parts_annexe_C"], "0:1"))
    refus = W.modifier(e, ["params", "part_tranchant_element"], "0,7")
    W._faire(e, (["plancher", "hourdis", "n_elements"], "1"), (["plancher", "hourdis", "parts_annexe_C"], "0:0,5 ; 1:0,25"), (["params", "part_tranchant_element"], "0,7"),
             (["charges", "+"], "ponctuel"), (["charges", 0, "P"], "100"), (["charges", 0, "x"], "0,5"), (["charges", 0, "y"], "0,6"))
    rw, r = W.resultat(e), calc(e)
    el = next(x for x in r["elements"] if x["nom"] == "H1")
    return (refus == "Part du tranchant : au moins 1, la part de l'élément chargé dans l'annexe C (saisi : 0,7)"
            and pres(el["V_max"], 162.28, 1e-4) and "passent aux voisins" not in rw["volets"] and "reste entière" in rw["volets"]
            and any(v["famille"] == "hypothese" and "aucun voisin" in v["methode"] for v in r["verifications"]), el["V_max"])


essai("PL-E03 · un seul élément, parts « 0:0,5 ; 1:0,25 », part 0,7 (répartition « active » mais sans voisin), 100 kN en x = 0,5 : V_Ed avant "
      "120,40 kN, fenêtre « les 30 % restants passent aux voisins » et aucune alerte → après 162,28 kN, « reste entière », "
      "ligne d'hypothèse P-3 nommée par le moteur", ple03)

# ------------------------------------------------------------------ PL-E19 · texte P-3 selon la part
print("\n=== PL-E19 · le texte du tranchant dit ce que fait P-3 ===")
essai("PL-E19 · part 0,7, parts « 0:0,5 ; 1:0,25 » : avant « 70% … sans partage par les joints » → après « 70 % … les 30 % "
      "restants aux voisins »",
      lambda: (lambda m: ("sans partage" not in m and "70\u00a0%" in m and "30\u00a0% restants aux voisins" in m, m))(
          ligne(p3("clavetes", {0: 0.5, 1: 0.25}), "tranchant")["methode"]))
# (lot DH, K4.2 : la part s'écrit « 100 % » — l'espace insécable — au moment où le moteur compose le texte ; « {:.0%} »
#  écrivait « 100% », que seul le convertisseur après coup rattrapait ; les cas gelés de ref_chp.json suivent)
# (lot DH, étape 4, K2.6 — le harnais SUIT : le repère interne « (P-3) » ne s'écrit plus à l'écran ni dans la note ;
#  avant « … sans partage par les joints (P-3) » → après « … sans partage par les joints »)
essai("PL-E19 · part 1 : le texte d'origine, « 100 % … sans partage par les joints », sans repère interne",
      lambda: (lambda m: ("100\u00a0% de la réaction d'appui de chaque charge concentrée sur l'élément chargé, sans partage par les "
                          "joints" in m and "(P-" not in m, m))(
          ligne(p3("clavetes", {0: 0.5, 1: 0.25}, ptr=1.0), "tranchant")["methode"]))

# ------------------------------------------------------------------ F5 · ρl = √(ρly·ρlz)
print("\n=== F5 · poinçonnement : ρl dans les deux directions ===")
D1571 = M.DalleBA(nom="D", L=6.0, largeur=6.0, h=0.20, d=0.17, beton="C30/37", As_inf=1571.0)
essai("F5 · dalle de 20 cm, d = 170, C30/37, As = 1 571 mm²/m, case « armature transversale ≥ 20 % » : v_Rd,c avant "
      "0,726 N/mm² (ρ du seul sens porteur) → après 0,556 N/mm² (ρl = √(ρly · 0,2·ρly))",
      lambda: (lambda v: (pres(v.get("R"), 0.5555, 1e-3), v.get("R")))(
          ligne(V.verifier(D1571, [M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 100.0)], {}), "local", "poinçonnement")))
essai("F5 · … ρl = √(ρly·ρlz) avec ρlz = 0,2·ρly, nommés par le modèle (avant ρl = ρly = 0,00924 → après 0,00413)",
      lambda: (pres(D1571.rho_l, (D1571.rho_ly * 0.2 * D1571.rho_ly) ** 0.5, 1e-12) and pres(D1571.rho_lz, 0.2 * D1571.rho_ly, 1e-12),
               D1571.rho_l))

# ------------------------------------------------------------------ PL-E07 · même défaut ; case décochée
print("\n=== PL-E07 · poinçonnement : ρl du seul sens porteur ; sans la case, v_Rd,c = v_min ===")
D1005 = M.DalleBA(nom="D", L=6.0, largeur=6.0, h=0.20, d=0.17, beton="C30/37", As_inf=1005.0)
essai("PL-E07 · As = 1 005 mm²/m : v_Rd,c avant 0,626 N/mm² → après 0,542 N/mm² (v_min)",
      lambda: (lambda v: (pres(v.get("R"), 0.5422, 1e-3), v.get("R")))(
          ligne(V.verifier(D1005, [M.Empreinte("E", 3.0, 3.0, 0.15, 0.15, 40.0)], {}), "local", "poinçonnement")))
essai("PL-E07 · As = 1 571, case décochée : v_Rd,c avant 0,726 N/mm² → après 0,542 N/mm² = v_min",
      lambda: (lambda v: (pres(v.get("R"), 0.5422, 1e-3), v.get("R")))(ligne(V.verifier(
          M.DalleBA(**{**D1005.__dict__, "As_inf": 1571.0, "armature_transversale_ok": False}),
          [M.Empreinte("E", 3.0, 3.0, 0.15, 0.15, 40.0)], {}), "local", "poinçonnement")))

# ------------------------------------------------------------------ F6 · effets locaux près d'un bord libre
print("\n=== F6 · poinçonnement et pression localisée près d'un bord libre ===")
D785 = M.DalleBA(nom="D", L=6.0, largeur=6.0, h=0.20, d=0.17, beton="C30/37", As_inf=785.0)
ROUE = M.Empreinte("R", 3.0, 0.15, 0.30, 0.25, 40.0, 1.4)
U1_BORD = 2 * (25 + 250) + 300 + 2 * math.pi * 170


def f6_u1():
    r = V.verifier(D785, [ROUE], {})
    _, po = V.effets_locaux_dalle(D785, r["patches"][0], Parametres())
    return pres(po["u1_mm"], U1_BORD, 1e-9) and po["contour"] == "bord", po["u1_mm"]


essai("F6 · roue 300 × 250 à 25 mm du bord libre, d = 170 : u1 avant 3 236 mm (contour intérieur) → après 1 918 mm (contour "
      "de bord, fig. 6.15)", f6_u1)
essai("F6 · … taux de poinçonnement avant 26,5 % → après 47,5 %",
      lambda: (lambda v: (pres(v.get("taux"), 0.4751, 1e-3), v.get("taux")))(ligne(V.verifier(D785, [ROUE], {}), "local", "poinçonnement")))
essai("F6 · … pression localisée : F_Rdu avant 2 598 kN (A_c1 hors de la dalle) → après 2 121 kN (b1 ≤ b0 + 2 × 25 mm)",
      lambda: (lambda v: (pres(v.get("R"), 2121.32, 1e-4), v.get("R")))(ligne(V.verifier(D785, [ROUE], {}), "local", "pression localisée")))
essai("F6 · la même roue au milieu de la dalle garde le contour intérieur (méthode sans « contour de bord »)",
      lambda: (lambda v: ("contour de" not in v["methode"], v["methode"]))(
          ligne(V.verifier(D785, [M.Empreinte("R", 3.0, 3.0, 0.30, 0.25, 40.0, 1.4)], {}), "local", "poinçonnement")))

# ------------------------------------------------------------------ F7 · filière dans le sens porteur : son emprise entière
print("\n=== F7 · poinçonnement d'une filière dans le sens porteur sur son emprise ===")


def f7(pas):
    fx = BIB.filiere_profil("HEB 140", 1.2, 3.0, 3.0, orientation="x", refs=["E"])
    r = V.verifier(D785, [M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 250.0)], {"E": fx}, Parametres(pas_lineaire=pas))
    return max(v["taux"] for v in r["verifications"] if v["famille"] == "local" and "poinçonnement sous" in v["objet"])


essai("F7 · dalle 200/170, As 785, stabilisateur de 250 kN sur une HEB 140 de 1,2 m dans le sens porteur : poinçonnement avant "
      "26,4 % (cinq morceaux, cinq contours) → après 84,5 % (un contour autour de 1 200 × 140)",
      lambda: (pres(f7(0.25), 0.8447, 1e-3), f7(0.25)))
essai("F7 · … le taux ne dépend plus du pas de découpage : avant 26,4 % (pas 0,25) et 12,2 % (pas 0,10) → après 84,5 % pour les "
      "deux", lambda: (pres(f7(0.25), f7(0.10), 1e-9), (f7(0.25), f7(0.10))))

# ------------------------------------------------------------------ PL-E08 · poids du revêtement h1
print("\n=== PL-E08 · dalle : le revêtement h1 compte en poids ===")
essai("PL-E08 · dalle L = 5, q = 1, h1 = 80 mm, sans charge : M avant 18,75 kN·m/m → après 25,00 kN·m/m ((5 + 2 + 1) × 25 / 8)",
      lambda: (lambda v: (pres(v.get("E"), 25.0, 1e-9), v.get("E")))(
          ligne(V.verifier(M.DalleBA(nom="D", L=5.0, largeur=6.0, h=0.20, d=0.17, q_presentes=1.0, h1=0.08), [], {}), "flexion")))
essai("PL-E08 · site : h1 = 2,5 m, avant accepté (seul t_y ≤ 0,8·L le bornait) → après refusé (au plus 2 m, comme les autres "
      "épaisseurs)", lambda: (lambda m: (bool(m) and "au plus 2" in m, m))(W.modifier(W.exemple("dalle"), ["plancher", "dalle", "h1"], "2,5")))

# ------------------------------------------------------------------ PL-E05 · stock sur un hourdis Ergon
print("\n=== PL-E05 · un stock n'exige pas de répartiteur (P-5 vise la charge locale) ===")


def ple05():
    e = W.nouvel_etat()
    W._faire(e, (["charges", "+"], "surfacique"), (["charges", 0, "q"], "0,5"))
    r = calc(e)
    return (r.get("statut") in ("ok", "attention") and pres(r.get("taux_max"), 0.8327, 1e-3)
            and not any(v["statut"] == "nok" for v in r["verifications"]), r.get("statut"))


essai("PL-E05 · SP 200-4X, stock de 0,5 kN/m² : avant NON CONFORME (« répartiteur exigé » × 32 sous 0,0005 N/mm²) → après "
      "conforme, 83 % (flexion)", ple05)
essai("PL-E05 · étançon à P = 0 : avant « répartiteur exigé » (NOK sous une pression nulle) → après aucune ligne NOK",
      lambda: (lambda r: (not any(v["statut"] == "nok" for v in r.get("verifications", [])), r.get("statut")))(calc(etancon("0", "3,6", "4,2"))))
essai("PL-E05 · un étançon de 40 kN sans répartiteur reste « répartiteur exigé » avant comme après (P-5 inchangé pour une charge "
      "locale)", lambda: (any(v["statut"] == "nok" and "membrure" in v["objet"] for v in calc(etancon("40", "3,6", "4,2"))["verifications"]), ""))

# ------------------------------------------------------------------ F10 · parts de l'annexe C dont la somme dépasse 1
print("\n=== F10 · parts de l'annexe C : chaque voisin compte des deux côtés ===")


def f10():
    e = W.nouvel_etat()
    m = W.modifier(e, ["plancher", "hourdis", "parts_annexe_C"], "0:0.6 ; 1:0.3 ; 2:0.1")
    return bool(m) and "DEUX côtés" in m and W.PS._cas(e)["plancher"]["hourdis"]["parts_annexe_C"] is None, m


essai("F10 · « 0:0.6 ; 1:0.3 ; 2:0.1 » (0,6 + 2 × 0,4 = 1,4) : avant acceptée, l'élément chargé portait 0,43 au lieu de 0,6 → "
      "après REFUSÉE, la règle des deux côtés écrite", f10)
essai("F10 · « 0:0.5 ; 1:0.25 » (somme 1) acceptée avant comme après",
      lambda: (W.modifier(W.nouvel_etat(), ["plancher", "hourdis", "parts_annexe_C"], "0:0.5 ; 1:0.25") is None, ""))

# ------------------------------------------------------------------ PL-E09 · parts invraisemblables
print("\n=== PL-E09 · parts de l'annexe C invraisemblables refusées ===")
for s_, mot, avant in (("1:0.25", "rang 0", "H4 portait 0 kN"), ("0:1 ; 3:1", "consécutifs", "la charge sautait en H1 et H7"),
                       ("0:0.1 ; 1:0.45", "ne croît pas", "H4 portait 4 kN sur 40")):
    essai(f"PL-E09 · « {s_} » : avant acceptée en silence ({avant}) → après refusée ({mot})",
          lambda s_=s_, mot=mot: (lambda m: (bool(m) and mot in m, m))(W.modifier(W.nouvel_etat(), ["plancher", "hourdis", "parts_annexe_C"], s_)))

# ------------------------------------------------------------------ F11 · nature contraire au catalogue
print("\n=== F11 · nature « service » sur un type du catalogue Ergon (valeurs Rd) ===")
essai("F11 · SP 200-4X · Ergon 2018 passé en nature « service » (133 % → 93 %, coefficients γ retirés) : avant aucun message → "
      "après message rouge « Nature des valeurs »",
      lambda: (lambda h: ('msg grave"><b>Nature des valeurs' in h, ""))(
          W.resultat(etancon("10", "3,6", "4,2", (["plancher", "hourdis", "nature"], "service")))["resultat"]))
essai("F11 · … en nature Rd, celle du catalogue : aucun message avant comme après",
      lambda: ("Nature des valeurs" not in W.resultat(etancon("10", "3,6", "4,2"))["resultat"], ""))

# ------------------------------------------------------------------ F12 · libellés selon la nature, valeurs retenues
print("\n=== F12 · libellés et valeurs de la note et de la vue « Détail » ===")
essai("F12 · noms des efforts : avant « M_Ed / M_Rd » fixes dans la note et « M / M_adm » fixes dans la vue Détail → après une "
      "seule fonction : hourdis Rd → M_Ed / M_Rd ; dalle et hourdis en service → M / M_adm",
      lambda: (ME.libelles_efforts("hourdis", "Rd") == ("M_Ed", "M_Rd", "V_Ed", "V_Rd") and ME.libelles_efforts("dalle", "service")[1] == "M_adm"
               and ME.libelles_efforts("hourdis", "service")[1] == "M_adm", ""))
essai("F12 · vue « Détail » d'un hourdis Rd : avant colonnes « M | M_adm » → après « M_Ed | M_Rd »",
      lambda: (lambda vd: ("M<sub>Ed</sub>" in vd and "M<sub>Rd</sub>" in vd and "M<sub>adm</sub>" not in vd, ""))(
          DP.vue_detail(calc(etancon("40", "3,6", "4,2")), "hourdis", "Rd")))


def f12_note():
    e = W.nouvel_etat()
    W._faire(e, (["plancher", "hourdis", "chape", "oui"], True), (["plancher", "hourdis", "chape", "fck_t"], "30"))
    lp = TX.Calcul(e, W.PS._cas(e)).ligne_plancher()
    return "MRd = 66,0 kN·m" in lp and "M avec chape" in lp, lp


essai("F12 · note, SP 200-4X avec 50 mm de chape C30 admise : ligne de données avant « M_Rd 51,0 kN·m » (nu) → après la valeur "
      "retenue « M_Rd = 66,0 kN·m (M avec chape, V nu) »", f12_note)

# ------------------------------------------------------------------ PL-E12 · coefficients partiels bornés
print("\n=== PL-E12 · γG, γQ, γs au moins 1 ; fyk au plus 600 MPa ===")


def borne(ch, v_, mot):
    e = W.nouvel_etat()
    avant = json.dumps(e, sort_keys=True)
    m = W.modifier(e, ch, v_)
    return bool(m) and mot in m and json.dumps(e, sort_keys=True) == avant, m


for ch, v_, mot in ((["params", "gamma_G"], "0,1", "au moins 1"), (["params", "gamma_Q"], "0,1", "au moins 1"),
                    (["plancher", "dalle", "gamma_s"], "0,5", "au moins 1"), (["plancher", "dalle", "fyk"], "5000", "au plus 600")):
    essai(f"PL-E12 · {'/'.join(ch)} = {v_} : avant accepté (γ 0,1 : taux de 80 % → 5,8 %) → après refusé ({mot}), note intacte",
          lambda ch=ch, v_=v_, mot=mot: borne(ch, v_, mot))
essai("PL-E12 · γG = γQ = 1 admis avant comme après (il retrouve le service, P-2)",
      lambda: (W.modifier(W.nouvel_etat(), ["params", "gamma_G"], "1") is None and W.modifier(W.nouvel_etat(), ["params", "gamma_Q"], "1") is None, ""))

# ------------------------------------------------------------------ PL-E13 · étançon sur le bord y = B
print("\n=== PL-E13 · un étançon sur le bord y = B est porté par le dernier élément ===")


def ple13():
    e = etancon("40", "3,6", "9,6", (["appuis", 0, "repartiteur"], TOLE))
    blocs = W.PR._blocs_appuis(e, W.PS._cas(e), W._calculer(e, W.PS._cas(e)))
    et_ = [b for b in blocs if b[0] == "Étançons"]
    # (24/12/2026, BOIS-22, le test SUIT : le poids de la tôle compté, comme en F2 ; 291,86 → 294,50 %)
    return bool(et_) and "porté par H8" in et_[0][1] and pres(et_[0][2], 2.9450), [b[:1] + b[2:3] for b in blocs]


essai("PL-E13 · étançon de 40 kN en y = 9,6 (= B), tôle 600 : bloc « Étançons » avant sans élément ni taux → après « porté par "
      "H8 », 294,5 %", ple13)

# ------------------------------------------------------------------ PL-E16 · NaN
print("\n=== PL-E16 · une valeur non finie est refusée ===")
essai("PL-E16 · L = NaN (requête forgée) : avant acceptée puis trace Python au résultat → après « Nombre illisible », note intacte",
      lambda: borne(["plancher", "L"], float("nan"), "illisible"))
essai("PL-E16 · q = inf : avant « saisi : — » au résultat → après « Nombre illisible »",
      lambda: borne(["plancher", "q_presentes"], float("inf"), "illisible"))

# ------------------------------------------------------------------ PL-E18 · gabarit MRT 2150 : ce que dit la fiche
print("\n=== PL-E18 · la fiche du MRT 2150 ne prétend plus reproduire l'emprise citée ===")


def ple18():
    g = next(x for x in BIB._lire("engins.json") if "MRT 2150" in x["nom"])
    ax = 2 * max(abs(a["dx"]) for a in g["appuis"]) + 0.3
    ay = 2 * max(abs(a["dy"]) for a in g["appuis"]) + 0.3
    # (lot DH, étape 4, reliquat 15 — le harnais SUIT : la dimension du texte de la fiche est d'un tenant, l'insécable autour
    #  de « × » ; avant « 5,55 × 5,19 m » à l'espace ordinaire → après « 5,55\u00a0×\u00a05,19\u00a0m »)
    emp = [float(x.replace(",", ".")) for x in re.findall(r"emprise stabilisateurs (\d+,\d+)[ \u00a0]×[ \u00a0](\d+,\d+)",
                                                          g["source"])[0]]
    coins = "aux coins de l'emprise" in g["notes"]
    juste = abs(ax - emp[0]) <= 0.01 and abs(ay - emp[1]) <= 0.01
    return (juste or not coins) and "à confirmer" in g["notes"], g["notes"]


essai("PL-E18 · semelles en (±2,35 ; ±2,52) m, 5,00 × 5,34 m hors tout, contre l'emprise citée 5,55 × 5,19 m : avant « semelles "
      "aux coins de l'emprise » (faux) → après les positions écrites telles quelles, « à confirmer » sur la fiche du constructeur",
      ple18)

# ------------------------------------------------------------------ F13 · poids volumique de la chape
print("\n=== F13 · la fenêtre d'un élément chapé note γ_b le poids volumique de la chape ===")


def f13():
    e = W.nouvel_etat()
    W._faire(e, (["plancher", "hourdis", "chape", "oui"], True), (["charges", "+"], "ponctuel"))
    v = W.resultat(e)["volets"]
    return "γ<sub>c</sub>·e" not in v and "(g + γ<sub>b</sub>·e)·b" in v and "(2,78 + 25 × 0,05)" in v, ""


essai("F13 · avant « (g + γ_c·e)·b » (γ_c est le coefficient partiel du béton, 1,5) → après « (g + γ_b·e)·b », 25 lu dans la chape", f13)

# ------------------------------------------------------------------ PL-E14 · textes de la note PDF
print("\n=== PL-E14 · la note PDF écrit les textes du moteur à la française ===")
# (lot DH, K4.2 — une RÉCIDIVE : PL-E14 était déclaré corrigé le 28/11/2026, mais son contrôle relisait le convertisseur
#  sur une phrase recopiée ; la page 2 de la note imprimait toujours « γG = 1.35 et γQ = 1.5 ». Le contrôle lit désormais
#  le PDF RENDU, avec la règle du point des gardes, écrite une fois : tests/outils_gardes/regle_point.py.)
sys.path.insert(0, os.path.join(RACINE, "tests"))
from note_cas_outils import texte_du_cas  # noqa: E402
from outils_gardes import regle_point as RPT  # noqa: E402


def _page(e) -> str:
    """Ce que la note PDF d'une note du site écrit après sa couverture. (01/01/2027 — la suite SUIT la note A3 : une page, sans la méthode, qui
    se lit à l'écran.)"""
    return texte_du_cas(NT.generer_note(e, W.PS._cas(e), {"nom_projet": "Essai", "date": "18/12/2026", "indice": "A"}))


def _etaye():
    """Une prédalle à chape durcie, étais en place à 4,20 m : la portée réduite (P-8) s'écrit."""
    e = W.exemple("predalle")
    W._faire(e, (["plancher", "predalle", "chape_durcie"], True), (["plancher", "predalle", "portee_etayee"], "4,2"),
             (["charges", 0, "x"], "2"), (["charges", 0, "P"], "20"))
    return e


ETATS_E14 = (("hourdis", lambda: W.exemple("hourdis")), ("dalle", lambda: W.exemple("dalle")), ("prédalle étayée", _etaye))


def ple14_regle():
    """La règle des combinaisons : en tête du chapitre de la note, et dans la vue « Méthode » de l'écran."""
    e = W.exemple("hourdis")
    p = _page(e)
    m = " ".join(re.sub(r"<[^>]+>", "", next(v["svg"] for v in W.resultat(e)["vues"] if v["cle"] == "methode")).replace("\u00a0", " ").split())
    dite = ("γG = 1,35 sur les poids propres, γQ = 1,5 sur les charges de chantier (ELU)" in p, "avec γG = 1,35 et γQ = 1,5. Quand elle est une valeur ADMISSIBLE" in m)
    fautes = [n for n, _ in RPT.fautes(p)]
    return all(dite) and not re.search(r"tranché par le bureau|\(P-2,", p + m) and not fautes, (dite, fautes[:4], m[m.find("avec γ"):][:160])


essai("PL-E14 · la règle des combinaisons, dans la note et dans la méthode de l'écran : avant « avec γG = 1.35 et γQ = 1.5 (P-2, tranché par le bureau le "
      "02/11/2026) » → après « γG = 1,35 » et « γQ = 1,5 » (la décision est écrite dans la doc du module) ; aucun nombre au point", ple14_regle)


def ple14_notes():
    """Trois notes (hourdis, dalle, prédalle étayée) lues par la règle du point : aucune faute."""
    vus = {}
    for nom, f in ETATS_E14:
        fautes = [n for n, _ in RPT.fautes(_page(f()))]
        if fautes:
            vus[nom] = fautes[:4]
    return not vus, vus


essai("PL-E14 · les notes hourdis, dalle et prédalle étayée : aucun nombre au point (« portée réduite à 4.20 m », "
      "« y = 3.74 m » s'écrivaient ainsi dans le moteur)", ple14_notes)


def ple14_moteur():
    """Chaque texte que le MOTEUR compose (message, hypothèses, objet et méthode de chaque vérification) est déjà à la
    française : le convertisseur après coup (methode.a_la_francaise, gardé comme filet) n'y change rien, et la règle du
    point n'y trouve rien — sur les états de la note et un refus hors du plancher."""
    etats = [f() for _n, f in ETATS_E14]
    hors = W.exemple("hourdis")
    W._faire(hors, (["charges", 1, "x"], "-20"))
    etats.append(hors)
    fautifs = []
    for e in etats:
        res = calc(e)
        textes = [res.get("message") or ""] + list(res.get("hypotheses") or [])
        textes += [t for v in res.get("verifications", []) for t in (v["objet"], v["methode"])]
        fautifs += [t for t in textes if t and (ME.a_la_francaise(t) != t or RPT.fautes(t))]
    msg = calc(hors).get("message") or ""
    return not fautifs and "hors du plancher (x = −20,00 m" in msg, (fautifs[:3], msg[:120])          # (le signe « − » : étape 5)


essai("PL-E14 · les textes du MOTEUR composés à la virgule à la source (γQ = 1,5 ; y = 3,74 m ; x = −20,00 m) : le "
      "convertisseur après coup ne change plus rien", ple14_moteur)


def ple14_statut():
    e = W.exemple("predalle")
    c = TX.Calcul(e, W.PS._cas(e))
    return (c.res["statut"] == "refus" and TX.libelle_statut(c.res)[0] == "HORS PÉRIMÈTRE"
            and TX.libelle_statut({"statut": "refus", "message": "Hourdis : résistances M_Rd et V_Rd du catalogue à renseigner"})[0]
            == "DONNÉES MANQUANTES", c.res.get("message"))


essai("PL-E14 · pastille d'un refus P-7 (prédalle sans chape durcie) : avant « DONNÉES MANQUANTES » → après « HORS PÉRIMÈTRE » ; "
      "M_Rd et V_Rd absents gardent « DONNÉES MANQUANTES »", ple14_statut)
essai("PL-E14 · titre de la note : avant « clavetes » (mot interne) → après « Clavetés »",
      lambda: (lambda t: (t.endswith("· Clavetés"), t))(TX.Calcul(W.exemple("hourdis"), W.PS._cas(W.exemple("hourdis"))).titre()))
essai("PL-E14 · une source qui finit par un point : avant « …p. 30.. » dans la phrase → après « …p. 30. »",
      lambda: (TX._source("guide p. 30.") == "guide p. 30", TX._source("guide p. 30.")))
essai("PL-E14 · l'hypothèse du tranchant : avant « tranchant 100 % » écrit en dur → après la part RETENUE (0,7 → « tranchant : 70 % … »)",
      lambda: (lambda dites: (dites == ["70", "100"], dites))([re.search(r"tranchant : (\d+) % de la réaction d'appui de chaque charge concentrée reste sur l'élément chargé", _page(
          W._faire(W.exemple("hourdis"), (["params", "part_tranchant_element"], part)))).group(1) for part in ("0,7", "1")]))

# ------------------------------------------------------------------ K5.3c · la saisie relue telle que saisie
print("\n=== K5.3c · la saisie relue telle que saisie (écran, note) ===")
# (lot DH, K5.3c : chaque saisie se relit TELLE QUE SAISIE — C.saisie à l'écran, ecriture.saisie dans le moteur et la
#  note. La garde des saisies, tests/test_saisies_relues.py, juge chaque lieu qui RÉPÈTE une saisie ; une longueur saisie
#  en mètres et écrite en millimètres — h, d, chape : « 0,2 » n'a pas d'écho dans « 200 mm » — lui échappe (un champ
#  SANS ÉCHO) : ces états provoqués la relisent, écran et note.)
from plancher.charges import ecriture as EC  # noqa: E402


def k53c_copie():
    """ecriture.saisie (le moteur et la note) est la copie NOMMÉE de C.saisie(x, nd, 3) (l'écran) : valeur par valeur."""
    vals = (0, 1, -1, 0.5, 0.2, 0.2005, 1.205, 3.605, 6.705, 7.325, 30.125, 45, 1234.5, 12345.678, 0.0005, 2.0049999,
            -20, -0.125, 1e-7, 210000, 0.333333, 1 / 3, 99.9995, 170.5, 50.5, float("nan"), float("inf"), None)
    # (lot DH, étape 4, reliquat 38 — décision du bureau du 19/12/2026) l'écrivain du moteur posé (acier.ecriture) : la
    # liaison est STRICTE, signe « − » compris (à l'étape 4, T2, elle comparait au signe près)
    ecarts = [(x, nd, EC.saisie(x, nd), W.C.saisie(x, nd, 3)) for x in vals for nd in (0, 1, 2)
              if EC.saisie(x, nd) != W.C.saisie(x, nd, 3)]
    return not ecarts, ecarts[:4]


def r8_metres():
    """(lot DH, étape 4, R8) ecriture.metres (le moteur et la note) est la copie NOMMÉE de C.metres (l'écran)."""
    vals = (0, 2.005, 2.0, 1.6666667, -0.875, 1234.5, 6.125, 6.0004, 0.0005, 2.675, None, float("nan"), 99999.995)
    ecarts = [(x, EC.metres(x), W.C.metres(x)) for x in vals if EC.metres(x) != W.C.metres(x)]
    return not ecarts, ecarts[:4]


essai("R8 · ecriture.metres (moteur, note) = C.metres (écran) : une copie NOMMÉE, liée valeur par valeur", r8_metres)


def r8_positions():
    """(lot DH, étape 4, R8) un étançon SANS répartiteur saisi à x = 2,005 m : sa position s'écrit telle que saisie, à
    l'écran (le tableau des charges du modèle de la dalle) et dans la note (la charge et le tableau des empreintes)."""
    from outils_gardes import rejeu as RJ  # noqa: E402 — la lecture des gardes, écrite une fois
    e = W.exemple("dalle")
    n = len(W.PS._cas(e)["charges"])
    W._faire(e, (["charges", "+"], "ponctuel"), (["charges", n, "P"], "40"), (["charges", n, "x"], "2,005"),
             (["charges", n, "y"], "1,2"))
    rep = RJ.req("plancher", {"action": "calculer", "etat": e})
    ecr = " ".join(RJ.texte_visible(rep["volets"]).replace("\u00a0", " ").replace("\u202f", " ").split())
    note = _page(e)
    manque = [t for t, ou in (("T1 2,005 m 1,20 m", ecr), ("2,005 · 1,20", note)) if t not in ou]
    jamais = re.findall(r"T1 2,0[01] m|\b2,0[01] · 1,20", ecr + " " + note)
    return not manque and not jamais, (manque, jamais)


essai("R8 · un étançon sans répartiteur saisi à x = 2,005 m : avant « 2,01 m » (le tableau du modèle) et « 2,00 » (la note, "
      "deux décimales) → après « 2,005 m » à l'écran, « 2,005 · 1,20 » dans la note", r8_positions)


essai("K5.3c · ecriture.saisie (moteur, note) = C.saisie(x, nd, 3) (écran) : une copie NOMMÉE, liée valeur par valeur",
      k53c_copie)


def _lu_ecran(e) -> str:
    """Tout ce que l'œil lit à l'écran d'une note — la colonne des cas, le formulaire, le résultat, ses fenêtres, les
    en-têtes et les dessins des vues, les infobulles, les messages : la lecture de la garde des saisies (rejeu.lus)."""
    from outils_gardes import rejeu as RJ  # noqa: E402 — la lecture des gardes, écrite une fois
    rep = RJ.req("plancher", {"action": "calculer", "etat": e})
    t = " ".join(x for _ch, surface, x in RJ.lus(rep) if surface in ("écran", "infobulle", "message"))
    return " ".join(t.replace("\u00a0", " ").replace("\u202f", " ").split())


def _provoque(exemple, *faits):
    e = W.exemple(exemple)
    W._faire(e, *faits)
    return _lu_ecran(e), _page(e)


# (état provoqué, ce que l'écran et la note écrivent ; ce qu'ils n'écrivent plus)
ETATS_K53C = (
    ("dalle, h = 0,2005 m et d = 0,1705 m", "dalle", ((["plancher", "dalle", "h"], "0,2005"), (["plancher", "dalle", "d"], "0,1705")),
     ("h = 200,5 mm", "d = 170,5 mm"), ("h 200,5 mm", "d = 170,5 mm"), (r"\bd = 171 mm", r"\bh = 20[01] mm")),
    ("hourdis, h = 0,2005 m", "hourdis", ((["plancher", "hourdis", "h"], "0,2005"),), (), ("h = 200,5 mm",), (r"\bh = 20[01] mm",)),
    ("hourdis, chape de 0,0505 m", "hourdis", ((["plancher", "hourdis", "chape", "oui"], True),
                                              (["plancher", "hourdis", "chape", "epaisseur"], "0,0505")),
     ("couche de compression 50,5 mm",), ("couche de compression 50,5 mm",), (r"compression 5[01] mm",)),
    ("hourdis, filière de 3,605 m", "hourdis", ((["filieres", 0, "longueur"], "3,605"),), ("L = 3,605 m",),
     ("F1 : HEB 140 3,605 m",), (r"(?:×|140) 3,6[01] m",)),
    ("hourdis, portée L = 7,325 m", "hourdis", ((["plancher", "L"], "7,325"),), ("L = 7,325 m", "· Hourdis · 7,325 m"),
     ("L 7,325 m",), (r"\b7,3[23] m",)),
    ("prédalle à chape durcie, étais à 4,205 m", "predalle",
     ((["plancher", "predalle", "chape_durcie"], True), (["plancher", "predalle", "portee_etayee"], "4,205"),
      (["charges", 0, "x"], "2"), (["charges", 0, "P"], "20")),
     ("portée réduite à 4,205 m",), ("portée réduite à 4,205 m",), (r"réduite à 4,2[01] m",)),
)


def k53c_etats():
    vus = {}
    for nom, ex, faits, a_ecran, a_note, jamais in ETATS_K53C:
        ecr, note = _provoque(ex, *faits)
        manque = [t for t in a_ecran if t not in ecr] + [t for t in a_note if t not in note]
        reste = [m for m in jamais if re.search(m, ecr) or re.search(m, note)]
        if manque or reste:
            vus[nom] = (manque, reste)
    return not vus, vus


essai("K5.3c · une saisie en mètres écrite en millimètres (h, d, chape), une longueur, une portée, l'entraxe des étais : "
      "avant « d = 171 mm » (0,1705 m), « F1 = HEB 140 × 3,60 m » (3,605 m) → après « d = 170,5 mm », « 3,605 m », "
      "à l'écran et dans la note", k53c_etats)

# ------------------------------------------------------------------ PL-E15 · messages en anglais ou trompeurs
print("\n=== PL-E15 · messages lisibles ===")
# (28/12/2026, migration, étape 4 — la suite SUIT : l'essai « ouvrir « {pas du json » » tenait le message d'un fichier JSON
#  illisible ; l'ouverture d'un fichier de l'ancienne application est retirée, le champ avec elle)
essai("PL-E15 · le champ « note/ouvrir » n'existe plus : aucun message de Python ne peut plus en sortir",
      lambda: (lambda m: (bool(m) and "Expecting" not in m and "inconnu" in m, m))(
          W.modifier(W.nouvel_etat(), ["note", "ouvrir"], {"texte": "{pas du json"})))


def ple15_prop():
    e = etancon("5", "3,6", "4,2", (["appuis", 0, "repartiteur"], TOLE), (["plancher", "hourdis", "M_Rd"], "120"))
    W._faire(e, (["proposition", "+"], "1"))
    h = W.resultat(e)["resultat"]
    return "rien à proposer" in h and "0 essais" not in h, ""


essai("PL-E15 · « proposer une filière » sur un cas sans appui en défaut : avant « … sous 100 % (0 essais) » → après « Aucun "
      "appui en défaut : rien à proposer. »", ple15_prop)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, info)
sys.exit(1 if KO else 0)
