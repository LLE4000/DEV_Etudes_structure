# -*- coding: utf-8 -*-
"""Charges sur plancher — les corrections du second audit (23/12/2026) : résistances et partages de charge.

Une section par constat. Chaque contrôle porte l'état du constat, son recalcul À LA MAIN (la docstring : valeurs, formule,
résultat — rien n'y est pris du moteur), ses bornes, et une RELATION générale balayée sur plusieurs états. Chaque contrôle
rougit quand on retire sa correction (essai fait sur une copie détachée du dépôt : docs/plancher/CHARGES_PLANCHER.md § 13).
Un calcul qui lève fait rougir le contrôle qui l'appelle, nommé.

    /usr/bin/python3.12 tests/test_audit2_plancher_moteur.py
"""
import copy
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
from plancher.charges import verification as V  # noqa: E402
from plancher.charges.parametres import Parametres  # noqa: E402
import api_web.plancher as W  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + ("" if cond else f"   [{str(info)[:600]}]"))


def essai(nom, f):
    """Un contrôle dont le calcul peut lever : l'exception le fait rougir, sous son nom. ``f`` rend (condition, info)."""
    try:
        cond, info = f()
    except Exception as ex:  # noqa: BLE001
        cond, info = False, repr(ex)
    chk(nom, bool(cond), info)


def pres(a, b, tol=1e-3):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def lignes(res, fam, morceau=""):
    return [v for v in res.get("verifications", []) if v["famille"] == fam and morceau in v["objet"]]


def note(*saisies):
    """Une note du site, faite par les MÊMES saisies que l'écran."""
    return W._faire(W.nouvel_etat(), *saisies)


def calc(e):
    return W._calculer(e, W._cas(e)).get("res") or {}


def ecran(e):
    """(taux, statut) du résumé de la note, tels que l'écran les écrit."""
    s = W.resultat(e)["resume"]
    return s["taux"], s["statut"]


def nu(h) -> str:
    """Le texte d'un fragment, sans balises, à l'espace ordinaire."""
    return " ".join(re.sub(r"<[^>]+>", " ", h).replace("\u00a0", " ").replace("\u202f", " ").split())


def pages(e) -> list:
    """Le texte de chaque page de la note PDF du cas ouvert (pymupdf), à l'espace ordinaire."""
    import pymupdf  # noqa: E402 — la lecture du PDF par une suite
    pdf = NT.generer_note(e, W._cas(e), {"nom_projet": "Essai", "date": "24/12/2026", "indice": "A"})
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return [" ".join(pg.get_text().split()) for pg in doc]


def etancon(P, x, y, sem="150", k=0):
    return ((["charges", "+"], "ponctuel"), (["charges", k, "P"], P), (["charges", k, "x"], x), (["charges", k, "y"], y),
            (["charges", k, "a"], sem), (["charges", k, "b"], sem))


# ------------------------------------------------------------------ BOIS-01 · prédalle dont la chape n'est pas durcie
print("\n=== BOIS-01 · prédalle sans chape durcie : jamais un taux, quelles que soient les charges ===")
PREDALLE = ((["plancher", "type"], "predalle"), (["plancher", "L"], "4"), (["plancher", "predalle", "As_inf"], "785"))
FRAICHE = ((["plancher", "predalle", "chape_durcie"], False),)
ETAIS = ((["plancher", "predalle", "portee_etayee"], "1,5"),)


def stock(q, *plus):
    return ((["charges", "+"], "surfacique"), (["charges", 0, "q"], q)) + plus


def b01_etats():
    """À ce stade, seule la peau préfabriquée de 60 mm travaille (d ≈ 40 mm, As 785 mm²/m, C30/37 : αb = 12,96, μ = 0,1709) :
    par la méthode du module elle-même, min(12,96 × 0,1709 × 1000 × 40² / 10⁶ ; 785 × 500/1,15 × 0,9 × 40 / 10⁶) =
    min(3,54 ; 12,29) = 3,54 kN·m/m, pour 6 × 4²/8 = 12,0 kN·m/m sous le béton frais et 1 kN/m² — et non les
    52,2 kN·m/m de la dalle finie (785 × 434,8 × 0,9 × 170 / 10⁶). L'étude (§ 3.3) : pas de calcul."""
    vus = {}
    for q in (None, "0", "5", "20"):
        for etais in ((), ETAIS):
            dans_la_travee = ((["charges", 0, "x0"], "0"), (["charges", 0, "lx"], "1,4")) if q is not None and etais else ()
            e = note(*PREDALLE, *FRAICHE, *etais, *(stock(q, *dans_la_travee) if q is not None else ()))
            r, t = calc(e), ecran(e)
            vus[(q, bool(etais))] = (r.get("statut"), r.get("taux_max"), len(r.get("elements", [])), t)
    return all(s == "refus" and tm is None and n == 0 and t[0] is None and t[1] == "À compléter" for s, tm, n, t in vus.values()), vus


essai("BOIS-01 · chape non durcie, sans charge ou sous un stock de 0 à 20 kN/m², avec et sans étais : avant « Conforme · 23 % » "
      "à « · 42 % » (M_adm de la dalle finie, 52,2 kN·m/m) → après aucun taux, un refus", b01_etats)


def b01_message():
    e = note(*PREDALLE, *FRAICHE, *stock("5"))
    h = nu(W.resultat(e)["resultat"])
    p1, p2 = pages(e)
    return ("tables d'étaiement du fabricant" in h and "ne garder que des stocks" not in h and "HORS PÉRIMÈTRE" in p1 and "CONFORME" not in p1
            and "avant durcissement de la chape, pas de calcul" in p2 and "charges surfaciques de bétonnage" not in p2, (h[:400], p1[:200]))


essai("BOIS-01 · l'écran renvoie aux tables d'étaiement sans conseiller de ne garder que des stocks ; la note : avant « CONFORME · η max "
      "42 % » → après « HORS PÉRIMÈTRE », et la méthode dit « pas de calcul »", b01_message)


def b01_case():
    """La relation : cocher ou décocher « Chape durcie » ne peut jamais rendre le même résultat chiffré."""
    memes = []
    for plus in ((), stock("5"), stock("0"), etancon("20", "2", "4,8")):
        durcie, fraiche = calc(note(*PREDALLE, *plus)), calc(note(*PREDALLE, *FRAICHE, *plus))
        if durcie.get("taux_max") is None or durcie.get("taux_max") == fraiche.get("taux_max"):
            memes.append((len(plus), durcie.get("taux_max"), fraiche.get("taux_max")))
    return not memes, memes


essai("BOIS-01 · relation : la case « Chape durcie » change toujours le résultat (avant : les mêmes nombres, cochée ou non)", b01_case)


# ------------------------------------------------------------------ BOIS-02 · filière posée dans le sens porteur
print("\n=== BOIS-02 · filière dans le sens porteur : elle ne répartit pas la flexion du plancher ===")
ERGON = " · Ergon 2018"


def hourdis(L, type_, *plus):
    return ((["plancher", "L"], L), (["plancher", "hourdis", "type_cat"], type_ + ERGON)) + plus


def filiere(nom, longueur, x, y, sens="y", appui=0, k=0):
    return ((["appuis", appui, "repartiteur"], "filiere:nouvelle"), (["filieres", k, "nom"], nom), (["filieres", k, "orientation"], sens),
            (["filieres", k, "longueur"], longueur), (["filieres", k, "x"], x), (["filieres", k, "y"], y))


def h4(r):
    return next(e for e in r["elements"] if e["nom"] == "H4")


def b02_hourdis():
    """SP 200-5-2X (g = 2,78 kN/m², M_Rd = 134 kN·m), L = 7,2 m, 1 kN/m² présent : w_Ed = (1,35 × 2,78 + 1,5) × 1,2 = 6,304 kN/m,
    M_w = 6,304 × 7,2²/8 = 40,85 kN·m. Étançon de 40 kN à mi-portée : P·L/4 = 72 kN·m, M_Ed = 40,85 + 1,5 × 72 = 148,85 kN·m,
    111,1 %. L'étalement uniforme sur 7,2 m (P·L/8 = 36) demanderait au profilé γQ·P·l/8 = 54 kN·m ; une IPE 80 en vaut 4,7."""
    vus = {}
    for profil, longueur in (("IPE 80", "7,2"), ("HEB 140", "7,2"), ("HEB 300", "7,2"), ("IPE 80", "3,6")):
        r = calc(note(*hourdis("7,2", "SP 200-5-2X"), *etancon("40", "3,6", "4,2"), *filiere(profil, longueur, "3,6", "4,2", "x")))
        vus[(profil, longueur)] = (h4(r)["M_max"], r["taux_max"], r["statut"])
    return all(pres(m, 148.85, 1e-4) and pres(t, 148.85 / 134.0, 1e-4) and s == "nok" for m, t, s in vus.values()), vus


essai("BOIS-02 · SP 200-5-2X, 40 kN à mi-portée sur une filière dans le sens porteur (IPE 80, HEB 140, HEB 300) : avant M_Ed 94,9 kN·m, "
      "« Conforme · 71 % » → après 148,9 kN·m, 111 %, non conforme", b02_hourdis)


def b02_predalle():
    """Prédalle h 0,20, d 0,17, L 6 m, As 1 570, k = 2,5, étançon de 80 kN en (3 ; 4,8), sur le joint : b_m plafonnée à 2,40 m,
    M = (25 × 0,20 + 1) × 6²/8 + 80 × 6/4/2,40 = 27 + 50 = 77 kN·m/m ; M_adm = 12,96 × 0,1709 × 1000 × 170²/10⁶ = 64,0 : 120,3 %."""
    base = ((["plancher", "type"], "predalle"), (["plancher", "L"], "6"), (["plancher", "predalle", "As_inf"], "1570"),
            (["params", "k_flexion_heft240"], "2,5"), *etancon("80", "3", "4,8"))
    r = calc(note(*base, *filiere("IPE 80", "6", "3", "4,8", "x")))
    fl = lignes(r, "flexion")[0]
    return pres(fl["E"], 77.0, 1e-9) and pres(fl["taux"], 77.0 / (12.96 * 0.1709 * 28.9), 1e-4) and r["statut"] == "nok", (fl["E"], fl["taux"])


essai("BOIS-02 · prédalle L 6 m, 80 kN sur une IPE 80 de 6 m dans le sens porteur : avant « Conforme · 84 % » → après 77,0 kN·m/m, 120 %, "
      "comme sans filière", b02_predalle)


def b02_relation():
    """La relation : une filière dans le sens porteur, aussi souple ou aussi raide qu'on veut, où que soit la charge, rend la flexion
    et le tranchant de la même charge posée directement, sur une semelle de la largeur du profilé. Et jamais moins que le contact
    de deux poutres (mêmes courbures) : M_plancher = (P·L/4)/(1 + EI_f/EI_plancher)."""
    ecarts = []
    planchers = (M.Hourdis(nom="H", L=7.2, n_elements=8, g=2.78, q_presentes=1.0, M_Rd=134.0, V_Rd=96.0, I=6.99e-4, E=38000.0, p_loc_adm=9.0),
                 M.DalleBA(nom="D", L=6.0, largeur=9.6, h=0.20, d=0.17, As_inf=1570.0, q_presentes=1.0),
                 M.Predalle(nom="P", L=6.0, largeur=9.6, h=0.20, d=0.17, As_inf=1570.0, joints_armes=False))
    p = Parametres(k_flexion_heft240=2.5)
    for pl in planchers:
        for profil in ("IPE 80", "HEB 140", "HEB 300"):
            for x, longueur in ((0.4 * pl.L, 0.5 * pl.L), (pl.L / 2, pl.L), (0.9, 1.2)):
                f = BIB.filiere_profil(profil, longueur, x if longueur < pl.L else pl.L / 2, 4.2, orientation="x", refs=["E"])
                e = M.Empreinte("E", x, 4.2, 0.15, 0.15, 40.0)
                direct = V.verifier(pl, [M.Empreinte("E", x, 4.2, 0.15, f.b_semelle, 40.0)], {}, p)
                avec = V.verifier(pl, [e], {"E": f}, p)
                for fam in ("flexion", "tranchant"):
                    a, b = (max(v["E"] for v in lignes(r, fam)) for r in (avec, direct))
                    if not pres(a, b, 1e-9):
                        ecarts.append((pl.nom, profil, x, fam, a, b))
                if pl.nom == "H" and x == pl.L / 2:
                    contact = 40.0 * pl.L / 4 / (1 + f.EI / pl.EI_element(0))
                    if h4(avec)["M_Q"] - 1.2 * pl.L ** 2 / 8 < contact - 1e-9:
                        ecarts.append((profil, "sous le contact de deux poutres"))
    return not ecarts, ecarts[:3]


essai("BOIS-02 · relation : hourdis, dalle et prédalle × trois profilés × trois positions — flexion et tranchant de la charge sans filière, "
      "jamais moins que le contact de deux poutres", b02_relation)


def b02_local():
    """IPE 80 (W_el = 20,03 cm³, f_y 235) : M_Rd = 4,71 kN·m. Étançon de 90 kN, semelle 150 : F_d = 135 kN,
    c = (2 × 4,71 + √(4 × 4,71² + 2 × 135 × 4,71 × 0,15))/135 = (9,41 + 16,71)/135 = 0,1935 m, a + 2c = 537 mm. Dalle d = 170 :
    u1 = 2 × (537 + 46) + 4π × 170 = 3 302 mm, v_Ed = 135 000/(3 302 × 170) = 0,2405 N/mm² ; As 3 000, ρl = 0,01765 × √0,2 = 0,00789,
    v_Rd,c = 0,12 × 2 × (100 × 0,00789 × 30)^(1/3) = 0,689 : 34,9 % — et non 9 % sur les 5 000 mm du profilé."""
    d = M.DalleBA(nom="D", L=5.0, largeur=9.6, h=0.20, d=0.17, As_inf=3000.0)
    f = BIB.filiere_profil("IPE 80", 5.0, 2.5, 4.8, orientation="x", refs=["E"])
    r = V.verifier(d, [M.Empreinte("E", 2.5, 4.8, 0.15, 0.15, 90.0)], {"E": f}, Parametres(k_flexion_heft240=2.5))
    po, li = lignes(r, "local", "poinçonnement sous")[0], lignes(r, "filiere")[0]
    return pres(li["a_eff"], 537.0, 2e-3) and pres(po["taux"], 0.349, 5e-3), (li["a_eff"], po["taux"])


essai("BOIS-02 · dalle, 90 kN sur une IPE 80 de 5 m : poinçonnement jugé avant sur 5 000 mm (9 %) → après sur ce que le profilé étale, "
      "537 mm (35 %)", b02_local)


def b02_bornes():
    """La longueur étalée ne dépasse ni le profilé ni la portée symétrique autour de la charge : semelle au bout d'une filière,
    c_max = 0 ; et elle grandit avec le profilé, diminue avec la charge. Une charge dont l'axe n'est pas sur le profilé est refusée."""
    d = M.DalleBA(nom="D", L=5.0, largeur=9.6, h=0.20, d=0.17, As_inf=3000.0)

    def a_eff(profil, P, x=2.5, longueur=3.0, y=4.8):
        f = BIB.filiere_profil(profil, longueur, 2.5, 4.8, orientation="x", refs=["E"])
        r = V.verifier(d, [M.Empreinte("E", x, y, 0.15, 0.15, P)], {"E": f}, Parametres())
        return lignes(r, "filiere")[0]["a_eff"] if r["statut"] != "refus" else r["message"]
    suite = [a_eff(n, 60.0) for n in ("IPE 80", "IPE 120", "IPE 200", "HEB 300")]
    charge = [a_eff("IPE 120", P) for P in (20.0, 60.0, 200.0)]
    bout, dehors, nulle = a_eff("HEB 300", 60.0, x=1.075), a_eff("HEB 300", 60.0, x=0.95), a_eff("HEB 300", 0.0)
    return (suite == sorted(suite) and suite[-1] <= 3000.0 + 1e-6 and charge == sorted(charge, reverse=True) and pres(bout, 150.0, 1e-6)
            and "n'est pas sur le profilé" in str(dehors) and pres(nulle, 3000.0, 1e-9), (suite, charge, bout, dehors, nulle))


essai("BOIS-02 · bornes : la longueur étalée croît avec le profilé, décroît avec la charge, s'arrête au bout de la filière ; une charge dont "
      "l'axe est hors du profilé est un refus", b02_bornes)


def b02_textes():
    e = note(*hourdis("7,2", "SP 200-5-2X"), *etancon("40", "3,6", "4,2"), *filiere("IPE 80", "7,2", "3,6", "4,2", "x"))
    v = nu(W.resultat(e)["volets"])
    p1, p2 = pages(e)
    return ("a eff = a + 2·min(c ; c max ) = 150 + 2 × 376,42 = 903 mm" in v and "hypothèse rigide" not in v + p1 + p2
            and "elle ne répartit pas la flexion du plancher" in p2, v[v.find("Filières cas"):][:900])


essai("BOIS-02 · la fenêtre « Filières » écrit c, c_max et a + 2c avec leurs valeurs ; la méthode et la note ne parlent plus d'« hypothèse "
      "rigide »", b02_textes)


# ------------------------------------------------------------------ BOIS-20 · filière en travers et parts de l'annexe C
print("\n=== BOIS-20 · une charge passée par une filière en travers ne passe plus par les parts de l'annexe C ===")
PARTS = ((["plancher", "hourdis", "parts_annexe_C"], "0:0,5 ; 1:0,25"),)


def portee(r, nom="H4"):
    """La charge concentrée (kN) que porte un élément, et ses références."""
    e = next(e for e in r["elements"] if e["nom"] == nom)
    return sum(P for _, P, _ in e["charges"]), sorted({o for *_, o in e["charges"]})


def b20_etat():
    """SP 200-6X (E 38 214, I 6,3·10⁻⁴ m⁴, M_Rd 76), L = 7,2 m, HEB 140 × 3,6 m (EI_f = 210·10⁶ × 1 509·10⁻⁸ = 3 169,5 kN·m²) sur H3,
    H4, H5, étançon de 34 kN sur H4. Un ressort par hourdis à mi-portée : k = 48·E·I/L³ = 48 × 24 074,8/373,25 = 3 096,0 kN/m. Méthode
    des forces, une inconnue : R_4 = P·β/(1 + β), β = 1/2 + k·a³/(6·EI_f) = 0,5 + 3 096,0 × 1,728/19 016,8 = 0,7813, R_4 = 34 × 0,4386
    = 14,913 kN. L'étude (§ 4.2) : H4 reçoit CETTE réaction, sans nouvelle répartition. M_Q = 1,2 × 7,2²/8 + 14,913 × 7,2/4 = 34,62 ;
    M_Ed = 1,35 × 1,2 × 2,78 × 7,2²/8 + 1,5 × 34,62 = 29,18 + 51,93 = 81,1 kN·m : 106,7 %."""
    e = note(*hourdis("7,2", "SP 200-6X"), *PARTS, *etancon("34", "3,6", "4,2", "300"), *filiere("HEB 140", "3,6", "3,6", "4,2"))
    r = calc(e)
    P, refs = portee(r)
    return (pres(P, 14.913, 1e-4) and len(refs) == 1 and pres(h4(r)["M_Q"], 34.62, 1e-3) and h4(r)["taux_M"] >= 1.067
            and ecran(e)[1] == "Non conforme" and not lignes(r, "joint")), (P, refs, h4(r)["M_Q"], h4(r)["taux_M"], ecran(e))


essai("BOIS-20 · SP 200-6X, 34 kN sur HEB 140 en travers, parts « 0:0,5 ; 1:0,25 » : avant H4 porte 12,2 kN, « Conforme, attention · 97 % » "
      "→ après 14,9 kN, 107 %, non conforme, aucun joint chargé", b20_etat)


def b20_relation():
    """La relation : avec une filière en travers, saisir ou effacer les parts C.1 ne change RIEN (efforts, taux, joints), quels que
    soient le hourdis, le profilé, la place et les parts ; la même charge posée directement, ou sur une filière dans le sens porteur
    (elle reste sur son élément), se partage toujours : H4 en garde la moitié."""
    ecarts = []
    for M_Rd, I, E in ((76.0, 6.3e-4, 38214.0), (134.0, 6.99e-4, 38000.0), (188.0, 1.35e-3, 38000.0)):
        h = dict(nom="H", L=7.2, n_elements=8, g=2.78, q_presentes=1.0, M_Rd=M_Rd, V_Rd=96.0, I=I, E=E, p_loc_adm=9.0)
        for parts in ({0: 0.5, 1: 0.25}, {0: 0.4, 1: 0.2, 2: 0.1}):
            nus, avec = M.Hourdis(**h), M.Hourdis(parts_annexe_C=parts, **h)
            for profil in ("HEB 100", "HEB 140", "IPE 240"):
                for x, y in ((3.6, 4.2), (1.2, 4.8), (5.0, 1.8)):
                    f = BIB.filiere_profil(profil, 3.6, x, y, orientation="y", refs=["E"])
                    a, b = (V.verifier(pl, [M.Empreinte("E", x, y, 0.3, 0.3, 40.0)], {"E": f}, Parametres(part_tranchant_element=0.7))
                            for pl in (nus, avec))
                    if a["statut"] == "refus" or lignes(b, "joint") or any(
                            u["charges"] != v["charges"] or any(u[k] != v[k] for k in ("M_max", "V_A", "V_B", "taux"))
                            for u, v in zip(a["elements"], b["elements"])):
                        ecarts.append((profil, parts, x, y))
        moitie = M.Hourdis(parts_annexe_C={0: 0.5, 1: 0.25}, **h)
        charge = M.Empreinte("E", 3.6, 4.2, 0.3, 0.3, 40.0)
        fx = BIB.filiere_profil("HEB 140", 3.6, 3.6, 4.2, orientation="x", refs=["E"])
        for reps in ({}, {"E": fx}):
            if not pres(portee(V.verifier(moitie, [charge], reps))[0], 20.0, 1e-9):
                ecarts.append(("charge posée directement", bool(reps)))
    return not ecarts, ecarts[:3]


essai("BOIS-20 · relation : trois hourdis × trois profilés × trois places — saisir ou effacer les parts ne change rien sous une filière en "
      "travers ; une charge posée sans elle se partage toujours", b20_relation)


def b20_melange():
    """Superposition : un étançon sur filière et un autre posé directement sur le même hourdis — H4 porte la réaction entière de la
    filière plus la moitié de l'étançon direct. Et la fenêtre de H4 dit, à 70 % de part du tranchant, que la réaction reste entière
    quand toute la charge de l'élément vient de la filière."""
    h = dict(nom="H", L=7.2, n_elements=8, g=2.78, q_presentes=1.0, M_Rd=134.0, V_Rd=96.0, I=6.99e-4, E=38000.0, p_loc_adm=9.0,
             parts_annexe_C={0: 0.5, 1: 0.25})
    f = BIB.filiere_profil("HEB 140", 3.6, 3.6, 4.2, orientation="y", refs=["E1"])
    e1, e2 = M.Empreinte("E1", 3.6, 4.2, 0.3, 0.3, 40.0), M.Empreinte("E2", 2.0, 4.2, 0.3, 0.3, 30.0)
    seule, ensemble = (portee(V.verifier(M.Hourdis(**h), ch, {"E1": f}))[0] for ch in ([e1], [e1, e2]))
    e = note(*hourdis("7,2", "SP 200-6X"), *PARTS, (["params", "part_tranchant_element"], "0,7"), *etancon("30", "3,6", "4,2", "300"),
             *filiere("HEB 140", "3,6", "3,6", "4,2"))
    v, p2 = nu(W.resultat(e)["volets"]), pages(e)[1]
    dit = "sans voisin ou charge sur filière en travers) : la réaction d'appui de chaque charge concentrée reste entière (100 %)"
    return (pres(ensemble - seule, 15.0, 1e-9) and dit in v and "restants passent aux voisins" not in v
            and "Ces parts ne s'appliquent qu'aux charges posées sans filière en travers" in p2), (seule, ensemble, dit in v)


essai("BOIS-20 · une charge sur filière et une charge directe se superposent (réaction entière + moitié) ; la fenêtre et la méthode le disent",
      b20_melange)


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, str(info)[:300])
sys.exit(1 if KO else 0)
