# -*- coding: utf-8 -*-
"""Charges sur plancher — les corrections du second audit (23/12/2026) : résistances et partages de charge.

Une section par constat. Chaque contrôle porte l'état du constat, son recalcul À LA MAIN (la docstring : valeurs, formule,
résultat — rien n'y est pris du moteur), ses bornes, et une RELATION générale balayée sur plusieurs états. Chaque contrôle
rougit quand on retire sa correction (essai fait sur une copie détachée du dépôt : docs/plancher/CHARGES_PLANCHER.md § 13).
Un calcul qui lève fait rougir le contrôle qui l'appelle, nommé.

    /usr/bin/python3.12 tests/test_audit2_plancher_moteur.py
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
from plancher.charges import operations as OP  # noqa: E402
from plancher.charges import verification as V  # noqa: E402
from plancher.charges.parametres import Parametres  # noqa: E402
import api_web.plancher as W  # noqa: E402
import compositions_dessin as CD  # noqa: E402
from outils_gardes import lu_ecran as LU  # noqa: E402
from note_cas_outils import texte_du_cas  # noqa: E402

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
    return W._calculer(e, W.PS._cas(e)).get("res") or {}


def ecran(e):
    """(taux, statut) du résumé de la note, tels que l'écran les écrit."""
    s = W.resultat(e)["resume"]
    return s["taux"], s["statut"]


def nu(h) -> str:
    """Le texte d'un fragment, sans balises, à l'espace ordinaire."""
    return " ".join(re.sub(r"<[^>]+>", " ", h).replace("\u00a0", " ").replace("\u202f", " ").split())


def pages(e) -> list:
    """[ce que la note PDF du cas ouvert écrit après sa couverture, la vue « Méthode » de l'écran], à l'espace ordinaire. (01/01/2027 — la suite
    SUIT la note A3 : une page, qui tait la méthode ; une phrase de méthode se lit à l'écran.)"""
    return [texte_du_cas(NT.generer_note(e, W.PS._cas(e), {"nom_projet": "Essai", "date": "24/12/2026", "indice": "A"})),
            next(nu(v["svg"]) for v in W.resultat(e)["vues"] if v["cle"] == "methode")]


def ecrit(phrase: str, page: str) -> bool:
    """La phrase du moteur se lit dans la page de la note, à la notation près. (Réunion de l'étape 5, 26/12/2026 — la suite SUIT : la note
    COMPOSE ses symboles, « V_Rd » s'imprime V avec son indice et se relit « VRd », un nombre a l'espace de ses milliers ; la phrase et la
    page se comparent sans l'indice ni les blancs, ``lu_ecran.sans_notation``.)"""
    return LU.sans_notation(phrase) in LU.sans_notation(page)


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
            and "tables d'étaiement du fabricant" in p1 and "avant durcissement de la chape, pas de calcul" in p2 and "charges surfaciques de bétonnage" not in p2, (h[:400], p1[:200]))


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
    111,1 %. L'étalement uniforme sur 7,2 m (P·L/8 = 36) demanderait au profilé γQ·P·l/8 = 54 kN·m ; une IPE 80 en vaut 4,7.
    S'y ajoute le poids du profilé (BOIS-22), réparti sur sa longueur l : 1,35·G·(L/4 − l/8), G = A·l·77 kN/m³ — IPE 80 (7,64 cm²) de
    7,2 m : 0,424 kN, 0,51 kN·m ; HEB 140 (43,0 cm²) : 2,38 kN, 2,89 ; HEB 300 (149 cm²) : 8,27 kN, 10,05 ; IPE 80 de 3,6 m : 0,39."""
    vus = {}
    for profil, longueur, G in (("IPE 80", 7.2, 0.424), ("HEB 140", 7.2, 2.382), ("HEB 300", 7.2, 8.269), ("IPE 80", 3.6, 0.212)):
        r = calc(note(*hourdis("7,2", "SP 200-5-2X"), *etancon("40", "3,6", "4,2"), *filiere(profil, str(longueur), "3,6", "4,2", "x")))
        vus[(profil, longueur)] = (h4(r)["M_max"], 148.85 + 1.35 * G * (7.2 / 4 - longueur / 8), h4(r)["M_Q"], r["taux_max"], r["statut"])
    return all(pres(m, att, 2e-4) and pres(mq, 1.2 * 7.2 ** 2 / 8 + 72.0, 1e-6) and pres(t, att / 134.0, 2e-4) and s == "nok"
               for m, att, mq, t, s in vus.values()), vus


essai("BOIS-02 · SP 200-5-2X, 40 kN à mi-portée sur une filière dans le sens porteur (IPE 80, HEB 140, HEB 300) : avant M_Ed 94,9 kN·m, "
      "« Conforme · 71 % » → après 148,9 kN·m sans le poids du profilé, 111 à 119 % avec lui, non conforme", b02_hourdis)


def b02_predalle():
    """Prédalle h 0,20, d 0,17, L 6 m, As 1 570, k = 2,5, étançon de 80 kN en (3 ; 4,8), sur le joint : b_m plafonnée à 2,40 m,
    M = (25 × 0,20 + 1) × 6²/8 + 80 × 6/4/2,40 = 27 + 50 = 77 kN·m/m ; M_adm = 12,96 × 0,1709 × 1000 × 170²/10⁶ = 64,0 : 120,3 %.
    Le poids de l'IPE 80 (0,0589 kN/m, BOIS-22) ajoute 0,0589 × 6²/8/2,40 = 0,11, un peu plus près des appuis où b_m est moindre."""
    base = ((["plancher", "type"], "predalle"), (["plancher", "L"], "6"), (["plancher", "predalle", "As_inf"], "1570"),
            (["params", "k_flexion_heft240"], "2,5"), *etancon("80", "3", "4,8"))
    r = calc(note(*base, *filiere("IPE 80", "6", "3", "4,8", "x")))
    fl = lignes(r, "flexion")[0]
    return 77.11 <= fl["E"] <= 77.13 and pres(fl["taux"], fl["E"] / (12.96 * 0.1709 * 28.9), 1e-4) and r["statut"] == "nok", (fl["E"], fl["taux"])


essai("BOIS-02 · prédalle L 6 m, 80 kN sur une IPE 80 de 6 m dans le sens porteur : avant « Conforme · 84 % » → après 77,1 kN·m/m, 120 %, "
      "comme sans filière (77,0) plus son poids", b02_predalle)


def b02_relation():
    """La relation : une filière dans le sens porteur, aussi souple ou aussi raide qu'on veut, où que soit la charge, rend la flexion
    et le tranchant de la même charge posée directement, sur une semelle de la largeur du profilé (sans son propre poids, masse 0 :
    BOIS-22 le juge). Et jamais moins que le contact de deux poutres (mêmes courbures) : M_plancher = (P·L/4)/(1 + EI_f/EI_plancher)."""
    ecarts = []
    planchers = (M.Hourdis(nom="H", L=7.2, n_elements=8, g=2.78, q_presentes=1.0, M_Rd=134.0, V_Rd=96.0, I=6.99e-4, E=38000.0, p_loc_adm=9.0),
                 M.DalleBA(nom="D", L=6.0, largeur=9.6, h=0.20, d=0.17, As_inf=1570.0, q_presentes=1.0),
                 M.Predalle(nom="P", L=6.0, largeur=9.6, h=0.20, d=0.17, As_inf=1570.0, joints_armes=False))
    p = Parametres(k_flexion_heft240=2.5)
    for pl in planchers:
        for profil in ("IPE 80", "HEB 140", "HEB 300"):
            for x, longueur in ((0.4 * pl.L, 0.5 * pl.L), (pl.L / 2, pl.L), (0.9, 1.2)):
                f = BIB.filiere_profil(profil, longueur, x if longueur < pl.L else pl.L / 2, 4.2, orientation="x", refs=["E"])
                f.masse = 0.0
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
    c_max = 0 ; et elle grandit avec le profilé, diminue avec la charge. Une charge dont l'axe n'est pas sur le profilé est refusée ; à 0,05 m
    de l'axe d'une HEB 300, la semelle n'est comptée que symétrique autour d'elle : 2 × (0,15 − 0,05) = 0,20 m, et non 0,30."""
    d = M.DalleBA(nom="D", L=5.0, largeur=9.6, h=0.20, d=0.17, As_inf=3000.0)

    def a_eff(profil, P, x=2.5, longueur=3.0, y=4.8):
        f = BIB.filiere_profil(profil, longueur, 2.5, 4.8, orientation="x", refs=["E"])
        r = V.verifier(d, [M.Empreinte("E", x, y, 0.15, 0.15, P)], {"E": f}, Parametres())
        return lignes(r, "filiere")[0]["a_eff"] if r["statut"] != "refus" else r["message"]
    suite = [a_eff(n, 60.0) for n in ("IPE 80", "IPE 120", "IPE 200", "HEB 300")]
    charge = [a_eff("IPE 120", P) for P in (20.0, 60.0, 200.0)]
    bout, dehors, nulle = a_eff("HEB 300", 60.0, x=1.075), a_eff("HEB 300", 60.0, x=0.95), a_eff("HEB 300", 0.0)
    decalee = V.verifier(d, [M.Empreinte("E", 2.5, 4.85, 0.15, 0.15, 60.0)],
                         {"E": BIB.filiere_profil("HEB 300", 3.0, 2.5, 4.8, orientation="x", refs=["E"])}, Parametres())["patches"][0]["b"]
    return (pres(decalee, 0.20, 1e-9) and suite == sorted(suite) and suite[-1] <= 3000.0 + 1e-6 and charge == sorted(charge, reverse=True) and pres(bout, 150.0, 1e-6)
            and "hors de la filière" in str(dehors) and pres(nulle, 3000.0, 1e-9), (suite, charge, bout, dehors, nulle, decalee))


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
    v, (p1, p2) = nu(W.resultat(e)["volets"]), pages(e)
    dit = "sans voisin ou charge sur filière en travers) : la réaction d'appui de chaque charge concentrée reste entière (100 %)"
    return (pres(ensemble - seule, 15.0, 1e-9) and dit in v and "restants passent aux voisins" not in v
            and "Ces parts ne s'appliquent qu'aux charges posées sans filière en travers" in p2
            and "Les parts C.1 ne s'appliquent pas aux charges posées sur une filière en travers, qui les a déjà partagées." in p1), (seule, ensemble, dit in v, p1[:1500])


essai("BOIS-20 · une charge sur filière et une charge directe se superposent (réaction entière + moitié) ; la fenêtre et la méthode le disent",
      b20_melange)


# ------------------------------------------------------------------ BOIS-03 · tranchant d'un hourdis en zone fissurée
print("\n=== BOIS-03 · la V_Rd du catalogue ne vaut qu'en zone non fissurée : une ligne le dit sous une charge concentrée ===")
TOLE = ((["appuis", 0, "repartiteur"], "plateau:Tôle acier S235 · 600 × 600 × 30"),)


def b03_etats():
    """SP 320-6 (g 4,12, M_Rd 233, V_Rd 173), L = 9 m, 1 kN/m² : w_Ed = (1,35 × 4,12 + 1,5) × 1,2 = 8,474 kN/m. Étançon de 95 kN en
    x = 1,5 m : R_A = 95 × 7,5/9 = 79,17 kN. Sous la charge, M_Ed = 8,474 × 1,5 × 7,5/2 + 1,5 × 79,17 × 1,5 = 47,67 + 178,13 =
    225,8 kN·m > 0,54 × 233 = 125,8 ; V_Ed = 8,474 × (4,5 − 1,5) + 1,5 × 79,17 = 25,42 + 118,75 = 144,2 kN > 0,43 × 173 = 74,4. La
    résistance (6.2.a) n'y est que de 97 à 104 kN (pertes de 25 à 10 %) : 139 à 149 %. Même chose sur SP 400-7, 120 kN en x = 1,8 m.
    La tôle de 600 × 600 × 30 (84,8 kg, 0,832 kN, BOIS-22) ajoute 1,35 × 0,832 × 7,5/9 = 0,94 kN et 0,94 × 1,5 = 1,40 kN·m."""
    vus = {}
    for type_, L, P, x in (("SP 320-6", "9", "95", "1,5"), ("SP 400-7", "10", "120", "1,8")):
        e = note(*hourdis(L, type_), *etancon(P, x, "4,2", "300"), *TOLE)
        r, p1 = calc(e), pages(e)[0]
        zf = lignes(r, "zone_fissuree")
        vus[type_] = ([v["objet"] for v in zf], round(r["taux_max"], 3), ecran(e), round(zf[0]["E"], 1) if zf else None,
                      round(zf[0]["M_Ed"], 1) if zf else None, "À VÉRIFIER" in p1 and "CONFORME" not in p1 and "tranchant en zone fissurée non vérifié" in p1)
    a, b = vus["SP 320-6"], vus["SP 400-7"]
    return (a[0] == b[0] == ["H4"] and a[2][1] == b[2][1] == "À vérifier" and a[1] <= 1 and b[1] <= 1 and a[5] and b[5]
            and pres(a[3], 145.1, 1e-3) and pres(a[4], 227.2, 1e-3)), vus


essai("BOIS-03 · SP 320-6 (95 kN en x 1,5) et SP 400-7 (120 kN en x 1,8) : avant « Conforme, attention · 97 % », sans un mot → après « À "
      "vérifier », à l'écran et dans la note", b03_etats)


def b03_sans():
    """Pas de ligne sous une charge répartie seule (charges présentes, ou un stock sur toute la portée), ni sous la même charge à
    mi-portée : là, V_Ed = 1,5 × 41/2 = 30,8 kN < 74,4 ; ni quand l'élément n'est pas fissuré (85 kN à 0,30 m de l'appui :
    M_Ed = 8,474 × 0,3 × 8,7/2 + 1,5 × 85 × 0,3 × 8,7/9 = 11,1 + 37,0 = 48,0 kN·m < 125,8), ni en dalle."""
    vus = {}
    for nom, plus in (("répartie", ((["plancher", "q_presentes"], "8,5"),)),
                      ("stock", ((["charges", "+"], "surfacique"), (["charges", 0, "x0"], "0"), (["charges", 0, "lx"], "9"), (["charges", 0, "y0"], "3,6"),
                                 (["charges", 0, "ly"], "1,2"), (["charges", 0, "q"], "7"))),
                      ("mi-portée", etancon("41", "4,5", "4,2", "300") + TOLE), ("près de l'appui", etancon("85", "0,3", "4,2", "300") + TOLE)):
        r = calc(note(*hourdis("9", "SP 320-6"), *plus))
        vus[nom] = (round(r["taux_max"], 2), r["statut"], [v["objet"] for v in lignes(r, "zone_fissuree")])
    d = calc(note((["plancher", "type"], "dalle"), (["plancher", "dalle", "As_inf"], "2000"), *etancon("60", "1,5", "4,8")))
    return all(not v[2] and v[1] == "attention" and v[0] > 0.9 for v in vus.values()) and not d["a_verifier"], vus


essai("BOIS-03 · même hourdis sous charge répartie seule, sous un stock sur toute la portée, à mi-portée, ou tout près de l'appui : pas de ligne",
      b03_sans)


def b03_bornes():
    """Les deux limites, à leur valeur exacte : M_cr saisi remplace 0,54·M_Rd (225,8 kN·m sous la charge : une ligne avec M_cr = 225,
    aucune avec 227) ; V_Ed > 0,43·V_Rd (144,2 kN : une ligne avec V_Rd = 335, 0,43 × 335 = 144,05 ; aucune avec 336, 144,5)."""
    def nb_lignes(**k):
        h = M.Hourdis(**{**dict(nom="H", L=9.0, n_elements=8, h=0.32, g=4.12, q_presentes=1.0, M_Rd=233.0, V_Rd=173.0, p_loc_adm=9.0), **k})
        return len(lignes(V.verifier(h, [M.Empreinte("E", 1.5, 4.2, 0.3, 0.3, 95.0)]), "zone_fissuree"))
    vus = [nb_lignes(M_cr=225.0), nb_lignes(M_cr=227.0), nb_lignes(V_Rd=335.0), nb_lignes(V_Rd=336.0), nb_lignes(M_Rd=418.0), nb_lignes(M_Rd=419.0)]
    miroir = V.verifier(M.Hourdis(nom="H", L=9.0, n_elements=8, h=0.32, g=4.12, q_presentes=1.0, M_Rd=233.0, V_Rd=173.0, p_loc_adm=9.0),
                        [M.Empreinte("E", 7.5, 4.2, 0.3, 0.3, 95.0)])
    v = lignes(miroir, "zone_fissuree")
    return vus == [1, 0, 1, 0, 1, 0] and len(v) == 1 and v[0]["cote"] == "B" and pres(v[0]["E"], 144.17, 1e-4), (vus, v)


essai("BOIS-03 · bornes : M_cr saisi, ou 0,54·M_Rd ; 0,43·V_Rd ; et la symétrie (95 kN à 1,5 m de l'appui B : le même effort tranchant)", b03_bornes)


def tranches(profil):
    """Aire, largeur la plus faible de l'âme (mm) d'une section du catalogue : sa coupe, tranchée tous les 2 mm."""
    def largeur(pol, y):
        xs = sorted(x0 + (y - y0) * (x1 - x0) / (y1 - y0) for (x0, y0), (x1, y1) in zip(pol, pol[1:] + pol[:1]) if (y0 <= y) != (y1 <= y))
        return sum(b - a for a, b in zip(xs[::2], xs[1::2]))
    d, h = profil["dessin"], profil["h"]
    ys = [i + 1.0 for i in range(0, h, 2)]
    ws = {y: largeur(d["contour"], y) - sum(largeur(a, y) for a in d["alveoles"]) for y in ys}
    return sum(ws.values()) * 2.0, min(w for y, w in ws.items() if 0.2 * h < y < 0.8 * h)


def b03_oracle():
    """L'oracle : EN 1992-1-1 (6.2.a) sur les 53 variantes Ergon 2018 (f_ck 55, torons de la désignation à 0,75·1 860 MPa, pertes de
    25 %, d = h − 40 mm, largeur d'âme lue sur la coupe) : V = [max(0,12·k·(100·ρ_l·f_ck)^(1/3) ; 0,035·k^1,5·√f_ck) + 0,15·σ_cp]·b_w·d,
    dans les sections où M_Ed > M_cr,d = W_inf·(P/A + P·e/W_inf + f_ctd). Tout état que l'écran dit conforme et où V_Ed dépasse cette
    résistance porte la ligne ; aucun état sous charge répartie seule ne la porte ni ne la dépasse."""
    from beton.hourdis import catalogue as K
    aire = {12.5: 93.0, 9.3: 52.0, 15.2: 139.0}
    cat = K.catalogue("ergon_2018")
    fck, fctd = 55.0, 0.7 * 2.12 * math.log(1 + 63 / 10) / 1.5
    n = faux = lignes_ = 0
    manques = []
    for p in cat["profils"]:
        A, bw = tranches(p)
        for v in p["variantes"]:
            Ap, d = sum(k * aire[phi] for k, phi in K.torons(cat, v["nom"])), p["h"] - 40.0
            P0 = Ap * 0.75 * 1860 * 0.75
            scp, k_, rho = min(P0 / p["A"], 0.2 * fck / 1.5), min(2.0, 1 + math.sqrt(200 / d)), min(0.02, Ap / bw / d)
            V62 = (max(0.12 * k_ * (100 * rho * fck) ** (1 / 3), 0.035 * k_ ** 1.5 * fck ** 0.5) + 0.15 * scp) * bw * d / 1e3
            Mcr = p["W_inf"] * (P0 / p["A"] + P0 * (p["Ix"] / p["W_inf"] - 40) / p["W_inf"] + fctd) / 1e6
            for elancement in (24, 32):
                L = round(p["h"] / 1e3 * elancement, 1)
                w = (1.35 * p["poids_kN_m2"] + 1.5) * 1.2
                for x in (0.8, 1.2, 1.8, 2.6, 0.45 * L):
                    # la charge qui mène l'élément à 98 % (flexion sous la charge ou tranchant à l'appui)
                    P = min((0.98 * v["M_Rd"] - w * x * (L - x) / 2) / (1.5 * x * (L - x) / L), (0.98 * v["V_Rd"] - w * L / 2) / (1.5 * (L - x) / L))
                    h = M.Hourdis(nom="H", L=L, n_elements=1, h=p["h"] / 1e3, g=p["poids_kN_m2"], q_presentes=1.0, M_Rd=float(v["M_Rd"]),
                                  V_Rd=float(v["V_Rd"]), p_loc_adm=99.0)
                    if P <= 0:
                        continue
                    r = V.verifier(h, [M.Empreinte("E", x, 0.6, 0.3, 0.3, P)])
                    if r["statut"] == "nok":
                        continue
                    sections = [d / 1e3 + (x - d / 1e3) * j / 60 for j in range(61)]
                    fissure = [y for y in sections if y > 0 and w * y * (L - y) / 2 + 1.5 * P * (L - x) / L * y > Mcr]
                    mauvais = any(w * (L / 2 - y) + 1.5 * P * (L - x) / L > V62 for y in fissure)
                    n, faux, lignes_ = n + 1, faux + mauvais, lignes_ + bool(r["a_verifier"])
                    if mauvais and not r["a_verifier"]:
                        manques.append((v["nom"], L, x, round(P)))
                q = (0.98 * min(8 * v["M_Rd"] / L ** 2, 2 * v["V_Rd"] / L) / 1.2 - 1.35 * p["poids_kN_m2"]) / 1.5
                if q > 0 and V.verifier(M.Hourdis(nom="H", L=L, n_elements=1, h=p["h"] / 1e3, g=p["poids_kN_m2"], q_presentes=q, M_Rd=float(v["M_Rd"]),
                                                  V_Rd=float(v["V_Rd"])), [])["a_verifier"]:
                    manques.append((v["nom"], L, "charge répartie seule"))
    return not manques and faux > 100 and lignes_ < n, (n, faux, lignes_, manques[:4])


essai("BOIS-03 · relation : 53 variantes × deux portées × cinq places — tout état dit conforme où V_Ed dépasse (6.2.a) dans une section "
      "fissurée porte la ligne ; aucune sous charge répartie seule", b03_oracle)


def b03_textes():
    e = note(*hourdis("9", "SP 320-6"), *etancon("95", "1,5", "4,2", "300"), *TOLE)
    s = W.resultat(e)
    r_, v, p2 = nu(s["resultat"]), nu(s["volets"]), pages(e)[1]
    from api_web import biblio_hourdis as BH
    bib = nu(" ".join(str(x) for x in BH.rendre({"vue": "profil", "profil": "SP 320"}, "bib").values()))
    dits = {"écran": "À vérifier — H4 : tranchant en zone fissurée non vérifié, V Rd,c à demander au fabricant." in r_ and "Où compléter" in r_
            and "Zone fissurée H4 non vérifié V Ed = 145,11 kN" in r_,
            "fenêtre": "V Ed (x) = V A − (γ G ·w G + γ Q ·w Q )·a = 157,82 − (1,35 × 4,94 + 1,5 × 1,20) × 1,5 = 145,11 kN" in v
            and "V lim = 0,43·V Rd = 0,43 × 173,00 = 74,39 kN" in v and "M lim = 0,54·M Rd = 0,54 × 233,00 = 125,82 kN·m" in v,
            "méthode": ecrit("La V_Rd du catalogue vaut en zone non fissurée", p2) and ecrit("0,54·M_Rd", p2) and ecrit("0,43·V_Rd", p2),
            "bibliothèque": "zone fissurée sous une charge concentrée" in bib}
    return all(dits.values()), (dits, r_[:500], v[v.find("Zone fissurée · "):][:600])


essai("BOIS-03 · l'écran (verdict, liste, fenêtre de H4 refaite à la main), la méthode et la bibliothèque des hourdis le disent", b03_textes)


def b03_proposition():
    """Une filière proposée, ou étoilée, ne laisse pas l'élément « à vérifier » quand une autre lève la réserve : SP 320-6, 110 kN en
    x = 1,5 m (non conforme) ; et sous 95 kN, aucun plateau n'a l'étoile (il laisse H4 porter toute la charge en zone fissurée)."""
    e = note(*hourdis("9", "SP 320-6"), *etancon("110", "1,5", "4,2", "300"), *TOLE)
    cas = W.PS._cas(e)
    c = W._calculer(e, cas)
    prop = OP.proposer_filiere(e, cas, c["res"], c["plancher"], c["index"])
    OP.appliquer_proposition(cas, prop)
    r = calc(e)
    e2 = note(*hourdis("9", "SP 320-6"), *etancon("95", "1,5", "4,2", "300"), *TOLE)
    lignes_sel = re.findall(r'<button class="pk-row([^"]*)"', W.selecteur(e2, "rep-0"))
    return (prop["trouve"] and r["statut"] in ("ok", "attention") and not r["a_verifier"] and lignes_sel and not any("opt" in x for x in lignes_sel)
            ), (prop.get("texte"), r["statut"], len(r["a_verifier"]), lignes_sel)


essai("BOIS-03 · la proposition d'une filière lève la réserve ; l'étoile « le plus léger qui tient » n'est pas donnée à un choix qui la laisse",
      b03_proposition)


# ------------------------------------------------------------------ BOIS-08 · torsion d'un hourdis posé
print("\n=== BOIS-08 · hourdis posés (joints non remplis) : la torsion d'une charge hors de l'axe s'ajoute à l'effort tranchant ===")
POSES = ((["plancher", "hourdis", "etat"], "poses"),)


def ames_mesurees(profil):
    """(b, b_w extrême, Σb_w) en mm à l'axe neutre y_G = I_x/W_inf, relus sur la coupe du catalogue par une autre route que le
    moteur : des points au pas de 0,05 mm, dans le contour et hors des alvéoles (règle pair-impair)."""
    y = profil["Ix"] / profil["W_inf"]

    def coupures(pol):
        return sorted(x0 + (y - y0) * (x1 - x0) / (y1 - y0) for (x0, y0), (x1, y1) in zip(pol, pol[1:] + pol[:1]) if (y0 - y) * (y1 - y) < 0)
    contour, trous = coupures(profil["dessin"]["contour"]), [c for c in map(coupures, profil["dessin"]["alveoles"]) if c]
    pas, plein = 0.05, []
    for i in range(int(1200 / pas)):
        x = (i + 0.5) * pas
        plein.append(sum(c < x for c in contour) % 2 == 1 and not any(sum(c < x for c in t) % 2 for t in trous))
    pleins = [i for i, v in enumerate(plein) if v]
    gauche = next(i for i in range(pleins[0], len(plein)) if not plein[i]) - pleins[0]
    droite = pleins[-1] - next(i for i in range(pleins[-1], -1, -1) if not plein[i])
    return (pleins[-1] - pleins[0] + 1) * pas, min(gauche, droite) * pas, len(pleins) * pas


def b08_etats():
    """SP 200 à l'axe neutre (y_G = 630/6,38 = 98,7 mm) : b = 1 157,2 mm, âme extrême 34,4 mm, Σb_w = 264,6 mm, donc
    V_ET/T_Ed = 264,6/(2 × 34,4 × 1 122,8) = 3,43 m⁻¹. Étançon de 40 kN en (0,5 ; 3,9), à 0,30 m de l'axe de H4 : R_A = 40 × 6,7/7,2 =
    37,22 kN, T_Ed = 1,5 × 37,22 × 0,30 = 16,75 kN·m, V_ET = 57,4 kN ; V_A = 6,304 × 3,6 + 1,5 × 37,22 = 78,5 kN ; 135,95 pour 92 : 148 %.
    55 kN en (0,5 ; 4,8), sur le joint : chaque hourdis en porte la moitié à 0,45 m de son axe : T_Ed = 1,5 × 25,59 × 0,45 = 17,27,
    V_ET = 59,2, V_A = 61,1 ; 120,3 : 131 %. (La contre-vérification prend b = 1 196 mm : 146 et 129 %.) Avec la tôle de 600 × 600 × 30
    (0,832 kN, BOIS-22), au même écart : 1,35 × 0,832 × 6,7/7,2 = 1,045 kN de plus dans V_A, 0,313 kN·m dans T_Ed, 1,07 kN dans V_ET :
    138,07 pour 92, 150 % ; sur le joint, la moitié sur chaque hourdis : 132 %."""
    vus = {}
    for nom, type_, P, x, y in (("H4", "SP 200-6X", "40", "0,5", "3,9"), ("joint", "SP 200-6X", "55", "0,5", "4,8"),
                                ("SP 200-5-2X", "SP 200-5-2X", "45", "0,6", "5,1"), ("SP 265", "SP 265-6X", "80", "0,6", "4,8")):
        e = note(*hourdis("7,2", type_), *POSES, *etancon(P, x, y, "300"), *TOLE)
        r = calc(e)
        t = lignes(r, "torsion")
        vus[nom] = (round(r["taux_max"], 3), ecran(e)[1], round(t[0]["T_Ed"], 2) if t else None, round(t[0]["V_ET"], 1) if t else None,
                    [v["objet"] for v in t], "NON CONFORME" in pages(e)[0])
    return (all(pres(v[0], t, 1e-3) for v, t in zip(vus.values(), (1.5008, 1.3215, 1.5663, 1.1470)))
            and all(v[1] == "Non conforme" and v[5] for v in vus.values())
            and vus["H4"][2:5] == (17.06, 58.5, ["H4"]) and vus["joint"][4] == ["H4", "H5"]), vus


essai("BOIS-08 · posés, SP 200-6X, 40 kN en (0,5 ; 3,9) : avant « Conforme · 85 % », comme sur l'axe → après 148 % (150 avec le poids de la "
      "tôle) ; 55 kN sur le joint : 68 → 131 % (132) ; SP 200-5-2X : 88 → 154 % (157) ; SP 265-6X : 67 → 114 % (115)", b08_etats)


def b08_sans():
    """Pas de ligne quand rien ne tord : la charge sur l'axe (y = 4,2), un stock sur toute la largeur, deux charges symétriques
    autour de l'axe ; ni quand les joints sont remplis (clavetés) ; ni en dalle. Sur l'axe : V_A = 78,53 + 1,045 (la tôle) = 79,57 kN
    pour 92, 86,5 %."""
    axe = calc(note(*hourdis("7,2", "SP 200-6X"), *POSES, *etancon("40", "0,5", "4,2", "300"), *TOLE))
    plein = calc(note(*hourdis("7,2", "SP 200-6X"), *POSES, (["charges", "+"], "surfacique"), (["charges", 0, "x0"], "0"), (["charges", 0, "lx"], "7,2"),
                      (["charges", 0, "y0"], "0"), (["charges", 0, "ly"], "9,6"), (["charges", 0, "q"], "1")))
    deux = calc(note(*hourdis("7,2", "SP 200-6X"), *POSES, *etancon("20", "0,5", "3,9", "300"), *etancon("20", "0,5", "4,5", "300", k=1)))
    cles = calc(note(*hourdis("7,2", "SP 200-6X"), *etancon("40", "0,5", "3,9", "300"), *TOLE))
    return (not any(lignes(r, "torsion") for r in (axe, plein, deux, cles)) and pres(axe["taux_max"], 0.8649, 1e-3)
            and pres(cles["taux_max"], axe["taux_max"], 1e-9)), [len(lignes(r, "torsion")) for r in (axe, plein, deux, cles)] + [axe["taux_max"]]


essai("BOIS-08 · charge sur l'axe, stock sur toute la largeur, charges symétriques, hourdis clavetés : aucune ligne, les mêmes taux qu'avant",
      b08_sans)


def b08_relation():
    """Les relations, sur les sept profils du catalogue et leurs âmes remesurées : V_ET = T_Ed·Σb_w/(2·b_w·(b − b_w)) avec
    T_Ed = γQ·P·e·(L − x)/L ; même taux pour e et −e, et pour x et L − x (à l'autre appui) ; le taux croît avec e ; l'effort tranchant,
    lui, ne change pas."""
    from beton.hourdis import catalogue as K
    cat, ecarts = K.catalogue("ergon_2018"), []
    relevees = {"SP 150": (1149.6, 29.0, 367.0), "SP 200": (1157.2, 34.4, 264.6), "SPN 200": (1157.8, 31.3, 346.5), "SP 265": (1154.2, 49.2, 317.0),
                "SP 320": (1157.3, 56.9, 285.2), "SP 400": (1155.6, 64.8, 291.6), "SPZ 500": (1155.7, 67.4, 331.7)}       # mm, le 24/12/2026
    for p in cat["profils"]:
        a = K.ames("ergon_2018", p["nom"])
        if any(abs(a[k] * 1e3 - v) > 0.06 for k, v in zip(("b", "b_w", "somme"), relevees[p["nom"]])):
            ecarts.append((p["nom"], "âmes", a))
        fiche = K.fiche_plancher("ergon_2018", p["variantes"][0]["nom"])
        L, P, x = 10.0, 30.0, 1.0
        h = BIB.hourdis_depuis(fiche, L=L, n_elements=3, etat=M.POSES, p_loc_adm=99.0)
        b, bw, somme = ames_mesurees(p)

        def ligne(y, x=x):
            r = V.verifier(h, [M.Empreinte("E", x, y, 0.2, 0.2, P)])
            t = lignes(r, "torsion")
            return (t[0] if t else None), next(e for e in r["elements"] if e["nom"] == "H2")
        suite = [ligne(1.8 + ec)[0]["taux"] if ec else ligne(1.8)[1]["taux_V"] for ec in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)]
        a, m, b_ = ligne(2.1)[0], ligne(1.5)[0], ligne(2.1, L - x)[0]
        T = 1.5 * P * 0.3 * (L - x) / L
        if not (pres(a["T_Ed"], T, 1e-9) and pres(a["V_ET"], T * 1e3 * somme / (2 * bw * (b - bw)), 6e-3)):
            ecarts.append((p["nom"], "V_ET", a["V_ET"], T * 1e3 * somme / (2 * bw * (b - bw))))
        if not (pres(a["taux"], m["taux"], 1e-12) and pres(a["taux"], b_["taux"], 1e-12) and (a["cote"], b_["cote"]) == ("A", "B")):
            ecarts.append((p["nom"], "symétrie"))
        if suite != sorted(suite) or len(set(suite)) != 6 or not pres(ligne(2.1)[1]["V_max"], ligne(1.8)[1]["V_max"], 1e-12):
            ecarts.append((p["nom"], "monotonie", suite))
    return not ecarts, ecarts


essai("BOIS-08 · relations : sept profils — V_ET refait sur la coupe, symétries (e, −e ; x, L − x), taux croissant avec l'écart", b08_relation)


def b08_inconnues():
    """Sans les âmes (fiche libre, ou section changée), pas de calcul : au-delà de 5 cm la ligne « torsion non vérifiée » et l'état « À
    vérifier » ; en deçà, rien. Deux charges opposées à deux abscisses ne s'annulent pas : l'écart se lit à chaque appui et entre elles — là, il est
    de 0,30 m, celui des deux charges (0,217 aux appuis ; relecture du 24/12/2026)."""
    libre = ((["plancher", "L"], "7,2"), (["plancher", "hourdis", "M_Rd"], "76"), (["plancher", "hourdis", "V_Rd"], "92"),
             (["plancher", "hourdis", "type_cat"], "SP 200-6X" + ERGON), (["plancher", "hourdis", "h"], "0,22"))
    vus = {}
    for y in ("3,9", "4,14", "4,16"):
        e = note(*libre, *POSES, *etancon("40", "0,5", y, "300"), *TOLE)
        r = calc(e)
        vus[y] = ([v["statut"] for v in lignes(r, "torsion")], ecran(e)[1], "torsion non vérifiée" in nu(W.resultat(e)["resultat"]))
    h = M.Hourdis(nom="H", L=7.2, n_elements=3, M_Rd=200.0, V_Rd=200.0, etat=M.POSES, p_loc_adm=9.0)
    croisees = V.verifier(h, [M.Empreinte("A", 1.0, 2.1, 0.2, 0.2, 40.0), M.Empreinte("B", 6.2, 1.5, 0.2, 0.2, 40.0)])
    return (vus["3,9"] == (["non_verifie"], "À vérifier", True) and vus["4,14"][0] == ["non_verifie"] and vus["4,16"][0] == []
            and len(croisees["a_verifier"]) == 1 and pres(croisees["a_verifier"][0]["ecart"], 0.3, 1e-9)), (vus, croisees["a_verifier"])


essai("BOIS-08 · âmes inconnues : « À vérifier », la torsion à demander au fabricant, au-delà de 5 cm d'écart ; rien en deçà", b08_inconnues)


def b08_travee():
    """Entre deux charges d'écarts opposés, la torsion est plus forte qu'aux appuis (relecture du 24/12/2026). SP 150-9X posés, L 4,5 m, 28 kN en
    (0,4 ; 4,5) et 32 kN en (1,1 ; 3,9), à ± 0,30 m de l'axe de H4. V_A = 5,769 × 2,25 + 42 × 4,1/4,5 + 48 × 3,4/4,5 = 87,51 kN. À l'appui A, les deux torsions
    se compensent : 42 × 0,3 × 4,1/4,5 − 48 × 0,3 × 3,4/4,5 = 0,60 kN·m, 90,9 kN pour 101. Juste après la première charge : V = 87,51 − 2,31 − 42 = 43,21 kN,
    T = 0,60 − 12,60 = −12,00 kN·m, qui ajoute 12 000 × 367,04/(2 × 28,97 × 1 120,6) = 67,8 kN : 111,0 kN, 110 % (avant 90 %)."""
    s = hourdis("4,5", "SP 150-9X", *POSES, (["plancher", "hourdis", "p_loc_adm"], "9"))
    e = note(*s, *etancon("28", "0,4", "4,5", "300"), *etancon("32", "1,1", "3,9", "300", k=1))
    t, fen = lignes(calc(e), "torsion")[0], nu(W.resultat(e)["volets"])
    w = 1.35 * 2.45 * 1.2 + 1.5 * 1.2
    VA, TA = w * 2.25 + 42 * 4.1 / 4.5 + 48 * 3.4 / 4.5, 0.3 * (42 * 4.1 - 48 * 3.4) / 4.5
    # la même chose vue de l'autre bout : la section est juste avant la charge, l'effort vient de l'appui B
    m = lignes(calc(note(*s, *etancon("28", "4,1", "4,5", "300"), *etancon("32", "3,4", "3,9", "300", k=1))), "torsion")[0]
    # deux tôles de même nom sont deux charges : chacune sa ligne, son écart, son signe
    deux = nu(W.resultat(note(*s, *etancon("28", "0,4", "4,5", "300"), *etancon("32", "1,1", "3,9", "300", k=1), *TOLE,
                              (["appuis", 1, "repartiteur"], "plateau:Tôle acier S235 · 600 × 600 × 30")))["volets"])
    return ((t["x"], t["apres"], t["cote"]) == (0.4, True, "A") and pres(t["T_Ed"], abs(TA - 12.6), 1e-9) and pres(t["E"], VA - w * 0.4 - 42 + 67.83, 1e-3)
            and pres(VA + TA * 5.6523, 90.9, 1e-3) and ecran(e) == (110, "Non conforme") and (pres(m["x"], 4.1), m["apres"], m["cote"]) == (True, False, "B")
            and pres(m["E"], t["E"], 1e-9) and "Torsion · hourdis posé, après la charge en x = 0,4 m" in fen and "|−1,12 − 10,88| = 12,00 kN·m" in fen
            and "× 0,4 − 42,00 = 43,21 kN" in fen and "43,21 + 67,83 = 111,03 kN" in fen
            and "Tôle 600 × 600 × 30 sous T1 −0,07 kN 300 mm" in deux and "Tôle 600 × 600 × 30 sous T2 0,63 kN −300 mm" in deux), \
        (t, m, ecran(e), fen[fen.find("Torsion · hourdis"):][:600], deux[deux.find("charge V P"):][:300])


essai("BOIS-08 · posés, SP 150-9X, 28 et 32 kN à ± 0,30 m de l'axe, en x 0,4 et 1,1 : avant 90 % (la torsion lue aux seuls appuis, où elles se compensent) → "
      "après 110 %, juste après la première charge", b08_travee)


def b08_travee_relation(n=120):
    """Sur ``n`` états posés tirés (sept profils, une à trois charges n'importe où, dans l'axe ou non) : le taux est le plus grand, tous les 5 mm et des deux
    côtés de chaque charge, de |V(x)| + |T(x)|·Σb_w/(2·b_w·(b − b_w)) sur V_Rd ; V et T par l'équilibre du tronçon de gauche."""
    import random
    from beton.hourdis import catalogue as K
    rnd, cat, ko, vus = random.Random(12), K.catalogue("ergon_2018"), [], {"appui": 0, "travée": 0}
    for _ in range(n):
        p = rnd.choice(cat["profils"])
        L = round(p["h"] / 1e3 * rnd.uniform(20, 32), 1)
        h = BIB.hourdis_depuis(K.fiche_plancher("ergon_2018", rnd.choice(p["variantes"])["nom"]), L=L, n_elements=3, etat=M.POSES, p_loc_adm=99.0, q_presentes=1.0)
        ch = [(round(rnd.uniform(0.2, L - 0.2), 2), rnd.uniform(10, 60), rnd.choice((-0.4, -0.3, 0.0, 0.3, 0.4))) for _ in range(rnd.randint(1, 3))]
        if len(ch) > 1 and rnd.random() < 0.7:                            # deux ou trois charges proches, d'un côté puis de l'autre de l'axe
            x0 = rnd.uniform(0.2, L / 2)
            ch = [(round(x0 + i * rnd.uniform(0.2, L / 6), 2), rnd.uniform(30, 60), 0.4 * (-1) ** i) for i in range(len(ch))]
        t = [v for v in lignes(V.verifier(h, [M.Empreinte(f"E{i}", x, 1.8 + ec, 0.2, 0.2, P) for i, (x, P, ec) in enumerate(ch)]), "torsion") if v["objet"] == "H2"]
        if not any(ec for _, _, ec in ch):
            if t:
                ko.append((ch, "une ligne sans rien qui torde"))
            continue
        w, k = (1.35 * h.g + 1.5) * 1.2, h.ames["somme"] / (2 * h.ames["b_w"] * (h.ames["b"] - h.ames["b_w"]))
        VA, TA = (sum(1.5 * P * (ec if s else 1.0) * (L - x) / L for x, P, ec in ch) for s in (0, 1))
        xs = [i * 0.005 for i in range(int(L / 0.005) + 1)] + [L] + [x + d for x, _, _ in ch for d in (-1e-9, 1e-9)]
        E = max(abs(w * L / 2 + VA - w * x - sum(1.5 * P for xj, P, _ in ch if xj < x)) + k * abs(TA - sum(1.5 * P * ec for xj, P, ec in ch if xj < x)) for x in xs)
        vus["travée" if t and "x" in t[0] else "appui"] += 1
        if not t or not pres(t[0]["taux"], E / h.V_Rd, 1e-6):
            ko.append((p["nom"], L, ch, t and t[0]["taux"], E / h.V_Rd))
    return not ko and min(vus.values()) >= 15, (vus, ko[:3])


essai("BOIS-08 · relation : 120 états posés — le taux est le plus grand de V_Ed + V_ET sur toute la portée, aux appuis comme entre les charges", b08_travee_relation)


def b08_zone_fissuree():
    """La torsion compte aussi en zone fissurée (BOIS-03). SP 150-7X posés, L 4,2 m, 28 kN en (1,01 ; 4,5), à 0,30 m de l'axe de H4 : w_Ed = 1,35 ×
    2,45 × 1,2 + 1,5 × 1,2 = 5,769 kN/m, V_A = 5,769 × 2,1 + 42 × 3,19/4,2 = 44,02 kN. Sous la charge, M_Ed = 44,02 × 1,01 − 5,769 × 1,01²/2 = 41,5
    kN·m dépasse 0,54 × 61 = 32,9 : fissuré. V_Ed = 44,02 − 5,83 = 38,19 kN reste sous 0,43 × 99 = 42,57, mais T_Ed = 42 × 0,30 × 3,19/4,2 = 9,57 kN·m
    ajoute 9 570 × 367,0/(2 × 28,97 × 1 120,6) = 54,1 kN dans l'âme extrême : 92,3 kN, la V_Rd du catalogue n'y vaut plus. La même charge sur l'axe,
    ou les mêmes hourdis clavetés : pas de ligne."""
    def etat(y="4,5", poses=POSES):
        return note(*hourdis("4,2", "SP 150-7X"), *poses, (["plancher", "hourdis", "p_loc_adm"], "9"), *etancon("28", "1,01", y, "300"))
    e = etat()
    v = lignes(calc(e), "zone_fissuree")
    fen, w = nu(W.resultat(e)["volets"]), 1.35 * 2.45 * 1.2 + 1.5 * 1.2
    VA = w * 2.1 + 42 * 3.19 / 4.2
    V_, T = VA - w * 1.01, 42 * 0.3 * 3.19 / 4.2
    return (len(v) == 1 and v[0]["objet"] == "H4" and pres(v[0]["M_Ed"], VA * 1.01 - w * 1.01 ** 2 / 2) and pres(v[0]["T_Ed"], T) and pres(v[0]["V_ET"], 54.1, 2e-3)
            and pres(v[0]["E"], V_ + 54.1, 2e-3) and V_ < 0.43 * 99 < v[0]["E"] and ecran(e) == (99, "À vérifier")
            # (26/12/2026, réunion de l'étape 5 — la suite SUIT : la fenêtre sépare les milliers de ses valeurs comme ceux de son résultat,
            #  « 1 149,6 », la règle 4 des écritures de l'écran ; elle écrivait « 1149,6 »)
            and "38,19 + 54,09 = 92,28 kN" in fen and "9,57 × 10³ × 367 / (2 × 29 × (1 149,6 − 29)) = 54,09 kN" in fen
            and not lignes(calc(etat("4,2")), "zone_fissuree") and not lignes(calc(etat(poses=())), "zone_fissuree")), \
        (v, ecran(e), fen[fen.find("Zone fissurée"):][:700])


essai("BOIS-08 · posés, SP 150-7X, 28 kN à 1,01 m de l'appui et à 0,30 m de l'axe : avant « Conforme, attention · 99 % », V_Ed seul (38 kN) sous la limite → après « À "
      "vérifier », 92 kN avec la torsion en zone fissurée", b08_zone_fissuree)


def b08_zone_relation(n=150):
    """Sur ``n`` états de hourdis posés tirés (sept profils, une ou deux charges n'importe où) : la ligne « zone fissurée » est là si, et seulement si, d'un
    côté ou de l'autre d'une charge, M_Ed > 0,54·M_Rd et |V_Ed| + |T_Ed|·Σb_w/(2·b_w·(b − b_w)) > 0,43·V_Rd ; efforts refaits par l'équilibre du tronçon
    de gauche, les réactions de torsion comme celles d'une poutre (γQ·P·e·(L − x)/L)."""
    import random
    from beton.hourdis import catalogue as K
    rnd, cat, ko, vus = random.Random(3), K.catalogue("ergon_2018"), [], {"torsion seule": 0, "sans torsion": 0, "rien": 0}
    for _ in range(n):
        p = rnd.choice(cat["profils"])
        L = round(p["h"] / 1e3 * rnd.uniform(24, 36), 1)
        h = BIB.hourdis_depuis(K.fiche_plancher("ergon_2018", rnd.choice(p["variantes"])["nom"]), L=L, n_elements=3, etat=M.POSES, p_loc_adm=99.0, q_presentes=1.0)
        ch = [(round(rnd.uniform(0.3, L - 0.3), 2), rnd.uniform(10, 120), rnd.choice((-0.4, -0.2, 0.0, 0.2, 0.4))) for _ in range(rnd.choice((1, 1, 2)))]
        r = V.verifier(h, [M.Empreinte(f"E{i}", x, 1.8 + ec, 0.2, 0.2, P) for i, (x, P, ec) in enumerate(ch)])
        if r["statut"] == "refus":
            continue
        w = (1.35 * h.g + 1.5) * 1.2
        VA, TA = (sum(1.5 * P * (ec if t else 1.0) * (L - x) / L for x, P, ec in ch) for t in (0, 1))
        k = h.ames["somme"] / (2 * h.ames["b_w"] * (h.ames["b"] - h.ames["b_w"]))
        avec = sans = False
        for x, P, ec in ch:
            passe = [(xj, Pj, ej) for xj, Pj, ej in ch if xj < x - 1e-9]
            M_ = (w * L / 2 + VA) * x - w * x * x / 2 - sum(1.5 * Pj * (x - xj) for xj, Pj, _ in passe)
            for apres in (0.0, 1.0):
                V_ = w * L / 2 + VA - w * x - sum(1.5 * Pj for _, Pj, _ in passe) - apres * 1.5 * P
                T_ = TA - sum(1.5 * Pj * ej for _, Pj, ej in passe) - apres * 1.5 * P * ec
                fissure = M_ > 0.54 * h.M_Rd
                sans, avec = sans or (fissure and abs(V_) > 0.43 * h.V_Rd), avec or (fissure and abs(V_) + abs(T_) * k > 0.43 * h.V_Rd)
        dite = any(v["objet"] == "H2" for v in lignes(r, "zone_fissuree"))
        vus["sans torsion" if sans else "torsion seule" if avec else "rien"] += 1
        if dite != avec:
            ko.append((p["nom"], L, ch, dite, avec, sans))
    return not ko and min(vus.values()) >= 10, (vus, ko[:3])


essai("BOIS-08 · relation : 150 états posés — la ligne « zone fissurée » compte |V_Ed| + la part de la torsion, des deux côtés de chaque charge", b08_zone_relation)


def b08_ecran():
    """La fenêtre de H4 se refait à la main, l'élément et l'étançon prennent le taux de la torsion ; la filière proposée la ramène sous 100 %."""
    e = note(*hourdis("7,2", "SP 200-6X"), *POSES, *etancon("40", "0,5", "3,9", "300"), *TOLE)
    s = W.resultat(e)
    r_, v, p2 = nu(s["resultat"]), nu(s["volets"]), pages(e)[1]
    dits = {"liste": "Torsion H4 150 % V Ed + V ET = 138,07 kN" in r_, "étançon": "Tôle 600 × 600 × 30 150 % porté par H4" in r_,
            "T_Ed": "T Ed = |Σ γ·R·e| = |−16,75 − 0,31| = 17,06 kN·m" in v,
            # (26/12/2026 — la suite SUIT : les milliers séparés, « 1 157,2 »)
            "V_ET": "V ET = T Ed ·Σb w / (2·b w ·(b − b w )) = 17,06 × 10³ × 264,6 / (2 × 34,4 × (1 157,2 − 34,4)) = 58,49 kN" in v,
            "somme": "V A + V ET = 79,57 + 58,49 = 138,07 kN" in v, "méthode": ecrit("V_ET = T_Ed·Σb_w/(2·b_w·(b − b_w)) s'ajoute à V_Ed", p2)}
    cas = W.PS._cas(e)
    c = W._calculer(e, cas)
    prop = OP.proposer_filiere(e, cas, c["res"], c["plancher"], c["index"])
    if prop["trouve"]:
        OP.appliquer_proposition(cas, prop)
    r = calc(e)
    return all(dits.values()) and h4(c["res"])["gouverne"] == "torsion" and prop["trouve"] and r["statut"] != "nok", \
        (dits, r_[:700], v[v.find("Torsion · "):][:900], prop.get("texte"), r["statut"])


essai("BOIS-08 · la liste, la fenêtre de H4 (T_Ed, V_ET, somme), l'étançon et la méthode ; la filière proposée tient compte de la torsion", b08_ecran)


# ------------------------------------------------------------------ BOIS-07 · le module E d'une filière en bois
print("\n=== BOIS-07 · le module E d'une filière suit son matériau ===")


def fiche(materiau, f, b, h, nom="Poutre bois", type_="filiere", *plus):
    """La fiche « Nouvel élément » remplie comme à l'écran, sans toucher E (sauf ``plus``)."""
    return ((["note", "fiche_rep", "type"], type_), (["note", "fiche_rep", "nom"], nom), (["note", "fiche_rep", "materiau"], materiau),
            (["note", "fiche_rep", "f"], f), (["note", "fiche_rep", "A"], b), (["note", "fiche_rep", "B"], h)) + plus \
        + ((["note", "fiche_rep", "enregistrer"], "1"),)


def b07_etats():
    """SP 265-6X (g 3,83, E·I = 38 214 × 1,467·10⁻³ = 56 060 kN·m², M_Rd 106), L = 7,2 m : k = 48·E·I/L³ = 7 209 kN/m. Filière C24 150 × 300
    sur champ, E = 11 000 MPa : EI_f = 3 712,5 kN·m² ; β = 0,5 + 7 209 × 1,728/(6 × 3 712,5) = 1,059, H4 porte 40 × 1,059/2,059 = 20,58 kN
    (et 13,84 avec les 210 000 MPa de l'acier) ; M_Ed = 8,005 × 7,2²/8 + 1,5 × 20,58 × 7,2/4 = 51,87 + 55,56 = 107,4 : 101,3 %.
    Azobé (D70, E = 20 000) 150 × 200, 35 kN : EI_f = 2 000, β = 1,538, 21,21 kN ; 51,87 + 57,27 = 109,1 : 103,0 %."""
    vus = {}
    for mat, f, h, P in (("Bois C24", "14,8", "300", "40"), ("Azobé", "35", "200", "35")):
        e = note(*fiche(mat, f, "150", h), *hourdis("7,2", "SP 265-6X"), *etancon(P, "3,6", "4,2"), *filiere("Poutre bois", "3,6", "3,6", "4,2"))
        r = calc(e)
        vus[mat] = (e["fiches"]["repartiteurs"][0]["E"], round(portee(r)[0], 2), round(h4(r)["M_Q"] * 1.5 + h4(r)["w_g"] * 7.2 ** 2 / 8 * 1.35, 1), ecran(e)[1])
    return vus == {"Bois C24": (11000.0, 20.58, 107.4, "Non conforme"), "Azobé": (20000.0, 21.21, 109.1, "Non conforme")}, vus


essai("BOIS-07 · fiche « filière, Bois C24 » 150 × 300 sans toucher E, 40 kN : avant E = 210 000, « Conforme · 84 % » → après 11 000 MPa, "
      "101 % ; azobé 150 × 200, 35 kN : 82 → 103 %", b07_etats)


def b07_suit():
    """E suit le matériau choisi, dans les deux sens ; vide pour l'OSB et « Autre », et exigé pour une filière — pas pour un plateau,
    dont E ne sert pas."""
    e, vus = W.nouvel_etat(), []
    for mat in ("Bois C24", "S355", "Azobé", "OSB", "S235", "Autre"):
        W._faire(e, (["note", "fiche_rep", "materiau"], mat))
        vus.append(e["site"]["fiche_rep"]["E"])
    refus = [W.modifier(note(*fiche(m, "20", "100", "200")[:-1]), ["note", "fiche_rep", "enregistrer"], "1") for m in ("OSB", "Autre")]
    saisi = note(*fiche("OSB", "20", "100", "200", "L", "filiere", (["note", "fiche_rep", "E"], "4930")))["fiches"]["repartiteurs"][0]["E"]
    plaque = note(*fiche("OSB", "20", "600", "600", "P", "plateau"))["fiches"]["repartiteurs"][0]["E"]
    en_cours = W._relire_site({"fiche_rep": {"type": "filiere", "nom": "x", "materiau": "Bois C24", "E": 210000.0}})["fiche_rep"]["E"]
    return (vus == [11000.0, 210000.0, 20000.0, None, 210000.0, None] and all(m and "Module E de la filière à renseigner" in m for m in refus)
            and saisi == 4930.0 and plaque is None and en_cours == 11000.0), (vus, refus, saisi, plaque, en_cours)


essai("BOIS-07 · E suit le matériau (C24 11 000, azobé 20 000, acier 210 000) ; vide et exigé d'une filière en OSB ou « Autre »", b07_suit)


def ancienne(materiau, E, type_="filiere"):
    """Une fiche d'avant, telle qu'un fichier la garde."""
    d = {"nom": "Ancienne", "type": type_, "materiau": materiau, "f": 14.8, "E": E, "masse": 20.0, "source": ""}
    d.update({"section": {"b": 150.0, "h": 300.0}} if type_ == "filiere" else {"t": 60.0, "A": 600.0, "Bp": 600.0})
    if E is None:
        del d["E"]
    e = W.nouvel_etat()
    e["fiches"]["repartiteurs"].append(d)
    pose = filiere("Ancienne", "3,6", "3,6", "4,2") if type_ == "filiere" else ((["appuis", 0, "repartiteur"], "plateau:Ancienne"),)
    return W._faire(e, *hourdis("7,2", "SP 265-6X"), *etancon("40", "3,6", "4,2"), *pose)


def b07_anciennes():
    """Une fiche déjà enregistrée qui se contredit garde SA valeur (le calcul l'emploie : 13,84 kN sur H4), et un avis rouge le dit, à l'écran
    et dans la note ; pas d'avis pour une valeur plausible (E_0,05 d'un C24, 17 000 d'un azobé), ni pour « Autre », ni pour un plateau.
    Sans E : celui du matériau, ou une donnée manquante nommée — jamais 210 000 MPa sous un bois."""
    e = ancienne("Bois C24", 210000.0)
    r_, p1 = nu(W.resultat(e)["resultat"]), pages(e)[0]
    avis = {(m, E, t): len(W._calculer(x, W.PS._cas(x)).get("avis", ["erreur"])) for m, E, t in (
        ("Bois C24", 210000.0, "filiere"), ("Bois C24", 7400.0, "filiere"), ("Azobé", 17000.0, "filiere"), ("Azobé", 210000.0, "filiere"),
        ("OSB", 210000.0, "filiere"), ("OSB", 4930.0, "filiere"), ("Autre", 210000.0, "filiere"), ("S235", 11000.0, "filiere"),
        ("S235", 210000.0, "filiere"), ("Bois C24", 210000.0, "plateau")) for x in (ancienne(m, E, t),)}
    sans = portee(calc(ancienne("Bois C24", None)))[0]
    osb = nu(W.resultat(ancienne("OSB", None))["resultat"])
    dit = "« Ancienne » : E = 210 000 MPa enregistré, 11 000 MPa pour ce matériau (Bois C24) : à vérifier."
    return (pres(portee(calc(e))[0], 13.84, 1e-3) and dit in r_ and "Où compléter" in r_ and dit.replace("MPa", "N/mm²") in p1
            and list(avis.values()) == [1, 0, 0, 1, 1, 0, 0, 1, 0, 0] and pres(sans, 20.58, 1e-3) and "module E absent" in osb), (r_[:500], avis, sans, osb[:200])


essai("BOIS-07 · fiche ancienne (bois à 210 000 MPa) : la valeur gardée, un avis rouge à l'écran et dans la note ; E absent : celui du matériau, "
      "ou « module E absent »", b07_anciennes)


def b07_relation():
    """La relation que le défaut violait : plus la filière est raide, moins l'élément chargé porte — de toute la charge (E → 0) au tiers
    (E → ∞, trois éléments égaux). Et E d'un bois du menu est celui de sa classe dans le module « Poutre bois »."""
    from bois.poutre import donnees as D
    parts = [portee(calc(ancienne("Autre", E)))[0] / 40.0 for E in (50.0, 1000.0, 11000.0, 20000.0, 70000.0, 210000.0, 1e9)]
    return (parts == sorted(parts, reverse=True) and parts[0] > 0.95 and pres(parts[-1], 1 / 3, 1e-3)
            and BIB.module_E("Bois C24") == D.CLASSES["C24"]["E0_mean"] and BIB.module_E("Azobé") == D.CLASSES["D70"]["E0_mean"]), parts


essai("BOIS-07 · relation : la part de l'élément chargé décroît quand E croît, de toute la charge au tiers ; E du menu = la classe EN 338", b07_relation)


# ------------------------------------------------------------------ BOIS-21 · la largeur d'un hourdis du catalogue
print("\n=== BOIS-21 · les résistances d'une fiche valent pour SA largeur d'élément ===")


def largeur(b, n):
    return ((["plancher", "hourdis", "b_element"], b), (["plancher", "hourdis", "n_elements"], n))


def b21_etats():
    """SP 200-6X, L 7,2 m, 5 kN/m² : M_Ed = (1,35 × 2,78 + 1,5 × 5) × 1,2 × 7,2²/8 = 87,5 kN·m pour 76 : 115 %. Le même plancher de 9,60 m,
    chaque hourdis scié en deux (16 × 0,60 m) : la charge d'un élément est divisée par deux, sa résistance aussi — 115 % encore, pas 58 %.
    Largeur publiée de 0,89 m, 15 kN : au prorata 56,4 kN·m, 126 %. La fiche ne donne pas ces résistances : aucun taux."""
    vus = {}
    for nom, plus in (("0,60", largeur("0,6", "16") + ((["plancher", "q_presentes"], "5"),)),
                      ("0,89", largeur("0,89", "8") + etancon("15", "3,6", "3,115") + ((["appuis", 0, "repartiteur"], "plateau:Tôle acier S235 · 600 × 600 × 20"),))):
        e = note(*hourdis("7,2", "SP 200-6X"), *plus)
        r = calc(e)
        vus[nom] = (r["statut"], r["taux_max"], len(r["elements"]), ecran(e), "DONNÉES MANQUANTES" in pages(e)[0], r["message"])
    entier = calc(note(*hourdis("7,2", "SP 200-6X"), (["plancher", "q_presentes"], "5")))["taux_max"]
    return (all(v[:3] == ("refus", None, 0) and v[3] == (None, "À compléter") and v[4] for v in vus.values()) and pres(entier, 87.5 / 76, 1e-3)
            and vus["0,60"][5] == "Hourdis de 0,60 m : M_Rd et V_Rd de « SP 200-6X · Ergon 2018 » valent pour un élément de 1,20 m ; à renseigner "
                                  "pour 0,60 m (fiche du fabricant)."), (vus, entier)


essai("BOIS-21 · SP 200-6X scié en deux (16 × 0,60 m, 5 kN/m²) : avant « Conforme · 58 % » au lieu de 115 → après aucun taux, un message ; "
      "0,89 m sous 15 kN : 93 % → message", b21_etats)


def b21_relation():
    """La relation : n éléments de largeur b et 2n éléments de b/2 rendent le MÊME taux sous charge répartie, dès que les résistances
    de la demi-largeur sont saisies (la moitié) ; et aucune largeur autre que celle de la fiche ne rend un taux avec ses résistances."""
    ecarts = []
    for type_, L, q, M_Rd, V_Rd in (("SP 200-6X", "7,2", "5", 76, 92), ("SP 265-6X", "8", "6", 106, 137), ("SP 320-6X", "9", "5", 132, 168)):
        q_ = ((["plancher", "q_presentes"], q),)
        moitie = ((["plancher", "hourdis", "M_Rd"], str(M_Rd / 2).replace(".", ",")), (["plancher", "hourdis", "V_Rd"], str(V_Rd / 2).replace(".", ",")))
        a, b = calc(note(*hourdis(L, type_), *q_)), calc(note(*hourdis(L, type_), *q_, *largeur("0,6", "16"), *moitie))
        if not pres(a["taux_max"], b["taux_max"], 1e-9):
            ecarts.append((type_, a["taux_max"], b["taux_max"]))
        for x in ("0,3", "0,52", "0,7", "1,08", "1,19", "1,21", "2,4"):
            if calc(note(*hourdis(L, type_), *q_, *largeur(x, "4")))["statut"] != "refus":
                ecarts.append((type_, x))
    return not ecarts, ecarts


essai("BOIS-21 · relation : le plancher scié en deux garde son taux quand les résistances de la demi-largeur sont saisies ; aucune autre largeur "
      "ne rend un taux avec celles de la fiche", b21_relation)


def b21_bornes():
    """Ce qui n'est pas refusé : le module de 1 200 mm et l'élément de 1 196 mm (le même hourdis, joint compris) ; des valeurs saisies ;
    la fiche générique. Ce qui l'est : une seule des deux valeurs gardée (elle est nommée) ; M_Rd « avec chape » quand c'est elle qui
    sert ; une fiche du fichier, dont les valeurs ont aussi leur largeur."""
    q5, SP = ((["plancher", "q_presentes"], "5"),), hourdis("7,2", "SP 200-6X")
    M56, V68 = ((["plancher", "hourdis", "M_Rd"], "56"),), ((["plancher", "hourdis", "V_Rd"], "68"),)
    chape = ((["plancher", "hourdis", "chape", "oui"], True), (["plancher", "hourdis", "chape", "epaisseur"], "0,05"),
             (["plancher", "hourdis", "chape", "fck_t"], "30"))
    libre = ((["plancher", "hourdis", "type_cat"], ET.TYPE_HOURDIS_GENERIQUE), (["plancher", "hourdis", "M_Rd"], "76"), (["plancher", "hourdis", "V_Rd"], "92"))
    gardee = SP + ((["plancher", "hourdis", "M_Rd"], "80"), (["note", "nom_fiche_hourdis"], "Le mien"), (["note", "fiche_hourdis", "enregistrer"], "1"))
    messages = {nom: calc(note(*s)).get("message") for nom, s in (
        ("1,196", SP + q5 + largeur("1,196", "8")), ("saisies", SP + q5 + largeur("0,89", "8") + M56 + V68), ("libre", libre + q5 + largeur("0,6", "8")),
        ("M seul", SP + q5 + largeur("0,89", "8") + M56), ("chape", SP + q5 + chape + largeur("0,89", "8") + M56 + V68),
        ("fiche", gardee + largeur("0,6", "8")))}
    return (not messages["1,196"] and not messages["saisies"] and not messages["libre"] and " : V_Rd de « SP 200-6X" in messages["M seul"]
            # (relecture du 24/12/2026 : le message nommait « M_Rd », déjà saisi, quand c'est la valeur avec chape qui reste à renseigner)
            and " : M_Rd avec chape de « SP 200-6X" in messages["chape"] and "M_Rd et V_Rd de « Le mien » valent" in messages["fiche"]), messages


essai("BOIS-21 · bornes : 1,196 m, des valeurs saisies ou la fiche générique se calculent ; une valeur gardée, M_Rd avec chape, une fiche du "
      "fichier sont refusées et nommées", b21_bornes)


def b21_ecran():
    e = note(*hourdis("7,2", "SP 200-6X"), *largeur("0,6", "16"))
    h = nu(W.resultat(e)["resultat"])
    return h.count("Où compléter") == 1 and "la largeur d'élément de la fiche, ou M Rd et V Rd du fabricant pour celle-ci" in h and "valent pour un élément" in h, h[:700]


essai("BOIS-21 · l'écran dit la largeur que valent les résistances et où la changer, une fois", b21_ecran)


# ------------------------------------------------------------------ BOIS-22 · le poids des répartiteurs
print("\n=== BOIS-22 · le poids des tôles et des filières est une charge permanente du plancher ===")
FILIERE_LOURDE = hourdis("7,2", "SP 265-6X") + etancon("60", "3,6", "4,2")


def sans_poids(e):
    """Le même cas, ses répartiteurs sans masse."""
    pl, ch, rp, pa, _ = ET.construire(e, W.PS._cas(e))
    for r in rp.values():
        r.masse = 0.0
    return V.verifier(pl, ch, rp, pa)


def b22_etat():
    """SP 265-6X (g 3,83, M_Rd 106), L = 7,2 m, étançon de 60 kN à mi-portée de H4 (y = 4,2) sur une IPE 750 × 196 de 2,40 m en travers, de
    y = 3,0 à 5,4. A = 251,8 cm², soit 197,6 kg/m : 474,3 kg, 4,653 kN, un quart sur H3, la moitié sur H4, un quart sur H5. H4 reçoit
    2,327 kN à mi-portée : 2,327 × 7,2/4 = 4,19 kN·m, × 1,35 = 5,65 kN·m, 5,3 % de 106. Sans lui 99,99 % ; avec lui 105,3 %."""
    e = note(*FILIERE_LOURDE, *filiere("IPE 750x196", "2,4", "3,6", "4,2"))
    avec, sans = calc(e), sans_poids(e)
    G = {x["nom"]: round(sum(g for _, g, _ in x["poids"]), 2) for x in avec["elements"] if x.get("poids")}
    return (pres(sans["taux_max"], 0.9999, 1e-4) and pres(avec["taux_max"], 1.0533, 1e-4) and pres(h4(avec)["M_max"] - h4(sans)["M_max"], 5.654, 1e-3)
            and G == {"H3": 1.16, "H4": 2.33, "H5": 1.16} and ecran(e)[1] == "Non conforme" and "NON CONFORME" in pages(e)[0]), \
        (sans["taux_max"], avec["taux_max"], h4(avec)["M_max"] - h4(sans)["M_max"], G, ecran(e))


essai("BOIS-22 · SP 265-6X, 60 kN sur une IPE 750 × 196 de 2,40 m : avant « Conforme, attention · 100 % » → après 105 %, non conforme", b22_etat)


def b22_proposition():
    """La filière proposée est choisie AVEC son poids : appliquée, elle rend le taux annoncé, et elle tient. À la main, sous une charge à
    mi-portée : M = M(sans poids) + 1,35·G_el·L/4, G_el = masse × largeur couverte. État du constat : avant l'IPE 750 × 196 de 2,40 m
    (99,99 % annoncés, 105,3 % avec son poids), après un profilé qui tient."""
    vus, ecarts = {}, []
    for type_, L, P in (("SP 265-6X", 7.2, 60), ("SP 200-6X", 6.6, 34), ("SPN 200-6x", 8.1, 60), ("SP 265-8X", 7.4, 80), ("SP 320-6X", 9.0, 70)):
        e = note(*hourdis(str(L), type_), *etancon(str(P), str(L / 2), "4,2", "150"))
        cas = W.PS._cas(e)
        c = W._calculer(e, cas)
        prop = OP.proposer_filiere(e, cas, c["res"], c["plancher"], c["index"])
        if not prop["trouve"]:
            vus[type_] = "aucune"
            continue
        OP.appliquer_proposition(cas, prop)
        f, r, s = cas["filieres"][0], calc(e), sans_poids(e)
        masse = BIB.filiere_profil(f["nom"], 1.0, 0.0, 0.0).masse
        a_la_main = max((x["M_max"] + 1.35 * masse * 9.81e-3 * max(0.0, min(f["y"] + f["longueur"] / 2, x["y1"]) - max(f["y"] - f["longueur"] / 2, x["y0"])) * L / 4)
                        / x["M_adm"] for x in s["elements"])
        vus[type_] = (prop["texte"], round(r["taux_max"], 4), round(a_la_main, 4))
        if not (r["taux_max"] <= 1.0 + 1e-9 and pres(r["taux_max"], prop["taux_max"], 1e-9) and pres(max(x["taux_M"] for x in r["elements"]), a_la_main, 1e-4)):
            ecarts.append((type_, r["taux_max"], prop["taux_max"], a_la_main))
    return not ecarts and vus["SP 265-6X"] != "aucune" and sum(v != "aucune" for v in vus.values()) >= 3, (ecarts, vus)


essai("BOIS-22 · la filière proposée tient avec son poids : le taux annoncé est celui de la note, refait à la main", b22_proposition)


def b22_relation():
    """Les relations : à répartiteur égal, une masse plus grande ne baisse jamais aucun effort, et le plus grand taux monte ; le poids entier
    arrive aux appuis, Σ (V_A + V_B) croît de γG·masse·g — γG = 1 en valeurs admissibles de service ; le moment retenu d'un hourdis est le
    plus grand de M(x) = w·x·(L − x)/2 + Σ F·min(x, a)·(L − max(x, a))/L, refait tous les 5 mm (à w·0,0025²/2 près). Hourdis clavetés,
    avec parts C.1, posés, dalle et prédalle ; tôle, filière en travers, filière dans le sens porteur."""
    from beton.hourdis import catalogue as K
    h = dict(nom="H", L=7.2, n_elements=8, g=2.78, q_presentes=1.0, M_Rd=134.0, V_Rd=96.0, I=6.99e-4, E=38000.0, p_loc_adm=9.0)
    planchers = {"clavetés": (M.Hourdis(**h), 1.35), "service": (M.Hourdis(**{**h, "nature": M.SERVICE}), 1.0), "parts": (M.Hourdis(parts_annexe_C={0: 0.5, 1: 0.25}, **h), 1.35),
                 "posés": (BIB.hourdis_depuis(K.fiche_plancher("ergon_2018", "SP 200-6X"), L=7.2, n_elements=8, etat=M.POSES, p_loc_adm=9.0), 1.35),
                 "dalle": (M.DalleBA(nom="D", L=7.2, largeur=9.6, h=0.24, d=0.20, As_inf=1570.0), 1.0),
                 "prédalle": (M.Predalle(nom="P", L=7.2, largeur=9.6, h=0.24, d=0.20, As_inf=1570.0, joints_armes=False), 1.0)}
    reps = {"tôle": lambda m: M.Plateau("R", 235.0, 30.0, 600.0, 600.0, masse=m),
            "en travers": lambda m: M.Filiere("R", 3169.5, 215.6, 235.0, 3.0, 2.0, 4.0, M.EN_TRAVERS, 0.14, ["E"], masse=m / 3.0),
            "sens porteur": lambda m: M.Filiere("R", 3169.5, 215.6, 235.0, 3.0, 2.0, 4.0, M.DANS_LE_SENS, 0.14, ["E"], masse=m / 3.0)}
    ecarts = []
    for nom, (pl, gG) in planchers.items():
        for sorte, rep in reps.items():
            suite = [V.verifier(pl, [M.Empreinte("E", 2.0, 4.0, 0.2, 0.2, 30.0)], {"E": rep(m)}) for m in (0.0, 50.0, 200.0, 800.0)]
            taux = [r["taux_max"] for r in suite]
            if None in taux or taux != sorted(taux) or taux[-1] <= taux[0]:
                ecarts.append((nom, sorte, "taux", taux))
                continue
            for a, b in zip(suite, suite[1:]):
                for fam in ("flexion", "tranchant", "torsion"):
                    if any(v["E"] < u["E"] - 1e-9 for u, v in zip(lignes(a, fam), lignes(b, fam))):
                        ecarts.append((nom, sorte, fam))
            for m, r in zip((50.0, 200.0, 800.0), suite[1:]):
                if pl.type == M.HOURDIS:
                    G = (sum(x["V_A"] + x["V_B"] for x in r["elements"]) - sum(x["V_A"] + x["V_B"] for x in suite[0]["elements"])) / gG
                else:
                    G = sum(g["G"] for g in r["poids"])
                if not pres(G, m * 9.81e-3, 1e-9):
                    ecarts.append((nom, sorte, "équilibre", m, G))
                if pl.type == M.HOURDIS:
                    x = max(r["elements"], key=lambda e: e["M_max"])
                    F = [(a, x["gamma_Q"] * P) for a, P, _ in x["charges"]] + [(a, gG * g) for a, g, _ in x.get("poids", [])]
                    w = gG * x["w_g"] + x["gamma_Q"] * x["w_q"]
                    vrai = max(w * s * (7.2 - s) / 2 + sum(P * min(s, a) * (7.2 - max(s, a)) / 7.2 for a, P in F) for s in (k * 0.005 for k in range(1441)))
                    if not 0.0 <= x["M_max"] - vrai + 1e-9 <= 1e-4:
                        ecarts.append((nom, sorte, "maximum", m, x["M_max"], vrai))
    return not ecarts, ecarts[:4]


essai("BOIS-22 · relations : une masse plus grande ne baisse jamais un effort ; tout le poids arrive aux appuis, γG à l'ELU et 1 en service ; "
      "le moment retenu est le plus grand, tous les 5 mm (six planchers × tôle, filière en travers, filière dans le sens porteur)", b22_relation)


def b22_dalle():
    """Dalle h 0,20, d 0,17, L = 5 m, k = 2,5, HEB 200 de 3 m en travers sous 60 kN à mi-portée : 61,3 kg/m × 3 m = 184 kg, 1,804 kN répartis
    sur 3 m. Statique : sur la largeur de la filière, au plus 1,804/3 × 5/4 = 0,75 kN·m/m par mètre chargé ; sur la largeur efficace de
    toute la filière (3 + 0,2 + 2,5 × 5/4 = 6,3 m, au plus 9,6), au moins 1,804 × 5/4/6,3 = 0,36 : l'écart est entre les deux."""
    e = note((["plancher", "type"], "dalle"), (["plancher", "L"], "5"), (["plancher", "dalle", "As_inf"], "2000"), (["params", "k_flexion_heft240"], "2,5"),
             *etancon("60", "2,5", "4,8"), *filiere("HEB 200", "3", "2,5", "4,8"))
    a, b = (lignes(r, "flexion")[0]["E"] for r in (calc(e), sans_poids(e)))
    v = nu(W.resultat(e)["volets"])
    return 0.36 <= a - b <= 0.75 and "poids · F1 · HEB 200" in v, (a, b, v[v.find("Largeurs efficaces"):][:900])


essai("BOIS-22 · dalle : le poids d'une HEB 200 de 3 m entre dans le moment par mètre et dans le tableau des charges de la fenêtre", b22_dalle)


def b22_absente():
    """Une fiche sans masse : le même calcul qu'avant, et une ligne d'information qui le dit, à l'écran et dans la note ; une charge posée
    sans répartiteur : ni poids, ni ligne."""
    bois = note(*fiche("Bois C24", "14,8", "150", "300"), *hourdis("7,2", "SP 265-6X"), *etancon("30", "3,6", "4,2"), *filiere("Poutre bois", "3,6", "3,6", "4,2"))
    nue = calc(note(*hourdis("7,2", "SP 265-6X"), *etancon("30", "3,6", "4,2")))
    r, dit = calc(bois), "poids de « F1 · Poutre bois » non compté : sa fiche ne donne pas de masse"
    return (dit in nu(W.resultat(bois)["resultat"]) and "P" + dit[1:] in pages(bois)[0] and "poids" not in r and pres(r["taux_max"], sans_poids(bois)["taux_max"], 1e-12)
            and "poids" not in nue and not any("non compté" in v["methode"] for v in nue["verifications"])), (r.get("poids"), nu(W.resultat(bois)["resultat"])[-300:])


essai("BOIS-22 · fiche sans masse : « poids … non compté », à l'écran et dans la note ; sans répartiteur, rien de plus", b22_absente)


def b22_souleve():
    """Un élément SOULEVÉ ne porte pas la filière : son poids est tout entier sur ceux qui en reçoivent une réaction. HEB 300 de 6,0 m (de y = 1,2 à
    7,2, 117 kg/m : 6,887 kN), 40 kN en y = 1,5, loin de son axe : H5 et H6 se soulèvent, H2, H3 et H4 se partagent le poids selon la largeur
    couverte (relecture du 24/12/2026 : rien ne tenait cette règle)."""
    e = note(*hourdis("7,2", "SP 265-6X"), *etancon("40", "3,6", "1,5"), *filiere("HEB 300", "6", "3,6", "4,2"))
    r = calc(e)
    souleves = lignes(r, "filiere")[0]["souleve"]
    G = {x["nom"]: sum(g for _, g, _ in x["poids"]) for x in r["elements"] if x.get("poids")}
    return (souleves == ["H5", "H6"] and sorted(G) == ["H2", "H3", "H4"] and all(pres(g, BIB.profils()["HEB 300"]["masse"] * 6 * 9.81e-3 / 3, 1e-9) for g in G.values())), \
        (souleves, G)


essai("BOIS-22 · une filière dont un bout se soulève : son poids n'est que sur les éléments qu'elle presse, et en entier", b22_souleve)


def b22_ecran():
    """La fenêtre de H4, refaite à la main : M_G = 29,78 + 4,19 = 33,97 ; M_Ed = 1,35 × 33,97 + 1,5 × 43,86 = 111,65 kN·m ; Σ G_A = 1,16 kN ;
    V_A = 1,35 × (16,55 + 1,16) + 1,5 × (4,32 + 10,02) = 45,42 kN. La méthode compte les répartiteurs dans G."""
    e = note(*FILIERE_LOURDE, *filiere("IPE 750x196", "2,4", "3,6", "4,2"))
    v, (p1, p2) = nu(W.resultat(e)["volets"]), pages(e)
    dits = {"table": "Poids des répartiteurs posés sur l'élément répartiteur x G M G en x = 3,6 m F1 · IPE 750x196 3,60 m 2,33 kN 4,19 kN·m" in v,
            "M_G": "M G = w G ·x·(L − x)/2 + Σ M G,rép = 29,78 + 4,19 = 33,97 kN·m" in v,
            "M_Ed": "M Ed = γ G ·M G + γ Q ·M Q = 1,35 × 33,97 + 1,5 × 43,86 = 111,65 kN·m" in v,
            "V_A": "V A = γ G ·(V G + Σ G A ) + γ Q ·(V Q + Σ R A ) = 1,35 × (16,55 + 1,16) + 1,5 × (4,32 + 10,02) = 45,42 kN" in v,
            "méthode": "de la couche de compression et des répartiteurs (la masse de leur fiche, sur les éléments qu'ils touchent)" in p2,
            "hypothèse": "les poids propres (élément, chape, répartiteurs) entrent dans les efforts sollicitants" in p1}
    return all(dits.values()), (dits, v[v.find("Poids des répartiteurs"):][:700])


essai("BOIS-22 · la fenêtre de H4 (poids, M_G, M_Ed, V_A) se refait à la main ; la méthode et la note le disent", b22_ecran)


# ------------------------------------------------------------------ BOIS-23 · poinçonnement de charges voisines
print("\n=== BOIS-23 · des charges voisines se jugent aussi ensemble, sur le contour de leur enveloppe ===")
DALLE23 = ((["plancher", "type"], "dalle"), (["plancher", "L"], "5"), (["plancher", "dalle", "As_inf"], "2000"), (["params", "k_flexion_heft240"], "2,5"))
D200 = dict(nom="D", L=5.0, largeur=16.0, h=0.20, d=0.17, As_inf=2000.0)
K25 = Parametres(k_flexion_heft240=2.5)


def pire_local(res, tete):
    """(taux, objet) de la plus défavorable des lignes « <tete> sous … »."""
    return max(((v["taux"], v["objet"]) for v in lignes(res, "local") if v["objet"].startswith(tete + " sous ")), default=(0.0, ""))


def b23_etats():
    """Dalle h 0,20, d 0,17, As 2 000, C30/37 : ρl = 0,01176 × √0,2 = 0,00526, k = 2, v_Rd,c = 0,12 × 2 × (0,526 × 30)^(1/3) = 0,602 N/mm².
    (a) 140 kN sur 150 × 150 : u1 = 600 + 4π × 170 = 2 736 mm, v_Ed = 210 000/(2 736 × 170) = 0,4515 : 75,0 % — et autant en 2 × 70 kN
    au même point. (b) quatre fois 60 kN en carré de 0,20 m : 240 kN sur 350 × 350, u1 = 3 536, 0,5988 : 99,5 %. (c) deux fois 80 kN à
    0,30 m : 160 kN sur 450 × 150, u1 = 3 336, 0,4232 : 70,3 %. Leur pression localisée, §6.7 (6.63) : A_c0 est l'aire des DEUX semelles,
    45 000 mm², pas celle de leur enveloppe ; A_c1 = (450 + 200) × (150 + 200) = 227 500 ; F_Rdu = 20 × √(45 000 × 227 500) = 2 024 kN,
    240/2 024 = 11,86 % (une seule : 120/1 050 = 11,43 %)."""
    vus = {}
    for nom, charges in (("a", [(140, 2.5, 4.8)]), ("a2", [(70, 2.5, 4.8)] * 2), ("b", [(60, x, y) for x in (2.4, 2.6) for y in (4.7, 4.9)]),
                         ("c", [(80, 2.35, 4.8), (80, 2.65, 4.8)])):
        plus = [s for k, (P, x, y) in enumerate(charges) for s in etancon(str(P), str(x), str(y), "150", k)]
        r = calc(note(*DALLE23, *plus))
        vus[nom] = pire_local(r, "poinçonnement")
    localisee = pire_local(r, "pression localisée")
    return (pres(vus["a"][0], 0.750, 1e-3) and pres(vus["a2"][0], vus["a"][0], 1e-9) and pres(vus["b"][0], 0.995, 1e-3) and pres(vus["c"][0], 0.703, 1e-3)
            and [v[1].split(" sous ")[1] for v in vus.values()] == ["T1", "T1 + T2", "T1 + T2 + T3 + T4", "T1 + T2"]
            and pres(localisee[0], 0.1186, 1e-3) and localisee[1] == "pression localisée sous T1 + T2"), (vus, localisee)


essai("BOIS-23 · 140 kN, puis 2 × 70 kN au même point : avant 75 et 37 % → après 75 % ; quatre de 60 kN en carré de 0,20 m : 32 → 99 % ; "
      "deux de 80 kN à 0,30 m : 43 → 70 %", b23_etats)


def b23_biais():
    """Le contour est le plus court (§6.4.2(1)). Deux fois 80 kN, semelles 150, décalées de 0,40 m en x ET en y : le tour des semelles est
    2 × √(400² + 400²) + 600 = 1 731 mm et non 4 × 550 = 2 200 ; u1 = 1 731 + 2 136 = 3 868, v_Ed = 240 000/(3 868 × 170) = 0,3650 :
    60,6 %. Au bord libre (y = 0,075, x = 2,4 et 2,7) : 2 × 150 + 450 + 2π × 170 = 1 818 mm, 0,7765 : 129 %."""
    paire = lambda *pts: V.verifier(M.DalleBA(**D200), [M.Empreinte(f"T{i}", x, y, 0.15, 0.15, 80.0) for i, (x, y) in enumerate(pts, 1)], {}, K25)  # noqa: E731
    biais, bord = pire_local(paire((2.3, 7.8), (2.7, 8.2)), "poinçonnement"), pire_local(paire((2.4, 0.075), (2.7, 0.075)), "poinçonnement")
    return pres(biais[0], 0.6063, 1e-3) and pres(bord[0], 1.290, 1e-3) and biais[1] == bord[1] == "poinçonnement sous T1 + T2", (biais, bord)


essai("BOIS-23 · deux charges en biais, deux charges au bord libre : le plus court tour de leurs semelles, refait à la main", b23_biais)


def b23_couper():
    """La relation que le défaut violait : couper une charge ne change AUCUN taux — en deux ou trois parts au même point, en deux moitiés de
    semelle côte à côte —, au milieu, au bord libre, sur une dalle, une prédalle, et sous la membrure d'un hourdis (nu ou chapé)."""
    h = dict(nom="H", L=7.2, n_elements=8, g=2.78, q_presentes=1.0, M_Rd=134.0, V_Rd=96.0, I=6.99e-4, E=38000.0, p_loc_adm=9.0)
    planchers = (M.DalleBA(**D200), M.Predalle(nom="P", L=5.0, largeur=9.6, h=0.25, d=0.21, As_inf=1570.0), M.Hourdis(**h),
                 M.Hourdis(chape=M.Chape(epaisseur=0.05, fck_t=30.0), etat=M.CHAPES, **h))
    ecarts = []
    for pl in planchers:
        for y in (4.2, 0.1):
            entiere = V.verifier(pl, [M.Empreinte("T", 2.0, y, 0.2, 0.2, 60.0)], {}, K25)
            parts = {f"{n} parts": [M.Empreinte(f"T{i}", 2.0, y, 0.2, 0.2, 60.0 / n) for i in range(n)] for n in (2, 3)}
            parts["deux moitiés"] = [M.Empreinte(f"T{i}", 2.0 + s, y, 0.1, 0.2, 30.0) for i, s in enumerate((-0.05, 0.05))]
            for nom, ch in parts.items():
                r = V.verifier(pl, ch, {}, K25)
                for tete in ("pression localisée", "poinçonnement", "poinçonnement au nu", "membrure"):
                    if not pres(pire_local(r, tete)[0], pire_local(entiere, tete)[0], 1e-9):
                        ecarts.append((pl.nom, y, nom, tete, pire_local(r, tete), pire_local(entiere, tete)))
                if nom != "deux moitiés" and not pres(r["taux_max"], entiere["taux_max"], 1e-9):
                    ecarts.append((pl.nom, y, nom, r["taux_max"], entiere["taux_max"]))
    return not ecarts, ecarts[:4]


essai("BOIS-23 · relation : une charge coupée en deux ou trois garde ses taux (pression localisée, poinçonnement, nu, membrure), sur dalle, "
      "prédalle et hourdis, au milieu et au bord", b23_couper)


def b23_sous_ensembles():
    """Le groupe retenu est le pire de TOUS les sous-ensembles de voisines (semelles à moins de 4d), recalculés ici par une autre route : le
    tour d'un ensemble convexe est π fois sa largeur moyenne (Cauchy, 720 directions) ; et une charge de plus ne baisse jamais le taux."""
    import itertools
    import random
    rnd, ecarts, groupes = random.Random(24), [], 0

    def tour(s):
        pts = [(c.x + i * c.a / 2, c.y + j * c.b / 2) for c in s for i in (-1, 1) for j in (-1, 1)]
        return math.pi / 720 * sum(max(x * c + y * z for x, y in pts) - min(x * c + y * z for x, y in pts)
                                   for c, z in ((math.cos(math.pi * k / 720), math.sin(math.pi * k / 720)) for k in range(720)))
    for _ in range(40):
        d = M.DalleBA(**{**D200, "h": (h := rnd.choice((0.15, 0.20, 0.30))), "d": h - 0.03})
        ch = [M.Empreinte(f"T{k}", 2.5 + rnd.uniform(-0.8, 0.8), 8.0 + rnd.uniform(-0.8, 0.8), *rnd.choice(((0.15, 0.15), (0.3, 0.2))), rnd.choice((2.0, 20.0, 40.0)))
              for k in range(rnd.randint(2, 5))]
        r = V.verifier(d, ch, {}, K25)
        v_Rd, pire = lignes(r, "local", "poinçonnement sous")[0]["R"], 0.0
        for n in range(1, len(ch) + 1):
            for s in itertools.combinations(ch, n):
                chaine, reste = [s[0]], list(s[1:])
                for a in chaine:
                    proches = [b for b in reste if math.hypot(max(abs(a.x - b.x) - (a.a + b.a) / 2, 0), max(abs(a.y - b.y) - (a.b + b.b) / 2, 0)) < 4 * d.d]
                    chaine.extend(proches)
                    reste = [b for b in reste if b not in proches]
                if not reste:
                    pire = max(pire, 1.5e-3 * sum(c.P for c in s) / ((tour(s) + 4 * math.pi * d.d) * d.d) / v_Rd)
        t = pire_local(r, "poinçonnement")[0]
        groupes += "groupes" in r
        if not pres(t, pire, 1e-5) or pire_local(V.verifier(d, ch[:-1], {}, K25), "poinçonnement")[0] > t + 1e-12:
            ecarts.append((t, pire, len(ch), h))
    return not ecarts and groupes >= 20, (groupes, ecarts[:4])


essai("BOIS-23 · relation : 40 dalles, 2 à 5 étançons serrés — le groupe retenu est le pire de tous les sous-ensembles ; une charge de plus ne "
      "baisse jamais le taux", b23_sous_ensembles)


def b23_proposition():
    """La proposition d'une filière écarte ses candidats sans juger les charges voisines ensemble (elles ne font qu'ajouter des lignes : un système
    refusé le reste, et 24 étançons voisins la rendaient dix fois plus longue), mais celui qu'elle REND est jugé en entier : son résultat est
    celui du moteur, lignes des groupes comprises."""
    d, ch = M.DalleBA(**D200), [M.Empreinte(f"T{i}", 2.5, y, 0.15, 0.15, 60.0) for i, y in enumerate((7.7, 8.3), 1)]
    prop = V.dimensionner_filiere(d, ch, {}, [["T1", "T2"]], [(n, 0.0, 0.0) for n in ("HEB 100", "HEB 140", "HEB 200", "HEB 300")],
                                  lambda n, l, x, y, refs: BIB.filiere_profil(n, l, x, y, refs=refs), K25)
    entier, tri = (V.verifier(d, ch, prop.get("repartiteurs", {}), K25, voisines=v) for v in (True, False))
    return (prop["trouve"] and prop["resultat"]["verifications"] == entier["verifications"] and any("groupe" in v for v in entier["verifications"])
            and tri["verifications"] == [v for v in entier["verifications"] if "groupe" not in v]), (prop["trouve"], len(entier["verifications"]), len(tri["verifications"]))


essai("BOIS-23 · la filière proposée est jugée en entier, charges voisines comprises ; le premier tri n'ôte que ces lignes-là", b23_proposition)


def b23_morceaux():
    """Le reste de F7 (28/11/2026) : une file d'étais et une filière en travers se jugent sur leur emprise, quel que soit le découpage. File de
    2 m × 0,10 m, 60 kN/m : 120 kN, u1 = 2 × 2 100 + 2 136 = 6 336 mm, v_Ed = 180 000/(6 336 × 170) = 0,1671 : 27,8 % (avant : un morceau de
    0,25 m, 15 kN sur 700 + 2 136 = 2 836 mm, 7,8 %). HEB 140 de 3 m en travers sous 250 kN, As 785 : 375 000/((6 280 + 2 136) × 170) =
    0,2621 pour 0,542 : 48,3 % (avant 31,2 % sous son morceau le plus chargé, un mètre de filière)."""
    d, vus = M.DalleBA(**D200), {}
    for pas in (0.25, 0.10, 0.40):
        p = Parametres(k_flexion_heft240=2.5, pas_lineaire=pas)
        file_ = V.verifier(d, [M.ChargeLineaire("L1", 2.5, 8.0, 2.0, 0.10, 60.0, M.EN_TRAVERS)], {}, p)
        vus[pas] = (pire_local(file_, "poinçonnement"), pire_local(file_, "pression localisée")[0])
    f = BIB.filiere_profil("HEB 140", 3.0, 3.0, 3.0, refs=["E"])
    trav = V.verifier(M.DalleBA(nom="D", L=6.0, largeur=6.0, h=0.20, d=0.17, As_inf=785.0), [M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 250.0)], {"E": f}, K25)
    po = pire_local(trav, "poinçonnement")
    morceau = max(v["taux"] for v in lignes(trav, "local", "poinçonnement sous") if "groupe" not in v)
    return (all(pres(v[0][0], 0.2777, 1e-3) and v[0][1] == "poinçonnement sous L1" and pres(v[1], vus[0.25][1], 1e-9) for v in vus.values())
            and pres(po[0], 0.4834, 1e-3) and po[1] == "poinçonnement sous HEB 140 · 3,00 m" and pres(morceau, 0.3117, 1e-3)), (vus, po, morceau)


essai("BOIS-23 · file d'étais de 2 m, 60 kN/m : 7,8 → 27,8 % quel que soit le pas ; HEB 140 de 3 m en travers sous 250 kN : 31,2 → 48,3 %", b23_morceaux)


def b23_sans():
    """Ce qui ne bouge pas : des charges à 4d ou plus l'une de l'autre (0,68 m entre semelles : pas de groupe, 0,67 m : un groupe), un stock
    (charge répartie : son tranchant est jugé par mètre), une charge nulle, des hourdis sans p_adm."""
    d = M.DalleBA(**D200)
    paire = lambda e, P2=40.0: V.verifier(d, [M.Empreinte("T1", 2.0, 8.0, 0.15, 0.15, 40.0), M.Empreinte("T2", 2.0 + 0.15 + e, 8.0, 0.15, 0.15, P2)], {}, K25)  # noqa: E731
    stock_ = V.verifier(d, [M.ChargeSurfacique("S1", 1.0, 7.0, 1.2, 1.2, 10.0)], {}, K25)
    h = V.verifier(M.Hourdis(nom="H", L=7.2, n_elements=8, g=2.78, M_Rd=134.0, V_Rd=96.0),
                   [M.Empreinte("T1", 2.0, 4.2, 0.15, 0.15, 10.0), M.Empreinte("T2", 2.0, 4.2, 0.15, 0.15, 10.0)])
    vus = ["groupes" in r for r in (paire(0.681), paire(0.679, 40.0), paire(0.1, 0.0), stock_, h)]
    return vus == [False, True, False, False, False], vus


essai("BOIS-23 · bornes : 4d d'écart, un groupe en deçà, aucun au-delà ; ni un stock, ni une charge nulle, ni une membrure sans p_adm", b23_sans)


def b23_deux_bords():
    """Dalle étroite, B = 1,00 m, d 170 : deux semelles de 150 au milieu de la largeur, x = 2,4 et 2,6 m, 60 kN chacune. Enveloppe 350 × 150 : le contour
    intérieur fait 1 000 + 4π × 170 = 3 136 mm, celui d'un bord 2 × (425 + 150) + 350 + 2π × 170 = 2 568, celui qui va d'un bord à l'autre, deux
    fois la largeur, 2 000 : c'est lui. v_Ed = 1,5 × 120 000/(2 000 × 170) = 0,529 N/mm² (0,412 par le bord, 0,338 à l'intérieur ; relecture du 24/12/2026 :
    rien ne tenait ce contour pour un groupe). Et sur 60 dalles étroites, deux charges : jamais un contour plus long que 2·B."""
    import random
    rnd, ko = random.Random(5), []
    r = V.verifier(M.DalleBA(**{**D200, "largeur": 1.0}), [M.Empreinte("A", 2.4, 0.5, 0.15, 0.15, 60.0), M.Empreinte("B", 2.6, 0.5, 0.15, 0.15, 60.0)], None, K25)
    v = next(x for x in lignes(r, "local") if x["objet"] == "poinçonnement sous A + B")
    for _ in range(60):
        B, P = round(rnd.uniform(0.6, 1.4), 2), rnd.uniform(20, 80)
        x, y, dx, dy = 2.0, rnd.uniform(0.1, B - 0.1), rnd.uniform(0.0, 0.5), rnd.uniform(-0.2, 0.2)
        r = V.verifier(M.DalleBA(**{**D200, "largeur": B}), [M.Empreinte("A", x, y, 0.15, 0.15, P), M.Empreinte("B", x + dx, min(max(y + dy, 0.0), B), 0.15, 0.15, P)], None, K25)
        pire = max((x["E"] for x in lignes(r, "local") if x["objet"].startswith("poinçonnement sous A")), default=0.0)
        if pire < 1.5 * 2 * P * 1e3 / (2 * B * 1e3 * 170.0) - 1e-9:
            ko.append((B, P, y, dx, dy, pire))
    return pres(v["E"], 1.5 * 120e3 / (2000 * 170), 1e-9) and "deux bords" in v["methode"] and not ko, (v["E"], v["methode"], ko[:3])


essai("BOIS-23 · dalle de 1,00 m de large : le contour d'un groupe qui va d'un bord à l'autre, 0,529 N/mm², et jamais un contour plus long que 2·B", b23_deux_bords)


def b23_ecran():
    """La liste, la fenêtre refaite à la main (240 kN, 350 × 350, u1 = 3 536 mm, 0,599 pour 0,602), la note (une ligne), le sélecteur d'un
    répartiteur (l'effet local de T1 est celui du groupe), la méthode."""
    e = note(*DALLE23, *[s for k, (x, y) in enumerate((x, y) for x in ("2,4", "2,6") for y in ("4,7", "4,9")) for s in etancon("60", x, y, "150", k)])
    s = W.resultat(e)
    v, (p1, p2) = nu(s["volets"]), pages(e)
    res = calc(e)
    seul = W._taux_cible(dict(res, elements=[dict(x, taux=0.0) for x in res["elements"]]), W.PS._cas(e), ref="T1")[0]
    biais = nu(W.resultat(note(*DALLE23, *etancon("80", "2,3", "4,6", "150"), *etancon("80", "2,7", "5", "150", 1)))["volets"])
    dits = {"fenêtre": "Sous T1 + T2 + T3 + T4 · enveloppe a × b = 350 × 350 mm P = Σ P = 60,00 + 60,00 + 60,00 + 60,00 = 240,00 kN" in v,
            "u1": "u 1 = 2·(a + b) + 2π·2d = 2 × (350 + 350) + 4π × 170 = 3 536 mm" in v, "η": "η p = 0,599 N/mm² / 0,602 N/mm² = 99 %" in v,
            "hypothèse": "semelles à moins de 4d = 680 mm l'une de l'autre : jugées aussi ensemble" in v,
            "biais": "u 0 = le plus court tour des semelles = 1 731 mm u 1 = u 0 + 2π·2d = 1 731 + 4π × 170 = 3 868 mm" in biais,
            "note": "Poinçonnement sous T1 + T2 + T3 + T4 0,60 N/mm² 0,60 N/mm² 99,5 %" in p1 and ecrit("Σ P sur le contour de leur enveloppe (§6.4.2(1))", p2),
            "sélecteur": pres(seul, 0.995, 1e-3)}
    return all(dits.values()), (dits, seul, biais[biais.find("Sous T1 + T2"):][:700], p1[:200])


essai("BOIS-23 · la fenêtre « Effets locaux » se refait à la main (enveloppe, biais) ; la note, la méthode et le sélecteur suivent le groupe", b23_ecran)


# ------------------------------------------------------------------ CROI-10 · le coefficient acier d'une dalle et d'une prédalle
print("\n=== CROI-10 · dalle et prédalle : γs = 1,5 sous des moments de service, comme aux Dalles et aux Poutres ===")
from beton.dalle import moteur as MD  # noqa: E402
from beton.poutre import entree as EP  # noqa: E402


def dalle_neuve(type_="dalle", L="5,2", q="4", *plus):
    return ((["plancher", "type"], type_), (["plancher", "L"], L), (["plancher", "q_presentes"], q)) + plus


def gamma(v, type_="dalle"):
    return ((["plancher", type_, "gamma_s"], v),)


def aux_dalles(M_, h=20, d=17.0, beton="C30/37", dia=10, esp=150):
    """Au module Dalles, une dalle NEUVE de la même section sous le même moment (kN·m/m) : (acier nécessaire / posé, (hu,min/d)²)."""
    dalle = MD.nouvelle_dalle()
    dalle.update(h=h, beton=beton)
    s = dalle["sections"][0]
    s["My_inf"], s["faces"]["inf_y"] = M_, {"couches": [{"type": "barres", "d": dia, "esp": esp}], "yG": h - d}
    g = MD.verifier(dalle)["sections"][0]["grandeurs"]
    return g["As_req_inf_y"] / g["As_inf_y"], (g["hu_min"] / g["d_inf_y"]) ** 2


def c10_source():
    """UNE source : le γs d'une dalle neuve du module Dalles, égal à celui des Poutres. Et plus aucun « 1.15 » écrit dans le code du plancher."""
    import glob
    import tokenize
    e = W.nouvel_etat()["cas"][0]["plancher"]
    vus = [e["dalle"]["gamma_s"], e["predalle"]["gamma_s"], M.DalleBA(nom="D", L=5.0).gamma_s, M.Predalle(nom="P", L=5.0).gamma_s,
           MD.nouvelle_dalle()["gamma_s"], EP.DEFAUTS_POUTRE["gamma_s"]]
    ecrits = []
    for f in sorted(glob.glob("plancher/charges/*.py")) + sorted(glob.glob("api_web/plancher*.py")) + ["api_web/dessin_plancher.py"]:
        with open(f, "rb") as fh:
            ecrits += [(f, t.start[0]) for t in tokenize.tokenize(fh.readline) if t.type == tokenize.NUMBER and t.string in ("1.15", "434.8", "434.78")]
    return vus == [1.5] * 6 and not ecrits, (vus, ecrits)


essai("CROI-10 · une source : le γs d'une dalle et d'une prédalle neuves est celui du module Dalles (avant 1,15, écrit trois fois) → 1,5", c10_source)


def c10_etat():
    """Dalle neuve (C30/37, h 0,20, d 0,17, As 524 mm²/m, B500), L = 5,20 m, 4 kN/m² : w = 25 × 0,20 + 4 = 9 kN/m², M = 9 × 5,2²/8 = 30,42 kN·m/m.
    M_adm = min(64,0 ; 524 × 500/1,5 × 0,9 × 170 / 10⁶) = 26,72 : 113,8 % (avec 1,15 : 34,86, 87,3 %). Le contrôle à l'ELU, EN 1992-1-1 :
    M_Ed = (1,35 × 5 + 1,5 × 4) × 5,2²/8 = 43,10 ; Fs = 524 × 500/1,15 = 227,8 kN, z = 170 − 227 800/(2 × 1000 × 20) = 164,3 mm,
    M_Rd = 37,43 : 115 %. Le module Dalles, Ø10/150 (523,6 mm²/m), même moment : 113,9 %."""
    vus = {}
    for t in ("dalle", "predalle"):
        e = note(*dalle_neuve(t))
        r = calc(e)
        vus[t] = (lignes(r, "flexion")[0]["E"], r["taux_max"], ecran(e), "NON CONFORME" in pages(e)[0])
    dalles, fs = aux_dalles(30.42)[0], 524 * 500 / 1.15
    elu = (1.35 * 5 + 1.5 * 4) * 5.2 ** 2 / 8 / (fs * (170 - fs / 40000) / 1e6)
    return (all(pres(v[0], 30.42, 1e-9) and pres(v[1], 1.1384, 1e-4) and v[2] == (114, "Non conforme") and v[3] for v in vus.values())
            and pres(dalles, 1.139, 1e-3) and pres(elu, 1.1515, 1e-3)), (vus, dalles, elu)


essai("CROI-10 · dalle et prédalle neuves, L 5,20 m, 4 kN/m² : avant « Conforme · 87 % » → après « Non conforme · 114 % », comme aux Dalles (114 %) "
      "et comme à l'ELU (115 %)", c10_etat)


def c10_relation():
    """Les relations : sur 40 dalles tirées au sort sous charge répartie, le taux de flexion du plancher est celui du module Dalles sous le même
    moment, max(As,req/As ; (hu,min/d)²), aux valeurs par défaut des deux. Et la méthode de service garde sa marge : le taux à l'ELU
    (bloc rectangulaire, γs 1,15, γc 1,5) ne dépasse jamais 1,15 fois le taux affiché — il allait à 1,40 fois avec γs = 1,15."""
    import random
    rnd, ecarts, marge = random.Random(10), [], 0.0
    for _ in range(40):
        h, dia, esp, beton = rnd.choice((16, 18, 20, 25, 30)), rnd.choice((8, 10, 12, 16)), rnd.choice((100, 150, 200)), rnd.choice(("C25/30", "C30/37", "C35/45"))
        d, As, L, q = h - 3.0, math.pi * dia ** 2 / 4 * 1000 / esp, rnd.uniform(2.5, 7.0), rnd.uniform(0.0, 10.0)
        r = V.verifier(M.DalleBA(nom="D", L=L, largeur=6.0, h=h / 100, d=d / 100, beton=beton, As_inf=As, q_presentes=q), [])
        f = lignes(r, "flexion")[0]
        if not pres(f["taux"], max(aux_dalles(f["E"], h, d, beton, dia, esp)), 1e-6):
            ecarts.append((h, dia, esp, beton, f["taux"], aux_dalles(f["E"], h, d, beton, dia, esp)))
        Fs, fcd = As * 500 / 1.15, float(beton[1:3]) / 1.5
        elu = (1.35 * 25 * h / 100 + 1.5 * q) * L ** 2 / 8 / (Fs * (10 * d - Fs / (2000 * fcd)) / 1e6)
        marge = max(marge, elu / f["taux"])
    return not ecarts and marge <= 1.15, (marge, ecarts[:3])


essai("CROI-10 · relation : 40 dalles — le taux de flexion est celui du module Dalles sous le même moment, et l'ELU ne le dépasse pas de plus de 15 %",
      c10_relation)


def c10_enregistree():
    """Une note enregistrée avec γs = 1,15 garde SA valeur (87,3 %), mais ne conclut plus : « À vérifier », le message rouge sous le verdict, une fois,
    et où le régler ; la note imprimée aussi. La borne : 1,49 le dit, 1,5 et 1,6 non. Un hourdis, dont le M_Rd vient du catalogue,
    n'est pas concerné ; un cas non conforme le reste, et le dit."""
    e = W.normaliser(json.loads(json.dumps(note(*dalle_neuve(), *gamma("1,15")))))
    s, dit = W.resultat(e), "coefficient acier γs = 1,15 sous des moments de service, 1,5 dans la méthode"
    h, p1 = nu(s["resultat"]).replace("γ s", "γs"), pages(e)[0]
    etats = {v: ecran(note(*dalle_neuve("dalle", "4,4"), *gamma(v)))[1] for v in ("1,15", "1,49", "1,5", "1,6")}
    hourdis_ = note(*hourdis("7,2", "SP 200-6X"))
    hourdis_["cas"][0]["plancher"]["dalle"]["gamma_s"] = 1.15
    nok = note(*dalle_neuve("predalle", "6", "8"), *gamma("1,15", "predalle"))
    return (e["cas"][0]["plancher"]["dalle"]["gamma_s"] == 1.15 and pres(calc(e)["taux_max"], 0.8727, 1e-4) and ecran(e)[1] == "À vérifier"
            and h.count(dit) == 1 and "Où compléter · Section 2 : γs = 1,5" in h and "À VÉRIFIER" in p1 and "CONFORME" not in p1 and dit in p1
            and etats == {"1,15": "À vérifier", "1,49": "À vérifier", "1,5": "Conforme", "1,6": "Conforme"}
            and not calc(hourdis_)["a_verifier"] and ecran(nok)[1] == "Non conforme" and dit in nu(W.resultat(nok)["resultat"]).replace("γ s", "γs")), \
        (h[:700], etats, ecran(e), ecran(nok))


essai("CROI-10 · note rouverte à γs = 1,15 : valeur gardée (87 %), « À vérifier » et un message rouge, à l'écran et dans la note ; 1,5 : rien ; "
      "hourdis non concernés", c10_enregistree)


def c10_armature_minimale():
    """Une dalle sous l'armature minimale est « non conforme » au module Dalles ; elle n'est plus « Conforme » ici (relecture du 24/12/2026). C30/37,
    h 0,20 : f_ctm = 0,30 × 30^(2/3) = 2,896 N/mm², As,min = 0,26 × 2,896/500 × 1 000 × 200 = 301,2 mm²/m (0,0013·b·h = 260). As 251 (Ø 8 tous les
    200) sous 1 kN/m², L 3 m : M = 6 × 9/8 = 6,75 pour 251 × 333,3 × 0,9 × 170/10⁶ = 12,8 kN·m/m, 53 % : « À vérifier », et où le régler."""
    e = note(*dalle_neuve("dalle", "3", "1"), (["plancher", "dalle", "As_inf"], "251"))
    h, p1 = nu(W.resultat(e)["resultat"]), pages(e)[0]
    dit = "= 251 mm²/m, sous l'armature minimale de 302 mm²/m (EN 1992-1-1 §9.3.1.1) : la dalle peut rompre dès qu'elle fissure"
    import random
    rnd, ko, vus = random.Random(9), [], [0, 0]
    for _ in range(60):
        h_, dia, esp, beton = rnd.choice((15, 20, 25, 30, 40)), rnd.choice((8, 10, 12)), rnd.choice((100, 150, 200)), rnd.choice(("C20/25", "C30/37", "C40/50"))
        d, As = h_ - 3.0, math.pi * dia ** 2 / 4 * 1000 / esp
        r = V.verifier(M.DalleBA(nom="D", L=2.0, largeur=6.0, h=h_ / 100, d=d / 100, beton=beton, As_inf=As, q_presentes=1.0), [])
        dalle = MD.nouvelle_dalle()
        dalle.update(h=h_, beton=beton)
        dalle["sections"][0]["My_inf"], dalle["sections"][0]["faces"]["inf_y"] = 1.0, {"couches": [{"type": "barres", "d": dia, "esp": esp}], "yG": h_ - d}
        sous = As < MD.verifier(dalle)["sections"][0]["grandeurs"]["As_min_inf_y"]
        vus[sous] += 1
        if bool(r["a_verifier"]) != sous or (sous and r["statut"] != "attention"):
            ko.append((h_, dia, esp, beton, sous, r["statut"]))
    return (ecran(e) == (53, "À vérifier") and dit in h and "Où compléter · Section 2 : A s" in h and dit in p1 and "À VÉRIFIER" in p1
            and ecran(note(*dalle_neuve("dalle", "3", "1"), (["plancher", "dalle", "As_inf"], "302")))[1] == "Conforme" and not ko and min(vus) >= 15), (ecran(e), h[:500], ko[:3], vus)


essai("CROI-10 · dalle sous l'armature minimale (251 pour 302 mm²/m) : avant « Conforme · 53 % », « Non conforme » aux Dalles → après « À vérifier », et 60 dalles "
      "tirées : la même limite que le module Dalles", c10_armature_minimale)


# ------------------------------------------------------------------ CROI-12 · la note écrit les coefficients du calcul
print("\n=== CROI-12 · la note écrit le γs de la dalle, et les γG et γQ du cas ===")


def c12_gamma_s():
    """La ligne de données d'une dalle et d'une prédalle : γs tel que saisi, et fyd = 500/γs qu'il donne — 500,0, 434,8, 333,3."""
    vus = {}
    for t in ("dalle", "predalle"):
        for v, fyd in (("1", "500,0"), ("1,15", "434,8"), ("1,5", "333,3"), ("1,35", "370,4")):
            p1, p2 = pages(note(*dalle_neuve(t), *gamma(v, t)))
            vus[(t, v)] = f"fyk = 500 N/mm², γs = {v} (fyd = {fyd} N/mm²)" in p1 and ecrit("fyd = fyk/γs", p2)
    return all(vus.values()), vus


essai("CROI-12 · dalle et prédalle : la note écrit γs et fyd (avant : ni l'un ni l'autre, les notes à 1,15 et à 1,5 se lisaient pareil)", c12_gamma_s)


def c12_gammas():
    """Un cas à γG = 1,2 et γQ = 1,3 : ces valeurs partout, dans la règle de la note et dans la vue « Méthode » ; plus jamais
    1,35 et 1,5. Au cas par défaut, la règle reste celle de l'ancien écran, mot pour mot."""
    e = note(*hourdis("7,2", "SP 200-6X"), (["params", "gamma_G"], "1,2"), (["params", "gamma_Q"], "1,3"))
    p1, p2 = pages(e)
    textes = {"note": p1, "écran": p2.replace("γ G", "γG").replace("γ Q", "γQ")}
    regles = {k: re.findall(r"γG = ([\d,]+)|γQ = ([\d,]+)", t) for k, t in textes.items()}
    valeurs = {k: {a or b for a, b in v} for k, v in regles.items()}
    return ("avec γG = 1,2 et γQ = 1,3" in textes["écran"] and "γG = 1,2 sur les poids propres, γQ = 1,3 sur les charges de chantier (ELU)" in p1 and valeurs == {"note": {"1,2", "1,3"}, "écran": {"1,2", "1,3"}}
            and ME.sections(Parametres()) == ME.SECTIONS), (valeurs, len(regles["note"]))


essai("CROI-12 · hourdis à γG = 1,2 et γQ = 1,3 : la note et la vue « Méthode » écrivent ces valeurs, et elles seules (avant 1,35 et 1,5 en page 2)",
      c12_gammas)


def nombres(t) -> set:
    """Les nombres écrits dans un texte, les milliers réunis."""
    t = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", t)
    return {round(float(x.replace(",", ".")), 6) for x in re.findall(r"\d+(?:,\d+)?", t)}


def c12_poids_et_torsion():
    """Deux grandeurs que les corrections du 24/12/2026 ont mises dans le calcul (relecture) : la masse d'un répartiteur, et les âmes, T_Ed et V_ET de la
    torsion d'un hourdis posé. SP 400-5 posés, L 10 m, 58 kN en (2,3 ; 4,5) sur une tôle de 84,8 kg ; une HEB 140 (33,722 kg/m). La note les écrit
    toutes, et un nombre que l'on change y change."""
    def fiche(m):
        return note(*hourdis("7,2", "SP 265-6X"), *[(["note", "fiche_rep", k], v) for k, v in (("nom", "Ma plaque"), ("A", "1000"), ("B", "1000"), ("t", "50"),
                    ("masse", m), ("enregistrer", "1"))], *etancon("30", "3,6", "4,2"), (["appuis", 0, "repartiteur"], "plateau:Ma plaque"))
    vus = {m: (f", {ecrit} kg." in pages(fiche(m))[0], calc(fiche(m))["taux_max"]) for m, ecrit in (("393", "393"), ("1500", "1 500"))}
    fil = pages(note(*hourdis("7,2", "SP 265-6X"), *etancon("30", "3,6", "4,2"), *filiere("HEB 140", "3,6", "3,6", "4,2")))[0]
    e = note(*hourdis("10", "SP 400-5"), *POSES, *etancon("58", "2,3", "4,5", "300"), *TOLE)
    t, p1 = lignes(calc(e), "torsion")[0], pages(e)[0]
    a = W._calculer(e, W.PS._cas(e))["plancher"].ames
    fr = lambda x, n: f"{x:.{n}f}".replace(".", ",")  # noqa: E731
    dits = [f"b = {fr(a['b'] * 1e3, 1)} mm", f"b_w = {fr(a['b_w'] * 1e3, 1)} mm", f"Σb_w = {fr(a['somme'] * 1e3, 1)} mm",
            f"Torsion de H4, appui A : T_Ed = {fr(t['T_Ed'], 2)} kNm, soit V_ET = {fr(t['V_ET'], 2)} kN ajoutés à V_Ed = {fr(t['E'] - t['V_ET'], 2)} kN"]
    cles = pages(note(*hourdis("10", "SP 400-5"), *etancon("58", "2,3", "4,5", "300"), *TOLE))[0]
    return (all(v[0] for v in vus.values()) and vus["393"][1] < vus["1500"][1] and "F1 : HEB 140 3,60 m, S235, f = 235 N/mm², E = 210 000 N/mm², 33,7 kg/m." in fil and "f = 225 N/mm², 84,8 kg." in p1
            and all(ecrit(x.replace(",0 mm", " mm"), p1) for x in dits) and not ecrit("Σb_w", cles)), \
        (vus, [x for x in dits if not ecrit(x.replace(",0 mm", " mm"), p1)], p1[-900:])


essai("CROI-12 · la masse des répartiteurs, et les âmes, T_Ed et V_ET d'un hourdis posé, se lisent dans la note (avant : ni l'une ni les autres)", c12_poids_et_torsion)


def c12_saisies():
    """La relation : une note se refait avec ce qu'elle écrit. Chaque nombre saisi qui change un effort, une résistance ou un taux est parmi les
    nombres de la note (en m, en mm, ou en % pour la part du tranchant) — dalle, prédalle, hourdis, hypothèses. Elle a trouvé aussi k (Heft 240),
    αcc et les parts C.1."""
    charge, parts = etancon("40", "2,1", "4,8", "300"), (["plancher", "hourdis", "parts_annexe_C"], "0:0,5 ; 1:0,25")
    nus = (*hourdis("7,2", "SP 200-6X", parts), *etancon("20", "3,6", "4,2", "300"), *TOLE)
    champs = [((*dalle_neuve(t), (["plancher", t, "As_inf"], "1570"), *charge), chemin, v) for t in ("dalle", "predalle") for chemin, v in (
        (["plancher", "L"], "5,3"), (["plancher", "q_presentes"], "2,3"), (["params", "gamma_Q"], "1,43"), (["params", "alpha_cc"], "0,87"),
        (["params", "k_flexion_heft240"], "2,3"), *((["plancher", t, k], x) for k, x in (
            ("h", "0,213"), ("d", "0,173"), ("As_inf", "1023"), ("gamma_s", "1,45"), ("h1", "0,03"), ("fck_t", "27"))))]
    champs += [(nus, chemin, v) for chemin, v in (
        (["plancher", "L"], "7,3"), (["plancher", "q_presentes"], "1,7"), (["params", "gamma_G"], "1,27"), (["params", "gamma_Q"], "1,43"),
        (["params", "part_tranchant_element"], "0,73"), (["plancher", "hourdis", "parts_annexe_C"], "0:0,46 ; 1:0,27"),
        *((["plancher", "hourdis", k], x) for k, x in (("g", "3,1"), ("M_Rd", "81"), ("V_Rd", "93"), ("p_loc_adm", "2,7"), ("M_cr", "31"))))]
    muets, influents = [], 0
    for depart, chemin, v in champs:
        a, b = note(*depart), note(*depart, (chemin, v))
        cle = [[(x["famille"], x["E"], x["R"], x["taux"]) for x in calc(e)["verifications"]] for e in (a, b)]
        if cle[0] == cle[1]:
            continue
        influents += 1
        ecrits = nombres(pages(b)[0])                              # (la note seule : la méthode de l'écran n'y est plus)
        for x in re.findall(r"(?<!\d)\d+(?:,\d+)?", v) if ":" not in v else re.findall(r":(\d+,\d+)", v):
            x = float(x.replace(",", "."))
            if not any(abs(y - z) < 1e-6 for y in ecrits for z in (x, 1000 * x, 100 * x)):
                muets.append(("/".join(map(str, chemin)), v))
    return not muets and influents >= 28, (influents, muets)


essai("CROI-12 · relation : chaque nombre saisi qui change le calcul d'une dalle, d'une prédalle ou d'un hourdis se lit dans la note — avec γs, k, "
      "αcc et les parts C.1, qui n'y étaient pas", c12_saisies)


# ------------------------------------------------------------------ les effets croisés du § 13 et du § 14 de la doc
print("\n=== RÉUNION · ce que les corrections du § 13 et du § 14 changent l'une à l'autre ===")


def fil_bois(b, h, P, sem, x, y, lon="2,4", x_f="3", y_f="2,4", sens="y", E=None, *plus):
    """Un étançon de P kN (semelle ``sem``) sur une filière C24 b × h (f = 16,6 N/mm²) de ``lon`` m centrée en (x_f, y_f), SP 400-7, L 6 m."""
    return note(*hourdis("6", "SP 400-7"), *[(["note", "fiche_rep", k], v) for k, v in (("type", "filiere"), ("nom", "Poutre C24"), ("materiau", "Bois C24"),
                ("f", "16,6"), ("A", str(b)), ("B", str(h)), ("masse", "8"), ("enregistrer", "1"))], *etancon(P, x, y, str(sem)),
                (["appuis", 0, "repartiteur"], "filiere:nouvelle"), (["filieres", 0, "nom"], "Poutre C24"), (["filieres", 0, "longueur"], lon),
                (["filieres", 0, "orientation"], sens), (["filieres", 0, "x"], x_f), (["filieres", 0, "y"], y_f), *plus)


def ecrasement(e):
    return next(v for v in calc(e)["verifications"] if v.get("critere") == "écrasement")


def r_contact():
    """C24 100 × 200, 20 kN, semelle 150 × 150 : F_d = 30 000 N, limite 1,25 × 2,5 × 16,6/24 = 2,1615 N/mm². Au milieu : 100 × (150 + 60) mm,
    1,429 N/mm², 66 %. L'axe de la charge à 30 mm de celui du bois : la résultante passe sous la charge, donc 2 × (50 − 30) = 40 mm de large,
    3,571 N/mm², 165 %, et non toujours 100 mm. À 40 mm du bout : 2 × 40 = 80 mm de long, l_ef = 80 + 30 d'un seul côté = 110, 2,727 N/mm², 126 %
    (115 mm et 145 comptés avant : 96 %). Dans le sens porteur, la même charge décalée : 165 %, et la filière presse le plancher sur la même
    largeur, 40 mm. Posée sur le bord même (0,05 m), elle n'y tient pas."""
    R = 1.25 * 2.5 * 16.6 / 24
    etats = {"au milieu": (("3", "2,4"), 100, 210, False), "décalée de 30 mm": (("3,03", "2,4"), 40, 210, True), "à 40 mm du bout": (("3", "1,24"), 100, 110, True)}
    vus = {}
    for nom, (xy, b, lef, dec) in etats.items():
        v = ecrasement(fil_bois(100, 200, "20", 150, *xy))
        vus[nom] = pres(v["E"], 30e3 / (b * lef)) and pres(v["R"], R) and bool(v.get("decalee")) == dec and ("semelle décalée" in v["methode"]) == dec
    e = fil_bois(100, 200, "20", 150, "3", "4,23", y_f="4,2", sens="x")
    v, r = ecrasement(e), calc(e)
    vus["sens porteur"] = pres(v["taux"], 30e3 / (40 * 210) / R) and pres(r["patches"][0]["b"], 0.040) and pres(v["b"], 40.0)
    fen = nu(W.resultat(fil_bois(100, 200, "20", 150, "3,03", "2,4"))["volets"])
    vus["la fenêtre"] = ("ne compte que la partie du bois symétrique autour de l'axe de la charge" in fen and "× 10³/(40 × 210)" in fen
                         and "semelle décalée" not in nu(W.resultat(fil_bois(100, 200, "20", 150, "3", "2,4"))["volets"]))
    bord = calc(fil_bois(100, 200, "20", 150, "3,05", "2,4"))
    vus["sur le bord"] = bord["statut"] == "nok" and 10 < bord["taux_max"] < 100
    return all(vus.values()), vus


essai("RÉUNION · filière C24, étançon de 20 kN décalé de 30 mm : avant 66 % d'écrasement comme au milieu → après 165 % ; à 40 mm du bout, 96 → 126 % ; dans les "
      "deux sens, la règle d'un plateau décalé", r_contact)


def r_contact_relation(n=90):
    """Sur ``n`` charges tirées sur une filière en bois, dans ses deux sens, bords et bouts compris : la largeur est 2·min(a/2 ; b/2 − |écart|), la
    longueur 2·min(a/2 ; distance au bout le plus proche), allongée de 30 mm au plus de chaque côté où il reste du bois ; jamais plus que le
    recouvrement de la semelle et du bois, égale à lui pour une charge centrée loin des bouts."""
    import random
    rnd, ko, vus = random.Random(24), [], [0, 0]
    fr = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
    for _ in range(n):
        b, h, sem, L, P = rnd.choice([75, 100, 150, 200]), rnd.choice([200, 300]), rnd.choice([80, 150, 300]), rnd.choice([1.8, 2.4]), rnd.choice([2, 10, 40])
        ec = 0.0 if rnd.random() < 0.3 else round(rnd.uniform(-b / 2 + 4, b / 2 - 4)) / 1e3
        s = round(rnd.choice([rnd.uniform(0.01, 0.2), L - rnd.uniform(0.01, 0.2), rnd.uniform(0.2, L - 0.2)]), 3)
        sens = rnd.choice("xy")
        x, y = (3 + ec, 1.2 + s) if sens == "y" else (3 - L / 2 + s, 4.2 + ec)
        v = ecrasement(fil_bois(b, h, str(P), sem, fr(x), fr(y), fr(L), "3", fr(1.2 + L / 2) if sens == "y" else "4,2", sens))
        larg, l = 2 * min(sem / 2, b / 2 - abs(ec) * 1e3), 2 * min(sem / 2, s * 1e3, (L - s) * 1e3)
        lef = l + sum(max(0.0, min(30.0, l, libre)) for libre in (s * 1e3 - l / 2, (L - s) * 1e3 - l / 2))
        plein = min(sem / 2, b / 2 - ec * 1e3) + min(sem / 2, b / 2 + ec * 1e3)
        centree = abs(ec) < 1e-9 and sem / 2e3 <= s <= L - sem / 2e3
        vus[centree] += 1
        if not (pres(v["b"], larg, 1e-6) and pres(v["l"], l, 1e-6) and pres(v["E"], 1.5e3 * P / (larg * lef), 1e-6) and larg <= plein + 1e-6 and (not centree or pres(larg, plein))):
            ko.append((b, sem, L, sens, ec, s, v["b"], larg, v["l"], l))
    return not ko and min(vus) >= 10, (vus, ko[:3])


essai("RÉUNION · relation : 90 charges sur une filière en bois, bords et bouts compris — le contact est symétrique autour de l'axe de la charge", r_contact_relation)


def r_fenetre():
    """Dans le sens porteur, une filière n'est pas une poutre sur des ressorts : la fenêtre « Filières » ne le dit que pour une filière en travers — en
    acier comme en bois, dont l'écrasement et le cisaillement sont écrits dans les deux sens."""
    vus = {}
    for nom, sens, y_f, bois in (("bois en travers", "y", "2,4", True), ("bois, sens porteur", "x", "2,4", True), ("acier en travers", "y", "2,4", False), ("acier, sens porteur", "x", "2,4", False)):
        e = fil_bois(100, 200, "10", 150, "3", "2,4", y_f=y_f, sens=sens)
        if not bois:
            W._faire(e, (["filieres", 0, "nom"], "HEB 140"))
        t = nu(W.PF._fen_filiere(W.PS._cas(e), W._calculer(e, W.PS._cas(e))))
        vus[nom] = ("un ressort par élément" in t) == (sens == "y") and ("Écrasement sous T1" in t) == bois and ("dans le sens porteur, L =" in t) == (sens == "x")
    return all(vus.values()), vus


essai("RÉUNION · fenêtre « Filières » : « poutre d'Euler sur appuis élastiques » en travers seulement, en acier comme en bois", r_fenetre)


def r_module_nul():
    """Un fichier dont une fiche a E = 0 : vide, comme à la saisie. Une filière en C24 prend les 11 000 MPa de sa classe, un plateau n'en a pas besoin ;
    aucune des deux notes n'est « à corriger », et leur calcul est celui de la fiche sans E."""
    vus = {}
    f = fil_bois(100, 200, "10", 150, "3", "2,4")
    p = note(*hourdis("6", "SP 400-7"), *[(["note", "fiche_rep", k], v) for k, v in (("nom", "Tôle à moi"), ("A", "400"), ("B", "400"), ("t", "30"), ("masse", "38"),
             ("enregistrer", "1"))], *etancon("10", "3", "2,4"), (["appuis", 0, "repartiteur"], "plateau:Tôle à moi"))
    for nom, e in (("filière", f), ("plateau", p)):
        rendus = []
        for E in (0, 0.0, None):
            d = json.loads(json.dumps(e))
            d["fiches"]["repartiteurs"][0]["E"] = E
            d = W.normaliser(d)
            rendus.append((d["fiches"]["repartiteurs"][0]["E"], W.hors_bornes(d, W.PS._cas(d)), calc(d).get("taux_max")))
        vus[nom] = rendus[0] == rendus[1] == rendus[2] and rendus[0][:2] == (None, []) and pres(rendus[0][2], calc(e)["taux_max"], 1e-9)
    return all(vus.values()), vus


essai("RÉUNION · une fiche à E = 0 dans un fichier : vide, comme à la saisie (le E de son matériau), et non « à corriger »", r_module_nul)


def r_balayage():
    """La note d'exemple « hourdis » est « À vérifier · 96 % » (H2, H3 et H7 en zone fissurée) à la place de l'engin, x = 3,60 : aucune position n'est
    admissible, et les quatre positions du milieu ne sont qu'à vérifier. La phrase le dit, à l'écran et dans la note ; le bandeau les peint en ocre."""
    e = W.exemple("hourdis")
    b = OP.balayage(e, W.PS._cas(e), calc(e), "E1")["balayage"]
    dit = "Positions à vérifier du centre de l'engin : de 3,45 à 3,75 m par pas de 10 cm (4 positions sur 26) ; aucune n'est admissible telle quelle."
    svg = next(v for v in W.resultat(e)["vues"] if v["cle"] == "balayage")["svg"]
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : le bandeau est composé pour chaque feuille (PC, tablette, téléphone — part E2b) ; ses
    #  26 positions se lisent dans CHAQUE composition, et non une fois dans tout le fragment, qui en porte maintenant trois)
    t = nu(svg)
    peint = {k: re.findall(r'<rect [^>]*fill="(#86efac|#fca5a5|#fcd34d)"', c) for k, c in CD.compositions(CD.dessin(svg)).items()}
    return (b["zones"] == [] and b["zones_a_verifier"] == [[3.45, 3.75]] and dit in t.replace("&#x27;", "'") and dit in pages(e)[0] and "ocre : à vérifier" in t
            and peint and all(p == ["#fca5a5"] * 11 + ["#fcd34d"] * 4 + ["#fca5a5"] * 11 for p in peint.values())
            and ecran(e) == (96, "À vérifier")), (b["zones"], b["zones_a_verifier"], peint, t[-300:])


essai("RÉUNION · balayage de l'exemple : avant « Aucune position admissible » sous un cas « À vérifier · 96 % » → après les positions à vérifier nommées, à l'écran "
      "et dans la note", r_balayage)


def r_balayage_relation(n=14):
    """Sur ``n`` engins tirés (hourdis clavetés ou posés, sur tôles) : une position est annoncée « à vérifier » si, et seulement si, le calcul direct de l'engin
    posé là est conforme sauf une ligne à vérifier ; admissible, s'il l'est tout court ; ni l'un ni l'autre, s'il ne l'est pas."""
    import random
    rnd, ko, vus = random.Random(7), [], {"admissible": 0, "à vérifier": 0, "non": 0}
    engins, x_de = list(ET.gabarits(W.nouvel_etat())), lambda s: float(s.replace(",", "."))  # noqa: E731

    def zones(t):
        return [(x_de(a), x_de(c or a)) for a, c in re.findall(r"(?:de |à )(\d+,\d+)(?: à (\d+,\d+))? m", t)]
    for _ in range(n):
        g = rnd.choice(engins)
        e = note(*hourdis(f"{rnd.uniform(6, 9):.1f}".replace(".", ","), rnd.choice(["SP 265-6X", "SP 320-6", "SP 320-11", "SP 400-7", "SP 400-11"])),
                 (["plancher", "hourdis", "etat"], rnd.choice(["poses", "clavetes"])), (["charges", "+engin"], g),
                 *[(["charges", 0, "P", j], str(rnd.randint(25, 80))) for j in range(len(ET.gabarits(W.nouvel_etat())[g]["appuis"]))], *TOLE, (["appuis", 0, "idem"], "1"))
        r = calc(e)
        if r["statut"] == "refus":
            continue
        b = OP.balayage(e, W.PS._cas(e), r, "E1")["balayage"]
        bon, _, reserve = OP.legende_balayage(b).partition(" ; à vérifier : ")
        reserve = bon if bon.startswith("Positions à vérifier ") else reserve
        c0, x0 = W.PS._cas(e)["charges"][0], W.PS._cas(e)["charges"][0]["x"]
        for pt in b["points"][::3]:
            c0["x"] = pt["x"]
            d = calc(e)
            attendu = "non" if d["statut"] not in ("ok", "attention") else "à vérifier" if d["a_verifier"] else "admissible"
            dit = next((m for m, t in (("admissible", bon if b["zones"] else ""), ("à vérifier", reserve)) if any(a - 0.006 <= pt["x"] <= c + 0.006 for a, c in zones(t))), "non")
            vus[attendu] += 1
            if dit != attendu:
                ko.append((g[:20], pt["x"], dit, attendu, OP.legende_balayage(b)))
        c0["x"] = x0
    return not ko and min(vus.values()) >= 15, (vus, ko[:3])


essai("RÉUNION · relation : 14 engins — chaque position annoncée admissible, à vérifier, ou tue, comme le calcul direct de l'engin posé là", r_balayage_relation)


print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, str(info)[:300])
sys.exit(1 if KO else 0)
