# -*- coding: utf-8 -*-
"""Second audit (23/12/2026) — garde-corps : les CHARGES, la main courante continue, la pièce d'angle, les saisies et la
conclusion de la note. Une section par constat corrigé : l'état du constat (ANCIEN → NOUVEAU dans l'intitulé), ses bornes, puis la
relation générale balayée sur plusieurs états. Les nombres attendus sont refaits À LA MAIN (ci-dessous, et en tête de chaque
section) ou par un calcul écrit ici, jamais par le moteur. Chaque contrôle rougit quand on retire sa correction (mutations
jouées sur une copie, rapport de l'audit). La platine et ses ancrages : tests/test_audit_garde_corps.py.

    /usr/bin/python3.12 tests/test_garde_corps_charges.py

À LA MAIN — le garde-corps neuf (RHS 50x30x3 : W_el,y = 5,42 cm³, I_y = 13,56 cm⁴ ; H = 1 100 mm, 4 travées de 900 mm) :
- 1 kN/m : P = 1 × 0,90 = 0,90 kN ; M = 0,90 × 1,10 = 0,99 kN·m ; f = 900·1100³/(3·210000·135 622) = 14,02 mm pour H/100 = 11 :
  127,5 %. Une poussée vers l'intérieur (« −1 ») vaut la même chose au signe près : jamais 0.
"""
import copy
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.garde_corps import etat as ET  # noqa: E402
from api_web import garde_corps as G  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:400]}]" if info and not cond else ""))


def pres(a, b, tol=2e-3):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def saisir(*pas, etat=None):
    """Un garde-corps neuf (ou ``etat``) après des saisies faites à l'écran : (« charges/qh », « 1 »)…"""
    e = etat or G.nouvel_etat()
    for ch, v in pas:
        m = G.modifier(e, ch.split("/"), v)
        assert m is None, (ch, v, m)
    return e


def fichier(*pas):
    """Un garde-corps neuf dont le FICHIER porte ces valeurs, sans passer par l'écran : (« charges/qh », −1.0)…"""
    e = G.nouvel_etat()
    for ch, v in pas:
        d, k = G._aller(e["cas"][0], [int(x) if x.isdigit() else x for x in ch.split("/")])
        d[k] = v
    return e


def calcul(e):
    return ET.verifier(e["cas"][e["actif"]])


def taux(r):
    return {x["cle"]: x["taux"] for x in r["elements"]}


# ======================================================================
print("=== 1. Une charge négative est refusée par son nom, jamais comptée 0 (non conservatif, majeur) ===")
CHARGES = {"qh": ("q_h", "kN/m", [("charges/categorie", "perso")]), "qv": ("q_v", "kN/m", []), "Q": ("Q", "kN", []), "P": ("P", "kN", [("charges/mode_P", True)]),
           "Qr": ("Q_r", "kN", []), "qr": ("q_r", "kN/m²", [])}
rD = calcul(saisir(("charges/categorie", "D")))
e1 = saisir(("charges/categorie", "D"), ("charges/categorie", "perso"))
m1 = G.modifier(e1, ["charges", "qh"], "−1")
chk("catégorie D (1 kN/m : montant 127,5 %, à la main : 14,0 mm pour 11), puis « valeur libre », q_h = −1 : le champ gardait « −1 », le calcul prenait 0, "
    "« Conforme » 78 % → refus nommé, l'état garde 1 kN/m, « nok » 127,5 %",
    m1 == "Refus : la charge q_h = −1 kN/m — la valeur ne peut pas être négative" and e1["cas"][0]["charges"]["qh"] == 1.0
    and pres(taux(calcul(e1))["montant"], 1.2746) and calcul(e1)["statut"] == ET.NOK and pres(taux(rD)["montant"], 1.2746), (m1, taux(calcul(e1))))
rates = []
for k, (sym, u, avant) in CHARGES.items():
    e = saisir(*avant)
    garde = copy.deepcopy(e)
    m = G.modifier(e, ["charges", k], "-1")
    rf = calcul(fichier(*[(ch if ch != "charges/mode_P" else "charges/mode", v if ch != "charges/mode_P" else "P") for ch, v in avant], (f"charges/{k}", -1.0)))
    zero = G.modifier(copy.deepcopy(garde), ["charges", k], "0")
    voulu = f"Refus : la charge {sym} = −1 {u} — la valeur ne peut pas être négative"
    if not (m == voulu and e == garde and rf["statut"] == ET.REFUS and rf["messages"][0] == voulu and rf["taux_max"] is None and zero is None):
        rates.append((k, m, rf["statut"], rf["messages"][:1], zero))
chk("les six charges (q_h, q_v, Q, P, Q_r, q_r) : « −1 » est refusé à la saisie (l'état intact) et au calcul d'un fichier, par le même texte ; « 0 » reste admis",
    not rates, rates)
sans = calcul(fichier(("charges/P", -1.0)))
chk("une charge qui n'agit pas ne bloque rien : P = −1 dans un fichier en mode q_h (son champ n'est pas à l'écran) → le calcul de toujours",
    sans["statut"] != ET.REFUS and taux(sans) == taux(calcul(G.nouvel_etat())), sans["messages"][:1])

# la même classe dans le module : chaque champ numérique de l'écran, sur des états qui les montrent tous, mis en négatif — jamais
# « le résultat de 0 » sans un mot (un tronçon de L < 0 disparaissait ; le renfort d'une soudure, N_Rd, V_Rd : comptés 0)
import re  # noqa: E402

ETATS = [[], [("geometrie/forme", "U")], [("fixation/type", "laterale")], [("type", "lisses")], [("type", "panneau")], [("type", "murale")],
         [("charges/mode_P", True), ("charges/Q", "0,5")], [("charges/categorie", "perso")], [("fixation/soudure/jonction", "partielle")], [("methode/mode", "eurocode")],
         [("methode/fleche_mode", "mm")]]
muets, vus = [], set()
for pas in ETATS:
    e0 = saisir(*pas)
    for ch, val, reste in re.findall(r'<input data-chemin="([^"]+)" data-sorte="(?:nombre|entier|texte)" inputmode="decimal" value="([^"]*)"([^>]*)>', G.formulaire(e0)):
        if "disabled" in reste or "data-min" in reste:
            continue
        vus.add(ch)
        x = G.C.lire_nombre(val) or 1.0
        e = copy.deepcopy(e0)
        if G.modifier(e, ch.split("/"), str(-x).replace(".", ",")) is None and calcul(e)["statut"] != ET.REFUS:
            muets.append((pas, ch, -x))
chk(f"les {len(vus)} champs numériques de l'écran, mis en négatif sur {len(ETATS)} états : chacun est refusé, à la saisie ou au calcul (avant : 9 acceptés en silence — "
    "les charges, la longueur d'un tronçon, le renfort, N_Rd, V_Rd)", len(vus) >= 35 and not muets, muets)

gam = {}
for mode, cles in (("els", ("gamma_adm", "gamma_F")), ("eurocode", ("gamma_Q", "gamma_M0", "gamma_M2"))):
    for k in cles:
        gam[k] = [m for m in calcul(saisir(("methode/mode", mode), (f"methode/{k}", "0,15")))["messages"] if "inférieur à 1" in m]
chk("un coefficient de sécurité inférieur à 1 (γ_adm = 0,15 pour 1,5 : 78 → 64 %, « Conforme » sans un mot) : accepté, et dit — γ_adm, γ_F à l'ELS, γ_Q, γ_M0, γ_M2 en Eurocode",
    all(len(v) == 1 and "0,15" in v[0] for v in gam.values()) and gam["gamma_adm"][0].startswith("γ_adm = 0,15 : "), gam)
chk("… rien à 1 ni au-dessus (γ_M0 = 1 par défaut), et seulement les coefficients de la méthode choisie (γ_Q = 0,15 à l'ELS ne sert pas)",
    not any("inférieur à 1" in m for e in (G.nouvel_etat(), saisir(("methode/mode", "eurocode")), fichier(("methode/gamma_Q", 0.15))) for m in calcul(e)["messages"]))
bo = fichier(("methode/gamma_M2", 0.5), ("fixation/ancrage/type", "boulon"))
chk("… γ_M2 aussi à l'ELS quand l'ancrage est un boulon (F_t,Rd = 0,9·f_ub·A_s/γ_M2/γ_F)", any(m.startswith("γ_M2 = 0,5") for m in calcul(bo)["messages"]), calcul(bo)["messages"])

# ======================================================================
print("\n=== 2. Main courante « Continue » : la charge sur les travées LES PLUS DÉFAVORABLES (non conservatif, majeur) ===")
# À LA MAIN (action variable libre : EN 1991-1-1 §2.2(1), EN 1990 §1.5.3.9) —
# - neuf, 3 travées de 1 200 mm : R = 1,20 × 0,5 × 1 200 = 720 N (660 avec toutes les travées chargées) ;
#   f = 720·1100³/(3·210000·135 622) = 11,22 mm pour 11 : 102,0 % ;
# - murale, foules (3 kN/m), 3 travées de 2,00 m, RHS 60x40x4 (W_z = 8,517 cm³, I_z = 17,03 cm⁴, A_v,y = 287,5 mm²) :
#   M = 0,1167·3·2000² = 1,400 kN·m, σ = 164,4 ; V = 0,6167·3·2000 = 3 700 N, τ = 12,9 ; σ_éq = 165,9 pour 156,7 : 105,9 % ;
#   f = 0,00992·3·2000⁴/(210000·170 340) = 13,3 mm.
from itertools import product  # noqa: E402

from acier.barre import entree as EN  # noqa: E402
from acier.barre import moteur as MB  # noqa: E402
from acier.garde_corps import membres as ME  # noqa: E402
from acier.garde_corps import note as NT  # noqa: E402


def resoudre(a, d):
    """a·x = d (élimination de Gauss, pivot partiel) — écrit ici, rien du dépôt."""
    n, a, d = len(d), [list(r) for r in a], list(d)
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[p], d[c], d[p] = a[p], a[c], d[p], d[c]
        for r in range(c + 1, n):
            w = a[r][c] / a[c][c]
            a[r] = [x - w * y for x, y in zip(a[r], a[c])]
            d[r] -= w * d[c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (d[r] - sum(a[r][k] * x[k] for k in range(r + 1, n))) / a[r][r]
    return x


def continue_(L, q, EI=1.0, k=None):
    """(moments aux appuis > 0 en travée, réactions) d'une poutre continue de travées L, la travée i portant q[i], par les trois
    moments : M_{i−1}·L_i + 2·M_i·(L_i + L_{i+1}) + M_{i+1}·L_{i+1} = −(q_i·L_i³ + q_{i+1}·L_{i+1}³)/4 + 6·EI·((δ_i − δ_{i−1})/L_i
    + (δ_i − δ_{i+1})/L_{i+1}), δ = R/k l'affaissement d'un appui de raideur k (None : appuis rigides)."""
    n = len(L)

    def reactions(M):
        R = [0.0] * (n + 1)
        for i in range(n):
            R[i] += q[i] * L[i] / 2 + (M[i + 1] - M[i]) / L[i]
            R[i + 1] += q[i] * L[i] / 2 - (M[i + 1] - M[i]) / L[i]
        return R

    def reste(m):
        M = [0.0] + list(m) + [0.0]
        dl = [r / k for r in reactions(M)] if k else [0.0] * (n + 1)
        return [M[i] * L[i] + 2 * M[i + 1] * (L[i] + L[i + 1]) + M[i + 2] * L[i + 1] + (q[i] * L[i] ** 3 + q[i + 1] * L[i + 1] ** 3) / 4
                - 6 * EI * ((dl[i + 1] - dl[i]) / L[i] + (dl[i + 1] - dl[i + 2]) / L[i + 1]) for i in range(n - 1)]
    r0 = reste([0.0] * (n - 1))
    cols = [[a - b for a, b in zip(reste([1.0 if j == c else 0.0 for j in range(n - 1)]), r0)] for c in range(n - 1)]
    M = [0.0] + resoudre([[cols[c][r] for c in range(n - 1)] for r in range(n - 1)], [-x for x in r0]) + [0.0]
    return M, reactions(M)


def pires(L, EI=1.0, k=None, pas=200):
    """Sur les 2ⁿ − 1 dispositions d'une charge q = 1 : |M| max, |V| max, flèche max ENTRE deux appuis (depuis leur corde), réaction max de
    chaque appui."""
    n = len(L)
    mm = vm = fm = 0.0
    rm = [0.0] * (n + 1)
    for q in product((0.0, 1.0), repeat=n):
        if not any(q):
            continue
        M, R = continue_(L, q, EI, k)
        rm = [max(a, b) for a, b in zip(rm, R)]
        for i in range(n):
            g, d, l_ = M[i], M[i + 1], L[i]
            v = q[i] * l_ / 2 + (d - g) / l_
            vm = max(vm, abs(v), abs(v - q[i] * l_))
            for j in range(pas + 1):
                x = j / pas
                mm = max(mm, abs(q[i] * l_ ** 2 * x * (1 - x) / 2 + g * (1 - x) + d * x))
                fm = max(fm, abs(q[i] * l_ ** 4 * x * (1 - 2 * x * x + x ** 3) / 24 + l_ ** 2 * (g * (2 * x - 3 * x * x + x ** 3) + d * (x - x ** 3)) / 6) / EI)
    return mm, vm, fm, rm


r3 = calcul(saisir(("geometrie/troncons/0/s_max", "1200"), ("lisse/appuis", "continue")))
chk("neuf, 3 travées de 1 200 mm en « Continue » : montant P₁ = 660 → 720 N (1,20·q·L), 93,5 → 102,0 %, « Conforme » → « nok »",
    pres(r3["montant"]["verif"]["P1"], 720.0) and pres(taux(r3)["montant"], 1.0201) and r3["statut"] == ET.NOK, (r3["montant"]["verif"]["P1"], taux(r3)["montant"]))
eM = saisir(("type", "murale"), ("charges/categorie", "C5"), ("geometrie/troncons/0/L", "6000"), ("geometrie/troncons/0/s_max", "2000"), ("lisse/appuis", "continue"))
G.choisir_section(eM, "lisse", "RHS 60x40x4")
rM = calcul(eM)
chk("murale, foules, 3 × 2,00 m, RHS 60x40x4 en « Continue » : main courante 91,0 → 105,9 % (M = 0,1167·q·L² = 1,400 kN·m), flèche 9,3 → 13,3 mm, « Conforme » → « nok »",
    pres(taux(rM)["lisse"], 1.0589) and pres(rM["lisse"]["verif"]["Mh"], 1.4004e6) and pres(rM["lisse"]["verif"]["fh"], 13.31) and rM["statut"] == ET.NOK,
    (taux(rM)["lisse"], rM["lisse"]["verif"]["fh"]))
ecarts = []
for n in range(2, 7):
    exact, coef, R = pires([1.0] * n), ME.coef_continue(n), ME.reactions_continue([1.0] * n)
    # chaque coefficient couvre la pire disposition, sans la dépasser de plus de 1 % ; les réactions sont exactes
    if not (all(x <= c * (1 + 1e-9) <= 1.01 * x for x, c in zip(exact, coef)) and all(pres(a, b, 1e-9) for a, b in zip(exact[3], R))):
        ecarts.append((n, exact, coef, R))
chk("k_M, k_V, k_f et les réactions, de 2 à 6 travées égales, face aux 2ⁿ − 1 dispositions possibles (trois moments écrits ici) : jamais en dessous, au plus 1 % au-dessus "
    "(avant : k_M 0,100 et 0,107 pour 0,1167 et 0,1205 ; k_f 0,0054 pour 0,0092 ; réaction 1,10 pour 1,20)", not ecarts, ecarts[:1])
inegales = [[1200.0, 900.0, 1500.0], [600.0, 2400.0], [900.0, 1100.0, 800.0, 1300.0]]
chk("… et des travées inégales : la réaction de chaque appui est la plus grande sur toutes les dispositions ; toutes chargées, la somme des réactions vaut q·ΣL",
    all(pres(a, b, 1e-9) for L in inegales for a, b in zip(pires(L, pas=2)[3], ME.reactions_continue(L))) and all(pres(sum(continue_(L, [1.0] * len(L))[1]), sum(L), 1e-9) for L in inegales))


def m_barre(n, L, qk):
    """Le moment de la MÊME poutre dans « Choix de profilé » (une charge d'exploitation par travée), à l'ELS."""
    b = EN.nouvelle_barre("B")
    b.update(profil="HEA 200", modele="continue", travees=[L] * n, poids_propre=False,
             cas=[{"nom": f"Q{i + 1}", "nature": "exploitation_C", "charges": [{"type": "q", "v": qk, "a": i * L, "b": (i + 1) * L}]} for i in range(n)])
    env = MB.verifier(b)["statique"]["enveloppes"]["historique"]
    return max(max(env["M_max"]), -min(env["M_min"]))


chk("la même poutre dans « Choix de profilé » (2, 3, 4 travées de 2 m, 3 kN/m) donne le même moment, à l'arrondi du coefficient près (avant : 14 et 11 % de moins ici)",
    all(0 <= ME.coef_continue(n)[0] * 3.0 * 4.0 / m_barre(n, 2.0, 3.0) - 1 < 1e-3 for n in (2, 3, 4)), [m_barre(n, 2.0, 3.0) / 12 for n in (2, 3, 4)])

# Sur des MONTANTS, appuis souples (k = 3·E·I/H³) : l'équilibre des appuis rigides suffit aux contraintes, pas à la flèche — celle de deux
# appuis (5/384) y suffit. Balayage de 3,1 millions d'états acceptés : aucun au-dessus de sa limite avec 5/384, 3 309 avec le k_f d'appuis rigides
E_, SOUPLES = 210000.0, [("RHS 50x30x3", "RHS 50x30x3", 3600.0, 900.0, 1100.0, "A", 100), ("RHS 80x40x4", "RHS 50x30x3", 4500.0, 1500.0, 1100.0, "D", 100),
                         ("SHS 60x60x4", "RHS 60x40x4", 4000.0, 2000.0, 1000.0, "A", 100), ("RHS 80x50x3 (froid)", "Plat 70x6", 800.0, 400.0, 1300.0, "C5", 150)]
vus2, faux = [], []
for mont, lis, L, s, H, cat, x in SOUPLES:
    e = saisir(("charges/categorie", cat), ("geometrie/troncons/0/L", str(L)), ("geometrie/troncons/0/s_max", str(s)), ("geometrie/H", str(H)),
               ("methode/fleche_val", str(x)), ("lisse/appuis", "continue"))
    G.choisir_section(e, "montant", mont)
    G.choisir_section(e, "lisse", lis)
    r = calcul(e)
    v, sl, sm = r["lisse"]["verif"], r["lisse"]["section"], r["montant"]["section"]
    EI, k = E_ * sl["Iz"] * 1e4, 3 * E_ * sm["Iy"] * 1e4 / H ** 3
    mm, _vm, fm, rm = pires([v["L"]] * v["n_travees"], EI, k)
    q, lim = v["qh"], v["fleche_lim"]
    vus2.append((lis, round(q * fm / lim, 3), round(v["fh"] / lim, 3), round(0.00916 / (5 / 384) * v["fh"] / lim, 3)))
    if not ((q * fm <= lim or v["fh"] > lim) and q * max(rm[1:-1]) <= r["montant"]["verif"]["P1"] and q * mm / (sl["Wel_z"] * 1e3) < v["fy"]):
        faux.append((lis, q * fm, v["fh"], lim, q * max(rm[1:-1]), r["montant"]["verif"]["P1"]))
chk("sur des montants souples, quatre états (4 × 900, 3 × 1 500, 2 × 2 000, et le pire trouvé : Plat 70x6, 2 × 400 mm, foules, L/150 — flèche vraie 117 % de la limite, "
    "admise à 99 % avec le k_f d'appuis rigides, refusée avec 5/384) : aucun état accepté ne dépasse sa limite de flèche, la réaction du montant couvre la vraie, la contrainte vraie reste sous f_y",
    not faux and pres(vus2[-1][1], 1.167) and vus2[-1][2] > 1.0 and vus2[-1][3] < 1.0, (faux, vus2))
chk("… au mur, consoles raides : k_f d'appuis rigides (0,00992), écrit dans la fenêtre ; sur des montants, la flèche s'écrit 5·q_h·L⁴/(384·E·I_z)",
    rM["lisse"]["verif"]["kf"] == 0.00992 and r3["lisse"]["verif"]["kf"] is None
    and "f = 5·q_h·L⁴/(384·E·I_z)" in "\n".join(NT.FO.rendre(s) for s in NT.FO.lisse(r3)["subs"]) and "f = k_f·q_h·L⁴/(E·I_z)" in "\n".join(NT.FO.rendre(s) for s in NT.FO.lisse(rM)["subs"]))
rB = ET.candidats(eM["cas"][0], "lisse", ["creux"])
chk("le tableau des profilés suit : le RHS 60x40x4 y est au même taux (105,9 %), et le plus léger proposé tient sous la pire disposition",
    any(c["section"]["nom"] == "RHS 60x40x4" and pres(c["taux"], 1.0589) for c in rB) and ET.plus_leger(rB)["taux"] <= 1.0)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
