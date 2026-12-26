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
        gam[k] = saisir(("methode/mode", mode), (f"methode/{k}", "0,15"), ("charges/Q", "0,5"), ("methode/comb", "max"))
sous1 = {k: [x for x in calcul(e)["a_verifier"] if "inférieur à 1" in x] for k, e in gam.items()}
chk("un coefficient de sécurité inférieur à 1 (γ_adm = 0,15 pour 1,5 : 78 → 64 %, « Conforme » sans un mot) : accepté, et dit — γ_adm, γ_F à l'ELS, γ_Q, γ_M0, γ_M2 en Eurocode ; "
    "la note est « À vérifier », l'écran et la conclusion disent lequel",
    all(len(v) == 1 and "0,15" in v[0] for v in sous1.values()) and sous1["gamma_adm"] == ["γ_adm = 0,15 : coefficient inférieur à 1"]
    # (25/12/2026 — la suite SUIT : l'avertissement est une ligne sous le verdict « À vérifier », écrite EN ENTIER — son objet seul, « γ_adm = 0,15 »,
    #  ne dirait rien — et le symbole reste un symbole : pas de « Γ_adm » au nom de la majuscule de début de phrase)
    and all(G.resume_note(e, [calcul(e)])["niveau"] == "v" for e in gam.values())
    and all(f"</i><span>{G.C.symb_math(sous1[k][0])}</span></div>" in G.resultat(e, False)["resultat"] and "Γ" not in G.resultat(e, False)["resultat"] for k, e in gam.items())
    and "</i><span>γ<sub>adm</sub> = 0,15 : coefficient inférieur à 1</span></div>" in G.resultat(gam["gamma_adm"], False)["resultat"],
    sous1)
chk("… rien à 1 ni au-dessus (γ_M0 = 1 par défaut), et seulement les coefficients de la méthode choisie (γ_Q = 0,15 à l'ELS ne sert pas)",
    not any("inférieur à 1" in m for e in (G.nouvel_etat(), saisir(("methode/mode", "eurocode")), fichier(("methode/gamma_Q", 0.15))) for m in calcul(e)["a_verifier"]))
bo = fichier(("methode/gamma_M2", 0.5), ("fixation/ancrage/type", "boulon"))
chk("… γ_M2 aussi à l'ELS quand l'ancrage est un boulon (F_t,Rd = 0,9·f_ub·A_s/γ_M2/γ_F)", any(m.startswith("γ_M2 = 0,5") for m in calcul(bo)["a_verifier"]), calcul(bo)["a_verifier"])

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
p2 = saisir(("charges/categorie", "D"), ("geometrie/troncons/0/L", "4000"), ("geometrie/troncons/0/s_max", "2000"), ("methode/fleche_val", "300"), ("lisse/appuis", "continue"))
b2 = ET.plus_leger(ET.candidats(p2["cas"][0], "lisse", ["creux"]))
G.choisir_section(p2, "lisse", b2["section"]["nom"])
chk("… sur des montants aussi (2 travées de 2,00 m, 1 kN/m, L/300 : la flèche de deux appuis) : le plus léger proposé garde son taux une fois posé (au k_f d'appuis rigides : "
    "RHS 60x40x2.5 proposé à 87 %, vérifié à 123 %)", b2["taux"] <= 1.0 and pres(taux(calcul(p2))["lisse"], b2["taux"], 1e-9), (b2["section"]["nom"], b2["taux"], taux(calcul(p2))["lisse"]))

# Travées INÉGALES (relecture du 24/12/2026) : la main courante est prise sur deux appuis, du côté sûr — ses montants gardaient la demi-somme des entraxes, qui ne l'est pas.
# À LA MAIN — au mur, 1 800 + 1 600 mm, q_v = 1 kN/m : M₂ = −(1,8³ + 1,6³)/(8·3,4) = −0,365 kN·m ; R₂ = 1,7 + 0,365·(1/1,8 + 1/1,6) = 2,131 kN pour 1,700.
# Neuf, 1 200 + 1 185 + 1 215 mm : la réaction de M3 = 721,7 N (« Choix de profilé », même poutre) ; f = 721,7·1100³/(3·210000·135 622) = 11,24 mm pour 11 : 102,2 %.
r2i = calcul(saisir(("lisse/appuis", "continue"), ("geometrie/troncons/0/entraxes", "1200 ; 1185 ; 1215")))
chk("neuf, « Continue », 1 200 + 1 185 + 1 215 mm : M3 reçoit 600 → 721,7 N, 85,0 → 102,2 %, « nok » comme trois travées de 1 200 (102,0 %)",
    pres(r2i["montants"][2]["P_h"], 721.7) and pres(taux(r2i)["montant"], 1.0224) and r2i["statut"] == ET.NOK, ([m["P_h"] for m in r2i["montants"]], taux(r2i)["montant"]))
e2m = saisir(("type", "murale"), ("charges/categorie", "D"), ("charges/qv", "1"), ("lisse/appuis", "continue"), ("geometrie/troncons/0/entraxes", "1800 ; 1600"))
G.choisir_section(e2m, "console", "Plat 40x10")
G.choisir_section(e2m, "lisse", "RHS 60x40x4")
r2m = calcul(e2m)
chk("murale, 1 kN/m, 1 800 + 1 600 mm, console Plat 40x10 : R_v de C2 1 700 → 2 131 N, soudure 81,4 → 102,0 %, « nok »",
    pres(r2m["consoles"][1]["Rv"], 2130.9) and pres(taux(r2m)["soudure"], 1.0197, 5e-3) and r2m["statut"] == ET.NOK, (r2m["consoles"][1]["Rv"], taux(r2m)))
faux, n2 = [], 0
for L in inegales + [[1200.0, 1185.0, 1215.0], [1800.0, 1600.0], [900.0, 1200.0, 700.0, 1100.0]]:
    for pas in ([], [("type", "murale")], [("geometrie/forme", "L"), ("geometrie/troncons/1/entraxes", "900 ; 900")]):
        e = saisir(*pas, ("lisse/appuis", "continue"), ("geometrie/troncons/0/entraxes", " ; ".join(f"{x:g}" for x in L)))
        r, n2 = calcul(e), n2 + 1
        R = [L[0] / 2] + pires(L, pas=2)[3][1:-1] + [L[-1] / 2] + ([1.25 * 900, 450] if len(pas) == 2 else [])
        recus = [m["trib1"] for m in r["montants"] or r["consoles"]]
        lignes = (NT.FO.montant(r) if r["montants"] else NT.FO.console(r))["subs"]
        if not (len(recus) == len(R) and all(pres(a, b, 1e-9) for a, b in zip(recus, R)) and all(NT.FO.verifier(s)[0] for s in lignes)
                and any("sont pas égales" in m and "reçoivent la réaction de la poutre continue" in m for m in r["messages"]) and not any("côté sûr" in m for m in r["messages"])):
            faux.append((L, pas, recus, R, [m for m in r["messages"] if "égales" in m]))
chk(f"{n2} mains courantes « Continue » à travées inégales (droites, au mur, en L) : chaque appui intérieur reçoit la plus grande réaction de la poutre continue (trois moments écrits ici), "
    "les bouts leur demi-travée ; la fenêtre l'écrit k_R·q_h·s_trib et se refait ; le message ne dit plus « côté sûr »", n2 == 18 and not faux
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : une formule sépare ses milliers, « 1 200/10³ », part E3b)
    and NT.FO.rendre(NT.FO.montant(r2i)["subs"][0]).startswith("P₁ = k_R·q_h·s_trib = 1,203 × 0,5 × 1\u202f200/10³")
    and NT.FO.rendre(NT.FO.montant(r3)["subs"][0]).startswith("P₁ = k_R·q_h·L = 1,2 × 0,5 × 1\u202f200/10³"),
    faux[:1])

# ======================================================================
print("\n=== 3. La pièce d'angle dans ses deux orientations : le même ouvrage saisi par un bout ou par l'autre (non conservatif, majeur) ===")
# À LA MAIN — main courante murale en L, foules (3 kN/m), tronçons d'une travée 600 et 1 200 mm, console Plat 50x10 (A = 500 mm²,
# W_z = 833,3 mm³), e = 100 : la poussée d'un tronçon tire la console (300 mm de main courante : 900 N, ou 600 mm : 1 800 N), l'autre la
# fléchit de côté. 1 800 N de côté : σ = 1800·100/833,3 + 900/500 = 217,8 ; τ = 1800/500 = 3,6 ; σ_éq = 217,9 pour 156,7 : 139,1 %.
# 900 N de côté : 108,0 + 3,6 = 111,6 : 71,2 % — le même ouvrage, selon le mur qui la porte.
# Montant d'angle RHS 60x40x4, 1 kN/m, tronçons 600 et 1 550 mm, soudure a = 4 (contour du tube 60 × 40 : I_u = 2·40·30² + 2·60³/12 = 108 000,
# I_v = 2·60·20² + 2·40³/12 = 58 667 mm³) : P = 300 et 775 N, M = 330 et 852,5 kN·mm ; 775 N dans le sens de b : 330 000·30/108 000 +
# 852 500·20/58 667 = 382 N/mm pour k·a = 392,4 : 97 % ; dans le sens de h : 349 : 89 %. Le moteur des soudures (coins arrondis) : 101,3 et 91,1 %.


def en_L(A, B, *pas, forme="L", **sections):
    e = saisir(*pas, ("geometrie/forme", forme), ("geometrie/troncons/0/L", str(A)), ("geometrie/troncons/0/s_max", str(A)),
               ("geometrie/troncons/1/L", str(B)), ("geometrie/troncons/1/s_max", str(B)))
    for role, nom in sections.items():
        G.choisir_section(e, role, nom)
    return e


mur = [calcul(en_L(a, b, ("type", "murale"), ("charges/categorie", "C5"), console="Plat 50x10", lisse="RHS 60x40x4")) for a, b in ((600, 1200), (1200, 600))]
chk("murale en L, foules, Plat 50x10, « 600 puis 1 200 » et « 1 200 puis 600 » : console d'angle 139,1 et 71,2 % (« Non conforme » ou « Conforme ») → 139,1 % dans les deux saisies",
    all(pres(taux(r)["console"], 1.3907) and r["statut"] == ET.NOK for r in mur) and taux(mur[0]) == taux(mur[1]), [taux(r) for r in mur])
coin = [calcul(en_L(a, b, ("charges/categorie", "D"), ("fixation/ancrage/NRd", "15"), montant="RHS 60x40x4", lisse="RHS 60x40x4")) for a, b in ((600, 1550), (1550, 600))]
chk("montants RHS 60x40x4 en L, 1 kN/m, « 600 puis 1 550 » et l'inverse : soudure du montant d'angle 101,3 et 91,1 % → 101,3 % dans les deux saisies",
    all(pres(taux(r)["soudure"], 1.0132) and r["statut"] == ET.NOK for r in coin) and taux(coin[0]) == taux(coin[1]), [taux(r) for r in coin])

import random  # noqa: E402

rng, faux3, n3 = random.Random(23122026), [], 0
for i in range(90):
    mural = i % 3 == 0
    forme = rng.choice(["L", "U"])
    trs = [(rng.randrange(500, 3001, 50), rng.choice([600, 900, 1200, 1800])) for _ in range(3 if forme == "U" else 2)]
    pas = [("type", "murale" if mural else rng.choice(["barreaudage", "lisses", "panneau", "main_courante"])), ("geometrie/forme", forme),
           ("charges/categorie", rng.choice(["A", "D", "C5"])), ("charges/Q", rng.choice(["0", "0", "0,5"])), ("methode/comb", rng.choice(["somme", "max"])),
           ("charges/cumul", rng.random() < 0.4), ("lisse/appuis", rng.choice(["deux", "continue"])), ("methode/mode", rng.choice(["els", "eurocode"])),
           ("fixation/type", rng.choice(["platine", "soudee"] if mural else ["platine", "laterale", "soudee"])),
           ("fixation/platine/bp", "200"), ("fixation/platine/lp", "200"), ("fixation/ancrage/ex", "140"), ("fixation/ancrage/ey", "140")]
    if rng.random() < 0.25:
        pas += [("charges/mode_P", True), ("charges/P", "0,8")]
    bouts = rng.choice([("montant", "montant"), ("mur", "montant"), ("montant", "mur")])
    secs = ({"console": rng.choice(["Plat 50x10", "Plat 60x12", "SHS 40x40x3"]), "lisse": "RHS 60x40x4"} if mural else
            {"montant": rng.choice(["RHS 60x40x4", "RHS 50x30x3", "Plat 60x12", "Plat 80x20", "CHS 48.3x3.2", "SHS 50x50x4"])})
    res3 = []
    for sens in (1, -1):
        e = saisir(*pas, ("geometrie/debut", bouts[::sens][0]), ("geometrie/fin", bouts[::sens][1]),
                   *[(f"geometrie/troncons/{k}/{c}", str(v)) for k, tr in enumerate(trs[::sens]) for c, v in zip(("L", "s_max"), tr)])
        for role, nom in secs.items():
            G.choisir_section(e, role, nom)
        res3.append(calcul(e))
    a, b = res3
    n3 += a["statut"] != ET.REFUS
    if a["statut"] != b["statut"] or set(taux(a)) != set(taux(b)) or any(not pres(taux(a)[k], taux(b)[k], 1e-9) for k in taux(a)):
        faux3.append((forme, trs, secs, pas[8][1], {k: (round(taux(a)[k], 4), round(taux(b).get(k, 0), 4)) for k in taux(a) if not pres(taux(a)[k], taux(b).get(k), 1e-9)}))
chk(f"{n3} garde-corps en L ou en U tirés (montants et mur, tubes et plats, platine, latérale, soudé, q_h ou P, Q, cumul, continue, extrémités au mur), saisis par un bout puis par "
    "l'autre : les mêmes taux, pièce par pièce, et le même verdict (avant : la console dans 40 sur 75, jusqu'à 3,06 fois ; la soudure dans 66 ; les ancrages dans 26)",
    n3 >= 60 and not faux3, faux3[:3])
droit = calcul(saisir(("charges/categorie", "D")))
chk("sans angle, rien ne change : un garde-corps droit ne vérifie qu'une orientation", len(droit["montants"][1]["efforts_pied"]) == 3 and taux(droit) == taux(rD))
fo = NT.FO.console(mur[1])
txt3 = "\n".join(NT.FO.rendre(s) for s in fo["subs"])
chk("les lignes de la console d'angle se refont à la main : R_h = q_h·s_trib,1 (300 mm), R_h,2 = q_h·s_trib,2 (600 mm), M₂, V₂, τ = V₂/A_v,y et f = R_h,2·e³/(3·E·I_z)",
    all(NT.FO.verifier(s)[0] for s in fo["subs"]) and all(x in txt3 for x in ("R_h = q_h·s_trib,1 = 3 × 300/10³ = 0,9 kN", "R_h,2 = q_h·s_trib,2 = 3 × 600/10³ = 1,8 kN", "M₂ = R_h,2·e", "V₂ = 1,8 kN",
                                                                                              "τ = V₂/A_v,y", "f = R_h,2·e³/(3·E·I_z)")), txt3)
import pymupdf  # noqa: E402


def note(e):
    """Le texte de la note PDF, les blancs regroupés."""
    pdf = NT.generer_note(e, ET.cas_actif(e), {"nom_projet": "Essai", "partie": "GC", "indice": "A", "date": "24/12/2026"})
    return " ".join(" ".join(p.get_text() for p in pymupdf.open(stream=pdf, filetype="pdf")).replace("\u202f", " ").split())


t3 = note(en_L(1200, 600, ("type", "murale"), ("charges/categorie", "C5"), console="Plat 50x10", lisse="RHS 60x40x4"))
t3m = note(en_L(1550, 600, ("charges/categorie", "D"), montant="RHS 60x40x4", lisse="RHS 60x40x4"))
chk("la note le dit : « console d'angle : vérifiée dans les deux orientations », « montant d'angle : vérifié dans les deux orientations »",
    "console d'angle : vérifiée dans les deux orientations" in t3 and "strib,1 = 300 mm · strib,2 = 600 mm" in t3 and "montant d'angle : vérifié dans les deux orientations" in t3m)

# ======================================================================
print("\n=== 4. « Soudé sur un plat existant » : le plat et ses ancrages restent à vérifier, l'écran et la note le disent (majeur) ===")
# À LA MAIN — neuf : V = 0,5 × 0,90 = 0,45 kN, M = 0,45 × 1,10 = 0,495 kN·m sous q_h ; N = 0,45 kN sous q_v. Au mur (console e = 100 mm, 0,90 m) :
# q_h la tire de 0,45 kN, q_v donne V = 0,45 kN et M = 0,45 × 0,10 = 0,045 kN·m. C'est ce que le plat existant et ses ancrages reçoivent.
import io  # noqa: E402


def conclusion(e):
    """Le texte de la CONCLUSION de la note, dessinée seule."""
    f, meta = io.BytesIO(), NT.ndc_data.construire_doc({"nom_projet": "Essai"}, date_defaut="24/12/2026")
    d = NT.Doc(f, NT.A4L)
    d.new_page(NT.A4L)
    NT.Note(NT.Calcul(e, ET.cas_actif(e)), meta).conclusion(d, 30, 380)
    d.save()
    return " ".join(pymupdf.open(stream=f.getvalue(), filetype="pdf")[0].get_text().replace("\u202f", " ").split())


def efforts_dits(r):
    """(N, sens, V, M, nature) lus dans le message du plat existant ; None sans message."""
    m = [re.search(r"^Plat existant et ses ancrages à vérifier séparément : .*N = ([\d,]+) kN(?: \((\w+)\))?, V = ([\d,]+) kN, M = ([\d,]+) kN·m \((?:efforts de )?(service|calcul)\)$", x)
         for x in r["messages"]]
    m = [x.groups() for x in m if x]
    return (float(m[0][0].replace(",", ".")), m[0][1], float(m[0][2].replace(",", ".")), float(m[0][3].replace(",", ".")), m[0][4]) if len(m) == 1 else None


e4 = saisir(("fixation/type", "soudee"))
r4, c4 = calcul(e4), conclusion(e4)
chk("neuf, « Soudé » : 78 % « Conforme » sans un mot, la note concluait « montant, main courante, barreaux et ancrage vérifiés » → l'écran dit le plat et ses ancrages à vérifier, avec "
    "N = 0,45 kN, V = 0,45 kN, M = 0,495 kN·m par montant ; la note conclut « … et soudure du pied vérifiés (plat existant et ses ancrages à vérifier) »",
    efforts_dits(r4) == (0.45, "compression", 0.45, 0.495, "service") and any("reçoivent au plus, par montant," in m for m in r4["messages"]) and "Plat existant et ses ancrages à vérifier" in G.resultat(e4, False)["resultat"]
    and all(f"{x}\u00a0=\u00a0{v}\u00a0kN" in G.resultat(e4, False)["resultat"] for x, v in (("N", "0,45"), ("V", "0,45"), ("M", "0,495")))      # (à l'écran, jamais « V » au bout d'une ligne)
    and "montant, main courante, barreaux et soudure du pied vérifiés (plat existant et ses ancrages à vérifier)." in c4, (r4["messages"], c4))
fautes4 = []
for typ in ("barreaudage", "murale"):
    for fix in NT.FX.TYPES:
        e = saisir(("type", typ), ("fixation/type", fix))
        r, c = calcul(e), conclusion(e)
        dits = re.search(r"charges retenues : (.*?) vérifié(\w*)( \((.*?)\))?\.", c)
        cles = {x["cle"] for x in r["elements"]}
        toutes = {"soudure", "ancrage", "platine"} <= cles
        # « ancrage » dit vérifié : la soudure, les ancrages ET la platine le sont ; sinon une mention nomme la pièce qui reste
        if not dits or ("ancrage" in dits.group(1)) != toutes or (not toutes and not re.search(r"(scellement|plat existant).* à (vérifier|justifier)", dits.group(4) or "")):
            fautes4.append((typ, fix, c))
        if typ == "murale" and re.search(r"[Mm]ontant (soudé|scellé)", " ".join(r["messages"]) + r["fixation"]["libelle"] + G.formulaire(e) + NT.Calcul(e, ET.cas_actif(e)).hyp_fixation()):
            fautes4.append((typ, fix, "« montant » dit d'une console"))
chk("les quatre fixations, sur montants et au mur : « ancrage » n'est dit vérifié que si la soudure, les ancrages et la platine le sont ; sinon la conclusion nomme ce qui reste (avant : "
    "« ancrage vérifié » pour « soudé », et rien pour une console scellée) ; au mur, la pièce fixée est une console", not fautes4, fautes4)
faux4 = []
for typ, qh, s, H, mode, cumul in product(("main_courante", "murale"), ("0,5", "3"), (900.0, 1500.0), (900.0, 1100.0), ("els", "eurocode"), (False, True)):
    e = saisir(("type", typ), ("charges/categorie", "perso"), ("charges/qh", qh), ("charges/qv", "0,75"), ("geometrie/H", str(H)), ("geometrie/troncons/0/L", str(4 * s)),
               ("geometrie/troncons/0/s_max", str(s)), ("methode/mode", mode), ("charges/cumul", cumul), ("fixation/type", "soudee"))
    P, Rv, g = float(qh.replace(",", ".")) * s / 1e3, 0.75 * s / 1e3, 1.5 if mode == "eurocode" else 1.0
    voulu4 = (P, "traction", Rv, Rv * 0.1) if typ == "murale" else (Rv, "compression", P, P * H / 1e3)
    lu = efforts_dits(calcul(e))
    # (écrit à deux décimales, trois quand la valeur tombe sur le millième)
    if lu is None or lu[1] != voulu4[1] or any(abs(a - b * g) > 0.0051 for a, b in zip((lu[0], lu[2], lu[3]), (voulu4[0], voulu4[2], voulu4[3]))) or lu[4] != ("calcul" if g > 1 else "service"):
        faux4.append((typ, qh, s, H, mode, cumul, lu, voulu4))
chk("32 garde-corps soudés (montants et consoles, deux charges, deux entraxes, deux hauteurs, ELS et Eurocode, cumul ou non) : N, V et M écrits = q·s, q·s·H (ou q_v·s·e au mur), × γ_Q en Eurocode",
    not faux4, faux4[:3])
coin4 = calcul(en_L(1200, 1200, ("fixation/type", "soudee"), ("charges/categorie", "C5")))
chk("en L, 2 × 1 200 mm, foules : le montant d'angle gouverne (deux demi-travées de 600 mm dans deux directions : V = 1,8·√2 = 2,55 kN, M = 2,80 kN·m), N = 0,5 × 1,2 = 0,6 kN",
    efforts_dits(coin4) == (0.6, "compression", 2.55, 2.8, "service"), coin4["messages"])
ref4 = calcul(fichier(("fixation/type", "soudee"), ("fixation/soudure/a", 0.0)))
chk("une soudure refusée reste un refus, son motif en tête ; un garde-corps de mur à mur ne parle ni de plat ni de scellement (rien n'est fixé)",
    ref4["statut"] == ET.REFUS and ref4["messages"][0].startswith("Refus : soudure") and
    not any(re.search(r"scellé|Plat existant", m) for f in ("soudee", "scellee") for m in calcul(saisir(
        ("geometrie/troncons/0/L", "1500"), ("geometrie/troncons/0/s_max", "1500"), ("geometrie/debut", "mur"), ("geometrie/fin", "mur"), ("fixation/type", f)))["messages"]), ref4["messages"])
chk("la page Méthode les cite « Hors périmètre » : scellement, plat existant sous une soudure et ses ancrages",
    all(x in " ".join(p for s in NT.MT.sections("els") if s["titre"] == "Hors périmètre" for p in s["paragraphes"]) for x in ("scellement", "plat existant sous une soudure et ses ancrages")))

# ======================================================================
print("\n=== 5. Des câbles tendus : un calcul à part, aucun type ne les annonce (majeur) ===")
# À LA MAIN — 10 câbles à 1 kN, un tous les 100 mm, tirent sur le montant d'extrémité (RHS 50x30x3 en console, axe faible : W_el,z = 3,96 cm³) :
# M = 1 × (0,1 + 0,2 + … + 1,0) = 5,5 kN·m, σ = 1 389 N/mm² pour 156,7 : 887 %. Le module, qui ne compte pas cette tension, disait
# « Conforme » 64 % sous le nom « panneau (verre, tôle, câbles) », sans un mot.
import html  # noqa: E402

from acier.garde_corps import types as TY  # noqa: E402

AIDE_CABLES = "Câbles tendus : calcul à part, leur tension tire sur les montants d'extrémité."
e5 = {k: saisir(("type", k)) for k in TY.TYPES}
ecrans = {k: G.resultat(e, False) for k, e in e5.items()}
dit5 = {k: "".join([r["resultat"], r["volets"]] + [v["svg"] + v["entete"] for v in r["vues"]]) + str(r["resume"]) + note(e5[k]) for k, r in ecrans.items() if k in ("panneau", "lisses")}
chk("« Remplissage en panneau (verre, tôle, câbles) » → « Remplissage en panneau (verre, tôle) » ; le mot n'est plus dans aucun type, résultat, fenêtre de calcul, dessin ni note",
    TY.TYPES["panneau"]["libelle"] == "Remplissage en panneau (verre, tôle)" and not any("câble" in x.lower() for x in [t["libelle"] for t in TY.TYPES.values()] + list(ET.REMPLISSAGES.values()) + list(dit5.values())),
    [k for k, x in dit5.items() if "câble" in x.lower()])
def lu(h):
    """Le texte qui se LIT : sans les balises — donc sans les infobulles (``title``), qu'un doigt n'ouvre pas."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", h)).split())


# (25/12/2026 — la suite a TROUVÉ un défaut de l'écran refait : le type se choisit par des tuiles, dont l'aide n'est qu'au survol ; pour des
#  « lisses », l'avertissement des câbles ne se lisait plus nulle part au doigt. Il s'écrit là où l'on règle les lisses, comme il s'écrit là où
#  l'on règle le panneau : UNE fois, lisible sur les trois formats ; les tuiles des deux types le portent en plus au survol.)
chk("pour les deux types qu'on prendrait à la place de câbles (panneau, lisses), l'écran dit leur calcul à part, EN CLAIR, là où le remplissage se règle (la rubrique "
    "« Profilés ») ; les autres types n'en parlent pas ; la tuile de ces deux types le dit aussi au survol",
    {k: lu(r["donnees"]).count(AIDE_CABLES) for k, r in ecrans.items()} == {"barreaudage": 0, "lisses": 1, "panneau": 1, "main_courante": 0, "murale": 0}
    and all(AIDE_CABLES in lu(r["donnees"][r["donnees"].index('data-sec="pf"'):r["donnees"].index('data-sec="ch"')]) for k, r in ecrans.items() if k in ("lisses", "panneau"))
    and all(len(re.findall(r'data-chemin="type"[^>]*data-valeur="(?:lisses|panneau)" title="[^"]*' + re.escape(html.escape(AIDE_CABLES, quote=True).replace("&#x27;", "&#x27;")), r["donnees"])) == 2
            for r in ecrans.values()),
    {k: (lu(r["donnees"]).count(AIDE_CABLES), html.unescape(r["donnees"]).count(AIDE_CABLES)) for k, r in ecrans.items()})
garde5 = copy.deepcopy(e5["panneau"])
chk("une note enregistrée au type « panneau » s'ouvre sans changement : la même clé, le même état, les mêmes taux (montant 63,7 %)",
    G.normaliser(garde5) == e5["panneau"] and TY.type_de(garde5["cas"][0]) == "panneau" and pres(taux(calcul(garde5))["montant"], 0.6373))

# ======================================================================
print("\n=== 6. La charge PONCTUELLE en tête de la NBN B 03-004, dite quand elle n'est pas prise ; le nom juste de chaque charge (majeur) ===")
# La norme (extraits publics du CSTC, CSTC-Contact 2018/4) prend à part une charge linéaire q_k,h et une charge ponctuelle en tête Q_k,h1 : 1 kN,
# 0,5 kN en logement. Choix du bureau : le calcul par défaut ne la pose pas. À LA MAIN, RHS 50x30x3, H = 1 100 mm :
# - 1 kN en tête (bureaux) : M = 1,10 kN·m, f = 1000·1100³/(3·210000·135 622) = 15,58 mm pour 11 : 141,6 % ; 0,5 kN (logement) : 7,79 mm, 70,8 % ;
# - la main courante (900 mm, W_z = 3,959 cm³) : M = 1 × 0,9/4 = 0,225 kN·m, σ = 56,8 N/mm² ; τ = 500/162,9 = 3,07 : σ_éq = 57,1, 36,4 %.
from acier.garde_corps import charges as CH  # noqa: E402
from acier.garde_corps import schemas as SC  # noqa: E402

NON_PRISE = "charge ponctuelle en tête non prise : 1 kN (0,5 kN en logement), NBN B 03-004"


def sans_balises(h):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", h)).split())


def bouton(e):
    """Le chemin et la valeur du bouton de l'avertissement, tels que la page les envoie ; None sans bouton."""
    # (25/12/2026 — la suite SUIT : le bouton dit « Poser », ce qu'il pose est dans son infobulle — la valeur se lit déjà dans la phrase à sa gauche)
    m = re.search(r'<button type="button" class="btn sm" data-agir data-chemin="(charges/[^"]+)" data-valeur="([^"]+)" title="([^"]*)">Poser</button>', G.resultat(e, False)["resultat"])
    return (m.group(1).split("/"), m.group(2), html.unescape(m.group(3)).replace("\u00a0", " ")) if m else None


e6 = G.nouvel_etat()
r6, o6, n6 = calcul(e6), G.resultat(e6, False), note(e6)
x6 = sans_balises(o6["resultat"])
chk("neuf : « Conforme » 78 % sans un mot → « À vérifier » 78 %, une ligne sous le verdict (« charge ponctuelle en tête non prise : 1 kN (0,5 kN en logement), NBN B 03-004 ») et son "
    "bouton ; le calcul ne change pas (montant 63,7 %)",
    r6["a_verifier"] == [NON_PRISE] and r6["statut"] == ET.ATTENTION and pres(taux(r6)["montant"], 0.6373) and pres(r6["taux_max"], 0.7793)
    # (25/12/2026 — la suite SUIT : le verdict est UN MOT, dit une fois (son taux au survol, et sur la ligne qui gouverne) ; la ligne dit la charge de
    #  la catégorie, « Charge en tête de 0,5 kN non prise », la référence de la norme s'ouvre d'un appui (la bulle d'aide), le bouton dit « Poser »)
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : une charge s'écrit sur l'écran comme elle se tape, à deux décimales — « 0,50 kN », la
    #  règle des écritures de l'écran, ``garde_corps._charge`` ; cette suite, née de l'audit après la fourche de la branche, lisait « 0,5 »)
    and x6.count("Charge en tête de 0,50 kN non prise Poser") == 1 and x6.count("harge en tête") == 1 and "Conforme" not in x6
    and o6["resultat"].count('<span class="aide" title="1 kN (0,5 kN en logement), NBN B 03-004">Charge en tête de 0,50\u00a0kN non prise</span>') == 1
    and x6.count("À vérifier") == 1 and '<span class="vd v" title="78\u00a0%">' in o6["resultat"] and "chip xl" not in o6["resultat"]
    and (o6["resume"]["niveau"], o6["resume"]["statut"]) == ("v", "À vérifier"), (r6["a_verifier"], x6[:400]))
chk("la note : « CONFORME » → « À VÉRIFIER », la ligne avec les charges, et la conclusion « … vérifiés. À vérifier — charge ponctuelle en tête non prise. » ; elle tient toujours en deux pages",
    n6.count(f"À vérifier — {NON_PRISE}.") == 1 and "ancrage vérifiés. À vérifier — charge ponctuelle en tête non prise." in n6 and "À VÉRIFIER" in n6 and "CONFORME" not in n6
    and not NT.derniers_reports and not NT.derniers_avertissements, (n6[:200], NT.derniers_reports))
poses = {}
for cat in [c[0] for c in CH.CATEGORIES]:
    e = saisir(("charges/categorie", cat))
    ch_, v_, txt_ = bouton(e)
    m_ = G.modifier(e, ch_, v_)
    r = calcul(e)
    poses[cat] = (txt_, e["cas"][0]["charges"]["Q"], e["cas"][0]["methode"]["comb"], r["a_verifier"], bouton(e), m_)
chk("le bouton pose la valeur de la norme (0,5 kN en logement, 1 kN pour les huit autres catégories) en cas séparé ; l'avertissement et le bouton disparaissent",
    # (26/12/2026 — la suite SUIT : l'infobulle écrit la charge comme le champ qu'elle remplit, « 0,50 », « 1,00 »)
    all(p == (f"Poser {'0,50' if c == 'A' else '1,00'} kN en tête, en cas séparé", 0.5 if c == "A" else 1.0, "max", [], None, None) for c, p in poses.items()) and len(poses) == 9, poses)
# (25/12/2026 — la suite SUIT : le bouton vit dans la ligne d'avertissement, devenue une brique COMMUNE — ``commun.avis``, ``.et-avis`` — ; sa
#  hauteur au doigt est dans la feuille commune (css/etabli.css), celle du bouton « Appliquer » de la rubrique Profilés dans la feuille du module.
#  Le harnais du navigateur la MESURE sur les trois formats — ici, la règle écrite, pour qu'elle ne s'efface pas en silence.)
css6, css6c = (re.sub(r"/\*.*?\*/", "", open(os.path.join(RACINE, "site", "web", "css", *f6), encoding="utf-8").read(), flags=re.S)
               for f6 in (("modules", "garde_corps.css"), ("etabli.css",)))
chk("au doigt (tablette, téléphone), ce bouton — et les deux autres boutons du résultat, « Épaissir », « Appliquer » — fait 44 px de haut (28 px : trop petit)",
    len(re.findall(r'\.et-avis > \.btn \{ height: 44px;', css6c)) == 2 and len(re.findall(r'\.gc-sugg > \.btn \{ height: 44px;', css6)) == 2
    and css6.count("@media (min-width: 701px) and (max-width: 1199px)") >= 1 and css6.count("@media (max-width: 700px)") >= 1)
eB, eA = saisir(("charges/categorie", "B"), ("charges/poser_Q", "1")), saisir(("charges/poser_Q", "1"))
rB6, rA6 = calcul(eB), calcul(eA)
chk("bureaux, la charge posée : montant 63,7 → 141,6 % (1 kN en tête), « Non conforme » ; logement : 70,8 % (0,5 kN), « Conforme » ; main courante 8 → 36,4 % en bureaux",
    pres(taux(rB6)["montant"], 1.4160) and rB6["statut"] == ET.NOK and pres(taux(rA6)["montant"], 0.7080) and rA6["statut"] == ET.OK and pres(taux(rB6)["lisse"], 0.3643)
    # (25/12/2026 — la suite SUIT : « Conforme », un mot, son taux au survol — plus de « Conforme · 78 % » en tête de bloc)
    and '<span class="vd p" title="78\u00a0%">' in G.resultat(eA, False)["resultat"] and sans_balises(G.resultat(eA, False)["resultat"]).count("Conforme") == 1, (taux(rB6), taux(rA6)))
vB, lB = rB6["montant"]["verif"], rB6["lisse"]["verif"]
chk("les cas portent leur nom : « cas 1 · Q seule » gouverne le montant M1 (avant : « q_h seule »), « cas 1 · q_h seule » reste dans ses autres cas (31,9 % : une demi-travée) ; la main "
    "courante, « cas 1 · q_h ou Q » (chaque effet, le plus grand des deux)",
    CH.CAS_LIBELLES[vB["cas_charge"]] == "cas 1 · Q seule" and pres(vB["cas_taux"]["1"], 0.6373 / 2) and CH.CAS_LIBELLES[lB["cas_charge"]] == "cas 1 · q_h ou Q"
    and "Taux maximal 142 % sur Montant principal M1 · RHS 50×30×3 (flèche, cas 1 · Q seule)" in conclusion(eB)
    and "cas 1 · Q seule" in sans_balises(G.resultat(eB, False)["volets"]), (vB["cas_charge"], vB["cas_taux"], conclusion(eB)))
muets6, tires6 = [], 0
for typ, cat, mode, P, cumul, app in product(TY.TYPES, ("A", "D", "ind"), ("els", "eurocode"), (False, True), (False, True), ("deux", "continue")):
    for Q in ("0", "0,5"):
        e = saisir(("type", typ), ("charges/categorie", cat), ("methode/mode", mode), ("charges/mode_P", P), ("charges/cumul", cumul), ("lisse/appuis", app), ("charges/Q", Q))
        r = calcul(e)
        niv = G.resume_note(e, [r])["niveau"]
        tires6 += 1
        voulu6 = "r" if r["taux_max"] > 1 else ("v" if Q == "0" else ("f" if r["taux_max"] >= 0.95 else "p"))
        if r["statut"] == ET.REFUS or (r["a_verifier"] == [NON_PRISE]) != (Q == "0") or niv != voulu6 or (r["statut"] == ET.OK) != (niv == "p"):
            muets6.append((typ, cat, mode, P, cumul, app, Q, r["statut"], niv, r["taux_max"]))
chk(f"{tires6} états (cinq types, trois catégories, ELS et Eurocode, q_h ou P, cumul, continue) : à Q = 0, jamais « Conforme » ; Q prise, aucun avertissement ; au-dessus de 100 %, « Non conforme » passe devant",
    not muets6, muets6[:3])
eX = saisir(("charges/categorie", "D"))
eR = fichier(("geometrie/H", 1300.0), ("montant/section", {"nom": "RHS introuvable"}))
rR = calcul(eR)
chk("« Non conforme » 127 % : la ligne reste, le verdict aussi ; un calcul refusé dit d'abord son motif, sans rien « à vérifier »",
    G.resume_note(eX, [calcul(eX)])["niveau"] == "r" and "Non conforme Barreaudage" in sans_balises(G.resultat(eX, False)["resultat"])
    and "Charge en tête de 1,00 kN non prise Poser" in sans_balises(G.resultat(eX, False)["resultat"]).replace("\u00a0", " ")
    and "Hauteur nulle (H = 0 mm)" in sans_balises(G.resultat(saisir(("geometrie/H", "0")), False)["resultat"])
    and "non prise" not in sans_balises(G.resultat(saisir(("geometrie/H", "0")), False)["resultat"])
    and rR["statut"] == ET.REFUS and rR["messages"][0].startswith("Refus : section du montant")
    and not rR["a_verifier"] and not any("À vérifier" in m for m in rR["messages"]), rR["messages"])
e2 = saisir(("charges/poser_Q", "1"))
G.gerer_elements(e2, "ajouter")
res2 = [calcul({"cas": e2["cas"], "actif": i}) for i in (0, 1)]
chk("une note de deux garde-corps, l'un sans la charge en tête : la note est « À vérifier » (sa pastille et son résumé) ; les deux posées, « Conforme »",
    "À vérifier" in G.resultat(e2, False)["statut_html"] and G.resume_note(e2, res2)["niveau"] == "v" and G.modifier(e2, ["charges", "poser_Q"], "1") is None
    and "Conforme" in G.resultat(e2, False)["statut_html"])
# chaque charge à son nom : q_k,h (linéaire), Q_k,h1 (ponctuelle en tête), Q_k,h2 (sur le remplissage) ; q_v et q_r sont des usages du bureau
tab6 = {c["symbole"]: c for c in calcul(saisir(("charges/poser_Q", "1")))["charges_tableau"]}
sources6 = {f: open(os.path.join(RACINE, f), encoding="utf-8").read() for f in ["api_web/garde_corps.py"] + [f"acier/garde_corps/{x}" for x in os.listdir("acier/garde_corps") if x.endswith(".py")]}
chk("le nom juste de chaque charge : q_h → q_k,h (avant « Q_kh,1 », le nom de la ponctuelle) ; Q → Q_k,h1 ; Q_r → Q_k,h2 ; q_v, répartie, « usage du bureau » (avant « Q_kv », une ponctuelle) — "
    "l'écran, le tableau de la note, les références de la méthode",
    CH.CHARGES[0]["norme"].endswith("(NBN B 03-004 : q_k,h)") and tab6["Q_r"]["norme"] == "NBN B 03-004 : Q_k,h2" and tab6["q_v"]["norme"] == "usage du bureau"
    and tab6["Q"]["norme"] == "NBN B 03-004 : Q_k,h1 — à part, sans q_h" and "NBN B 03-004 : garde-corps de bâtiments (q_k,h, Q_k,h1, Q_k,h2)" in NT.MT.REFERENCES
    and "Q_k,h1 : 1 kN (0,5 kN en logement), NBN B 03-004" in html.unescape(G.formulaire(G.nouvel_etat()))
    and not [f for f, s in sources6.items() if re.search(r"Q_kv|Q_kh,2|Q_kh,1(?! » était)", s)], [f for f, s in sources6.items() if re.search(r"Q_kv|Q_kh,2|Q_kh,1(?! » était)", s)])
nB = note(eB)
chk("la charge posée se lit partout où les autres se lisent : la liste du résultat, le tableau de la note (« Q 1,00 kN … NBN B 03-004 : Qk,h1 — à part, sans qh »), le dessin",
    # (25/12/2026 — la suite SUIT : à l'écran, les charges se lisent à DEUX endroits — la rubrique « Charges » (le champ Q, et « Q et q_h : Séparées »)
    #  et le dessin « Charges » (la pastille « Q 1 kN ») ; la phrase de la règle des cas reste sur le dessin du moteur, celui de la note)
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : le champ et la pastille du dessin écrivent « 1,00 », la charge telle qu'elle se tape ;
    #  le dessin du moteur écrit l'indice de « q_h » en <tspan> — la phrase se lit sur son texte, balises ôtées)
    'data-chemin="charges/Q" data-sorte="nombre" inputmode="decimal" value="1,00"' in G.resultat(eB, False)["donnees"]
    and '<button type="button" class="on" data-chemin="methode/comb" data-sorte="choix" data-valeur="max">Séparées</button>' in G.resultat(eB, False)["donnees"]
    and "Q 1,00 kN" in sans_balises(re.sub(r"<title>.*?</title>", " ", next(v["svg"] for v in G.resultat(eB, False)["vues"] if v["cle"] == "coupe"))).replace("\u00a0", " ")
    and "Q 1,00 kN charge ponctuelle horizontale en tête NBN B 03-004 : Qk,h1 — à part, sans qh" in nB
    and "chaque charge agit seule, sans cumul ; Q à part, sans qh" in re.sub(r"<[^>]+>", "", "".join(SC.svg(d, f"gc_{k}") for k, _, d in SC.vues(rB6))), nB[nB.find("CHARGES"):][:900])
faux6 = []
for n, L, q, Q, app in product((1, 2, 3, 5), (700.0, 1500.0), (0.5, 3.0), (500.0, 1000.0), ("deux", "continue")):
    ens, sep, q_, Q_ = (ET._flexion(a, b, L, n, app, 210000.0, 170340.0, c) for a, b, c in ((q, Q, "somme"), (q, Q, "max"), (q, 0.0, "somme"), (0.0, Q, "somme")))
    if any(not pres(ens[k], q_[k] + Q_[k], 1e-12) or not pres(sep[k], max(q_[k], Q_[k]), 1e-12) for k in "MVf"):
        faux6.append((n, L, q, Q, app))
chk("« Séparées » : la main courante prend le plus grand des deux effets, « Ensemble » leur somme — M, V et f, sur deux appuis comme en « Continue » (avant : la somme, toujours)", not faux6, faux6[:3])
murs6 = {k: calcul(saisir(("geometrie/debut", "mur"), ("geometrie/fin", "mur"), ("geometrie/troncons/0/L", "1500"), ("geometrie/troncons/0/s_max", "1500"), *p))["reactions_murs"][0]
         for k, p in {"q_h": [], "Q": [("charges/poser_Q", "1")], "q_h et Q": [("charges/Q", "0,5")], "q_r": [("charges/qr", "3")]}.items()}
chk("de mur à mur, la réaction H nomme la charge qui la donne : q_h (0,375 kN), Q à part (0,5), q_h et Q (0,875), ou la pression q_r (3 × 0,475 × 0,75 = 1,07)",
    {k: m["de"] for k, m in murs6.items()} == {k: k for k in murs6} and [round(m["H"]) for m in murs6.values()][:3] == [375, 500, 875] and pres(murs6["q_r"]["H"], 1068.75, 1e-3), murs6)

# ======================================================================
print("\n=== 7. La bascule de la flèche « en mm » ↔ « longueur / x » prend la longueur du moteur (non conservatif, mineur) ===")
# À LA MAIN — latéral, d_h = 200 : la console du montant fait 1 100 + 200 = 1 300 mm. f = 450·1300³/(3·210000·135 622) = 11,57 mm : pour 11 mm admis,
# 105,2 %. Vers « L/x » : 1 300/11 = 118,2 → x = 119, 1 300/119 = 10,92 mm : 105,9 %, toujours « Non conforme » (avant : 1 100/11 = 100, 13 mm, 89 %).
# Au mur, console e = 100 mm, L/100 : 1,0 mm (avant 11) ; de 11 mm vers « L/x » : main courante de 900 mm, 900/11 → x = 82 : 10,98 mm, console 1,22 mm.


def limites(r):
    """La flèche admise que le moteur emploie : chaque montant ou console, et la main courante (et son remplissage) là où elle est une pièce principale."""
    lim, sans = [round(v["fleche_lim"], 12) for v in (r["montants"] or r["consoles"])], r["geometrie"]["systeme"] == "mur" or r["geometrie"]["sans_montant"]
    return lim + [round(v["fleche_lim"], 12) for v in (r["lisse"]["verif"], r["remplissage"].get("verif")) if sans and v]


lat7 = saisir(("fixation/type", "laterale"), ("fixation/platine/d_h", "200"), ("methode/fleche_mode", "mm"), ("methode/fleche_val", "11"))
av7 = calcul(lat7)
G.modifier(lat7, ["methode", "fleche_mode"], "L/x")
ap7 = calcul(lat7)
chk("latéral, d_h = 200, 11 mm → « longueur / x » : x = 100 (13 mm admis, 105,2 → 89,0 %, « Conforme ») → x = 119 (10,92 mm, 105,9 %), « Non conforme » avant et après",
    lat7["cas"][0]["methode"]["fleche_val"] == 119.0 and pres(limites(ap7)[0], 1300 / 119) and pres(taux(av7)["montant"], 1.0519) and pres(taux(ap7)["montant"], 1.0592)
    and av7["statut"] == ap7["statut"] == ET.NOK, (lat7["cas"][0]["methode"], taux(av7), taux(ap7)))
mur7 = saisir(("type", "murale"), ("methode/fleche_mode", "mm"))
rm7 = calcul(mur7)
G.modifier(mur7, ["methode", "fleche_val"], "11")
G.modifier(mur7, ["methode", "fleche_mode"], "L/x")
chk("au mur, L/100 → « en mm » : 11 mm pour une console de 100 mm (1 mm admis) → 1 mm ; de 11 mm à « longueur / x » : x = 82 (main courante 10,98 mm, console 1,22 mm)",
    limites(rm7)[0] == 1.0 and mur7["cas"][0]["methode"]["fleche_val"] == 82.0 and pres(limites(calcul(mur7))[-1], 900 / 82), (limites(rm7), mur7["cas"][0]["methode"]))
ETATS7 = ([[("geometrie/H", str(H))] for H in (900, 1100, 1300)] + [[("fixation/type", "laterale"), ("fixation/platine/d_h", str(dh))] for dh in (0, 50, 120, 200)]
          + [[("type", "murale"), ("fixation/console/e", str(e)), ("geometrie/troncons/0/s_max", str(s))] for e, s in ((40, 600), (75, 900), (100, 1200), (150, 1800))]
          + [[("type", t), ("geometrie/debut", "mur"), ("geometrie/fin", "mur"), ("geometrie/troncons/0/L", str(L)), ("geometrie/troncons/0/s_max", "4000")] for t, L in
             (("barreaudage", 2400), ("barreaudage", 3600), ("barreaudage", 800), ("lisses", 3600))])
hausses, n7 = [], 0
for pas in ETATS7:
    for avant, vers, vals in (("L/x", "mm", ("50", "100", "150", "333", "500")), ("mm", "L/x", ("0,35", "3,7", "5", "11", "20,25"))):
        for v in vals:
            e = saisir(*pas, *([("methode/fleche_mode", "mm")] if avant == "mm" else []), ("methode/fleche_val", v))
            a = limites(calcul(e))
            G.modifier(e, ["methode", "fleche_mode"], vers)
            r7 = calcul(e)
            b = limites(r7)
            n7 += 1
            # jamais plus grande, pour aucune pièce ; et la pièce qui fixe la conversion ne perd pas plus d'un pas (0,1 mm, 0,01 sous 1 mm ; un x entier)
            serre = max(y / x for x, y in zip(a, b))
            if len(a) != len(b) or any(y > x * (1 + 1e-9) for x, y in zip(a, b)) or serre < (0.85 if min(a) < 2 else 0.95) or r7["statut"] == ET.REFUS:
                hausses.append((pas, avant, v, vers, a, b))
chk(f"{n7} bascules (sur la dalle, en latéral de d_h = 0 à 200, au mur de e = 40 à 150, de mur à mur ; dans les deux sens) : la flèche admise de chaque montant, console, main courante "
    "porteuse, barreau ou lisse de mur à mur, relue dans le résultat, ne grandit jamais (avant : 19 sur 55 en latéral, 43 sur 75 au mur), et se perd de moins d'un pas", not hausses, hausses[:3])
# (relecture du 24/12/2026) De mur à mur, 3,60 m, L/200, barreaux Rond Ø20 de 925 mm : f = 500·925³/(48·210000·7 854) = 5,00 mm pour 925/200 = 4,62 : 108 %. En mm, la
# conversion suivait la seule main courante (3 600/200 = 18 mm) : les barreaux passaient. Elle suit la pièce la plus courte : 4,6 mm.
log7 = saisir(("geometrie/debut", "mur"), ("geometrie/fin", "mur"), ("geometrie/troncons/0/L", "3600"), ("geometrie/troncons/0/s_max", "4000"), ("methode/fleche_val", "200"))
G.choisir_section(log7, "lisse", "RHS 100x60x4")
G.choisir_section(log7, "barreau", "Rond Ø20")
av7 = calcul(log7)
G.modifier(log7, ["methode", "fleche_mode"], "mm")
ap7 = calcul(log7)
chk("de mur à mur, L/200 → « en mm » : 18 mm admis pour des barreaux de 925 mm (108 → 98 %, « Non conforme » → conforme) → 4,6 mm, « Non conforme » avant et après",
    pres(taux(av7)["barreau"], 1.0813) and log7["cas"][0]["methode"]["fleche_val"] == 4.6 and av7["statut"] == ap7["statut"] == ET.NOK and taux(ap7)["barreau"] > 1.08, (taux(av7), taux(ap7)))
lat7 = saisir(("type", "lisses"), ("fixation/type", "laterale"), ("fixation/platine/d_h", "200"), ("methode/fleche_mode", "mm"), ("methode/fleche_val", "11"), ("remplissage/n_lisses", "4"))
refus7 = calcul(lat7)["statut"]
G.modifier(lat7, ["methode", "fleche_mode"], "L/x")
G.modifier(lat7, ["remplissage", "n_lisses"], "2")
chk("latéral, d_h = 200, 11 mm, la bascule faite pendant un REFUS (quatre lisses sous la platine) : x = 100 (13 mm admis, 105 → 89 %) → x = 119, « Non conforme »",
    refus7 == ET.REFUS and lat7["cas"][0]["methode"]["fleche_val"] == 119.0 and calcul(lat7)["statut"] == ET.NOK, (refus7, lat7["cas"][0]["methode"]["fleche_val"]))
mur7 = saisir(("type", "murale"), ("methode/fleche_mode", "mm"), ("methode/fleche_val", "11"), ("geometrie/troncons/0/L", "0"))
G.modifier(mur7, ["methode", "fleche_mode"], "L/x")
G.modifier(mur7, ["geometrie", "troncons", "0", "L"], "3600")
chk("… au mur, sans longueur : l'entraxe maximal et la console saisis (1 000/11 → x = 91), jamais au-dessus de 11 mm", mur7["cas"][0]["methode"]["fleche_val"] == 91.0 and max(limites(calcul(mur7))) <= 11.0,
    (mur7["cas"][0]["methode"]["fleche_val"], limites(calcul(mur7))))
# L'aller-retour rend la valeur quittée (au mur, L/100 → 1 mm → L/900), sauf si elle a été retouchée ou si les longueurs ont changé : alors elle se convertit
faux7, n7r = [], 0
for pas in ETATS7:
    for mode, vals in (("L/x", ("100", "333")), ("mm", ("3,7",))):
        autre = "mm" if mode == "L/x" else "L/x"
        for v in vals:
            e = saisir(*pas, ("methode/fleche_mode", mode), ("methode/fleche_val", v))
            v0, n7r = e["cas"][0]["methode"]["fleche_val"], n7r + 1
            for m in (autre, mode, autre, mode):
                G.modifier(e, ["methode", "fleche_mode"], m)
            if e["cas"][0]["methode"]["fleche_val"] != v0:
                faux7.append((pas, mode, v, e["cas"][0]["methode"]["fleche_val"]))
retouche = saisir(("type", "murale"), ("methode/fleche_mode", "mm"), ("methode/fleche_val", "5"), ("methode/fleche_mode", "L/x"))
allonge = saisir(("type", "murale"), ("methode/fleche_mode", "mm"), ("fixation/console/e", "200"), ("methode/fleche_mode", "L/x"))
chk(f"{n7r} allers-retours, deux fois de suite : la valeur saisie revient (avant, au mur : L/100 → 1 mm → L/900, 18 → 61 % ; sur montants : L/300 → 3,6 mm → L/306) ; retouchée "
    "(5 mm : x = 180) ou la console allongée (1 mm : x = 900), elle se convertit",
    not faux7 and retouche["cas"][0]["methode"]["fleche_val"] == 180.0 and allonge["cas"][0]["methode"]["fleche_val"] == 900.0,
    (faux7[:2], retouche["cas"][0]["methode"], allonge["cas"][0]["methode"]))
UNE = "Une seule limite pour {} et la main courante : la conversion en mm garde la plus stricte des deux."
chk("là où une valeur en mm vaut pour deux pièces principales, l'écran le dit sous le champ — au mur (console), de mur à mur (barreaux) — et nulle part ailleurs",
    all((UNE.format("la console") in G.formulaire(saisir(("type", "murale"), *p)), UNE.format("les barreaux") in G.formulaire(saisir(*log, *p))) == (bool(p), bool(p))
        for log in ([("geometrie/debut", "mur"), ("geometrie/fin", "mur"), ("geometrie/troncons/0/L", "900")],) for p in ([], [("methode/fleche_mode", "mm")]))
    and "Une seule limite" not in G.formulaire(saisir(("methode/fleche_mode", "mm"))))
chk("l'aide du champ le dit : en mm, la même valeur pour toutes les pièces ; une valeur saisie sous 0,1 mm est la limite (avant : portée à 0,1 mm sans un mot)",
    "En mm : la même valeur pour toutes les pièces." in G.formulaire(G.nouvel_etat()) and ME.fleche_limite({"fleche_mode": "mm", "fleche_val": 0.08}, 40.0) == 0.08)

# ======================================================================
print("\n=== 8. Chaque ligne de calcul, refaite avec ses nombres écrits, redonne son résultat (mineur) ===")
# À LA MAIN — neuf, Q = 1 kN « Séparées » : V = max(0,5 × 900/2/10³ ; 1/2) = max(0,225 ; 0,5) = 0,5 kN (la ligne écrivait la somme : 0,725) ;
# f = max(5 × 0,5 × 900⁴/(384 × 210000 × 59 387) ; 1000 × 900³/(48 × 210000 × 59 387)) = max(0,34 ; 1,22) = 1,22 mm (la somme : 1,56).
# Mode P (1 kN), en L, travées 3 × 1 000 puis 2 × 950 : q_h = P/s = 1/1 000 × 10³ = 1 kN/m, s l'entraxe le plus grand (la ligne divisait par 950 : 1,053).
import math  # noqa: E402

from acier.substitution import terme  # noqa: E402

FO = NT.FO


def refaite(s):
    """La valeur de la ligne, calculée avec ses nombres TELS QU'IMPRIMÉS."""
    env = {k: float(terme(t).replace("\u202f", "").replace("−", "-").replace(",", ".")) for k, t in s.vals.items()}
    return eval(s.template, {"__builtins__": {}}, dict(env, sqrt=math.sqrt, min=min, max=max, pi=math.pi))


def lignes_fausses(r):
    """Les lignes dont les nombres ne redonnent pas le résultat (à 1,2 % : l'arrondi des nombres imprimés), et les taux « a/b » dont la grandeur a n'est écrite nulle
    part au-dessus. La platine et ses ancrages : dès que le moteur rend la déduction de leur bras (tests/test_garde_corps_ancrages.py)."""
    out, n = [], 0
    blocs = {k: b for k, b in FO.toutes(r).items() if k not in ("soudure", "platine") or (k == "platine" and "deduc" in ((r["fixation"] or {}).get("platine") or {}))}
    for k, b in blocs.items():
        noms = set()
        for s in b["subs"]:
            if s.template:
                n += 1
                x = refaite(s)
                if abs(x - s.res) > 0.012 * abs(s.res) + 0.5 * 10 ** -(4 if s.nd in (None, -1) else s.nd):
                    out.append((k, FO.rendre(s), round(x, 4)))
                if k != "platine" and s.nom.startswith("η") and re.fullmatch(r"\w+/\w+", s.template) and list(s.vals.values())[0][0] not in noms:
                    out.append((k, s.nom, "sans sa grandeur"))
            noms.add(s.nom)
    return out, n


r8 = calcul(saisir(("charges/Q", "1"), ("methode/comb", "max")))
txt8 = {s.nom: FO.rendre(s) for s in FO.lisse(r8)["subs"]}
chk("neuf, Q = 1 kN « Séparées » : « V = q_h·L/2 + Q/2 = 0,5 kN » (la ligne valait 0,725) → « V = max(q_h·L/2 ; Q/2) » ; f de même (1,56 écrit pour 1,22 mm)",
    "max(" in txt8["V"] and txt8["V"].endswith("= 0,5 kN") and "max(" in txt8["f"] and txt8["f"].endswith("= 1,22 mm") and not lignes_fausses(r8)[0], (txt8["V"], txt8["f"]))
# (la charge sur les travées les plus défavorables : 2 × 950 ne gouverne plus, 0,125 × 950² < 0,1167 × 1 000² ; 2 × 980, oui : 120 050 > 116 700)
r8p = {k: calcul(saisir(("geometrie/forme", "L"), ("lisse/appuis", "continue"), ("charges/mode_P", True), ("geometrie/troncons/0/entraxes", "1000 ; 1000 ; 1000"),
                        ("geometrie/troncons/1/entraxes", f"{k} ; {k}"))) for k in ("950", "980")}
chk("mode P, travées 3 × 1 000 puis 2 × 950 mm (ou 2 × 980, qui gouvernent) : q_h = P/s = 1/950 (la portée du tronçon qui gouverne) = 1 kN/m → 1/1 000, l'entraxe le plus grand",
    r8p["980"]["lisse"]["verif"]["L"] == 980.0 and all(any(s.nom == "q_h" and s.vals["s"][1] == 1000.0 for s in FO.lisse(r)["subs"]) and not lignes_fausses(r)[0] for r in r8p.values()),
    [FO.rendre(s) for r in r8p.values() for s in FO.lisse(r)["subs"][:2]])
r8c = calcul(saisir(("charges/cumul", True), ("charges/Q", "1")))
t8c = {s.nom: FO.rendre(s) for s in FO.lisse(r8c)["subs"]}
chk("q_h, Q et q_v cumulées : le cisaillement qui gouverne s'écrit (V_h, τ), avec son taux (avant : η_τ sans V ni τ)", "V_h" in t8c and "τ" in t8c and "A_v,y" in t8c["τ"], list(t8c))
pages8 = {}
for nom, pas in {"au mur": [("type", "murale")], "lisses": [("type", "lisses")], "latérale": [("type", "main_courante"), ("fixation/type", "laterale")]}.items():
    e = saisir(*pas, ("charges/cumul", True), ("methode/mode", "eurocode"))
    pages8[nom] = len(pymupdf.open(stream=NT.generer_note(e, ET.cas_actif(e), {"nom_projet": "Essai", "partie": "GC", "indice": "A", "date": "24/12/2026"}), filetype="pdf"))
chk("ces deux lignes de plus tiennent dans la page : en Eurocode, la note d'un cumul reste sur deux pages (le récapitulatif partait seul en page 3 : « cumulées » y repliait chaque case)",
    set(pages8.values()) == {2}, pages8)
rng8, faux8, lues8, etats8 = random.Random(24122026), [], 0, 0
for i in range(140):
    typ, forme = rng8.choice(list(TY.TYPES)), rng8.choice(["droit", "L", "U"])
    pas = [("type", typ), ("geometrie/forme", forme), ("charges/categorie", rng8.choice(["A", "D", "C5", "ind"])), ("charges/Q", rng8.choice(["0", "0,5", "1", "1,25"])),
           ("methode/comb", rng8.choice(["somme", "max"])), ("charges/cumul", rng8.random() < 0.4), ("lisse/appuis", rng8.choice(["deux", "continue"])),
           ("methode/mode", rng8.choice(["els", "eurocode"])), ("fixation/type", rng8.choice(["platine", "laterale", "soudee", "scellee"])),
           ("fixation/soudure/jonction", rng8.choice(["angle", "partielle", "pleine"])), ("charges/mode_P", rng8.random() < 0.25), ("charges/P", rng8.choice(["0,8", "1"])),
           ("charges/qr", rng8.choice(["0,5", "2,5"])), ("charges/qv", rng8.choice(["0,5", "1,75"])), ("fixation/platine/d_h", rng8.choice(["0", "80"])),
           ("geometrie/debut", rng8.choice(["montant", "mur"])), ("geometrie/fin", rng8.choice(["montant", "mur"])),
           ("fixation/platine/bp", "200"), ("fixation/platine/lp", "200"), ("fixation/ancrage/ex", "140"), ("fixation/ancrage/ey", "140")]
    for k in range(3):
        pas += [(f"geometrie/troncons/{k}/L", str(rng8.choice([950, 1500, 2400, 3000]))), (f"geometrie/troncons/{k}/s_max", str(rng8.choice([700, 1000, 1200, 1600])))]
    if rng8.random() < 0.2:
        pas += [("methode/fleche_mode", "mm"), ("methode/fleche_val", "12,5")]
    e = saisir(*pas)
    G.choisir_section(e, "montant", rng8.choice(["RHS 50x30x3", "RHS 60x40x4", "Plat 60x12", "CHS 48.3x3.2"]))
    G.choisir_section(e, "lisse", rng8.choice(["RHS 50x30x3", "CHS 42.4x3.2", "RHS 100x60x4", "Plat 70x6"]))
    r = calcul(e)
    if r["elements"]:
        f8, n8 = lignes_fausses(r)
        lues8, etats8 = lues8 + n8, etats8 + 1
        faux8 += [(pas, x) for x in f8]
chk(f"{lues8} lignes de {etats8} garde-corps tirés dans tout l'écran (les cinq types, Q séparée ou non, jonctions, console d'angle, cumul, mode P, continue, latérale) : chacune, refaite avec ses "
    "nombres écrits, redonne son résultat, et chaque taux reprend une grandeur écrite au-dessus (avant : 61 fausses sur 3 552)", lues8 > 2500 and etats8 >= 120 and not faux8, (len(faux8), [x for _, x in faux8[:4]]))

# ======================================================================
print("\n=== 9. De mur à mur, la lisse basse porte comme la main courante, et n'est pas calculée : l'écran et la note le disent (mineur) ===")
# À LA MAIN — 3,60 m, RHS 50x25x2.5 posé h vertical, sous sa moitié de q_r : q = 0,5 × 0,925/2 = 0,231 kN/m, σ = 143 N/mm² (91 %), f = 73,5 mm pour 36 : 204 %.
# Choix du bureau : elle n'est pas calculée. Avec des montants, elle ne porte que d'un entraxe (6 % à 0,90 m).
MURS = [("geometrie/debut", "mur"), ("geometrie/fin", "mur"), ("geometrie/troncons/0/L", "3600"), ("geometrie/troncons/0/s_max", "4000")]
DIT9 = "lisse basse non calculée, elle porte de mur à mur"
e9 = {k: saisir(("type", k), *MURS) for k in ("barreaudage", "panneau", "lisses", "main_courante", "murale")}
for e in e9.values():
    G.choisir_section(e, "lisse", "RHS 100x60x4")
r9 = {k: calcul(e) for k, e in e9.items()}
c9 = {k: conclusion(e) for k, e in e9.items()}
chk("loggia de 3,60 m, RHS 100x60x4 : 75 % sans un mot de la lisse basse → le message de l'écran et la conclusion de la note la nomment ; le calcul ne change pas (main courante 22 %)",
    pres(r9["barreaudage"]["taux_max"], 0.7548) and pres(taux(r9["barreaudage"])["lisse"], 0.2210) and DIT9 in sans_balises(G.resultat(e9["barreaudage"], False)["resultat"])
    and f"main courante et barreaux vérifiés (ancrages aux murs à justifier ; {DIT9})." in c9["barreaudage"], (taux(r9["barreaudage"]), r9["barreaudage"]["messages"], c9["barreaudage"]))
chk("… partout où il y a une lisse basse (barreaux, panneau), et seulement de mur à mur : rien sans lisse basse (lisses, main courante seule, murale), rien avec des montants ; "
    "« main courante vérifiée » s'accorde",
    {k: (any(DIT9 in m for m in r["messages"]), DIT9 in c9[k]) for k, r in r9.items()} == {k: (k in ("barreaudage", "panneau"),) * 2 for k in r9}
    and not any(DIT9 in m for k in ("barreaudage", "panneau") for m in calcul(saisir(("type", k)))["messages"])
    and "main courante vérifiée (ancrages aux murs à justifier)." in c9["main_courante"], c9)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
