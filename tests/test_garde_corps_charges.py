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

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
