# -*- coding: utf-8 -*-
"""Audit du 28/11/2026, lot « petits béton B » : Enrobage (l'ancien module et la rubrique « Enrobages » de la
bibliothèque) et Maturité du béton. Une section par constat corrigé ; chaque contrôle écrit dans son intitulé
l'ANCIEN et le NOUVEAU résultat, sur un cas chiffré. Chaque contrôle rougit quand on retire sa correction (essai fait
sur une copie de chaque fichier, consigné dans le rapport du lot).

Non conservatifs d'abord : PBB-01 (relevé sans dates), PBB-02 (poteau, l_0,fi > 6 m), PBB-03 (béton au-delà de
C50/60 au feu), PBB-04 (arrondis silencieux), PBB-05 (μ_fi au-delà de 0,7) ; puis PBB-10, 11, 13, 14, 16, 17, 18,
19, 20. Les choix de modèle du lot (PBB-06, 07, 09, 12, 15) et l'incertain (PBB-08) ne se codent pas : ils sont écrits
dans docs/beton/ENROBAGE_MOTEUR.md et docs/beton/MATURITE_MOTEUR.md (« Audit du 28/11/2026 — choix à trancher par
le bureau »).

    python3.12 tests/test_audit_enrobage_maturite.py
"""
import copy
import datetime as _dt
import html
import json
import math
import os
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import age as A  # noqa: E402
from api_web import biblio_beton as B  # noqa: E402
from api_web import dessin_age as DA  # noqa: E402
from api_web import dessin_enrobage as DE  # noqa: E402
from api_web import enrobage as WE  # noqa: E402
from api_web import routeur as R  # noqa: E402
from beton.bibliotheque import enrobage as BE  # noqa: E402
from beton.enrobage import entree as EE  # noqa: E402
from beton.enrobage import moteur as ME  # noqa: E402
from beton.maturite import entree as EN  # noqa: E402
from beton.maturite import moteur as M  # noqa: E402
from beton.maturite import releve as RL  # noqa: E402

OK, KO = [], []
NAN = float("nan")


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def req(**k):
    return json.loads(R.traiter(json.dumps(k)))


def texte(h):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h))).strip()


def collé(h):
    """Le texte d'un fragment sans balises ni espaces (les espaces insécables comprises)."""
    return re.sub(r"[\s  ]+", "", html.unescape(re.sub(r"<[^>]+>", "", h)))


def bib(**k):
    return B.consulter("enrobages", {kk: str(v) for kk, v in k.items()})


def saisie(o):
    """Le HTML des champs (31/12/2026 — la suite SUIT : ils sont dans le cadre du calcul, plus au-dessus du tableau)."""
    return o["barre"] + o["tableau"]


def memes(a, b):
    """Deux listes de températures égales (nan = nan)."""
    return len(a) == len(b) and all((math.isnan(x) and math.isnan(y)) or x == y for x, y in zip(a, b))


A.aujourdhui = lambda: _dt.date(2026, 11, 7)                  # le jour de l'écran, figé (le plan de la météo en dépend)
A.maintenant = lambda: "2026-11-07T10:30"


# ====================================================================================================== PBB-01
print("=== PBB-01 · relevé sans dates : un premier jour « — » est le jour du bétonnage, pas un en-tête ===")
chk("PBB-01 · RL.lire(« — / 10 / 12 ») : avant [10, 12] (le jour vide pris pour un en-tête), après [nan, 10, 12]",
    memes(RL.lire("—\n10\n12")["temps"], [NAN, 10.0, 12.0]), RL.lire("—\n10\n12"))
chk("PBB-01 · « nan / 10 » et « —;mesuré / 10 » : avant 1 jour, après 2 jours dont le premier sans donnée ; « — / — » : avant 1 jour, après 2",
    memes(RL.lire("nan\n10")["temps"], [NAN, 10.0]) and memes(RL.lire("—;mesuré\n10")["temps"], [NAN, 10.0])
    and len(RL.lire("—\n—")["temps"]) == 2)
rel = {"dates": None, "temps": [NAN, 10.0, 12.0], "prev": [False] * 3, "extra": [False] * 3}
relu = RL.lire(RL.ecrire(rel))
chk("PBB-01 · le contrat lire(ecrire(r)) = r d'un relevé non daté qui commence par un jour vide : avant 2 jours relus, après 3",
    memes(relu["temps"], rel["temps"]) and relu["prev"] == rel["prev"] and relu["extra"] == rel["extra"] and relu["dates"] is None, relu)
chk("PBB-01 · un vrai en-tête reste ignoré : « Date;T moy (°C);Source », « Date;T moy;; » (cellules vides d'Excel) → [10, 11]",
    RL.lire("Date;T moy (°C);Source\n10\n11")["temps"] == [10.0, 11.0] and RL.lire("Date;T moy;;\n10\n11")["temps"] == [10.0, 11.0])
c01 = EN.nouvel_element()
c01["heure"] = 8
c01["temperature"].update(mode="releve", releve="\n".join(["—"] + ["10"] * 5 + ["20"] * 3))
c01["objectifs"] = [dict(EN.nouvel_objectif("Hors gel"), mode="mpa", mpa=5.0, base="fcm"), dict(EN.nouvel_objectif("Moitié"), pct=50.0)]
r01 = M.calculer(EN.normaliser(c01))
s01 = -math.log(0.30) / (math.sqrt(14) - 1)
tT5 = 28 / (1 - math.log(5 / 38) / s01) ** 2
t5_main = 16 / 24 + tT5 / 0.60                                # le jour 0 (16 h restantes) sans durcissement, puis 10 °C (k = 0,60)
chk(f"PBB-01 · coulage à 8 h, « — » puis 5 × 10 °C et 3 × 20 °C, 5 MPa (f_cm) : avant J + 1,478 (16 h trop tôt), après "
    f"J + {t5_main:.3f} = 16/24 + {tT5:.3f}/0,60 (à la main)",
    abs(r01["objectifs"][0]["t"] - t5_main) < 1e-9 and abs(t5_main - 2.1450) < 1e-4, r01["objectifs"][0]["t"])
chk("PBB-01 · même coulage, 50 % de f_ck : avant J + 8,018, après J + 8,780 ; le jour 0 « sans donnée », l'avertissement « sans_donnee » dit",
    abs(r01["objectifs"][1]["t"] - 8.7797) < 1e-4 and r01["profil"][0]["source"] == "sans_donnee"
    and "sans_donnee" in [a["code"] for a in r01["avertissements"]], (r01["objectifs"][1]["t"], [a["code"] for a in r01["avertissements"]]))

# ====================================================================================================== PBB-02
print("\n=== PBB-02 · poteau, formule (5.7) refusée pour l_0,fi > 6 m : plus de repli sur le tableau 5.2a (l_0,fi ≤ 3 m) ===")


def graves(o):
    return texte(o["bande"])


p6 = bib(element="poteau", feu="R90", b=350, mu_fi=0.7, methode="formule", l0_fi=6)
p8 = bib(element="poteau", feu="R90", b=350, mu_fi=0.7, methode="formule", l0_fi=8)
chk("PBB-02 · R 90, b = 350, μ_fi = 0,7, l_0,fi = 6 m (formule valable) : 47 mm, inchangé",
    BE.calculer({"element": "poteau", "feu": {"r": "R90", "methode": "formule", "b": 350, "mu_fi": 0.7, "l0_fi": 6.0}})["c_nom"] == 47.0
    and graves(p6).startswith("47 mm") and "non atteinte" not in graves(p6), graves(p6)[:60])
chk("PBB-02 · même poteau, l_0,fi = 8 m : avant 35 mm (tableau 5.2a, « atteinte », l_0,fi oublié), après « durée non atteinte par la méthode "
    "tabulée — poteau hors du domaine de la méthode A (l_0,fi = 8 m au-delà de 3 m…) » dans la bande, l'adresse garde la formule et l_0,fi = 8",
    "durée non atteinte" in graves(p8) and "l 0,fi = 8 m au-delà de 3 m" in graves(p8)      # l'indice est un vrai indice : « l<sub>0,fi</sub> »
    and p8["params"]["methode"] == "formule" and p8["params"]["l0_fi"] == 8.0, (graves(p8)[:200], p8["params"].get("methode")))
chk("PBB-02 · … et la fiche de la note porte l'avertissement (avant : seulement un message passager)",
    any("durée non atteinte" in a for a in p8["fiche"]["avertissements"]), p8["fiche"]["avertissements"])
r8 = BE.calculer({"element": "poteau", "feu": {"r": "R90", "methode": "tableau", "b": 350, "mu_fi": 0.7, "l0_fi": 8}})
chk("PBB-02 · le MOTEUR : tableau 5.2a avec l_0,fi = 8 m → avant refusé (« sans objet avec le tableau »), après atteinte = False, raison écrite, "
    "avertissement grave « feu_non_atteint »",
    r8["feu"]["atteinte"] is False and "l_0,fi = 8 m" in r8["feu"]["raison"]
    and any(a["code"] == "feu_non_atteint" and a["grave"] for a in r8["avertissements"]))
p460 = bib(element="poteau", feu="R120", b=460, mu_fi=0.7, methode="formule", l0_fi=6, barres="4")
chk("PBB-02 · second chemin, R 120, b = 460 (b′ > 450), l_0,fi = 6 m, 4 barres : avant 33 mm (450/51**, valable pour l_0,fi ≤ 3 m), après "
    "« non atteinte » (l_0,fi = 6 m au-delà de 3 m)", "durée non atteinte" in graves(p460) and "l 0,fi = 6 m au-delà de 3 m" in graves(p460))
p150 = bib(element="poteau", feu="R90", b=150, mu_fi=0.7, methode="formule")
chk("PBB-02 · le repli reste pour un refus où le tableau vaut (b = 150, l_0,fi = 3 m par défaut) : methode=tableau, « le tableau 5.2a est lu »",
    p150["params"]["methode"] == "tableau" and "le tableau 5.2a est lu" in (p150["message"] or ""), p150["message"])

# ====================================================================================================== PBB-03
print("\n=== PBB-03 · béton au-delà de C50/60 avec exigence au feu : avertissement grave, « à vérifier » ===")
h50 = BE.calculer({"element": "poteau", "classe": "C50/60", "feu": {"r": "R90", "b": 350, "mu_fi": 0.7}})
h70 = BE.calculer({"element": "poteau", "classe": "C70/85", "feu": {"r": "R90", "b": 350, "mu_fi": 0.7}})
chk("PBB-03 · poteau R 90, b = 350, C70/85 : avant 35 mm « atteinte », sans avertissement ; après l'avertissement GRAVE « feu_haute_resistance » "
    "(section 6 de l'EN 1992-1-2) et la durée « à vérifier » (atteinte None)",
    any(a["code"] == "feu_haute_resistance" and a["grave"] for a in h70["avertissements"]) and h70["feu"]["atteinte"] is None,
    [a["code"] for a in h70["avertissements"]])
chk("PBB-03 · C50/60 (la borne des tableaux) : aucun avertissement de haute résistance, « atteinte » — inchangé",
    not any(a["code"] == "feu_haute_resistance" for a in h50["avertissements"]) and h50["feu"]["atteinte"] is True)
o70 = bib(element="poteau", feu="R90", b=350, mu_fi=0.7, classe="C70/85")
chk("PBB-03 · l'écran : la bande et la fiche de C70/85 le disent (avant : seulement la liste repliée « Non couvert ») ; aucune "
    "mention « dimension non donnée » parasite",
    "au-delà de C50/60" in graves(o70) and any("au-delà de C50/60" in a for a in o70["fiche"]["avertissements"])
    and not any(a["code"] == "feu_dimension" for a in h70["avertissements"]))
chk("PBB-03 · sans exigence au feu, C70/85 : aucun avertissement de haute résistance (la durabilité seule)",
    not any(a["code"] == "feu_haute_resistance" for a in BE.calculer({"element": "poteau", "classe": "C70/85"})["avertissements"]))

# ====================================================================================================== PBB-04
print("\n=== PBB-04 · bibliothèque : une dimension n'est plus arrondie, un Ø décimal est refusé ===")
q1995 = bib(element="poutre", feu="R90", b="199,5")
chk("PBB-04 · poutre R 90, b = 199,5 mm : avant 200/45 et 37 mm (b arrondi à 200), après 150/55, a_sd = 65 et 47 mm ; l'adresse garde 199,5",
    q1995["params"]["b"] == 199.5 and texte(q1995["bande"]).startswith("47 mm")
    and BE.calculer({"element": "poutre", "feu": {"r": "R90", "b": 199.5}})["feu"]["combinaison"] == "150/55", texte(q1995["bande"])[:80])
q1495 = bib(element="poutre", feu="R90", b="149,5")
chk("PBB-04 · poutre R 90, b = 149,5 mm : avant « atteinte » (150), après « durée non atteinte » (sous 150 mm)",
    "durée non atteinte" in graves(q1495) and "149,5" in graves(q1495), graves(q1495)[:200])
d795 = bib(element="dalle", feu="R60", h="79,5")
chk("PBB-04 · dalle REI 60, h = 79,5 mm : avant « atteinte » (80), après « durée non atteinte » (sous 80 mm)", "durée non atteinte" in graves(d795))
chk("PBB-04 · une dimension entière reste un entier dans l'adresse (b = 300, pas 300.0)", bib(element="poutre", b=300)["params"]["b"] == 300
    and isinstance(bib(element="poutre", b=300)["params"]["b"], int))
f245 = bib(element="poutre", phi="24,5")
chk("PBB-04 · Ø 24,5 à l'écran : avant arrondi en silence à 24 (c_min,b 0,5 mm trop bas), après refusé avec un message (« n'est pas un nombre "
    "entier »), le défaut repris", f245["params"]["phi"] == 20 and "n'est pas un nombre entier" in (f245["message"] or ""), f245["message"])
try:
    BE.calculer({"phi": 24.5})
    m245 = "accepté"
except ValueError as x:
    m245 = str(x)
# (la valeur suit l'audit du 23/12/2026, BETO-08 : Ø 24 sous un étrier Ø 8 demande (24 − 8) + 10 = 26 mm au nu de l'étrier ; avant : 24 + 10)
chk("PBB-04 · le MOTEUR : Ø 24,5 → avant arrondi à 24, après refusé « un nombre entier est attendu » ; Ø 24 sous un étrier Ø 8 → 26 mm",
    "nombre entier est attendu" in m245 and BE.calculer({"phi": 24})["c_nom"] == 26, m245)

# ====================================================================================================== PBB-05
print("\n=== PBB-05 · μ_fi au-delà de 0,7 : n'est plus ramené à 0,7, la durée est « non atteinte » ===")
u74 = bib(element="poteau", feu="R90", b=350, mu_fi=0.74, methode="formule")
chk("PBB-05 · poteau R 90, b = 350, formule, μ_fi = 0,74 : avant ramené à 0,7 (30 mm, « atteinte »), après μ_fi = 0,74 gardé et « durée non "
    "atteinte … μ_fi = 0,74 au-delà de 0,7 » dans la bande",
    u74["params"]["mu_fi"] == 0.74 and "durée non atteinte" in graves(u74) and "μ fi = 0,74 au-delà de 0,7" in graves(u74), graves(u74)[:200])
t74 = bib(element="poteau", feu="R90", b=350, mu_fi=0.74, methode="tableau")
t74u = bib(element="poteau", feu="R90", b=350, mu_fi=0.74, methode="tableau", expo_feu="un")
chk("PBB-05 · même poteau au tableau 5.2a, plusieurs côtés et un seul côté : avant 0,7 lu (« atteinte »), après « non atteinte »",
    "durée non atteinte" in graves(t74) and "durée non atteinte" in graves(t74u))
try:
    u90 = bib(element="poteau", feu="R90", b=350, mu_fi=0.9, methode="formule")
    e90 = "durée non atteinte" in graves(u90)
except Exception as x:  # noqa: BLE001 — une exception est un rouge
    e90 = f"exception {type(x).__name__}"
chk("PBB-05 · μ_fi = 0,9 : jamais d'exception (le repli levait StopIteration sans la borne), « non atteinte »", e90 is True, e90)
chk("PBB-05 · μ_fi = 0,45 au tableau : la colonne du dessus (0,5) reste lue et dite — inchangé",
    bib(element="poteau", feu="R90", b=350, mu_fi=0.45, methode="tableau")["params"]["mu_fi"] == 0.5)

# ====================================================================================================== PBB-10
print("\n=== PBB-10 · dates absurdes : refusées en français, l'écran ne plante plus ===")
e0 = req(module="age", action="nouveau")["etat"]
d999 = req(module="age", action="modifier", etat=copy.deepcopy(e0), chemin=["date"], valeur="02/11/0999")
chk("PBB-10 · date 02/11/0999 : avant ok = False, « ValueError : Invalid isoformat string: '999-11-13T06:00' » ; après refusée en français "
    "(« l'année doit être comprise entre 1900 et 2200 »), le coulage intact",
    d999["ok"] and "entre 1900 et 2200" in (d999.get("message") or "") and d999["etat"] == e0, d999.get("message") or d999.get("erreur"))
em = req(module="age", action="modifier", etat=copy.deepcopy(e0), chemin=["temperature", "mode"], valeur="meteo")["etat"]
d9999 = req(module="age", action="modifier", etat=copy.deepcopy(em), chemin=["date"], valeur="31/12/9999")
chk("PBB-10 · mode météo, date 31/12/9999 : avant « OverflowError : date value out of range », après refusée en français",
    d9999["ok"] and "entre 1900 et 2200" in (d9999.get("message") or ""), d9999.get("message") or d9999.get("erreur"))
c10 = EN.nouvel_element()
c10["temperature"].update(mode="releve", releve="2026-11-02;10\n2026-11-03;10")
for date_, att in (("1900-01-01", "46326 jours après"), ("2025-10-01", None)):
    try:
        EN.normaliser(dict(c10, date=date_))
        m10 = None
    except ValueError as x:
        m10 = str(x)
    if att:
        chk(f"PBB-10 · bétonnage le {date_}, relevé de 2026 : avant 46 326 jours « sans donnée » calculés, après refusé (« {att} … au plus 400 »)",
            m10 is not None and att in m10 and "au plus 400" in m10, m10)
    else:
        chk(f"PBB-10 · bétonnage le {date_}, relevé de 2026 (397 jours plus tard) : toujours accepté (relevé tardif, avertissement grave)",
            m10 is None, m10)
try:
    RL.lire("0999-11-02;10")
    m999 = "accepté"
except ValueError as x:
    m999 = str(x)
chk("PBB-10 · une ligne du relevé datée de l'an 999 : avant acceptée, après refusée (« hors des années 1900 à 2200 »)", "1900 à 2200" in m999, m999)

# ====================================================================================================== PBB-11
print("\n=== PBB-11 · l'échéance « J + x,x » au dixième SUPÉRIEUR, comme son instant à l'heure supérieure ===")
n11 = req(module="age", action="nouveau")
t11 = M.calculer(EN.nouvel_element())["objectifs"][0]["t"]
v11 = re.search(r'<div class="verdict age-v"[^>]*>.*?</div></div>', n11["resultat"], re.S).group(0)
courbe11 = html.unescape(next(v["svg"] for v in n11["vues"] if v["cle"] == "courbe"))
chk(f"PBB-11 · coulage d'ouverture, t = {t11:.4f} j : avant « J + 10,7 » (41 min plus tôt que le calcul), après « J + 10,8 » au verdict, "
    "au résumé et sur la courbe",
    abs(t11 - 10.7286) < 1e-4 and "J+10,8" in collé(v11) and n11["resume"]["gouvernant"].endswith("J + 10,8") and "J+10,8" in courbe11
    and "J+10,7" not in courbe11, (collé(v11)[:60], n11["resume"]["gouvernant"]))
chk("PBB-11 · la règle (dessin_age.haut) : 10,7286 → 10,8 ; 10,7 pile reste 10,7 ; 0,3372 → 0,4",
    DA.haut(10.7286) == 10.8 and DA.haut(10.7) == 10.7 and DA.haut(0.3372) == 0.4 and A._haut is DA.haut)

# ====================================================================================================== PBB-13
print("\n=== PBB-13 · le menu « Exposition » ne colle plus le libellé belge à la classe ===")
o13 = bib(element="poutre")
opts13 = re.findall(r'<option value="(X[^"]*)"[^>]*>([^<]*)</option>', saisie(o13))
chk("PBB-13 · options : avant « XD2 · ES1, ES3 », « XS3 · EE4, ES4 »… ; après la classe EN 206 seule (« XD2 », « XS3 »), aucune « · E »",
    len(opts13) == 11 and all(t == k for k, t in opts13), opts13)
o13b = bib(element="poutre", exposition="XD2")
chk("PBB-13 · le libellé belge passe dans l'aide, au niveau de la COLONNE du tableau 4.4N : « colonne XD2/XS2 … ES1, ES3 »",
    "colonne XD2/XS2 du tableau 4.4N" in html.unescape(saisie(o13b)) and "ES1, ES3" in html.unescape(saisie(o13b)))

# ====================================================================================================== PBB-14
print("\n=== PBB-14 · l'ancien dessin d'enrobage : c_min nommé juste, aucun étrier pour une dalle ===")
r14 = ME.calculer({"type": "Poutre", "diam_barre": 20, "diam_etrier": 8, "classe_expo": "XC1", "classe_struct": "S2", "feu": True,
                   "r": "R120", "b_min": 200})
s14 = collé(DE.coupe("d", r14))
chk("PBB-14 · poutre R 120, b = 200, XC1/S2, Ø 20, étrier 8 (le feu gouverne, c_nom = 57) : avant « c min = 47 » (la décomposition dit "
    "c_min = 20), après « c feu,min = 47 »",
    r14["gouvernant"] == "feu" and "cfeu,min=47" in s14 and "cmin=47" not in s14, s14[:200])
r14b = ME.calculer({"type": "Poutre", "classe_expo": "XC4", "classe_struct": "S4"})
chk("PBB-14 · poutre XC4/S4 sans feu (la durabilité gouverne) : « c min = 30 », la valeur de la décomposition — inchangé",
    "cmin=30" in collé(DE.coupe("d", r14b)) and r14b["durabilite"]["c_min"] == 30)
r14d = ME.calculer({"type": "Dalle", "diam_barre": 12, "diam_etrier": 8, "classe_expo": "XC1", "classe_struct": "S4", "feu": True, "r": "R90"})
s14d = DE.coupe("d", r14d)
chk("PBB-14 · dalle R 90, Ø 12, étrier 8 : avant « a = c_nom + Ø_e + Ø/2 = 34 + 8 + 6 = 48 » et une « barre extérieure Ø8 », après "
    "« a = c_nom + Ø/2 = 34 + 6 = 40 », aucune barre extérieure (le calcul n'en retire aucune)",
    "a=cnom+Ø/2=34+6=40" in collé(s14d) and "barre extérieure" not in s14d and r14d["feu"]["c_min"] == 24.0, collé(s14d)[:200])

# ====================================================================================================== PBB-16
print("\n=== PBB-16 · messages et nombres à la française ===")


def refus(f):
    try:
        f()
        return "accepté"
    except ValueError as x:
        return str(x)


chk("PBB-16 · « Rapport r » 0,1 : avant « 0.1 est sous le minimum 0.15 », après « 0,1 est sous le minimum 0,15 »",
    refus(lambda: EN.normaliser({"durcissement": {"r": 0.1}})) == "durcissement/r : 0,1 est sous le minimum 0,15")
chk("PBB-16 · une classe hors liste : avant « 'C55/67' n'est pas un choix », après « « C55/67 » n'est pas un choix »",
    refus(lambda: EN.normaliser({"beton": "C55/67"})).startswith("beton : « C55/67 » n'est pas un choix"))
chk("PBB-16 · l'heure 7,5 : avant « reçu 7.5 », après « reçu 7,5 »", refus(lambda: EN.normaliser({"heure": 7.5})).endswith("(reçu 7,5)"))
chk("PBB-16 · ancien module, XF1 : avant « 'XF1' n'est pas proposé par l'écran », après « « XF1 » n'est pas proposé » (aucun écran nommé)",
    refus(lambda: EE.normaliser({"classe_expo": "XF1"})).startswith("classe_expo : « XF1 » n'est pas proposé (")
    and "par l'écran" not in refus(lambda: EE.normaliser({"classe_expo": "XF1"})))
regle_s = next(t["regle"] for t in BE.calculer({"exposition": "XC4", "classe": "C40/50"})["termes"] if t["cle"] == "S")
chk("PBB-16 · règle S de XC4 C40/50 : avant « (-1) » (tiret), après « (−1) » (le signe moins)", "(−1)" in regle_s and "(-1)" not in regle_s, regle_s)
c16 = EN.nouvel_element()
c16["objectifs"][0]["age"] = 7.0
c16["essai"].update(actif=True, age=7.0, mpa=20.0)
r16 = req(module="age", action="calculer", etat={"version": 2, "coulages": [EN.normaliser(c16)], "actif": 0})
chk("PBB-16 · objectif et essai à J + 7 (saisis) : avant « Décoffrage à J + 7,0 » au résumé et « Essai à J + 7,0 », après « J + 7 » partout",
    r16["resume"]["gouvernant"].endswith("Décoffrage à J + 7") and "Essai à J + 7" in texte(r16["resultat"]).replace(" ", " ")
    and "J + 7,0" not in texte(r16["resultat"]).replace(" ", " "), (r16["resume"]["gouvernant"], ))
v16 = re.search(r'<div class="verdict age-v"[^>]*>.*?</div></div>', req(module="age", action="nouveau")["resultat"], re.S).group(0)
chk("PBB-16 · verdict non daté : avant « J + 10,7 j » (l'unité redite après « J + »), après « J + 10,8 » sans « j »",
    "J+10,8Décoffrage" in collé(v16), collé(v16)[:40])
c16g = EN.nouvel_element()
c16g["temperature"]["T"] = -15.0
c16g["objectifs"][0]["age"] = 3.0
r16g = req(module="age", action="calculer", etat={"version": 2, "coulages": [EN.normaliser(c16g)], "actif": 0})
v16g = re.search(r'<div class="verdict"[^>]*>.*?</div></div>', r16g["resultat"], re.S).group(0)
o16g = M.calculer(EN.normaliser(c16g))["objectifs"][0]
# (25/12/2026 — le contrôle SUIT : le verdict est un MOT, « Non conforme », en rouge — plus de pastille « η … » ; le taux démesuré reste écrit
#  « > 999 % » sur la ligne de l'objectif, et « ∞ » au survol du mot. L'intention tient : jamais le « — » neutre à côté d'un état non conforme.)
chk("PBB-16 · −15 °C, décoffrage à J + 3 : f(t_p) = 0, taux None au moteur ; le verdict — avant « η — », neutre — dit « Non conforme », en rouge ; la ligne de l'objectif écrit « > 999 % »",
    o16g["f_prevu"] == 0 and o16g["taux"] is None and collé(v16g).startswith("Nonconforme") and '<span class="vd r" title="∞\u00a0%">' in v16g and "—" not in collé(v16g)[:14]
    and "&gt;\u00a0999\u00a0%" in r16g["resultat"] and r16g["resume"]["taux"] is None, collé(v16g)[:60])

# ====================================================================================================== PBB-17
print("\n=== PBB-17 · le relevé lit le vrai signe moins « − » que le site écrit ===")


def temps(t):
    """Les températures lues, ou le refus (un texte) : un refus est un rouge NOMMÉ, jamais un plantage du test."""
    try:
        return RL.lire(t)["temps"]
    except ValueError as x:
        return str(x)


chk("PBB-17 · RL.lire(« −2,0 ») : avant refusé (« température illisible « −2 » »), après [−2,0]", temps("−2,0") == [-2.0], temps("−2,0"))
chk("PBB-17 · « 2026-11-02;−1,5;mesuré » et « –2 » (tiret demi-cadratin) : avant refusés, après [−1,5] et [−2]",
    temps("2026-11-02;−1,5;mesuré") == [-1.5] and temps("–2") == [-2.0], (temps("2026-11-02;−1,5;mesuré"), temps("–2")))
chk("PBB-17 · « – » seul reste un jour sans donnée : « — / – » → deux jours vides",
    not isinstance(temps("—\n–"), str) and memes(temps("—\n–"), [NAN, NAN]), temps("—\n–"))

# ====================================================================================================== PBB-18
print("\n=== PBB-18 · ancien module, fenêtre « feu » : pas de taux pour la distance à l'axe a ===")
r18 = ME.calculer({"type": "Poutre", "classe_expo": "XC4", "classe_struct": "S4", "feu": True, "r": "R90", "b_min": 200})
l18 = {li["nom"]: li["taux"] for li in WE._lignes_feu(r18)}
chk("PBB-18 · poutre XC4/S4, R 90, b = 200 (c_nom = 40, a = 45) : avant « 113 % » sur la ligne a, après aucun taux (« — ») ; "
    "c_feu,min et c_nom,feu gardent leur part (68 %, 93 %)",
    r18["c_nom"] == 40 and l18["a"] is None and l18["c<sub>feu,min</sub>"] == 68 and l18["c<sub>nom,feu</sub>"] == 93, l18)

# ====================================================================================================== PBB-19
print("\n=== PBB-19 · le menu « Durée » écrit le critère du tableau de l'élément ===")


def durees(o):
    return dict(re.findall(r'<option value="(R\d+)"[^>]*>([^<]*)</option>', saisie(o)))


chk("PBB-19 · dalle : avant « R 60 » au menu (« REI 60 » au résultat), après « REI 60 »", durees(bib(element="dalle", feu="R60"))["R60"] == "REI 60")
chk("PBB-19 · voile non porteur : « EI 60 » ; voile porteur : « REI 60 » ; poutre et poteau : « R 60 »",
    durees(bib(element="voile", feu="R60", porteur="0"))["R60"] == "EI 60" and durees(bib(element="voile", feu="R60"))["R60"] == "REI 60"
    and durees(bib(element="poutre"))["R60"] == "R 60" and durees(bib(element="poteau"))["R60"] == "R 60")

# ====================================================================================================== PBB-20
print("\n=== PBB-20 · ENROBAGE_MOTEUR.md : le défaut D3 chiffré une seule fois ===")
doc = open(os.path.join(RACINE, "docs", "beton", "ENROBAGE_MOTEUR.md"), encoding="utf-8").read()
FORMULE_D3 = "XC1 : 10 mm au lieu de 15 mm (S4, tableau 4.4N ; 20 mm dans la table de l'écran, D4)"
lignes_doc = doc.splitlines()
i_d3 = next(i for i, x in enumerate(lignes_doc) if x.startswith("> - **D3"))
entete_d3 = " ".join(lignes_doc[i_d3:i_d3 + 3])                      # la puce de l'en-tête (trois lignes au plus)
table_d3 = next(x for x in lignes_doc if x.startswith("| **D3** |"))   # la ligne du tableau du § 6
chk("PBB-20 · D3 : avant « 10 mm au lieu de 15 » (en-tête) et « au lieu de 20 » (§ 6), après une seule formulation, « 10 mm au lieu de 15 mm "
    "(S4, tableau 4.4N ; 20 mm dans la table de l'écran, D4) », aux deux endroits",
    FORMULE_D3 in entete_d3 and FORMULE_D3 in table_d3 and "au lieu de 20)" not in table_d3, (entete_d3[-160:], table_d3[-160:]))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
