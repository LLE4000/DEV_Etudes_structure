# -*- coding: utf-8 -*-
"""Cornières d'appui — les corrections de l'AUDIT du 28/11/2026, une section par constat, chaque contrôle sur un cas
chiffré avec l'ANCIEN résultat (avant la correction) et le NOUVEAU écrits dans son intitulé. Chaque contrôle rougit
quand on retire sa correction (essai fait à la main sur une copie du fichier, consigné dans
docs/acier/CORNIERE_MOTEUR.md § 15).

Les défauts non conservatifs d'abord (F7 et COR-E01 : le talon hors de la poutre en A ; COR-E02 : la cornière longue ;
F3 : l'entraxe minimal p₂), puis les autres (COR-E04 à COR-E16, F8, F9).

    /usr/bin/python3.12 tests/test_audit_corniere.py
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

from acier.corniere import entree as EN  # noqa: E402
from acier.corniere import methode as ME  # noqa: E402
from acier.corniere import moteur as MO  # noqa: E402
from acier.corniere import schemas as SC  # noqa: E402
from api_web import corniere as K  # noqa: E402
from api_web import routeur as R  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def req(**k):
    return json.loads(R.traiter(json.dumps(dict(module="corniere", **k))))


def refus(c):
    """Le message du refus du moteur pour la cornière ``c`` ; None si elle est admise."""
    try:
        MO.normaliser(c)
    except ValueError as e:
        return str(e)
    return None


def codes(res):
    return [a["code"] for a in res["avertissements"]]


def av(res, code):
    return next((a for a in res["avertissements"] if a["code"] == code), None)


def V(res, cle):
    return next(v for v in res["verifications"] if v["cle"] == cle)


def etat_avec(**champs):
    e = K.nouvel_etat()
    e["cornieres"][0].update(champs)
    return K.normaliser(e)


C0 = MO.nouvelle_corniere()
R0 = MO.verifier(C0)

# ====================================================================== F7 — A sur poutre : le talon hors de la poutre
print("\n=== F7 — configuration A sur poutre : le talon (pivot) hors de la poutre ===")
c_f7 = dict(C0, support="poutre", support_haut=150.0, support_bas=-40.0)
m_f7 = refus(c_f7)
chk("F7 · poutre 150 au-dessus, −40 au-dessous (le talon pend 40 mm sous la poutre) — avant : admis, « ok » 84,16 %, N_ELS = 13,22 kN ; "
    "après : REFUSÉ, « le talon de la cornière ne porte pas sur la poutre … 40 mm »",
    m_f7 is not None and "talon" in m_f7 and "40 mm" in m_f7 and "contact" in m_f7, m_f7)
chk("F7 · la borne : au-dessous = 0 (la poutre arrive au dessous de la cornière) reste admise — avant comme après 84,16 %",
    refus(dict(c_f7, support_bas=0.0)) is None and abs(MO.verifier(dict(c_f7, support_bas=0.0))["taux_max"] - R0["taux_max"]) < 1e-12)
chk("F7 · en B, le cas symétrique reste refusé comme avant (« il n'y a pas de contact », support_bas = 100)",
    "contact" in (refus(dict(C0, configuration="B", support="poutre", support_bas=100.0)) or ""))

# ====================================================================== COR-E01 — même défaut, cas de l'auditeur 200 / −50
print("\n=== COR-E01 — A sur poutre, 200 au-dessus et −50 au-dessous ; messages chiffrés ===")
c_e01 = dict(C0, support="poutre", support_haut=200.0, support_bas=-50.0)
m_e01 = refus(c_e01)
chk("COR-E01 · poutre 200 / −50 — avant : admis, « ok » 84,16 %, bords {haut 110, bas 30}, la compression du mur posée contre le vide ; "
    "après : REFUSÉ (« talon … 50 mm »)", m_e01 is not None and "talon" in m_e01 and "50 mm" in m_e01, m_e01)
m_bas = refus(dict(C0, support="poutre", support_haut=200.0, support_bas=-72.0))
chk("COR-E01 · « l'ancrage sort de la poutre par le bas » (−72) — avant : sans chiffre ; après : « Y − dy − d0/2 = 71 mm < 72 mm »",
    m_bas is not None and "par le bas" in m_bas and "71 mm < 72 mm" in m_bas, m_bas)
m_haut = refus(dict(C0, configuration="B", support="poutre", support_haut=-72.0, support_bas=150.0))
chk("COR-E01 · B, « l'ancrage sort de la poutre par le haut » (−72) — avant : sans chiffre ; après : « Y − dy − d0/2 = 71 mm < 72 mm »",
    m_haut is not None and "par le haut" in m_haut and "71 mm < 72 mm" in m_haut, m_haut)
e_pa = etat_avec(support="poutre", support_haut=200.0, support_bas=150.0)
out = req(action="modifier", etat=copy.deepcopy(e_pa), chemin=["support_bas"], valeur="-50")
chk("COR-E01 · à l'écran, saisir −50 au-dessous en A — avant : message None, la valeur gardée, « 84,2 % » ; après : un message (« talon »), "
    "la cornière intacte ; le champ porte data-min=\"0\" et son aide parle du talon",
    out["ok"] and "talon" in (out["message"] or "") and out["etat"] == e_pa
    and re.search(r'data-chemin="support_bas"[^>]*data-min="0"', K.formulaire(e_pa)) is not None and "le talon de la cornière doit y porter" in K.formulaire(e_pa),
    out.get("message"))

# ====================================================================== COR-E02 — la cornière longue (tranche courte dépassée)
print("\n=== COR-E02 — cornière longue ou ancrages espacés : l'avertissement rouge ===")
r_long = MO.verifier(dict(C0, L=3000.0, n=1))
a_long = av(r_long, "tranche_longue")
chk("COR-E02 · L = 3000, un ancrage — avant : 8,42 % « ok », les avertissements de la cornière neuve, rien sur la longueur ; après : le même "
    "taux (8,42 %) et l'avertissement ROUGE « tranche_longue » en tête (3000 mm repris par l'ancrage > ≈ 282 mm de diffusion)",
    a_long is not None and a_long["niveau"] == MO.ROUGE and codes(r_long)[0] == "tranche_longue" and "3000 mm" in a_long["message"]
    and "282 mm" in a_long["message"] and abs(100 * r_long["taux_max"] - 8.416) < 0.01, (codes(r_long), a_long))
r_long3 = MO.verifier(dict(C0, L=3000.0, n=3, R=350.0))
chk("COR-E02 · L = 3000, 3 ancrages, R = 350 kN (l'usage que suggérait l'aide de L) — avant : 84,2 % « ok » sans rien ; après : rouge "
    "(1000 mm par ancrage)", av(r_long3, "tranche_longue") is not None and "1000 mm" in av(r_long3, "tranche_longue")["message"], codes(r_long3))
chk("COR-E02 · la cornière neuve (100 mm par ancrage < 282 mm) — avant comme après : pas d'avertissement de longueur",
    "tranche_longue" not in codes(R0), codes(R0))
r_ecr = K.resultat(etat_avec(L=3000.0, n=1))["resultat"]
chk("COR-E02 · l'écran le titre (« Cornière longue ou ancrages espacés »), en grave", "Cornière longue ou ancrages espacés" in r_ecr, None)

# ====================================================================== F3 — l'entraxe minimal p₂ = 2,4·d0
print("\n=== F3 — entraxe minimal : p₂ = 2,4·d0 (la file est perpendiculaire à V) ===")
m_s40 = refus(dict(C0, entraxe=40.0))
chk("F3 · entraxe 40 mm avec d0 = 18 — avant : admis (40 ≥ 2,2·d0 = 39,6) ; après : REFUSÉ, « 40 mm < 2,4·d0 = 43,2 mm … p₂ »",
    m_s40 is not None and "2,4·d0 = 43,2 mm" in m_s40 and "p₂" in m_s40, m_s40)
chk("F3 · entraxe 43,2 mm (= 2,4·d0) — admis avant comme après", refus(dict(C0, entraxe=43.2)) is None)
chk("F3 · l'aide de l'entraxe lit la constante du moteur (« s ≥ 2,4·d0 ») — avant : « 2,2·d0 » recopié en dur",
    "s ≥ 2,4·d0" in K.formulaire(K.nouvel_etat()) and "2,2·d0" not in K.formulaire(K.nouvel_etat()), None)
chk("F3 · les références de la note : « s ≥ 2,4·d0 » — avant « s ≥ 2,2·d0 »", any("s ≥ 2,4·d0" in x for x in ME.REFERENCES), ME.REFERENCES)

# ====================================================================== COR-E04 — l'aide de dy selon le mode
print("\n=== COR-E04 — l'aide de dy : la traction historique ne lit pas dy ===")
f_hist = K.formulaire(K.nouvel_etat())
f_eq = K.formulaire(etat_avec(mode="equilibre"))
chk("COR-E04 · historique (le défaut ; N_ELS = 13,22 kN pour dy = 0, 5 et 20) — avant : « l'ancrage bas la traction » ; après : « la "
    "traction … ne lit pas dy »", "ne lit pas dy" in f_hist and "et l&#x27;ancrage bas la traction" not in f_hist, None)
chk("COR-E04 · équilibre — « l'ancrage bas la traction » reste (vrai : N_ELS 11,30 kN à dy = 5, ancrage à Y − 5)",
    "et l&#x27;ancrage bas la traction" in f_eq and "ne lit pas dy" not in f_eq, None)

# ====================================================================== COR-E05 — l'ancrage près du bout libre (A)
print("\n=== COR-E05 — en A, la distance de l'ancrage au bout libre sous 1,2·d0 ===")
r_y100 = MO.verifier(dict(C0, Y=100.0, dy=0.0))
a_bl = av(r_y100, "bord_libre")
chk("COR-E05 · Y = 100, dy = 0 (20 mm au bout libre < 1,2·d0 = 21,6) — avant : « ok » 87,16 % sans avertissement ; après : le même taux "
    "et l'avertissement « bord_libre » (attention) chiffré", a_bl is not None and a_bl["niveau"] == MO.ATTENTION and "20,0 mm < 1,2·d0 = 21,6 mm" in a_bl["message"]
    and abs(100 * r_y100["taux_max"] - 87.16) < 0.01, (codes(r_y100), a_bl))
chk("COR-E05 · Y = 96, dy = 5 (19 mm) — avant : rien ; après : averti", "bord_libre" in codes(MO.verifier(dict(C0, Y=96.0, dy=5.0))))
chk("COR-E05 · la cornière neuve (120 − 90 = 30 mm ≥ 21,6) et la configuration B (l'effort va vers l'angle) — pas d'avertissement",
    "bord_libre" not in codes(R0) and "bord_libre" not in codes(MO.verifier(dict(C0, configuration="B", Y=100.0, dy=0.0))))

# ====================================================================== COR-E06 — la rondelle contre l'aile
print("\n=== COR-E06 — la rondelle déborde du bout de l'aile ou monte sur le congé ===")
r_r95 = MO.verifier(dict(C0, Y=95.0, rondelles=2))
a_r95 = av(r_r95, "rondelle_aile")
chk("COR-E06 · Y = 95, rondelle large Ø50 — avant : rien ; après : « rondelle_aile » (95 + 5 + 25 = 125 mm > 120 mm)",
    a_r95 is not None and "125,0 mm > 120,0 mm" in a_r95["message"] and "large ISO 7093-1 Ø50" in a_r95["message"], a_r95)
a_r47 = av(MO.verifier(dict(C0, Y=47.0, rondelles=2)), "rondelle_aile")
chk("COR-E06 · Y = 47, rondelle large — avant : rien ; après : averti (47 − 5 − 25 = 17 mm < e + r = 28 mm, sur le congé)",
    a_r47 is not None and "17,0 mm < e + r = 28,0 mm" in a_r47["message"], a_r47)
a_r47n = av(MO.verifier(dict(C0, Y=47.0, rondelles=1)), "rondelle_aile")
chk("COR-E06 · Y = 47, rondelle ISO 7089 Ø30 — avant : rien ; après : averti (27 mm < 28 mm)", a_r47n is not None and "27,0 mm" in a_r47n["message"], a_r47n)
chk("COR-E06 · la cornière neuve (65 ≥ 28 et 105 ≤ 120) et B — pas d'avertissement de rondelle",
    "rondelle_aile" not in codes(R0) and "rondelle_aile" not in codes(MO.verifier(dict(C0, configuration="B"))))

# ====================================================================== COR-E07 — équilibre A, y_c > e : sous le pivot
print("\n=== COR-E07 — équilibre A avec y_c = 40 : le moment sous le pivot ===")
r_yc = MO.verifier(dict(C0, mode="equilibre", yc=40.0))
s3 = V(r_yc, "S3")
# la statique sous le pivot, à la main (X′ = 85, la charge loin) : M = R·(X′ − e/2), N = R, V = 0 sur L = 300, t = 15
sig3 = 35.0 * (85.0 - 7.5) * 1e3 / (300.0 * 15.0 ** 2 / 6.0) + 35.0 * 1e3 / (300.0 * 15.0)
chk("COR-E07 · y_c = 40, S3 (s = 28, SOUS le pivot) — avant : 136,18 % (M = 3,526 kN·m, V = 67,81 kN) ; après : 105,16 % (M = 2,7125 kN·m, "
    "N = 35, V = 0 : σ = 241,11 + 7,78 = 248,89 N/mm²)",
    abs(s3["M"] - 2.7125) < 1e-9 and s3["V"] == 0.0 and s3["N"] == 35.0 and abs(s3["taux"] - sig3 / s3["sigma_adm"]) < 1e-9
    and abs(100 * s3["taux"] - 105.16) < 0.01, (s3["M"], s3["V"], s3["taux"]))
mv = V(r_yc, "max_v")
chk("COR-E07 · y_c = 40, maximum de l'aile verticale — avant : 138,46 % à s = 26,2 ; après : ≈ 105,7 % juste au pivot (s = 40, V = H)",
    abs(mv["s"] - 40.0) < 1e-6 and 105.5 < 100 * mv["taux"] < 105.9, (mv["s"], mv["taux"]))
bloc = next(b for b in r_yc["calcul"] if b["cle"] == "S3")
fm = next(f for f in bloc["formules"] if f["symbole"] == "M(s)")
t_ = {x["symbole"]: x["valeur"] for x in fm["termes"]}
chk("COR-E07 · la formule de S3 est « M_sous_pivot_A » R·(X′ − e/2)/1000 et se recalcule à partir de ses termes (avant : M_eq_A, H·(Y′ − s)…)",
    fm["cle"] == "M_sous_pivot_A" and abs(t_["R"] * (t_["X′"] - t_["e"] / 2) / 1000 - fm["resultat"]) < 1e-12, fm)
chk("COR-E07 · y_c = 0 (le défaut de l'équilibre) inchangé : 76,24 % ; y_c = 7,5 (P1, ≤ e) inchangé : 80,96 %",
    abs(100 * MO.verifier(dict(C0, mode="equilibre"))["taux_max"] - 76.239) < 0.001
    and abs(100 * MO.verifier(dict(C0, mode="equilibre", yc=7.5))["taux_max"] - 80.957) < 0.001)

# ====================================================================== COR-E09 — la bande des vues
print("\n=== COR-E09 — la bande des efforts au-dessus des vues : M au millième ===")
e_l40 = etat_avec(profil="L 40x40x4", X=30.0, dx=2.0, Y=28.0, dy=1.0, d=6.0, R=1.0, n=1, L=100.0)
bande_l40 = K.resultat(e_l40)["vues"][0]["entete"]
bande_0 = K.resultat(K.nouvel_etat())["vues"][0]["entete"]
chk("COR-E09 · L 40×40×4, R = 1 kN (Mmax = 0,032 kN·m) — avant : « M max 0,0 kN·m » ; après : « 0,032 »",
    "<b>0,032</b><small>kN·m</small>" in bande_l40 and "<b>0,0</b><small>kN·m</small>" not in bande_l40, bande_l40[-300:])
chk("COR-E09 · la cornière neuve (Mmax = 2,975 kN·m) — avant : « 3,0 » ; après : « 2,975 » ; R et H aux décimales du champ de R (35,00 · 39,67 ; lot DH, étape 5)",
    "<b>2,975</b><small>kN·m</small>" in bande_0 and "<b>35,00</b><small>kN</small>" in bande_0 and "<b>39,67</b><small>kN</small>" in bande_0, bande_0[-300:])

# ====================================================================== COR-E10 — R_ELU < R
print("\n=== COR-E10 — R_ELU plus petite que R (ELS) ===")
r_relu = MO.verifier(dict(C0, R_ELU=20.0))
chk("COR-E10 · R_ELU = 20 < R = 35 (N_ELU = 7,56 kN < N_ELS = 13,22 kN) — avant : aucun avertissement ; après : « R_ELU_faible » (attention)",
    av(r_relu, "R_ELU_faible") is not None and av(r_relu, "R_ELU_faible")["niveau"] == MO.ATTENTION and "20,00 kN < R = 35,00 kN" in av(r_relu, "R_ELU_faible")["message"],
    codes(r_relu))
chk("COR-E10 · R_ELU = 0 averti aussi ; R_ELU vide (auto 52,5), R_ELU = 60 et l'ELU (R saisie à l'ELU) — rien",
    "R_ELU_faible" in codes(MO.verifier(dict(C0, R_ELU=0.0))) and "R_ELU_faible" not in codes(R0)
    and "R_ELU_faible" not in codes(MO.verifier(dict(C0, R_ELU=60.0))) and "R_ELU_faible" not in codes(MO.verifier(dict(C0, R_ELU=20.0, etat_limite="ELU"))))

# ====================================================================== COR-E11 — les textes de méthode
print("\n=== COR-E11 — textes de méthode : l'accord, les jeux nuls ===")
c_e11 = dict(C0, profil="L 40x40x4", X=30.0, dx=2.0, Y=28.0, dy=0.0, d=6.0, R=1.0, n=1, L=100.0)
r_e11 = MO.verifier(c_e11)
txt = " ".join(ME.resume(r_e11))
chk("COR-E11 · n = 1 — avant : « 1 ancrage qui se partagent R » ; après : « 1 ancrage qui reprend R et la traction H »",
    "1 ancrage qui reprend R" in txt and "1 ancrage qui se partagent" not in txt, txt[:200])
chk("COR-E11 · dy = 0 — avant : « ancrage à Y ± 0 » (note) ; après : « ancrage à Y » sans jeu écrit", "± 0" not in txt and "ancrage à Y —" in txt, txt)
hyp = next(h for h in r_e11["hypotheses"] if h.startswith("Jeux"))
chk("COR-E11 · l'hypothèse des jeux — avant : « ancrage à Y − 0, Y, Y + 0 » ; après : « ancrage à Y, sans jeu »",
    "Y − 0" not in hyp and "ancrage à Y, sans jeu" in hyp, hyp)
leg = SC.legende(r_e11, "moments")
chk("COR-E11 · la légende des moments (écran et note) — avant : « de l'ancrage Y ± 0 » ; après : « Y, sans jeu »", "± 0" not in leg and "Y, sans jeu" in leg, leg)

# ====================================================================== F8 — le résumé de méthode : la courbe de l'ancrage
print("\n=== F8 — le résumé de méthode dit la courbe par position de l'ancrage ===")
l3 = ME.resume(R0)[2]
chk("F8 · la cornière neuve (dy = 5) — avant : « une courbe par position de la charge et l'enveloppe » ; après : « de la charge (aile "
    "horizontale) et de l'ancrage (aile verticale) »", "de l'ancrage (aile verticale)" in l3 and len(ME.resume(R0)) <= ME.LIGNES_RESUME, l3)

# ====================================================================== COR-E12 — les fenêtres de calcul
print("\n=== COR-E12 — fenêtres de calcul : symbole répété, valeurs négatives ===")
vol_B = K.resultat(etat_avec(configuration="B"))["volets"]
vol_eq = K.resultat(etat_avec(mode="equilibre"))["volets"]
chk("COR-E12 · B, σ = |M|·10⁶/W + |N|·10³/A — avant : « |(-2,7125)| × 10⁶ / 11250 + |(-35)| » (11 fois) ; après : « |−2,7125| … |−35| »",
    "|(-" not in vol_B and "|(−" not in vol_B and "|−2,7125| × 10⁶ / 11\u202f250 + |−35| × 10³ / 4\u202f500" in vol_B, re.findall(r"\|−2,71[^<]{0,60}", vol_B)[:2])
FX = re.compile(r'<div class="fx"><span class="s">(.*?)</span> <span class="eg"><span class="eq">=</span> <span>(.*?)</span>', re.S)
doubles = [(s, x) for vol in (vol_B, vol_eq) for s, x in FX.findall(vol) if s == x]
chk("COR-E12 · aucune ligne « symbole = expression » où l'expression répète le symbole — avant : « Y′ − y_c = Y′ − y_c = 80 − 0 » (A "
    "équilibre, 8 fois) et « y_a − c = y_a − c » (B, 10 fois) ; après : « bras = Y′ − y_c = … »", not doubles and "<span class=\"s\">bras</span>" in vol_eq, doubles[:3])

# ====================================================================== COR-E13 — la copie d'un nom de 60 caractères
print("\n=== COR-E13 — copie d'un nom long, noms en double ===")
e13 = K.nouvel_etat()
e13["cornieres"][0]["nom"] = "N" * 60
K.gerer_elements(e13, "dupliquer")
K.gerer_elements(e13, "dupliquer", 0)
noms = [c["nom"] for c in e13["cornieres"]]
chk("COR-E13 · « N » × 60 copié deux fois — avant : trois cornières au même nom (le suffixe coupé par [:60]) ; après : trois noms "
    "distincts de 60 caractères au plus (« … (copie) », « … (copie 2) »)",
    len(set(noms)) == 3 and all(len(n) <= EN.NOM_MAX for n in noms) and noms[1].endswith("(copie 2)") and noms[2].endswith("(copie)"), noms)
e13b = K.nouvel_etat()
K.gerer_elements(e13b, "ajouter")
msg13 = K.modifier(e13b, ["nom"], "C1")
chk("COR-E13 · renommer C2 en « C1 » — avant : admis, deux « C1 » dans la note et le sommaire du PDF ; après : refusé, les noms restent C1, C2",
    msg13 is not None and "déjà pris" in msg13 and [c["nom"] for c in e13b["cornieres"]] == ["C1", "C2"], (msg13, [c["nom"] for c in e13b["cornieres"]]))
chk("COR-E13 · une copie ordinaire garde « C1 (copie) »", (lambda e: (K.gerer_elements(e, "dupliquer"), e["cornieres"][1]["nom"])[1])(K.nouvel_etat()) == "C1 (copie)")

# ====================================================================== COR-E14 — les messages de refus
print("\n=== COR-E14 — messages de refus : sans « ValueError : », f_y écrite exactement ===")
ch = req(action="choisir", etat=K.nouvel_etat(), role="corniere", nom="L 40×40×4")
chk("COR-E14 · choisir L 40×40×4 (la charge au-delà de l'aile) — avant : « ValueError : la charge tombe au-delà… » ; après : le message seul",
    ch["ok"] is False and ch["erreur"].startswith("la charge tombe au-delà de l'aile") and "ValueError" not in ch["erreur"], ch.get("erreur"))
m_fy = refus(dict(C0, fy=355.0000001))
chk("COR-E14 · f_y = 355,0000001 — avant : « f_y = 355 N/mm² : pas une nuance du site (…, 355, …) » ; après : « f_y = 355,0000001 N/mm² »",
    m_fy is not None and "f_y = 355,0000001 N/mm²" in m_fy, m_fy)
chk("COR-E14 · f_y = 300 : « f_y = 300 N/mm² » (un nombre rond reste rond)", "f_y = 300 N/mm²" in (refus(dict(C0, fy=300.0)) or ""))

# ====================================================================== COR-E15 et F9 — les défauts périmés de la documentation
print("\n=== COR-E15, F9 — la docstring et la documentation aux défauts d'aujourd'hui (± 10, ± 5 ; 84,2 %) ===")
dx0, dy0 = EN.CHAMPS["dx"][0], EN.CHAMPS["dy"][0]
ligne_doc = next(x for x in MO.__doc__.splitlines() if "nouvelle_corniere(" in x)
chk(f"COR-E15 · la docstring du moteur — avant : « 75 ± 20, 85 ± 10 » ; après : « 75 ± {dx0:g}, 85 ± {dy0:g} » (entree.CHAMPS)",
    f"75 ± {dx0:g}, 85 ± {dy0:g}" in ligne_doc, ligne_doc)
with open(os.path.join("docs", "acier", "CORNIERE_MOTEUR.md"), encoding="utf-8") as f:
    DOC = f.read()
with open(os.path.join("docs", "acier", "CORNIERE_DECISIONS.md"), encoding="utf-8") as f:
    DEC = f.read()
chk(f"COR-E15 · CORNIERE_MOTEUR § 2 — avant : « X = 75 ± 20, Y = 85 ± 10 » ; après : « X = 75 ± {dx0:g}, Y = 85 ± {dy0:g} »",
    f"X = 75 ± {dx0:g}, Y = 85 ± {dy0:g}" in DOC and "X = 75 ± 20, Y = 85 ± 10" not in DOC)
chk(f"COR-E15 · CORNIERE_MOTEUR § 11 — avant : « η = 95,8 % … charge à X + 20 » sans réserve ; après : le paragraphe daté (« avant la "
    f"révision § 9 ») et le taux d'aujourd'hui {100 * R0['taux_max']:.1f} % écrit", "avant la révision § 9" in DOC
    and f"{100 * R0['taux_max']:.1f}".replace(".", ",") + " %" in DOC)
chk("F9 · CORNIERE_DECISIONS § 2 et § 8 annotés « révisé § 9.4 : dx = 10, dy = 5 » (la décision ne se réécrit pas) ; § 1 : « 76,91 % en S3, "
    "77,94 % en taux maximal »", DEC.count("révisé § 9.4 : dx = 10, dy = 5") >= 3 and "76,91 % en S3, 77,94 % en taux maximal" in DEC)

# ====================================================================== COR-E16 — une saisie ne recalcule pas tout
print("\n=== COR-E16 — une saisie ne recalcule en entier que la cornière ouverte ===")
e16 = K.nouvel_etat()
for _ in range(4):
    K.gerer_elements(e16, "ajouter")
K.modifier(e16, ["R"], "50")
attendu = K.resume_note(e16, [MO.verifier(c) for c in e16["cornieres"]])
appels = []
vrai = MO.verifier
MO.verifier = lambda c: (appels.append(1), vrai(c))[1]
try:
    rep16 = K.resultat(copy.deepcopy(e16))
finally:
    MO.verifier = vrai
chk("COR-E16 · une note de 5 cornières — avant : MO.verifier appelé 5 fois par résultat (diagrammes, maillage, annexes de chacune) ; "
    "après : 1 fois (l'ouverte), les autres sans diagrammes ; le résumé de la note identique", len(appels) == 1 and rep16["resume"] == attendu,
    (len(appels), rep16["resume"], attendu))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
