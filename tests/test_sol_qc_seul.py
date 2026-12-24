# -*- coding: utf-8 -*-
"""Un essai SANS frottement (cône mécanique, qc seul) : sol/qc_seul.py — le tableau du laboratoire collé tel quel, le
découpage sur qc seul (couches naturelles, coupe à l'assise, affinage pour la fondation), le module M = a·qc, la part de
chaque couche dans le tassement.

Chaque section documente l'ANCIEN résultat (celui de l'écran, reproduit par sol/rigidite.py et sol/imports.py, qui ne
changent pas) et le NOUVEAU. Les essais sont synthétiques : les sondages réels du premier cas (02/12/2026) ne sont pas
dans le dépôt ; leurs mesures agrégées sont écrites dans docs/sol/RIGIDITE_SOL_MOTEUR.md § 9.

    python3 tests/test_sol_qc_seul.py
"""
import contextlib
import math
import os
import random
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from sol import base as SB  # noqa: E402
from sol import qc_seul as Q  # noqa: E402
from sol import rigidite as R  # noqa: E402
from sol import theorie as ST  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


@contextlib.contextmanager
def mute(module, nom, valeur):
    avant = getattr(module, nom)
    setattr(module, nom, valeur)
    try:
        yield
    finally:
        setattr(module, nom, avant)


PALIERS = ((3.8, 2.2), (7.2, 0.6), (7.8, 3.0), (15.0, 10.0), (18.5, 22.0))      # (profondeur de fin, qc) : la couche molle de 3,8 à 7,2 m


def essai(paliers=PALIERS, pas=0.2, z0=1.21, bruit=0.10, tete_nulle=True):
    """Un essai synthétique au pas de 20 cm : qc par paliers, ondulé de ±10 % (déterministe) ; la première mesure, au fond
    du préforage, vaut 0,01 MPa comme dans un vrai fichier."""
    pts, i, z = [], 0, z0
    if tete_nulle:
        pts.append((round(z, 2), 0.01, None))
        z += pas
    while z <= paliers[-1][0] + 1e-9:
        q = next(q for fin, q in paliers if z <= fin + 1e-9)
        pts.append((round(z, 2), round(q * (1.0 + bruit * math.sin(2.3 * i)), 3), None))
        i += 1
        z += pas
    return pts


def profil(couches, cle="M_bas"):
    """Les couches au format du moteur ; une couche sans mesure (en tête) prend le module de la première mesurée : elle est
    au-dessus de l'assise dans tous les cas d'ici."""
    d = next(c[cle] for c in couches if c.get(cle))
    return [{"h": c["z1"] - c["z0"], "gamma": 19.0, "M": c.get(cle) or d, "nom": "x"} for c in couches]


def k_de(couches, B, L, D, pos="centre", cle="M_bas"):
    return ST.tassement(profil(couches, cle), B, L, 100.0, D=D, position=pos, q_net=False)["k_MNm3"]


def fin_de(pts):
    """Le profil mesure par mesure (une couche par mesure) : la référence d'un découpage."""
    return Q.modules(Q.decouper(pts, h_min=0.0, contraste=1.0))


def poids_de(pts, B, L, D):
    """La diffusion des contraintes sous une fondation, comme le site la lit (api_web/sol._diffusion) : par position, les
    tranches du moteur (profondeur sous le TN, Δσ·dz) sur un profil de convention — la profondeur sans mesure, puis le reste."""
    cs = Q.cellules(pts)
    conv = ([{"h": cs[0][0], "gamma": 19.0, "M": None, "nom": "x"}] if cs[0][0] > 1e-9 else []) + [{"h": cs[-1][1] - cs[0][0], "gamma": 19.0, "M": 1.0, "nom": "x"}]
    return [[(t["z_sous_tn"], t["delta_sigma"] * t["dz"]) for t in ST.tassement(conv, B, L, 100.0, D=D, position=pos, q_net=False)["tranches"]]
            for pos in ST.POSITIONS]


def k_lignes(lignes, defaut, B, L, D, pos):
    """k du MOTEUR sur les lignes du tableau des couches (arrondies comme le site les écrit)."""
    return ST.tassement([{"h": x["h"], "gamma": 19.0, "M": x["M"] or defaut, "nom": "x"} for x in lignes], B, L, 100.0, D=D, position=pos,
                        q_net=False)["k_MNm3"]


def ecart_vrai(pts, lignes, B, L, D):
    """Le plus grand écart de k (signé), aux quatre positions, entre les lignes d'un tableau et le profil mesure par mesure —
    les deux calculés par le MOTEUR."""
    fin = fin_de(pts)
    d = next(c["M_bas"] for c in fin if c["M_bas"])
    return max((k_lignes(lignes, d, B, L, D, pos) / k_de(fin, B, L, D, pos) - 1 for pos in ST.POSITIONS), key=abs)


# ================================================================== 1. le piège d'avant, et ce qui le remplace
print("=== 1. Un essai sans frottement : UNE couche au qc moyen (avant) · des couches sur qc seul (maintenant)")
PTS = essai()
avant = R.decouper(PTS, 3.0)
chk(f"AVANT (le découpage de l'écran, inchangé) : une seule couche de {avant[0]['h']:.2f} m, qc moyen {avant[0]['qc']:.2f} MPa, sans Ic ni module",
    len(avant) == 1 and avant[0]["Ic"] is None and avant[0]["M_bas"] is None and avant[0]["qc"] > 8.0, avant)
cou = Q.modules(Q.decouper(PTS))
molle = [c for c in cou if c["qc"] and c["qc"] < 1.0]
chk(f"MAINTENANT : {len(cou)} couches ; la couche molle est retrouvée, de {molle[0]['z0']:.2f} à {molle[-1]['z1']:.2f} m (posée de 3,8 à 7,2 m), "
    f"qc {min(c['qc'] for c in molle):.2f} à {max(c['qc'] for c in molle):.2f} MPa",
    len(cou) >= 5 and molle and abs(molle[0]["z0"] - 3.8) <= 0.11 and abs(molle[-1]["z1"] - 7.2) <= 0.11
    and all(0.5 < c["qc"] < 0.7 for c in molle), [(round(c["z0"], 2), round(c["z1"], 2), c["qc"]) for c in cou])
chk("la mesure de tête (0,01 MPa, le fond du préforage) n'est pas une mesure : la profondeur jusqu'à la première vraie mesure est une "
    "couche SANS module", cou[0]["mesure"] is False and cou[0]["z0"] == 0.0 and abs(cou[0]["z1"] - 1.31) < 1e-9 and cou[0]["M_bas"] is None
    and cou[1]["mesure"] is True, cou[0])
B, L, D = 6.3, 17.5, 2.25
k_fin, k_cou = k_de(fin_de(PTS), B, L, D), k_de(cou, B, L, D)
M_piege = SB.suggest_M_from_qc(avant[0]["qc"], "Sable moyennement compact")
k_piege = ST.tassement([{"h": avant[0]["h"], "gamma": 19.0, "M": M_piege, "nom": "x"}], B, L, 100.0, D=D, q_net=False)["k_MNm3"]
chk(f"dalle {B} × {L} m à D = {D} m : k = {k_cou:.3f} MN/m³ sur les couches, {k_fin:.3f} mesure par mesure (écart {100 * (k_cou / k_fin - 1):+.1f} %)",
    abs(k_cou / k_fin - 1) < 0.03, (k_cou, k_fin))
chk(f"le piège, chiffré : la couche unique avec le module suggéré pour un sable moyennement compact ({M_piege} MPa) donnait k = {k_piege:.1f} MN/m³, "
    f"soit {k_piege / k_fin:.0f} fois trop", k_piege / k_fin > 10, (k_piege, k_fin))

# ================================================================== 2. les propriétés du découpage
print("\n=== 2. Le découpage : des couches jointives, d'au moins h_min, au qc HARMONIQUE")
random.seed(20261203)
ESSAIS = {"paliers": PTS, "sans tête nulle": essai(tete_nulle=False), "pas de 2 cm": essai(pas=0.02, z0=0.5),
          "rampe": [(round(0.5 + 0.2 * i, 2), round(1.0 * 1.035 ** i, 3), None) for i in range(80)]}
for n in range(6):
    z, pal = 1.0, []
    while z < 16.0:
        z += random.choice((0.4, 0.6, 1.0, 1.8, 3.0))
        pal.append((round(z, 2), random.choice((0.4, 0.8, 1.5, 3.0, 6.0, 12.0, 25.0))))
    ESSAIS[f"hasard {n}"] = essai(tuple(pal), bruit=0.15)


def fautes_du_decoupage():
    """Les propriétés des couches NATURELLES, rejouées sur tous les essais : [] si elles tiennent."""
    fautes = []
    for nom, pts in ESSAIS.items():
        cs = Q.decouper(pts)
        cel = Q.cellules(pts)
        if abs(cs[0]["z0"]) > 1e-12 or any(abs(a["z1"] - b["z0"]) > 1e-9 for a, b in zip(cs, cs[1:])) or abs(cs[-1]["z1"] - cel[-1][1]) > 1e-9:
            fautes.append((nom, "couches non jointives"))
        for c in cs:
            if not c["mesure"]:
                continue
            dedans = [(h, b, q) for h, b, q in cel if h >= c["z0"] - 1e-9 and b <= c["z1"] + 1e-9]
            harm = sum(b - h for h, b, _ in dedans) / sum((b - h) / q for h, b, q in dedans)
            if abs(c["qc"] - harm) > 1e-9 * harm or not c["qc_min"] - 1e-12 <= c["qc"] <= c["qc_max"] + 1e-12 or c["n_points"] != len(dedans):
                fautes.append((nom, "qc n'est pas la moyenne harmonique", c["qc"], harm))
            if c["h"] < Q.H_MIN - 1e-9:
                fautes.append((nom, "couche plus mince que h_min", c["h"]))
    return fautes


chk(f"{len(ESSAIS)} essais (paliers, rampe, pas de 2 cm, six au hasard) : les couches NATURELLES couvrent la profondeur sans trou ni recouvrement, "
    f"chacune fait au moins {Q.H_MIN:.2f} m, et son qc est la moyenne HARMONIQUE de ses mesures (recalculée ici)", not fautes_du_decoupage(),
    fautes_du_decoupage()[:3])
dense = Q.cellules(ESSAIS["pas de 2 cm"])
chk("un essai plus FIN que le moteur (pas de 2 cm, quand le moteur lit le sol tous les 5 cm) est d'abord ramené à des cellules de 10 cm, à leur "
    f"pointe harmonique : {len(ESSAIS['pas de 2 cm'])} mesures → {len(dense)} cellules ; un essai au pas de 20 cm garde une cellule par mesure",
    all(0.10 - 1e-9 <= b - h < 0.20 for h, b, _ in dense) and len(dense) < len(ESSAIS["pas de 2 cm"]) / 4
    and len(Q.cellules(PTS)) == len(PTS) - 1, (len(dense), [round(b - h, 3) for h, b, _ in dense[:4]]))

# ---- la fidélité : les couches rendent-elles le k du profil mesure par mesure ?
# une veine molle MINCE dans un sol homogène, juste sous une petite semelle : le cas qui fausse le plus un découpage
VEINES = {"une mesure à 0,3 MPa dans 2 MPa": {13: 0.3}, "deux mesures à 0,3": {13: 0.3, 14: 0.3}, "une mesure à 0,6": {13: 0.6},
          "une mesure à 0,1": {13: 0.1}, "deux veines à 1 m l'une de l'autre": {13: 0.3, 18: 0.3}}
VEINES = {n: [(round(0.5 + 0.2 * i, 2), v.get(i, 2.0), None) for i in range(60)] for n, v in VEINES.items()}
GEOS = ((6.3, 17.5, 2.25), (2.0, 2.0, 1.5), (1.0, 1.0, 1.5), (10.0, 20.0, 3.0), (0.8, 10.0, 2.0), (3.0, 3.0, 2.2), (0.5, 0.5, 2.48), (20.0, 30.0, 3.33))
# l'assise balayée tous les 10 cm de 1,5 à 4 m sous deux semelles : elle tombe partout dans les couches
BALAYAGE = tuple((b, l, round(1.5 + 0.1 * i, 2)) for (b, l) in ((1.0, 1.0), (0.8, 10.0)) for i in range(26))


def fidelite(essais, geos, affiner=True, couper=True):
    """[(écart vrai de k (moteur, lignes arrondies du tableau), écart calculé par Q.ecart_k, nombre de lignes, essai, fondation)]"""
    out = []
    for nom, pts in essais.items():
        for (b, l, d) in geos:
            po = poids_de(pts, b, l, d)
            lig = Q.lignes_tableau(Q.modules(Q.decouper(pts, coupes=(d,) if couper else (), poids=po if affiner else ())))
            out.append((ecart_vrai(pts, lig, b, l, d), Q.ecart_k(pts, [(x["h"], x["qc"]) for x in lig], po), len(lig), nom, (b, l, d)))
    return out


TOUS = dict(ESSAIS, **VEINES)
brut = fidelite(TOUS, GEOS + BALAYAGE, affiner=False)
pire_brut = max(brut, key=lambda e: abs(e[0]))
chk(f"SANS affinage (les couches naturelles, coupées à l'assise) : sur {len(brut)} cas (15 essais × 60 fondations, quatre positions), k s'écarte du "
    f"profil mesure par mesure de {100 * sorted(abs(e[0]) for e in brut)[len(brut) // 2]:.1f} % en médiane — mais jusqu'à {100 * pire_brut[0]:+.0f} % "
    f"({pire_brut[3]}, semelle {pire_brut[4][0]:g} × {pire_brut[4][1]:g} m à D = {pire_brut[4][2]:g} m) : une veine molle mince fond dans sa couche",
    pire_brut[0] > 1.0 and "mesure" in pire_brut[3], pire_brut)
fid = fidelite(TOUS, GEOS + BALAYAGE)
ab = sorted(abs(e[0]) for e in fid)
pire = max(fid, key=lambda e: abs(e[0]))
chk(f"AVEC l'affinage (les poids de la fondation) : k tient à {100 * Q.TOLERANCE:.0f} % du profil mesure par mesure sur les {len(fid)} cas — médiane "
    f"{100 * ab[len(ab) // 2]:.1f} %, maximum {100 * pire[0]:+.1f} % ({pire[3]}) —, mesuré par le MOTEUR sur les lignes arrondies du tableau",
    abs(pire[0]) <= Q.TOLERANCE + 0.005, pire)
nl = [e[2] for e in fid]
nat = [len(Q.lignes_tableau(Q.modules(Q.decouper(p)))) for p in TOUS.values()]
chk(f"… et le tableau reste court : {min(nl)} à {max(nl)} lignes ({sum(nl) / len(nl):.1f} en moyenne) pour {min(nat)} à {max(nat)} couches naturelles "
    f"({sum(nat) / len(nat):.1f}) ; une veine molle isolée demande 3 à 7 lignes, pas le profil mesure par mesure",
    max(nl) <= 20 and sum(nl) / len(nl) < sum(nat) / len(nat) + 3 and max(e[2] for e in fid if e[3] in VEINES) <= 8, (min(nl), max(nl)))
des = max(fid, key=lambda e: abs(abs(e[0]) - abs(e[1])))
chk(f"l'écart que Q.ecart_k CALCULE (sans relancer le moteur) est celui que le moteur MESURE : au plus {100 * abs(abs(des[0]) - abs(des[1])):.2f} point "
    "de différence sur ces cas", abs(abs(des[0]) - abs(des[1])) < 0.005, des)
chk("Q.ecart_k ne se prononce pas quand il ne peut pas : aucune tranche (fondation sous la fin de l'essai), une couche sans pointe sous la "
    "fondation, pas de mesure", Q.ecart_k(PTS, [(1.31, 0.0), (20.0, 2.0)], poids_de(PTS, 2.0, 2.0, 30.0)) is None
    and Q.ecart_k(PTS, [(3.0, 2.0), (20.0, 0.0)], poids_de(PTS, 2.0, 2.0, 2.0)) is None and Q.ecart_k([], [(3.0, 2.0)], [[(1.0, 1.0)]]) is None
    and Q.ecart_k(PTS, [], poids_de(PTS, 2.0, 2.0, 2.0)) is None)

# ---- la coupe imposée à l'assise
co = Q.decouper(PTS, coupes=(2.25,))
j = next(i for i, c in enumerate(co) if abs(c["z1"] - 2.25) < 1e-9)
cel = Q.cellules(PTS)
chk("une limite de couche est IMPOSÉE à l'assise (2,25 m, au milieu d'une couche naturelle) : la couche est scindée, chaque part garde la moyenne "
    "harmonique de SES mesures ; les autres limites ne bougent pas",
    abs(co[j + 1]["z0"] - 2.25) < 1e-9 and len(co) == len(Q.decouper(PTS)) + 1
    and {round(c["z1"], 6) for c in Q.decouper(PTS)} <= {round(c["z1"], 6) for c in co}
    and abs(co[j]["qc"] - (2.25 - 1.31) / sum((min(b, 2.25) - h) / q for h, b, q in cel if h < 2.25)) < 1e-9, [(c["z0"], c["z1"]) for c in co])
NAT = Q.decouper(PTS)
LIMITE = NAT[1]["z1"]                     # la première limite naturelle (3,71 m : le toit de la couche molle)
chk("hors des mesures (dans le préforage, sous la fin de l'essai), une profondeur imposée ne change rien ; sur une limite existante non plus",
    Q.decouper(PTS, coupes=(0.5,)) == NAT and Q.decouper(PTS, coupes=(40.0,)) == NAT and Q.decouper(PTS, coupes=(LIMITE,)) == NAT)
pres = Q.decouper(PTS, coupes=(LIMITE - 0.02,))
chk(f"à moins d'une demi-tranche du moteur (2,5 cm) d'une limite de mesure — l'assise à {LIMITE - 0.02:.2f} m, la limite à {LIMITE:.2f} —, c'est cette "
    "limite qui VIENT sur l'assise : pas de copeau de 2 cm, que le moteur ne verrait pas mais qu'une moyenne par épaisseur compterait",
    len(pres) == len(NAT) and any(abs(c["z1"] - (LIMITE - 0.02)) < 1e-9 for c in pres) and all(c["h"] > 0.03 for c in pres)
    and not any(abs(c["z1"] - LIMITE) < 1e-9 for c in pres), [(c["z0"], c["z1"]) for c in pres])
sans_coupe = max(fidelite({"hasard 0": ESSAIS["hasard 0"]}, ((1.0, 1.0, 1.5),), affiner=False, couper=False), key=lambda e: abs(e[0]))
avec_coupe = max(fidelite({"hasard 0": ESSAIS["hasard 0"]}, ((1.0, 1.0, 1.5),), affiner=False), key=lambda e: abs(e[0]))
chk(f"ce que la coupe à l'assise corrige à elle seule : semelle de 1 m à D = 1,5 m sur l'essai « hasard 0 », k s'écartait de {100 * sans_coupe[0]:+.0f} % "
    f"avec une couche à cheval sur l'assise ; coupée, de {100 * avec_coupe[0]:+.1f} %", abs(sans_coupe[0]) > 0.15 and abs(avec_coupe[0]) < 0.05,
    (sans_coupe, avec_coupe))
# pourquoi h_min = 0,40 m : une zone molle de 40 cm juste sous une semelle filante
MINCE = essai(((2.0, 2.4), (2.4, 0.55), (6.0, 4.0), (12.0, 9.0)), tete_nulle=False, bruit=0.0, z0=0.31)
e40 = k_de(Q.modules(Q.decouper(MINCE, 0.40)), 0.8, 10.0, 2.0) / k_de(fin_de(MINCE), 0.8, 10.0, 2.0) - 1
e50 = k_de(Q.modules(Q.decouper(MINCE, 0.50)), 0.8, 10.0, 2.0) / k_de(fin_de(MINCE), 0.8, 10.0, 2.0) - 1
chk(f"les couches NATURELLES, pourquoi 0,40 m : une zone molle de 40 cm (deux mesures) sous une semelle filante de 0,8 m — avec h_min = 0,50 m elle "
    f"fond dans sa voisine et k sort {100 * e50:+.0f} % trop grand ; avec 0,40 m elle a sa couche ({100 * e40:+.1f} %) — d'où H_MIN = {Q.H_MIN}",
    Q.H_MIN == 0.40 and e50 > 0.10 and abs(e40) < 0.03, (e40, e50))
chk("un essai trop court (une mesure, ou rien que des mesures nulles) ne rend aucune couche", Q.decouper([(1.0, 2.0, None)]) == []
    and Q.decouper([(1.0, 0.0, None), (1.2, 0.0, None)]) == [] and Q.decouper([]) == [])
ZERO = [(0.5 + 0.2 * i, 0.0 if i == 7 else 3.0, None) for i in range(20)]
chk("une mesure nulle isolée AU MILIEU de l'essai est écartée (une pointe ne lit pas zéro dans un sol) : ses voisines couvrent sa profondeur",
    len(Q.cellules(ZERO)) == 19 and all(q > 0 for *_, q in Q.cellules(ZERO)) and abs(Q.decouper(ZERO)[-1]["z1"] - 4.4) < 1e-9)

# ================================================================== 3. les modules
print("\n=== 3. Les modules : M = a · qc, deux bornes")
chk("les deux rapports par défaut : 1,5 (rapports de sondage belges) et 2,25 = 1,5 / (2/3) (le tassement réel ≈ 2/3 du calculé)",
    Q.A_BAS == 1.5 and abs(Q.A_HAUT - 1.5 / (2.0 / 3.0)) < 1e-12)
chk("M bas = 1,5 · qc et M haut = 2,25 · qc sur chaque couche mesurée ; aucune valeur sur la couche sans mesure",
    all(abs(c["M_bas"] - 1.5 * c["qc"]) < 1e-12 and abs(c["M_haut"] - 2.25 * c["qc"]) < 1e-12 for c in cou if c["mesure"])
    and cou[0]["M_bas"] is None and cou[0]["M_haut"] is None)
inv = Q.modules(Q.decouper(PTS), 2.5, 1.5)
chk("deux rapports saisis à l'envers (2,5 puis 1,5) : le plus petit fait la borne basse", all(c["M_bas"] <= c["M_haut"] for c in inv if c["mesure"])
    and abs(inv[1]["M_bas"] / inv[1]["qc"] - 1.5) < 1e-12)
refus = []
for v in (0.29, 10.01, float("nan"), float("inf"), True, "1,5", None):
    try:
        Q.lire_a(v, "a")
        refus.append(v)
    except ValueError:
        pass
chk("un rapport hors de 0,3 à 10, non fini ou qui n'est pas un nombre est REFUSÉ ; 0,5 (tourbe) et 2,5 (couche raide) sont lus",
    not refus and Q.lire_a(0.5, "a") == 0.5 and Q.lire_a(2.5, "a") == 2.5 and Q.lire_a(2, "a") == 2.0, refus)
chk("le module prudent d'une pointe saisie à la main : 1,5 · qc ; rien sans pointe", Q.module_prudent(2.0) == 3.0 and Q.module_prudent(0) is None
    and Q.module_prudent(None) is None and Q.module_prudent("x") is None)
k_b, k_h = k_de(cou, B, L, D, cle="M_bas"), k_de(cou, B, L, D, cle="M_haut")
chk(f"k suit le rapport : k haut / k bas = {k_h / k_b:.3f} = 2,25 / 1,5", abs(k_h / k_b - 1.5) < 1e-9, (k_b, k_h))

# ================================================================== 4. les lignes du tableau des couches
print("\n=== 4. Les lignes du tableau des couches")
lig = Q.lignes_tableau(cou)
chk("une ligne par couche ; la somme des épaisseurs est la profondeur de l'essai ; la couche sans mesure a qc et M nuls",
    len(lig) == len(cou) and abs(sum(x["h"] for x in lig) - round(cou[-1]["z1"], 2)) < 1e-9 and lig[0] == {"h": 1.31, "qc": 0.0, "M": 0.0, "M_haut": None})
chk("qc et M au millième : le rapport M / qc relu sur une ligne reste 1,5 à 0,5 % près, même sur la couche la plus molle",
    all(abs(x["M"] / x["qc"] - 1.5) < 0.0075 and abs(x["M_haut"] / x["qc"] - 2.25) < 0.012 for x in lig if x["M"] > 0), lig)
chk("deux rapports égaux : pas de borne haute sur la ligne (une valeur, pas un encadrement)",
    all(x["M_haut"] is None for x in Q.lignes_tableau(Q.modules(Q.decouper(PTS), 1.5, 1.5))))

chk("la limite d'une couche au centimètre, le demi vers le bas : 3,125 → 3,13 (round : 3,12), 2,675 → 2,68 (2,67499… en machine), 1,004 → 1,00 ; un compte rond reste ce qu'il est",
    [Q.au_cm(z) for z in (3.125, 2.675, 1.004, 0.1, 12.0, 0.0)] == [3.13, 2.68, 1.0, 0.1, 12.0, 0.0] and all(Q.au_cm(i / 100.0) == i / 100.0 for i in range(6000)))
chk("un espace dans un nombre ne sépare que des milliers : « 2 020,5 » est 2020,5, « − 1 » est −1, « 2 2 » et « 0,2 2,02 » (deux colonnes d'un PDF) ne sont pas des nombres",
    [Q._nombre(x) for x in ("2 020,5", "1 000 000", "- 1", "12,5", "2 2", "0,2 2,02", "12 34")] == [2020.5, 1000000.0, -1.0, 12.5, None, None, None])

# ================================================================== 5. le tableau du laboratoire collé tel quel
print("\n=== 5. Le tableau du laboratoire (profondeur, COTE, qc, effort total) collé tel quel")
SURFACE = 52.40
LABO = ("D\tTAW  / DNG\tqc\tQt\nm\tm\tMPa\tKN\n"
        + "\n".join(f"{z:.2f}\t{SURFACE - z:.2f}\t{q:.2f}\t{q * 2.7:.2f}".replace(".", ",") for z, q, _ in PTS))
av = R.lire_tableau_colle(LABO, "S", 3.0)
chk(f"AVANT (l'analyseur de l'écran seul, inchangé) : lu « profondeur, qc, fs », le tableau donne la COTE pour qc ({av['points'][1][1]:.2f} MPa) "
    f"et qc pour fs ({av['points'][1][2]:.2f} kPa)", abs(av["points"][1][1] - (SURFACE - PTS[1][0])) < 0.006 and abs(av["points"][1][2] - PTS[1][1]) < 0.006,
    av["points"][:3])
pre = Q.preparer_colle(LABO)
ap = R.lire_tableau_colle(pre["texte"], "S", 3.0)
chk(f"MAINTENANT : la colonne des cotes est reconnue à son contenu (profondeur + cote = {pre['surface']}) et écartée ; les {pre['n']} mesures "
    "sont profondeur et qc, sans frottement", pre["reconnu"] and pre["surface"] == SURFACE and pre["n"] == len(PTS)
    and all(abs(a[0] - b[0]) < 1e-9 and abs(a[1] - round(b[1], 2)) < 1e-9 and a[2] is None for a, b in zip(ap["points"], PTS)), ap["points"][:3])
chk("le même tableau séparé par des points-virgules, sans ligne d'en-tête, est reconnu de même",
    Q.preparer_colle("\n".join(f"{z:.2f};{SURFACE - z:.2f};{q:.2f}" for z, q, _ in PTS))["reconnu"])
intacts = {"profondeur ; qc ; fs (pas de cote)": "0,5;2,1;30\n1,0;2,4;35\n1,5;3,0;40\n2,0;5,2;41\n2,5;6,0;44\n3,0;8,0;50\n",
           "profondeur ; qc (deux colonnes)": "\n".join(f"{z:.2f};{q:.2f}" for z, q, _ in PTS),
           "moins de cinq lignes": "1,0\t79,98\t2,0\n1,2\t79,78\t2,1\n1,4\t79,58\t2,2\n",
           "profondeur non croissante": "\n".join(f"{3.0 - 0.2 * i:.2f}\t{78.0 + 0.2 * i:.2f}\t2,00" for i in range(8)),
           "texte sans tableau": "rien de lisible"}
chk("un tableau SANS colonne de cotes est rendu tel quel (rien ne change pour ce que l'écran lisait déjà) : " + ", ".join(intacts),
    all(Q.preparer_colle(t) == {"texte": t, "reconnu": False, "surface": None, "n": 0} for t in intacts.values()),
    [n for n, t in intacts.items() if Q.preparer_colle(t)["reconnu"]])
derive = "\n".join(f"{z:.2f}\t{SURFACE - z + (0.10 if i == 30 else 0.0):.2f}\t{q:.2f}" for i, (z, q, _) in enumerate(PTS))
chk("une colonne qui n'est une cote qu'à 10 cm près sur une ligne n'est PAS prise pour une cote (tolérance : 3 cm)", not Q.preparer_colle(derive)["reconnu"])

# ================================================================== 6. la part de chaque couche dans le tassement
print("\n=== 6. La part de chaque couche dans le tassement")
pr = profil(cou)
r = ST.tassement(pr, B, L, 100.0, D=D, q_net=False)
parts = Q.parts_tassement(r["tranches"], [c["h"] for c in pr])
chk(f"les parts font 100 % ; la première est la couche molle ({100 * parts[0]['part']:.0f} %, de {parts[0]['z0']:.2f} à {parts[0]['z1']:.2f} m)",
    abs(sum(x["part"] for x in parts) - 1.0) < 1e-9 and cou[parts[0]["couche"]]["qc"] < 1.0 and parts == sorted(parts, key=lambda x: -x["part"]), parts[:3])
j = parts[0]["couche"]
main = sum(t["dw_mm"] for t in r["tranches"] if parts[0]["z0"] < t["z_sous_tn"] <= parts[0]["z1"]) / r["w_mm"]
chk("la part d'une couche est la somme des tassements des tranches du moteur qui y tombent, sur le tassement total (refaite ici)",
    abs(parts[0]["part"] - main) < 1e-12, (parts[0]["part"], main))
chk("sans tassement (aucune tranche), aucune part", Q.parts_tassement([], [1.0, 2.0]) == [])

# ================================================================== 7. mutations
print("\n=== 7. Mutations : chaque règle abîmée fait rougir son contrôle")
TOL0 = Q.TOLERANCE
c1 = next(c for c in Q.decouper(PTS) if c["mesure"])
with mute(Q, "QC_NUL", 0.0):
    m1 = next(c for c in Q.decouper(PTS) if c["mesure"])
    chk(f"mutation « la mesure de tête comptée » : la première couche mesurée commence à {m1['z0']:.2f} m au lieu de {c1['z0']:.2f} et porte la "
        f"mesure de 0,01 MPa — sa pointe tombe de {c1['qc']:.2f} à {m1['qc']:.2f} MPa", m1["z0"] < c1["z0"] - 0.1 and m1["qc_min"] == 0.01 and m1["qc"] < 0.5 * c1["qc"]
        and c1["qc_min"] > 1.0, (c1, m1))
with mute(Q, "TOLERANCE_COTE", 0.10):
    chk("mutation « tolérance de 10 cm sur la cote » : la colonne à 10 cm près passe pour une cote", Q.preparer_colle(derive)["reconnu"])
with mute(Q, "A_BAS", 2.0):
    chk("mutation « a bas = 2,0 » : le module prudent n'est plus 1,5 · qc", Q.module_prudent(2.0) != 3.0)


def _arith(points, *a, **k):
    cs = _decouper(points, *a, **k)
    cel = Q.cellules(points)
    for c in cs:
        d = [(h, b, q) for h, b, q in cel if h >= c["z0"] - 1e-9 and b <= c["z1"] + 1e-9]
        if d:
            c["qc"] = sum((b - h) * q for h, b, q in d) / sum(b - h for h, b, _ in d)
    return cs


_decouper = Q.decouper
with mute(Q, "decouper", _arith):
    n_f = len(fautes_du_decoupage())
    un = Q.decouper(PTS, h_min=50.0)
    chk(f"mutation « moyenne ARITHMÉTIQUE de qc » : le contrôle de la moyenne harmonique rougit ({n_f} couches fautives) ; sur l'essai tenu en UNE "
        f"couche, la pointe passe de {_decouper(PTS, h_min=50.0)[1]['qc']:.2f} à {un[1]['qc']:.2f} MPa (les mesures faibles sont gommées)",
        n_f > 0 and un[1]["qc"] > 2.0 * _decouper(PTS, h_min=50.0)[1]["qc"], (n_f, un[1]["qc"]))
PETIT = {"hasard 0": ESSAIS["hasard 0"], "rampe": ESSAIS["rampe"], "une mesure à 0,3 MPa dans 2 MPa": VEINES["une mesure à 0,3 MPa dans 2 MPa"]}
G_PETIT = ((1.0, 1.0, 1.5), (0.5, 0.5, 2.48), (1.0, 1.0, 3.0), (0.8, 10.0, 2.0))
chk("(le contrôle rejoué sur trois essais et quatre fondations tient, avant de l'abîmer)",
    max(abs(e[0]) for e in fidelite(PETIT, G_PETIT)) <= Q.TOLERANCE + 0.005)
with mute(Q, "affiner", lambda cs, limites, poids, tolerance: limites):
    m = max(abs(e[0]) for e in fidelite(PETIT, G_PETIT))
    chk(f"mutation « pas d'affinage » : k s'écarte jusqu'à {100 * m:.0f} % du profil mesure par mesure", m > 0.10, m)
with mute(Q, "TOLERANCE", 0.15):
    m = max(abs(e[0]) for e in fidelite(PETIT, G_PETIT))
    chk(f"mutation « tolérance de 15 % » : k s'écarte jusqu'à {100 * m:.1f} %", m > TOL0 + 0.005, m)
with mute(Q, "imposer", lambda cs, coupes: []):
    ch = Q.decouper(ESSAIS["hasard 0"], coupes=(1.5,))
    chk("mutation « pas de coupe à l'assise » : une couche chevauche l'assise", any(c["z0"] < 1.5 - 0.03 and c["z1"] > 1.5 + 0.03 for c in ch),
        [(c["z0"], c["z1"]) for c in ch][:4])
with mute(Q, "PAS_MOTEUR", 0.0):
    cop = Q.decouper(PTS, coupes=(LIMITE - 0.02,))
    chk("mutation « le pas du moteur ignoré » : un copeau de 2 cm sous l'assise devient une couche, et l'essai au pas de 2 cm garde toutes ses mesures",
        any(c["h"] < 0.025 for c in cop) and len(Q.cellules(ESSAIS["pas de 2 cm"])) > 500, [(c["z0"], c["z1"]) for c in cop][:5])
chk("après les mutations, le moteur est revenu", Q.QC_NUL == 0.05 and Q.TOLERANCE_COTE == 0.03 and Q.A_BAS == 1.5 and Q.decouper is _decouper
    and Q.TOLERANCE == TOL0 and Q.PAS_MOTEUR == 0.05 and not fautes_du_decoupage())

# ================================================================== 8. pureté
print("\n=== 8. Bibliothèque standard seule")
src = open(os.path.join(RACINE, "sol", "qc_seul.py"), encoding="utf-8").read()
imports = sorted({l.split()[1].split(".")[0] for l in src.splitlines() if l.startswith(("import ", "from "))})
chk(f"sol/qc_seul.py n'importe que la bibliothèque standard ({', '.join(imports)}) : il tourne dans le navigateur", imports == ["bisect", "math", "re"],
    imports)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print(f"   - {nom} | {str(info)[:300]}")
sys.exit(1 if KO else 0)
