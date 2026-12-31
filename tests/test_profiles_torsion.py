# -*- coding: utf-8 -*-
"""I_t DES PROFILÉS OUVERTS DU CATALOGUE : un nœud de la grille posé SUR le contour est le bord (24/12/2026 ;
docs/validation/profiles_torsion_2026-12-24.md, docs/acier/PROFILES.md § 10).

I_t se calcule par la fonction de Prandtl (φ = 0 au contour), en différences finies. Un nœud tombé exactement sur une arête
comptait dans la section, sa distance nulle au bord écartée : la paroi s'épaississait d'un pas. HEB 160 : 32,04 cm⁴.

LE CALCUL QUI FAIT FOI — HEB 160 (h = 160, b = 160, t_w = 8, t_f = 13, r = 15 mm), formule d'El Darwish et Johnston :

    α   = −0,042 + 0,2204·t_w/t_f + 0,1355·r/t_f − 0,0865·r·t_w/t_f² − 0,0725·t_w²/t_f² = 0,1611
    D   = ((t_f + r)² + (r + t_w/4)·t_w)/(2·r + t_f) = (784 + 136)/43 = 21,40 mm
    I_t = 2/3·b·t_f³ + 1/3·(h − 2·t_f)·t_w³ + 2·α·D⁴ − 0,420·t_f⁴
        = 234 347 + 22 869 + 67 516 − 11 996 = 312 736 mm⁴ = 31,27 cm⁴

et l'encadrement par deux énergies (éléments finis Q2, congés maillés : la fonction de Prandtl donne une borne basse, le
gauchissement une borne haute) : 31,258 à 31,259 cm⁴. ``BORNES`` porte celui des douze I touchés et de trois témoins.

1. Le calcul à la main, les bornes : le catalogue est dedans à 0,1 %, l'ancien au-dessus.
2. LA CLASSE — les 540 profilés ouverts : aucun nœud retenu sur une arête (relu ici, sans le code du moteur), aucun contour
   de torsion qui se recoupe (les cornières où r2 > t).
3. I_t change de moins de 0,5 % quand le pas change de ± 3 % (2,3 à 4,6 % avant).
4. Le SEUL I_t des 22 lignes nommées a bougé : les anciennes lignes remises, le fichier redonne l'empreinte d'avant.
5. La méta du catalogue, l'outil de transcription.
6. Mutations.

    /usr/bin/python3.12 tests/test_profiles_torsion.py
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from acier.profiles import familles as F  # noqa: E402
from acier.profiles import geometrie as G  # noqa: E402

_spec = importlib.util.spec_from_file_location("transcrire_profiles", os.path.join(RACINE, "tools", "transcrire_profiles.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"), flush=True)


CHEMIN = os.path.join(RACINE, "acier", "donnees", "profiles.json")
with open(CHEMIN, encoding="utf-8") as fh:
    CATALOGUE = json.load(fh)
with open(os.path.join(RACINE, "tests", "donnees", "profiles_avant_2026-12-24.json"), encoding="utf-8") as fh:
    AVANT = json.load(fh)
PAR = {p["nom"]: p for p in CATALOGUE["profils"]}
VIEUX = {p["nom"]: p for p in AVANT["profils"]}
TOUCHES = T.CORRECTION_TORSION["profils"]
OUVERTS = [p for p in CATALOGUE["profils"] if str(p.get("methode_It", "")).startswith("Saint-Venant")]
SOLVEUR = T.solveur_scipy()
# (borne basse, borne haute) de I_t en cm⁴, par les deux énergies, avec le congé du catalogue ; les quatre dernières : des témoins
BORNES = {
    "HEB 160": (31.2581, 31.2587), "HEAA 1000": (384.572, 384.578), "HP 320x117": (166.123, 166.126), "HEA 900": (751.271, 751.286),
    "IPE 360": (37.1042, 37.1049), "HL 1000x976": (24300.1, 24301.1), "HEB 650": (752.204, 752.219), "HD 400x818.0": (27673.9, 27676.8),
    "HD 400x900.0": (36174.1, 36178.7), "HD 400x990.0": (46577.4, 46584.5), "IPE A 160": (1.90800, 1.90804), "HEA 280": (61.4337, 61.4349),
    "HEB 200": (59.6164, 59.6175), "HEA 200": (20.4443, 20.4447), "IPE 300": (19.7634, 19.7637), "HL 1000x883": (18446.2, 18446.9)}
TEMOINS = ("HEB 200", "HEA 200", "IPE 300", "HL 1000x883")
BORNES_AVANT = dict(BORNES, **{"HL 1000x976": (23629.5, 23630.9)})          # (l'ancien rayon de cette ligne : r = 20 mm)
RAYONS = T.CORRECTION_HL_1000["profils"] + T.CORRECTION_L_75["profils"]     # (leurs autres valeurs : tests/test_profiles_catalogue.py)


def ecart(a, b):
    return a / b - 1.0


def dims(p):
    return {k: float(v) for k, v in p["dims"].items()}


def aretes(rings):
    """(ya, za, yb, zb) de toutes les arêtes des contours."""
    return np.vstack([np.column_stack([r, np.roll(r, -1, axis=0)]) for r in rings])


def axes_grille(rings, pas):
    """Les abscisses des centres des cellules, relues sur la règle : la grille déborde le contour d'un pas."""
    pts = np.vstack(rings)
    lo, hi = pts.min(axis=0) - pas, pts.max(axis=0) + pas
    return [lo[k] + (np.arange(int(math.ceil((hi[k] - lo[k]) / pas))) + 0.5) * pas for k in (0, 1)]


def dedans(A, y, z):
    """Le point (y, z) est-il dans la section, par la parité des croisements ?"""
    ya, za, yb, zb = A.T
    c = (za > z) != (zb > z)
    return bool(np.count_nonzero(y < ya[c] + (z - za[c]) * (yb[c] - ya[c]) / (zb[c] - za[c])) % 2)


def distances(A, y, z):
    """La distance du point (y, z) à chaque arête (segments, bouts compris)."""
    a, b, p = A[:, :2], A[:, 2:], np.array([y, z])
    u = b - a
    L2 = np.maximum((u * u).sum(axis=1), 1e-300)
    s = np.clip(((p - a) * u).sum(axis=1) / L2, 0.0, 1.0)
    return np.hypot(*(a + s[:, None] * u - p).T)


def noeuds_poses(rings, pas, tol=1e-9):
    """Les nœuds de la grille à moins de ``tol`` mm d'une arête et que la parité met DANS la section : [(y, z)]."""
    A, (yc, zc), out = aretes(rings), axes_grille(rings, pas), set()
    for ya, za, yb, zb in A:
        L = math.hypot(yb - ya, zb - za)
        ys = yc[(yc >= min(ya, yb) - tol) & (yc <= max(ya, yb) + tol)]
        zs = zc[(zc >= min(za, zb) - tol) & (zc <= max(za, zb) + tol)]
        if L == 0.0 or not len(ys) or not len(zs):
            continue
        for y in ys:
            for z in zs[np.abs((y - ya) * (zb - za) - (zs - za) * (yb - ya)) <= tol * L]:
                out.add((float(y), float(z)))
    return [q for q in out if dedans(A, *q)]


def se_recoupe(rings) -> bool:
    """Un contour qui se coupe lui-même (deux arêtes non voisines qui se croisent franchement)."""
    for r in rings:
        r = np.asarray(r)
        a, b, n = r, np.roll(r, -1, axis=0), len(r)
        d = lambda p, q, s: (q[..., 0] - p[..., 0]) * (s[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (s[..., 0] - p[..., 0])  # noqa: E731
        a1, b1, a2, b2 = a[:, None], b[:, None], a[None], b[None]
        s1, s2, s3, s4 = d(a1, b1, a2), d(a1, b1, b2), d(a2, b2, a1), d(a2, b2, b1)
        e = 1e-9
        c = (((s1 > e) & (s2 < -e)) | ((s1 < -e) & (s2 > e))) & (((s3 > e) & (s4 < -e)) | ((s3 < -e) & (s4 > e)))
        i, j = np.nonzero(c)
        if any(abs(u - v) not in (0, 1, n - 1) for u, v in zip(i, j)):
            return True
    return False


def it(p, facteur=1.0):
    """I_t (cm⁴) par le moteur, au pas du catalogue × ``facteur``."""
    d = dims(p)
    return G.torsion_saint_venant(F.contours_torsion(p["famille"], d), F.pas_torsion(d) * facteur, solveur=SOLVEUR) / 1e4


def remis(cat):
    """Les profilés du catalogue ``cat``, les lignes d'avant (tests/donnees/profiles_avant_2026-12-24.json) remises à leur place."""
    return [VIEUX.get(p["nom"], p) for p in cat["profils"]]


def empreinte(profils) -> str:
    return hashlib.sha256(json.dumps(profils, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


# ============================================================================================ 1. la main, les bornes
print("=== 1 · HEB 160 à la main ; l'encadrement par deux énergies")
h, b, tw, tf, r = (PAR["HEB 160"]["dims"][k] for k in ("h", "b", "tw", "tf", "r"))
alpha = -0.042 + 0.2204 * tw / tf + 0.1355 * r / tf - 0.0865 * r * tw / tf ** 2 - 0.0725 * tw ** 2 / tf ** 2
D = ((tf + r) ** 2 + (r + tw / 4) * tw) / (2 * r + tf)
main = 2 / 3 * b * tf ** 3 + (h - 2 * tf) * tw ** 3 / 3 + 2 * alpha * D ** 4 - 0.420 * tf ** 4
chk(f"El Darwish et Johnston, refait : {main:.0f} mm⁴ = 31,27 cm⁴ ; le catalogue ({PAR['HEB 160']['It']:g}) à 0,3 % ; l'ancien (32,04) à + 2,5 %",
    abs(main - 312736) < 40 and abs(ecart(PAR["HEB 160"]["It"], main / 1e4)) < 3e-3 and ecart(VIEUX["HEB 160"]["It"], main / 1e4) > 0.02, main)
hors = {n: PAR[n]["It"] for n, (lo, hi) in BORNES.items() if not lo * (1 - 1e-3) <= PAR[n]["It"] <= hi * (1 + 1e-3)}
chk(f"les {len(BORNES)} profilés encadrés : le catalogue est entre leurs deux bornes à 0,1 % près", not hors, hors)
sous = {n: VIEUX[n]["It"] for n, (_, hi) in BORNES_AVANT.items() if n not in TEMOINS and VIEUX[n]["It"] <= hi * 1.002}
chk("les douze touchés étaient AU-DESSUS de la borne haute, de 0,2 à 4,8 %", not sous, sous)

# ============================================================================================ 2. la classe
print("\n=== 2 · Les profilés ouverts du catalogue : aucun nœud retenu sur une arête, aucun contour qui se recoupe")
poses = {}
for p in OUVERTS:
    d = dims(p)
    q = noeuds_poses(F.contours(p["famille"], d), F.pas_torsion(d))
    if q:
        poses[p["nom"]] = len(q)
croises = [p["nom"] for p in OUVERTS if se_recoupe(F.contours(p["famille"], dims(p)))]
chk(f"{len(OUVERTS)} profilés ouverts : une arête passe par des nœuds ({len(poses)} lignes) ou le contour se recoupe (r2 > t, {len(croises)} "
    "cornières) — ce sont exactement les lignes nommées par l'outil", len(OUVERTS) == 540 and len(poses) == 20
    and croises == ["L 45x45x3", "L 65x65x4", "L 75x75x4", "L 90x90x5"] and set(poses) | set(croises) == set(TOUCHES),
    (len(OUVERTS), poses, croises, (set(poses) | set(croises)) ^ set(TOUCHES)))


def sur_une_arete(p) -> int:
    """Combien de nœuds RETENUS par le moteur touchent une arête (à 10⁻⁹ mm) ? Relus un par un, tous les nœuds du pourtour."""
    d = dims(p)
    rings, pas = F.contours_torsion(p["famille"], d), F.pas_torsion(d)
    Y, Z, masque = G._noeuds(rings, pas)
    plein = np.pad(masque, 1)
    bord = masque & ~(plein[2:, 1:-1] & plein[:-2, 1:-1] & plein[1:-1, 2:] & plein[1:-1, :-2])
    A = aretes(rings)
    return sum(1 for y, z in zip(Y[bord], Z[bord]) if distances(A, y, z).min() <= 1e-9)


restent = {n: k for n in TOUCHES for k in [sur_une_arete(PAR[n])] if k}
chk("ces lignes : tous les nœuds retenus par le moteur sont à plus de 10⁻⁹ mm de toute arête", not restent, restent)
chk("le contour dont on calcule I_t ne se recoupe pour aucun profilé ouvert",
    not [p["nom"] for p in OUVERTS if se_recoupe(F.contours_torsion(p["famille"], dims(p)))])

# ============================================================================================ 3. le pas
print("\n=== 3 · Le pas de la grille : ± 3 %")
ESSAIS = ("HEB 160", "IPE A 160", "IPE 360", "HEA 280", "L 65x65x4", "L 75x75x4") if SOLVEUR else ("L 65x65x4", "IPE A 160")
var = {n: max(abs(ecart(it(PAR[n], f), PAR[n]["It"])) for f in (0.97, 1.03)) for n in ESSAIS}
chk(f"{', '.join(ESSAIS)} : I_t change de moins de 0,5 % (au plus {max(var.values()) * 100:.2f} %)", max(var.values()) < 5e-3, var)

# ============================================================================================ 4. rien d'autre
print("\n=== 4 · Le seul I_t de ces lignes a bougé")
SEULS = [n for n in TOUCHES if n not in RAYONS]
chk(f"{len(SEULS)} lignes : tout est identique à l'ancien enregistrement, sauf I_t (la 22e, HL 1000x976, a aussi changé de rayon)",
    len(SEULS) == 21 and all({k: v for k, v in PAR[n].items() if k != "It"} == {k: v for k, v in VIEUX[n].items() if k != "It"}
                             and PAR[n]["It"] != VIEUX[n]["It"] for n in SEULS),
    [n for n in SEULS if [k for k in PAR[n] if k != "It" and PAR[n][k] != VIEUX[n].get(k)]])
chk(f"les {len(VIEUX)} anciennes lignes remises à leur place, les 1 419 profilés redonnent l'empreinte du catalogue d'avant",
    empreinte(remis(CATALOGUE)) == AVANT["empreinte_profils"] and len(CATALOGUE["profils"]) == AVANT["nombre"])
apres = {n: (VIEUX[n]["It"], PAR[n]["It"]) for n in ("L 65x65x4", "L 75x75x4", "L 45x45x3", "L 90x90x5")}
chk("les cornières où r2 > t : l'aire et les inerties gardent le r2 nominal ; I_t avec r2 borné à t (0,3226 et 0,3654 cm⁴ pour 65×65×4 et "
    "75×75×4, stables à 0,1 %)", abs(ecart(apres["L 65x65x4"][1], 0.3226)) < 1e-3 and abs(ecart(apres["L 75x75x4"][1], 0.3654)) < 1e-3, apres)

# ============================================================================================ 5. la méta, l'outil
print("\n=== 5 · La méta du catalogue et l'outil")
m = CATALOGUE["meta"]
cor = [c for c in m["corrections"] if c["champ"] == "It"]
chk("la méta : version 3 du 24/12/2026, la trace de la correction (les lignes, la cause, la mesure datée)",
    m["version"] == T.VERSION == 3 and m["date"] == "2026-12-24" and len(cor) == 1 and cor[0]["profils"] == TOUCHES
    and cor[0]["cause"] == T.CORRECTION_TORSION["cause"] and os.path.isfile(os.path.join(RACINE, cor[0]["mesure"])), m["corrections"][-1:])
if SOLVEUR:
    # le fichier d'avant, refait à l'octet depuis le fichier livré, puis corrigé par l'outil : le fichier livré, à l'octet
    base = json.dumps({"meta": AVANT["meta"], "profils": remis(CATALOGUE)}, ensure_ascii=False, separators=(",", ":"))
    with tempfile.TemporaryDirectory() as dossier:
        ch = os.path.join(dossier, "profiles.json")
        with open(ch, "w", encoding="utf-8") as fh:
            fh.write(base)
        for c in T.CORRECTIONS:
            if c["date"] == "2026-12-24":
                T.corriger(ch, c, solveur=SOLVEUR)
        with open(ch, encoding="utf-8") as fh, open(CHEMIN, encoding="utf-8") as fl:
            refait, livre = fh.read(), fl.read()
    chk("le fichier d'avant (empreinte du commit d'avant), corrigé par tools/transcrire_profiles.corriger, est le fichier livré, à l'octet",
        hashlib.sha256(base.encode()).hexdigest() == AVANT["empreinte_fichier"] and refait == livre, (len(refait), len(livre)))
else:
    neuf = [n for n in ("IPE A 160", "L 45x45x3", "L 65x65x4", "L 75x75x4") if abs(ecart(it(PAR[n]), PAR[n]["It"])) > 1e-5]
    chk("(scipy absent : le solveur du moteur) quatre lignes recalculées redonnent le fichier à 10⁻⁵", not neuf, neuf)

# ============================================================================================ 6. mutations
print("\n=== 6 · Mutations")
vrai = G._sur_le_bord
G._sur_le_bord = lambda rings, yc, zc, tol=1e-9: np.zeros((len(yc), len(zc)), dtype=bool)
n_poses, faux_it = sur_une_arete(PAR["HEB 160"]), it(PAR["IPE A 160"]) if not SOLVEUR else it(PAR["HEB 160"])
G._sur_le_bord = vrai
lo, hi = BORNES["HEB 160" if SOLVEUR else "IPE A 160"]
chk(f"mutation « un nœud posé sur le bord reste dans la section » : {n_poses} nœuds sur une arête pour le HEB 160, I_t = {faux_it:.4g} cm⁴, "
    "au-dessus de sa borne haute", n_poses > 100 and faux_it > hi * 1.002, (n_poses, faux_it))
vrai_c = F.contours_torsion
F.contours_torsion = F.contours
v = max(abs(ecart(it(PAR["L 65x65x4"], f), it(PAR["L 65x65x4"]))) for f in (0.97, 1.03))
F.contours_torsion = vrai_c
chk(f"mutation « r2 nominal dans le contour de torsion » : L 65×65×4 varie de {v * 100:.2f} % avec le pas", v > 5e-3, v)
mu = copy.deepcopy(CATALOGUE)
next(p for p in mu["profils"] if p["nom"] == "IPE 300")["It"] *= 1.0001
chk("mutation « I_t de l'IPE 300 + 0,01 % » : l'empreinte des autres lignes rougit", empreinte(remis(mu)) != AVANT["empreinte_profils"])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
