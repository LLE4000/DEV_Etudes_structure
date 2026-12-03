# -*- coding: utf-8 -*-
"""Un essai AVEC frottement (cône électrique, cône mécanique à manchon) : sol/frottement.py — les couches de l'écran
(Robertson), coupées à l'assise et affinées pour la fondation, écrites au tableau sans arrondi qui fausse.

Chaque section documente l'ANCIEN résultat (celui de l'écran, reproduit par sol/rigidite.py et sol/theorie.py, qui ne
changent pas) et le NOUVEAU. Les essais sont synthétiques (paliers de qc et de Rf, ondulés de façon déterministe).

  1. AVANT : le tableau de l'écran (une couche par nature de sol, M arrondi au dixième) contre le calcul mesure par
     mesure — l'écart sur k, et de quel côté.
  2. La copie NOMMÉE : ``mesures`` refait la passe 1 de profil_depuis_cpt ; les mesures d'une couche de l'écran
     redonnent la couche. La moyenne par épaisseur. La profondeur sans mesure en tête.
  3. Sans fondation : les couches du module sont celles de l'écran.
  4. La coupe à l'ASSISE : aucune couche ne la chevauche.
  5. L'AFFINAGE : k du moteur sur les lignes du tableau tient à la tolérance du calcul mesure par mesure, aux deux
     bornes du module, aux quatre positions ; ``ecart_k`` l'annonce sans relancer le moteur.
  6. ``cellules_tableau`` et ``ecart_limites`` : un tableau découpé pour une fondation ne tient plus pour une autre.
  7. Les lignes du tableau : modules au millième, épaisseurs dont la somme est la profondeur de l'essai, type d'après
     la classe de Robertson, sol organique signalé.
  8. Un essai FIN (pas de 2 cm) : des cellules d'au moins 10 cm, jamais à cheval sur une limite de Robertson.
  9. Un PRÉFORAGE : la profondeur sans mesure est une couche sans module — le moteur refuse au lieu d'extrapoler.
 10. Une couche entière sans module (frottement nul) : elle n'empêche rien tant que la fondation ne la charge pas.
 11. Mutations.
 12. Bibliothèque standard seule.

    python3 tests/test_sol_frottement.py
"""
import contextlib
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from sol import frottement as FR  # noqa: E402
from sol import qc_seul as Q  # noqa: E402
from sol import rigidite as R  # noqa: E402
from sol import theorie as ST  # noqa: E402

OK, KO = [], []
NAPPE, NU, Q_KPA, CRIT = 2.4, 0.30, 150.0, 0.20
SEUIL, H_MIN = R.IMPORT_DEFAUT["seuil"], R.IMPORT_DEFAUT["h_min"]
TOL0 = Q.TOLERANCE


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


def essai(paliers, pas=0.02, z0=0.02, bruit=0.10, phase=0.0):
    """[(z, qc MPa, fs kPa)] : des paliers (profondeur de fin, qc, Rf %), qc ondulé de ±``bruit`` et Rf de ±``bruit``/2,
    de façon déterministe (deux sinus de périodes sans rapport)."""
    pts, i, z = [], 0, z0
    while z <= paliers[-1][0] + 1e-9:
        _zf, qc, rf = next(p for p in paliers if z <= p[0] + 1e-9)
        q = qc * (1.0 + bruit * math.sin(2.3 * i + phase))
        pts.append((round(z, 3), round(q, 3), round(q * 1000.0 * rf / 100.0 * (1.0 + bruit / 2.0 * math.sin(1.7 * i + 1.0 + phase)), 2)))
        i += 1
        z += pas
    return pts


FRANC = ((2.5, 1.8, 3.2), (4.5, 10.0, 0.6), (9.0, 3.0, 4.0), (14.0, 16.0, 0.5))
ESSAIS = {
    "limon, sable dense, argile (pas de 2 cm)": essai(FRANC, phase=0.1),
    "sable lâche, veine d'argile molle de 30 cm à 3 m": essai(((3.0, 5.0, 0.8), (3.3, 0.5, 5.0), (8.0, 7.0, 0.7), (14.0, 14.0, 0.6)), phase=0.2),
    "tourbe de 2,0 à 3,5 m sur sable": essai(((2.0, 2.5, 2.5), (3.5, 0.35, 8.0), (7.0, 8.0, 0.6), (14.0, 12.0, 0.6)), phase=0.3),
    "argile dont la pointe croît avec la profondeur": essai(tuple((1.0 + 0.5 * i, 0.6 + 0.12 * i, 4.0) for i in range(27)), phase=0.4),
    "pas de 20 cm (cône mécanique à manchon)": essai(FRANC, pas=0.2, z0=0.2, phase=0.5),
}
NOMS = list(ESSAIS)
FIN, VEINE, TOURBE, CROIT, MANCHON = NOMS
# seize fondations : quatre tailles (semelle isolée, semelle filante, radier), l'assise de 0,6 à 3,0 m
GEOS = [(b, l, round(0.6 + 0.8 * i, 2)) for (b, l) in ((1.0, 1.0), (2.0, 2.0), (0.8, 10.0), (6.0, 17.0)) for i in range(4)]
# … et, pour mesurer l'écran (section 1), l'assise balayée tous les 20 cm : l'écart culmine quand elle arrive sur une veine molle
GEOS_FINES = [(b, l, round(0.6 + 0.2 * i, 2)) for (b, l) in ((1.0, 1.0), (2.0, 2.0), (0.8, 10.0), (6.0, 17.0)) for i in range(16)]


def naturelles(pts):
    return R.decouper(pts, NAPPE, SEUIL, H_MIN, NU)


def poids_de(couches, B, L, D):
    """La diffusion des contraintes sous une fondation, comme le site la lit (api_web/sol._diffusion) : par position, les
    tranches du moteur (profondeur sous le TN, Δσ·dz) — sur des couches (h, gamma) à module de convention."""
    conv = [{"h": c["h"], "gamma": c["gamma"], "M": 1.0, "nom": "x"} for c in couches]
    return [[(t["z_sous_tn"], t["delta_sigma"] * t["dz"]) for t in ST.tassement(conv, B, L, Q_KPA, D=D, nappe_m=NAPPE, critere=CRIT, position=pos)["tranches"]]
            for pos in ST.POSITIONS]


def k_moteur(profil, B, L, D, pos):
    return ST.tassement(profil, B, L, Q_KPA, D=D, nappe_m=NAPPE, critere=CRIT, position=pos).get("k_MNm3") or None


def profil_lignes(lignes, cle):
    return [{"h": x["h"], "gamma": x["gamma"], "M": ((x["M_haut"] or x["M"]) if cle == "M_haut" else x["M"]) or None, "nom": "x"} for x in lignes]


def profil_cellules(cellules, lignes, cle):
    """Le profil MESURE PAR MESURE (une couche par cellule, à son module), au poids de la ligne du tableau qui la couvre ;
    la profondeur sans mesure en tête, sans module."""
    fins, z = [], 0.0
    for x in lignes:
        z += x["h"]
        fins.append(z)
    i = FR._INDICE[cle]
    out = [{"h": cellules[0][0], "gamma": lignes[0]["gamma"], "M": None, "nom": "x"}] if cellules[0][0] > 1e-9 else []
    for c in cellules:
        j = min(next((j for j, f in enumerate(fins) if (c[0] + c[1]) / 2 <= f), len(lignes) - 1), len(lignes) - 1)
        out.append({"h": c[1] - c[0], "gamma": lignes[j]["gamma"], "M": c[i], "nom": "x"})
    return out


def lignes_ecran(pts):
    """Le tableau que l'écran remplit (couches_depuis_cpt : M bas arrondi au dixième, h et qc au centième), en lignes."""
    return [{"h": c["h"], "gamma": c["gamma"], "M": c["M"], "M_haut": c.get("M_haut")} for c in R.couches_depuis_cpt(naturelles(pts))]


def ecarts_ecran(pts):
    """[k du tableau de l'écran / k mesure par mesure − 1] sur soixante-quatre fondations, deux positions, deux bornes.
    Le profil mesure par mesure est celui du module (une cellule par mesure, 10 cm pour un essai fin), sans aucune limite
    de couche, au poids des couches de l'écran."""
    lignes = lignes_ecran(pts)
    cellules = FR.cellules_tableau(pts, [sum(x["h"] for x in lignes)], NAPPE, NU)
    out = []
    for cle in FR.BORNES:
        pe, pp = profil_lignes(lignes, cle), profil_cellules(cellules, lignes, cle)
        for B, L, D in GEOS_FINES:
            for pos in ("centre", "angle"):
                ke, kp = k_moteur(pe, B, L, D, pos), k_moteur(pp, B, L, D, pos)
                if ke and kp:
                    out.append(ke / kp - 1.0)
    return out


def liens(essais=None):
    """Les désaccords entre ``mesures`` et les couches de l'écran : pour chaque couche, son nombre de mesures, son Ic
    moyen et ses deux modules harmoniques (une voix par mesure : sol/theorie._harm), refaits depuis les mesures."""
    out = []
    for nom, pts in (essais or ESSAIS).items():
        ms, nat = FR.mesures(pts, NAPPE, NU), naturelles(pts)
        fins = [m["z"] for m in ms]
        a = 0
        for c in nat:
            b = max(a + 1, sum(1 for z in fins if z <= c["z1"] + 1e-9))
            for cle in ("M_bas", "M_haut"):
                vals = [m[cle] for m in ms[a:b] if m[cle]]
                h = len(vals) / sum(1.0 / v for v in vals) if vals else None
                if c[cle] is None or h is None or abs(h / c[cle] - 1.0) > 1e-9:
                    out.append((nom, round(c["z0"], 2), cle, c[cle], h))
            ic = [m["Ic"] for m in ms[a:b] if m["Ic"] is not None]
            if c["Ic"] is None or not ic or abs(sum(ic) / len(ic) - c["Ic"]) > 1e-9 or b - a != c["n_points"]:
                out.append((nom, round(c["z0"], 2), "Ic ou nombre de mesures", c["Ic"], c["n_points"], b - a))
            a = b
    return out


def fidelite(essais=None, geos=GEOS):
    """Pour chaque essai : (plus grand écart, mesuré par le MOTEUR, entre les lignes du tableau et le profil mesure par
    mesure ; plus grand écart ANNONCÉ par ecart_k ; plus grand désaccord entre les deux ; lignes min, lignes max ; plus
    grand écart du moteur à la borne HAUTE seule)."""
    out = {}
    for nom, pts in (essais or ESSAIS).items():
        nat = naturelles(pts)
        pire = annonce = desaccord = haut = 0.0
        nb = []
        for B, L, D in geos:
            r = FR.decouper(pts, nat, NAPPE, NU, coupes=(D,), poids=poids_de(nat, B, L, D))
            lignes = FR.lignes_tableau(r["couches"])
            nb.append(len(lignes))
            e = FR.ecart_k(r["cellules"], lignes, poids_de(lignes, B, L, D))
            vus = []
            for cle in ("M_bas", "M_haut"):
                for pos in ST.POSITIONS:
                    ke = k_moteur(profil_lignes(lignes, cle), B, L, D, pos)
                    kp = k_moteur(profil_cellules(r["cellules"], lignes, cle), B, L, D, pos)
                    if ke and kp:
                        vus.append(ke / kp - 1.0)
                        if cle == "M_haut":
                            haut = max(haut, abs(ke / kp - 1.0))
            m = max(vus, key=abs) if vus else 0.0
            pire = max(pire, abs(m))
            if e is not None:
                annonce = max(annonce, abs(e))
                desaccord = max(desaccord, abs(abs(e) - abs(m)))
        out[nom] = (pire, annonce, desaccord, min(nb), max(nb), haut)
    return out


# ================================================================== 1. avant
print("=== 1. AVANT : le tableau de l'écran contre le calcul mesure par mesure")
avant = {nom: ecarts_ecran(pts) for nom, pts in ESSAIS.items()}
franc = sorted(abs(e) for e in avant[FIN])
chk(f"profil franc : le tableau de l'écran tient (écart médian de k {100 * franc[len(franc) // 2]:.1f} %, maximum {100 * franc[-1]:.0f} %)",
    franc[len(franc) // 2] < 0.03, franc[-1])
for nom, seuil in ((VEINE, 1.00), (TOURBE, 0.25), (CROIT, 1.00)):
    e = avant[nom]
    chk(f"« {nom} » : le tableau de l'écran rend un k jusqu'à {100 * max(e):.0f} % trop GRAND (côté non conservatif), "
        f"{100 * abs(min(e)):.0f} % trop petit au plus", max(e) > seuil and max(e) > abs(min(e)), (min(e), max(e)))
nat_v = naturelles(ESSAIS[VEINE])
m_veine = [m["M_bas"] for m in FR.mesures(ESSAIS[VEINE], NAPPE, NU) if 3.0 < m["z"] <= 3.3]
chk(f"« veine molle de 30 cm » : plus mince que l'épaisseur minimale de l'écran ({H_MIN:g} m), elle FOND dans sa voisine — {len(nat_v)} couches, "
    f"celle de 3 à 8 m à {nat_v[1]['M_bas']:.0f} MPa, quand les mesures de la veine tiennent {min(m_veine):.1f} à {max(m_veine):.1f} MPa",
    len(nat_v) == 3 and nat_v[1]["z0"] <= 3.01 and nat_v[1]["z1"] >= 7.9 and max(m_veine) < nat_v[1]["M_bas"] / 4.0,
    ([(c["z0"], c["z1"], c["M_bas"]) for c in nat_v], min(m_veine), max(m_veine)))
chk("« argile dont la pointe croît » : l'écran en fait UNE couche de treize mètres, à son module moyen",
    len(naturelles(ESSAIS[CROIT])) == 1 and naturelles(ESSAIS[CROIT])[0]["h"] > 12.0, [(c["z0"], c["z1"]) for c in naturelles(ESSAIS[CROIT])])

# ================================================================== 2. la copie nommée
print("=== 2. « mesures » : la passe 1 de l'écran, mesure par mesure")
chk("les mesures d'une couche de l'écran redonnent la couche : son nombre de mesures, son Ic moyen, ses deux modules harmoniques "
    "(une voix par mesure, comme l'écran) — cinq essais, à 1e-9", not liens(), liens()[:3])
chk("le poids de la passe 1 est celui de l'écran (gamma_defaut de profil_depuis_cpt : 19 kN/m³)", FR.GAMMA_MESURE == 19.0)
deux = [{"z0": 0.0, "z": 1.0, "M_bas": 10.0}, {"z0": 1.0, "z": 1.2, "M_bas": 2.0}]
chk("le module d'une couche pèse ses mesures par leur ÉPAISSEUR (ce sont les compressibilités qui s'ajoutent) : 1 m à 10 MPa et "
    "0,2 m à 2 MPa font 6 MPa — une voix par mesure en ferait 3,3", abs(FR._harmonique(deux, "M_bas", 0, 2) - 6.0) < 1e-12, FR._harmonique(deux, "M_bas", 0, 2))
ms_m, nat_m = FR.mesures(ESSAIS[MANCHON], NAPPE, NU), naturelles(ESSAIS[MANCHON])
a_m = sum(1 for m in ms_m if m["z"] <= nat_m[0]["z1"] + 1e-9)
b_m = sum(1 for m in ms_m if m["z"] <= nat_m[1]["z1"] + 1e-9)
chk("… de même pour une couche faite de plusieurs cellules (leurs épaisseurs)",
    abs(FR._module([(0.0, 1.0, 10.0, 20.0), (1.0, 1.2, 2.0, 4.0)], 0, 2, 2) - 6.0) < 1e-12
    and abs(FR._module([(0.0, 1.0, 10.0, 20.0), (1.0, 1.2, 2.0, 4.0)], 0, 2, 3) - 12.0) < 1e-12)
chk("… à pas constant, c'est le module de l'écran (deuxième couche de l'essai au pas de 20 cm, à 1e-9)",
    abs(FR._harmonique(ms_m, "M_bas", a_m, b_m) / nat_m[1]["M_bas"] - 1.0) < 1e-9, (FR._harmonique(ms_m, "M_bas", a_m, b_m), nat_m[1]["M_bas"]))
chk("chaque mesure tient la tranche qui finit sur elle ; la première ne remonte pas au-delà d'un pas : à 0,02 m (pas de 2 cm) ou à "
    "0,20 m (pas de 20 cm), elle part de la surface",
    FR.mesures(ESSAIS[FIN], NAPPE, NU)[0]["z0"] == 0.0 and ms_m[0]["z0"] == 0.0 and ms_m[1]["z0"] == ms_m[0]["z"]
    and abs(FR.pas_median(ESSAIS[FIN]) - 0.02) < 1e-9 and abs(FR.pas_median(ESSAIS[MANCHON]) - 0.2) < 1e-9 and FR.pas_median(ESSAIS[FIN][:1]) == 0.0,
    (ms_m[0]["z0"], FR.pas_median(ESSAIS[FIN])))

# ================================================================== 3. sans fondation
print("=== 3. Sans fondation : les couches de l'écran")


def memes_couches(cs, nat):
    """Les couches du module sont celles de l'écran : mêmes limites, mêmes valeurs (les modules à 1e-9 : par épaisseur)."""
    if len(cs) != len(nat):
        return False
    for c, n in zip(cs, nat):
        if any(c[k] != n[k] for k in ("z0", "z1", "h", "Ic", "zone", "sbt", "qc", "fs", "gamma", "refus", "n_points")):
            return False
        if any(abs(c[k] / n[k] - 1.0) > 1e-9 for k in ("M_bas", "M_haut")):
            return False
    return True


egaux = {nom: memes_couches(FR.decouper(pts, naturelles(pts), NAPPE, NU)["couches"], naturelles(pts)) for nom, pts in ESSAIS.items()}
chk("ni coupe ni diffusion : le module rend les couches de l'écran — limites, Ic, classe, pointe, frottement, poids à l'identique, "
    "modules à 1e-9 (cinq essais)", all(egaux.values()), egaux)
chk("sans mesures, ou sans couches : rien",
    FR.decouper([], [], NAPPE, NU) == {"couches": [], "complet": False, "cellules": []}
    and FR.decouper(ESSAIS[VEINE], [], NAPPE, NU)["couches"] == [])

# ================================================================== 4. la coupe à l'assise
print("=== 4. La coupe à l'assise")
cheval = []
for nom, pts in ESSAIS.items():
    nat = naturelles(pts)
    for D in (0.75, 1.5, 2.48, 3.3):
        cs = FR.decouper(pts, nat, NAPPE, NU, coupes=(D,))["couches"]
        if any(c["z0"] < D - 0.03 and c["z1"] > D + 0.03 for c in cs) or abs(sum(c["h"] for c in cs) - pts[-1][0]) > 1e-6:
            cheval.append((nom, D))
chk("aucune couche ne chevauche l'assise (cinq essais, quatre assises) ; la profondeur de l'essai est gardée", not cheval, cheval)
chk("une assise hors des mesures n'impose rien", FR.decouper(ESSAIS[VEINE], nat_v, NAPPE, NU, coupes=(50.0, -1.0))["couches"]
    == FR.decouper(ESSAIS[VEINE], nat_v, NAPPE, NU)["couches"])
c15 = FR.decouper(ESSAIS[CROIT], naturelles(ESSAIS[CROIT]), NAPPE, NU, coupes=(1.5,))["couches"]
chk(f"la couche de treize mètres coupée à 1,50 m : chaque part garde le module de SES mesures (au-dessus {c15[0]['M_bas']:.2f} MPa, "
    f"en dessous {c15[1]['M_bas']:.2f} MPa ; la couche entière {naturelles(ESSAIS[CROIT])[0]['M_bas']:.2f})",
    len(c15) == 2 and abs(c15[0]["z1"] - 1.5) < 0.03 and c15[0]["M_bas"] < naturelles(ESSAIS[CROIT])[0]["M_bas"] < c15[1]["M_bas"], [(c["z0"], c["z1"], c["M_bas"]) for c in c15])

# ================================================================== 5. l'affinage
print("=== 5. L'affinage pour la fondation")
fid = fidelite()
for nom, (pire, annonce, desaccord, n0, n1, _haut) in fid.items():
    chk(f"« {nom} » : k du moteur sur les lignes tient à {100 * pire:.1f} % du calcul mesure par mesure (seize fondations, quatre "
        f"positions, deux bornes), en {n0} à {n1} lignes ; annoncé : {100 * annonce:.1f} %",
        pire <= TOL0 + 0.005 and annonce <= TOL0 + 0.005 and n1 <= 14, (pire, annonce, n0, n1))
chk("ce que « ecart_k » annonce est ce que le moteur mesure, à un demi-point près (les lignes sont arrondies comme le site les écrit)",
    max(v[2] for v in fid.values()) <= 0.005, {k: round(v[2], 4) for k, v in fid.items()})

# ================================================================== 6. un tableau qui ne tient plus
print("=== 6. « cellules_tableau », « ecart_limites » : la fondation a changé")
pts = ESSAIS[CROIT]
nat = naturelles(pts)
r1 = FR.decouper(pts, nat, NAPPE, NU, coupes=(1.0,), poids=poids_de(nat, 1.0, 1.0, 1.0))
l1 = FR.lignes_tableau(r1["couches"])
ep1 = [x["h"] for x in l1]
ct1 = FR.cellules_tableau(pts, ep1, NAPPE, NU)
e_meme = FR.ecart_limites(ct1, ep1, poids_de(l1, 1.0, 1.0, 1.0))
e_autre = max((abs(FR.ecart_limites(ct1, ep1, poids_de(l1, B, L, D)) or 0.0) for B, L, D in ((6.0, 17.0, 3.0), (2.0, 2.0, 2.6), (0.8, 10.0, 3.2))))
chk(f"l'argile dont la pointe croît, découpée pour une semelle de 1 m assise à 1 m : relu depuis les SEULES limites du tableau, il "
    f"tient pour elle ({100 * abs(e_meme):.1f} %) ; sous un radier ou une assise plus basse, il laisse jusqu'à {100 * e_autre:.0f} % d'écart : c'est dit",
    abs(e_meme) <= TOL0 + 0.005 and e_autre > 0.05, (e_meme, e_autre))
chk("le profil relu du tableau est celui du découpage : mêmes cellules, mêmes modules (essai au pas de 2 cm, à 1e-9)",
    len(ct1) == len(r1["cellules"]) and all(abs(a[i] / b[i] - 1.0) < 1e-9 for a, b in zip(ct1, r1["cellules"]) for i in (2, 3))
    and all(abs(a[i] - b[i]) < 0.011 for a, b in zip(ct1, r1["cellules"]) for i in (0, 1)), (len(ct1), len(r1["cellules"])))
chk("sans cellules ou sans épaisseurs : l'écart ne se mesure pas", FR.ecart_limites([], ep1, poids_de(l1, 1.0, 1.0, 1.0)) is None
    and FR.ecart_limites(ct1, [], poids_de(l1, 1.0, 1.0, 1.0)) is None and FR.ecart_k([], [], poids_de(l1, 1.0, 1.0, 1.0)) is None
    and FR.cellules_tableau([], ep1, NAPPE, NU) == [])

# ================================================================== 7. les lignes du tableau
print("=== 7. Les lignes du tableau")
pts = ESSAIS[VEINE]
nat = naturelles(pts)
r7 = FR.decouper(pts, nat, NAPPE, NU, coupes=(1.0,), poids=poids_de(nat, 1.0, 1.0, 1.0))
lig = FR.lignes_tableau(r7["couches"])
chk("les modules au millième (l'écran arrondissait au dixième : 5 % sur 1 MPa), M haut seulement s'il dépasse M bas",
    all(round(x["M"], 3) == x["M"] and (x["M_haut"] is None or x["M_haut"] > x["M"]) for x in lig)
    and any(abs(x["M"] - round(x["M"], 1)) > 1e-9 for x in lig), [x["M"] for x in lig])
chk("la somme des épaisseurs est la profondeur de l'essai, au centimètre", abs(sum(x["h"] for x in lig) - round(pts[-1][0], 2)) < 0.011,
    (sum(x["h"] for x in lig), pts[-1][0]))
chk("chaque ligne porte sa pointe, son frottement Rf, son poids, son indice Ic et sa classe de Robertson",
    all(x["qc"] > 0 and x["rf"] > 0 and 14.0 <= x["gamma"] <= 22.0 and x["Ic"] is not None and x["sbt"] == ST.sbt_from_ic(x["Ic"])[1]
        and x["mesure"] for x in lig), lig[:2])
ecran_types = {c["sbt"]: c["type"] for nom in NOMS for c in R.couches_depuis_cpt(naturelles(ESSAIS[nom]))}
chk("le TYPE de la base reste à choisir (« — ») : la couche se nomme par sa classe. AVANT, l'écran le tirait des mots de la classe : "
    f"« Sable propre à sable limoneux » → « {ecran_types.get('Sable propre à sable limoneux')} », « Argile silteuse à argile » → "
    f"« {ecran_types.get('Argile silteuse à argile')} » (une argile de 0,5 MPa comprise)",
    all(x["type"] == "—" for x in lig) and ecran_types.get("Sable propre à sable limoneux") == "Limon (loess)"
    and ecran_types.get("Argile silteuse à argile") == "Argile ferme / raide", ecran_types)
chk("… et une ligne est acceptée telle quelle par le moteur du site (une couche du tableau : R.normaliser_couche)",
    all(R.normaliser_couche(dict(R.nouvelle_couche(h=x["h"], type_sol=x["type"], qc=x["qc"], rf=x["rf"], M=x["M"], gamma=x["gamma"]),
                                 M_haut=x["M_haut"], Ic=x["Ic"], sbt=x["sbt"]))["M"] == x["M"] for x in lig))
FRANCHE = essai(((2.0, 2.5, 2.5), (3.5, 0.20, 10.0), (7.0, 8.0, 0.6), (14.0, 12.0, 0.6)), phase=0.6)        # une tourbe franche : 0,2 MPa, Rf 10 %
nat_t = naturelles(FRANCHE)
lt = FR.lignes_tableau(FR.decouper(FRANCHE, nat_t, NAPPE, NU, coupes=(1.0,), poids=poids_de(nat_t, 1.0, 1.0, 1.0))["couches"])
chk("une tourbe franche (Ic ≥ 3,60, zone 2 de Robertson) est signalée « organique » ; le limon au-dessus et le sable qui la porte ne le sont pas",
    any(x["organique"] for x in lt) and not lt[0]["organique"] and not lt[-1]["organique"] and FR.IC_ORGANIQUE == 3.60
    and all(x["organique"] == (x["Ic"] >= 3.60) for x in lt), [(round(x["Ic"], 2), x["organique"]) for x in lt])

# ================================================================== 8. un essai fin
print("=== 8. Un essai au pas de 2 cm")
pts_f = ESSAIS[FIN]
nat_f = naturelles(pts_f)
r_f = FR.decouper(pts_f, nat_f, NAPPE, NU, coupes=(1.0,), poids=poids_de(nat_f, 2.0, 2.0, 1.0))
ep = [c[1] - c[0] for c in r_f["cellules"]]
limites_nat = [c["z1"] for c in nat_f[:-1]]
fins_cel = [c[1] for c in r_f["cellules"]]
chk(f"{len(pts_f)} mesures → {len(r_f['cellules'])} cellules d'au moins 10 cm (le moteur lit le sol au milieu de tranches de 5 cm)",
    len(r_f["cellules"]) < len(pts_f) / 3 and min(ep) >= 0.05 - 1e-9 and sorted(ep)[len(ep) // 2] >= 0.10 - 1e-9, (len(pts_f), len(ep), min(ep)))
chk("aucune cellule n'est à cheval sur une limite de Robertson : chaque limite de l'écran est une fin de cellule",
    all(min(abs(f - z) for f in fins_cel) < 1e-9 for z in limites_nat), limites_nat)
chk("l'essai au pas de 20 cm garde une cellule par mesure (plus celle que l'assise scinde)",
    len(FR.decouper(ESSAIS[MANCHON], nat_m, NAPPE, NU, coupes=(1.1,))["cellules"]) == len(ESSAIS[MANCHON]) + 1
    and len(FR.decouper(ESSAIS[MANCHON], nat_m, NAPPE, NU)["cellules"]) == len(ESSAIS[MANCHON]))

# ================================================================== 9. un préforage
print("=== 9. Un préforage : la profondeur sans mesure")
PREFORE = essai(((3.0, 2.0, 3.0), (8.0, 9.0, 0.7), (12.0, 3.0, 4.0)), pas=0.02, z0=1.20, phase=0.7)       # première mesure à 1,20 m
nat_p = naturelles(PREFORE)
r_p = FR.decouper(PREFORE, nat_p, NAPPE, NU, coupes=(0.8,), poids=poids_de(nat_p, 1.5, 1.5, 0.8))
l_p = FR.lignes_tableau(r_p["couches"])
chk("la première mesure est à 1,20 m : au-dessus de sa tranche (1,18 m), une couche SANS mesure ni module — l'écran, lui, faisait "
    "remonter sa première couche jusqu'à la surface",
    nat_p[0]["z0"] == 0.0 and r_p["couches"][0]["mesure"] is False and abs(r_p["couches"][0]["z1"] - 1.18) < 1e-9
    and r_p["couches"][0]["M_bas"] is None and abs(r_p["couches"][1]["z0"] - 1.18) < 1e-9 and r_p["cellules"][0][0] == r_p["couches"][0]["z1"]
    and l_p[0] == {"h": 1.18, "type": "—", "qc": 0.0, "rf": 0.0, "M": 0.0, "M_haut": None, "gamma": 19.0, "Ic": None, "sbt": None,
                   "organique": False, "mesure": False}, (r_p["couches"][0], l_p[0]))
k_ecran = k_moteur(profil_lignes(lignes_ecran(PREFORE), "M_bas"), 1.5, 1.5, 0.8, "centre")
k_site = k_moteur(profil_lignes(l_p, "M_bas"), 1.5, 1.5, 0.8, "centre")
chk(f"une semelle assise à 0,80 m, AU-DESSUS de la première mesure — AVANT : k = {k_ecran:.1f} MN/m³, calculé sur 0,40 m de sol que "
    "l'essai n'a pas mesuré ; MAINTENANT : le moteur refuse (profil incomplet), le module de cette couche est à saisir",
    k_ecran and k_ecran > 0 and k_site is None
    and "profil incomplet" in ST.tassement(profil_lignes(l_p, "M_bas"), 1.5, 1.5, Q_KPA, D=0.8, nappe_m=NAPPE, critere=CRIT)["convergence"], (k_ecran, k_site))
r_p2 = FR.decouper(PREFORE, nat_p, NAPPE, NU, coupes=(1.6,), poids=poids_de(nat_p, 1.5, 1.5, 1.6))
l_p2 = FR.lignes_tableau(r_p2["couches"])
e_p2 = FR.ecart_k(r_p2["cellules"], l_p2, poids_de(l_p2, 1.5, 1.5, 1.6))
chk(f"… assise à 1,60 m, sous le préforage : k est calculé, et tient à {100 * abs(e_p2):.1f} % du calcul mesure par mesure",
    e_p2 is not None and abs(e_p2) <= TOL0 + 0.005 and k_moteur(profil_lignes(l_p2, "M_bas"), 1.5, 1.5, 1.6, "centre") is not None, e_p2)
chk("la première mesure d'un préforage ne pèse qu'un pas dans le module de sa couche (pas le mètre vide au-dessus d'elle)",
    abs((FR.mesures(PREFORE, NAPPE, NU)[0]["z"] - FR.mesures(PREFORE, NAPPE, NU)[0]["z0"]) - 0.02) < 1e-9)

# ================================================================== 10. une couche sans module
print("=== 10. Une couche entière sans module")
sans = [(z, qc, (0.0 if 5.3 < z <= 7.1 else fs)) for z, qc, fs in ESSAIS[MANCHON]]          # le manchon muet de 5,4 à 7,0 m
nat_s = naturelles(sans)
vide_s = next(c for c in nat_s if c["M_bas"] is None)
# … sous une semelle de 1 m assise à 1 m : la couche sans module est sous la profondeur d'influence
r_s = FR.decouper(sans, nat_s, NAPPE, NU, coupes=(1.0,), poids=poids_de(nat_s, 1.0, 1.0, 1.0))
l_s = FR.lignes_tableau(r_s["couches"])
e_s = FR.ecart_k(r_s["cellules"], l_s, poids_de(l_s, 1.0, 1.0, 1.0))
chk(f"une couche entière sans module (frottement nul de {vide_s['z0']:.1f} à {vide_s['z1']:.1f} m : pas d'indice Ic) : « complet » faux, sa "
    "ligne porte M = 0, elle n'est pas recoupée",
    r_s["complet"] is False and sum(1 for x in l_s if x["M"] == 0.0 and x["mesure"]) == 1
    and any(abs(c["z0"] - vide_s["z0"]) < 1e-9 and abs(c["z1"] - vide_s["z1"]) < 1e-9 and c["M_bas"] is None for c in r_s["couches"]),
    [(c["z0"], c["z1"], c["M_bas"]) for c in r_s["couches"]])
chk(f"… SOUS la profondeur d'influence d'une semelle de 1 m, elle n'empêche rien : le reste est affiné, et k tient à {100 * abs(e_s or 9):.1f} % "
    "du calcul mesure par mesure", e_s is not None and abs(e_s) <= TOL0 + 0.005
    and k_moteur(profil_lignes(l_s, "M_bas"), 1.0, 1.0, 1.0, "centre") is not None, e_s)
# … sous un radier de 6 × 17 m : il la charge
r_r = FR.decouper(sans, nat_s, NAPPE, NU, coupes=(1.0,), poids=poids_de(nat_s, 6.0, 17.0, 1.0))
l_r = FR.lignes_tableau(r_r["couches"])
chk("… sous un radier qui la CHARGE, l'écart ne se mesure pas (pas de k faux annoncé), et le moteur refuse de calculer",
    FR.ecart_k(r_r["cellules"], l_r, poids_de(l_r, 6.0, 17.0, 1.0)) is None
    and FR.ecart_limites(FR.cellules_tableau(sans, [x["h"] for x in l_r], NAPPE, NU), [x["h"] for x in l_r], poids_de(l_r, 6.0, 17.0, 1.0)) is None
    and k_moteur(profil_lignes(l_r, "M_bas"), 6.0, 17.0, 1.0, "centre") is None)
trou = [(z, qc, (0.0 if abs(z - 4.0) < 0.05 else fs)) for z, qc, fs in ESSAIS[MANCHON]]
nat_o = naturelles(trou)
r_o = FR.decouper(trou, nat_o, NAPPE, NU, coupes=(1.0,), poids=poids_de(nat_o, 1.0, 1.0, 1.0))
chk("UNE mesure sans frottement dans une couche : l'écran l'écarte de sa moyenne, le profil mesure par mesure lui donne le module de "
    "sa couche — le découpage reste complet", r_o["complet"] is True and all(c[2] and c[3] for c in r_o["cellules"])
    and FR.ecart_k(r_o["cellules"], FR.lignes_tableau(r_o["couches"]), poids_de(FR.lignes_tableau(r_o["couches"]), 1.0, 1.0, 1.0)) is not None)

# ================================================================== 11. mutations
print("=== 11. Mutations : chaque règle abîmée fait rougir son contrôle")
PETIT = {VEINE: ESSAIS[VEINE], CROIT: ESSAIS[CROIT]}
G_PETIT = ((1.0, 1.0, 1.0), (2.0, 2.0, 2.2), (0.8, 10.0, 3.0))
base = fidelite(PETIT, G_PETIT)
chk("(le contrôle rejoué sur deux essais et trois fondations tient, avant de l'abîmer)", max(v[0] for v in base.values()) <= TOL0 + 0.005,
    max(v[0] for v in base.values()))
with mute(Q, "affiner", lambda cs, limites, poids, tolerance: limites):
    m = max(v[0] for v in fidelite(PETIT, G_PETIT).values())
    chk(f"mutation « pas d'affinage » : k s'écarte jusqu'à {100 * m:.0f} % du calcul mesure par mesure", m > 0.10, m)
with mute(Q, "TOLERANCE", 0.15):
    m = max(v[0] for v in fidelite(PETIT, G_PETIT).values())
    chk(f"mutation « tolérance de 15 % » : k s'écarte jusqu'à {100 * m:.1f} %", m > TOL0 + 0.005, m)
with mute(Q, "imposer", lambda cs, coupes: []):
    ch = FR.decouper(ESSAIS[CROIT], naturelles(ESSAIS[CROIT]), NAPPE, NU, coupes=(1.5,))["couches"]
    chk("mutation « pas de coupe à l'assise » : une couche chevauche l'assise", any(c["z0"] < 1.47 and c["z1"] > 1.53 for c in ch),
        [(c["z0"], c["z1"]) for c in ch][:4])
with mute(FR, "BORNES", ("M_bas",)):
    m = fidelite({TOURBE: ESSAIS[TOURBE]})[TOURBE]
    chk(f"mutation « affiné sur le module bas seul » : sur la tourbe, k à la borne HAUTE s'écarte de {100 * m[5]:.1f} % (les deux bornes ne "
        "suivent pas la même loi avec la profondeur)", m[5] > TOL0 + 0.005, m)
with mute(FR, "GAMMA_MESURE", 17.0):
    chk("mutation « un autre poids pour la passe 1 » : les mesures ne redonnent plus les couches de l'écran", bool(liens(PETIT)), liens(PETIT)[:1])
with mute(FR, "TETE_MINI", 1e9):
    r_m = FR.decouper(PREFORE, nat_p, NAPPE, NU, coupes=(0.8,), poids=poids_de(nat_p, 1.5, 1.5, 0.8))
    chk("mutation « la première mesure remonte à la surface » : plus de couche sans mesure — le préforage reçoit un module, et k est "
        "calculé sur du sol non mesuré", r_m["couches"][0]["mesure"] is True and r_m["couches"][0]["z0"] == 0.0
        and k_moteur(profil_lignes(FR.lignes_tableau(r_m["couches"]), "M_bas"), 1.5, 1.5, 0.8, "centre") is not None)
with mute(FR, "IC_ORGANIQUE", 9.9):
    lt_m = FR.lignes_tableau(FR.decouper(FRANCHE, nat_t, NAPPE, NU, coupes=(1.0,))["couches"])
    chk("mutation « pas de seuil organique » : la tourbe n'est plus signalée", not any(x["organique"] for x in lt_m))
chk("après les mutations, le module est revenu", Q.TOLERANCE == TOL0 and FR.BORNES == ("M_bas", "M_haut") and FR.GAMMA_MESURE == 19.0
    and FR.TETE_MINI == 0.005 and not liens(PETIT) and max(v[0] for v in fidelite(PETIT, G_PETIT).values()) <= TOL0 + 0.005)

# ================================================================== 12. pureté
print("=== 12. Bibliothèque standard seule")
src = open(os.path.join(RACINE, "sol", "frottement.py"), encoding="utf-8").read()
imports = sorted({ligne.split()[1] for ligne in src.splitlines() if ligne.startswith(("import ", "from "))})
chk(f"sol/frottement.py n'importe que la bibliothèque standard et ses voisins de sol/ ({', '.join(imports)}) : il tourne dans le navigateur",
    imports == [".", "bisect"] and "from . import qc_seul as Q" in src and "from . import theorie as ST" in src and "rigidite" not in src.split('"""')[2], imports)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
