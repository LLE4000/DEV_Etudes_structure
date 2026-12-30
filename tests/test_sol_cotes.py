# -*- coding: utf-8 -*-
"""L'assise saisie en COTE (sol/cotes.py) : chaque sondage calculé à SA profondeur d'assise.

  1. La copie NOMMÉE : à profondeurs égales, ``cotes.resultats`` rend ce que rend le moteur (rigidite.resultats_profil),
     clé pour clé — sondages écartés, incalculables, profils trop courts, plafond 6·B, pression nette nulle compris.
  2. À profondeurs DIFFÉRENTES : chaque sondage est celui du moteur, seul, à sa profondeur ; l'enveloppe et le zonage
     sont ceux de l'ensemble.
  3. ``profondeur`` : terrain − assise ; rien si l'assise est au-dessus du terrain.
  4. AVANT / MAINTENANT : quatre sondages dont les terrains s'étagent sur 38 cm, une dalle à une seule cote.
  5. Mutations : le source de sol/cotes.py abîmé règle par règle, chaque contrôle rejoué sur le module muté.
  6. Bibliothèque standard seule.

    python3 tests/test_sol_cotes.py
"""
import copy
import os
import sys
import types

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from sol import cotes as CO  # noqa: E402
from sol import rigidite as R  # noqa: E402
from sol import theorie as ST  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:400]}"))


def fondation(sondages, **kw):
    """Une fondation du moteur : ``sondages`` = [[(h, M, gamma, M_haut ou None), …], …]."""
    f = R.nouvelle_fondation("T")
    f["sondages"] = []
    for i, couches in enumerate(sondages, start=1):
        s = R.nouveau_sondage(i, f"S{i}", premiere_couche=False)
        for h, m, g, mh in couches:
            c = R.nouvelle_couche(h=h, M=m, gamma=g)
            c["M_haut"] = mh
            s["couches"].append(c)
        f["sondages"].append(s)
    f.update(kw)
    return R.normaliser(f)


def sans_ajouts(res):
    """Le résultat de cotes.resultats, sans ce qu'il AJOUTE à celui du moteur (``assises``, ``D`` de chaque sondage)."""
    out = {k: v for k, v in res.items() if k != "assises"}
    out["resultats"] = [{k: v for k, v in r.items() if k != "D"} for r in res["resultats"]]
    return out


MOU = [(1.5, 4.0, 17.0, 6.0), (3.0, 12.0, 18.0, 20.0), (10.0, 40.0, 20.0, 70.0)]
RAIDE = [(2.0, 25.0, 19.0, 45.0), (12.0, 60.0, 20.0, None)]
MIXTE = [(0.8, 8.0, 18.0, None), (1.2, 3.0, 16.0, 5.0), (4.0, 30.0, 19.5, 50.0), (9.0, 80.0, 21.0, 120.0)]
SANS_MODULE = [(5.0, 0.0, 19.0, None), (5.0, 0.0, 19.0, None)]                 # écarté : aucune couche ne porte de module
TROUE = [(2.0, 10.0, 18.0, None), (1.0, 0.0, 18.0, None), (10.0, 30.0, 19.0, None)]   # incalculable : une couche sans module sous l'assise
COURT = [(1.0, 10.0, 18.0, None), (2.0, 20.0, 19.0, 30.0)]                  # trop court : le profil s'épuise
CAS = [
    ("un sondage", fondation([MOU])),
    ("deux sondages", fondation([MOU, RAIDE])),
    ("quatre sondages, angle", fondation([MOU, RAIDE, MIXTE, MOU], position="angle")),
    ("nappe à 1,5 m", fondation([MOU, MIXTE], nappe_active=True, nappe=1.5)),
    ("radier de 6 × 17 m à 2,25 m", fondation([MOU, RAIDE, MIXTE], B=6.0, L=17.0, D=2.25, q=60.0)),
    ("un sondage écarté", fondation([MOU, SANS_MODULE, RAIDE])),
    ("tous écartés", fondation([SANS_MODULE, SANS_MODULE])),
    ("un sondage incalculable", fondation([MOU, TROUE], D=0.5)),
    ("un profil trop court", fondation([COURT, RAIDE], B=3.0, L=3.0)),
    ("écarté, incalculable et court ensemble", fondation([SANS_MODULE, TROUE, COURT, MIXTE], B=2.5, L=4.0, D=0.6, critere=10)),
    ("pression nette nulle", fondation([MOU, RAIDE], D=4.0, q=40.0)),
    ("pression brute", fondation([MOU, RAIDE], D=4.0, q=40.0, q_net=False)),
    ("B et L échangés, milieu du grand côté", fondation([MIXTE, RAIDE], B=5.0, L=2.0, position="bord_long")),
    ("assise au terrain naturel", fondation([MOU, MIXTE], D=0.0)),
    ("un sondage sans module haut (valeur unique)", fondation([[(15.0, 30.0, 19.0, None)]])),
    ("semelle filante très chargée : le plafond 6·B", fondation([RAIDE, MOU], B=1.0, L=50.0, q=2000.0, critere=10)),
]

# ---------------------------------------------------------------- les contrôles, rejouables sur un module muté
f4 = fondation([MOU, RAIDE, MIXTE, MOU], B=2.0, L=3.0, D=1.0)
D4 = [1.0, 1.38, 0.62, 2.2]
SEULS = [R.resultats_profil(dict(copy.deepcopy(f4), D=d, sondages=[s])) for s, d in zip(f4["sondages"], D4)]
FC = fondation([COURT, RAIDE, COURT], B=3.0, L=3.0)


def liens(mod):
    """Les fondations pour lesquelles, à profondeurs égales, ``mod.resultats`` ne rend PAS le dictionnaire du moteur."""
    out = []
    for nom, f in CAS:
        attendu = R.resultats_profil(copy.deepcopy(f))
        rendu = mod.resultats(copy.deepcopy(f), [f["D"]] * len(f["sondages"]))
        if sans_ajouts(rendu) != attendu:
            out.append((nom, [k for k in attendu if sans_ajouts(rendu).get(k) != attendu[k]]))
        elif rendu["assises"] != [f["D"]] * len(f["sondages"]) or any(r["D"] != f["D"] for r in rendu["resultats"]):
            out.append((nom, "assises"))
    return out


def fautes(mod):
    """Ce que ``mod.resultats`` rend de faux à profondeurs DIFFÉRENTES : chaque sondage doit être celui du moteur, seul, à
    sa profondeur ; les lignes SCIA, l'enveloppe, le zonage et le conseil des profils trop courts, ceux de l'ensemble."""
    out = []
    r4 = mod.resultats(copy.deepcopy(f4), D4)
    if not all({k: v for k, v in r.items() if k not in ("index", "D")} == {k: v for k, v in s["resultats"][0].items() if k != "index"}
               for r, s in zip(r4["resultats"], SEULS)) or [r["index"] for r in r4["resultats"]] != [0, 1, 2, 3] or [r["D"] for r in r4["resultats"]] != D4:
        out.append("chaque sondage à sa profondeur")
    if r4["scia"] != [s["scia"][0] for s in SEULS]:
        out.append("lignes SCIA")
    ks = [x for s in SEULS for x in (s["scia"][0]["k_bas"], s["scia"][0]["k_haut"])]
    if r4["enveloppe"] != {"libelle": "Enveloppe tous sondages", "unique": False, "k_min": min(ks), "k_max": max(ks)}:
        out.append("enveloppe")
    if (not all(z["k_bas"] == min(s["zonage"][j]["k_bas"] for s in SEULS) and z["k_haut"] == max(s["zonage"][j]["k_haut"] for s in SEULS)
                for j, z in enumerate(r4["zonage"])) or [z["position"] for z in r4["zonage"]] != list(ST.POSITIONS)):
        out.append("zonage")
    rc = mod.resultats(copy.deepcopy(FC), [0.5, 1.0, 1.8])
    if rc["courts"] is None or rc["courts"]["noms"] != ["S1", "S3"] or abs(rc["courts"]["profondeur_conseillee_tn"] - 9.3) > 1e-9 or rc["courts"]["profondeur_conseillee"] != 7.5:
        out.append("profils trop courts")
    return out


def profondeurs_fausses(mod):
    out = []
    if not (mod.profondeur(80.72, 78.5) == 2.22 and mod.profondeur(80.9, 78.5) == 2.4 and mod.profondeur(-1.25, -3.0) == 1.75 and mod.profondeur(5.0, 5.0) == 0.0):
        out.append("terrain − assise")
    if not (mod.profondeur(78.0, 78.5) is None and mod.profondeur(0.0, 0.001) is None):
        out.append("assise au-dessus du terrain")
    return out


# ================================================================== 1. la copie nommée
print("=== 1. À profondeurs égales : le résultat du moteur, clé pour clé")
chk(f"{len(CAS)} fondations (un à quatre sondages ; écartés, incalculables, profils trop courts, plafond 6·B, pression nette nulle, B et L échangés, "
    "nappe) : « cotes.resultats » rend le dictionnaire de « rigidite.resultats_profil », clé pour clé ; il y ajoute les profondeurs", not liens(CO), liens(CO))
TOUS = [R.resultats_profil(f) for _, f in CAS]
chk("… et ces fondations couvrent chaque branche de l'assemblage : sondage écarté, incalculable, profil épuisé, plafond 6·B, enveloppe unique, "
    "enveloppe en fourchette, enveloppe partielle (« des n sondages calculés sur m »), aucun résultat, aucune enveloppe",
    any(r["ecartes"] for r in TOUS) and any(r["incalculables"] for r in TOUS) and any(not r["resultats"] for r in TOUS)
    and any("épuisé" in x["convergence"] for r in TOUS for x in r["resultats"]) and any("plafond" in x["convergence"] for r in TOUS for x in r["resultats"])
    and any((r["enveloppe"] or {}).get("unique") is True for r in TOUS) and any((r["enveloppe"] or {}).get("unique") is False for r in TOUS)
    and any("calculés sur" in (r["enveloppe"] or {}).get("libelle", "") for r in TOUS) and any(r["resultats"] and r["enveloppe"] is None for r in TOUS),
    [(len(r["resultats"]), len(r["ecartes"]), len(r["incalculables"]), bool(r["courts"]), (r["enveloppe"] or {}).get("unique")) for r in TOUS])
try:
    CO.resultats(CAS[1][1], [1.0])
    refus = ""
except ValueError as e:
    refus = str(e)
chk("une profondeur par sondage, ni plus ni moins : sinon un refus qui le dit", "une profondeur d'assise par sondage" in refus, refus)

# ================================================================== 2. à profondeurs différentes
print("=== 2. À profondeurs différentes : chaque sondage à la sienne")
r4 = CO.resultats(copy.deepcopy(f4), D4)
chk("quatre sondages à 1,00 / 1,38 / 0,62 / 2,20 m : chacun est celui du MOTEUR, seul, à sa profondeur (mêmes zones, même k, même tassement, même "
    "profondeur d'influence) ; les lignes SCIA, l'enveloppe et le zonage sont ceux de l'ensemble ; des profils trop courts à des profondeurs "
    "différentes : le conseil « D + 2,5·B sous le terrain » prend l'assise la plus profonde d'entre eux (1,8 + 7,5 = 9,3 m)", not fautes(CO), fautes(CO))
ks = [x for s in SEULS for x in (s["scia"][0]["k_bas"], s["scia"][0]["k_haut"])]
chk(f"l'enveloppe de l'ensemble : k = {min(ks):.2f} à {max(ks):.2f} MN/m³", r4["enveloppe"]["k_min"] == min(ks) and r4["enveloppe"]["k_max"] == max(ks))
k_meme = R.resultats_profil(copy.deepcopy(f4))["scia"]
chk(f"… et ce n'est PAS le résultat à profondeur commune : pour S4, k bas = {r4['scia'][3]['k_bas']:.2f} MN/m³ à 2,20 m, {k_meme[3]['k_bas']:.2f} à 1,00 m",
    abs(r4["scia"][3]["k_bas"] / k_meme[3]["k_bas"] - 1.0) > 0.02 and r4["scia"][0] == k_meme[0], (r4["scia"][3], k_meme[3]))

# ================================================================== 3. la profondeur
print("=== 3. « profondeur » : terrain − assise")
chk("terrain à 80,72, assise à 78,50 : 2,22 m (au millimètre, sans queue de virgule flottante) ; une assise AU-DESSUS du terrain : pas de "
    "profondeur (la fondation ne serait pas dans le sol)", not profondeurs_fausses(CO), profondeurs_fausses(CO))

# ================================================================== 4. avant, maintenant
print("=== 4. Quatre sondages, des terrains étagés sur 38 cm, une dalle à UNE cote")
# le sol : 2,6 m de limon mou sur du sable ; la limite est à la même COTE partout (77,90), les terrains de 80,52 à 80,90
TERRAINS = [80.72, 80.55, 80.90, 80.52]
ASSISE = 78.50
sondages = [[(round(t - 77.90, 2), 3.0, 18.0, 4.5), (12.0, 30.0, 20.0, 45.0)] for t in TERRAINS]
fa = fondation(sondages, B=6.3, L=17.5, D=round(TERRAINS[0] - ASSISE, 2), q=60.0)
avant = R.resultats_profil(copy.deepcopy(fa))
Dn = [CO.profondeur(t, ASSISE) for t in TERRAINS]
apres = CO.resultats(copy.deepcopy(fa), Dn)
ec = [apres["scia"][i]["k_bas"] / avant["scia"][i]["k_bas"] - 1.0 for i in range(4)]
cotes_avant = ", ".join(f"{t - fa['D']:.2f}" for t in TERRAINS)       # (hors de la phrase : python 3.11 relit aussi cette suite)
chk(f"AVANT (une profondeur commune, {fa['D']:g} m sous CHAQUE terrain) : la dalle serait à la cote "
    f"{cotes_avant} selon le sondage ; MAINTENANT (assise à {ASSISE:g}) : {', '.join(f'{d:g}' for d in Dn)} m — "
    f"k bas change de {', '.join(f'{100 * e:+.0f} %' for e in ec)}",
    Dn == [2.22, 2.05, 2.4, 2.02] and abs(ec[0]) < 1e-12 and max(abs(e) for e in ec[1:]) > 0.03, ec)
chk(f"… l'enveloppe passe de {avant['enveloppe']['k_min']:.2f}–{avant['enveloppe']['k_max']:.2f} à {apres['enveloppe']['k_min']:.2f}–"
    f"{apres['enveloppe']['k_max']:.2f} MN/m³", apres["enveloppe"] != avant["enveloppe"], (avant["enveloppe"], apres["enveloppe"]))

# ================================================================== 5. mutations
print("=== 5. Mutations : chaque règle abîmée fait rougir son contrôle")
SOURCES = {nom: open(os.path.join(RACINE, "sol", nom + ".py"), encoding="utf-8").read() for nom in ("rigidite", "cotes")}


def mutant(ancien, nouveau):
    """sol/cotes.py où ``ancien`` devient ``nouveau``, chargé comme un module à part. ``ancien`` est écrit UNE fois : là, ou dans
    sol/rigidite.py, dont ``conclure`` assemble l'enveloppe, les profils trop courts et le zonage (30/12/2026)."""
    assert sum(source.count(ancien) for source in SOURCES.values()) == 1, (ancien, [source.count(ancien) for source in SOURCES.values()])
    mods = {}
    for nom, source in SOURCES.items():
        mods[nom] = types.ModuleType(f"sol.{nom}_mutant")
        mods[nom].__package__ = "sol"
        exec(compile(source.replace(ancien, nouveau), f"sol/{nom}.py (muté)", "exec"), mods[nom].__dict__)
    mods["cotes"].R = mods["rigidite"]
    return mods["cotes"]


MUTATIONS = [
    ("tous les sondages à la profondeur de la fondation", "dict(f, D=d, sondages=[s])", 'dict(f, D=f["D"], sondages=[s])', fautes, "chaque sondage à sa profondeur"),
    ("l'enveloppe sans les k hauts", ' + [r["zones"][pos]["k_haut_MNm3"] for r in resultats]', "", fautes, "enveloppe"),
    ("le zonage au plus GRAND k bas", 'min(v["k_bas_MNm3"] for v in vals)', 'max(v["k_bas_MNm3"] for v in vals)', fautes, "zonage"),
    ("le conseil des profils courts à la profondeur de la fondation", 'lambda courts: max(r["D"] for r in courts)', 'lambda courts: out["parametres"]["D"]', fautes, "profils trop courts"),
    ("les lignes SCIA du premier sondage seulement", 'out["scia"] = [x for part in parts for x in part["scia"]]', 'out["scia"] = list(parts[0]["scia"])', fautes, "lignes SCIA"),
    ("une enveloppe toujours dite « tous sondages »", "if not (ecartes or n_inc)", "if True", liens, "un sondage écarté"),
    ("les sondages incalculables oubliés", 'out["incalculables"] = [n for part in parts for n in part["incalculables"]]', 'out["incalculables"] = []', liens, "un sondage incalculable"),
    ("pas de refus au-dessus du terrain", "return d if d >= 0 else None", "return d", profondeurs_fausses, "assise au-dessus du terrain"),
    ("la profondeur sans arrondi", "d = round(float(terrain) - float(assise), 3)", "d = float(terrain) - float(assise)", profondeurs_fausses, "terrain − assise"),
]
for quoi, ancien, nouveau, controle, attendu in MUTATIONS:
    rouges = [x[0] if isinstance(x, tuple) else x for x in controle(mutant(ancien, nouveau))]
    chk(f"mutation « {quoi} » : le contrôle « {attendu} » rougit", attendu in rouges, rouges)
chk("le module d'origine, lui, passe ces mêmes contrôles", not liens(CO) and not fautes(CO) and not profondeurs_fausses(CO))

# ================================================================== 6. pureté
print("=== 6. Bibliothèque standard seule")
src = open(os.path.join(RACINE, "sol", "cotes.py"), encoding="utf-8").read()
imports = sorted({ligne.split()[1] for ligne in src.splitlines() if ligne.startswith(("import ", "from "))})
chk(f"sol/cotes.py n'importe que ses voisins de sol/ ({', '.join(imports)}) : il tourne dans le navigateur", imports == ["."], imports)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
