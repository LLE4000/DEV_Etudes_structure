# -*- coding: utf-8 -*-
"""La lecture d'un essai de sol AVANT l'analyseur de l'écran (sol/lecture.py, second audit du 23/12/2026) : l'unité écrite est lue
et convertie, une unité inconnue refusée, l'absence d'unité dite ; une colonne n'est plus prise pour une autre par le début de
son titre ; une nappe mesurée à 0,00 m reste 0,00 m.

LE RECALCUL QUI FAIT FOI (refait par ``k_main``, sans rien lire du module) — semelle B = L = 2 m, D = 1 m, q = 200 kPa, nappe à
3 m ; 60 mesures au pas de 0,20 m, qc = 2,0 + 0,1·z MPa ; M = 1,5·qc (borne basse) et 2,25·qc (borne haute) :

    q_net = 200 − 19 × 1 = 181 kPa ; Δσ(z) = q_net · 4·I(1 ; 1 ; z), I sous l'angle d'un rectangle (forme de Holl) :
        I = [m·n/r · (1/(1 + m²) + 1/(1 + n²)) + atan(m·n/r)] / 2π, m = b/z, n = l/z, r = √(m² + n² + 1)
    w = Σ Δσ·dz / M(1 + z), arrêté à la première tranche au-delà de B où Δσ ≤ 0,20·σ'v0 ; k = q_net / w
    → k = 1,83 à 2,74 MN/m³ (le module, tranches de 5 cm et couches à 2 % : 1,85 à 2,78).

Les unités, à la main : 1 kg/cm² = 9,80665 N / 10⁻⁴ m² = 98 066,5 Pa = 0,0980665 MPa ; 1 bar = 0,1 MPa ; 1 t/m² = 9 806,65 Pa =
0,00980665 MPa ; 1 MN/m² = 1 N/mm² = 1 MPa ; 1 kN/m² = 1 kPa. Le MÊME essai, écrit dans l'une ou l'autre, donne le même k.
Avant : × 10,2 en kg/cm², × 10 en bar, × 102 en t/m², × 1 000 en kPa, sans un mot.

Le rapport de frottement : Rf = fs / qc, en % — qc = 2 MPa et Rf = 3 % font fs = 60 kPa (lu 3 kPa avant, sous « Friction ratio »).

    /usr/bin/python3.12 tests/test_sol_lecture.py
"""
import contextlib
import copy
import json
import math
import os
import random
import re
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import routeur as RT  # noqa: E402
from api_web import sol as M  # noqa: E402
from sol import imports as SI  # noqa: E402
from sol import lecture as L  # noqa: E402
from sol import rigidite as R  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:600]}"))


@contextlib.contextmanager
def mute(module, nom, valeur):
    avant = getattr(module, nom)
    setattr(module, nom, valeur)
    try:
        yield
    finally:
        setattr(module, nom, avant)


def texte(h):
    t = re.sub(r"<[^>]+>", " ", h)
    return re.sub(r"\s+", " ", t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&#x27;", "'").replace("&quot;", '"')
                  .replace(C.NBSP, " ")).strip()


def req(**k):
    return json.loads(RT.traiter(json.dumps(k)))


def mod(etat, chemin, valeur):
    return req(module="sol", action="modifier", etat=copy.deepcopy(etat), chemin=[str(c) for c in chemin], valeur=valeur)


NEUF = req(module="sol", action="nouveau")["etat"]

# ================================================================== le recalcul à la main, et l'essai écrit dans chaque unité
UNITES = {"MPa": 1.0, "MN/m²": 1.0, "N/mm²": 1.0, "kPa": 1.0e-3, "kN/m²": 1.0e-3, "bar": 0.1, "kg/cm²": 0.0980665, "t/m²": 0.00980665}   # en MPa


def holl(b, l, z):
    m, n = b / z, l / z
    r = math.sqrt(m * m + n * n + 1.0)
    return (m * n / r * (1.0 / (1.0 + m * m) + 1.0 / (1.0 + n * n)) + math.atan(m * n / r)) / (2.0 * math.pi)


def k_main(qc_de, a, B=2.0, L_=2.0, D=1.0, q=200.0, nappe=3.0, pas=0.2, dz=0.005):
    """k (MN/m³) au centre : Σ Δσ·dz/M, M = a·qc ; ``qc_de`` : la pointe à la profondeur de la mesure la plus proche."""
    qn, w, z = q - 19.0 * D, 0.0, 0.0
    while z < 6.0 * B:
        zm = z + dz / 2.0
        t = D + zm
        ds = qn * 4.0 * holl(B / 2.0, L_ / 2.0, zm)
        w += ds * dz / (a * qc_de(max(pas, round(t / pas) * pas)) * 1000.0)
        z += dz
        if z >= B and ds <= 0.2 * (19.0 * t - max(0.0, t - nappe) * 9.81):
            break
    return qn / w / 1000.0


def fr(x):
    return f"{x:.7g}".replace(".", ",")


def tableau(titres, colonnes, sep=";", unites=None):
    lignes = [sep.join(titres)] + ([sep.join(unites)] if unites else [])
    return "\n".join(lignes + [sep.join(fr(v) for v in ligne) for ligne in zip(*colonnes)]) + "\n"


def gef(Z, QC, u="MPa", fs=None, ufs="MPa", rf=None, nappe=None, z_u="m", vide=None):
    """Un fichier GEF : qc dans l'unité ``u``, fs (kPa) écrit dans ``ufs``, Rf en % ; ``vide`` : le rang d'une mesure absente."""
    cols = [(1, z_u, "Sondeerlengte", 1), (2, u, "Conusweerstand", 2)]
    vals = [[z / {"m": 1.0, "cm": 0.01}[z_u] for z in Z], [q / UNITES.get(u, 1.0) for q in QC]]
    if fs:
        cols.append((3, ufs, "Wrijvingsweerstand", 3))
        vals.append([f / 1000.0 / UNITES.get(ufs, 1.0) for f in fs])
    if rf:
        cols.append((len(cols) + 1, "%", "Wrijvingsgetal", 4))
        vals.append(rf)
    tete = ["#GEFID= 1, 1, 0", f"#COLUMN= {len(cols)}"] + ["#COLUMNINFO= " + ", ".join(map(str, c)) for c in cols]
    tete += ["#COLUMNSEPARATOR= ;", "#RECORDSEPARATOR= !", "#COLUMNVOID= 2, -9999.0"] + ([f"#MEASUREMENTVAR= 14, {nappe:.2f}, m, Grondwaterstand"] if nappe is not None else [])
    lignes = []
    for i, li in enumerate(zip(*vals)):
        ch = [f"{v:.7g}" for v in li]
        if i == vide:
            ch[1] = "-9999.0"
        lignes.append(";".join(ch) + "!")
    return "\n".join(tete + ["#EOH="] + lignes) + "\n"


def lire(texte_, nom=None, mods=()):
    """L'essai passé par l'écran — collé, ou un fichier ``nom`` — ; (réponse de l'import, essai en attente)."""
    e = NEUF
    for ch, v in mods:
        e = mod(e, ch, v)["etat"]
    r = mod(e, ["sondages", 0, "fichier"], {"nom": nom, "texte": texte_}) if nom else mod(e, ["sondages", 0, "colle"], texte_)
    return r, r["etat"]["fondations"][0]["sondages"][0]["import"]


def k_de(texte_, nom=None, mods=()):
    """[k bas, k haut] de l'essai versé au tableau (la page que reprend un autre module) ; None s'il est refusé."""
    r, imp = lire(texte_, nom, mods)
    if imp is None:
        return None
    return M.page_resultats(mod(r["etat"], ["sondages", 0, "import", "valider"], 1)["etat"])["k"]


def meme(a, b, tol=1e-3):
    return bool(a and b) and all(abs(x - y) <= tol * abs(y) + 0.0051 for x, y in zip(a, b))     # (k est rendu au centième)


Z = [round(0.2 * i, 2) for i in range(1, 61)]
QC = [2.0 + 0.1 * z for z in Z]
Q200 = ((["D"], "1"), (["q"], "200"))
COTE = [52.4 - z for z in Z]
QT = [5.0 + 2.0 * z for z in Z]
PORTEURS = {                       # le même essai, dans l'unité u : quatre façons de le donner
    "collé": lambda u: (tableau(["Profondeur (m)", f"qc ({u})"], [Z, [q / UNITES[u] for q in QC]]), None),
    "CSV": lambda u: (tableau(["Profondeur [m]", f"qc [{u}]"], [Z, [q / UNITES[u] for q in QC]]), "essai.csv"),
    "GEF": lambda u: (gef(Z, QC, u, vide=7), "essai.gef"),
    "laboratoire": lambda u: (tableau(["D", "TAW / DNG", "qc", "Qt"], [Z, COTE, [q / UNITES[u] for q in QC], QT], "\t", ["m", "m", u, "KN"]), None)}

print("=== 1. Le même essai, écrit en huit unités et donné de quatre façons : le même k")
main = [k_main(lambda t: 2.0 + 0.1 * t, a) for a in (1.5, 2.25)]
ref = k_de(PORTEURS["collé"]("MPa")[0], None, Q200)
chk(f"le recalcul à la main : k = {main[0]:.2f} à {main[1]:.2f} MN/m³ ; le module, qc écrit en MPa : {ref[0]:.2f} à {ref[1]:.2f} (tranches de 5 cm, "
    "couches à 2 %)", all(abs(a / b - 1) < 0.02 for a, b in zip(ref, main)) and abs(main[0] - 1.83) < 0.01 and abs(main[1] - 2.74) < 0.01, (main, ref))
for porteur, faire in PORTEURS.items():
    ks = {u: k_de(*faire(u), Q200) for u in UNITES}
    chk(f"{porteur} : qc en {', '.join(UNITES)} — k = {ref[0]:.2f} à {ref[1]:.2f} MN/m³ dans chaque unité (avant : × 10,2 en kg/cm², × 10 en bar, × 102 en t/m², "
        "× 1 000 en kPa)", all(meme(k, ref) for k in ks.values()), ks)
chk("… et l'unité est dite, dans l'aperçu puis à la source du sondage : « qc en kg/cm², converti en MPa » ; écrite en MPa, rien n'est ajouté",
    "60 points de 0,20 à 12,00 m · qc en kg/cm², converti en MPa" in texte(lire(PORTEURS["collé"]("kg/cm²")[0])[0]["donnees"])
    and lire(PORTEURS["GEF"]("kPa")[0], "e.gef")[1]["source"].endswith(" · qc en kPa, converti en MPa")
    and "Source : Tableau collé — 60 points · qc en bar, converti en MPa" in texte(mod(lire(PORTEURS["collé"]("bar")[0])[0]["etat"], ["sondages", 0, "import", "valider"], 1)["donnees"])
    and lire(PORTEURS["collé"]("MPa")[0])[1]["source"] == "Tableau collé — 60 points" and lire(PORTEURS["laboratoire"]("MPa")[0])[1]["source"] == "Tableau collé — 60 points",
    lire(PORTEURS["collé"]("kg/cm²")[0])[1]["source"])

# la relation générale — k ne dépend pas de l'unité — balayée : des essais, des fondations, des nappes tirés
rng = random.Random(24122026)
fautes, n = [], 0
for _ in range(14):
    q0, pente, palier = rng.uniform(0.3, 12.0), rng.uniform(0.0, 0.8), rng.uniform(0.3, 3.0)
    qcs = [(q0 + pente * z) * (palier if 3.0 < z < 5.0 else 1.0) for z in Z]
    rfs = [rng.choice((0.6, 1.5, 3.0, 6.0))] * len(Z)
    fss = [r_ * q * 10.0 for r_, q in zip(rfs, qcs)] if rng.random() < 0.6 else None
    m_ = ((["B"], fr(rng.uniform(0.6, 8))), (["D"], fr(round(rng.uniform(0.4, 2.0), 1))), (["q"], fr(rng.uniform(80, 300))), (["nappe"], fr(rng.uniform(0.5, 6))))
    k0 = k_de(tableau(["Profondeur (m)", "qc (MPa)"] + (["fs (kPa)"] if fss else []), [Z, qcs] + ([fss] if fss else [])), None, m_)
    u, uf = rng.choice(list(UNITES)), rng.choice(list(UNITES))
    cols = [Z, [q / UNITES[u] for q in qcs]] + ([[f / 1000.0 / UNITES[uf] for f in fss]] if fss else [])
    for t_, nom in ((tableau(["Profondeur (m)", f"qc ({u})"] + ([f"fs ({uf})"] if fss else []), cols), None),
                    (tableau(["Profondeur", "qc"] + (["fs"] if fss else []), cols, unites=["m", u] + ([uf] if fss else [])), "x.txt"),
                    (gef(Z, qcs, u, fss, uf), "x.gef")):
        n += 1
        k = k_de(t_, nom, m_)
        if not meme(k, k0, 2e-3):
            fautes.append((u, uf, nom, k0, k))
chk(f"{n} essais tirés (pointe, palier, frottement, semelle, nappe), qc et fs chacun dans une unité au hasard, collés, en TXT avec une ligne d'unités, en GEF : "
    "le k de l'essai écrit en MPa et kPa", not fautes and n == 42, fautes[:3])

print("\n=== 2. Le frottement et la profondeur : leurs unités aussi")
SABLE = [10.0] * 60
k_fs = k_de(tableau(["Profondeur (m)", "qc (MPa)", "fs (kPa)"], [Z, SABLE, [70.0] * 60]), None, Q200)
ks = {u: k_de(tableau(["Profondeur (m)", "qc (MPa)", f"fs ({u})"], [Z, SABLE, [0.070 / UNITES[u]] * 60]), None, Q200) for u in UNITES}
chk(f"fs en {', '.join(UNITES)} (sable, qc 10 MPa, fs 70 kPa) : k = {k_fs[0]:.2f} à {k_fs[1]:.2f} MN/m³ dans chaque unité (avant, en MPa : 22,01 à 76,74)",
    abs(k_fs[0] - 18.47) < 0.02 and abs(k_fs[1] - 41.47) < 0.02 and all(meme(k, k_fs) for k in ks.values()), ks)
ks = {u: k_de(gef(Z, SABLE, "MPa", [70.0] * 60, u), "s.gef", Q200) for u in UNITES}
chk("… en GEF, où la norme écrit fs en MPa : de même ; fs en kPa ou en MPa n'y appelle aucun mot, en bar il est dit",
    all(meme(k, k_fs) for k in ks.values()) and all("·" not in lire(gef(Z, SABLE, "MPa", [70.0] * 60, u), "s.gef")[1]["source"] for u in ("MPa", "kPa"))
    and lire(gef(Z, SABLE, "MPa", [70.0] * 60, "bar"), "s.gef")[1]["source"].endswith("fs en bar, converti en kPa"), ks)
chk("la profondeur en cm (titre d'un tableau, #COLUMNINFO d'un GEF) : convertie, et dite",
    all(i is not None and i["points"][10][0] == 2.2 and "profondeur en cm, convertie en m" in i["source"] for i in
        (lire(tableau(["Profondeur (cm)", "qc (MPa)"], [[100 * z for z in Z], QC]))[1], lire(gef(Z, QC, z_u="cm"), "s.gef")[1])))

print("\n=== 3. Une unité inconnue est refusée avec son nom ; rien d'écrit : c'est dit, et contrôlé aux bornes d'un cône")
fautes = []
for quoi, t_, nom, mot in (
        ("qc en psi, collé", tableau(["Profondeur (m)", "qc (psi)"], [Z, QC]), None, "unité de qc non reconnue : « psi »"),
        ("qc en tsf, ligne d'unités", tableau(["Profondeur", "qc"], [Z, QC], unites=["m", "tsf"]), None, "« tsf »"),
        ("qc en lb/ft², CSV", tableau(["Profondeur (m)", "qc (lb/ft²)"], [Z, QC]), "s.csv", "« lb/ft² »"),
        ("qc en psi, laboratoire", tableau(["D", "TAW", "qc", "Qt"], [Z, COTE, QC, QT], "\t", ["m", "m", "psi", "KN"]), "labo.txt", "« psi »"),
        ("qc en psi, GEF", gef(Z, QC, "psi"), "s.gef", "« psi »"),
        ("qc en kN, GEF", gef(Z, QC, "kN"), "s.gef", "« kN »"),
        ("fs en psi", tableau(["Profondeur (m)", "qc (MPa)", "fs (psi)"], [Z, QC, QC]), None, "unité de fs non reconnue : « psi »"),
        ("profondeur en pieds", tableau(["Depth (ft)", "qc (MPa)"], [Z, QC]), None, "unité de la profondeur non reconnue : « ft »"),
        ("Rf sans dimension", tableau(["Profondeur (m)", "qc (MPa)", "Rf (-)"], [Z, QC, QC]), None, "unité de Rf non reconnue : « - »"),
        ("Qt en kN, sans qc", tableau(["Profondeur (m)", "Qt (kN)"], [Z, QT]), None, "« Qt (kN) » n'est pas une pression"),
        ("Qt en kN, sans qc, fichier", tableau(["Profondeur (m)", "Qt (kN)"], [Z, QT]), "s.csv", "« Qt (kN) » n'est pas une pression")):
    r, imp = lire(t_, nom)
    dit = (r["message"] or "").replace(C.NBSP, " ") if nom else texte(r["donnees"])
    if imp is not None or mot not in dit or (nom and r["etat"] != NEUF):
        fautes.append((quoi, dit[:200] if nom else dit[dit.find("illisible") - 20:][:200]))
chk("une unité que le module ne connaît pas (psi, tsf, lb/ft², pieds, un effort pour qc) est REFUSÉE avec son nom, dans les quatre façons de donner un essai ; "
    "rien n'est versé ; le nom de l'unité ne se coupe pas de ses guillemets", not fautes
    and f"«{C.NBSP}psi{C.NBSP}»" in lire(tableau(["Profondeur (m)", "qc (psi)"], [Z, QC]), "s.csv")[0]["message"], fautes)
chk("… sauf si l'autre mesure suffit : fs en psi à côté de Rf en % — fs est tiré de Rf, et c'est dit",
    (lambda i: i is not None and i["source"].endswith("· fs = Rf × qc") and abs(i["points"][10][2] - 0.02 * 2.22e3) < 1e-6)(
        lire(tableau(["Profondeur (m)", "qc (MPa)", "fs (psi)", "Rf (%)"], [Z, QC, QC, [2.0] * 60]))[1]))
sans = tableau(["Profondeur", "qc", "fs"], [Z, QC, [20.0 * q for q in QC]])
brut = "\n".join(f"{fr(z)};{fr(q)}" for z, q in zip(Z, QC))
chk("aucune unité écrite : l'aperçu le dit — « qc pris en MPa, fs en kPa » ; deux colonnes sans titre, « qc pris en MPa » ; un GEF sans unité, « qc pris en MPa, "
    "fs en MPa » — et rien d'autre ne change", lire(sans)[1]["source"].endswith("· qc pris en MPa, fs en kPa")
    and lire(brut)[1]["source"] == "Tableau collé — 60 points · qc pris en MPa" and lire(gef(Z, QC, "", [44.0] * 60, ""), "s.gef")[1]["source"].endswith("· qc pris en MPa, fs en MPa")
    and "60 points de 0,20 à 12,00 m · qc pris en MPa, fs en kPa" in texte(lire(sans)[0]["donnees"]) and lire(brut)[1]["points"] == [[z, q, None] for z, q in zip(Z, [round(q, 2) for q in QC])],
    (lire(sans)[1]["source"], lire(brut)[1]["source"]))
ecrit = {"qc écrit en kPa": tableau(["Profondeur", "qc"], [Z, [1000 * q for q in QC]]), "qc en t/m²": tableau(["Profondeur", "qc"], [Z, [q / UNITES["t/m²"] for q in QC]]),
         "fs écrit en MPa": tableau(["Profondeur", "qc", "fs"], [Z, SABLE, [0.07] * 60]), "qc en kPa et fs en kPa": tableau(["Profondeur", "qc", "fs"], [Z, [1000 * q for q in QC], [44.0] * 60])}
avis = {k: lire(t_)[1]["avertissements"] for k, t_ in ecrit.items()}
chk("sans unité, des valeurs qu'un cône ne mesure pas : l'aperçu avertit — « La moitié des qc dépasse 60 MPa : vérifier l'unité de qc. » ; « Le rapport de frottement "
    "médian Rf = 0,0007 % sort de la plage 0,05 à 12 % : vérifier les unités de qc et de fs. »",
    avis["qc écrit en kPa"] == avis["qc en t/m²"] == ["La moitié des qc dépasse 60 MPa : vérifier l'unité de qc."]
    and avis["fs écrit en MPa"] == ["Le rapport de frottement médian Rf = 0,0007 % sort de la plage 0,05 à 12 % : vérifier les unités de qc et de fs."]
    and len(avis["qc en kPa et fs en kPa"]) == 2, avis)
chk("… en ROUGE dans l'aperçu, avant de remplir le tableau ; les autres avis de l'aperçu gardent leur encre", all(
    f'<div class="msg grave">{C.esc(a)}</div>' in lire(ecrit[k])[0]["donnees"] for k in ecrit for a in avis[k])
    and '<div class="msg">Tableau du laboratoire reconnu' in lire(PORTEURS["laboratoire"]("MPa")[0])[0]["donnees"])
bornes = [([(1.0, 60.0, None)] * 5 + [(2.0, 60.1, None)] * 4, False, False), ([(1.0, 60.0, None)] * 4 + [(2.0, 60.1, None)] * 5, True, False),
          ([(1.0, 10.0, 5.0)] * 9, False, False), ([(1.0, 10.0, 4.99)] * 9, False, True), ([(1.0, 1.0, 120.0)] * 9, False, False), ([(1.0, 1.0, 120.1)] * 9, False, True),
          ([(1.0, 1.0, 0.0)] * 9, False, False), ([(1.0, 0.01, 30.0)] * 9, False, False), ([], False, False)]
lu = [(L.plausible(p)["qc_haut"], L.plausible(p)["rf_hors"]) for p, _, _ in bornes]
chk("les bornes, à la main : la médiane de qc au-dessus de 60 MPa (60,0 passe, 60,1 non) ; la médiane de Rf = fs/qc hors de 0,05 % (5 kPa pour 10 MPa) à 12 % "
    "(120 kPa pour 1 MPa) ; un frottement nul ou une pointe nulle (préforage) n'en dit rien", lu == [(a, b) for _, a, b in bornes], lu)
chk("… les essais de démonstration et ceux des laboratoires n'avertissent jamais (sols de 0,25 à 9 MPa, Rf de 0,6 à 9 %)",
    not any("vérifier" in a for t_ in (M._essai_qc_demo(), M._essai_qc_demo(True), *(M._essai_fs_demo(v) for v in ("croit", "prefore", "tourbe"))) for a in lire(t_)[1]["avertissements"])
    and not lire(M.ESSAI_DEMO, "d.gef")[1]["avertissements"])

print("\n=== 4. Une colonne n'est plus prise pour une autre par le début de son titre")
LIMON, RF3 = [2.0] * 60, [3.0] * 60
B8 = ((["B"], "8"), (["L"], "8"), (["D"], "1"), (["q"], "100"))
k_l = k_de(tableau(["Profondeur (m)", "qc (MPa)", "fs (kPa)"], [Z, LIMON, [60.0] * 60]), None, B8)
TITRES_RF = ["Rf (%)", "Friction ratio (%)", "Rapport de frottement (%)", "Wrijvingsgetal (%)", "friction_ratio", "frictionRatio", "Friction ratio Rf [%]", "Frottement (%)", "Wrijving (%)",
             "fs/qc (%)", "Rf_pct", "Rf (fs/qc)", "Rapport de frottement fs/qc [%]"]
TITRES_FS = ["fs (kPa)", "Friction (kPa)", "Frottement latéral fs (kPa)", "Wrijvingsweerstand (kPa)", "Wrijving [kPa]", "fs_kPa", "Rf (kPa)"]
TITRES_QC = ["qc (MPa)", "Conusweerstand (MPa)", "Cone resistance (MPa)", "Résistance de pointe qc (MPa)", "qc_MPa", "qt (MPa)", "QC [MPa]"]
TITRES_Z = ["Profondeur (m)", "Depth (m)", "Diepte (m)", "Sondeerlengte (m)", "z", "Prof. (m)", "profondeur_m", "Profondeur (m sous TN)"]
fautes = []
for titre, vals in [(t_, RF3) for t_ in TITRES_RF] + [(t_, [60.0] * 60) for t_ in TITRES_FS]:
    for ordre in ((0, 1, 2), (0, 2, 1), (2, 0, 1)):
        cols = [("Diepte (m)", Z), ("qc (MPa)", LIMON), (titre, vals)]
        i = lire(tableau([cols[o][0] for o in ordre], [cols[o][1] for o in ordre]))[1]
        if i is None or i["points"][10] != [2.2, 2.0, 60.0]:
            fautes.append((titre, ordre, i and i["points"][10]))
chk(f"{len(TITRES_RF)} titres du rapport de frottement et {len(TITRES_FS)} du frottement, dans trois ordres de colonnes : à 2,2 m, qc = 2 MPa et fs = 60 kPa "
    "(« Friction ratio (%) » et « Wrijvingsgetal (%) » se lisaient fs = 3 kPa)", not fautes, fautes[:5])
fautes = [(a, b) for a in TITRES_Z for b in TITRES_QC if (lambda i: i is None or i["points"][10] != [2.2, 2.0, None])(lire(tableau([a, b], [Z, LIMON]))[1])]
chk(f"{len(TITRES_Z)} titres de la profondeur × {len(TITRES_QC)} de la pointe : la même lecture", not fautes, fautes[:5])
ks = {t_: k_de(tableau(["Diepte (m)", "qc (MPa)", t_], [Z, LIMON, RF3]), None, B8) for t_ in ("Rf (%)", "Friction ratio (%)", "Wrijvingsgetal (%)")}
chk(f"limon argileux (qc 2 MPa, Rf 3 %) sous 8 × 8 m : k = {k_l[0]:.2f} à {k_l[1]:.2f} MN/m³ sous chaque titre (avant : 1,33 à 4,26, et « sable ») ; l'aperçu dit « fs = Rf × qc »",
    abs(k_l[0] - 2.71) < 0.02 and abs(k_l[1] - 4.52) < 0.02 and all(meme(k, k_l) for k in ks.values())
    and lire(tableau(["Diepte (m)", "qc (MPa)", "Wrijvingsgetal (%)"], [Z, LIMON, RF3]))[1]["source"].endswith("· fs = Rf × qc"), ks)
DENSE = [20.0] * 60
k_d = [k_de(tableau(["Depth (m)", "qc (MPa)", t_], [Z, DENSE, v]), None, B8) for t_, v in (("fs (kPa)", [60.0] * 60), ("Friction ratio (%)", [0.3] * 60))]
chk(f"sable très dense (20 MPa, 0,3 %) : k = {k_d[0][0]:.2f} à {k_d[0][1]:.2f} MN/m³ (avant, sous « Friction ratio » : borne haute 36,11)", abs(k_d[0][1] - 16.66) < 0.02 and meme(k_d[1], k_d[0]), k_d)
org = [texte(lire(tableau(["Depth (m)", "qc (MPa)", t_], [Z, [0.3 + 0.009 * z for z in Z], v]))[0]["donnees"]) for t_, v in (("Friction ratio (%)", [8.0] * 60), ("Rf (%)", [8.0] * 60))]
chk("une tourbe (qc 0,3 MPa, Rf 8 %) garde son avis « Sol organique » sous « Friction ratio (%) » (il se perdait)", all("Sol organique d'après Robertson" in t_ for t_ in org))
lus = {nom: (lambda i: None if i is None else i["points"][10])(lire(t_)[1]) for nom, t_ in (
    ("Qt (kN) avant qc", tableau(["Profondeur (m)", "Qt (kN)", "qc (MPa)"], [Z, QT, QC])),
    ("Qt sans unité avant qc", tableau(["Profondeur (m)", "Qt", "qc"], [Z, QT, QC])),
    ("inclinaison du cône avant qc", tableau(["Depth (m)", "Cone inclination (°)", "qc (MPa)"], [Z, RF3, QC])),
    ("zone avant profondeur", tableau(["Zone", "Profondeur (m)", "qc (MPa)"], [RF3, Z, QC])),
    ("frottement total en kN", tableau(["Profondeur (m)", "qc (MPa)", "Frottement total (kN)"], [Z, QC, QT])),
    ("frottement total sans unité", tableau(["Profondeur (m)", "qc (MPa)", "Frottement total"], [Z, QC, QT])),
    ("laboratoire, Qt avant qc", tableau(["D", "TAW", "Qt", "qc"], [Z, COTE, QT, QC], "\t", ["m", "m", "kN", "MPa"])),
    ("laboratoire, la cote titrée Z", tableau(["D (m)", "Z (m)", "qc (bar)"], [Z, COTE, [10 * q for q in QC]])),
    ("titre inconnu, unité écrite", tableau(["Diepte (m)", "Pointe (kg/cm²)"], [Z, [q / UNITES["kg/cm²"] for q in QC]])))}
chk(f"{len(lus)} tableaux où une autre colonne passait pour qc, pour fs ou pour la profondeur (l'effort total Qt, un frottement total, l'inclinaison du cône, une zone, la "
    "cote) : à 2,2 m, qc = 2,22 MPa et pas de frottement", all(p is not None and p[0] == 2.2 and abs(p[1] - 2.22) < 1e-6 and p[2] is None for p in lus.values()), lus)
k_qt = k_de(tableau(["Profondeur (m)", "Qt (kN)", "qc (MPa)"], [Z, QT, QC]), None, B8)
chk(f"« Qt (kN) » écrit avant qc : k = {k_qt[0]:.2f} à {k_qt[1]:.2f} MN/m³ (avant : 3,23 à 4,85, cinq fois trop)", abs(k_qt[0] - 0.63) < 0.011 and abs(k_qt[1] - 0.95) < 0.011, k_qt)
labo_fs = lire(tableau(["Profondeur (m)", "Cote (m)", "qc (MPa)", "fs (kPa)"], [Z, COTE, LIMON, [60.0] * 60]))
chk("un tableau de laboratoire qui porte AUSSI fs le garde (la colonne des cotes écartée l'emportait avec elle) ; la cote du terrain est lue comme avant",
    labo_fs[1]["points"][10] == [2.2, 2.0, 60.0] and "Tableau du laboratoire reconnu" in labo_fs[1]["avertissements"][0]
    and labo_fs[0]["etat"]["fondations"][0]["cotes"]["attente"] == {"1": 52.4}, labo_fs[1]["points"][10])

# la relation générale : un tableau titré dont on SAIT ce qu'il contient se lit juste, quels que soient ses titres, ses unités, l'ordre de ses colonnes et ce qu'il porte d'autre
FS_UN = ("fs", "Frottement latéral", "Friction", "Wrijvingsweerstand")
rng, fautes, seul, n = random.Random(17), [], 0, 260
for _ in range(n):
    qcs, r_ = [round(rng.uniform(0.3, 20.0), 3) for _z in Z[:12]], [round(rng.uniform(0.3, 8.0), 2) for _z in Z[:12]]
    vrai, uz, u, uf, ou = [q * a * 10.0 for q, a in zip(qcs, r_)], rng.choice(("m", "m", "cm")), rng.choice(list(UNITES)), rng.choice(list(UNITES)), rng.choice(("({})", "[{}]", ""))
    autres = [(rng.choice(("qc", "Cone resistance", "Conusweerstand", "Résistance de pointe", "qt")), u, [q / UNITES[u] for q in qcs])]
    x = rng.random()
    if x < 0.4:
        autres.append((rng.choice(FS_UN), uf, [f / 1000.0 / UNITES[uf] for f in vrai]))
    elif x < 0.75:
        autres.append((rng.choice(("Rf", "Friction ratio", "Rapport de frottement", "Wrijvingsgetal")), "%", r_))
    autres += [c for c, p in (((rng.choice(("Qt", "Effort total")), "kN", QT[:12]), 0.35), ((rng.choice(("Cote", "TAW", "Niveau")), "m", COTE[:12]), 0.3), (("u2", "kPa", RF3[:12]), 0.3)) if rng.random() < p]
    rng.shuffle(autres)
    cols = [(rng.choice(("Profondeur", "Depth", "Diepte", "z")), uz, [z / (0.01 if uz == "cm" else 1.0) for z in Z[:12]])] + autres
    t_ = tableau([f"{c[0]} {ou.format(c[1])}".strip() for c in cols], [c[2] for c in cols], rng.choice((";", "\t")), None if ou else [c[1] for c in cols])
    juste = lambda ps: len(ps) == 12 and all(abs(p[0] - z) < 2e-3 and abs(p[1] - q) < 1e-3 + 1e-4 * q and ((p[2] is None) if x >= 0.75 else p[2] is not None and abs(p[2] - f) < 0.02 + 2e-3 * f)      # noqa: E731
                                             for p, z, q, f in zip(ps, Z, qcs, vrai))
    e_, nom = M.nouvel_etat(), rng.choice((None, "s.csv"))                                            # (la saisie seule : l'écran n'a pas à se dessiner 260 fois)
    M.modifier(e_, ["sondages", "0", "fichier" if nom else "colle"], {"nom": nom, "texte": t_} if nom else t_)
    i = e_["fondations"][0]["sondages"][0]["import"]
    fautes += [] if i is not None and juste(i["points"]) else [(t_[:160], i and (i["points"][1], i["source"]), (qcs[1], vrai[1]))]
    seul += juste(R.lire_tableau_colle(t_, "S", 3.0)["points"])
chk(f"{n} tableaux tirés au hasard (titres français, anglais ou néerlandais, unités dans le titre ou sous lui, colonnes mélangées, effort total, cote, u2) : chaque mesure est celle "
    f"qu'on y a écrite — l'analyseur seul en lisait {seul}", not fautes and seul < 60, fautes[:3])

print("\n=== 5. Rien d'autre ne bouge : ce que l'analyseur lisait juste se lit à l'identique")


def fichiers():
    rng_ = random.Random(7)
    for i in range(18):
        pas = rng_.choice((0.02, 0.05, 0.2))
        zs = [round(pas * j, 3) for j in range(1, 121)]
        qcs = [round(rng_.uniform(0.4, 25.0), 3) for _ in zs]
        fss = [round(q * 1000.0 * rng_.uniform(0.3, 6.0) / 100.0, 2) for q in qcs]
        yield f"a{i}.csv", tableau(["Profondeur (m)", "qc (MPa)", "fs (kPa)"], [zs, qcs, fss])
        yield f"b{i}.txt", tableau(["Depth [m]", "qc [MPa]", "Rf [%]"], [zs, qcs, [f / q / 10.0 for f, q in zip(fss, qcs)]], "\t")
        yield f"c{i}.gef", gef(zs, qcs, "MPa", fss, "MPa", nappe=rng_.choice((None, 1.5)), vide=3)
        yield f"d{i}.csv", "depth,qc,Rf\n" + "\n".join(f"{z},{q},{f / q / 10.0:.3f}" for z, q, f in zip(zs, qcs, fss)) + "\n"
        yield f"e{i}.csv", tableau(["Profondeur (m)", "qc (MPa)", "fs (kPa)"], [zs, qcs, fss]) + "fin de l'essai;;\n"
        yield f"f{i}.csv", R.csv_mesures("S", list(zip(zs, qcs, fss)))
        cotes = [round(52.4 - z, 3) for z in zs]
        yield f"g{i}.csv", tableau(["Profondeur (m)", "Cote (m)", "qc (MPa)"], [zs, cotes, qcs])
        yield f"h{i}.txt", tableau(["Depth (m)", "qc (MPa)", "fs (kPa)", "TAW"], [zs, qcs, fss, cotes], "\t").replace("\n", "\r\n")


fautes, n = [], 0
for nom, t_ in fichiers():
    n += 1
    avant = R.lire_essai(nom, t_, 3.0)
    apres = M._lire_fichier(nom, t_, 3.0)
    if avant["points"] != apres["points"] or avant["avertissements"] != apres["avertissements"] or avant["source"] != apres["source"].split(" · ")[0] or avant["nappe"] != apres["nappe"]:
        fautes.append((nom, avant["source"], apres["source"], avant["points"][:2], apres["points"][:2]))
    if nom.endswith((".csv", ".txt")) and nom[0] not in "gh":      # (une colonne de cotes : le tableau COLLÉ est celui d'un laboratoire, § 1 et § 4)
        avant, apres = R.lire_tableau_colle(t_, "S", 3.0), M._lire_colle(t_, "S", 3.0)
        if avant["points"] != apres["points"] or avant["avertissements"] != apres["avertissements"]:
            fautes.append(("collé " + nom, avant["points"][:2], apres["points"][:2]))
chk(f"{n} essais aux unités du module (CSV, TXT, GEF, export du site ; Rf, valeur vide, ligne de texte, une colonne de cotes), en fichier puis collés : les mêmes mesures AU BIT "
    "PRÈS, les mêmes avertissements, la même source que l'analyseur seul", not fautes and n == 144, fautes[:3])
mac = [lire(tableau(["Profondeur (m)", "qc (MPa)"], [Z, QC]).replace("\n", fin), "mac.csv")[1] for fin in ("\n", "\r\n", "\r")]
chk("un CSV dont les lignes finissent par « \\r » (vieux Mac) se lit comme les autres (l'écran rendait une erreur du lecteur CSV)", mac[0] == mac[1] == mac[2] and len(mac[0]["points"]) == 60)
labo = PORTEURS["laboratoire"]("MPa")[0]
from sol import qc_seul as Q  # noqa: E402
chk("le tableau courant d'un laboratoire (profondeur, cote, qc en MPa, effort) : le texte rendu à l'analyseur est celui d'avant, à l'octet",
    L.preparer(labo)["texte"] == Q.preparer_colle(labo)["texte"])

print("\n=== 6. Une nappe mesurée à 0,00 m est une mesure")
res = {}
for nap in (0.0, 0.01, 3.0, None):
    r, i = lire(gef(Z, QC, "MPa", [20.0 * q for q in QC], nappe=nap), "s.gef", ((["B"], "3"), (["L"], "3")))
    v = mod(r["etat"], ["sondages", 0, "import", "valider"], 1)["etat"]["fondations"][0]
    res[nap] = (i["nappe"], v["sondages"][0]["nappe"], v["nappe"], v["nappe_active"], M.page_resultats({"version": 1, "fondations": [v], "actif": 0})["k"])
chk(f"GEF « #MEASUREMENTVAR= 14, 0.00 » : nappe 0,00 m dans l'aperçu, le sondage et la fondation (avant : 3,00), k = {res[0.0][4]} comme à 0,01 m ; sans cette ligne, la nappe de la "
    "fondation (3,00), comme avant", res[0.0][:4] == (0.0, 0.0, 0.0, True) and meme(res[0.0][4], res[0.01][4], 5e-3) and res[0.0][4] != res[3.0][4]
    and res[None][:3] == (3.0, 3.0, 3.0) and res[None][4] == res[3.0][4], res)

print("\n=== 7. Mutations : chaque règle abîmée fait rougir son contrôle")
with mute(L, "preparer", lambda t_, libre=True: dict(Q.preparer_colle(t_), converties=[], supposees=[], rf=False)):
    k = k_de(PORTEURS["collé"]("kg/cm²")[0], None, Q200)
    chk(f"mutation « l'analyseur seul, comme avant » : en kg/cm², k = {k[0]:.2f} à {k[1]:.2f} MN/m³", k[0] / ref[0] > 10.0, k)
    chk("… « Friction ratio (%) » redevient fs = 3 kPa, « Qt (kN) » redevient qc", lire(tableau(["Diepte (m)", "qc (MPa)", "Friction ratio (%)"], [Z, LIMON, RF3]))[1]["points"][10][2] == 3.0
        and lire(tableau(["Profondeur (m)", "Qt (kN)", "qc (MPa)"], [Z, QT, QC]))[1]["points"][10][1] > 9.0)
with mute(L, "preparer_gef", lambda t_: {"texte": t_, "converties": [], "supposees": [], "rf": False}):
    chk("mutation « #COLUMNINFO oublié » : un GEF en kPa rend un k mille fois trop grand", k_de(gef(Z, QC, "kPa"), "s.gef", Q200)[0] > 900 * ref[0])
with mute(L, "_TITRES", sorted(L._TITRES, key=lambda x: (list(SI._ENTETES).index(x[1]), x[2]))):
    p = lire(tableau(["Depth", "qc", "friction_ratio"], [Z, LIMON, RF3]))[1]["points"][10]
    chk(f"mutation « l'ordre de la table au lieu du titre le plus long » : « friction_ratio » sans unité redevient fs ({p[2]:g} kPa)", p[2] == 3.0, p)
with mute(L, "AUTRES", ()), mute(L, "FORME", re.compile(r"(?!)")):
    i = lire(tableau(["Profondeur (m)", "qc (psi)"], [Z, QC]))[1]
    chk("mutation « une unité inconnue passe » : qc en psi est lu en MPa, sans refus", i is not None and i["points"][10][1] == 2.22, i)
with mute(L, "QC_MAX", 1e9), mute(SI, "RF_MIN_PLAUSIBLE", 0.0):
    chk("mutation « pas de bornes » : qc en kPa et fs en MPa sans unité n'avertissent plus", not lire(ecrit["qc écrit en kPa"])[1]["avertissements"] and not lire(ecrit["fs écrit en MPa"])[1]["avertissements"])
with mute(M, "_lire_fichier", lambda nom, t_, nappe: M._annoncer(R.lire_essai(nom, t_, nappe), L.preparer_gef(t_))):
    chk("mutation « la nappe du fichier lue par R.lire_essai seul » : 0,00 m redevient 3,00 m", lire(gef(Z, QC, nappe=0.0), "s.gef")[1]["nappe"] == 3.0)

print("\n=== 8. Bibliothèque standard seule")
src = open(os.path.join(RACINE, "sol", "lecture.py"), encoding="utf-8").read()
noms = sorted({x.split()[1].split(".")[0] for x in src.splitlines() if x.startswith("import ")})
chk(f"sol/lecture.py n'importe que la bibliothèque standard ({', '.join(noms)}) et ses voisins : il tourne dans le navigateur",
    noms == ["csv", "io", "re"] and re.findall(r"^from (\S+) import", src, re.M) == [".", "."], noms)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom[:200], "|", str(info)[:400])
sys.exit(1 if KO else 0)
