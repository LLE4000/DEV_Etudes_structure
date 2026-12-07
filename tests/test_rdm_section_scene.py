# -*- coding: utf-8 -*-
"""La SCÈNE commune à l'écran et à la note (rdm/section_scene.py) : la matière exacte, les traits des cotes, les fibres
et leur origine (rdm/section_fibres.py : « avant : 550 · enlevée par ② »), et les ÉTIQUETTES placées sans
chevauchement — sur les trois cas du cahier (§ 6) et les huit exemples, en vue entière, au téléphone (390 × 627 et
390 × 345, texte de 16 px), au PC (1 000 × 844, 13 px) et dans la note (280 × 220 pt, 7 pt, échelle normalisée).
Puis le contrôle indépendant qui n'est appelé QUE pour la note, et le temps du calcul complet de l'éditeur.

    /usr/bin/python3.12 tests/test_rdm_section_scene.py

L'ORACLE du chevauchement est écrit ici, sans le placeur : boîtes deux à deux, et « une étiquette ne couvre pas la
matière » jugé par un point-dans-la-matière EXACT (rayon horizontal, traversées des segments et des arcs de la
frontière, règle pair-impair) sur une grille de points de chaque étiquette, et par la frontière échantillonnée qui ne
doit entrer dans aucune étiquette. Les textes des étiquettes sont composés ici comme l'écran les compose (le moteur
n'en compose aucun). Chaque règle importante a sa MUTATION.
"""
import math
import os
import sys
import time

RACINE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mutation_source import muter  # noqa: E402
from rdm import section_controle as SCO  # noqa: E402
from rdm import section_cotes as SCT  # noqa: E402
from rdm import section_exemples as EX  # noqa: E402
from rdm import section_fibres as SFI  # noqa: E402
from rdm import section_libre as SL  # noqa: E402
from rdm import section_scene as SSC  # noqa: E402
from rdm import section_suggestions as SSG  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:500]}"))


def pres(a, b, rel=1e-9, absolu=1e-9):
    return a is not None and b is not None and abs(a - b) <= max(rel * max(abs(a), abs(b)), absolu)


# ------------------------------------------------------------------ les textes, composés comme l'écran
CERCLES = "①②③④⑤⑥⑦⑧⑨⑩"


def fm(x):
    s = f"{abs(x):.3f}".rstrip("0").rstrip(".")
    e, _, d = s.partition(".")
    return ("−" if x < 0 and float(s) else "") + f"{int(e):,}".replace(",", " ") + ("," + d if d else "")


def textes(doc, cotes, r):
    par = {o["id"]: o for o in doc["objets"]}
    t = {"G": "G", "O": "O", "axe:y": "y", "axe:z": "z", "axe:1": "1", "axe:2": "2"}
    for c in cotes:
        f, s, v = par[c["objet"]]["forme"], c["sorte"], c["valeur"]
        if s == "designation":
            t[c["cle"]] = {"tube": lambda: f"Ø {fm(f['d'])} × {fm(f['t'])}", "profil": lambda: f["nom"], "rond": lambda: f"Rond Ø {fm(f['d'])}",
                           "contour": lambda: f"Contour · {v} sommets"}.get(f["type"], lambda: f"Plat {fm(f['b'])} × {fm(f['h'])}")()
        elif s in ("arc", "corde"):
            t[c["cle"]] = ("⌒ " if s == "arc" else "⌐ ") + f"{fm(v)} · R {c['ref']['rayon']} {fm(c['rayon'])}"
        elif s == "repetition":
            t[c["cle"]] = f"×{v} · {fm(c['pas'])}°" if c["centre"] else f"×{v} · pas {fm(c['pas'])}"
        else:
            t[c["cle"]] = {"angle": f"{fm(v)}°", "entraxe": f"entraxe {fm(v)}", "hauteur": f"{fm(v)} au-dessus des centres",
                           "decalage": f"décalage {fm(v)}", "position": f"{c['cle'][-1]} = {fm(v)}", "rayon": f"R {fm(v)}",
                           "coupe": f"{fm(v)} " + {"du_bas": "du bas", "du_haut": "du haut", "du_gauche": "du bord gauche",
                                                   "du_droit": "du bord droit", "jusqu_au_bord": "jusqu'au bord"}.get(c["cle"].split(":")[1], "")
                           }.get(s, fm(v) if isinstance(v, float) else str(v))
    for op in r.get("operations") or []:
        for li in op["copies"]:
            t[f"n:{li['objet']}:{li['copie']}"] = CERCLES[li["objet"] - 1] + "'" * li["copie"]
    for k, f in (r.get("fibres") or {}).items():
        t[f"v:{k}"] = f"v = {fm(f['v'])}"
        og = f.get("origine") or {}
        if og.get("ecart"):
            par_ = ", ".join(CERCLES[a["objet"] - 1] + "'" * a["copie"] for a in f["enlevee_par"])
            t[f"origine:{k}"] = f"avant : {fm(og['point'][1] if k in ('haut', 'bas') else og['point'][0])}" + (f" · enlevée par {par_}" if par_ else "")
            t[f"ecart:{k}"] = fm(og["ecart"])
    return t


# ------------------------------------------------------------------ l'oracle : un point dans la matière, exact
def _dans_arc(e, y, z):
    t = math.degrees(math.atan2(z - e["centre"][1], y - e["centre"][0]))
    b = e["balayage"]
    if abs(b) >= 360.0 - 1e-12:
        return True
    d = ((t - e["debut"]) if b > 0 else (e["debut"] - t)) % 360.0
    return d <= abs(b)


def dans_matiere(p, boucles):
    """Pair-impair sur un rayon vers +y : traversées exactes des segments et des arcs."""
    y, z = p
    n = 0
    for b in boucles:
        for e in b["aretes"]:
            if e["type"] == "segment":
                (ya, za), (yb, zb) = e["de"], e["a"]
                if (za > z) != (zb > z) and ya + (z - za) * (yb - ya) / (zb - za) > y:
                    n += 1
            else:
                cy, cz, rr = e["centre"][0], e["centre"][1], e["rayon"]
                if abs(z - cz) >= rr:
                    continue
                h = math.sqrt(rr * rr - (z - cz) ** 2)
                for yy in (cy - h, cy + h):
                    if yy > y and _dans_arc(e, yy, z):
                        n += 1
    return n % 2 == 1


def echantillons(e, pas):
    if e["type"] == "segment":
        (ya, za), (yb, zb) = e["de"], e["a"]
        L = math.hypot(yb - ya, zb - za)
        k = max(2, int(L / pas) + 2)
        return [(ya + (yb - ya) * i / (k - 1), za + (zb - za) * i / (k - 1)) for i in range(k)]
    L = abs(math.radians(e["balayage"])) * e["rayon"]
    k = max(3, int(L / pas) + 2)
    return [(e["centre"][0] + e["rayon"] * math.cos(math.radians(e["debut"] + e["balayage"] * i / (k - 1))),
             e["centre"][1] + e["rayon"] * math.sin(math.radians(e["debut"] + e["balayage"] * i / (k - 1)))) for i in range(k)]


def couvre_matiere(boite, boucles, echant):
    y0, y1, z0, z1 = boite
    m = 1e-9 * max(y1 - y0, z1 - z0)
    for i in range(9):
        for j in range(5):
            if dans_matiere((y0 + (y1 - y0) * (i + 0.5) / 9, z0 + (z1 - z0) * (j + 0.5) / 5 + 1.234567e-9 * (z1 - z0)), boucles):
                return True
    return any(y0 + m < y < y1 - m and z0 + m < z < z1 - m for (y, z) in echant)


def chevauchent(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def defauts(sc, r):
    """Les défauts d'une scène : étiquettes hors place, chevauchements (même groupe, ou avec le repos), hors de la vue,
    sur la matière."""
    et = sc["etiquettes"]
    out = [("hors place", e["cle"]) for e in et if not e["place"]]
    repos = [e for e in et if e["groupe"] == "repos"]
    for i, a in enumerate(et):
        for b in et[i + 1:]:
            if (a["groupe"] == b["groupe"] or "repos" in (a["groupe"], b["groupe"])) and chevauchent(a["boite"], b["boite"]):
                out.append(("chevauchement", a["cle"], b["cle"]))
    v = sc["boite"]
    out += [("hors vue", e["cle"]) for e in et if e["boite"][0] < v[0] - 1e-9 or e["boite"][1] > v[1] + 1e-9 or e["boite"][2] < v[2] - 1e-9
            or e["boite"][3] > v[3] + 1e-9]
    boucles = r["frontiere"]["boucles"] if r.get("ok") else []
    pas = min((e["boite"][3] - e["boite"][2]) for e in et) / 8.0 if et else 1.0
    echant = [p for b in boucles for e in b["aretes"] for p in echantillons(e, pas)]
    out += [("sur la matière", e["cle"]) for e in et if boucles and couvre_matiere(e["boite"], boucles, echant)]
    return out, len(repos)


PLAT89 = {"version": 2, "objets": [{"id": 1, "forme": {"type": "plat", "b": 200, "h": 20}},
                                   {"id": 2, "role": "trou", "forme": {"type": "rect", "b": 22, "h": 20}, "pos": [89, 0]},
                                   {"id": 3, "role": "trou", "forme": {"type": "rect", "b": 22, "h": 20}, "pos": [50, 0]}]}
CAS = {"plat percé (+89)": PLAT89}
CAS.update({f"exemple {k}": EX.exemple(k) for k in EX.CLES})
CADRES = (("téléphone", (390, 627), 16, None), ("téléphone bas", (390, 345), 16, None), ("PC", (1000, 844), 13, None),
          ("note", (280, 220), 7, 0.3528))


def scene(doc, cadre, px, papier=None):
    r, m = SL.calculer_modele(doc)
    cs = SCT.cotes(m)
    return SSC.scene(m, r, cs, textes(m.document, cs, r), cadre=cadre, px=px, papier_mm=papier), r, cs


# ================================================================================================ 1 · aucune étiquette ne se chevauche
print("=== 1 · En vue entière, aucune étiquette ne se chevauche, ne couvre la matière ni ne sort de la vue")
bilan = []
for nom, d in CAS.items():
    for cn, cadre, px, papier in CADRES:
        sc, r, _ = scene(d, cadre, px, papier)
        dfs, nrep = defauts(sc, r)
        bilan.append((nom, cn, len(sc["etiquettes"]), nrep, dfs))
mauvais = [b for b in bilan if b[4]]
chk(f"trois cas et huit exemples, quatre cadres : {sum(b[2] for b in bilan)} étiquettes posées ({sum(b[3] for b in bilan)} au repos), "
    "aucune ne chevauche une autre de son groupe ni une du repos, aucune sur la matière, aucune hors de la vue",
    not mauvais, mauvais[:4])


def sans_defaut(doc, cadres=CADRES):
    for _, cadre, px, papier in cadres:
        sc, r, _ = scene(doc, cadre, px, papier)
        if defauts(sc, r)[0]:
            return False
    return True


# ================================================================================================ 2 · la géométrie de la scène
print("\n=== 2 · La matière, les traits des cotes, les numéros, les axes : la géométrie du moteur, sans copie")
CHS, MEMB = EX.exemple("chs_entaille"), EX.exemple("trois_membrures")
sc, r, cs = scene(CHS, (390, 627), 16)
chk("R2 : la matière de la scène EST la frontière du calcul (mêmes arêtes, mêmes nombres), G est celui du calcul",
    [b["aretes"] for b in sc["matiere"]] == [b["aretes"] for b in r["frontiere"]["boucles"]] and sc["G"] == [r["yG"], r["zG"]])
tr = {c["cle"]: c for c in sc["cotes"]}
arc = tr["2:largeur"]["traits"][0]
phi = math.degrees(150 / 1100)
chk("la cote « ⌒ 150 » est un ARC centré sur le tube, HORS de la paroi (rayon > 550), de 90° − θ/2 à 90° + θ/2 ; le cercle de mesure à 550",
    arc["type"] == "arc" and arc["centre"] == [0.0, 0.0] and arc["rayon"] > 550.0 and pres(arc["debut"], 90 - phi)
    and pres(arc["debut"] + arc["balayage"], 90 + phi) and tr["2:largeur"]["mesure"][0]["rayon"] == 550.0, arc)
chk("ses traits de rappel partent des deux points de mesure, sur le cercle de 550",
    all(pres(math.hypot(*rp["de"]), 550.0) for rp in tr["2:largeur"]["rappels"]))
sc_c, _, _ = scene(SCT.choisir(CHS, "2:largeur", "mesure", "corde"), (390, 627), 16)
cc = {c["cle"]: c for c in sc_c["cotes"]}["2:largeur"]["traits"][0]
chk("en corde, la cote devient un SEGMENT parallèle à la corde mesurée", cc["type"] == "segment" and abs(cc["de"][1] - cc["a"][1]) < 1e-9, cc)
num = {(n["objet"], n["copie"]): n["point"] for n in sc["numeros"]}
chk("les numéros ②, ②', ②'' à leur repère : dans la paroi enlevée (539,8 < ρ < 550), à 90°, 210°, 330°",
    all(539.8 < math.hypot(*num[(2, k)]) < 550.0 and abs((math.degrees(math.atan2(num[(2, k)][1], num[(2, k)][0])) - (90 + 120 * k) + 180) % 360 - 180) < 8
        for k in range(3)), num)
chk("les axes y et z traversent la vue ; la flexion n'est pas couplée (Iyz = 0) : ni axe 1 ni axe 2",
    sorted(a["nom"] for a in sc["axes"]) == ["y", "z"] and not sc["couplee"])
sm, rm, _ = scene(MEMB, (390, 627), 16)
tm = {c["cle"]: c for c in sm["cotes"]}
e_ = tm["1:entraxe"]["traits"][0]
chk("l'entraxe : une ligne horizontale SOUS les tubes (z < −25), de y = −150 à y = 150",
    e_["de"][1] < -25.0 and abs(e_["de"][1] - e_["a"][1]) < 1e-9 and pres(e_["de"][0], -150.0) and pres(e_["a"][0], 150.0), e_)
h_ = tm["2:hauteur"]["traits"][0]
chk("la hauteur : une ligne verticale à droite du tube haut (y > 20), de la ligne des centres (z = 0) à son centre (z = 250)",
    h_["de"][0] > 20.0 and abs(h_["de"][0] - h_["a"][0]) < 1e-9 and abs(h_["de"][1]) < 1e-9 and pres(h_["a"][1], 250.0), h_)
HEA = {"version": 2, "objets": [{"id": 1, "forme": {"type": "profil", "famille": "HEA", "nom": "HEA 200"}},
                                {"id": 2, "role": "coupe", "forme": {"type": "demi_plan", "point": [0, 0], "angle": 0, "enleve": "gauche"}, "cibles": [1]}]}
sh, rh, _ = scene(HEA, (390, 627), 16)
cb = {c["cle"]: c for c in sh["cotes"]}["2:du_bas"]["traits"][0]
chk("« 95 du bas » : une ligne verticale à droite de la pièce entière (y > 100), de son bord bas (−95) à la coupe (0)",
    cb["de"][0] > 100.0 and pres(cb["de"][1], -95.0) and abs(cb["a"][1]) < 1e-9, cb)
chk("la coupe est un outil dessiné par sa droite, coupée à la vue", any(o["role"] == "coupe" and o["droite"] for o in sh["outils"]))
desig = [e for e in sm["etiquettes"] if e["cle"] == "1:d"][0]
chk("une désignation porte son filet : de son étiquette au bord de sa pièce (le cercle extérieur du tube gauche)",
    desig["filet"] is not None and pres(math.hypot(desig["filet"][1][0] + 150.0, desig["filet"][1][1]), 25.0), desig)
sn, _, _ = scene(CHS, (280, 220), 7, 0.3528)
mant = sn["rapport"] / 10 ** math.floor(math.log10(sn["rapport"]))
chk(f"dans la note : l'échelle est un rapport normalisé 1:N (N = {sn['rapport']:g} pour le CHS dans 280 × 220 pt), la matière tient dans la vue",
    any(abs(mant - x) < 1e-9 for x in (1.0, 2.0, 2.5, 5.0)) and pres(sn["echelle"], sn["rapport"] * 0.3528) and sn["boite"][0] <= -550
    and sn["boite"][1] >= 550 and sn["boite"][2] <= -550 and sn["boite"][3] >= 550, (sn["rapport"], sn["boite"]))
chk("la vue entière est au rapport du cadre, et elle contient l'étendue (matière, outils, étiquettes)",
    pres((sc["boite"][1] - sc["boite"][0]) / (sc["boite"][3] - sc["boite"][2]), 390 / 627)
    and sc["boite"][0] <= sc["etendue"][0] and sc["etendue"][1] <= sc["boite"][1] + 1e-9)

# ================================================================================================ 3 · fibres et fibre d'origine
print("\n=== 3 · Les fibres et leur origine : « avant : 550 · enlevée par ② »")
R, r_int, TH = 550.0, 539.8, 150.0 / 550.0
Iy_chs = (1 - 3 * TH / (2 * math.pi)) * math.pi * (R ** 4 - r_int ** 4) / 4


def fibre_chs():
    rr = SL.calculer(CHS)
    f = rr["fibres"]["haut"]
    o = f["origine"]
    return (pres(f["point"][1], R * math.cos(TH / 2)) and abs(o["point"][0]) < 1e-9 and pres(o["point"][1], 550.0)
            and pres(o["ecart"], R * (1 - math.cos(TH / 2)))
            and pres(o["v"], 550.0) and pres(o["W"], Iy_chs / 550.0, 1e-9) and f["enlevee_par"] == [{"objet": 2, "copie": 0}]
            and all(rr["fibres"][k]["origine"]["ecart"] == 0.0 and rr["fibres"][k]["enlevee_par"] == [] for k in ("bas", "droite", "gauche")))


chk("CHS : la fibre haute à 544,894 (550·cos θ/2) ; son origine à 550, reculée de 5,106 = 550·(1 − cos θ/2), enlevée par ② (copie 0) ; "
    "W d'origine = Iy/550 (ce qu'on lirait en gardant l'ancienne fibre) ; les trois autres fibres n'ont pas bougé", fibre_chs(),
    SL.calculer(CHS)["fibres"]["haut"])
rp = SL.calculer(PLAT89)
fd = rp["fibres"]["droite"]
chk("plat percé (+89) : la fibre droite à y = 78 ; son origine à 100, reculée de 22, enlevée par ② — le W droite 76,98 cm³ se lit sur 78",
    pres(fd["point"][0], 78.0) and pres(fd["origine"]["point"][0], 100.0) and pres(fd["origine"]["ecart"], 22.0)
    and fd["enlevee_par"] == [{"objet": 2, "copie": 0}] and abs(fd["W"] / 1e3 - 76.98) < 5e-3, fd)
fh = rh["fibres"]["haut"]
chk("demi-HEA 200 (coupe sur l'axe y, le haut enlevé) : la fibre haute à z = 0, son origine à 95, enlevée par la coupe ②",
    abs(fh["point"][1]) < 1e-9 and pres(fh["origine"]["point"][1], 95.0) and fh["enlevee_par"] == [{"objet": 2, "copie": 0}], fh)
f3 = SL.calculer(EX.exemple("plat_perce"))["fibres"]
chk("plat percé de l'exemple (trous à ±50, intérieurs) : aucune fibre n'a bougé, personne ne l'a enlevée",
    all(f3[k]["origine"]["ecart"] == 0.0 and f3[k]["enlevee_par"] == [] for k in ("haut", "bas", "droite", "gauche")))
fs = sc["fibres"]["haut"]
chk("la scène porte la fibre haute (son trait à z = 544,894, ses points), sa cote v depuis l'axe de G, et la fibre d'origine à z = 550",
    pres(fs["trait"]["de"][1], R * math.cos(TH / 2)) and fs["points"] == r["fibres"]["haut"]["points"] and pres(fs["cote_v"]["de"][1], 0.0, 1e-9, 1e-9)
    and pres(fs["origine"]["trait"]["de"][1], 550.0) and fs["enlevee_par"] == [{"objet": 2, "copie": 0}], fs)
expl = [e["cle"] for e in sc["etiquettes"] if e["groupe"] == "explication:W:haut"]
chk("l'explication de W haut a ses étiquettes (v, avant · enlevée par, l'écart), placées sans se toucher entre elles ni toucher le repos",
    sorted(expl) == ["ecart:haut", "origine:haut", "v:haut"] and not defauts(sc, r)[0], expl)

# ================================================================================================ 4 · le contrôle, pour la note seulement
print("\n=== 4 · Le contrôle indépendant : pour la note seulement, jamais à chaque calcul de l'éditeur")
PLAT89_DOC = PLAT89


def editeur(doc, cadre=(390, 627), px=16):
    r_, m_ = SL.calculer_modele(doc)
    cs_ = SCT.cotes(m_)
    SCT.accroches(m_, r_)
    SSG.suggestions(m_, r_)
    return SSC.scene(m_, r_, cs_, textes(m_.document, cs_, r_), cadre=cadre, px=px)


vrai_controler = SCO.controler


def interdit(*a, **k):
    raise RuntimeError("contrôle indépendant appelé")


SCO.controler = interdit
try:
    editeur_sans = all(editeur(d) for d in (PLAT89, CHS, MEMB))
    try:
        SL.calculer(CHS, controle=True)
        appele = False
    except RuntimeError:
        appele = True
finally:
    SCO.controler = vrai_controler
chk("le calcul de l'éditeur (calcul, cotes, accroches, propositions, scène) n'appelle jamais le contrôle indépendant ; la note le demande",
    editeur_sans and appele)
rc = SL.calculer(CHS, controle=True)
chk("calculer(…, controle=True) : le contrôle est dans le résultat et il tient (polygone fin et forme fermée du tube entaillé)",
    rc.get("controle", {}).get("tenu") is True and "controle" not in SL.calculer(CHS))
sonde = ("import sys\nclass R:\n    def find_spec(self, n, p=None, t=None):\n"
         "        if n.split('.')[0] in ('numpy','scipy','streamlit','matplotlib','reportlab','pandas'):\n"
         "            raise ImportError(n)\nsys.meta_path.insert(0, R())\n"
         f"sys.path.insert(0, {RACINE!r})\n"
         "from rdm import section_libre as SL, section_cotes as SCT, section_scene as SSC, section_suggestions as SSG, section_exemples as EX\n"
         "for k in EX.CLES:\n    r, m = SL.calculer_modele(EX.exemple(k)); c = SCT.cotes(m); SCT.accroches(m, r); SSG.suggestions(m, r)\n"
         "    s = SSC.scene(m, r, c)\n"
         "print(r['ok'], 'numpy' in sys.modules, len(s['etiquettes']) > 0)")
import subprocess  # noqa: E402

rr_ = subprocess.run([sys.executable, "-c", sonde], capture_output=True, text=True)
chk("cotes, accroches, propositions, liens, fibres d'origine et scène tournent SANS numpy ni scipy (sous-processus qui les refuse, 8 exemples)",
    rr_.returncode == 0 and rr_.stdout.split() == ["True", "False", "True"], (rr_.stdout, rr_.stderr[-400:]))

# la cote v le long de son étiquette (relecture du 07/12/2026 : au téléphone, « v haut = 544,894 » se posait à 69 px de sa
# ligne) — pour chaque fibre : la ligne de cote passe contre l'étiquette (à un écart g près) et va toujours de l'axe de G à
# la fibre
def v_colle(doc, cadre=(390, 627), px=16):
    s_, r_, _ = scene(doc, cadre, px)
    mal = []
    g_ = SSC.ECART * px * s_["echelle"]
    for e in s_["etiquettes"]:
        if e["sorte"] != "v":
            continue
        k = e["cle"].split(":", 1)[1]
        f = s_["fibres"][k]
        u = f["direction"]
        p = (u[1], -u[0])
        de, a = f["cote_v"]["de"], f["cote_v"]["a"]
        sl = de[0] * p[0] + de[1] * p[1]
        ps = [y * p[0] + z * p[1] for y in e["boite"][:2] for z in e["boite"][2:]]
        gu, fu = (r_["yG"] * u[0] + r_["zG"] * u[1]), (f["point"][0] * u[0] + f["point"][1] * u[1])
        if not (min(ps) - 1.01 * g_ <= sl <= max(ps) + 1.01 * g_ and pres(de[0] * u[0] + de[1] * u[1], gu) and pres(a[0] * u[0] + a[1] * u[1], fu)):
            mal.append((k, round(sl, 1), round(min(ps), 1), round(max(ps), 1)))
    return mal


mal_v = {nom: v_colle(d) for nom, d in (("CHS", CHS), ("membrures", MEMB), ("plat percé", PLAT89))}
chk("au téléphone, chaque cote v passe le long de son étiquette (« v haut = 544,894 » contre sa ligne), de l'axe de G à la fibre",
    not any(mal_v.values()), mal_v)
with muter(SSC, "_poser", "    _rapprocher_v(sc, geo[\"g\"])\n", ""):
    vu = bool(v_colle(CHS))
chk("mutation « la ligne de cote reste à sa place quand son étiquette n'y tient pas » : le contrôle rougit (CHS, v haut)", vu)

# ================================================================================================ 5 · le temps
print("\n=== 5 · Le temps du calcul complet de l'éditeur (CPython ; le navigateur est 3 à 10 fois plus lent, budget 150 ms)")
temps = {}
for nom, d in (("plat percé", PLAT89), ("CHS entaillé", CHS), ("trois membrures", MEMB)):
    meilleur = math.inf
    for _ in range(5):
        t0 = time.perf_counter()
        editeur(d)
        meilleur = min(meilleur, time.perf_counter() - t0)
    temps[nom] = round(meilleur * 1000, 1)
print(f"     (meilleur de 5, calcul + cotes + accroches + propositions + scène, ms : {temps} ; cible 50 ms)")
chk(f"le calcul complet tient sous 100 ms par cas en CPython, machine partagée comprise (cible 50 ms ; mesuré : {temps})",
    max(temps.values()) < 100.0, temps)

# ================================================================================================ 6 · mutations
print("\n=== 6 · Mutations : chaque règle importante fait rougir un contrôle")
DEUX = (CADRES[0], CADRES[2])
with muter(SSC, "_placer", "            if any(_chevauchent(b, x) for x in voisins) or not grille.libre(b):", "            if False:"):
    vu = not all(sans_defaut(d, DEUX) for d in (CHS, MEMB, EX.exemple("caisson")))
chk("mutation « chaque étiquette posée à son ancre, sans chercher de place » : chevauchements, le contrôle rougit", vu)
with muter(SSC, "_poser", "    grille.remplir(aretes_mat, mat)\n", ""):
    vu = not all(sans_defaut(d, DEUX) for d in (CHS, MEMB, PLAT89, EX.exemple("caisson")))
chk("mutation « la matière n'est pas tracée dans la grille » : des étiquettes couvrent la matière, l'oracle exact le voit", vu)
with muter(SSC, "_placer", "            if b[0] < vue[0] or b[1] > vue[1] or b[2] < vue[2] or b[3] > vue[3]:\n                continue\n", ""):
    vu = not all(sans_defaut(d, DEUX) for d in (CHS, MEMB, EX.exemple("caisson"), EX.exemple("2upn")))
chk("mutation « une étiquette peut sortir de la vue » : le contrôle rougit", vu)
with muter(SFI, "_auteurs", "        if matiere(app):\n            continue", "        if True:\n            continue"):
    vu = not fibre_chs()
chk("mutation « personne n'a enlevé la fibre » : « enlevée par ② » disparaît, le contrôle rougit", vu)
with muter(SFI, "origines", "        ecart = m0 - (u[0] * f[\"point\"][0] + u[1] * f[\"point\"][1])", "        ecart = 0.0"):
    vu = not fibre_chs()
chk("mutation « la fibre d'origine n'a jamais bougé » : l'écart 5,106 disparaît, le contrôle rougit", vu)
chk("le moteur est rétabli après les mutations", fibre_chs() and sans_defaut(CHS, DEUX) and sans_defaut(EX.exemple("caisson"), DEUX))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
sys.exit(1 if KO else 0)
