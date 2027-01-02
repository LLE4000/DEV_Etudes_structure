# -*- coding: utf-8 -*-
"""La note PDF de CHAQUE soudure que l'écran sait décrire SORT (24/12/2026) : chaque gabarit C1 … C7 × chaque type de soudure (cordons
d'angle, pénétration partielle, pleine pénétration) × continu ou par tronçons, avec et sans les taux, et ses cordons libres
(« Personnaliser »). Une note sort, ou son état est refusé par le moteur, et la note dit ce refus.

Avant : « La note du cas « C5 · Platine d'about de profilé » ne tient pas dans sa mise en page » pour un C5 à pénétration partielle, continu
ou par tronçons, une jonction en T partielle de trois tronçons ou d'angle de dix : le chapitre du groupe de cordons développe chaque ligne
de gorge (une pénétration en a trois), et le kit ne coupe pas un chapitre. La note prend désormais la première forme qui tient
(``note_a3_textes.formes``) : chaque ligne développée ; sinon les inerties par leur valeur, comme un groupe à arcs ; sinon l'aire
et G aussi, les tronçons d'un cordon sur une ligne, les réserves semblables en une. Ce qui tenait reste développé.

Pour chaque note : rien ne déborde ; le statut et le taux sont ceux du moteur, aucun « % » sans les taux ; le croquis est à l'échelle, dans
son cadre ; le plan de gorge de la fig. 4.5 n'est dessiné que pour un cordon d'angle.

    /usr/bin/python3.12 tests/test_note_soudures_gabarits.py
"""
import copy
import os
import re
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier.note_a3.page import Figure  # noqa: E402
from acier.soudures import croquis as CQ  # noqa: E402
from acier.soudures import developpement as DV  # noqa: E402
from acier.soudures import etat as ET  # noqa: E402
from acier.soudures import note as NT  # noqa: E402
from acier.soudures import note_a3_textes as TX  # noqa: E402
from acier.soudures import note_calcul as NC  # noqa: E402
from acier.soudures import personnaliser as PZ  # noqa: E402
from api_web import soudures as S  # noqa: E402

T0 = time.time()
OK, KO = [], []
ECHELLES = []                    # (l'échelle de chaque croquis peint, pt par mm, et l'étendue de sa scène ; le cadre)
_peindre = CQ.peindre


def _espion(d, sc, x, y, w, h, kt=1.0, **k):
    r = _peindre(d, sc, x, y, w, h, kt, **k)
    ECHELLES.append((r["s"], sc.get("etendue"), w, h))
    return r


CQ.peindre = _espion


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:700]}"))


def serre(s):
    """Un texte sans ses blancs (l'espace fine et l'insécable comprises) : la ligne se coupe où elle veut."""
    return "".join(s.split())


def tr(n, l=60.0):
    return {"n": n, "l": l}


def cas(cfg, params, efforts):
    c = ET.nouveau_cas(cfg)
    c["params"].update(copy.deepcopy(params))
    c["efforts"] = dict({k: 0.0 for k in c["efforts"]}, **efforts)
    return c


TRAITS = re.compile(rb"(?<![\w.])(-?\d*\.?\d+) (-?\d*\.?\d+) [ml]\s")           # les points d'un tracé (« x y m », « x y l »)


def juger(c, sans, nom):
    """[fautes] de la note d'un cas : elle sort, elle dit le verdict du moteur, son croquis tient, son plan de gorge est celui d'un cordon
    d'angle ; sa forme."""
    del ECHELLES[:]
    pdf = NT.generer_note(ET.nouvel_etat(), copy.deepcopy(c), {"sans_taux": sans})
    rendu = NT.derniers_rendus[0]
    res = rendu.calc.res
    f = []
    if NT.derniers_avertissements:
        return [("déborde", NT.derniers_avertissements[0][:120])], res, rendu
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        pages = [p.get_text() for p in d]
        # (24/12/2026) aucun trait hors de tout papier : l'axe neutre d'un effort centré partait à 10¹⁷ mm (un résidu d'arrondi)
        loin = [x for p in d for xy in TRAITS.findall(b"".join(d.xref_stream(i) or b"" for i in p.get_contents())) for x in xy if abs(float(x)) > 1e5]
    f += [("un trait à", loin[0].decode())] if loin else []
    t = serre("".join(pages[1:]))
    if res["statut"] == ET.REFUS:
        f += [] if serre(res["messages"][0])[:60] in t else [("refus tu", res["messages"][0][:80])]
    elif sans and "%" in t:
        f.append(("un taux sans les taux", re.findall(r".{20}%", t)[:2]))
    elif not sans and serre(res["taux_texte"]) not in t:
        f.append(("taux absent", res["taux_texte"]))
    for s, e, w, h in ECHELLES[-1:]:
        if e and not (s > 0 and s * (e[2] - e[0]) <= w + 1 and s * (e[3] - e[1]) <= h + 1):
            f.append(("croquis hors échelle", s, e, w, h))
    g = res.get("gouvernant") or {}
    c_ = next((x for x in res.get("cordons") or [] if x["nom"] == g.get("cordon")), {})
    angle = bool(c_) and not c_["pleine"] and not c_["bout_a_bout"]
    # (02/01/2027, la suite SUIT : il est dans le chapitre de la vérification qui décide, plus dans la colonne du dessin)
    if any(isinstance(L, Figure) for g_ in rendu.page.groupes for b_ in g_.blocs for L in b_.lignes) != (angle and bool(rendu.page.groupes)):
        f.append(("plan de gorge", angle))
    return f, res, rendu


def forme(rendu):
    """La forme de la note imprimée : 0, chaque ligne développée ; 1, les inerties par leur valeur ; 2, l'aire et G aussi."""
    lignes = [L.gauche for cle, L in rendu.note.lignes_imprimees if cle == DV.CLE_GROUPE]
    return 2 if any(x.startswith("A = ") and " G = (" in x for x in lignes) else 1 if any(x.startswith("Ix = ") and DV.PHRASE_ARCS in x for x in lignes) else 0


# ====================================================================== le balayage
JONCTIONS = ("angle", "partielle", "pleine")


def etats():
    """(nom, cas) : chaque gabarit × chaque type de soudure, continu et par trois tronçons ; ceux dont la longueur est libre, par dix."""
    for n, tube in ((0, "CHS 168.3x10"), (3, "SHS 200x200x10"), (10, "")):
        t = tr(n, 40.0)
        yield f"C1 angle, {n} tronçons", cas("C1", {"L_rec": 1500.0, "frontaux": 2, "troncons": t}, {"N": 50.0, "V": 5.0})
        yield f"C4 angle, {n} tronçons", cas("C4", {"bx": 900.0, "by": 900.0, "cotes": ["gauche", "droite", "haut", "bas"], "troncons": t}, {"V": 40.0})
        for jon in JONCTIONS:
            base = {"jonction": jon, "p": 4.0, "troncons": t}
            yield f"C2 {jon}, {n} tronçons", cas("C2", dict(base, l=1500.0), {"N": 50.0, "Va": 10.0})
            yield f"C3 {jon}, {n} tronçons", cas("C3", dict(base, h=1500.0), {"V": 60.0})
            if n == 10:
                continue
            yield f"C6 {tube} {jon}, {n} tronçons", cas("C6", dict(base, profil=tube), {"N": 20.0, "My": 2.0})
            for jame in JONCTIONS:
                yield (f"C5 semelles {jon}, âme {jame}, {n} tronçons",
                       cas("C5", {"profil": "HEB 400", "jonction_semelles": jon, "jonction_ame": jame, "p_f": 6.0, "p_w": 4.0, "troncons_semelles": t,
                                  "troncons_ame": t}, {"N": 100.0, "Vz": 30.0, "My": 20.0}))
    for pen, deux in (("pleine", True), ("partielle", True), ("partielle", False)):
        yield f"C7 {pen}, {'deux faces' if deux else 'une face'}", cas("C7", {"penetration": pen, "deux_faces": deux, "p": 4.0}, {"N": 20.0, "M": 0.2})


print("=== 1. La note de chaque gabarit × type de soudure × continu ou par tronçons sort, ou son état est refusé avec son nom ===")
faux, formes, refuses, n_notes, pages = [], {}, 0, 0, set()
for nom, c in etats():
    for sans in (False, True):
        f, r, rd = juger(c, sans, nom)
        n_notes += 1
        refuses += r["statut"] == ET.REFUS
        pages.add(rd.note.pages)
        formes.setdefault(nom, forme(rd))
        if f:
            faux.append((nom, "sans" if sans else "avec", f))
chk(f"{n_notes} notes, avec et sans les taux ({len(formes)} états, dont {sum(1 for x in formes.values() if x)} que la note développait trop) : chacune sort en une ou deux pages, dit "
    "le statut et le taux du moteur, dessine son croquis à l'échelle — avant : « ne tient pas dans sa mise en page »", not faux and pages <= {1, 2} and n_notes > 80,
    (faux[:4], pages))
PERSO = [(nom, c) for nom, c in etats() if "partielle" in nom and not nom.startswith("C3")]
faux, n_notes = [], 0
for nom, c in PERSO:
    try:
        libre = PZ.personnaliser(c)
    except ValueError as x:
        faux.append((nom, "Personnaliser", str(x)))
        continue
    f, r, rd = juger(libre, bool(n_notes % 2), nom)
    n_notes += 1
    faux += [(nom, f)] if f else []
chk(f"… et, à pénétration partielle, ses cordons libres (« Personnaliser » : {n_notes} notes, une sur deux sans les taux)", not faux and n_notes > 15, faux[:4])

print("\n=== 2. Un refus sort avec ses mots ===")
faux = []
for nom, c in (("C2, p 6 sur 10 mm, 3 tronçons", cas("C2", {"jonction": "partielle", "p": 6.0, "l": 600.0, "troncons": tr(3)}, {"N": 50.0})),
               ("C5, p_f 30 sur 24 mm", cas("C5", {"profil": "HEB 400", "jonction_semelles": "partielle", "p_f": 30.0}, {"N": 50.0})),
               ("C6, 90 tronçons de 60 sur 529 mm", cas("C6", {"profil": "CHS 168.3x10", "troncons": tr(90)}, {"N": 50.0}))):
    for sans in (False, True):
        f, r, rd = juger(c, sans, nom)
        if f or r["statut"] != ET.REFUS:
            faux.append((nom, f, r["statut"]))
chk("des tronçons sur une pénétration qui traverse, p > t, des tronçons qui ne tiennent pas : la note sort, « CALCUL IMPOSSIBLE », avec le refus du moteur", not faux, faux)

print("\n=== 3. La forme : ce qui tient reste développé, ce qui ne tient pas dit ses valeurs ===")
c5a = cas("C5", {"profil": "HEB 300"}, {"N": 100.0, "My": 20.0})
c5p = cas("C5", {"profil": "HEB 300", "jonction_semelles": "partielle", "p_f": 6.0}, {"N": 100.0, "My": 20.0})
c2p = cas("C2", {"jonction": "partielle", "p": 4.0}, {"N": 40.0})
vues = {}
for nom, c in (("C5 angle", c5a), ("C5 partielle", c5p), ("C2 partielle", c2p), ("C2 angle, 30 tronçons", cas("C2", {"l": 6000.0, "troncons": tr(30)}, {"N": 100.0}))):
    f, r, rd = juger(c, False, nom)
    vues[nom] = (f, forme(rd), rd.note.pages)
chk("C5 en cordons d'angle et C2 partielle continue : chaque ligne reste développée ; C5 partielle : les inerties par leur valeur ; trente tronçons : "
    "l'aire et G aussi — une page chacune", {k: v[1:] for k, v in vues.items()} == {"C5 angle": (0, 1), "C5 partielle": (1, 1), "C2 partielle": (0, 1),
                                                                                    "C2 angle, 30 tronçons": (2, 1)} and not any(v[0] for v in vues.values()), vues)
# Recalcul à la main du C5 HEB 300, p 6, a 4 (t_f 19, r 27) : deux bandes de 300 × 6 à 147 de G, quatre de 117,5 × 6 à 134, deux cordons de 208 × 4
# sur l'âme, à 5,5 de G : A = 2·1800 + 4·705 + 2·832 = 8 084 mm² ; I_x = 2(1800·147² + 300·6³/12) + 4(705·134² + 117,5·6³/12) + 2·4·208³/12
A = 2 * 1800.0 + 4 * 705.0 + 2 * 832.0
Ix = 2 * (1800.0 * 147.0 ** 2 + 300.0 * 6.0 ** 3 / 12) + 4 * (705.0 * 134.0 ** 2 + 117.5 * 6.0 ** 3 / 12) + 2 * 4.0 * 208.0 ** 3 / 12
Iy = 2 * 6.0 * 300.0 ** 3 / 12 + 4 * (6.0 * 117.5 ** 3 / 12 + 705.0 * 91.25 ** 2) + 2 * 832.0 * 5.5 ** 2
f, r, rd = juger(c5p, False, "C5 partielle")
lu = " ".join(re.sub("[\u202f\u00a0]", "", L.gauche + " " + L.resultat) for cle, L in rd.note.lignes_imprimees if cle == DV.CLE_GROUPE)
ecrit = {k: float(re.search(rf"(?<![A-Za-z]){k} = ([0-9,]+)", lu).group(1).replace(",", ".")) for k in ("Ix", "Iy")}
chk(f"C5 partielle : les inerties écrites sont celles du recalcul à la main (I_x {Ix / 1e4:.0f}, I_y {Iy / 1e4:.0f} cm⁴ ; A {A:.0f} mm²)",
    abs(ecrit["Ix"] - Ix / 1e4) <= 0.51 and abs(ecrit["Iy"] - Iy / 1e4) <= 0.51 and "= 8084" in lu, (ecrit, Ix, Iy, lu[:300]))
_, r, rd = juger(cas("C2", {"l": 6000.0, "troncons": tr(30)}, {"N": 100.0}), False, "")
tab = next(b for b in rd.page.chapitres if b.cle == "cordons").lignes[0]
chk("trente tronçons : une ligne par cordon au tableau (« cordon 1 · 30 tronçons »), la somme de leurs longueurs, le plus grand de leurs taux", [x[0] for x in tab.lignes] ==
    # (26/12/2026, réunion de l'étape 5 — la suite SUIT : le tableau de la note sépare ses milliers, « 1 800 », espace fine insécable)
    ["cordon 1 · 30 tronçons", "cordon 2 · 30 tronçons", "Σ"] and [x[1:3] for x in tab.lignes] == [["1\u202f800", "1\u202f500"]] * 2 + [["3\u202f600", "3\u202f000"]] and tab.lignes[0][-1] == r["taux_texte"],
    tab.lignes)
chk("d'où vient « a = 1 » d'une pénétration p 6 : la note le dit (« trois lignes : 1/6, 2/3 et 1/6 de sa gorge ») ; jamais pour des cordons d'angle",
    "en a trois : 1/6, 2/3 et 1/6 de sa gorge" in DV.ou_groupe(DV.resultat(c5p, ET.verifier(c5p))) and "1/6" not in DV.ou_groupe(DV.resultat(c5a, ET.verifier(c5a))))

print("\n=== 4. Les extrêmes que l'écran accepte ===")
N = S.SM.N_TRONCONS_MAX


def libres(n, L, troncons, **kw):
    return cas("C8", {"elements": [dict({"type": "segment", "nom": f"cordon {k + 1}", "x1": 0.0, "y1": 40.0 * k, "x2": L(k), "y2": 40.0 * k, "a": 4.0, "cote": 1, "retours": False,
                                         "troncons": troncons}, **kw) for k in range(n)], "tA": 10.0, "tB": 10.0, "recouvrement": False}, {"Vx": 60.0, "Vy": 20.0, "Mz": 1.0})


r40 = libres(40, lambda k: 400.0, tr(3), soudure="partielle", t=10.0)
faux = []
for nom, c in (("C2 partielle, 40 tronçons", cas("C2", {"l": 6000.0, "jonction": "partielle", "p": 4.0, "troncons": tr(40)}, {"N": 100.0, "Va": 40.0})),
               (f"C4 des quatre côtés, {N} tronçons", cas("C4", {"bx": 9000.0, "by": 9000.0, "cotes": ["gauche", "droite", "haut", "bas"], "troncons": tr(N, 40.0)}, {"V": 40.0})),
               ("90 cordons libres de longueurs différentes", libres(90, lambda k: 200.0 + k, tr(0))), ("40 cordons libres à pénétration partielle, chacun par tronçons", r40)):
    f, r, rd = juger(c, False, nom)
    if f or r["statut"] == ET.REFUS:
        faux.append((nom, f, r["statut"], r["messages"][:1]))
chk(f"{N} tronçons par cordon, 90 cordons libres, 40 par tronçons : la note sort", not faux, faux)
fin = [x[0] for x in rd.page.recap_fin]
res40 = [t for t, _ in TX.conclusion_donnees(DV.resultat(r40, dict(r, controles=NC.reunir(r["controles"]))), False).reserves]
tous = ", ".join(f"cordon {k + 1}" for k in range(40))
chk("40 cordons semblables : leur espacement et leur réserve s'écrivent une fois, en nommant les quarante", sum("oudure discontinue (" in x for x in fin) == 1
    and any(f"({tous})" in x for x in fin) and any(tous + " : soudure bout à bout discontinue" in x for x in res40) and len(res40) == 2, (fin[-4:], res40))

print("\n=== 5. Le sommaire d'un document de plusieurs cas ===")
# la phrase la plus longue : une platine d'about, deux jonctions à renfort par tronçons, six efforts
LONG = cas("C5", {"profil": "HEB 300", "semelles": "extérieur", "jonction_semelles": "partielle", "p_f": 5.0, "renfort_f": 3.0, "jonction_ame": "partielle", "p_w": 3.0, "renfort_w": 3.0,
                  "troncons_semelles": tr(2, 82.5), "troncons_ame": tr(3, 62.5)}, {"N": 12.5, "Vz": 32.5, "Vy": 2.5, "My": 8.5, "Mz": 1.5, "T": 0.25})
e = S.nouvel_etat()
e["cas"] = [dict(LONG, nom="S1"), dict(cas("C2", {}, {"N": 40.0}), nom="S2"), dict(PZ.personnaliser(LONG), nom="S3")]
e = S.normaliser(e)
titres = [NC.titre(c, ET.verifier(c)) for c in e["cas"]]
with pymupdf.open(stream=NT.generer_document(e), filetype="pdf") as d:
    garde, large = [w for w in d[0].get_text("words")], d[0].rect.width
    lu = serre(d[0].get_text())
droite = max(w[2] for w in garde)
absents = [m for t in titres for m in t.split(" · ") if serre(m.replace("kN·m", "kNm")) not in lu]
chk(f"trois cas, dont une phrase de {len(titres[0])} signes (platine d'about par tronçons) : au sommaire, chaque titre est écrit en entier et ne dépasse pas la marge droite — avant : coupé par le bord "
    "de la page", droite <= large - 52 + 0.5 and not absents and NT.derniers_avertissements == [], (droite, large - 52, absents, NT.derniers_avertissements))

print(f"\nDurée : {time.time() - T0:.1f} s")
print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for n, i in KO:
    print("  -", n, "|", str(i)[:300])
sys.exit(1 if KO else 0)
