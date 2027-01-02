# -*- coding: utf-8 -*-
"""La note de calcul A3 des assemblages — les DONNÉES (une responsabilité : ce que la première page montre avant le calcul).

Décision du propriétaire du 02/01/2027 (« améliore un peu les 3 moins bonnes notes », sur l'avis du même jour : les données
tenaient en trois lignes serrées, l'effort n'était dessiné nulle part, et aucun dessin ne disait où sont le groupe S, le groupe P,
l'aile A et l'aile B) :

- ``tableau`` : les trois lignes que le type écrit (``lignes_entete`` de son ``note.py``), une donnée par ligne — son nom, sa
  valeur ; les efforts nuls sont nommés ensemble ;
- ``vue`` : une vue de l'écran et, dessus, l'effort à transmettre (au bout coupé de la poutre portée, en tête du poteau ; d'un joint
  par éclisses, ceux de sa combinaison la plus chargée) et les lettres que les chapitres nomment (les doubles cornières, en plan).
  Rien n'est recalculé : les efforts sont les saisies."""
import math
import re
from dataclasses import replace

from acier.js import N
from acier.assemblages import ed_saisi as ES
from acier.assemblages.schemas_kit import _extent, _fleche, _label, _path, _tw

SEPARATEUR = "    |    "
POUTRES = {"Porteuse": "Poutre porteuse", "Portée": "Poutre portée"}
_EFFORT = re.compile(r"([NVHMT][xy]?,?Ed) ([−-]?\d[\d\s]*(?:,\d+)?) (kNm?)( \(.*\))?")
_NOMBRE = re.compile(r"(\d+) (?:(b)oulons|(r)aidisseur\(s\)) ?(.*)")
_NOM = re.compile(r"(Groupe [SP]|Poutre portée|\w+(?:-\w+)*) (.+)")


def tableau(lignes):
    """Les données d'un assemblage, [(nom, valeur)] : les ``lignes`` de son en-tête, au vocabulaire de la note."""
    out, efforts, nuls = [], [], []
    for s in SEPARATEUR.join(lignes).split(SEPARATEUR):
        effort, nombre, nom = (r.fullmatch(s) for r in (_EFFORT, _NOMBRE, _NOM))
        if effort:
            if re.search("[1-9]", effort[2]):
                efforts.append(s)
            else:
                nuls.append(effort[1])
        elif s.startswith("en (") or s.startswith("Aucune combinaison"):       # (le point d'application du calcul manuel)
            efforts.append(s)
        elif " — la plus chargée de " in s:
            out.append(("Combinaison", s))
        elif nombre:
            out.append(("Boulons", f"{nombre[1]} × {nombre[4]}") if nombre[2] else ("Raidisseurs", nombre[1]))
        elif " en (" in s:
            out.append(("Poteau", s))
        elif s == "Cornières soudées":                                          # (les groupes S et P le disent, avec leur gorge)
            continue
        else:                                                                   # (un profil à la main : « h 800 · b 300 · tw 15,0 · tf 30,0 »)
            out.append((POUTRES.get(nom[1], nom[1]), re.sub(r"(?<=\d) (?=(?:b|tw|tf) \d)", " · ", nom[2])))
    if nuls:
        efforts.append(", ".join(nuls) + (" nuls" if len(nuls) > 1 else " nul"))
    return out + [("Efforts", " · ".join(efforts))]


def _pieces(prims, classe):
    """Les pièces de ``classe`` d'un dessin (« ps » la poutre portée, « pp » le poteau, « co » une cornière), hors de leurs groupes."""
    return [e for p in prims for e in (_pieces(p["enfants"], classe) if p.get("enfants") else [p]) if classe in e["cls"]]


def _effort(s, R, fs):
    """VEd le long du bout coupé de la poutre portée, NEd dans son axe (positif, il tire sur l'attache) ; d'un joint par éclisses, MEd
    à l'autre bout (positif, il tend le bas)."""
    x1, y1, x2, y2 = _extent(_pieces(s, "ps"), fs)
    V, Nx, M = N(R.u.get("V_Ed")), N(R.u.get("N_Ed")), 0.0
    if R.get("cas"):
        c = R.cas[R.cas_gouv]
        V, Nx, M = c.V, c.N, c.M
    if M:
        sens, ry = (1 if M > 0 else -1), 0.36 * (y2 - y1)
        arc = [(x1 - 0.4 * fs - 1.7 * fs * math.cos(t), (y1 + y2) / 2 - sens * ry * math.sin(t)) for t in (math.radians(10 * i) for i in range(-7, 8))]
        s.append(_path(["fz"], [arc[:-1]]))
        _fleche(s, arc[-3], arc[-1], f"MEd = {ES.saisie(abs(M), 2)} kNm", fs, etiq=(x1 + 0.6 * fs, y1 - 1.5 * fs))
    if V:
        x, txt = x2 + 0.9 * fs, f"VEd = {ES.saisie(abs(V), 1)} kN"
        bouts = ((x, y2 - 0.7 * fs), (x, y2 + 3.3 * fs))
        _fleche(s, *bouts[::1 if V > 0 else -1], txt, fs, etiq=(x + _tw(txt, fs) / 2 + 0.8 * fs, y2 + 2.2 * fs))
    if Nx:                                                           # (entre deux rangées de boulons, la plus proche du milieu)
        rangs = sorted({round(e["cy"], 1) for e in _pieces(s, "bo") if e["t"] == "circle"})
        y = min(((a + b) / 2 for a, b in zip(rangs, rangs[1:])), key=lambda v: abs(v - (y1 + y2) / 2), default=y1 + 0.33 * (y2 - y1)) + 0.6 * fs
        bouts, txt = ((x2 - 4.6 * fs, y), (x2 - 0.4 * fs, y)), f"NEd = {ES.saisie(abs(Nx), 1)} kN"
        _fleche(s, *bouts[::1 if Nx > 0 else -1], txt, fs, etiq=(x2 - 0.5 * fs - _tw(txt, fs) / 2, y - 0.75 * fs))


def _pied(s, R, fs):
    """NEd en tête du poteau : positif, il comprime la platine."""
    boite, Nx = _extent(_pieces(s, "pp"), fs), N(R.u.N_Ed)
    if Nx and boite:
        x, y = (boite[0] + boite[2]) / 2, boite[1]
        _fleche(s, *((x, y + 0.9 * fs), (x, y + 4.0 * fs))[::1 if Nx > 0 else -1], f"NEd = {ES.saisie(abs(Nx), 1)} kN", fs, etiq=(x, y + 5.5 * fs))


def _lettres(s, R, fs):
    """Le groupe S et l'aile B (contre l'âme de la poutre portée), le groupe P et l'aile A (contre la porteuse, ou le poteau)."""
    if R.get("bolt_S") is None:
        return
    xf, y1, xt, _y2 = _extent(_pieces(s, "co"), fs)
    ya = R.tw_S / 2 + R.t_C                                        # le dehors de l'aile B
    xb = (_extent(_pieces(s, "bo"), fs) or (xf,))[0]                # le bout des boulons du groupe P
    for txt, x, y in (("aile A", xf + R.t_C + 0.6 * fs + _tw("aile A", fs) / 2, y1 + 0.9 * fs), ("aile B", xt + 0.5 * fs + _tw("aile B", fs) / 2, -ya),
                      ("groupe S" if R.bolt_S else "", xf + R.g_B + 1.8 * fs, ya + 1.3 * R.d_b + 1.6 * fs),
                      ("groupe P" if R.bolt_P else "", xb - 0.6 * fs - _tw("groupe P", fs) / 2, -R.tw_S / 2 - R.g_A - 0.5 * fs)):
        if txt:
            _label(s, x, y, txt, fs, cls=("gp",), nom=True)


AJOUTS = {"elevation": _effort, "coupe_aa": _pied, "plan": _lettres}


def vue(nom, dessin, R):
    """La vue ``nom`` (la fonction des schémas qui l'a faite) avec ce que la note y ajoute ; la boîte s'élargit à ce qui en sort."""
    s, fs, (x, y, w, h) = list(dessin.corps), dessin.fs, dessin.viewbox
    AJOUTS.get(nom, lambda *_: None)(s, R, fs)
    ajouts = _extent(s[len(dessin.corps):], fs)
    if ajouts is None:
        return dessin
    m = 0.4 * fs
    x1, y1, x2, y2 = min(x, ajouts[0] - m), min(y, ajouts[1] - m), max(x + w, ajouts[2] + m), max(y + h, ajouts[3] + m)
    return replace(dessin, corps=s, viewbox=(x1, y1, x2 - x1, y2 - y1))
