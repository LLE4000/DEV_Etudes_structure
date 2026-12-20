# -*- coding: utf-8 -*-
"""La LECTURE d'un PDF comme l'œil le lit (lot DH, G1) — partagée par les quatre gardes de classe des notes.

Pour chaque page :
- les ÉTIQUETTES : les morceaux de texte du PDF (PyMuPDF ``get_texttrace``) écrits bout à bout fusionnés (un repli de
  police, un indice collé) ; pour chaque lettre, sa boîte d'ENCRE (le dessin de la lettre, lu dans les polices
  du dépôt par fontTools, à la taille et dans le sens du texte) et sa VISIBILITÉ (une lettre hors de la découpe
  courante n'est pas dans ``get_text`` avec ``TEXT_CLIP``) ; sa ZONE (« dessin », « cartouche »… : le relevé des
  textes, par le texte posé qu'elle est, sinon par le rectangle déclaré qui la contient) ;
- les PAIRES d'étiquettes dont l'encre est à moins de 3 pt : l'écart d'encre lettre à lettre, côte à côte et l'une
  sur l'autre, et le recouvrement (des MESURES : les seuils sont aux juges) ;
- l'OCCULTATION de chaque étiquette (``occultation.py`` : de TOUTES, dessin, calcul, cartouche — constat de relecture du
  16/12/2026) : la part de son encre qu'un fond, un trait, une pastille peints APRÈS elle cachent, et COMMENT elle est
  mesurée (« rien après », « pixels », « pixels fins », « géométrie », ou « non mesurable » : dit, jamais tu) ;
- les LIGNES comme l'œil les lit : les morceaux d'une même ligne de base (indices et exposants compris), dans l'ordre,
  séparés d'une espace quand l'œil en voit une — DANS LE SENS DE CHAQUE TEXTE (constat de relecture du 16/12/2026 :
  une cote, une étiquette tournée dans un dessin se lisent aussi ; une ligne porte son sens).

    python3.12 tests/outils_notes/lecture_pdf.py <dossier des rendus> <part> <nparts> <dossier de sortie>

Rien d'autre que pymupdf et fontTools (ni numpy, ni Pillow)."""
import functools
import json
import math
import os
import pickle
import sys
import time
import zlib

import pymupdf
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(os.path.dirname(ICI))
POLICES = os.path.join(RACINE, "ndc_pdf", "fonts")
SEUIL_PAIRE = 3.0             # (pt) deux étiquettes plus éloignées ne forment pas une paire mesurée


# ------------------------------------------------------------------ les polices du dépôt
@functools.lru_cache(maxsize=None)
def _polices():
    """Le nom PostScript de chaque police du dépôt → son fichier."""
    out = {}
    for f in sorted(os.listdir(POLICES)):
        if f.lower().endswith((".ttf", ".otf")):
            try:
                t = TTFont(os.path.join(POLICES, f), lazy=True)
                n = t["name"].getDebugName(6)
                if n and n not in out:
                    out[n] = os.path.join(POLICES, f)
                out.setdefault(os.path.splitext(f)[0], os.path.join(POLICES, f))
            except Exception:  # noqa: BLE001
                continue
    return out


@functools.lru_cache(maxsize=None)
def _police(nom):
    f = _polices().get(nom.split("+")[-1])
    if f is None:
        return None
    t = TTFont(f, lazy=True)
    return t, t.getBestCmap(), t.getGlyphSet(), t["head"].unitsPerEm


@functools.lru_cache(maxsize=None)
def _encre(nom, u):
    """La boîte d'encre d'un caractère (en cadratins, y vers le haut) ; None : pas d'encre ; "?" : police inconnue."""
    p = _police(nom)
    if p is None:
        return "?"
    t, cmap, gs, upem = p
    g = cmap.get(u)
    if g is None:
        return "?"
    bp = BoundsPen(gs)
    gs[g].draw(bp)
    if bp.bounds is None:
        return None
    x0, y0, x1, y1 = bp.bounds
    return (x0 / upem, y0 / upem, x1 / upem, y1 / upem)


def _boite_encre(span, ch):
    u, _gid, (ox, oy), bb = ch
    e = _encre(span["font"], u)
    if e is None:
        return None
    if e == "?":
        return tuple(bb) if bb[2] > bb[0] and chr(u).strip() else None
    s = span["size"]
    c, sn = span["dir"]
    xs, ys = [], []
    for gx in (e[0], e[2]):
        for gy in (e[1], e[3]):
            xs.append(ox + c * gx * s + sn * gy * s)
            ys.append(oy + sn * gx * s - c * gy * s)
    return (min(xs), min(ys), max(xs), max(ys))


# ------------------------------------------------------------------ les étiquettes
def etiquettes(page):
    """Les étiquettes de la page : dict texte, polices, taille, couleur, sens, lettres [(boîte d'encre, visible,
    caractère)], origine, boite (l'encre visible), coupees, visibles."""
    vis = set()
    for b in page.get_text("rawdict", flags=pymupdf.TEXT_CLIP | pymupdf.TEXT_PRESERVE_WHITESPACE |
                           pymupdf.TEXT_PRESERVE_LIGATURES)["blocks"]:
        for li in b.get("lines", []):
            for sp in li["spans"]:
                for ch in sp["chars"]:
                    vis.add((round(ch["origin"][0], 1), round(ch["origin"][1], 1), ch["c"]))
    spans = sorted((s for s in page.get_texttrace() if s["type"] != 3 and s["opacity"] > 0 and s["chars"]),
                   key=lambda s: s["seqno"])
    out, prec = [], None
    for s in spans:
        lettres = []
        for ch in s["chars"]:
            lettres.append((_boite_encre(s, ch), (round(ch[2][0], 1), round(ch[2][1], 1), chr(ch[0])) in vis, chr(ch[0])))
        o0 = s["chars"][0][2]
        fusion = False
        if prec is not None and prec["sens"] == tuple(s["dir"]):
            dern = prec["_fin"]
            c, sn = s["dir"]
            le_long = (o0[0] - dern[0]) * c + (o0[1] - dern[1]) * sn
            travers = abs(-(o0[0] - dern[0]) * sn + (o0[1] - dern[1]) * c)
            fusion = abs(le_long) < 0.35 and travers < 0.65 * max(prec["taille"], s["size"])
        if fusion:
            prec["seqnos"].append(s["seqno"])
            prec["texte"] += "".join(chr(ch[0]) for ch in s["chars"])
            prec["lettres"] += lettres
            prec["polices"].add(s["font"])
            prec["taille"] = max(prec["taille"], s["size"])
        else:
            prec = {"texte": "".join(chr(ch[0]) for ch in s["chars"]), "polices": {s["font"]}, "taille": s["size"],
                    "couleur": tuple(round(x, 3) for x in (s["color"] or ())), "sens": tuple(s["dir"]),
                    "lettres": lettres, "seqno": s["seqno"], "seqnos": [], "origine": (round(o0[0], 2), round(o0[1], 2))}
            prec["seqnos"].append(s["seqno"])
            out.append(prec)
        last = s["chars"][-1]
        c, sn = s["dir"]
        bb = last[3]
        if abs(c) >= abs(sn):
            prec["_fin"] = ((bb[2] if c > 0 else bb[0]), last[2][1])
        else:
            prec["_fin"] = (last[2][0], (bb[1] if sn < 0 else bb[3]))
    for e in out:
        bxs = [b for b, v, _c in e["lettres"] if b is not None and v]
        e["boite"] = (min(b[0] for b in bxs), min(b[1] for b in bxs), max(b[2] for b in bxs), max(b[3] for b in bxs)) \
            if bxs else None
        e["coupees"] = "".join(c for b, v, c in e["lettres"] if b is not None and not v and c.strip())
        e["visibles"] = sum(1 for b, v, c in e["lettres"] if b is not None and v and c.strip())
        e.pop("_fin", None)
    return out


def _ecarts(a, b):
    """L'écart d'encre entre deux étiquettes, lettre à lettre (lettres visibles) : le plus petit écart côte à côte
    (lettres qui se font face en hauteur), l'un sur l'autre (qui se font face en largeur), et le plus grand
    recouvrement (dans la direction où il est le plus petit)."""
    cote, dessus, recouv = math.inf, math.inf, 0.0
    la = [x for x, v, _c in a["lettres"] if x is not None and v]
    lb = [x for x, v, _c in b["lettres"] if x is not None and v]
    for p in la:
        for q in lb:
            gx = max(p[0], q[0]) - min(p[2], q[2])
            gy = max(p[1], q[1]) - min(p[3], q[3])
            if gx < 0 and gy < 0:
                recouv = max(recouv, min(-gx, -gy))
            hy = min(p[3], q[3]) - max(p[1], q[1])
            hx = min(p[2], q[2]) - max(p[0], q[0])
            if hy > 0.3 * min(p[3] - p[1], q[3] - q[1]):
                cote = min(cote, gx)
            if hx > 0.3 * min(p[2] - p[0], q[2] - q[0]):
                dessus = min(dessus, gy)
    return cote, dessus, recouv


def paires(E, seuil=SEUIL_PAIRE):
    """Les paires d'étiquettes (indices) dont l'encre visible est à moins de ``seuil`` pt, et leurs écarts."""
    idx = sorted((i for i, e in enumerate(E) if e["boite"] is not None), key=lambda i: E[i]["boite"][0])
    out = []
    for n, i in enumerate(idx):
        ax0, ay0, ax1, ay1 = E[i]["boite"]
        for j in idx[n + 1:]:
            bx0, by0, bx1, by1 = E[j]["boite"]
            if bx0 > ax1 + seuil:
                break
            if by0 > ay1 + seuil or ay0 > by1 + seuil:
                continue
            cote, dessus, recouv = _ecarts(E[i], E[j])
            out.append((min(i, j), max(i, j), None if cote == math.inf else round(cote, 3),
                        None if dessus == math.inf else round(dessus, 3), round(recouv, 3)))
    return out


# ------------------------------------------------------------------ les zones
def _zones_page(rel, n, H):
    """Les zones déclarées sur la page ``n`` (rectangles en coordonnées du PDF lu, y vers le bas), et les textes posés
    du relevé sur cette page, par leur origine."""
    zs = []
    for k, z in enumerate(rel["zones"]):
        if z["page"] == n:
            x0, y0, x1, y1 = z["rect"]
            zs.append((k, z["nom"], (x0, H - y1, x1, H - y0)))
    textes = {}
    for t in rel["textes"]:
        if t[0] == n:
            textes.setdefault((round(t[1]), round(H - t[2])), []).append(t)
    return zs, textes


def zone_de(e, zs, textes, rel):
    """La zone d'une étiquette : celle du texte posé qu'elle est (le relevé : la zone ouverte quand il a été posé, ou
    aucune — « calcul »), sinon (un texte que le relevé n'a pas vu passer) la plus petite zone déclarée qui contient le
    centre de son encre ; « calcul » hors de toute zone."""
    ox, oy = e["origine"]
    for dx in (0, -1, 1):
        for dy in (0, -1, 1):
            for t in textes.get((round(ox) + dx, round(oy) + dy), ()):
                if abs(t[1] - ox) < 0.8 and t[5] and e["texte"].startswith(t[5][:1]):
                    return (rel["zones"][t[7]]["nom"], t[7]) if t[7] >= 0 else ("calcul", -1)
    if e["boite"] is None:
        return "calcul", -1
    cx, cy = (e["boite"][0] + e["boite"][2]) / 2, (e["boite"][1] + e["boite"][3]) / 2
    meilleur = None
    for k, nom, (x0, y0, x1, y1) in zs:
        if x0 - 0.5 <= cx <= x1 + 0.5 and y0 - 0.5 <= cy <= y1 + 0.5:
            a = (x1 - x0) * (y1 - y0)
            if meilleur is None or a < meilleur[0]:
                meilleur = (a, nom, k)
    return (meilleur[1], meilleur[2]) if meilleur else ("calcul", -1)


# ------------------------------------------------------------------ les lignes comme l'œil
def lignes(E):
    """Les lignes de la page, DANS LE SENS DE CHAQUE TEXTE : les étiquettes d'un même sens et d'une même ligne de base
    (± 0,35 de la taille : indices et exposants compris), proches (moins de 1,5 taille entre deux), dans l'ordre de
    lecture ; une espace là où l'œil en voit une (plus de 0,2 taille de blanc). Rend [(x0, y, x1, taille, texte,
    [indices des étiquettes], sens)] — pour une ligne horizontale, (x0, y, x1) dans la page ; pour une autre, (début, ligne
    de base, fin) dans le repère du texte (le long du sens, en travers)."""
    par_sens = {}
    for i, e in enumerate(E):
        if e["boite"] is not None:
            par_sens.setdefault((round(e["sens"][0], 3), round(e["sens"][1], 3)), []).append(i)
    out = []
    for sens in sorted(par_sens, key=lambda s: (s != (1.0, 0.0), s)):
        out += _lignes_sens(E, par_sens[sens], sens)
    return out


def _lignes_sens(E, idx, sens):
    c, sn = sens
    horizontal = sens == (1.0, 0.0)

    def le_long(x, y):
        return x * c + y * sn

    def travers(x, y):
        return -x * sn + y * c

    def etendue(e):                                         # (début, fin) de l'encre le long du sens
        x0, y0, x1, y1 = e["boite"]
        us = [le_long(x, y) for x in (x0, x1) for y in (y0, y1)]
        return min(us), max(us)

    ou = {i: (le_long(*E[i]["origine"]), travers(*E[i]["origine"]), etendue(E[i])) for i in idx}
    idx = sorted(idx, key=lambda i: (ou[i][1], ou[i][0]))
    groupes = []
    for i in idx:
        e = E[i]
        _u, v, (a0, a1) = ou[i]
        t = e["taille"]
        place = None
        for g in reversed(groupes[-60:]):
            if abs(g["y"] - v) <= 0.35 * max(g["t"], t):
                if any(abs(ou[j][2][0] - a1) < 1.5 * t or abs(a0 - ou[j][2][1]) < 1.5 * t
                       or (ou[j][2][0] <= a0 <= ou[j][2][1]) for j in g["m"]):
                    place = g
                    break
        if place is None:
            groupes.append({"y": v, "t": t, "m": [i]})
        else:
            place["m"].append(i)
            if t > place["t"]:
                place["t"], place["y"] = t, v
    out = []
    for g in groupes:
        m = sorted(g["m"], key=lambda j: ou[j][2][0])
        texte, fin = "", None
        for j in m:
            e = E[j]
            a0, a1 = ou[j][2]
            if fin is not None and a0 - fin > 0.2 * g["t"] and not texte.endswith(" ") and not e["texte"].startswith(" "):
                texte += " "
            texte += e["texte"]
            fin = a1 if fin is None else max(fin, a1)
        debut = ou[m[0]][2][0]
        out.append((round(debut, 2), round(g["y"], 2), round(fin, 2), round(g["t"], 2), " ".join(texte.split()), m,
                    (1.0, 0.0) if horizontal else sens))
    return out


# ------------------------------------------------------------------ un document
def lire(pdf, rel):
    """La lecture d'un document : [page] où page = dict n, w, h, etiquettes (compactes), paires, lignes, occultees."""
    from outils_notes import occultation as OC
    out = []
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        for p in d:
            n = p.number + 1
            W, H = p.rect.width, p.rect.height
            E = etiquettes(p)
            zs, textes = _zones_page(rel, n, H)
            for e in E:
                e["zone"], e["zone_k"] = zone_de(e, zs, textes, rel)
            mesures = OC.mesurer(pdf, p, p.number, E)
            compactes = [dict(texte=e["texte"], taille=round(e["taille"], 3), polices=sorted(e["polices"]),
                              couleur=e["couleur"], sens=e["sens"], origine=e["origine"],
                              boite=tuple(round(v, 2) for v in e["boite"]) if e["boite"] else None,
                              coupees=e["coupees"], visibles=e["visibles"], zone=e["zone"], zone_k=e["zone_k"],
                              cachee=mes[0], mesure=mes[1]) for e, mes in zip(E, mesures)]
            zones = [(k, nom, tuple(round(v, 2) for v in r)) for k, nom, r in zs]
            out.append(dict(n=n, w=round(W, 2), h=round(H, 2), etiquettes=compactes, paires=paires(E),
                            lignes=lignes(E), zones=zones))
    return out


def main():
    sys.path.insert(0, os.path.dirname(ICI))
    rendus, part, nparts, sortie = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    with open(os.path.join(rendus, "index.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    from outils_notes import sources as CO
    ids = [k for k in sorted(index) if not index[k].get("erreur")][part::nparts]
    t0 = time.time()
    erreurs = {}
    for ident in ids:
        nom = CO.nom_fichier(ident)
        try:
            with open(os.path.join(rendus, nom + ".pdf"), "rb") as fh:
                pdf = fh.read()
            with open(os.path.join(rendus, nom + ".rel"), "rb") as fh:
                rel = pickle.loads(zlib.decompress(fh.read()))
            lec = lire(pdf, rel)
            with open(os.path.join(sortie, nom + ".lec"), "wb") as fh:
                fh.write(zlib.compress(pickle.dumps(lec, protocol=4), 6))
        except Exception as err:  # noqa: BLE001
            erreurs[ident] = f"{type(err).__name__}: {str(err)[:300]}"
    with open(os.path.join(sortie, f"erreurs_{part}.json"), "w", encoding="utf-8") as fh:
        json.dump(erreurs, fh, ensure_ascii=False, indent=0)
    print(f"LECTURE part {part}/{nparts} : {len(ids)} documents, {len(erreurs)} erreurs, {time.time() - t0:.0f} s",
          file=sys.stderr)
    os._exit(0)


if __name__ == "__main__":
    main()
