# -*- coding: utf-8 -*-
"""LE PEINTRE SVG de « Section quelconque » (spec § 14) : la SCÈNE commune à l'écran et à la note
(rdm/section_scene.scene, une seule géométrie : R2) peinte dans le ``g[data-sq-scene]`` de l'éditeur, avec les attributs
``data-sq-*`` que lisent js/sections_*.js — la matière exacte (arcs vrais), les pièces et les outils (le doigt les
touche), les traits des cotes, les numéros des outils, G, les axes, les explications (cachées, une par résultat qui
s'explique) et les signalements à leur zone.

Repère du dessin : x = y de la section, y = −z (le SVG descend) ; tout est en mm. Les textes gardent leur taille à
l'écran (``data-sq-fixe`` : js/sections_vue.js les recale à chaque zoom), posés là où le PLACEUR de la scène les a mis.
Les pastilles des cotes ne sont pas peintes ici : l'éditeur les pose depuis la réponse (``cotes[].ancre``, le centre
de leur étiquette dans la scène).

Rien n'est calculé ici (R3) : chaque point vient du moteur (la scène, le résultat, le tableau par opération) ; on
choisit, on compose, on formate. Les textes viennent de api_web/biblio_sections_phrases.py (R2).
"""
import math
from html import escape
from typing import Dict, List, Optional, Sequence, Tuple

COTES_W = ("haut", "bas", "droite", "gauche")
AXES_P = ("1+", "1-", "2+", "2-")
ETENDUE_AXES = 40.0          # les axes y et z (et les traits de coupe) courent sur 40 fois la taille de la section
PX_TEXTE = 12                # la taille des étiquettes du dessin (px à l'écran)
PX_NUMERO = 11


def _n(x: float) -> str:
    """Un nombre du dessin : 4 décimales au plus, sans zéro inutile."""
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _xy(p: Sequence[float]) -> Tuple[str, str]:
    return _n(p[0]), _n(-p[1])


def _ligne(p, q, cls: str, attrs: str = "") -> str:
    (x1, y1), (x2, y2) = _xy(p), _xy(q)
    return f'<line class="{cls}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"{attrs}/>'


def _seg(s: Dict, cls: str, attrs: str = "") -> str:
    return _ligne(s["de"], s["a"], cls, attrs)


def chemin(boucles: Sequence[Sequence[Dict]]) -> str:
    """Le ``d`` d'un chemin SVG fermé par boucle, depuis les arêtes du moteur (segments et ARCS exacts)."""
    d = []
    for b in boucles:
        if not b:
            continue
        x, y = _xy(b[0]["de"])
        d.append(f"M{x} {y}")
        for e in b:
            if e.get("type") == "arc":
                bal = float(e["balayage"])
                r = _n(float(e["rayon"]))
                if abs(bal) >= 359.999:              # un cercle entier : deux demi-arcs
                    t = math.radians(float(e["debut"]) + bal / 2.0)
                    mi = (e["centre"][0] + float(e["rayon"]) * math.cos(t), e["centre"][1] + float(e["rayon"]) * math.sin(t))
                    mx, my = _xy(mi)
                    d.append(f"A{r} {r} 0 0 {0 if bal > 0 else 1} {mx} {my}")
                    bal /= 2.0
                ax, ay = _xy(e["a"])
                d.append(f"A{r} {r} 0 {1 if abs(bal) > 180.0 else 0} {0 if bal > 0 else 1} {ax} {ay}")
            else:
                ax, ay = _xy(e["a"])
                d.append(f"L{ax} {ay}")
        d.append("Z")
    return "".join(d)


def _texte(p: Sequence[float], t: str, cls: str = "sq-et", px: int = PX_TEXTE, dx: float = 0.0, dy: Optional[float] = None,
           ancre: str = "middle", attrs: str = "") -> str:
    """Un texte à taille d'écran constante, CENTRÉ sur ``p`` (la place que la scène lui a donnée)."""
    x, y = _xy(p)
    dy = round(0.36 * px, 1) if dy is None else dy
    return (f'<text class="{cls}" data-sq-fixe data-sq-ancre="{x} {y}" data-sq-px="{px}" data-sq-dx="{_n(dx)}" data-sq-dy="{_n(dy)}" '
            f'text-anchor="{ancre}" x="{x}" y="{y}"{attrs}>{escape(t, quote=False)}</text>')


def _point(p: Sequence[float], cls: str, px: float = 3.5, attrs: str = "") -> str:
    x, y = _xy(p)
    return f'<circle class="{cls}" data-sq-fixe data-sq-ancre="{x} {y}" data-sq-px="{_n(px)}" cx="{x}" cy="{y}" r="1"{attrs}/>'


def _etiquettes(sc: Dict) -> Dict[str, Dict]:
    """Les étiquettes PLACÉES de la scène, par clé (celles sans place sont gardées : leur ancre reste un repère)."""
    return {e["cle"]: e for e in sc.get("etiquettes") or ()}


def ancres(sc: Dict) -> Dict[str, List[float]]:
    """Le centre de l'étiquette de chaque cote (sa pastille, posée par l'éditeur) : la place que le placeur lui a trouvée."""
    return {k: [round(e["centre"][0], 4), round(e["centre"][1], 4)] for k, e in _etiquettes(sc).items()}


def _taille(r: Dict, sc: Dict) -> float:
    b = r.get("boite") if r.get("ok") else None
    b = b or sc.get("boite") or [-100.0, 100.0, -100.0, 100.0]
    return max(b[1] - b[0], b[3] - b[2], 100.0)


# ================================================================================================ la scène
def peindre(sc: Dict, r: Dict, textes: Dict[str, str]) -> str:
    """Le contenu du ``g[data-sq-scene]`` : axes, matière, objets, traits des cotes, numéros, G, axes principaux,
    explications cachées, signalements."""
    et = _etiquettes(sc)
    L = ETENDUE_AXES * _taille(r, sc)
    out = []
    # les axes de la section, longs (la vue se déplace et zoome), et l'origine
    axes = f'<line data-sq-axe="y" x1="{_n(-L)}" y1="0" x2="{_n(L)}" y2="0"/><line data-sq-axe="z" x1="0" y1="{_n(-L)}" x2="0" y2="{_n(L)}"/>'
    # (rien encore : pas de noms — le choix de la première pièce est posé dessus)
    for k in ("O", "axe:y", "axe:z") if r.get("instances") else ():
        e = et.get(k)
        if e and e.get("place"):
            t = _texte(e["centre"], textes.get(k, k[-1]), "sq-et sq-et-ax")
            # (le nom d'un axe glisse le long de lui : l'écran le garde dans la vue, quel que soit son cadre — js/sections_vue.js)
            axes += t if k == "O" else t.replace("<text ", f'<text data-sq-glisse="{"x" if k == "axe:y" else "y"}" ', 1)
    out.append(f'<g class="sq-axes">{axes}</g>')
    if r.get("ok"):
        out.append(f'<path data-sq-matiere class="sq-matiere" fill-rule="evenodd" d="{chemin([b["aretes"] for b in sc["matiere"]])}"/>')
    out.append(f'<g data-sq-objets>{_objets(r, sc, L)}</g>')
    out.append(f'<g class="sq-cotes-traits">{_traits(sc, et)}</g>')
    out.append(f'<g class="sq-numeros">{_numeros(sc, et, textes)}</g>')
    if r.get("ok"):
        G = (r["yG"], r["zG"])
        g = _point(G, "sq-g-pt", 4.5)
        e = et.get("G")
        if e and e.get("place"):
            g += _texte(e["centre"], "G", "sq-et sq-et-g")
        out.append(f'<g data-sq-g class="sq-g">{g}</g>')
        for a in sc.get("axes") or ():
            if a["nom"] in ("1", "2"):
                lab = et.get(f"axe:{a['nom']}")
                t = _texte(lab["centre"], a["nom"], "sq-et sq-et-p") if lab and lab.get("place") else ""
                out.append(f'<g data-sq-axe="{a["nom"]}" class="sq-axe-p">{_ligne(a["de"], a["a"], "sq-axe-pl")}{t}</g>')
    out.append(f'<g class="sq-expls">{explications(sc, r, textes, et)}</g>')
    sig = []
    for s in r.get("signalements") or ():
        if s.get("zone") and s.get("niveau") != "information":
            sig.append(f'<g data-sq-signal="{escape(str(s.get("code") or ""))}" data-sq-objet="{s.get("objet") if s.get("objet") is not None else ""}">'
                       f'{_point(s["zone"], "sq-sig", 10)}</g>')
    out.append(f'<g class="sq-signaux">{"".join(sig)}</g>')
    return "".join(out)


def _objets(r: Dict, sc: Dict, L: float) -> str:
    """Les pièces (le doigt les touche), les outils (en tirets ; sans effet : marqués) et les coupes (leur trait)."""
    effets = {(o["objet"], o["copie"]): o.get("effet") for o in sc.get("outils") or ()}
    out = []
    for inst in r.get("instances") or ():
        role = inst["role"]
        cls = {"plein": "sq-piece", "trou": "sq-outil", "coupe": "sq-coupe"}.get(role, "sq-piece")
        ef = effets.get((inst["objet"], inst["copie"]))
        attrs = f' data-sq-effet="{ef}"' if ef else ""
        if inst.get("demi_plan"):
            p, u = inst["demi_plan"]["point"], inst["demi_plan"]["direction"]
            p1, p2 = (p[0] - L * u[0], p[1] - L * u[1]), (p[0] + L * u[0], p[1] + L * u[1])
            (x1, y1), (x2, y2) = _xy(p1), _xy(p2)
            forme = _ligne(p1, p2, "sq-trait-coupe") + f'<path class="sq-prise-coupe" d="M{x1} {y1}L{x2} {y2}"/>'
        else:
            forme = f'<path class="{cls}-c" fill-rule="evenodd" d="{chemin(inst.get("contours") or [])}"/>'
        out.append(f'<g data-sq-objet="{inst["objet"]}" data-sq-copie="{inst["copie"]}" data-sq-role="{role}" class="{cls}"{attrs}>{forme}</g>')
    return "".join(out)


def _traits(sc: Dict, et: Dict[str, Dict]) -> str:
    """Les traits de chaque cote (de la scène) : ligne ou arc de cote, rappels, cercle de mesure, points de mesure ; une
    cote qui n'est pas écrite au repos ne se montre qu'avec la sélection de son objet (``data-sq-sel-seul``)."""
    out = []
    for c in sc.get("cotes") or ():
        g = "".join(_ligne(t["de"], t["a"], "sq-cl") if t.get("type") != "arc" else f'<path class="sq-cl" d="{_arc_ouvert(t)}"/>'
                    for t in c.get("traits") or ())
        g += "".join(_ligne(t["de"], t["a"], "sq-rappel") for t in c.get("rappels") or ())
        g += "".join(f'<path class="sq-mesure" d="{_arc_ouvert(t)}"/>' if t.get("type") == "arc" else _ligne(t["de"], t["a"], "sq-mesure")
                     for t in c.get("mesure") or ())
        if c["sorte"] in ("arc", "corde"):
            g += "".join(_point(q, "sq-pm") for q in c.get("points") or ())
        e = et.get(c["cle"])
        if c["sorte"] == "designation" and e and e.get("filet"):
            g += _ligne(e["filet"][0], e["filet"][1], "sq-filet")
        if not g:
            continue
        out.append(f'<g class="sq-ct" data-sq-cote-trait="{escape(c["cle"])}"{"" if c["repos"] else " data-sq-sel-seul"}>{g}</g>')
    return "".join(out)


def _arc_ouvert(t: Dict) -> str:
    """Un arc de cote (ouvert) en chemin SVG."""
    (x0, y0), (x1, y1) = _xy(t["de"]), _xy(t["a"])
    bal = float(t["balayage"])
    r = _n(float(t["rayon"]))
    return f"M{x0} {y0}A{r} {r} 0 {1 if abs(bal) > 180.0 else 0} {0 if bal > 0 else 1} {x1} {y1}"


def _numeros(sc: Dict, et: Dict[str, Dict], textes: Dict[str, str]) -> str:
    """Les numéros des outils (② ②′ ②″), gris, à leur place : la note et « enlevée par ② » les citent."""
    out = []
    for n in sc.get("numeros") or ():
        cle = f"n:{n['objet']}:{n['copie']}"
        e = et.get(cle)
        if not e or not e.get("place"):
            continue
        out.append(_texte(e["centre"], textes.get(cle, str(n["objet"])), "sq-et sq-num", PX_NUMERO,
                          attrs=f' data-sq-numero="{n["objet"]}" data-sq-copie="{n["copie"]}"'))
    return "".join(out)


# ================================================================================================ les explications
def explications(sc: Dict, r: Dict, textes: Dict[str, str], et: Optional[Dict[str, Dict]] = None) -> str:
    """Les groupes cachés du dessin, un par résultat qui s'explique (spec § 10.3) : W de chaque côté (fibre, G et son
    axe, v, fibre d'origine enlevée, encart), axes principaux, Wpl (l'axe d'égales aires), G (les centres reliés à G),
    I_y et I_z (les bras), A (les zones ajoutées et enlevées)."""
    if not r.get("ok"):
        return ""
    et = et if et is not None else _etiquettes(sc)
    G = (r["yG"], r["zG"])
    vue = sc.get("boite") or r["boite"]
    out = []
    for k, f in (sc.get("fibres") or {}).items():
        out.append(_expl_fibre(k, f, G, textes, et))
    if r.get("Wpl_y") is not None:
        out.append(f'<g data-sq-expl="Wpl_y" class="sq-expl" style="display:none">'
                   f'{_ligne((vue[0], r["z_pl"]), (vue[1], r["z_pl"]), "sq-axepl")}{_point(G, "sq-pg", 4)}</g>')
    if r.get("Wpl_z") is not None:
        out.append(f'<g data-sq-expl="Wpl_z" class="sq-expl" style="display:none">'
                   f'{_ligne((r["y_pl"], vue[2]), (r["y_pl"], vue[3]), "sq-axepl")}{_point(G, "sq-pg", 4)}</g>')
    copies = [c for op in r.get("operations") or () for c in op.get("copies") or () if c.get("effet") != "sans_effet" and c.get("A")]
    bras_g = "".join(_ligne((c["y"], c["z"]), G, "sq-bras") + _point((c["y"], c["z"]), "sq-pt", 3) for c in copies)
    out.append(f'<g data-sq-expl="G" class="sq-expl" style="display:none">{bras_g}{_point(G, "sq-pg", 4)}</g>')
    iy = "".join(_ligne((c["y"], c["z"]), (c["y"], G[1]), "sq-bras") + _point((c["y"], c["z"]), "sq-pt", 3) for c in copies)
    out.append(f'<g data-sq-expl="Iy" class="sq-expl" style="display:none">{_ligne((vue[0], G[1]), (vue[1], G[1]), "sq-axeg")}{iy}'
               f'{_point(G, "sq-pg", 4)}</g>')
    iz = "".join(_ligne((c["y"], c["z"]), (G[0], c["z"]), "sq-bras") + _point((c["y"], c["z"]), "sq-pt", 3) for c in copies)
    out.append(f'<g data-sq-expl="Iz" class="sq-expl" style="display:none">{_ligne((G[0], vue[2]), (G[0], vue[3]), "sq-axeg")}{iz}'
               f'{_point(G, "sq-pg", 4)}</g>')
    zones = "".join(f'<path class="{"sq-zone-plus" if c["A"] > 0 else "sq-zone-moins"}" fill-rule="evenodd" d="{chemin(c.get("boucles") or [])}"/>'
                    for c in copies if c.get("boucles"))
    out.append(f'<g data-sq-expl="A" class="sq-expl" style="display:none">{zones}</g>')
    return "".join(out)


def _expl_fibre(k: str, f: Dict, G: Tuple[float, float], textes: Dict[str, str], et: Dict[str, Dict]) -> str:
    """W d'un côté : la fibre (tirets), G et son axe parallèle, la cote v, les points de la fibre ; si la fibre d'origine
    a été enlevée : sa ligne, « avant : 550 · enlevée par ② » et l'encart (l'écart, que l'éditeur grossit s'il est trop
    petit à l'écran)."""
    g = [f'<g data-sq-expl="W:{k}" class="sq-expl" style="display:none">',
         _seg(f["trait"], "sq-fibre", f' data-sq-fibre="{k}"'), _seg(f["axe_G"], "sq-axeg"), _seg(f["cote_v"], "sq-v", f' data-sq-v="{k}"')]
    e = et.get(f"v:{k}")
    if e and textes.get(f"v:{k}"):
        g.append(_texte(e["centre"], textes[f"v:{k}"], "sq-et sq-et-v"))
    g.extend(_point(q, "sq-pf", 4) for q in f.get("points") or ())
    og = f.get("origine")
    if og:
        g.append(_seg(og["trait"], "sq-fibre0", f' data-sq-fibre-origine="{k}"'))
        e = et.get(f"origine:{k}")
        if e and textes.get(f"origine:{k}"):
            g.append(_texte(e["centre"], textes[f"origine:{k}"], "sq-et sq-et-0"))
        u, p = f["direction"], f["point"]
        # (l'aplomb du point de la fibre sur la fibre d'origine : une projection d'affichage)
        dz = u[0] * (og["point"][0] - p[0]) + u[1] * (og["point"][1] - p[1])
        autre = (p[0] + u[0] * dz, p[1] + u[1] * dz)
        (cx, cy), (ax, ay) = _xy(p), _xy(autre)
        e = et.get(f"ecart:{k}")
        t = _texte(e["centre"], textes.get(f"ecart:{k}", ""), "sq-et sq-et-ecart") if e and textes.get(f"ecart:{k}") else ""
        g.append(f'<g data-sq-encart="{k}" data-sq-ecart="{og["ecart"]:.6g}" data-sq-centre="{cx} {cy}" data-sq-autre="{ax} {ay}">{t}</g>')
    g.append(_point(G, "sq-pg", 4))
    g.append("</g>")
    return "".join(g)


# ================================================================================================ la figure fixe (fiche)
def figure(prep: Dict) -> str:
    """La scène en figure FIXE (la fiche « Formules de section », sans l'éditeur) : la vue entière de la scène, la
    matière, les outils, les axes, G et les étiquettes du repos, à la taille que le placeur leur a donnée."""
    sc, r, textes = prep["scene"], prep["resultat"], prep["textes"]
    b = sc.get("boite") or [-100.0, 100.0, -100.0, 100.0]
    s = float(sc.get("echelle") or 1.0)
    fs = _n(float(sc.get("px") or PX_TEXTE) * s)
    vb = f"{_n(b[0])} {_n(-b[3])} {_n(b[1] - b[0])} {_n(b[3] - b[2])}"
    out = [f'<svg class="rdm-svg sq-figure" viewBox="{vb}" role="img" aria-label="Section">',
           f'<line class="sq-fig-axe" x1="{_n(b[0])}" y1="0" x2="{_n(b[1])}" y2="0"/><line class="sq-fig-axe" x1="0" y1="{_n(-b[3])}" x2="0" y2="{_n(-b[2])}"/>']
    if r.get("ok"):
        out.append(f'<path class="sq-fig-matiere" fill-rule="evenodd" d="{chemin([x["aretes"] for x in sc["matiere"]])}"/>')
    for o in sc.get("outils") or ():
        if o.get("contours"):
            out.append(f'<path class="sq-fig-outil" d="{chemin(o["contours"])}"/>')
    if r.get("ok"):
        x, y = _xy((r["yG"], r["zG"]))
        out.append(f'<circle class="sq-fig-g" cx="{x}" cy="{y}" r="{_n(3.0 * s)}"/>')
    for e in sc.get("etiquettes") or ():
        t = textes.get(e["cle"])
        if not t or not e.get("place") or e.get("groupe") != "repos":
            continue
        x, y = _xy(e["centre"])
        out.append(f'<text class="sq-fig-t" x="{x}" y="{y}" dy="0.35em" text-anchor="middle" style="font-size:{fs}px">{escape(t, quote=False)}</text>')
    out.append("</svg>")
    return "".join(out)
