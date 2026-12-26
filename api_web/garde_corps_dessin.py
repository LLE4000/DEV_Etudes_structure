"""Le dessin d'ÉCRAN du garde-corps : l'élévation qui se RÈGLE (25/12/2026).

Ce n'est pas le dessin de la note (``acier/garde_corps/schemas.py``, qui cote tout pour l'impression) : c'est celui où l'on
travaille. Il ne montre que le garde-corps — la dalle, les montants, la main courante, le remplissage, les fixations — et
ce qui se règle dessus :

  * une COTE bleue se touche et se tape (``data-plan-cote`` : H, la longueur d'un tronçon, l'entraxe des montants, celui des
    barreaux) ;
  * une PIÈCE se touche pour choisir sa section (``data-plan-pk`` : montant, console, main courante, barreaux, lisses) ; une
    fixation mène à sa rubrique (``data-plan-champ``) ;
  * une pièce qui NE TIENT PAS est rouge — rien d'autre n'est en couleur.

Ni charge, ni phrase, ni pourcentage : les charges sont dans leur rubrique et sur la coupe, les taux dans les résultats.

Le dessin est composé DEUX fois — pour une feuille large (PC, tablette) et pour une feuille étroite (téléphone) — parce
qu'un texte de dessin réduit au téléphone ne se lit plus : la mécanique est celle de tous les dessins de l'écran
(``dessin_formats.deux`` : un seul ``<svg class="dx">``, celui que la toile zoome, et sa feuille de style qui montre la
composition qui convient à la feuille). Aucun texte sous 9 px à l'écran (``dessin_formats.PETIT``) : la composition large est
lue à neuf dixièmes de sa taille sur la toile d'un PC — son plus petit texte fait donc 10,5 unités.

Les positions viennent du moteur (``res["geometrie"]`` : montants, travées, tronçons) ; les barreaux, de la règle du dessin
de la note (``schemas._xs_barreaux``) — une source."""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

from acier import ecriture as EC
from acier.garde_corps import charges as CH
from acier.garde_corps import schemas as SC
from acier.profiles.designation import ecrite

from . import commun as C
from . import dessin_formats as DF

# les deux compositions : largeur de la feuille (px), marges, hauteurs mini et maxi du garde-corps dessiné, tailles des textes
# (``t`` : une cote ; ``tn`` : un nom ; ``tu`` : l'unité du dessin, son plus petit texte)
LARGE = {"cle": "l", "W": 720.0, "g": 60.0, "d": 24.0, "haut": 48.0, "h_min": 150.0, "h_max": 232.0, "t": 12.0, "tn": 11.0, "tu": 10.5}
ETROIT = {"cle": "e", "W": 350.0, "g": 52.0, "d": 12.0, "haut": 46.0, "h_min": 116.0, "h_max": 156.0, "t": 12.0, "tn": 10.5, "tu": 9.5}
EP_DALLE = 14.0         # l'épaisseur dessinée de la dalle (px)
PAS_MINI = 3.6          # deux barreaux dessinés à moins de cela (px) se confondent : on en dessine un sur k


def _f(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _larg(txt: str, t: float) -> float:
    """La largeur PRUDENTE d'un texte à la taille ``t`` (px) : assez pour sa pastille, jamais trop peu."""
    n = 0.0
    for ch in txt:
        n += 0.22 if ch in "\u202f\u2009" else 0.3 if ch in " \xa0" else 0.34 if ch in ".,:;·'|il1" else 0.78 if ch in "mMW×" else 0.62
    return n * t


def _pts(pts: Sequence[Tuple[float, float]]) -> str:
    return " ".join(f"{_f(x)},{_f(y)}" for x, y in pts)


def _symbole(sym: str, t: float) -> str:
    """Un symbole dans un texte de dessin : « q_h » s'écrit q, son indice plus bas et plus petit."""
    tete, _, ind = sym.partition("_")
    if not ind:
        return f'<tspan class="s">{C.esc(tete)}</tspan>'
    return (f'<tspan class="s">{C.esc(tete)}</tspan><tspan class="s" dy="{_f(0.26 * t)}" font-size="{_f(0.72 * t)}">{C.esc(ind)}</tspan>'
            f'<tspan dy="{_f(-0.26 * t)}" font-size="{_f(0.5 * t)}"> </tspan>')


def etiquette(x: float, y: float, sym: str, val: str, t: float, donnee: Optional[Dict] = None, dire: str = "", rot: float = 0.0,
              unite: str = "", champ: str = "") -> str:
    """Une cote ou une valeur, centrée en (x, y) : MODIFIABLE (``donnee`` = {chemin, valeur, unite}) — une pastille bleue qu'on
    touche et qu'on tape ; ou qui MÈNE à son champ (``champ`` : une valeur qui dépend d'un choix, la charge d'un usage) ; ou
    calculée (grise, sur un fond qui masque sa ligne). Au doigt, sa tolérance est l'AIMANT de ``js/plan.js`` (14 px autour
    du cadre d'une petite cible déclarée bouton) : pas de zone agrandie ici, elle prendrait la pièce voisine."""
    brut = (sym.replace("_", "") + " " if sym else "") + val + (" " + unite if unite else "")
    w, h = _larg(brut, t) + 14.0, t + 8.0
    tr = f' transform="translate({_f(x)} {_f(y)}){f" rotate({_f(rot)})" if rot else ""}"'
    s = _symbole(sym, t) + " " if sym else ""
    u = f'<tspan class="u"> {C.esc(unite)}</tspan>' if unite else ""
    corps = (f'<rect class="f" x="{_f(-w / 2)}" y="{_f(-h / 2)}" width="{_f(w)}" height="{_f(h)}" rx="{_f(h / 2)}"/>'
             f'<text y="{_f(0.355 * t)}" font-size="{_f(t)}" text-anchor="middle">{s}{C.esc(val)}{u}</text>')
    if not donnee and not champ:
        return f'<g class="gcd-c"{tr}>{corps}</g>'
    geste = f'data-plan-champ="{C.esc(champ)}"' if champ else f'data-plan-cote="{C.esc(json.dumps(donnee, ensure_ascii=False))}"'
    return (f'<g class="gcd-c ed"{tr} {geste} role="button" tabindex="0" aria-label="{C.esc(dire)}"><title>{C.esc(dire)}</title>{corps}</g>')


def piece(classe: str, role: str, dire: str, formes: str, champ: str = "") -> str:
    """Une PIÈCE qu'on touche : son sélecteur de section (``role``), ou le champ de sa rubrique (``champ``)."""
    geste = f'data-plan-champ="{C.esc(champ)}"' if champ else f'data-plan-pk="{C.esc(role)}"'
    return f'<g class="gcd-p {classe}" {geste} role="button" tabindex="0" aria-label="{C.esc(dire)}"><title>{C.esc(dire)}</title>{formes}</g>'


def _borne(v: float, mini: float, maxi: float) -> float:
    return max(mini, min(maxi, v))


def _composer(res: Dict, cas: Dict, cfg: Dict) -> Tuple[str, float]:
    """UNE composition de l'élévation, pour une feuille de largeur ``cfg["W"]`` : (le contenu du <svg>, sa hauteur)."""
    geo = res["geometrie"]
    g_cas = cas["geometrie"]
    H, Lt = float(geo["H"]), float(geo["L_total"])
    systeme = geo.get("systeme", "montants")
    montants, travees = geo.get("montants") or [], geo.get("travees") or []
    rp, fx = res.get("remplissage") or {}, res.get("fixation") or {}
    pl = fx.get("platine") or {}
    typ_fix = fx.get("type", "platine")
    lat = typ_fix == "laterale" and systeme == "montants"
    pente = float(geo.get("pente") or 0.0)
    ca, sa = math.cos(math.radians(pente)), math.sin(math.radians(pente))
    t, tn = cfg["t"], cfg["tn"]
    # l'échelle : le garde-corps tient dans la feuille, à ses proportions ; trop plat (très long), il garde une hauteur lisible
    Wd = cfg["W"] - cfg["g"] - cfg["d"]
    s = min(Wd / (Lt * ca), (cfg["h_max"] + (90.0 if pente else 0.0)) / (H + Lt * sa))
    sx = s
    sy = s if pente else max(s, cfg["h_min"] / H)
    X0 = cfg["g"] + (Wd - Lt * ca * sx) / 2
    Y0 = cfg["haut"] + (H + Lt * sa) * sy
    theta = math.degrees(math.atan2(sa * sy, ca * sx)) if pente else 0.0

    def px(x: float) -> float:
        return X0 + x * ca * sx

    def py(x: float, h: float = 0.0) -> float:
        return Y0 - x * sa * sy - h * sy

    def bande(xa: float, xb: float, h: float, ep: float) -> List[Tuple[float, float]]:
        """Une pièce LONGUE (main courante, lisse) d'axe à la hauteur ``h``, d'épaisseur ``ep`` px : elle suit la pente."""
        return [(px(xa), py(xa, h) - ep / 2), (px(xb), py(xb, h) - ep / 2), (px(xb), py(xb, h) + ep / 2), (px(xa), py(xa, h) + ep / 2)]

    # les pièces, à l'échelle, dans des bornes qui les gardent visibles sans les grossir
    _, b_post = SC._dim_sec(res.get("section_montant"))
    h_mc, _ = SC._dim_sec((res.get("lisse") or {}).get("section"))
    cons = res.get("console") or {}
    h_c, b_c = SC._dim_sec(cons.get("section"))
    wp = _borne((b_post if systeme == "montants" else b_c) * sx, 3.0, 6.5)
    hm = _borne(h_mc * sy, 4.0, 7.5)
    ep_dalle = EP_DALLE
    d_h, bp_px = 0.0, 0.0
    if lat:
        d_h = max(float(geo.get("d_h") or 0.0) * sy, 2.0)
        bp_px = max(float(pl.get("bp") or 150.0) * sy, 12.0)
        ep_dalle = max(EP_DALLE, d_h + bp_px + 6.0)
    lp_px = _borne(float(pl.get("lp") or 150.0) * sx, 10.0, 22.0)
    ne_tient = {e["cle"] for e in res.get("elements", []) if e.get("taux") is not None and e["taux"] > 1}
    fix_ko = bool(ne_tient & {"soudure", "ancrage", "platine"}) or fx.get("statut") == "refus"
    cle = cfg["cle"]
    o: List[str] = [f'<defs><pattern id="gcd-h-{cle}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                    f'<line class="gcd-ha" x1="0" y1="0" x2="0" y2="6"/></pattern></defs>']
    marge = 12.0 / (ca * sx)
    y_haut_max = py(Lt, H) - hm / 2
    # le mur, derrière une main courante murale
    if systeme == "mur":
        o.append(f'<polygon class="gcd-paroi" points="{_pts([(px(-marge), py(-marge, H) - 30), (px(Lt + marge), py(Lt + marge, H) - 30), (px(Lt + marge), py(Lt + marge)), (px(-marge), py(-marge))])}"/>')
    # la dalle : son dessus suit la pente
    dalle = [(px(-marge), py(-marge)), (px(Lt + marge), py(Lt + marge)), (px(Lt + marge), py(Lt + marge) + ep_dalle), (px(-marge), py(-marge) + ep_dalle)]
    o.append(f'<polygon class="gcd-dalle" points="{_pts(dalle)}"/><polygon class="gcd-hach" fill="url(#gcd-h-{cle})" points="{_pts(dalle)}"/>'
             f'<line class="gcd-sol" x1="{_f(dalle[0][0])}" y1="{_f(dalle[0][1])}" x2="{_f(dalle[1][0])}" y2="{_f(dalle[1][1])}"/>')
    # le remplissage : sa lisse basse, puis les barreaux, les lisses ou le panneau
    typ = rp.get("type")
    tp_px = 3.0 if systeme == "montants" and typ_fix in ("platine", "soudee") else 0.0
    h_lb = None
    if typ in ("barreaux", "panneau") and rp.get("section_basse"):
        h_lb = float(rp["h_bas"]) if rp.get("h_bas") is not None else 100.0
        o.append(f'<polygon class="gcd-a2" points="{_pts(bande(0.0, Lt, h_lb, 3.0))}"/>')

    def y_dessous(x: float) -> float:              # le dessous de la main courante
        return py(x, H) + hm / 2

    def y_bas(x: float) -> float:                  # le dessus de la lisse basse, ou le pied du remplissage
        return (py(x, h_lb) - 1.5) if h_lb is not None else py(x) - tp_px - 6.0
    xs_b: List[float] = []
    if typ == "barreaux" and rp.get("verif"):
        eb = float(rp["entraxe"])
        fs_kit = SC._fs(Lt)
        xs_b = SC._xs_barreaux(travees, eb, max(b_post if systeme == "montants" else b_c, SC.MIN_VIS * fs_kit), fs_kit)
        k = max(1, int(math.ceil(PAS_MINI / max(eb * ca * sx, 1e-6))))
        wb = _borne(SC._dim_sec(rp.get("section"))[1] * sx, 1.2, 2.2)
        traits = "".join(f'<line x1="{_f(px(x))}" y1="{_f(y_dessous(x))}" x2="{_f(px(x))}" y2="{_f(y_bas(x))}" stroke-width="{_f(wb)}"/>' for x in xs_b[::k])
        zones = "".join(f'<polygon class="z" points="{_pts([(px(tr["x0"]), y_dessous(tr["x0"])), (px(tr["x0"] + tr["L"]), y_dessous(tr["x0"] + tr["L"])), (px(tr["x0"] + tr["L"]), y_bas(tr["x0"] + tr["L"])), (px(tr["x0"]), y_bas(tr["x0"]))])}"/>' for tr in travees)
        o.append(piece("gcd-bar" + (" nok" if "barreau" in ne_tient else ""), "barreau",
                       f'Barreaux {ecrite(rp["section"]["nom"])} : choisir la section', zones + traits))
    elif typ == "lisses" and rp.get("verif"):
        el, nl = float(rp["entraxe"]), int(rp.get("n") or 1)
        formes = ""
        for i in range(1, nl + 1):
            if (H - i * el) * sy > 8.0:
                formes += f'<polygon class="z" points="{_pts(bande(0.0, Lt, H - i * el, 16.0))}"/><polygon points="{_pts(bande(0.0, Lt, H - i * el, 3.0))}"/>'
        o.append(piece("gcd-lis" + (" nok" if "lisse_inter" in ne_tient else ""), "lisse_inter",
                       f'Lisses {ecrite((rp.get("section") or {}).get("nom", ""))} : choisir la section', formes))
    elif typ == "panneau":
        for tr in travees:
            xa, xb = tr["x0"] + (wp / 2 + 3.0) / (ca * sx), tr["x0"] + tr["L"] - (wp / 2 + 3.0) / (ca * sx)
            if px(xb) - px(xa) < 10:
                continue
            p4 = [(px(xa), y_dessous(xa) + 3), (px(xb), y_dessous(xb) + 3), (px(xb), y_bas(xb) - 2), (px(xa), y_bas(xa) - 2)]
            cx, cy = (p4[0][0] + p4[1][0]) / 2, (p4[0][1] + p4[3][1]) / 2
            o.append(f'<polygon class="gcd-verre" points="{_pts(p4)}"/><path class="gcd-reflet" d="M{_f(cx - 9)} {_f(cy + 5)}l10 -10M{_f(cx - 2)} {_f(cy + 7)}l10 -10"/>')
    # les montants (ou, au mur, les consoles vues de bout sur leur platine), puis leurs fixations
    formes_m, formes_f = "", ""
    zm = min(22.0, 0.36 * min((tr["L"] for tr in travees), default=Lt) * ca * sx) if travees else 22.0
    for m in montants:
        x, xe = m["x"], px(m["x"])
        if systeme == "mur":
            yc = py(x, H) + hm / 2 + _borne(h_c * sy, 6.0, 11.0) / 2
            hc = _borne(h_c * sy, 6.0, 11.0)
            if typ_fix in ("platine", "soudee"):
                formes_f += f'<rect x="{_f(xe - lp_px / 2)}" y="{_f(yc - 9)}" width="{_f(lp_px)}" height="18" rx="1.5"/>'
            formes_m += (f'<rect class="z" x="{_f(xe - zm / 2)}" y="{_f(yc - 14)}" width="{_f(zm)}" height="28"/>'
                         f'<rect x="{_f(xe - wp / 2)}" y="{_f(yc - hc / 2)}" width="{_f(wp)}" height="{_f(hc)}"/>')
            continue
        y_pied = py(x) - tp_px
        bas = py(x) + (d_h + bp_px if lat else 9.0 if typ_fix == "scellee" else -tp_px)
        formes_m += (f'<rect class="z" x="{_f(xe - zm / 2)}" y="{_f(py(x, H))}" width="{_f(zm)}" height="{_f(max(y_pied - py(x, H), 1))}"/>'
                     f'<rect x="{_f(xe - wp / 2)}" y="{_f(py(x, H))}" width="{_f(wp)}" height="{_f(max(bas - py(x, H), 1))}"/>')
        if lat:                                    # la platine sur le nez de dalle, ses chevilles
            ya = py(x) + d_h
            formes_f += (f'<rect x="{_f(xe - lp_px / 2)}" y="{_f(ya)}" width="{_f(lp_px)}" height="{_f(bp_px)}" rx="1.2"/>'
                         + "".join(f'<circle class="pt" cx="{_f(xe + i * lp_px * 0.3)}" cy="{_f(ya + bp_px * (0.5 + j * 0.28))}" r="1.3"/>' for i in (-1, 1) for j in (-1, 1)))
        elif typ_fix == "platine":                 # la platine sur la dalle, ses chevilles dans la dalle
            formes_f += (f'<rect x="{_f(xe - lp_px / 2)}" y="{_f(py(x) - 3)}" width="{_f(lp_px)}" height="3" rx=".8"/>'
                         f'<path class="tr" d="M{_f(xe - lp_px * 0.32)} {_f(py(x))}v8M{_f(xe + lp_px * 0.32)} {_f(py(x))}v8"/>')
        elif typ_fix == "soudee":                  # le support en acier, les deux cordons au pied
            formes_f += (f'<rect x="{_f(xe - lp_px / 2)}" y="{_f(py(x) - 3)}" width="{_f(lp_px)}" height="3" rx=".8"/>'
                         f'<path d="M{_f(xe - wp / 2)} {_f(y_pied)}h-4l4 -4zM{_f(xe + wp / 2)} {_f(y_pied)}h4l-4 -4z"/>')
        else:                                      # scellé : la réservation dans la dalle
            formes_f += f'<rect class="res" x="{_f(xe - wp / 2 - 3)}" y="{_f(py(x))}" width="{_f(wp + 6)}" height="11"/>'
    if formes_f:
        o.append(piece("gcd-fx" + (" nok" if fix_ko else ""), "", "Fixation : la régler", formes_f, champ="fixation/type"))
    if formes_m:
        role = "montant" if systeme == "montants" else "console"
        sec = (res.get("section_montant") if systeme == "montants" else cons.get("section")) or {}
        o.append(piece("gcd-m" + (" nok" if role in ne_tient else ""), role,
                       f'{"Montants" if role == "montant" else "Consoles"} {ecrite(sec.get("nom", ""))} : choisir la section', formes_m))
    # la main courante, sur toute la longueur, par-dessus
    sec_l = (res.get("lisse") or {}).get("section") or {}
    o.append(piece("gcd-mc" + (" nok" if "lisse" in ne_tient else ""), "lisse", f'Main courante {ecrite(sec_l.get("nom", ""))} : choisir la section',
                   f'<polygon class="z" points="{_pts(bande(0.0, Lt, H, 22.0))}"/><polygon points="{_pts(bande(0.0, Lt, H, hm))}"/>'))
    # un bout ancré dans un mur
    for r in geo.get("reprises_mur", []):
        debut = r["ou"] == "début"
        x = 0.0 if debut else Lt
        xg = px(x) - (12.0 if debut else 0.0)
        o.append(f'<rect class="gcd-murb" x="{_f(xg)}" y="{_f(py(x, H) - 16)}" width="12" height="{_f(py(x) - py(x, H) + 16)}"/>'
                 f'<rect class="gcd-hach" fill="url(#gcd-h-{cle})" x="{_f(xg)}" y="{_f(py(x, H) - 16)}" width="12" height="{_f(py(x) - py(x, H) + 16)}"/>')
    # les tronçons d'un garde-corps en L ou en U : leur limite (l'angle)
    bornes = [0.0]
    for ent in geo.get("entraxes") or []:
        bornes.append(bornes[-1] + sum(ent))
    for x in bornes[1:-1]:
        o.append(f'<line class="gcd-axe" x1="{_f(px(x))}" y1="{_f(py(x, H) - hm / 2 - 34)}" x2="{_f(px(x))}" y2="{_f(py(x) + ep_dalle + 6)}"/>')
    # ---------------------------------------------------------------- ce qui se lit et se règle
    # les noms des montants, au-dessus ; trop serrés : le premier, le dernier, celui qui gouverne
    a_e = typ == "barreaux" and len(xs_b) >= 2
    dy_nom = 28.0 if a_e else 11.0
    gouv = SC._gouvernant_nom(res)
    noms = [(m["x"], m["nom"] if systeme == "montants" else m["nom"].replace("M", "C")) for m in montants]
    coins = set(bornes[1:-1])
    poses: List[Tuple[float, float]] = []          # les intervalles déjà pris sur la rangée des noms

    def nommer(x: float, ecrit: str) -> bool:
        demi = _larg(ecrit, tn) / 2 + 3
        if any(px(x) - demi < b and px(x) + demi > a for a, b in poses):
            return False
        poses.append((px(x) - demi, px(x) + demi))
        o.append(f'<text class="gcd-n" x="{_f(px(x))}" y="{_f(py(x, H) - hm / 2 - dy_nom)}" font-size="{_f(tn)}" text-anchor="middle">{C.esc(ecrit)}</text>')
        return True
    ordre = sorted(range(len(noms)), key=lambda i: (0 if i in (0, len(noms) - 1) else 1 if noms[i][1] == gouv else 2, i))
    for i in ordre:
        x, nom = noms[i]
        if not (x in coins and nommer(x, nom + " · angle")):
            nommer(x, nom)
    # l'entraxe des barreaux : entre les deux premiers, juste au-dessus de la main courante
    if a_e:
        xa, xb = xs_b[0], xs_b[1]
        ya = py(xa, H) - hm / 2
        o.append(f'<path class="gcd-dl" d="M{_f(px(xa))} {_f(ya - 2)}v-9M{_f(px(xb))} {_f(py(xb, H) - hm / 2 - 2)}v-9M{_f(px(xa) - 3)} {_f(ya - 8)}L{_f(px(xb) + 5)} {_f(py(xb, H) - hm / 2 - 8)}"/>')
        val = EC.saisie(float(rp["entraxe"]))
        w = _larg("e " + val, t) + 14
        o.append(etiquette(px(xb) + 7 + w / 2, py(xb, H) - hm / 2 - 11, "e", val, t,
                           {"chemin": "remplissage/entraxe", "valeur": float(rp["entraxe"]), "unite": "mm"}, f"Entraxe des barreaux : {val} mm — le changer"))
    # la hauteur H, à gauche
    xh = px(0.0) - (30.0 if cfg is ETROIT else 28.0)
    y1, y2 = py(0.0, H), py(0.0) - tp_px
    o.append(f'<path class="gcd-dl" d="M{_f(xh)} {_f(y1)}V{_f(y2)}M{_f(xh - 4)} {_f(y1)}h{_f(px(0.0) - xh + 1)}M{_f(xh - 4)} {_f(y2)}h{_f(px(0.0) - xh + 1)}"/>')
    val = EC.saisie(H)
    o.append(etiquette(xh, (y1 + y2) / 2, "H", val, t, {"chemin": "geometrie/H", "valeur": H, "unite": "mm"}, f"Hauteur : {val} mm — la changer", rot=-90.0))
    # sous la dalle : la chaîne des entraxes des montants, puis la longueur de chaque tronçon
    dyc, dyl = ep_dalle + 17.0, ep_dalle + 17.0 + 25.0
    une_travee = len(travees) <= 1
    if une_travee:
        dyl = dyc

    def cote_long(xa: float, xb: float, dy: float) -> str:
        """La ligne d'une cote entre deux abscisses, à ``dy`` sous la dalle, ses deux bouts marqués ; elle suit la pente."""
        ax, ay, bx, by = px(xa), py(xa) + dy, px(xb), py(xb) + dy
        return f'<path class="gcd-dl" d="M{_f(ax)} {_f(ay)}L{_f(bx)} {_f(by)}M{_f(ax)} {_f(ay - 4)}v8M{_f(bx)} {_f(by - 4)}v8"/>'
    troncons = g_cas.get("troncons") or []
    for k, ent in enumerate(geo.get("entraxes") or []):
        if not ent:
            continue
        xa, xb = bornes[k], bornes[k + 1]
        impose = bool((troncons[k] if k < len(troncons) else {}).get("entraxes"))
        if not une_travee:
            o.append(cote_long(xa, xb, dyc))
            x = xa
            for e in ent[:-1]:
                x += e
                o.append(f'<path class="gcd-dl" d="M{_f(px(x))} {_f(py(x) + dyc - 4)}v8"/>')
            s_max = float((troncons[k] if k < len(troncons) else {}).get("s_max") or 0.0)

            def lab(xm: float, texte: str, e: float) -> str:
                donnee = None if impose or not s_max else {"chemin": f"geometrie/troncons/{k}/s_max", "valeur": s_max, "unite": "mm"}
                return etiquette(px(xm), py(xm) + dyc, "", texte, t, donnee, f"Entraxe des montants : {C.fr(e, 0)} mm, {EC.saisie(s_max)} mm au plus — le changer",
                                 rot=-theta)
            besoin = max(_larg(C.fr(e, 0), t) for e in ent) + 16
            if len(ent) > 1 and max(ent) - min(ent) < 0.5:
                # (l'étiquette se pose au milieu de la chaîne, au droit de celle de L : son fond masque la marque qu'elle couvre)
                o.append(lab((xa + xb) / 2, f"{len(ent)} × {C.fr(ent[0], 0)}", ent[0]))
            elif min(e * ca * sx for e in ent) >= besoin:
                x = xa
                for e in ent:
                    o.append(lab(x + e / 2, C.fr(e, 0), e))
                    x += e
        Lk = float((troncons[k] if k < len(troncons) else {}).get("L") or (xb - xa))
        o.append(cote_long(xa, xb, dyl))
        nom_l = "L" if len(geo["entraxes"]) == 1 else f"L{k + 1}"
        o.append(etiquette(px((xa + xb) / 2), py((xa + xb) / 2) + dyl, nom_l, EC.saisie(Lk), t,
                           {"chemin": f"geometrie/troncons/{k}/L", "valeur": Lk, "unite": "mm"}, f"Longueur : {EC.saisie(Lk)} mm — la changer", rot=-theta))
    haut_total = Y0 + dyl + t / 2 + 14.0
    o.append(f'<text class="gcd-u" x="{_f(cfg["W"] - 6)}" y="{_f(haut_total - 5)}" font-size="{_f(cfg["tu"])}" text-anchor="end">mm</text>')
    return "".join(o), max(haut_total, y_haut_max + 1)


def _double(composer, res: Dict, cas: Dict, dire: str, ident: str) -> str:
    """UN <svg> (celui que la toile zoome), ses deux compositions dedans (``dessin_formats.deux``) — sa feuille de style en montre une."""
    large, etroit = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_f(cfg["W"])} {_f(h)}">{corps}</svg>'
                     for cfg in (LARGE, ETROIT) for corps, h in [composer(res, cas, cfg)])
    return DF.deux(ident, dire, large, etroit, classe="gcd", role="group")


def elevation(res: Dict, cas: Dict) -> str:
    """L'élévation de l'écran. ``cas`` : la saisie (les chemins des cotes)."""
    return _double(_composer, res, cas, "Élévation du garde-corps : touchez une cote ou une pièce pour la régler", "gc_elevation")


# ====================================================================== les charges, sur la coupe
def _hachure(cle: str, nom: str = "h") -> str:
    return (f'<defs><pattern id="gcd-{nom}-{cle}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            f'<line class="gcd-ha" x1="0" y1="0" x2="0" y2="6"/></pattern></defs>')


def _beton(cle: str, x: float, y: float, w: float, h: float, nom: str = "h") -> str:
    """Un bloc de béton (dalle, mur) : son fond, ses hachures."""
    r = f'x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}"'
    return f'<rect class="gcd-dalle" {r}/><rect class="gcd-hach" fill="url(#gcd-{nom}-{cle})" {r}/>'


def _fleche(x1: float, y1: float, x2: float, y2: float) -> str:
    """Une charge : son trait et sa pointe, en (x2, y2)."""
    d = math.hypot(x2 - x1, y2 - y1) or 1.0
    ux, uy = (x2 - x1) / d, (y2 - y1) / d
    bx, by = x2 - 7 * ux, y2 - 7 * uy
    return (f'<path class="gcd-q" d="M{_f(x1)} {_f(y1)}L{_f(bx)} {_f(by)}"/>'
            f'<polygon class="gcd-qp" points="{_pts([(x2, y2), (bx - 3.4 * uy, by + 3.4 * ux), (bx + 3.4 * uy, by - 3.4 * ux)])}"/>')


def _composer_charges(res: Dict, cas: Dict, cfg: Dict) -> Tuple[str, float]:
    """Les CHARGES sur la coupe du garde-corps : la poussée sur la main courante, la charge verticale, celles du remplissage —
    chacune à sa place, sa valeur dans une pastille qu'on touche pour la changer."""
    geo, ch, rp = res["geometrie"], res["charges"], res.get("remplissage") or {}
    fx = res.get("fixation") or {}
    H = float(geo["H"])
    systeme = "aucun" if geo.get("sans_montant") else geo.get("systeme", "montants")
    etroit = cfg is ETROIT
    t, cle, W = cfg["t"], cfg["cle"], cfg["W"]
    hpx = 176.0 if etroit else 290.0
    sy = hpx / H
    xp = W * (0.63 if etroit else 0.56)
    y_mc = 66.0
    y_sol = y_mc + hpx
    typ_fix = fx.get("type", "platine")
    lat = typ_fix == "laterale" and systeme == "montants"
    ne_tient = {e["cle"] for e in res.get("elements", []) if e.get("taux") is not None and e["taux"] > 1}
    c_m = " nok" if ne_tient & {"montant", "console"} else ""
    c_l = " nok" if "lisse" in ne_tient else ""
    hp_mm, _ = SC._dim_sec(res.get("section_montant"))
    wp = _borne(hp_mm * sy, 5.0, 11.0)
    o: List[str] = [_hachure(cle, "hq")]
    demi = 56.0 if etroit else 96.0
    if systeme == "mur":                           # le mur à droite, la console qui porte la main courante, le sol
        e_px = _borne(float((res.get("console") or {}).get("e") or 100.0) * sy, 18.0, 44.0)
        o.append(_beton(cle, xp + e_px, y_mc - 44, 24, hpx + 44, "hq") + _beton(cle, xp - demi, y_sol, demi + e_px + 24, 20, "hq")
                 + f'<line class="gcd-sol" x1="{_f(xp - demi)}" y1="{_f(y_sol)}" x2="{_f(xp + e_px)}" y2="{_f(y_sol)}"/>'
                 + f'<rect class="gcd-s2" x="{_f(xp + e_px - 3)}" y="{_f(y_mc - 12)}" width="3" height="24"/>'
                 + f'<rect class="gcd-s{c_m}" x="{_f(xp)}" y="{_f(y_mc - 3)}" width="{_f(e_px - 3)}" height="6"/>')
        x_charge = xp - 9
    elif systeme == "aucun":                       # la main courante, d'un mur à l'autre : rien ne la porte ici
        o.append(_beton(cle, xp - demi, y_sol, 2 * demi, 22, "hq") + f'<line class="gcd-sol" x1="{_f(xp - demi)}" y1="{_f(y_sol)}" x2="{_f(xp + demi)}" y2="{_f(y_sol)}"/>')
        x_charge = xp - 9
    else:
        pl = fx.get("platine") or {}
        if lat:                                    # la dalle s'arrête au nez, la platine contre lui, le montant qui descend
            d_h, bp = max(float(geo.get("d_h") or 0.0) * sy, 2.0), max(float(pl.get("bp") or 150.0) * sy, 14.0)
            o.append(_beton(cle, xp - wp / 2 - 3 - 2 * demi, y_sol, 2 * demi, max(d_h + bp + 8, 24), "hq")
                     + f'<line class="gcd-sol" x1="{_f(xp - wp / 2 - 3 - 2 * demi)}" y1="{_f(y_sol)}" x2="{_f(xp - wp / 2 - 3)}" y2="{_f(y_sol)}"/>'
                     + f'<rect class="gcd-s2" x="{_f(xp - wp / 2 - 3)}" y="{_f(y_sol + d_h)}" width="3" height="{_f(bp)}"/>'
                     + f'<rect class="gcd-s{c_m}" x="{_f(xp - wp / 2)}" y="{_f(y_mc)}" width="{_f(wp)}" height="{_f(hpx + d_h + bp)}"/>')
        else:
            bas = 12.0 if typ_fix == "scellee" else -3.0 if typ_fix in ("platine", "soudee") else 0.0
            o.append(_beton(cle, xp - demi, y_sol, 2 * demi, 22, "hq") + f'<line class="gcd-sol" x1="{_f(xp - demi)}" y1="{_f(y_sol)}" x2="{_f(xp + demi)}" y2="{_f(y_sol)}"/>')
            o.append(f'<rect class="gcd-s{c_m}" x="{_f(xp - wp / 2)}" y="{_f(y_mc)}" width="{_f(wp)}" height="{_f(hpx + bas)}"/>')
            if typ_fix in ("platine", "soudee"):
                lp = _borne(float(pl.get("bp") or 150.0) * sy, 22.0, 40.0)
                o.append(f'<rect class="gcd-s2" x="{_f(xp - lp / 2)}" y="{_f(y_sol - 3)}" width="{_f(lp)}" height="3" rx=".8"/>')
        x_charge = xp - wp / 2 - 2
    # la main courante en coupe, la lisse basse
    o.append(f'<rect class="gcd-s{c_l}" x="{_f(xp - 7)}" y="{_f(y_mc - 5)}" width="14" height="10" rx="2"/>')
    typ = rp.get("type")
    if typ in ("barreaux", "panneau") and rp.get("section_basse") and systeme == "montants":
        h_lb = float(rp["h_bas"]) if rp.get("h_bas") is not None else 100.0
        o.append(f'<rect class="gcd-s2" x="{_f(xp - wp / 2 - 4)}" y="{_f(y_sol - 3 - h_lb * sy - 3)}" width="{_f(wp + 8)}" height="6" rx="1.5"/>')
    libre = ch.get("categorie") == "perso"

    def charge(xc: float, yc: float, sym: str, valeur: float, unite: str, chemin: str, nom: str, verrou: bool = False, cote: int = -1) -> str:
        """La pastille d'une charge, à gauche (``cote`` −1) ou à droite de (xc, yc)."""
        val = C.saisie(valeur, CH.DECIMALES, 3)            # (une charge : telle que saisie, deux décimales au moins — comme son champ)
        w = _larg(sym.replace("_", "") + " " + val + " " + unite, t) + 14
        x = xc + cote * w / 2
        if verrou:                                 # la charge d'un usage : elle se change en changeant d'usage
            return etiquette(x, yc, sym, val, t, None, f"{nom} : {val} {unite} — elle suit l'usage, le changer", unite=unite, champ="charges/categorie")
        return etiquette(x, yc, sym, val, t, {"chemin": chemin, "valeur": float(valeur), "unite": unite}, f"{nom} : {val} {unite} — la changer", unite=unite)
    long = 38.0 if etroit else 62.0
    # la poussée horizontale sur la main courante (ou P par montant), et la charge ponctuelle en tête quand elle est prise
    o.append(_fleche(xp - 9 - long, y_mc, xp - 9, y_mc))
    if ch.get("mode") == "P":
        o.append(charge(xp - 9 - long - 6, y_mc, "P", ch.get("P") or 0.0, "kN", "charges/P", "Charge par montant"))
    else:
        o.append(charge(xp - 9 - long - 6, y_mc, "q_h", ch.get("qh") or 0.0, "kN/m", "charges/qh", "Charge horizontale sur la main courante", verrou=not libre))
    if (ch.get("Q") or 0) > 0:
        o.append(charge(xp - 9 - long - 6, y_mc + t + 13, "Q", ch["Q"], "kN", "charges/Q", "Charge ponctuelle en tête"))
    if (ch.get("qv") or 0) > 0:
        o.append(_fleche(xp, y_mc - 44, xp, y_mc - 7))
        o.append(charge(xp + 10, y_mc - 32, "q_v", ch["qv"], "kN/m", "charges/qv", "Charge verticale sur la main courante", cote=+1))
    if typ in ("barreaux", "lisses", "panneau") and systeme == "montants":
        y1 = y_sol - 0.58 * hpx
        o.append(_fleche(x_charge - long, y1, x_charge, y1))
        o.append(charge(x_charge - long - 6, y1, "Q_r", ch.get("Qr") or 0.0, "kN", "charges/Qr", "Charge ponctuelle sur le remplissage"))
        y2 = y_sol - 0.27 * hpx
        for dy in (-11.0, 0.0, 11.0):
            o.append(_fleche(x_charge - 0.55 * long, y2 + dy, x_charge, y2 + dy))
        o.append(charge(x_charge - 0.55 * long - 6, y2, "q_r", ch.get("qr") or 0.0, "kN/m²", "charges/qr", "Pression sur le remplissage"))
    # la hauteur, à droite : le bras de levier de la poussée
    xh = xp + (44.0 if etroit else 78.0) + (30.0 if systeme == "mur" else 0.0)
    y_pied = y_sol - (3.0 if systeme == "montants" and typ_fix in ("platine", "soudee") else 0.0)
    o.append(f'<path class="gcd-dl" d="M{_f(xh)} {_f(y_mc)}V{_f(y_pied)}M{_f(xh - 5)} {_f(y_mc)}h10M{_f(xh - 5)} {_f(y_pied)}h10"/>')
    o.append(etiquette(xh, (y_mc + y_pied) / 2, "H", EC.saisie(H), t, {"chemin": "geometrie/H", "valeur": H, "unite": "mm"},
                       f"Hauteur : {EC.saisie(H)} mm — la changer", rot=-90.0))
    return "".join(o), y_sol + 58.0


def charges(res: Dict, cas: Dict) -> str:
    """Les charges sur la coupe, à l'écran."""
    return _double(_composer_charges, res, cas, "Les charges sur la coupe du garde-corps : touchez une valeur pour la changer", "gc_coupe")


# ====================================================================== la fixation : sa coupe, sa platine vue de face
def _composer_fixation(res: Dict, cas: Dict, cfg: Dict) -> Tuple[str, float]:
    """La FIXATION d'un montant (ou d'une console) : sa coupe — la pièce, la platine, les ancrages dans leur support, les
    cordons — et, quand elle a une platine boulonnée, la platine vue de face avec ses trous. Chaque cote se touche et se tape ;
    le nombre d'ancrages par rangée se règle au « + » et au « − ». Une pièce qui ne tient pas est rouge."""
    geo, fx = res["geometrie"], res.get("fixation") or {}
    f_cas = cas["fixation"]
    pl, an, sd = f_cas["platine"], f_cas["ancrage"], f_cas["soudure"]
    systeme = geo.get("systeme", "montants")
    typ = fx.get("type", "platine")
    etroit = cfg is ETROIT
    t, tn, cle, W = cfg["t"], cfg["tn"], cfg["cle"], cfg["W"]
    ne_tient = {e["cle"] for e in res.get("elements", []) if e.get("taux") is not None and e["taux"] > 1}
    refus = fx.get("statut") == "refus"
    c_pl = " nok" if "platine" in ne_tient or refus else ""
    c_an = " nok" if "ancrage" in ne_tient or refus else ""
    c_so = " nok" if "soudure" in ne_tient else ""
    bp, lp, tp = float(pl.get("bp") or 150.0), float(pl.get("lp") or 150.0), float(pl.get("tp") or 10.0)
    ex, ey, n = float(an.get("ex") or 100.0), float(an.get("ey") or 100.0), int(an.get("n_par_rangee") or 2)
    sec = (res.get("section_montant") if systeme == "montants" else (res.get("console") or {}).get("section")) or {}
    h_sec, b_sec = SC._dim_sec(sec)
    d0 = float((fx.get("platine") or {}).get("d0") or 14.0)
    s = (124.0 if etroit else 184.0) / max(bp, lp, ex + 40.0, (n - 1) * ey + 40.0, 1.0)
    fut = 92.0 if etroit else 118.0               # le montant, au-dessus de sa platine
    tp_px = max(tp * s, 4.0)
    hs, bs = max(h_sec * s, 8.0), max(b_sec * s, 6.0)
    o: List[str] = [_hachure(cle, "hf")]
    bas = [0.0]                                    # le point le plus bas dessiné

    def vu(y: float) -> None:
        bas[0] = max(bas[0], y)

    def cote_h(xa: float, xb: float, y: float, sym: str, v: float, chemin: str, nom: str) -> None:
        o.append(f'<path class="gcd-dl" d="M{_f(xa)} {_f(y)}H{_f(xb)}M{_f(xa)} {_f(y - 4)}v8M{_f(xb)} {_f(y - 4)}v8"/>')
        o.append(etiquette((xa + xb) / 2, y, sym, EC.saisie(v), t, {"chemin": chemin, "valeur": v, "unite": "mm"},
                           f"{nom} : {EC.saisie(v)} mm — changer"))
        vu(y + t / 2 + 6)

    def cote_v(x: float, ya: float, yb: float, sym: str, v: float, chemin: str, nom: str) -> None:
        o.append(f'<path class="gcd-dl" d="M{_f(x)} {_f(ya)}V{_f(yb)}M{_f(x - 4)} {_f(ya)}h8M{_f(x - 4)} {_f(yb)}h8"/>')
        o.append(etiquette(x, (ya + yb) / 2, sym, EC.saisie(v), t, {"chemin": chemin, "valeur": v, "unite": "mm"}, f"{nom} : {EC.saisie(v)} mm — changer", rot=-90.0))

    def repere(xo: float, yo: float, xe: float, ye: float, sym: str, v: float, chemin: str, nom: str, cote: int = 1) -> None:
        """Une cote trop petite pour sa ligne : un trait de rappel de l'objet (xo, yo) à l'étiquette, posée du côté ``cote``."""
        w = _larg(sym.replace("_", "") + " " + EC.saisie(v), t) + 14
        o.append(f'<path class="gcd-dl" d="M{_f(xo)} {_f(yo)}L{_f(xe)} {_f(ye)}"/><circle class="gcd-pt" cx="{_f(xo)}" cy="{_f(yo)}" r="1.6"/>')
        o.append(etiquette(xe + cote * w / 2, ye, sym, EC.saisie(v), t, {"chemin": chemin, "valeur": v, "unite": "mm"}, f"{nom} : {EC.saisie(v)} mm — changer"))
        vu(ye + t / 2 + 6)

    def soudure_cote(xo: float, yo: float, xe: float, ye: float, cote: int) -> None:
        """La cote du cordon : sa gorge (d'angle) ou sa pénétration (partielle) ; une pleine pénétration n'en a pas."""
        if sd.get("jonction") == "angle":
            repere(xo, yo, xe, ye, "a", float(sd.get("a") or 0.0), "fixation/soudure/a", "Gorge du cordon", cote)
        elif sd.get("jonction") == "partielle":
            repere(xo, yo, xe, ye, "p", float(sd.get("p") or 0.0), "fixation/soudure/p", "Pénétration", cote)

    def legende(x: float, y: float, texte: str) -> None:
        o.append(f'<text class="gcd-n" x="{_f(x)}" y="{_f(y)}" font-size="{_f(tn)}" text-anchor="middle">{C.esc(texte)}</text>')

    def rangee(x: float, y: float) -> None:
        """Le nombre d'ancrages par rangée, et ses deux boutons."""
        txt = f"{n} par rangée"
        o.append(f'<text class="gcd-n" x="{_f(x)}" y="{_f(y + 0.36 * tn)}" font-size="{_f(tn)}" text-anchor="middle">{txt}</text>')
        for sgn, signe, dire in ((-1, "−", "Un ancrage de moins par rangée"), (1, "+", "Un ancrage de plus par rangée")):
            if not 1 <= n + sgn <= 4:
                continue
            donnee = C.esc(json.dumps({"chemin": "fixation/ancrage/n_par_rangee", "valeur": n + sgn}))
            o.append(f'<g class="gcd-b" transform="translate({_f(x + sgn * (_larg(txt, tn) / 2 + 20))} {_f(y)})" data-plan-clic="{donnee}" role="button" tabindex="0" '
                     f'aria-label="{dire}"><title>{dire}</title><circle r="10"/>'
                     f'<text y="4.6" font-size="14" text-anchor="middle">{signe}</text></g>')
        vu(y + 16)
    a_px = _borne(float(sd.get("a") or 4.0) * s * 1.5, 4.5, 8.0)
    boulonnee = typ in ("platine", "laterale")
    if systeme == "montants" and typ != "laterale":
        # ------------------------------------------------ le montant sur la dalle : platine, support soudé ou scellement
        deux = typ == "platine"
        demi_v = max(lp * s / 2, (n - 1) / 2 * ey * s + max(d0 * s / 2, 3.2))   # la platine vue de dessus, trous compris
        cx = (W / 2 - 4) if etroit or not deux else 196.0
        y_sol = 0.0
        if deux and etroit:                        # (téléphone) la platine de face en haut, la coupe dessous
            pcx, pcy = W / 2 - 4, 28.0 + demi_v
            y_sol = pcy + demi_v + 62.0 + 100.0
        else:
            pcx, pcy = 536.0, 30.0 + max(demi_v, 70.0)
            y_sol = 14.0 + fut + 18.0
        demi = (bp * s / 2 if deux else hs / 2 + 44.0)
        if typ == "soudee":                        # le plat existant : ce qui le porte n'est pas d'ici
            demi += 30.0
            legende(cx, y_sol + 20, "plat existant")
            vu(y_sol + 28)
        else:
            o.append(_beton(cle, cx - demi - 30, y_sol, 2 * demi + 60, 50, "hf") + f'<line class="gcd-sol" x1="{_f(cx - demi - 30)}" y1="{_f(y_sol)}" x2="{_f(cx + demi + 30)}" y2="{_f(y_sol)}"/>')
            vu(y_sol + 50)
        if typ == "scellee":
            o.append(f'<rect class="gcd-fond" x="{_f(cx - hs / 2 - 6)}" y="{_f(y_sol - 0.6)}" width="{_f(hs + 12)}" height="36"/>'
                     f'<rect class="gcd-res" x="{_f(cx - hs / 2 - 6)}" y="{_f(y_sol)}" width="{_f(hs + 12)}" height="36"/>'
                     f'<rect class="gcd-tube" x="{_f(cx - hs / 2)}" y="{_f(y_sol - fut)}" width="{_f(hs)}" height="{_f(fut + 31)}"/>')
            legende(cx, y_sol + 50 + 20, "scellement : non vérifié ici")
            vu(y_sol + 50 + 28)
        else:
            if deux:                               # les ancrages, derrière la platine
                for sg in (-1, 1):
                    xa = cx + sg * ex * s / 2
                    o.append(f'<g class="gcd-an{c_an}"><rect x="{_f(xa - 2)}" y="{_f(y_sol - tp_px - 7)}" width="4" height="{_f(tp_px + 7 + 36)}"/>'
                             f'<rect x="{_f(xa - 5.5)}" y="{_f(y_sol - tp_px - 5)}" width="11" height="5" rx="1"/></g>')
            o.append(f'<rect class="gcd-s2{c_pl if deux else ""}" x="{_f(cx - demi)}" y="{_f(y_sol - tp_px)}" width="{_f(2 * demi)}" height="{_f(tp_px)}" rx=".8"/>'
                     f'<rect class="gcd-tube" x="{_f(cx - hs / 2)}" y="{_f(y_sol - tp_px - fut)}" width="{_f(hs)}" height="{_f(fut)}"/>')
            yb = y_sol - tp_px
            if sd.get("jonction") == "angle":
                o.append(f'<path class="gcd-so{c_so}" d="M{_f(cx - hs / 2)} {_f(yb)}h{_f(-a_px)}l{_f(a_px)} {_f(-a_px)}zM{_f(cx + hs / 2)} {_f(yb)}h{_f(a_px)}l{_f(-a_px)} {_f(-a_px)}z"/>')
            else:
                o.append(f'<path class="gcd-so{c_so}" d="M{_f(cx - hs / 2 - 1.5)} {_f(yb)}h4v-5h-4zM{_f(cx + hs / 2 - 2.5)} {_f(yb)}h4v-5h-4z"/>')
            soudure_cote(cx - hs / 2 - a_px / 2, yb - a_px / 3, cx - hs / 2 - 20, yb - 34, -1)
            if deux:
                repere(cx + demi - 3, y_sol - tp_px / 2, cx + demi + 16, y_sol - tp_px / 2 - 22, "t_p", tp, "fixation/platine/tp", "Épaisseur de la platine", 1)
                cote_h(cx - ex * s / 2, cx + ex * s / 2, y_sol + 50 + 17, "e_x", ex, "fixation/ancrage/ex", "Entraxe des rangées d'ancrages")
                cote_h(cx - bp * s / 2, cx + bp * s / 2, y_sol + 50 + 17 + 25, "b_p", bp, "fixation/platine/bp", "Côté de la platine")
        if deux:                                   # la platine vue de dessus
            o.append(f'<rect class="gcd-pl{c_pl}" x="{_f(pcx - bp * s / 2)}" y="{_f(pcy - lp * s / 2)}" width="{_f(bp * s)}" height="{_f(lp * s)}" rx="2"/>'
                     f'<rect class="gcd-tube" x="{_f(pcx - hs / 2)}" y="{_f(pcy - bs / 2)}" width="{_f(hs)}" height="{_f(bs)}"/>')
            ys = [pcy + (k - (n - 1) / 2) * ey * s for k in range(n)]
            for sg in (-1, 1):
                for y in ys:
                    o.append(f'<circle class="gcd-trou{c_an}" cx="{_f(pcx + sg * ex * s / 2)}" cy="{_f(y)}" r="{_f(max(d0 * s / 2, 3.2))}"/>')
            cote_v(pcx + bp * s / 2 + 18, pcy - lp * s / 2, pcy + lp * s / 2, "l_p", lp, "fixation/platine/lp", "Largeur de la platine")
            if n >= 2:
                cote_v(pcx - bp * s / 2 - 18, ys[0], ys[1], "e_y", ey, "fixation/ancrage/ey", "Entraxe des ancrages dans la rangée")
            rangee(pcx, pcy + demi_v + 24)
            if etroit:
                vu(y_sol + 50)
    else:
        # ------------------------------------------------ la platine sur une face verticale : le nez de dalle, ou le mur
        mur = systeme == "mur"
        e_mm = float((f_cas.get("console") or {}).get("e") or 100.0)
        d_px = 0.0 if mur else max(float(pl.get("d_h") or 0.0) * s, 0.0)
        d_h = float(pl.get("d_h") or 0.0)
        hc = _borne(h_sec * s, 6.0, 46.0)
        prof = max(e_mm * s, 34.0) if mur else hs
        hpl = bp * s                               # la hauteur de la platine, à l'écran
        haut = 0.0 if mur else (40.0 if etroit else 74.0)   # le montant, au-dessus de la dalle
        depasse = 26.0 if mur else 0.0             # le mur, au-delà de la platine
        tete = 18.0 if etroit else 30.0            # (vue de face) le montant au-dessus de la dalle
        sous_face = 18 + (25 if n >= 2 else 0) + 28 + 16
        if not boulonnee:                          # la seule coupe, au milieu
            xf, yp = W / 2 - prof / 2, 14.0 + max(d_px + haut, depasse)
            pcx = pcy = 0.0
        elif etroit:                               # (téléphone) la platine de face en haut, la coupe dessous
            ypf = 14.0 + (0.0 if mur else d_px + tete)
            pcx, pcy = W / 2, ypf + hpl / 2
            xf, yp = W / 2 - (6.0 if mur else 16.0), ypf + hpl + sous_face + 14.0 + max(d_px + haut, depasse)
        else:
            yp = 14.0 + max(d_px + haut, depasse)
            xf, pcx, pcy = 190.0, 544.0, yp + hpl / 2
        yc, yb, y_top = yp + hpl / 2, yp + hpl, yp - d_px
        if mur:
            o.append(_beton(cle, xf - 34, yp - depasse, 34, hpl + 2 * depasse, "hf")
                     + f'<line class="gcd-sol" x1="{_f(xf)}" y1="{_f(yp - depasse)}" x2="{_f(xf)}" y2="{_f(yb + depasse)}"/>')
            vu(yb + depasse)
        else:
            o.append(_beton(cle, xf - 90, y_top, 90, d_px + hpl + 26, "hf") + f'<path class="gcd-sol" d="M{_f(xf - 90)} {_f(y_top)}H{_f(xf)}V{_f(yb + 26)}" fill="none"/>')
            vu(yb + 26)
        if boulonnee:
            for sg in (-1, 1):
                ya = yc + sg * ex * s / 2
                o.append(f'<g class="gcd-an{c_an}"><rect x="{_f(xf - 38)}" y="{_f(ya - 2)}" width="{_f(38 + tp_px + 6)}" height="4"/>'
                         f'<rect x="{_f(xf + tp_px)}" y="{_f(ya - 5.5)}" width="5" height="11" rx="1"/></g>')
        scellee = typ == "scellee"
        if not scellee:
            o.append(f'<rect class="gcd-s2{c_pl if boulonnee else ""}" x="{_f(xf)}" y="{_f(yp)}" width="{_f(tp_px)}" height="{_f(hpl)}" rx=".8"/>')
        x_p = xf + (0.0 if scellee else tp_px)
        if mur:                                    # la console, la main courante à son bout, les deux cordons à sa racine
            if scellee:
                o.append(f'<rect class="gcd-fond" x="{_f(xf - 30)}" y="{_f(yc - hc / 2 - 5)}" width="30.6" height="{_f(hc + 10)}"/>'
                         f'<rect class="gcd-res" x="{_f(xf - 30)}" y="{_f(yc - hc / 2 - 5)}" width="30" height="{_f(hc + 10)}"/>'
                         f'<rect class="gcd-tube" x="{_f(xf - 26)}" y="{_f(yc - hc / 2)}" width="{_f(prof + 26)}" height="{_f(hc)}"/>')
            else:
                o.append(f'<rect class="gcd-tube" x="{_f(x_p)}" y="{_f(yc - hc / 2)}" width="{_f(prof)}" height="{_f(hc)}"/>'
                         f'<path class="gcd-so{c_so}" d="M{_f(x_p)} {_f(yc - hc / 2)}v{_f(-a_px)}l{_f(a_px)} {_f(a_px)}zM{_f(x_p)} {_f(yc + hc / 2)}v{_f(a_px)}l{_f(a_px)} {_f(-a_px)}z"/>')
                soudure_cote(x_p + a_px / 3, yc + hc / 2 + a_px / 3, x_p + 16, yc + hc / 2 + 22, 1)
                if boulonnee:
                    repere(xf + tp_px / 2, yp + 3, xf + 16, yp - 14, "t_p", tp, "fixation/platine/tp", "Épaisseur de la platine", 1)
            o.append(f'<rect class="gcd-s" x="{_f(x_p + prof - 8)}" y="{_f(yc - hc / 2 - 12)}" width="16" height="12" rx="2.5"/>')
            cote_h(xf, x_p + prof, yb + depasse + 16, "e", e_mm, "fixation/console/e", "Console : du mur à l'axe de la main courante")
            if scellee or not boulonnee:
                legende((xf + x_p + prof) / 2, yb + depasse + 16 + t / 2 + 22, "scellement : non vérifié ici" if scellee else "plat existant")
                vu(yb + depasse + 16 + t / 2 + 30)
        else:                                      # le montant, qui descend le long de la platine ; ses cordons aux deux bouts de celle-ci
            o.append(f'<rect class="gcd-tube" x="{_f(x_p)}" y="{_f(y_top - haut)}" width="{_f(hs)}" height="{_f(haut + d_px + hpl)}"/>')
            if not scellee:
                o.append(f'<path class="gcd-so{c_so}" d="M{_f(x_p)} {_f(yp)}v{_f(-a_px)}l{_f(-a_px)} {_f(a_px)}zM{_f(x_p)} {_f(yb)}v{_f(a_px)}l{_f(-a_px)} {_f(-a_px)}z"/>')
                soudure_cote(x_p - a_px / 3, yb + a_px / 3, x_p + hs + 16, yb + 20, 1)
                repere(xf + tp_px / 2, yb - 4, xf - 20, yb + 26 + 18, "t_p", tp, "fixation/platine/tp", "Épaisseur de la platine", -1)
                if d_px >= 3:
                    repere(xf + tp_px / 2, y_top + d_px / 2, xf - 26, y_top - 16, "d_h", d_h, "fixation/platine/d_h", "Descente : du dessus de dalle au haut de la platine", -1)
        if boulonnee:
            cote_v(x_p + prof + (30 if mur else 24), yp, yb, "b_p", bp, "fixation/platine/bp", "Hauteur de la platine")
        if boulonnee:
            cote_v(xf - (34 if mur else 90) - 18, yc - ex * s / 2, yc + ex * s / 2, "e_x", ex, "fixation/ancrage/ex", "Entraxe des rangées d'ancrages")
            # la platine vue de face : le montant (ou la console, en bout) devant elle, ses trous
            o.append(f'<rect class="gcd-pl{c_pl}" x="{_f(pcx - lp * s / 2)}" y="{_f(pcy - hpl / 2)}" width="{_f(lp * s)}" height="{_f(hpl)}" rx="2"/>')
            if mur:
                o.append(f'<rect class="gcd-tube" x="{_f(pcx - bs / 2)}" y="{_f(pcy - hc / 2)}" width="{_f(bs)}" height="{_f(hc)}"/>')
            else:
                o.append(f'<rect class="gcd-tube" x="{_f(pcx - bs / 2)}" y="{_f(pcy - hpl / 2 - d_px - tete)}" width="{_f(bs)}" height="{_f(hpl + d_px + tete)}"/>')
            xs = [pcx + (k - (n - 1) / 2) * ey * s for k in range(n)]
            for sg in (-1, 1):
                for x in xs:
                    o.append(f'<circle class="gcd-trou{c_an}" cx="{_f(x)}" cy="{_f(pcy + sg * ex * s / 2)}" r="{_f(max(d0 * s / 2, 3.2))}"/>')
            cote_h(pcx - lp * s / 2, pcx + lp * s / 2, pcy + hpl / 2 + 18, "l_p", lp, "fixation/platine/lp", "Largeur de la platine")
            if n >= 2:
                cote_h(xs[0], xs[1], pcy + hpl / 2 + 18 + 25, "e_y", ey, "fixation/ancrage/ey", "Entraxe des ancrages dans la rangée")
            rangee(pcx, pcy + hpl / 2 + 18 + (25 if n >= 2 else 0) + 28)
    return "".join(o), bas[0] + 14.0


def fixation(res: Dict, cas: Dict) -> str:
    """La fixation, à l'écran : sa coupe et sa platine, qui se règlent."""
    return _double(_composer_fixation, res, cas, "La fixation : touchez une cote pour la changer", "gc_pied")
