# -*- coding: utf-8 -*-
"""LE DESSIN des soudures (disposition « phrase », spécification de l'écran § 5, § 6, § 15 ; 04/12/2026) : le peintre SVG
de la SCÈNE (``acier/soudures/scene.py``, commune à l'écran et à la note PDF), au style du kit des assemblages, et les
ATTRIBUTS des gestes — ceux de ``site/web/js/plan.js`` (``data-plan-clic`` : souder un bord, basculer un angle ;
``data-plan-glisser`` : la charge, un tronçon ; ``data-plan-tourner`` : les poignées d'arc ; ``<svg data-plan>``) et ceux
de ``site/web/js/soudures_dessin.js`` (``data-sd-*`` : les cibles, les bulles, les mots, les cotes, l'écho de la frappe).

Le dessin est rendu à la taille de la toile que l'écran envoie (``toile``) : la géométrie en mm, les traits et les textes en
px (``k`` : mm par px), les étiquettes placées par la scène sans chevauchement. Deux vues : « Assemblage » et « Efforts
dans les cordons » (la même scène, la même échelle). Rien n'est calculé ici (R3) : on choisit, on compose, on formate.
"""
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

from acier.soudures import scene as SC
from acier.soudures.affichage import bande

from . import commun as C
from . import soudures_phrase as SP

ORANGE, ORANGE_F, ORANGE_C = "#D98A00", "#A86B00", "#F6DFB0"
ROUGE, BLEU, TEAL, VIOLET = "#B4293A", "#2B4BCF", "#1D7A70", "#6B4FB3"
ENCRE, GRIS = "#33415C", "#93A6B5"
TOILE_DEFAUT = {"largeur": 900, "hauteur": 640}
TELEPHONE = 701                  # px : sous cette largeur de toile, les marges et les flèches du téléphone


def _n(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _attr(o) -> str:
    return C.esc(json.dumps(o, ensure_ascii=False, separators=(",", ":")))


class Peintre:
    """Les traits et les textes d'une vue : mm → unités du dessin (x, −y ; miroir de l'observateur), px → mm (``k``)."""

    def __init__(self, k: float, miroir: bool = False):
        self.k, self.m = k, (-1.0 if miroir else 1.0)

    def X(self, x: float) -> float:
        return self.m * x

    def P(self, p) -> str:
        return f"{_n(self.X(p[0]))},{_n(-p[1])}"

    def ligne(self, p1, p2, a: str = "") -> str:
        return f'<line x1="{_n(self.X(p1[0]))}" y1="{_n(-p1[1])}" x2="{_n(self.X(p2[0]))}" y2="{_n(-p2[1])}" {a}/>'

    def poly(self, pts, a: str = "") -> str:
        return f'<polygon points="{" ".join(self.P(q) for q in pts)}" {a}/>'

    def pl(self, pts, a: str = "") -> str:
        return f'<polyline points="{" ".join(self.P(q) for q in pts)}" fill="none" {a}/>'

    def cercle(self, p, r_px: float, a: str = "") -> str:
        return f'<circle cx="{_n(self.X(p[0]))}" cy="{_n(-p[1])}" r="{_n(r_px * self.k)}" {a}/>'

    def cercle_mm(self, p, r: float, a: str = "") -> str:
        return f'<circle cx="{_n(self.X(p[0]))}" cy="{_n(-p[1])}" r="{_n(r)}" {a}/>'

    def texte(self, p, t: str, px: float, a: str = "", ancre: str = "middle") -> str:
        if self.m < 0 and ancre in ("start", "end"):
            ancre = "end" if ancre == "start" else "start"
        return (f'<text x="{_n(self.X(p[0]))}" y="{_n(-p[1])}" font-size="{_n(px * self.k)}" text-anchor="{ancre}" dominant-baseline="central" '
                f'{a}>{t}</text>')

    def fleche(self, p1, p2, couleur: str, tete: float = 9, ouverte: bool = False, epais: float = 2, tirets: str = "") -> str:
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        ln = math.hypot(dx, dy)
        if ln < 1e-9:
            return ""
        ux, uy = dx / ln, dy / ln
        t = tete * self.k
        w = t * 0.45
        b = (p2[0] - ux * t, p2[1] - uy * t)
        q1, q2 = (b[0] - uy * w, b[1] + ux * w), (b[0] + uy * w, b[1] - ux * w)
        st = f'stroke="{couleur}" stroke-width="{epais}" vector-effect="non-scaling-stroke"' + (f' stroke-dasharray="{tirets}"' if tirets else "")
        if ouverte:
            return self.ligne(p1, p2, st) + self.pl([q1, p2, q2], f'stroke="{couleur}" stroke-width="{epais}" vector-effect="non-scaling-stroke"')
        return self.ligne(p1, b, st) + self.poly([q1, p2, q2], f'fill="{couleur}"')

    def etiquette(self, lab: Dict, fond: str = "#fff", bord: str = "#D3D8E0", encre: str = ENCRE, gras: int = 700, attrs: str = "",
                  texte_attrs: str = "") -> str:
        x, y, w, h = lab["x"], lab["y"], lab["w"], lab["h"]
        return (f'<g {attrs}><rect x="{_n(self.X(x) - w / 2)}" y="{_n(-y - h / 2)}" width="{_n(w)}" height="{_n(h)}" rx="{_n(6 * self.k)}" '
                f'fill="{fond}" stroke="{bord}" stroke-width="1" vector-effect="non-scaling-stroke"/>'
                + self.texte((x, y), C.esc(lab["texte"]), lab["corps"], f'fill="{encre}" font-weight="{gras}" {texte_attrs}') + "</g>")


def _svg(cad: Dict, vue: str, corps: str, plan: bool = True) -> str:
    x, y = cad["x1"], -cad["y2"]
    w, h = cad["x2"] - cad["x1"], cad["y2"] - cad["y1"]
    if cad.get("miroir"):
        x = -cad["x2"]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" data-sd-vue="{vue}" viewBox="{_n(x)} {_n(y)} {_n(w)} {_n(h)}"'
            + (f' data-plan="{_attr({"ech": 1, "origine": {"x": 0, "y": 0}})}"' if plan else "")
            + f' role="img" aria-label="{"Efforts dans les cordons" if vue == "efforts" else "Assemblage"}" font-family="Inter, system-ui, sans-serif"'
            f' style="font-variant-numeric: tabular-nums"><g id="sdr-scene-{vue}">{corps}</g></svg>')


def _marges(sc: Dict, tel: bool, eff: bool) -> Dict:
    if sc["sorte"] in ("tube", "profil"):
        m = {"l": 24, "r": 24, "t": 40, "b": 190} if tel else {"l": 70, "r": 240, "t": 60, "b": 60}
    elif sc["sorte"] == "libre" or sc["sorte"] == "gabarit":
        m = {"l": 34, "r": 60, "t": 64, "b": 70} if tel else {"l": 100, "r": 120, "t": 80, "b": 100}
    else:
        m = {"l": 34, "r": 74, "t": 64, "b": 88} if tel else {"l": 100, "r": 120, "t": 80, "b": 110}
        if sc["encarts"].get("coupe") and not tel:
            m["r"] += 200
    if eff:
        m["t"] += 52 if tel else 44
        m["b"] += 30
    return m


# ------------------------------------------------------------------ les vues
def vues(cas: Dict, res: Optional[Dict], sc: Optional[Dict], toile: Optional[Dict], textes: Optional[Dict] = None) -> List[Dict]:
    """Les deux vues : « assemblage » (toujours) et « efforts » (dès que le moteur a calculé un flux)."""
    T = toile if toile and toile.get("largeur") and toile.get("hauteur") else TOILE_DEFAUT
    W, H = float(T["largeur"]), float(T["hauteur"])
    tel = W < TELEPHONE
    if sc is None:
        cad = {"x1": -100, "x2": 100, "y1": -60, "y2": 60, "s": 1.0}
        return [{"cle": "assemblage", "court": "Assemblage", "titre": "Assemblage", "entete": "<span></span>", "svg": _svg(cad, "assemblage", "")}]
    H2 = H - (50 if tel else 0)
    out = [{"cle": "assemblage", "court": "Assemblage", "titre": "Assemblage", "entete": "<span></span>",
            "svg": peindre(cas, res, sc, W, H2, "assemblage", tel, textes)}]
    if res and res.get("stations") and not SP.charge_absente(cas):
        # (07/12/2026, relecture) la légende porte une flèche de l'échelle commune, à l'échelle du dessin (px = N/mm × mm
        # de dessin par N/mm × px par mm) — un glyphe « ─› » ne permettait de lire aucune intensité
        px = None
        try:
            cad = SC.cadre(sc, W, H2, _marges(sc, tel, True))
            px = float(sc.get("longueur_q") or 0.0) * float(sc.get("echelle_q") or 0.0) * float(cad["s"])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):     # pragma: no cover — une légende sans flèche
            px = None
        out.append({"cle": "efforts", "court": "Efforts", "titre": "Efforts dans les cordons", "entete": entete_efforts(cas, res, sc, px),
                    "svg": peindre(cas, res, sc, W, H2, "efforts", tel, textes)})
    return out


def options_vue(cas: Dict) -> Dict:
    v = (cas.get("ecran") or {}).get("vue") or {}
    return {"direct": bool(v.get("direct")), "moment": bool(v.get("moment")), "piece": v.get("piece", "ame"), "observateur": v.get("observateur", "+z"),
            "charge_absente": SP.charge_absente(cas)}


def fleche_legende(px: Optional[float]) -> str:
    """La flèche de l'échelle des flux, à la longueur ``px`` du dessin (bornée à 8 … 160 px) : le chevron ouvert des flux."""
    if not px or px != px:
        return "─›"
    L = max(8.0, min(160.0, px))
    return (f'<svg class="sdr-echelle" width="{L + 2:.0f}" height="10" viewBox="0 0 {L + 2:.1f} 10" aria-hidden="true" data-sd-echelle-px="{L:.1f}">'
            f'<line x1="1" y1="5" x2="{L:.1f}" y2="5" stroke="{TEAL}" stroke-width="1.9"/>'
            f'<polyline points="{L - 6:.1f},1.5 {L:.1f},5 {L - 6:.1f},8.5" fill="none" stroke="{TEAL}" stroke-width="1.6"/></svg>')


def entete_efforts(cas: Dict, res: Dict, sc: Dict, px: Optional[float] = None) -> str:
    """La barre de réglages de la vue Efforts (q direct, q moment, la pièce désignée, l'observateur) et sa légende (l'échelle
    commune en N/mm, ce que les flèches représentent, le hors plan)."""
    v = options_vue(cas)
    s = sc["sorte"]
    piece = ("sur la platine" if v["piece"] == "ame" else "sur le tube") if s in ("tube", "profil") else ("sur l'âme" if v["piece"] == "ame" else "sur le plat")

    def b(k, on, txt, a):
        return (f'<button type="button" data-agir data-chemin="vue/{k}" data-valeur="{"0" if on else "1"}" aria-pressed="{str(on).lower()}" {a}>{txt}</button>')
    zmax = max([abs(st["q"][2]) for st in sc["stations"]] + [0.0])
    ech = sc.get("echelle_q") or 0
    return (f'<div class="sdr-reglages" role="group" aria-label="Réglages des efforts">{b("direct", v["direct"], "– – direct", "data-sd-comp=" + chr(34) + "direct" + chr(34))}'
            f'{b("moment", v["moment"], "···· moment", "data-sd-comp=" + chr(34) + "moment" + chr(34))}'
            f'{b("piece", False, f"{piece} ⇄", "data-sd-piece")}{b("observateur", False, "vu depuis " + v["observateur"] + " ⇄", "data-sd-observateur")}</div>'
            f'<div class="sdr-legende"><span>{fleche_legende(px)} <b>{SP.nb(ech)}</b> N/mm</span><span>q transmis {piece.replace("sur ", "à ")} (Σ q = {"F" if v["piece"] == "ame" else "−F"})</span>'
            + (f'<span>⊙ sort · ⊗ entre · max <b>{SP.fr(zmax, 0)}</b> N/mm</span>' if zmax > 1e-6 else "") + "<span>▶ charges</span></div>")


def peindre(cas: Dict, res: Optional[Dict], sc: Dict, W: float, H: float, vue: str, tel: bool, textes: Optional[Dict] = None) -> str:
    eff = vue == "efforts"
    v = options_vue(cas)
    cad = SC.cadre(sc, W, H, _marges(sc, tel, eff))
    k = 1.0 / cad["s"]
    miroir = eff and v["observateur"] == "-z"
    cad["miroir"] = miroir
    pe = Peintre(k, miroir)
    labs = SC.etiquettes(sc, vue, k, [cad["x1"], cad["y1"], cad["x2"], cad["y2"]], textes,
                         reserve_haut=(64 if tel else 56) if eff else 0, reserve_bas=34 if eff else 0)
    par = {lab["cle"]: lab for lab in labs}
    out: List[str] = []
    s = sc["sorte"]
    _pieces(out, pe, sc, cad, eff, par)
    _cordons(out, pe, sc, cas, eff, k)
    if not eff:
        _pastilles(out, pe, sc, par)
        _angles(out, pe, sc)
        _cotes(out, pe, sc, par, k)
        # (07/12/2026) les morceaux non contigus d'une passe, nommés (« passe haut · 1/2 ») : chacun est soudé d'un trait
        for lab in labs:
            if lab["cle"].startswith("morceau:"):
                out.append(pe.etiquette(lab, fond="#fff", bord="#C7CED8", encre="#4A5568", attrs='data-sd-morceau'))
        if s == "tube":
            _pourtour(out, pe, sc, cas)
        if "profil" in par:
            out.append(pe.etiquette(par["profil"], attrs='data-sd-mot="piece" data-sd-mots="piece" data-sd-nom="profil" data-plan-pk="profil" role="button" tabindex="0" aria-label="Changer de profil"'))
    for d in sc["doublons"]:
        _doublon(out, pe, d, k, par.get(f"doublon:{d['i']}"), eff)
    ok = sc["G"] is not None and res is not None and res.get("statut") in ("conforme", "non_conforme", "a_verifier")
    if ok and eff:
        _efforts(out, pe, sc, cas, par, k, v, tel, cad)
    if ok:
        out.append(_marque_g(pe, sc["G"], eff, par.get("g")))
        _critiques(out, pe, sc, par, res)
    if s in ("plat", "libre", "gabarit"):
        _charge(out, pe, sc, cas, eff, k, par)
    elif s in ("tube", "profil") and not eff:
        _charge_tube(out, pe, sc, cas, k, par.get("charge"))
    if not eff:
        _axes(out, pe, sc, cad, k)
    svg = _svg(cad, vue, "".join(out))
    enc = sc["encarts"]
    if "elevation" in enc:
        svg += encart_elevation(enc["elevation"], sc, eff)
    if "coupe" in enc:
        svg += encart_coupe(enc["coupe"])
    return svg


# ------------------------------------------------------------------ les pièces
def _nom_au_coin(pe: "Peintre", nom: str, haut, bas, par: Optional[Dict]) -> str:
    """Le nom d'une pièce de fond (« âme », « platine », « paroi ») dans un coin de sa partie vue : en haut à gauche, sinon
    en bas à gauche, sinon rien — jamais sous une étiquette placée par la scène (07/12/2026 : « platine » passait sous le
    taux d'un arc au téléphone, vu par le harnais qui compte désormais tous les textes)."""
    k = pe.k
    w, h = SC.largeur_texte(nom, 11.5) * k, SC.hauteur_texte(11.5) * k
    for (x, y) in (haut, bas):
        if all(not (x < q["x"] + q["w"] / 2 and x + w > q["x"] - q["w"] / 2 and abs(y - q["y"]) < (h + q["h"]) / 2) for q in (par or {}).values()
               if q.get("w")):
            return pe.texte((x, y), C.esc(nom), 11.5, 'fill="#8B95A7" font-weight="600"', "start")
    return ""


def _pieces(out: List[str], pe: Peintre, sc: Dict, cad: Dict, eff: bool, par: Optional[Dict] = None) -> None:
    k = pe.k
    for pc in sc["pieces"]:
        if pc["sorte"] == "fond":
            plat = next((x for x in sc["pieces"] if x["cle"] == "plat"), None)
            if not plat or not plat["points"]:
                continue
            bx = SC.boite(plat["points"])
            x1, x2 = max(bx[0] - 60 * k, cad["x1"] + 4 * k), min(bx[2] + 70 * k, cad["x2"] - 4 * k)
            y1, y2 = max(bx[1] - 70 * k, cad["y1"] + 4 * k), min(bx[3] + 70 * k, cad["y2"] - 4 * k)
            out.append(f'<rect x="{_n(min(pe.X(x1), pe.X(x2)))}" y="{_n(-y2)}" width="{_n(x2 - x1)}" height="{_n(y2 - y1)}" rx="{_n(10 * k)}" fill="#E9EEF2"/>')
            out.append(_nom_au_coin(pe, pc["nom"], (x1 + 12 * k, y2 - 14 * k), (x1 + 12 * k, y1 + 14 * k), par))
        elif pc["sorte"] == "carre":
            # (la platine, la paroi : plus grande que le cadre quand le dessin serre le tube — on en dessine la partie vue,
            #  et son nom dans le coin VISIBLE, pas hors de la toile)
            x1, y1, x2, y2 = pc["boite"]
            x1, x2 = max(x1, cad["x1"] + 4 * k), min(x2, cad["x2"] - 4 * k)
            y1, y2 = max(y1, cad["y1"] + 4 * k), min(y2, cad["y2"] - 4 * k)
            out.append(f'<rect x="{_n(min(pe.X(x1), pe.X(x2)))}" y="{_n(-y2)}" width="{_n(x2 - x1)}" height="{_n(y2 - y1)}" rx="{_n(4 * k)}" fill="#E9EEF2"/>')
            out.append(_nom_au_coin(pe, pc["nom"], (x1 + 10 * k, y2 - 14 * k), (x1 + 10 * k, y1 + 14 * k), par))
        elif pc["sorte"] == "polygone" and pc["points"]:
            out.append(pe.poly(pc["points"], f'fill="{"#E1E7EC" if eff else "#D2DAE2"}" stroke="{"#8B95A7" if eff else "#15181F"}" stroke-width="1.3" '
                                             'vector-effect="non-scaling-stroke"'))
            lab = (par or {}).get("nom:plat") if pc["cle"] == "plat" and not eff else None   # (vue Efforts : les flux passent là, le nom se tait)
            if lab:                                    # (placé par la scène : il ne passe plus sous une pastille)
                out.append(pe.texte((lab["x"], lab["y"]), C.esc(lab["texte"]), lab["corps"], 'fill="#8B95A7" font-weight="600"'))
        elif pc["sorte"] == "anneau":
            r, ri = pc["r_ext"], pc["r_int"]
            out.append(f'<g data-sd-paroi data-sd-nom="paroi du tube" aria-hidden="true">'
                       f'{pe.cercle_mm(pc["c"], (r + ri) / 2, f"fill={chr(34)}none{chr(34)} stroke={chr(34)}#D2DAE2{chr(34)} stroke-width={chr(34)}{_n(r - ri)}{chr(34)}")}'
                       f'{pe.cercle_mm(pc["c"], r, "fill=" + chr(34) + "none" + chr(34) + " stroke=" + chr(34) + "#15181F" + chr(34) + " stroke-width=" + chr(34) + "1.3" + chr(34) + " vector-effect=" + chr(34) + "non-scaling-stroke" + chr(34))}'
                       f'{pe.cercle_mm(pc["c"], ri, "fill=" + chr(34) + "#fff" + chr(34) + " stroke=" + chr(34) + "#15181F" + chr(34) + " stroke-width=" + chr(34) + "1.3" + chr(34) + " vector-effect=" + chr(34) + "non-scaling-stroke" + chr(34))}</g>')


def _cordons(out: List[str], pe: Peintre, sc: Dict, cas: Dict, eff: bool, k: float) -> None:
    s = sc["sorte"]
    soudes = {c["id"] for c in sc["cordons"]}
    # les bords LIBRES d'un plat : l'arête en tirets, qu'on touche pour la souder
    if s == "plat" and not eff:
        for b in sc["bords"]:
            if b["id"] in soudes or b["geo"]["type"] != "segment":
                continue
            g = b["geo"]
            a = f'stroke="transparent" stroke-width="{_n(26 * k)}"'
            out.append(f'<g data-sd-bord="{C.esc(b["id"])}" data-sd-nom="bord {C.esc(b["nom"])}" data-sd-mots="forme" '
                       f'data-plan-clic="{_attr({"chemin": f"bords/{b[chr(105) + chr(100)]}/actif", "valeur": "1"})}" role="switch" aria-checked="false" '
                       f'aria-label="Souder le bord {C.esc(b["nom"])}" tabindex="0">{pe.ligne(g["p1"], g["p2"], a)}'
                       f'{pe.ligne(g["p1"], g["p2"], f"stroke={chr(34)}{GRIS}{chr(34)} stroke-width={chr(34)}1.4{chr(34)} stroke-dasharray={chr(34)}5 4{chr(34)} vector-effect={chr(34)}non-scaling-stroke{chr(34)}")}</g>')
    arcs_tube = s == "tube"
    for c in sc["cordons"]:
        wb = max(c["a"] * SC.RACINE2, 5.0 * k)
        g = c["geo"]
        arete = next((b for b in sc["bords"] if b["id"] == c["id"]), None)
        corps = ""
        if arete and arete.get("arete"):
            corps += pe.ligne(arete["arete"]["p1"], arete["arete"]["p2"], f'stroke="{GRIS}" stroke-width="1.3" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"')
        pts = SC.bande(g, c["cote"], wb)
        corps += (pe.poly(pts, f'fill="none" stroke="transparent" stroke-width="{_n(26 * k)}" stroke-linejoin="round"')
                  + pe.poly(pts, f'fill="{"#F7E7C4" if eff else ORANGE_C}" stroke="#D9B36B" stroke-width=".6" vector-effect="non-scaling-stroke"'))
        for e_ in c["efficaces"]:
            corps += pe.poly(SC.bande(e_, c["cote"], wb), f'fill="{"#EDB65A" if eff else ORANGE}" stroke="{"#D9A04A" if eff else ORANGE_F}" stroke-width=".8" '
                                                           'vector-effect="non-scaling-stroke"')
        cle = f"{'arc' if c['arc'] else 'cordon'}:{c['id']}"
        nom = c["nom"]
        # (le nom de la cible, que « Lequel ? » écrit : « cordon haut » ; un cordon libre déjà nommé « cordon 1 » ne devient
        #  pas « cordon cordon 1 »)
        cible = nom if c["arc"] or nom.lower().startswith("cordon") else f"cordon {nom}"
        g_attr = (f'data-sd-cordon="{C.esc(c["id"])}" data-sd-fiche="{C.esc(cle)}" data-sd-nom="{C.esc(cible)}" '
                  f'data-sd-mots="forme gorge" role="button" tabindex="0" aria-label="{C.esc(nom)}"')
        if arcs_tube and c["arc"] and not eff and abs(abs(g["balayage"]) - 360.0) > 1e-6:
            i = _indice_arc(c["id"])
            if i is None:
                out.append(f"<g {g_attr}>{corps}</g>")
                continue
            r0 = g["r"] + c["a"] * SC.RACINE2 + 12 * k
            demi = abs(g["balayage"]) / 2.0
            ctr = g["ang1"] + g["balayage"] / 2.0
            lie = "opposé" in c["id"]
            out.append(f'<g data-sd-arc="{i}{"o" if lie else ""}"><g {g_attr}>{corps}</g>'
                       + ("" if lie else _poignee(pe, i, "centre", ctr, r0, g["c"], c["id"])) + "</g>")
            if not lie:
                out.append(_poignee(pe, i, "debut", ctr - demi, r0, g["c"], c["id"]) + _poignee(pe, i, "fin", ctr + demi, r0, g["c"], c["id"]))
            continue
        glisser = ""
        if arete and arete.get("arete") and not eff:
            glisser = _glisser_portion(arete, c)
        out.append(f"<g {g_attr}{glisser}>{corps}</g>")


def _indice_arc(ident: str) -> Optional[int]:
    t = str(ident)
    if not t.startswith("arc "):
        return None
    try:
        return int(t.split()[1]) - 1
    except (IndexError, ValueError):
        return None


def _poignee(pe: Peintre, i: int, qui: str, ang: float, r0: float, c, ident: str) -> str:
    x, y = c[0] + r0 * math.cos(math.radians(ang)), c[1] + r0 * math.sin(math.radians(ang))
    acc = list(range(0, 360, 15))
    cible = f'[data-sd-arc="{i}"]' if qui == "centre" else f'[data-sd-poignee="{i}:{qui}"]'
    d = {"chemin": f"arcs/{i}/{qui}", "cx": pe.X(c[0]), "cy": -c[1], "angle": ang if pe.m > 0 else 180 - ang, "accroches": acc, "cible": cible}
    lib = "centré à" if qui == "centre" else qui
    return (f'<g data-sd-poignee="{i}:{qui}" data-sd-fiche="arc:{C.esc(ident)}" data-sd-mots="forme" data-sd-nom="arc {i + 1}, {"milieu" if qui == "centre" else qui}" '
            f'data-plan-tourner="{_attr(d)}" role="slider" aria-valuenow="{round(ang)}" aria-label="Arc {i + 1} : {lib} {SP.fr(ang, 0)}°" tabindex="0">'
            f'{pe.cercle((x, y), 16, "fill=" + chr(34) + "transparent" + chr(34))}'
            f'{pe.cercle((x, y), 7 if qui == "centre" else 6, "fill=" + chr(34) + "#fff" + chr(34) + " stroke=" + chr(34) + BLEU + chr(34) + " stroke-width=" + chr(34) + "2" + chr(34) + " vector-effect=" + chr(34) + "non-scaling-stroke" + chr(34))}</g>')


def _glisser_portion(arete: Dict, c: Dict) -> str:
    """Un tronçon sur une arête : il glisse le long d'elle (le départ, en mm depuis le premier bout de l'arête)."""
    a = arete["arete"]
    dx, dy = a["p2"][0] - a["p1"][0], a["p2"][1] - a["p1"][1]
    deb = float(arete.get("debut") or 0.0)
    if abs(dx) >= abs(dy):
        return f' data-plan-glisser="{_attr({"chemin": "bords/" + c["id"] + "/debut", "x": deb, "ech": 1 if dx > 0 else -1, "pas": 5, "noms": ["départ"], "unite": "mm"})}"'
    return f' data-plan-glisser="{_attr({"chemin": "bords/" + c["id"] + "/debut", "y": deb, "ech": 1 if dy > 0 else -1, "pas": 5, "noms": ["départ"], "unite": "mm"})}"'


def _pastilles(out: List[str], pe: Peintre, sc: Dict, par: Dict) -> None:
    for b in sc["bords"]:
        lab = par.get(f"pastille:{b['id']}")
        if not lab:
            continue
        soude = b["id"] in {c["id"] for c in sc["cordons"]}
        nom = f"cordon {b['nom']}" if soude else f"bord {b['nom']}"
        attrs = (f'data-sd-pastille="{C.esc(b["id"])}" data-etat="{"soude" if soude else "libre"}" data-sd-nom="{C.esc(nom)}" data-sd-mots="forme" '
                 f'data-plan-clic="{_attr({"chemin": "bords/" + b["id"] + "/actif", "valeur": "0" if soude else "1"})}" role="switch" '
                 f'aria-checked="{str(soude).lower()}" tabindex="0" aria-label="{"Décocher" if soude else "Souder"} le bord {C.esc(b["nom"])}"')
        out.append(pe.etiquette(lab, fond=ORANGE if soude else "#fff", bord=ORANGE_F if soude else GRIS, encre="#fff" if soude else "#4A5568", attrs=attrs))


def _angles(out: List[str], pe: Peintre, sc: Dict) -> None:
    k = pe.k
    for a in sc["angles"]:
        P = a["point"]
        cont = a["continu"]
        symb = (pe.cercle(P, 5, f'fill="{ORANGE_F}"') if cont else
                pe.cercle(P, 8, f'fill="#fff" stroke="{ENCRE}" stroke-width="1.3" vector-effect="non-scaling-stroke"')
                + pe.ligne((P[0] - 5.5 * k, P[1] - 5.5 * k), (P[0] + 5.5 * k, P[1] + 5.5 * k), f'stroke="{ENCRE}" stroke-width="1.3" vector-effect="non-scaling-stroke"'))
        out.append(f'<g data-sd-angle="{C.esc(a["id"])}" data-etat="{"continu" if cont else "arret"}" data-sd-nom="angle {C.esc(a["nom"])}" data-sd-mots="passes" '
                   f'data-plan-clic="{_attr({"chemin": "angles/" + a["id"], "valeur": "1"})}" role="switch" aria-checked="{str(cont).lower()}" tabindex="0" '
                   f'aria-label="Angle {C.esc(a["nom"])} : {"soudé d’un trait" if cont else "passe arrêtée"}">'
                   f'{pe.cercle(P, 14, "fill=" + chr(34) + "transparent" + chr(34))}{symb}</g>')


def _cotes(out: List[str], pe: Peintre, sc: Dict, par: Dict, k: float) -> None:
    sa = f'stroke="{GRIS}" stroke-width=".7" vector-effect="non-scaling-stroke"'
    st = f'stroke="{ENCRE}" stroke-width=".8" vector-effect="non-scaling-stroke"'
    for c in sc["cotes"]:
        lab = par.get(f"cote:{c['cle']}")
        if not lab:
            continue
        nrm = c["normale"]
        # la ligne de cote passe par le centre de l'étiquette, parallèle à son bord
        if abs(nrm[0]) > 0.5:
            d = lab["x"] - c["p1"][0]
            a, b = (c["p1"][0] + d, c["p1"][1]), (c["p2"][0] + d, c["p2"][1])
        else:
            d = lab["y"] - c["p1"][1]
            a, b = (c["p1"][0], c["p1"][1] + d), (c["p2"][0], c["p2"][1] + d)
        h = ""
        for q, qq in ((c["p1"], a), (c["p2"], b)):
            h += pe.ligne((q[0] + nrm[0] * 4 * k, q[1] + nrm[1] * 4 * k), (qq[0] + nrm[0] * 5 * k, qq[1] + nrm[1] * 5 * k), sa)
        h += pe.ligne(a, b, st)
        ux, uy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(ux, uy) or 1.0
        ux, uy = ux / ln, uy / ln
        for q in (a, b):
            h += pe.ligne((q[0] - (ux + uy) * 4 * k, q[1] - (uy - ux) * 4 * k), (q[0] + (ux + uy) * 4 * k, q[1] + (uy - ux) * 4 * k),
                          f'stroke="{ENCRE}" stroke-width="1.2" vector-effect="non-scaling-stroke"')
        out.append(h)
        nom = {"l_haut": "cote haut", "l_bas": "cote bas", "h": "cote hauteur", "b": "cote longueur", "e": "cote distance"}.get(c["cle"], "cote")
        out.append(pe.etiquette(lab, fond="#FFF7D6", bord="#C9B95A", encre="#6B5A00",
                                attrs=(f'data-sd-cote="{c["cle"]}" data-sd-mot="{c["mot"]}" data-sd-champ="{c["cle"]}" data-sd-mots="{c["mot"]}" '
                                       f'data-sd-nom="{nom}" role="button" tabindex="0" aria-label="{nom} {C.esc(lab["texte"])} mm"'),
                                texte_attrs=f'data-sd-echo="{c["cle"]}"'))


def _pourtour(out: List[str], pe: Peintre, sc: Dict, cas: Dict) -> None:
    tube = next((p for p in sc["pieces"] if p["cle"] == "tube"), None)
    if not tube:
        return
    d = ((cas.get("params") or {}).get("prereglage") or {}).get("dims") or {}
    if not d.get("arcs"):
        return
    R0 = tube["r_ext"]
    k = pe.k
    out.append(f'<circle data-sd-pourtour="{_attr({"cx": 0, "cy": 0, "r": R0, "rayon": R0, "chemin": "arcs/+", "pas": 15})}" data-sd-nom="pourtour libre" '
               f'cx="0" cy="0" r="{_n(R0)}" fill="none" stroke="transparent" stroke-width="{_n(26 * k)}"/>')
    out.append(f'<circle cx="0" cy="0" r="{_n(R0 + 3 * k)}" fill="none" stroke="{GRIS}" stroke-width="1" stroke-dasharray="3 4" vector-effect="non-scaling-stroke" '
               'pointer-events="none"/>')


def _doublon(out: List[str], pe: Peintre, d: Dict, k: float, lab: Optional[Dict], eff: bool) -> None:
    pat = f"sdr-hachure-{d['i']}"
    w = max(9 * k, 1.0)
    h = (f'<g data-sd-doublon="{d["i"]}" aria-label="doublon {SP.fr(d["longueur"], 1)} mm"><defs><pattern id="{pat}" width="{_n(6 * k)}" height="{_n(6 * k)}" '
         f'patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="{_n(6 * k)}" stroke="#DC2626" stroke-width="{_n(2.2 * k)}"/>'
         '</pattern></defs>')
    for po in d["portions"]:
        h += pe.poly(SC.bande(po, 1, w), f'fill="url(#{pat})" stroke="#DC2626" stroke-width="1.2" vector-effect="non-scaling-stroke"')
    if lab and not eff:
        h += pe.etiquette(lab, fond="#FDEDEE", bord="#F4CACE", encre="#A3242F")
    out.append(h + "</g>")


def _marque_g(pe: Peintre, G, eff: bool, lab: Optional[Dict]) -> str:
    k = pe.k
    r = 8 * k
    st = f'stroke="{ENCRE}" stroke-width="1.3" vector-effect="non-scaling-stroke"'
    t = (pe.etiquette(lab, fond="#F3F0FA", bord="#C9BEE6", encre=VIOLET) if (eff and lab) else
         pe.texte((G[0] - 13 * k, G[1] + 14 * k), "G", 12, f'fill="{VIOLET}" font-weight="700"', "end"))
    return (f'<g data-sd-g data-sd-fiche="g" data-sd-nom="G" role="button" tabindex="0" aria-label="G, le centre des gorges">'
            f'{pe.cercle(G, 14, "fill=" + chr(34) + "transparent" + chr(34))}{pe.cercle(G, 8, "fill=" + chr(34) + "#fff" + chr(34) + " " + st)}'
            f'{pe.ligne((G[0] - r * 1.6, G[1]), (G[0] + r * 1.6, G[1]), st)}{pe.ligne((G[0], G[1] - r * 1.6), (G[0], G[1] + r * 1.6), st)}{t}</g>')


def _couleur_taux(t: Optional[float]) -> str:
    # (la bande du moteur, ``affichage.bande`` : l'écran ne compare aucun seuil lui-même)
    return {"r": "#DC2626", "f": "#15803D"}.get(bande(t), BLEU)


def _critiques(out: List[str], pe: Peintre, sc: Dict, par: Dict, res: Dict) -> None:
    col = _couleur_taux(res.get("taux_max"))
    vus = []
    for c in sc["critiques"]:
        lab = par.get(f"critique:{c['i']}")
        cache = False
        if lab and c["i"] > 0:
            cache = any(abs(b["x"] - lab["x"]) < (b["w"] + lab["w"]) / 2 and abs(b["y"] - lab["y"]) < (b["h"] + lab["h"]) / 2 for b in vus)
        if lab:
            vus.append(lab)
        P = c["point"]
        out.append(f'<g data-sd-critique="{c["i"]}" data-sd-fiche="point:{c["i"]}" data-sd-nom="point {"ex æquo" if c["i"] else "critique"}" role="button" '
                   f'tabindex="0" aria-label="Point {"ex æquo" if c["i"] else "critique"} {C.esc(lab["texte"] if lab else "")}">'
                   f'{pe.cercle(P, 13, "fill=" + chr(34) + "transparent" + chr(34))}'
                   f'{pe.cercle(P, 9, "fill=" + chr(34) + "#fff" + chr(34) + " stroke=" + chr(34) + col + chr(34) + " stroke-width=" + chr(34) + "2.4" + chr(34) + " vector-effect=" + chr(34) + "non-scaling-stroke" + chr(34))}'
                   f'{pe.cercle(P, 3.5, "fill=" + chr(34) + col + chr(34))}'
                   + ("" if (cache or not lab) else pe.etiquette(lab, fond="#fff", bord="#B7BFCB", encre="#0D1525", gras=750)) + "</g>")


def _charge(out: List[str], pe: Peintre, sc: Dict, cas: Dict, eff: bool, k: float, par: Optional[Dict] = None) -> None:
    """La charge d'une pièce plane : le point R, ses flèches signées ; leurs textes aux places que la scène leur a données
    (``scene.etiquettes``, clés « charge:… » : posées avant les autres, rien ne les couvre)."""
    ch = sc["charge"]
    R = ch["R"]
    lg = SC.LONGUEUR_CHARGE
    par = par or {}
    h = []
    modeles = {"Vy": "V", "Vx": "H", "Mz": "M"}          # (l'écho de la frappe : la cote du champ que la feuille règle)

    def ecrit(cle, encre=ROUGE, gras="700", attrs=""):
        lab = par.get(cle)
        if lab:
            h.append(pe.texte((lab["x"], lab["y"]), C.esc(lab["texte"]), lab["corps"], f'fill="{encre}" font-weight="{gras}" {attrs}'.rstrip()))
    if ch["vide"]:
        h.append(pe.cercle(R, 9, f'fill="#fff" stroke="{ROUGE}" stroke-width="1.6" stroke-dasharray="3 2" vector-effect="non-scaling-stroke"'))
        ecrit("charge:vide")
    else:
        comps = {c["cle"]: c for c in ch["composantes"]}
        txt = SC.textes_charge(sc)
        vy, vx = comps.get("Vy"), comps.get("Vx")
        if vy:
            s_ = 1 if vy["valeur"] > 0 else -1
            h.append(pe.fleche(R, (R[0], R[1] + s_ * lg * k), ROUGE, 12, epais=2.6))
        if vx:
            s_ = 1 if vx["valeur"] > 0 else -1
            h.append(pe.fleche(R, (R[0] + s_ * lg * k, R[1]), ROUGE, 12, epais=2.6))
        if comps.get("N"):
            h.append(pe.cercle(R, 9, f'fill="#fff" stroke="{ROUGE}" stroke-width="2.2" vector-effect="non-scaling-stroke"'))
        for cle in txt:
            m = modeles.get(cle)
            modele = txt[cle].replace(SP.nbs(comps[cle]["valeur"]), "{}", 1) if m else ""
            ecrit(f"charge:{cle}", attrs=f'data-sd-echo="{m}" data-sd-modele="{C.esc(modele)}"' if m else "")
        if not ch["composantes"]:
            ecrit("charge:aucune", encre="#8B95A7", gras="600")
        h.append(pe.cercle(R, 5.5, f'fill="#fff" stroke="{ROUGE}" stroke-width="2.2" vector-effect="non-scaling-stroke"'))
    ecrit("charge:R")
    h.append(pe.cercle(R, 16, 'fill="transparent"'))
    glisser = ""
    if not eff and not ch["en_G"] and sc["sorte"] in ("plat", "libre"):
        segs = [b["geo"] for b in sc["bords"] if b["geo"]["type"] == "segment"]       # (un arc n'a pas de bouts p1, p2)
        ax = [float(g[k][0]) for g in segs for k in ("p1", "p2")]
        ay = [float(g[k][1]) for g in segs for k in ("p1", "p2")]
        if sc["G"]:
            ax.append(sc["G"][0])
            ay.append(sc["G"][1])
        d = {"chemin": "R", "x": R[0], "y": R[1], "ech": 1, "pas": 5, "ax": sorted(set(round(v, 3) for v in ax)), "ay": sorted(set(round(v, 3) for v in ay)),
             "noms": ["x", "y"], "unite": "mm"}
        glisser = f' data-plan-glisser="{_attr(d)}"'
    out.append(f'<g data-sd-charge data-sd-mot="charge" data-sd-mots="charge position" data-sd-nom="charge"{glisser} role="button" tabindex="0" '
               f'aria-label="La charge (glisser pour la déplacer)">{"".join(h)}</g>')


def _charge_tube(out: List[str], pe: Peintre, sc: Dict, cas: Dict, k: float, lab: Optional[Dict] = None) -> None:
    """La charge d'un montant, vue de dessus : la force dans le plan du joint, en tirets (elle est à sa hauteur) ; son texte
    à la place que la scène lui a trouvée (``scene.etiquettes``, clé « charge » : il ne couvre ni un point critique ni un
    cordon — avant le 07/12/2026, posé au bout de la flèche, il touchait l'étiquette d'un arc ex æquo au téléphone)."""
    ch = sc["charge"]
    F = ch.get("plan") or [0.0, 0.0]
    nF = math.hypot(F[0], F[1])
    if ch["vide"]:
        out.append(f'<g data-sd-charge data-sd-mot="charge" data-sd-mots="charge" data-sd-nom="charge" role="button" tabindex="0">'
                   f'{pe.cercle((0, 0), 18, "fill=" + chr(34) + "transparent" + chr(34))}'
                   f'{pe.texte((20 * k, -18 * k), "charge ?", 13, f"fill={chr(34)}{ROUGE}{chr(34)} font-weight={chr(34)}700{chr(34)}", "start")}</g>')
        return
    if nF < 1e-9:
        hors = ch.get("hors") or 0.0
        if abs(hors) < 1e-9:
            return
        # la force le long de l'axe du joint : ⊙ (vers l'observateur) ou ⊗, au centre, et son texte placé par la scène
        sym = pe.cercle((0, 0), 9, f'fill="#fff" stroke="{ROUGE}" stroke-width="2" vector-effect="non-scaling-stroke"')
        if hors > 0:
            sym += pe.cercle((0, 0), 3, f'fill="{ROUGE}"')
        else:
            q = 5 * k
            sym += (pe.ligne((-q, -q), (q, q), f'stroke="{ROUGE}" stroke-width="2" vector-effect="non-scaling-stroke"')
                    + pe.ligne((-q, q), (q, -q), f'stroke="{ROUGE}" stroke-width="2" vector-effect="non-scaling-stroke"'))
        texte = (pe.texte((lab["x"], lab["y"]), C.esc(lab["texte"]), lab["corps"], f'fill="{ROUGE}" font-weight="700"') if lab else "")
        out.append(f'<g data-sd-charge data-sd-mot="charge" data-sd-mots="charge" data-sd-nom="charge" role="button" tabindex="0" aria-label="La charge">'
                   f'{pe.cercle((0, 0), 18, "fill=" + chr(34) + "transparent" + chr(34))}{sym}{texte}</g>')
        return
    d = (F[0] / nF, F[1] / nF)
    lg = 60
    a, b = (-d[0] * lg / 2 * k, -d[1] * lg / 2 * k), (d[0] * lg / 2 * k, d[1] * lg / 2 * k)
    texte = ""
    if lab:
        texte = pe.texte((lab["x"], lab["y"]), C.esc(lab["texte"]), lab["corps"], f'fill="{ROUGE}" font-weight="700" data-sd-echo="Fx" data-sd-modele="Fx {{}} kN"')
    out.append(f'<g data-sd-charge data-sd-mot="charge" data-sd-mots="charge" data-sd-nom="charge" role="button" tabindex="0" aria-label="La charge">'
               f'{pe.ligne(a, b, f"stroke={chr(34)}transparent{chr(34)} stroke-width={chr(34)}{_n(26 * k)}{chr(34)}")}'
               + pe.fleche(a, b, ROUGE, 11, epais=2.4, tirets="7 4") + texte + "</g>")


def _axes(out: List[str], pe: Peintre, sc: Dict, cad: Dict, k: float) -> None:
    n = sc["noms_axes"]
    if sc["sorte"] in ("tube", "profil"):
        o = (cad["x1"] + 40 * k, cad["y1"] + 46 * k)
    else:
        o = (0.0, 0.0) if sc["sorte"] in ("plat", "libre") else (cad["x1"] + 40 * k, cad["y1"] + 46 * k)
    L = 30 * k
    out.append(f'<g aria-hidden="true">{pe.fleche(o, (o[0] + L, o[1]), "#8B95A7", 8, epais=1.2)}{pe.fleche(o, (o[0], o[1] + L), "#8B95A7", 8, epais=1.2)}'
               f'{pe.texte((o[0] + L + 8 * k, o[1]), n[0], 11.5, "fill=" + chr(34) + "#6E7480" + chr(34) + " font-weight=" + chr(34) + "700" + chr(34))}'
               f'{pe.texte((o[0], o[1] + L + 9 * k), n[1], 11.5, "fill=" + chr(34) + "#6E7480" + chr(34) + " font-weight=" + chr(34) + "700" + chr(34))}'
               f'{pe.cercle((o[0] + L + 8 * k, o[1] - 16 * k), 5.5, "fill=" + chr(34) + "#fff" + chr(34) + " stroke=" + chr(34) + "#8B95A7" + chr(34) + " stroke-width=" + chr(34) + "1.2" + chr(34) + " vector-effect=" + chr(34) + "non-scaling-stroke" + chr(34))}'
               f'{pe.cercle((o[0] + L + 8 * k, o[1] - 16 * k), 1.6, "fill=" + chr(34) + "#8B95A7" + chr(34))}'
               f'{pe.texte((o[0] + L + 18 * k, o[1] - 16 * k), n[2], 11.5, "fill=" + chr(34) + "#6E7480" + chr(34) + " font-weight=" + chr(34) + "700" + chr(34), "start")}</g>')


# ------------------------------------------------------------------ la vue Efforts
def _efforts(out: List[str], pe: Peintre, sc: Dict, cas: Dict, par: Dict, k: float, v: Dict, tel: bool, cad: Optional[Dict] = None) -> None:
    G = sc["G"]
    lc = sc.get("ligne_charge")
    e = sc["etendue"] or [-100, -100, 100, 100]
    ext = max(e[2] - e[0], e[3] - e[1]) * 3
    if lc and not (sc["charge"] or {}).get("en_G") and sc["sorte"] in ("plat", "libre", "gabarit"):
        R, d = lc["point"], lc["direction"]
        out.append(pe.ligne((R[0] - d[0] * ext, R[1] - d[1] * ext), (R[0] + d[0] * ext, R[1] + d[1] * ext),
                            f'stroke="{ROUGE}" stroke-width="1" stroke-dasharray="9 4 2 4" opacity=".7" vector-effect="non-scaling-stroke"'))
    b = sc.get("bras")
    lab = par.get("bras")
    if b and lab:
        vv = lab["vv"]
        off = lab["decalage"]
        Hh, Gp = b["pied"], b["G"]
        a_, b_ = (Hh[0] + vv[0] * off, Hh[1] + vv[1] * off), (Gp[0] + vv[0] * off, Gp[1] + vv[1] * off)
        scv = f'stroke="{VIOLET}" stroke-width=".9" vector-effect="non-scaling-stroke"'
        mil = ((a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2)
        out.append(f'<g data-sd-bras data-sd-nom="bras" role="button" tabindex="0" aria-label="Le bras de levier : voir le transport">'
                   f'{pe.ligne(Hh, a_, scv)}{pe.ligne(Gp, b_, scv)}{pe.ligne(a_, b_, scv)}'
                   f'{pe.fleche(mil, a_, VIOLET, 8, epais=0.9)}{pe.fleche(mil, b_, VIOLET, 8, epais=0.9)}'
                   f'{pe.etiquette(lab, fond="#F3F0FA", bord="#C9BEE6", encre=VIOLET)}</g>')
    MG = sc.get("moment_G")
    lm = par.get("mg")
    if MG and abs(MG[2]) > 1.0 and lm:
        rr = 30 * k
        a1, a2 = math.radians(200), math.radians(520)
        pts = [(G[0] + rr * math.cos(a1 + (a2 - a1) * i / 28), G[1] + rr * math.sin(a1 + (a2 - a1) * i / 28)) for i in range(29)]
        if MG[2] < 0:
            pts.reverse()
        fin, av = pts[-1], pts[-3]
        out.append(f'<g data-sd-mg data-sd-nom="moment en G" role="button" tabindex="0" aria-label="Le moment en G : voir le transport">'
                   f'{pe.pl(pts[:-2], f"stroke={chr(34)}{ROUGE}{chr(34)} stroke-width={chr(34)}2.2{chr(34)} vector-effect={chr(34)}non-scaling-stroke{chr(34)}")}'
                   f'{pe.fleche(av, fin, ROUGE, 11, epais=2.2)}'
                   f'<rect x="{_n(pe.X(lm["x"]) - lm["w"] / 2)}" y="{_n(-lm["y"] - lm["h"] / 2)}" width="{_n(lm["w"])}" height="{_n(lm["h"])}" fill="transparent"/>'
                   f'{pe.texte((lm["x"], lm["y"]), C.esc(lm["texte"]), lm["corps"], f"fill={chr(34)}{ROUGE}{chr(34)} font-weight={chr(34)}750{chr(34)}")}</g>')
    # les flux aux stations du moteur (jamais une flèche inventée) : la résultante ; sur demande, q direct et q moment
    sg = -1.0 if v["piece"] == "plat" else 1.0
    lq = sc.get("longueur_q") or 0.0
    qmax = max([st["q_n"] for st in sc["stations"]] + [1e-9])
    zmax = max([abs(st["q"][2]) for st in sc["stations"]] + [0.0])
    for st in sc["stations"]:
        P = st["point"]

        def fl(q, tirets):
            lx, ly = sg * q[0] * lq, sg * q[1] * lq
            if math.hypot(lx, ly) < 3 * k:
                return ""
            return pe.fleche(P, (P[0] + lx, P[1] + ly), TEAL, 8, ouverte=True, epais=1.5 if tirets else 1.9, tirets=tirets)
        h = ""
        if v["direct"]:
            h += fl(st["q_direct"], "5 3")
        if v["moment"]:
            h += fl(st["q_moment"], "1.5 2.5")
        h += fl(st["q"], "")
        if zmax > 1e-6 and abs(st["q"][2]) > qmax * 0.03:
            rz = 3 + 9 * abs(st["q"][2]) / qmax
            z = sg * st["q"][2]
            h += pe.cercle(P, rz, f'fill="#fff" stroke="{TEAL}" stroke-width="1.6" vector-effect="non-scaling-stroke"')
            if z > 0:
                h += pe.cercle(P, max(1.6, rz * 0.28), f'fill="{TEAL}"')
            else:
                q = rz * 0.7 * k
                h += (pe.ligne((P[0] - q, P[1] - q), (P[0] + q, P[1] + q), f'stroke="{TEAL}" stroke-width="1.5" vector-effect="non-scaling-stroke"')
                      + pe.ligne((P[0] - q, P[1] + q), (P[0] + q, P[1] - q), f'stroke="{TEAL}" stroke-width="1.5" vector-effect="non-scaling-stroke"'))
        out.append(f'<g data-sd-station="{C.esc(st["cordon"])}:{st["k"]}" data-sd-fiche="station:{st["k"]}" data-sd-nom="flèche {st["k"] + 1}" role="button" '
                   f'aria-label="Flux au point {st["k"] + 1}">{pe.cercle(P, 12, "fill=" + chr(34) + "transparent" + chr(34))}{h}</g>')
    hp = sc.get("hors_plan")
    if hp and hp.get("axe_neutre"):
        p1, p2 = hp["axe_neutre"]
        out.append(pe.ligne(p1, p2, 'stroke="#5B4A8A" stroke-width="1.2" stroke-dasharray="10 4 2 4" vector-effect="non-scaling-stroke"'))
        lab = par.get("axe:neutre")                    # (placé par la scène, comme les noms des faces)
        if lab:
            out.append(pe.texte((lab["x"], lab["y"]), C.esc(lab["texte"]), 11.5, 'fill="#5B4A8A" font-weight="650"'))
        # les noms des faces : placés par la scène (``scene.etiquettes``, dans la toile, sans recouvrir une autre étiquette)
        for cle, col in (("face:tendue", ROUGE), ("face:comprimee", TEAL)):
            lab = par.get(cle)
            if lab:
                out.append(pe.texte((lab["x"], lab["y"]), C.esc(lab["texte"]), lab["corps"], f'fill="{col}" font-weight="700"'))


# ------------------------------------------------------------------ les encarts
# le mot du bas de la coupe : dans la colonne de GAUCHE (x de 10 à 10 + LARGEUR_BAS_COUPE, à gauche du plat arrière), coupé
# aux espaces, ses lignes remontant depuis le bas — sur une ligne, « efforts de chaque plat » ou « N = +5 kN : partage ✕ »
# passaient sous le point de charge (le cercle rouge, x 111 à 119), vu sur les captures de P5 (04/12/2026)
CORPS_COUPE = 10.5
LARGEUR_BAS_COUPE = 84.0


def lignes_bas_coupe(texte: str) -> List[str]:
    """Le texte du bas de la coupe en lignes qui tiennent dans LARGEUR_BAS_COUPE (la largeur estimée de la scène, sans le
    fond d'étiquette) ; un mot plus long que la colonne reste seul sur sa ligne."""
    out: List[str] = []
    for m in texte.split():
        if out and SC.largeur_texte(f"{out[-1]} {m}", CORPS_COUPE) - 12.0 <= LARGEUR_BAS_COUPE:
            out[-1] = f"{out[-1]} {m}"
        else:
            out.append(m)
    return out


def encart_coupe(d: Dict) -> str:
    """La coupe des deux plats, vue de dessus : l'âme, les deux plats, le point de charge, « ½ chacun » ou le refus."""
    t = lambda x, y, s, a="": f'<text x="{x}" y="{y}" font-size="{CORPS_COUPE}" {a}>{s}</text>'  # noqa: E731
    refus = d.get("refus_court")
    texte, coul = ((f"{refus} : partage ✕", "#DC2626") if refus else
                   ("½ chacun" if d.get("mode") == "symetrie" else "efforts de chaque plat", ROUGE))
    lignes = lignes_bas_coupe(texte)
    bas = "".join(t(10, round(145 - 12.5 * (len(lignes) - 1 - i), 1), C.esc(s), f'fill="{coul}" font-weight="700"')
                  for i, s in enumerate(lignes))
    return ('<svg xmlns="http://www.w3.org/2000/svg" data-sd-encart="coupe" viewBox="0 0 230 150" role="img" aria-label="Coupe des deux plats">'
            + t(10, 16, "Coupe · vue de dessus", 'fill="#8B95A7" font-weight="650"')
            + '<rect x="108" y="30" width="14" height="100" fill="#C3CED7"/><rect x="96" y="40" width="10" height="80" fill="#B7BFCB"/>'
            '<rect x="124" y="40" width="10" height="80" fill="#B7BFCB"/>'
            + t(48, 84, "arrière", 'fill="#4A5568"') + t(140, 84, "avant", 'fill="#4A5568"')
            + f'<circle cx="115" cy="137" r="4" fill="#fff" stroke="{ROUGE}" stroke-width="1.6"/>' + bas + "</svg>")


def encart_elevation(d: Dict, sc: Dict, eff: bool) -> str:
    """L'élévation du montant : la pose, la hauteur cotée (elle se touche : le mot position), la charge globale."""
    F = d.get("F") or [0.0, 0.0, 0.0]
    fx = F[0] or F[1]
    nom = "Fx" if F[0] else "Fy"
    pose = d.get("pose", "debout")
    titre = {"debout": "Élévation · debout", "paroi": "Élévation · contre paroi", "sous_face": "Élévation · sous la platine"}.get(pose, "Élévation")
    zt = SP.nb(d.get("z", 0))
    cote = (f'<g data-sd-cote="z" data-sd-mot="position" data-sd-champ="z" data-sd-mots="position" data-sd-nom="cote hauteur" role="button" tabindex="0" '
            f'aria-label="hauteur {C.esc(zt)} mm"><rect x="14" y="112" width="86" height="58" fill="transparent"/>'
            f'<rect x="30" y="130" width="54" height="22" rx="6" fill="#FFF7D6" stroke="#C9B95A"/>'
            f'<text x="57" y="141" font-size="11.5" text-anchor="middle" dominant-baseline="central" fill="#6B5A00" font-weight="700" data-sd-echo="z">{C.esc(zt)}</text></g>')
    fl = ("" if not fx else f'<line x1="100" y1="62" x2="150" y2="62" stroke="{ROUGE}" stroke-width="2.2"/><polygon points="{"150,62 140,57 140,67" if fx > 0 else "100,62 110,57 110,67"}" '
          f'fill="{ROUGE}"/><text x="104" y="50" font-size="11" fill="{ROUGE}" font-weight="700">{C.esc(nom)} {C.esc(SP.nbs(fx / 1e3))} kN</text>')
    tube = ('<rect x="92" y="62" width="16" height="204" fill="#D2DAE2" stroke="#15181F"/>'
            '<polygon points="86,266 92,266 92,260" fill="#D98A00"/><polygon points="108,266 114,266 108,260" fill="#D98A00"/>'
            '<line x1="20" y1="268" x2="170" y2="268" stroke="#8B95A7" stroke-width="3"/>')
    if pose == "sous_face":
        tube = ('<rect x="92" y="26" width="16" height="204" fill="#D2DAE2" stroke="#15181F"/>'
                '<polygon points="86,26 92,26 92,32" fill="#D98A00"/><polygon points="108,26 114,26 108,32" fill="#D98A00"/>'
                '<line x1="20" y1="24" x2="170" y2="24" stroke="#8B95A7" stroke-width="3"/>')
    elif pose == "paroi":
        tube = ('<rect x="26" y="140" width="150" height="16" fill="#D2DAE2" stroke="#15181F"/>'
                '<polygon points="26,134 26,140 32,140" fill="#D98A00"/><polygon points="26,162 26,156 32,156" fill="#D98A00"/>'
                '<line x1="22" y1="40" x2="22" y2="270" stroke="#8B95A7" stroke-width="3"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" data-sd-encart="elevation" viewBox="0 0 190 290" role="img" aria-label="{C.esc(titre)}">'
            f'<text x="10" y="18" font-size="11" fill="#8B95A7" font-weight="650">{C.esc(titre)}</text>{tube}'
            + ("" if pose != "debout" else '<line x1="78" y1="62" x2="78" y2="266" stroke="#33415C" stroke-width=".8"/>')
            + (fl if pose == "debout" else "") + cote
            + '<text x="16" y="282" font-size="10" fill="#6E7480" font-weight="700">X →</text><text x="14" y="40" font-size="10" fill="#6E7480" font-weight="700">Z ↑</text>'
            + "</svg>")
