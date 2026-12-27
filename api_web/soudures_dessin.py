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
import re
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
# (lot DH, étape 5) les ENCARTS que la page pose sur le dessin, en px de l'écran : largeur, hauteur, distance au bord droit,
# distance au bord haut du dessin (négative : au bord bas) ; {au téléphone ?: …}. Copie NOMMÉE de css/modules/soudures.css
# (« data-sd-encart » ; au téléphone, le dessin commence sous les 50 px de la barre), liée par tests/test_dessins_ecran.py :
# la scène n'y pose aucune étiquette (« 15,6 % » passait sous « Élévation · debout », tablette debout).
ENCARTS = {"elevation": {False: (190, 290, 10, 10), True: (116, 176, 8, -8)}, "coupe": {False: (230, 150, 10, 10), True: (150, 100, 8, 2)}}
# la vue Efforts : les réglages en haut du dessin, la légende en bas (deux lignes au téléphone), px pris par elles {au téléphone ?} —
# au téléphone, l'élévation s'y pose au-dessus de la légende (même feuille de style)
RESERVES = {False: (56, 34), True: (64, 58)}
BARRE = 50                       # px : la barre du téléphone posée sur le haut de la toile (le dessin commence dessous)
HALO = 3.0                       # px : le liseré blanc d'un texte écrit SUR le dessin (une ligne d'action, un bord y passent)
BORD_ENCART = 6.0                # px : entre un texte d'un encart et son bord, ou le texte voisin, au moins


def _n(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


_INDICE_SVG = re.compile(r"(?<![A-Za-zÀ-ÿ])([A-Za-zσητγαμβ])_([A-Za-z0-9]+(?:,[A-Za-z0-9]+)*)")


def indices_texte(corps: str, fs: float, suite: str = "") -> str:
    """Le corps d'un <text> (déjà échappé) dont les symboles écrits « h_p », « V_y » prennent leur indice : la lettre, son indice dans un
    <tspan> plus petit et descendu, puis ce qui suit remonté — le décalage est en unités du dessin (``fs`` : la taille du texte). L'écrivain
    des indices de TOUS les dessins de l'écran (``soudures.indices_svg`` y passe). ``suite`` : les attributs du <tspan> qui suit le dernier
    indice — l'écho de la frappe n'y récrit que le nombre, le nom garde son indice."""
    dy, petit = round(0.3 * fs, 2), round(0.72 * fs, 2)
    morceaux, pos, decale = [], 0, False
    for mi in _INDICE_SVG.finditer(corps):
        avant = corps[pos:mi.start()] + mi.group(1)
        morceaux.append(f'<tspan dy="{-dy}">{avant}</tspan>' if decale else avant)
        morceaux.append(f'<tspan dy="{dy}" font-size="{petit}">{mi.group(2)}</tspan>')
        decale, pos = True, mi.end()
    reste = corps[pos:]
    if decale and (reste or suite):
        morceaux.append(f'<tspan dy="{-dy}"{" " + suite if suite else ""}>{reste}</tspan>')
    else:
        morceaux.append(reste)
    return "".join(morceaux)


_NOM_EFFORT = re.compile(r"(?:^|(?<=· ))([FMV])([xyz])(?= )")


def _texte_effort(texte: str, fs: float, echo: Optional[Tuple[str, str]] = None) -> Tuple[str, str]:
    """(le corps, les attributs du <text>) du texte d'une charge : le NOM d'un effort avec son indice — « V_y −250 kN », comme la phrase et
    l'éditeur l'écrivent (réunion de l'étape 5 : le dessin disait « Vy », la phrase « V_y » ; tests/test_ecritures_ecran.py). Seul un nom en
    tête, ou après « · », prend l'indice : un nombre, une unité, le nom TAPÉ d'un plat sont écrits tels quels.

    ``echo`` : (le champ que la frappe fait suivre, le modèle « Vy {} kN » du texte entier). La marque de l'écho va sur ce qui SUIT le nom —
    le script n'y récrit que le nombre (js/soudures.js) — ; sur le texte entier quand il n'a pas d'indice."""
    marque = (lambda modele: f'data-sd-echo="{echo[0]}" data-sd-modele="{C.esc(modele)}"') if echo else (lambda modele: "")
    noms = list(_NOM_EFFORT.finditer(texte))
    if not noms:
        return C.esc(texte), marque(echo[1] if echo else "")
    corps = C.esc(_NOM_EFFORT.sub(r"\1_\2", texte))
    tete = texte[:noms[-1].end()]
    if echo and len(noms) == 1 and echo[1].startswith(tete):
        return indices_texte(corps, fs, marque(echo[1][len(tete):])), ""
    return indices_texte(corps, fs), marque(echo[1] if echo else "")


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

    def texte(self, p, t: str, px: float, a: str = "", ancre: str = "middle", halo: bool = False) -> str:
        if self.m < 0 and ancre in ("start", "end"):
            ancre = "end" if ancre == "start" else "start"
        if halo:
            a = f'{a} paint-order="stroke" stroke="#fff" stroke-opacity=".85" stroke-width="{_n(HALO * self.k)}" stroke-linejoin="round"'.strip()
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
        m["b"] += 52 if tel else 30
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
    H2 = H - (BARRE if tel else 0)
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
    # ce que l'écran pose et trace sur le dessin : l'encart, les flèches des flux — une étiquette les évite comme un cordon (lot
    # DH, étape 5, reliquat 66 (d) : au téléphone, une flèche traversait « Mz,G +11,885 kN·m »)
    haut, bas = RESERVES[tel] if eff else (0, 0)
    reserves = _encarts_mm(sc, cad, tel, bas) + (SC.obstacles_flux(sc, k, -1.0 if v["piece"] == "plat" else 1.0) if eff else [])
    labs = SC.etiquettes(sc, vue, k, [cad["x1"], cad["y1"], cad["x2"], cad["y2"]], textes, reserve_haut=haut, reserve_bas=bas, reserves=reserves)
    par = {lab["cle"]: lab for lab in labs}
    out: List[str] = []
    s = sc["sorte"]
    libre = dict(cad, y1=cad["y1"] + bas * k, y2=cad["y2"] - haut * k)      # (le dessin moins les réglages et la légende posés dessus)
    _pieces(out, pe, sc, cad, eff, par, libre, reserves)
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
        out.append(_marque_g(pe, sc, eff, par.get("g")))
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
        svg += encart_elevation(enc["elevation"], sc, eff, tel)
    if "coupe" in enc:
        svg += encart_coupe(enc["coupe"], tel)
    return svg


def _encarts_mm(sc: Dict, cad: Dict, tel: bool, bas: float = 0.0) -> List[Tuple[float, float, float, float]]:
    """La place des encarts posés sur le dessin (``ENCARTS``), en mm de la scène : 4 px de jeu autour ; ``bas`` : la hauteur prise par
    la légende au bas de la vue, sur laquelle un encart du bas se pose."""
    out = []
    for cle in sc["encarts"]:
        if cle not in ENCARTS:
            continue
        w, h, droite, haut = ENCARTS[cle][tel]
        x1, x2 = cad["W"] - droite - w - 4, cad["W"] - droite + 4
        y1, y2 = (haut - 4, haut + h + 4) if haut >= 0 else (cad["H"] + haut - bas - h - 4, cad["H"] + haut - bas + 4)
        gx = (cad["x2"] - x2 / cad["s"], cad["x2"] - x1 / cad["s"]) if cad.get("miroir") else (cad["x1"] + x1 / cad["s"], cad["x1"] + x2 / cad["s"])
        out.append((gx[0], cad["y2"] - y2 / cad["s"], gx[1], cad["y2"] - y1 / cad["s"]))
    return out


# ------------------------------------------------------------------ les pièces
def _nom_au_coin(pe: "Peintre", nom: str, x1: float, y1: float, x2: float, y2: float, par: Optional[Dict], occupe: Sequence = ()) -> str:
    """Le nom d'une pièce de fond (« âme », « platine », « paroi ») dans un coin de sa partie LIBRE (x1, y1, x2, y2) : en haut à
    gauche, sinon en bas à gauche, à droite, sinon rien — jamais sous une étiquette placée par la scène (07/12/2026 :
    « platine » passait sous le taux d'un arc au téléphone, vu par le harnais qui compte désormais tous les textes), ni sous ce
    que la page pose sur le dessin (étape 5 : les réglages de la vue Efforts le couvraient en entier)."""
    k = pe.k
    w, h = SC.largeur_texte(nom, 11.5) * k, SC.hauteur_texte(11.5) * k
    pris = [(q["x"] - q["w"] / 2, q["y"] - q["h"] / 2, q["x"] + q["w"] / 2, q["y"] + q["h"] / 2) for q in (par or {}).values() if q.get("w")]
    for xa, y in ((x1 + 10 * k, y2 - 14 * k), (x1 + 10 * k, y1 + 14 * k), (x2 - 10 * k - w, y2 - 14 * k), (x2 - 10 * k - w, y1 + 14 * k)):
        if x2 - x1 < w + 20 * k or y2 - y1 < h + 10 * k:
            break
        if all(xa >= b[2] or xa + w <= b[0] or y - h / 2 >= b[3] or y + h / 2 <= b[1] for b in pris + list(occupe)):
            return pe.texte((xa if pe.m > 0 else xa + w, y), C.esc(nom), 11.5, 'fill="#8B95A7" font-weight="600"', "start" if pe.m > 0 else "end")
    return ""


def _pieces(out: List[str], pe: Peintre, sc: Dict, cad: Dict, eff: bool, par: Optional[Dict] = None, libre: Optional[Dict] = None,
            reserves: Sequence = ()) -> None:
    k = pe.k
    libre = libre or cad
    occupe = list(reserves) + SC.obstacles_cordons(sc, k)
    vu = lambda x1, y1, x2, y2: (max(x1, libre["x1"]), max(y1, libre["y1"]), min(x2, libre["x2"]), min(y2, libre["y2"]))  # noqa: E731
    for pc in sc["pieces"]:
        if pc["sorte"] == "fond":
            plat = next((x for x in sc["pieces"] if x["cle"] == "plat"), None)
            if not plat or not plat["points"]:
                continue
            bx = SC.boite(plat["points"])
            x1, x2 = max(bx[0] - 60 * k, cad["x1"] + 4 * k), min(bx[2] + 70 * k, cad["x2"] - 4 * k)
            y1, y2 = max(bx[1] - 70 * k, cad["y1"] + 4 * k), min(bx[3] + 70 * k, cad["y2"] - 4 * k)
            out.append(f'<rect x="{_n(min(pe.X(x1), pe.X(x2)))}" y="{_n(-y2)}" width="{_n(x2 - x1)}" height="{_n(y2 - y1)}" rx="{_n(10 * k)}" fill="#E9EEF2"/>')
            out.append(_nom_au_coin(pe, pc["nom"], *vu(x1, y1, x2, y2), par, occupe))
        elif pc["sorte"] == "carre":
            # (la platine, la paroi : plus grande que le cadre quand le dessin serre le tube — on en dessine la partie vue,
            #  et son nom dans le coin VISIBLE, pas hors de la toile)
            x1, y1, x2, y2 = pc["boite"]
            x1, x2 = max(x1, cad["x1"] + 4 * k), min(x2, cad["x2"] - 4 * k)
            y1, y2 = max(y1, cad["y1"] + 4 * k), min(y2, cad["y2"] - 4 * k)
            out.append(f'<rect x="{_n(min(pe.X(x1), pe.X(x2)))}" y="{_n(-y2)}" width="{_n(x2 - x1)}" height="{_n(y2 - y1)}" rx="{_n(4 * k)}" fill="#E9EEF2"/>')
            out.append(_nom_au_coin(pe, pc["nom"], *vu(x1, y1, x2, y2), par, occupe))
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
        g = c["geo"]
        arete = next((b for b in sc["bords"] if b["id"] == c["id"]), None)
        corps = ""
        if arete and arete.get("arete"):
            corps += pe.ligne(arete["arete"]["p1"], arete["arete"]["p2"], f'stroke="{GRIS}" stroke-width="1.3" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"')
        pts = SC.bande_cordon(c, g, 5.0 * k)
        corps += (pe.poly(pts, f'fill="none" stroke="transparent" stroke-width="{_n(26 * k)}" stroke-linejoin="round"')
                  + pe.poly(pts, f'fill="{"#F7E7C4" if eff else ORANGE_C}" stroke="#D9B36B" stroke-width=".6" vector-effect="non-scaling-stroke"'))
        for e_ in c["efficaces"]:
            corps += pe.poly(SC.bande_cordon(c, e_, 5.0 * k), f'fill="{"#EDB65A" if eff else ORANGE}" stroke="{"#D9A04A" if eff else ORANGE_F}" stroke-width=".8" '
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


def _marque_g(pe: Peintre, sc: Dict, eff: bool, lab: Optional[Dict]) -> str:
    k, G = pe.k, sc["G"]
    r = 8 * k
    st = f'stroke="{ENCRE}" stroke-width="1.3" vector-effect="non-scaling-stroke"'
    if eff and lab:
        t = pe.etiquette(lab, fond="#F3F0FA", bord="#C9BEE6", encre=VIOLET)
    else:
        q = SC.place_nom_g(sc, k)
        t = pe.texte((q["x"], q["y"]), "G", 12, f'fill="{VIOLET}" font-weight="700"', halo=True)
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

    def ecrit(cle, encre=ROUGE, gras="700", echo=None):
        lab = par.get(cle)
        if lab:
            corps, attrs = _texte_effort(lab["texte"], lab["corps"] * pe.k, echo)
            h.append(pe.texte((lab["x"], lab["y"]), corps, lab["corps"], f'fill="{encre}" font-weight="{gras}" {attrs}'.rstrip(), halo=True))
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
            ecrit(f"charge:{cle}", echo=(m, txt[cle].replace(SP.nbs(comps[cle]["valeur"]), "{}", 1)) if m else None)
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
        texte = (pe.texte((lab["x"], lab["y"]), _texte_effort(lab["texte"], lab["corps"] * pe.k)[0], lab["corps"], f'fill="{ROUGE}" font-weight="700"') if lab else "")
        out.append(f'<g data-sd-charge data-sd-mot="charge" data-sd-mots="charge" data-sd-nom="charge" role="button" tabindex="0" aria-label="La charge">'
                   f'{pe.cercle((0, 0), 18, "fill=" + chr(34) + "transparent" + chr(34))}{sym}{texte}</g>')
        return
    d = (F[0] / nF, F[1] / nF)
    lg = 2 * SC.DEMI_FLECHE
    a, b = (-d[0] * lg / 2 * k, -d[1] * lg / 2 * k), (d[0] * lg / 2 * k, d[1] * lg / 2 * k)
    texte = ""
    if lab:
        lignes = lab.get("lignes") or [lab["texte"]]
        for i, t in enumerate(lignes):
            y = lab["y"] + (SC.INTERLIGNE * lab["corps"] * k) * ((len(lignes) - 1) / 2 - i)
            corps, attrs = _texte_effort(t, lab["corps"] * pe.k, ("Fx", "Fx {} kN") if i == 0 else None)
            texte += pe.texte((lab["x"], y), corps, lab["corps"], f'fill="{ROUGE}" font-weight="700" {attrs}'.rstrip(), halo=True)
    out.append(f'<g data-sd-charge data-sd-mot="charge" data-sd-mots="charge" data-sd-nom="charge" role="button" tabindex="0" aria-label="La charge">'
               f'{pe.ligne(a, b, f"stroke={chr(34)}transparent{chr(34)} stroke-width={chr(34)}{_n(26 * k)}{chr(34)}")}'
               + pe.fleche(a, b, ROUGE, 11, epais=2.4, tirets="7 4") + texte + "</g>")


def fleches_charge(sc: Dict, k: float) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Les flèches que ``_charge`` trace dans le plan (Vx, Vy), du point R à leur pointe : [(R, pointe)] en mm."""
    ch = sc.get("charge")
    if not ch or ch["vide"] or sc["sorte"] not in ("plat", "libre", "gabarit"):
        return []
    R, lg = ch["R"], SC.LONGUEUR_CHARGE * k
    v = {c["cle"]: (1 if c["valeur"] > 0 else -1) for c in ch["composantes"]}
    return ([(tuple(R), (R[0] + v["Vx"] * lg, R[1]))] if "Vx" in v else []) + ([(tuple(R), (R[0], R[1] + v["Vy"] * lg))] if "Vy" in v else [])


def _axes(out: List[str], pe: Peintre, sc: Dict, cad: Dict, k: float) -> None:
    """Le repère (x →, y ↑, z ⊙). Le nom d'un axe est au bout de sa flèche — ou à côté, à 12 px, quand la flèche d'un effort
    passe sur cette place.
    (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ : le repère d'une pièce plane est AU POINT DE CHARGE ; la flèche
    rouge d'un effort V_x positif court le long de l'axe x et passait sur son nom, gris sur rouge, illisible — aux trois
    formats, déjà en ligne.)"""
    n = sc["noms_axes"]
    if sc["sorte"] in ("tube", "profil"):
        o = (cad["x1"] + 40 * k, cad["y1"] + 46 * k)
    else:
        o = (0.0, 0.0) if sc["sorte"] in ("plat", "libre") else (cad["x1"] + 40 * k, cad["y1"] + 46 * k)
    L = 30 * k
    fl = fleches_charge(sc, k)

    def libre(p) -> bool:
        return not any(min(a[0], b[0]) - 8 * k <= p[0] <= max(a[0], b[0]) + 8 * k and min(a[1], b[1]) - 8 * k <= p[1] <= max(a[1], b[1]) + 8 * k
                       for a, b in fl)
    px = next((p for p in ((o[0] + L + 8 * k, o[1]), (o[0] + L + 8 * k, o[1] + 12 * k)) if libre(p)), (o[0] + L + 8 * k, o[1]))
    py = next((p for p in ((o[0], o[1] + L + 9 * k), (o[0] + 12 * k, o[1] + L + 9 * k)) if libre(p)), (o[0], o[1] + L + 9 * k))
    out.append(f'<g aria-hidden="true">{pe.fleche(o, (o[0] + L, o[1]), "#8B95A7", 8, epais=1.2)}{pe.fleche(o, (o[0], o[1] + L), "#8B95A7", 8, epais=1.2)}'
               f'{pe.texte(px, n[0], 11.5, "fill=" + chr(34) + "#6E7480" + chr(34) + " font-weight=" + chr(34) + "700" + chr(34))}'
               f'{pe.texte(py, n[1], 11.5, "fill=" + chr(34) + "#6E7480" + chr(34) + " font-weight=" + chr(34) + "700" + chr(34))}'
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
    hp = sc.get("hors_plan")
    if hp and hp.get("axe_neutre"):                                # (son trait avant les étiquettes : il passait sur « Mz,G » et sur le bras)
        out.append(pe.ligne(*hp["axe_neutre"], 'stroke="#5B4A8A" stroke-width="1.2" stroke-dasharray="10 4 2 4" vector-effect="non-scaling-stroke"'))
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
                   f'{pe.texte((lm["x"], lm["y"]), C.esc(lm["texte"]), lm["corps"], f"fill={chr(34)}{ROUGE}{chr(34)} font-weight={chr(34)}750{chr(34)}", halo=True)}</g>')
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
    if hp and hp.get("axe_neutre"):
        lab = par.get("axe:neutre")                    # (placé par la scène, comme les noms des faces)
        if lab:
            out.append(pe.texte((lab["x"], lab["y"]), C.esc(lab["texte"]), 11.5, 'fill="#5B4A8A" font-weight="650"', halo=True))
        # les noms des faces : placés par la scène (``scene.etiquettes``, dans la toile, sans recouvrir une autre étiquette)
        for cle, col in (("face:tendue", ROUGE), ("face:comprimee", TEAL)):
            lab = par.get(cle)
            if lab:
                out.append(pe.texte((lab["x"], lab["y"]), C.esc(lab["texte"]), lab["corps"], f'fill="{col}" font-weight="700"', halo=True))


# ------------------------------------------------------------------ les encarts
# le mot du bas de la coupe : dans la colonne de GAUCHE (x de 10 à 10 + LARGEUR_BAS_COUPE, à gauche du plat arrière), coupé
# aux espaces, ses lignes remontant depuis le bas — sur une ligne, « efforts de chaque plat » ou « N = +5 kN : partage ✕ »
# passaient sous le point de charge (le cercle rouge, x 111 à 119), vu sur les captures de P5 (04/12/2026)
CORPS_COUPE = 10.5
LARGEUR_BAS_COUPE = 84.0


def lignes_bas_coupe(texte: str, largeur: Optional[float] = None, corps: float = CORPS_COUPE) -> List[str]:
    """Le texte du bas de la coupe en lignes qui tiennent dans ``largeur`` (LARGEUR_BAS_COUPE au PC ; la largeur estimée de la
    scène, sans le fond d'étiquette) ; un mot plus long que la colonne reste seul sur sa ligne."""
    largeur = LARGEUR_BAS_COUPE if largeur is None else largeur
    out: List[str] = []
    for m in texte.split():
        if out and SC.largeur_texte(f"{out[-1]} {m}", corps) - 12.0 <= largeur:
            out[-1] = f"{out[-1]} {m}"
        else:
            out.append(m)
    return out


def _encart(cle: str, titre: str, tel: bool, corps: str) -> str:
    """Le cadre d'un encart : sa boîte de vue a la taille qu'il prend à l'écran (``ENCARTS``) — ses textes sont en px, 10 au
    moins à tous les formats (lot DH, étape 5 : la même image réduite au téléphone les écrivait à 6 ou 7 px)."""
    w, h = ENCARTS[cle][tel][:2]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" data-sd-encart="{cle}" viewBox="0 0 {w} {h}" role="img" aria-label="{C.esc(titre)}">{corps}</svg>')


def encart_coupe(d: Dict, tel: bool = False) -> str:
    """La coupe des deux plats, vue de dessus : l'âme, les deux plats, le point de charge, « ½ chacun » ou le refus."""
    fs = 10.0 if tel else CORPS_COUPE
    t = lambda x, y, s, a="": f'<text x="{x}" y="{y}" font-size="{_n(fs)}" {a}>{s}</text>'  # noqa: E731
    refus = d.get("refus_court")
    texte, coul = ((f"{refus} : partage ✕", "#DC2626") if refus else
                   ("½ chacun" if d.get("mode") == "symetrie" else "efforts de chaque plat", ROUGE))
    # au téléphone (150 × 100 px) la coupe se range à droite, le texte à gauche ; ailleurs, elle est au milieu
    xa, h1, h2, x0, col, pas = (106, 22, 78, 8, 84.0, 11.5) if tel else (115, 30, 130, 10, None, 12.5)
    bas_y = 95 if tel else 145
    lignes = lignes_bas_coupe(texte, col, fs)
    bas = "".join(t(x0, round(bas_y - pas * (len(lignes) - 1 - i), 1), C.esc(s), f'fill="{coul}" font-weight="700"') for i, s in enumerate(lignes))
    e, p = (4, 6) if tel else (7, 10)                             # la demi-âme, l'épaisseur d'un plat
    r = lambda x, y1, y2, w, c: f'<rect x="{x}" y="{y1}" width="{w}" height="{y2 - y1}" fill="{c}"/>'  # noqa: E731
    yp1, yp2, ym = (h1 + 6, h2 - 6, (h1 + h2) / 2 + 3) if tel else (40, 120, 84)
    return _encart("coupe", "Coupe des deux plats", tel,
                   t(x0, 13 if tel else 16, "Coupe · vue de dessus", 'fill="#8B95A7" font-weight="650"')
                   + r(xa - e, h1, h2, 2 * e, "#C3CED7") + r(xa - e - 2 - p, yp1, yp2, p, "#B7BFCB") + r(xa + e + 2, yp1, yp2, p, "#B7BFCB")
                   + (t(xa - e - p - 7, _n(ym), "arrière", 'fill="#4A5568" text-anchor="end"') if tel else t(48, 84, "arrière", 'fill="#4A5568"'))
                   + (t(xa + e + p + 6, _n(ym), "avant", 'fill="#4A5568"') if tel else t(140, 84, "avant", 'fill="#4A5568"'))
                   + f'<circle cx="{xa}" cy="{88 if tel else 137}" r="4" fill="#fff" stroke="{ROUGE}" stroke-width="1.6"/>' + bas)


def encart_elevation(d: Dict, sc: Dict, eff: bool, tel: bool = False) -> str:
    """L'élévation du montant : la pose, la hauteur cotée (elle se touche : le mot position), la charge globale."""
    F = d.get("F") or [0.0, 0.0, 0.0]
    fx = F[0] or F[1]
    nom = "Fx" if F[0] else "Fy"
    pose = d.get("pose", "debout")
    titre = {"debout": "Élévation · debout", "paroi": "Élévation · contre paroi", "sous_face": "Élévation · sous la platine"}.get(pose, "Élévation")
    zt = SP.nb(d.get("z", 0))
    # la même figure, deux compositions : 190 × 290 px, et 116 × 176 px au téléphone (mêmes textes, à 10 px au moins)
    W, H = ENCARTS["elevation"][tel][:2]
    fs, fz = (10.0, 10.5) if tel else (11.0, 11.5)
    t = lambda x, y, s, a: f'<text x="{_n(x)}" y="{_n(y)}" font-size="{_n(fs)}" font-weight="{a[1]}" fill="{a[0]}"{a[2] if len(a) > 2 else ""}>{C.esc(s)}</text>'  # noqa: E731
    lignes = titre.split(" · ") if tel else [titre]
    out = [t(8 if tel else 10, (13 if tel else 18) + 12 * i, li, ("#8B95A7", 650)) for i, li in enumerate(lignes)]
    xm, ep, ht, hb, xs1, xs2 = (61.0, 5.0, 46.0, 156.0, 12.0, 106.0) if tel else (100.0, 8.0, 62.0, 266.0, 20.0, 170.0)      # l'axe, la demi-largeur du tube, ses bouts, le sol
    c = 4.0 if tel else 6.0                                       # le cordon
    poly = lambda pts, col: f'<polygon points="{" ".join(f"{_n(x)},{_n(y)}" for x, y in pts)}" fill="{col}"/>'  # noqa: E731
    trait = lambda x1, y1, x2, y2, col, w: f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" stroke="{col}" stroke-width="{w}"/>'  # noqa: E731
    tube = lambda x, y, w, h: f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" fill="#D2DAE2" stroke="#15181F"/>'  # noqa: E731
    xz, yz = (34.0, 101.0) if tel else (57.0, 141.0)              # la cote de la hauteur : à gauche du montant
    z_dessous = False                                             # « Z ↑ » passe-t-il sous la flèche de l'effort (téléphone)
    if pose == "paroi":                                           # un montant couché, contre une paroi : sa cote dessous
        xp, ya = (16.0, 92.0) if tel else (22.0, 148.0)
        x2 = W - 14.0
        out.append(tube(xp + 4, ya - ep, x2 - xp - 4, 2 * ep) + poly([(xp + 4, ya - ep - c), (xp + 4, ya - ep), (xp + 4 + c, ya - ep)], "#D98A00")
                   + poly([(xp + 4, ya + ep + c), (xp + 4, ya + ep), (xp + 4 + c, ya + ep)], "#D98A00") + trait(xp, ht, xp, hb + 2, "#8B95A7", 3))
        yc = ya + ep + 22
        out.append(trait(xp + 4, yc, x2, yc, "#33415C", ".8"))
        xz, yz = (xp + 4 + x2) / 2, yc
    elif pose == "sous_face":
        y0 = 48.0 if tel else 26.0
        out.append(tube(xm - ep, y0, 2 * ep, hb - ht) + poly([(xm - ep - c, y0), (xm - ep, y0), (xm - ep, y0 + c)], "#D98A00")
                   + poly([(xm + ep + c, y0), (xm + ep, y0), (xm + ep, y0 + c)], "#D98A00") + trait(xs1, y0 - 2, xs2, y0 - 2, "#8B95A7", 3))
        yz = y0 + (hb - ht) / 2
    else:
        out.append(tube(xm - ep, ht, 2 * ep, hb - ht) + poly([(xm - ep - c, hb), (xm - ep, hb), (xm - ep, hb - c)], "#D98A00")
                   + poly([(xm + ep + c, hb), (xm + ep, hb), (xm + ep, hb - c)], "#D98A00") + trait(xs1, hb + 2, xs2, hb + 2, "#8B95A7", 3))
        xc = 46.0 if tel else 78.0
        out.append(trait(xc, ht, xc, hb, "#33415C", ".8"))
        if fx:
            xf = xm + (34.0 if tel else 50.0)
            a, b = (xm, xf) if fx > 0 else (xf, xm)
            s_ = 1.0 if fx > 0 else -1.0
            effort = f"{nom} {SP.nbs(fx / 1e3)} kN"
            # (l'effort avec son indice, « F_x +1 kN », comme le dessin que cet encart accompagne et la phrase : ``_texte_effort``)
            # (27/12/2026, réunion de l'étape 5 — le harnais a TROUVÉ, avec la police de secours : « F_x +125,375 kN », écrit depuis
            #  x = 104 quelle que soit sa longueur, sortait de l'encart de 8 px au PC ; au téléphone, ancré à droite, il venait toucher
            #  « Z ↑ ». À sa largeur PRUDENTE : il finit au bord de l'encart quand il n'y tient pas, et « Z ↑ » lui laisse sa ligne.)
            large_effort = C.largeur_ecran(effort, fs, True)
            xe, ye, ancre = (W - 5, ht - 8, ' text-anchor="end"') if tel or 104 + large_effort > W - BORD_ENCART else (104, 50, "")
            if not tel and ancre:
                xe, ye = W - BORD_ENCART, 50
            z_dessous = tel and W - 5 - large_effort < 8 + C.largeur_ecran("Z ↑", fs, True) + BORD_ENCART
            out.append(trait(a, ht, b - 6 * s_, ht, ROUGE, "2.2") + poly([(b, ht), (b - 9 * s_, ht - 4.5), (b - 9 * s_, ht + 4.5)], ROUGE)
                       + f'<text x="{_n(xe)}" y="{_n(ye)}" font-size="{_n(fs)}" font-weight="700" fill="{ROUGE}"{ancre}>{_texte_effort(effort, fs)[0]}</text>')
    wz, hz = max(SC.largeur_texte(zt, fz), 38.0 if tel else 54.0), (18.0 if tel else 22.0)
    out.append(f'<g data-sd-cote="z" data-sd-mot="position" data-sd-champ="z" data-sd-mots="position" data-sd-nom="cote hauteur" role="button" tabindex="0" '
               f'aria-label="hauteur {C.esc(zt)} mm"><rect x="{_n(xz - 43)}" y="{_n(yz - 29)}" width="86" height="58" fill="transparent"/>'
               f'<rect x="{_n(xz - wz / 2)}" y="{_n(yz - hz / 2)}" width="{_n(wz)}" height="{_n(hz)}" rx="{_n(hz * 0.27)}" fill="#FFF7D6" stroke="#C9B95A"/>'
               f'<text x="{_n(xz)}" y="{_n(yz)}" font-size="{_n(fz)}" text-anchor="middle" dominant-baseline="central" fill="#6B5A00" font-weight="700" data-sd-echo="z">{C.esc(zt)}</text></g>')
    ya_ = 13 + 12 * len(lignes) + 2 if tel else 40                # les axes du chantier : Z sous le titre, X au bas
    if z_dessous:                                                 # (… ou sous la flèche de l'effort, quand celui-ci prend la ligne)
        ya_ = ht + 14
    out.append(t(8 if tel else 16, H - 5 if tel else 282, "X →", ("#6E7480", 700)) + t(8 if tel else 14, ya_, "Z ↑", ("#6E7480", 700)))
    return _encart("elevation", titre, tel, "".join(out))
