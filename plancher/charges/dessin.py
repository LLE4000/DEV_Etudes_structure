# -*- coding: utf-8 -*-
"""Dessins du module « Charges sur plancher » : le plan cliquable et
déplaçable, la coupe sous un pied, le bandeau de balayage. SVG en
MILLIMÈTRES (le composant ``svg_cliquable`` renvoie les glissements en
unités du dessin, entières : ici des mm).

Repère ÉCRAN et repère MOTEUR. Le moteur a toujours sa portée le long de
son axe x (appuis A et B en x = 0 et x = L). À l'écran, ``sens = 1`` montre
les appuis à gauche et à droite (écran = moteur), ``sens = 2`` les montre
en haut et en bas (écran = moteur transposé). Toutes les positions
stockées dans le cas sont dans le repère MOTEUR ; ce module convertit.

Grammaire des clés renvoyées par le composant (``valeurs`` / ``changes``) :
  ``L``                      portée (mm, cote cliquable)
  ``n_elements`` / ``largeur``   poignées ± de la largeur (hourdis) / cote (dalle)
  ``sens``                   poignée d'un bord libre (1 ↔ 2)
  ``engin:<ref>.sx`` ``.sy`` glissement d'un engin (mm écran)
  ``charge:<ref>.sx`` ``.sy`` glissement d'une charge seule
  ``rep:<ref>.sx`` ``.sy``   glissement d'un plateau (centre, mm écran)
  ``fil:<id>.sx`` ``.sy``    glissement d'une filière
  ``<obj>:<ref>.<champ>``    champs des fenêtres (angle, P, type, element, …)
"""
import math
from typing import Dict, List, Optional, Tuple

from rdm import placement as PL

from . import ecriture as EC
from . import symboles as SY

NOIR, GRIS, LIGNE, BLEU, ROUGE, ROUGE_F, ORANGE, ORANGE_F = (
    "#111827", "#6b7280", "#d1d5db", "#2563eb", "#b91c1c", "#fee2e2", "#c2410c", "#ffedd5")
VIOLET = "#7c3aed"
NS = 'vector-effect="non-scaling-stroke"'
FS, FS_S, FS_L = 230, 200, 260            # tailles de texte en unités du dessin (mm), pour un plan de référence
#   → ≈ 13 px dans une colonne de 650 px (PC), 9 px à 450 px (tablette) et à la largeur minimale (téléphone)
LARGEUR_REF = 11400                        # largeur SVG (mm) du plan de référence : au-delà, textes et étiquettes grossissent (k)
OX, OY = 1500, 800                         # origine du plancher dans le SVG
MARGE_D, MARGE_B = 2700, 1000             # marge basse : échelle graphique, puis la légende des appuis sur une 2e ligne
STYLE = ("<style>.ed{cursor:pointer}.ed.sel>rect,.ed.sel>g>rect:first-child{stroke:#2563eb !important;stroke-width:2.2px !important}"
         ".ed.drag{opacity:.75}text{font-family:Inter,system-ui,sans-serif}</style>")
DEFS = f'''<defs>
<pattern id="chp_hc" width="60" height="60" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="60" stroke="#9ca3af" stroke-width="0.8" {NS}/></pattern>
<pattern id="chp_hs" width="70" height="70" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="70" stroke="{VIOLET}" stroke-width="0.8" {NS}/></pattern>
<marker id="chp_tk" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 5 1 L 5 9" stroke="#374151" stroke-width="1.4"/></marker>
</defs>'''


def _fmt(x, nd=2):
    """Un nombre du plan : ``ecriture.resultat`` (milliers à l'espace fine, signe « − » — lot DH, étape 4, reliquats 16 et 38)."""
    return EC.resultat(x, nd)


class Vue:
    """Conversions moteur (m) ↔ écran (mm) selon le sens d'affichage."""

    def __init__(self, L: float, B: float, sens: int):
        self.L, self.B, self.sens = L, B, 1 if sens != 2 else 2
        self.W, self.H = (L * 1e3, B * 1e3) if self.sens == 1 else (B * 1e3, L * 1e3)

    def s(self, x: float, y: float) -> Tuple[float, float]:
        """Moteur (m) → écran (mm, absolu dans le SVG)."""
        if self.sens == 1:
            return OX + x * 1e3, OY + y * 1e3
        return OX + y * 1e3, OY + x * 1e3

    def m(self, sx: float, sy: float) -> Tuple[float, float]:
        """Écran (mm absolu) → moteur (m)."""
        if self.sens == 1:
            return (sx - OX) / 1e3, (sy - OY) / 1e3
        return (sy - OY) / 1e3, (sx - OX) / 1e3

    def dims(self, a: float, b: float) -> Tuple[float, float]:
        """Dimensions moteur (a le long de la portée, b en travers ; m) → écran (mm)."""
        return (a * 1e3, b * 1e3) if self.sens == 1 else (b * 1e3, a * 1e3)

    def bande(self, y0: float, y1: float) -> Tuple[float, float, float, float]:
        """Rectangle écran (x, y, w, h) d'une bande moteur [y0, y1]."""
        if self.sens == 1:
            return OX, OY + y0 * 1e3, self.W, (y1 - y0) * 1e3
        return OX + y0 * 1e3, OY, (y1 - y0) * 1e3, self.H

    @property
    def largeur_svg(self):
        return OX + self.W + MARGE_D

    @property
    def hauteur_svg(self):
        return OY + self.H + MARGE_B + (900 if self.sens == 2 else 0)


def facteur(ctx: Dict, v: "Vue") -> float:
    """Ce dont les textes du plan grossissent : un grand plan, ou la taille demandée (``ctx["texte"]``)."""
    return max(1.0, v.largeur_svg / LARGEUR_REF, ctx.get("texte", 0.0) / FS_S)


def _rangs(places: List[Optional[Tuple[float, float]]], jeu: float) -> List[int]:
    """Le rang de chaque texte (centre, largeur) d'une file de gauche à droite : le premier où il laisse ``jeu`` à son voisin.
    None : pas de texte, rang 0."""
    droites, rangs = [], []
    for p in places:
        if p is None:
            rangs.append(0)
            continue
        c, w = p
        r = next((i for i, d in enumerate(droites) if c - w / 2 >= d + jeu), len(droites))
        droites[r:r + 1] = [c + w / 2]
        rangs.append(r)
    return rangs


def rangees_taux(ctx: Dict, v: "Vue", k: float) -> Tuple[List[float], float]:
    """En sens 2, les taux s'écrivent sous les bandes : la hauteur de chacun sous le plancher, et le bas de la dernière
    rangée. Un taux plus large que sa bande va une rangée plus bas que son voisin (« 325 % » et « flexion » de seize éléments se
    chevauchaient) ; la première est sous la lettre de l'appui B, à leur taille."""
    att, places, mots = ctx.get("seuils", (0.85, 1.0))[0], [], False
    for e in ctx["elements"]:
        t = e.get("taux")
        if v.sens == 1 or t is None or not ctx.get("options", {}).get("taux", True):
            places.append(None)
            continue
        w = PL.largeur_prudente(f"{t * 100:.0f} %", FS * k, t >= att) + (240 * k if t >= att else 0)
        if t >= att and e.get("gouverne"):
            w, mots = max(w, PL.largeur_prudente(e["gouverne"], FS_S * k)), True
        places.append(((e["y0"] + e["y1"]) / 2 * 1e3, w))
    rangs = _rangs(places, 60 * k)
    sous = (400 + 0.25 * FS_S) * k if mots else 160 * k
    haut, pas = max(420.0, 105 + 210 * k), sous + 220 * k
    return [haut + r * pas for r in rangs], haut + max(rangs, default=0) * pas + sous


def y_echelle(ctx: Dict, v: "Vue", k: float) -> float:
    """L'échelle graphique, sous le plancher — en sens 2, sous les taux et ce qui les gouverne, à leur taille."""
    return OY + v.H + (280 if v.sens == 1 else max(1000.0, rangees_taux(ctx, v, k)[1] + 120))


def y_appuis(ctx: Dict, v: "Vue", k: float) -> float:
    """La ligne « ● appui », sous les graduations de l'échelle graphique (la légende de l'écran se pose dessous)."""
    return y_echelle(ctx, v, k) + max(290.0, 110 + 0.8 * FS_S * k) + 330 * k


def _couleurs(taux: Optional[float], att: float, nok: float):
    if taux is None:
        return "white", GRIS, 400
    if taux > nok:
        return ROUGE_F, ROUGE, 700
    if taux >= att:
        return ORANGE_F, ORANGE, 700
    return "white", GRIS, 400


def _texte(x, y, t, fs=FS, fill=NOIR, anchor="start", w=400, extra=""):
    return f'<text x="{x:.0f}" y="{y:.0f}" font-size="{fs}" fill="{fill}" text-anchor="{anchor}" font-weight="{w}" {extra}>{t}</text>'


def _taille_etiquette(k, t) -> Tuple[float, float]:
    """(largeur, hauteur) de la case d'une étiquette courte."""
    return max(1400 * k, PL.largeur_prudente(t, FS_S * k, True) + 240 * k), 340 * k


def _etiquette(k, x, y, t, sel=False):
    """Étiquette courte (« P2 · 95 kN »), bleue si sélectionnée ; (x, y) = coin haut-gauche ;
    ``k`` = facteur d'échelle des textes du plan."""
    w, h = _taille_etiquette(k, t)
    if sel:
        return (f'<rect x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" rx="{45 * k:.0f}" fill="{BLEU}"/>'
                + _texte(x + 120 * k, y + 240 * k, t, FS_S * k, "white", w=600))
    return (f'<rect x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" rx="{45 * k:.0f}" fill="white" stroke="{LIGNE}" {NS}/>'
            + _texte(x + 120 * k, y + 240 * k, t, FS_S * k, NOIR))


AIR_HAUT = 0.85                 # × le corps : du pied de la cote du haut au bord de la feuille (les capitales montent à 0,73)


class _Etiquettes:
    """LES ÉTIQUETTES DU PLAN, rangées ENSEMBLE et peintes APRÈS toutes les formes (lot DH, étape 5, E2). Avant, chacune se
    posait à sa place sans connaître les autres, et la case blanche d'un appui couvrait le nom d'un engin, d'un mur ou d'une
    filière (« F1 · 4,0 kN/m », « E1 · Télescopique… », « HEB 140 »). Ici, chacune prend la première place LIBRE — la règle
    commune, ``rdm/placement.py`` — parmi celles que son objet préfère, puis la plus proche du plan ; un trait la relie à son
    objet quand elle s'en écarte. Ordre : les appuis (contre leur semelle), les charges, les filières, les engins."""
    PT = 0.02                    # pt imprimés d'un mm du plan : l'écart « l'un sur l'autre » de la règle ; un grand plan s'imprime plus
    #                              petit, ses textes grossis d'autant (``k``) : 6,1 pt pour 200·k mm

    def __init__(self, k: float, largeur: float, hauteur: float, monte: float = 0.0):
        self.P = PL.Placeur(PL.largeur_prudente, min(self.PT, 0.03 / k))
        self.k, self.vue = k, PL.Boite(60, 60 - monte, largeur - 60, hauteur - 60)
        self.svg: List[str] = []
        self.liens: List[str] = []             # les traits de renvoi, peints AVANT les étiquettes
        self.refus: List[str] = []
        self.renvois: List[Tuple[str, str]] = []            # les textes sans place près de leur objet : en légende, sous le plan

    def forme(self, x0, y0, x1, y1):
        """Une forme qu'aucune étiquette ne couvre (une semelle, un plateau, un appui)."""
        self.P.occuper(PL.Boite(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))

    def fixe(self, x, y, t, fs, anchor="start", gras=False):
        """Un texte posé à une place fixe, hors du plancher (une bande, un taux, une cote)."""
        self.P.occuper(PL.boite(x, y, t, fs, anchor, PL.largeur_prudente, gras), fs, t)

    def _place(self, fs, w, h, places, rayon):
        """Le coin (x, y) de la case ``w`` × ``h`` : la première place libre de ``places``, puis la plus proche de la première,
        à ``rayon`` hauteurs de case au plus ; None s'il n'y en a aucune."""
        v = self.vue

        def libre(x, y):
            return (x >= v.x0 and y >= v.y0 and x + w <= v.x1 and y + h <= v.y1 and self.P.libre(PL.Boite(x, y, x + w, y + h), fs))
        for x, y in places:
            if libre(x, y):
                return x, y
        x0, y0 = places[0]
        p = 0.35 * h
        n = int(rayon * h / p)
        for _d, i, j in sorted((math.hypot(i, j), i, j) for i in range(-n, n + 1) for j in range(-n, n + 1) if math.hypot(i, j) <= n):
            if libre(x0 + i * p, y0 + j * p):
                return x0 + i * p, y0 + j * p
        return None

    def _poser(self, t, fs, w, h, places, objet, contenu, rayon=14.0) -> bool:
        """Pose la case à sa place : elle est prise, et reliée à son ``objet`` (sa boîte) si elle s'en écarte."""
        lieu = self._place(fs, w, h, places, rayon)
        if lieu is None:
            return False
        x, y = lieu
        b = PL.Boite(x, y, x + w, y + h)
        self.P.occuper(b, fs, t)
        ecart = math.hypot(max(0.0, objet[0] - b.x1, b.x0 - objet[2]), max(0.0, objet[1] - b.y1, b.y0 - objet[3]))
        if ecart > 1.6 * h:                    # (du bord de l'objet le plus proche au bord de l'étiquette)
            cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
            ox, oy = min(max(cx, objet[0]), objet[2]), min(max(cy, objet[1]), objet[3])
            self.liens.append(f'<line x1="{ox:.0f}" y1="{oy:.0f}" x2="{min(max(ox, b.x0), b.x1):.0f}" y2="{min(max(oy, b.y0), b.y1):.0f}" stroke="{GRIS}" stroke-width="0.8" {NS}/>')
        self.svg.append(contenu(x, y))
        return True

    def case(self, t, x, y, dx, dy, enveloppe=("", ""), sel=False):
        """L'étiquette encadrée d'un appui ou d'une charge en (x, y), ``dx``, ``dy`` : sa demi-emprise — dessous, dessus, à
        droite, à gauche, puis au plus près."""
        k, fs = self.k, FS_S * self.k
        w, h = _taille_etiquette(k, t)
        # (le texte part à 120·k du bord gauche de la case : c'est lui qu'on centre sous l'objet)
        x_, d = x - 700 * k, 120
        places = [(x_ + g * w, yy) for yy in (y + dy + d, y - dy - d - h) for g in (0.0, -0.12, 0.12, -0.25, 0.25)] + [(x + dx + d, y - h / 2), (x - dx - d - w, y - h / 2)]
        if not self._poser(t, fs, w, h, places, (x - dx, y - dy, x + dx, y + dy), lambda a, b: enveloppe[0] + _etiquette(k, a, b, t, sel) + enveloppe[1]):
            self.refus.append(t)

    def texte(self, t, places, fs, fill, objet, w=400, court=None):
        """Un texte sans case, à la première place libre de ``places`` [(x, y, ancre)] (ligne de base), puis au plus près ;
        ``court`` : ce qu'on écrit à sa place quand il n'en trouve pas près de son objet — le texte sur deux lignes, puis
        son repère seul (« E1 »), le texte entier allant en légende (``renvois``)."""
        gras = w >= 600

        def poser(lignes, rayon):
            larg, h = max(PL.largeur_prudente(l, fs, gras) for l in lignes), (PL.ASCENDANTE + PL.DESCENDANTE + PL.INTERLIGNE * (len(lignes) - 1)) * fs
            coin = [(x - (0 if a == "start" else larg / 2 if a == "middle" else larg), y - PL.ASCENDANTE * fs) for x, y, a in places]
            ancres = dict(zip(coin, places))

            def contenu(x, y):
                px, py, a = ancres.get((x, y), (x + larg / 2, y + PL.ASCENDANTE * fs, "middle"))
                # (un fond clair : le nom se lit par-dessus un trait du symbole ou une limite de bande)
                fond = f'<rect x="{x:.0f}" y="{y:.0f}" width="{larg:.0f}" height="{h:.0f}" fill="white" fill-opacity="0.7"/>'
                return fond + "".join(_texte(px, py + PL.INTERLIGNE * i * fs, l, fs, fill, a, w) for i, l in enumerate(lignes))
            return self._poser(t, fs, larg, h, coin, objet, contenu, rayon)
        if court is None:
            if not poser([t], 14.0):
                self.refus.append(t)
            return
        if poser([t], 4.0):
            return
        mots = t.split(" ")
        coupes = [(" ".join(mots[:i]), " ".join(mots[i:])) for i in range(2, len(mots))]
        if coupes and poser(min(coupes, key=lambda c: max(PL.largeur_prudente(x, fs, gras) for x in c)), 3.0):
            return
        self.renvois.append((t, fill))
        if not poser([court], 14.0):
            self.refus.append(court)


def _autour(x, y, w, h, k) -> List[Tuple[float, float, str]]:
    """Les places du nom d'une pièce longue (une filière, un mur) centrée en (x, y) : à ses bouts, puis le long d'elle."""
    b = 70 * k                                  # (la ligne de base au milieu de la pièce, à la hauteur d'une minuscule)
    if h > w:                                   # verticale : sous son bout bas, sur son bout haut, puis à côté
        return ([(x, y + h / 2 + 230 * k, "middle"), (x, y - h / 2 - 90 * k, "middle")]
                + [(x + sg * (w / 2 + 100), y + f * h / 2 + b, "start" if sg > 0 else "end") for f in (0.0, 0.4, -0.4, 0.8, -0.8) for sg in (1, -1)])
    return ([(x + w / 2 + 120, y + b, "start"), (x - w / 2 - 120, y + b, "end")]
            + [(x + f * w / 2, y - h / 2 - 90 * k if sg < 0 else y + h / 2 + 230 * k, "middle") for f in (0.0, 0.4, -0.4, 0.8, -0.8) for sg in (-1, 1)])


# les étiquettes d'un plan restées sans place libre (il n'y en a pas : tests/test_plancher_charges_dessin.py)
REFUS: List[str] = []


# ---------------------------------------------------------------- plan
def plan(ctx: Dict) -> Tuple[str, Dict, Dict]:
    """Le plan. ``ctx`` (préparé par ``etat.contexte_dessin``) :
      L, B, sens, type ('hourdis' | 'dalle' | 'predalle'), elements [{nom, y0, y1, taux, gouverne}],
      joints [y…] (prédalle), engins [{ref, gabarit(dict), x, y, angle, empreintes [{nom, x, y, a, b, P, phi}]}],
      charges [{ref, type 'ponctuel'|'surfacique'|'lineaire', x, y, a, b, P, …}],
      plateaux [{ref, nom, x, y, A, Bp, a_eff, b_eff, x_eff, y_eff, complet, pression}] (centre du plateau, moteur ;
      x_eff, y_eff : centre de l'aire efficace, sous la semelle),
      filieres [{id, nom, x, y, longueur, orientation, b, refs}],
      selection (clé), options {cotes, aires, taux}, seuils (att, nok), libelles {engin ref: texte},
      groupes (définitions des fenêtres), valeurs (dict des clés) ;
      texte (facultatif) : la taille (mm du plan) sous laquelle aucun texte ne descend — la note, qui sait à quelle échelle
      elle l'imprime (lot DH, étape 5 : 6 pt au moins sur le papier)."""
    v = Vue(ctx["L"], ctx["B"], ctx.get("sens", 1))
    att, nok = ctx.get("seuils", (0.85, 1.0))
    opt = ctx.get("options", {})
    imp = bool(ctx.get("impression"))          # note PDF : sans poignées, invites de clic ni halo de sélection
    sel = None if imp else ctx.get("selection")
    # Textes : constants À L'ÉCRAN quelle que soit la taille du plan. k grossit les textes des grands
    # plans ; la largeur minimale (px) garde une échelle lisible sur téléphone — le conteneur du
    # composant défile alors horizontalement (#fig : overflow-x auto).
    k = facteur(ctx, v)
    # (à droite, la colonne des taux et ce qui gouverne, à leur taille : à 14,5 m de portée, « flexion » sortait de la feuille)
    mots = [e["gouverne"] for e in ctx["elements"] if v.sens == 1 and opt.get("taux", True) and (e.get("taux") or 0.0) >= att and e.get("gouverne")]
    largeur = max([v.largeur_svg] + [OX + v.W + 330 + 900 * k + 200 + PL.largeur_prudente(m, FS_S * k) for m in mots])
    fs, fs_s, fs_l = FS * k, FS_S * k, FS_L * k
    px_min = int(min(440, v.largeur_svg * 0.04))      # 440 px tient dans la colonne d'une tablette (1024)
    hauteur = hauteur_0 = max(v.hauteur_svg, y_appuis(ctx, v, k) + 0.3 * fs_s)       # la légende du bas, à sa taille
    # la cote de gauche : au-delà des noms des bandes (ou des lettres des appuis), à leur taille (à dix bandes, « B10 » la touchait),
    # son texte écarté d'elle de même
    x_cote = OX - max(520.0, 120 + max((PL.largeur_prudente(e["nom"], fs_s) for e in ctx["elements"]), default=0.0) + max(80.0, 0.3 * fs_s) if v.sens == 1
                      else 150 + PL.largeur_prudente("B", fs, True) + max(80.0, 0.3 * fs))
    x_texte = x_cote - max(80.0, 0.3 * fs)
    # en haut : les lettres des appuis (ou les noms des bandes), la ligne de cote au-dessus d'elles, son texte au-dessus d'elle —
    # chacun à sa taille ; sur un grand plan la feuille monte d'autant (``monte``) : la cote traversait les noms des bandes
    y_ab, y_nom = OY - max(90.0, 150 - 0.4 * (fs - FS)), OY - 90
    if v.sens == 1 and ctx["elements"]:        # (« A » au-dessus du nom de la première bande, qui grandit vers lui)
        y_ab = min(y_ab, OY + (ctx["elements"][0]["y0"] + ctx["elements"][0]["y1"]) * 500 + 55 - PL.ASCENDANTE * fs_s - PL.DESCENDANTE * fs - 60)
    # en sens 2, les noms des bandes sont au-dessus d'elles : un nom plus large que sa bande va une ligne plus haut que son voisin
    noms = _rangs([None if v.sens == 1 else ((e["y0"] + e["y1"]) * 500, PL.largeur_prudente(e["nom"], fs_s, True)) for e in ctx["elements"]], 0.2 * fs_s)
    haut_noms = y_nom - 1.2 * fs_s * max(noms, default=0) - 0.75 * fs_s
    y_ligne = OY - max(420.0, OY - (y_ab - 0.72 * fs if v.sens == 1 else haut_noms) + 45 + 0.2 * fs)
    y_haut = y_ligne - 4 - 0.2 * fs
    # (27/12/2026, réunion de l'étape 5 — le juge des dessins a TROUVÉ : à 0,75·fs, la feuille s'arrêtait à 0,02·fs du haut des
    #  capitales et des chiffres de la cote — à 16 éléments sur 14,5 m, « L = 14,50 m » en sortait de 0,6 px. 0,85·fs : un
    #  dixième de corps d'air.)
    monte = max(0.0, AIR_HAUT * fs + 20 - y_haut) if opt.get("cotes", True) else 0.0
    # à gauche : la cote qui se lit de bas en haut, ses lettres vers la gauche de sa ligne — la feuille s'élargit de même
    # (``gauche``) : au téléphone, à 16 éléments sur 14,5 m, elles sortaient de la feuille
    gauche = max(0.0, 0.8 * fs + 20 - x_texte) if opt.get("cotes", True) else 0.0
    boite = lambda h: f'viewBox="{0 - gauche:.0f} {0 - monte:.0f} {largeur + gauche:.0f} {h + monte:.0f}"'  # noqa: E731
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" {boite(hauteur)} width="100%" '
         f'style="max-width:{int((largeur + gauche) / 11)}px;min-width:{px_min}px;display:block;margin:0 auto">', STYLE, DEFS]
    a = s.append
    E = _Etiquettes(k, largeur, hauteur, monte)
    taux: List[str] = []                       # (les taux se peignent après les engins : une fourche qui dépasse les couvrait)
    # bandes
    for e, sous, rang in zip(ctx["elements"], rangees_taux(ctx, v, k)[0], noms):
        fill, col, w = _couleurs(e.get("taux"), att, nok)
        x, y, wd, ht = v.bande(e["y0"], e["y1"])
        a(f'<rect x="{x:.0f}" y="{y:.0f}" width="{wd:.0f}" height="{ht:.0f}" fill="{fill}" stroke="#9ca3af" stroke-width="0.8" {NS}/>')
        # nom de la bande, hors du plancher
        if v.sens == 1:
            a(_texte(OX - 120, y + ht / 2 + 55, e["nom"], fs_s, col, "end", w))
            E.fixe(OX - 120, y + ht / 2 + 55, e["nom"], fs_s, "end", w > 400)
        else:
            yn = y_nom - 1.2 * fs_s * rang
            a(_texte(x + wd / 2, yn, e["nom"], fs_s, col, "middle", w))
            E.fixe(x + wd / 2, yn, e["nom"], fs_s, "middle", w > 400)
        # taux, hors du plancher
        if opt.get("taux", True) and e.get("taux") is not None:
            t = e["taux"]
            txt = f"{t * 100:.0f} %"
            if v.sens == 1:
                cx, cy = OX + v.W + 330, y + ht / 2
            else:
                cx, cy = x + wd / 2, OY + v.H + sous
            if t >= att:
                pw, ph = (900 * k if v.sens == 1 else max(min(900 * k, 0.96 * wd), PL.largeur_prudente(txt, fs, True) + 160 * k)), 320 * k
                taux.append(f'<rect x="{cx - (0 if v.sens == 1 else pw / 2):.0f}" y="{cy - ph / 2:.0f}" width="{pw:.0f}" height="{ph:.0f}" rx="{ph / 2:.0f}" '
                            f'fill="{col if t > nok else "white"}" stroke="{col}" stroke-width="1.2" {NS}/>')
                taux.append(_texte(cx + (pw / 2 if v.sens == 1 else 0), cy + 60 * k, txt, fs, "white" if t > nok else col, "middle", 700))
                E.forme(cx - (0 if v.sens == 1 else pw / 2), cy - ph / 2, cx - (0 if v.sens == 1 else pw / 2) + pw, cy + ph / 2)
            else:
                taux.append(_texte(cx, cy + 60 * k, txt, fs, GRIS, "start" if v.sens == 1 else "middle"))
                E.fixe(cx, cy + 60 * k, txt, fs, "start" if v.sens == 1 else "middle")
            if e.get("gouverne") and t >= att:
                gx = cx + (pw + 120 if v.sens == 1 else 0)
                gy = cy + 60 * k if v.sens == 1 else cy + 400 * k
                lg = PL.largeur_prudente(e["gouverne"], fs_s)
                taux.append(f'<rect x="{gx - (0 if v.sens == 1 else lg / 2):.0f}" y="{gy - 0.8 * fs_s:.0f}" width="{lg:.0f}" height="{fs_s:.0f}" fill="white" fill-opacity="0.8"/>')
                taux.append(_texte(gx, gy, e["gouverne"], fs_s, GRIS, "start" if v.sens == 1 else "middle"))
                E.fixe(gx, gy, e["gouverne"], fs_s, "start" if v.sens == 1 else "middle")
    # joints
    els = ctx["elements"]
    for i in range(1, len(els)):
        yj = els[i]["y0"]
        if ctx["type"] == "hourdis" or yj in ctx.get("joints", []):
            if v.sens == 1:
                a(f'<line x1="{OX}" y1="{OY + yj * 1e3:.0f}" x2="{OX + v.W:.0f}" y2="{OY + yj * 1e3:.0f}" stroke="#9ca3af" stroke-width="1" stroke-dasharray="80 60" {NS}/>')
            else:
                a(f'<line x1="{OX + yj * 1e3:.0f}" y1="{OY}" x2="{OX + yj * 1e3:.0f}" y2="{OY + v.H:.0f}" stroke="#9ca3af" stroke-width="1" stroke-dasharray="80 60" {NS}/>')
    # contour : appuis en trait épais, bords libres fins, poignées de bord
    if v.sens == 1:
        appuis = [((OX, OY), (OX, OY + v.H)), ((OX + v.W, OY), (OX + v.W, OY + v.H))]
        libres = [((OX, OY), (OX + v.W, OY)), ((OX, OY + v.H), (OX + v.W, OY + v.H))]
        a(_texte(OX, y_ab, "A", fs, NOIR, "middle", 700)); a(_texte(OX + v.W, y_ab, "B", fs, NOIR, "middle", 700))
    else:
        appuis = [((OX, OY), (OX + v.W, OY)), ((OX, OY + v.H), (OX + v.W, OY + v.H))]
        libres = [((OX, OY), (OX, OY + v.H)), ((OX + v.W, OY), (OX + v.W, OY + v.H))]
        a(_texte(OX - 150, OY + 60, "A", fs, NOIR, "end", 700)); a(_texte(OX - 150, OY + v.H + 60, "B", fs, NOIR, "end", 700))
    for (x1, y1), (x2, y2) in libres:
        a(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="{LIGNE}" stroke-width="1.2" {NS}/>')
    for (x1, y1), (x2, y2) in appuis:
        a(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="{NOIR}" stroke-width="5" {NS}/>')
        E.forme(x1 - 45, y1 - 45, x2 + 45, y2 + 45)
    delta = "+1" if v.sens == 1 else "-1"
    for (x1, y1), (x2, y2) in appuis:
        a(f'<circle cx="{(x1 + x2) / 2:.0f}" cy="{(y1 + y2) / 2:.0f}" r="75" fill="{NOIR}" stroke="{NOIR}" stroke-width="1.4" {NS}/>')
    for (x1, y1), (x2, y2) in ([] if imp else libres):
        a(f'<g class="ed" data-action="sens:{delta}"><title>Bord libre : clic = appui (change le sens porteur)</title>'
          f'<circle cx="{(x1 + x2) / 2:.0f}" cy="{(y1 + y2) / 2:.0f}" r="75" fill="white" stroke="{NOIR}" stroke-width="1.4" {NS}/></g>')
    for xa, ya in ([(OX, y_ab), (OX + v.W, y_ab)] if v.sens == 1 else [(OX - 150 - 0.35 * fs, OY + 60), (OX - 150 - 0.35 * fs, OY + v.H + 60)]):
        E.fixe(xa, ya, "A", fs, "middle", True)
    # cotes
    if opt.get("cotes", True):
        # (leurs textes : celui du haut, puis celui de gauche, qui se lit de bas en haut)
        portee = f"L = {EC.saisie(v.L, 2)} m"
        haut, cote = (portee, ctx["cote_largeur"]) if v.sens == 1 else (ctx["cote_largeur"], portee)
        E.fixe(OX + v.W / 2, y_haut, haut, fs, "middle")
        E.forme(OX, y_ligne - 20, OX + v.W, y_ligne + 20)
        lg = PL.largeur_prudente(cote, fs)
        E.forme(x_texte - fs, OY + v.H / 2 - lg / 2, x_texte + 0.25 * fs, OY + v.H / 2 + lg / 2)
        E.forme(x_cote - 20, OY, x_cote + 20, OY + v.H)
        if v.sens == 1:
            a(f'<line x1="{OX}" y1="{y_ligne:.0f}" x2="{OX + v.W:.0f}" y2="{y_ligne:.0f}" stroke="#374151" stroke-width="1" marker-start="url(#chp_tk)" marker-end="url(#chp_tk)" {NS}/>')
            a(f'<g class="ed" data-key="L" data-sym="L"><title>Portée : clic pour saisir (mm)</title>'
              f'<rect x="{OX + v.W / 2 - 700 * k:.0f}" y="{y_haut - 210 * k:.0f}" width="{1400 * k:.0f}" height="{300 * k:.0f}" fill="white" opacity="0"/>'
              + _texte(OX + v.W / 2, y_haut, f"L = {EC.saisie(v.L, 2)} m", fs, "#374151", "middle") + '</g>')
            a(f'<line x1="{x_cote:.0f}" y1="{OY}" x2="{x_cote:.0f}" y2="{OY + v.H:.0f}" stroke="#374151" stroke-width="1" marker-start="url(#chp_tk)" marker-end="url(#chp_tk)" {NS}/>')
            a(f'<text transform="translate({x_texte:.0f} {OY + v.H / 2:.0f}) rotate(-90)" font-size="{fs}" fill="#374151" text-anchor="middle">{ctx["cote_largeur"]}</text>')
            if ctx["type"] == "hourdis" and not imp:
                for d, xx in (("-1", OX - 1000), ("+1", OX - 620)):
                    yy = OY + v.H + 120
                    a(f'<g class="ed" data-action="n_elements:{d}"><title>{"Un hourdis de plus" if d == "+1" else "Un hourdis de moins"}</title>'
                      f'<rect x="{xx}" y="{yy:.0f}" width="300" height="300" rx="60" fill="white" stroke="{LIGNE}" {NS}/>'
                      + _texte(xx + 150, yy + 215, "+" if d == "+1" else "−", fs, NOIR, "middle", 700) + "</g>")
        else:
            a(f'<line x1="{x_cote:.0f}" y1="{OY}" x2="{x_cote:.0f}" y2="{OY + v.H:.0f}" stroke="#374151" stroke-width="1" marker-start="url(#chp_tk)" marker-end="url(#chp_tk)" {NS}/>')
            a(f'<g class="ed" data-key="L" data-sym="L"><title>Portée : clic pour saisir (mm)</title>'
              f'<text transform="translate({x_texte:.0f} {OY + v.H / 2:.0f}) rotate(-90)" font-size="{fs}" fill="#374151" text-anchor="middle">L = {EC.saisie(v.L, 2)} m</text></g>')
            a(f'<line x1="{OX}" y1="{y_ligne:.0f}" x2="{OX + v.W:.0f}" y2="{y_ligne:.0f}" stroke="#374151" stroke-width="1" marker-start="url(#chp_tk)" marker-end="url(#chp_tk)" {NS}/>')
            a(_texte(OX + v.W / 2, y_haut, ctx["cote_largeur"], fs, "#374151", "middle"))
            if ctx["type"] == "hourdis" and not imp:
                for d, xx in (("-1", OX + v.W + 150), ("+1", OX + v.W + 530)):
                    a(f'<g class="ed" data-action="n_elements:{d}"><title>{"Un hourdis de plus" if d == "+1" else "Un hourdis de moins"}</title>'
                      f'<rect x="{xx:.0f}" y="{OY - 570}" width="300" height="300" rx="60" fill="white" stroke="{LIGNE}" {NS}/>'
                      + _texte(xx + 150, OY - 355, "+" if d == "+1" else "−", fs, NOIR, "middle", 700) + "</g>")
    # charges surfaciques et linéaires (leurs noms attendent que tout soit peint : ``E``)
    charges, filieres, engins = [], [], []
    for c in ctx.get("charges", []):
        if c["type"] == "surfacique":
            x, y = v.s(c["x0"], c["y0"])
            w, h = v.dims(c["lx"], c["ly"])
            if v.sens == 2:
                x, y = v.s(c["x0"], c["y0"])
            a(f'<g class="ed" data-group="charge:{c["ref"]}" data-drag="charge:{c["ref"]}.sx" data-drag2="charge:{c["ref"]}.sy" data-dsym="x" data-dsym2="y">'
              f'<rect x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" fill="url(#chp_hs)" stroke="{VIOLET}" stroke-width="1.2" {NS}/></g>')
            charges.append((f"{c['ref']} · {EC.saisie(c['q'], 1)} kN/m²", "#5b21b6", (x, y, x + w, y + h),
                            [(x + 100, y + 230 * k, "start"), (x + 100, y + h - 90 * k, "start"), (x + w - 100, y + 230 * k, "end"), (x + w - 100, y + h - 90 * k, "end"),
                             (x, y - 90 * k, "start"), (x, y + h + 230 * k, "start")]))
        elif c["type"] == "lineaire":
            x, y = v.s(c["x"], c["y"])
            lw, lh = (c["longueur"], c["largeur"]) if c["orientation"] == "x" else (c["largeur"], c["longueur"])
            w, h = v.dims(lw, lh)
            a(f'<g class="ed" data-group="charge:{c["ref"]}" data-drag="charge:{c["ref"]}.sx" data-drag2="charge:{c["ref"]}.sy" data-dsym="x" data-dsym2="y">'
              f'<rect x="{x - w / 2:.0f}" y="{y - h / 2:.0f}" width="{w:.0f}" height="{h:.0f}" fill="#e5e7eb" stroke="{NOIR}" stroke-width="1.2" {NS}/></g>')
            E.forme(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            charges.append((f"{c['ref']} · {EC.saisie(c['p'], 1)} kN/m", NOIR, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), _autour(x, y, w, h, k)))
    # filières (sous les engins, au-dessus des bandes)
    for f in ctx.get("filieres", []):
        x, y = v.s(f["x"], f["y"])
        lw, lh = (f["longueur"], f["b"]) if f["orientation"] == "x" else (f["b"], f["longueur"])
        w, h = v.dims(lw, lh)
        selc = sel == f"fil:{f['id']}"
        if selc:
            a(f'<rect x="{x - w / 2 - 120:.0f}" y="{y - h / 2 - 120:.0f}" width="{w + 240:.0f}" height="{h + 240:.0f}" rx="80" fill="none" stroke="{BLEU}" stroke-width="1.6" stroke-dasharray="90 60" {NS}/>')
        a(f'<g class="ed" data-group="fil:{f["id"]}" data-drag="fil:{f["id"]}.sx" data-drag2="fil:{f["id"]}.sy" data-dsym="x" data-dsym2="y">'
          f'<title>Filière {f["nom"]} : clic = réglages, glisser = déplacer</title>'
          f'<rect x="{x - w / 2:.0f}" y="{y - h / 2:.0f}" width="{w:.0f}" height="{h:.0f}" fill="#cbd5e1" stroke="{BLEU if selc else NOIR}" stroke-width="1.6" {NS}/></g>')
        E.forme(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        filieres.append((f["nom"], BLEU, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), _autour(x, y, w, h, k)))
    # engins (symbole + semelles), charges ponctuelles
    for en in ctx.get("engins", []):
        x, y = v.s(en["x"], en["y"])
        tr = f'translate({x:.0f} {y:.0f})' + (' matrix(0 1 1 0 0 0)' if v.sens == 2 else '') + f' rotate({en["angle"]})'
        selc = sel == f"engin:{en['ref']}"
        corps = SY.symbole(en["gabarit"])
        pieds = "".join(f'<rect x="{ap["dx"] * 1e3 - ap["a"] * 500:.0f}" y="{ap["dy"] * 1e3 - ap["b"] * 500:.0f}" width="{ap["a"] * 1e3:.0f}" height="{ap["b"] * 1e3:.0f}" fill="{NOIR}"/>'
                        for ap in en["gabarit"].get("appuis", []))
        if selc:
            r = en.get("rayon_etiquette", 1600) + 200
            a(f'<rect x="{x - r:.0f}" y="{y - r:.0f}" width="{2 * r:.0f}" height="{2 * r:.0f}" rx="120" fill="none" stroke="{BLEU}" stroke-width="1.6" stroke-dasharray="90 60" {NS}/>')
        a(f'<g class="ed" data-group="engin:{en["ref"]}" data-drag="engin:{en["ref"]}.sx" data-drag2="engin:{en["ref"]}.sy" data-dsym="x" data-dsym2="y">'
          f'<title>{en["ref"]} · {en["gabarit"]["nom"]} : clic = réglages, glisser = déplacer</title><g transform="{tr}">{corps}{pieds}</g></g>')
        r = en.get("rayon_etiquette", 1600)
        engins.append((ctx.get("libelles", {}).get(en["ref"], en["ref"]), GRIS, (x - r / 2, y - r, x + r / 2, y + r - 0.9 * fs_s),
                       [(x, y + r + j * 160 * k, "middle") for j in range(0, 5)] + [(x, y - r + 0.3 * fs_s - j * 160 * k, "middle") for j in range(0, 5)], en["ref"]))
    cases = []
    for c in ctx.get("charges", []):
        if c["type"] == "ponctuel":
            x, y = v.s(c["x"], c["y"])
            selc = sel == f"charge:{c['ref']}"
            if selc:
                a(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="300" fill="none" stroke="{BLEU}" stroke-width="1.6" stroke-dasharray="90 60" {NS}/>')
            w, h = v.dims(c["a"], c["b"])
            a(f'<g class="ed" data-group="charge:{c["ref"]}" data-drag="charge:{c["ref"]}.sx" data-drag2="charge:{c["ref"]}.sy" data-dsym="x" data-dsym2="y">'
              f'<title>{c["ref"]} : clic = réglages (charge, semelle, répartiteur), glisser = déplacer</title><g transform="translate({x:.0f} {y:.0f})">{SY._ponctuel()}</g>'
              f'<rect x="{x - w / 2:.0f}" y="{y - h / 2:.0f}" width="{w:.0f}" height="{h:.0f}" fill="{NOIR}"/></g>')
            dx, dy = max(w / 2, 140.0), max(h / 2, 140.0)
            E.forme(x - dx, y - dy, x + dx, y + dy)
            cases.append((f"{c['ref']} · {EC.saisie(c['P'])} kN", x, y, dx, dy, ("", ""), selc))
    # plateaux (objets séparés : glissement propre), aires efficaces, étiquettes des appuis
    plateaux = {}
    for p in ctx.get("plateaux", []):
        x, y = v.s(p["x"], p["y"])
        w, h = v.dims(p["A"] / 1e3, p["Bp"] / 1e3)
        selc = sel == f"rep:{p['ref']}"
        if selc:
            a(f'<rect x="{x - w / 2 - 110:.0f}" y="{y - h / 2 - 110:.0f}" width="{w + 220:.0f}" height="{h + 220:.0f}" rx="60" fill="none" stroke="{BLEU}" stroke-width="1.8" {NS}/>')
        a(f'<g class="ed" data-group="rep:{p["ref"]}" data-drag="rep:{p["ref"]}.sx" data-drag2="rep:{p["ref"]}.sy" data-dsym="x" data-dsym2="y">'
          f'<title>Plateau {p["nom"]} sous {p["ref"]} : clic = réglages, glisser = décaler</title>'
          f'<rect x="{x - w / 2:.0f}" y="{y - h / 2:.0f}" width="{w:.0f}" height="{h:.0f}" fill="url(#chp_hc)" stroke="{NOIR}" stroke-width="1.3" {NS}/></g>')
        E.forme(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        plateaux[p["ref"]] = (x, y, w / 2, h / 2)
        if opt.get("aires", True) and p.get("a_eff"):
            # l'aire efficace est centrée sur la SEMELLE, pas sur un plateau décalé (audit du 28/11/2026, PL-E02)
            xe, ye = v.s(p.get("x_eff", p["x"]), p.get("y_eff", p["y"]))
            we, he = v.dims(p["a_eff"] / 1e3, p["b_eff"] / 1e3)
            a(f'<rect x="{xe - we / 2:.0f}" y="{ye - he / 2:.0f}" width="{we:.0f}" height="{he:.0f}" fill="none" stroke="{BLEU}" stroke-width="1" stroke-dasharray="50 35" {NS}/>')
    for en in ctx.get("engins", []):
        for ap in en["empreintes"]:
            x, y = v.s(ap["x"], ap["y"])
            w, h = v.dims(ap["a"], ap["b"])
            selc = sel == f"rep:{ap['ref']}"
            # semelle (répétée au-dessus du plateau) + étiquette : CLIQUABLES — la fenêtre « rep:<ref> »
            # règle le répartiteur de cet appui (aucun, plateau, filière, idem) ; la semelle suit
            # l'engin, elle ne se glisse pas (le plateau, lui, se décale)
            groupe = f'<g class="ed" data-group="rep:{ap["ref"]}"><title>Appui {ap["ref"]} : clic = répartiteur (aucun, plateau, filière)</title>'
            a(f'{groupe}<rect x="{x - w / 2:.0f}" y="{y - h / 2:.0f}" width="{w:.0f}" height="{h:.0f}" fill="{NOIR}"/></g>')
            E.forme(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            # (sous son plateau quand il en a un : son étiquette le touche, sans le couvrir)
            xp, yp, dx, dy = plateaux.get(ap["ref"], (x, y, w / 2, h / 2))
            cases.append((f"{ap['nom']} · {EC.charge(ap['P'], ap.get('phi', 1.0))} kN", x, y, max(abs(xp - x) + dx, w / 2, 300.0), max(abs(yp - y) + dy, h / 2, 300.0),
                          (groupe, "</g>"), selc))
    # échelle graphique
    sx0, sy0 = OX, y_echelle(ctx, v, k)
    a(f'<rect x="{sx0}" y="{sy0}" width="1000" height="70" fill="{NOIR}"/><rect x="{sx0 + 1000}" y="{sy0}" width="1000" height="70" fill="white" stroke="{NOIR}" {NS}/>')
    for i, t in enumerate(("0", "1", "2 m")):
        a(_texte(sx0 + i * 1000, y_appuis(ctx, v, k) - 330 * k, t, fs_s, GRIS, "middle"))
        E.fixe(sx0 + i * 1000, y_appuis(ctx, v, k) - 330 * k, t, fs_s, "middle")
    E.forme(sx0, sy0, sx0 + 2000, sy0 + 70)
    # légende des appuis sur une DEUXIÈME ligne : sur la ligne de l'échelle elle recouvrait « 2 m »
    # (capture du 02/11/2026, après l'agrandissement des textes)
    legende = "● appui" if imp else "● appui  ○ bord libre : clic pour changer le sens porteur"
    a(_texte(OX + v.W, y_appuis(ctx, v, k), legende, fs_s, GRIS, "end"))
    E.fixe(OX + v.W, y_appuis(ctx, v, k), legende, fs_s, "end")
    s += taux
    # les étiquettes, rangées ensemble, par-dessus toutes les formes
    for case in cases:
        E.case(*case)
    for t, col, objet, places in charges + filieres:
        E.texte(t, places, fs_s, col, objet, 600)
    for t, col, objet, places, ref in engins:
        E.texte(t, places, fs_s, col, objet, court=ref)
    # la légende des noms sans place près de leur symbole, sous le plan : une ligne chacun, à gauche de celle des appuis
    y_leg = y_appuis(ctx, v, k)
    x_max = OX + v.W - PL.largeur_prudente(legende, fs_s) - 200
    for i, (t, col) in enumerate(E.renvois):
        if i == 0 and OX + PL.largeur_prudente(t, fs_s) > x_max:
            y_leg += 1.3 * fs_s
        a(_texte(OX, y_leg + i * 1.3 * fs_s, t, fs_s, col))
    if E.renvois:
        hauteur = max(hauteur, y_leg + (len(E.renvois) - 1) * 1.3 * fs_s + 0.4 * fs_s)
        s[0] = s[0].replace(boite(hauteur_0), boite(hauteur))
    REFUS.extend(E.refus)
    s += E.liens + E.svg
    a("</svg>")
    return "\n".join(s), ctx.get("valeurs", {}), ctx.get("groupes", {})


# ---------------------------------------------------------------- coupe sous un appui
def coupe(ctx: Dict) -> str:
    """Coupe transversale sous l'appui sélectionné (ou gouvernant). ``ctx`` :
      type, h (m), chape (m ou 0), b_element (m), nom_element, voisins (noms),
      plateau {A, t} ou None, semelle (a, m), P (kN), a_eff (m), diffusion (bool),
      joint (bool, prédalle : joint au bord), titre ; k (facultatif) : ses textes grandis d'autant (la note, 6 pt au moins)."""
    sc = 0.22
    f = max(1.0, ctx.get("k", 1.0))
    h = ctx["h"] * 1e3 * sc
    tc = ctx.get("chape", 0.0) * 1e3 * sc
    bu = ctx.get("b_element", 1.2) * 1e3 * sc
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {900 + 30 * (f - 1):.0f} {int(190 + h + tc + 12 * (f - 1))}" width="100%" style="display:block">', DEFS.replace("chp_", "cpc_")]
    a = s.append
    a('<pattern id="cpc_hb" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="7" stroke="#9ca3af" stroke-width="0.6"/></pattern>')
    yt = 120
    xc = 450
    x3 = xc - bu / 2
    noms = ctx.get("voisins", ("", ctx.get("nom_element", ""), ""))
    xs = [x3 - bu - 4, x3, x3 + bu + 4]
    if tc > 0:
        a(f'<rect x="{xs[0]:.0f}" y="{yt - tc:.0f}" width="{3 * bu + 8:.0f}" height="{tc:.0f}" fill="url(#cpc_hb)" stroke="{NOIR}" stroke-width="1"/>')
        a(f'<text x="{xs[0] + 4:.0f}" y="{yt - tc - 6:.0f}" font-size="{15 * f:.4g}" fill="{GRIS}">couche de compression {EC.saisie(ctx["chape"] * 1e3)}</text>')
    for k, (x0, nom) in enumerate(zip(xs, noms)):
        fill = ROUGE_F if k == 1 and ctx.get("taux", 0) > 1 else (ORANGE_F if k == 1 and ctx.get("taux", 0) >= 0.85 else "white")
        if ctx["type"] == "hourdis":
            a(f'<rect x="{x0:.0f}" y="{yt}" width="{bu:.0f}" height="{h:.0f}" fill="{fill}" stroke="{NOIR}" stroke-width="1.2"/>')
            for i in range(5):
                a(f'<circle cx="{x0 + bu * (i + 0.5) / 5:.0f}" cy="{yt + h / 2:.0f}" r="{min(14, h * 0.32):.0f}" fill="white" stroke="{NOIR}" stroke-width="1"/>')
        else:
            a(f'<rect x="{x0:.0f}" y="{yt}" width="{bu:.0f}" height="{h:.0f}" fill="{fill}" stroke="{NOIR}" stroke-width="1.2"/>')
            for i in range(6):
                a(f'<circle cx="{x0 + bu * (i + 0.5) / 6:.0f}" cy="{yt + h - 10:.0f}" r="2.2" fill="{NOIR}"/>')
        if nom:
            a(f'<text x="{x0 + bu / 2:.0f}" y="{yt + h + 2 + 14 * f:.0f}" font-size="{16 * f:.4g}" fill="{ROUGE if k == 1 else GRIS}" font-weight="{600 if k == 1 else 400}" text-anchor="middle">{nom}</text>')
    if ctx.get("joints_predalle"):
        for xj in (x3, x3 + bu + 4):
            a(f'<line x1="{xj - 2:.0f}" y1="{yt - tc:.0f}" x2="{xj - 2:.0f}" y2="{yt + h:.0f}" stroke="{NOIR}" stroke-width="2"/>')
    top = yt - tc
    if ctx.get("plateau"):
        A, t = ctx["plateau"]["A"] * sc, max(ctx["plateau"]["t"] * sc, 4)
        a(f'<rect x="{xc - A / 2:.0f}" y="{top - t:.0f}" width="{A:.0f}" height="{t:.0f}" fill="url(#cpc_hc)" stroke="{NOIR}" stroke-width="1"/>')
        a(f'<text x="{xc + A / 2 + 10:.0f}" y="{top - 4:.0f}" font-size="{15 * f:.4g}" fill="{GRIS}">plateau {EC.saisie(ctx["plateau"]["A"])} × {EC.saisie(ctx["plateau"]["t"])}</text>')
        top -= t
    sa = ctx["semelle"] * 1e3 * sc
    a(f'<rect x="{xc - sa / 2:.0f}" y="{top - 14:.0f}" width="{sa:.0f}" height="14" fill="{NOIR}"/>')
    a(f'<line x1="{xc}" y1="{top - 86:.0f}" x2="{xc}" y2="{top - 26:.0f}" stroke="{NOIR}" stroke-width="2" marker-end="url(#cpc_tk)"/>')
    a(f'<text x="{xc + 10:.0f}" y="{top - 58:.0f}" font-size="{17 * f:.4g}" font-weight="600" fill="{NOIR}">{EC.charge(ctx["P_saisi"], ctx["phi"])} kN</text>')
    if ctx.get("a_eff"):
        e = ctx["a_eff"] * 1e3 * sc / 2
        for sg in (-1, 1):
            a(f'<line x1="{xc + sg * e:.0f}" y1="{yt - tc:.0f}" x2="{xc + sg * (e + tc + h / 2):.0f}" y2="{yt + h / 2:.0f}" stroke="{BLEU}" stroke-width="1" stroke-dasharray="4 3"/>')
        ya = yt + h + 16 + 14 * f
        a(f'<line x1="{xc - e:.0f}" y1="{ya:.0f}" x2="{xc + e:.0f}" y2="{ya:.0f}" stroke="{BLEU}" stroke-width="1" marker-start="url(#cpc_tk)" marker-end="url(#cpc_tk)"/>')
        a(f'<text x="{xc}" y="{ya + 3 + 15 * f:.0f}" font-size="{16 * f:.4g}" fill="{BLEU}" text-anchor="middle">aire efficace {ctx["a_eff"] * 1e3:.0f} mm · diffusion à 45° jusqu\'au plan moyen</text>')
    xr = xs[2] + bu + 14
    a(f'<line x1="{xr:.0f}" y1="{yt}" x2="{xr:.0f}" y2="{yt + h:.0f}" stroke="#374151" stroke-width="1" marker-start="url(#cpc_tk)" marker-end="url(#cpc_tk)"/>')
    a(f'<text x="{xr + 8:.0f}" y="{yt + h / 2 + 4:.0f}" font-size="{15 * f:.4g}" fill="#374151">{EC.saisie(ctx["h"] * 1e3)}</text>')
    if tc > 0:
        a(f'<line x1="{xr:.0f}" y1="{yt - tc:.0f}" x2="{xr:.0f}" y2="{yt}" stroke="#374151" stroke-width="1" marker-start="url(#cpc_tk)" marker-end="url(#cpc_tk)"/>')
        a(f'<text x="{xr + 8:.0f}" y="{yt - tc / 2 + 4:.0f}" font-size="{15 * f:.4g}" fill="#374151">{EC.saisie(ctx["chape"] * 1e3)}</text>')
    a("</svg>")
    return "\n".join(s)


# ---------------------------------------------------------------- balayage
C_ADMISSIBLE, C_A_VERIFIER, C_NON_ADMISSIBLE = "#86efac", "#fcd34d", "#fca5a5"


def _couleur_position(p: Dict) -> str:
    """La couleur d'une position balayée, lue sur ce que le moteur en dit (``verification.balayer``), jamais sur son seul taux :
    « répartiteur exigé » n'a pas de taux au-delà de 100 % (24/12/2026). Ocre : conforme au calcul, une ligne à vérifier."""
    return C_ADMISSIBLE if p["admissible"] else C_A_VERIFIER if p["a_verifier"] else C_NON_ADMISSIBLE


def balayage(points: List[Dict], pire: Optional[Dict], x_actuel: float, L: float, seuil: float = 1.0, k: float = 1.0) -> str:
    """Bandeau : taux du système selon la position de l'engin (vert : admissible, rouge : non admissible), position actuelle, pire.
    Chaque position est peinte sur son demi-pas de part et d'autre ; une position refusée (sans taux) au pied du bandeau.
    ``k`` : ses textes grandis d'autant (la note : 6 pt au moins sur le papier) — ses lignes s'écartent avec eux, et son
    titre se plie en deux quand il ne tient plus sur une."""
    f = max(1.0, k)
    ocre = ", ocre : à vérifier" if any(p["a_verifier"] for p in points) else ""
    titre = [f"Taux du système selon la position x de l'engin (m) — vert : admissible, rouge : non admissible{ocre}"]
    if PL.largeur_prudente(titre[0], 11 * f) > 860:
        titre = titre[0].split(" — ")
    y0 = 12 + 18 * f + 14 * f * (len(titre) - 1)
    y1 = y0 + 70
    W, H = 900, y1 + 50 * f
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H:.4g}" width="100%" style="display:block">']
    a = s.append
    x0, x1 = 60, W - 40
    def X(x): return x0 + (x1 - x0) * x / L
    tmax = max([p["taux"] for p in points if p["taux"] is not None] + [1.2])
    def Y(t): return y1 - (y1 - y0) * min(t, tmax) / tmax
    bords = [points[0]["x"]] + [0.5 * (p["x"] + q["x"]) for p, q in zip(points, points[1:])] + [points[-1]["x"]] if points else []
    for p, g, d in zip(points, bords, bords[1:]):
        haut = Y(p["taux"]) if p["taux"] is not None else y1 - 5
        a(f'<rect x="{X(g):.1f}" y="{haut:.1f}" width="{X(d) - X(g) + 0.3:.1f}" height="{y1 - haut:.1f}" fill="{_couleur_position(p)}"/>')
    morceau = []                       # la courbe du taux, coupée aux positions refusées
    for p in points + [{"taux": None}]:
        if p["taux"] is not None:
            morceau.append(f"{X(p['x']):.1f},{Y(p['taux']):.1f}")
        elif morceau:
            a(f'<polyline points="{" ".join(morceau)}" fill="none" stroke="{NOIR}" stroke-width="1.5"/>')
            morceau = []
    a(f'<line x1="{x0}" y1="{Y(seuil):.1f}" x2="{x1}" y2="{Y(seuil):.1f}" stroke="{ROUGE}" stroke-width="1" stroke-dasharray="5 4"/>')
    a(f'<line x1="{X(x_actuel):.1f}" y1="{y0 - 8:.4g}" x2="{X(x_actuel):.1f}" y2="{y1 + 6:.4g}" stroke="{BLEU}" stroke-width="2"/>')
    a(f'<line x1="{x0}" y1="{y1:.4g}" x2="{x1}" y2="{y1:.4g}" stroke="#374151" stroke-width="1"/>')
    for xm in range(0, int(L) + 1):
        a(f'<text x="{X(xm):.1f}" y="{y1 + 6 + 10 * f:.4g}" font-size="{10 * f:.4g}" fill="{GRIS}" text-anchor="middle">{xm}</text>')
    for i, t in enumerate(titre):
        a(f'<text x="{x0}" y="{y0 - 12 - 14 * f * (len(titre) - 1 - i):.4g}" font-size="{11 * f:.4g}" fill="#374151">{t}</text>')
    if pire:
        a(f'<text x="{x1}" y="{y1 + 10 + 24 * f:.4g}" font-size="{11 * f:.4g}" fill="{ROUGE}" font-weight="700" text-anchor="end">pire : x = {_fmt(pire["x"])} m · {pire["taux"] * 100:.0f} %</text>')
    a(f'<text x="{x0}" y="{y1 + 10 + 24 * f:.4g}" font-size="{11 * f:.4g}" fill="{BLEU}" font-weight="700">position actuelle x = {EC.saisie(x_actuel, 2)} m</text>')
    a("</svg>")
    return "\n".join(s)
