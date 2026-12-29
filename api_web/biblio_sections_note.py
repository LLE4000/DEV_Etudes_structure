# -*- coding: utf-8 -*-
"""LA NOTE DE CALCUL PDF de « Section quelconque » (Bibliothèque › Autres › Sections) : une PREMIÈRE PAGE qui se lit
comme une note faite à la main, puis les ANNEXES — A4 paysage, la planche validée du kit ``ndc_pdf`` (palette Encre,
le panneau de gauche, deux colonnes de calcul en flux continu, poursuivies sur une page suivante si elles débordent).

PAGE 1 (spec § 16, cahier § 5) :
- le titre : les PHRASES des opérations (api_web/biblio_sections_phrases.titre, celles du volet Opérations : R2) ;
- le panneau : le CROQUIS coté, peint depuis la SCÈNE commune à l'écran et à la note (rdm/section_scene.scene : la même
  géométrie que le calcul — matière exacte en grisé, axes, O, G, outils numérotés ② ②′ ②″, fibres et leur distance v à G,
  la fibre d'origine enlevée, les cotes du document) ; dessous, les RÉSULTATS et les MODULES, écrits comme à l'écran ;
- les colonnes : 1 hypothèses (celles qui changent le résultat, avec leur effet quand le moteur sait le chiffrer), 2 les
  opérations (phrase et effet réel ; « déjà vide » : rien n'est compté deux fois), 3 les aires et les centres de chaque
  zone, puis G, 4 Huygens-Steiner (un tableau par axe : inertie propre, transfert, total), 5 les fibres, v et W des quatre
  côtés (et des axes principaux si la flexion est couplée), W_pl, 6 la torsion (ou la raison du moteur), 7 le contrôle
  INDÉPENDANT (forme fermée et convergence du polygone fin, rdm/section_controle).
  Chaque valeur importante : la formule, les chiffres remplacés, le résultat et l'unité.
ANNEXES : A1 le tableau complet des opérations (une ligne par copie), A2 la frontière exacte (chaque arête, ses
coordonnées, son arc, sa contribution aux intégrales de Green) et le passage aux inerties, A3 le contrôle indépendant en
entier (chaque finesse, chaque grandeur, Richardson, forme fermée).

RIEN n'est calculé ici (R3) : chaque nombre imprimé est un nombre du moteur (rdm/section_libre.calculer_modele, le
tableau par opération, section_controle.controler, geometrie_plane.integrales), choisi et formaté ; les variantes
d'une hypothèse (une largeur d'entaille lue en corde au lieu de l'arc) sont des calculs du moteur sur le document
voisin (rdm/section_cotes.choisir). Bibliothèque standard, reportlab et ndc_pdf : rien d'autre (la note se fait dans le
navigateur, avec le paquet de la note du site) ; seules les polices du kit (Carlito, Poppins, DejaVu Sans).

    pdf(document, infos=None) -> bytes                 la note (ValueError si la section ne peut pas partir en note)
    fichier(document, infos=None) -> {nom, type, base64}   ce que la réponse « editeur » porte quand quoi = « note_pdf »
    rendre(document, infos=None) -> (bytes, prep)      la note et ce qu'elle a imprimé (la scène du croquis, les textes)
"""
import base64
import math
import os
import tempfile
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ndc_pdf import data as ndc_data
from ndc_pdf import riche as RI
from ndc_pdf.fonts import register_all, string_width
from ndc_pdf import kit as K
from ndc_pdf.kit import Doc, Frame, mix, table
from ndc_pdf.styles import Encre
from ndc_pdf import charte as CHARTE
from rdm import geometrie_plane as GP
from rdm import section_caracteristiques as SCA
from rdm import section_controle as SCO
from rdm import section_cotes as SC
from rdm import section_libre as SL
from rdm import section_scene as SS

from . import biblio_sections_phrases as PH

TITRE = "Section quelconque"
TITRE_NOTE = "Note de calcul — Section quelconque"
TITRE_MIN = 10.5                          # pt : le titre de la planche ne descend pas plus bas (puis il s'écourte)
PX = 6.2                                  # pt : le corps des étiquettes du croquis
POLICE = CHARTE.TEXTE
PAPIER_MM = 25.4 / 72.0                   # mm de papier par pt : l'échelle du croquis est un rapport normalisé 1:N
BANDE_ECHELLE = 9.0                       # pt : la bande sous le croquis où s'écrit l'échelle
COTES_FIBRES = ("haut", "bas", "droite", "gauche")
AXES_FIBRES = {"haut": ("y", "z"), "bas": ("y", "z"), "droite": ("z", "y"), "gauche": ("z", "y")}
NOMS_FIBRES = {"haut": "haut", "bas": "bas", "droite": "droite", "gauche": "gauche", "1+": "1+", "1-": "1−", "2+": "2+", "2-": "2−"}
CAS_FERMES = {"tube_entaille": "anneau moins secteurs de couronne (intégrales polaires)",
              "pieces_simples": "pièces simples séparées (formes fermées et Huygens-Steiner)",
              "rectangles_alignes": "grille exacte des rectangles alignés",
              "profil_entier": "valeurs du catalogue (congés en segments)"}
GRIS = "#D4D7DD"                          # la matière
FIN = 0.35                                # pt : les traits fins (rappels, axes)
SYMBOLES_TORSION = {"It": "$I_t$", "Iw": "$I_w$", "Av": "$A_{v,y}$ ; $A_{v,z}$"}     # (l'écran : biblio_sections_resultats)


class Planche(Encre):
    """Le style des notes du site (palette Encre) ; la planche se POURSUIT sur une page suivante quand ses colonnes
    débordent (jamais une troisième colonne, jamais une note tronquée). Le titre de la planche (« Section quelconque —
    <les phrases> ») prend la taille qui le fait tenir sur sa ligne (``sec["taille_titre"]``, 14 pt au plus) : le kit
    l'écrit à 14 pt, son appel est repris à la volée, rien d'autre ne change."""
    planche_suite = True

    def _page_planche(self, d, doc, sec, ms, suite=False):
        taille = sec.get("taille_titre") or 14.0
        if taille >= 14.0:
            return super()._page_planche(d, doc, sec, ms, suite)
        tete = f"{sec['poutre']} — "
        t0 = d.t

        def t(x, y, s, f, size, col, align="left", track=0.0):
            if size == 14 and isinstance(s, str) and s.startswith(tete):
                size = taille
            return t0(x, y, s, f, size, col, align, track)
        d.t = t
        try:
            return super()._page_planche(d, doc, sec, ms, suite)
        finally:
            del d.t


S0 = Planche()
COL_W = (841.89 - 2 * S0.margin - S0.coupe_w - S0.gap - S0.col_gap) / S0.n_cols     # la largeur d'une colonne de calcul


# ================================================================================================ ce que la note imprime
def preparer(document: Dict) -> Dict:
    """Le calcul (une fois) et tout ce que la note imprime : le résultat et le contrôle indépendant, le modèle, les cotes,
    les lignes du volet Opérations, les nombres des résultats, les textes de la scène, les variantes des hypothèses.
    ValueError quand la section ne peut pas partir en note (le signalement bloquant du moteur, dit en clair)."""
    r, m = SL.calculer_modele(document)
    # la note parle en mm, quelle que soit l'unité de la saisie (elle ne change que la saisie et l'affichage de l'écran) :
    # les phrases, les cotes du croquis et les tableaux disent la même unité, celle des hypothèses (« longueurs en mm »)
    doc = dict(m.document, unite="mm")
    if not r.get("ok") or not r.get("note_possible"):
        bloquants = [s for s in r.get("signalements") or () if s.get("niveau") == "bloquant"]
        raison = PH.message(bloquants[0], doc) if bloquants else "la section est vide"
        raise ValueError(f"La note n'est pas possible : {raison}")
    r["controle"] = SCO.controler(document, r)
    cotes = SC.cotes(m)
    return {"document": doc, "resultat": r, "modele": m, "cotes": cotes, "lignes": PH.lignes(doc, r, cotes),
            "valeurs": PH.resultats(r), "textes": PH.textes_scene(doc, r, cotes), "variantes": _variantes(doc, r),
            "titre": PH.titre(doc, r, cotes)}


def _variantes(doc: Dict, r: Dict) -> List[Dict]:
    """Pour chaque entaille : la même section, sa largeur lue dans l'autre mesure (corde au lieu d'arc, ou l'inverse),
    calculée par le MOTEUR sur le document voisin — l'effet chiffré de l'hypothèse « largeur mesurée sur l'arc »."""
    out = []
    for o in doc["objets"]:
        f = o["forme"]
        if f.get("type") != "entaille":
            continue
        autre = "corde" if f.get("mesure", "arc") == "arc" else "arc"
        try:
            rv = SL.calculer(SC.choisir(doc, f"{o['id']}:largeur", "mesure", autre))
        except Exception:                               # (une variante impossible n'est pas une hypothèse à chiffrer)
            continue
        if rv.get("ok"):
            out.append({"objet": o["id"], "mesure": autre, "A": rv["A"], "ecart": rv["A"] / r["A"] - 1.0})
    return out


# ================================================================================================ petits outils
def _cm(x: float, nd: int = 4) -> str:
    """Une longueur du moteur (mm) écrite en cm, pour les formules en cm⁴ / cm = cm³."""
    return PH.nombre(x / 10.0, nd)


def _par(s: str) -> str:
    """Un facteur négatif entre parenthèses, dans un produit."""
    return f"({s})" if s.startswith(PH.MOINS) else s


def _somme(termes: Sequence[Tuple[float, str]]) -> str:
    """Une somme écrite : le premier terme avec son signe, les suivants « + » ou « − » (le terme est déjà écrit, sans
    son signe pour les suivants)."""
    out = ""
    for k, (signe, t) in enumerate(termes):
        if k == 0:
            out = (PH.MOINS if signe < 0 else "") + t
        else:
            out += (r" − " if signe < 0 else " + ") + t
    return out or "0"


def _u(u: str) -> str:
    return r" \u{" + u + "}"


def _e(label: Optional[str], membres: Sequence[str], resultat: str) -> Tuple:
    """Une substitution du kit : « symbole = formule = chiffres = résultat unité »."""
    return ("e", label, [m for m in membres if m], resultat)


def _puissance(x: Optional[float]) -> str:
    """Un écart relatif : « 5,2·10⁻⁴ », « < 10⁻¹⁵ »."""
    if x is None:
        return "—"
    if x < 1e-15:
        return "< 10⁻¹⁵"
    e = int(math.floor(math.log10(x)))
    m = x / 10.0 ** e
    if round(m, 1) >= 10.0:
        m, e = m / 10.0, e + 1
    sup = str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{PH.nombre(m, 1)}·10{sup}"


def _aretes(dicts: Sequence[Dict]) -> List:
    """Les arêtes du moteur (rdm/geometrie_plane) depuis leur forme écrite (le résultat, la scène)."""
    out = []
    for d in dicts:
        if d["type"] == "segment":
            out.append(GP.Segment(d["de"], d["a"]))
        else:
            out.append(GP.Arc(d["centre"], d["rayon"], math.radians(d["debut"]), math.radians(d["balayage"]), d["de"], d["a"]))
    return out


# ================================================================================================ le croquis (la scène)
class Toile:
    """La scène (mm, repère de la section) posée dans un cadre du PDF (pt) : x vers la droite, y vers le haut."""

    def __init__(self, sc: Dict, x0: float, y0: float):
        self.sc, self.x0, self.y0 = sc, x0, y0
        self.s, self.vue = sc["echelle"], sc["boite"]

    def p(self, q) -> Tuple[float, float]:
        return self.x0 + (q[0] - self.vue[0]) / self.s, self.y0 + (q[1] - self.vue[2]) / self.s

    def chemin(self, c, aretes: Sequence[Dict], neuf: bool = True):
        """Ajoute au chemin ``c`` les arêtes (segments et arcs exacts, chaque arc en Bézier de 30° au plus)."""
        for k, e in enumerate(aretes):
            if k == 0 and neuf:
                c.moveTo(*self.p(e["de"]))
            if e["type"] == "segment":
                c.lineTo(*self.p(e["a"]))
                continue
            n = max(1, int(math.ceil(abs(e["balayage"]) / 30.0)))
            da = math.radians(e["balayage"]) / n
            t = math.radians(e["debut"])
            cy, cz, r = e["centre"][0], e["centre"][1], e["rayon"]
            kk = 4.0 / 3.0 * math.tan(da / 4.0)
            for _ in range(n):
                a0, a1 = t, t + da
                p0 = (cy + r * math.cos(a0), cz + r * math.sin(a0))
                p3 = (cy + r * math.cos(a1), cz + r * math.sin(a1))
                p1 = (p0[0] - kk * r * math.sin(a0), p0[1] + kk * r * math.cos(a0))
                p2 = (p3[0] + kk * r * math.sin(a1), p3[1] - kk * r * math.cos(a1))
                c.curveTo(*self.p(p1), *self.p(p2), *self.p(p3))
                t = a1
        return c


def _trait(d, toile: Toile, aretes: Sequence[Dict], col, lw: float, dash=None) -> None:
    if not aretes:
        return
    cv = d.c
    cv.saveState()
    cv.setStrokeColor(mix(col, col, 0))
    cv.setLineWidth(lw)
    if dash:
        cv.setDash(*dash)
    cv.drawPath(toile.chemin(cv.beginPath(), aretes), stroke=1, fill=0)
    cv.restoreState()


def _tiques(d, toile: Toile, seg: Dict, col, lw: float = 0.45, l: float = 2.2) -> None:
    """Les deux tiques obliques (45°) des bouts d'une ligne de cote droite."""
    a, b = toile.p(seg["de"]), toile.p(seg["a"])
    n = math.hypot(b[0] - a[0], b[1] - a[1])
    if n <= 0.0:
        return
    u = ((b[0] - a[0]) / n, (b[1] - a[1]) / n)
    t = ((u[0] - u[1]) * 0.7071 * l, (u[1] + u[0]) * 0.7071 * l)
    for q in (a, b):
        d.line(q[0] - t[0], q[1] - t[1], q[0] + t[0], q[1] + t[1], col, lw)


def etiquettes_note(sc: Dict) -> List[Dict]:
    """Les étiquettes de la scène que le croquis de la note écrit : celles du repos (cotes du document, numéros, G, O,
    axes) et les explications des quatre fibres (v, fibre d'origine), que la scène de la note (``note=True``) a posées
    ensemble, sans chevauchement ; une étiquette sans place n'est pas écrite (le texte de la note dit tout)."""
    return [e for e in sc["etiquettes"] if e["place"] and (e["groupe"] == "repos" or (
        e["groupe"].startswith("explication:W:") and e["groupe"].split(":")[-1] in COTES_FIBRES and not e["cle"].startswith("ecart:")))]


def croquis(prep: Dict) -> Callable:
    """Le dessinateur du panneau (le contrat ``dessin(d, x, y, w, h, S)`` du kit) : la scène commune, calculée pour ce
    cadre (pt) et ce corps de texte, à un rapport normalisé 1:N ; ce qui est peint est gardé dans ``prep`` (« scene »,
    « toile », « etiquettes ») : tests/test_api_web_biblio_sections_note.py le relit dans le PDF."""
    r, doc, m, cotes, textes = prep["resultat"], prep["document"], prep["modele"], prep["cotes"], prep["textes"]

    def dessin(d, x, y, w, h, S):
        tailles = {k: [string_width(t, POLICE, PX) + 2.0 * SS.BOURRAGE * PX, SS.HAUTEUR * PX] for k, t in textes.items()}
        hh = h - BANDE_ECHELLE
        sc = SS.scene(m, r, cotes, textes=tailles, cadre=(w, hh), px=PX, papier_mm=PAPIER_MM, note=True)
        toile = Toile(sc, x, y + BANDE_ECHELLE)
        prep.update({"scene": sc, "toile": toile, "cadre_croquis": (x, y + BANDE_ECHELLE, w, hh)})
        cv = d.c
        encre, gris = S.ink, S.mut
        # tout le croquis est tenu dans son cadre (la chute d'une coupe, une droite de coupe sortent de la vue entière)
        cv.saveState()
        cadre = cv.beginPath()
        cadre.rect(x, y + BANDE_ECHELLE, w, hh)
        cv.clipPath(cadre, stroke=0, fill=0)
        # les pièces entières (en pointillé fin : la chute d'une coupe se voit), les outils (en tirets), la matière
        for pi in sc["pieces"]:
            for c in pi["contours"]:
                _trait(d, toile, c, gris, 0.3, ([0.6, 1.4], 0))
        for o in sc["outils"]:
            if o.get("contours"):
                for c in o["contours"]:
                    _trait(d, toile, c, gris, 0.5, ([2.2, 1.4], 0))
            elif o.get("droite"):
                a, b = toile.p(o["droite"]["de"]), toile.p(o["droite"]["a"])
                d.line(a[0], a[1], b[0], b[1], encre, 0.5, ([4.0, 1.5, 1.0, 1.5], 0))
        if sc["matiere"]:
            cv.saveState()
            ch = cv.beginPath()
            for b in sc["matiere"]:
                toile.chemin(ch, b["aretes"])
                ch.close()
            cv.setFillColor(mix(GRIS, GRIS, 0))
            cv.setStrokeColor(mix(encre, encre, 0))
            cv.setLineWidth(0.7)
            cv.drawPath(ch, stroke=1, fill=1, fillMode=0)
            cv.restoreState()
        # les axes de la section (et 1, 2 si la flexion est couplée)
        for a in sc["axes"]:
            p, q = toile.p(a["de"]), toile.p(a["a"])
            d.line(p[0], p[1], q[0], q[1], gris if a["nom"] in ("y", "z") else encre, FIN, ([6.0, 1.6, 1.0, 1.6], 0))
        # les fibres des quatre côtés : le trait, la cote v depuis l'axe de G, la fibre d'origine enlevée
        for k in COTES_FIBRES:
            f = sc["fibres"].get(k)
            if not f:
                continue
            p, q = toile.p(f["trait"]["de"]), toile.p(f["trait"]["a"])
            d.line(p[0], p[1], q[0], q[1], encre, 0.45, ([2.6, 1.6], 0))
            g0, g1 = toile.p(f["axe_G"]["de"]), toile.p(f["axe_G"]["a"])
            d.line(g0[0], g0[1], g1[0], g1[1], gris, FIN, ([0.8, 1.6], 0))
            c0, c1 = toile.p(f["cote_v"]["de"]), toile.p(f["cote_v"]["a"])
            d.line(c0[0], c0[1], c1[0], c1[1], encre, 0.45)
            _tiques(d, toile, f["cote_v"], encre)
            if f.get("origine"):
                o0, o1 = toile.p(f["origine"]["trait"]["de"]), toile.p(f["origine"]["trait"]["a"])
                d.line(o0[0], o0[1], o1[0], o1[1], gris, 0.45, ([0.7, 1.3], 0))
        # les cotes du document écrites au repos : traits, rappels, cercle de mesure
        for c in sc["cotes"]:
            if not c["repos"]:
                continue
            for m_ in c["mesure"]:
                _trait(d, toile, [m_], gris, FIN, ([0.7, 1.3], 0))
            for rp in c["rappels"]:
                a, b = toile.p(rp["de"]), toile.p(rp["a"])
                d.line(a[0], a[1], b[0], b[1], encre, 0.3)
            for t in c["traits"]:
                _trait(d, toile, [t], encre, 0.45)
                if t["type"] == "segment" and c["sorte"] in ("entraxe", "hauteur", "decalage", "coupe", "position", "corde"):
                    _tiques(d, toile, t, encre)
            if c["sorte"] in ("arc", "corde"):
                for q in c["points"]:
                    pq = toile.p(q)
                    cv.setFillColor(mix(encre, encre, 0))
                    cv.circle(pq[0], pq[1], 0.9, stroke=0, fill=1)
        # G
        if sc["G"]:
            gx, gy = toile.p(sc["G"])
            cv.saveState()
            cv.setStrokeColor(mix(encre, encre, 0))
            cv.setFillColor(mix("#FFFFFF", "#FFFFFF", 0))
            cv.setLineWidth(0.6)
            cv.circle(gx, gy, 2.4, stroke=1, fill=1)
            cv.line(gx - 3.6, gy, gx + 3.6, gy)
            cv.line(gx, gy - 3.6, gx, gy + 3.6)
            cv.restoreState()
        # les étiquettes, à leur place (fond blanc : le texte coupe les traits qu'il croise)
        retenues = etiquettes_note(sc)
        prep["etiquettes"] = retenues
        for e in retenues:
            txt = textes.get(e["cle"])
            if not txt:
                continue
            b0, b1 = toile.p((e["boite"][0], e["boite"][2])), toile.p((e["boite"][1], e["boite"][3]))
            if e.get("filet"):
                f0, f1 = toile.p(e["filet"][0]), toile.p(e["filet"][1])
                d.line(f0[0], f0[1], f1[0], f1[1], encre, 0.3)
            d.box(b0[0], b0[1], b1[0] - b0[0], b1[1] - b0[1], fill="#FFFFFF")
            cx, cy = toile.p(e["centre"])
            col = gris if e["cle"].startswith(("n:", "origine:")) else encre
            d.t(cx, cy - 0.34 * PX, txt, POLICE, PX, col, "center")
        cv.restoreState()
        # l'échelle
        rapport = sc.get("rapport")
        if rapport:
            d.t(x + w, y + 1.5, f"1:{PH.longueur(rapport)} · mm", POLICE, 6.0, gris, "right")
    return dessin


# ================================================================================================ la page 1
def _blocs(prep: Dict) -> List[Tuple[str, List[Tuple]]]:
    """Le panneau, sous le croquis : les RÉSULTATS et les MODULES, écrits comme à l'écran (api_web/biblio_sections_phrases
    .resultats : une source)."""
    r, v = prep["resultat"], prep["valeurs"]
    res = [("Aire", "A", v["A"], "cm²"), ("Masse", "", v["masse"], "kg/m"), ("Poids", "", v["poids"], "kN/m"),
           ("Centre", "G", v["G"], "mm"), ("", "I_y", v["Iy"], "cm⁴"), ("", "I_z", v["Iz"], "cm⁴"), ("", "I_{yz}", v["Iyz"], "cm⁴"),
           ("", "I_{p,G}", v["Ip"], "cm⁴"), ("", "i_y", v["iy"], "mm"), ("", "i_z", v["iz"], "mm")]
    if _couplee(r):
        res[7:7] = [("", "I_1", v["I1"], "cm⁴"), ("", "I_2", v["I2"], "cm⁴"), ("", "α", v["alpha"], "°")]
    ws = {k: r["fibres"][k]["W"] for k in COTES_FIBRES if r["fibres"].get(k) and r["fibres"][k]["W"] is not None}
    wmin = min(ws.values()) if ws else None
    mods = []
    for k in COTES_FIBRES:
        if k in ws:
            mods.append((k.capitalize() + (" · min" if abs(ws[k] - wmin) <= 1e-9 * wmin else ""), "W_{el," + AXES_FIBRES[k][0] + "}",
                         v[f"W:{k}"], "cm³"))
    if _couplee(r):
        for k in ("1+", "1-", "2+", "2-"):
            if r["fibres"].get(k) and r["fibres"][k]["W"] is not None:
                mods.append((f"Axe {NOMS_FIBRES[k]}", "W_{el," + k[0] + "}", v[f"W:{k}"], "cm³"))
    if "Wpl_y" in v:
        mods += [("", "W_{pl,y}", v["Wpl_y"], "cm³"), ("", "W_{pl,z}", v["Wpl_z"], "cm³")]
    mods.append(("Torsion", "I_t", v["It"], "cm⁴" if v["It"] != "—" else ""))
    return [("RÉSULTATS", res), ("MODULES", mods)]


def _couplee(r: Dict) -> bool:
    return abs(r["Iyz"]) > SS.SEUIL_COUPLAGE * (r["Iy"] + r["Iz"])


def _hypotheses(prep: Dict) -> List[Tuple]:
    """Les hypothèses qui changent le résultat, et leur effet quand le moteur le chiffre."""
    r, doc = prep["resultat"], prep["document"]
    angles = any(o["forme"].get("type") in ("entaille", "demi_plan", "secteur") or float(o.get("rot") or 0.0) or
                 (o.get("repeter") or {}).get("type") == "polaire" for o in doc["objets"])
    items = [("pr", f"Section homogène, $ρ$ = {PH.nombre(r['rho'], 0)} kg/m³ ; frontière exacte (segments et arcs) ; "
                    "y vers la droite, z vers le haut, origine O" + (" ; angles depuis +y, sens trigonométrique" if angles else "")
                    + " ; longueurs en mm.")]
    par_id = {o["id"]: o for o in doc["objets"]}
    for var in prep["variantes"]:
        o = par_id[var["objet"]]
        f = o["forme"]
        c = next((x for x in prep["cotes"] if x["cle"] == f"{o['id']}:largeur"), None)
        rayon = f.get("rayon", "ext")
        ou = {"ext": "l'arc extérieur", "moy": "l'arc moyen", "int": "l'arc intérieur"}.get(rayon, "l'arc")
        if f.get("mesure", "arc") == "corde":
            ou = ou.replace("l'arc", "la corde de l'arc")
        rr = f" (R {PH.longueur(c['rayon'])})" if c is not None and c.get("rayon") else ""
        signe = "+" if var["ecart"] >= 0 else PH.MOINS
        items.append(("pr", f"Largeur de {PH.numero(o['id'])} mesurée sur {ou}{rr}, flancs {PH.FLANCS.get(f.get('flancs', 'radiaux'))} ; "
                            f"en {var['mesure']} : A = {PH.aire(var['A'])} cm² ({signe}{PH.nombre(abs(var['ecart']) * 100.0, 3)} %)."))
    if _couplee(r):
        items.append(("pr", f"Flexion couplée ($I_{{yz}}$ ≠ 0) : axes principaux 1 et 2, α = {prep['valeurs']['alpha']}° depuis +y."))
    for s in r.get("signalements") or ():
        if s.get("code") in ("lien_rompu", "lien_indefini", "donnee_invalide", "cible_absente"):
            items.append(("pr", PH.message(s, doc)))
    return items


def _operations(prep: Dict) -> List[Tuple]:
    """Le volet Opérations de l'écran : la phrase de chaque opération et son effet réel (une source : R2)."""
    w = COL_W
    cols = [("", 16.0, "left"), ("Opération", w - 16.0 - 62.0, "left"), ("Effet", 62.0, "right")]
    lignes = []
    for li in prep["lignes"]:
        # l'effet : l'aire comptée dans sa colonne ; ce qui n'a pas compté (« 2,20 hors matière ») suit la phrase
        aire_, _, reste = li["effet"]["texte"].partition(" · ")
        lignes.append([("lab", li["numero"]), ("lab", li["texte"] + (f" — {reste}" if reste else "")), ("num", aire_)])
    lignes.append([("lab", ""), ("lab", "section", True), ("num", PH.aire(prep["resultat"]["A"]) + PH.NBSP + "cm²", True)])
    return [("tab", cols, lignes)]


def _copies(r: Dict) -> List[Dict]:
    """Les zones du tableau par opération, une par copie qui a compté (les sans-effet n'y sont pas : rien ne compte
    deux fois)."""
    return [li for op in r["operations"] for li in op["copies"] if li["effet"] != "sans_effet"]


def _zones(prep: Dict) -> List[Tuple]:
    """Les aires et les centres de chaque zone ajoutée (+) ou enlevée (−), puis G par les moments statiques."""
    r = prep["resultat"]
    zs = _copies(r)
    w = COL_W
    cols = [("", 20.0, "left"), ("$A_i$ (cm²)", (w - 20.0) / 3, "right"), ("$y_i$ (mm)", (w - 20.0) / 3, "right"),
            ("$z_i$ (mm)", (w - 20.0) / 3, "right")]
    lignes = [[("lab", PH.numero(z["objet"], z["copie"])), ("num", PH.aire(z["A"], 4)), ("num", PH.nombre(z["y"], 3)),
               ("num", PH.nombre(z["z"], 3))] for z in zs]
    lignes.append([("lab", "Σ", True), ("num", PH.aire(r["A"], 4), True), ("num", ""), ("num", "")])
    items = [("tab", cols, lignes)]
    A = PH.aire(r["A"], 4)
    for ax, cle in (("y", "yG"), ("z", "zG")):
        termes = [(1.0 if z["A"] >= 0 else -1.0, f"{PH.aire(abs(z['A']), 4)} \\cdot {_par(PH.nombre(z[ax], 3))}")
                  for z in zs if PH.nombre(z[ax], 3) not in ("0,000",)]
        num = _somme(termes) if termes else "0"
        items.append(_e(None, [f"{ax}_G", rf"\sum A_i {ax}_i / \sum A_i", f"({num}) / {A}" if len(termes) > 1 else f"{num} / {A}"],
                        PH.nombre(r[cle], 3) + _u("mm")))
    return items


def _huygens(prep: Dict) -> List[Tuple]:
    """Huygens-Steiner, un tableau par axe : l'inertie propre de chaque zone, son transfert au G final, leur total ; la
    somme est celle du moteur (le tableau par opération redonne les totaux : ``somme_operations``)."""
    r = prep["resultat"]
    zs = _copies(r)
    w = COL_W
    items = []
    for I, prop, tr, tot, d_ in (("I_y", "Iy", "Iy_transfert", "Iy_G", "z"), ("I_z", "Iz", "Iz_transfert", "Iz_G", "y")):
        sym = I.replace("I_", "")
        cols = [("", 20.0, "left"), (f"$I_{{{sym},i}}$ propre", (w - 20.0) / 3, "right"),
                (f"$A_i ({d_}_i − {d_}_G)^2$", (w - 20.0) / 3, "right"), (f"$I_{{{sym},i}}$ en G", (w - 20.0) / 3, "right")]
        lignes = [[("lab", PH.numero(z["objet"], z["copie"])), ("num", PH.inertie(z[prop])), ("num", PH.inertie(z[tr])),
                   ("num", PH.inertie(z[tot]))] for z in zs]
        lignes.append([("lab", "Σ", True), ("num", ""), ("num", ""), ("num", PH.inertie(r["Iy" if sym == "y" else "Iz"]), True)])
        items.append(("tab", cols, lignes))
        items.append(_e(None, [I, rf"\sum (I_{{{sym},i}} + A_i ({d_}_i − {d_}_G)^2)"], PH.inertie(r["Iy" if sym == "y" else "Iz"]) + _u("cm⁴")))
    items.append(_e(None, ["I_{yz}", r"\sum (I_{yz,i} + A_i (y_i − y_G)(z_i − z_G))"], PH.inertie(r["Iyz"]) + _u("cm⁴")))
    if r.get("isotrope"):
        items.append(("pr", "Inertie isotrope ($I_1$ = $I_2$) : la même inertie autour de tout axe passant par G."))
    if _couplee(r):
        v_ = prep["valeurs"]
        items.append(_e(None, ["I_{1,2}", r"\frac{I_y + I_z}{2} \pm \sqrt{(\frac{I_y − I_z}{2})^2 + I_{yz}^2}",
                               rf"\frac{{{v_['Iy']} + {v_['Iz']}}}{{2}} \pm \sqrt{{(\frac{{{v_['Iy']} − {v_['Iz']}}}{{2}})^2 + {_par(v_['Iyz'])}^2}}"],
                        f"{PH.inertie(r['I1'])} ; {PH.inertie(r['I2'])}" + _u("cm⁴")))
    return items


def _fibres(prep: Dict) -> List[Tuple]:
    """Les fibres de la frontière finale, leur distance v à G et les modules W = I / v, côté par côté ; la fibre d'origine
    quand un outil l'a enlevée (« avant : 550 · enlevée par ② ») ; W_pl par ses deux moitiés d'égales aires."""
    r, v = prep["resultat"], prep["valeurs"]
    items: List[Tuple] = []
    ws = [r["fibres"][k]["W"] for k in COTES_FIBRES if r["fibres"].get(k) and r["fibres"][k]["W"] is not None]
    wmin = min(ws) if ws else None
    for k in COTES_FIBRES:
        f = r["fibres"].get(k)
        if not f or f["W"] is None:
            continue
        flexion, coord = AXES_FIBRES[k]
        idx = 1 if coord == "z" else 0
        g = r["zG"] if coord == "z" else r["yG"]
        pos = f["point"][idx]
        label = k.capitalize()
        og = f.get("origine") or {}
        if og.get("ecart", 0.0) > 0.0:
            par = ", ".join(PH.numero(e["objet"], e["copie"]) for e in f.get("enlevee_par") or ())
            label += f" — avant {PH.longueur(og['point'][idx])}" + (f", enlevée par {par}" if par else "") + f" (recul {PH.longueur(og['ecart'])})"
        if wmin is not None and abs(f["W"] - wmin) <= 1e-9 * wmin:
            label += " — min"
        dif = f"{PH.nombre(pos, 3)} − {_par(PH.nombre(g, 3))}" if pos >= g else f"{_par(PH.nombre(g, 3))} − {_par(PH.nombre(pos, 3))}"
        items.append(_e(label, [f"v_{{{NOMS_FIBRES[k]}}}", (f"{coord}_f − {coord}_G" if pos >= g else f"{coord}_G − {coord}_f"),
                                dif], PH.nombre(f["v"], 3) + _u("mm")))
        I = "I_y" if flexion == "y" else "I_z"
        # (les chiffres remplacés portent leur unité : v en cm, à côté de v_haut en mm)
        items.append(_e(None, [f"W_{{el,{flexion},{NOMS_FIBRES[k]}}}", f"{I} / v",
                               f"{PH.inertie(r['Iy' if flexion == 'y' else 'Iz'])}{_u('cm⁴')} / {_cm(f['v'])}{_u('cm')}"], v[f"W:{k}"] + _u("cm³")))
    if _couplee(r):
        for k in ("1+", "1-", "2+", "2-"):
            f = r["fibres"].get(k)
            if not f or f["W"] is None:
                continue
            I = "I_1" if k.startswith("1") else "I_2"
            items.append(_e(None, [f"W_{{{NOMS_FIBRES[k]}}}", f"{I} / v",
                                   f"{PH.inertie(r['I1' if k.startswith('1') else 'I2'])}{_u('cm⁴')} / {_cm(f['v'])}{_u('cm')}"], v[f"W:{k}"] + _u("cm³")))
    for ax, cle, axe in (("y", "plastique_y", "z"), ("z", "plastique_z", "y")):
        p = r.get(cle)
        if not p:
            continue
        lab = f"axe d'égales aires {axe} = {PH.nombre(p['axe'], 2)} mm, A/2 = {PH.aire(p['A_dessus'])} cm² de part et d'autre"
        items.append(_e(lab, [f"W_{{pl,{ax}}}", r"S_1 + S_2", f"{PH.module(p['S_dessus'])} + {PH.module(p['S_dessous'])}"],
                        PH.module(p["Wpl"]) + _u("cm³")))
    return items


def _torsion(prep: Dict) -> List[Tuple]:
    """Torsion, gauchissement, centre et aires de cisaillement : les lignes du volet Détails (biblio_sections_phrases
    .torsion, une source) — chaque valeur avec sa méthode, ou « non calculés » UNE fois pour les grandeurs de même raison
    (sa première proposition : le pourquoi) ; l'I_t d'un treillis : la somme des pièces disjointes, écrite."""
    r = prep["resultat"]
    t = r.get("torsion") or {}
    items: List[Tuple] = []
    dite = ""                                   # (la phrase du treillis, une fois : après la somme des I_t, pas dans la raison)
    for li in PH.torsion(r, "mm"):
        nom = PH.nom_torsion(li["cles"], SYMBOLES_TORSION, li["valeur"] is not None)
        nom = nom if nom.startswith("$") else nom[:1].upper() + nom[1:]
        if li["valeur"] is None:
            raison = li["raison"].replace(f" ({dite})", "") if dite else li["raison"]
            items.append(("pr", f"{nom} : {PH.non_calcule(li['cles'])} — {raison}."))
            continue
        pieces = [p for p in t.get("pieces") or () if (p.get("It") or {}).get("valeur") is not None]
        if li["cles"] == ["It"] and len(pieces) > 1:
            termes = " + ".join(PH.inertie(p["It"]["valeur"], 3) for p in pieces)
            items.append(_e(None, ["I_t", r"\sum I_{t,i}", termes], PH.inertie(t["It"]["valeur"]) + _u("cm⁴")))
            meth = (pieces[0]["It"].get("methode") or "").split(":")[-1].strip()
            phr = dite = t.get("phrase") or ""
            items.append(("pr", " ; ".join(x for x in (f"Pièces disjointes, chacune {RI.auto(meth)}" if meth else "", phr) if x) + "."))
            continue
        items.append(("pr", f"{nom} = {li['valeur']} — {RI.auto(li['methode'] or '')}."))
    return items



def _controle(prep: Dict) -> List[Tuple]:
    """Le contrôle indépendant (rdm/section_controle) : la forme fermée quand le cas est reconnu, et la convergence du
    polygone fin (un autre chemin de code : bandes horizontales, rien de commun avec le calcul exact que les formes
    placées). Le détail complet est en annexe A3."""
    c = prep["resultat"]["controle"]
    items: List[Tuple] = []
    ff = c.get("forme_fermee")
    if ff:
        quoi = CAS_FERMES.get(ff["cas"], ff["cas"])
        vals = f"A = {PH.aire(ff['A'], 4)} cm² ; $I_y$ = {PH.inertie(ff['Iy'])} ; $I_z$ = {PH.inertie(ff['Iz'])} cm⁴" if "Iy" in ff else \
            f"A = {PH.aire(ff['A'], 4)} cm²"
        items.append(("pr", f"Forme fermée, {quoi} : {vals} ; écart au calcul exact {_puissance(ff['ecart_max'])} — "
                            + ("tenu." if ff["tenu"] else "NON TENU.")))
    poly = c.get("polygone") or {}
    lignes = poly.get("lignes") or []
    if lignes:
        w = COL_W
        cols = [("côtés / tour", 46.0, "left"), ("A", (w - 46.0) / 4, "right"), ("$I_y$", (w - 46.0) / 4, "right"),
                ("$I_z$", (w - 46.0) / 4, "right"), ("W (pire)", (w - 46.0) / 4, "right")]
        rows = []
        for li in lignes:
            e = li.get("ecarts") or {}
            wpire = max((e.get(k) or 0.0) for k in ("Wel_y_haut", "Wel_y_bas", "Wel_z_droite", "Wel_z_gauche"))
            rows.append([("lab", PH.nombre(li["n"], 0)), ("num", _puissance(e.get("A"))), ("num", _puissance(e.get("Iy"))),
                         ("num", _puissance(e.get("Iz"))), ("num", _puissance(wpire))])
        rich = poly.get("richardson") or {}
        e = rich.get("ecarts") or {}
        if e:
            wpire = max((e.get(k) or 0.0) for k in ("Wel_y_haut", "Wel_y_bas", "Wel_z_droite", "Wel_z_gauche"))
            rows.append([("lab", "Richardson", True), ("num", _puissance(e.get("A"))), ("num", _puissance(e.get("Iy"))),
                         ("num", _puissance(e.get("Iz"))), ("num", _puissance(wpire))])
        serre = " (plus serré sur un arc de moins de 45°)" if lignes[0].get("arcs_plats") else ""
        items.append(("pr", f"Polygone fin inscrit{serre}, intégré par bandes horizontales : écarts relatifs au calcul exact."))
        items.append(("tab", cols, rows))
        items.append(("pr", ("Converge (≤ " + _puissance(poly.get("seuil")) + " au plus fin) : le contrôle tient." if c.get("tenu")
                             else "Le contrôle NE TIENT PAS : à signaler au bureau.")))
    return items


def verifs(prep: Dict) -> List[Dict]:
    """Les blocs des colonnes de calcul, dans l'ordre d'une note faite à la main."""
    blocs = [("Hypothèses", _hypotheses(prep)), ("Opérations", _operations(prep)), ("Aires, centres et G", _zones(prep)),
             ("Huygens-Steiner", _huygens(prep)), ("Fibres et modules", _fibres(prep)), ("Torsion", _torsion(prep)),
             ("Contrôle indépendant", _controle(prep))]
    return [{"num": k + 1, "titre": t, "items": it, "verdicts": []} for k, (t, it) in enumerate(blocs) if it]


def _ajuster(texte: str, police: str, taille: float, largeur: float) -> str:
    """Le titre écourté pour tenir dans ``largeur`` : coupé à un MOT entier, jamais en plein mot (relecture du 07/12/2026 :
    « 250 au-dessus des centre… »), puis « … » ; les phrases entières sont au bloc 2. La coupe est celle du kit
    (``ndc_pdf.kit.fit``, au mot entier) : le relevé des gardes des notes la voit (lot DH, étape 3 ; aucune note du
    corpus ne la fait)."""
    return K.fit(texte, police, taille, largeur, mot=True)


def section(prep: Dict) -> Dict:
    """La planche de la page 1, telle que le kit la lit (``ndc_pdf.styles.Style.planche``)."""
    register_all()                                      # (les largeurs des textes se mesurent dans les polices du kit)
    blocs = _blocs(prep)
    reserve = 26 + 13 * max(len(b[1]) + 1 for b in blocs)
    # le titre tient sur sa ligne : réduit jusqu'à TITRE_MIN pt, puis seulement écourté (les phrases entières sont au bloc 2)
    place = 841.89 - 2 * S0.margin - 4
    plein = f"{TITRE} — {prep['titre']} (suite)"
    taille = min(14.0, 14.0 * place / string_width(plein, S0.f_h, 14))
    titre = prep["titre"]
    if taille < TITRE_MIN:
        taille = TITRE_MIN
        titre = _ajuster(titre, S0.f_h, taille, place - string_width(f"{TITRE} —  (suite)", S0.f_h, taille))
    return {"poutre": TITRE, "section": titre, "beton": "", "acier": "", "etat": "", "titre_coupe": "CROQUIS",
            "dessin": croquis(prep), "coupe_h": 340, "reserve": reserve, "blocs": blocs, "verifs": verifs(prep),
            "taille_titre": taille}


# ================================================================================================ les annexes
class Annexes:
    """Les pages d'annexes : l'en-tête des planches, puis des sections pleine largeur (titre, tableaux découpés de page en
    page avec leur en-tête répété, quelques lignes)."""

    def __init__(self, d: Doc, S, doc_meta: Dict):
        self.d, self.S, self.meta = d, S, doc_meta
        self.fr: Optional[Frame] = None

    def page(self) -> Frame:
        d, S = self.d, self.S
        d.new_page(S.page)
        W, H, m = d.W, d.H, S.margin
        y = H - m - 2
        d.t(m, y, self.meta.get("bureau", ""), S.f_v, 8.4, S.ink)
        d.t(W - m, y, f"{self.meta.get('date', '')} · indice {self.meta.get('indice', '')}", S.f_b, 8, S.mut, "right")
        d.t(m, y - 18, f"{TITRE} — annexes", S.f_h, 14, S.ink)
        d.line(m, y - 28, W - m, y - 28, S.ink, 1.0)
        self.fr = Frame(m, y - 38, W - 2 * m, m)
        return self.fr

    def place(self, h: float) -> Frame:
        if self.fr is None or not self.fr.fits(h):
            self.page()
        return self.fr

    def titre(self, t: str) -> None:
        fr = self.place(60)
        fr.down(self.S.title_gap + 2)
        self.d.t(fr.x, fr.y, t, self.S.f_h, self.S.s_tit, self.S.ink)
        fr.down(4)

    def ligne(self, t: str) -> None:
        S = self.S
        ms = S._ms_col(S.mut)
        n = len(RI.envelopper(t, S.f_b, S.s_lab + 0.4, ms, self.fr.w if self.fr else 780))
        fr = self.place(n * (S.s_lab + 0.4) * 1.32 + 4)
        fr.down(2)
        RI.paragraphe(self.d, fr, t, S.f_b, S.s_lab + 0.4, S.mut, ms, 1.32)

    def tableau(self, cols: Sequence[Tuple], lignes: Sequence[List[Tuple]], s_tab: float = 6.3, lead: float = 8.2) -> None:
        S = self.S
        k = 0
        while k < len(lignes):
            fr = self.place(lead * 3 + 14)
            n = max(1, int((fr.y - fr.bottom - 14) // (lead + 1.2)))
            fr.down(8)
            table(self.d, fr, cols, list(lignes[k:k + n]), S, s_tab, lead, s_ent=5.6, ms=S._ms_col)
            k += n
            if k < len(lignes):
                self.fr = None                              # la suite du tableau sur une page neuve


def _a1(an: Annexes, prep: Dict) -> None:
    """A1 · le tableau complet des opérations : une ligne par copie, propres et transferts."""
    r = prep["resultat"]
    an.titre("A1 · Tableau complet des opérations (une ligne par copie ; aires signées : + ajoutée, − enlevée)")
    W = an.fr.w
    cols = [("n°", 34.0, "left"), ("effet", 56.0, "left"), ("$A$ (cm²)", 58.0, "right"), ("$A$ propre", 56.0, "right"),
            ("non compté", 56.0, "right"), ("$y$ (mm)", 52.0, "right"), ("$z$ (mm)", 52.0, "right"),
            ("$I_y$ propre (cm⁴)", 70.0, "right"), ("$I_z$ propre", 62.0, "right"), ("$I_{yz}$ propre", 62.0, "right"),
            ("$A d_z^2$", 60.0, "right"), ("$A d_y^2$", 60.0, "right"), ("$A d_y d_z$", W - 678.0, "right")]
    rows = []
    for op in r["operations"]:
        for li in op["copies"]:
            nc = (li.get("recouvrement") or 0.0) + (li.get("deja_vide") or 0.0) + (li.get("deborde") or 0.0)
            vide = li["effet"] == "sans_effet"
            rows.append([("lab", PH.numero(li["objet"], li["copie"])), ("lab", {"ajoute": "ajoutée", "enleve": "enlevée"}.get(li["effet"], "sans effet")),
                         ("num", PH.aire(li["A"], 4)), ("num", PH.aire(li["A_propre"], 4) if li.get("A_propre") is not None else "—"),
                         ("num", PH.aire(nc, 4) if nc else "0"), ("num", "—" if vide else PH.nombre(li["y"], 3)),
                         ("num", "—" if vide else PH.nombre(li["z"], 3)), ("num", PH.inertie(li["Iy"], 4)), ("num", PH.inertie(li["Iz"], 4)),
                         ("num", PH.inertie(li["Iyz"], 4)), ("num", PH.inertie(li["Iy_transfert"], 4)), ("num", PH.inertie(li["Iz_transfert"], 4)),
                         ("num", PH.inertie(li["Iyz_transfert"], 4))])
    so = r["somme_operations"]
    rows.append([("lab", "Σ", True), ("lab", ""), ("num", PH.aire(so["A"], 4), True)] + [("num", "")] * 10)
    an.tableau(cols, rows)
    an.ligne(f"Σ des lignes = totaux du calcul exact : écart relatif {_puissance(so.get('ecart_relatif'))} (A, G, $I_y$, $I_z$, $I_{{yz}}$). "
             "« non compté » : la part d'une pièce déjà présente, d'un trou déjà vide ou hors de ses cibles.")


def _a2(an: Annexes, prep: Dict) -> None:
    """A2 · la frontière exacte : chaque arête et ce qu'elle apporte aux intégrales (Green), à l'origine O ; puis le
    passage aux inerties en G."""
    r = prep["resultat"]
    an.titre("A2 · Frontière exacte (matière à gauche du sens de parcours) et intégrales de Green à l'origine O")
    W = an.fr.w
    cols = [("arête", 40.0, "left"), ("type", 30.0, "left"), ("de (y ; z) mm", 92.0, "right"), ("à (y ; z) mm", 92.0, "right"),
            ("centre (y ; z), R", 110.0, "right"), ("début ; balayage", 70.0, "right"), ("$A$ (cm²)", 62.0, "right"),
            ("$Q_y$ (cm³)", 62.0, "right"), ("$Q_z$ (cm³)", 62.0, "right"), ("$J_{yy}$ (cm⁴)", 62.0, "right"),
            ("$J_{zz}$ (cm⁴)", W - 682.0, "right")]
    rows = []
    toutes = []
    for b, boucle in enumerate(r["frontiere"]["boucles"], 1):
        aretes = _aretes(boucle["aretes"])
        toutes += aretes
        contrib = SCA.contributions(aretes, (0.0, 0.0))
        # (lot DH, étape 4, P11, reliquat 2 — décision du bureau du 19/12/2026) la boucle en LIGNE DE GROUPE (« contour 1 »,
        # « trou 2 »), chaque arête par son seul numéro : « 1.1 … 4.4 » se lisait comme un nombre décimal
        rows.append([("lab", f"{'trou' if boucle['sens'] == 'trou' else 'contour'} {b}", True), ("lab", "")] + [("num", "")] * 9)
        for k, (e, c) in enumerate(zip(boucle["aretes"], contrib), 1):
            pt = lambda q: f"{PH.nombre(q[0], 3)} ; {PH.nombre(q[1], 3)}"        # noqa: E731
            arc = e["type"] == "arc"
            rows.append([("lab", f"{k}"), ("lab", "arc" if arc else "segment"),
                         ("num", pt(e["de"])), ("num", pt(e["a"])),
                         ("num", f"{pt(e['centre'])} ; {PH.nombre(e['rayon'], 3)}" if arc else ""),
                         ("num", f"{PH.nombre(e['debut'] % 360.0, 3)}° ; {PH.nombre(e['balayage'], 3)}°" if arc else ""),
                         ("num", PH.aire(c["A"], 4)), ("num", PH.module(c["Qy"], 3)), ("num", PH.module(c["Qz"], 3)),
                         ("num", PH.inertie(c["Jyy"])), ("num", PH.inertie(c["Jzz"]))])
    tot = dict(zip(GP.MOMENTS, GP.integrales(toutes, (0.0, 0.0))))
    rows.append([("lab", "Σ", True), ("lab", ""), ("num", ""), ("num", ""), ("num", ""), ("num", ""), ("num", PH.aire(tot["A"], 4), True),
                 ("num", PH.module(tot["Qy"], 3), True), ("num", PH.module(tot["Qz"], 3), True), ("num", PH.inertie(tot["Jyy"]), True),
                 ("num", PH.inertie(tot["Jzz"]), True)])
    an.tableau(cols, rows)
    A = PH.aire(r["A"], 4)
    an.ligne(f"$y_G$ = $Q_y$ / A = {PH.module(tot['Qy'], 3)} cm³ / {A} cm² = {_cm(r['yG'])} cm ; "
             f"$z_G$ = $Q_z$ / A = {PH.module(tot['Qz'], 3)} cm³ / {A} cm² = {_cm(r['zG'])} cm.")
    yg, zg = _par(_cm(r["yG"])), _par(_cm(r["zG"]))
    an.ligne(f"$I_y$ = $J_{{zz}}$ − A·$z_G^2$ = {PH.inertie(tot['Jzz'])} − {A} × {zg}² = {PH.inertie(r['Iy'])} cm⁴ ; "
             f"$I_z$ = $J_{{yy}}$ − A·$y_G^2$ = {PH.inertie(tot['Jyy'])} − {A} × {yg}² = {PH.inertie(r['Iz'])} cm⁴ ; "
             f"$I_{{yz}}$ = $J_{{yz}}$ − A·$y_G$·$z_G$ = {PH.inertie(tot['Jyz'])} − {A} × {yg} × {zg} = {PH.inertie(r['Iyz'])} cm⁴.")
    an.ligne("Chaque arête apporte ses intégrales exactes (la corde, plus le segment circulaire en forme fermée pour un arc) : "
             "aucun arc n'est découpé. Tolérance de longueur du modèle : "
             f"{_puissance(r['tolerance']['longueur'])} mm.")


def _a3(an: Annexes, prep: Dict) -> None:
    """A3 · le contrôle indépendant en entier : chaque finesse du polygone, chaque grandeur, Richardson, la forme fermée."""
    r = prep["resultat"]
    c = r["controle"]
    an.titre("A3 · Contrôle indépendant (polygone inscrit, bandes horizontales, Simpson ; forme fermée)")
    W = an.fr.w
    gr = [("A", "A (cm²)", PH.aire, 4), ("yG", "$y_G$ (mm)", PH.nombre, 3), ("zG", "$z_G$ (mm)", PH.nombre, 3),
          ("Iy", "$I_y$ (cm⁴)", PH.inertie, 2), ("Iz", "$I_z$ (cm⁴)", PH.inertie, 2), ("Iyz", "$I_{yz}$ (cm⁴)", PH.inertie, 2),
          ("Wel_y_haut", "W haut (cm³)", PH.module, 2), ("Wel_y_bas", "W bas", PH.module, 2), ("Wel_z_droite", "W droite", PH.module, 2),
          ("Wel_z_gauche", "W gauche", PH.module, 2)]
    w0 = 96.0
    cols = [("", w0, "left")] + [(t, (W - w0) / len(gr), "right") for _, t, _, _ in gr]
    rows = [[("lab", "calcul exact", True)] + [("num", f(r[k], nd), True) for k, _, f, nd in gr]]
    poly = c.get("polygone") or {}
    for li in poly.get("lignes") or ():
        rows.append([("lab", f"{PH.nombre(li['n'], 0)} côtés / tour")] + [("num", f(li.get(k), nd) if li.get(k) is not None else "—") for k, _, f, nd in gr])
        e = li.get("ecarts") or {}
        rows.append([("lab", "   écart relatif")] + [("num", _puissance(e.get(k))) for k, _, _, _ in gr])
    rich = poly.get("richardson")
    if rich:
        rows.append([("lab", "Richardson")] + [("num", f(rich.get(k), nd) if rich.get(k) is not None else "—") for k, _, f, nd in gr])
        rows.append([("lab", "   écart relatif")] + [("num", _puissance((rich.get("ecarts") or {}).get(k))) for k, _, _, _ in gr])
    ff = c.get("forme_fermee")
    if ff:
        rows.append([("lab", "forme fermée")] + [("num", f(ff[k], nd) if ff.get(k) is not None else "—") for k, _, f, nd in gr])
        rows.append([("lab", "   écart relatif")] + [("num", _puissance((ff.get("ecarts") or {}).get(k))) for k, _, _, _ in gr])
    an.tableau(cols, rows)
    if ff:
        an.ligne(f"Forme fermée : {CAS_FERMES.get(ff['cas'], ff['cas'])} — écart le plus grand {_puissance(ff['ecart_max'])}, seuil "
                 f"{_puissance(ff['seuil'])} : " + ("tenu." if ff["tenu"] else "NON TENU."))
    if poly:
        an.ligne(f"Polygone : l'écart décroît comme 1/n² (polygone inscrit) ; au plus fin, écart le plus grand {_puissance(poly.get('ecart_max'))}, "
                 f"seuil {_puissance(poly.get('seuil'))} : " + ("converge." if poly.get("converge") else "NE CONVERGE PAS."))


# ================================================================================================ la note
def rendre(document: Dict, infos: Optional[Dict] = None, chemin: Optional[str] = None) -> Tuple[bytes, Dict]:
    """La note (octets PDF) et ce qu'elle a imprimé (``preparer``, plus la scène et les étiquettes du croquis). Ce qui
    déborderait encore (une formule plus haute qu'une colonne) est REFUSÉ : jamais une note tronquée."""
    prep = preparer(document)
    infos = infos or {}
    meta = ndc_data.construire_doc({"nom_projet": infos.get("chantier") or infos.get("nom") or "", "partie": infos.get("nom") or "",
                                    "indice": str(infos.get("indice") or "A"), "date": infos.get("date") or ""},
                                   date_defaut=datetime.today().strftime("%d/%m/%Y"))
    meta["titre"] = TITRE_NOTE
    fichier_ = chemin
    if fichier_ is None:
        fd, fichier_ = tempfile.mkstemp(suffix=".pdf", prefix="note_section_")
        os.close(fd)
    try:
        S = Planche()
        sec = section(prep)
        d = S.build(fichier_, sections=[sec], doc=meta, garde=False)
        if d.warnings:
            raise ValueError("La note ne tient pas sur sa planche (" + " ; ".join(d.warnings) + ") : elle ne sort pas tronquée.")
        an = Annexes(d, S, meta)
        _a1(an, prep)
        _a2(an, prep)
        _a3(an, prep)
        d.save()
        with open(fichier_, "rb") as fh:
            octets = fh.read()
    finally:
        if chemin is None:
            try:
                os.remove(fichier_)
            except OSError:
                pass
    return octets, prep


def pdf(document: Dict, infos: Optional[Dict] = None) -> bytes:
    """La note PDF (octets) de la section du document v2."""
    return rendre(document, infos)[0]



def fichier(document: Dict, infos: Optional[Dict] = None) -> Dict:
    """Le fichier à télécharger : {"nom", "type": "application/pdf", "base64"} (le contrat des notes du site,
    api_web/note_poutre.fichier) — ce que la réponse « editeur » porte quand la requête demande « note_pdf »."""
    from . import commun as C
    octets = pdf(document, infos)
    nom = (infos or {}).get("nom")
    return {"nom": C.nom_fichier(f"Note de calcul - {nom or TITRE}", "pdf"), "type": "application/pdf",
            "base64": base64.b64encode(octets).decode("ascii")}
