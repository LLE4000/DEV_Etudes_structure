# -*- coding: utf-8 -*-
"""Note de calcul « Charges sur plancher » — DEUX pages A4 paysage, sur le
kit ``ndc_pdf`` des notes de l'application (palette Encre, mêmes marges et
mêmes polices que les notes d'assemblage).

Page 1 · CALCUL : bandeau (statut, taux maximal, famille et objet
gouvernants, taux par famille, deux lignes de données), puis trois
colonnes — le PLAN tel qu'à l'écran (peint depuis le même SVG, source
unique), la COUPE sous l'appui sélectionné et les HYPOTHÈSES du moteur ;
le tableau des ÉLÉMENTS (M_Ed, M_Rd, η_M, V_Ed, V_Rd, η_V) et celui des
CHARGES ; le tableau des VÉRIFICATIONS (plateaux, filières, effets locaux,
joints, fissuration, lignes d'hypothèse) et la CONCLUSION.

Page 2 · MÉTHODE ET DÉTAIL : les sections de ``methode.py`` (mêmes textes
que l'onglet Méthode), la BIBLIOTHÈQUE utilisée avec ses sources, le
BALAYAGE de position s'il y a un engin, ce qui reste à transcrire, et un
cartouche (cas, plancher, charges, répartiteurs, date · indice, échelle du
plan).

``warnings`` : débordements de colonne (vide si tout tient) ; la note est
d'abord composée en taille normale, puis en taille réduite si une colonne
déborde (variante « serrée »), comme les notes d'assemblage ; et, s'il y a
encore trop de lignes, celles d'un même plateau sous plusieurs appuis, puis
celles d'un même effet local, se réunissent en une, la pire (``REUNIES`` ;
24/12/2026 : le tableau passait sous la conclusion, avec sept plateaux en
bois sur une dalle, et le site refusait la note).
"""
import math
import os
import re
import tempfile
from datetime import datetime
from typing import Dict, List, Optional

from reportlab.lib.pagesizes import A4, landscape

from ndc_pdf import data as ndc_data
from ndc_pdf import riche as RI
from ndc_pdf.fonts import string_width
from ndc_pdf.kit import Doc, Frame, chip, hx, mix
from ndc_pdf.mathx import MathStyle
from ndc_pdf import releve_textes as RT
from ndc_pdf.styles import Encre
from ndc_pdf import charte as CHARTE

from . import dessin as DS
from . import ecriture as EC
from . import etat as ET
from . import methode as ME
from . import operations as OP
from . import resistances as RS
from . import verification as V
from .peintre import a_la_taille, boite_svg, peindre_svg

A4L = landscape(A4)
M, BAS, GAP = 22, 40, 12
LARG = (284, 232)                     # colonnes 1 et 2 de la page 1 ; la 3e prend le reste (282 pt)
S_TAB_H, S_DATA = 5.6, 7.0
LEAD_TAB = 8.8
TITRE = "Charges de chantier sur plancher"
TYPES = {"hourdis": "Hourdis", "dalle": "Dalle coulée en place", "predalle": "Prédalle"}
STATUTS = {"ok": ("CONFORME", "ok"), "attention": ("CONFORME · ATTENTION", "att"), "nok": ("NON CONFORME", "ko"),
           "refus": ("DONNÉES MANQUANTES", "mut")}
HORS_PERIMETRE = ("HORS PÉRIMÈTRE", "mut")
A_VERIFIER = ("À VÉRIFIER", "att")
ETATS_H = {"poses": "posés", "clavetes": "clavetés", "chapes": "chapés"}
_MANQUE = ("à renseigner", "non renseignée", "absente", "Donnée manquante")


def libelle_statut(res: Dict):
    """(libellé, couleur) de la pastille : un refus pour une donnée absente (M_Rd et V_Rd, charge par appui, f d'une
    fiche) dit « DONNÉES MANQUANTES » ; un refus d'une situation hors du modèle (prédalle sans chape durcie P-7, charge
    hors du plancher, de sa filière, au-delà des étais…) dit « HORS PÉRIMÈTRE » (audit du 28/11/2026, PL-E14)."""
    if res["statut"] == "refus" and not any(m in (res.get("message") or "") for m in _MANQUE):
        return HORS_PERIMETRE
    if res["statut"] != "nok" and res.get("a_verifier"):
        return A_VERIFIER                # une ligne non vérifiée empêche de conclure : jamais « CONFORME »
    return STATUTS[res["statut"]]


def legende(part_tranchant: float) -> str:
    """La légende du pied de page, avec la part du tranchant RETENUE (audit du 28/11/2026, F4 : « tranchant 100 % » était
    écrit en dur, même quand le calcul en prenait 70)."""
    p3 = ("tranchant 100 % sur l'élément chargé" if part_tranchant >= 1.0 else
          f"tranchant {part_tranchant * 100:.0f} % sur l'élément chargé, le reste aux voisins qui reçoivent une part de "
          "l'annexe C, sinon 100 %")
    return LEGENDE.replace("tranchant 100 % sur l'élément chargé", p3)
FAMILLES = OP.FAMILLES_SITE
LEGENDE = ("Flexion et tranchant : efforts de calcul γ_G·G + γ_Q·Q contre les résistances de calcul du catalogue (nature Rd), "
           "ou efforts de service contre les valeurs admissibles (nature service) ; tranchant 100 % sur l'élément chargé.")
NOTATIONS = ("M_Ed, V_Ed : efforts sollicitants · M_Rd, V_Rd : résistances · η : taux · E, R : effet et résistance d'une ligne · "
             "P : charge de service par appui, φ : coefficient dynamique · a, b : semelle · c : bande plastique (EN 1993-1-8 §6.2.5).")
# (l'écran, ``api_web/note_cas.py``, ne connaît une variante que par son k : les deux dernières ont la taille de « serrée », à un millième près)
VARIANTES = ((1.0, "normale"), (0.92, "serrée"), (0.919, "plateaux réunis"), (0.918, "appuis réunis"))
REUNIES = {0.919: ("plateau",), 0.918: ("plateau", "local")}          # les familles dont les lignes se réunissent, d'un appui à l'autre


def _fmt(x, nd=2) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return "∞"
    return EC.resultat(x, nd)          # (lot DH, étape 4, reliquats 16 et 38 : milliers à l'espace fine, signe « − »)


def _pct(t) -> str:
    if t is None:
        return "—"
    if isinstance(t, float) and (math.isinf(t) or math.isnan(t)):
        return "∞"
    return f"{t * 100:.0f} %"


def _g(x) -> str:
    """Une valeur SAISIE écrite telle que l'état la garde (1,4) : ``ecriture.saisie`` (lot DH, K5.3c ; « {x:g} » rattrapé
    après coup par un remplacement du point)."""
    return EC.saisie(x, 0)


A_RENSEIGNER = _MANQUE[0]    # (lot DH, étape 4, reliquat 50) l'UNE écriture d'une donnée absente dans les fiches de la note


def _src(s) -> str:
    """Une source citée dans une phrase, sans son point final (la phrase en met un : jamais « .. ») ; absente : « à
    renseigner » (reliquat 50 : une seule écriture de la donnée absente, plus « — »). Les symboles plats du texte d'un gabarit
    (« fy = 225 MPa …, γM0 = 1,00 : f = fy/γM0 ») s'y nomment avec leur indice, que la note compose comme les autres (étape 5,
    S3 point 5) ; le gabarit lui-même et l'écran ne changent pas."""
    t = str(s or "").strip().rstrip(".") or A_RENSEIGNER
    return re.sub(r"\bfy\b", "f_y", t).replace("γM0", "γ_M0")


def _valeur_unite(x, unite: str, ecrire) -> str:
    """« 235 MPa » ; une valeur absente ou illisible : « à renseigner », SANS l'unité (reliquat 50 : jamais « f — MPa »,
    jamais « — MPa »). Un nombre écrit en texte dans une fiche (« 235 ») est relu comme un nombre."""
    if isinstance(x, str):
        try:
            x = float(x.strip().replace(",", "."))
        except ValueError:
            x = None
    if x is None or isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return A_RENSEIGNER
    return f"{ecrire(x)} {unite}".strip()


def _val(x, saisie: bool = False) -> str:
    """Un nombre d'une ligne de vérification : deux décimales sous 10, une au-delà ; une valeur SAISIE (``saisie``, que le
    moteur nomme : la résistance du catalogue, M_cr, p_adm) au moins à cette précision, telle que l'état la garde."""
    if x is None:
        return "—"
    if isinstance(x, (int, float)):
        nd = 2 if abs(x) < 10 else 1
        return EC.saisie(x, nd) if saisie else _fmt(x, nd)
    return str(x)


class Calcul:
    """Tout ce que la note imprime, calculé une fois : moteur, dessins, textes."""

    def __init__(self, etat: Dict, cas: Dict):
        self.etat, self.cas = etat, cas
        self.plancher, self.charges, self.reps, self.params, self.index = ET.construire(etat, cas)
        self.res = V.verifier(self.plancher, self.charges, self.reps, self.params)
        self.avis = ET.avis(etat, cas, self.index)   # fiches d'acier au f enregistré au-dessus de la table, pièces à la même place
        self.ctx = ET.contexte_dessin(etat, cas, self.res, self.plancher, self.index)
        self.ctx["impression"] = True             # sans poignées ni invites de clic, sans halo de sélection
        self.ctx_coupe = ET.contexte_coupe(etat, cas, self.res, self.plancher, self.index) if self.index["empreintes"] else None
        self.balayage = None
        engins = [c["ref"] for c in cas["charges"] if c["type"] == "engin"]
        if engins and self.res["statut"] != "refus":
            b = V.balayer(self.plancher, self.charges, self.reps, engins[0], self.params)
            x_act = next(c["x"] for c in cas["charges"] if c["ref"] == engins[0])
            self.balayage, self.x_balayage = b, x_act
        self.taux_familles = {}
        for fam, _ in FAMILLES:
            ts = [v["taux"] for v in self.res.get("verifications", []) if v["famille"] == fam and v["taux"] is not None
                  and v["statut"] in ("ok", "attention", "nok")]
            if ts:
                self.taux_familles[fam] = max(ts)

    # --- lignes de données de l'en-tête
    def ligne_plancher(self) -> str:
        pl, p = self.cas["plancher"], self.plancher
        if pl["type"] == "hourdis":
            h = pl["hourdis"]
            ch = (f" + couche de compression {EC.saisie(h['chape']['epaisseur'] * 1e3)} mm (f_ck(t) {EC.saisie(h['chape']['fck_t'])} MPa)"
                  if h.get("chape", {}).get("oui") else "")
            typ = (h.get("type_cat") or "").split(" · ")[0] or "Hourdis"
            if not typ.lower().startswith("hourdis"):
                typ = "Hourdis " + typ
            # les résistances RETENUES par le calcul (avec chape si elle est admise, P-17) et leurs noms selon la nature
            # (audit du 28/11/2026, F12 : la note imprimait M_Rd nu quand le calcul retenait M_Rd avec chape)
            rh = RS.resistance_hourdis(p, self.params.gamma_G, self.params.gamma_Q)
            _, lm, _, lv = ME.libelles_efforts("hourdis", rh["nature"])
            avec = (" (avec chape)" if rh["M_avec_chape"] and rh["V_avec_chape"] else " (M avec chape, V nu)" if rh["M_avec_chape"]
                    else " (V avec chape, M nu)" if rh["V_avec_chape"] else "")
            # (lot DH, K5.3c : chaque valeur SAISIE relue telle que l'état la garde — « L 7,33 m » pour 7,325)
            return (f"{typ}{ch} · L {EC.saisie(pl['L'], 2)} m · {h['n_elements']}{EC.NBSP}×{EC.NBSP}{EC.saisie(h['b_element'], 2)}{EC.NBSP}m · "
                    f"h {EC.saisie(h['h'] * 1e3)} mm · {ETATS_H.get(h.get('etat', ''), h.get('etat', ''))} · {lm} {EC.saisie(rh['M_Rd'], 1)} kN·m, "
                    f"{lv} {EC.saisie(rh['V_Rd'], 1)} kN par élément ({h.get('nature', 'Rd')}){avec} · "
                    f"g {EC.saisie(h['g'], 2)} + présentes {EC.saisie(pl['q_presentes'], 2)} kN/m²")
        d = pl[pl["type"]]
        extra = f" · prédalle {EC.saisie(d['b_predalle'], 2)} m, joints {'armés' if d.get('joints_armes') else 'non armés'}" if pl["type"] == "predalle" else ""
        return (f"{TYPES[pl['type']]} · L {EC.saisie(pl['L'], 2)} m · largeur {EC.saisie(d['largeur'], 2)} m · h {EC.saisie(d['h'] * 1e3)} mm, "
                f"d {EC.saisie(d['d'] * 1e3)} mm · {d['beton']}" + (f" (f_ck(t) {EC.saisie(d['fck_t'])} MPa)" if d.get("fck_t") else "")
                + f" · A_s {EC.saisie(d['As_inf'])} mm²/m, f_yk {EC.saisie(d['fyk'])} MPa, γ_s {EC.saisie(d['gamma_s'])} "
                  f"(f_yd {EC.resultat(RS.fyd(p.fyk, p.gamma_s), 1)} MPa)"
                + extra + f" · présentes {EC.saisie(pl['q_presentes'], 2)} kN/m²")

    def ligne_charges(self) -> str:
        morceaux = []
        for c in self.cas["charges"]:
            if c["type"] == "engin":
                P = c.get("P") or {}
                morceaux.append(f"{c['ref']} {c['gabarit'].split(' · ')[0]} ({', '.join(f'{k} {EC.saisie(v)}' for k, v in P.items())} kN) "
                                f"en x {EC.saisie(c['x'], 2)}, y {EC.saisie(c['y'], 2)} m, {c.get('angle', 0)}°")
            elif c["type"] == "ponctuel":
                morceaux.append(f"{c['ref']} étançon {EC.saisie(c['P'])} kN, semelle {EC.dimension((c['a'] * 1e3, c['b'] * 1e3), 'mm')} "
                                f"en x {EC.saisie(c['x'], 2)}, y {EC.saisie(c['y'], 2)} m")
            elif c["type"] == "lineaire":
                morceaux.append(f"{c['ref']} file d'étais {EC.saisie(c['p'], 1)} kN/m sur {EC.saisie(c['longueur'], 2)} m "
                                f"en x {EC.saisie(c['x'], 2)}, y {EC.saisie(c['y'], 2)} m")
            else:
                morceaux.append(f"{c['ref']} stock {EC.saisie(c['q'], 1)} kN/m² sur {EC.dimension((c['lx'], c['ly']), 'm', 2)}")
        reps = []
        for ref, rp in self.cas["repartiteurs"].items():
            reps.append(f"{ref} : " + (rp["nom"].split(" · ")[0] if rp["type"] == "plateau" else f"filière {rp['id']}"))
        for f in self.cas.get("filieres", []):
            reps.append(f"{f['id']} = {f['nom']}{EC.NBSP}×{EC.NBSP}{EC.saisie(f['longueur'], 2)}{EC.NBSP}m")
        return ("Charges : " + (" ; ".join(morceaux) if morceaux else "aucune")
                + "   |   Répartiteurs : " + (" ; ".join(reps) if reps else "aucun"))

    # la NATURE de chaque sorte de charge, en un mot (la case du cartouche)
    NATURES = {"engin": "engin", "ponctuel": "étançon", "lineaire": "file d'étais", "surfacique": "stock"}

    def charges_courtes(self, tient) -> str:
        """La case « CHARGES » du cartouche : un libellé COURT, COMPLET, qui tient toujours dans sa case (``tient``) —
        jamais tronqué (constat de relecture du 18/12/2026 : la case coupait à 70 caractères, sans « … », la phrase des
        charges — « (P1 45, P2 50, P3 55 » sans P4 ni « kN », « y 4,80 » pour une saisie de 4,805 m). Les repères et leur
        nature quand ils tiennent (« E1 engin · T1 étançon · S1 stock ») ; sinon les repères seuls (« E1 · T1 · S1 ») ;
        sinon rien (la ligne au-dessus compte déjà les charges). La phrase entière des charges est écrite en page 1."""
        cs = self.cas["charges"]
        for libelle in (" · ".join(f"{c['ref']} {self.NATURES.get(c['type'], c['type'])}" for c in cs),
                        " · ".join(str(c["ref"]) for c in cs)):
            if libelle and tient(libelle):
                return libelle
        return ""


_ORDRE = {"nok": 4, "non_verifie": 3, "attention": 2, "ok": 1, "info": 0}


def _grouper(verifs: List[Dict]) -> List:
    """Une ligne par (famille, objet, charge d'origine) : les empreintes d'une
    charge linéaire ou surfacique discrétisée (« S1.17 »), ou les éléments
    sous une filière (« F1 · HEB 140→H2 »), donnent UNE ligne, la pire —
    sinon un stock de 32 empreintes écrivait 96 lignes d'effets locaux."""
    groupes: Dict = {}
    ordre: List = []
    for v in verifs:
        tete, _, reste = v["objet"].partition(" sous ")
        nom_groupe = v["objet"]
        if reste:
            ref = reste
            while True:                                 # S1.3.7 → S1 ; F1.4 → F1
                base = ref.rsplit(".", 1)
                if len(base) == 2 and base[1].isdigit():
                    ref = base[0]
                else:
                    break
            if "→" in ref:
                ref = ref.split("→")[0]
            cle = (v["famille"], tete, ref, v.get("critere"))
            nom_groupe = f"{tete} sous {ref}"
        else:
            # sans « sous », chaque ligne est une vérification distincte (flexion d'une filière ET son
            # ressort qui tire, par exemple) : jamais fusionnée
            cle = (v["famille"], v["objet"], v["methode"], len(ordre))
        if cle not in groupes:
            groupes[cle] = [v, 1]
            ordre.append(cle)
        else:
            g = groupes[cle]
            g[1] += 1
            a, b = g[0], v
            pire = (_ORDRE.get(b["statut"], 0), b["taux"] if b["taux"] is not None else -1.0) > \
                   (_ORDRE.get(a["statut"], 0), a["taux"] if a["taux"] is not None else -1.0)
            g[0] = dict(b if pire else a, objet=nom_groupe)
    return [(groupes[c][0], groupes[c][1]) for c in ordre]


def _reunir(lignes: List, familles) -> List:
    """Les lignes de ``_grouper``, celles de ces ``familles`` réunies d'un appui à l'autre : une par nature (« poinçonnement »), ou par plateau,
    la pire, nommée par SON appui et comptée (« ×7 ») — une bande c, sans taux, par sa plus petite part du bord."""
    def rang(v):
        return (_ORDRE.get(v["statut"], 0), v["taux"] if v["taux"] is not None else -1.0, -v["E"] / v["R"] if v["statut"] == "info" and v["R"] else 0.0)
    out: List = []
    place: Dict = {}
    for v, n in lignes:
        tete, sous, _ = v["objet"].partition(" sous ")
        cle = (v["famille"], tete, v.get("critere")) if sous and v["famille"] in familles else len(out)
        if cle in place:
            w, m = out[place[cle]]
            out[place[cle]] = (v if rang(v) > rang(w) else w, m + n)
        else:
            place[cle] = len(out)
            out.append((v, n))
    return out


class _Textes:
    """Les textes des deux pages, leurs symboles indicés COMPOSÉS (lot DH, étape 5, S3 point 5 ; règle : l'indice d'une
    grandeur s'écrit dans la note comme l'écran l'écrit) : « M_Ed », « W_el », « t_y » que le moteur et la méthode
    écrivent s'impriment en symboles avec leur indice (``ndc_pdf.riche.auto``) — avant, avec leur tiret bas. Un texte
    replié suit LA règle des coupures du texte riche (× + − ouvrent la ligne suivante), comme les notes du béton, du bois
    et du garde-corps."""

    def ms(self, col) -> MathStyle:
        """Le style mathématique d'un texte de la couleur ``col`` : symboles en italique, mots et nombres en romain."""
        st = self._ms.get(str(col))
        if st is None:
            st = MathStyle(var=CHARTE.ITALIQUE, rom=CHARTE.TEXTE, num=CHARTE.TEXTE, op=CHARTE.TEXTE, ink=hx(col), accent=hx(self.S.acc),
                           rule=hx(col), res=CHARTE.GRAS, res_color=hx(col), tight=0.88)
            self._ms[str(col)] = st
        return st

    def tx(self, d, x, y, s, f, size, col, align="left"):
        """Un texte d'une ligne (un en-tête de colonne, une donnée)."""
        r = RI.auto(str(s))
        if "$" in r:
            RI.texte(d, x, y, r, f, size, col, self.ms(col), align)
        else:
            d.t(x, y, s, f, size, col, align)

    def plier(self, s, f, size, largeur) -> List:
        """Les lignes d'un texte replié dans ``largeur`` (à poser par ``poser``)."""
        return RI.envelopper(RI.auto(str(s)), f, size, self.ms(self.S.ink), largeur)

    def poser(self, d, x, y, ligne, f, size, col):
        RI.dessiner(d, x, y, ligne, f, size, col, self.ms(col))


class Note(_Textes):
    """Page 1 · CALCUL."""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float = 1.0):
        self._ms: Dict = {}
        self.C, self.doc, self.k = calc, doc_meta, k
        self.S = Encre()
        self.warnings: List[str] = []
        self.s_tab = 6.5 * k
        self.s_hyp = 6.2 * k
        self.lead = LEAD_TAB * k
        self.echelle_plan = None

    # --- briques
    def titre(self, d, fr, txt):
        S = self.S
        fr.down(10)
        d.t(fr.x, fr.y, txt, S.f_v, 6.2, S.acc, track=1.3)
        fr.down(3)
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)

    def table(self, d, fr, titre, cols, lignes, note=None):
        """``cols`` : (entête, largeur, alignement) ; ``lignes`` : cellules
        (style, texte[, ok]) — styles lab (retour à la ligne), ref (petit,
        gris), num (droite), eta (droite, coloré selon ok), st (statut)."""
        S, st, lead = self.S, self.s_tab, self.lead
        self.titre(d, fr, titre)
        fr.down(8)
        xs, x = [], fr.x
        for ent, w, al in cols:
            xs.append(x)
            self.tx(d, x + (w - 3 if al == "right" else 0), fr.y, ent, S.f_b, S_TAB_H, S.mut, al)
            x += w
        fr.down(2.5)
        d.line(fr.x, fr.y, fr.x1, fr.y, S.acc, 0.5)
        for cells in lignes:
            # une cellule SEULE (« aucune charge posée ») a la largeur du tableau : elle ne se replie pas dans sa 1re colonne
            colonnes = cols if len(cells) > 1 else [("", sum(w for _e, w, _a in cols), "left")]
            rendus, n_max = [], 1
            for (ent, w, al), cell in zip(colonnes, cells):
                style, txt = cell[0], cell[1]
                if style in ("lab", "ref"):
                    size = st * 0.87 if style == "ref" else st
                    ls = self.plier(txt, CHARTE.GRAS if style == "lab" and len(cell) > 2 and cell[2] else S.f_b, size, w - 4)
                    n_max = max(n_max, len(ls))
                    rendus.append((style, ls, cell))
                else:
                    rendus.append((style, [txt], cell))
            h = lead * n_max + 1.2
            fr.down(lead - 1.8)
            y = fr.y
            for (ent, w, al), (style, ls, cell), xx in zip(colonnes, rendus, xs):
                if style == "lab":
                    f = CHARTE.GRAS if (len(cell) > 2 and cell[2]) else S.f_b
                    for i, l in enumerate(ls):
                        self.poser(d, xx, y - i * lead, l, f, st, S.ink)
                elif style == "ref":
                    for i, l in enumerate(ls):
                        self.poser(d, xx, y - i * lead, l, S.f_b, st * 0.87, S.mut)
                elif style == "num":
                    d.t(xx + w - 3, y, ls[0], S.f_b, st, S.ink, "right")
                elif style == "eta":
                    ok = cell[2]
                    gras = len(cell) > 3 and cell[3]
                    d.t(xx + w - 3, y, ls[0], CHARTE.GRAS if (gras or not ok) else S.f_b, st,
                        S.ok if ok else S.ko, "right")
                elif style == "st":
                    col = {"ok": S.ok, "att": S.att, "ko": S.ko, "mut": S.mut}[cell[2]]
                    d.t(xx + w - 3, y, ls[0], CHARTE.GRAS, st, col, "right")
            fr.down(h - (lead - 1.8))
            d.line(fr.x, fr.y + 1.5, fr.x1, fr.y + 1.5, mix(S.rule, S.ink, 0.06), 0.4)
        if note:
            for ln in self.plier(note, S.f_b, st * 0.9, fr.w):
                fr.down(st * 1.3)
                self.poser(d, fr.x, fr.y, ln, S.f_b, st * 0.9, S.mut)
        fr.down(2)

    # --- bandeau
    def replie(self, d, x, y, s, size, largeur) -> float:
        """Un texte du bandeau, replié sous sa première ligne (jamais tronqué, étape 5) : rend la ligne de base de sa
        dernière ligne."""
        S = self.S
        for i, ln in enumerate(self.plier(s, S.f_b, size, largeur)):
            y -= size * 1.3 if i else 0
            self.poser(d, x, y, ln, S.f_b, size, S.ink)
        return y

    def bandeau(self, d):
        S, C, doc = self.S, self.C, self.doc
        res, cas = C.res, C.cas
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b, 8, S.mut, "right")
        y -= 15
        d.t(M, y, TITRE + " — " + TYPES[cas["plancher"]["type"]].lower(), S.f_h, 12.5, S.ink)
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie"), "cas " + cas["nom"]) if x)
        d.t(W - M, y, ident, S.f_b, 8, S.ink, "right")
        y -= 8
        d.line(M, y, W - M, y, S.ink, 1.0)
        y -= 15
        libelle, cle = libelle_statut(res)
        col = {"ok": S.ok, "att": S.att, "ko": S.ko, "mut": S.mut}[cle]
        w = chip(d, M, y - 3.2, libelle, S.f_v, 6.6, "#FFFFFF", col)
        x = M + w + 8
        y_bas = y
        if res["statut"] == "refus":
            y_bas = self.replie(d, x, y, res["message"], 8, W - M - x)
        else:
            t1 = "η max " + _pct(res["taux_max"])
            d.t(x, y, t1, CHARTE.GRAS, 8.6, col)
            x += d.w(t1, CHARTE.GRAS, 8.6) + 5
            g = res.get("gouverne")
            t2 = f"— gouverne : {g['famille']} · {ME.nom_ligne(g)}" if g else "— aucune charge"
            pieces = []
            for fam, lab in FAMILLES:
                if fam in C.taux_familles:
                    t = C.taux_familles[fam]
                    pieces.append((lab + " ", S.f_b, S.ink))
                    pieces.append((_pct(t), CHARTE.GRAS, S.ok if t <= 1.0 else S.ko))
                    pieces.append(("   ", S.f_b, S.ink))
            wt = sum(d.w(t, f, 8) for t, f, _ in pieces)
            xr = W - M - wt
            y_bas = self.replie(d, x, y, t2, 8, xr - x - 6)
            for t, f, cc in pieces:
                d.t(xr, y, t, f, 8, cc)
                xr += d.w(t, f, 8)
        y = y_bas
        nv = res.get("non_verifies") or []
        reserves = []
        if nv:
            objets = [{"zone_fissuree": "zone fissurée ", "torsion": "torsion "}.get(v["famille"], "") + ME.a_la_francaise(v["objet"])
                      + (f" (×{n})" if n > 1 else "") for v, n in _grouper(nv)]
            reserves.append(f"{len(nv)} ligne(s) non vérifiée(s) : paramètre à transcrire ou donnée absente — " + " ; ".join(objets))
        reserves += ["À vérifier — " + a for a in C.avis]     # une fiche d'acier au f enregistré au-dessus de la table (etat.avis_materiau)
        for txt in reserves:
            y -= 10
            d.box(M + 1, y - 0.5, 4.2, 4.2, fill=S.att)
            y = self.replie(d, M + 9, y, txt, 6.8, W - 2 * M - 12)
        # le plancher, puis les charges : repliés sur toute la largeur (LA règle des coupures du kit), jamais tronqués
        # (lot DH, étape 3 : « Charges : E1 … (P1 45, P2… » s'écrit en entier) ; les colonnes commencent dessous
        y -= 12 - S_DATA * 1.4
        for txt in (C.ligne_plancher(), C.ligne_charges()):
            for ln in self.plier(txt, S.f_b, S_DATA, W - 2 * M):
                y -= S_DATA * 1.4
                self.poser(d, M, y, ln, S.f_b, S_DATA, S.ink)
        y -= 6
        d.line(M, y, W - M, y, mix(S.rule, S.ink, 0.3), 0.6)
        return y - 4

    # --- colonne 1 : plan, coupe, hypothèses
    def colonne_plan(self, d, fr):
        S, C = self.S, self.C
        lignes = []
        textes = list(C.avis) + list(C.res.get("hypotheses", []))
        for v in C.res.get("verifications", []):          # notes du moteur (P-4, P-8, P-16, chape…), une fois chacune
            if v["famille"] == "hypothese" and v["methode"] not in textes:
                textes.append(v["methode"])
        tordus = [v for v in C.res.get("verifications", []) if v["famille"] == "torsion" and v["taux"] is not None]
        textes += [ME.phrase_torsion(max(tordus, key=lambda v: v["taux"]))] if tordus else []
        for h in textes:
            lignes.extend(self.plier("• " + ME.a_la_francaise(h), S.f_b, self.s_hyp, fr.w))
        h_hyp = 13 + len(lignes) * self.s_hyp * 1.3 + 4
        h_coupe = 78 if C.ctx_coupe else 0
        dispo = fr.room() - h_hyp - 13 - (13 if C.ctx_coupe else 0) - 6
        hp = max(80.0, dispo - h_coupe)
        self.titre(d, fr, "PLAN — appuis A et B, taux par élément")
        fr.down(hp)
        self.echelle_plan = peindre_svg(d.c, a_la_taille(lambda t: DS.plan({**C.ctx, "texte": t})[0], fr.w, hp - 2), fr.x, fr.y, fr.w, hp - 2)
        if C.ctx_coupe:
            self.titre(d, fr, "COUPE SOUS L'APPUI SÉLECTIONNÉ")
            fr.down(h_coupe)
            peindre_svg(d.c, a_la_taille(lambda t: DS.coupe({**C.ctx_coupe, "k": t / 15.0}), fr.w, h_coupe - 2), fr.x, fr.y, fr.w, h_coupe - 2)
        self.titre(d, fr, "HYPOTHÈSES")
        fr.down(3)
        for l in lignes:
            fr.down(self.s_hyp * 1.3)
            self.poser(d, fr.x, fr.y, l, S.f_b, self.s_hyp, S.mut)

    # --- colonne 2 : éléments et charges
    def table_elements(self, d, fr):
        C = self.C
        els = C.res.get("elements", [])
        if not els:
            return
        unite = "kN·m/m" if C.plancher.type != "hourdis" else "kN·m"
        uv = "kN/m" if C.plancher.type != "hourdis" else "kN"
        gouv = C.res.get("gouverne") or {}
        rows = []
        tri = sorted(els, key=lambda e: -(e["taux"] if e["taux"] is not None and not math.isinf(e["taux"]) else 1e9))
        montres = tri[:12] if len(els) > 13 else els
        if len(els) > 13:
            montres = sorted(montres, key=lambda e: e["index"])
        for e in montres:
            g = e["nom"] == gouv.get("objet")
            # (la résistance du catalogue d'un hourdis est la SAISIE, que le moteur nomme « adm_saisie » ; celle d'une
            #  bande de dalle se calcule)
            adm = (lambda x: EC.saisie(x, 1)) if e.get("adm_saisie") else (lambda x: _fmt(x, 1))
            rows.append([("lab", e["nom"], g), ("num", _fmt(e["M_max"], 1)), ("num", adm(e["M_adm"])),
                         ("eta", _pct(e["taux_M"]), e["taux_M"] <= 1.0, g and e["gouverne"] == "flexion"),
                         ("num", _fmt(e["V_max"], 1)), ("num", adm(e["V_adm"])),
                         ("eta", _pct(e["taux_V"]), e["taux_V"] <= 1.0, g and e["gouverne"] == "tranchant")])
        note = None
        if len(els) > 13:
            reste = [e for e in els if e not in montres]
            note = f"+ {len(reste)} élément(s) non montrés, tous ≤ {_pct(max(e['taux'] for e in reste))}"
        w = fr.w
        lm, lmr, lv, lvr = ME.libelles_efforts(C.plancher.type, getattr(C.plancher, "nature", "service"))
        cols = [("ÉLÉMENT", 42, "left"), (f"{lm} {unite}", 38, "right"), (lmr, 32, "right"), ("η", 26, "right"),
                (f"{lv} {uv}", 36, "right"), (lvr, 32, "right"), ("η", w - 206, "right")]
        titre = "ÉLÉMENTS — flexion et tranchant" + (" (bandes d'un mètre)" if C.plancher.type != "hourdis" else "")
        self.table(d, fr, titre, cols, rows, note)

    def table_charges(self, d, fr):
        C = self.C
        rows = []
        patches = {p["ref"]: p for p in C.res.get("patches", [])}
        for c in C.cas["charges"]:
            if c["type"] == "engin":
                en = C.index["engins"][c["ref"]]
                rows.append([("lab", c["ref"], True), ("ref", c["gabarit"].split(" · ")[0] + f" · {c.get('angle', 0)}°"),
                             ("num", f"{EC.saisie(c['x'], 2)} · {EC.saisie(c['y'], 2)}"), ("num", _fmt(sum((c.get('P') or {}).values()), 0)), ("ref", "")])
                for e in en.empreintes():
                    rp = C.cas["repartiteurs"].get(e.ref)
                    rtxt = "—" if not rp else (rp["nom"].split(" · ")[0] if rp["type"] == "plateau" else f"filière {rp['id']}")
                    # (lot DH, étape 4, R8 — décision du bureau du 19/12/2026) la position de l'empreinte par la règle des
                    #  mètres : telle que saisie sur le millimètre (« 2,005 »), deux décimales si un répartiteur la calcule ;
                    #  (reliquat 15) la semelle, une dimension d'un tenant
                    rows.append([("ref", "  " + e.ref.split(".")[-1]), ("ref", f"semelle {EC.dimension((e.a * 1e3, e.b * 1e3))}, φ {_g(e.phi)}"),
                                 ("num", f"{EC.metres(e.x)} · {EC.metres(e.y)}"), ("num", EC.saisie(e.P)), ("ref", rtxt)])
            elif c["type"] == "ponctuel":
                rp = C.cas["repartiteurs"].get(c["ref"])
                rtxt = "—" if not rp else (rp["nom"].split(" · ")[0] if rp["type"] == "plateau" else f"filière {rp['id']}")
                rows.append([("lab", c["ref"], True), ("ref", f"étançon, semelle {EC.dimension((c['a'] * 1e3, c['b'] * 1e3))}, φ {_g(c.get('phi', 1.0))}"),
                             ("num", f"{EC.saisie(c['x'], 2)} · {EC.saisie(c['y'], 2)}"), ("num", EC.saisie(c["P"])), ("ref", rtxt)])
            elif c["type"] == "lineaire":
                rows.append([("lab", c["ref"], True), ("ref", f"file d'étais {EC.saisie(c['p'], 1)} kN/m × {EC.saisie(c['longueur'], 2)} m, {'en travers' if c.get('orientation', 'y') == 'y' else 'dans le sens porteur'}"),
                             ("num", f"{EC.saisie(c['x'], 2)} · {EC.saisie(c['y'], 2)}"), ("num", _fmt(c["p"] * c["longueur"], 0)), ("ref", "—")])
            else:
                rows.append([("lab", c["ref"], True), ("ref", f"stock {EC.saisie(c['q'], 1)} kN/m² sur {EC.dimension((c['lx'], c['ly']), 'm', 2)}"),
                             ("num", f"{EC.saisie(c['x0'], 2)} · {EC.saisie(c['y0'], 2)}"), ("num", _fmt(c["q"] * c["lx"] * c["ly"], 0)), ("ref", "—")])
        if not rows:
            rows = [[("ref", "aucune charge posée")]]
        w = fr.w
        cols = [("RÉF", 30, "left"), ("CHARGE", w - 30 - 46 - 34 - 56, "left"), ("x · y (m)", 46, "right"), ("P (kN)", 34, "right"),
                ("RÉPARTITEUR", 56, "left")]
        self.table(d, fr, "CHARGES — valeurs de service", cols, rows)

    # --- colonne 3 : vérifications et conclusion
    def table_verifs(self, d, fr):
        C, S = self.C, self.S
        rows = []
        # les lignes d'hypothèse (P-4, P-8, P-16, notes de chape…) vont au bloc HYPOTHÈSES de la colonne 1
        lignes = _grouper([v for v in C.res.get("verifications", [])
                           if v["famille"] != "hypothese" and not (v["famille"] in ("flexion", "tranchant") and C.plancher.type == "hourdis")])
        for v, n in _reunir(lignes, REUNIES.get(self.k, ())):
            fam = {"flexion": "flexion", "tranchant": "tranchant", "local": "local", "plateau": "plateau", "filiere": "filière",
                   "joint": "joint", "fissuration": "fissuration", "zone_fissuree": "zone fissurée"}.get(v["famille"], v["famille"])
            if n > 1:
                fam += f" ×{n}"
            u = v.get("unite", "")
            e_ = (_val(v["E"]) + (" " + u if u and v["E"] is not None else "")) if v["E"] is not None else "—"
            r_ = (_val(v["R"], v.get("R_saisie", False)) + (" " + u if u and v["R"] is not None else "")) if v["R"] is not None else "—"
            t = v["taux"]
            if v["statut"] in ("ok", "attention", "nok") and t is not None:
                der = ("eta", _pct(t), t <= 1.0, v["statut"] == "nok")
            elif v["statut"] == "nok":                      # ni résistance ni taux : les mots de l'écran, sur les deux colonnes
                r_, der = "", ("st", ME.SANS_TAUX["nok"], "ko")
            else:
                der = ("st", {"info": "info", "non_verifie": "non vérifié"}.get(v["statut"], v["statut"]),
                       "mut" if v["statut"] == "info" else "att")
            objet = ME.nom_ligne(v) + (" (la pire)" if n > 1 else "")
            rows.append([("ref", fam), ("lab", objet), ("num", e_), ("num", r_), der])
        if not rows:
            rows = [[("ref", "—"), ("ref", "aucune ligne"), ("ref", ""), ("ref", ""), ("ref", "")]]
        w = fr.w
        cols = [("FAMILLE", 38, "left"), ("OBJET", w - 38 - 40 - 40 - 32, "left"), ("E", 40, "right"), ("R", 40, "right"), ("η", 32, "right")]
        self.table(d, fr, "VÉRIFICATIONS — répartiteurs, effets locaux, joints", cols, rows)

    def conclusion(self, d, x, w):
        S, C = self.S, self.C
        res = C.res
        libelle, cle = libelle_statut(res)
        col = {"ok": S.ok, "att": S.att, "ko": S.ko, "mut": S.mut}[cle]
        if res["statut"] == "refus":
            txt = res["message"]
        elif res.get("gouverne"):
            g = res["gouverne"]
            # (étape 5, vu sur la note neuve) la conclusion ne nomme que ce que le cas porte : sans charge ni répartiteur, elle
            # disait quand même « les charges posées, avec les répartiteurs décrits ». (Second audit) un cas « à vérifier » dit
            # d'abord ce qui reste à vérifier, avant de conclure
            posees = bool(C.cas["charges"])
            quoi = "les charges posées" if posees else "son poids propre et les charges présentes"
            if res["statut"] == "nok":
                dit = f"Le plancher ne porte pas {quoi}" + (" en l'état : répartiteur, filière, déplacement de l'engin ou réduction de "
                                                            "charge à étudier." if posees else " : portée ou élément à revoir.")
            elif res.get("a_verifier"):
                dit = "À vérifier avant de conclure — " + " ".join(ME.a_la_francaise(x) for x in OP.a_verifier(res))
            else:
                dit = f"Le plancher porte {quoi}" + (", avec les répartiteurs décrits." if C.cas["repartiteurs"] else ".")
            txt = f"Taux maximal {_pct(res['taux_max'])} en {g['famille']} sur {ME.nom_ligne(g)}. {dit}"
        else:
            txt = "Aucune charge posée."
        nv = [v for v in res.get("non_verifies") or [] if res["statut"] == "nok" or not v.get("a_verifier")]
        if nv:
            txt += f" {len(nv)} ligne(s) restent non vérifiées (paramètre à transcrire ou donnée absente) : la conformité est sous cette réserve."
        lignes = self.plier(txt, S.f_b, 6.6, w - 16)
        h = 13 + 9 + len(lignes) * 6.6 * 1.3 + 8
        y0 = BAS
        d.box(x, y0, w, h, fill=mix(S.panel, "#FFFFFF", 0.3), stroke=col, lw=0.8, r=3)
        d.t(x + 8, y0 + h - 11, "CONCLUSION", S.f_v, 6.2, col, track=1.3)
        yy = y0 + h - 11 - 9
        for l in lignes:
            self.poser(d, x + 8, yy, l, S.f_b, 6.6, S.ink)
            yy -= 6.6 * 1.3
        return h

    def construire(self, d):
        S = self.S
        W = d.W
        top = self.bandeau(d)
        w1, w2 = LARG
        w3 = W - 2 * M - w1 - w2 - 2 * GAP
        x1, x2, x3 = M, M + w1 + GAP, M + w1 + GAP + w2 + GAP
        for x in (x2, x3):
            d.line(x - GAP / 2, top, x - GAP / 2, BAS, S.rule, 0.45)
        f1, f2, f3 = Frame(x1, top, w1, BAS), Frame(x2, top, w2, BAS), Frame(x3, top, w3, BAS)
        self.colonne_plan(d, f1)
        self.table_elements(d, f2)
        self.table_charges(d, f2)
        hc = self.conclusion(d, x3, w3)
        f3.bottom = BAS + hc + 6
        self.table_verifs(d, f3)
        pied = [ln for t in (legende(self.C.params.part_tranchant_element), NOTATIONS) for ln in self.plier(t, S.f_b, 5.6, W - 2 * M)]
        for i, ln in enumerate(pied):                 # (repliées, jamais tronquées : la dernière ligne à 16,5 pt du bas)
            self.poser(d, M, 16.5 + 7.5 * (len(pied) - 1 - i), ln, S.f_b, 5.6, S.mut)
        for f in (f1, f2, f3):
            if f.overflow() > 1.0:
                self.warnings.append(f"page 1, colonne {f.x:.0f} : {f.overflow():.0f} pt")
        return self.warnings


def _masse(d: Dict, unite: str) -> str:
    """La masse de la fiche d'un répartiteur, son poids étant une charge du plancher (24/12/2026) ; rien si elle n'en donne pas (l'hypothèse
    « poids de … non compté » le dit)."""
    return f", masse {EC.saisie(d['masse'])} {unite}" if d.get("masse") else ""


CART_H = 40


class Methode(_Textes):
    """Page 2 · MÉTHODE ET DÉTAIL."""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float = 1.0, echelle_plan: Optional[float] = None):
        self._ms: Dict = {}
        self.C, self.doc, self.k = calc, doc_meta, k
        self.S = Encre()
        self.warnings: List[str] = []
        self.s = 6.3 * k
        self.echelle_plan = echelle_plan

    def titre(self, d, fr, txt):
        S = self.S
        fr.down(11)
        d.t(fr.x, fr.y, txt, S.f_v, 6.2, S.acc, track=1.3)
        fr.down(3)
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)
        fr.down(2)

    def paragraphe(self, d, fr, txt, col=None, gras=False):
        S = self.S
        f = CHARTE.GRAS if gras else S.f_b
        for l in self.plier(txt, f, self.s, fr.w):
            fr.down(self.s * 1.32)
            self.poser(d, fr.x, fr.y, l, f, self.s, col or S.ink)
        fr.down(self.s * 0.5)

    def section(self, d, fr, sec):
        self.titre(d, fr, sec["titre"].upper())
        for p in sec["paragraphes"]:
            self.paragraphe(d, fr, p)

    def bibliotheque(self, d, fr):
        C, S = self.C, self.S
        self.titre(d, fr, "BIBLIOTHÈQUE UTILISÉE ET SOURCES")
        gabs = ET.gabarits(C.etat)
        pl = C.cas["plancher"]
        if pl["type"] == "hourdis":
            h = pl["hourdis"]
            self.paragraphe(d, fr, f"Hourdis : {h.get('type_cat', '')} — source : {_src(h.get('source'))}.")
        vus = set()
        for c in C.cas["charges"]:
            if c["type"] == "engin" and c["gabarit"] not in vus:
                vus.add(c["gabarit"])
                g = gabs[c["gabarit"]]
                app = " ; ".join(f"{a['nom']} ({EC.saisie(a['dx'], 2)} ; {EC.saisie(a['dy'], 2)}) m, {EC.dimension((a['a'] * 1e3, a['b'] * 1e3), 'mm')}, "
                                 f"φ {_g(a.get('phi', 1.0))}" for a in g["appuis"])
                self.paragraphe(d, fr, f"Engin {g['nom']} ({'gabarit générique' if g.get('generique') else 'fiche'}) — appuis : {app}. Source : {_src(g.get('source'))}. "
                                       "Les charges par appui sont celles saisies pour l'opération (tableau de stabilité du constructeur).")
        dispo = ET.repartiteurs_disponibles(C.etat)
        for ref, rp in C.cas["repartiteurs"].items():
            if rp["type"] == "plateau" and rp["nom"] not in vus:
                vus.add(rp["nom"])
                dd = dispo.get(rp["nom"], {})
                f_ = OP.resistance_plateau(dd, lambda f: f"f {_valeur_unite(f, 'MPa', lambda v: _val(v, True))}")
                self.paragraphe(d, fr, f"Plateau {rp['nom']} : {EC.dimension((dd.get('A', 0), dd.get('Bp', 0), dd.get('t', 0)), 'mm')}, {f_}"
                                       + (f", {dd['materiau']}" if dd.get("materiau") else "") + _masse(dd, "kg") + f" — source : {_src(dd.get('source'))}.")
        for f in C.cas.get("filieres", []):
            dd = dispo.get(f["nom"], {})
            sec = dd.get("section", {})
            desc = f"profilé {sec['profil']}" if sec.get("profil") else f"rectangle {EC.dimension((sec.get('b', 0), sec.get('h', 0)), 'mm')} sur champ"
            f_ = dd.get("f")
            self.paragraphe(d, fr, f"Filière {f['id']} : {f['nom']} ({desc}), E {EC.saisie(ET.module_filiere(dd) if dd else 0)} MPa, "
                                   f"f {_valeur_unite(f_, 'MPa', lambda v: _val(v, True))}, "
                                   + (f"{dd['materiau']}, " if dd.get("origine") == "fiche" and dd.get("materiau") else "")
                                   + f"{EC.saisie(f['longueur'], 2)} m{_masse(dd, 'kg/m')} — source : {_src(dd.get('source'))}.")

    def balayage(self, d, fr):
        C = self.C
        if not C.balayage:
            return
        self.titre(d, fr, "BALAYAGE DE POSITION DE L'ENGIN")
        b = C.balayage
        svg = a_la_taille(lambda t: DS.balayage(b["points"], b["pire"], C.x_balayage, C.plancher.L, k=t / 10.0), fr.w, 1e6)
        h = 4 + 4 + (fr.w - 4) * boite_svg(svg)[3] / boite_svg(svg)[2]
        fr.down(h)
        peindre_svg(d.c, svg, fr.x, fr.y, fr.w, h - 2)
        self.paragraphe(d, fr, OP.legende_balayage(b))

    @RT.en_zone("cartouche", lambda self, d, *a: (d.c, M, M, d.W - 2 * M, CART_H))   # (le relevé des gardes des notes)
    def cartouche(self, d):
        S, C, doc = self.S, self.C, self.doc
        W = d.W
        x0, y0, w, h = M, M, W - 2 * M, CART_H
        d.box(x0, y0, w, h, stroke=S.ink, lw=0.9)
        cas, pl = C.cas, C.cas["plancher"]
        n_eng = sum(1 for c in cas["charges"] if c["type"] == "engin")
        n_aut = len(cas["charges"]) - n_eng
        n_pl = sum(1 for r in cas["repartiteurs"].values() if r["type"] == "plateau")
        n_fi = len(cas.get("filieres", []))
        ech = "—"
        if self.echelle_plan:
            ech = "1:" + f"{2.8346 / self.echelle_plan:.0f}"
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
        cases = [("CAS", cas["nom"], ident or "—", 0.16),
                 ("PLANCHER", TYPES[pl["type"]] + " · L " + EC.saisie(pl["L"], 2) + " m",
                  "largeur " + (_fmt(C.plancher.B) if pl["type"] == "hourdis" else EC.saisie(pl[pl["type"]]["largeur"], 2)) + " m", 0.20),
                 ("CHARGES", f"{n_eng} engin(s), {n_aut} autre(s)",
                  C.charges_courtes(lambda t: string_width(t, S.f_b, 6.2) <= w * 0.26 - 12), 0.26),
                 ("RÉPARTITEURS", f"{n_pl} plateau(x), {n_fi} filière(s)", "", 0.15),
                 ("DATE · INDICE", str(doc.get("date", "")), "indice " + str(doc.get("indice", "")), 0.12),
                 ("ÉCHELLE DU PLAN", ech, "A4 paysage", 0.11)]
        x = x0
        for i, (lab, l1, l2, part) in enumerate(cases):
            cw = w * part
            if i:
                d.line(x, y0 + 2, x, y0 + h - 2, S.rule, 0.6)
            # (le nom du cas et « projet · partie » : les champs LIBRES, déclarés — l'exception du cartouche ne vaut que
            #  pour eux ; une autre case doit tenir ; chaque CASE est déclarée au relevé)
            with RT.zone("cartouche", d.c, x, y0, cw, h):
                d.t(x + 6, y0 + h - 10, lab, S.f_v, 5.4, S.mut, track=1.2)
                d.t(x + 6, y0 + h - 21, d.fit(str(l1), CHARTE.GRAS, 6.6, cw - 12, libre=i == 0), CHARTE.GRAS, 6.6, S.ink)
                if l2:
                    d.t(x + 6, y0 + h - 32, d.fit(str(l2), S.f_b, 6.2, cw - 12, libre=i == 0), S.f_b, 6.2, S.ink)
            x += cw

    def construire(self, d):
        S = self.S
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, self.doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, TITRE + " · cas " + self.C.cas["nom"], S.f_b, 7.6, S.mut, "right")
        y -= 16
        d.t(M, y, "MÉTHODE ET DÉTAIL", S.f_h, 13.5, S.ink)
        self.tx(d, W - M, y, "Références : " + " · ".join(ME.REFERENCES), S.f_b, 6.2, S.mut, "right")
        y -= 7
        d.line(M, y, W - M, y, S.ink, 1.0)
        top = y - 6
        bas = M + CART_H + 10
        wc = (W - 2 * M - 2 * GAP) / 3.0
        frames = [Frame(M + i * (wc + GAP), top, wc, bas) for i in range(3)]
        for i in (1, 2):
            d.line(frames[i].x - GAP / 2, top, frames[i].x - GAP / 2, bas, S.rule, 0.45)
        secs = ME.sections(self.C.params)
        for sec in secs[:2]:
            self.section(d, frames[0], sec)
        for sec in secs[2:4]:
            self.section(d, frames[1], sec)
        for sec in secs[4:]:
            self.section(d, frames[2], sec)
        self.bibliotheque(d, frames[2])
        self.balayage(d, frames[2])
        self.titre(d, frames[2], "À TRANSCRIRE AVANT UN USAGE EN PRODUCTION")
        self.paragraphe(d, frames[2], " ".join(ME.A_TRANSCRIRE), S.mut)
        self.cartouche(d)
        for f in frames:
            if f.overflow() > 1.0:
                self.warnings.append(f"page 2, colonne {f.x:.0f} : {f.overflow():.0f} pt")
        return self.warnings


def _essai(calc, doc_meta, k, chemin):
    d = Doc(chemin, A4L, title=doc_meta.get("titre", "Note de calcul"))
    d.new_page(A4L)
    n1 = Note(calc, doc_meta, k)
    w = list(n1.construire(d))
    d.new_page(A4L)
    n2 = Methode(calc, doc_meta, k, n1.echelle_plan)
    w += n2.construire(d)
    d.save()
    return w


def generer_note(etat: Dict, cas: Optional[Dict] = None, infos: Optional[Dict] = None, chemin: Optional[str] = None) -> bytes:
    """La note (bytes PDF) : page 1 de calcul, page 2 de méthode et détail.
    ``infos`` : nom_projet, partie, date, indice."""
    global derniers_avertissements, derniere_variante
    cas = cas or ET.cas_actif(etat)
    infos = infos or {}
    doc_meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    doc_meta["titre"] = "Note de calcul — charges de chantier sur plancher"
    calc = Calcul(etat, cas)
    if chemin is None:
        fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="note_plancher_")
        os.close(fd)
    warn, retenue = [], VARIANTES[-1][1]
    for k, nom in VARIANTES:
        warn = _essai(calc, doc_meta, k, chemin)
        retenue = nom
        if not warn:
            break
    derniers_avertissements = warn
    derniere_variante = retenue
    with open(chemin, "rb") as fh:
        return fh.read()


derniers_avertissements: List[str] = []
derniere_variante: Optional[str] = None
