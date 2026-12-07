# -*- coding: utf-8 -*-
"""Note de calcul « Soudures » « à la main » (spécification de l'écran § 17 ; cahier § 5) : UNE feuille A4 paysage par cas
(le format validé du kit ``ndc_pdf``, palette Encre, mêmes polices que les autres notes), qui se lit de gauche à droite, du
croquis au verdict, puis ses annexes.

La feuille d'un cas :

- le BANDEAU : le titre est LA PHRASE de l'écran (« S1 — Plat sur âme · soudé en C 150 / 200 / 150 · … », R2) ; la pastille
  porte le statut du moteur et le taux (``affichage.taux_texte``) ; une ligne fige le référentiel de la note (édition,
  annexe, fu, βw, γM2) et dit d'où viennent les efforts (« actions de calcul du groupe entier », « ½ par plat (symétrie
  établie) · charge totale … · par plat … », « actions de chaque plat ») ;
- 1 CROQUIS : la SCÈNE commune à l'écran (``scene.py``) peinte à l'échelle (``croquis.py``), vu depuis +z — l'élévation d'une
  pièce posée, la coupe de deux plats à côté ; 2 CORDONS : le tableau des longueurs, gorges, passes et taux ;
- 3 LE GROUPE, 4 LE TRANSPORT EN G, 5 AU POINT CRITIQUE (q direct + q moment = q), 6 LA PROJECTION SUR LA GORGE,
  7 LA VÉRIFICATION de la méthode choisie : chaque formule avec ses nombres substitués, le résultat et l'unité
  (``note_calcul.py`` écrit les lignes, chacune tirée du moteur) ; la CONCLUSION : le même statut que la pastille, le taux
  une seconde et dernière fois, chaque réserve ouverte avec sa référence, ce qui est vérifié.

Les ANNEXES du cas (page suivante) : A1 tous les points vérifiés (q direct, q moment, q, σ⊥, τ⊥, τ∥, η), A2 la méthode et
ses clauses, l'édition, l'ANB, les sources (et la convention d'origine d'une note v1 migrée), A3 les quatre lectures
chacune à son point, A4 les autres cas de la note. Un tableau A1 trop long se poursuit sur une page de suite.

Aucune redondance : la méthode et l'acier s'écrivent une fois (le bandeau et la phrase), les efforts une fois (la phrase,
puis transportés en G), le taux deux fois (pastille et conclusion).

Le site pose les pages de chaque cas de sa note dans un seul document (``api_web/note_cas.py`` : ``mise_en_page``,
``poser``) ; ``generer_note`` fait la note d'un cas seul, par les mêmes fonctions. ``derniers_avertissements`` : les
débordements (vide si tout tient) — la note est composée en taille normale, puis serrée si une colonne déborde.
"""
import os
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from reportlab.lib.pagesizes import A4, landscape

from ndc_pdf import data as ndc_data
from ndc_pdf import kit as KIT
from ndc_pdf.kit import Doc, Frame, mix
from ndc_pdf.styles import Encre

from . import croquis as CQ
from . import etat as ET
from . import note_calcul as NC
from . import scene as SCN
from .affichage import taux_texte

A4L = landscape(A4)
M, GAP, BAS = 22, 12, 30
LARG = (340, 214)                        # colonnes 1 et 2 de la feuille ; la 3e prend le reste
VARIANTES = ((1.0, "normale"), (0.92, "serrée"))
STATUTS = NC.STATUTS
_raison = NC.raison


class Calcul:
    """Tout ce que la note imprime d'un cas, calculé une fois : le résultat du moteur, la scène."""

    def __init__(self, etat: Dict, cas: Dict):
        self.etat, self.cas = etat, cas
        self.res = ET.verifier(cas)
        SP, _ = NC.site()
        self.sc = SCN.scene(cas, self.res, {"charge_absente": SP.charge_absente(cas)})
        self._autres = None

    def autres(self) -> List[Tuple]:
        if self._autres is None:
            self._autres = NC.a4_autres(self.etat, self.cas)
        return self._autres


class _Palette(Encre):
    """La palette Encre ; une note « à vérifier » n'écrit aucun taux en vert (spécification § 17)."""
    pass


class Page:
    """Les briques communes aux pages d'un cas : en-tête, titres de blocs, lignes de formules."""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float = 1.0):
        self.C, self.doc, self.k = calc, doc_meta, k
        self.S = _Palette()
        if calc.res.get("statut") == "a_verifier":
            self.S.ok = self.S.ink
        self.warnings: List[str] = []
        self.s = 8.0 * k                  # le corps des lignes
        self.lead = 1.34

    def entete(self, d, annexes: bool = False) -> float:
        """L'identification de la note du site (jamais celle de l'état), et le cas : « chantier · nom · cas S1 · Note de calcul
        · date · indice » sur la feuille, « … · annexes · date · indice » sur les annexes (la première page d'un cas est
        la seule qui dit « Note de calcul » : tests/test_note_identification.py la retrouve ainsi)."""
        S, doc = self.S, self.doc
        W, H = d.W, d.H
        y = H - M - 2
        d.t(M, y, doc.get("bureau", ""), S.f_v, 7.6, S.acc, track=1.4)
        ident = [str(x) for x in (doc.get("projet"), doc.get("partie")) if x]
        ident = list(dict.fromkeys(ident)) + ([f"cas {self.C.cas['nom']}"] if self.C.cas.get("nom") else [])   # (la partie qui répète le projet : une fois)
        quoi = "annexes" if annexes else "Note de calcul"
        droite = " · ".join(ident + [quoi, str(doc.get("date", "")), f"indice {doc.get('indice', '')}"])
        d.t(W - M, y, d.fit(droite, S.f_b, 7.2, W * 0.6), S.f_b, 7.2, S.mut, "right")
        return y

    def titre_bloc(self, d, fr, txt: str, num: str = "") -> None:
        S = self.S
        fr.down(12 * self.k)
        x = fr.x
        if num:
            d.t(x, fr.y, num, S.f_v, 7.0 * self.k, S.acc)
            x += d.w(num, S.f_v, 7.0 * self.k) + 4
        d.t(x, fr.y, d.fit(txt, S.f_v, 6.6 * self.k, fr.x1 - x), S.f_v, 6.6 * self.k, S.acc, track=0.9)
        fr.down(3)
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)
        fr.down(1.5)

    def couper(self, d, texte: str, police: str, taille: float, largeur: float) -> List[str]:
        """Une formule repliée sur ses « = » (la suite commence par « = »), sinon sur ses espaces."""
        if d.w(texte, police, taille) <= largeur:
            return [texte]
        morceaux = texte.split(" = ")
        lignes, cur = [], morceaux[0]
        for m in morceaux[1:]:
            essai = cur + " = " + m
            if d.w(essai, police, taille) <= largeur:
                cur = essai
            else:
                lignes.append(cur)
                cur = "= " + m
        lignes.append(cur)
        out = []
        for i, l in enumerate(lignes):
            out += d.wrap(l, police, taille, largeur - (8 if i or out else 0)) if d.w(l, police, taille) > largeur - (8 if i else 0) else [l]
        return out

    def lignes(self, d, fr, lignes: List[NC.Ligne], taille: Optional[float] = None) -> None:
        S = self.S
        t = taille or self.s
        for L in lignes:
            police = "Carlito-Bold" if L.sorte == "r" else S.f_b
            col = S.mut if L.sorte == "n" else S.ink
            tl = t * (0.92 if L.sorte == "n" else 1.0)
            segs = self.couper(d, L.texte, police, tl, fr.w) if L.sorte in ("f", "r") else d.wrap(L.texte, police, tl, fr.w)
            for i, seg in enumerate(segs):
                fr.down(tl * self.lead)
                d.t(fr.x + (8 if i else 0), fr.y, seg, police, tl, col)
        fr.down(1.5)

    def verifier_debordements(self, frames, page: int) -> None:
        for f in frames:
            if f.overflow() > 1.0:
                self.warnings.append(f"page {page}, colonne {f.x:.0f} : {f.overflow():.0f} pt")


class Feuille(Page):
    """La feuille d'un cas (voir l'en-tête du fichier)."""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float = 1.0):
        super().__init__(calc, doc_meta, k)
        self.echelle: Optional[int] = None

    # --- le bandeau : la phrase, la pastille, le référentiel
    def bandeau(self, d) -> float:
        S, C = self.S, self.C
        W = d.W
        y = self.entete(d)
        mot, taux, coul = NC.statut(C.cas, C.res)
        col = {"ok": S.ok if C.res.get("statut") != "a_verifier" else S.att, "att": S.att, "ko": S.ko, "mut": S.mut}[coul]
        # la pastille : le statut et le taux du même « statut » du moteur
        wp = 150.0
        hp = 30.0
        xp, yp = W - M - wp, y - 9 - hp
        d.box(xp, yp, wp, hp, fill=mix(col, "#FFFFFF", 0.9), stroke=col, lw=1.0, r=3)
        d.t(xp + 9, yp + hp / 2 - 3.4, mot, S.f_v, 8.6, col)
        if taux:
            d.t(xp + wp - 9, yp + hp / 2 - 5.2, taux, "Carlito-Bold", 15.5, col, "right")
        # le titre : LA PHRASE de l'écran
        larg = W - 2 * M - wp - 14
        titre = NC.titre(C.cas, C.res)
        taille = 11.2
        lignes = d.wrap(titre, S.f_h, taille, larg)
        while len(lignes) > 2 and taille > 8.4:
            taille -= 0.4
            lignes = d.wrap(titre, S.f_h, taille, larg)
        # (07/12/2026) pas de mot seul en dernière ligne (« S235 » orphelin, première épreuve du montant) : la coupe se
        # resserre tant que le nombre de lignes ne change pas
        for f in (0.92, 0.84, 0.76, 0.68):
            if len(lignes) < 2 or d.w(lignes[-1], S.f_h, taille) >= 0.25 * larg:
                break
            essai = d.wrap(titre, S.f_h, taille, larg * f)
            if len(essai) != len(lignes):
                break
            lignes = essai
        yt = y - 9 - taille
        for l in lignes[:3]:
            d.t(M, yt, l, S.f_h, taille, S.ink)
            yt -= taille * 1.28
        yr = min(yt - 2, yp - 4)
        d.t(M, yr, d.fit(NC.referentiel(C.cas, C.res), S.f_b, 7.2, W - 2 * M), S.f_b, 7.2, S.ink)
        yr -= 6
        d.line(M, yr, W - M, yr, S.ink, 0.9)
        return yr - 2

    # --- colonne 1 : le croquis, les cordons
    def croquis(self, d, fr, h_dispo: float) -> None:
        S, C = self.S, self.C
        sc = C.sc
        ax = sc.get("noms_axes") or ["x", "y", "z"]
        sorte = sc["sorte"]
        titre = f"CROQUIS · vu depuis +{ax[2]}"
        if sorte in ("tube", "profil"):
            titre += " · charges en axes X, Y, Z" + ("" if ax == ["X", "Y", "Z"] else f" ; joint ({', '.join(ax)})")
        self.titre_bloc(d, fr, titre, "1")
        enc = sc.get("encarts") or {}
        h_enc = 96.0 if ("elevation" in enc or "coupe" in enc) else 0.0
        h = CQ.hauteur(sc, fr.w, max(120.0, h_dispo - h_enc), 110.0)
        fr.down(h)
        r = CQ.peindre(d, sc, fr.x, fr.y, fr.w, h)
        self.echelle = r["echelle"]
        # l'élévation d'une pièce posée, la coupe de deux plats : sous le croquis (le croquis garde toute la largeur, son échelle)
        if "elevation" in enc:
            fr.down(h_enc)
            CQ.peindre_elevation(d, enc["elevation"], sc, SCN.texte_charge_tube(sc), fr.x + 4, fr.y, 150.0, h_enc - 4)
        elif "coupe" in enc:
            fr.down(h_enc)
            CQ.peindre_coupe(d, enc["coupe"], fr.x + 4, fr.y, 170.0, h_enc - 4)
        # la légende, monochrome : les seuls symboles dessinés
        SP, _ = NC.site()
        lg = r["legende"]
        mots = [t for cle, t in (("efficace", "▬ cordon efficace"), ("bout", "▨ bout non efficace"), ("arret", "⊘ passe arrêtée"),
                                 ("continu", "● d'un trait"), ("critique", "◉ point critique"), ("doublon", "▨ doublon (rouge)"),
                                 ("charge", "▶ charge, signée")) if cle in lg]
        if "flux" in lg and sc.get("echelle_q") and sc.get("longueur_q") and r["s"]:
            mm = sc["echelle_q"] * sc["longueur_q"] * r["s"] / CQ.PT_PAR_MM
            mots.append(f"› flux q : {SP.nb(sc['echelle_q'])} N/mm = {SP.fr(mm, 0)} mm")
        if "horsplan" in lg:
            mots.append("⊙ sort · ⊗ entre")                 # (07/12/2026) les mots de la légende de l'écran
        if "cotes" in lg:
            mots.append("cotes en mm")
        lignes = d.wrap(" · ".join(mots), S.f_b, 5.9, fr.w)
        for l in lignes[:2]:
            fr.down(6.2 * self.lead)
            d.t(fr.x, fr.y, l, S.f_b, 5.9, S.mut)

    def table_cordons(self, d, fr) -> None:
        S, C = self.S, self.C
        SP, _ = NC.site()
        rows, tot = NC.cordons(C.cas, C.res)
        self.titre_bloc(d, fr, "CORDONS", "2")
        if not rows:
            self.lignes(d, fr, [NC.Ligne("aucun cordon soudé", "n")])
            return
        g, _c = NC.point_gouvernant(C.res)
        lignes = []
        for nom, l, leff, a, passe, taux, mot in rows:
            gouv = taux is not None and C.res.get("taux_max") is not None and abs(taux - C.res["taux_max"]) <= 1e-9 * max(1.0, C.res["taux_max"])
            eta = ("eta", taux_texte(taux), taux <= 1.0, gouv) if taux is not None else ("ref", mot or "—")
            lignes.append([("lab", nom, gouv), ("num", SP.nb(l, 1) if l else "—"), ("num", SP.nb(leff, 1) if leff is not None else "—"),
                           ("num", SP.nb(a, 2) if a is not None else "—"), ("num", str(passe) if passe else "—"), eta])
        if tot and len(rows) > 1:
            lignes.append([("lab", "Σ", True), ("num", SP.nb(tot[1], 1), True), ("num", SP.nb(tot[2], 1), True), ("ref", ""), ("ref", ""), ("ref", "")])
        w = fr.w
        cols = [("CORDON", w - 36 - 34 - 24 - 26 - 38, "left"), ("L dép.", 36, "right"), ("Leff", 34, "right"), ("a", 24, "right"),
                ("passe", 26, "right"), ("η", 38, "right")]
        fr.down(8 * self.k)
        KIT.table(d, fr, cols, lignes, S, 6.6 * self.k, 8.6 * self.k, 5.8 * self.k)

    # --- colonnes 2 et 3 : le calcul à la main, la conclusion
    def bloc(self, d, fr, num: str, titre: str, lignes: List[NC.Ligne]) -> None:
        if not lignes:
            return
        self.titre_bloc(d, fr, titre, num)
        self.lignes(d, fr, lignes)

    def conclusion(self, d, x: float, w: float, bas: float, haut: Optional[float] = None) -> float:
        S, C = self.S, self.C
        mot, taux, coul = NC.statut(C.cas, C.res)
        col = {"ok": S.ok if C.res.get("statut") != "a_verifier" else S.att, "att": S.att, "ko": S.ko, "mut": S.mut}[coul]
        lignes = NC.conclusion(C.cas, C.res)
        rendus = []
        for L in lignes:
            police = "Carlito-Bold" if L.sorte == "r" else S.f_b
            t = self.s * (1.08 if L.sorte == "r" else (0.9 if L.sorte == "n" else 1.0))
            for seg in d.wrap(L.texte, police, t, w - 16):
                rendus.append((seg, police, t, S.mut if L.sorte == "n" else (col if L.sorte == "r" else S.ink)))
        h = 13 + sum(r[2] * self.lead for r in rendus) + 8
        y0 = bas if haut is None else haut - h
        d.box(x, y0, w, h, fill=mix(S.panel, "#FFFFFF", 0.3), stroke=col, lw=0.8, r=3)
        d.t(x + 8, y0 + h - 10, "CONCLUSION", S.f_v, 6.2, col, track=1.3)
        yy = y0 + h - 12
        for seg, police, t, c in rendus:
            yy -= t * self.lead
            d.t(x + 8, yy, seg, police, t, c)
        return h

    def pied(self, d, autres: bool) -> None:
        S, C = self.S, self.C
        ech = f"croquis à l'échelle 1:{CQ.SC._nb(self.echelle)} · " if (self.echelle and C.sc.get("cordons")) else ""
        t = (f"{ech}annexes : A1 tous les points · A2 méthode, clauses, sources · A3 quatre lectures"      # (le cas : l'en-tête)
             + (" · A4 autres cas" if autres else ""))
        d.t(M, 16, d.fit(t, S.f_b, 6.0, d.W - 2 * M), S.f_b, 6.0, S.mut)

    def construire(self, d) -> List[str]:
        S, C = self.S, self.C
        W = d.W
        top = self.bandeau(d)
        w1, w2 = LARG
        w3 = W - 2 * M - w1 - w2 - 2 * GAP
        x1, x2, x3 = M, M + w1 + GAP, M + w1 + GAP + w2 + GAP
        for x in (x2, x3):
            d.line(x - GAP / 2, top - 4, x - GAP / 2, BAS, S.rule, 0.45)
        f1, f2, f3 = Frame(x1, top, w1, BAS), Frame(x2, top, w2, BAS), Frame(x3, top, w3, BAS)
        # colonne 1 : le croquis prend ce que le tableau des cordons laisse
        rows, _tot = NC.cordons(C.cas, C.res)
        h_tab = 11 * self.k + 6 + 8 * self.k + (len(rows) + (1 if len(rows) > 1 else 0) + 0.5) * 8.6 * self.k + 6
        h_leg = 2 * 6.2 * self.lead + 4
        self.croquis(d, f1, f1.room() - 15 * self.k - h_leg - h_tab - 4)
        self.table_cordons(d, f1)
        # colonnes 2 et 3 : le calcul à la main, de haut en bas puis de gauche à droite ; la conclusion le suit
        res = C.res
        self.bloc(d, f2, "3", "LE GROUPE", NC.groupe(C.cas, res))
        if NC.charge_posee(C.cas):
            tr = NC.transport(C.cas, res)
            dp = res.get("deux_plats") or {}
            self.bloc(d, f2, "4", "TRANSPORT EN G" + (" (un plat)" if dp.get("mode") == "symetrie" and not dp.get("refus") else ""), tr)
        if NC.calcule(res) and NC.charge_posee(C.cas):
            self.bloc(d, f2, "5", "AU POINT CRITIQUE", NC.au_point(C.cas, res))
            t6, l6 = NC.projection(res)
            self.bloc(d, f3, "6", t6, l6)
            t7, l7 = NC.verification(C.cas, res)
            self.bloc(d, f3, "7", t7, l7)
            f3.down(6)
            f3.down(self.conclusion(d, x3, w3, BAS, haut=f3.y))
        else:
            # rien à vérifier (un verdict interrompu, un refus, pas de charge) : la conclusion se lit à la suite du croquis
            f2.down(6)
            f2.down(self.conclusion(d, x2, w2, BAS, haut=f2.y))
        self.pied(d, bool(C.autres()))
        self.verifier_debordements((f1, f2, f3), 1)
        return self.warnings


class Annexes(Page):
    """Les annexes d'un cas : A1 tous les points, A2 la méthode, A3 les quatre lectures, A4 les autres cas. ``depart`` : la
    première ligne de A1 de cette page (une page de suite reprend A1 où la précédente l'a laissé)."""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float = 1.0, depart: int = 0):
        super().__init__(calc, doc_meta, k)
        self.depart = depart
        self.fin = depart                 # la ligne de A1 où cette page s'arrête

    def construire(self, d) -> List[str]:
        S, C = self.S, self.C
        SP, _ = NC.site()
        W = d.W
        y = self.entete(d, annexes=True) - 16
        suite = self.depart > 0
        d.t(M, y, f"{C.cas.get('nom', '')} — annexes" + (" (suite)" if suite else ""), S.f_h, 11.0, S.ink)
        y -= 6
        d.line(M, y, W - M, y, S.ink, 0.9)
        top = y - 2
        pts = NC.a1_points(C.res)
        f = Frame(M, top, W - 2 * M, BAS)
        # A1 : tous les points, sur la largeur ; ce qui ne tient pas passe sur une page de suite
        if pts and self.depart < len(pts):
            self.titre_bloc(d, f, "TOUS LES POINTS VÉRIFIÉS" + (" (suite)" if suite else "") + " — q en N/mm, contraintes en MPa", "A1")
            w = f.w
            cols = [("CORDON", 118, "left"), ("POINT", 70, "left"), ("P (mm)", 74, "right"), ("q direct", 104, "right"), ("q moment", 104, "right"),
                    ("q", 104, "right"), ("σ⊥", 50, "right"), ("τ⊥", 50, "right"), ("τ∥", 50, "right"), ("η", w - 724, "right")]
            lead = 8.4 * self.k
            reste = 0 if suite else 240.0             # la place de A2, A3, A4 sous A1 (première page des annexes)
            n_max = max(1, int((f.room() - reste - 30) / lead))
            lignes = []
            for row in pts[self.depart:self.depart + n_max]:
                cordon, ou, P, qd, qm, q, sp, tp, tpar, eta, crit = row
                lignes.append([("lab", cordon, crit), ("ref", ou), ("num", P), ("num", qd), ("num", qm), ("num", q, crit),
                               ("num", SP.frs(sp, 2)), ("num", SP.frs(tp, 2)), ("num", SP.frs(tpar, 2)), ("eta", taux_texte(eta), eta <= 1.0, crit)])
            self.fin = self.depart + len(lignes)
            note = None
            if self.fin < len(pts):
                note = f"suite des points ({len(pts) - self.fin}) sur la page suivante"
            fr_y = f.y
            f.down(8 * self.k)
            KIT.table(d, f, cols, lignes, S, 6.4 * self.k, lead, 5.6 * self.k, note=note)
            del fr_y
        elif not pts:
            self.titre_bloc(d, f, "TOUS LES POINTS VÉRIFIÉS", "A1")
            self.lignes(d, f, [NC.Ligne("aucun point vérifié : " + NC.raison(C.res), "n")])
        if self.fin < len(pts) and pts:
            self.verifier_debordements((f,), 2)
            return self.warnings
        if suite:
            return self.warnings
        # A2 à gauche, A3 et A4 à droite
        haut = f.y - 4
        wg = (W - 2 * M - GAP) * 0.6
        fg = Frame(M, haut, wg, BAS)
        fd = Frame(M + wg + GAP, haut, W - 2 * M - GAP - wg, BAS)
        d.line(fd.x - GAP / 2, haut - 4, fd.x - GAP / 2, BAS, S.rule, 0.45)
        self.titre_bloc(d, fg, "MÉTHODE, CLAUSES, ÉDITION, SOURCES", "A2")
        self.lignes(d, fg, NC.a2_methode(C.cas, C.res), self.s * 0.94)
        lect = NC.a3_lectures(C.cas, C.res)
        if lect:
            self.titre_bloc(d, fd, "LES QUATRE LECTURES — mêmes efforts, chacune à son point", "A3")
            fd.down(8 * self.k)
            lignes = [[("lab", lib + (" ◀" if ch else ""), ch), ("eta", taux_texte(t), t <= 1.0, ch), ("ref", ou)] for lib, t, ou, ch in lect]
            KIT.table(d, fd, [("LECTURE", 92, "left"), ("η", 40, "right"), ("POINT", fd.w - 132, "left")], lignes, S, 6.6 * self.k, 8.6 * self.k,
                      5.8 * self.k, note="◀ la méthode choisie ; les autres à titre de comparaison")
        autres = C.autres()
        if autres:
            self.titre_bloc(d, fd, "LES AUTRES CAS DE LA NOTE", "A4")
            fd.down(8 * self.k)
            lignes = [[("lab", nom, False), ("ref", phrase), ("ref", mot + (f" · {t}" if t else ""))] for nom, phrase, mot, t in autres]
            KIT.table(d, fd, [("CAS", 34, "left"), ("PHRASE", fd.w - 34 - 80, "left"), ("VERDICT", 80, "left")], lignes, S, 6.4 * self.k,
                      8.2 * self.k, 5.8 * self.k)
        self.verifier_debordements((f, fg, fd), 2)
        return self.warnings


# ------------------------------------------------------------------ le générateur (le protocole de api_web/note_cas.py)
def poser(d, calc: Calcul, doc_meta: Dict, k: float, reports: Tuple = ()) -> List[str]:
    """Les pages d'UN cas posées dans le document ``d`` (sans l'ouvrir ni l'enregistrer) : la feuille, puis les annexes —
    et une page de suite tant que le tableau A1 n'est pas fini. Rend les débordements."""
    d.new_page(A4L)
    w = list(Feuille(calc, doc_meta, k).construire(d))
    depart = 0
    for _ in range(20):
        d.new_page(A4L)
        a = Annexes(calc, doc_meta, k, depart)
        w += a.construire(d)
        n = len(NC.a1_points(calc.res))
        if a.fin >= n or a.fin == depart:
            break
        depart = a.fin
    return w


def _essai(calc: Calcul, doc_meta: Dict, k: float, chemin: str, reports: Tuple = ()) -> List[str]:
    d = Doc(chemin, A4L, title=doc_meta.get("titre", "Note de calcul"))
    w = poser(d, calc, doc_meta, k, reports)
    d.save()
    return w


def mise_en_page(calc: Calcul, doc_meta: Dict, chemin: str) -> Tuple[float, str, Tuple, List[str]]:
    """(k, nom de la taille, reports, débordements) : la taille normale, puis la serrée si une colonne déborde (la dernière à
    défaut, ses débordements dits). Le fichier ``chemin`` garde la note retenue."""
    k, nom = VARIANTES[-1]
    warn: List[str] = []
    for k, nom in VARIANTES:
        warn = _essai(calc, doc_meta, k, chemin)
        if not warn:
            break
    return k, nom, (), warn


def generer_note(etat: Dict, cas: Optional[Dict] = None, infos: Optional[Dict] = None, chemin: Optional[str] = None) -> bytes:
    """La note (bytes PDF) d'UN cas : sa feuille et ses annexes. ``infos`` : nom_projet, partie, date, indice."""
    global derniers_avertissements, derniere_variante
    cas = cas or ET.cas_actif(etat)
    infos = infos or {}
    doc_meta = ndc_data.construire_doc(infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    doc_meta["titre"] = "Note de calcul — soudures"
    calc = Calcul(etat, cas)
    propre = chemin is None
    if propre:
        fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="note_soudures_")
        os.close(fd)
    try:
        _k, retenue, _reports, warn = mise_en_page(calc, doc_meta, chemin)
        derniers_avertissements = warn
        derniere_variante = retenue
        with open(chemin, "rb") as fh:
            return fh.read()
    finally:
        if propre:
            try:
                os.remove(chemin)
            except OSError:
                pass


derniers_avertissements: List[str] = []
derniere_variante: Optional[str] = None
