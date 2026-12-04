# -*- coding: utf-8 -*-
"""Note de calcul « Soudures » — DEUX pages A4 paysage, sur le kit ``ndc_pdf``
des notes de l'application (palette Encre, mêmes marges et mêmes polices que
les notes d'assemblage et de plancher).

Page 1 · CALCUL : bandeau (statut, η max, cordon et point gouvernants,
critère, la méthode CHOISIE, la configuration, les efforts et la méthode en
deux lignes), puis trois colonnes — les SCHÉMAS TECHNIQUES tels qu'à l'écran
(les scènes de ``schemas.py`` peintes en vectoriel par le peintre du kit des
assemblages, source unique) avec l'encart LA GORGE et les HYPOTHÈSES ; le
tableau des CORDONS et celui des EFFORTS avec les propriétés du groupe ; le
tableau des VÉRIFICATIONS par point, la VÉRIFICATION AU POINT GOUVERNANT
écrite comme à la main (le critère de la méthode choisie en typographie
mathématique, puis les substitutions numériques de ``formules.py`` : groupe,
point, critère — testées contre le moteur) et la CONCLUSION. La note
n'imprime QUE la méthode choisie ; la comparaison des quatre lectures reste
à l'écran (carte RÉSULTAT, onglet Détail).

Page 2 · MÉTHODE ET DÉTAIL : les sections de ``methode.py`` de la méthode
choisie (mêmes textes que l'onglet Méthode), la CARTE DES TAUX de tous les
cordons, le détail complet par point s'il ne tenait pas en page 1, les
références, et un cartouche (cas, configuration, méthode, acier, date ·
indice, échelle du dessin).

``derniers_avertissements`` : débordements de colonne (vide si tout tient) ;
la note est d'abord composée en taille normale, puis en taille réduite si une
colonne déborde (variante « serrée »), comme les autres notes.
"""
import math
import os
import tempfile
from datetime import datetime
from typing import Dict, List, Optional

from reportlab.lib.pagesizes import A4, landscape

from ndc_pdf import data as ndc_data
from ndc_pdf import kit as KIT
from ndc_pdf.kit import Doc, Frame, chip, formula, mix
from ndc_pdf.styles import Encre
from ndc_pdf.svg import peindre_svg
from acier.assemblages.poutre_poutre.doubles_cornieres.rapport import peindre as peindre_scene   # peintre des scènes du kit

from . import configurations as CF
from . import controles as CT
from . import criteres as K
from . import dessin as DS
from . import etat as ET
from . import formules as FO
from . import methode as ME
from . import schemas as SC
from .affichage import bande, taux_texte

A4L = landscape(A4)
M, BAS, GAP = 22, 40, 12
LARG = (318, 212)                     # colonnes 1 et 2 de la page 1 ; la 3e prend le reste
S_TAB_H, S_DATA = 5.6, 7.0
LEAD_TAB = 8.8
TITRE = "Soudures — cordons d'angle et bout à bout"
# le statut du moteur (``controles`` : « ATTENTION » n'en est plus un — la bande 95–100 % est une couleur)
STATUTS = {CT.CONFORME: ("CONFORME", "ok"), CT.NON_CONFORME: ("NON CONFORME", "ko"), CT.A_VERIFIER: ("À VÉRIFIER", "att"),
           CT.A_CORRIGER: ("À CORRIGER", "att"), CT.IMPOSSIBLE: ("CALCUL IMPOSSIBLE", "mut")}
MODES = {K.EUROCODE: "Eurocode (ELU)", K.ELS: "Méthode ELS du bureau"}
MODES_PHRASE = {K.EUROCODE: "l'Eurocode (efforts de calcul, ELU)", K.ELS: "la méthode ELS du bureau (efforts de service)"}
LEGENDE = ("Dessins : pièces au trait fort, sections hachurées, cordons en bande ocre à leur taille a·√2 (symbole EN 22553), "
           "◉ point gouvernant et son taux, flèches rouges dans le sens des efforts saisis (⊙ vers soi, ⊗ vers le fond, ⇒ vecteur moment), cotes en mm. "
           "Répartition élastique des six composantes sur les gorges ; f évaluée au début, au milieu et à la fin de la longueur efficace de chaque cordon.")
NOTATIONS = ("f : force par unité de longueur sur le cordon (N/mm) · a : gorge · l_eff : longueur efficace (l − 2a sans retours d'angle) · "
             "σ⊥, τ⊥, τ∥ : composantes sur la gorge (EN 1993-1-8 fig. 4.5) · σ_c = √(σ⊥² + 3(τ⊥² + τ∥²)) · η : taux · "
             "k : kg par mm de gorge et par cm de cordon (méthode ELS du bureau).")
VARIANTES = ((1.0, "normale"), (0.92, "serrée"))
N_POINTS_P1 = 14
# la méthode du point gouvernant dans le titre de la vérification : courte, le titre tient dans sa colonne (SDR-12)
TITRES_COURTS = {"directionnelle": "directionnelle", "simplifiee": "simplifiée", "els": "ELS du bureau",
                 "pleine": "la pièce", "pleine_els": "la pièce, ELS"}


def _fmt(x, nd=1) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return "∞"
    return f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")


def _g(v) -> str:
    """Un nombre « tel quel » (sans zéros inutiles), virgule décimale."""
    return f"{float(v):g}".replace(".", ",")


def _pct(t) -> str:
    """Le taux écrit par la règle UNIQUE du module (``affichage.taux_texte`` : une décimale, deux si l'arrondi cachait le
    franchissement de 100 %) — avant, « :.0f » : 100,04 % s'imprimait « 100 % NON CONFORME »."""
    return taux_texte(t)


def _courtes(reserves: List[Dict]) -> List[str]:
    """Les réserves de la conclusion, brèves ET regroupées : les cordons qui ne comptent pas (§4.5.1(2)) ou dont la gorge
    est sous 3 mm (§4.5.2(2)) se nomment ensemble, en une réserve — la conclusion tient dans sa colonne (une note qui
    déborde est refusée par le site)."""
    out = []
    for prefixe, quoi in (("gorge:", "gorge < 3 mm (§4.5.2(2))"), ("longueur:", "ne compte pas, l_eff < max(30 mm ; 6a) (§4.5.1(2))")):
        noms = [c["cle"].split(":", 1)[1] for c in reserves if c["cle"].startswith(prefixe)]
        if noms:
            out.append(f"{', '.join(noms)} : {quoi}")
    return out + [c["court"] for c in reserves if not c["cle"].startswith(("gorge:", "longueur:"))]


def _raison(res: Dict) -> str:
    """Pourquoi la note ne conclut pas sur un taux : le refus du moteur (son premier message), ou ce qui interrompt le
    verdict (« à corriger » : le contrôle « donnees » dépassé — un doublon, deux faces à déclarer, un partage refusé)."""
    if res["statut"] != ET.REFUS:
        c = next((c for c in res.get("controles", []) if c["famille"] == CT.DONNEES and c["etat"] == CT.DEPASSE), None)
        if c:
            return c["texte"]
    return (res.get("messages") or ["Calcul impossible."])[0]


def _tr(p: Dict, cle: str = "troncons") -> str:
    t = p.get(cle) or {}
    n = int(t.get("n", 0) or 0)
    return f"par {n} tronçon{'s' if n > 1 else ''} de {_g(float(t.get('l', 0)))} mm" if n >= 1 else "continu"


def _jonction(p: Dict, cle: str = "jonction", cle_a: str = "a", cle_p: str = "p", cle_r: str = "renfort", cle_tr: str = "troncons") -> str:
    """Le type de jonction en clair : « cordons d'angle a 5 continu », « pénétration partielle p 6 + renfort a_r 3 … »,
    « pleine pénétration (la soudure vaut la pièce) »."""
    jon = p.get(cle, "angle")
    if jon == "pleine":
        return "pleine pénétration (la soudure vaut la pièce)"
    if jon == "partielle":
        r = float(p.get(cle_r, 0) or 0)
        return f"pénétration partielle p {_g(p.get(cle_p, 0))}" + (f" + renfort a_r {_g(r)} (gorge {_g(float(p.get(cle_p, 0)) + r)})" if r > 0 else "") + f" {_tr(p, cle_tr)}"
    return f"cordons d'angle a {_g(p[cle_a])} {_tr(p, cle_tr)}"


class Calcul:
    """Tout ce que la note imprime, calculé une fois : moteur, dessins, textes."""

    def __init__(self, etat: Dict, cas: Dict):
        self.etat, self.cas = etat, cas
        self.res = ET.verifier(cas)
        self.vues = SC.vues(self.res, SC.options_schemas(lvl=1))      # les scènes du kit, cotations principales
        self.svg_gorge = DS.encart_gorge(self.res)
        self.acier = self.res["acier"]
        self.meth = self.res["methode"]

    # --- lignes de données de l'en-tête
    def ligne_configuration(self) -> str:
        """La configuration et l'acier, la ligne du bandeau."""
        p = self.cas["params"]
        s = self.configuration()
        if self.acier is None:        # le moteur a refusé l'acier (épaisseur au-delà des tableaux de l'ANB) : le refus est dans les messages
            return s + f" · acier A {p.get('nuance_A', 'S235')} / B {p.get('nuance_B', 'S235')} → référence —"
        return (s + f" · acier A {p.get('nuance_A', 'S235')} / B {p.get('nuance_B', 'S235')} → référence {self.acier['nuance_ref']} "
                f"(fu {_g(self.acier['fu'])}, βw {_g(self.acier['bw'])})")

    def configuration(self) -> str:
        """La configuration seule (sans l'acier) : le bandeau la complète, le cartouche la montre dans sa case."""
        p, cfg = self.cas["params"], self.cas["config"]
        lib = CF.CONFIGS[cfg]["libelle"]
        if cfg == "C1":
            nf = int(p.get("frontaux", 1))
            s = (f"{lib} : plat B {_g(p['b'])} × {_g(p['tB'])} sur plat A t {_g(p['tA'])}, recouvrement {_g(p['L_rec'])} mm, "
                 f"{'cordons latéraux ' + _tr(p) if p.get('lateraux', True) else 'sans cordons latéraux'}"
                 f"{', ' + str(nf) + ' frontal' + ('s' if nf > 1 else '') if nf else ''}, a {_g(p['a'])}")
        elif cfg == "C2":
            s = (f"{lib} : pièce debout t {_g(p['tB'])} sur support t {_g(p['tA'])}, jonction l {_g(p['l'])} mm, "
                 f"{'deux faces' if p.get('deux_cordons', True) else 'une face'}, {_jonction(p)}")
        elif cfg == "C3":
            pot = p.get("poteau") or "plat"
            support = "un plat" if pot == "plat" else f"l'aile d'un {pot}"
            s = (f"{lib} : plat {_g(p['h'])} × {_g(p['t'])} sur {support}, V à e {_g(p['e'])} mm de la face, "
                 f"{'deux faces' if p.get('deux_cordons', True) else 'une face'}, {_jonction(p)}")
        elif cfg == "C4":
            s = (f"{lib} : plat {_g(p['bx'])} × {_g(p['by'])} × {_g(p['t'])}, côtés soudés {', '.join(p.get('cotes', []))}, a {_g(p['a'])} {_tr(p)}, "
                 f"effort en ({_g(p.get('xV', 0))} ; {_g(p.get('yV', 0))})")
        elif cfg == "C5":
            s = (f"{lib} : {p['profil']} sur platine t {_g(p.get('tp', 15))}, semelles {p.get('semelles', 'deux faces')} "
                 f"{_jonction(p, 'jonction_semelles', 'a_f', 'p_f', 'renfort_f', 'troncons_semelles')}, "
                 f"âme {_jonction(p, 'jonction_ame', 'a_w', 'p_w', 'renfort_w', 'troncons_ame') if p.get('ame', True) else 'non soudée'}")
        elif cfg == "C6":
            s = f"{lib} : {p['profil']} sur platine t {_g(p.get('tp', 15))}, pourtour {_jonction(p)}"
        elif cfg == "C7":
            s = (f"{lib} : plats {_g(p['b'])} × {_g(p['t'])}, " + ("pleine pénétration" if p.get("penetration", "pleine") == "pleine"
                 else f"pénétration partielle p {_g(p['p'])} {'des deux faces' if p.get('deux_faces', True) else 'd une face'}"))
        else:
            els = CF.elements_c8(p)
            n_s = sum(1 for e in els if e["type"] == "segment")
            s = (f"{lib} : {len(els)} élément(s) ({n_s} segment(s), {len(els) - n_s} arc(s)), "
                 f"référence R ({_g(p.get('xR', 0))} ; {_g(p.get('yR', 0))} ; {_g(p.get('zR', 0))})")
        ret = " · retours d'angle exécutés" if p.get("retours") and cfg not in ("C6", "C7", "C8") else ""
        return s + ret

    def ligne_efforts(self) -> str:
        e = self.cas["efforts"]
        morceaux = [f"{lib.split(' (')[0]} = {_fmt(float(e.get(cle, 0) or 0), 1)} {unite}" for cle, lib, unite, _ in CF.EFFORTS[self.cas["config"]]]
        nature = "efforts de service (sans coefficient)" if self.meth.mode == K.ELS else "efforts de calcul (ELU)"
        return "Efforts — " + ", ".join(morceaux) + f" — {nature}, dans le sens du dessin"

    def ligne_methode(self) -> str:
        m, r = self.meth, self.res.get("resistances") or {}
        if m.mode == K.ELS:
            kq = self.res.get("k_equivalent") or {}
            return (f"Méthode ELS du bureau : résultante |f| ≤ k·a avec k = {_g(m.k)} kg/(mm·cm) = {_fmt(K.tau_adm_bureau(m.k, m.g))} N/mm² sur la gorge "
                    f"(g = {_g(m.g)} N/kg) · équivalent Eurocode au même niveau de service fvw,d/γF = {_fmt(kq.get('tau_N_mm2', 0))} N/mm² = "
                    f"{kq.get('k_kg_mm_cm', 0):.0f} kg/(mm·cm) (γF = {_g(m.gamma_F)})")
        crit = "directionnelle (§4.5.3.2)" if m.ec == K.DIRECTIONNELLE else "simplifiée (§4.5.3.3)"
        # le plafond est signé (traction) ; la convention interne |σ⊥| est NOMMÉE quand elle est choisie (criteres)
        plafond = " (aussi en compression : " + K.PLAFOND_COMPRESSION + ")" if m.plafond_compression else " (traction)"
        return (f"Eurocode EN 1993-1-8 §4.5.3, méthode {crit}, γM2 = {_g(m.gamma_M2)} : fu/(βw·γM2) = {_fmt(r.get('lim_c', 0))}, "
                f"0,9·fu/γM2 = {_fmt(r.get('lim_perp', 0))}{plafond}, fvw,d = {_fmt(r.get('f_vw_d', 0))} N/mm²" if r else
                f"Eurocode EN 1993-1-8 §4.5.3, méthode {crit}, γM2 = {_g(m.gamma_M2)}")

    def formules(self) -> Dict:
        """Les substitutions de la méthode CHOISIE au point gouvernant (``formules.py``) : groupe, point, critère."""
        return FO.toutes(self.res)

    def methode_point(self) -> str:
        g = self.res.get("gouvernant") or {}
        return FO.methode_du_point(self.res, g) if g else ("els" if self.meth.mode == K.ELS else self.meth.ec)


class Note:
    """Page 1 · CALCUL."""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float = 1.0):
        self.C, self.doc, self.k = calc, doc_meta, k
        self.S = Encre()
        self.warnings: List[str] = []
        self.s_tab = 6.4 * k
        self.s_hyp = 6.1 * k
        self.lead = LEAD_TAB * k
        self.echelle = None
        self.points_montres = 0

    # --- briques
    def titre(self, d, fr, txt):
        S = self.S
        fr.down(10)
        d.t(fr.x, fr.y, d.fit(txt, S.f_v, 6.2, fr.w - 1.3 * len(txt)), S.f_v, 6.2, S.acc, track=1.3)
        fr.down(3)
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)

    def table(self, d, fr, titre, cols, lignes, note=None):
        """``cols`` : (entête, largeur, alignement) ; ``lignes`` : cellules (style, texte[, ok[, gras]]) —
        styles lab (retour à la ligne), ref (petit, gris), num (droite), eta (droite, coloré selon ok). Le corps est
        la brique partagée ``ndc_pdf.kit.table`` (texte brut), le titre reste celui de la note."""
        self.titre(d, fr, titre)
        fr.down(8)
        KIT.table(d, fr, cols, lignes, self.S, self.s_tab, self.lead, S_TAB_H, note=note)

    # --- bandeau
    def bandeau(self, d):
        S, C, doc = self.S, self.C, self.doc
        res, cas = C.res, C.cas
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, "Note de calcul · " + doc.get("date", "") + " · indice " + str(doc.get("indice", "")), S.f_b, 8, S.mut, "right")
        y -= 15
        d.t(M, y, f"{TITRE} — {cas['config']} · {CF.CONFIGS[cas['config']]['libelle']}", S.f_h, 12.5, S.ink)
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie"), "cas " + cas["nom"]) if x)
        d.t(W - M, y, d.fit(ident, S.f_b, 8, 300), S.f_b, 8, S.ink, "right")
        y -= 8
        d.line(M, y, W - M, y, S.ink, 1.0)
        y -= 15
        libelle, cle = STATUTS[res["statut"]]
        col = {"ok": S.ok, "att": S.att, "ko": S.ko, "mut": S.mut}[cle]
        w = chip(d, M, y - 3.2, libelle, S.f_v, 6.6, "#FFFFFF", col)
        x = M + w + 8
        if res["statut"] == ET.REFUS or not res.get("gouvernant"):
            # un refus, ou un verdict INTERROMPU (« à corriger » : un doublon…) — sa raison, jamais un taux
            d.t(x, y, d.fit(_raison(res), S.f_b, 8, W - M - x), S.f_b, 8, S.ink)
        else:
            g = res["gouvernant"]
            t1 = "η max " + _pct(res["taux_max"])
            d.t(x, y, t1, "Carlito-Bold", 8.6, col)
            x += d.w(t1, "Carlito-Bold", 8.6) + 5
            ch = next((c["chaine"] for c in res["cordons"] if c["nom"] == g["cordon"]), g["cordon"])
            t2 = f"— gouverne : {ch}, {g['position']} · {g['critere']}"
            t3 = FO.TITRES[C.methode_point()]
            wt = d.w(t3, "Carlito-Bold", 7.6)
            xr = W - M - wt
            d.t(x, y, d.fit(t2, S.f_b, 8, xr - x - 6), S.f_b, 8, S.ink)
            d.t(xr, y, t3, "Carlito-Bold", 7.6, S.acc)
        y -= 12
        d.t(M, y, d.fit(C.ligne_configuration(), S.f_b, S_DATA, W - 2 * M), S.f_b, S_DATA, S.ink)
        y -= S_DATA * 1.4
        d.t(M, y, d.fit(C.ligne_efforts(), S.f_b, S_DATA, W - 2 * M), S.f_b, S_DATA, S.ink)
        y -= S_DATA * 1.4
        d.t(M, y, d.fit(C.ligne_methode(), S.f_b, S_DATA, W - 2 * M), S.f_b, S_DATA, S.ink)
        y -= 6
        d.line(M, y, W - M, y, mix(S.rule, S.ink, 0.3), 0.6)
        return y - 4

    # --- colonne 1 : dessin, gorge, hypothèses
    def colonne_dessin(self, d, fr):
        S, C = self.S, self.C
        lignes = []
        # la portée d'abord (le composant vérifié, ce qui est hors de ce calcul : une phrase, pas une réserve)
        textes = [C.res["portee"]] if C.res.get("portee") else []
        textes += [m for m in C.res.get("messages", []) if not m.startswith("Refus")]
        if C.acier:     # d'où vient la f_u de référence (la pièce, son épaisseur, la bande, le tableau) — comme à l'écran
            ac = C.acier
            hyp = ET.texte_hypothese(ac)
            textes.insert(0, f"Acier de référence {ac['nuance_ref']} (la pièce la plus faible) : fu = {_g(ac['fu'])} N/mm² ({ET.texte_fu(ac)}), "
                             f"βw = {_g(ac['bw'])}" + (f" ; {hyp}" if hyp else "") + ".")
        textes.append("Longueur efficace l_eff = l − 2a sans retours d'angle (§4.5.1) ; un cordon ne compte que si l_eff ≥ max(30 mm ; 6a) et a ≥ 3 mm (§4.5.2).")
        if C.res.get("beta_Lw", 1.0) >= 1.0 and C.cas["config"] == "C1":
            textes.append("Assemblage par recouvrement : βLw = 1 (L_j ≤ 150·a).")
        for h in textes:
            lignes.extend(d.wrap("• " + h, S.f_b, self.s_hyp, fr.w))
        h_hyp = 13 + len(lignes) * self.s_hyp * 1.3 + 4
        h_gorge = 132
        dispo = fr.room() - h_hyp - 13 - 13 - 6
        vues = C.vues
        # les titres des vues gardent leur casse (SDR-12 : « coupe a-a » pour la coupe A-A)
        self.titre(d, fr, "DESSINS — " + (" · ".join(t for _, t, _ in vues) if vues else "calcul impossible"))
        if vues:
            # la vue principale sur la largeur, les autres côte à côte dessous ; hauteurs au prorata des viewBox, bornées
            _, _, d0 = vues[0]
            h0 = min(max(90.0, fr.w * d0.viewbox[3] / d0.viewbox[2]), 0.62 * (dispo - h_gorge))
            fr.down(h0)
            self.echelle = peindre_scene(d, d0, fr.x, fr.y, fr.w, h0 - 2)
            if len(vues) > 1:
                n = len(vues) - 1
                wv = (fr.w - 4 * (n - 1)) / n
                h1 = min(max(60.0, max(wv * dv.viewbox[3] / dv.viewbox[2] for _, _, dv in vues[1:])), dispo - h_gorge - h0 - 6)
                fr.down(h1 + 3)
                for i, (_, _, dv) in enumerate(vues[1:]):
                    peindre_scene(d, dv, fr.x + i * (wv + 4), fr.y, wv, h1 - 2)
        else:
            fr.down(20)
            d.t(fr.x, fr.y + 6, (C.res.get("messages") or ["Calcul impossible"])[0][:90], S.f_b, self.s_hyp, S.ko)
        self.titre(d, fr, "LA GORGE AU POINT GOUVERNANT — EN 1993-1-8 fig. 4.5")
        fr.down(h_gorge)
        peindre_svg(d.c, C.svg_gorge, fr.x + (fr.w - h_gorge * 320.0 / 330.0) / 2, fr.y, h_gorge * 320.0 / 330.0, h_gorge - 2)
        self.titre(d, fr, "HYPOTHÈSES")
        fr.down(3)
        for l in lignes:
            fr.down(self.s_hyp * 1.3)
            d.t(fr.x, fr.y, l, S.f_b, self.s_hyp, S.mut)

    # --- colonne 2 : cordons, efforts, groupe
    def table_cordons(self, d, fr):
        C = self.C
        res = C.res
        rows = []
        g = res.get("gouvernant") or {}
        g_ch = next((c["chaine"] for c in res.get("cordons", []) if c["nom"] == g.get("cordon")), None)
        chaines = sorted(res.get("chaines", []), key=lambda c: -c["taux"])
        montres = chaines[:16]
        for c in montres:
            gouv = c["nom"] == g_ch
            rows.append([("lab", c["nom"] + (" (pleine pén.)" if c.get("pleine") else ""), gouv), ("num", _fmt(c["a"], 1)),
                         ("num", _fmt(c["l_eff"], 0)), ("num", _fmt(c["f_max"], 0)), ("eta", _pct(c["taux"]), c["taux"] <= 1.0, gouv), ("ref", c["position"])])
        for c in res.get("cordons_exclus", [])[:4]:
            rows.append([("ref", c["chaine"]), ("num", _fmt(c["a"], 1)), ("num", "—"), ("num", "—"), ("ref", "exclu"), ("ref", "ne compte pas")])
        if not rows:
            rows = [[("ref", "aucun cordon utile"), ("ref", ""), ("ref", ""), ("ref", ""), ("ref", ""), ("ref", "")]]
        note = None
        if len(chaines) > 16:
            reste = chaines[16:]
            note = f"+ {len(reste)} cordon(s) non montrés, tous ≤ {_pct(max(c['taux'] for c in reste))} (carte complète en page 2)"
        w = fr.w
        cols = [("CORDON", w - 26 - 30 - 36 - 28 - 34, "left"), ("a", 26, "right"), ("l_eff", 30, "right"), ("|f| N/mm", 36, "right"),
                ("η", 28, "right"), ("POINT", 34, "left")]
        self.table(d, fr, "CORDONS — gorge, longueur, force, taux", cols, rows, note)

    def table_efforts(self, d, fr):
        C = self.C
        e = C.cas["efforts"]
        rows = []
        for cle, lib, unite, aide in CF.EFFORTS[C.cas["config"]]:
            v = float(e.get(cle, 0) or 0)
            rows.append([("lab", lib.split(" (")[0], abs(v) > 0), ("num", _fmt(v, 1) + " " + unite), ("ref", aide)])
        w = fr.w
        cols = [("EFFORT", 34, "left"), ("VALEUR", 46, "right"), ("SENS", w - 80, "left")]
        nature = "service" if C.meth.mode == K.ELS else "calcul (ELU)"
        self.table(d, fr, f"EFFORTS — {nature}, sens du dessin", cols, rows)
        pr = C.res.get("proprietes") or {}
        if pr:
            ef = C.res.get("efforts")
            # (SDR-12) les symboles du texte courant s'écrivent sans souligné, comme « γM2 », « fu », « βw » de la note
            txt = (f"Groupe : Aw {_fmt(pr.get('A_w', 0), 0)} mm², G ({_fmt(pr.get('xG', 0), 1)} ; {_fmt(pr.get('yG', 0), 1)}), "
                   f"Ix {_fmt(pr.get('Ix', 0) / 1e4, 1)}, Iy {_fmt(pr.get('Iy', 0) / 1e4, 1)}, Ixy {_fmt(pr.get('Ixy', 0) / 1e4, 1)}, "
                   f"J {_fmt(pr.get('J', 0) / 1e4, 1)} cm⁴ · βLw {_fmt(C.res.get('beta_Lw', 1.0), 3)}")
            if ef is not None:
                txt += (f" · au point de référence ({_fmt(ef.reference[0], 0)} ; {_fmt(ef.reference[1], 0)} ; {_fmt(ef.reference[2], 0)}) : "
                        f"Vx {_fmt(ef.Vx / 1e3)} kN, Vy {_fmt(ef.Vy / 1e3)} kN, N {_fmt(ef.N / 1e3)} kN, Mx {_fmt(ef.Mx / 1e6, 2)}, "
                        f"My {_fmt(ef.My / 1e6, 2)}, Mz {_fmt(ef.Mz / 1e6, 2)} kN·m")
            for l in d.wrap(txt, self.S.f_b, self.s_hyp, fr.w):
                fr.down(self.s_hyp * 1.3)
                d.t(fr.x, fr.y, l, self.S.f_b, self.s_hyp, self.S.mut)

    # --- colonne 3 : vérifications par point, comparaison, conclusion
    def lignes_points(self, tous: bool = False, hauteur=None):
        """Les points à imprimer : tous s'ils tiennent (≤ 14 en page 1, ≤ 36 en page 2), sinon le
        pire point de chaque cordon (les points d'un cordon — ses bouts, son milieu, les maximums
        intérieurs d'un arc — n'apprennent rien de plus que le pire du cordon).
        ``hauteur(p)`` : le nombre de lignes de la rangée du point (son nom replié dans sa colonne) —
        « tenir » se compte en LIGNES, pas en rangées (audit du 28/11/2026, SDR-11 : douze points d'un
        SHS par quatre tronçons, « pourtour · tronçon 1 » sur deux lignes, débordaient de 7 pt)."""
        res = self.C.res
        pts = sorted(res.get("points", []), key=lambda p: -p["taux"])
        chaines = {c["nom"]: c["chaine"] for c in res.get("cordons", [])}
        limite = 36 if tous else N_POINTS_P1
        if len(pts) <= limite and sum(hauteur(p) if hauteur else 1 for p in pts) <= limite:
            return pts, chaines, ""
        pires, vus = [], set()
        for p in pts:
            ch = chaines.get(p["cordon"], p["cordon"])
            if ch not in vus:
                vus.add(ch)
                pires.append(p)
        if tous:
            return pires[:40], chaines, f"le pire point de chacun des {len(pires)} cordons ({len(pts)} points calculés)"
        if len(pires) <= limite:
            return pires, chaines, f"le pire point de chaque cordon ({len(pts)} points calculés) — détail en page 2"
        return pires[:limite], chaines, f"les {limite} cordons les plus chargés sur {len(pires)} ({len(pts)} points calculés) — suite en page 2"

    def table_points(self, d, fr, tous: bool = False):
        C, S = self.C, self.S
        res = C.res
        if not res.get("points"):
            return
        g = res["gouvernant"]
        w = fr.w
        w_nom = w - 30 - 30 - 26 - 26 - 26 - 30 - 28
        noms = {c["nom"]: c["chaine"] for c in res.get("cordons", [])}

        def hauteur(p):                     # les lignes de la rangée : le nom du cordon replié dans sa colonne (kit.table)
            return len(d.wrap(noms.get(p["cordon"], p["cordon"]), S.f_b, self.s_tab, w_nom - 4))
        montres, chaines, note = self.lignes_points(tous, hauteur)
        self.points_montres = len(montres)
        rows = []
        for p in montres:
            gouv = p is g
            rows.append([("lab", chaines.get(p["cordon"], p["cordon"]), gouv), ("ref", p["position"]), ("num", _fmt(p["f"], 0)),
                         ("num", _fmt(p["sigma_perp"], 0)), ("num", _fmt(p["tau_perp"], 0)), ("num", _fmt(p["tau_par"], 0)),
                         ("num", _fmt(p["sigma_c"], 0)), ("eta", _pct(p["taux"]), p["taux"] <= 1.0, gouv)])
        cols = [("CORDON", w_nom, "left"), ("POINT", 30, "left"), ("|f|", 30, "right"), ("σ⊥", 26, "right"),
                ("τ⊥", 26, "right"), ("τ∥", 26, "right"), ("σ_c", 30, "right"), ("η", 28, "right")]
        # (SDR-12) des titres de bloc qui TIENNENT dans leur colonne : avant, « … N/mm et N/mm², t… » se coupait
        self.table(d, fr, "VÉRIFICATIONS PAR POINT — N/mm, N/mm², taux", cols, rows, note or None)

    def verification(self, d, fr):
        """La vérification au point gouvernant, écrite comme à la main : le critère de la
        méthode choisie en typographie mathématique, puis les substitutions numériques
        (groupe, point, critère) — chacune testée contre le moteur (``formules.py``)."""
        C, S = self.C, self.S
        fo = C.formules()
        if not fo["critere"]:
            return
        cle = C.methode_point()
        # un titre qui tient (SDR-12 : « … — Eurocod… ») ; la méthode est dans le bandeau et dans le critère qui suit
        self.titre(d, fr, "VÉRIFICATION AU POINT GOUVERNANT — " + TITRES_COURTS[cle])
        fr.down(2)
        # le plafond σ⊥ : signé (EC3) ; la convention interne |σ⊥| a son écriture, nommée
        cle_math = "directionnelle_abs" if cle == "directionnelle" and C.meth.plafond_compression else cle
        formula(d, fr, "", FO.CRITERES_MATH[cle_math], S.ms(), 7.6 * self.k, S.mut, S.f_b, 5.8, lead=1.0, min_size=5.5)
        for titre, cles in (("Groupe", "groupe"), ("Point gouvernant", "point"), ("Critère", "critere")):
            subs = fo[cles]
            if not subs:
                continue
            fr.down(self.s_hyp * 1.5)
            d.t(fr.x, fr.y, titre.upper(), S.f_v, 5.4, S.mut, track=1.1)
            for sub in subs:
                # l'écriture de la note (formules.ecrire, SDR-12) : « (−157,9)² » comme l'écran, les composantes reprises
                # à une décimale comme leurs lignes, les taux d'un max en pourcentage
                for l in d.wrap(FO.ecrire(sub), S.f_b, self.s_hyp, fr.w - 4):
                    fr.down(self.s_hyp * 1.3)
                    d.t(fr.x + 4, fr.y, l, S.f_b, self.s_hyp, S.ink)
        fr.down(2)

    def conclusion(self, d, x, w):
        S, C = self.S, self.C
        res = C.res
        libelle, cle = STATUTS[res["statut"]]
        col = {"ok": S.ok, "att": S.att, "ko": S.ko, "mut": S.mut}[cle]
        if res["statut"] == ET.REFUS or not res.get("gouvernant"):
            txt = _raison(res)
        else:
            g = res["gouvernant"]
            ch = next((c["chaine"] for c in res["cordons"] if c["nom"] == g["cordon"]), g["cordon"])
            ou = f"{ch}, {g['position']}" + (" (pleine pénétration : la pièce gouverne)" if g.get("pleine") else "")
            # le verdict lit le STATUT du moteur (tous les contrôles), jamais le seul taux : une réserve ouverte n'est
            # jamais une conclusion verte (constat du cahier, 03/12/2026 : « Conforme 4 % » à côté d'un « DÉPASSÉ »)
            tient = not CT.depasse(res["taux_max"])
            if g.get("pleine"):
                porte = ("La soudure vaut la pièce : sa section porte les efforts saisis." if tient else
                         "La section de la pièce ne porte pas les efforts saisis : épaisseur, longueur ou réduction d'effort à étudier.")
            else:
                porte = ("Les cordons portent les efforts saisis." if tient else
                         "Les cordons ne portent pas les efforts saisis en l'état : gorge, longueur, cordons supplémentaires ou réduction d'effort à étudier.")
            txt = f"Taux maximal {_pct(res['taux_max'])} sur {ou}, selon {MODES_PHRASE[C.meth.mode]}. " + porte
            rs = [c for c in CT.reserves(res.get("controles", [])) if c["famille"] not in (CT.RESISTANCE, CT.PIECE)]
            nc = _courtes([c for c in rs if c["etat"] == CT.DEPASSE])
            av = _courtes([c for c in rs if c["etat"] != CT.DEPASSE])
            if nc:
                txt += " Non conforme : " + " ; ".join(nc) + "."
            if av:
                txt += " À vérifier : " + " ; ".join(av) + "."
        lignes = d.wrap(txt, S.f_b, 6.6, w - 16)
        h = 13 + 9 + len(lignes) * 6.6 * 1.3 + 8
        y0 = BAS
        d.box(x, y0, w, h, fill=mix(S.panel, "#FFFFFF", 0.3), stroke=col, lw=0.8, r=3)
        d.t(x + 8, y0 + h - 11, "CONCLUSION", S.f_v, 6.2, col, track=1.3)
        yy = y0 + h - 11 - 9
        for l in lignes:
            d.t(x + 8, yy, l, S.f_b, 6.6, S.ink)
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
        self.colonne_dessin(d, f1)
        self.table_cordons(d, f2)
        self.table_efforts(d, f2)
        hc = self.conclusion(d, x3, w3)
        f3.bottom = BAS + hc + 6
        self.table_points(d, f3)
        self.verification(d, f3)
        d.t(M, 24, d.fit(LEGENDE, S.f_b, 5.6, W - 2 * M), S.f_b, 5.6, S.mut)
        d.t(M, 16.5, d.fit(NOTATIONS, S.f_b, 5.6, W - 2 * M), S.f_b, 5.6, S.mut)
        for f in (f1, f2, f3):
            if f.overflow() > 1.0:
                self.warnings.append(f"page 1, colonne {f.x:.0f} : {f.overflow():.0f} pt")
        return self.warnings


CART_H = 40


class Methode:
    """Page 2 · MÉTHODE ET DÉTAIL."""

    def __init__(self, calc: Calcul, doc_meta: Dict, k: float = 1.0, echelle: Optional[float] = None, points_p1: int = 0):
        self.C, self.doc, self.k = calc, doc_meta, k
        self.S = Encre()
        self.warnings: List[str] = []
        self.s = 6.3 * k
        self.echelle = echelle
        self.points_p1 = points_p1
        self.note1 = Note(calc, doc_meta, k)

    def titre(self, d, fr, txt):
        S = self.S
        fr.down(11)
        d.t(fr.x, fr.y, d.fit(txt, S.f_v, 6.2, fr.w - 1.3 * len(txt)), S.f_v, 6.2, S.acc, track=1.3)
        fr.down(3)
        d.line(fr.x, fr.y, fr.x1, fr.y, mix(S.rule, S.ink, 0.12), 0.5)
        fr.down(2)

    def paragraphe(self, d, fr, txt, col=None, gras=False):
        S = self.S
        for l in d.wrap(txt, "Carlito-Bold" if gras else S.f_b, self.s, fr.w):
            fr.down(self.s * 1.32)
            d.t(fr.x, fr.y, l, "Carlito-Bold" if gras else S.f_b, self.s, col or S.ink)
        fr.down(self.s * 0.5)

    def section(self, d, fr, sec):
        self.titre(d, fr, sec["titre"].upper())
        for p in sec["paragraphes"]:
            self.paragraphe(d, fr, p)

    def carte_taux(self, d, fr):
        C, S = self.C, self.S
        ch = sorted(C.res.get("chaines", []), key=lambda c: -c["taux"])
        if not ch:
            return
        self.titre(d, fr, "CARTE DES TAUX — tous les cordons")
        larg = fr.w
        for c in ch:
            fr.down(self.s * 1.45)
            col = {"p": S.ok, "f": S.att, "r": S.ko}.get(bande(c["taux"]), S.mut)          # les seuils du site (affichage.bande)
            d.t(fr.x, fr.y, d.fit(f"{c['nom']} · a{_g(c['a'])} · {_fmt(c['l_eff'], 0)} mm", S.f_b, self.s * 0.95, larg * 0.52), S.f_b, self.s * 0.95, S.ink)
            x0 = fr.x + larg * 0.55
            wb = larg * 0.33
            d.box(x0, fr.y - 0.5, wb, 3.6, fill=mix(S.rule, "#FFFFFF", 0.4))
            d.box(x0, fr.y - 0.5, wb * min(1.0, c["taux"]), 3.6, fill=col)
            d.t(fr.x + larg, fr.y, _pct(c["taux"]), "Carlito-Bold", self.s * 0.95, col, "right")
        fr.down(3)

    def cartouche(self, d):
        S, C, doc = self.S, self.C, self.doc
        W = d.W
        x0, y0, w, h = M, M, W - 2 * M, CART_H
        d.box(x0, y0, w, h, stroke=S.ink, lw=0.9)
        cas = C.cas
        ech = "—"
        if self.echelle:
            ech = "1:" + f"{2.8346 / self.echelle:.0f}"
        ident = " · ".join(str(x) for x in (doc.get("projet"), doc.get("partie")) if x)
        m = C.meth
        meth = MODES[m.mode] + (f" · k = {_g(m.k)} kg/(mm·cm)" if m.mode == K.ELS else (" · directionnelle" if m.ec == K.DIRECTIONNELLE else " · simplifiée"))
        p = cas["params"]
        nuances = f"A {p.get('nuance_A', 'S235')} / B {p.get('nuance_B', 'S235')}"
        # (SDR-12) la configuration SANS l'acier (il a sa case, nuances comprises) ; une case qui ne tient pas sur ses deux
        # lignes se replie sur trois, plus petite — jamais coupée (avant : « acier A S235 / B S2… », « â… »)
        cases = [("CAS", cas["nom"], ident or "—", 0.14),
                 ("CONFIGURATION", f"{cas['config']} · {CF.CONFIGS[cas['config']]['libelle']}", C.configuration().split(" : ", 1)[-1], 0.32),
                 ("MÉTHODE", meth, f"γM2 {_g(m.gamma_M2)} · g {_g(m.g)} · γF {_g(m.gamma_F)}", 0.18),
                 ("ACIER", f"référence {C.acier['nuance_ref']}", f"{nuances} · fu {_g(C.acier['fu'])} · βw {_g(C.acier['bw'])}", 0.14) if C.acier
                 else ("ACIER", "référence —", nuances, 0.14),
                 ("DATE · INDICE", str(doc.get("date", "")), "indice " + str(doc.get("indice", "")), 0.11),
                 ("ÉCHELLE DU DESSIN", ech, "A4 paysage", 0.11)]
        x = x0
        for i, (lab, l1, l2, part) in enumerate(cases):
            cw = w * part
            if i:
                d.line(x, y0 + 2, x, y0 + h - 2, S.rule, 0.6)
            d.t(x + 6, y0 + h - 10, lab, S.f_v, 5.4, S.mut, track=1.2)
            self.cellule(d, x + 6, y0, h, cw - 12, str(l1), str(l2 or ""))
            x += cw

    def cellule(self, d, x, y0, h, larg, l1, l2):
        """Les deux lignes d'une case du cartouche : l1 en gras, l2 dessous, chacune sur une ligne quand elle tient ;
        sinon l1 et l2 repliées sur trois lignes au plus, la taille réduite s'il le faut (SDR-12 : rien n'est coupé)."""
        S = self.S
        if d.w(l1, "Carlito-Bold", 6.6) <= larg and (not l2 or d.w(l2, S.f_b, 6.2) <= larg):
            d.t(x, y0 + h - 21, l1, "Carlito-Bold", 6.6, S.ink)
            if l2:
                d.t(x, y0 + h - 32, l2, S.f_b, 6.2, S.ink)
            return
        for k in (1.0, 0.92, 0.85, 0.78):
            s1, s2 = 6.6 * k, 6.2 * k
            lignes = [(t, "Carlito-Bold", s1) for t in d.wrap(l1, "Carlito-Bold", s1, larg)]
            lignes += [(t, S.f_b, s2) for t in (d.wrap(l2, S.f_b, s2, larg) if l2 else [])]
            if len(lignes) <= 3:
                break
        y = y0 + h - 19.5
        for t, f, s in lignes[:3]:
            d.t(x, y, t if len(lignes) <= 3 else d.fit(t, f, s, larg), f, s, S.ink)
            y -= 7.2

    def construire(self, d):
        S = self.S
        W, H = d.W, d.H
        y = H - M - 4
        d.t(M, y, self.doc.get("bureau", ""), S.f_v, 8.0, S.acc, track=1.4)
        d.t(W - M, y, TITRE + " · cas " + self.C.cas["nom"], S.f_b, 7.6, S.mut, "right")
        y -= 16
        d.t(M, y, "MÉTHODE ET DÉTAIL", S.f_h, 13.5, S.ink)
        d.t(W - M, y, d.fit("Références : " + " · ".join(ME.REFERENCES), S.f_b, 6.2, W - 2 * M - 150), S.f_b, 6.2, S.mut, "right")
        y -= 7
        d.line(M, y, W - M, y, S.ink, 1.0)
        top = y - 6
        bas = M + CART_H + 10
        wc = (W - 2 * M - 2 * GAP) / 3.0
        frames = [Frame(M + i * (wc + GAP), top, wc, bas) for i in range(3)]
        for i in (1, 2):
            d.line(frames[i].x - GAP / 2, top, frames[i].x - GAP / 2, bas, S.rule, 0.45)
        # la méthode CHOISIE seulement : le texte de l'autre méthode n'est pas imprimé
        els = self.C.meth.mode == K.ELS
        secs = [s for s in ME.SECTIONS if not (s["titre"].startswith("Eurocode") and els) and not (s["titre"].startswith("Méthode ELS") and not els)]
        for sec in secs[:2]:
            self.section(d, frames[0], sec)
        for sec in secs[2:3]:
            self.section(d, frames[1], sec)
        for sec in secs[3:]:
            self.section(d, frames[2], sec)
        self.carte_taux(d, frames[2])
        pts = self.C.res.get("points") or []
        if len(pts) > self.points_p1:
            self.note1.s_tab, self.note1.lead = 5.6 * self.k, 7.6 * self.k
            self.note1.table_points(d, frames[2], tous=True)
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
    n2 = Methode(calc, doc_meta, k, n1.echelle, n1.points_montres)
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
    doc_meta["titre"] = "Note de calcul — soudures"
    calc = Calcul(etat, cas)
    if chemin is None:
        fd, chemin = tempfile.mkstemp(suffix=".pdf", prefix="note_soudures_")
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
