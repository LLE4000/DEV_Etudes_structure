# -*- coding: utf-8 -*-
"""Maquette « garde-corps : proposition » — les SCÈNES.

Une scène = un état du garde-corps, une rubrique ouverte, une pièce choisie. L'état est modifié par les fonctions
mêmes de l'écran du site (``api_web.garde_corps.modifier``, ``choisir_section``) et calculé par le moteur : aucun
chiffre n'est recopié. Pour chaque scène, ce module écrit les trois morceaux de l'écran PROPOSÉ — la colonne des
données, la feuille du dessin, la colonne des résultats — que ``captures.js`` pose dans la vraie page du site.

    python3 site/maquettes/garde_corps/maquette.py <dossier de sortie>

Ce qui est proposé (et que le site ne fait pas aujourd'hui) est écrit ici, jamais dans ``api_web`` ni dans ``site/web``.
"""
import copy
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(ICI, "..", "..", "..")))
sys.path.insert(0, ICI)

from acier.garde_corps import charges as CH, etat as ET, types as TY     # noqa: E402
from api_web import commun as C, garde_corps as GC                         # noqa: E402
import dessins as DS                                                       # noqa: E402

E = GC.E
# la place du dessin dans la page, par format (mesurée dans la page réelle : .draw.dessin svg)
FORMATS = {"pc": (648.0, 675.0), "tablette_paysage": (696.0, 563.0), "tablette_portrait": (718.0, 420.0)}


# ------------------------------------------------------------------ découper le formulaire du site

VIDES = {"input", "br", "img", "hr", "meta", "link"}


def enfants(corps: str, maxi: Optional[int] = None) -> List[str]:
    """Les éléments de premier niveau d'un morceau de HTML écrit par les aides du site."""
    out, prof, debut = [], 0, 0
    for m in re.finditer(r"<(/?)([a-zA-Z][\w-]*)([^>]*?)(/?)>", corps):
        if m.group(1):
            prof -= 1
            if prof == 0:
                out.append(corps[debut:m.end()])
        elif m.group(2).lower() in VIDES or m.group(4):
            if prof == 0:
                out.append(corps[m.start():m.end()])
        else:
            if prof == 0:
                debut = m.start()
            prof += 1
        if maxi and len(out) >= maxi:
            break
    return out


def rangees(form: str, cle: str) -> List[str]:
    """Les lignes d'une rubrique du formulaire du site (« gc », « tr », « rp », « ch », « fx », « me »)."""
    j = form.index('<div class="rows">', form.index(f'data-sec="{cle}"'))
    bloc = enfants(form[j:], 1)[0]
    return enfants(bloc[len('<div class="rows">'):-len("</div>")])


# ------------------------------------------------------------------ les pictogrammes (des icônes d'interface, pas des dessins calculés)

def _svg(w: int, h: int, corps: str) -> str:
    return (f'<svg viewBox="0 0 {w} {h}" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true">{corps}</svg>')


def picto_type(cle: str) -> str:
    xs = (12, 48, 84)
    o = []
    if cle == "murale":
        o.append('<rect x="4" y="3" width="88" height="38" rx="2" fill="currentColor" fill-opacity=".08" stroke="none"/>')
        for x in range(10, 92, 9):
            o.append(f'<path d="M{x} 41l-6 -6" stroke-width=".8" opacity=".45"/>')
        o.append('<path d="M9 17H87" stroke-width="3"/>')
        for x in (22, 48, 74):
            o.append(f'<path d="M{x} 17v7" stroke-width="2"/><circle cx="{x}" cy="26" r="2.2" stroke-width="1.4"/>')
        return _svg(96, 44, "".join(o))
    o.append('<path d="M3 40H93" stroke-width="1.2" opacity=".55"/>')
    for x in xs:
        o.append(f'<path d="M{x} 9V40" stroke-width="2.4"/>')
    o.append('<path d="M9 8H87" stroke-width="3"/>')
    if cle == "barreaudage":
        o.append('<path d="M12 34H84" stroke-width="1.6"/>')
        for a in xs[:-1]:
            for i in range(1, 6):
                o.append(f'<path d="M{a + 6 * i} 10V34" stroke-width="1"/>')
    elif cle == "lisses":
        for y in (16, 23, 30):
            o.append(f'<path d="M12 {y}H84" stroke-width="1.5"/>')
    elif cle == "panneau":
        o.append('<path d="M12 34H84" stroke-width="1.6"/>')
        for a in xs[:-1]:
            o.append(f'<rect x="{a + 4}" y="13" width="28" height="18" rx="1" stroke-width="1" fill="currentColor" fill-opacity=".07"/>')
            o.append(f'<path d="M{a + 8} 22l6 -6M{a + 11} 26l8 -8" stroke-width=".8" opacity=".6"/>')
    return _svg(96, 44, "".join(o))


def picto_forme(cle: str) -> str:
    d = {"droit": ("M8 14H48", [(8, 14), (28, 14), (48, 14)]),
         "L": ("M8 8H40V22", [(8, 8), (24, 8), (40, 8), (40, 22)]),
         "U": ("M12 22V8H44V22", [(12, 22), (12, 8), (28, 8), (44, 8), (44, 22)])}[cle]
    pts = "".join(f'<circle cx="{x}" cy="{y}" r="2.2" fill="currentColor" stroke="none"/>' for x, y in d[1])
    return _svg(56, 28, f'<path d="{d[0]}" stroke-width="1.8"/>{pts}')


def picto_fixation(cle: str) -> str:
    beton = 'fill="currentColor" fill-opacity=".12" stroke="none"'
    if cle == "platine":
        c = (f'<rect x="4" y="27" width="48" height="11" {beton}/><path d="M4 27H52" stroke-width="1"/>'
             '<path d="M28 4V24" stroke-width="5" stroke-linecap="butt"/><path d="M16 25.5H40" stroke-width="3" stroke-linecap="butt"/>'
             '<path d="M20 22V34M36 22V34" stroke-width="1.4"/>')
    elif cle == "laterale":
        c = (f'<rect x="4" y="16" width="24" height="22" {beton}/><path d="M4 16H28V38" stroke-width="1"/>'
             '<path d="M35 3V32" stroke-width="5" stroke-linecap="butt"/><path d="M30 18V32" stroke-width="3" stroke-linecap="butt"/>'
             '<path d="M20 21H40M20 29H40" stroke-width="1.4"/>')
    elif cle == "soudee":
        c = ('<path d="M6 28H50M6 37H50M28 28V37" stroke-width="2.4" stroke-linecap="butt"/>'
             '<path d="M28 4V27" stroke-width="5" stroke-linecap="butt"/>'
             '<path d="M24.5 27l-4 0l4 -4zM31.5 27l4 0l-4 -4z" fill="currentColor" stroke="none"/>')
    else:
        c = (f'<rect x="4" y="20" width="48" height="18" {beton}/><path d="M4 20H22M34 20H52" stroke-width="1"/>'
             '<path d="M22 20V34H34V20" stroke-width="1" stroke-dasharray="2 2"/><path d="M28 4V32" stroke-width="5" stroke-linecap="butt"/>')
    return _svg(56, 40, c)


# ------------------------------------------------------------------ une scène

TYPES_COURTS = {"barreaudage": "Barreaudage", "lisses": "Lisses", "panneau": "Panneau", "main_courante": "Main courante", "murale": "Murale"}
USAGES_COURTS = {"A": "A", "B": "B", "C1": "C1", "C2-C4": "C2 à C4", "D": "D", "C5": "C5", "E": "E", "ind": "Plateforme", "perso": "Libre"}
# un critère du moteur → son nom court dans la ligne dépliée, dans un ORDRE FIXE (le symbole, lui, est lu dans la formule du moteur)
CRITERES = {"Contrainte équivalente": "Flexion", "Cisaillement": "Cisaillement", "Flèche": "Flèche", "Déversement": "Déversement",
            "Ancrages · traction": "Traction", "Ancrages · traction et cisaillement": "Interaction", "Platine · flexion": "Flexion",
            "Cordons de soudure": "Cordons"}
ORDRE = list(CRITERES)
DETAILS_VUES = [("coupe", "Coupe A-A"), ("charges", "Charges"), ("schema", "Schéma"), ("fixation", "Fixation"), ("plan", "Plan")]
RUBRIQUE_DE = {"montant": "mo", "lisse": "mc", "barreau": "rp", "lisse_inter": "rp", "console": "mo", "soudure": "fx", "ancrage": "fx", "platine": "fx"}


def _n(x: float, nd: int = 1) -> str:
    """Une valeur de saisie, comme le formulaire du site l'écrit (0,5 ; 1 100)."""
    return DS.nb(x, 3, 0) if nd is None else DS.nb(x, nd, 1 if nd else 0)


class Scene:
    def __init__(self, nom: str, ouvert: str, sel: Optional[str] = None, detail: str = "coupe", mods: Sequence[Tuple[Sequence, object]] = (),
                 sections: Sequence[Tuple[str, str]] = (), categorie_ref: Optional[str] = None, formats: Sequence[str] = ("pc",)):
        self.nom, self.ouvert, self.sel, self.detail, self.formats = nom, ouvert, sel, detail, formats
        self.categorie_ref = categorie_ref
        self.etat = GC.nouvel_etat()
        for chemin, valeur in mods:
            refus = GC.modifier(self.etat, list(chemin), valeur)
            if refus:
                raise ValueError(f"{nom} : {refus}")
        for role, section in sections:
            GC.choisir_section(self.etat, role, section)
        self.cas = GC._cas(self.etat)
        self.res = ET.verifier(self.cas)
        self.blocs = GC._blocs(self.res)
        self.opt = GC._optimaux(self.cas) if self.res["statut"] != ET.REFUS else {}
        self.taux = {e["cle"]: e["taux"] for e in self.res["elements"]}

    # --- ce qui ne tient pas, par rubrique (le nom de la rubrique en rouge : règle E4 de la charte)
    def rubriques_en_defaut(self) -> List[str]:
        return sorted({RUBRIQUE_DE[k] for k, t in self.taux.items() if t > 1.0 and k in RUBRIQUE_DE})

    # --- ce qui tiendrait, pour la fixation : essais par le moteur (le site ne le fait pas aujourd'hui)
    def essai_ancrages(self) -> Optional[Dict]:
        """Le premier entraxe e_x, de 10 en 10 mm, pour lequel les ancrages tiennent sans rien casser d'autre dans la fixation."""
        if self.taux.get("ancrage", 0.0) <= 1.0:
            return None
        ex0 = float(self.cas["fixation"]["ancrage"]["ex"])
        for ex in [ex0 + 10 * i for i in range(1, 9)]:
            c = copy.deepcopy(self.cas)
            c["fixation"]["ancrage"]["ex"] = ex
            r = ET.verifier(c)
            t = {e["cle"]: e["taux"] for e in r["elements"]}
            if r["statut"] != ET.REFUS and all(t.get(k, 9.0) <= 1.0 for k in ("ancrage", "platine", "soudure")):
                return {"ex": ex, "taux": C.pct(t["ancrage"])}
        return None

    # ------------------------------------------------------------- la colonne des données
    def _suggestion(self, role: str) -> str:
        o = self.opt.get(role)
        if not o:
            return ""
        if o["retenu"]:
            return f'<div class="gp-sug ok" data-pin="sug-{role}">{C.icon("star")}<span class="t">C\'est la plus légère qui tient.</span></div>'
        fort = " fort" if self.taux.get(role, 0.0) > 1.0 else ""
        return (f'<div class="gp-sug{fort}" data-pin="sug-{role}">{C.icon("star")}<span class="t">La plus légère qui tient : <b>{C.esc(DS.nom_section(o["nom"]))}</b>'
                f' · {o["taux"]}{C.NBSP}%</span><button type="button" class="gp-app">Appliquer</button></div>')

    def _profil(self, libelle: str, sec: Dict, role: str) -> str:
        champ = (f'<div class="field gp-prof" data-pin="prof-{role}" title="Choisir une section"><span class="gp-pv">{C.esc(DS.nom_section(sec.get("nom", "")))}</span>'
                 f'<span class="u">{DS.nb(float(sec.get("masse") or 0.0), 2)}{C.NBSP}kg/m</span>{C.icon("chevron-down")}</div>')
        return C.ligne(libelle, champ, full=True)

    def _rub_garde_corps(self, R: Dict) -> Tuple[str, str]:
        typ = TY.type_de(self.cas)
        g = self.cas["geometrie"]
        tuiles = "".join(f'<button type="button" class="gp-tuile{" on" if k == typ else ""}" title="{C.esc(v["libelle"])}">{picto_type(k)}'
                         f'<span>{TYPES_COURTS.get(k, v["libelle"])}</span></button>' for k, v in TY.TYPES.items())
        formes = "".join(f'<button type="button" class="gp-tuile bas{" on" if k == g.get("forme") else ""}">{picto_forme(k)}'
                         f'<span>{v[:1].upper() + v[1:]}</span></button>' for k, v in GC.GE.FORMES.items())
        corps = (f'<div class="gp-bloc" data-pin="types"><div class="gp-lbl">Type</div><div class="gp-tuiles t3">{tuiles}</div>'
                 f'<div class="gp-note"><b>{C.esc(TY.TYPES[typ]["libelle"])}.</b> {C.esc(TY.TYPES[typ]["description"])}</div></div>'
                 f'<div class="gp-bloc" data-pin="formes"><div class="gp-lbl">Forme, vue de dessus</div><div class="gp-tuiles t3">{formes}</div></div>'
                 + "".join(R["gc"][2:]))
        return f'{TYPES_COURTS.get(typ, "")} · {g.get("forme")} · H {GC._h_tete(g.get("H"))}', corps

    def _rub_charges(self) -> Tuple[str, str]:
        ch = self.res["charges"]
        cat = ch["categorie"]
        ref = self.categorie_ref if (cat == "perso" and self.categorie_ref) else cat
        puces = ""
        for cle, lib, q, _plage in CH.CATEGORIES:
            val = f"<i>{_n(q)}</i>" if q is not None else ""
            puces += (f'<button type="button" class="gp-us{" on" if cle == ref else ""}{" libre" if q is None else ""}" title="{C.esc(lib)}">'
                      f'<b>{USAGES_COURTS[cle]}</b>{val}</button>')
        _, lib_ref, q_ref, plage = CH.categorie(ref)
        manuel = cat == "perso" and q_ref is not None and abs(q_ref - ch["qh"]) > 1e-9
        if q_ref is None:
            phrase = f"<b>{C.esc(lib_ref[:1].upper() + lib_ref[1:])}</b> : la charge se saisit ci-dessous."
        else:                                                   # la source, telle que le moteur l'écrit dans la note
            src = CH.SOURCES_CAT.get(ref) or (CH.SOURCE_QH + (f" ; plage du tableau : {plage}" if plage else ""))
            phrase = f'<b>{C.esc(lib_ref[:1].upper() + lib_ref[1:])}</b> — {_n(q_ref)}{C.NBSP}kN/m. {C.esc(src)}.'
            if manuel:
                phrase += f' <span class="gp-man-t">Remplacée ici par {_n(ch["qh"])}{C.NBSP}kN/m, saisie à la main.</span>'
        normes = {c["cle"]: c for c in CH.CHARGES}

        def charge(cle: str, nom: str) -> str:
            c = normes[cle]
            norme = c["norme"]
            if cle == "qh" and ref in CH.SOURCES_CAT:
                norme = CH.SOURCES_CAT[ref]
            court, cls = ("bureau", "b") if norme.startswith("usage du bureau") else (re.split(r" §| :|,", norme)[0], "n")
            retour = ""
            if cle == "qh" and (manuel or q_ref is None):
                court, cls, norme = "manuel", "m", CH.origine_qh(ch)
                if manuel:
                    retour = (f'<button type="button" class="gp-ret" title="Revenir à la valeur de la norme">{C.icon("undo-2")}'
                              f'{_n(q_ref)}</button>')
            champ = (f'<span class="gp-ors"><span class="gp-or {cls}" title="{C.esc(norme)}">{court}</span>{retour}</span>'
                     f'<div class="field"><input inputmode="decimal" value="{_n(ch[cle])}"><span class="u">{c["unite"]}</span></div>')
            return C.ligne(nom, champ, C.symb_math(c["symbole"])).replace('<div class="row">', f'<div class="row gp-rc" data-pin="ch-{cle}">', 1)

        corps = (f'<div class="gp-bloc" data-pin="usages"><div class="gp-lbl">Usage<span>charge {C.symb_math("q_h")} en kN/m</span></div>'
                 f'<div class="gp-usages">{puces}</div><div class="gp-note">{phrase}</div></div>'
                 '<div class="grp">Sur la main courante</div>' + charge("qh", "horizontale") + charge("qv", "verticale")
                 + '<div class="grp">Sur le remplissage</div>' + charge("Qr", "ponctuelle") + charge("qr", "pression")
                 + f'<div class="gp-plus" data-pin="options">{C.icon("chevron-right")}<span>Options</span><i>cumul {C.symb_math("q_h")} + {C.symb_math("q_v")} · '
                   f'charge P par montant · Q sur la main courante</i></div>')
        resume = (f'{C.esc(lib_ref)} · ' if q_ref is not None else "") + f'{C.symb_math("q_h")} {_n(ch["qh"])}{C.NBSP}kN/m' + (" · saisie" if manuel else "")
        return resume, corps

    def donnees(self) -> str:
        form = GC.formulaire(self.etat, self.res)
        R = {k: rangees(form, k) for k in ("gc", "tr", "rp", "fx", "me")}
        res, cas = self.res, self.cas
        geo = res["geometrie"]
        sec_m, sec_l = res.get("section_montant") or {}, (res.get("lisse") or {}).get("section") or {}
        rp = res.get("remplissage") or {}
        fx = res.get("fixation") or {}
        pl = fx.get("platine") or {}
        r1, c1 = self._rub_garde_corps(R)
        r3, c3 = self._rub_charges()
        # 2 · les travées : les lignes du site, moins le modèle de la main courante (il passe avec elle)
        c2 = "".join(x for x in R["tr"] if 'data-chemin="lisse/appuis"' not in x)
        appuis = "".join(x for x in R["tr"] if 'data-chemin="lisse/appuis"' in x).replace("<span>Main courante</span>", "<span>Appuis</span>", 1)
        # 4 et 5 · le montant, la main courante : la section se choisit ICI (plus dans le résultat)
        c4 = self._profil("Section", sec_m, "montant") + self._suggestion("montant")
        c5 = self._profil("Section", sec_l, "lisse") + self._suggestion("lisse") + appuis
        # 6 · le remplissage
        c6 = ""
        if rp.get("type") == "barreaux" and rp.get("section"):
            c6 = self._profil("Barreaux", rp["section"], "barreau") + self._suggestion("barreau")
        c6 += "".join(R["rp"]).replace(" La section des barreaux se choisit dans le résultat.", "")
        # 7 · la fixation : le type en images, puis les lignes du site
        typ_fix = cas["fixation"].get("type", "platine")
        tuiles = "".join(f'<button type="button" class="gp-tuile bas{" on" if k == typ_fix else ""}">{picto_fixation(k)}<span>{C.esc(v)}</span></button>'
                         for k, v in GC.FIXATIONS_COURTES.items())
        lignes_fx = R["fx"][1:]
        sug = self.essai_ancrages()
        if sug:
            mot = (f'<div class="gp-sug fort" data-pin="sug-ancrage">{C.icon("star")}<span class="t">Avec {C.symb_math("e_x")} = <b>{DS.nb(sug["ex"], 0)}{C.NBSP}mm</b>, '
                   f'les ancrages tiennent · {C.pc(sug["taux"])}{C.NBSP}%</span><button type="button" class="gp-app">Appliquer</button></div>')
            lignes_fx = [x + (mot if 'data-chemin="fixation/ancrage/ex"' in x else "") for x in lignes_fx]
        c7 = f'<div class="gp-bloc" data-pin="fixations"><div class="gp-tuiles t4">{tuiles}</div></div>' + "".join(lignes_fx)
        m = cas["methode"]
        nt = len(geo.get("travees") or [])
        rubriques = [
            ("gc", "Garde-corps", r1, c1, False),
            ("tr", "Travées", f'{DS.nb(geo["L_total"] / 1e3, 2)}{C.NBSP}m · {nt} travée{"s" if nt > 1 else ""} · {geo.get("n_montants", 0)} montants', c2, False),
            ("ch", "Charges", r3, c3, False),
            ("mo", "Montant", C.esc(DS.nom_section(sec_m.get("nom", ""))), c4, False),
            ("mc", "Main courante", C.esc(DS.nom_section(sec_l.get("nom", ""))) + (" · continue" if cas["lisse"].get("appuis") == "continue" else ""),
             c5, False),
            ("rp", "Remplissage", (f'{C.esc(DS.nom_section((rp.get("section") or {}).get("nom", "")))} · {C.symb_math("e_b")} {DS.nb(float(rp.get("entraxe") or 0), 0)}{C.NBSP}mm'
                                   if rp.get("type") == "barreaux" else C.esc(rp.get("libelle", "") or "sans")), c6, False),
            ("fx", "Fixation", (f'{C.esc(GC.FIXATIONS_COURTES.get(typ_fix, ""))} {DS.nb(float(pl.get("bp") or 0), 0)} × {DS.nb(float(pl.get("lp") or 0), 0)} × '
                                f'{DS.nb(float(pl.get("tp") or 0), 0)}' if pl.get("bp") else C.esc(GC.FIXATIONS_COURTES.get(typ_fix, ""))), c7, False),
            ("me", "Hypothèses", f'{GC.MODES.get(m.get("mode"))} · {m.get("nuance")} · flèche {GC._fleche_txt(m)}', "".join(R["me"]), True),
        ]
        rouges = self.rubriques_en_defaut()
        out = ""
        for i, (cle, titre, resume, corps, second) in enumerate(rubriques):
            s = C.section(i + 1, titre, resume, corps, cle == self.ouvert, cle, secondaire=second)
            s = s.replace(f'data-sec="{cle}"', f'data-sec="{cle}" data-pin="rub-{cle}"', 1)
            if cle in rouges:
                s = s.replace('<span class="tt">', '<span class="tt gp-nok">', 1)
            out += s
        return out

    # ------------------------------------------------------------- la colonne des résultats
    def _criteres(self, e: Dict) -> str:
        lignes = sorted(GC._lignes_calcul(e, self.blocs), key=lambda li: ORDRE.index(li["nom"]) if li["nom"] in ORDRE else 99)
        out = ""
        for li in lignes:
            nom = CRITERES.get(li["nom"], li["nom"])
            sym = li["formule"].split(" = ")[0].replace("<sub>eq</sub>", "<sub>éq</sub>")     # le symbole de la note (σ_éq, τ, f, η_LT, F_t…)
            sym = f"<i>{sym}</i>" if sym == "f" else ("" if sym.startswith("|") else sym)
            valeur = li["valeur"].partition(" ")[0]
            cmp_ = f'{sym + " " if sym else ""}{valeur} {"≤" if li["t"] <= 1 else "&gt;"} {li["limite"].split(" = ")[-1]}'
            niv = li["niveau"]
            out += (f'<div class="gp-crit{" gov" if li.get("gov") else ""}"><span class="k">{C.esc(nom)}</span><span class="v">{cmp_}</span>'
                    f'<div class="bar"><b class="{niv}" style="width:{min(100.0, max(2.0, 100 * li["t"])):.0f}%"></b></div>'
                    f'<span class="t {niv}">{C.pc(C.pct(li["t"]))}{C.NBSP}%</span></div>')
        return out

    def _ligne(self, e: Dict, gov: bool) -> str:
        nom, piece = GC._nom_et_piece(e)
        if e["cle"] in ET.ROLES:
            piece = DS.nom_section(piece)
        niv = C.niveau(e["taux"])
        choisi = self.sel is not None and (e["cle"] == self.sel or (self.sel == "fixation" and e["cle"] not in ET.ROLES))
        lignes = GC._lignes_calcul(e, self.blocs)
        if choisi and len(lignes) >= 2:
            det = e.get("detail") if isinstance(e.get("detail"), dict) else {}
            cas_ch = det.get("cas_charge")
            cas_txt = C.symb_math(CH.CAS_LIBELLES.get(cas_ch, f"cas {cas_ch}")) if cas_ch else ""
            return (f'<div class="el vc gp-sel{" gov" if gov else ""}" data-pin="el-{e["cle"]}"><div class="l1"><b>{C.esc(nom)}</b>'
                    f'<span class="prof"><span>{C.esc(piece)}</span></span><span class="pct {niv}">{C.pc(C.pct(e["taux"]))}{C.NBSP}%</span></div>'
                    f'<div class="gp-crits">{self._criteres(e)}</div>' + (f'<div class="gp-cas">{cas_txt}</div>' if cas_txt else "") + "</div>")
        row = C.ligne_verif(nom, GC._comparaison(e, self.blocs), C.pct(e["taux"]), niv, calcul=GC.CALCULS.get(e["cle"], ""), pk="",
                            piece=C.esc(piece), gov=gov)
        return row.replace('<div class="el vc', f'<div data-pin="el-{e["cle"]}" class="el vc' + (" gp-sel" if choisi else ""), 1)

    def resultats(self) -> str:
        res = self.res
        g = res.get("gouvernant") or {}
        niv = C.niveau(res["taux_max"])
        el_g = next((e for e in res["elements"] if e["cle"] == g.get("cle")), {})
        verdict = (f'<div class="verdict" data-pin="verdict">{C.chip(C.pct(res["taux_max"]), niv, xl=True)}<div class="gov">'
                   f'<b>{C.esc(g["libelle"].split(" · ")[0])}</b>{GC._comparaison(el_g, self.blocs) if el_g else ""}</div></div>')
        groupes: Dict[int, List[Tuple[Dict, str]]] = {0: [], 1: []}
        for e in res["elements"]:
            groupes[0 if e["cle"] in ET.ROLES else 1].append((e, self._ligne(e, e["cle"] == g.get("cle"))))
        blocs = ""
        for i, titre in enumerate(GC.BLOCS):
            if not groupes[i]:
                continue
            t = max(e["taux"] for e, _ in groupes[i])
            nb_ = C.niveau(t)
            efforts = GC._charges_txt(res) if i == 0 else C.esc((res.get("fixation") or {}).get("libelle", "").capitalize())
            blocs += E.bloc(i, titre, GC.CLASSES_BLOC.get(nb_, "inc"), f"{C.STATUTS[nb_][1]} · {C.pc(C.pct(t))}{C.NBSP}%", efforts,
                            "".join(r for _, r in groupes[i]), theme=True).replace("<section ", f'<section data-pin="bloc-{i}" ', 1)
        pied = C.infos(("Masse indicative de l'acier", f'{C.fr(res.get("masse") or 0, 0)}{C.NBSP}kg'))
        nom = C.esc(self.cas.get("nom") or "G1")
        dims = f'{C.esc(res.get("type_libelle", ""))} · {C.esc(res["geometrie"].get("phrase", ""))}'
        return f'<div class="pbody">{E.tete_resultats(nom, dims)}{verdict}<div class="et-blocs">{blocs}</div>{pied}</div>'

    # ------------------------------------------------------------- la feuille du dessin
    def vues(self) -> str:
        actif = "schema" if self.detail in ("montant", "lisse", "barreau") else self.detail
        return ('<span class="gp-vl">Élévation +</span>'
                + "".join(f'<button type="button" class="{"on" if k == actif else ""}">{t}</button>' for k, t in DETAILS_VUES))

    def entete(self) -> str:
        """L'en-tête de la feuille, écrit par le site ; les charges y sont écrites avec leurs indices (q_h, pas « qh »)."""
        h = GC._entete(self.res, "Élévation et " + DS.DETAILS.get(self.detail, self.detail).lower())
        return re.sub(r'(<div class="l3">).*?(</div>)', lambda m: m.group(1) + GC._charges_txt(self.res) + m.group(2), h, count=1, flags=re.S)

    def feuille(self, fmt: str) -> str:
        w, h = FORMATS[fmt]
        manuel = ("qh",) if (self.res["charges"]["categorie"] == "perso" and self.categorie_ref) else ()
        return DS.feuille(self.res, w, h, self.detail, self.sel, ident="gp", manuel=manuel)

    def ecrire(self, dossier: str) -> Dict:
        d = {"nom": self.nom, "ouvert": self.ouvert, "sel": self.sel, "detail": self.detail, "formats": list(self.formats),
             "donnees": self.donnees(), "resultat": self.resultats(), "vues": self.vues(), "entete": self.entete(),
             "feuilles": {f: self.feuille(f) for f in self.formats},
             "taux": {k: round(v, 4) for k, v in self.taux.items()}, "taux_max": round(self.res["taux_max"], 4), "statut": self.res["statut"]}
        with open(os.path.join(dossier, f"{self.nom}.json"), "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        return d


def scenes() -> List[Scene]:
    D = [(["charges", "categorie"], "D")]
    s_nc = Scene("nc_montant", "mo", "montant", "montant", mods=D)
    leger = s_nc.opt["montant"]["nom"]                      # la section la plus légère qui tient, dite par le moteur
    s_fx = Scene("nc_fixation", "fx", "fixation", "fixation", mods=D, sections=[("montant", leger)])
    essai = s_fx.essai_ancrages()
    out = [
        Scene("montant", "mo", "montant", "montant", formats=("pc", "tablette_paysage", "tablette_portrait")),
        Scene("garde_corps", "gc", None, "coupe"),
        Scene("charges", "ch", None, "charges"),
        Scene("charges_manuel", "ch", None, "charges", mods=[(["charges", "categorie"], "perso"), (["charges", "qh"], "0,7")], categorie_ref="A"),
        Scene("main_courante", "mc", "lisse", "lisse"),
        Scene("barreaux", "rp", "barreau", "barreau"),
        Scene("fixation", "fx", "fixation", "fixation"),
        s_nc, s_fx,
    ]
    if essai:
        out.append(Scene("nc_fin", "fx", "fixation", "fixation", mods=D + [(["fixation", "ancrage", "ex"], DS.nb(essai["ex"], 0))],
                         sections=[("montant", leger)]))
    return out


def main(dossier: str) -> None:
    os.makedirs(dossier, exist_ok=True)
    index = []
    for sc in scenes():
        d = sc.ecrire(dossier)
        index.append({"nom": d["nom"], "formats": d["formats"]})
        print(f'{d["nom"]:16s} {d["statut"]:10s} η = {100 * d["taux_max"]:.1f} %  ' + "  ".join(f"{k} {100 * v:.0f}" for k, v in d["taux"].items()))
    with open(os.path.join(dossier, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ICI, "scenes"))
