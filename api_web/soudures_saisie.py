# -*- coding: utf-8 -*-
"""Soudures (api_web/soudures.py) — LES CHAMPS : la géométrie et la soudure des gabarits C1 à C7, le tableau des cordons
libres, et ce que l'écran « phrase » pose autour (la carte, la toile, le résumé).
"""
import html
import math
import re
from typing import Dict, List, Optional, Tuple

from acier.profiles import catalogue as CAT
from acier.profiles import familles as FA
from acier.profiles.designation import ecrite
from acier.soudures import configurations as CF
from acier.soudures import controles as CT
from acier.soudures import libres as LB
from acier.soudures import criteres as K
from acier.soudures import etat as ET
from acier.soudures import formules as FO

from . import commun as C
from . import soudures_carte as SCT
from . import soudures_phrase as SP
from . import soudures_mots as SM
from . import soudures_resultat as SR

_BALISES = re.compile(r"<[^>]+>")


def _texte(h: str) -> str:
    """Le TEXTE d'un fragment HTML du module (une phrase de l'écran, des indices <sub>) : pour une aide au survol, une
    ligne de l'en-tête d'une vue."""
    return html.unescape(_BALISES.sub("", h))


def _grp(titre: str, aide: str = "") -> str:
    """Un titre de groupe dans une rubrique ; son aide (du TEXTE) au survol de ⓘ, plus en paragraphe."""
    a = f'<span class="aide" title="{C.esc(aide)}">{C.icon("info")}</span>' if aide else ""
    return f'<div class="grp">{titre}{a}</div>'


def _troncons_html(cas: Dict, cle: str, titre: str) -> str:
    tr = cas["params"].get(cle) or dict(CF.CONTINU)
    on = int(tr.get("n") or 0) >= 1
    out = C.case(["params", cle, "on"], on, titre)
    if on:
        out += (f'<div class="sdr-deux">{C.ligne("tronçons", C.num(["params", cle, "n"], tr["n"], "", entier=True, mini=1, maxi=SM.N_TRONCONS_MAX), "n", SM.TRONCONS_AIDE)}'
                f'{C.ligne("longueur", C.num(["params", cle, "l"], tr["l"], "mm", mini=1), "l<sub>t</sub>")}</div>')
    return out


def _jonction_html(cas: Dict, cle: str, cle_a: str, cle_p: str, cle_r: str, t: Optional[float], indice: str = "") -> str:
    p = cas["params"]
    jon = p.get(cle, "angle")
    sub = f"<sub>{indice}</sub>" if indice else ""
    out = C.ligne("Jonction", C.segments(["params", cle], jon, [("angle", "Angle"), ("partielle", "Partielle"), ("pleine", "Pleine")]),
                  full=True, aide=SM.JONCTION_AIDE)
    if jon == "angle":
        out += C.ligne("gorge", C.num(["params", cle_a], p.get(cle_a), "mm", mini=SM.MINIMUMS[("params", cle_a)]), f"a{sub}")
    elif jon == "partielle":
        out += (C.ligne("pénétration", C.num(["params", cle_p], p.get(cle_p), "mm", mini=SM.MINIMUMS[("params", cle_p)]), f"p{sub}")
                + C.ligne("renfort", C.num(["params", cle_r], p.get(cle_r), "mm", mini=0), f"a<sub>r{(',' + indice) if indice else ''}</sub>",
                          "Pénétration par face p ; cordon de renfort a_r, 0 : sans renfort. Cordon d'angle de renfort sur la pénétration : cordon à pénétration profonde de gorge p + a_r (§4.5.2(3))."))
    else:
        out += C.aide(SM.texte_pleine(cas, t))
    return out


def _support_html(cas: Dict) -> str:
    """Le support : un plat, ou l'aile d'un poteau du catalogue (deux menus : la famille, puis la taille)."""
    cur = cas["params"].get("poteau") or "plat"
    rec = CAT.par_nom().get(cur)
    fam = rec["famille"] if rec else "plat"
    out = C.ligne("Support", C.choix(["params", "poteau_famille"], fam, [("plat", "plat (face d'appui plane)")]
                                     + [(f, FA.FAMILLES[f]["libelle"]) for f in SM._familles("I/H")]), full=True,
                  aide="L'aile d'un poteau du catalogue (dessin, épaisseur t_f pour l'espacement des tronçons) ou un simple plat.")
    if rec:
        out += C.ligne("Poteau", C.choix(["params", "poteau"], cur, [(n, ecrite(n)) for n, r in CAT.par_nom().items() if r["famille"] == fam]),
                       full=True)
    return out


def _profil_html(cas: Dict, titre: str) -> str:
    cfg = cas["config"]
    cur = cas["params"].get("profil")
    rec = CAT.par_nom().get(cur)
    fam = rec["famille"] if rec else None
    out = C.ligne("Famille", C.choix(["params", "profil_famille"], fam, [(f, FA.FAMILLES[f]["libelle"]) for f in SM._familles(SM.GROUPES_PROFIL[cfg])]),
                  full=True)
    out += C.ligne(titre, C.choix(["params", "profil"], cur, [(n, ecrite(n)) for n, r in CAT.par_nom().items() if r["famille"] == fam]
                                  or [(cur, ecrite(cur) if cur else cur)]), full=True)
    if rec:
        dims = (f"d × t = {C.nb(rec['d'])} × {C.nb(rec['t'])} mm" if rec.get("d") else
                f"h × b = {C.nb(rec['h'])} × {C.nb(rec['b'])} mm · " + (f"t = {C.nb(rec['t'])} mm" if rec.get("t") else
                                                                   f"t<sub>w</sub> = {C.nb(rec['tw'])} · t<sub>f</sub> = {C.nb(rec['tf'])} mm"))
        out += C.aide(f"{dims} · {C.fr(rec['masse'], 1)} kg/m · {C.esc(FA.FAMILLES[rec['famille']].get('norme', ''))}")
    return out


def _num(cas: Dict, k: str, unite: str = "mm") -> str:
    return C.num(["params", k], cas["params"].get(k), unite, mini=SM.MINIMUMS.get(("params", k)))


def _geometrie_et_soudure(cas: Dict) -> Tuple[str, str, str, str]:
    """Les sections Géométrie et Soudure de la configuration ouverte, avec leurs résumés."""
    cfg, p = cas["config"], cas["params"]
    L = C.ligne
    retours = C.case(["params", "retours"], bool(p.get("retours")), "Retours d'angle exécutés")
    aide_ret = C.aide("Sans retours d'angle : longueur efficace l − 2a (§4.5.1).")
    if cfg == "C1":
        geo = (L("largeur plat B", _num(cas, "b"), "b") + L("recouvrement", _num(cas, "L_rec"), "L")
               + L("épaisseur plat B", _num(cas, "tB"), "t<sub>B</sub>") + L("épaisseur plat A", _num(cas, "tA"), "t<sub>A</sub>"))
        so = (L("gorge", _num(cas, "a"), "a") + retours + aide_ret
              + C.case(["params", "lateraux"], bool(p.get("lateraux", True)), "Cordons latéraux (le long de N)")
              + L("Frontaux", C.choix(["params", "frontaux"], int(p.get("frontaux", 1)), list(SM.FRONTAUX.items())), full=True,
                  aide="Cordons frontaux (en travers de N)")
              + _troncons_html(cas, "troncons", "Cordons latéraux par tronçons"))
        rg = f"b {C.nb(p['b'])} · L {C.nb(p['L_rec'])} · t {C.nb(p['tB'])} / {C.nb(p['tA'])}"
        rs = f"a {C.nb(p['a'])} · frontaux {int(p.get('frontaux', 1))}"
    elif cfg in ("C2", "C3"):
        if cfg == "C2":
            t = float(p.get("tB", 0) or 0)
            geo = (L("longueur", _num(cas, "l"), "l", "Longueur de la jonction") + L("pièce debout", _num(cas, "tB"), "t<sub>B</sub>", "Épaisseur de la pièce debout B")
                   + L("support", _num(cas, "tA"), "t<sub>A</sub>", "Épaisseur du support A"))
            rg = f"l {C.nb(p['l'])} · t {C.nb(p['tB'])} / {C.nb(p['tA'])}"
        else:
            t = float(p.get("t", 0) or 0)
            geo = (L("hauteur du plat", _num(cas, "h"), "h") + L("épaisseur", _num(cas, "t"), "t")
                   + L("excentricité", _num(cas, "e"), "e", "Excentricité de V : distance de la face du poteau au point d'application de V.")
                   + _support_html(cas))
            rg = f"h {C.nb(p['h'])} × t {C.nb(p['t'])} · e {C.nb(p['e'])} · {C.esc(ecrite(p['poteau']) if p.get('poteau') else 'plat')}"
        jon = p.get("jonction", "angle")
        so = (C.case(["params", "deux_cordons"], bool(p.get("deux_cordons", True)), "Soudée des deux faces") + retours
              + _jonction_html(cas, "jonction", "a", "p", "renfort", t))
        if jon != "pleine":
            so += _troncons_html(cas, "troncons", "Soudure discontinue (par tronçons)")
        rs = _resume_jonction(p, "jonction", "a", "p", "renfort") + (" · deux faces" if p.get("deux_cordons", True) else " · une face")
    elif cfg == "C4":
        geo = (L("longueur", _num(cas, "bx"), "b<sub>x</sub>") + L("hauteur", _num(cas, "by"), "b<sub>y</sub>")
               + L("épaisseur", _num(cas, "t"), "t")
               + L("abscisse de V", _num(cas, "xV"), "x<sub>V</sub>", "Point d'application de V, depuis le coin bas-gauche du plat.")
               + L("ordonnée de V", _num(cas, "yV"), "y<sub>V</sub>") + _support_html(cas))
        cotes = [c for c in p.get("cotes", []) if c in SM.COTES_C4]
        so = (L("gorge", _num(cas, "a"), "a") + '<div class="grp">Côtés soudés</div>'
              + '<div class="sdr-cotes">' + "".join(C.case(["params", "cotes", c], c in cotes, SM._maj(c)) for c in SM.COTES_C4) + "</div>"
              + retours + aide_ret + _troncons_html(cas, "troncons", "Soudure discontinue (par tronçons)"))
        rg = f"{C.nb(p['bx'])} × {C.nb(p['by'])} × {C.nb(p['t'])} · V en ({C.nb(p['xV'])} ; {C.nb(p['yV'])})".replace("-", "−")
        rs = f"a {C.nb(p['a'])} · " + (", ".join(cotes) or "aucun côté")
    elif cfg == "C5":
        tf, tw = SM.epaisseurs_profil(p.get("profil", ""))
        geo = _profil_html(cas, "Profilé") + L("épaisseur platine", _num(cas, "tp"), "t<sub>p</sub>")
        so = (L("Semelles", C.segments(["params", "semelles"], p.get("semelles"), [("deux faces", "Deux faces"), ("extérieur", "Extérieur seul")]),
                full=True, aide="Semelles soudées : deux faces (extérieure et intérieure) ou la face extérieure seule.")
              + C.case(["params", "ame"], bool(p.get("ame", True)), "Âme soudée (les deux faces)") + retours
              + '<div class="grp">Semelles</div>' + _jonction_html(cas, "jonction_semelles", "a_f", "p_f", "renfort_f", tf, "f"))
        if p.get("jonction_semelles", "angle") != "pleine":
            so += _troncons_html(cas, "troncons_semelles", "Semelles par tronçons")
        if p.get("ame", True):
            so += '<div class="grp">Âme</div>' + _jonction_html(cas, "jonction_ame", "a_w", "p_w", "renfort_w", tw, "w")
            if p.get("jonction_ame", "angle") != "pleine":
                so += _troncons_html(cas, "troncons_ame", "Âme par tronçons")
        rg = f"{C.esc(ecrite(p.get('profil', '')))} · platine {C.nb(p['tp'])} mm"
        rs = ("semelles " + _resume_jonction(p, "jonction_semelles", "a_f", "p_f", "renfort_f")
              + (" · âme " + _resume_jonction(p, "jonction_ame", "a_w", "p_w", "renfort_w") if p.get("ame", True) else " · âme non soudée"))
    elif cfg == "C6":
        _, tt = SM.epaisseurs_profil(p.get("profil", ""))
        geo = _profil_html(cas, "Tube") + L("épaisseur platine", _num(cas, "tp"), "t<sub>p</sub>")
        so = _jonction_html(cas, "jonction", "a", "p", "renfort", tt)
        if p.get("jonction", "angle") != "pleine":
            so += _troncons_html(cas, "troncons", "Pourtour par tronçons (pas de cordon partout)")
        rg = f"{C.esc(ecrite(p.get('profil', '')))} · platine {C.nb(p['tp'])} mm"
        rs = "pourtour · " + _resume_jonction(p, "jonction", "a", "p", "renfort")
    elif cfg == "C7":
        geo = L("largeur", _num(cas, "b"), "b") + L("épaisseur", _num(cas, "t"), "t")
        pen = p.get("penetration", "pleine")
        so = L("Type", C.segments(["params", "penetration"], pen, [("pleine", "Pleine"), ("partielle", "Partielle")]), full=True,
               aide="Pénétration pleine : la pièce gouverne ; partielle : cordon de gorge égale à la pénétration p.")
        if pen == "partielle":
            so += (L("pénétration", _num(cas, "p"), "p", "Pénétration par face")
                   + C.case(["params", "deux_faces"], bool(p.get("deux_faces", True)), "Soudée des deux faces"))
        else:
            so += C.aide("Pleine pénétration : la soudure vaut le plat, sa section b × t est vérifiée au métal de base, f<sub>y</sub>/γ<sub>M0</sub> (§4.7.1).")
        rg = f"b {C.nb(p['b'])} × t {C.nb(p['t'])}"
        rs = "pleine pénétration" if pen == "pleine" else f"partielle p {C.nb(p['p'])}" + (" · deux faces" if p.get("deux_faces", True) else "")
    else:
        geo, so = _elements_html(cas), ""
        els = CF.elements_c8(p)
        rg = f"{C.compte(len(els), 'cordon')} · R ({C.nb(p.get('xR'))} ; {C.nb(p.get('yR'))} ; {C.nb(p.get('zR'))})".replace("-", "−")
        rs = ""
    return geo, rg, so, rs


def _resume_jonction(p: Dict, cle: str, cle_a: str, cle_p: str, cle_r: str) -> str:
    jon = p.get(cle, "angle")
    if jon == "angle":
        return f"angle a {C.nb(p.get(cle_a))}"
    if jon == "partielle":
        return f"partielle p {C.nb(p.get(cle_p))}" + (f" + a<sub>r</sub> {C.nb(p.get(cle_r))}" if float(p.get(cle_r) or 0) > 0 else "")
    return "pleine pénétration"


def _elements_html(cas: Dict, res: Optional[Dict] = None) -> str:
    """Les cordons libres (C8) : une carte par ligne du tableau de l'écran Streamlit, puis le point de référence."""
    p = cas["params"]
    els = CF.elements_c8(p)
    out = _grp("Segments et arcs", SM.C8_AIDE.replace("**", ""))
    cartes = ""
    for i, el in enumerate(els):
        tr = el.get("troncons") or {}
        sd = LB.soudure_de(el)
        sorte = {"partielle": " · pénétration partielle", "bout": " · pénétration partielle", "pleine": " · pleine pénétration",
                 "bout_pleine": " · pleine pénétration"}.get(sd, "")
        pen = LB.profondeur(el) if sd == "angle" else None
        if pen is not None:                                  # (un cordon qui renforce une pénétration : sa gorge est p + a_r)
            renfort = float(el["a"]) - pen
            sorte = f" · pénétration p {C.saisie(pen)}" + (f" + cordon a {C.saisie(renfort)}" if renfort > 1e-9 else "")
        retirer = (f'<button type="button" class="moins" data-chemin="{C._attr_chemin(["params", "elements", i, "-"])}" data-valeur="1" '
                   f'title="Retirer ce cordon">{C.icon("x")}</button>') if len(els) > 1 else ""
        # (04/12/2026, l'écran « phrase ») dupliquer une ligne : la copie se pose à la suite, sous un nom libre (cahier § 11 :
        # le doublon qu'elle crée est détecté par le moteur, « Garder un » le corrige)
        retirer = (f'<button type="button" class="moins sdr-dup" data-chemin="{C._attr_chemin(["params", "elements", i, "dupliquer"])}" data-valeur="1" '
                   f'data-sd-dupliquer="{C.esc(str(el.get("id") or el.get("nom") or i))}" title="Dupliquer ce cordon">{C.icon("copy")}</button>') + retirer
        ch = ["params", "elements", i]
        tete = (f'<div class="secard sdr-el"><div class="sh2"><span class="indice">{i + 1}</span>{C.esc(el["nom"])}'
                f'<span class="muted">· {"arc" if el["type"] == "arc" else "segment"}{sorte if LB.est_actif(el) else " · non soudé"}</span>{retirer}</div>')
        if not LB.est_actif(el):                             # (une note d'avant : « Personnaliser » y gardait les bords non soudés d'une tuile)
            cartes += tete + C.case(ch + ["actif"], False, "Soudé") + "</div>"
            continue

        def champ(k, lab, unite="mm", mini=None, entier=False, chemin=None, maxi=None):
            return (f'<label><span>{lab}</span>{C.num(chemin or ch + [k], (tr.get(k.split("/")[-1]) if "/" in k else el.get(k)), unite, mini=mini, entier=entier, maxi=maxi)}</label>')
        if el["type"] == "arc":
            coords = (champ("xc", "x<sub>c</sub>") + champ("yc", "y<sub>c</sub>") + champ("r", "rayon r")
                      + champ("ang1", "angle de départ", "°") + champ("ang2", "angle d'arrivée", "°"))
        else:
            coords = champ("x1", "x<sub>1</sub>") + champ("y1", "y<sub>1</sub>") + champ("x2", "x<sub>2</sub>") + champ("y2", "y<sub>2</sub>")
        cartes += (tete
                   + C.ligne("Type", C.segments(ch + ["type"], el["type"], [("segment", "Segment"), ("arc", "Arc")]), full=True)
                   + C.ligne("Nom", C.texte(ch + ["nom"], el["nom"], "ex. cordon 1"), full=True)
                   + f'<div class="sdr-grille">{coords}'
                   + (champ("t", "épaisseur t", mini=1.0, maxi=LB.epaisseur_soudee({"soudure": sd}, p)) if sd in LB.ENTIERES else
                      champ("a", "pénétration p" if sd in LB.PENETREES else "gorge a", mini=SM.MINIMUMS[("element", "a")]))
                   # (une soudure bout à bout ne se pose pas par tronçons, §4.3.4 : seule une note d'avant en porte, que l'on ôte ici)
                   + ("" if sd == "bout" or (sd in LB.ENTIERES and LB._tr(el)["n"] < 1) else
                      champ("troncons/n", "tronçons n", "", mini=0, entier=True, chemin=ch + ["troncons", "n"], maxi=SM.N_TRONCONS_MAX)
                      + champ("troncons/l", "longueur tronçon", "mm", mini=1, chemin=ch + ["troncons", "l"])) + "</div>"
                   + C.ligne("Côté", C.segments(ch + ["cote"], int(el.get("cote", 1)), [(1, "+1 · pièce à gauche"), (-1, "−1 · à droite")]), full=True)
                   + "</div>")
    out += (f'<div class="secards">{cartes}</div><div class="sdr-ajouts">'
            f'<button type="button" class="addrow" data-chemin="params/elements/+" data-valeur="segment">{C.icon("plus")}Ajouter un segment</button>'
            f'<button type="button" class="addrow" data-chemin="params/elements/+" data-valeur="arc">{C.icon("plus")}Ajouter un arc</button></div>'
            '<div class="grp">Point de référence R</div>'
            + C.ligne("x de R", _num(cas, "xR"), "x<sub>R</sub>") + C.ligne("y de R", _num(cas, "yR"), "y<sub>R</sub>")
            + C.ligne("z de R", _num(cas, "zR"), "z<sub>R</sub>",
                      "Hors du plan. Une force dans le plan appliquée à z ≠ 0 crée un moment de flexion (transport en G)."))
    return out
TOILE_MAX = 4000                 # px : une toile plus grande est ramenée (une requête absurde ne dessine pas un SVG géant)


# ------------------------------------------------------------------ les fragments de l'écran d'avant (gabarits, cordons libres)
def _champs_gabarit(etat: Dict, cas: Dict, res: Optional[Dict]) -> Dict:
    """Les champs de l'écran Streamlit, à leurs chemins (la parité des champs) : le type, la géométrie, la soudure, les
    efforts (et leur traduction dans le repère du joint), la méthode, les aciers, les cordons libres."""
    cfg, m, p = cas["config"], cas["methode"], cas["params"]
    L = C.ligne
    out = {"type": L("Type", C.choix(["config"], cfg, [(c, f"{c} · {d['libelle']}") for c, d in CF.CONFIGS.items()]), full=True,
                     aide=CF.CONFIGS[cfg]["description"])}
    if cfg != "C8":
        geo, _, so, _ = _geometrie_et_soudure(cas)
        out["geo"], out["so"] = geo, so
    else:
        out["elements"] = _elements_html(cas, res)
    ef = ""
    absente = SP.charge_absente(cas)                   # (« charge à poser » : des champs vides, comme ceux d'un plat ou d'un tube)
    for cle, lib, unite, aide in CF.EFFORTS[cfg]:
        ef += L(SM.EFFORTS_COURTS[cfg].get(cle, cle), C.num(["efforts", cle], None if absente else cas["efforts"].get(cle), unite), C.symb_math(lib.split(" (")[0]), aide)
    e = None if absente else (res or {}).get("efforts")
    if e is not None:
        ef += C.aide(f"Au point de référence ({SM._fr(e.reference[0], 0)} ; {SM._fr(e.reference[1], 0)} ; {SM._fr(e.reference[2], 0)}) mm, dans le plan "
                     f"de joint : V<sub>x</sub> = {SM._effort(e.Vx / 1e3)} kN, V<sub>y</sub> = {SM._effort(e.Vy / 1e3)} kN, N = {SM._effort(e.N / 1e3)} kN, "
                     f"M<sub>x</sub> = {SM._effort(e.Mx / 1e6)} kN·m, M<sub>y</sub> = {SM._effort(e.My / 1e6)} kN·m, M<sub>z</sub> = {SM._effort(e.Mz / 1e6)} kN·m."
                     + SM.phrase_axes(cfg, None if cfg == "C8" else p))          # (cordons libres : leurs efforts sont déjà ceux du joint)
    out["efforts"] = ef
    ac, pourquoi = SM.acier_du_cas(cas)
    nz = list(ET.nuances())
    out["aciers"] = (C.ligne2(("Pièce A", C.choix(["params", "nuance_A"], p.get("nuance_A", "S235"), [(n, n) for n in nz]),
                               "Nuance de la pièce A (support). f_u et β_w de référence : la pièce la plus faible (Tab. 4.1)"),
                              ("Pièce B", C.choix(["params", "nuance_B"], p.get("nuance_B", "S235"), [(n, n) for n in nz]), "Nuance de la pièce B (rapportée)"))
                     + C.aide(SM.texte_aciers(ac, pourquoi)))
    if ac is not None:
        kq = K.k_equivalent_eurocode(ac["fu"], ac["bw"], m["gamma_M2"], m["gamma_F"], m["g"])
        k_eq = C.fr(kq["k_kg_mm_cm"], 0)
    else:
        k_eq = "—"
    # (ce que change la méthode : au survol de ⓘ, comme l'écran d'avant)
    out["methode"] = (_grp("Coefficients de la méthode", _texte(SM.phrase_methode(cas)))
                      + L("cordons", C.num(["methode", "gamma_M2"], m["gamma_M2"], "", mini=1), "γ<sub>M2</sub>", "Coefficient partiel des cordons ; 1,25 : NBN EN 1993-1-8 ANB")
                      + L("kg/(mm·cm)", C.num(["methode", "k"], m["k"], "", mini=1), "k", "Règle du bureau : k kg par mm de gorge et par cm de cordon")
                      + L("Gravité", C.choix(["methode", "g"], float(m["g"]), list(SM.G_OPTIONS.items())), full=True, aide="N par kg")
                      + L("ELU / ELS", C.num(["methode", "gamma_F"], m["gamma_F"], "", mini=1), "γ<sub>F</sub>", "Rapport ELU / ELS, pour l'équivalent Eurocode de la règle du bureau.")
                      + C.case(["methode", "plafond_compression"], bool(m.get("plafond_compression")),
                               "plafond σ⊥ aussi en compression (convention interne, plus sévère que l'EC3)")
                      + '<div class="sdr-ajouts">'
                      f'<button type="button" class="addrow" data-chemin="methode/k_eurocode" data-valeur="1">{C.icon("check")}k Eurocode ({k_eq})</button>'
                      f'<button type="button" class="addrow" data-chemin="methode/k_bureau" data-valeur="1">{C.icon("history")}Revenir à {C.nb(K.K_BUREAU)}</button></div>')
    return out


def _fragments_carte(cas: Dict, res: Dict) -> Dict:
    """Ce que la carte reprend de l'écran d'avant, replié dans ses volets : les quatre lectures, les tableaux des cordons et
    des points, les messages (et leur gravité), le critère et le calcul du point gouvernant écrit comme à la main."""
    f: Dict = {"ecrire": lambda t: SM._texte_indices(SR.texte_fr(t))}     # (les textes du moteur : décimales françaises, indices)
    msgs = list(res.get("messages") or [])
    if res["statut"] == ET.REFUS:
        raison = next((x for x in msgs if x.startswith("Refus")), msgs[0] if msgs else "données manquantes")
        f["raison"] = SM._texte_indices(SR.texte_fr(raison))
        if raison in msgs:
            msgs.remove(raison)
    try:                                         # (les hypothèses : l'acier de référence retenu, la méthode, les efforts)
        f["hypotheses"] = "".join(f'<p class="sdr-hyp">{x}</p>' for x in SR._hypotheses(res))
    except (KeyError, TypeError, AttributeError):
        pass
    rs = [c for c in CT.reserves(res.get("controles", [])) if c["famille"] not in (CT.RESISTANCE, CT.PIECE)]
    msgs = [x for x in msgs if not any(x in c["texte"] for c in rs)]
    f["messages"] = "".join(C.message(SM._texte_indices(SR.texte_fr(x)), SM.message_grave(x)) for x in msgs)
    if cas.get("config") in SM.GROUPES_PROFIL:
        # le profilé (le tube) n'est PAS vérifié ici (``controles.portee``) : sa ligne ouvre son sélecteur (la même que
        # l'écran d'avant), sans lui prêter le taux des cordons
        f["profil"] = C.ligne_verif("Profilé soudé" if cas["config"] == "C5" else "Tube soudé",
                                    f"sur la platine · t<sub>p</sub> = {C.nb(cas['params'].get('tp'))} mm", None, "c", pk="profil",
                                    piece=C.esc(ecrite(cas["params"].get("profil", ""))), etat_txt="hors de ce calcul")
    g = res.get("gouvernant")
    if not g or res["statut"] == ET.REFUS:
        if res.get("chaines") or res.get("cordons_saisis"):
            f["cordons"] = SR._tableau_cordons(res) if res.get("chaines") else ""
        return f
    comp = SM.comparaison(res)
    if comp:
        f["lectures"] = "".join(SM._ligne(c["libelle"], "méthode choisie ◀" if c["choisie"] else "à titre indicatif", c["taux"], C.niveau(c["taux"]), calcul="")
                                for c in comp)
    f["cordons"] = SR._tableau_cordons(res)
    f["points"] = SR._tableau_points(res)
    try:
        f["critere"] = SR._verdict_comparaison(res, g)
        f["detail"] = (f'<div class="ck-g"><div class="ck-t">Efforts au point de référence</div>{SR._efforts_fx(res)}</div>'
                       f'<div class="ck-g"><div class="ck-t">Groupe de cordons</div>{SR._groupe_fx(res)}</div>'
                       f'<div class="ck-g"><div class="ck-t">Au point gouvernant · {C.esc(g["position"])}</div>{SM._fx([SM._ligne_fx(s) for s in FO.point(res, g)])}</div>'
                       f'<div class="ck-g"><div class="ck-t">{C.esc(FO.TITRES[FO.methode_du_point(res, g)])}</div>{SM._fx([SM._ligne_fx(s) for s in FO.critere(res, g)])}</div>')
    except (KeyError, ValueError, ZeroDivisionError, TypeError):      # pragma: no cover — une formule impossible n'arrête pas l'écran
        pass
    return f


def _toile(etat: Dict) -> Optional[Dict]:
    """La taille de la toile que l'écran envoie avec l'état (js/etabli.js, la couture de la disposition « phrase ») : lue
    puis RETIRÉE de l'état (elle n'est pas une donnée de la note)."""
    t = etat.pop("toile", None)
    if not isinstance(t, dict):
        return None
    try:
        w, h = float(t.get("largeur")), float(t.get("hauteur"))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(w) and math.isfinite(h)) or w <= 0 or h <= 0:
        return None
    return {"largeur": min(w, TOILE_MAX), "hauteur": min(h, TOILE_MAX)}


def _resume_phrase(etat: Dict, resultats: List[Optional[Dict]]) -> Dict:
    """Le résumé de la note (son cas le plus grave) : celui de l'écran d'avant, et la PHRASE du cas ouvert (le .stab). Un cas qui
    attend sa pièce ou sa charge (la règle de la carte : ``soudures_carte.statut_carte``) est « à compléter » (``C.pire_niveau``)
    — second audit du 23/12/2026, CROI-02 : il passait sous silence, et la note restait « Conforme »."""
    etats = [SCT.statut_carte(c, r) for c, r in zip(etat["cas"], resultats)]
    juges = [i for i, s in enumerate(etats) if s not in ("neuf", "sans_charge")]
    out = SR.resume_note(dict(etat, cas=[etat["cas"][i] for i in juges]), [resultats[i] for i in juges]) if juges else None
    if out is None or (len(juges) < len(etats) and C.pire_niveau((out["niveau"], "c")) != out["niveau"]):
        i = next(i for i, s in enumerate(etats) if s in ("neuf", "sans_charge"))
        nom = "" if len(etats) == 1 else etat["cas"][i].get("nom") or f"Cas {i + 1}"
        out = {"taux": None, "niveau": "c", "statut": SCT.STATUTS[etats[i]], "gouvernant": nom}
    cas = SM._cas(etat)
    out["phrase"] = SP.texte(cas, resultats[etat["actif"]], cas.get("nom") or "")
    return out
