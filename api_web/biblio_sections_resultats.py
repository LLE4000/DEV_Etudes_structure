# -*- coding: utf-8 -*-
"""LES RÉSULTATS de « Section quelconque » (spec § 10) : ce que ``aside#sq-resultats`` montre, et ce que l'éditeur
(js/sections_editeur.js) lit — la bande (téléphone) ou la colonne (PC) des valeurs usuelles, la ROSE des quatre W posée
autour de G (le minimum marqué), Wpl, la LIGNE DE FORMULE de chaque résultat qui s'explique (formule, chiffres
remplacés, résultat, unité : § 10.3), et deux volets repliés : Détails (axes principaux, giration, Ip, poids, torsion
avec sa méthode ou « non calculé » et sa raison, conventions, sources) et Opérations (une phrase par opération et son
effet réel, chaque mot à clé se touche).

Rien n'est calculé ici (R3) : les nombres sont ceux du moteur (rdm/section_libre : le résultat, le tableau par
opération, les fibres, la torsion), CHOISIS et FORMATÉS ; les mots viennent de api_web/biblio_sections_phrases.py (R2).

    html(prep)   le contenu de aside#sq-resultats (prep : biblio_sections.preparer)
"""
from html import escape
from typing import Dict, List, Optional, Sequence

from . import biblio_sections_phrases as PH

COUPLAGE = 1e-6                      # la flexion est couplée quand |Iyz| > 1e-6·(Iy + Iz) (spec § 10.1, rdm/section_scene)
TERMES_MAX = 6                       # au-delà, une formule ne remplace plus ses chiffres (elle resterait illisible)
COTES_W = (("haut", "↑", "haut"), ("gauche", "←", "gauche"), ("droite", "→", "droite"), ("bas", "↓", "bas"))
NOMS_W = {"haut": "haut", "bas": "bas", "droite": "droite", "gauche": "gauche", "1+": "1+", "1-": "1−", "2+": "2+", "2-": "2−"}
INERTIES = {"Iy": "I<sub>y</sub>", "Iz": "I<sub>z</sub>", "I1": "I<sub>1</sub>", "I2": "I<sub>2</sub>"}
DECIMALES_G = {"mm": 2, "cm": 3, "m": 5}
SOURCES = "Intégrales de Green exactes sur les segments et les arcs ; Huygens-Steiner ; axes principaux."
SYMBOLES_TORSION = {"It": "I<sub>t</sub>", "Iw": "I<sub>w</sub>", "Av": "A<sub>v,y</sub> ; A<sub>v,z</sub>"}


def couplee(r: Dict) -> bool:
    return bool(r.get("ok")) and abs(r["Iyz"]) > COUPLAGE * (r["Iy"] + r["Iz"])


def _l(x: Optional[float], u: str) -> str:
    """Une longueur de formule (dans l'unité de l'affichage), entre parenthèses si elle est négative."""
    t = PH.longueur(x, u)
    return f"({t})" if t.startswith(PH.MOINS) else t


def _g(x: float, u: str) -> str:
    """Une coordonnée de G (résultat) dans l'unité de l'affichage."""
    return PH.nombre(x / PH.UNITES.get(u, PH.UNITES["mm"])[0], DECIMALES_G.get(u, 2))


def _copies(r: Dict) -> List[Dict]:
    """Les zones qui comptent (une par copie), dans l'ordre de l'historique : celles d'un outil sans effet n'entrent
    dans aucune somme."""
    return [c for op in r.get("operations") or () for c in op.get("copies") or () if c.get("effet") != "sans_effet" and c.get("A")]


def _groupes(r: Dict, cle) -> List[tuple]:
    """Les termes d'une somme sur les zones, regroupés : les copies identiques d'une même opération s'écrivent « n × … »
    (les trois secteurs de l'entaille, les deux tubes symétriques). ``cle(c)`` rend le texte d'une zone (sans signe)."""
    out = []
    for op in r.get("operations") or ():
        cs = [c for c in op.get("copies") or () if c.get("effet") != "sans_effet" and c.get("A")]
        textes = [cle(c) for c in cs]
        k = 0
        while k < len(cs):
            j = k
            while j + 1 < len(cs) and textes[j + 1] == textes[k] and (cs[j + 1]["A"] > 0) == (cs[k]["A"] > 0):
                j += 1
            out.append((cs[k]["A"] > 0, j - k + 1, textes[k]))
            k = j + 1
    return out


def _somme(groupes: Sequence[tuple], paren: bool = False) -> str:
    """« 349,22 − 3 × 15,16 », « 2 × (12,281 + 220,856) + (6,007 + 1 122,189) »."""
    out = []
    for i, (plus, n, t) in enumerate(groupes):
        terme = (f"{n} × " if n > 1 else "") + (f"({t})" if paren else t)
        if i == 0:
            out.append(terme if plus else f"{PH.MOINS}{terme}")
        else:
            out.append(f" {'+' if plus else PH.MOINS} {terme}")
    return "".join(out)


# ================================================================================================ les lignes de formule
def formules(r: Dict, unite: str = "mm") -> Dict[str, str]:
    """La ligne de formule de chaque résultat qui s'explique (spec § 10.3) : {clé : HTML}."""
    if not r.get("ok"):
        return {}
    out: Dict[str, str] = {}
    for k, fb in (r.get("fibres") or {}).items():
        if not fb or fb.get("W") is None or fb.get("inertie") not in r:
            continue
        nom = NOMS_W.get(k, k)
        lab = f"W<sub>el</sub> {nom}" if k in ("haut", "bas", "droite", "gauche") else f"W<sub>{nom}</sub>"
        # (les chiffres remplacés portent leur unité : v est écrit en cm, à côté de « v haut = 544,894 » en mm)
        out[f"W:{k}"] = (f"{lab} = {INERTIES.get(fb['inertie'], fb['inertie'])} / v = {PH.inertie(r[fb['inertie']])}{PH.NBSP}cm⁴ / "
                         f"{PH.nombre(fb['v'] / 10.0, 4)}{PH.NBSP}cm = <b>{PH.module(fb['W'])}</b> cm³")
    gA = _groupes(r, lambda c: PH.aire(abs(c["A"])))
    out["A"] = (f"A = {_somme(gA)} = <b>{PH.aire(r['A'])}</b> cm²" if 1 < len(gA) <= TERMES_MAX
                else f"A = Σ A<sub>i</sub> = <b>{PH.aire(r['A'])}</b> cm²")
    zs = _copies(r)
    if 1 < len(zs) <= 4:
        def moment(ax: str) -> str:
            t = " ".join((("" if i == 0 else "+ ") if c["A"] > 0 else f"{PH.MOINS} ") + f"{PH.aire(abs(c['A']))} × {_l(c[ax], unite)}"
                         for i, c in enumerate(zs))
            return f"({t}) / {PH.aire(r['A'])}"
        out["G"] = (f"y<sub>G</sub> = Σ A·y / A = {moment('y')} = <b>{_g(r['yG'], unite)}</b> {unite} · "
                    f"z<sub>G</sub> = Σ A·z / A = {moment('z')} = <b>{_g(r['zG'], unite)}</b> {unite}")
    else:
        out["G"] = (f"y<sub>G</sub> = Σ A·y / A = <b>{_g(r['yG'], unite)}</b> {unite} · "
                    f"z<sub>G</sub> = Σ A·z / A = <b>{_g(r['zG'], unite)}</b> {unite}")
    for ax, d in (("Iy", "z"), ("Iz", "y")):
        g = _groupes(r, lambda c, ax=ax: f"{PH.inertie(abs(c[ax]), 3)} + {PH.inertie(abs(c[ax + '_transfert']), 3)}")
        sym = INERTIES[ax]
        tete = f"{sym} = Σ ({sym}<sub>,propre</sub> + A·({d} − {d}<sub>G</sub>)²)"
        out[ax] = (f"{tete} = {_somme(g, paren=True)} = <b>{PH.inertie(r[ax])}</b> cm⁴" if len(g) <= TERMES_MAX
                   else f"{tete} = <b>{PH.inertie(r[ax])}</b> cm⁴")
    out["masse"] = (f"masse = A · ρ = {PH.aire(r['A'])} cm² × {PH.nombre(r['rho'], 0)} kg/m³ = <b>{PH.masse(r['masse'])}</b> kg/m")
    for ax, axe in (("y", "z"), ("z", "y")):
        p = r.get(f"plastique_{ax}") or {}
        if r.get(f"Wpl_{ax}") is None:
            continue
        sub = "dessus" if ax == "y" else "droite"
        sub2 = "dessous" if ax == "y" else "gauche"
        out[f"Wpl_{ax}"] = (f"W<sub>pl,{ax}</sub> = S<sub>{sub}</sub> + S<sub>{sub2}</sub> = {PH.module(p.get('S_dessus'))} + "
                            f"{PH.module(p.get('S_dessous'))} = <b>{PH.module(r[f'Wpl_{ax}'])}</b> cm³ · axe d'égales aires "
                            f"{axe} = {_l(r[f'{axe}_pl'], unite)} {unite}")
    if couplee(r):
        out["Iyz"] = (f"I<sub>yz</sub> = ∫(y − y<sub>G</sub>)(z − z<sub>G</sub>) dA = <b>{PH.inertie(r['Iyz'])}</b> cm⁴")
        rac = (f"(I<sub>y</sub> + I<sub>z</sub>)/2 ± √(((I<sub>y</sub> − I<sub>z</sub>)/2)² + I<sub>yz</sub>²) avec I<sub>y</sub> = "
               f"{PH.inertie(r['Iy'])}, I<sub>z</sub> = {PH.inertie(r['Iz'])}, I<sub>yz</sub> = {PH.inertie(r['Iyz'])}")
        out["I1"] = f"I<sub>1</sub> = {rac} : <b>{PH.inertie(r['I1'])}</b> cm⁴"
        out["I2"] = f"I<sub>2</sub> = {rac} : <b>{PH.inertie(r['I2'])}</b> cm⁴"
        out["alpha"] = (f"α = ½ · atan2(−2·I<sub>yz</sub> ; I<sub>y</sub> − I<sub>z</sub>) = <b>{PH.nombre(r['alpha_deg'])}</b>° "
                        f"(axe 1 depuis y, sens trigonométrique)")
    return out


# ================================================================================================ le HTML
def _bouton(k: str, lab: str, v: str, u: str, extra: str = "") -> str:
    return (f'<button type="button" class="sq-r" data-sq-res="{k}" aria-pressed="false"{extra}><span class="sq-l">{lab}</span>'
            f'<span class="sq-v">{v}</span><span class="sq-u">{u}</span></button>')


POIGNEE = '<button type="button" class="sq-poignee" data-sq-act="feuille" aria-expanded="false" aria-label="Tous les résultats"></button>'


def html(prep: Dict) -> str:
    """Le contenu de ``aside#sq-resultats`` (bande ou colonne, rose, Wpl, ligne de formule, Détails, Opérations)."""
    r, doc = prep["resultat"], prep["document"]
    unite = doc.get("unite", "mm")
    if not r.get("ok"):
        vals = "".join(f'<div class="sq-r" data-sq-res="{k}"><span class="sq-l">{l}</span><span class="sq-v">—</span><span class="sq-u">{u}</span></div>'
                       for k, l, u in (("A", "A", "cm²"), ("masse", "masse", "kg/m"), ("Iy", "I<sub>y</sub>", "cm⁴"), ("Iz", "I<sub>z</sub>", "cm⁴")))
        rose = "".join(f'<div class="sq-w" data-sq-w="{k}"><span class="sq-l">{fl} {nom}</span><span class="sq-v">—</span></div>' for k, fl, nom in COTES_W)
        return (f'<div class="sq-res-c" data-sq-vide>{POIGNEE}<div class="sq-val">{vals}</div><div class="sq-rose"><span class="sq-rose-t">W<sub>el</sub> · cm³</span>'
                f'{rose}</div><p id="sq-explication" hidden><span class="sq-formule"></span></p>{operations(prep)}</div>')
    v = prep["valeurs"]
    vals = [_bouton("A", "A", v["A"], "cm²"),
            _bouton("masse", "masse", v["masse"], "kg/m", f' data-sq-court="{PH.nombre(r["masse"], 1)}"'),
            _bouton("G", "G", f"{_g(r['yG'], unite)} ; {_g(r['zG'], unite)}", unite),
            _bouton("Iy", "I<sub>y</sub>", v["Iy"], "cm⁴"), _bouton("Iz", "I<sub>z</sub>", v["Iz"], "cm⁴")]
    if couplee(r):
        vals += [_bouton("Iyz", "I<sub>yz</sub>", v["Iyz"], "cm⁴"), _bouton("I1", "I<sub>1</sub>", v["I1"], "cm⁴"),
                 _bouton("I2", "I<sub>2</sub>", v["I2"], "cm⁴"), _bouton("alpha", "α", v["alpha"], "°")]
    ws = {k: (r["fibres"].get(k) or {}).get("W") for k, _, _ in COTES_W}
    connus = [w for w in ws.values() if w]
    wmin = min(connus) if connus else None
    rose = "".join(f'<button type="button" class="sq-w" data-sq-w="{k}" aria-pressed="false"'
                   f'{" data-min" if ws[k] and wmin and abs(ws[k] - wmin) <= 1e-9 * wmin else ""}><span class="sq-l">{fl} {nom}</span>'
                   f'<span class="sq-v">{PH.module(ws[k]) if ws[k] else "—"}</span></button>' for k, fl, nom in COTES_W)
    rose = (f'<div class="sq-rose" role="group" aria-label="W élastiques (cm³)"><span class="sq-rose-t">W<sub>el</sub> · cm³</span>{rose}'
            f'<span class="sq-rose-g" aria-hidden="true">⊕</span></div>')
    rose2 = ""
    if couplee(r):
        rose2 = ('<div class="sq-rose sq-rose2" role="group" aria-label="W axes principaux (cm³)"><span class="sq-rose-t">W · axes 1 et 2</span>'
                 + "".join(f'<button type="button" class="sq-w" data-sq-w="{k}" aria-pressed="false"><span class="sq-l">{NOMS_W[k]}</span>'
                           f'<span class="sq-v">{v.get("W:" + k, "—")}</span></button>' for k in ("1+", "1-", "2+", "2-")) + "</div>")
    wpl = ""
    if r.get("Wpl_y") is not None:
        wpl = (f'<div class="sq-wpl">{_bouton("Wpl_y", "W<sub>pl,y</sub>", v["Wpl_y"], "cm³")}'
               f'{_bouton("Wpl_z", "W<sub>pl,z</sub>", v["Wpl_z"], "cm³")}</div>')
    tpl = "".join(f'<template data-sq-formule="{k}">{x}</template>' for k, x in formules(r, unite).items())
    return (f'<div class="sq-res-c">{POIGNEE}<div class="sq-val">{"".join(vals)}</div>{rose}{rose2}'
            f'<p id="sq-explication" hidden><span class="sq-formule"></span></p>{wpl}{tpl}{details(prep)}{operations(prep)}</div>')


def details(prep: Dict) -> str:
    """Le volet replié Détails : axes principaux et conventions, giration, Ip, poids, Wpl et leurs axes, torsion et
    gauchissement (méthode ou raison du moteur), frontière exacte, sources."""
    r, doc = prep["resultat"], prep["document"]
    u = doc.get("unite", "mm")
    v = prep["valeurs"]
    t = r.get("torsion") or {}
    lignes = [("I<sub>yz</sub>", f'{v["Iyz"]} cm⁴ <small>{escape(str(r.get("convention_Iyz") or ""))}</small>'),
              ("I<sub>1</sub> ; I<sub>2</sub>", f'{v["I1"]} ; {v["I2"]} cm⁴ · α {v["alpha"]}° <small>{escape(str(r.get("convention_alpha") or ""))}</small>'),
              ("i<sub>y</sub> ; i<sub>z</sub>", f'{PH.longueur(r["iy"], u)} ; {PH.longueur(r["iz"], u)} {u}'),
              ("I<sub>p,G</sub>", f'{v["Ip"]} cm⁴ <small>I<sub>y</sub> + I<sub>z</sub></small>'),
              ("poids", f'{v["poids"]} kN/m · ρ {v["rho"]} kg/m³')]
    if r.get("Wpl_y") is not None:
        lignes.append(("W<sub>pl</sub>", f'{v["Wpl_y"]} cm³ (axe z = {PH.longueur(r["z_pl"], u)}) ; {v["Wpl_z"]} cm³ (axe y = {PH.longueur(r["y_pl"], u)})'))
    # torsion, gauchissement, centre et aires de cisaillement : les lignes de la note (une source, biblio_sections_phrases
    # .torsion) — une valeur avec sa méthode, ou « non calculés » UNE fois pour toutes les grandeurs de même raison
    larges = []
    for li in PH.torsion(r, u):
        nom = PH.nom_torsion(li["cles"], SYMBOLES_TORSION, li["valeur"] is not None)
        if li["valeur"] is None:
            larges.append(f'<b>{nom}</b> : {PH.non_calcule(li["cles"])} — {escape(li["raison"])}')
        elif li["cles"] in (["It"], ["Iw"]):
            lignes.append((nom, f'{li["valeur"]} <small>{escape(str(li["methode"] or ""))}</small>'))
        else:
            larges.append(f'<b>{nom}</b> {li["valeur"]} <small>{escape(str(li["methode"] or ""))}</small>')
    if t.get("domaine"):
        lignes.append(("torsion", f'<small>{escape(str(t["domaine"]))}</small>'))
    fin = [("frontière", "exacte (segments et arcs)"), ("sources", f"<small>{SOURCES}</small>")]
    dl = ("".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in lignes) + "".join(f'<dd class="sq-det-l">{x}</dd>' for x in larges)
          + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in fin))
    return f'<details data-sq-pli="details"><summary>Détails</summary><dl class="sq-det">{dl}</dl></details>'


def operations(prep: Dict) -> str:
    """Le volet replié Opérations : une ligne par opération, sa phrase (chaque mot à clé est un bouton qui ouvre la
    même saisie que la cote du dessin) et son effet réel ; la dernière ligne : la section."""
    doc, r = prep["document"], prep["resultat"]
    if not doc.get("objets"):
        return ""
    out = []
    for li in prep["lignes"]:
        mots = "".join((f'<button type="button" class="sq-mot" data-sq-mot="{escape(k)}">{escape(t)}</button>' if k else escape(t))
                       for t, k in li["mots"])
        out.append(f'<li data-sq-op="{li["rang"]}" data-sq-objet="{li["objet"]}" data-sq-effet="{li["effet"]["code"]}">'
                   f'<span class="sq-n">{li["numero"]}</span><span class="sq-ph">{mots}</span><span class="sq-ef">{escape(li["effet"]["texte"])}</span></li>')
    tot = (f'<li class="sq-tot"><span class="sq-n">=</span><span class="sq-ph">section</span>'
           f'<span class="sq-ef">{PH.aire(r["A"]) + PH.NBSP + "cm²" if r.get("ok") else "vide"}</span></li>')
    return (f'<details data-sq-pli="operations"><summary>Opérations · {len(prep["lignes"])}</summary>'
            f'<ol class="sq-ops">{"".join(out)}{tot}</ol></details>')
