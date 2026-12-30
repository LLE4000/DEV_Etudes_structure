# -*- coding: utf-8 -*-
"""Soudures (api_web/soudures.py) — LES RÉSULTATS d'un cas : le verdict et sa comparaison, les hypothèses, les efforts réduits,
les tableaux des cordons et de leurs points, les vues des gabarits, le résumé de la note.
"""
import math
import re
from typing import Dict, List, Optional

from acier.soudures import configurations as CF
from acier.soudures import controles as CT
from acier.soudures import criteres as K
from acier.soudures import dessin as DS
from acier.soudures import etat as ET
from acier.soudures import formules as FO
from acier.soudures import methode as MT
from acier.soudures import schemas as SC
from acier.soudures import affichage as AFF

from . import commun as C
from . import dessin_formats as DF
from . import soudures_dessin as SD
from . import soudures_mots as SM


def _chaine_de(res: Dict) -> Dict[str, str]:
    return {c["nom"]: c["chaine"] for c in res.get("cordons", [])}


# (les renvois aux articles §x.y, aux tableaux « Tab. 4.1 » et « tableau 3.3 ANB » de l'acier, aux figures ne bougent pas)
_DECIMALE = re.compile(r"(?<![§\d.,])(?<!Tab\. )(?<!tableau )(?<!fig\. )(\d+)\.(\d+)(?![\d.])")


def texte_fr(msg: str) -> str:
    """Un message du moteur écrit à la française : « 98.1 N/mm² » → « 98,1 N/mm² » (le moteur formate ses nombres
    à l'anglaise, ``:g`` et ``:.1f``) ; les renvois aux articles (§4.5.3.2) ne bougent pas."""
    return _DECIMALE.sub(r"\1,\2", msg)


def _verdict_comparaison(res: Dict, g: Dict) -> str:
    """« valeur ≤ limite » de la vérification d'un point (le gouvernant dans le verdict ; le plus chargé d'un cordon sur
    sa ligne), nommée par le moteur (formules.critere) — court : la formule de la limite est dans la fenêtre de calcul."""
    subs = {s.nom: s for s in FO.critere(res, g)}
    cle = FO.methode_du_point(res, g)
    op = "≤" if g["taux"] <= 1 else "&gt;"
    if cle == "directionnelle":
        if subs["η_c"].res >= subs["η⊥"].res:
            return f"σ<sub>c</sub> = {SM._fr_moteur(subs['σ_c'].res, 1)} {op} {SM._fr_moteur(subs['lim_c'].res, 1)} N/mm²"
        if res["methode"].plafond_compression:       # la convention interne, nommée
            return f"|σ<sub>⊥</sub>| = {SM._fr_moteur(abs(g['sigma_perp']), 1)} {op} {SM._fr_moteur(subs['lim_⊥'].res, 1)} N/mm² (convention interne)"
        return f"σ<sub>⊥</sub> = {SM._fr_moteur(g['sigma_perp'], 1)} {op} {SM._fr_moteur(subs['lim_⊥'].res, 1)} N/mm²"
    if cle == "simplifiee":
        return f"|f| = {SM._fr_moteur(g['f'], 0)} {op} F<sub>w,Rd</sub> = {SM._fr_moteur(subs['F_w,Rd'].res, 0)} N/mm"
    if cle == "els":
        return f"|f| = {SM._fr_moteur(g['f'], 0)} {op} F<sub>adm</sub> = {SM._fr_moteur(subs['F_adm'].res, 0)} N/mm"
    return f"σ<sub>c</sub> = {SM._fr_moteur(subs['σ_c'].res, 1)} {op} {SM._fr_moteur(subs['lim'].res, 1)} N/mm²"


def _hypotheses(res: Dict) -> List[str]:
    m = res["methode"]
    ac = res["acier"]
    out = [f"Acier de référence <b>{C.esc(ac['nuance_ref'])}</b> · f<sub>u</sub> = {C.nb(ac['fu'])} N/mm² ({C.esc(ET.texte_fu(ac))}) · "
           f"β<sub>w</sub> = {C.nb(ac['bw'])}"
           + (f" · f<sub>y</sub> = {C.nb(ac['fy_min'])} N/mm² ({C.esc(ET.texte_fy(ac))})" if ac["fy_min"] is not None else "")]
    if ET.texte_hypothese(ac):
        out.append(f"Hypothèse — {C.esc(ET.texte_hypothese(ac))}")
    if m.mode == K.ELS:
        out.append(f"Méthode <b>ELS du bureau</b> · k = {C.nb(m.k, 3)} kg/(mm·cm) · g = {C.nb(m.g)} N/kg · γ<sub>F</sub> = {C.nb(m.gamma_F)}")
        out.append("Efforts <b>de service</b>")
    else:
        out.append(f"Méthode <b>Eurocode {SM.CRITERES[m.ec].split(' (')[0]}</b> · γ<sub>M2</sub> = {C.nb(m.gamma_M2)} · γ<sub>M0</sub> = {C.nb(K.GAMMA_M0)}")
        out.append("Efforts <b>de calcul (ELU)</b>")
    return out


def _efforts_fx(res: Dict) -> str:
    e = res["efforts"]
    lignes = [{"parts": ["R"], "res": f"({SM._fr(e.reference[0], 0)} ; {SM._fr(e.reference[1], 0)} ; {SM._fr(e.reference[2], 0)}) mm", "niveau": ""}]
    for sym, v, u in (("V_x", e.Vx / 1e3, "kN"), ("V_y", e.Vy / 1e3, "kN"), ("N", e.N / 1e3, "kN"),
                      ("M_x", e.Mx / 1e6, "kN·m"), ("M_y", e.My / 1e6, "kN·m"), ("M_z", e.Mz / 1e6, "kN·m")):
        lignes.append({"parts": [sym], "res": f"{SM._effort(v)} {u}", "niveau": ""})
    return SM._fx(lignes)


def _groupe_fx(res: Dict) -> str:
    pr = res.get("proprietes") or {}
    lignes = [SM._ligne_fx(s) for s in FO.groupe(res)]
    if pr:
        lignes.insert(1, {"parts": ["G"], "res": f"({SM._fr(pr['xG'], 1)} ; {SM._fr(pr['yG'], 1)}) mm", "niveau": ""})
        lignes.append({"parts": ["I_xy"], "res": f"{SM._fr(pr['Ixy'] / 1e4, 1)} cm⁴", "niveau": ""})
    return SM._fx(lignes)


def _beta_Lw(res: Dict) -> str:
    """βLw (§4.11) : « 1,000 », ou celui de chaque gorge d'un recouvrement long (« 0,983 (a 8) · 0,622 (a 3) »)."""
    bs = (res.get("pieces") or {}).get("gorges") or []
    return " · ".join(f"{SM._fr(b, 3)} (a {C.nb(a)})" for a, b in bs) if len(bs) > 1 else SM._fr(res.get("beta_Lw", 1.0), 3)


def _tableau_cordons(res: Dict) -> str:
    pr = res.get("proprietes") or {}
    props = ""
    if pr:
        props = ('<div class="sdr-props">'
                 f"<span>A<sub>w</sub> = {SM._fr(pr.get('A_w', 0), 0)} mm²</span><span>G = ({SM._fr(pr.get('xG', 0), 1)} ; {SM._fr(pr.get('yG', 0), 1)}) mm</span>"
                 f"<span>I<sub>x</sub> = {SM._fr(pr.get('Ix', 0) / 1e4, 1)} cm⁴</span><span>I<sub>y</sub> = {SM._fr(pr.get('Iy', 0) / 1e4, 1)} cm⁴</span>"
                 f"<span>I<sub>xy</sub> = {SM._fr(pr.get('Ixy', 0) / 1e4, 1)} cm⁴</span><span>J = {SM._fr(pr.get('J', 0) / 1e4, 1)} cm⁴</span>"
                 f"<span>{C.compte(pr.get('n_cordons', 0), 'cordon')} de calcul (segments et arcs exacts)</span><span>β<sub>Lw</sub> = {_beta_Lw(res)}</span></div>")
    g = res.get("gouvernant") or {}
    ch_g = _chaine_de(res).get(g.get("cordon"), g.get("cordon"))
    rows = "".join(
        f'<tr class="{"gov" if c["nom"] == ch_g else ""}"><td class="nm">{C.esc(c["nom"])}<span>{C.esc(SM.nature_chaine(c))} · le plus chargé : {C.esc(c["position"])}</span></td>'
        f'<td class="n">{SM._relu(c["a"], 1)}</td><td class="n">{SM._relu(c["l"], 0)}</td><td class="n">{SM._relu(c["l_eff"], 0)}</td>'
        f'<td class="n">{SM._fr(c["f_max"], 0)}</td><td class="n">{SM._puce(c["taux"], C.niveau(c["taux"]))}</td></tr>' for c in res.get("chaines", []))
    exclus = ""
    if res.get("cordons_exclus"):
        noms = sorted({c["chaine"] for c in res["cordons_exclus"]})
        exclus = C.aide("Ne comptent pas (gorge &lt; 3 mm ou l − 2a &lt; max(30 mm ; 6a)) : " + C.esc(", ".join(noms)))
    return (f'<div class="sdr-vue">{props}<div class="sdr-defile"><table class="vtab sdr-tab"><thead><tr><th>Cordon · longueur efficace</th><th class="n">a mm</th>'
            f'<th class="n">l mm</th><th class="n">l<sub>eff</sub> mm</th><th class="n">|f|<sub>max</sub> N/mm</th><th class="n">η</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>{exclus}</div>')


def _tableau_points(res: Dict) -> str:
    r = res.get("resistances") or {}
    lim = (f"Par cordon et par point (début, milieu, fin de la longueur efficace) : force par unité de longueur |f| (N/mm), composantes sur la gorge (N/mm²), "
           f"σ<sub>c</sub> = √(σ<sub>⊥</sub>² + 3(τ<sub>⊥</sub>² + τ<sub>∥</sub>²)), et le taux selon chaque méthode. Limites : "
           f"f<sub>u</sub>/(β<sub>w</sub>·γ<sub>M2</sub>) = {SM._fr(r.get('lim_c', 0), 1)}, 0,9·f<sub>u</sub>/γ<sub>M2</sub> = {SM._fr(r.get('lim_perp', 0), 1)} "
           f"({'aussi en compression : convention interne' if res['methode'].plafond_compression else 'traction'}), "
           f"f<sub>vw,d</sub> = {SM._fr(r.get('f_vw_d', 0), 1)} N/mm² · bureau {SM._fr(r.get('tau_adm_bureau', 0), 1)} N/mm²"
           + (f" · pleine pénétration (la pièce) : f<sub>y</sub>/γ<sub>M0</sub> = {SM._fr(r.get('lim_piece', 0), 0)} N/mm², en service "
              f"f<sub>y</sub>/γ<sub>F</sub> = {SM._fr(r.get('lim_piece_els', 0), 1)}." if res.get("n_pleine") else "."))
    ch = _chaine_de(res)
    g = res.get("gouvernant")

    def chip(t):
        return SM._puce(t, C.niveau(t))
    rows = "".join(
        f'<tr class="{"gov" if p is g else ""}"><td class="nm">{C.esc(ch.get(p["cordon"], p["cordon"]))}<span>{C.esc(p["position"])}</span></td>'
        f'<td class="n">{SM._fr(p["f"], 0)}</td><td class="n">{SM._fr(p["sigma_perp"], 1)}</td><td class="n">{SM._fr(p["tau_perp"], 1)}</td>'
        f'<td class="n">{SM._fr(p["tau_par"], 1)}</td><td class="n">{SM._fr(p["sigma_c"], 1)}</td><td class="n">{chip(p["taux_directionnelle"])}</td>'
        f'<td class="n">{chip(p["taux_simplifiee"])}</td><td class="n">{chip(p["taux_bureau"])}</td><td class="n">{chip(p["taux"])}</td></tr>'
        for p in res.get("points", []))
    return (f'<div class="sdr-vue"><p class="sdr-note">{lim}</p><div class="sdr-defile"><table class="vtab sdr-tab sdr-pts"><thead><tr><th>Cordon · point</th>'
            f'<th class="n">|f| N/mm</th><th class="n">σ<sub>⊥</sub></th><th class="n">τ<sub>⊥</sub></th><th class="n">τ<sub>∥</sub></th>'
            f'<th class="n">σ<sub>c</sub></th><th class="n">η dir.</th><th class="n">η simpl.</th><th class="n">η ELS</th><th class="n">η choisie</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div></div>')


def _vue_methode() -> str:
    out = ""
    for sec in MT.SECTIONS:
        out += f"<h4>{C.esc(sec['titre'])}</h4>" + "".join(f"<p>{C.esc(p)}</p>" for p in sec["paragraphes"])
    out += "<h4>Références</h4><ul>" + "".join(f"<li>{C.esc(r)}</li>" for r in MT.REFERENCES) + "</ul>"
    out += f"<h4>Lire les dessins</h4><p>{C.esc(DS.legende())}</p>"
    return f'<div class="sdr-vue sdr-texte">{out}</div>'


def _res_echappe(res: Dict) -> Dict:
    """Une copie du résultat dont les noms de cordon sont échappés : l'encart de la gorge (dessin.encart_gorge) les
    écrit tels quels dans son SVG (l'écran Streamlit aussi : défaut écrit dans la doc)."""
    r = dict(res)
    r["cordons"] = [dict(c, chaine=C.esc(c["chaine"]), nom=C.esc(c["nom"])) for c in res.get("cordons", [])]
    if res.get("gouvernant"):
        r["gouvernant"] = dict(res["gouvernant"], cordon=C.esc(res["gouvernant"]["cordon"]))
    return r


def vues(res: Dict) -> List[Dict]:
    """La toile : les vues du moteur (schemas.vues : deux ou trois par configuration), l'encart de la gorge, les
    tableaux des cordons et des points, la méthode."""
    cfg = res["config"]
    lib = f"{cfg} · {CF.CONFIGS[cfg]['libelle']}"
    out = []
    try:
        dessins = SC.vues(res)
    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):     # pragma: no cover — un dessin impossible n'arrête pas le calcul
        dessins = []
    for k, titre, d in dessins:
        out.append({"cle": k, "titre": titre, "court": SM.VUES_COURTES.get(titre, titre), "svg": SM.indices_svg(SC.svg(d, f"sdr_{k}")), "legende": lib})
    if res.get("gouvernant"):
        # l'encart se borne à 320 px pour la colonne de l'écran Streamlit ; sur la feuille, il prend la place du dessin
        encart = SM._encart(DS.encart_gorge(_res_echappe(res)).replace('style="max-width:320px;display:block"', 'style="display:block"', 1))
        out.append({"cle": "gorge", "titre": "La gorge au point gouvernant", "court": "Gorge", "svg": encart,
                    "legende": "EN 1993-1-8 fig. 4.5 · σ⊥, τ⊥, τ∥"})
    if res.get("chaines"):
        out.append({"cle": "cordons", "titre": "Les cordons", "court": "Cordons", "svg": _tableau_cordons(res), "legende": "propriétés du groupe, longueurs efficaces, taux"})
    if res.get("points"):
        out.append({"cle": "points", "titre": "Détail par point", "court": "Points", "svg": _tableau_points(res),
                    "legende": "début, milieu et fin de chaque cordon · les quatre lectures"})
    out.append({"cle": "methode", "titre": "Méthode et sources", "court": "Méthode", "svg": _vue_methode(), "legende": "EN 1993-1-8 §4 · méthode ELS du bureau"})
    return out


def _taux(r: Dict) -> Optional[float]:
    """Le taux d'un cas pour le statut et le résumé de la note ; None (« calcul impossible ») sur un refus ou un taux non
    fini — un NaN n'est jamais lu « conforme » (SDR-02)."""
    t = r["taux_max"] if r.get("statut") != ET.REFUS else None
    return t if t is not None and math.isfinite(t) else None


# le niveau (la couleur) d'un statut du moteur (``controles``) ; un cas conforme prend la couleur de son taux (bande
# 95–100 % : vert foncé, une COULEUR — « ATTENTION » n'est plus un statut)
NIVEAUX_STATUT = {CT.IMPOSSIBLE: "x", CT.A_CORRIGER: "c", CT.NON_CONFORME: "r", CT.A_VERIFIER: "v"}


def niveau_cas(r: Dict) -> str:
    """La couleur du verdict d'un cas : son STATUT (tous les contrôles), jamais son seul taux."""
    return NIVEAUX_STATUT.get(r.get("statut"), C.niveau(r.get("taux_max")))


def resume_note(etat: Dict, resultats: List[Dict]) -> Dict:
    """Le résumé de la NOTE : son cas le plus GRAVE (statut), puis le plus chargé. ``gouvernant`` est du TEXTE BRUT (le
    nom saisi du cas et de son cordon), comme le résumé de tous les modules : il s'échappe là où il s'affiche (audit du
    28/11/2026, SDR-19). ``taux`` : le taux tel que la règle du module l'écrit (``affichage.taux_nombre``, en %) ;
    aucun sur un verdict interrompu (« à corriger »)."""
    # (07/12/2026) un cas IMPOSSIBLE compte aussi : il est le plus grave (``GRAVITE``). Avant, il était écarté — une note
    # dont le cas ouvert est sain et un autre impossible se résumait « Conforme » ; l'écran d'avant le corrigeait par son
    # bandeau de statut, la disposition « phrase » n'a que ce résumé (tests/test_audit_soudures.py, SDR-02)
    vals = [(i, r) for i, r in enumerate(resultats) if _taux(r) is not None or (r.get("statut") in (CT.A_CORRIGER, CT.IMPOSSIBLE) and not r.get("gouvernant"))]
    if not vals:
        return {"taux": None, "niveau": "x", "statut": "Calcul impossible", "gouvernant": ""}
    i, r = max(vals, key=lambda x: (-CT.GRAVITE.index(x[1]["statut"]), x[1]["taux_max"] if x[1]["taux_max"] is not None else -math.inf))
    g = r["gouvernant"]
    if not g:                                     # le cas le plus grave a son verdict interrompu (« à corriger »)
        return {"taux": None, "niveau": niveau_cas(r), "statut": CT.LIBELLES[r["statut"]],
                "gouvernant": f"{etat['cas'][i].get('nom') or f'Cas {i + 1}'}"}
    # (07/12/2026, relecture) le point se nomme comme le moteur le nomme (``critiques[0].nom`` : « haut, gauche, bout
    # libre ») — la bulle, la note PDF et ce résumé (.stab, accueil) disaient chacun autre chose
    crit = (r.get("critiques") or [{}])[0].get("nom")
    nom_pt = crit or f"{_chaine_de(r).get(g['cordon'], g['cordon'])}, {g['position']}"
    return {"taux": None if r["statut"] == CT.A_CORRIGER else AFF.taux_nombre(r["taux_max"]), "niveau": niveau_cas(r),
            "statut": CT.LIBELLES[r["statut"]], "gouvernant": f"{etat['cas'][i].get('nom') or f'Cas {i + 1}'} · {nom_pt}"}


def _vues_gabarit(res: Dict, vs: List[Dict], toile: Optional[Dict]) -> List[Dict]:
    """Un gabarit (C1 … C7) garde le dessin du kit pour la vue « Assemblage » (spécification § 8.4), construit pour la TOILE de
    l'écran : ses textes grandissent jusqu'à 9 px au moins (``dessin_formats.assez_grand`` ; lot DH, étape 5)."""
    T = toile or SD.TOILE_DEFAUT
    vs = [dict(v, svg=SM.indices_svg(v["svg"])) for v in vs]          # (la vue Efforts : « V_z −60 kN », le nom du champ, avec son indice)

    def dessiner(k: float) -> str:
        cle, _titre, d = SC.vue_principale(res, k)
        return SM.indices_svg(SC.svg(d, f"sdr_{cle}"))
    try:
        if "efforts" in res and "pieces" in res:
            svg = DF.assez_grand(dessiner, [(T["largeur"], T["hauteur"] - (SD.BARRE if T["largeur"] < SD.TELEPHONE else 0))])
            vs[0] = dict(vs[0], svg=svg.replace("<svg ", '<svg data-sd-vue="assemblage" ', 1))
    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):     # pragma: no cover — un dessin impossible n'arrête pas le calcul
        pass
    return vs
