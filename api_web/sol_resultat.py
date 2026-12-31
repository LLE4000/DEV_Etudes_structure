# -*- coding: utf-8 -*-
"""Rigidité du sol (api_web/sol.py) — LES RÉSULTATS des six méthodes : le k encadré à encoder, le zonage de la dalle, les
fenêtres de calcul et les vues. k n'est pas VÉRIFIÉ, il est calculé : une ligne dit une valeur, jamais un taux.
"""
import re
from typing import Dict, List, Tuple

from sol import qc_seul as Q
from sol import rigidite as R

from . import commun as C
from . import dessin_sol as DS
from . import etabli_compact as E
from . import sol_essais as SE
from . import sol_mots as SM
from . import sol_saisie as SS

VALEUR_UNIQUE = ("Valeur unique : les modules ont été saisis directement, il n'y a donc pas d'incertitude de corrélation à reporter. Un "
                 "module issu d'un CPT serait encadré : les corrélations divergent d'un facteur 2 à 4. Faire varier M à la main pour "
                 "mesurer la sensibilité de la dalle.")
RAPPORTS_USUELS = "1,5 à 2,5"      # M / qc des rapports de sondage belges, hors sols organiques (sol/qc_seul.py, en-tête)
# (03/12/2026) le message disait « un k élevé augmente les moments de pointe » : c'est l'inverse sous une charge — le moment
#  d'une poutre sur sol élastique sous une force P vaut P / (4·β), β = (k·b / 4·E·I)^¼ : il CROÎT quand k baisse
DEUX_BORNES = ("La dalle doit être vérifiée aux DEUX bornes : un k faible augmente les tassements et les moments de flexion sous les "
               "charges ; un k élevé concentre les pressions sous les charges.")
NOTE_DIFFUSION = ("Δσ(z) = q<sub>net</sub>·I(z), avec I(z) = 4·I<sub>coin</sub>(B/2 ; L/2 ; z) au centre (Boussinesq intégré par "
                  "Newmark), sommé par tranches de 5 cm sous l'assise.")
WINKLER_RIVE = ("Le centre tasse plus que les bords, donc k y est plus faible. Encoder un k unique concentre artificiellement les "
                "réactions en rive : c'est le défaut connu du modèle de Winkler, pas de ce calcul.")
TABLE_VIDE = ('<table class="vtab"><thead><tr><th>Vérification</th><th class="fo">Formule</th><th class="n">Valeur</th>'
              '<th class="n">Limite</th><th class="n">Taux</th></tr></thead><tbody></tbody></table>')


_INDICE = re.compile(r"<sub>(.*?)</sub>")


def _ligne(nom: str, quoi: str, valeur: str, calcul: str = "", gov: bool = False, niv: str = "c", noms=()) -> str:
    """Une ligne du résultat SANS taux (k n'est pas vérifié, il est calculé) : le nom et la valeur (``valeur``, du
    texte), puis ce qu'elle est (``quoi``, du HTML du module). La ligne de l'établi compact (C.ligne_verif), sa valeur
    dite en mots à la place du taux — comme les quantités du taux d'armature. ``noms`` : le nom TAPÉ que la ligne porte (un
    sondage), lu tel quel."""
    return C.ligne_verif(nom, quoi, None, niv, calcul=calcul, gov=gov, etat_txt=valeur, noms=noms)


def _verdict(valeur: str, titre: str, texte: str, niv: str = "", unite: str = "MN/m³", lettre: str = "k") -> str:
    """L'en-tête du résultat : la valeur de k en grand (pas un taux), ce qu'elle est, d'où elle vient."""
    u = f'<small class="u">{unite}</small>' if unite else ""
    lt = f"<small>{lettre}</small>" if lettre else ""
    return (f'<div class="verdict sol-v"><span class="chip xl sol-k {niv}">{lt}{valeur}{u}</span>'
            f'<div class="gov"><b>{titre}</b>{texte}</div></div>')


def _fenetre(ident: str, titre: str, sous: str, hyps: List[str], table: str, detail: str, pied: str = "") -> str:
    """La fenêtre de calcul commune (C.fenetre_calcul : hypothèses, tableau, détail des formules), son tableau remplacé
    par celui du module : des grandeurs calculées, pas des vérifications à un taux."""
    h = C.fenetre_calcul(ident, titre, sous, hyps, [], detail, pied)
    if TABLE_VIDE not in h:                                     # pragma: no cover — la brique commune a changé
        raise RuntimeError("fenetre_calcul : le tableau vide attendu n'y est plus")
    return h.replace(TABLE_VIDE, table)


def _vtab(entetes: List[Tuple[str, bool]], lignes: List[List[str]], gov: int = -1) -> str:
    # (lot DH, étape 4, Traitement — vu sur la capture du téléphone) l'en-tête d'une colonne de TEXTE (« Formule », « Nature »…)
    # porte la classe de ses cases, comme la fenêtre commune (``commun.colonne_texte``) : au téléphone, la charte cache une
    # FORMULE (« .vtab .fo:not(.inf) ») — sans elle, les cases disparaissaient sous un en-tête resté et chaque valeur se lisait
    # sous le titre de sa voisine (« 15,71 », des MN/m³, sous « k [kN/m³] »)
    def attributs(k, valeur=False, derniere=False):
        t, n = entetes[k]
        return (f'class="{"n v" if derniere else "n"}"' if n else f'class="{"nm" if valeur else ""}"' if k == 0 else C.colonne_texte(t))
    th = "".join(f"<th {attributs(k)}>{t}</th>" for k, (t, _n) in enumerate(entetes))
    tr = "".join(f'<tr class="{"gov" if r == gov else ""}">' + "".join(
        f"<td {attributs(k, True, k == len(li) - 1)}>{c}</td>"
        for k, c in enumerate(li)) + "</tr>" for r, li in enumerate(lignes))
    return f'<table class="vtab sol-vtab"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


# les formules d'une méthode : des groupes (titre, lignes, note), que la fenêtre (``_detail``) et la note PDF (note_sol) écrivent
def _detail(groupes: List[tuple]) -> str:
    def un(titre: str, lignes: List[Dict], note: str = "") -> str:
        n = f'<div class="sol-note">{note}</div>' if note else ""
        return f'<div class="ck-g"><div class="ck-t">{titre}</div>{n}{C.lignes_fx(lignes)}</div>'
    return "".join(un(*g) for g in groupes)


def _fx(parts: List[str], res: str, **note) -> Dict:
    """``note`` : ce que la note PDF fait de la ligne (``note_planches.formules`` : « dit », « mots »)."""
    return {"parts": parts, "res": res, "niveau": "", **note}


# ------------------------------------------------------------------ les calculs de la note (le moteur)
def _k_lus(res: Dict, pos: str) -> List[Dict]:
    """Les sondages dont k est CALCULÉ à la position ``pos`` : son zéro dit « non calculé », jamais une raideur nulle."""
    return [r for r in res["resultats"] if r["zones"][pos]["k_haut_MNm3"] > 0]


# ------------------------------------------------------------------ modes 1 et 2 : le résultat
def _sigma_d(couches: List[Dict], D: float) -> Tuple[List[str], float]:
    """Les termes γ·h de σ_v0 à l'assise, dans l'ordre de contraintes_en_place (au-delà du profil : le γ de la dernière
    couche) — pour ÉCRIRE la substitution ; la valeur reste celle du moteur."""
    termes, reste, s = [], D, 0.0
    for c in couches:
        if reste <= 0:
            break
        h = min(c["h"], reste)
        if h <= 0:
            continue
        termes.append(f"{SM._v(c['gamma'])} × {SM._v(h)}")
        s += c["gamma"] * h
        reste -= h
    if reste > 0 and couches:
        termes.append(f"{SM._v(couches[-1]['gamma'])} × {SM._v(reste, 3)}")
        s += couches[-1]["gamma"] * reste
    return termes, s


def _qnet(det: Dict) -> str:
    """La pression nette, comme sur le dessin des contraintes (« 132 kPa », « 104,4 kPa » — la fenêtre écrivait « 132,00 »)."""
    return f"{C.saisie(det['q_net_kPa'], 0, 2)} kPa"


def _tassement(det: Dict, titre: str, p: Dict) -> tuple:
    if not det["tranches"]:
        return (titre, [_fx(["k", "q_net / w"], f"non calculé : {SM._texte_fr(det['convergence'])}")])
    crit = p["crit"]
    lignes = []
    t = det["tranches"][-1]
    if det["convergence"].startswith("Δσ"):
        lignes.append(_fx(["z_infl", f"première profondeur au-delà de B où Δσ ≤ {SM._v(crit, 2)}·σ'_v0",
                           f"Δσ = {C.fr(t['delta_sigma'], 2)} ≤ {SM._v(crit, 2)} × {C.fr(t['sigma_v0_eff'], 2)} = "
                           f"{C.fr(crit * t['sigma_v0_eff'], 2)} kPa"], f"{C.fr(det['z_influence'], 2)} m", dit=True))
    else:
        lignes.append(_fx(["z_infl", f"arrêt : {SM._texte_fr(det['convergence'])}"], f"{C.fr(det['z_influence'], 2)} m", dit=True))
    if det.get("h_sans_module", 0) > 1e-9:
        lignes.append(_fx(["w", "Σ Δσ_i·h_i / M_i"], f"non calculé : {C.fr(det['h_sans_module'], 2)} m sans module"))
        return titre, lignes, NOTE_DIFFUSION
    lignes.append(_fx(["w", "Σ Δσ_i·h_i / M_i", f"somme sur {len(det['tranches'])} tranches"], f"{C.fr(det['w_mm'], 2)} mm", mots=1))
    if det["w_m"] > 1e-12:
        lignes.append(_fx(["k", "q_net / w", f"{C.fr(det['q_net_kPa'], 1)} / {C.fr(det['w_m'], 5)}"],
                          f"{SM._kn(det['k_MNm3'])} kN/m³ = {SM._k(det['k_MNm3'])} MN/m³"))
    return titre, lignes, NOTE_DIFFUSION


def groupes_sondage(r: Dict, p: Dict) -> List[tuple]:
    """Les formules d'un sondage : la pression sous la semelle, le tassement au centre à chaque borne des modules, l'encadrement."""
    det = r["detail"]
    termes, _ = _sigma_d(r["bas"], r["D"])
    if "sigma_v0_assise" not in det:                           # le moteur s'est arrêté avant (pression nette nulle…)
        g1 = [_fx(["q_net", "max(q − σ_v0(D) ; 0)" if p["q_net"] else "q"], f"{_qnet(det)} — {SM._texte_fr(det['convergence'])}")]
    else:
        g1 = [_fx(["σ_v0(D)", "Σ γ·h au-dessus de l'assise", " + ".join(termes) or "0"], f"{C.saisie(det['sigma_v0_assise'], 0, 2)} kPa")]
        if p["q_net"]:
            g1.append(_fx(["q_net", "max(q − σ_v0(D) ; 0)", f"{SM._v(p['q'])} − {C.saisie(det['sigma_v0_assise'], 0, 2)}"], _qnet(det)))
        else:
            g1.append(_fx(["q_net", "q (pression brute)"], _qnet(det)))
    out = [("Pression sous la semelle", g1), _tassement(det, "Tassement au centre · borne basse des modules", p)]
    if any(c.get("M_haut") and c["M_haut"] != c.get("M") for c in r["couches"]):
        out.append(_tassement(r["zones"]["centre"]["detail_haut"], "Tassement au centre · borne haute des modules", p))
    ok = r["k_haut"] > 0
    return out + [("Encadrement", [_fx(["k_centre", "[min ; max] des deux bornes"], SM._si(ok, f"{SM._plage(r['k_bas'], r['k_haut'])} MN/m³")),
                                   _fx(["w_centre", "[min ; max] des deux bornes"], SM._si(ok, f"{SM._plage(r['w_bas'], r['w_haut'], 1)} mm"))])]


def positions(r: Dict) -> List[tuple]:
    """w et k d'un sondage à chaque position de la semelle : (clé, libellé, w en mm, k en kN/m³, k en MN/m³), écrits."""
    out = []
    for pos, lab in SM.ST.POSITIONS.items():
        z = r["zones"][pos]
        ok = z["k_haut_MNm3"] > 0
        out.append((pos, lab, SM._si(ok, SM._plage(z["w_bas_mm"], z["w_haut_mm"], 1)), SM._si(ok, SM._plage(z["k_bas_MNm3"] * 1000, z["k_haut_MNm3"] * 1000, 0)),
                    SM._si(ok, SM._plage(z["k_bas_MNm3"], z["k_haut_MNm3"]))))
    return out


def tranches(f: Dict, r: Dict) -> List[List[str]]:
    """Une tranche sur ``pas_tranches`` : z sous l'assise, Δσ, σ'v0, leur rapport, M, Δw, la couche."""
    bornes = SM._bornes_natures(f, f["sondages"][r["index"]])
    return [[C.fr(t["z_sous_assise"], 2), C.fr(t["delta_sigma"], 1), C.fr(t["sigma_v0_eff"], 1), "—" if not t["ratio"] else C.fr(t["ratio"], 2),
             SM._M_tranche(t["M"], SM._saisi_a(bornes, t["z_sous_assise"] + r["D"])), C.fr(t["dw_mm"], 3), t["couche"] or "—"] for t in r["tranches_affichees"]]


def _fenetre_sondage(f: Dict, r: Dict, p: Dict, ident: str) -> str:
    det = r["detail"]
    k_ = f["cotes"]
    cote = (f" (terrain {SM._c(SM._terrain(f, f['sondages'][r['index']]))}, assise {SM._c(k_['assise'])})" if k_["actif"] else "")
    hyps = [f"Semelle <b>{C.nb(p['B'])} × {C.nb(p['L'])} m</b>" + (" (B et L échangés)" if p["echange"] else "") + f" · assise D = {C.nb(r['D'])} m{cote}",
            f"q = {C.nb(p['q'])} kPa · pression {'nette' if p['q_net'] else 'brute'}",
            f"Nappe à {C.nb(p['nappe'])} m" if p["nappe"] is not None else "Sans nappe",
            f"Arrêt : Δσ ≤ {p['critere_pct']} % · σ'<sub>v0</sub>, au-delà de B, plafond 6·B"]
    ok = r["k_haut"] > 0
    lignes = [[C.esc(lab), "k = q<sub>net</sub> / w", w if w == "—" else f"{w} mm", kn, mn] for _pos, lab, w, kn, mn in positions(r)]
    table = _vtab([("Position", False), ("Formule", False), ("w", True), ("k [kN/m³]", True), ("k [MN/m³]", True)], lignes,
                  gov=list(SM.ST.POSITIONS).index(f["position"]))
    n = len(det.get("tranches") or [])
    pied = f'<div class="sol-note">Arrêt de l\'intégration : {SM._conv(r["convergence"])}.</div>'
    if n:
        rows = [[*t[:-1], C.esc(t[-1])] for t in tranches(f, r)]
        pied += ('<div class="ck-sub">Les tranches (centre, borne basse des modules)</div>'
                 + DS.tableau("sol-tr", "", ["z sous assise [m]", "Δσ [kPa]", "σ'<sub>v0</sub> [kPa]", "Δσ/σ'<sub>v0</sub>", "M [MPa]",
                                             "Δw [mm]", "couche"], rows, f"Une ligne sur {r['pas_tranches']} — {n} tranches au total.", "ddddddg"))
    if det.get("h_sans_module", 0) > 0:
        pied += C.message(f"{C.fr(det['h_sans_module'], 2)} m de profil sans module M n'ont pas été comptés : compléter ces couches.", True)
    sous = (f"k au centre = {SM._plage(r['k_bas'], r['k_haut'])} MN/m³" if ok else "k non calculé") + " · Boussinesq/Newmark, module oedométrique"
    return _fenetre(ident, f"{C.esc(f.get('nom') or 'Fondation')} · sondage {C.esc(r['nom'])}", sous, hyps, table, _detail(groupes_sondage(r, p)), pied)


def _fenetre_zonage(f: Dict, res: Dict) -> str:
    p = res["parametres"]
    lignes = []
    for z in res["zonage"]:
        ks = [(r["nom"], r["zones"][z["position"]]) for r in res["resultats"]]
        vals = [f"{C.esc(nm)} {SM._si(k['k_haut_MNm3'] > 0, SM._plage(k['k_bas_MNm3'], k['k_haut_MNm3']))}" for nm, k in ks]
        lignes.append([C.esc(z["libelle"]), " · ".join(vals), SM._si(z["k_haut"] > 0, SM._plage(z["k_bas"], z["k_haut"]))])
    table = _vtab([("Zone", False), ("Sondages [MN/m³]", False), ("k [MN/m³]", True)], lignes)
    detail = _detail([("Zonage", [_fx(["k_zone", "[min des k bas ; max des k haut] sur les sondages calculés"], "par position")]),
                      ("Pourquoi zoner", [_fx(["centre", "tasse plus que les bords"], "k plus faible au centre")])])
    pied = f'<div class="sol-note">{WINKLER_RIVE}</div>'
    hyps = [f"Semelle <b>{C.nb(p['B'])} × {C.nb(p['L'])} m</b> · q = {C.nb(p['q'])} kPa", C.compte(len(_k_lus(res, res["position"])), "sondage calculé", "sondages calculés")]
    return _fenetre("s1", f"{C.esc(f.get('nom') or 'Fondation')} · zonage de la dalle", "sans module itératif sol-structure, la façon "
                    "d'approcher la raideur variable", hyps, table, detail, pied)


def _hypothese_modules(f: Dict, rs: List[Dict]) -> str:
    """D'où viennent les modules, dit avec le résultat. « M = 1,5 × qc (bas) à 2,25 × qc (haut) » quand toutes les couches à
    module des sondages calculés portent leur pointe et le MÊME rapport M / qc (à 2 % près) — ce que rend un essai sans
    frottement. Quand elles portent toutes un indice Ic — un essai À frottement — : la corrélation de Robertson, et la
    plage de M / qc qu'elle a rendue, en face de celle des rapports de sondage. '' sinon (des modules saisis un à un).
    C'est le choix qui décide de k : il se lit avec le résultat, pas sous une couche."""
    bas, haut = [], []
    for r in rs:
        for c in f["sondages"][r["index"]]["couches"]:
            lv = R.lire_couche(c)
            if lv["h"] <= 0 or lv["M"] <= 0:
                continue
            if lv["qc"] <= 0:
                return ""
            mh = c.get("M_haut")
            bas.append(lv["M"] / lv["qc"])
            haut.append((mh if mh and mh > lv["M"] else lv["M"]) / lv["qc"])
    if bas and all(c.get("Ic") is not None for r in rs for c in f["sondages"][r["index"]]["couches"]
                   if R.lire_couche(c)["h"] > 0 and R.lire_couche(c)["M"] > 0):
        # un essai À frottement : le module vient de la corrélation, son rapport à la pointe change d'une couche à l'autre
        return C.message(f"<b>Module tiré de q<sub>c</sub> et f<sub>s</sub></b> (Robertson) : M = {C.nb(min(bas), 1)} à {C.nb(max(bas), 1)} × "
                         f"q<sub>c</sub> selon les couches, à sa borne basse. Les rapports de sondage belges prennent {RAPPORTS_USUELS} × "
                         "q<sub>c</sub> : c'est ce rapport qui décide de k.")
    if not bas or max(bas) > 1.02 * min(bas) or max(haut) > 1.02 * min(haut):
        return ""
    a, b = sum(bas) / len(bas), sum(haut) / len(haut)
    plage = (f"M = {C.nb(a)} × q<sub>c</sub> (bas) à {C.nb(b)} × q<sub>c</sub> (haut)" if b > 1.02 * a
             else f"M = {C.nb(a)} × q<sub>c</sub>")
    return C.message(f"<b>Module tiré de la pointe</b> : {plage}. C'est ce rapport qui décide de k ; 1,5 est la valeur prudente des "
                     "rapports de sondage belges.")


def _lecture_tassement(res: Dict, pos: str) -> str:
    """Où se fait le tassement, pour le sondage qui GOUVERNE (le plus petit k bas à la position de référence) : les deux
    couches qui pèsent le plus, avec leur part (sol/qc_seul.parts_tassement, sur les tranches du moteur). '' si le sondage
    n'a qu'une couche chargée."""
    rs = [r for r in res["resultats"] if r["zones"][pos]["k_bas_MNm3"] > 0]
    if not rs:
        return ""
    r = min(rs, key=lambda x: x["zones"][pos]["k_bas_MNm3"])
    parts = Q.parts_tassement(r["zones"][pos]["detail"].get("tranches") or [], [c["h"] for c in r["bas"]])
    if len(parts) < 2:
        return ""
    dits = [f"{C.fr(100 * x['part'], 0)} % dans la couche de {SM._prof(x['z0'])} à {SM._prof(x['z1'])} m" for x in parts[:2] if x["part"] >= 0.10]
    if not dits:
        return ""
    return C.message(f"<b>Où se fait le tassement</b> ({C.esc(r['nom'])}, {C.esc(SM.ST.POSITIONS[pos].lower())}) : {', '.join(dits)} sous le "
                     "terrain naturel.")


SANS_K = "k non calculable"


def _k_zone(z: Dict) -> Tuple[str, str]:
    """Une zone de la dalle : k en kN/m³ (le détail de sa ligne) et en MN/m³ (sa valeur) ; « — » quand aucun sondage n'y a de k —
    « 0,00 » se lisait comme une raideur nulle. La même ligne à l'écran et dans la page que reprend le Générateur SAF."""
    if z["k_haut"] <= 0:
        return SANS_K, "—"
    return f"{SM._plage(z['k_bas'] * 1000, z['k_haut'] * 1000, 0)} kN/m³", f"{SM._plage_courte(z['k_bas'], z['k_haut'])} MN/m³"


def _detail_w(f: Dict, x: Dict, r: Dict) -> str:
    """Le détail d'une ligne « À encoder dans SCIA » (l'écran, et la page que reprend le Générateur SAF) : le tassement ;
    en COTE, aussi la profondeur d'assise de CE sondage — elle change de l'un à l'autre, et son k avec elle."""
    w = f"w = {SM._plage(x['w_bas'], x['w_haut'], 1)} mm"
    return w + (f" · assise à {SM._prof(r['D'])} m" if f["cotes"]["actif"] else "")


def _resultat_profil(f: Dict, c: Dict) -> Dict:
    res = c["res"]
    p = res["parametres"]
    pos = f["position"]
    lab = SM.ST.POSITIONS[pos]
    # deux familles de messages : les GRAVES (``_graves`` : ce qui met k en doute) se lisent sous le verdict, avant les lignes,
    # sans défiler ; les autres viennent après les lignes. Ce qui EXPLIQUE sans rien demander (``replis`` : pourquoi une valeur
    # unique, pourquoi zoner) se replie au pied, sous « Hypothèses et limites » (commun.hypotheses, charte E27).
    msgs, replis = [], []
    if p["echange"]:
        msgs.append(C.message("B est le petit côté par convention : B et L ont été échangés."))
    rs = res["resultats"]
    if not rs:
        verdict = _verdict("—", "À compléter", "Renseigner au moins une couche avec une épaisseur et un module M, ou importer un sondage.",
                           "c", "")
        corps = verdict + "".join(msgs)
        return {"html": corps, "volets": "", "niveau": c["niveau"]}
    env = res["enveloppe"]
    if env and not env["unique"]:
        verdict = _verdict(SM._plage_courte(env["k_min"], env["k_max"]), f"{C.esc(env['libelle'])} · {C.esc(lab.lower())}",
                           f"k = {SM._plage(env['k_min'], env['k_max'])} MN/m³ = {SM._plage(env['k_min'] * 1000, env['k_max'] * 1000, 0)} kN/m³ · "
                           "à encoder dans SCIA (C1z)")
        msgs.append(C.message(DEUX_BORNES))
    elif env:
        verdict = _verdict(SM._k(env["k_min"]), f"{C.esc(env['libelle'])} · {C.esc(lab.lower())}",
                           f"k = {SM._k(env['k_min'])} MN/m³ = {SM._kn(env['k_min'])} kN/m³ · valeur unique, à encoder dans SCIA (C1z)")
        replis.append(VALEUR_UNIQUE)
    else:
        conv = rs[0]["convergence"]
        verdict = _verdict("—", "Calcul impossible", f"k nul : {SM._conv(conv)}", "c", "")
    # ce qui fait comprendre le résultat, lu juste après les blocs : le rapport M / qc retenu, et où se fait le tassement
    lecture = (_hypothese_modules(f, rs) + _lecture_tassement(res, pos)) if env else ""
    graves = "".join(C.message(t, g) for x in c["graves"] for t, g in x["messages"])
    for r in rs:
        h0 = r["detail"].get("h_sans_module", 0)
        if h0 > 0 and r["nom"] not in res["incalculables"]:
            msgs.append(C.message(f"{C.esc(r['nom'])} : {C.fr(h0, 2)} m de profil sans module M n'ont pas été comptés : compléter ces couches."))
    # deux blocs : ce qui s'encode dans SCIA (un k par sondage, à la position de référence), puis le zonage de la dalle.
    # La fenêtre du PREMIER sondage calculé s'appelle « s0 » (celle du bouton « tout le calcul » du bloc 0), les autres
    # « sd<indice> » ; celle du zonage « s1 » (le bloc 1)
    idents = {r["index"]: ("s0" if n_ == 0 else f"sd{r['index']}") for n_, r in enumerate(rs)}
    rows = ""
    k_bas = min((y["k_bas"] for y in res["scia"] if y["k_haut"] > 0), default=None)
    for x, r in zip(res["scia"], rs):
        if x["k_haut"] <= 0:
            rows += _ligne(x["nom"], SANS_K if "incomplet" in r["convergence"] else SM._conv(r["convergence"]), "—", idents[r["index"]], niv="r",
                           noms=(x["nom"],))
            continue
        rows += _ligne(x["nom"], _detail_w(f, x, r), f"{SM._plage_courte(x['k_bas'], x['k_haut'])} MN/m³",
                       idents[r["index"]], gov=(len(rs) > 1 and x["k_bas"] == k_bas), noms=(x["nom"],))
    blocs = SM.BLOC(0, "À encoder dans SCIA", "inc", lab, "k = q<sub>net</sub> / w · paramètre de sol C1z", rows, theme=True)
    rows_z = "".join(_ligne(z["libelle"], *_k_zone(z), "s1", gov=z["position"] == pos) for z in res["zonage"])
    blocs += SM.BLOC(1, "Zonage de la dalle", "inc", f"{len(res['zonage'])} zones",
                    "par position : le plus petit k bas et le plus grand k haut des sondages", rows_z, theme=True)
    # (pourquoi zoner : replié — la fenêtre de calcul du zonage le dit aussi, à son pied)
    replis.append(WINKLER_RIVE)
    volets = "".join(_fenetre_sondage(f, r, p, idents[r["index"]]) for r in rs) + _fenetre_zonage(f, res)
    return {"html": verdict + graves + f'<div class="et-blocs">{blocs}</div>' + lecture + "".join(msgs), "volets": volets, "niveau": c["niveau"],
            "replis": replis}


def donnees_diffusion(f: Dict, r: Dict, nappe) -> Dict:
    """Ce que dessine la diffusion d'un sondage : ses couches nommées comme dans le tableau, la nature de leurs modules."""
    s = f["sondages"][r["index"]]
    noms = [SS._nom_couche(x) for x in s["couches"] if R.lire_couche(x)["h"] > 0]
    d = R.donnees_diffusion(dict(r, couches=[dict(x, nom=nm) for x, nm in zip(r["couches"], noms)]), r["D"], nappe)
    SM._natures_bandes(d, f, s, r["D"])
    return d


def donnees_coupe(f: Dict, res: Dict, i: int) -> Dict:
    """Ce que dessine la coupe : la semelle sur le profil du sondage ``i``, son résultat quand il en a un."""
    p, s = res["parametres"], f["sondages"][i]
    r = next((x for x in res["resultats"] if x["index"] == i), {})
    return {"B": p["B"], "L": p["L"], "D": res["assises"][i], "q": p["q"], "q_net": r.get("q_net"), "nappe": p["nappe"],
            "couches": [{"h": c["h"], "nom": SS._nom_couche(c), "M": c["M"], "M_haut": c.get("M_haut"), "M_saisi": SM._module_saisi(f, s, j)}
                        for j, c in enumerate(s["couches"]) if c["h"] > 0],
            "z_infl": r.get("z_infl"), "tronque": r.get("tronque", False), "nom": s["nom"]}


def _vues_profil(f: Dict, c: Dict) -> List[Dict]:
    res = c["res"]
    p = res["parametres"]
    rs = res["resultats"]
    vues = []
    # l'essai en attente d'import (le premier) : ses courbes et son découpage, EN TÊTE (c'est ce qu'on est en train de faire)
    for i, s in enumerate(f["sondages"]):
        imp = s["import"]
        if imp is None:
            continue
        sans_fs = SE._sans_fs(imp["points"])
        apq = SE._apercu_qc(f, imp, SM._assise(f, s, True)) if sans_fs else None
        try:
            ap = None if sans_fs else SE._apercu_fs(f, imp, SM._assise(f, s, True))
        except ValueError:
            ap = None
        d = R.donnees_cpt(imp["points"], imp["nappe"])
        vues.append({"cle": "import", "titre": f"Import · {imp['nom']}", "court": "Import",
                     "svg": DS.ecran(DS.cpt, f"sol_imp_{i}", d, f"{imp['nom']} — essai lu, en attente (découpage de l'aperçu en tirets)",
                                   apq["couches"] if apq else (ap["couches"] if ap else None)),
                     "legende": f"{len(imp['points'])} points · {imp['source']}"})
        if apq and apq["lignes"]:
            # un essai sans frottement : son découpage sur qc seul, les deux modules M = a·qc
            rows, z = [], 0.0
            for x in apq["lignes"]:
                de, z = z, z + x["h"]
                # (les limites du découpage : des mesures, et l'ASSISE saisie où il coupe — « 2,005 », jamais « 2,00 » : la
                #  règle des longueurs en mètres, commun.metres, telle que saisie sur le millimètre)
                rows.append([C.metres(de), C.metres(z), C.metres(x["h"]), C.fr(x["qc"], 2) if x["M"] > 0 else "—",
                             C.fr(x["M"], 2) if x["M"] > 0 else "—", C.fr(x["M_haut"] or x["M"], 2) if x["M"] > 0 else "—"])
            a = f["qc_seul"]
            vues.append({"cle": "import_tab", "titre": f"Découpage · {imp['nom']}", "court": "Découpage",
                         "svg": DS.vue_tableaux(DS.tableau("sol-dec-t", f"Découpage sur q<sub>c</sub> seul · {C.esc(imp['nom'])}",
                                                           ["de [m]", "à [m]", "h [m]", "q<sub>c</sub> [MPa]", "M bas [MPa]", "M haut [MPa]"], rows,
                                                           f"Essai sans frottement : q<sub>c</sub> est la moyenne harmonique des mesures de la "
                                                           f"couche ; M = {C.nb(a['a_bas'])} × q<sub>c</sub> (bas) et {C.nb(a['a_haut'])} × "
                                                           "q<sub>c</sub> (haut). Une ligne sans mesure (préforage) n'a pas de module.",
                                                           "dddddd")),
                         "legende": f"{len(rows)} couches découpées"})
        if ap and ap["lignes"]:
            # un essai à frottement : ses couches vérifiées, telles qu'elles iront au tableau
            rows, z = [], 0.0
            for x in ap["lignes"]:
                de, z = z, z + x["h"]
                rows.append([C.fr(de, 2), C.fr(z, 2), C.fr(x["h"], 2), "—" if x["Ic"] is None else C.fr(x["Ic"], 2),
                             C.esc(x["sbt"] or "—") if x["mesure"] else "pas de mesure", C.fr(x["qc"], 2) if x["mesure"] else "—",
                             C.fr(x["M"], 2) if x["M"] > 0 else "—", C.fr(x["M_haut"] or x["M"], 2) if x["M"] > 0 else "—"])
            vues.append({"cle": "import_tab", "titre": f"Découpage · {imp['nom']}", "court": "Découpage",
                         "svg": DS.vue_tableaux(DS.tableau("sol-dec-t", f"Découpage automatique · {C.esc(imp['nom'])}",
                                                           ["de [m]", "à [m]", "h [m]", "I<sub>c</sub>", "Type reconnu", "q<sub>c</sub> moy [MPa]",
                                                            "M bas [MPa]", "M haut [MPa]"], rows,
                                                           "Le type de sol est déduit de q<sub>c</sub> et f<sub>s</sub> par l'indice de comportement I<sub>c</sub> (Robertson). "
                                                           "M est encadré : les corrélations CPT divergent d'un facteur 2 à 4. "
                                                           "Les couches sont coupées à l'assise, puis affinées pour la fondation : k y tient à "
                                                           f"{C.nb(100 * Q.TOLERANCE, 0)} % du calcul mesure par mesure.",
                                                           "ddddgddd")),
                         "legende": f"{len(rows)} couches découpées"})
        break
    s_t = f["sondages"][f["trace"]]
    r_t = next((r for r in rs if r["index"] == f["trace"]), rs[0] if rs else None)
    if r_t is not None:
        vues.append({"cle": "diffusion", "titre": f"Diffusion · {r_t['nom']}", "court": "Diffusion",
                     "svg": DS.ecran(DS.diffusion, "sol_dif", donnees_diffusion(f, r_t, p["nappe"]), f"{r_t['nom']} — {SM.ST.POSITIONS['centre'].lower()}"),
                     "legende": "Δσ décroît avec la profondeur ; le calcul s'arrête où Δσ croise le critère"})
    vues.append({"cle": "coupe", "titre": f"Coupe · {s_t['nom']}", "court": "Coupe",
                 "svg": DS.ecran(DS.coupe, "sol_coupe", donnees_coupe(f, res, f["trace"])),
                 "legende": "à l'échelle · profondeurs sous le terrain naturel"})
    if r_t is not None:
        kb = R.k_fonction_B(r_t["bas"], r_t["haut"], p["B"], p["L"], p["q"], r_t["D"], p["nappe"], p["crit"])
        vues.append({"cle": "kb", "titre": "k selon la largeur de fondation", "court": "k(B)",
                     "svg": DS.ecran(DS.k_largeur, "sol_kb", kb), "legende": "à sol identique, k varie avec la taille de la fondation"})
    if r_t is not None:
        pts = f["sondages"][r_t["index"]]["points"]
        if pts:
            vues.append({"cle": "cpt", "titre": f"Courbes CPT · {r_t['nom']}", "court": "CPT",
                         "svg": DS.ecran(DS.cpt, "sol_cpt", R.donnees_cpt(pts, p["nappe"]), f"{r_t['nom']} — courbes CPT et classification"),
                         "legende": "q<sub>c</sub>, f<sub>s</sub> et I<sub>c</sub> (Robertson) ; découpage par défaut (finesse 0,25, épaisseur 0,50 m)"})
    if len(f["sondages"]) > 1:
        par_index = {r["index"]: r for r in rs}
        cols = [{"nom": s["nom"], "couches": [{"h": x["h"], "nom": SS._nom_couche(x), "M": x["M"], "M_saisi": SM._module_saisi(f, s, j)}
                                              for j, x in enumerate(s["couches"]) if x["h"] > 0],
                 "k": (par_index[i]["k_bas"], par_index[i]["k_haut"]) if i in par_index and par_index[i]["k_haut"] > 0 else None,
                 "z_infl": par_index[i]["z_infl"] if i in par_index else None} for i, s in enumerate(f["sondages"])]
        k_ = f["cotes"]
        if k_["actif"]:
            # en cote : les colonnes calées sur le terrain de chacune, l'assise en UN trait
            cols = [dict(c_, terrain=SM._terrain(f, s), D=res["assises"][i]) for i, (c_, s) in enumerate(zip(cols, f["sondages"]))]
        vues.append({"cle": "sondages", "titre": "Les sondages", "court": "Sondages",
                     "svg": DS.ecran(DS.sondages, "sol_snd", cols, p["D"], p["nappe"], cote=k_["assise"] if k_["actif"] else None),
                     "legende": "calés sur leur cote · l'assise à un seul niveau" if k_["actif"] else "même échelle des profondeurs"})
    if rs:
        lignes = [[C.nom_tape(x["nom"])] + [SM._si(x["k_haut"] > 0, t) for t in (SM._k(x["k_bas"]), SM._k(x["k_haut"]), SM._kn(x["k_bas"]), SM._kn(x["k_haut"]),
                                                                       f"{C.fr(x['w_bas'], 0)} – {C.fr(x['w_haut'], 0)}")] for x in res["scia"]]
        zon = [[C.esc(z["libelle"]), SM._si(z["k_haut"] > 0, SM._k(z["k_bas"])), SM._si(z["k_haut"] > 0, SM._k(z["k_haut"]))] for z in res["zonage"]]
        env = res["enveloppe"]
        pied_env = (f"{C.esc(env['libelle'])} : k = {SM._plage(env['k_min'], env['k_max'])} MN/m³." if env else "")
        vues.append({"cle": "scia", "titre": f"À encoder dans SCIA · {SM.ST.POSITIONS[f['position']]}", "court": "Tableau",
                     "svg": DS.vue_tableaux(
                         DS.tableau("sol-scia", f"À encoder dans SCIA (paramètres de sol C1z) · {C.esc(SM.ST.POSITIONS[f['position']].lower())}",
                                    ["Sondage", "k bas [MN/m³]", "k haut [MN/m³]", "k bas [kN/m³]", "k haut [kN/m³]", "w [mm]"], lignes, pied_env),
                         DS.tableau("sol-zon", "Zonage de la dalle", ["Zone", "k bas [MN/m³]", "k haut [MN/m³]"], zon,
                                    "Le centre tasse plus que les bords, donc k y est plus faible.")),
                     "legende": "k bas et k haut de chaque sondage, en MN/m³ et en kN/m³, et le tassement w"})
    return vues


# ------------------------------------------------------------------ modes 3 à 6 : le résultat
def groupes_rapide(x: Dict) -> List[tuple]:
    return [("Loi de Winkler", [_fx(["k", "q / w", f"{SM._v(x['q'])} / {SM._v(x['w'] / 1000.0, DS.SAISIE + 3)}"],
                                    f"{C.fr(x['k_kNm3'], 0)} kN/m³ = {SM._k(x['k_MNm3'])} MN/m³")])]


def _resultat_rapide(f: Dict, c: Dict) -> Tuple[str, str, List[Dict], str]:
    x = c["x"]
    q, w, k = x["q"], x["w"], x["k_kNm3"]
    if x["etat"] == "ok":
        verdict = _verdict(SM._k(x["k_MNm3"]), "Coefficient de réaction", f"k = q / w = {SM._v(q)} / {SM._v(w / 1000.0, DS.SAISIE + 3)} = {C.fr(k, 0)} kN/m³")
    else:
        verdict = _verdict("—", "Calcul impossible", "k nul : la pression q est nulle.", "c", "")
    rows = (_ligne("k", f"q / w = {SM._v(q)} / {SM._v(w / 1000.0, DS.SAISIE + 3)} = {C.fr(k, 0)} kN/m³", f"{SM._k(x['k_MNm3'])} MN/m³", "s0", True)
            + _ligne("Tassement", f"sous q = {C.nb(q)} kPa", f"{C.nb(w)} mm", "s0"))
    bloc = SM.BLOC(0, "Loi de Winkler", "inc", "k = q / w", f"q = {C.nb(q)} kPa · w = {C.nb(w)} mm", rows, theme=True)
    html = verdict + f'<div class="et-blocs">{bloc}</div>' + C.message("Valable si w provient d'un vrai calcul de tassement, pour cette "
                                                                       "fondation et cette charge.")
    table = _vtab([("Grandeur", False), ("Formule", False), ("Valeur", True)],
                  [["k", "q / w", f"{C.fr(k, 0)} kN/m³"], ["k", "k / 1 000", f"{SM._k(x['k_MNm3'])} MN/m³"]], gov=1)
    volet = _fenetre("s0", f"{C.esc(f.get('nom') or 'Fondation')} · k = q / w", "un tassement déjà calculé", [f"q = {C.nb(q)} kPa",
                     f"w = {C.nb(w)} mm"], table, _detail(groupes_rapide(x)))
    vues = [{"cle": "winkler", "titre": "Loi de Winkler", "court": "q = k·w", "svg": DS.ecran(DS.droite_qw, "sol_qw", x), "legende": "q = k·w"}]
    return html, volet, vues, f"q = {C.nb(q)} kPa · w = {C.nb(w)} mm"


def groupes_theories(t: Dict) -> List[tuple]:
    E, B, nu, tas = t["E"], t["B"], t["nu"], t["tassement"]
    a = 1 - nu * nu
    g = [_fx(["M", "E·(1 − ν) / ((1 + ν)·(1 − 2ν))", f"{SM._v(E)} × (1 − {SM._v(nu)}) / ((1 + {SM._v(nu)}) × (1 − 2 × {SM._v(nu)}))"], f"{C.fr(t['M'], 2)} MPa")]
    g2 = [_fx(["w", "Σ Δσ_i·h_i / M", f"sol homogène de 60 m, q = 150 kPa brute, {len(tas['tranches'])} tranches"], f"{C.fr(tas['w_mm'], 2)} mm", mots=1)]
    if tas["w_m"] > 1e-12:
        g2.append(_fx(["k", "q / w", f"150 / {C.fr(tas['w_m'], 5)}"], f"{SM._k(tas['k_MNm3'])} MN/m³"))
    g3 = [_fx(["k_rigide", "E / (B·(1 − ν²)·0,88)", f"{SM._v(E)} / ({SM._v(B)} × {SM._v(a, 4)} × 0,88)"], f"{SM._k(t['methodes'][1]['k'])} MN/m³"),
          _fx(["k_souple", "E / (B·(1 − ν²)·1,12)", f"{SM._v(E)} / ({SM._v(B)} × {SM._v(a, 4)} × 1,12)"], f"{SM._k(t['methodes'][2]['k'])} MN/m³"),
          _fx(["k_Vesić", "E / (B·(1 − ν²))", f"{SM._v(E)} / ({SM._v(B)} × {SM._v(a, 4)})"], f"{SM._k(t['methodes'][3]['k'])} MN/m³"),
          _fx(["k_v4", "E / (2B)", f"{SM._v(E)} / (2 × {SM._v(B)})"], f"{SM._k(t['methodes'][4]['k'])} MN/m³")]
    return [("Module oedométrique", g), ("Tassement calculé (retenu)", g2), ("Formules élastiques (massif homogène semi-infini)", g3)]


def _resultat_theories(f: Dict, c: Dict) -> Tuple[str, str, List[Dict], str]:
    t = c["x"]
    E, B, L, nu, M = t["E"], t["B"], t["L"], t["nu"], t["M"]
    tas = t["tassement"]
    if t["etat"] == "ok":
        verdict = _verdict(SM._k(t["k_retenu"]), "Valeur retenue · tassement calculé",
                           f"Tassement {C.fr(tas['w_mm'], 1)} mm, profondeur d'influence {C.fr(tas['z_influence'], 2)} m.")
    else:
        verdict = _verdict("—", "Calcul impossible", SM._conv(tas["convergence"]), "c", "")
    # (le domaine de l'ancienne formule finit déjà par « — biaisée » : « · biaisée » le redisait — audit du 28/11/2026, SOL-E01)
    pieces = {"tassement": " · retenue"}
    rows = "".join(_ligne(m["nom"].replace(" (retenue)", ""), C.esc(m["domaine"]) + pieces.get(m["cle"], ""), f"{SM._k(m['k'])} MN/m³", "s0",
                          gov=m["cle"] == "tassement", niv="v" if m["cle"] == "ancienne" else "c") for m in t["methodes"])
    bloc = SM.BLOC(0, "Théories comparées", "inc", f"{len(t['methodes'])} méthodes",
                  "sol homogène de 60 m · q = 150 kPa brute · assise au TN · critère 20 %", rows, theme=True)
    html = (verdict + f'<div class="et-blocs">{bloc}</div>'
            + C.message(f"Sol homogène E = {C.saisie(E, 0)} MPa (soit M = {C.fr(M, 0)} MPa pour ν = {C.nb(nu)}), "
                        f"semelle {C.saisie(B, 1)}×{C.saisie(L, 1)} m, "
                        f"q = {C.fr(t['q'], 0)} kPa. La dernière ligne est la formule de la version 4 : elle donne exactement E/(2B), donc un "
                        "résultat piloté par la règle des 2B et non par le sol — d'où le facteur 2 à 2,5 d'écart."))
    table = _vtab([("Méthode", False), ("Domaine", False), ("k [MN/m³]", True)],
                  [[C.esc(m["nom"]), C.esc(m["domaine"]), SM._k(m["k"])] for m in t["methodes"]], gov=0)
    volet = _fenetre("s0", f"{C.esc(f.get('nom') or 'Fondation')} · théories comparées", "un ordre de grandeur, jamais la valeur retenue",
                     [f"E = {C.nb(E)} MPa", f"ν = {C.nb(nu)}", f"B × L = {C.nb(B)} × {C.nb(L)} m", "q = 150 kPa (brute)",
                      "critère 20 %, assise au TN"], table, _detail(groupes_theories(t)))
    vues = [{"cle": "theories", "titre": "Théories comparées", "court": "Comparaison", "svg": DS.ecran(DS.theories, "sol_th", t),
             "legende": "k en MN/m³"}]
    d = R.donnees_diffusion({"detail": dict(tas, critere_pct=20), "couches": [{"h": 60.0, "gamma": 19.0, "M": M, "nom": "sol homogène"}]},
                            0.0, None)
    vues.append({"cle": "diffusion", "titre": "Diffusion · sol homogène", "court": "Diffusion",
                 "svg": DS.ecran(DS.diffusion, "sol_th_dif", d, "sol homogène — centre"),
                 "legende": "Δσ décroît avec la profondeur ; le calcul s'arrête où Δσ croise le critère"})
    return html, volet, vues, f"E = {C.nb(E)} MPa · {C.nb(B)} × {C.nb(L)} m · ν = {C.nb(nu)}"


def groupes_abaque(a: Dict) -> List[tuple]:
    B, w = a["B"], a["w_ref"]
    fs, fa = ((B + 0.30) / (2.0 * B)) ** 2, 0.30 / B
    return [("Correction de taille (Terzaghi 1955)",
             [_fx(["k_sable", "k_plaque·((B + 0,30) / (2B))²", f"k_plaque × (({SM._v(B)} + 0,30) / (2 × {SM._v(B)}))²"], f"k_plaque × {C.fr(fs, 4)}"),
              _fx(["k_argile", "k_plaque·0,30 / B", f"k_plaque × 0,30 / {SM._v(B)}"], f"k_plaque × {C.fr(fa, 4)}")]),
            ("Pression pour le tassement de référence", [_fx(["q", "k·w_réf", f"k × 1 000 × {SM._v(w)} / 1 000"], "kPa")])]


def _resultat_abaque(f: Dict, c: Dict) -> Tuple[str, str, List[Dict], str]:
    a = c["x"]
    B, w = a["B"], a["w_ref"]
    verdict = _verdict(C.nb(B), "Abaque des sols · correction de Terzaghi",
                       f"{len(a['lignes'])} sols de la base : k de plaque 0,30 m corrigé pour la largeur B ; q pour w<sub>réf</sub> = {C.nb(w)} mm",
                       "", "m", "B")
    rows, cat = "", None
    for x in a["lignes"]:
        if x["categorie"] != cat:
            cat = x["categorie"]
            rows += f'<div class="elgrp">{C.esc(cat)}</div>'
        rows += _ligne(x["type"], f"plaque de 0,30 m : {DS.nombre(x['kp_min'], 0)} – {DS.nombre(x['kp_max'], 0)}",
                       f"{SM._plage_courte(x['k_bas'], x['k_haut'], 1)} MN/m³", "s0")
    bloc = SM.BLOC(0, "Abaque des sols", "inc", f"B = {C.nb(B)} m",
                  f"k de plaque corrigé pour la largeur B (Terzaghi), en MN/m³ · q pour w<sub>réf</sub> = {C.nb(w)} mm", rows, theme=True)
    html = (verdict + C.message("Les deux colonnes de k ne sont pas interchangeables. Celle de la plaque est la valeur mesurée sur une "
                                "plaque de 0,30 m (tables de Terzaghi 1955) ; l'autre lui applique la correction de taille pour la largeur "
                                "choisie. Utiliser la valeur de plaque pour une fondation réelle surestime k d'un facteur 3 à 30.")
            + f'<div class="et-blocs">{bloc}</div>'
            + C.message("Un abaque reste un ordre de grandeur : la méthode « Sondage CPT » calcule la valeur pour le sol et la fondation."))
    lignes = [[C.esc(x["type"]), C.esc(x["nature"]), f"{DS.nombre(x['kp_min'], 0)} – {DS.nombre(x['kp_max'], 0)}", f"{C.fr(x['k_bas'], 1)} – {C.fr(x['k_haut'], 1)}",
               f"{C.fr(x['q_bas'], 0)} – {C.fr(x['q_haut'], 0)}"] for x in a["lignes"]]
    table = _vtab([("Type de sol", False), ("Nature", False), ("k plaque", True), (f"k pour B = {C.fr(B, 1)} m", True), ("q pour w réf [kPa]", True)], lignes)
    volet = _fenetre("s0", f"{C.esc(f.get('nom') or 'Fondation')} · abaque des sols", "correction de taille sans correction de forme (L "
                     "n'entre pas dans la correction)", [f"B = {C.nb(B)} m", f"w<sub>réf</sub> = {C.nb(w)} mm"], table, _detail(groupes_abaque(a)))
    rows_t = [[C.esc(x["categorie"]), C.esc(x["type"]), C.fr(x["gamma"], 1), f"{C.fr(x['M_min'], 0)} – {C.fr(x['M_max'], 0)}" if x["M_min"] else "—",
               f"{DS.nombre(x['kp_min'], 0)} – {DS.nombre(x['kp_max'], 0)}", f"{C.fr(x['k_bas'], 1)} – {C.fr(x['k_haut'], 1)}",
               f"{C.fr(x['q_bas'], 0)} – {C.fr(x['q_haut'], 0)}"] for x in a["lignes"]]
    vues = [{"cle": "abaque", "titre": "Abaque des sols", "court": "Graphique", "svg": DS.ecran(DS.abaque, "sol_ab", a), "legende": "échelle logarithmique"},
            {"cle": "abaque_tab", "titre": "Abaque des sols · tableau", "court": "Tableau",
             "svg": DS.vue_tableaux(DS.tableau("sol-ab", f"Abaque des sols · B = {C.esc(C.nb(B))} m · w<sub>réf</sub> = {C.esc(C.nb(w))} mm",
                                               ["Catégorie", "Type de sol", "γ [kN/m³]", "M [MPa]", "k plaque 0,30 m", f"k pour B = {C.fr(B, 1)} m",
                                                "q pour w réf [kPa]"], rows_t,
                                               "k en MN/m³. Les tables de plaque surestiment k pour une fondation réelle : utiliser la colonne corrigée.",
                                               "ggddddd")),
             "legende": "les catégories de sol, leur M et le k de plaque, corrigé pour la largeur B"}]
    return html, volet, vues, f"B = {C.nb(B)} m · w<sub>réf</sub> = {C.nb(w)} mm"


def groupes_plat(p: Dict) -> List[tuple]:
    g = [_fx(["h_c", "α·min(B ; L)", f"{SM._v(p['alpha'])} × min({SM._v(p['B'])} ; {SM._v(p['L'])})"], f"{C.fr(p['hc_m'] * 1000, 1)} mm"),
         _fx(["k_c", "E_c / h_c", f"{SM._v(p['E'])} × 10⁶ / {SM._v(p['hc_m'], 5)}"], f"{C.fr(p['kc'] / 1000.0, 0)} MN/m³")]
    if p["mortier"]:
        g.append(_fx(["k_g", "E_g / t_g", f"{SM._v(p['Eg'])} × 10⁶ / {SM._v(p['tg_m'], DS.SAISIE + 3)}"], f"{C.fr(p['kg'] / 1000.0, 0)} MN/m³"))
        g.append(_fx(["k_eq", "1 / (1/k_c + 1/k_g)", f"1 / (1/{C.fr(p['kc'] / 1000.0, 0)} + 1/{C.fr(p['kg'] / 1000.0, 0)})"],
                     f"{C.fr(p['keq'] / 1000.0, 0)} MN/m³"))
    return [("Compression 1D du contact", g)]


def _resultat_plat(f: Dict, c: Dict) -> Tuple[str, str, List[Dict], str]:
    p = c["x"]
    keq = p["keq"]
    if p["etat"] == "ok":
        verdict = _verdict(C.fr(keq / 1000.0, 0), "Raideur du contact", f"k = {C.fr(keq / 1000.0, 0)} MN/m³ = {C.fr(keq, 0)} kN/m³"
                           + (" · plat sur lit de mortier" if p["mortier"] else ""))
    else:
        verdict = _verdict("—", "Calcul impossible", "k nul", "c", "")
    rows = _ligne("Béton", f"k<sub>c</sub> = E<sub>c</sub> / h<sub>c</sub> · h<sub>c</sub> = {C.fr(p['hc_m'] * 1000, 1)} mm",
                  f"{C.fr(p['kc'] / 1000.0, 0)} MN/m³", "s0")
    if p["mortier"]:
        rows += _ligne("Mortier", f"k<sub>g</sub> = E<sub>g</sub> / t<sub>g</sub> · t<sub>g</sub> = {C.nb(p['tg'])} mm",
                       f"{C.fr(p['kg'] / 1000.0, 0)} MN/m³", "s0")
    rows += _ligne("Contact", "béton et mortier en série" if p["mortier"] else "béton seul", f"{C.fr(keq / 1000.0, 0)} MN/m³", "s0", True)
    bloc = SM.BLOC(0, "Raideur du contact", "inc", "k = E / h", "compression 1D du contact", rows, theme=True)
    html = verdict + f'<div class="et-blocs">{bloc}</div>'
    lignes = [["k<sub>c</sub>", "E<sub>c</sub> / h<sub>c</sub>", f"{C.fr(p['kc'] / 1000.0, 0)}"]]
    if p["mortier"]:
        lignes += [["k<sub>g</sub>", "E<sub>g</sub> / t<sub>g</sub>", f"{C.fr(p['kg'] / 1000.0, 0)}"],
                   ["k<sub>eq</sub>", "1/k<sub>eq</sub> = 1/k<sub>c</sub> + 1/k<sub>g</sub>", f"{C.fr(keq / 1000.0, 0)}"]]
    table = _vtab([("Raideur", False), ("Formule", False), ("k [MN/m³]", True)], lignes, gov=len(lignes) - 1)
    hyps = [f"Plat {C.nb(p['B'])} × {C.nb(p['L'])} mm", f"α = {C.nb(p['alpha'])}", f"E<sub>c</sub> = {C.nb(p['E'])} GPa"]
    if p["mortier"]:
        hyps.append(f"mortier t<sub>g</sub> = {C.nb(p['tg'])} mm · E<sub>g</sub> = {C.nb(p['Eg'])} GPa")
    volet = _fenetre("s0", f"{C.esc(f.get('nom') or 'Fondation')} · plat en béton", "contact assimilé à une compression 1D : k = E / h<sub>c</sub>",
                     hyps, table, _detail(groupes_plat(p)))
    vues = [{"cle": "plat", "titre": "Plat en béton", "court": "Coupe", "svg": DS.ecran(DS.plat, "sol_plat", p), "legende": "à l'échelle · mm"}]
    return html, volet, vues, f"plat {C.nb(p['B'])} × {C.nb(p['L'])} mm · α = {C.nb(p['alpha'])} · E<sub>c</sub> = {C.nb(p['E'])} GPa"


# ------------------------------------------------------------------ resultat
def _entete(f: Dict, c: Dict, v: Dict, phrase: str) -> str:
    """L'en-tête technique d'une vue : son titre et ce qu'elle dessine (le sondage, le sol ; sinon la fondation) ; la
    méthode et les données de la fondation ; k quand il est calculé ; ce qu'on lit sur le dessin."""
    titre, _, quoi = v["titre"].partition(" · ")
    lignes = [f"{SM.COURTS[f['mode']]} · {SM._sans_balises(_INDICE.sub(r'_\1', phrase))}"]       # (« E_c » : l'en-tête abaisse l'indice)
    if c["k"]:
        kb, kh = c["k"]
        pos = f" ({SM.ST.POSITIONS[f['position']].lower()})" if c["mode"] in ("cpt", "profil") else ""
        lignes.append(f"k = {SM._plage(kb, kh, 0 if c['mode'] == 'plat' else 2)} MN/m³{pos}")
    return E.entete(titre, C.esc(quoi or f.get("nom") or "Fondation"), lignes, None, v.get("legende", ""))


def _phrase(f: Dict, p: Dict) -> str:
    """Les données de la fondation en une ligne (la tête du résultat, l'en-tête des vues, ce que reprend le Générateur SAF) :
    sa profondeur d'assise, ou sa cote quand elle est saisie ainsi."""
    assise = f"assise à la cote {SM._c(f['cotes']['assise'])}" if f["cotes"]["actif"] else f"à D = {C.nb(p['D'])} m"
    return (f"semelle {C.nb(p['B'])} × {C.nb(p['L'])} m {assise} · q = {C.nb(p['q'])} kPa"
            + (f" · nappe {C.nb(p['nappe'])} m" if p["nappe"] is not None else ""))
