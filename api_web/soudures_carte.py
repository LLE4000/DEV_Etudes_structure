# -*- coding: utf-8 -*-
"""LA CARTE des soudures (disposition « phrase », spécification de l'écran § 7, § 10, § 11, § 12 ; 04/12/2026) : UNE carte
de résultat — le taux, le statut, la méthode et la portée, le point (avec ses ex æquo), puis G, le moment en G et le bras ;
les réserves ; deux plats ; les actions correctrices d'un verdict interrompu (``data-agir`` : garder un, fusionner, efforts
de chaque plat, deux faces ?). Tout le reste se replie sous elle, en volets (``data-plan-volet``). Le contenu des bulles du
dessin (un cordon, un arc, un point, G) est ici, en ``<template data-sd-fiche>`` — ce que lit
``site/web/js/soudures_dessin.js``.

Les taux sont écrits par le moteur (``affichage.taux_texte``), les statuts et les textes des contrôles aussi
(``controles``) ; les points sont nommés par le moteur (``critiques[].nom``). L'écran COMPOSE : deux ex æquo symétriques
s'écrivent « (270 ; ±100) » ; une composante nulle ne s'écrit pas. Rien n'est calculé ici (R3).
"""
from typing import Dict, Optional

from acier.soudures import controles as CT
from acier.soudures.affichage import bande, taux_texte

from . import commun as C
from . import soudures_phrase as SP

STATUTS = {"conforme": "Conforme", "non_conforme": "Non conforme", "a_verifier": "À vérifier", "a_corriger": "À corriger",
           "impossible": "Calcul impossible", "sans_charge": "Charge à poser", "neuf": "Pièce à choisir"}
ETATS_SYMBOLES = {CT.OK: "✓", CT.DEPASSE: "✕", CT.A_VERIFIER_DETAIL: "?", CT.MANQUANT: "?"}
FAMILLES = ((CT.RESISTANCE, "Résistance"), (CT.CONSTRUCTIF, "Dispositions"), (CT.DONNEES, "Données"), (CT.PIECE, "Pièces"))


def _bande(res: Dict, statut: str) -> str:
    """La couleur de la pastille : la bande du taux (``affichage.bande``) pour un verdict calculé conforme ou non ; neutre
    pour « à vérifier » (jamais verte), un verdict interrompu, un calcul impossible, une charge à poser."""
    if statut in ("a_verifier", "a_corriger", "impossible", "sans_charge", "neuf"):
        return "n"
    return res.get("bande") or "n"


def _ligne(titre: str, valeur: str, cle: str = "") -> str:
    return f'<div class="sdr-l"{f" data-sd-ligne={chr(34)}{cle}{chr(34)}" if cle else ""}><b>{titre}</b><div>{valeur}</div></div>'


def _pt(P, nd: int = 0) -> str:
    return f"({SP.fr(P[0], nd)} ; {SP.fr(P[1], nd)})"


def _q(v, nd: int = 1) -> str:
    return f"({SP.fr(v[0], nd)} ; {SP.fr(v[1], nd)}" + (f" ; {SP.fr(v[2], nd)}" if len(v) > 2 and abs(v[2]) > 0.05 else "") + ")"


def nom_point(cas: Dict, res: Dict, c: Dict) -> Dict:
    """(cordon, où) d'un point critique, d'après le nom que le moteur lui donne (« haut, gauche, bout libre ») ; un point
    d'arc (« θ = 0,0° ») se dit par son axe global (« +X ») quand il y tombe."""
    nom = c.get("nom") or c.get("cordon", "")
    cordon = c.get("chaine") or c.get("cordon", "")
    ou = "bout libre" if c.get("bout_libre") else (c.get("position") or "")
    if ou.startswith("θ = "):
        try:
            ang = float(ou[4:].rstrip("°").replace(",", "."))
            ou = SP._axe_global(cas, res, ang)
        except ValueError:
            pass
    del nom
    return {"cordon": cordon, "ou": ou}


EX_AEQUO = " · ex æquo : "


def texte_point(cas: Dict, res: Dict) -> str:
    """Le point gouvernant et ses ex æquo, composés : « haut et bas · bouts libres (270 ; ±100) », « pourtour · ±X »,
    « uniforme »…"""
    crit = res.get("critiques") or []
    if not crit:
        return ""
    if len(crit) > 4:
        return f"{crit[0].get('chaine') or crit[0]['cordon']} : uniforme"
    ns = [nom_point(cas, res, c) for c in crit]
    if len(crit) == 2:
        p0, p1 = crit[0]["point"], crit[1]["point"]
        n0, n1 = ns
        if n0["ou"] == n1["ou"] and abs(p0[0] - p1[0]) < 0.05 and abs(p0[1] + p1[1]) < 0.05:
            cordons = n0["cordon"] if n0["cordon"] == n1["cordon"] else f"{n0['cordon']} et {n1['cordon']}"
            ou = "bouts libres" if n0["ou"] == "bout libre" else n0["ou"]
            return f"{cordons} · {ou} ({SP.fr(p0[0], 0)} ; ±{SP.fr(abs(p0[1]), 0)})"
        if len(n0["ou"]) == 2 and len(n1["ou"]) == 2 and n0["ou"][1] == n1["ou"][1] and n0["ou"][0] != n1["ou"][0]:
            # (deux points opposés sur un axe global : un seul cordon, ou un arc et son opposé — 07/12/2026)
            if n0["cordon"] == n1["cordon"]:
                return f"{n0['cordon']} · ±{n0['ou'][1]}"
            a, b = sorted((n0["cordon"], n1["cordon"]), key=len)
            return f"{a} et {'son opposé' if b == a + ' opposé' else b} · ±{n0['ou'][1]}"
    t = f"{ns[0]['cordon']}, {ns[0]['ou']} {_pt(crit[0]['point'])}"
    for n, c in zip(ns[1:], crit[1:]):
        t += f"{EX_AEQUO}{n['cordon']}, {n['ou']} {_pt(c['point'])}"
    return t


def _point_html(point: str) -> str:
    """Le point critique de la tête de la carte ; ses ex æquo à part (``.sdr-ex``) : repliée au téléphone, la carte montre le premier (72 px
    de haut — trois ex æquo poussaient la pastille du taux hors du bord), ouverte, tous."""
    premier, *autres = point.split(EX_AEQUO)
    return C.esc(premier) + "".join(f'<span class="sdr-ex">{EX_AEQUO}{C.esc(a)}</span>' for a in autres)


def ligne_g(cas: Dict, res: Dict) -> str:
    """« G (365,68 ; 0,00) · Mz,G +11,885 kN·m · bras 365,68 » ; un tube posé : « … · hauteur 1 000 » ; une composante
    nulle ne s'écrit pas."""
    pr = res.get("proprietes")
    t = res.get("torseur")
    if not pr or not t:
        return ""
    ax = res.get("noms_axes") or ["x", "y", "z"]
    mg = [f'<b class="sdr-mg">M<sub>{ax[i].lower()},G</sub> {SP.frs(v / 1e6, 3)}</b> kN·m' for i, v in enumerate(t["M_G"]) if abs(v) > 1.0]
    s = SP.sorte(cas)
    fin = ""
    if not t.get("en_G"):
        if s in ("tube", "profil"):
            fin = f" · hauteur <b>{SP.nb(cas['params'].get('zR', 0))}</b>"
        else:
            lc = res.get("ligne_charge")
            if lc and abs(lc.get("bras") or 0) > 0.5:
                fin = f" · bras <b>{SP.fr(abs(lc['bras']), 2)}</b>"
    return f'<p class="sdr-g">G <b>{_pt((pr["xG"], pr["yG"]), 2)}</b>' + (" · " + " · ".join(mg) if mg else "") + fin + "</p>"


def statut_carte(cas: Dict, res: Optional[Dict]) -> str:
    if SP.sorte(cas) == "neuf" or res is None:
        return "neuf"
    if SP.charge_absente(cas) and res.get("statut") not in ("impossible", "a_corriger"):
        return "sans_charge"
    return res.get("statut") or "impossible"


def carte(etat: Dict, cas: Dict, res: Optional[Dict], fragments: Optional[Dict] = None, niveau: str = "") -> str:
    """La carte (voir l'en-tête). ``fragments`` : les morceaux que le module compose avec l'écran d'avant (les tableaux des
    cordons et des points, les lignes de formules du point gouvernant, les messages et leur gravité) ; ``niveau`` : la
    couleur du verdict de l'établi (``soudures.niveau_cas``)."""
    f = fragments or {}
    st = statut_carte(cas, res)
    if st == "neuf":
        return ('<div class="pbody"><article class="sdr-carte" data-statut="sans_charge"><button type="button" class="sdr-poignee" '
                'data-sd-carte="basculer" aria-label="Ouvrir le détail"></button><div class="sdr-tete"><span class="sdr-taux" data-bande="n">—</span>'
                '<span class="sdr-statut">Pièce à choisir</span><span class="sdr-point">toucher une tuile</span></div></article></div>')
    calcule = st in ("conforme", "non_conforme", "a_verifier") and res.get("taux_texte")
    txt = res["taux_texte"] if calcule else ("×" if st == "impossible" else "—")
    # (au-delà de 999 %, la pastille écrit « > 999 % » : la valeur exacte au survol, celle de la brique commune)
    survol = C._taux_txt(C.pct(res["taux_max"]))[1] if calcule and res.get("taux_max") is not None else ""
    ecrire = f.get("ecrire") or C.esc               # (le texte d'un contrôle du moteur, écrit en français, ses indices)
    dp = res.get("deux_plats") or {}
    par = ""
    if calcule and dp and not dp.get("refus"):
        par = " · par plat" if dp.get("mode") == "symetrie" else f" · {dp.get('gouverne')} gouverne"
    methode = SP.METHODES[SP.methode_cle(cas)][0].format(k=SP.nb((cas.get("methode") or {}).get("k", 100)))
    portee = "les cordons et la section soudée" if res.get("pleine") else "les cordons"
    if calcule:
        point = texte_point(cas, res)
    elif st == "sans_charge":
        point = "toucher « charge ? » dans la phrase"
    elif st == "a_corriger":
        d = next((x for x in res.get("doublons") or [] if x.get("nature") != "admis"), None)
        point = f"{SP.fr(d['longueur'], 1)} mm en commun" if d and d.get("nature") == "doublon" else ("deux faces ?" if d else "partage ½ refusé")
    else:
        point = ""          # (un calcul impossible : sa raison est dite une fois, dans l'alerte qui suit — pas deux)
    h = (f'<div class="pbody"><article class="sdr-carte" data-statut="{st}" data-niveau="{C.esc(niveau)}">'
         '<button type="button" class="sdr-poignee" data-sd-carte="basculer" aria-label="Ouvrir le détail" aria-expanded="false"></button>'
         f'<div class="sdr-tete"><span class="sdr-taux" data-bande="{_bande(res, st)}"{survol}>{C.esc(txt)}</span>'
         f'<span class="sdr-statut">{STATUTS[st]}{C.esc(par)}</span><span class="sdr-portee">{C.esc(methode)} · {portee}</span>'
         f'<span class="sdr-point">{_point_html(point)}</span></div>')
    if calcule:
        h += ligne_g(cas, res)
        h += f.get("profil", "")             # (un gabarit à profilé : sa ligne ouvre le sélecteur du profilé, ★ le plus léger qui tient)
        res_ = [c for c in res.get("controles") or [] if c["etat"] in (CT.A_VERIFIER_DETAIL, CT.MANQUANT)]
        echecs = [c for c in res.get("controles") or [] if c["etat"] == CT.DEPASSE and c["famille"] != CT.RESISTANCE]
        for c in (echecs + res_)[:2]:
            h += f'<p class="sdr-reserve">{ecrire(c.get("court") or c["texte"])}</p>'
        if len(echecs + res_) > 2:
            h += f'<p class="sdr-reserve">+{len(echecs + res_) - 2}</p>'
        # (07/12/2026) une passe coupée en morceaux non contigus (le moteur le dit, ``libres.c8``) : dit sur la carte, chaque
        # morceau nommé sur le dessin — avant, la phrase n'était que dans le volet replié des contrôles
        for m in res.get("messages") or []:
            if "morceaux non contigus" in m:
                h += f'<p class="sdr-avis" data-sd-morceaux>{C.esc(m[:1].upper() + m[1:])}</p>'
        # (07/12/2026, D8 de la relecture) un cordon libre plus long que 150·a : le moteur demande s'il y a recouvrement
        # (§4.11, ``controles.joint_long``) — la réponse se donne ici, comme « deux faces ? » ; le moteur la lit
        if any(str(c.get("cle", "")).startswith("recouvrement:") and c["etat"] == CT.MANQUANT for c in res.get("controles") or []):
            h += ('<div class="sdr-actions"><button type="button" class="btn" data-agir data-chemin="recouvrement" data-valeur="1">Recouvrement (βLw)</button>'
                  '<button type="button" class="btn" data-agir data-chemin="recouvrement" data-valeur="0">Pas de recouvrement</button></div>')
    if dp and dp.get("mode") == "symetrie" and calcule:
        tot = (dp.get("total") or {}).get("efforts") or {}
        pp = ((dp.get("par_plat") or [{}])[0]).get("efforts") or {}
        h += (f'<p class="sdr-plats">Charge totale <b>{_efforts(tot)}</b> · par plat <b>{_efforts(pp)}</b> (½ : symétrie établie)</p>')
    if st == "a_corriger" and dp.get("refus"):
        h += (f'<p class="sdr-alerte">{C.esc(dp["refus"])}</p><div class="sdr-actions"><button type="button" class="btn primary" data-agir '
              'data-chemin="deux_plats/mode" data-valeur="par_plat">Efforts de chaque plat</button></div>')
    if st == "a_corriger":
        h += _doublons(res)
    if (res.get("origine") or {}).get("version") == 1:
        h += '<p class="sdr-avis">Recalculée selon la version 2</p>'
    if st == "impossible" and f.get("raison"):
        h += f'<p class="sdr-alerte">{f["raison"]}</p>'
    h += volets(cas, res, st, f)
    h += fiches(cas, res, st)
    return h + "</article></div>"


def _puissance(x: float) -> str:
    """Un résidu écrit « 6·10⁻¹⁷ » (zéro : « 0 ») — une écriture, pas un calcul (``commun.puissance``)."""
    return C.puissance(abs(x) if x else 0.0)


def _efforts(e: Dict) -> str:
    fs = [f"{k} {SP.nbs(e.get(k))} kN" for k in ("Vy", "Vx", "N") if float(e.get(k, 0) or 0)]
    ms = [f"{k} {SP.nbs(e.get(k))} kN·m" for k in ("Mz", "Mx", "My") if float(e.get(k, 0) or 0)]
    return C.phrase(" · ".join(fs + ms) or "aucune charge")


def _doublons(res: Dict) -> str:
    """Le verdict interrompu d'un doublon : ce qui se contredit, la portion commune, les actions calculées par le moteur
    (« Garder un », « Fusionner » — grisé avec sa raison —, « Deux faces d'un même plat ? »)."""
    h = ""
    for i, d in enumerate(res.get("doublons") or []):
        if d.get("nature") == "admis":
            continue
        noms = d.get("noms") or ["", ""]
        if d.get("nature") == "doublon":
            h += (f'<p class="sdr-alerte">Deux cordons sur la même face : {SP.fr(d["longueur"], 1)} mm en commun ({C.esc(noms[0])} et {C.esc(noms[1])})</p>'
                  '<div class="sdr-actions">'
                  f'<button type="button" class="btn primary" data-agir data-chemin="doublons/{i}/garder" data-valeur="1">Garder un</button>')
            fu = d.get("fusion") or {}
            if fu.get("possible"):
                h += f'<button type="button" class="btn" data-agir data-chemin="doublons/{i}/fusionner" data-valeur="1">Fusionner</button>'
            else:
                h += f'<button type="button" class="btn" disabled title="{C.esc(fu.get("raison") or "")}">Fusionner</button>'
            h += "</div>"
        else:
            h += (f'<p class="sdr-alerte">Deux faces d\'un même plat ? {C.esc(noms[0])} et {C.esc(noms[1])}, {SP.fr(d["longueur"], 1)} mm au même endroit</p>'
                  '<div class="sdr-actions">'
                  f'<button type="button" class="btn primary" data-agir data-chemin="doublons/{i}/deux_faces" data-valeur="1">Oui, deux faces</button>'
                  f'<button type="button" class="btn" data-agir data-chemin="doublons/{i}/garder" data-valeur="1">Non, corriger</button></div>')
        break
    p = propositions(res)
    return h + (f'<p class="sdr-propos">{C.esc(p)}</p>' if h and p else "")


def propositions(res: Dict, taux: bool = True) -> str:
    """Les propositions CALCULÉES par le moteur pour un verdict interrompu (garder un seul, fusionner, deux faces : leur
    statut et leur taux) — l'écran compose la phrase, le moteur a tout calculé. (L'écran d'avant l'écrivait sous le
    verdict ; la carte la garde sous les actions : on sait avant de toucher ce que chacune donnera.) ``taux`` faux : le
    statut seul (la note A3 sans les taux, qui reprend cette phrase)."""
    morceaux = []
    for d in res.get("doublons") or []:
        if d.get("nature") == "admis":
            continue
        g1 = d.get("garder_un")
        if g1:
            morceaux.append(f"garder {d['noms'][0]} seul : {_statut_taux(g1, taux)}")
        fu = d.get("fusion")
        if fu:
            morceaux.append(f"fusionner : {_statut_taux(fu, taux)}" if fu.get("possible") else f"fusion impossible ({fu.get('raison')})")
        df = d.get("deux_faces")
        if df:
            morceaux.append(f"deux faces d'un même plat : {_statut_taux(df, taux)}")
        break
    return ("Propositions : " + " ; ".join(morceaux) + ".") if morceaux else ""


def _statut_taux(p: Dict, taux: bool = True) -> str:
    return CT.LIBELLES.get(p.get("statut"), "—") + (f" {taux_texte(p['taux'])}" if taux and p.get("taux") is not None else "")


# ------------------------------------------------------------------ les volets (repliés)
def _volet(cle: str, titre: str, corps: str, n: Optional[int] = None) -> str:
    compte = f" <span>{n}</span>" if n is not None else ""
    return (f'<details data-plan-volet="sdr-{cle}" data-pli="{cle}"><summary>{titre}{compte}</summary>'
            f'<div class="sdr-volet-c">{corps}</div></details>')


def volets(cas: Dict, res: Dict, st: str, f: Dict) -> str:
    out = []
    calcule = st in ("conforme", "non_conforme", "a_verifier") and res.get("taux_texte")
    if calcule:
        out.append(_volet("pourquoi", f"Pourquoi {C.esc(res['taux_texte'])}", pourquoi(cas, res, f)))
        if f.get("lectures"):
            out.append(_volet("lectures", "Les quatre lectures", f["lectures"]))
        if f.get("cordons"):
            out.append(_volet("cordons", "Cordons", f["cordons"], len(res.get("chaines") or [])))
        if f.get("points"):
            out.append(_volet("points", "Points", f["points"], len(res.get("points") or [])))
    elif st == "sans_charge" and f.get("cordons"):
        out.append(_volet("cordons", "Cordons", f["cordons"], len(res.get("chaines") or [])))
    ctl = res.get("controles") or []
    corps = ""
    for fam, titre in FAMILLES:
        lignes = [c for c in ctl if c["famille"] == fam]
        if lignes:
            corps += f'<div class="sdr-fam">{titre}</div>' + "".join(
                f'<div class="sdr-l" data-etat="{C.esc(c["etat"])}"><b>{ETATS_SYMBOLES.get(c["etat"], "")}</b><div>{(f.get("ecrire") or C.esc)(c["texte"])}'
                + (f' · <small>{C.esc(c["ref"])}</small>' if c.get("ref") else "") + "</div></div>" for c in lignes)
    corps += f.get("messages", "")
    if res.get("portee") and st != "impossible":
        corps += f'<p class="sdr-portee-p">{C.esc(res["portee"])}</p>'
    if corps:
        out.append(_volet("controles", "Contrôles", corps, len(ctl)))
    out.append(_volet("referentiel", "Référentiel", referentiel(cas, res) + f.get("hypotheses", "")))
    return f'<div class="sdr-volets">{"".join(out)}</div>'


def pourquoi(cas: Dict, res: Dict, f: Dict) -> str:
    """« Pourquoi 19,8 % » : les gorges, G, les inerties, le transport, au point (q direct + q moment = q), la gorge, le
    critère, les bilans — les nombres du moteur ; puis, replié, le détail du calcul écrit comme à la main."""
    pr, t = res.get("proprietes") or {}, res.get("torseur") or {}
    ax = res.get("noms_axes") or ["x", "y", "z"]
    h = ""
    passes = res.get("passes") or []
    leffs = [p["l_eff"] for p in passes if p.get("l_eff")] or [c["l_eff"] for c in res.get("chaines") or []]
    somme = sum(leffs)
    h += _ligne("Gorges", f"L<sub>eff</sub> {' + '.join(SP.relu(x, 0) for x in leffs)}{f' = {SP.relu(somme, 0)}' if len(leffs) > 1 else ''} mm · "
                          f"A {SP.fr(pr.get('A_w', 0), 0)} mm²")
    h += _ligne("G", f"{_pt((pr.get('xG', 0), pr.get('yG', 0)), 2)} mm")
    h += _ligne("Inerties", f"I<sub>{ax[0]}</sub> {SP.fr(pr.get('Ix', 0) / 1e4, 2)} · I<sub>{ax[1]}</sub> {SP.fr(pr.get('Iy', 0) / 1e4, 2)} · "
                            f"I<sub>{ax[0]}{ax[1]}</sub> {SP.fr(pr.get('Ixy', 0) / 1e4, 2)} · J {SP.fr(pr.get('J', 0) / 1e4, 2)} cm⁴")
    if t:
        prem = True
        for i in range(3):
            mg, mr = t["M_G"][i], t["M_R"][i]
            if abs(mg) <= 1.0 and abs(mr) <= 1.0:
                continue
            n = ax[i].lower()
            corps = (f"M<sub>{n},G</sub> saisi en G = <b>{SP.frs(mg / 1e6, 3)} kN·m</b>" if t.get("en_G") else
                     f"M<sub>{n},G</sub> = M<sub>{n},R</sub> + ((R − G) × F)<sub>{n}</sub> = {somme_transport(t, i)} "
                     f"= <b>{SP.frs(mg / 1e6, 3)} kN·m</b>")
            h += _ligne("Transport" if prem else "", corps, "transport" if prem else "")
            prem = False
    crit = (res.get("critiques") or [None])[0]
    if crit:
        # (07/12/2026) le détail à deux décimales, comme la recette et la note : q (−293,41 ; −354,61), |q| 460,26 — la
        # bulle d'un point, elle, garde une décimale (spécification § 5.3)
        h += _ligne("Au point", f"{_pt(crit['point'], 1)} : q direct {_q(crit['q_direct'], 2)} + q moment {_q(crit['q_moment'], 2)} = "
                                f"<b>q {_q(crit['q'], 2)} N/mm</b> · |q| {SP.fr(crit['q_n'], 2)}")
        jl = crit.get("joint_long")
        if jl:
            # (24/12/2026, SOUD-16) un recouvrement long (§4.11) : la gorge porte |q|/βLw, avec SA gorge a — sans cette ligne, σ⊥ ne
            # se refaisait pas depuis q
            h += _ligne("β<sub>Lw</sub>", f"1,2 − 0,2·L<sub>j</sub>/(150·a) = 1,2 − 0,2 × {SP.relu(jl['L_j'], 0)}/(150 × {SP.nb(jl['a'])}) = "
                                          f"<b>{SP.fr(crit['beta_Lw'], 3)}</b> · |q|/β<sub>Lw</sub> = {SP.fr(crit['f'], 2)} N/mm")
        h += _ligne("Gorge", f"σ<sub>⊥</sub> {SP.frs(crit['sigma_perp'], 2)} · τ<sub>⊥</sub> {SP.frs(crit['tau_perp'], 2)} · "
                             f"τ<sub>∥</sub> {SP.frs(crit['tau_par'], 2)} N/mm²")
    if f.get("critere"):
        h += _ligne("Critère", f["critere"])
    b = res.get("bilans")
    if b:
        h += _ligne("Bilans", f"∫q ds = F et ∫(P − G) × q ds = M<sub>G</sub> · résidus {_puissance(b['force'])} · {_puissance(b['moment'])}")
    if t and any(abs(v) > 1.0 for v in t.get("M_G") or []):
        # (07/12/2026, cahier § 3) la règle de la main droite, repliée : le sens d'un moment se lit sans calcul
        h += (f'<details class="sdr-detail" data-sd-pli="main_droite"><summary>sens d\'un moment : la main droite</summary>'
              f'<p class="sdr-note">{main_droite(res)}</p></details>')
    if f.get("detail") and SP.sorte(cas) in ("gabarit", "libre"):
        # (07/12/2026, relecture) un préréglage (plat, tube, profilé) n'a plus ce repli : il redisait les lignes du dessus,
        # autrement arrondies (365,7 contre 365,68) et avec l'ancien vocabulaire (|f|) — la note PDF écrit le calcul à la
        # main. Un gabarit (C1 … C7) et des cordons libres le gardent : ce sont les formules substituées de l'écran
        # Streamlit, que la parité vérifie (tests/test_api_web_soudures.py, B et D)
        h += f'<details class="sdr-detail" data-sd-pli="detail"><summary>le calcul écrit comme à la main</summary>{f["detail"]}</details>'
    return h


def main_droite(res: Dict) -> str:
    """La règle de la main droite, dite avec les axes du cas (``noms_axes`` du moteur) : une phrase, pas de cours."""
    ax = res.get("noms_axes") or ["x", "y", "z"]
    return (f"Pouce selon +{ax[2]} (vers vous) : les doigts repliés tournent dans le sens d'un M<sub>{ax[2].lower()}</sub> positif, "
            f"antihoraire vu depuis +{ax[2]}. Même règle pour M<sub>{ax[0].lower()}</sub> (pouce selon +{ax[0]}) et M<sub>{ax[1].lower()}</sub> "
            f"(pouce selon +{ax[1]}). Vu depuis −{ax[2]}, le sens apparent s'inverse, pas le signe.")


def somme_transport(t: Dict, i: int) -> str:
    """« 0 + (−365,68 mm) × (−32,5 kN) », « 0 − (150,00 mm) × (−60 kN) » : M_R et le produit (R − G) × F de la composante
    ``i``, écrits comme on les additionne à la main. (07/12/2026 : avant, « 0 + − (150,00 mm) × … » quand le produit
    commençait par un signe moins.)"""
    p = _produit(t, i)
    return f"{_m_r(t['M_R'][i])} − {p[2:]}" if p.startswith("− ") else f"{_m_r(t['M_R'][i])} + {p}"


def _m_r(mr: float) -> str:
    """Le moment saisi en R (N·mm), écrit en kN·m ; nul : « 0 »."""
    return "0" if abs(mr) < 0.5 else SP.frs(mr / 1e6, 3)


def _produit(t: Dict, i: int) -> str:
    """La composante ``i`` de (R − G) × F écrite avec les nombres du moteur (``R_moins_G`` en mm, ``F`` en kN) : « (−365,68 mm)
    × (−32,5 kN) » — l'effort comme le cadre Efforts l'écrit (``soudures_phrase.effort`` : « −60 kN » et « (−60,00 kN) » se
    lisaient sur le même écran) ; la valeur est celle du moteur (``transport``), composée à côté. (07/12/2026 : avant,
    « 0,000 + +11,885 » ne disait pas d'où venait le moment.)"""
    r, F = t["R_moins_G"], t["F"]
    j, k = (i + 1) % 3, (i + 2) % 3
    termes = []
    for a, b, signe in ((j, k, 1), (k, j, -1)):
        if abs(r[a]) > 0.005 and abs(F[b]) > 0.5:
            termes.append((signe, f"({SP.fr(r[a], 2)} mm) × ({SP.effort(F[b] / 1e3)} kN)"))
    if not termes:
        return SP.frs(t["transport"][i] / 1e6, 3)
    out = ("" if termes[0][0] > 0 else "− ") + termes[0][1]
    for s_, x in termes[1:]:
        out += (" + " if s_ > 0 else " − ") + x
    return out


def referentiel(cas: Dict, res: Dict) -> str:
    rf = res.get("referentiel") or {}
    h = ""
    if rf:
        h += _ligne("Norme", C.phrase(f"{rf.get('texte_edition', '')} · {rf.get('texte_annexe', '')}"))
        if rf.get("applicabilite"):
            h += _ligne("", C.phrase(rf["applicabilite"]))
        pc = rf.get("pieces") or {}
        for k, n in (("B", "pièce soudée"), ("A", "support")):
            p = pc.get(k) or {}
            if p:
                h += _ligne(n, C.symb_math(f"{p.get('nuance', '')}" + (f" · t {SP.nb(p['t'])} mm" if p.get("t") else "") + f" · f_u {SP.nb(p.get('fu'))} N/mm²"))
        h += _ligne("Cordon", f"f<sub>u</sub> {SP.nb(rf.get('fu'))} N/mm² · β<sub>w</sub> {SP.nb(rf.get('bw'), 2)} · γ<sub>M2</sub> {SP.nb(rf.get('gamma_M2'), 3)}")
        for a in rf.get("a_confirmer") or []:
            h += _ligne("à confirmer", C.phrase(a))
    o = res.get("origine") or cas.get("origine")
    if o and o.get("version") == 1:
        h += _ligne("Note d'avant", C.esc("recalculée selon la version 2 ; conventions de la version 1 : " + " ; ".join(str(x) for x in o.get("conventions") or [])))
    return h or '<p class="sdr-note">—</p>'


# ------------------------------------------------------------------ le contenu des bulles
def fiches(cas: Dict, res: Dict, st: str) -> str:
    """Les bulles du dessin : un <template data-sd-fiche> par cordon (ou arc), par point critique, par station, et G."""
    out = []
    s = SP.sorte(cas)
    calcule = st in ("conforme", "non_conforme", "a_verifier")

    def bd(t: Optional[float]) -> str:
        # (07/12/2026) la pastille d'une fiche suit la carte : un verdict « à vérifier » n'a jamais de pastille verte
        # (spécification § 12) — avant, l'arc d'un secteur unique s'écrivait en vert sous une carte « À vérifier »
        b = bande(t)
        return "n" if st == "a_verifier" and b in ("p", "f") else b
    for el in res.get("elements") or []:
        if not el.get("actif") or el.get("l_depose") is None:
            continue
        arc = el.get("type") == "arc"
        ident = el.get("id") or el.get("nom") or str(el["index"])
        t = el.get("taux")
        tt = (f'<span class="sdr-taux" data-bande="{bd(t)}">{C.esc(taux_texte(t))}</span>'
              if calcule and t is not None else "")
        titre = (el["nom"][:1].upper() + el["nom"][1:]) if arc else f"Cordon {el.get('ensemble') or SP.NOMS_BORDS.get(ident, el['nom'])}"
        kv = ""
        if arc:
            bal = abs(float(el.get("balayage") or 0))
            ctr = _centre_arc(cas, el)
            kv += f"<span>Position</span><b>centré à {SP.nb(ctr, 1)}° ({SP._axe_global(cas, res, ctr)})</b>" if ctr is not None else ""
            kv += (f"<span>Déposé</span><b>{SP.fr(el['l_depose'], 1)} mm (corde {SP.fr(el.get('corde') or 0, 1)} · {SP.fr(bal, 1)}°)</b>")
            if el.get("l_eff") is not None:
                kv += f"<span>Efficace</span><b>{SP.fr(el['l_eff'], 1)} mm</b>"
        else:
            kv += f"<span>Déposé</span><b>{SP.fr(el['l_depose'], 0)} mm</b>"
            if el.get("l_eff") is not None:
                kv += f"<span>Efficace</span><b>{SP.fr(el['l_eff'], 0)} mm</b>"
        # (24/12/2026) la grandeur de SA soudure : la gorge a, la pénétration p, l'épaisseur t d'une pleine pénétration
        g = {"partielle": ("Pénétration", "p"), "bout": ("Pénétration", "p"), "pleine": ("Pleine pénétration", "t"),
             "bout_pleine": ("Pleine pénétration", "t")}.get(el.get("soudure"), ("Gorge", "a"))
        kv += f"<span>{g[0]}</span><b>{g[1]} {SP.nb(el.get('a'))}</b>"
        if calcule and el.get("q_max") is not None:
            kv += f"<span>|q| max</span><b>{SP.fr(el['q_max'], 0)} N/mm</b>"
        if calcule and el.get("F_integre"):
            kv += f"<span>∫q ds</span><b>{_q([v / 1e3 for v in el['F_integre']])} kN</b>"
        if calcule and el.get("M_G_integre"):
            # (07/12/2026, cahier § 3) le moment de ce cordon rapporté à G, celui que le moteur intègre (∫(P − G) × q ds) ;
            # ses composantes non nulles, nommées par les axes du cas — leur somme sur les cordons est M_G
            ax = res.get("noms_axes") or ["x", "y", "z"]
            mg = " · ".join(f"M<sub>{ax[i].lower()}</sub> {SP.frs(v / 1e6, 3)}" for i, v in enumerate(el["M_G_integre"]) if abs(v) >= 0.5)
            kv += f"<span>M en G</span><b>{mg or '0'} kN·m</b>"
        act = ""
        if s == "plat":
            act += f'<button type="button" class="btn" data-agir data-chemin="bords/{C.esc(ident)}/actif" data-valeur="0">Décocher</button>'
        act += '<button type="button" class="btn" data-sd-ouvrir="gorge" data-sd-champ="a">Gorge…</button>'
        if arc and s == "tube":
            i = _indice_arc(cas, el)
            if i is not None:
                act += (f'<button type="button" class="btn" data-sd-ouvrir="forme" data-sd-champ="L{i}">Longueur…</button>'
                        f'<button type="button" class="btn" data-agir data-chemin="arcs/{i}/retirer" data-valeur="1">Retirer</button>')
        cle = f"{'arc' if arc else 'cordon'}:{ident}"
        out.append(f'<template data-sd-fiche="{C.esc(cle)}"><div class="sdr-fiche-t">{C.esc(titre)}{tt}</div><div class="sdr-kv">{kv}</div>'
                   f'<div class="sdr-fiche-a">{act}</div></template>')
    if calcule:
        sg = -1.0 if ((cas.get("ecran") or {}).get("vue") or {}).get("piece") == "plat" else 1.0
        for i, c in enumerate(res.get("critiques") or []):
            # (07/12/2026, relecture) le point se nomme comme le moteur le nomme (« haut, gauche, bout libre ») — la note PDF
            # et le résumé de la note disent la même chose ; un point d'arc sur un axe global ajoute cet axe (« · +X »)
            n = nom_point(cas, res, c)
            nom = c.get("nom") or f"{n['cordon']}, {n['ou']}"
            if n["ou"][:1] in "+±" + SP.MOINS and n["ou"] not in nom:
                nom += f" · {n['ou']}"
            out.append(_fiche_point(f"point:{i}", f"{nom} {_pt(c['point'], 1)}", c["taux"]["choisie"], c, sg, bd(c["taux"]["choisie"])))
        for k, s_ in enumerate(res.get("stations") or []):
            out.append(_fiche_point(f"station:{k}", f"{s_.get('chaine') or s_['cordon']} {_pt(s_['point'], 1)}", None, s_, sg))
        pr, t = res.get("proprietes") or {}, res.get("torseur") or {}
        if pr and t:
            ax = res.get("noms_axes") or ["x", "y", "z"]
            kv = "<span>M<sub>G</sub></span><b>M<sub>R</sub> + (R − G) × F</b>"
            if not t.get("en_G"):
                kv += f"<span>R − G</span><b>{_pt(t['R_moins_G'], 2)} mm</b>"
            kv += "".join(f"<span>M<sub>{ax[i].lower()},G</sub></span><b>{SP.frs(v / 1e6, 3)} kN·m</b>" for i, v in enumerate(t["M_G"]) if abs(v) > 1.0)
            out.append(f'<template data-sd-fiche="g"><div class="sdr-fiche-t">G {_pt((pr["xG"], pr["yG"]), 2)}</div><div class="sdr-kv">{kv}</div></template>')
    return f'<div class="sdr-fiches" hidden>{"".join(out)}</div>'


def _fiche_point(cle: str, titre: str, taux: Optional[float], p: Dict, sg: float, couleur: str = "") -> str:
    q = lambda v: [sg * x for x in v]  # noqa: E731 — la pièce désignée : l'action ou la réaction (Σ q = ±F)
    tt = (f'<span class="sdr-taux" data-bande="{couleur or bande(taux)}">{C.esc(taux_texte(taux))}</span>'
          if taux is not None else "")
    kv = (f"<span>q direct</span><b>{_q(q(p['q_direct']))}</b><span>+ q moment</span><b>{_q(q(p['q_moment']))}</b>"
          f"<span>= q</span><b>{_q(q(p['q']))} N/mm</b><span>|q|</span><b>{SP.fr(p.get('q_n', 0), 1)}</b>")
    if p.get("sigma_perp") is not None:
        if p.get("joint_long"):                             # (un recouvrement long, §4.11 : la gorge porte |q|/βLw)
            kv += f"<span>|q|/β<sub>Lw</sub></span><b>{SP.fr(p['f'], 1)} (β<sub>Lw</sub> {SP.fr(p['beta_Lw'], 3)})</b>"
        kv += (f"<span>gorge</span><b>σ<sub>⊥</sub> {SP.frs(p['sigma_perp'], 1)} · τ<sub>⊥</sub> {SP.frs(p['tau_perp'], 1)} · "
               f"τ<sub>∥</sub> {SP.frs(p['tau_par'], 1)} N/mm²</b>")
    return f'<template data-sd-fiche="{C.esc(cle)}"><div class="sdr-fiche-t">{C.esc(titre)}{tt}</div><div class="sdr-kv">{kv}</div></template>'


def _centre_arc(cas: Dict, el: Dict) -> Optional[float]:
    for x in SP.elements(cas):
        if (x.get("id") or x.get("nom")) == (el.get("id") or el.get("nom")) and x.get("type") == "arc":
            try:
                from acier.soudures import libres as LB
                b = LB.balayage_element(x)
                return (((float(x["ang1"]) + b / 2) % 360) + 360) % 360
            except (KeyError, ValueError, TypeError):
                return None
    return None


def _indice_arc(cas: Dict, el: Dict) -> Optional[int]:
    """L'indice, dans les arcs SAISIS du préréglage, de l'arc ``el`` (« arc 2 » et « arc 2 opposé » : l'arc 1)."""
    nom = str(el.get("id") or el.get("nom") or "")
    if not nom.startswith("arc "):
        return None
    try:
        return int(nom.split()[1]) - 1
    except (IndexError, ValueError):
        return None

