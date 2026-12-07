# -*- coding: utf-8 -*-
"""LES LIGNES de la note PDF des soudures, écrites « à la main » (spécification de l'écran § 17 ; cahier § 5) : ce que
chaque bloc de la page d'un cas et de ses annexes ÉCRIT, en texte, depuis le cas et son résultat (``etat.verifier``). La
mise en page est l'affaire de ``note.py`` ; il n'y a rien à calculer ici (R3) : chaque nombre est celui du moteur, une
formule s'écrit avec ses nombres substitués, puis le résultat du moteur et son unité.

Les mots et les écritures sont ceux de l'écran, repris tels quels (R2) : la PHRASE titre la note
(``api_web/soudures_phrase.texte``) ; le point gouvernant et TOUS ses ex æquo, le transport, les propositions d'un verdict
interrompu, les efforts écrits sont ceux de la carte (``api_web/soudures_carte``) ; le taux est ``affichage.taux_texte``
(une décimale, deux si l'arrondi cachait le passage de 100 %) ; un nombre a la virgule, l'espace fine des milliers et le
vrai signe moins « − ».

Blocs de la page : bandeau (titre, statut, taux, référentiel figé) ; 2 cordons ; 3 le groupe ; 4 le transport en G ; 5 au
point critique ; 6 la projection sur la gorge ; 7 la vérification ; la conclusion. Annexes : A1 tous les points ; A2 la
méthode, les clauses, l'édition, l'ANB, les sources ; A3 les quatre lectures ; A4 les autres cas de la note.
"""
import html
import re
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from . import controles as CT
from . import criteres as K
from . import etat as ET
from . import formules as FO
from . import methode as ME
from .affichage import taux_texte


def site():
    """Les compositions de l'ÉCRAN que la note reprend (R2) : ``soudures_phrase`` (la phrase, les nombres écrits) et
    ``soudures_carte`` (le point et ses ex æquo, le transport, les propositions). Importées à l'appel : le moteur des
    soudures se charge sans le site ; la note, elle, est un peintre du site comme l'écran."""
    from api_web import soudures_carte as CA
    from api_web import soudures_phrase as SP
    return SP, CA


class Ligne(NamedTuple):
    """Une ligne d'un bloc : ``sorte`` « f » une formule (repliée sur ses « = »), « r » un résultat mis en avant,
    « t » un texte, « n » une note grise."""
    texte: str
    sorte: str = "f"


# le statut du moteur (``controles``) dans la pastille et la conclusion ; sa couleur dans la palette du kit
STATUTS = {CT.CONFORME: ("CONFORME", "ok"), CT.NON_CONFORME: ("NON CONFORME", "ko"), CT.A_VERIFIER: ("À VÉRIFIER", "att"),
           CT.A_CORRIGER: ("À CORRIGER", "att"), CT.IMPOSSIBLE: ("CALCUL IMPOSSIBLE", "mut")}
SANS_CHARGE = ("CHARGE À POSER", "mut")
PIECE_A_CHOISIR = ("PIÈCE À CHOISIR", "mut")
LECTURES = (("directionnelle", "EC3 directionnelle"), ("simplifiee", "EC3 simplifiée"), ("bureau", "Bureau k {k} (service)"),
            ("bureau_equiv", "fvw,d/γF (indicatif)"))


def _sans_html(t: str) -> str:
    return html.unescape(t).replace("<b>", "").replace("</b>", "")


def vecteur(v: Sequence[float], nd: int = 2, z: Optional[bool] = None) -> str:
    """« (−293,41 ; −354,61) » ; la troisième composante quand elle compte (``z`` : forcée, ou non nulle à l'arrondi)."""
    SP, _ = site()
    trois = (abs(v[2]) >= 0.5 * 10 ** -nd) if z is None else z
    return "(" + " ; ".join(SP.fr(x, nd) for x in (v[:3] if trois else v[:2])) + ")"


def _z(*vs: Sequence[float]) -> bool:
    return any(len(v) > 2 and abs(v[2]) >= 0.005 for v in vs)


def calcule(res: Dict) -> bool:
    return res.get("statut") in (CT.CONFORME, CT.NON_CONFORME, CT.A_VERIFIER) and res.get("gouvernant") is not None


# ------------------------------------------------------------------ le bandeau
def titre(cas: Dict, res: Dict) -> str:
    """Le titre de la feuille : « S1 — <la phrase> » — la phrase de l'écran, composée à un seul endroit (R2). Un cas qui
    porte le nom par défaut de son gabarit (« C3 · Console fléchie », une note de l'écran Streamlit) : la phrase seule,
    qui le dit déjà (« Console fléchie C3 · … »)."""
    from . import configurations as CF
    SP, _ = site()
    nom = str(cas.get("nom") or "")
    phrase = SP.texte(cas, res, nom)
    cfg = cas.get("config")
    if not nom or (cfg in CF.CONFIGS and nom == f"{cfg} · {CF.CONFIGS[cfg]['libelle']}"):
        return phrase
    return f"{nom} — {phrase}"


def charge_posee(cas: Dict) -> bool:
    """Une charge est posée (une charge nulle aussi) ; « charge ? » de l'écran : pas encore — aucun taux n'est écrit."""
    SP, _ = site()
    return SP.sorte(cas) != "neuf" and not SP.charge_absente(cas)


def statut(cas: Dict, res: Dict) -> Tuple[str, Optional[str], str]:
    """(le mot du statut, le taux écrit ou None, sa couleur) : la pastille ET la conclusion — un seul ``statut``."""
    SP, _ = site()
    if SP.sorte(cas) == "neuf":
        return PIECE_A_CHOISIR[0], None, PIECE_A_CHOISIR[1]
    if SP.charge_absente(cas) and res.get("statut") not in (CT.IMPOSSIBLE, CT.A_CORRIGER):
        return SANS_CHARGE[0], None, SANS_CHARGE[1]
    mot, coul = STATUTS.get(res.get("statut"), ("CALCUL IMPOSSIBLE", "mut"))
    return mot, (res.get("taux_texte") if calcule(res) else None), coul


def _efforts_kn(e: Dict) -> str:
    _, CA = site()
    return _sans_html(CA._efforts(e))


def actions(cas: Dict, res: Dict) -> str:
    """D'où viennent les efforts (cahier § 5, « les exports indiquent si les actions sont données pour le groupe entier ou
    un seul plat ») : « actions de calcul du groupe entier », « ½ par plat (symétrie établie) · charge totale … · par
    plat … », « actions de chaque plat » ; en méthode du bureau, des efforts de SERVICE."""
    m = res.get("methode")
    nature = "efforts de service" if (m is not None and m.mode == K.ELS) else "actions de calcul"
    dp = res.get("deux_plats") or {}
    if dp.get("mode") == "symetrie" and not dp.get("refus"):
        tot = (dp.get("total") or {}).get("efforts") or {}
        pp = ((dp.get("par_plat") or [{}])[0]).get("efforts") or {}
        return f"½ par plat (symétrie établie) · charge totale {_efforts_kn(tot)} · par plat {_efforts_kn(pp)}"
    if dp.get("mode") == "par_plat":
        return f"{nature} de chaque plat"
    if dp.get("mode") == "symetrie":
        return f"{nature} du groupe entier · partage ½ refusé"
    return f"{nature} du groupe entier"


def referentiel(cas: Dict, res: Dict) -> str:
    """Le référentiel FIGÉ de la note : édition, annexe, fu, βw, γM2 — puis d'où viennent les efforts (``actions``)."""
    SP, _ = site()
    rf = res.get("referentiel") or {}
    m = res.get("methode")
    gm2 = rf.get("gamma_M2", m.gamma_M2 if m is not None else None)
    morceaux = []
    if rf.get("texte_edition"):
        morceaux.append(rf["texte_edition"] + (f", {rf['annexe']}" if rf.get("annexe") else ""))
    if rf.get("fu"):
        morceaux.append(f"fu {SP.nb(rf['fu'])} MPa · βw {SP.fr(rf.get('bw', 0), 2)} · γM2 {SP.fr(gm2, 2)}")
    morceaux.append(actions(cas, res))
    return " · ".join(morceaux)


# ------------------------------------------------------------------ 2 · les cordons
def cordons(cas: Dict, res: Dict) -> Tuple[List[Tuple], Optional[Tuple]]:
    """Le tableau des cordons tels que l'utilisateur les nomme : (cordon, L déposée, Leff, a, passe, taux ou None, mot) et la
    ligne Σ. Les cordons libres (un préréglage, « Personnaliser ») : un par élément soudé, sa passe ; un gabarit : ses
    soudures. Un verdict INTERROMPU n'a pas de taux : ses cordons saisis, et « doublon » sur ceux qui se recouvrent (avant,
    la note écrivait « aucun cordon utile »)."""
    SP, _ = site()
    rows: List[Tuple] = []
    sans_taux = not charge_posee(cas)              # (« charge ? » : la géométrie, aucun taux)
    passes = res.get("passes") or []
    num = {}
    for k, p in enumerate(passes):
        for i in p.get("elements") or []:
            num[i] = k + 1
    doubles = {i for d in res.get("doublons") or [] if d.get("nature") != "admis" for i in (d.get("elements") or [])}
    els = res.get("elements")
    if els:
        for el in els:
            if not el.get("actif", True) or not el.get("cordons"):
                continue
            rows.append((el.get("nom") or f"cordon {el['index'] + 1}", el.get("l_depose"), el.get("l_eff"), el.get("a"),
                         num.get(el["index"]), None if sans_taux else el.get("taux"), "doublon" if el["index"] in doubles else ""))
    elif res.get("chaines"):
        for ch in res["chaines"]:
            rows.append((ch["nom"], ch.get("l"), ch.get("l_eff"), ch.get("a"), None, None if sans_taux else ch.get("taux"), ""))
    else:
        vus: Dict[str, List] = {}
        for r in res.get("cordons_saisis") or []:
            if r.get("ligne_bande") and r.get("ligne_bande") != "face":
                continue
            nom = r.get("chaine") or r["nom"]
            el_i = r.get("element", -1)
            if nom not in vus:
                vus[nom] = [nom, 0.0, 0.0, r.get("a"), num.get(el_i), None, "doublon" if el_i in doubles else ""]
            vus[nom][1] += float(r.get("l") or 0.0)
            vus[nom][2] += float(r.get("l_eff") or 0.0)
        rows = [tuple(v) for v in vus.values()]
    if not rows:
        return [], None
    tot = ("Σ", sum(float(r[1] or 0.0) for r in rows), sum(float(r[2] or 0.0) for r in rows), None, None, None, "")
    return rows, tot


# ------------------------------------------------------------------ 3 · le groupe
def _ax(res: Dict) -> List[str]:
    return list(res.get("noms_axes") or ["x", "y", "z"])


def groupe(cas: Dict, res: Dict) -> List[Ligne]:
    """A, G, les inerties aux axes par G, J — la somme des gorges substituée quand elle redonne l'aire du moteur."""
    SP, _ = site()
    pr = res.get("proprietes") or {}
    if not pr:
        return []
    ax = _ax(res)
    out = []
    chs = [c for c in res.get("chaines") or [] if c.get("l_eff")]
    somme = sum(float(c["a"]) * float(c["l_eff"]) for c in chs)
    A = float(pr["A_w"])
    if chs and abs(somme - A) <= 1e-6 * max(A, 1.0) and len(chs) <= 8:
        a_s = {round(float(c["a"]), 6) for c in chs}
        if len(a_s) == 1:
            termes = SP.nb(chs[0]["a"]) + " × " + (f"({' + '.join(SP.nb(c['l_eff'], 2) for c in chs)})" if len(chs) > 1 else SP.nb(chs[0]["l_eff"], 2))
        else:
            termes = " + ".join(f"{SP.nb(c['a'])} × {SP.nb(c['l_eff'], 2)}" for c in chs)
        out.append(Ligne(f"A = Σ a·Leff = {termes} = {SP.fr(A, 2 if A < 100 else 0)} mm²"))
    else:
        out.append(Ligne(f"A = Σ a·Leff = {SP.fr(A, 2 if A < 100 else 0)} mm²"))
    out.append(Ligne(f"G = Σ a·Leff·P / A = ({SP.fr(pr['xG'], 2)} ; {SP.fr(pr['yG'], 2)}) mm"))
    ix, iy, ixy, J = (float(pr[k]) / 1e4 for k in ("Ix", "Iy", "Ixy", "J"))
    out.append(Ligne(f"I{ax[0]} = {SP.fr(ix, 2)} · I{ax[1]} = {SP.fr(iy, 2)} · I{ax[0]}{ax[1]} = {SP.fr(ixy, 2)} cm⁴ (axes par G)"))
    out.append(Ligne(f"J = I{ax[0]} + I{ax[1]} = {SP.fr(ix, 2)} + {SP.fr(iy, 2)} = {SP.fr(J, 2)} cm⁴"))
    return out


# ------------------------------------------------------------------ 4 · le transport en G
def transport(cas: Dict, res: Dict) -> List[Ligne]:
    """M_G = M_R + (R − G) × F, une fois, avec ses nombres (l'écriture de la carte, ``soudures_carte._produit``) ; le bras de
    G à la ligne de charge ; les bilans."""
    SP, CA = site()
    t = res.get("torseur")
    if not t:
        return []
    ax = [a.lower() for a in _ax(res)]
    out = []
    F = [float(v) / 1e3 for v in t["F"]]
    if t.get("en_G"):
        out.append(Ligne("torseur saisi en G : aucun transport", "t"))
    else:
        rg = [float(v) for v in t["R_moins_G"]]
        z = _z(rg, F)
        out.append(Ligne("MG = MR + (R − G) × F"))
        out.append(Ligne(f"R − G = {vecteur(rg, 2, z)} mm · F = {vecteur(F, 2, z)} kN"))
    for i in range(3):
        mg, mr = float(t["M_G"][i]), float(t["M_R"][i])
        if abs(mg) <= 1.0 and abs(mr) <= 1.0:
            continue
        n = ax[i]
        if t.get("en_G"):
            out.append(Ligne(f"M{n},G = {SP.frs(mg / 1e6, 3)} kN·m", "r"))
        else:
            out.append(Ligne(f"M{n},G = M{n},R + ((R − G) × F){n} = {CA.somme_transport(t, i)} = {SP.frs(mg / 1e6, 3)} kN·m", "r"))
    lc = res.get("ligne_charge")
    if lc and not t.get("en_G") and abs(lc.get("bras") or 0.0) > 0.5 and SP.sorte(cas) not in ("tube", "profil"):
        out.append(Ligne(f"bras = {SP.fr(abs(lc['bras']), 2)} mm (de G à la ligne de charge)"))
    b = res.get("bilans")
    if b:
        out.append(Ligne(f"bilans ∫q ds = F, ∫(P − G) × q ds = MG : résidus {CA._puissance(b['force'])} · {CA._puissance(b['moment'])}", "n"))
    return out


# ------------------------------------------------------------------ 5 · au point critique
def point_gouvernant(res: Dict) -> Tuple[Optional[Dict], Optional[Dict]]:
    """(le point vérifié qui gouverne, son point critique) — le moteur nomme les deux ; le point critique porte son nom."""
    g = res.get("gouvernant")
    if not g:
        return None, None
    pts = res.get("points") or []
    i = next((k for k, p in enumerate(pts) if p is g), None)
    c = next((c for c in res.get("critiques") or [] if c.get("id") == i), None)
    return g, c


def au_point(cas: Dict, res: Dict) -> List[Ligne]:
    """Le point et TOUS ses ex æquo (la ligne de la carte), puis au point qui gouverne : X, Y, q direct + q moment = q, |q|."""
    SP, CA = site()
    g, c = point_gouvernant(res)
    if g is None or "q" not in g:
        return []
    pr, t = res["proprietes"], res["torseur"]
    out = [Ligne(CA.texte_point(cas, res), "r")]
    x, y = float(g["point"][0]), float(g["point"][1])
    X, Y = x - float(pr["xG"]), y - float(pr["yG"])
    nom = (c or {}).get("nom") or f"{g['cordon']}, {g['position']}"
    out.append(Ligne(f"au point {nom} ({SP.fr(x, 1)} ; {SP.fr(y, 1)}) : X = x − xG = {SP.fr(X, 2)} · Y = y − yG = {SP.fr(Y, 2)} mm", "t"))
    a = float(g["a"])
    z = _z(g["q"], g["q_direct"], g["q_moment"], t["F"])
    Fn = "(" + " ; ".join(SP.nb(v, 0) for v in (t["F"][:3] if z else t["F"][:2])) + ")"
    out.append(Ligne(f"q direct = a·F/A = {SP.nb(a, 3)} × {Fn}/{SP.fr(pr['A_w'], 2 if pr['A_w'] < 100 else 0)} = {vecteur(g['q_direct'], 2, z)} N/mm"))
    morceaux_l, morceaux_n = [], []
    MGz = float(t["M_G"][2])
    ax = _ax(res)
    if abs(MGz) > 1.0:
        morceaux_l.append(f"a·M{ax[2].lower()},G/J·(−Y ; X)")
        morceaux_n.append(f"{SP.nb(a, 3)} × {SP.nb(MGz, 0)}/{SP.nb(pr['J'], 0)} × ({SP.fr(-Y, 2)} ; {SP.fr(X, 2)})")
    hp = res.get("hors_plan") or {}
    if hp and (abs(hp.get("b") or 0.0) > 1e-12 or abs(hp.get("c") or 0.0) > 1e-12):
        morceaux_l.append("a·(b·X + c·Y)·n")
        morceaux_n.append(f"{SP.nb(a, 3)} × ({SP.nb(hp['b'], 4)} × {SP.fr(X, 2)} + {SP.nb(hp['c'], 4)} × {SP.fr(Y, 2)})·n")
    if morceaux_l:
        out.append(Ligne(f"q moment = {' + '.join(morceaux_l)} = {' + '.join(morceaux_n)} = {vecteur(g['q_moment'], 2, z)} N/mm"))
    else:
        out.append(Ligne(f"q moment = {vecteur(g['q_moment'], 2, z)} N/mm (aucun moment en G)"))
    out.append(Ligne(f"q = q direct + q moment = {vecteur(g['q'], 2, z)} N/mm"))
    # |q| substitué (le carré d'un négatif entre parenthèses, ``formules.parentheses``) ; le résultat est celui du moteur
    comps = [(f"q{n}", float(v)) for n, v in zip(("x", "y", "z"), g["q"][:3] if z else g["q"][:2])]
    out.append(Ligne(f"|q| = √({' + '.join(n + '²' for n, _ in comps)}) = "
                     + FO.parentheses(f"√({' + '.join(SP.fr(v, 2) + '²' for _, v in comps)})") + f" = {SP.fr(g['q_n'], 2)} N/mm", "r"))
    if hp and (abs(hp.get("b") or 0.0) > 1e-12 or abs(hp.get("c") or 0.0) > 1e-12):
        out.append(Ligne(f"b, c : I{ax[1]}·b + I{ax[0]}{ax[1]}·c = −M{ax[1].lower()},G ; I{ax[0]}{ax[1]}·b + I{ax[0]}·c = M{ax[0].lower()},G "
                         f"→ b = {SP.nb(hp['b'], 4)} · c = {SP.nb(hp['c'], 4)} N/mm³", "n"))
    return out


# ------------------------------------------------------------------ 6 · la projection sur la gorge
def projection(res: Dict) -> Tuple[str, List[Ligne]]:
    """(le titre du bloc, ses lignes) : σ⊥, τ⊥, τ∥ au point qui gouverne, chacune avec son projeté (le moteur : σ⊥·a = f·n_t,
    τ⊥·a = f·t⊥, τ∥·a = f·e_a ; fig. 4.5) — f = q, ou q/βLw pour un joint long (§4.11)."""
    SP, _ = site()
    g, _c = point_gouvernant(res)
    if g is None:
        return "", []
    a = float(g["a"])
    blw = float(res.get("beta_Lw", 1.0) or 1.0)
    out = []
    v = "q"
    if blw < 1.0:
        v = "f"
        out.append(Ligne(f"f = q/βLw = {SP.fr(g['q_n'], 2)}/{SP.fr(blw, 3)} = {SP.fr(g['f'], 2)} N/mm (joint long, §4.11)"))
    # (07/12/2026, relecture) les trois directions dites une fois, en mots — « q·n_t/a », « q·e_a/a » nommaient des vecteurs
    # définis nulle part, tirets bas compris
    out.append(Ligne("n ⟂ plan de gorge · t dans ce plan, ⟂ cordon · e le long du cordon (fig. 4.5)", "n"))
    for sym, cle, proj in (("σ⊥", "sigma_perp", "n"), ("τ⊥", "tau_perp", "t"), ("τ∥", "tau_par", "e")):
        x = float(g[cle])
        out.append(Ligne(f"{sym} = ({v}·{proj})/a = {SP.frs(x * a, 2)}/{SP.nb(a, 3)} = {SP.frs(x, 2)} MPa"))
    pleine = bool(g.get("pleine"))
    titre_ = (f"CONTRAINTES DANS LA PIÈCE (pleine pénétration, ligne de poids {SP.nb(a, 3)} mm)" if pleine
              else f"PROJECTION SUR LA GORGE (a = {SP.nb(a, 3)} mm)")
    return titre_, out


# ------------------------------------------------------------------ 7 · la vérification
def verification(cas: Dict, res: Dict) -> Tuple[str, List[Ligne]]:
    """(le titre, les lignes) : le critère de la méthode CHOISIE au point qui gouverne (``formules.critere``, chaque ligne
    testée contre le moteur) ; une méthode EC3 donne aussi l'autre méthode EC3 au même point ; la méthode du bureau ses
    efforts de service et ses hypothèses « à confirmer »."""
    SP, _ = site()
    g, _c = point_gouvernant(res)
    if g is None:
        return "", []
    m = res["methode"]
    cle = FO.methode_du_point(res, g)
    titres = {"directionnelle": "VÉRIFICATION EC3 — directionnelle (§4.5.3.2)", "simplifiee": "VÉRIFICATION EC3 — simplifiée (§4.5.3.3)",
              "els": f"VÉRIFICATION BUREAU — k {SP.nb(m.k)}, g {SP.nb(m.g, 2)} (efforts de service)",
              "pleine": "VÉRIFICATION — la pièce (pleine pénétration, §4.7.1)", "pleine_els": "VÉRIFICATION — la pièce, efforts de service"}
    out = [Ligne(formule(s), "r" if s.nom == "η" else "f") for s in FO.critere(res, g)]
    ac = res.get("acier") or {}
    if cle == "directionnelle":
        s = K.simplifiee(float(g["f"]), float(g["a"]), ac["fu"], ac["bw"], m.gamma_M2)
        # (07/12/2026) |q| comme la carte et les blocs 5 et 6 ; un joint long (βLw < 1) écrit f = q/βLw au bloc 6 : |f|
        v = "f" if float(res.get("beta_Lw", 1.0) or 1.0) < 1.0 else "q"
        out.append(Ligne(f"simplifiée au même point : |{v}| = {SP.fr(g['f'], 2)} ≤ Fw,Rd = {SP.fr(s['F_w_Rd'], 1)} N/mm → {taux_texte(s['taux'], True)}", "n"))
    elif cle == "simplifiee":
        dd = K.directionnelle(g["sigma_perp"], g["tau_perp"], g["tau_par"], ac["fu"], ac["bw"], m.gamma_M2, m.plafond_compression)
        out.append(Ligne(f"directionnelle au même point : σc = {SP.fr(dd['sigma_c'], 2)} ≤ {SP.fr(dd['lim_c'], 1)} MPa → {taux_texte(dd['taux'], True)}", "n"))
    elif cle == "els":
        rf = res.get("referentiel") or {}
        conf = [b.get("texte") for b in rf.get("bureau") or [] if b.get("a_confirmer")]
        if conf:
            out.append(Ligne("à confirmer : " + " ; ".join(conf), "n"))
    return titres.get(cle, "VÉRIFICATION"), out


_INDICE = re.compile(r"(?<=[^\W\d_])_(?=[^\W_])")


def formule(s) -> str:
    """Une substitution du critère (``formules.critere``, testée contre le moteur) écrite comme la note l'écrit : σ⊥, τ⊥,
    τ∥ à deux décimales (comme le bloc 6 qui les donne), les contraintes en MPa, les indices en texte (« fu », « βw »,
    « γM2 », « σc » ; « lim c » pour la limite nommée par le moteur)."""
    t = FO.ecrire(s, 2).replace(" N/mm²", " MPa").replace("lim_", "lim ")
    # « max(25,07, 0) » : la virgule décimale et la virgule qui sépare se confondaient — « max(25,07 ; 0) »
    t = re.sub(r"max\(([^()]*)\)", lambda m: "max(" + m.group(1).replace(", ", " ; ") + ")", t)
    return _INDICE.sub("", t)


# ------------------------------------------------------------------ la conclusion
def raison(res: Dict) -> str:
    """Pourquoi la note ne conclut pas sur un taux : ce qui interrompt le verdict (« à corriger » : le contrôle « données »
    dépassé — un doublon, deux faces à déclarer, un partage refusé), ou le refus du moteur (son premier message)."""
    if res.get("statut") != CT.IMPOSSIBLE:
        c = next((c for c in res.get("controles", []) if c["famille"] == CT.DONNEES and c["etat"] == CT.DEPASSE), None)
        if c:
            return c["texte"]
    return (res.get("messages") or ["Calcul impossible."])[0]


def ligne_reserve(c: Dict) -> str:
    """Une réserve ouverte en une ligne : son texte court, puis sa référence UNE fois. (07/12/2026, relecture : « À vérifier :
    soudure partielle sur tube : détail à vérifier (§4.3.2.2, §4.12) (EN 1993-1-8 §4.3.2.2, §4.12) » — l'état dit deux fois,
    la référence deux fois.)"""
    txt = c.get("court") or c["texte"]
    if c.get("ref"):
        txt = re.sub(r"\s*\((?:§|EN )[^()]*\)\s*$", "", txt)
    pre = "Non conforme" if c["etat"] == CT.DEPASSE else "À vérifier"
    ligne = txt[:1].upper() + txt[1:] if pre.lower() in txt.lower() else f"{pre} : {txt}"
    return ligne + (f" ({c['ref']})" if c.get("ref") else "")


def conclusion(cas: Dict, res: Dict) -> List[Ligne]:
    """Le verdict (le même ``statut`` que la pastille, le taux une seconde et dernière fois), chaque réserve ouverte avec sa
    référence, ce qui est vérifié (la portée du moteur). Un verdict interrompu : sa raison et les propositions calculées."""
    SP, CA = site()
    mot, taux, _coul = statut(cas, res)
    out: List[Ligne] = []
    meth = SP.METHODES[SP.methode_cle(cas)][0].format(k=SP.nb((cas.get("methode") or {}).get("k", K.K_BUREAU)))
    if mot == PIECE_A_CHOISIR[0]:
        out.append(Ligne("Pièce à choisir : la note n'a encore ni cordon ni charge.", "r"))
        return out
    if mot == SANS_CHARGE[0]:
        out.append(Ligne("Charge à poser : aucun effort saisi, aucun taux.", "r"))
        return out
    if taux is None:
        out.append(Ligne(f"{CT.LIBELLES.get(res.get('statut'), 'Calcul impossible')} : {raison(res)}", "r"))
        p = CA.propositions(res)
        if p:
            out.append(Ligne(p, "t"))
        return out
    par = ""
    dp = res.get("deux_plats") or {}
    if dp and not dp.get("refus"):
        par = " · par plat" if dp.get("mode") == "symetrie" else f" · {dp.get('gouverne')} gouverne"
    out.append(Ligne(f"{CT.LIBELLES[res['statut']]} · {taux} ({meth}){par}", "r"))
    rs = [c for c in CT.reserves(res.get("controles", [])) if c["famille"] != CT.RESISTANCE]
    if rs:
        for c in rs:
            out.append(Ligne(ligne_reserve(c), "t"))
    else:
        out.append(Ligne("Réserves : aucune", "t"))
    for msg in res.get("messages") or []:
        if "morceaux non contigus" in msg:
            out.append(Ligne(msg[:1].upper() + msg[1:], "t"))
    if res.get("portee"):
        out.append(Ligne(res["portee"], "n"))
    return out


# ------------------------------------------------------------------ annexes
def a1_points(res: Dict) -> List[Tuple]:
    """A1 · tous les points vérifiés, cordon par cordon : (cordon, où, P, q direct, q moment, q, σ⊥, τ⊥, τ∥, η, critique)."""
    pts = res.get("points") or []
    crit = {c.get("id") for c in res.get("critiques") or []}
    ordre = {c["nom"]: k for k, c in enumerate(res.get("cordons") or [])}
    rangs = sorted(range(len(pts)), key=lambda i: (ordre.get(pts[i]["cordon"], 1e9), pts[i]["s"]))
    z = any(len(p.get("q") or []) > 2 and abs(p["q"][2]) >= 0.005 for p in pts)
    out = []
    for i in rangs:
        p = pts[i]
        if "q" not in p:
            continue
        out.append((p["cordon"], p["position"], vecteur(p["point"][:2] + [0.0], 1, False), vecteur(p["q_direct"], 2, z),
                    vecteur(p["q_moment"], 2, z), vecteur(p["q"], 2, z), p["sigma_perp"], p["tau_perp"], p["tau_par"], p["taux"], i in crit))
    return out


def a2_methode(cas: Dict, res: Dict) -> List[Ligne]:
    """A2 · la méthode et ses clauses, l'édition, l'ANB, ce qui reste à confirmer, le hors domaine, les sources ; une note
    d'avant (v1) : sa convention d'origine."""
    SP, _ = site()
    m = res.get("methode")
    rf = res.get("referentiel") or {}
    out = [Ligne("Modèle : répartition élastique du torseur sur les gorges actives (lignes d'aire a·ds), pièces rigides ; "
                 "MG = MR + (R − G) × F, une fois ; q = a·[F/A + (b·X + c·Y)·n + (Mz,G/J)·(−Y ; X)].", "t"),
           Ligne("Gorge (EN 1993-1-8 fig. 4.5) : σ⊥ = (q·n)/a, τ⊥ = (q·t)/a, τ∥ = (q·e)/a — n normale au plan de gorge, "
                 "t dans ce plan perpendiculaire au cordon, e le long du cordon.", "t")]
    if m is not None and m.mode == K.ELS:
        out.append(Ligne(f"Règle du bureau : |q| ≤ k·g/10·a, efforts de service (k {SP.nb(m.k)} kg/(mm·cm), g {SP.nb(m.g, 2)}).", "t"))
    else:
        out.append(Ligne("EC3 directionnelle (§4.5.3.2) : √(σ⊥² + 3(τ⊥² + τ∥²)) ≤ fu/(βw·γM2) et σ⊥ ≤ 0,9·fu/γM2 en traction "
                         "(§4.5.3.2(6), plafond signé)" + (" ; option nommée : " + K.PLAFOND_COMPRESSION if m is not None and m.plafond_compression else "")
                         + " · EC3 simplifiée (§4.5.3.3) : |q| ≤ fvw,d·a, fvw,d = fu/(√3·βw·γM2).", "t"))
    out.append(Ligne("Dispositions : Leff = L − 2a par passe (§4.5.1) ; a ≥ 3 mm (§4.5.2(2)) ; Leff ≥ max(30 mm ; 6a) ; "
                     "joint long βLw (§4.11) ; soudures discontinues (§4.3.2.2) ; excentricité locale, secteur unique (§4.12).", "t"))
    ac = res.get("acier")
    if ac:
        # d'où vient la f_u de référence (la pièce, son épaisseur, la bande, le tableau) et l'épaisseur supposée — le texte du moteur
        hyp = ET.texte_hypothese(ac)
        out.append(Ligne(f"Acier de référence {ac['nuance_ref']} (la pièce la plus faible) : fu = {SP.nb(ac['fu'])} N/mm² ({ET.texte_fu(ac)}), "
                         f"βw = {SP.nb(ac['bw'], 2)}" + (f" ; {hyp}" if hyp else "") + ".", "t"))
    if rf:
        out.append(Ligne(f"Référentiel : {rf.get('texte_edition', '')} · {rf.get('texte_annexe', '')}" + (f" · {rf['applicabilite']}" if rf.get("applicabilite") else ""), "t"))
        for a in rf.get("a_confirmer") or []:
            out.append(Ligne(_INDICE.sub("", f"à confirmer : {a}"), "n"))
        if rf.get("lecture_indicative"):
            li = _INDICE.sub("", str(rf["lecture_indicative"]))
            out.append(Ligne(li[:1].upper() + li[1:], "n"))
        if rf.get("hors_domaine"):
            out.append(Ligne("hors domaine : " + " ; ".join(rf["hors_domaine"]), "n"))
    o = res.get("origine") or cas.get("origine")
    if o and o.get("version") == 1:
        out.append(Ligne("Note d'avant (version 1), recalculée selon la version 2 ; conventions d'origine : "
                         + " ; ".join(str(x) for x in o.get("conventions") or []), "t"))
    out.append(Ligne("Sources : " + " · ".join(ME.REFERENCES), "n"))
    return out


def a3_lectures(cas: Dict, res: Dict) -> List[Tuple[str, Optional[float], str, bool]]:
    """A3 · les quatre lectures de la même soudure sous les mêmes efforts, chacune à SON point (le plus grand des points
    que le moteur a vérifiés) ; la méthode choisie marquée."""
    SP, _ = site()
    pts = res.get("points") or []
    comp = res.get("comparaison") or {}
    if not pts or not comp or res.get("pleine"):
        return []
    m = res["methode"]
    choisie = "bureau" if m.mode == K.ELS else ("simplifiee" if m.ec == K.SIMPLIFIEE else "directionnelle")
    out = []
    for cle, lib in LECTURES:
        if comp.get(cle) is None:
            continue
        p = max(pts, key=lambda q: q.get(f"taux_{cle}", -1.0))
        out.append((lib.format(k=SP.nb(m.k)), comp[cle], f"{p['cordon']}, {p['position']}", cle == choisie))
    return out


def a4_autres(etat: Optional[Dict], cas: Dict) -> List[Tuple[str, str, str, Optional[str]]]:
    """A4 · les autres cas de la note : (nom, phrase, statut, taux) — chacun recalculé par le moteur, comme à l'écran."""
    if not etat:
        return []
    SP, _ = site()
    out = []
    for c in etat.get("cas") or []:
        if c is cas or c.get("nom") == cas.get("nom"):
            continue
        try:
            r = ET.verifier(c)
        except Exception as x:          # un cas illisible : la note le dit, elle ne tombe pas
            out.append((str(c.get("nom") or ""), "", f"illisible : {x}", None))
            continue
        mot, taux, _ = statut(c, r)
        out.append((str(c.get("nom") or ""), SP.texte(c, r, c.get("nom") or ""), mot, taux))
    return out
