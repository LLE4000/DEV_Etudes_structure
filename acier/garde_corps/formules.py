# -*- coding: utf-8 -*-
"""Les formules de la vérification d'un garde-corps, écrites comme à la main — note (page 1)
et écran (volet « Les formules » du détail). Chaque ligne est une substitution « grandeur = formule = valeurs =
résultat » (``Sub`` du kit des assemblages) dont ``verifier(sub)`` ré-évalue le gabarit
imprimé pour retrouver le nombre du moteur : chaque formule de la note est TESTABLE
(tests/test_garde_corps_formules.py). Rien n'est recalculé : les nombres sont ceux de
``etat.verifier`` ; les formules ne font que les relier.

Chaque élément rend un BLOC : ``{"cas": libellé du cas de charge qui gouverne, "autres":
les autres cas et leur taux, "cas_taux": [(libellé, taux), …], "groupes": [(libellé, [Sub, …]),
…], "subs": [Sub, …]}``. Les GROUPES suivent l'ordre de lecture d'une vérification — charges,
sollicitations, contraintes (avec leur limite et leur taux), flèche, taux — et ``subs`` les met à
plat dans le même ordre. Unités imprimées : kN, kN·m, mm, N/mm², cm³ → les gabarits portent les
facteurs 10³ et 10⁶ (``*1000``, ``*1e6``) que le kit efface de la forme littérale et imprime dans
la forme numérique.
"""
import math
from typing import Dict, List, Optional

from acier import ecriture as EC
from acier.assemblages.poutre_poutre.doubles_cornieres.formules import Sub, morceaux, nombre, rendre, verifier  # noqa: F401 (ré-exportés)
from acier.soudures import affichage as AF, formules as FOS
# (lot DH, étape 5, S3 point 7) un RÉSULTAT s'imprime par ``imprime`` — la note l'appelle ``FO.fmt(res, nd)`` —, jamais par le
# ``fmt`` nu du kit : la flèche d'une console de 100 mm s'écrivait « 0,007 mm » pour 0,00686
from acier.substitution import imprime as fmt
from acier.substitution import decimales as _quatre_chiffres

from . import charges as CH
from . import fixation as FX
from . import membres as ME

CRITERES_MATH = {
    "els": r"σ = \frac{M}{W_{el}} + \frac{N}{A} \le σ_{adm} \t{ ; } τ = \frac{V}{A_v} \le τ_{adm} \t{ ; } f \le f_{adm}",
    "eurocode": r"σ_{Ed} = \frac{γ_Q \cdot M}{W_{el}} + \frac{γ_Q \cdot N}{A} \le \frac{f_y}{γ_{M0}} \t{ ; } τ_{Ed} = \frac{γ_Q \cdot V}{A_v} \le \frac{f_y}{\sqrt{3} \cdot γ_{M0}} \t{ ; } f \le f_{adm}",
}
TITRES = {"els": "Vérification à l'ELS (charges de service, contraintes admissibles)",
          "eurocode": "Vérification à l'ELU selon l'Eurocode (charges de calcul, EN 1993-1-1 §6.2, élastique)"}


CHARGES, SOLLICITATIONS, CONTRAINTES, FLECHE, TAUX = "Charges", "Sollicitations", "Contraintes", "Flèche", "Taux"
DEVERSEMENT = "Déversement (fourches, courbe d)"


def _reprises(subs: List[Sub]) -> None:
    """UN RÉSULTAT REPRIS s'écrit dans la ligne qui le reprend comme sur la sienne (réunion de l'étape 5 ; règle 3 de la garde des écritures,
    décision D4 a) : un résultat écrit à PLUS de décimales que les quatre chiffres significatifs d'un terme était repris arrondi
    (« Z = 10,296 kN » puis « F_t = Z/n = 10,3/2 », le cas trouvé ; depuis ``_quatre_au_plus``, ce résultat-là s'écrit « 10,3 » aux
    deux lignes, et la règle sert les lignes à une ou deux décimales au-delà de 100 ou de 1 000). Lu
    sur les formules elles-mêmes — même symbole, même valeur qu'un résultat écrit plus haut dans le bloc —, jamais une liste tenue à la
    main ; le terme prend les décimales de sa ligne (``imprime``), jamais moins que les quatre chiffres du kit : une petite valeur
    (« M_h = 0,0506 kN·m ») et une saisie (qui porte déjà ses décimales, ``_s``) ne changent pas."""
    ecrits: Dict = {}                                    # symbole → (valeur, décimales de sa ligne)
    for x in subs:
        for cle, terme in x.vals.items():
            vu = ecrits.get(terme[0])
            if len(terme) == 2 and vu is not None and vu[0] == terme[1]:
                x.vals[cle] = (terme[0], terme[1], max(_quatre_chiffres(terme[1]), EC.decimales_utiles(terme[1], vu[1])))
        if x.nd is not None and x.nd >= 0 and x.res is not None:
            ecrits[x.nom] = (x.res, x.nd)


def _quatre_au_plus(subs: List[Sub]) -> None:
    """UN RÉSULTAT CALCULÉ n'a pas les décimales d'une saisie (27/12/2026, réunion de l'étape 5 ; décision 7 bis du bureau, trouvé par
    le juge des nombres sur le corpus entier : « Z = 10,296 kN ») : une ligne à trois décimales ou plus (les efforts, en kN ; M_p, en
    kN·m) s'arrête à quatre chiffres significatifs — « Z = 10,3 kN », comme le terme qui le reprend (« F_t = Z/n = 10,3/2 ») ; sous
    10 kN, rien ne change (« 5,148 kN »). Une ligne SANS calcul dit une saisie, ou ce qui s'en déduit exactement (« f_adm =
    10,125 mm », la flèche admissible tapée ; « V₁ = 0,125 kN », la charge) : elle garde ses décimales — la garde des saisies
    relues l'a rappelé le jour même."""
    for x in subs:
        if x.template and x.nd is not None and x.nd >= 3 and x.res is not None and math.isfinite(x.res):
            x.nd = min(x.nd, _quatre_chiffres(x.res))


def _bloc(cas: str, cas_taux: Dict, groupes: List) -> Dict:
    """Le bloc d'un élément : cas gouvernant, autres cas et leur taux, les formules par GROUPE
    dans l'ordre de lecture (les groupes vides disparaissent) et à plat."""
    groupes = [(lib, [x for x in subs if x is not None]) for lib, subs in groupes]
    groupes = [(lib, subs) for lib, subs in groupes if subs]
    _quatre_au_plus([x for _, subs in groupes for x in subs])
    _reprises([x for _, subs in groupes for x in subs])
    autres_l = [(CH.CAS_LIBELLES.get(k, k), t) for k, t in (cas_taux or {}).items() if k != cas]
    autres = [f"{lib} : η = {t * 100:.0f} %" for lib, t in autres_l]
    return {"cas": CH.CAS_LIBELLES.get(cas, cas), "autres": " ; ".join(autres), "cas_taux": autres_l, "groupes": groupes,
            "subs": [x for _, subs in groupes for x in subs]}


def _vide() -> Dict:
    return {"cas": "", "autres": "", "cas_taux": [], "groupes": [], "subs": []}


# (lot DH, étape 4, P9 — K4.4/K5.3b, décision du bureau du 19/12/2026 : D3 a et D4 a de la vérification du plan) UNE SAISIE DANS
# UNE SUBSTITUTION s'écrit telle que tapée : ses décimales (trois au plus) sont passées au kit, en 3e élément du terme
# (``acier.substitution.terme`` les lit ; le kit, partagé avec les soudures et les assemblages, ne change pas). Avant, quatre
# chiffres significatifs : H = 1100,5 mm s'imprimait « 1101 », E = 210000,125 « 210000 », x = 100,125 « 100,1 »,
# Q_r = 0,625 « 0,63 », V_Rd = 12,125 « 12,13 » ; et t_p à zéro décimale (« t p = 11 mm » pour 10,5). Une saisie : H, E, x,
# les dimensions de la platine (b_p, l_p, t_p, e_x, e_y), les entraxes et ce qui s'en déduit exactement (s_trib, L, e, la
# pince au bord), les charges (q_h, q_v, Q, P, Q_r, q_r), les coefficients γ, et une LIMITE saisie (N_Rd, V_Rd d'une cheville
# en Eurocode ; la flèche admissible en mm). Une valeur CALCULÉE garde la règle des formules (quatre chiffres significatifs).
def _s(sym: str, x: float, nd: int = 0) -> tuple:
    """Le terme d'une SAISIE (ou de ce qui s'en déduit exactement) : (symbole, valeur, ses décimales — ``nd`` au moins,
    trois au plus ; l'écrivain « comme saisi » du moteur, ``acier.ecriture.decimales``). Une valeur qui ne tombe pas sur le
    millième n'est plus une saisie mais un calcul (s_trib = 7200/7 : « 1 029 », jamais « 1 028,571 » — étape 5, S3 point 7
    bis) : la règle des formules, quatre chiffres significatifs."""
    return (sym, x, EC.decimales(x, nd)) if AF.est_saisie(x) else (sym, x)


def _rd(sym: str, p: Dict, cle: str) -> tuple:
    """La résistance d'un ancrage dans une formule : celle d'une CHEVILLE en Eurocode (γ_F = 1) EST la saisie (N_Rd, V_Rd de
    l'ETA) et s'écrit telle que tapée (D4 a) ; divisée par γ_F à l'ELS, ou celle d'un boulon, elle est calculée."""
    v = p[cle] / 1e3
    return _s(sym, v) if p.get("gamma_F") == 1.0 and "As" not in p else (sym, v)


def _arr(v: float, nd: int) -> float:
    """La valeur telle qu'elle est IMPRIMÉE à ``nd`` décimales (pour qu'un taux reprenne le nombre
    de la ligne précédente : ``acier.substitution.imprime``, une petite valeur y garde trois chiffres utiles), sauf si
    l'arrondi la dénature (valeur minuscule)."""
    r = nombre(fmt(v, nd))
    return r if r != 0 and abs(r - v) <= 0.01 * abs(v) else v


def _gq(v: Dict):
    g = v["gamma"]
    return ({"g": ("γ_Q", g)} if g != 1.0 else {}), ("g*" if g != 1.0 else "")


def _sym_lim(res: Dict) -> str:
    """Le nom de la limite de contrainte de la méthode : σ_adm à l'ELS, σ_lim en Eurocode."""
    return "σ_lim" if (res.get("methode") or {}).get("mode") == ME.EUROCODE else "σ_adm"


def _t_req(res: Dict, p: Dict) -> Sub:
    """L'épaisseur requise de la platine, à la limite de SA f_y (``fixation.tp_requis``) : σ_adm(t_req) quand elle passe
    un palier de f_y sous celle de la platine actuelle, la limite de la platine sinon."""
    lim_r = p.get("lim_req", p["lim_sigma"])
    sym = _sym_lim(res) if abs(lim_r - p["lim_sigma"]) < 1e-9 else f"{_sym_lim(res)}(t_req)"
    if p.get("ailes_gouvernent"):
        num, termes = _moment_ailes(p)
        return Sub("t_req", f"sqrt({num}/(bp*lim))", {**termes, "bp": _s("b_p", p["bp"]), "lim": (sym, lim_r)}, p["tp_req"], "mm", 1)
    return Sub("t_req", "sqrt(6*Mp*1e6/(b*lim))", {"Mp": ("M_p", p["Mp"] / 1e6), "b": ("b_eff", p["b_eff"]), "lim": (sym, lim_r)}, p["tp_req"], "mm", 1)


def _moment_ailes(p: Dict) -> tuple:
    """(gabarit, termes) de √((3·N_t·m_y)² + 3·M²), ce qui tord (M) et fléchit (N_t) les ailes de la platine
    (``fixation._ailes_platine``) : la part absente ne s'écrit pas."""
    M, Nt = ("M", p["M"] / 1e6), {"Nt": ("N_t", -p["N"] / 1e3), "my": ("m_y", p["my"])}
    if p["N"] >= 0:
        return "sqrt(3)*M*1e6", {"M": M}
    if p["M"] <= 0:
        return "3*Nt*1000*my", Nt
    return "sqrt((3*Nt*my)**2 + 3*M**2*1000*1000)*1000", {**Nt, "M": M}


# (lot DH, étape 4, P9 — K6.2, décision du bureau du 19/12/2026, Q4 a) la limite de flèche se rapporte à la longueur de
# l'élément, nommée par SA lettre : « H/x » pour un montant (une console de hauteur H : « f_adm = H/x = 1100/100 = 11 mm »),
# « e/x » pour une console au mur (sa longueur e, la distance du mur à la main courante), « L/x » pour la main courante,
# une lisse, un barreau (sa portée) — avant, « L/x » partout, L valant H pour le montant. La limite calculée ne change pas.
# (gabarit, clé de la variable, lettre écrite : « Lc » s'écrit « e » — « e » serait la constante d'Euler du gabarit)
LETTRES_FLECHE = {"montant": ("H/x", "H", "H"), "console": ("Lc/x", "Lc", "e"), "portee": ("L/x", "L", "L")}


def hauteur_console(res: Dict, v: Dict) -> tuple:
    """(Lot DH, étape 4, Traitement — constat de relecture « écritures » 1 ; E5 du 19/12/2026) La longueur
    de la console d'un MONTANT, écrite par SES lettres : (gabarit, termes). « H » quand elle est la hauteur H du
    garde-corps ; en fixation LATÉRALE, le montant descend en plus de d_h le long du nez de dalle (une console de H + d_h,
    docs/acier/GARDE_CORPS.md) : « (H + d_h) », chacune avec la valeur qu'elle a partout ailleurs (« f_adm = (H + d_h)/x =
    (1100 + 50)/100 = 11,5 mm », « M₁ = P₁·(H + d_h) ») — avant, « H/x = 1150/100 » et « P₁·H = 0,45 × 1150 » à côté de
    « H = 1 100 » sur le même écran. La valeur (``v["H"]``, la longueur que le moteur vérifie) ne change pas."""
    geo = res.get("geometrie") or {}
    dh = float(geo.get("d_h") or 0.0) if geo.get("laterale") else 0.0
    if dh > 0 and geo.get("H") is not None and abs(float(geo["H"]) + dh - v["H"]) <= 1e-9 * max(1.0, v["H"]):
        return "(H + dh)", {"H": _s("H", float(geo["H"])), "dh": _s("d_h", dh)}
    return "H", {"H": _s("H", v["H"])}


def _limites(v: Dict, meth: Dict, fy: float, longueur: str = "portee", hauteur: tuple = None) -> Dict:
    """Les limites et les taux d'une vérification de section : ``s_lim``/``t_lim`` (Eurocode : f_y/γ_M0,
    f_y/(√3·γ_M0)), ``eta_s``, ``eta_t``, ``f_adm``, ``eta_f``, ``eta`` — chaque taux reprend le nombre
    imprimé de la grandeur qu'il compare. ``longueur`` : la longueur de la limite de flèche (``LETTRES_FLECHE``)."""
    ec = meth.get("mode") == ME.EUROCODE
    s_sym, t_sym = ("σ_lim", "τ_lim") if ec else ("σ_adm", "τ_adm")
    out = {"s_lim": None, "t_lim": None}
    if ec:
        gM0 = float(meth.get("gamma_M0") or 1.0)
        out["s_lim"] = Sub(s_sym, "fy/gM0", {"fy": ("f_y", fy), "gM0": _s("γ_M0", gM0)}, v["lim_sigma"], "N/mm²", 1)
        out["t_lim"] = Sub(t_sym, "fy/(sqrt(3)*gM0)", {"fy": ("f_y", fy), "gM0": _s("γ_M0", gM0)}, v["lim_tau"], "N/mm²", 1)
    # à l'ELS, σ_adm = f_y/γ_adm et τ_adm = σ_adm/√3 sont écrites une fois, dans les hypothèses de la note
    out["eta_s"] = Sub("η_σ", "s/lim", {"s": ("σ", _arr(v["sigma"], 1)), "lim": (s_sym, _arr(v["lim_sigma"], 1))}, v["taux"]["sigma"], "", -1)
    out["eta_t"] = Sub("η_τ", "t/lim", {"t": ("τ", _arr(v["tau"], 2)), "lim": (t_sym, _arr(v["lim_tau"], 1))}, v["taux"]["tau"], "", -1)
    out["s_eq"] = Sub("σ_eq", "sqrt(s**2 + 3*t**2)", {"s": ("σ", _arr(v["sigma"], 1)), "t": ("τ", _arr(v["tau"], 2))}, v["sigma_eq"], "N/mm²", 1)
    out["eta_eq"] = Sub("η_eq", "se/lim", {"se": ("σ_eq", _arr(v["sigma_eq"], 1)), "lim": (s_sym, _arr(v["lim_sigma"], 1))}, v["taux"]["sigma_eq"], "", -1)
    if meth.get("fleche_mode") == "mm":
        # (D4 a) la flèche admissible SAISIE en mm : telle que tapée, une décimale au moins (« 10,25 mm », avant « 10,3 ») — la
        # ligne η_f la reprend telle quelle (« 7,01/10,25 ») : la formule écrite redonne le taux imprimé
        # (27/12/2026, réunion de l'étape 5) … et au-delà du millième (« 10,1234 »), elle n'est plus une saisie (``_s`` : la règle des
        # formules, quatre chiffres) : la ligne n'a pas de décimales imposées — ``fa[2]`` levait IndexError, l'écran tombait
        fa = _s("f_adm", v["fleche_lim"], 1)
        out["f_adm"] = Sub("f_adm", "", {}, v["fleche_lim"], "mm", fa[2] if len(fa) > 2 else None)
    else:
        fa = ("f_adm", _arr(v["fleche_lim"], 1))
        gabarit, var, lettre = LETTRES_FLECHE[longueur]
        termes = {var: _s(lettre, v["L"])}
        if longueur == "montant" and hauteur and hauteur[0] != "H":
            # (Traitement de l'étape 4) la console d'un montant en latéral : « (H + d_h)/x »
            gabarit, termes = f"{hauteur[0]}/x", dict(hauteur[1])
        out["f_adm"] = Sub("f_adm", gabarit, {**termes, "x": _s("x", float(meth.get("fleche_val") or ME.FLECHE_X_DEFAUT))},
                           v["fleche_lim"], "mm", 1)
    out["eta_f"] = Sub("η_f", "f/fa", {"f": ("f", _arr(v["fleche"], 2)), "fa": fa}, v["taux"]["fleche"], "", -1)
    # σ_eq ≥ σ avec la même limite : η_σ n'est jamais le pire, le taux retient η_τ, η_eq et η_f (et η_LT d'un plat de champ)
    vals = {"b": ("η_τ", v["taux"]["tau"]), "c": ("η_eq", v["taux"]["sigma_eq"]), "d": ("η_f", v["taux"]["fleche"])}
    if "deversement" in v["taux"]:
        vals["e"] = ("η_LT", v["taux"]["deversement"])
    out["eta"] = Sub("η", "max(b, c, d, e)" if "e" in vals else "max(b, c, d)", vals, v["taux_max"], "", -1)
    return out


def _effort(sym: str, parts: List, val: float, nd: int = 3) -> Sub:
    """Un effort en tête comme SOMME de ses parts [(gabarit, valeurs)] — q_h·s_trib (ou k_R·q_h·L sous une main courante
    continue, ou P saisie), puis Q, la charge ponctuelle de la main courante (audit du 28/11/2026, GC-02)."""
    parts = [p for p in parts if p]
    gab = " + ".join(g for g, _ in parts)
    vals: Dict = {}
    for _, vv in parts:
        vals.update(vv)
    return Sub(sym, gab, vals, val, "kN", nd)


def _groupes(charges, sollic, sigma, tau, fleches, lim) -> List:
    """Les cinq groupes d'une vérification de section, dans l'ordre de lecture : σ (et sa limite en
    Eurocode), τ, sa limite et son taux, puis la contrainte équivalente σ_eq = √(σ² + 3τ²) et son taux
    (σ_eq ≥ σ avec la même limite : le taux de σ seule n'est pas imprimé). η_f reprend la flèche sous le nom de la ligne qui la donne
    (« f_rés » à l'angle — second audit, 23/12/2026 : « f » n'y était écrite nulle part)."""
    if fleches and fleches[-1].nom != "f":
        lim["eta_f"].vals["f"] = (fleches[-1].nom, *lim["eta_f"].vals["f"][1:])
    return [(CHARGES, charges), (SOLLICITATIONS, sollic),
            (CONTRAINTES, [sigma, lim["s_lim"], tau, lim["t_lim"], lim["eta_t"], lim["s_eq"], lim["eta_eq"]]),
            (FLECHE, list(fleches) + [lim["f_adm"], lim["eta_f"]]), (TAUX, [lim["eta"]])]


# ------------------------------------------------------------------ 1 · montant principal
def montant(res: Dict) -> Dict:
    m = res.get("montant")
    if not m:
        return _vide()
    v, sec, ch, meth = m["verif"], m["section"], res["charges"], res["methode"]
    E = float(meth.get("E") or ME.E_ACIER)
    cas = v["cas_charge"]
    trib = v["trib1"] + v["trib2"]
    inv = v.get("orientation_inversee")
    gq, pref = _gq(v)
    charges, sollic, fleches = [], [], []
    coin = v["P2"] > 0 or v["trib2"] > 0
    s1, s2 = (v["trib2"], v["trib1"]) if inv else (v["trib1"], v["trib2"])    # la longueur tributaire de chaque direction
    if v.get("forces1") is not None:
        return _montant_remplissage(res, m, v, s1, s2, coin)
    kR = v.get("kR")                       # sous une main courante continue : la réaction de la poutre continue (k_R·L ; k_R·s_trib, travées inégales)
    hg, hv = hauteur_console(res, v)       # « H », ou « (H + d_h) » en fixation latérale (Traitement de l'étape 4)
    if v["P1"] > 0 or v["P2"] > 0:
        Qv = {"Q": _s("Q", (ch.get("Q") or 0.0))}
        if ch["mode"] == "P":
            q1 = ("P", {"P": _s("P", ch["P"])}) if v["P1_q"] > 0 else None
            q2 = ("P", {"P": _s("P", ch["P"])}) if v["P2_q"] > 0 else None
        else:
            q1 = (("kR*qh*L/1000", {"kR": ("k_R", kR), "qh": _s("q_h", ch["qh"]), "L": _s(v["kR_sym"], v["L_cont"])}) if kR
                  else ("qh*s/1000", {"qh": _s("q_h", ch["qh"]), "s": _s("s_trib,1" if coin else "s_trib", s1)})) if v["P1_q"] > 0 else None
            q2 = ("qh*s/1000", {"qh": _s("q_h", ch["qh"]), "s": _s("s_trib,2", s2)}) if v["P2_q"] > 0 else None
        if ch["mode"] == "P" and not v["P1_Q"]:
            charges.append(Sub("P₁", "", {}, v["P1"] / 1e3, "kN", 2))
        else:
            charges.append(_effort("P₁", [q1, ("Q", Qv) if v["P1_Q"] > 0 else None], v["P1"] / 1e3))
        if v["P2"] > 0:
            if ch["mode"] == "P" and not v["P2_Q"]:
                charges.append(Sub("P₂", "", {}, v["P2"] / 1e3, "kN", 2))
            else:
                charges.append(_effort("P₂", [q2, ("Q", Qv) if v["P2_Q"] > 0 else None], v["P2"] / 1e3))
        sollic.append(Sub("M₁", f"P*{hg}/1000", {"P": ("P₁", v["P1"] / 1e3), **hv}, v["M1"] / 1e6, "kN·m", 3))
        if v["P2"] > 0:
            sollic.append(Sub("M₂", f"P*{hg}/1000", {"P": ("P₂", v["P2"] / 1e3), **hv}, v["M2"] / 1e6, "kN·m", 3))
            sollic.append(Sub("V₁", "", {}, v["V1"] / 1e3, "kN", 3))
            sollic.append(Sub("V₂", "", {}, v["V2"] / 1e3, "kN", 3))
        else:
            sollic.append(Sub("V", "", {}, v["V1"] / 1e3, "kN", 3))
    if v["N"] > 0:
        if coin:
            charges.append(Sub("N", "qv*(s1 + s2)/1000", {"qv": _s("q_v", ch["qv"]), "s1": _s("s_trib,1", s1), "s2": _s("s_trib,2", s2)}, v["N"] / 1e3, "kN", 3))
        elif kR:
            charges.append(Sub("N", "kR*qv*L/1000", {"kR": ("k_R", kR), "qv": _s("q_v", ch["qv"]), "L": _s(v["kR_sym"], v["L_cont"])}, v["N"] / 1e3, "kN", 3))
        else:
            charges.append(Sub("N", "qv*s/1000", {"qv": _s("q_v", ch["qv"]), "s": _s("s_trib", trib)}, v["N"] / 1e3, "kN", 3))
    termes, vals = [], dict(gq)
    if v["P1"] > 0:
        termes.append(f"{pref}M1*1e6/Wy")
        vals.update({"M1": ("M₁", v["M1"] / 1e6), "Wy": ("W_el,y", v["Wy"])})
    if v["P2"] > 0:
        termes.append(f"{pref}M2*1e6/Wz")
        vals.update({"M2": ("M₂", v["M2"] / 1e6), "Wz": ("W_el,z", v["Wz"])})
    if v["N"] > 0:
        termes.append(f"{pref}N*1000/A")
        vals.update({"N": ("N", v["N"] / 1e3), "A": ("A", v["A"])})
    sigma = Sub("σ", " + ".join(termes), vals, v["sigma"], "N/mm²", 1) if termes else None
    tau = None
    if v["V1"] > 0 or v["V2"] > 0:
        # le cisaillement qui gouverne : V₁ sur A_v,z ou, pour un montant d'angle, V₂ sur A_v,y — celui que le moteur retient
        t1, t2 = v["gamma"] * v["V1"] / (sec["Avz"] * 1e2), (v["gamma"] * v["V2"] / (sec["Avy"] * 1e2) if v["V2"] > 0 else 0.0)
        if v["P2"] > 0 and t2 > t1:
            tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": ("V₂", v["V2"] / 1e3), "Av": ("A_v,y", sec["Avy"] * 1e2)}, t2, "N/mm²", 2)
        else:
            tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": ("V₁" if v["P2"] > 0 else "V", v["V1"] / 1e3), "Av": ("A_v" if v["P2"] <= 0 else "A_v,z", sec["Avz"] * 1e2)},
                      t1, "N/mm²", 2)
        fleches.append(Sub("f₁" if v["P2"] > 0 else "f", f"P*1000*{hg}**3/(3*E*I)", {"P": ("P₁", v["P1"] / 1e3), **hv, "E": _s("E", E), "I": ("I_y", sec["Iy"] * 1e4)}, v["f1"], "mm", 2))
        if v["P2"] > 0:
            fleches.append(Sub("f₂", f"P*1000*{hg}**3/(3*E*I)", {"P": ("P₂", v["P2"] / 1e3), **hv, "E": _s("E", E), "I": ("I_z", sec["Iz"] * 1e4)}, v["f2"], "mm", 2))
            fleches.append(Sub("f_rés", "sqrt(f1**2 + f2**2)", {"f1": ("f₁", v["f1"]), "f2": ("f₂", v["f2"])}, v["fleche"], "mm", 2))
    lim = _limites(v, meth, v["fy"], "montant", (hg, hv))   # l'élément à l'acier de SON épaisseur
    return _bloc(cas, v.get("cas_taux"), _groupes(charges, sollic, sigma, tau, fleches, lim))


def _montant_remplissage(res: Dict, m: Dict, v: Dict, s1: float, s2: float, coin: bool) -> Dict:
    """Le montant sous la pression q_r du remplissage (cas 4 — audit du 28/11/2026, GC-05) : les réactions étagées
    R_k = q_r·s_trib·a_k du remplissage à la hauteur y_k (barreaux et panneau : la main courante et la lisse basse ;
    lisses intermédiaires : chacune à sa hauteur), M = Σ R_k·y_k, V = Σ R_k, f = Σ R_k·y_k²·(3H − y_k)/(6·E·I) ; à l'angle,
    la seconde direction au prorata des longueurs tributaires."""
    sec, ch, meth = m["section"], res["charges"], res["methode"]
    E = float(meth.get("E") or ME.E_ACIER)
    gq, pref = _gq(v)
    hg, hv = hauteur_console(res, v)       # « H », ou « (H + d_h) » en fixation latérale (Traitement de l'étape 4)
    f1 = v["forces1"]
    qr = float(ch.get("qr") or 0.0)
    charges, sollic, fleches = [], [], []
    st1 = "s_trib,1" if coin else "s_trib"
    rk, yk, termes_M, termes_f = {}, {}, [], []
    for k, (F, y) in enumerate(f1, 1):
        a = F / (qr * 1e-3 * s1) if qr > 0 and s1 > 0 else 0.0
        charges.append(Sub(f"R_{k}", "qr*s*a/1e6", {"qr": _s("q_r", qr), "s": _s(st1, s1), "a": ("a", a)}, F / 1e3, "kN", 3))
        rk[f"R{k}"] = (f"R_{k}", F / 1e3)
        yk[f"y{k}"] = _s(f"y_{k}", y)
        termes_M.append(f"R{k}*y{k}")
        termes_f.append(f"R{k}*1000*y{k}**2*(3*{hg} - y{k})")
    sollic.append(Sub("M₁", "(" + " + ".join(termes_M) + ")/1000", {**rk, **yk}, v["M1"] / 1e6, "kN·m", 3))
    sollic.append(Sub("V₁" if coin else "V", " + ".join(rk), rk, v["V1"] / 1e3, "kN", 3))
    fleches.append(Sub("f₁" if coin else "f", "(" + " + ".join(termes_f) + ")/(6*E*I)", {**rk, **yk, **hv, "E": _s("E", E), "I": ("I_y", sec["Iy"] * 1e4)},
                       v["f1"], "mm", 2))
    termes, vals = [f"{pref}M1*1e6/Wy"], {**gq, "M1": ("M₁", v["M1"] / 1e6), "Wy": ("W_el,y", v["Wy"])}
    if v["P2"] > 0:
        sollic.append(Sub("M₂", "M1*s2/s1", {"M1": ("M₁", v["M1"] / 1e6), "s2": _s("s_trib,2", s2), "s1": _s("s_trib,1", s1)}, v["M2"] / 1e6, "kN·m", 3))
        sollic.append(Sub("V₂", "V1*s2/s1", {"V1": ("V₁", v["V1"] / 1e3), "s2": _s("s_trib,2", s2), "s1": _s("s_trib,1", s1)}, v["V2"] / 1e3, "kN", 3))
        termes.append(f"{pref}M2*1e6/Wz")
        vals.update({"M2": ("M₂", v["M2"] / 1e6), "Wz": ("W_el,z", v["Wz"])})
        fleches.append(Sub("f₂", "f1*s2/s1*Iy/Iz", {"f1": ("f₁", v["f1"]), "s2": _s("s_trib,2", s2), "s1": _s("s_trib,1", s1), "Iy": ("I_y", sec["Iy"] * 1e4),
                                                     "Iz": ("I_z", sec["Iz"] * 1e4)}, v["f2"], "mm", 2))
        fleches.append(Sub("f_rés", "sqrt(f1**2 + f2**2)", {"f1": ("f₁", v["f1"]), "f2": ("f₂", v["f2"])}, v["fleche"], "mm", 2))
    sigma = Sub("σ", " + ".join(termes), vals, v["sigma"], "N/mm²", 1)
    t1, t2 = v["gamma"] * v["V1"] / (sec["Avz"] * 1e2), (v["gamma"] * v["V2"] / (sec["Avy"] * 1e2) if v["V2"] > 0 else 0.0)
    if v["P2"] > 0 and t2 > t1:
        tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": ("V₂", v["V2"] / 1e3), "Av": ("A_v,y", sec["Avy"] * 1e2)}, t2, "N/mm²", 2)
    else:
        tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": ("V₁" if v["P2"] > 0 else "V", v["V1"] / 1e3), "Av": ("A_v" if v["P2"] <= 0 else "A_v,z", sec["Avz"] * 1e2)},
                  t1, "N/mm²", 2)
    lim = _limites(v, meth, v["fy"], "montant", (hg, hv))
    return _bloc("4", v.get("cas_taux"), _groupes(charges, sollic, sigma, tau, fleches, lim))


# ------------------------------------------------------------------ 2 · main courante
def _avec_Q(part_q: str, part_Q: str, v: Dict) -> str:
    """Le gabarit d'un effet de q_h et de la charge ponctuelle Q sur la main courante : leur somme (« Ensemble »), le plus grand des
    deux (« Séparées ») ; q_h seule sans Q."""
    if v["Q"] <= 0:
        return part_q
    return f"max({part_q}, {part_Q})" if v["comb"] == "max" else f"{part_q} + {part_Q}"


def lisse(res: Dict) -> Dict:
    li = res.get("lisse")
    if not li:
        return _vide()
    v, sec, ch, meth = li["verif"], li["section"], res["charges"], res["methode"]
    E = float(meth.get("E") or ME.E_ACIER)
    L, n, cont = v["L"], v.get("n_travees", 1), v.get("appuis") == "continue" and v.get("n_travees", 1) >= 2
    cas, base = v["cas_charge"], CH.cas_base(v["cas_charge"])
    gq, pref = _gq(v)
    charges, sollic, fleches = [], [], []
    qh_t = _s("q_h", v["qh"]) if ch["mode"] != "P" else ("q_h", v["qh"])     # (en mode P, q_h = P/s : calculée)
    if ch["mode"] == "P":
        # (second audit, 23/12/2026) s : l'entraxe le PLUS GRAND, celui du moteur, et non la portée du tronçon qui gouverne
        charges.append(Sub("q_h", "P/s*1000", {"P": _s("P", ch["P"]), "s": _s("s", res["geometrie"]["s_max"])}, v["qh"], "kN/m", 3))
    cont_f = cont and v.get("kf") is not None      # (second audit, 23/12/2026) sur des montants, appuis souples : la flèche de deux appuis
    kM, kV, kf = (v["kM"], v["kV"], v["kf"] if cont_f else 5 / 384.0) if cont else (1 / 8.0, 0.5, 5 / 384.0)
    if cas == "4":
        # (audit du 28/11/2026, GC-05) la part de la pression q_r du remplissage que la main courante reprend : q₄ = q_r·h_r
        # (barreaux, panneau : la moitié de leur hauteur ; lisses : la demi-bande du haut), horizontale, sur l'axe faible
        qr = float(ch.get("qr") or 0.0)
        h_r = v["q4"] / (qr * 1e-3) if qr > 0 else 0.0
        charges = [Sub("q₄", "qr*h/1000", {"qr": _s("q_r", qr), "h": ("h_r", h_r)}, v["q4"], "kN/m", 3)]
        if cont:
            sollic.append(Sub("M_h", "kM*q*L**2/1e6", {"kM": ("k_M", kM), "q": ("q₄", v["q4"]), "L": _s("L", L)}, v["M4"] / 1e6, "kN·m", 3))
            sollic.append(Sub("V", "kV*q*L/1000", {"kV": ("k_V", kV), "q": ("q₄", v["q4"]), "L": _s("L", L)}, v["V4"] / 1e3, "kN", 3))
        else:
            sollic.append(Sub("M_h", "q*L**2/8/1e6", {"q": ("q₄", v["q4"]), "L": _s("L", L)}, v["M4"] / 1e6, "kN·m", 3))
            sollic.append(Sub("V", "q*L/2/1000", {"q": ("q₄", v["q4"]), "L": _s("L", L)}, v["V4"] / 1e3, "kN", 3))
        fleches.append(Sub("f", "kf*q*L**4/(E*I)" if cont_f else "5*q*L**4/(384*E*I)", {"kf": ("k_f", kf, 5), "q": ("q₄", v["q4"]), "L": _s("L", L), "E": _s("E", E),
                                                                                       "I": ("I_z", sec["Iz"] * 1e4)}, v["fleche"], "mm", 2))
        sigma = Sub("σ", f"{pref}Mh*1e6/Wz", {**gq, "Mh": ("M_h", v["M4"] / 1e6), "Wz": ("W_el,z", v["Wz"])}, v["sigma"], "N/mm²", 1)
        tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": ("V", v["V4"] / 1e3), "Av": ("A_v,y", sec["Avy"] * 1e2)}, v["tau"], "N/mm²", 2)
        lim = _limites(v, meth, v["fy"])
        return _bloc(cas, v.get("cas_taux"), _groupes(charges, sollic, sigma, tau, fleches, lim))
    if base in ("1", "1+2"):
        sollic.append(Sub("M_h", _avec_Q("kM*qh*L**2/1e6" if cont else "qh*L**2/8/1e6", "Q*L/4/1000", v),
                          {"kM": ("k_M", kM), "qh": qh_t, "L": _s("L", L), "Q": _s("Q", v["Q"] / 1e3)}, v["Mh"] / 1e6, "kN·m", 3))
    if base in ("2", "1+2"):
        if cont:
            sollic.append(Sub("M_v", "kM*qv*L**2/1e6", {"kM": ("k_M", kM), "qv": _s("q_v", v["qv"]), "L": _s("L", L)}, v["Mv"] / 1e6, "kN·m", 3))
        else:
            sollic.append(Sub("M_v", "qv*L**2/8/1e6", {"qv": _s("q_v", v["qv"]), "L": _s("L", L)}, v["Mv"] / 1e6, "kN·m", 3))

    def Vh(sym: str) -> Sub:
        return Sub(sym, _avec_Q("kV*qh*L/1000" if cont else "qh*L/2/1000", "Q/2", v),
                   {"kV": ("k_V", kV), "qh": qh_t, "L": _s("L", L), "Q": _s("Q", v["Q"] / 1e3)}, v["Vh"] / 1e3, "kN", 3)

    def Vv(sym: str) -> Sub:
        return Sub(sym, "kV*qv*L/1000" if cont else "qv*L/2/1000", {"kV": ("k_V", kV), "qv": _s("q_v", v["qv"]), "L": _s("L", L)}, v["Vv"] / 1e3, "kN", 3)
    tau = None
    if base == "1":
        sigma = Sub("σ", f"{pref}Mh*1e6/Wz", {**gq, "Mh": ("M_h", v["Mh"] / 1e6), "Wz": ("W_el,z", v["Wz"])}, v["sigma"], "N/mm²", 1)
        sollic.append(Vh("V"))
        tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": ("V", v["Vh"] / 1e3), "Av": ("A_v,y", sec["Avy"] * 1e2)}, v["tau"], "N/mm²", 2)
        fleches.append(Sub("f", _avec_Q("kf*qh*L**4/(E*I)" if cont_f else "5*qh*L**4/(384*E*I)", "Q*1000*L**3/(48*E*I)", v),
                           {"kf": ("k_f", kf, 5), "qh": qh_t, "L": _s("L", L), "E": _s("E", E), "I": ("I_z", sec["Iz"] * 1e4), "Q": _s("Q", v["Q"] / 1e3)}, v["fleche"], "mm", 2))
    elif base == "2":
        sigma = Sub("σ", f"{pref}Mv*1e6/Wy", {**gq, "Mv": ("M_v", v["Mv"] / 1e6), "Wy": ("W_el,y", v["Wy"])}, v["sigma"], "N/mm²", 1)
        sollic.append(Vv("V"))
        tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": ("V", v["Vv"] / 1e3), "Av": ("A_v,z", sec["Avz"] * 1e2)}, v["tau"], "N/mm²", 2)
        fleches.append(Sub("f", "kf*qv*L**4/(E*I)" if cont_f else "5*qv*L**4/(384*E*I)", {"kf": ("k_f", kf, 5), "qv": _s("q_v", v["qv"]), "L": _s("L", L), "E": _s("E", E), "I": ("I_y", sec["Iy"] * 1e4)}, v["fleche"], "mm", 2))
    else:
        sigma = Sub("σ", f"{pref}Mv*1e6/Wy + {pref}Mh*1e6/Wz", {**gq, "Mv": ("M_v", v["Mv"] / 1e6), "Wy": ("W_el,y", v["Wy"]), "Mh": ("M_h", v["Mh"] / 1e6), "Wz": ("W_el,z", v["Wz"])}, v["sigma"], "N/mm²", 1)
        # (second audit, 23/12/2026) le cisaillement qui gouverne, celui que le moteur retient : V_h sur A_v,y ou V_v sur A_v,z — η_τ s'écrivait
        # sans lui
        de_cote = v["V2"] / sec["Avy"] >= v["V1"] / sec["Avz"]
        sollic.append(Vh("V_h") if de_cote else Vv("V_v"))
        tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": (sollic[-1].nom, sollic[-1].res), "Av": ("A_v,y", sec["Avy"] * 1e2) if de_cote else ("A_v,z", sec["Avz"] * 1e2)},
                  v["tau"], "N/mm²", 2)
        fleches.append(Sub("f_h", _avec_Q("kf*qh*L**4/(E*I)" if cont_f else "5*qh*L**4/(384*E*I)", "Q*1000*L**3/(48*E*I)", v),
                           {"kf": ("k_f", kf, 5), "qh": qh_t, "L": _s("L", L), "E": _s("E", E), "I": ("I_z", sec["Iz"] * 1e4), "Q": _s("Q", v["Q"] / 1e3)}, v["fh"], "mm", 2))
        fleches.append(Sub("f_v", "kf*qv*L**4/(E*I)" if cont_f else "5*qv*L**4/(384*E*I)", {"kf": ("k_f", kf, 5), "qv": _s("q_v", v["qv"]), "L": _s("L", L), "E": _s("E", E), "I": ("I_y", sec["Iy"] * 1e4)}, v["fv"], "mm", 2))
        fleches.append(Sub("f", "sqrt(fh**2 + fv**2)", {"fh": ("f_h", v["fh"]), "fv": ("f_v", v["fv"])}, v["fleche"], "mm", 2))
    lim = _limites(v, meth, v["fy"])            # l'élément à l'acier de SON épaisseur
    return _bloc(cas, v.get("cas_taux"), _groupes(charges, sollic, sigma, tau, fleches, lim))


# ------------------------------------------------------------------ 3 · barreaux ou lisses intermédiaires
def barre(res: Dict) -> Dict:
    rp = res.get("remplissage") or {}
    v = rp.get("verif")
    if not v:
        return _vide()
    sec, ch, meth = rp["section"], res["charges"], res["methode"]
    E = float(meth.get("E") or ME.E_ACIER)
    L = v["L"]
    gq, pref = _gq(v)
    charges, sollic, fleches = [], [], []
    faible = v.get("axe") == "faible"                 # lisse intermédiaire h vertical : axe faible (W_el,z, I_z)
    M = v["M2"] if faible else v["M1"]
    W_sym, W = ("W_el,z", v["Wz"]) if faible else ("W_el", v["Wy"])
    I_sym, I = ("I_z", sec["Iz"] * 1e4) if faible else ("I", sec["Iy"] * 1e4)
    if v["cas"] == "q":
        charges.append(Sub("q", "qr*e/1000", {"qr": _s("q_r", ch["qr"]), "e": _s("e", rp["entraxe"])}, v["q"], "kN/m", 3))
        sollic.append(Sub("M", "q*L**2/8/1e6", {"q": ("q", v["q"]), "L": _s("L", L)}, M / 1e6, "kN·m", 4))
        fleches.append(Sub("f", "5*q*L**4/(384*E*I)", {"q": ("q", v["q"]), "L": _s("L", L), "E": _s("E", E), "I": (I_sym, I)}, v["fleche"], "mm", 2))
    else:
        sollic.append(Sub("M", "Q*L/4/1000", {"Q": _s("Q_r", v["Q"] / 1e3), "L": _s("L", L)}, M / 1e6, "kN·m", 4))
        fleches.append(Sub("f", "Q*1000*L**3/(48*E*I)", {"Q": _s("Q_r", v["Q"] / 1e3), "L": _s("L", L), "E": _s("E", E), "I": (I_sym, I)}, v["fleche"], "mm", 2))
    sigma = Sub("σ", f"{pref}M*1e6/W", {**gq, "M": ("M", M / 1e6), "W": (W_sym, W)}, v["sigma"], "N/mm²", 1)
    V, Av_sym, Av = (v["V2"], "A_v,y", sec["Avy"] * 1e2) if faible else (v["V1"], "A_v", sec["Avz"] * 1e2)
    sollic.append(Sub("V", "", {}, V / 1e3, "kN", 3))
    tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": ("V", V / 1e3), "Av": (Av_sym, Av)}, v["tau"], "N/mm²", 2)
    lim = _limites(v, meth, v["fy"])            # l'élément à l'acier de SON épaisseur
    groupes = _groupes(charges, sollic, sigma, tau, fleches, lim)
    dv = v.get("deversement")
    if dv:
        # (audit du 28/11/2026, GC-13) le plat de champ déverse : M_cr (fourches, charge au centre de cisaillement), λ_LT, puis
        # η_LT = σ/(χ_LT·σ_lim), χ_LT de la courbe d (EN 1993-1-1 §6.3.2.2) — trois lignes : la note du cas par défaut tient
        # dans ses deux pages
        s_sym = "σ_lim" if meth.get("mode") == ME.EUROCODE else "σ_adm"
        Mcr = _arr(dv["Mcr"] / 1e6, 3)
        lt = [Sub("M_cr", "C1*pi/L*sqrt(E*Iz*G*It)/1e6", {"C1": ("C₁", dv["C1"]), "L": _s("L", L), "E": _s("E", E), "Iz": ("I_z", sec["Iz"] * 1e4),
                                                            "G": ("G", dv["G"]), "It": ("I_t", sec["It"] * 1e4)}, dv["Mcr"] / 1e6, "kN·m", 3),
              Sub("λ_LT", "sqrt(W*1000*fy/(Mcr*1e6))", {"W": ("W_el", sec["Wel_y"]), "fy": ("f_y", v["fy"]), "Mcr": ("M_cr", Mcr)}, dv["lambda_LT"], "", 3),
              Sub("η_LT", "s/(c*lim)", {"s": ("σ", _arr(v["sigma"], 1)), "c": ("χ_LT", _arr(dv["chi_LT"], 3)), "lim": (s_sym, _arr(v["lim_sigma"], 1))},
                  v["taux"]["deversement"], "", -1)]
        groupes.insert(3, (DEVERSEMENT, lt))
    return _bloc(v["cas_charge"], v.get("cas_taux"), groupes)


# ------------------------------------------------------------------ console (système mur)
def console(res: Dict) -> Dict:
    """La console au mur. À l'ANGLE (second audit, 23/12/2026), la poussée de l'autre tronçon la fléchit de côté : R_h,2, M₂, V₂, f₂ et
    leur résultante sont écrits, chacun avec SA longueur tributaire — ``orientation_inversee`` : la poussée du second tronçon
    dans l'axe (``etat.verifier_console`` garde la pire des deux orientations)."""
    c = res.get("console")
    if not c:
        return _vide()
    v, sec, ch, meth = c["verif"], c["section"], res["charges"], res["methode"]
    cas, base = v["cas_charge"], CH.cas_base(v["cas_charge"])
    coin, lat = bool(v.get("coin")), v["P2"] > 0          # lat : fléchie de côté (à l'angle)
    s1, s2 = (v["trib2"], v["trib1"]) if v.get("orientation_inversee") else (v["trib1"], v["trib2"])    # dans l'axe, de côté
    gq, pref = _gq(v)
    charges, sollic, fleches = [], [], []
    tau = None
    termes, vals = [], dict(gq)
    E = float(meth.get("E") or ME.E_ACIER)
    kR = v.get("kR")
    e_t = _s("e", v["e"])

    def poussee(sym: str, sym_s: str, s: float, q: float, Q: float, val: float) -> Sub:
        """R_h (dans l'axe) ou R_h,2 (de côté) : la part de q_h (ou de P) quand elle agit, puis Q."""
        part = None
        if q > 0:
            part = (("P", {"P": _s("P", ch["P"])}) if ch["mode"] == "P" else
                    ("kR*qh*L/1000", {"kR": ("k_R", kR), "qh": _s("q_h", ch["qh"]), "L": _s(v["kR_sym"], v["L_cont"])}) if kR else
                    ("qh*s/1000", {"qh": _s("q_h", ch["qh"]), "s": _s(sym_s, s)}))
        return _effort(sym, [part, ("Q", {"Q": _s("Q", ch.get("Q") or 0.0)}) if Q > 0 else None], val / 1e3)
    if base in ("2", "1+2"):
        if kR:
            charges.append(Sub("R_v", "kR*qv*L/1000", {"kR": ("k_R", kR), "qv": _s("q_v", ch["qv"]), "L": _s(v["kR_sym"], v["L_cont"])}, v["Rv"] / 1e3, "kN", 3))
        elif coin:
            charges.append(Sub("R_v", "qv*(s1 + s2)/1000", {"qv": _s("q_v", ch["qv"]), "s1": _s("s_trib,1", s1), "s2": _s("s_trib,2", s2)}, v["Rv"] / 1e3, "kN", 3))
        else:
            charges.append(Sub("R_v", "qv*s/1000", {"qv": _s("q_v", ch["qv"]), "s": _s("s_trib", s1)}, v["Rv"] / 1e3, "kN", 3))
        sollic.append(Sub("M₁" if lat else "M", "Rv*e/1000", {"Rv": ("R_v", v["Rv"] / 1e3), "e": e_t}, v["M1"] / 1e6, "kN·m", 3))
        sollic.append(Sub("V₁" if lat else "V", "", {}, v["V1"] / 1e3, "kN", 3))
        termes.append(f"{pref}M*1e6/W")
        vals.update({"M": ("M₁" if lat else "M", v["M1"] / 1e6), "W": ("W_el,y" if lat else "W_el", v["Wy"])})
        fleches.append(Sub("f₁" if lat else "f", "Rv*1000*e**3/(3*E*I)", {"Rv": ("R_v", v["Rv"] / 1e3), "e": e_t, "E": _s("E", E),
                                                                       "I": ("I_y" if lat else "I", sec["Iy"] * 1e4)}, v["f1"], "mm", 3))
    if base in ("1", "1+2"):
        charges.append(poussee("R_h", "s_trib,1" if coin else "s_trib", s1, v.get("Rh_q", v["Rh"]), v.get("Q1") or 0.0, v["Rh"]))
        termes.append(f"{pref}N*1000/A")
        vals.update({"N": ("R_h", v["Rh"] / 1e3), "A": ("A", v["A"])})
        if lat:
            Q2 = v.get("Q2") or 0.0
            charges.append(poussee("R_h,2", "s_trib,2", s2, v["P2"] - Q2, Q2, v["P2"]))
            sollic.append(Sub("M₂", "R*e/1000", {"R": ("R_h,2", v["P2"] / 1e3), "e": e_t}, v["M2"] / 1e6, "kN·m", 3))
            sollic.append(Sub("V₂", "", {}, v["V2"] / 1e3, "kN", 3))
            termes.append(f"{pref}M2*1e6/Wz")
            vals.update({"M2": ("M₂", v["M2"] / 1e6), "Wz": ("W_el,z", v["Wz"])})
            fleches.append(Sub("f₂" if fleches else "f", "R*1000*e**3/(3*E*I)", {"R": ("R_h,2", v["P2"] / 1e3), "e": e_t, "E": _s("E", E),
                                                                              "I": ("I_z", sec["Iz"] * 1e4)}, v["f2"], "mm", 3))
            if len(fleches) == 2:
                fleches.append(Sub("f_rés", "sqrt(f1**2 + f2**2)", {"f1": ("f₁", v["f1"]), "f2": ("f₂", v["f2"])}, v["fleche"], "mm", 3))
    if v["V1"] > 0 or lat:
        # le cisaillement qui gouverne : V₁ sur A_v,z ou, de côté, V₂ sur A_v,y — celui que le moteur retient
        t1, t2 = v["gamma"] * v["V1"] / (sec["Avz"] * 1e2), v["gamma"] * v["V2"] / (sec["Avy"] * 1e2)
        noms = ("V₂", v["V2"], "A_v,y", sec["Avy"]) if t2 > t1 else ("V₁" if lat else "V", v["V1"], "A_v,z" if lat else "A_v", sec["Avz"])
        tau = Sub("τ", f"{pref}V*1000/Av", {**gq, "V": (noms[0], noms[1] / 1e3), "Av": (noms[2], noms[3] * 1e2)}, v["tau"], "N/mm²", 2)
    sigma = Sub("σ", " + ".join(termes), vals, v["sigma"], "N/mm²", 1)
    lim = _limites(v, meth, v["fy"], "console")            # l'élément à l'acier de SON épaisseur
    return _bloc(cas, v.get("cas_taux"), _groupes(charges, sollic, sigma, tau, fleches, lim))


# ------------------------------------------------------------------ 4 · ancrage : platine, chevilles ou boulons
ANCRAGES_EFFORTS, ANCRAGES_RESISTANCES, PLATINE_FLEXION = "Ancrages — efforts", "Ancrages — résistances et taux", "Platine en flexion"


def _n_t(p: Dict) -> tuple:
    """Les ancrages d'une rangée qui comptent en traction (``fixation.ancrages_tendus``) : « n » quand ce sont tous ceux de la
    rangée, « n_t » sinon (trois ou quatre par rangée : les voisins du montant)."""
    return ("n" if p["n_t"] == p["n_tendus"] else "n_t", p["n_t"])


def _bras(nom: str, gabarit: str, termes: Dict, p: Dict, val: float) -> Sub:
    """Un bras de la platine, du nu du montant à l'ancrage tendu, moins 0,8·a·√2 quand un cordon d'angle le raccourcit (la
    déduction que le moteur a prise)."""
    d = p["deduc"]
    return Sub(nom, gabarit + (" - d" if d else ""), {**termes, **({"d": ("0,8·a·√2", d)} if d else {})}, val, "mm", 1)


def _levier(p: Dict, meth: Dict, F: str = "", termes: Dict = {}) -> List[Sub]:
    """(Audit du 23/12/2026, CORN-17 ; en latérale, relecture du 24/12/2026) Le levier de la platine : son bras (m_y vers ses ailes, m de
    face ou en latérale), e_Q de l'ancrage au bord, r_Q (la souplesse de la bande face à une cheville de k_a = 100 kN/mm ; un
    boulon, rigide, n'en a pas) et F_Q, l'appui du bord, qui charge les ancrages en plus de l'effort ``F`` : N_t/2 par côté d'une
    platine ARRACHÉE, la traction de l'ancrage en latérale. (F_Q et non Q : la charge ponctuelle s'appelle Q sur la même page.)"""
    lv, ey, ex, lat = p["levier"], _s("e_y", p["ey"]), _s("e_x", p["ex"]), p.get("mode") == FX.LATERALE
    if lat or p["ailes"]:
        nom = "m" if lat else "m_y"
        out = [_bras(nom, "ey/2 - b/2", {"ey": ey, "b": ("b", p["b_post"])}, p, lv["m"]),
               Sub("e_Q", "(lp - ey)/2", {"lp": _s("l_p", p["lp"]), "ey": ey}, lv["e"], "mm", 1)]
        r = Sub("r_Q", "E*bp*tp**3/(24*k*1000*e)", {"bp": _s("b_p", p["bp"])}, lv["r"], "mm²", 1)
    else:
        nom = "m"
        out = [_bras("m", "ex/2 - hp/2", {"ex": ex, "hp": ("h_p", p["hp"])}, p, lv["m"]),
               Sub("e_Q", "(bp - ex)/2", {"bp": _s("b_p", p["bp"]), "ex": ex}, lv["e"], "mm", 1)]
        r = Sub("r_Q", "E*lp*tp**3/(12*n*k*1000*e)", {"lp": _s("l_p", p["lp"]), "n": ("n", p["n_tendus"]) if p["partage"] else _n_t(p)}, lv["r"], "mm²", 1)
    m, e = (nom, lv["m"]), ("e_Q", lv["e"])
    if lv["r"] > 0:
        r.vals.update({"E": _s("E", float(meth.get("E") or ME.E_ACIER)), "tp": _s("t_p", p["tp"]), "k": ("k_a", FX.K_CHEVILLE / 1e3), "e": e})
        out.append(r)
    q = (F or "Nt/2") + ("*(m**2/2 - r)/(e*m + e**2/3 + r)" if lv["r"] > 0 else "*(m**2/2)/(e*m + e**2/3)")
    out.append(Sub("F_Q", q if lv["Q"] > 0 else f"max(0, {q})", {**(termes or {"Nt": ("N_t", -p["N"] / 1e3)}), "m": m, "e": e, "r": ("r_Q", lv["r"])}, lv["Q"] / 1e3, "kN", 3))
    return out


def _partage(p: Dict, meth: Dict) -> List[Sub]:
    """(Relecture du 24/12/2026) TROIS ancrages par rangée, ceux du bord au-delà du montant : les raideurs k_0 (l'ancrage du milieu, au
    bout du bras m) et k_1 (ceux du bord, à ℓ_1) selon lesquelles ils se partagent la traction (``fixation.partage_a_trois``)."""
    a, d = p["partage"], p["deduc"]
    bord = "ey - b/2" + (" - d" if d else "")
    l1 = Sub("ℓ_1", f"sqrt(m**2 + ({bord})**2)" if a["m_bord"] > 0 else f"sqrt(m**2 + max(0, {bord})**2)",
             {"m": ("m", p["m"]), "ey": _s("e_y", p["ey"]), "b": ("b", p["b_post"]), **({"d": ("0,8·a·√2", d)} if d else {})}, a["l1"], "mm", 1)
    boulon, communs = "As" in p, {"E": _s("E", float(meth.get("E") or ME.E_ACIER)), "bp": _s("b_p", p["bp"]), "tp": _s("t_p", p["tp"])}

    def raideur(nom: str, l: tuple, k: float) -> Sub:
        bande = f"4*1000*l**3/(E*min(bp/2, l + {FX.LARGEUR_ANCRAGE})*tp**3)"
        return Sub(nom, f"1/({bande})" if boulon else f"1/({bande} + 1/k)", {"l": l, **communs, **({} if boulon else {"k": ("k_a", FX.K_CHEVILLE / 1e3)})}, k / 1e3, "kN/mm", 1)
    return [l1, raideur("k_0", ("m", p["m"]), a["k0"]), raideur("k_1", ("ℓ_1", a["l1"]), a["k1"])]


def _Z(p: Dict) -> Sub:
    """La traction Z de la rangée tendue, sur la dalle ou au mur."""
    if p["N"] >= 0:
        return Sub("Z", "max(0, (M*1e6 - N*1000*hp/2)/z)/1000", {"M": ("M", p["M"] / 1e6), "N": ("N", p["N"] / 1e3), "hp": ("h_p", p["hp"]), "z": ("z", p["z"])}, p["Z"] / 1e3, "kN", 3)
    return Sub("Z", "max((M*1e6 + Nt*1000*hp/2)/z, M*1e6/ex + Nt*1000/2)/1000",
               {"M": ("M", p["M"] / 1e6), "Nt": ("N_t", -p["N"] / 1e3), "hp": ("h_p", p["hp"]), "z": ("z", p["z"]), "ex": _s("e_x", p["ex"])}, p["Z"] / 1e3, "kN", 3)


def _ou(res: Dict, an: Dict, pl: Dict) -> tuple:
    """(Audit du 23/12/2026, CORN-10) Où gouvernent les ancrages, où gouverne la platine — « , montant M5 », « , montant M2 »,
    et le cas de la platine s'il diffère (celui des ancrages est celui du bloc) ; rien quand c'est le même calcul."""
    if pl is an:
        return "", ""
    piece = "console" if (res.get("geometrie") or {}).get("systeme") == "mur" else "montant"
    cas = f", cas {pl['cas_charge']}".replace("+", " + ") if pl.get("cas_charge") != an.get("cas_charge") else ""
    return f", {piece} {an.get('element')}", f", {piece} {pl.get('element')}{cas}"


def platine(res: Dict) -> Dict:
    """Les ancrages, puis la platine, chacun à SON montant et sous SON cas (``etat._garder_platine``)."""
    fx = res.get("fixation") or {}
    p = fx.get("ancrage")
    if not p or p.get("taux_max") is None:
        return _vide()
    meth = res["methode"]
    cas, (ou_an, ou_pl) = p.get("cas_charge", ""), _ou(res, p, fx["flexion"])
    if p.get("mode") == FX.LATERALE:
        return _platine_laterale(res, p, meth)
    efforts = [Sub("z", "ex/2 + hp/2", {"ex": _s("e_x", p["ex"]), "hp": ("h_p", p["hp"])}, p["z"], "mm", 1), _Z(p)]
    bras = _bras("m", "ex/2 - hp/2", {"ex": _s("e_x", p["ex"]), "hp": ("h_p", p["hp"])}, p, p["m"])
    if p["N"] < 0:
        efforts += _levier(p, meth)
    avec_Q = ("Z/n + Q/2" if p["ailes"] else "(Z + Q)/n") if p["N"] < 0 else "Z/n"          # (CORN-17) le levier d'une platine arrachée
    termes = {"Z": ("Z", p["Z"] / 1e3), "Q": ("F_Q", p["levier"]["Q"] / 1e3), "n": _n_t(p)}
    if p["partage"]:
        efforts += ([bras] if p["N"] >= 0 else []) + _partage(p, meth)
        avec_Q = avec_Q.replace("/n", "*k0/(k0 + 2*k1)")
        termes = {"Z": termes["Z"], "Q": termes["Q"], "k0": ("k_0", p["partage"]["k0"] / 1e3), "k1": ("k_1", p["partage"]["k1"] / 1e3)}
    efforts.append(Sub("F_t", avec_Q, termes, p["Ft"] / 1e3, "kN", 3))
    efforts.append(Sub("F_v", "V/n", {"V": ("V", p["V"] / 1e3), "n": ("2n", p["n_total"])}, p["Fv"] / 1e3, "kN", 3))
    resist = _resistances_ancrage(p, meth)
    m_ecrit = bool(p["partage"]) and not ou_pl            # (le bras m, déjà écrit avec le partage des ancrages)
    p, flexion = fx["flexion"], []
    if ou_pl and p.get("m", 0) > 0:                       # la platine gouverne ailleurs que ses ancrages : SA ligne Z (et son bras, arrachée)
        flexion = [_Z(p)] + (_levier(p, meth)[:1] if p["N"] < 0 else [])
    if p.get("m", 0) > 0:
        if (p["N"] >= 0 or p["ailes"]) and not m_ecrit:                    # (déjà écrit avec le levier d'une platine arrachée de face)
            flexion.append(_bras("m", "ex/2 - hp/2", {"ex": _s("e_x", p["ex"]), "hp": ("h_p", p["hp"])}, p, p["m"]))
        flexion.append(Sub("b_eff", "min(lp, n*min(2*pi*m, 4*m + 1.25*e))", {"lp": _s("l_p", p["lp"]), "n": _n_t(p), "m": ("m", p["m"]), "e": _s("e", p["e_bord"])}, p["b_eff"], "mm", 1))
        flexion.append(Sub("M_p", "Z*m/1000", {"Z": ("Z", p["Z"] / 1e3), "m": ("m", p["m"])}, p["Mp"] / 1e6, "kN·m", 4))
        flexion.append(Sub("σ_p", "6*Mp*1e6/(b*tp**2)", {"Mp": ("M_p", p["Mp"] / 1e6), "b": ("b_eff", p["b_eff"]), "tp": _s("t_p", p["tp"])}, p["sigma_p"], "N/mm²", 1))
        if p["ailes"]:
            # (audit du 23/12/2026, CORN-01) les ailes de la platine, tordues par M/2 chacune et fléchies par N_t/2 ; même limite que
            # σ_p : le taux est celui de la plus grande des deux
            num, termes = _moment_ailes(p)
            flexion.append(Sub("σ_ailes", f"{num}/(bp*tp**2)", {**termes, "bp": _s("b_p", p["bp"]), "tp": _s("t_p", p["tp"])}, p["sigma_ailes"], "N/mm²", 1))
        flexion.append(Sub("t_p", "", {}, p["tp"], "mm", EC.decimales(p["tp"])))
        flexion.append(_t_req(res, p))
        flexion.append(_taux_platine(res, p))
    titre = PLATINE_FLEXION
    if p["ailes"]:
        titre += ", ailes en torsion" if p["N"] >= 0 else ", ailes en flexion et torsion" if p["M"] > 0 else " (de face, ailes)"
    return _bloc(cas, None, [(ANCRAGES_EFFORTS + ou_an, efforts), (ANCRAGES_RESISTANCES, resist), (titre + ou_pl, flexion)])


def _taux_platine(res: Dict, p: Dict) -> Sub:
    """Le taux de la platine : la plus grande de ses contraintes (de face σ_p, ses ailes σ_ailes) sur leur limite commune."""
    nom, sym, sigma = ("η_ailes", "σ_ailes", p["sigma_ailes"]) if p.get("ailes_gouvernent") else ("η_p", "σ_p", p["sigma_p"])
    return Sub(nom, "sp/lim", {"sp": (sym, _arr(sigma, 1)), "lim": (_sym_lim(res), p["lim_sigma"])}, p["taux_platine"], "", -1)


def _resistances_ancrage(p: Dict, meth: Dict) -> List[Sub]:
    """F_t,Rd et F_v,Rd (boulon) ou N_Rd et V_Rd (cheville), divisées par γ_F en ELS, l'interaction et le taux de traction."""
    gF = p["gamma_F"]
    out = []
    if "As" in p:
        gM2 = float(meth.get("gamma_M2") or 1.25)
        if gF != 1.0:
            out.append(Sub("F_t,Rd/γ_F", "0.9*fub*As/gM2/gF/1000", {"fub": ("f_ub", p["fub"]), "As": ("A_s", p["As"]), "gM2": _s("γ_M2", gM2), "gF": _s("γ_F", gF)}, p["FtRd"] / 1e3, "kN", 2))
            out.append(Sub("F_v,Rd/γ_F", "av*fub*As/gM2/gF/1000", {"av": ("α_v", p["av"]), "fub": ("f_ub", p["fub"]), "As": ("A_s", p["As"]), "gM2": _s("γ_M2", gM2), "gF": _s("γ_F", gF)}, p["FvRd"] / 1e3, "kN", 2))
        else:
            out.append(Sub("F_t,Rd", "0.9*fub*As/gM2/1000", {"fub": ("f_ub", p["fub"]), "As": ("A_s", p["As"]), "gM2": _s("γ_M2", gM2)}, p["FtRd"] / 1e3, "kN", 2))
            out.append(Sub("F_v,Rd", "av*fub*As/gM2/1000", {"av": ("α_v", p["av"]), "fub": ("f_ub", p["fub"]), "As": ("A_s", p["As"]), "gM2": _s("γ_M2", gM2)}, p["FvRd"] / 1e3, "kN", 2))
        out.append(Sub("η_inter", "Fv/FvRd + Ft/(1.4*FtRd)", {"Fv": ("F_v", p["Fv"] / 1e3), "FvRd": ("F_v,Rd", p["FvRd"] / 1e3), "Ft": ("F_t", p["Ft"] / 1e3), "FtRd": _rd("F_t,Rd", p, "FtRd")},
                       p["inter"], "", -1))
    else:
        if gF != 1.0:
            out.append(Sub("N_Rd/γ_F", "", {}, p["FtRd"] / 1e3, "kN", 2))
            out.append(Sub("V_Rd/γ_F", "", {}, p["FvRd"] / 1e3, "kN", 2))
        out.append(Sub("η_inter", "(Ft/NRd)**1.5 + (Fv/VRd)**1.5", {"Ft": ("F_t", p["Ft"] / 1e3), "NRd": _rd("N_Rd", p, "FtRd"), "Fv": ("F_v", p["Fv"] / 1e3), "VRd": _rd("V_Rd", p, "FvRd")},
                       p["inter"], "", -1))
    out.append(Sub("η_t", "Ft/FtRd", {"Ft": ("F_t", p["Ft"] / 1e3), "FtRd": _rd("F_t,Rd", p, "FtRd")}, p["taux_t"], "", -1))
    if p["Fv"] > 0:
        # (audit du 23/12/2026, CORN-12) le cisaillement se vérifie SEUL aussi (EN 1992-4 §7.2.2 ; EN 1993-1-8 Tab. 3.4) : il gouverne
        # une console courte ou un montant d'angle, et son taux était affiché sans une ligne qui le justifie
        out.append(Sub("η_v", "Fv/VRd", {"Fv": ("F_v", p["Fv"] / 1e3), "VRd": _rd("F_v,Rd" if "As" in p else "V_Rd", p, "FvRd")}, p["taux_v"], "", -1))
    return out


def _nom_T(p: Dict) -> str:
    """La traction de l'ancrage d'une platine latérale avant son levier : « T » quand le levier s'y ajoute, F_t même sinon."""
    return "T" if p["levier"]["Q"] > 0 else "F_t"


def _flexion_platine(res: Dict, p: Dict, bras: Optional[Sub], largeur_sym: str, largeur: float) -> List[Sub]:
    """m, b_eff, M_p, σ_p, t_p, t_req, η_p : la platine en console du nu du montant à la rangée tendue."""
    if p.get("m", 0) <= 0:
        return []
    out = [] if bras is None else [bras]                  # (None : déjà écrit avec le levier)
    out.append(Sub("b_eff", "min(lp, n*min(2*pi*m, 4*m + 1.25*e))", {"lp": _s(largeur_sym, largeur), "n": _n_t(p), "m": ("m", p["m"]), "e": _s("e", p["e_bord"])}, p["b_eff"], "mm", 1))
    # (CORN-18) à un angle, le côté de l'ancrage le plus tendu : n·F_t (= Z ailleurs), sans le levier, qui soulage la platine au nu
    traction = (("n*T", {"n": _n_t(p), "T": (_nom_T(p), p["T"] / 1e3)}) if p["My"] > 0 else ("Z", {"Z": ("Z", p["Z"] / 1e3)}))
    out.append(Sub("M_p", traction[0] + "*m/1000", {**traction[1], "m": ("m", p["m"])}, p["Mp"] / 1e6, "kN·m", 4))
    out.append(Sub("σ_p", "6*Mp*1e6/(b*tp**2)", {"Mp": ("M_p", p["Mp"] / 1e6), "b": ("b_eff", p["b_eff"]), "tp": _s("t_p", p["tp"])}, p["sigma_p"], "N/mm²", 1))
    out.append(Sub("t_p", "", {}, p["tp"], "mm", EC.decimales(p["tp"])))
    out.append(_t_req(res, p))
    out.append(Sub("η_p", "sp/lim", {"sp": ("σ_p", _arr(p["sigma_p"], 1)), "lim": (_sym_lim(res), p["lim_sigma"])}, p["taux_platine"], "", -1))
    return out


def _M_et_Z(p: Dict) -> List[Sub]:
    """Platine latérale : la traction Z de la rangée haute et, avec une charge verticale (cumul, cas 2), le moment M dont elle
    vient — sa part N_v·(t_p + h/2) : N_v agit dans l'axe du montant (audit du 23/12/2026, CORN-18)."""
    P = ("P", p["P"] / 1e3)
    M = Sub("M", ("P*yP/1000 + " if p["P"] > 0 else "") + "Nv*(tp + h/2)/1000",
            {"P": P, "yP": ("y_P", p["y_P"]), "Nv": ("N_v", p["N_v"] / 1e3), "tp": _s("t_p", p["tp"]), "h": ("h", p["h_post"])}, p["M"] / 1e6, "kN·m", 4)
    return ([M] if p["N_v"] > 0 else []) + [Sub("Z", "M*1e6/z/1000 + P/2", {"M": ("M", p["M"] / 1e6), "z": ("z", p["z"]), "P": P}, p["Z"] / 1e3, "kN", 3)]


def _F_t_laterale(p: Dict, meth: Dict) -> List[Sub]:
    """F_t en latérale ; à l'angle, le moment hors plan M_y = P₂·(t_p + h/2) y ajoute sa part (audit du 23/12/2026, CORN-18) ; puis le
    levier F_Q d'une platine qui plie (relecture du 24/12/2026 ; nul, il ne s'écrit pas)."""
    T, termes, levier, out = "Z/n", {"Z": ("Z", p["Z"] / 1e3), "n": _n_t(p)}, p["levier"]["Q"], []
    if p["My"] > 0:
        out.append(Sub("M_y", "P2*(tp + h/2)/1000", {"P2": ("P₂", p["P2"] / 1e3), "tp": _s("t_p", p["tp"]), "h": ("h", p["h_post"])}, p["My"] / 1e6, "kN·m", 4))
        T, termes = "Z/n + My*1000/(2*ey)", {**termes, "My": ("M_y", p["My"] / 1e6), "ey": _s("e_y", p["ey"])}
        if levier > 0:
            out.append(Sub("T", T, termes, p["T"] / 1e3, "kN", 3))
            T, termes = "T", {"T": ("T", p["T"] / 1e3)}
    if levier > 0:
        out += _levier(p, meth, T, termes)
        T, termes = T + " + Q", {**termes, "Q": ("F_Q", levier / 1e3)}
    return out + [Sub("F_t", T, termes, p["Ft"] / 1e3, "kN", 3)]


def _platine_laterale(res: Dict, p: Dict, meth: Dict) -> Dict:
    """La platine latérale : couple d'ancrages (z = e_x, Z = M/z + P/2), F_t, F_v (avec la part de
    torsion à l'angle), résistances et taux, la platine en console horizontale (m = e_y/2 − b/2 − 0,8·a·√2) ; les ancrages,
    puis la platine, chacun à SON montant et sous SON cas (audit du 23/12/2026, CORN-10)."""
    pl = res["fixation"]["flexion"]
    ou_an, ou_pl = _ou(res, p, pl)
    efforts = [Sub("z", "ex", {"ex": _s("e_x", p["ex"])}, p["z"], "mm", 1)] + _M_et_Z(p) + _F_t_laterale(p, meth)
    if p.get("Fv_tors", 0.0) > 0:
        efforts.append(Sub("F_v,tors", "P2*yP*r/Sr2", {"P2": ("P₂", p["P2"] / 1e3), "yP": ("y_P", p["y_P"]), "r": ("r", p["r_max"]), "Sr2": ("Σr²", p["r2"])}, p["Fv_tors"] / 1e3, "kN", 3))
        efforts.append(Sub("F_v", "V/n + Ft", {"V": ("V", p["V"] / 1e3), "n": ("2n", p["n_total"]), "Ft": ("F_v,tors", p["Fv_tors"] / 1e3)}, p["Fv"] / 1e3, "kN", 3))
    else:
        efforts.append(Sub("F_v", "V/n", {"V": ("V", p["V"] / 1e3), "n": ("2n", p["n_total"])}, p["Fv"] / 1e3, "kN", 3))
    bras = _bras("m", "ey/2 - b/2", {"ey": _s("e_y", pl["ey"]), "b": ("b", pl["b_post"])}, pl, pl["m"])
    if pl["levier"]["Q"] > 0 and not ou_pl:
        bras = None                                          # (déjà écrit avec le levier)
    ses_efforts = _M_et_Z(pl) + (_F_t_laterale(pl, meth)[:2] if pl["My"] > 0 else []) if ou_pl else []
    return _bloc(p.get("cas_charge", ""), None, [(ANCRAGES_EFFORTS + ou_an, efforts), (ANCRAGES_RESISTANCES, _resistances_ancrage(p, meth)),
                                                 (PLATINE_FLEXION + ou_pl, ses_efforts + _flexion_platine(res, pl, bras, "b_p", p["bp"]))])


def soudure(res: Dict) -> Dict[str, List[Sub]]:
    s = (res.get("fixation") or {}).get("soudure")
    if not s:
        return {"groupe": [], "point": [], "critere": []}
    return FOS.toutes(s["res"])


def toutes(res: Dict) -> Dict:
    """Tous les blocs : montant (ou console), lisse, barre, platine, soudure."""
    return {"montant": montant(res), "console": console(res), "lisse": lisse(res), "barre": barre(res), "platine": platine(res),
            "soudure": soudure(res)}


def cle_methode(res: Dict) -> str:
    return "eurocode" if res["methode"].get("mode") == ME.EUROCODE else "els"
