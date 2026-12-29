# -*- coding: utf-8 -*-
# ============================================================
#  export_pdf.py — Note de calcul PDF (poutre béton armé) : le CALCUL de la planche
#
#  Ce fichier ne dessine rien. Il lit les valeurs d'une poutre (les clés « b<i>_… » et « b<i>_sec<j>_… » que
#  api_web/poutre_streamlit.valeurs écrit depuis l'état du site), refait le calcul de chaque section
#  (_compute_section) et rend, par section, ce que la mise en page transcrit sans rien recalculer
#  (_collecter_resultats → ndc_pdf.data.construire_sections). Le site assemble la note lui-même
#  (api_web/note_poutre.py) ; generer_rapport_pdf est l'ancienne entrée, que seules des suites appellent encore.
#
#  (29/12/2026, migration vers le seul site, étape 5) L'ancienne mise en page est retirée : les formules
#  vectorielles (T, Frac, Sqrt, Formula…), la coupe SectionDrawing, les blocs carac / recap / b_haut / b_arm /
#  b_shear, la garde _cover, _build_story, NoteDoc et la palette. Depuis la mise en page ndc_pdf (version 3.0),
#  plus rien ne les appelait. Le calcul n'a pas changé d'un caractère ; son histoire (2.20 → 2.39) est dans git.
# ============================================================

import math
import os
import tempfile
from datetime import datetime

MAX_LITS = 4


# ============================================================
#  FORMAT NOMBRES (virgule décimale FR)
# ============================================================
def fn(x, nd=2):
    try:
        return f"{float(x):.{nd}f}".replace(".", ",")
    except Exception:
        return str(x)


# ============================================================
#  ACCÈS AUX VALEURS (mêmes clés que poutre.py 2.32)
# ============================================================
def _g(values, key, default=None):
    return values.get(key, default)


def KB(base, bid):
    return f"b{bid}_{base}"


def KS(base, bid, sid):
    return f"b{bid}_sec{sid}_{base}"


def _bar_area_mm2(d):
    return math.pi * (d / 2.0) ** 2


def _brins_from_type(t):
    t = str(t)
    if "3 brins" in t:
        return 3
    if "pingle" in t or "1 brin" in t:
        return 1
    return 2


def _round_up_to_half_cm(x):
    try:
        return math.ceil(float(x) * 2.0) / 2.0
    except Exception:
        return x


def _get_fyk(values, bid):
    try:
        cur = int(float(_g(values, KB("fyk", bid), 500)))
    except Exception:
        cur = 500
    if cur not in (400, 500):
        cur = 500
    return float(cur), str(cur)


def _get_gamma_s(values):
    """Coefficient acier γs (fyd = fyk / γs), défaut 1,5 — identique à poutre.py."""
    try:
        gs = float(_g(values, "gamma_s", 1.5) or 1.5)
    except Exception:
        gs = 1.5
    return gs if gs > 0 else 1.5


def _stirrup_diam_mm(values, bid, sid):
    """Ø étrier (mm) lu dans la config des étriers de la section (Ø max)."""
    n_lines = max(1, int(_g(values, KS("shear_n_lines", bid, sid), 1) or 1))
    diams = []
    for i in range(n_lines):
        try:
            diams.append(float(_g(values, KS(f"shear_line{i}_d", bid, sid), 8) or 8))
        except Exception:
            pass
    return max(diams) if diams else 8.0


def _get_nlits(values, bid, sid, which):
    try:
        nl = int(_g(values, KS(f"nlits_{which}", bid, sid), 1) or 1)
    except Exception:
        nl = 1
    return max(1, min(MAX_LITS, nl))


def _lit_bars(values, bid, sid, which, i):
    if i == 1:
        n = int(_g(values, KS(f"n_as_{which}", bid, sid), 2) or 2)
        d = int(_g(values, KS(f"ø_as_{which}", bid, sid), 16) or 16)
    else:
        n = int(_g(values, KS(f"n_as_{which}_l{i}", bid, sid), 2) or 2)
        d = int(_g(values, KS(f"ø_as_{which}_l{i}", bid, sid), 16) or 16)
    return n, d


def _auto_dist_lit(values, bid, sid, which, i):
    """Réplique _auto_dist_lit de poutre.py 2.32."""
    if i == 1:
        enrob_beton = float(_g(values, KB("enrobage_beton", bid), 3.0) or 3.0)
        d_etrier = _stirrup_diam_mm(values, bid, sid)
        jeu1 = float(_g(values, "jeu_enrobage_cm", 0.0) or 0.0)
        _, d1 = _lit_bars(values, bid, sid, which, 1)
        return (enrob_beton
                + _round_up_to_half_cm(d_etrier / 10.0 + d1 / 20.0)
                + jeu1)
    prev = _dist_lit(values, bid, sid, which, i - 1)
    _, d_prev = _lit_bars(values, bid, sid, which, i - 1)
    _, d_i = _lit_bars(values, bid, sid, which, i)
    jeuL = float(_g(values, "jeu_entre_lits_cm", 1.0) or 0.0)
    return (prev
            + _round_up_to_half_cm(d_prev / 20.0)
            + jeuL
            + _round_up_to_half_cm(d_i / 20.0))


def _dist_keys(bid, sid, which, i):
    if i == 1:
        return KS(f"enrob_calc_{which}", bid, sid), KS(f"enrob_calc_{which}_override", bid, sid)
    return KS(f"dist_{which}_l{i}", bid, sid), KS(f"dist_{which}_l{i}_override", bid, sid)


def _dist_lit(values, bid, sid, which, i):
    """Distance axe lit i effective (override compris)."""
    key_val, key_ovr = _dist_keys(bid, sid, which, i)
    auto = _auto_dist_lit(values, bid, sid, which, i)
    if bool(_g(values, key_ovr, False)):
        try:
            return float(_g(values, key_val, auto) or auto)
        except Exception:
            return float(auto)
    return float(auto)


def _layers_geometry(values, bid, sid, which):
    """As_total (mm²), e_cdg (cm, parement->c.d.g.), liste de lits, detail.
    Si un yG manuel est saisi dans l'application (clé ycdg_*), il
    remplace la valeur calculée — cohérent avec poutre.py."""
    nl = _get_nlits(values, bid, sid, which)
    lits = []
    As_tot = 0.0
    somme = 0.0
    parts = []
    for i in range(1, nl + 1):
        n, d = _lit_bars(values, bid, sid, which, i)
        e = _dist_lit(values, bid, sid, which, i)
        As_i = n * _bar_area_mm2(d)
        As_tot += As_i
        somme += As_i * e
        lits.append({"i": i, "n": n, "d": d, "e": e, "As": As_i})
        parts.append(f"{n}\u00d8{d}")
    e_cdg = (somme / As_tot) if As_tot > 0 else _dist_lit(values, bid, sid, which, 1)
    # yG imposé uniquement si l'utilisateur a désactivé le mode auto.
    if not bool(_g(values, KS(f"ycdg_auto_{which}", bid, sid), False)):
        raw = str(_g(values, KS(f"ycdg_{which}", bid, sid), "") or "").strip()
        if raw:
            try:
                v = float(raw.replace(",", "."))
                if v > 0:
                    e_cdg = v
            except Exception:
                pass
    return {"As": As_tot, "e_cdg": e_cdg, "lits": lits, "detail": " + ".join(parts), "nl": nl}


def _shear_lines(values, bid, sid):
    n_lines = max(1, int(_g(values, KS("shear_n_lines", bid, sid), 1) or 1))
    prefix = "shear_line"
    Ast = 0.0; parts = []; groups = []
    for i in range(n_lines):
        typ = str(_g(values, KS(f"{prefix}{i}_type", bid, sid), "Étriers (2 brins)"))
        # 'Nbr. cadres' n'existe plus (1 ligne = 1 étrier) ; lecture avec
        # défaut 1 conservée pour compat d'anciens fichiers non migrés.
        n_c = int(_g(values, KS(f"{prefix}{i}_n", bid, sid), 1) or 1)
        diam = float(_g(values, KS(f"{prefix}{i}_d", bid, sid), 8) or 8)
        try:
            frm = int(float(_g(values, KS(f"{prefix}{i}_from", bid, sid), 0) or 0)) or None
        except Exception:
            frm = None
        try:
            to = int(float(_g(values, KS(f"{prefix}{i}_to", bid, sid), 0) or 0)) or None
        except Exception:
            to = None
        brins = _brins_from_type(typ)
        base = "Épingle" if brins == 1 else "Étrier"   # libellé clair, normalisé
        Ast += n_c * brins * _bar_area_mm2(diam)
        parts.append((f"{n_c}\u00d7 " if n_c > 1 else "") + f"{base} \u00d8{int(diam)}")
        for _ in range(max(1, n_c)):
            groups.append({"type": typ, "d": int(diam), "brins": brins, "from": frm, "to": to})
    return Ast, " + ".join(parts), groups


def _first_stirrup(values, bid, sid):
    typ = str(_g(values, KS("shear_line0_type", bid, sid), "Étriers (2 brins)"))
    diam = int(float(_g(values, KS("shear_line0_d", bid, sid), 8) or 8))
    return {"type": typ, "d": diam, "brins": _brins_from_type(typ)}


# ============================================================
#  TAUX D'ARMATURE GLOBAL DE LA POUTRE (v2.39)
#  Exporté dans le PDF UNIQUEMENT si l'option "Envoyer dans la note
#  de calcul" (taux_arm_pdf) est activée. Mêmes formules que poutre.py
#  (_section_poids_vol / _taux_armature_global). Pas de TA par section.
# ============================================================
RHO_ACIER = 7850.0  # kg/m³


def _masse_lin_kg_m(d_mm):
    """Masse linéique d'une barre (kg/m) : ρ·π·d²/4."""
    return RHO_ACIER * math.pi * (float(d_mm) / 1000.0) ** 2 / 4.0


def _section_poids_vol(values, bid, sid):
    """(poids acier majoré kg/m, volume béton m³/m) d'une section."""
    b = float(_g(values, KB("b", bid), 20))
    h = float(_g(values, KB("h", bid), 40))
    enrob = float(_g(values, KB("enrobage_beton", bid), 3.0) or 3.0)
    maj = float(_g(values, "taux_arm_major_pct", 5.0) or 0.0)
    retour = float(_g(values, "taux_retour_etrier_cm", 10.0) or 0.0)

    poids = 0.0
    # longitudinales : 1 m par barre au mètre courant
    for which in ("inf", "sup"):
        nl = _get_nlits(values, bid, sid, which)
        for i in range(1, nl + 1):
            n, dmm = _lit_bars(values, bid, sid, which, i)
            poids += n * 1.0 * _masse_lin_kg_m(dmm)

    # transversales : n_par_m = 100 / pas
    pas = float(_g(values, KS("shear_pas", bid, sid), 30.0) or 30.0)
    n_par_m = (100.0 / pas) if pas > 0 else 0.0
    n_lines = max(1, int(_g(values, KS("shear_n_lines", bid, sid), 1) or 1))
    n1, d1 = _lit_bars(values, bid, sid, "inf", 1)
    d_et_max = _stirrup_diam_mm(values, bid, sid)
    inset = enrob + d_et_max / 10.0 + d1 / 20.0
    xs = [inset + (b - 2 * inset) * k / (n1 - 1) for k in range(n1)] if n1 > 1 else [b / 2.0]
    for i in range(n_lines):
        typ = str(_g(values, KS(f"shear_line{i}_type", bid, sid), "Étrier"))
        dmm = float(_g(values, KS(f"shear_line{i}_d", bid, sid), 10) or 10)
        try:
            f = int(float(_g(values, KS(f"shear_line{i}_from", bid, sid), 1) or 1))
        except Exception:
            f = 1
        try:
            t = int(float(_g(values, KS(f"shear_line{i}_to", bid, sid), f) or f))
        except Exception:
            t = f
        f = max(1, min(n1, f)); t = max(1, min(n1, t))
        if f > t:
            f, t = t, f
        if _brins_from_type(typ) == 1:
            L_un_cm = ((h - 2 * enrob) if f == t else abs(xs[t - 1] - xs[f - 1])) + 2 * retour
        else:
            w_ext = ((b - 2 * enrob) if (f <= 1 and t >= n1)
                     else (abs(xs[t - 1] - xs[f - 1]) + d1 / 10.0 + 2 * dmm / 10.0))
            L_un_cm = 2 * (w_ext + (h - 2 * enrob)) + 2 * retour
        poids += n_par_m * (L_un_cm / 100.0) * _masse_lin_kg_m(dmm)

    # armatures de peau
    t_d = float(_g(values, "techno_d_mm", 10) or 10)
    t_smax = float(_g(values, "techno_s_max_cm", 30.0) or 30.0)
    d_vert = h - _dist_lit(values, bid, sid, "inf", 1) - _dist_lit(values, bid, sid, "sup", 1)
    if t_smax > 0 and d_vert > t_smax:
        n_side = max(0, int(math.ceil(d_vert / t_smax)) - 1)
        poids += 2 * n_side * 1.0 * _masse_lin_kg_m(t_d)

    poids_maj = poids * (1.0 + maj / 100.0)
    vol = (b / 100.0) * (h / 100.0)
    return poids_maj, vol


def _taux_armature_global(values, beam, bid):
    """TA global de la poutre = Σ(poids_i·L_i) / Σ(vol_i·L_i), arrondi au
    palier supérieur. None si option PDF désactivée ou aucune longueur."""
    if not bool(_g(values, "taux_arm_pdf", False)):
        return None
    arrondi = max(1, int(_g(values, "taux_arrondi_kgm3", 5) or 5))
    num = 0.0
    den = 0.0
    any_len = False
    for s in beam.get("sections", []):
        sid = int(s["id"])
        L = float(_g(values, KS("longueur_m", bid, sid), 0.0) or 0.0)
        if L <= 0:
            continue
        any_len = True
        poids, vol = _section_poids_vol(values, bid, sid)
        num += poids * L
        den += vol * L
    if not any_len or den <= 0:
        return None
    return math.ceil((num / den) / arrondi) * arrondi


# ============================================================
#  CALCUL SECTION (fidèle à poutre.py 2.32)
# ============================================================
def _compute_section(values, beton_data, bid, sid):
    beton = str(_g(values, KB("beton", bid), "C30/37"))
    if beton not in beton_data:
        beton = list(beton_data.keys())[0]
    bd = beton_data[beton]
    fck_cube = bd["fck_cube"]
    alpha_b = bd["alpha_b"]
    fck_cyl = float(bd.get("fck", 0.8 * fck_cube) or (0.8 * fck_cube))

    fyk, mu_ref = _get_fyk(values, bid)
    gamma_s = _get_gamma_s(values)
    fyd = fyk / gamma_s

    mu_key = f"mu_a{mu_ref}"
    if mu_key not in bd:
        mu_key = "mu_a500" if "mu_a500" in bd else [k for k in bd if k.startswith("mu_a")][0]
    mu_val = bd[mu_key]

    b = float(_g(values, KB("b", bid), 20))
    h = float(_g(values, KB("h", bid), 40))
    enrob_beton = float(_g(values, KB("enrobage_beton", bid), 3.0) or 3.0)

    geo_inf = _layers_geometry(values, bid, sid, "inf")
    geo_sup = _layers_geometry(values, bid, sid, "sup")

    dist_l1_inf = _dist_lit(values, bid, sid, "inf", 1)
    dist_l1_sup = _dist_lit(values, bid, sid, "sup", 1)

    d_inf = h - geo_inf["e_cdg"]
    d_sup = h - geo_sup["e_cdg"]
    d_shear = h - min(dist_l1_inf, dist_l1_sup)
    d_calc_inf = max(d_inf, 0.1); d_calc_sup = max(d_sup, 0.1); d_calc_shear = max(d_shear, 0.1)
    geom_inf_ok = d_inf > 0; geom_sup_ok = d_sup > 0; geom_shear_ok = d_shear > 0

    # M_sup compte dès qu'il est > 0 (plus de case à cocher) ;
    # concept "effort tranchant réduit" supprimé.
    M_inf = float(_g(values, KS("M_inf", bid, sid), 0.0) or 0.0)
    M_sup = float(_g(values, KS("M_sup", bid, sid), 0.0) or 0.0)
    V = float(_g(values, KS("V", bid, sid), 0.0) or 0.0)
    has_Msup = M_sup > 0

    # Hauteur minimale de la poutre : famille la PLUS EXIGEANTE
    # (hᵤ,min(M) + son d₁) — même règle que poutre.py.
    def _hu_min(m):
        return math.sqrt((m * 1e6) / (alpha_b * b * 10 * mu_val)) / 10 if m > 0 else 0.0

    familles = [(M_inf, geo_inf["e_cdg"]), (M_sup, geo_sup["e_cdg"])]
    actives = [(m, e) for m, e in familles if m > 0]
    if actives:
        M_max, e_cdg_gov = max(actives, key=lambda f: _hu_min(f[0]) + f[1])
    else:
        M_max, e_cdg_gov = 0.0, geo_inf["e_cdg"]
    hmin = _hu_min(M_max)
    h_min_poutre = hmin + e_cdg_gov
    etat_h = "ok" if (h_min_poutre <= h) else "nok"

    # As,min : 3 critères (EC2 / plancher / 0,25·As,req opposé), h partout
    fctm = 0.30 * (fck_cyl ** (2.0 / 3.0)) if fck_cyl > 0 else 0.0
    As_min_ec = 0.26 * fctm / fyk * b * h * 1e2
    As_min_plancher = 0.0013 * b * h * 1e2
    As_min_base = max(As_min_ec, As_min_plancher)
    As_max = 0.04 * b * h * 1e2

    As_req_inf = (M_inf * 1e6) / (fyd * 0.9 * d_calc_inf * 10) if M_inf > 0 else 0.0
    As_req_sup = (M_sup * 1e6) / (fyd * 0.9 * d_calc_sup * 10) if M_sup > 0 else 0.0
    As_min_inf = max(As_min_base, 0.25 * As_req_sup)
    As_min_sup = max(As_min_base, 0.25 * As_req_inf)

    As_inf = geo_inf["As"]; As_sup = geo_sup["As"]
    etat_inf = "ok" if (geom_inf_ok and As_inf >= max(As_req_inf, As_min_inf) and As_inf <= As_max) else "nok"
    etat_sup = "ok" if (geom_sup_ok and As_sup >= max(As_req_sup, As_min_sup) and As_sup <= As_max) else "nok"

    tau_1 = 0.016 * fck_cube / 1.05
    tau_2 = 0.032 * fck_cube / 1.05
    tau_4 = 0.064 * fck_cube / 1.05

    def shear_need(tau):
        if tau <= tau_1:
            return "Pas besoin d'étriers", "ok", "tau_adm,I", tau_1
        if tau <= tau_2:
            return "Besoin d'étriers", "ok", "tau_adm,II", tau_2
        if tau <= tau_4:
            return "Barres inclinées + étriers", "warn", "tau_adm,IV", tau_4
        return "Section insuffisante", "nok", "tau_adm,IV", tau_4

    def build_shear(Vx):
        if Vx <= 0:
            return None
        tau = Vx * 1e3 / (0.75 * b * h * 100)
        besoin, etat_tau, nom_lim, tau_lim = shear_need(tau)
        Ast_e, summary, groups = _shear_lines(values, bid, sid)
        pas = float(_g(values, KS("shear_pas", bid, sid), 30.0) or 30.0)
        pas_th = Ast_e * fyd * (d_calc_shear * 10.0) / (Vx * 1e3) / 10.0 if Ast_e > 0 else 0.0
        s_max = min(0.75 * d_calc_shear, 30.0)
        pas_lim = min(pas_th, s_max) if pas_th > 0 else s_max
        etat_pas = "ok" if pas <= pas_lim else "nok"
        if not geom_shear_ok:
            etat_tau = "nok"; etat_pas = "nok"
        return {"tau": tau, "besoin": besoin, "etat_tau": etat_tau, "nom_lim": nom_lim,
                "tau_lim": tau_lim, "suf": "", "Ast": Ast_e, "summary": summary, "groups": groups,
                "pas": pas, "pas_th": pas_th, "s_max": s_max, "pas_lim": pas_lim,
                "etat_pas": etat_pas, "suf_pas": "", "V": Vx}

    shear = build_shear(V)

    # État global : inf. et sup. TOUJOURS pris en compte (comme dans l'app)
    states = [etat_h, etat_inf, etat_sup]
    if shear:
        states += [shear["etat_tau"], shear["etat_pas"]]
    etat_global = "nok" if any(s == "nok" for s in states) else ("warn" if any(s == "warn" for s in states) else "ok")

    return {
        "beton": beton, "fck": fck_cyl, "fck_cube": fck_cube, "alpha_b": alpha_b, "fctm": fctm,
        "fyk": fyk, "fyd": fyd, "gamma_s": gamma_s, "mu_ref": mu_ref, "mu": mu_val,
        "b": b, "h": h, "enrob_beton": enrob_beton,
        "ei": geo_inf["e_cdg"], "es": geo_sup["e_cdg"],
        "dist_l1_inf": dist_l1_inf, "dist_l1_sup": dist_l1_sup,
        "di": d_inf, "ds": d_sup, "dsh": d_shear,
        "M_inf": M_inf, "M_sup": M_sup, "V": V,
        "has_Msup": has_Msup,
        "M_max": M_max, "hmin": hmin, "etat_h": etat_h,
        "e_cdg_gov": e_cdg_gov, "h_min_poutre": h_min_poutre,
        "As_min_ec": As_min_ec, "As_min_plancher": As_min_plancher, "As_max": As_max,
        "As_req_inf": As_req_inf, "As_req_sup": As_req_sup,
        "As_min_inf": As_min_inf, "As_min_sup": As_min_sup,
        "geo_inf": geo_inf, "geo_sup": geo_sup,
        "As_inf": As_inf, "As_sup": As_sup, "etat_inf": etat_inf, "etat_sup": etat_sup,
        "shear": shear, "etat_global": etat_global,
        "techno": {
            "d": float(_g(values, "techno_d_mm", 10) or 10),
            "s_max": float(_g(values, "techno_s_max_cm", 30) or 30),
        },
    }


def stirrups_for(R, values, bid, sid):
    """Toutes les lignes étriers/épingles avec leur position (dessin)."""
    Sh = R.get("shear")
    groups = (Sh or {}).get("groups")
    if not groups:
        fs = _first_stirrup(values, bid, sid)
        groups = [{"type": fs["type"], "d": fs["d"], "brins": fs["brins"], "from": None, "to": None}]
    return groups


# ============================================================
#  API PRINCIPALE — mise en page ndc_pdf (v3.0)
# ============================================================
# Avertissements de débordement de la dernière génération (points hors
# page par planche). Liste vide = rien ne déborde.
DERNIERS_AVERTISSEMENTS = []


def _style_ndc(n_cols=2):
    """Palette 01_encre de la maquette ; n_cols=3 est le remède prescrit
    quand une planche déborde (jamais la réduction du corps de texte)."""
    from ndc_pdf.styles import Encre
    s = Encre()
    if n_cols != 2:
        s.n_cols = n_cols
    return s


def _peau_bars(R):
    """Armatures de peau (paramètres techno) : mêmes règles que le dessin
    de l'application et _section_poids_vol — n = ceil(d_vert/s_max) − 1
    par face latérale, réparties entre les axes des lits 1. Renvoie
    None ou {d (mm), ys (cm depuis le bas), n}."""
    techno = R.get("techno") or {}
    t_d = float(techno.get("d", 10) or 10)
    t_smax = float(techno.get("s_max", 30) or 30)
    e_inf1 = R["geo_inf"]["lits"][0]["e"]
    e_sup1 = R["geo_sup"]["lits"][0]["e"]
    d_vert = R["h"] - e_inf1 - e_sup1
    if t_smax <= 0 or d_vert <= t_smax:
        return None
    n_int = int(math.ceil(d_vert / t_smax))
    n_peau = max(0, n_int - 1)
    if n_peau == 0:
        return None
    step = d_vert / n_int
    return {"d": t_d, "n": n_peau,
            "ys": [e_inf1 + k * step for k in range(1, n_peau + 1)]}


def _collecter_resultats(beams, values, beton_data):
    """Payloads NEUTRES pour ndc_pdf.data : un par section, dans l'ordre
    des planches. Toute la vérité vient de _compute_section (fidèle à
    poutre.py) — la mise en page transcrit, elle ne recalcule rien."""
    out = []
    for b in beams:
        bid = int(b["id"])
        nom_poutre = str(_g(values, f"meta_beam_nom_{bid}", b.get("nom", f"Poutre {bid}")))
        ta = _taux_armature_global(values, b, bid)
        for sec in b.get("sections", []):
            sid = int(sec["id"])
            raw = str(_g(values, f"meta_b{bid}_nom_{sid}", sec.get("nom", f"Section {sid}")))
            snom = raw if raw.strip().lower().startswith("section") else f"Section {raw}"
            R = _compute_section(values, beton_data, bid, sid)
            out.append(dict(
                poutre=nom_poutre, section=snom, R=R,
                stirrups=stirrups_for(R, values, bid, sid),
                peau=_peau_bars(R),
                ta_global=ta,
            ))
    return out


def generer_rapport_pdf(beams, values, beton_data, infos=None, output_path=None):
    """Note de calcul complète : garde portrait + une planche paysage par
    section. Signature et retour inchangés (appelée par poutre.py)."""
    global DERNIERS_AVERTISSEMENTS
    from ndc_pdf import data as ndc_data

    infos = infos or {}
    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".pdf", prefix="note_poutre_")
        os.close(fd)

    resultats = _collecter_resultats(beams, values, beton_data)
    doc_meta = ndc_data.construire_doc(
        infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    sections = ndc_data.construire_sections(resultats)

    d = _style_ndc(2).build(output_path, sections=sections, doc=doc_meta)
    if d.warnings:
        d = _style_ndc(3).build(output_path, sections=sections, doc=doc_meta)
    d.save()
    DERNIERS_AVERTISSEMENTS = list(d.warnings)
    return output_path
