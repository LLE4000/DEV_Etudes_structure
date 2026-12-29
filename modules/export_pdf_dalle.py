# -*- coding: utf-8 -*-
# ============================================================
#  export_pdf_dalle.py — Note de calcul PDF (dalle béton armé) : le CALCUL de la planche
#
#  Ce fichier ne dessine rien. Il lit les valeurs d'une dalle (les clés « dal<i>_… » et « dal<i>_sec<j>_… » que
#  api_web/note_dalle.valeurs écrit depuis l'état du site), refait le calcul de chaque section par DIRECTION
#  (X, Y : _compute_section) et rend, par section, ce que la mise en page transcrit sans rien recalculer
#  (_collecter_resultats → ndc_pdf.data.construire_sections_dalle). Le site assemble la note lui-même
#  (api_web/note_dalle.py) ; generer_rapport_pdf est l'ancienne entrée, que seules des suites appellent encore.
#
#  Les armatures sont posées par COUCHES (treillis et/ou barres Ø/esp., base + renforts) : sections en mm²/m,
#  rapportées à la largeur de la bande. La base des treillis est beton/treillis.py, celle du moteur des dalles.
#
#  (29/12/2026, migration vers le seul site, étape 5) L'ancienne mise en page est retirée — la coupe SlabDrawing,
#  les blocs carac / recap / b_haut / b_arm, la garde _cover, _build_story : depuis la mise en page ndc_pdf
#  (version 2.0), plus rien ne les appelait — et avec elle la seconde table des treillis (modules/treillis.py),
#  que ce fichier était le dernier à lire. Le calcul n'a pas changé d'un caractère.
# ============================================================

import math
import os
import tempfile

from beton import treillis as TRD
# les lectures communes aux deux notes (la poutre les porte) : l'écriture d'un nombre, l'arrondi, γs
from modules.export_pdf import fn, _round_up_to_half_cm, _g, _get_gamma_s

MAX_COUCHES = 4


# ============================================================
#  ACCÈS AUX VALEURS (mêmes clés que dalle.py 1.0)
# ============================================================
def KD(base, did):
    return f"dal{did}_{base}"


def KS(base, did, sid):
    return f"dal{did}_sec{sid}_{base}"


def _get_fyk(values, did):
    try:
        cur = int(float(_g(values, KD("fyk", did), 500)))
    except Exception:
        cur = 500
    if cur not in (400, 500):
        cur = 500
    return float(cur), str(cur)


def _get_ncouches(values, did, sid, which):
    try:
        nc = int(_g(values, KS(f"ncouches_{which}", did, sid), 1) or 1)
    except Exception:
        nc = 1
    return max(1, min(MAX_COUCHES, nc))


def _couche_data(values, did, sid, which, i):
    """(type, désignation treillis, Ø barres, esp barres, nombre) de la
    couche i — mêmes règles que dalle.py (« n barres » = nombre posé
    dans la bande)."""
    typ = str(_g(values, KS(f"arm_type_{which}_c{i}", did, sid),
                 "Treillis" if i == 1 else "Barres"))
    if typ not in ("Treillis", "Barres", "n barres"):
        typ = "Treillis"
    des = str(_g(values, KS(f"treillis_{which}_c{i}", did, sid), TRD.TREILLIS_DEFAUT))
    try:
        d = int(float(_g(values, KS(f"ø_barres_{which}_c{i}", did, sid), 12) or 12))
    except Exception:
        d = 12
    try:
        esp = float(_g(values, KS(f"esp_barres_{which}_c{i}", did, sid), 150) or 150)
    except Exception:
        esp = 150.0
    try:
        n = int(float(_g(values, KS(f"n_barres_{which}_c{i}", did, sid), 3) or 3))
    except Exception:
        n = 3
    return typ, des, d, esp, max(1, n)


def _couche_as_per_m(values, did, sid, which, i):
    typ, des, d, esp, n = _couche_data(values, did, sid, which, i)
    if typ == "Treillis":
        return TRD.as_treillis_mm2_m(des)
    if typ == "n barres":
        b = float(_g(values, KD("b", did), 100) or 100)
        return n * (math.pi * d * d / 4.0) / max(0.01, b / 100.0)
    return TRD.as_barres_mm2_m(d, esp)


def _couche_diam_mm(values, did, sid, which, i):
    typ, des, d, esp, n = _couche_data(values, did, sid, which, i)
    if typ == "Treillis":
        t = TRD.parse_designation(des)
        return float(t[0]) if t else 10.0
    return float(d)


def _couche_esp_mm(values, did, sid, which, i):
    """Espacement des fils/barres porteurs (mm) — sert au dessin."""
    typ, des, d, esp, n = _couche_data(values, did, sid, which, i)
    if typ == "Treillis":
        t = TRD.parse_designation(des)
        return float(t[2]) if t else 100.0
    return float(esp) if esp > 0 else 100.0


def _couche_n_barres(values, did, sid, which, i):
    """Nombre de barres si la couche est « n barres », sinon 0 (le dessin
    répartit alors à l'espacement)."""
    typ, des, d, esp, n = _couche_data(values, did, sid, which, i)
    return n if typ == "n barres" else 0


def _couche_label(values, did, sid, which, i):
    """'Treillis 10/10/100/100', 'Ø12/150' ou '3 Ø12' (libellé compact)."""
    typ, des, d, esp, n = _couche_data(values, did, sid, which, i)
    if typ == "Treillis":
        return f"Treillis {des}"
    if typ == "n barres":
        return f"{n} Ø{d}"
    esp_txt = f"{esp:.0f}" if abs(esp - round(esp)) < 1e-9 else fn(esp, 1)
    return f"Ø{d}/{esp_txt}"


def _couche_valeur(values, did, sid, which, i):
    """Valeur seule pour la légende de la coupe : '10/10/100/100',
    'Ø12/150' ou '3 Ø12'."""
    typ, des, d, esp, n = _couche_data(values, did, sid, which, i)
    if typ == "Treillis":
        return des
    if typ == "n barres":
        return f"{n} Ø{d}"
    esp_txt = f"{esp:.0f}" if abs(esp - round(esp)) < 1e-9 else fn(esp, 1)
    return f"Ø{d}/{esp_txt}"


def _auto_dist_couche(values, did, sid, which, i):
    """Distance d'axe automatique de la couche i (cm) — même formule que
    dalle.py : enrobage + demi-Ø arrondi au 0,5 cm sup. + jeu premier lit."""
    enrob_beton = float(_g(values, KD("enrobage_beton", did), 3.0) or 3.0)
    jeu1 = float(_g(values, "jeu_enrobage_cm", 0.0) or 0.0)
    d = _couche_diam_mm(values, did, sid, which, i)
    return enrob_beton + _round_up_to_half_cm(d / 20.0) + jeu1


def _dist_couche_eff(values, did, sid, which, i):
    """Distance d'axe EFFECTIVE (cm) : la saisie de la colonne
    « Dist. axe » quand elle est active et valide, sinon l'automatique —
    même règle que dalle.py._dist_couche_eff."""
    auto = _auto_dist_couche(values, did, sid, which, i)
    if bool(_g(values, KS(f"dist_auto_{which}_c{i}", did, sid), True)):
        return auto
    raw = str(_g(values, KS(f"dist_axe_{which}_c{i}", did, sid), "") or "").strip()
    try:
        v = float(raw.replace(",", "."))
        return v if v > 0 else auto
    except Exception:
        return auto


def _layers_geometry(values, did, sid, which):
    """As total (bande), As mm²/m, e_cdg, liste de couches, detail —
    yG manuel pris en compte comme dans dalle.py."""
    b = float(_g(values, KD("b", did), 100))
    nc = _get_ncouches(values, did, sid, which)
    couches = []
    As_pm_tot = 0.0
    somme = 0.0
    parts = []
    for i in range(1, nc + 1):
        typ, des, d, esp, n = _couche_data(values, did, sid, which, i)
        As_pm = _couche_as_per_m(values, did, sid, which, i)
        e = _dist_couche_eff(values, did, sid, which, i)
        As_pm_tot += As_pm
        somme += As_pm * e
        couches.append({
            "i": i, "typ": typ, "des": des, "d": _couche_diam_mm(values, did, sid, which, i),
            "esp": _couche_esp_mm(values, did, sid, which, i),
            "n": _couche_n_barres(values, did, sid, which, i),
            "As_pm": As_pm, "e": e,
            "label": _couche_label(values, did, sid, which, i),
            "valeur": _couche_valeur(values, did, sid, which, i),
        })
        parts.append(_couche_label(values, did, sid, which, i))
    e_cdg = (somme / As_pm_tot) if As_pm_tot > 0 else _dist_couche_eff(values, did, sid, which, 1)
    # yG imposé uniquement si l'utilisateur a désactivé le mode auto.
    if not bool(_g(values, KS(f"ycdg_auto_{which}", did, sid), False)):
        raw = str(_g(values, KS(f"ycdg_{which}", did, sid), "") or "").strip()
        if raw:
            try:
                v = float(raw.replace(",", "."))
                if v > 0:
                    e_cdg = v
            except Exception:
                pass
    As_tot = As_pm_tot * (b / 100.0)
    return {"As": As_tot, "As_pm": As_pm_tot, "e_cdg": e_cdg, "couches": couches,
            "detail": " + ".join(parts), "nc": nc}


# ============================================================
#  CALCUL SECTION (formules strictement identiques à export_pdf.py —
#  seule la géométrie des armatures provient des couches)
# ============================================================
DIR_KEYS = ("x", "y")


def _gm(values, key_new, key_old, default):
    """Lecture avec repli v1 : la clé v2 d'abord, sinon l'ancienne."""
    if key_new in values:
        return values[key_new]
    return values.get(key_old, default)


def _layers_geometry_v2(values, did, sid, which):
    """Géométrie d'une face-direction, avec repli v1 : si les clés v2
    (« inf_x ») sont absentes mais que les clés v1 (« inf ») existent,
    la direction X reprend l'ancien contenu — même règle que la
    migration de dalle.py."""
    if which.endswith("_x") and KS(f"ncouches_{which}", did, sid) not in values:
        old = which[:-2]
        if KS(f"ncouches_{old}", did, sid) in values or \
                KS(f"arm_type_{old}_c1", did, sid) in values:
            return _layers_geometry(values, did, sid, old)
    return _layers_geometry(values, did, sid, which)


def _compute_section(values, beton_data, did, sid):
    beton = str(_g(values, KD("beton", did), "C30/37"))
    if beton not in beton_data:
        beton = list(beton_data.keys())[0]
    bd = beton_data[beton]
    fck_cube = bd["fck_cube"]
    alpha_b = bd["alpha_b"]
    fck_cyl = float(bd.get("fck", 0.8 * fck_cube) or (0.8 * fck_cube))

    fyk, mu_ref = _get_fyk(values, did)
    gamma_s = _get_gamma_s(values)
    fyd = fyk / gamma_s

    mu_key = f"mu_a{mu_ref}"
    if mu_key not in bd:
        mu_key = "mu_a500" if "mu_a500" in bd else [k for k in bd if k.startswith("mu_a")][0]
    mu_val = bd[mu_key]

    b = float(_g(values, KD("b", did), 100))
    h = float(_g(values, KD("h", did), 20))
    enrob_beton = float(_g(values, KD("enrobage_beton", did), 3.0) or 3.0)

    fctm = 0.30 * (fck_cyl ** (2.0 / 3.0)) if fck_cyl > 0 else 0.0
    As_min_ec = 0.26 * fctm / fyk * b * h * 1e2
    As_min_plancher = 0.0013 * b * h * 1e2
    As_min_base = max(As_min_ec, As_min_plancher)
    As_max = 0.04 * b * h * 1e2

    # --- une passe par direction : mêmes expressions que la v1, le
    #     critère 0,25·Aₛ,req vise la face opposée de la MÊME direction ---
    dirs = {}
    for dk in DIR_KEYS:
        geo_inf = _layers_geometry_v2(values, did, sid, f"inf_{dk}")
        geo_sup = _layers_geometry_v2(values, did, sid, f"sup_{dk}")

        d_inf = h - geo_inf["e_cdg"]
        d_sup = h - geo_sup["e_cdg"]
        d_calc_inf = max(d_inf, 0.1)
        d_calc_sup = max(d_sup, 0.1)
        geom_inf_ok = d_inf > 0
        geom_sup_ok = d_sup > 0

        M_inf = float(_gm(values, KS(f"M{dk}_inf", did, sid),
                          KS("M_inf", did, sid) if dk == "x" else "", 0.0) or 0.0)
        M_sup = float(_gm(values, KS(f"M{dk}_sup", did, sid),
                          KS("M_sup", did, sid) if dk == "x" else "", 0.0) or 0.0)

        As_req_inf = (M_inf * 1e6) / (fyd * 0.9 * d_calc_inf * 10) if M_inf > 0 else 0.0
        As_req_sup = (M_sup * 1e6) / (fyd * 0.9 * d_calc_sup * 10) if M_sup > 0 else 0.0
        As_min_inf = max(As_min_base, 0.25 * As_req_sup)
        As_min_sup = max(As_min_base, 0.25 * As_req_inf)

        As_inf = geo_inf["As"]; As_sup = geo_sup["As"]
        etat_inf = "ok" if (geom_inf_ok and As_inf >= max(As_req_inf, As_min_inf) and As_inf <= As_max) else "nok"
        etat_sup = "ok" if (geom_sup_ok and As_sup >= max(As_req_sup, As_min_sup) and As_sup <= As_max) else "nok"

        dirs[dk] = {
            "M_inf": M_inf, "M_sup": M_sup,
            "geo_inf": geo_inf, "geo_sup": geo_sup,
            "di": d_inf, "ds": d_sup,
            "As_req_inf": As_req_inf, "As_req_sup": As_req_sup,
            "As_min_inf": As_min_inf, "As_min_sup": As_min_sup,
            "As_inf": As_inf, "As_sup": As_sup,
            "etat_inf": etat_inf, "etat_sup": etat_sup,
            "geom_inf_ok": geom_inf_ok, "geom_sup_ok": geom_sup_ok,
        }

    # Direction principale : CHOIX de l'utilisateur (défaut Y — v2.1)
    principale = "x" if str(_g(values, KD("dir_principale", did), "Y")).upper() == "X" else "y"

    V = float(_g(values, KS("V", did, sid), 0.0) or 0.0)

    # Hauteur : famille la PLUS EXIGEANTE (hᵤ,min(M) + son d₁) — même
    # règle que dalle.py / predalle.py, aucune formule modifiée.
    familles = [(dirs["x"]["M_inf"], dirs["x"]["geo_inf"]["e_cdg"]),
                (dirs["x"]["M_sup"], dirs["x"]["geo_sup"]["e_cdg"]),
                (dirs["y"]["M_inf"], dirs["y"]["geo_inf"]["e_cdg"]),
                (dirs["y"]["M_sup"], dirs["y"]["geo_sup"]["e_cdg"])]

    def _hu_min(m):
        return math.sqrt((m * 1e6) / (alpha_b * b * 10 * mu_val)) / 10 if m > 0 else 0.0

    actives = [(m, e) for m, e in familles if m > 0]
    if actives:
        M_max, e_cdg_gov = max(actives, key=lambda f: _hu_min(f[0]) + f[1])
    else:
        M_max, e_cdg_gov = 0.0, familles[0][1]
    hmin = _hu_min(M_max)
    h_min_dalle = hmin + e_cdg_gov
    etat_h = "ok" if (h_min_dalle <= h) else "nok"

    etat_inf = "nok" if "nok" in (dirs["x"]["etat_inf"], dirs["y"]["etat_inf"]) else "ok"
    etat_sup = "nok" if "nok" in (dirs["x"]["etat_sup"], dirs["y"]["etat_sup"]) else "ok"

    tau_1 = 0.016 * fck_cube / 1.05
    tau_2 = 0.032 * fck_cube / 1.05
    tau_4 = 0.064 * fck_cube / 1.05

    def build_shear(Vx):
        """v2.1 : une dalle ne reçoit pas d'étriers — la vérification se
        réduit à τ ≤ τ_adm,I (seuil « pas besoin d'étriers » existant)."""
        if Vx <= 0:
            return None
        tau = Vx * 1e3 / (0.75 * b * h * 100)
        etat_tau = "ok" if tau <= tau_1 else "nok"
        return {"tau": tau, "tau_adm": tau_1, "etat_tau": etat_tau, "V": Vx}

    shear = build_shear(V)

    states = [etat_h, etat_inf, etat_sup]
    if shear:
        states.append(shear["etat_tau"])
    etat_global = "nok" if any(s == "nok" for s in states) else ("warn" if any(s == "warn" for s in states) else "ok")

    return {
        "beton": beton, "fck": fck_cyl, "fck_cube": fck_cube, "alpha_b": alpha_b, "fctm": fctm,
        "fyk": fyk, "fyd": fyd, "gamma_s": gamma_s, "mu_ref": mu_ref, "mu": mu_val,
        "b": b, "h": h, "enrob_beton": enrob_beton,
        # PRÉDALLE (module predalle.py) : épaisseur de la peau préfabriquée
        # en partie basse (cm). 0 = dalle homogène, rien ne change.
        # peau préfabriquée bornée à l'épaisseur totale : un ancien
        # fichier ne peut pas imprimer un coulé en place négatif (I-5)
        "h_pre": max(0.0, min(float(_g(values, KD("h_pre", did), 0) or 0), h)),
        "dirs": dirs, "principale": principale,
        "V": V,
        "M_max": M_max, "hmin": hmin, "etat_h": etat_h,
        "e_cdg_gov": e_cdg_gov, "h_min_dalle": h_min_dalle,
        "As_min_ec": As_min_ec, "As_min_plancher": As_min_plancher, "As_max": As_max,
        "etat_inf": etat_inf, "etat_sup": etat_sup,
        "shear": shear, "etat_global": etat_global,
    }


# ============================================================
#  API PRINCIPALE
# ============================================================
def generer_rapport_pdf(dalles, values, beton_data, infos=None, output_path=None):
    """Note de calcul Dalle : garde portrait + une planche paysage par
    section — mêmes briques ndc_pdf que la note Poutre v3.0. Signature
    et retour inchangés (appelée par dalle.py)."""
    global DERNIERS_AVERTISSEMENTS
    from datetime import datetime
    from modules.export_pdf import _style_ndc
    from ndc_pdf import data as ndc_data

    infos = infos or {}
    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".pdf", prefix="note_dalle_")
        os.close(fd)

    resultats = _collecter_resultats(dalles, values, beton_data)
    doc_meta = ndc_data.construire_doc(
        infos, date_defaut=datetime.today().strftime("%d/%m/%Y"))
    sections = ndc_data.construire_sections_dalle(resultats)

    d = _style_ndc(2).build(output_path, sections=sections, doc=doc_meta)
    if d.warnings:
        # remède prescrit par la maquette : planche à 3 colonnes
        d = _style_ndc(3).build(output_path, sections=sections, doc=doc_meta)
    d.save()
    DERNIERS_AVERTISSEMENTS = list(d.warnings)
    return output_path


# Avertissements de débordement de la dernière génération.
DERNIERS_AVERTISSEMENTS = []


def _collecter_resultats(dalles, values, beton_data):
    """Payloads NEUTRES pour ndc_pdf.data : un par section, dans l'ordre
    des planches — même motif que la note Poutre."""
    out = []
    for d in dalles:
        did = int(d["id"])
        nom_dalle = str(_g(values, f"meta_dalle_nom_{did}", d.get("nom", f"Dalle {did}")))
        for sec in d.get("sections", []):
            sid = int(sec["id"])
            raw = str(_g(values, f"meta_dal{did}_nom_{sid}", sec.get("nom", f"Section {sid}")))
            snom = raw if raw.strip().lower().startswith("section") else f"Section {raw}"
            R = _compute_section(values, beton_data, did, sid)
            out.append(dict(dalle=nom_dalle, section=snom, R=R))
    return out
