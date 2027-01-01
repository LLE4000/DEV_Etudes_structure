# -*- coding: utf-8 -*-
"""La NOTE PDF du module « Rigidité du sol » (31/12/2026) — ``api_web/note_planches.py``.

Une fondation calculée sur un profil : la planche de sa réponse — le k à encoder, ce qui le met en doute, la dalle par zones —, puis
celle de chaque sondage : la diffusion, la pression, le tassement, les tranches ; un essai importé montre ses courbes. Les autres
méthodes (k = q / w, théories comparées, abaque, plat en béton) : une planche. k se CALCULE, il ne se vérifie pas : aucun taux.
Les nombres, les formules et les dessins sont ceux de l'écran (``api_web/sol_resultat.py``, ``dessin_sol.py``)."""
from typing import Dict, List, Optional, Sequence

from ndc_pdf import figures as FI
from ndc_pdf import riche as RI
from sol import rigidite as R

from . import commun as C
from . import dessin_sol as DS
from . import note_planches as NP
from . import sol as S
from . import sol_mots as SM
from . import sol_resultat as SR
from . import sol_saisie as SS

NOTE = NP.Note("Rigidité du sol", "fondations", "aucune fondation", f"{S.PIED_QUOI} {S.PIED_RENVOI}")
FEUILLE = DS.Feuille(460.0, 520.0, True, True)        # la composition étroite des dessins, sans leur titre, à la taille du panneau


def _dessin(titre: str, dessin, *args) -> Dict:
    """Le panneau de gauche ; le fond clair d'une étiquette posée sur un dessin prend la couleur du panneau."""
    svg = dessin("note", *args, F=FEUILLE).replace('fill="#fff" fill-opacity=".85"', f'fill="{NP.S.panel}" fill-opacity=".85"')
    return NP.panneau(titre, (svg, 1.0))


def _groupes(groupes: Sequence[tuple]) -> List[Dict]:
    """Les groupes de formules d'une méthode : ce qui précise un titre (« · borne basse des modules ») passe dessous — d'un mot,
    « retenu » : le résultat le dit —, la note commune à plusieurs une seule fois."""
    out, dites = [], set()
    for titre, lignes, *notes in groupes:
        titre, _, quoi = titre.partition(" · ") if " · " in titre else titre.rstrip(")").partition(" (")
        dit = [x for x in notes if x not in dites]
        dites.update(notes)
        out.append({"titre": titre, "items": ([("pr", RI.auto(quoi[0].upper() + quoi[1:]))] if " " in quoi else []) + NP.formules(lignes)
                    + [("pr", RI.auto(C.en_texte(x))) for x in dit]})
    return out


def _savoir(graves: Sequence[Dict], html: Sequence[str]) -> Optional[Dict]:
    """« À savoir » : ce qui met le résultat en doute, en bandes ; puis ce qui le précise."""
    messages = [m for x in graves for m in x["messages"]]
    avis = [t for t, grave in messages if grave]
    v = NP.textes("À savoir", [C.en_texte(t) for t in [t for t, grave in messages if not grave] + [x for x in html if x]]) or {"titre": "À savoir", "items": []}
    return dict(v, verdicts=[{"texte": RI.auto(C.en_texte(t)), "etat": "att", "riche": True} for t in avis],
                items=[("k", i) for i in range(len(avis))] + v["items"]) if messages or v["items"] else None


def _refus(texte: str) -> Dict:
    return {"titre": "Calcul impossible", "verdicts": [{"texte": RI.auto(texte), "etat": "ko", "riche": True}], "items": [("k", 0)]}


def _k(k: tuple, nd: int = 2) -> str:
    return f"k = {SM._plage(*k, nd)} MN/m³"


def _planche(f: Dict, i: int, section: str, blocs, larges=(), verifs=(), niveau: str = "", **reste) -> Dict:
    etat = {"c": C.STATUTS["c"][1], "x": NP.ETATS["x"]}.get(niveau, "")
    return NP.planche(f.get("nom") or f"Fondation {i + 1}", section, blocs, larges, verifs, etat=etat, **reste)


# ------------------------------------------------------------------ une fondation sur un profil
def _donnees(f: Dict, p: Dict, D: float) -> List[tuple]:
    k = f["cotes"]
    assise = [("Assise, cote", "", SM._c(k["assise"]), "m")] if k["actif"] else []
    nappe = ("Nappe", "", C.nb(p["nappe"]), "m") if p["nappe"] is not None else ("Nappe", "", "sans", "")
    return [("FONDATION", [("Largeur", "B", C.nb(p["B"]), "m"), ("Longueur", "L", C.nb(p["L"]), "m"), *assise, ("Assise", "D", SM._prof(D), "m")]),
            ("CALCUL", [("Pression", "q", C.nb(p["q"]), "kPa"), ("Calcul en", "", "pression nette" if p["q_net"] else "pression brute", ""), nappe,
                        ("Arrêt", RI.tex("Δσ / σ'_v0"), str(p["critere_pct"]), "%")])]


def _zones(titre: str, lignes: Sequence[tuple], retenue: str, avec_w: bool, note: str = "") -> Dict:
    """k par position sous la semelle ; ``lignes`` : (clé, libellé, w, k en kN/m³, k en MN/m³)."""
    cols = FI.colonnes(NP.COLONNE, ("Zone", 78, "left"), *([("w (mm)", 48, "right")] if avec_w else []), ("k (MN/m³)", 58, "right"), ("k (kN/m³)", 62, "right"))
    cases = [[("lab", lab, cle == retenue)] + [NP.case(x, cle == retenue) for x in ((w, mn, kn) if avec_w else (mn, kn))] for cle, lab, w, kn, mn in lignes]
    return {"titre": titre, "items": [("tab", cols, cases, note)]}


def _profil(f: Dict, r: Dict) -> Dict:
    """Le profil d'un sondage, tel qu'il est calculé."""
    s = f["sondages"][r["index"]]
    cols = FI.colonnes(NP.LARGE, ("Profondeur (m)", 70, "left"), ("Nature", 170, "left"), ("γ (kN/m³)", 50, "right"), ("$q_c$ (MPa)", 50, "right"), ("M (MPa)", 80, "right"))
    lignes, z = [], 0.0
    for j, c in enumerate(s["couches"]):
        lv = R.lire_couche(c)
        if lv["h"] <= 0:
            continue
        de, z, saisi, haut = z, z + lv["h"], SM._module_saisi(f, s, j), c.get("M_haut") or 0.0
        m = [SM._M_tranche(x, saisi) for x in (lv["M"], haut) if x > 0 and (x is haut) <= (haut > lv["M"] > 0)]
        nom = SS._nom_couche(c)
        lignes.append([("lab", f"{SM._prof(de)} – {SM._prof(z)}"), ("lab", RI.auto(nom if not nom.startswith("qc ") else "—")), ("num", C.saisie(lv["gamma"], 1)),
                       ("num", C.saisie(lv["qc"], 1) if lv["qc"] > 0 else "—"), ("num", " à ".join(m) or "manquant")])
    return {"titre": f"Profil du sol — {s['nom']}", "items": [("tab", cols, lignes)]}


def _reponse(f: Dict, c: Dict, i: int) -> Dict:
    """La planche de la réponse : k à encoder, par sondage, par zone de la dalle ; ce qui le met en doute, ce qui l'explique."""
    res, pos = c["res"], f["position"]
    p, env, rs, lab = res["parametres"], res["enveloppe"], res["resultats"], SM.ST.POSITIONS[pos].lower()
    larges, colonnes = [], []
    if env:
        k = (env["k_min"], env["k_max"])
        larges.append(NP.retenu("À encoder dans SCIA (C1z)", f"{env['libelle']} · {lab} — {SM._plage(k[0] * 1000, k[1] * 1000, 0)} kN/m³", _k(k),
                                *([] if env["unique"] else [SR.DEUX_BORNES])))
    else:
        larges.append(_refus(f"k nul : {SM._texte_fr(rs[0]['convergence'])}." if rs else "Aucune couche n'a une épaisseur et un module M."))
    if len(rs) > 1:
        cols = FI.colonnes(NP.LARGE, ("Sondage", 90, "left"), ("Assise (m)", 50, "right"), ("$z_{infl}$ (m)", 50, "right"), ("w (mm)", 70, "right"),
                           ("k (MN/m³)", 80, "right"), ("k (kN/m³)", 90, "right"))
        larges.append({"titre": f"Par sondage · {lab}", "items": [("tab", cols, [[("lab", x["nom"], True)] + [("num", SM._si(x["k_haut"] > 0, t)) for t in (
            SM._prof(r["D"]), C.fr(r["z_infl"], 2), SM._plage(x["w_bas"], x["w_haut"], 1), SM._plage(x["k_bas"], x["k_haut"]), SM._plage(x["k_bas"] * 1000, x["k_haut"] * 1000, 0))]
            for x, r in zip(res["scia"], rs)])]})
    elif rs:
        larges.append(_profil(f, rs[0]))
    if any(z["k_haut"] > 0 for z in res["zonage"]):
        zones = SR.positions(rs[0]) if len(rs) == 1 else [(z["position"], z["libelle"], "", *(SM._si(z["k_haut"] > 0, SM._plage(z["k_bas"] * u, z["k_haut"] * u, nd))
                                                                                                for u, nd in ((1000, 0), (1, 2)))) for z in res["zonage"]]
        colonnes.append(_zones("Zonage de la dalle", zones, pos, len(rs) == 1, "Le centre tasse plus que les bords : k y est plus faible."))
    savoir = _savoir(c["graves"], (SR._hypothese_modules(f, rs), SR._lecture_tassement(res, pos)) if env else ())
    return _planche(f, i, f"Semelle {C.nb(p['B'])} × {C.nb(p['L'])} m", _donnees(f, p, res["assises"][f["trace"]]), larges, NP.colonnes(colonnes, [savoir]) if colonnes else [savoir],
                    c["niveau"], sous=f"{_k((env['k_min'], env['k_max']))} · {lab}" if env else "",
                    **_dessin(f"COUPE — {f['sondages'][f['trace']]['nom']}", DS.coupe, SR.donnees_coupe(f, res, f["trace"])))


def _sondage(f: Dict, res: Dict, r: Dict, i: int) -> List[Dict]:
    """Un sondage : ses formules, ses tranches, sa diffusion ; les courbes de l'essai importé. Sans tranche, il n'a rien à montrer."""
    p, det, s, seul = res["parametres"], r["detail"], f["sondages"][r["index"]], len(res["resultats"]) == 1
    if not det.get("tranches"):
        return []
    groupes = SR.groupes_sondage(r, p)
    if len(groupes) == 3:                             # (une seule borne des modules : rien à encadrer)
        groupes = [groupes[0], ("Tassement au centre", *groupes[1][1:])]
    else:
        groupes[1:3] = [("Au centre, borne basse", *groupes[1][1:]), ("Au centre, borne haute", *groupes[2][1:])]
    cols = FI.colonnes(NP.COLONNE, ("z (m)", 30, "left"), ("Δσ (kPa)", 38, "right"), ("$σ'_{v0}$ (kPa)", 40, "right"), ("rapport", 32, "right"), ("M (MPa)", 36, "right"),
                       ("Δw (mm)", 36, "right"))
    tranches = {"titre": "Tranches sous l'assise", "items": [("tab", cols, [[("lab", t[0])] + [("num", x) for x in t[1:6]] for t in SR.tranches(f, r)],
                f"Au centre, borne basse des modules ; une ligne sur {r['pas_tranches']}, {len(det['tranches'])} tranches.")]}
    zones = None if seul else _zones("Position sous la semelle", SR.positions(r), f["position"], True)
    pages = [_planche(f, i, f"Sondage {r['nom']}", _donnees(f, p, r["D"]), [None if seul else _profil(f, r)], NP.colonnes(_groupes(groupes), [zones, tranches]),
                      sous=f"w = {SM._plage(r['w_bas'], r['w_haut'], 1)} mm au centre" if r["k_haut"] > 0 else "k non calculé",
                      **_dessin("DIFFUSION SOUS LE CENTRE", DS.diffusion, SR.donnees_diffusion(f, r, p["nappe"]), ""))]
    if s["points"]:
        svg = DS.cpt("note", R.donnees_cpt(s["points"], p["nappe"]), "")
        pages.append(_planche(f, i, f"Essai {r['nom']}", [], [{"titre": "Courbes de l'essai", "items": [("fig", svg, None, 420.0)]}], bande=False))
    return pages


# ------------------------------------------------------------------ les autres méthodes
def _rapide(x: Dict) -> Dict:
    return dict(section="k = q / w", titre="Coefficient de réaction", quoi="Tassement déjà calculé", refus="k nul : la pression q est nulle.",
                blocs=[("DONNÉES", [("Pression", "q", C.nb(x["q"]), "kPa"), ("Tassement", "w", C.nb(x["w"]), "mm")])], groupes=SR.groupes_rapide(x),
                dessin=("LOI DE WINKLER", DS.droite_qw, x), savoir=["Valable si w provient d'un vrai calcul de tassement, pour cette fondation et cette charge."])


def _theories(x: Dict) -> Dict:
    return dict(section="Théories comparées", titre="Coefficient de réaction", quoi="Tassement calculé", refus=f"k nul : {SM._texte_fr(x['tassement']['convergence'])}.",
                blocs=[("SOL", [("Module", "E", C.nb(x["E"]), "MPa"), ("Poisson", "ν", C.nb(x["nu"]), "")]),
                       ("SEMELLE", [("Largeur", "B", C.nb(x["B"]), "m"), ("Longueur", "L", C.nb(x["L"]), "m")])], groupes=SR.groupes_theories(x),
                dessin=("COMPARAISON", DS.theories, x),
                savoir=["Un ordre de grandeur : sol homogène de 60 m, q = 150 kPa brute, assise au terrain naturel, critère 20 %."])


def _abaque(x: Dict) -> Dict:
    B = C.nb(x["B"])
    cols = FI.colonnes(NP.LARGE, ("Sol", 150, "left"), ("γ (kN/m³)", 40, "right"), ("M (MPa)", 54, "right"), ("k plaque 0,30 m", 58, "right"), (f"k pour B = {B} m", 62, "right"),
                       ("q (kPa)", 56, "right"))
    lignes = [[("lab", RI.auto(y["type"])), ("num", C.fr(y["gamma"], 1)), ("num", f"{C.fr(y['M_min'], 0)} – {C.fr(y['M_max'], 0)}" if y["M_min"] else "—"),
               ("num", f"{DS.nombre(y['kp_min'], 0)} – {DS.nombre(y['kp_max'], 0)}"), NP.case(f"{C.fr(y['k_bas'], 1)} – {C.fr(y['k_haut'], 1)}", True),
               ("num", f"{C.fr(y['q_bas'], 0)} – {C.fr(y['q_haut'], 0)}")] for y in x["lignes"]]
    return dict(section="Abaque des sols", blocs=[],
                larges=[{"titre": "Sols de la base", "items": [("tab", cols, lignes), ("pr", RI.auto(f"k en MN/m³ ; q = k·w_réf, la pression qui tasse de w_réf = {C.nb(x['w_ref'])} mm."))]}],
                groupes=SR.groupes_abaque(x)[:1], dessin=(f"K DE PLAQUE ET K POUR B = {B} M", DS.abaque, x),
                savoir=["Un ordre de grandeur : la valeur de plaque, mesurée sur 0,30 m, surestime k d'une fondation réelle d'un facteur 3 à 30."])


def _plat(x: Dict) -> Dict:
    mortier = [("MORTIER", [("Épaisseur", RI.tex("t_g"), C.nb(x["tg"]), "mm"), ("Module", RI.tex("E_g"), C.nb(x["Eg"]), "GPa")])] if x["mortier"] else []
    return dict(section=f"Plat {C.nb(x['B'])} × {C.nb(x['L'])} mm sur béton", titre="Raideur du contact", nd=0, refus="k nul.",
                quoi="Béton et mortier en série" if x["mortier"] else "Béton seul", blocs=[
                    ("PLAT", [("Largeur", "B", C.nb(x["B"]), "mm"), ("Longueur", "L", C.nb(x["L"]), "mm")]),
                    ("BÉTON", [("Module", RI.tex("E_c"), C.nb(x["E"]), "GPa"), ("Diffusion", "α", C.nb(x["alpha"]), "")])] + mortier,
                groupes=SR.groupes_plat(x), dessin=("COUPE ET VUE EN PLAN", DS.plat, x), savoir=["Contact assimilé à une compression 1D : k = E / h."])


METHODES = {"rapide": _rapide, "theories": _theories, "abaque": _abaque, "plat": _plat}


def _planches(f: Dict, c: Dict, i: int) -> List[Dict]:
    if "res" in c:
        return [_reponse(f, c, i)] + [x for r in c["res"]["resultats"] for x in _sondage(f, c["res"], r, i)]
    m, k = METHODES[c["mode"]](c["x"]), c["k"]
    dit = _k(k, m.get("nd", 2)) if k else ""
    tete = [NP.retenu(m["titre"], f"{m['quoi']} — {SM._plage(k[0] * 1000, k[1] * 1000, 0)} kN/m³", dit) if k else _refus(m["refus"])] if "titre" in m else m["larges"]
    groupes = _groupes(m["groupes"])
    return [_planche(f, i, m["section"], m["blocs"], tete, NP.colonnes(groupes[:2], [*groupes[2:], NP.textes("À savoir", m["savoir"])]), c["niveau"], sous=dit,
                     **_dessin(*m["dessin"]))]


def sections(etat: Dict) -> List[Dict]:
    return NOTE.sections(etat, S.calculer, _planches)


def pdf(etat: Dict, infos: Optional[Dict] = None) -> bytes:
    return NOTE.pdf(etat, infos, sections(etat))


def fichier(etat: Dict, infos: Optional[Dict] = None) -> Dict:
    return NOTE.fichier(etat, infos, pdf(etat, infos))
