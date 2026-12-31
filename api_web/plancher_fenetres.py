# -*- coding: utf-8 -*-
"""Charges sur plancher (api_web/plancher.py) — LES FENÊTRES DE CALCUL : chaque vérification en clair — l'élément, la dalle,
l'effet local d'un appui, le plateau, la filière, le joint —, écrite avec les valeurs que le moteur a nommées ; les nombres et
les couleurs d'un résultat.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

from plancher.charges import diffusion as DF
from plancher.charges import methode as MET
from plancher.charges import operations as OP
from plancher.charges import repartiteurs as RP
from plancher.charges import repartiteurs_bois as RB
from plancher.charges import resistances as RS
from plancher.charges import verification as V

from . import commun as C
from . import plancher_saisie as PS

LIB_FAM = dict(OP.FAMILLES_SITE, fissuration="Fissuration")
ORDRE_FAM = [f for f, _ in OP.FAMILLES_SITE] + ["fissuration"]
FAM_ELEMENT = ("torsion", "zone_fissuree", "fissuration")     # avec la flexion et le tranchant : la fenêtre d'un hourdis
CHIFFRES = ("ok", "attention", "nok")
ND = {"kN·m": 2, "kN": 2, "kN/m": 2, "kN·m/m": 2, "N/mm²": 2, "mm": 0, "mm²": 0, "mm²/m": 0, "m": 2, "kN/m²": 2, "MPa": 1, "kg": 1}
TEXTES_SANS_TAUX = MET.SANS_TAUX


def _nd(x, u: str) -> int:
    """La précision d'usage d'une unité ; une contrainte sous 1 N/mm² garde trois décimales (0,564 et non 0,56)."""
    return 3 if u == "N/mm²" and abs(x) < 1 else ND.get(u, 2)


def _v(x, u: str = "") -> str:
    """Un nombre écrit à la précision de son unité, SANS l'unité : les valeurs substituées d'une formule."""
    if x is None:
        return "—"
    if isinstance(x, float) and not math.isfinite(x):
        return "∞"
    return C.fr(x, _nd(x, u))


def _r(x, u: str = "") -> str:
    """Un RÉSULTAT écrit à la précision d'usage de son unité, l'unité à la suite."""
    s = _v(x, u)
    return f"{s}{C.NBSP}{u}" if u and s not in ("—", "∞") else s


def _s(x, u: str = "") -> str:
    """Une valeur SAISIE (lot DH, K5.3c) : au moins la précision d'usage de son unité, telle que l'état la garde (C.saisie :
    « 51,125 kN·m » et non « 51,13 kN·m ») ; l'unité à la suite."""
    if x is None:
        return "—"
    s = C.saisie(x, _nd(x, u), 3)
    return f"{s}{C.NBSP}{u}" if u and s not in ("—", "") else s


def _d(x, nd: int = 4) -> str:
    """Une DONNÉE d'une formule, écrite sans la dénaturer : 1,35 reste 1,35, 0,05 reste 0,05 (C.nb)."""
    if x is None:
        return "—"
    return C.nb(round(float(x), nd), nd)


def _m(x) -> str:
    """Une longueur ou une position en mètres, telle que saisie, deux décimales au moins : « 7,20 », « 3,605 » — dans son champ
    (``nd=2``), dans les textes et sur les dessins (lot DH, étape 5 : « L = 7,2 m » se lisait à côté de « L 7,20 m »)."""
    return C.saisie(x, 2, 3)


def _niv(v: Dict) -> str:
    """La couleur d'une vérification : rouge dès que le moteur la déclare non conforme, sinon celle de son taux ;
    gris pour une ligne d'information ou non vérifiée, « à vérifier » si elle empêche de conclure."""
    if v["statut"] == "nok":
        return "r"
    if v.get("a_verifier"):
        return "v"
    if v["taux"] is None or v["statut"] not in CHIFFRES:
        return "c"
    return C.niveau(v["taux"])


def _texte_taux(v: Dict) -> str:
    """Ce qui s'écrit à la place du taux quand le moteur n'en donne pas (ou que la ligne n'est qu'une information)."""
    if v["taux"] is not None and v["statut"] in CHIFFRES:
        return ""
    if v["statut"] == "info" and v["taux"] is not None:
        return f"info · {C.pc(C.pct(v['taux']))}{C.NBSP}%"
    return TEXTES_SANS_TAUX.get(v["statut"], "—")


def _ligne(nom: str, quoi: str, piece: str, taux, niv: str, calcul: str = "", pk: str = "", gov: bool = False, texte: str = "") -> str:
    """La ligne de l'établi compact (C.ligne_verif) : le nom, la pièce, le taux ; dessous, ce qu'elle compare (``quoi``, du
    HTML) et sa jauge. Quand le moteur ne chiffre pas la ligne (répartiteur exigé, non vérifié, information), son
    ``texte`` tient la place du taux, en mots."""
    return C.ligne_verif(nom, quoi, None if texte else taux, niv, calcul=calcul, pk=pk, piece=piece, gov=gov, etat_txt=texte)


def _quoi(v: Dict, nature: str, gQ: float) -> str:
    """Ce qu'une vérification compare, en court (HTML) : « M_Ed = 86,02 kN·m ≤ M_Rd = 90,00 kN·m » ; sans taux, la valeur
    et ce qui manque (« p = 0,564 N/mm² · non renseignée »)."""
    _, val, lim = _comparaison(v, nature, gQ)
    if val == "—" and lim == "—":
        return ""
    if v["taux"] is None:
        return f"{val} · {lim}"
    return f"{val} {'≤' if v['taux'] <= 1 else '&gt;'} {lim}"


def _remplacer_puces(h: str, textes: List[str]) -> str:
    """Les lignes d'un tableau de calcul (ou d'un sélecteur) sans taux portent la puce grise « 0 % » de C.chip : on y
    écrit leur texte (« non vérifié », « refusé »…), dans l'ordre."""
    for t in textes:
        h = h.replace(f'<span class="chip c">0{C.NBSP}%</span>', f'<span class="chip c">{C.esc(t)}</span>', 1)
    return h


# ------------------------------------------------------------------ le résultat : chaque vérification en clair
def _comparaison(v: Dict, nature: str, gQ: float) -> Tuple[str, str, str]:
    """(formule, valeur, limite) d'une vérification du moteur, en HTML : ce que le tableau de la fenêtre et le verdict
    écrivent. Les valeurs sont celles que le moteur a nommées (E, R)."""
    fam, u, E, R, obj = v["famille"], v.get("unite", ""), v["E"], v["R"], v["objet"]
    rd = "Rd" if nature == "Rd" else "adm"
    # (lot DH, K5.3c : la résistance que le moteur NOMME saisie — le catalogue d'un hourdis, M_cr, p_adm — se relit telle
    #  que saisie ; l'effet et une résistance calculée gardent la règle d'un résultat)
    wR = _s if v.get("R_saisie") else _r
    if fam == "flexion" and u == "kN·m":
        f = (f"M<sub>Ed</sub> = γ<sub>G</sub>·M<sub>G</sub> + γ<sub>Q</sub>·M<sub>Q</sub> ≤ M<sub>{rd}</sub>" if nature == "Rd"
             else "M<sub>G</sub> + M<sub>Q</sub> ≤ M<sub>adm</sub>")
        return f, f"M<sub>Ed</sub> = {_r(E, u)}", f"M<sub>{rd}</sub> = {wR(R, u)}"
    if fam == "tranchant" and u == "kN":
        return (f"V<sub>Ed</sub> = max(V<sub>A</sub> ; V<sub>B</sub>) ≤ V<sub>{rd}</sub>", f"V<sub>Ed</sub> = {_r(E, u)}",
                f"V<sub>{rd}</sub> = {wR(R, u)}")
    if fam == "torsion":
        f = f"V<sub>Ed</sub> + T<sub>Ed</sub>·Σb<sub>w</sub>/(2·b<sub>w</sub>·(b − b<sub>w</sub>)) ≤ V<sub>{rd}</sub>"
        if E is None:                    # les âmes du hourdis ne sont pas connues
            return f, f"e = {_r(v['ecart'] * 1e3, 'mm')}", "b<sub>w</sub> : au fabricant"
        return f, f"V<sub>Ed</sub> + V<sub>ET</sub> = {_r(E, u)}", f"V<sub>{rd}</sub> = {wR(R, u)}"
    if fam == "zone_fissuree":
        V_ = "V<sub>Ed</sub>" + (" + V<sub>ET</sub>" if v.get("V_ET") else "")            # (V_ET : la torsion d'un hourdis posé)
        return f"{V_} ≤ V<sub>Rd,c</sub> (§6.2.2)", f"{V_} = {_r(E, u)}", "V<sub>Rd,c</sub> : au fabricant"
    if fam == "flexion":
        return ("M = M<sub>w</sub> + max Σ M<sub>P</sub>/b<sub>m</sub> ≤ M<sub>adm</sub>", f"M = {_r(E, u)}", f"M<sub>adm</sub> = {wR(R, u)}")
    if fam == "tranchant":
        return ("V = V<sub>w</sub> + max Σ R/b<sub>v</sub> ≤ V<sub>adm</sub>", f"V = {_r(E, u)}", f"V<sub>adm</sub> = {wR(R, u)}")
    if fam == "fissuration":
        return "M<sub>G</sub> + M<sub>Q</sub> ≤ M<sub>cr</sub>", f"M<sub>ser</sub> = {_r(E, u)}", f"M<sub>cr</sub> = {wR(R, u)}"
    if fam == "local":
        if obj.startswith("membrure"):
            return "p = P / (a·b) ≤ p<sub>adm</sub>", f"p = {_r(E, u)}", (f"p<sub>adm</sub> = {wR(R, u)}" if R is not None else "non renseignée")
        if obj.startswith("pression localisée"):
            return "γ<sub>Q</sub>·P ≤ F<sub>Rdu</sub> (6.63)", f"F<sub>Ed</sub> = {_r(E, u)}", f"F<sub>Rdu</sub> = {wR(R, u)}"
        if obj.startswith("poinçonnement au nu"):
            return "v<sub>Ed,0</sub> ≤ v<sub>Rd,max</sub>", f"v<sub>Ed,0</sub> = {_r(E, u)}", f"v<sub>Rd,max</sub> = {wR(R, u)}"
        return "v<sub>Ed</sub> = β·V<sub>Ed</sub>/(u<sub>1</sub>·d) ≤ v<sub>Rd,c</sub>", f"v<sub>Ed</sub> = {_r(E, u)}", f"v<sub>Rd,c</sub> = {wR(R, u)}"
    if fam in ("plateau", "filiere") and E is None:
        return "—", "—", "—"
    if v.get("critere") == RB.ECRASEMENT:
        return ("γ<sub>Q</sub>·P/(b·l<sub>ef</sub>) ≤ k<sub>c,90</sub>·f<sub>c,90,d</sub>", f"σ<sub>c,90,d</sub> = {_r(E, u)}",
                f"k<sub>c,90</sub>·f<sub>c,90,d</sub> = {wR(R, u)}")
    if v.get("critere") == RB.CISAILLEMENT:
        return (f"{_d(RB.BD.COEF_TAU_RECTANGLE)}·γ<sub>Q</sub>·V/(k<sub>cr</sub>·b·h) ≤ f<sub>v,d</sub>", f"τ<sub>d</sub> = {_r(E, u)}",
                f"f<sub>v,d</sub> = {wR(R, u)}")
    if fam == "plateau":
        if u == "mm":
            return "c = t·√(f / (3·p<sub>Ed</sub>)) ≤ c<sub>max</sub>", f"c = {_r(E, u)}", f"c<sub>max</sub> = {wR(R, u)}"
        return "p ≤ p<sub>adm</sub> (déclarée)", f"p = {_r(E, u)}", (f"p<sub>adm</sub> = {wR(R, u)}" if R is not None else "non renseignée")
    if fam == "filiere":
        if u == "mm":                    # dans le sens porteur : la console qui étale l'effet local (comme la bande d'un plateau)
            return "p·c²/2 ≤ W<sub>el</sub>·f<sub>y</sub>/γ<sub>M0</sub>", f"c = {_r(E, u)}", f"c<sub>max</sub> = {wR(R, u)}"
        return ("γ<sub>Q</sub>·M<sub>max</sub> ≤ W<sub>el</sub>·f<sub>y</sub>/γ<sub>M0</sub>", f"γ<sub>Q</sub>·M = {_r(E, u)}",
                f"M<sub>Rd</sub> = {wR(R, 'kN·m')}")
    if fam == "joint":
        return ("γ<sub>Q</sub>·F ≤ R<sub>j</sub>·ℓ<sub>j</sub>", f"γ<sub>Q</sub>·F = {_r(E, u)}",
                f"R<sub>j</sub>·ℓ<sub>j</sub> = {wR(R, 'kN')}" if R is not None else "à transcrire")
    return "—", _r(E, u), wR(R, u)


def _ligne_tab(v: Dict, nature: str, gQ: float, gov: bool = False, nom: str = "", noms=()) -> Dict:
    f, val, lim = _comparaison(v, nature, gQ)
    t = _texte_taux(v)
    return {"nom": C.esc(nom or LIB_FAM.get(v["famille"], v["famille"])), "sous": C.phrase(MET.nom_ligne(v), noms=noms), "formule": f, "valeur": val,
            "limite": lim, "taux": 0 if t else C.pct(v["taux"]), "niveau": "c" if t else _niv(v), "gov": gov, "_texte": t}


def _fenetre(ident: str, titre: str, sous_titre: str, hyps: Sequence[str], lignes: List[Dict], detail: str, pied: str = "") -> str:
    """C.fenetre_calcul, les lignes sans taux portant leur texte (non vérifié, information, répartiteur exigé)."""
    h = C.fenetre_calcul(ident, titre, sous_titre, hyps, lignes, detail, pied)
    return _remplacer_puces(h, [li["_texte"] for li in lignes if li.get("_texte")])


def _groupe(titre: str, lignes: List[Dict], apres: str = "", large: bool = False) -> str:
    """Un groupe du détail du calcul ; ``large`` : sur les deux colonnes (un tableau de plusieurs colonnes)."""
    return f'<div class="ck-g{" chp-pleine" if large else ""}"><div class="ck-t">{titre}</div>{C.lignes_fx(lignes)}{apres}</div>'


def _fx(sym: str, formule: str, valeurs: str, res: str, niveau: str = "") -> Dict:
    parts = [sym] + [p for p in (formule, valeurs) if p]
    return {"parts": parts, "res": res, "niveau": niveau}


def _eta(sym: str, num: float, den: Optional[float], u: str, niv: Optional[str] = None, saisie: bool = False) -> Dict:
    """η = E / R = valeurs = taux (puce de couleur) ; ``saisie`` : R est une valeur SAISIE (le moteur la nomme : la résistance
    du catalogue d'un hourdis, p_adm du fabricant), relue telle que saisie."""
    if not den:
        return _fx(sym, "", f"{_r(num, u)} / —", "non vérifié", "c")
    t = num / den
    return _fx(sym, "", f"{_r(num, u)} / {(_s if saisie else _r)(den, u)}", f"{C.pc(C.pct(t))} %", niv or C.niveau(t))


def _mini_table(tete: Sequence[str], lignes: List[Sequence[str]]) -> str:
    """Un petit tableau dans le détail du calcul (les charges d'un élément, les largeurs efficaces)."""
    n = ' class="n"'
    th = "".join(f"<th{n if i else ''}>{t}</th>" for i, t in enumerate(tete))
    tr = "".join("<tr>" + "".join(f"<td{n if i else ''}>{c}</td>" for i, c in enumerate(li)) + "</tr>" for li in lignes)
    return f'<div class="chp-defile"><table class="vtab chp-mini"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def _partage_p3(pl, i: int, res: Dict) -> bool:
    """L'élément ``i`` chargé envoie-t-il une part de son tranchant aux voisins (P-3) ? Seulement si l'annexe C, active,
    donne une part à au moins un voisin — la condition du moteur (verification._efforts_hourdis), par ses fonctions : une
    charge qui passe par une filière en travers n'en donne pas (24/12/2026)."""
    if not (pl.repartition_active() and any(j != i and sh > 0 for j, sh in DF.parts_voisins(pl.parts_annexe_C, i, pl.n_elements).items())):
        return False
    posees = [pt for pt in res["patches"] if i in DF.parts_levier(pt["y"], pt["b"], pl.elements())] or res["patches"]
    return not posees or not all(V.par_filiere_en_travers(pt, res["filieres"]) for pt in posees)


def _texte_p3(ptr: float, partage: bool) -> str:
    """Ce que P-3 fait du tranchant d'une charge concentrée, tel que le moteur le calcule (verification._efforts_hourdis).
    Audit du 28/11/2026 (F4, PL-E03) : sans voisin qui reçoive une part, la réaction reste ENTIÈRE sur l'élément chargé
    (le moteur perdait (1 − p)·P, que le site disait en rouge)."""
    pose = ("Σ R porte les charges POSÉES sur l'élément (sa part du levier entre deux éléments), sans les parts de l'annexe C "
            "de la flexion : ce ne sont pas toujours celles du tableau ci-dessus")
    if ptr >= 1.0:
        return (f"Effort tranchant : {PS._pc100(ptr)} de la réaction d'appui de chaque charge concentrée reste sur l'élément chargé, sans partage "
                f"par les joints. {pose}.")
    if partage:
        return (f"Effort tranchant : {PS._pc100(ptr)} de la réaction d'appui de chaque charge concentrée reste sur l'élément chargé ; les "
                f"{PS._pc100(1 - ptr)} restants passent aux voisins selon les parts de l'annexe C. {pose}, plus ces parts des voisins.")
    return (f"Effort tranchant : part {PS._pc100(ptr)} demandée, mais aucun voisin ne reçoit de part de l'annexe C (hourdis posés, parts absentes, "
            f"sans voisin ou charge sur filière en travers) : la réaction d'appui de chaque charge concentrée reste entière "
            f"({PS._pc100(1.0)}) sur l'élément chargé. {pose}.")


def _par_origine(cas: Dict, res: Dict, morceaux: Sequence[Tuple]) -> Dict[str, List[Tuple]]:
    """Des morceaux (réf, …) réunis par charge : une file d'étais ou un stock, que le moteur découpe, sous SA référence."""
    origine = {pt["ref"]: pt.get("origine") for pt in res.get("patches", [])}
    sortes = {c["ref"]: c["type"] for c in cas["charges"]}
    groupes: Dict[str, List[Tuple]] = {}
    for m in morceaux:
        o = origine.get(m[0])
        groupes.setdefault(o if sortes.get(o) in ("lineaire", "surfacique") else m[0], []).append(m)
    return groupes


def _table_charges(cas: Dict, res: Dict, mp: List[Tuple[str, float, float, float]], titre_m: str,
                   quoi: Tuple[str, str] = ("charge", "P")) -> str:
    """Les charges concentrées d'un élément (ou d'une dalle), (réf, x, P, M) : une ligne par charge — les morceaux d'un
    appui (levier sur deux éléments, parts de l'annexe C) additionnés, une file d'étais ou un stock (découpés en
    charges de 0,25 ou 0,30 m par le moteur) sur UNE ligne, avec l'étendue de ses x ; puis la somme. ``quoi`` : les titres
    des deux premières grandeurs (« répartiteur », « G » pour leur poids)."""
    if not mp:
        return '<div class="hint">Aucune charge concentrée sur cet élément.</div>'
    lignes = []
    for cle, morceaux in _par_origine(cas, res, mp).items():
        xs = [x for _, x, _, _ in morceaux]
        n = len({r for r, *_ in morceaux})
        nom = C.esc(cle) + (f" <small>({n} morceaux)</small>" if n > 1 else "")
        # (lot DH, étape 4, R8) la position par la règle des mètres : telle que saisie sur le millimètre
        xt = (f"{C.metres(xs[0])}{C.NBSP}m" if max(xs) - min(xs) < 1e-9
              else f"{C.metres(min(xs))} à {C.metres(max(xs))}{C.NBSP}m")
        lignes.append((nom, xt, _r(sum(P for _, _, P, _ in morceaux), "kN"), _r(sum(m for *_, m in morceaux), "kN·m")))
    lignes.append(("<b>Σ</b>", "", f"<b>{_r(sum(P for _, _, P, _ in mp), 'kN')}</b>", f"<b>{_r(sum(m for *_, m in mp), 'kN·m')}</b>"))
    return _mini_table((quoi[0], "x", quoi[1], titre_m), lignes)


# ------------------------------------------------------------------ les fenêtres de calcul
def _hyps_communes(cas: Dict, calc: Dict) -> List[str]:
    pl, p = calc["plancher"], calc["params"]
    if pl.type == "hourdis":
        rh = RS.resistance_hourdis(pl, p.gamma_G, p.gamma_Q)
        rd = "Rd" if rh["nature"] == "Rd" else "adm"
        nat = (f"résistances de <b>calcul</b> · ELU γ<sub>G</sub> = {_d(rh['gamma_G'])}, γ<sub>Q</sub> = {_d(rh['gamma_Q'])}"
               if rh["nature"] == "Rd" else "valeurs <b>admissibles</b> de service · coefficients 1")
        return [f"<b>{C.esc(PS._court(pl.nom))}</b> · {nat}",
                f"L = {_m(pl.L)} m · {pl.n_elements} × b = {_m(pl.b_element)} m",
                f"M<sub>{rd}</sub> = {_s(rh['M_Rd'], 'kN·m')} · V<sub>{rd}</sub> = {_s(rh['V_Rd'], 'kN')}"
                + (" · <b>avec chape</b>" if rh["M_avec_chape"] and rh["V_avec_chape"] else
                   " · M<sub>Rd</sub> <b>avec chape</b>, V<sub>Rd</sub> nu" if rh["M_avec_chape"] else
                   " · V<sub>Rd</sub> <b>avec chape</b>, M<sub>Rd</sub> nu" if rh["V_avec_chape"] else "")]
    rdl = RS.resistance_dalle(pl)
    L = pl.portee_calcul()
    return [f"<b>{PS.TYPES_COURTS[pl.type]}</b> {C.esc(rdl['classe'])} · f<sub>yk</sub> = {_d(pl.fyk)} N/mm² · γ<sub>s</sub> = {_d(pl.gamma_s)}",
            f"h = {_s(pl.h * 1e3, 'mm')} · d = {_s(pl.d * 1e3, 'mm')} · A<sub>s</sub> = {_s(pl.As_inf, 'mm²/m')}",
            f"L = {_m(L)} m" + (" (étais en place)" if L != pl.L else "") + " · contraintes admissibles, charges de service"]


def _fx_torsion(pl, v: Dict, ou: str = "") -> Dict:
    """L'effort tranchant que la torsion T_Ed d'une ligne ajoute dans l'âme extrême (verification._tranchant_de_torsion) ; ``ou`` : « (x) »."""
    b, bw, somme = (pl.ames[k] * 1e3 for k in ("b", "b_w", "somme"))
    return _fx(f"V_ET{ou}", f"T_Ed{ou}·Σb_w / (2·b_w·(b − b_w))", f"{_r(v['T_Ed'])} × 10³ × {_d(somme, 1)} / (2 × {_d(bw, 1)} × ({_d(b, 1)} − {_d(bw, 1)}))",
               _r(v["V_ET"], "kN"))


def _fx_tranchant_en(pl, e: Dict, cote: str, x: float, V_x: float) -> Dict:
    """V_Ed à la section ``x``, depuis l'appui ``cote`` : sa réaction, moins les charges réparties et concentrées posées entre les deux."""
    gG, gQ = e["gamma_G"], e["gamma_Q"]
    a, V_app = (x, e["V_A"]) if cote == "A" else (pl.L - x, e["V_B"])
    entre = V_app - (gG * e["w_g"] + gQ * e["w_q"]) * a - V_x           # γ·P des charges posées entre l'appui et la section
    return _fx("V_Ed(x)", f"V_{cote} − (γ_G·w_G + γ_Q·w_Q)·a" + (" − Σ γ·P" if entre > 5e-3 else ""),
               f"{_r(V_app)} − ({_d(gG)} × {_r(e['w_g'])} + {_d(gQ)} × {_r(e['w_q'])}) × {_d(a, 3)}" + (f" − {_r(entre)}" if entre > 5e-3 else ""), _r(V_x, "kN"))


def _groupe_torsion(cas: Dict, res: Dict, pl, e: Dict, v: Dict, rd: str) -> str:
    """Le détail de la ligne « torsion » d'un hourdis posé, à l'appui ou à la section qu'elle retient : l'écart e de chaque charge à l'axe et
    sa part de T_Ed (le poids d'un répartiteur avec γ_G), puis l'effort tranchant qui s'ajoute dans l'âme extrême."""
    k, a, x_s = "AB".index(v["cote"]), pl.ames, v.get("x")
    en_x, V_x = x_s is not None, v["E"] - v["V_ET"]

    def entre(x: float) -> bool:
        """La charge en ``x`` est-elle entre l'appui et la section ?"""
        return en_x and (abs(x - x_s) < 1e-9 and v["apres"] == (k == 0) or (x < x_s - 1e-9 if k == 0 else x > x_s + 1e-9))
    b, bw, somme = a["b"] * 1e3, a["b_w"] * 1e3, a["somme"] * 1e3
    lignes, T = [], []
    for cle, morceaux in _par_origine(cas, res, v["charges"]).items():
        R = [DF.reactions_ponctuelle(m[2], m[1], pl.L)[k] - (m[2] if entre(m[1]) else 0.0) for m in morceaux]     # ce que la section en reçoit
        RE, g = sum(r * m[3] for r, m in zip(R, morceaux)), morceaux[0][4]              # Σ R·e, kN·m
        T.append(g * RE)
        tete, _, sous = cle.partition(" sous ")
        lignes.append((C.esc(f"{PS._court(tete)} sous {sous}" if sous else cle), _r(sum(R), "kN"), _r(RE / sum(R) * 1e3 if sum(R) else 0.0, "mm"), _d(g), _r(g * RE, "kN·m")))
    r_ = "V<sub>P</sub>(x)" if en_x else f"R<sub>{v['cote']}</sub>"
    tab = _mini_table(("charge", r_, "e", "γ", f"γ·{r_}·e"), lignes)
    termes = "|" + _r(T[0]) + "".join(f" {'+' if t >= 0 else '−'} {_r(abs(t))}" for t in T[1:]) + "|"
    return _groupe("Torsion · hourdis posé, " + (f"{'après' if v['apres'] else 'avant'} la charge en x = {_d(x_s, 3)} m" if en_x else f"appui {v['cote']}"), [
        _fx("T_Ed(x)" if en_x else "T_Ed", "|Σ γ·V_P(x)·e|" if en_x else "|Σ γ·R·e|", termes if len(T) <= 4 else "", _r(v["T_Ed"], "kN·m")),
        _fx_torsion(pl, v, "(x)" if en_x else ""), *([_fx_tranchant_en(pl, e, v["cote"], x_s, V_x)] if en_x else []),
        _fx("V_Ed(x) + V_ET(x)" if en_x else f"V_{v['cote']} + V_ET", "", f"{_r(V_x)} + {_r(v['V_ET'])}", _r(v["E"], "kN")),
        _eta("η_T", v["E"], v["R"], "kN", saisie=True)],
        tab + (f'<div class="hint">V<sub>P</sub>(x) : ce que la charge donne à la section, sa réaction à l\'appui {v["cote"]}, moins elle-même si elle est entre '
               'les deux.</div>' if en_x else "") + f'<div class="hint">e : l\'écart à l\'axe de l\'élément du centre de ce qu\'il porte. À l\'axe neutre, sur la coupe du fabricant : largeur '
        f'b = {_d(b, 1)} mm, âme extrême b<sub>w</sub> = {_d(bw, 1)} mm, Σb<sub>w</sub> = {_d(somme, 1)} mm (EN 1168 § 4.3.3.2.2).</div>')


def _groupe_zone_fissuree(pl, e: Dict, v: Dict, mp: List[Tuple[str, float, float, float]], rd: str) -> str:
    """Le détail de la ligne « zone fissurée » d'un élément : sous la charge concentrée en x, M_Ed et V_Ed (celui du côté de
    l'appui qui le donne), et les deux limites au-delà desquelles la V_Rd du catalogue ne vaut plus (``resistances``)."""
    x, L, cote, gG, gQ = v["x"], pl.L, v["cote"], e["gamma_G"], e["gamma_Q"]
    a, V_x = x if cote == "A" else L - x, v["E"] - v.get("V_ET", 0.0)            # (V_ET : la torsion d'un hourdis posé sous une charge hors de l'axe)
    m_g = DF.moment_uniforme(e["w_g"], x, L) + sum(DF.moment_ponctuel(G, xg, x, L) for xg, G, _ in e.get("poids", []))
    m_q = DF.moment_uniforme(e["w_q"], x, L) + sum(DF.moment_ponctuel(P, xp, x, L) for _, xp, P, _ in mp)
    pM, pV = _d(RS.PART_M_FISSURE), _d(RS.PART_V_FISSURE)
    lim = (_fx("M_cr", "", "", _s(v["M_lim"], "kN·m")) if pl.M_cr is not None else
           _fx("M_lim", f"{pM}·M_{rd}", f"{pM} × {_s(e['M_adm'])}", _r(v["M_lim"], "kN·m")))
    return _groupe(f"Zone fissurée · sous la charge, x = {_d(x, 3)} m (a = {_d(a, 3)} m de l'appui {cote})", [
        _fx("M_Ed(x)", "γ_G·M_G + γ_Q·M_Q", f"{_d(gG)} × {_r(m_g)} + {_d(gQ)} × {_r(m_q)}", _r(v["M_Ed"], "kN·m")), lim,
        _fx_tranchant_en(pl, e, cote, x, V_x),
        *([_fx_torsion(pl, v, "(x)"), _fx("V_Ed + V_ET", "", f"{_r(V_x)} + {_r(v['V_ET'])}", _r(v["E"], "kN"))] if v.get("V_ET") else []),
        _fx("V_lim", f"{pV}·V_{rd}", f"{pV} × {_s(e['V_adm'])}", _r(v["V_lim"], "kN"))],
        f'<div class="hint">Les deux limites sont dépassées : l\'élément est fissuré sous la charge, la V<sub>{rd}</sub> du catalogue, donnée pour la '
        'zone non fissurée, n\'y vaut plus (EN 1992-1-1 § 6.2.2, EN 1168 § 4.3.3.2.2).</div>')


def _fen_element(cas: Dict, calc: Dict, e: Dict) -> str:
    """La fenêtre d'un élément de hourdis : ses charges, sa flexion et son tranchant, comme une note faite à la main —
    chaque grandeur est celle du moteur (verification._efforts_hourdis), chaque formule écrite avec ses valeurs."""
    pl, p, res = calc["plancher"], calc["params"], calc["res"]
    rh = RS.resistance_hourdis(pl, p.gamma_G, p.gamma_Q)
    nature = rh["nature"]
    rd = "Rd" if nature == "Rd" else "adm"
    gG, gQ, L, b, x = e["gamma_G"], e["gamma_Q"], pl.L, e["y1"] - e["y0"], e["x_M"]
    vs = [v for v in res["verifications"] if v["objet"] == e["nom"] and v["famille"] in ("flexion", "tranchant") + FAM_ELEMENT]
    t_max = max((v["taux"] for v in vs if v["statut"] in CHIFFRES), default=None)
    lignes = [_ligne_tab(v, nature, gQ, gov=v["taux"] == t_max and v["statut"] in CHIFFRES, noms=calc["noms"]) for v in vs]
    # audit du 28/11/2026 (F13) : « γ_c » est le coefficient partiel du béton (1,5) ; le poids volumique de la chape est noté
    # γ_b et lu dans le moteur (Chape.gamma)
    g_txt = ("(g + γ_b·e)·b", f"({_d(pl.g)} + {_d(pl.chape.gamma)} × {_d(pl.chape.epaisseur)}) × {_d(b)}") if pl.chape else ("g·b", f"{_d(pl.g)} × {_d(b)}")
    charges = [_fx("w_G", g_txt[0], g_txt[1], _r(e["w_g"], "kN/m")),
               _fx("w_Q", "q·b", f"{_d(pl.q_presentes)} × {_d(b)}", _r(e["w_q"], "kN/m"))]
    mp = [(o, xp, P, DF.moment_ponctuel(P, xp, x, L)) for xp, P, o in e["charges"]]
    tab = _table_charges(cas, res, mp, f"M<sub>P</sub> en x = {_d(x, 3)} m")
    som = sum(m for *_, m in mp)
    m_wq = DF.moment_uniforme(e["w_q"], x, L)
    # le poids des répartiteurs posés sur l'élément, une part permanente (24/12/2026)
    mg = [(nom, xg, G, DF.moment_ponctuel(G, xg, x, L)) for xg, G, nom in e.get("poids", [])]
    if mg:
        tab += ('<div class="ck-t chp-sous">Poids des répartiteurs posés sur l\'élément</div>'
                + _table_charges(cas, res, mg, f"M<sub>G</sub> en x = {_d(x, 3)} m", ("répartiteur", "G")))
    flex = [_fx("M_G", "w_G·x·(L − x)/2", f"{_r(e['w_g'])} × {_d(x, 3)} × ({_d(L)} − {_d(x, 3)}) / 2", _r(e["M_G"], "kN·m")) if not mg else
            _fx("M_G", "w_G·x·(L − x)/2 + Σ M_G,rép", f"{_r(DF.moment_uniforme(e['w_g'], x, L))} + {_r(sum(m for *_, m in mg))}", _r(e["M_G"], "kN·m")),
            _fx("M_Q", "w_Q·x·(L − x)/2 + Σ M_P", f"{_r(m_wq)} + {_r(som)}", _r(e["M_Q"], "kN·m"))]
    if nature == "Rd":
        flex.append(_fx("M_Ed", "γ_G·M_G + γ_Q·M_Q", f"{_d(gG)} × {_r(e['M_G'])} + {_d(gQ)} × {_r(e['M_Q'])}", _r(e["M_max"], "kN·m")))
    else:
        flex.append(_fx("M_Ed", "M_G + M_Q", f"{_r(e['M_G'])} + {_r(e['M_Q'])}", _r(e["M_max"], "kN·m")))
    flex.append(_eta("η_M", e["M_max"], e["M_adm"], "kN·m", saisie=e.get("adm_saisie", False)))
    VG, VQ = DF.tranchant_uniforme(e["w_g"], L), DF.tranchant_uniforme(e["w_q"], L)
    # Σ R : la part des charges concentrées dans la réaction (P-3), lue dans V_A et V_B du moteur (projection d'affichage)
    GA, GB = (sum(DF.reactions_ponctuelle(G, xg, L)[k] for _, xg, G, _ in mg) for k in (0, 1))
    RA = (e["V_A"] - gG * (VG + GA)) / gQ - VQ if gQ else 0.0
    RB = (e["V_B"] - gG * (VG + GB)) / gQ - VQ if gQ else 0.0
    partage = _partage_p3(pl, e["index"], res)
    ptr = p.part_tranchant_element if partage else 1.0

    def v_g(appui: str, G: float) -> Tuple[str, str]:
        """La part permanente d'un appui : γ_G·V_G, avec le poids des répartiteurs s'il y en a."""
        return (f"γ_G·(V_G + Σ G_{appui})", f"{_d(gG)} × ({_r(VG)} + {_r(G)})") if mg else ("γ_G·V_G", f"{_d(gG)} × {_r(VG)}")
    (fA, vA), (fB, vB) = v_g("A", GA), v_g("B", GB)
    tranch = [_fx("V_G", "w_G·L/2", f"{_r(e['w_g'])} × {_d(L)} / 2", _r(VG, "kN"))] + (
             [_fx("Σ G_A", "Σ G·(L − x)/L", "", _r(GA, "kN")), _fx("Σ G_B", "Σ G·x/L", "", _r(GB, "kN"))] if mg else []) + [
              _fx("V_Q", "w_Q·L/2", f"{_r(e['w_q'])} × {_d(L)} / 2", _r(VQ, "kN")),
              _fx("Σ R_A", f"{_d(ptr)}·Σ P·(L − x)/L" if ptr != 1 else "Σ P·(L − x)/L", "", _r(RA, "kN")),
              _fx("Σ R_B", f"{_d(ptr)}·Σ P·x/L" if ptr != 1 else "Σ P·x/L", "", _r(RB, "kN")),
              _fx("V_A", f"{fA} + γ_Q·(V_Q + Σ R_A)", f"{vA} + {_d(gQ)} × ({_r(VQ)} + {_r(RA)})", _r(e["V_A"], "kN")),
              _fx("V_B", f"{fB} + γ_Q·(V_Q + Σ R_B)", f"{vB} + {_d(gQ)} × ({_r(VQ)} + {_r(RB)})", _r(e["V_B"], "kN")),
              _fx("V_Ed", "max(V_A ; V_B)", f"max({_r(e['V_A'])} ; {_r(e['V_B'])})", _r(e["V_max"], "kN")),
              _eta("η_V", e["V_max"], e["V_adm"], "kN", saisie=e.get("adm_saisie", False))]
    # la même vérification lue PAR MÈTRE de largeur (demande de l'ingénieur du 11/11/2026 : « on utilise souvent ça ») :
    # efforts et résistances de l'élément divisés par sa largeur b — une projection d'affichage, le taux est le même
    par_m = [_fx("m_Ed", "M_Ed / b", f"{_r(e['M_max'])} / {_d(b)}", _r(e["M_max"] / b, "kN·m/m")),
             _fx(f"m_{rd}", f"M_{rd} / b", f"{_s(e['M_adm'])} / {_d(b)}", _r(e["M_adm"] / b, "kN·m/m")),
             _fx("v_Ed", "V_Ed / b", f"{_r(e['V_max'])} / {_d(b)}", _r(e["V_max"] / b, "kN/m")),
             _fx(f"v_{rd}", f"V_{rd} / b", f"{_s(e['V_adm'])} / {_d(b)}", _r(e["V_adm"] / b, "kN/m"))]
    detail = (_groupe("Charges réparties", charges, '<div class="ck-t chp-sous">Charges concentrées portées par l\'élément</div>' + tab)
              + _groupe(f"Flexion · section x = {_m(x)} m", flex)
              + _groupe("Tranchant aux appuis A et B", tranch, f'<div class="hint">{_texte_p3(p.part_tranchant_element, partage)}</div>')
              + _groupe(f"Par mètre de largeur (b = {_d(b)} m)", par_m,
                        '<div class="hint">Les valeurs du fabricant et le calcul ci-dessus sont par élément ; divisées par la '
                        'largeur de l\'élément, elles se comparent à un calcul fait par mètre de plancher. Les taux ne changent pas.</div>'))
    to = next((v for v in vs if v["famille"] == "torsion" and v["taux"] is not None), None)
    if to:
        detail += _groupe_torsion(cas, res, pl, e, to, rd)
    zf = next((v for v in vs if v["famille"] == "zone_fissuree"), None)
    if zf:
        detail += _groupe_zone_fissuree(pl, e, zf, mp, rd)
    fis = next((v for v in vs if v["famille"] == "fissuration"), None)
    if fis:
        # (lot DH, 16/12/2026 : le moment de service a SON maximum, à SA section — pas celle du maximum de calcul)
        detail += _groupe(f"Fissuration (information) · section x = {_m(e['x_ser'])} m", [
            _fx("M_ser", "M_G + M_Q", f"{_r(e['M_G_ser'])} + {_r(e['M_Q_ser'])}", _r(fis["E"], "kN·m")),
            _fx("η_cr", "M_ser / M_cr", f"{_r(fis['E'])} / {_s(fis['R'])}", f"{C.pc(C.pct(fis['taux']))} %", "c")])
    hyps = _hyps_communes(cas, calc) + [f"élément {C.esc(e['nom'])} : y de {_d(e['y0'], 3)} à {_d(e['y1'], 3)} m"]
    return _fenetre(f"el-{e['index']}", f"Élément {C.esc(e['nom'])}", f"cas {C.esc(cas['nom'])} · flexion et tranchant · M<sub>{rd}</sub>, V<sub>{rd}</sub> "
                    f"du catalogue", hyps, lignes, detail)


def _fen_dalle(cas: Dict, calc: Dict) -> str:
    """La fenêtre de la dalle (ou de la prédalle) : résistances par mètre (formules de l'application inversées),
    charges réparties, largeurs efficaces de chaque charge, moment et tranchant de la bande gouvernante."""
    pl, p, res = calc["plancher"], calc["params"], calc["res"]
    rdl = RS.resistance_dalle(pl)
    L = pl.portee_calcul()
    vs = [v for v in res["verifications"] if v["famille"] in ("flexion", "tranchant")]
    t_max = max((v["taux"] for v in vs), default=None)
    lignes = [_ligne_tab(v, "service", p.gamma_Q, gov=v["taux"] == t_max, noms=calc["noms"]) for v in vs]
    d_mm, h_mm = pl.d * 1e3, pl.h * 1e3
    resist = [_fx("f_yd", "f_yk / γ_s", f"{_d(pl.fyk)} / {_d(pl.gamma_s)}", _r(rdl["fyd"], "N/mm²")),
              _fx("M_adm,b", "α_b·μ·b·d² / 10⁶", f"{_d(rdl['alpha_b'])} × {_d(rdl['mu'])} × 1000 × {_d(d_mm, 1)}² / 10⁶", _r(rdl["M_adm_beton"], "kN·m/m")),
              _fx("M_adm,s", "A_s·f_yd·0,9·d / 10⁶", f"{_d(pl.As_inf)} × {_v(rdl['fyd'], 'N/mm²')} × 0,9 × {_d(d_mm)} / 10⁶", _r(rdl["M_adm_acier"], "kN·m/m")),
              _fx("M_adm", "min(M_adm,b ; M_adm,s)", f"min({_r(rdl['M_adm_beton'])} ; {_r(rdl['M_adm_acier'])})", _r(rdl["M_adm"], "kN·m/m")),
              _fx("τ_adm,I", "0,016·f_ck,cube / 1,05", f"0,016 × {_d(rdl['fck_cube'])} / 1,05", _r(rdl["tau_adm_I"], "N/mm²")),
              _fx("V_adm", "τ_adm,I·0,75·b·h / 10³", f"{_v(rdl['tau_adm_I'], 'N/mm²')} × 0,75 × 1000 × {_d(h_mm, 1)} / 10³", _r(rdl["V_adm"], "kN/m"))]
    w = pl.g_total()
    rep = ([_fx("w", "25·h + γ_r·h_1 + q", f"{_d(pl.gamma_beton)} × {_d(pl.h)} + {_d(pl.gamma_revetement)} × {_d(pl.h1)} + "
                f"{_d(pl.q_presentes)}", _r(w, "kN/m²"))] if pl.h1 > 0 else
           [_fx("w", "25·h + q", f"{_d(pl.gamma_beton)} × {_d(pl.h)} + {_d(pl.q_presentes)}", _r(w, "kN/m²"))])
    lign = []
    sortes = {c["ref"]: c["type"] for c in cas["charges"]}
    groupes: Dict[str, List] = {}
    # (24/12/2026) le poids d'un répartiteur est une charge de plus, à la place et sur la largeur de ce qu'il transmet
    for pt in res.get("patches", []) + [{"ref": f"poids · {g['nom']}", "x": g["x"], "y": g["y"], "b": g["b"], "P": g["G"]} for g in res.get("poids", [])]:
        bm, bvA, bvB, _ = V._largeurs(pl, pt, p)
        o = pt.get("origine")
        cle = o if sortes.get(o) in ("lineaire", "surfacique") else pt["ref"]
        groupes.setdefault(cle, []).append((pt["x"], pt["y"], pt["P"], DF.t_y(pt["b"], pl.h1, pl.h, L), bm, bvA, bvB))

    def etendue(vals, u):
        return _r(vals[0], u) if max(vals) - min(vals) < 5e-4 else f"{_v(min(vals), u)}–{_r(max(vals), u)}"

    def position(vals):
        # (lot DH, étape 4, R8 — décision du bureau du 19/12/2026) la position d'une empreinte après répartition par la
        #  règle des mètres (C.metres) : telle que saisie sur le millimètre (« 2,005 m », sans répartiteur), deux
        #  décimales si un répartiteur la calcule
        if max(vals) - min(vals) < 5e-4:
            return f"{C.metres(vals[0])}{C.NBSP}m"
        return f"{C.metres(min(vals))}–{C.metres(max(vals))}{C.NBSP}m"
    for cle, morceaux in groupes.items():
        col = list(zip(*morceaux))
        nom = C.esc(cle) + (f" <small>({len(morceaux)} morceaux)</small>" if len(morceaux) > 1 else "")
        lign.append((nom, position(col[0]), position(col[1]), _r(sum(col[2]), "kN"),
                     *(etendue(c, "m") for c in col[3:])))
    tab = _mini_table(("charge", "x", "y", "P", "t<sub>y</sub>", "b<sub>m</sub>", "b<sub>v,A</sub>", "b<sub>v,B</sub>"), lign) if lign else \
        '<div class="hint">Aucune charge concentrée.</div>'
    par = "par le béton" if rdl["gouverne_M"] == "béton" else "par l'acier"
    detail = _groupe(f"Résistance par mètre · {C.esc(rdl['classe'])} (M gouverné {par})", resist)
    detail += _groupe("Charges réparties", rep, '<div class="hint">Poids propre de la dalle'
                      + (" et de son revêtement h<sub>1</sub>" if pl.h1 > 0 else "") + ' (25 kN/m³) et charges présentes, par mètre carré.</div>')
    detail += _groupe("Largeurs efficaces des charges concentrées (Heft 240)", [],
                      '<div class="hint">t<sub>y</sub> = b<sub>0</sub> + 2·h<sub>1</sub> + h ≤ 0,8·L ; '
                      'b<sub>m</sub> = t<sub>y</sub>' + (f" + k·x·(1 − x/L), k = {_d(p.k_flexion_heft240)}" if p.k_flexion_heft240 is not None else " (k non transcrit)") +
                      ' ; b<sub>v</sub> = t<sub>y</sub> + 0,5·a (a : distance à l\'appui)</div>' + tab, large=True)
    fl = next((v for v in vs if v["famille"] == "flexion"), None)
    if fl:
        x = fl.get("x", L / 2)
        Mw = DF.moment_uniforme(w, x, L)
        detail += _groupe(f"Flexion · section x = {_m(x)} m, {PS._html(fl['objet'], calc["noms"])}", [
            _fx("M_w", "w·x·(L − x)/2", f"{_r(w)} × {_d(x, 3)} × ({_d(L)} − {_d(x, 3)}) / 2", _r(Mw, "kN·m/m")),
            _fx("M_P", "max_y Σ M_P,i / b_m,i", "", _r(fl["E"] - Mw, "kN·m/m")),
            _fx("M", "M_w + M_P", f"{_r(Mw)} + {_r(fl['E'] - Mw)}", _r(fl["E"], "kN·m/m")),
            _eta("η_M", fl["E"], fl["R"], "kN·m/m")])
    tr = next((v for v in vs if v["famille"] == "tranchant"), None)
    if tr:
        Vw = DF.tranchant_uniforme(w, L)
        detail += _groupe(f"Tranchant · {PS._html(tr['objet'], calc["noms"])}", [
            _fx("V_w", "w·L/2", f"{_r(w)} × {_d(L)} / 2", _r(Vw, "kN/m")),
            _fx("v_P", "max_y Σ R_i / b_v,i", "", _r(tr["E"] - Vw, "kN/m")),
            _fx("V", "V_w + v_P", f"{_r(Vw)} + {_r(tr['E'] - Vw)}", _r(tr["E"], "kN/m")),
            _eta("η_V", tr["E"], tr["R"], "kN/m")])
    return _fenetre("dalle", f"{PS.TYPES_COURTS[pl.type]} · flexion et tranchant", f"cas {C.esc(cas['nom'])} · contraintes admissibles, par mètre de largeur",
                    _hyps_communes(cas, calc), lignes, detail)


def _fen_local(cas: Dict, calc: Dict) -> str:
    """Les effets locaux : pression sur la membrure des hourdis (P-5), ou pression localisée et poinçonnement de la
    dalle (EN 1992-1-1 §6.7 et §6.4, P-9) — le tableau de toutes les charges, le détail des plus défavorables."""
    pl, p, res = calc["plancher"], calc["params"], calc["res"]
    vs = [v for v in res["verifications"] if v["famille"] == "local"]
    nature = getattr(pl, "nature", "service")

    def cle(v):
        return (v["statut"] == "nok", v["taux"] if v["taux"] is not None else -1.0, v["E"] or 0.0)
    pire = max(vs, key=cle) if vs else None
    tries = sorted(vs, key=cle, reverse=True)
    MAX_LIGNES = 8
    lignes = [_ligne_tab(v, nature, p.gamma_Q, gov=v is pire, nom="Local", noms=calc["noms"]) for v in tries[:MAX_LIGNES]]
    # chaque charge, et les charges voisines que le moteur juge aussi ensemble (24/12/2026)
    patches = {pt["ref"]: pt for pt in res.get("patches", []) + res.get("groupes", [])}
    detail = ""
    vus = []
    for v in sorted(vs, key=cle, reverse=True):
        ref = v["objet"].split(" sous ", 1)[-1]
        if ref in vus or ref not in patches or len(vus) >= 3:
            continue
        vus.append(ref)
        pt = patches[ref]
        a, b = pt["a"] * 1e3, pt["b"] * 1e3
        if pl.type == "hourdis":
            e = pl.chape.epaisseur * 1e3 if pl.chape else 0.0
            fx = [_fx("p", "P / ((a + 2e)·(b + 2e))" if e else "P / (a·b)",
                      f"{_r(pt['P'])} × 10³ / ({_d(a + 2 * e, 1)} × {_d(b + 2 * e, 1)})", _r(v["E"], "N/mm²")) if "groupe" not in pt else
                  _fx("p", "Σ P / A, l'aire que ces charges couvrent ensemble", f"{_r(pt['P'])} × 10³ / {_v(pt['P'] * 1e3 / pt['pression'], 'mm²')}",
                      _r(v["E"], "N/mm²"))]
            fx.append(_eta("η", v["E"], v["R"], "N/mm²", saisie=v.get("R_saisie", False)) if v["R"] else
                      _fx("p_adm", "", "", "répartiteur exigé" if v["statut"] == "nok" else "non renseignée", "r" if v["statut"] == "nok" else "c"))
            detail += _groupe(f"Membrure sous {C.esc(ref)}" + (f" · via {C.esc(PS._court(pt['repartiteur'] or ''))}" if pt.get("repartiteur") else ""), fx)
        else:
            fck = RS.resistance_dalle(pl)["fck"]
            a, b, (e1, e2) = V.geometrie_locale(pl, pt)
            plr, po = V.effets_locaux_dalle(pl, pt, p)
            u1_txt = {"intérieur": ("2·(a + b) + 2π·2d", f"2 × ({_d(a, 1)} + {_d(b, 1)}) + 4π × {_d(pl.d * 1e3, 1)}"),
                      "bord": ("2·(e + b) + a + 2π·d", f"2 × ({_d(min(e1, e2), 1)} + {_d(b, 1)}) + {_d(a, 1)} + 2π × {_d(pl.d * 1e3, 1)}"),
                      "deux bords": ("2·(e_1 + b + e_2)", f"2 × ({_d(e1, 1)} + {_d(b, 1)} + {_d(e2, 1)})")}[po["contour"]]
            # des charges voisines jugées ensemble : a × b est leur enveloppe ; en biais, leur plus court tour est plus court qu'elle
            ensemble = len(pt.get("aires", ())) > 1
            biais = ensemble and po["u0_mm"] < 2 * (a + b) - 0.05
            if biais and po["contour"] != "deux bords":
                u1_txt = ("u_0 + 2π·2d", f"{_v(po['u0_mm'], 'mm')} + 4π × {_d(pl.d * 1e3, 1)}") if po["contour"] == "intérieur" else ("contour de bord", "")
            tour = _fx("u_0", "le plus court tour des semelles", "", _r(po["u0_mm"], "mm"))
            charges = [x["P"] for x in res["patches"] if x["ref"] in pt.get("groupe", ())]
            fx = ([_fx("P", "Σ P", " + ".join(_r(P) for P in charges) if len(charges) <= 6 else f"{len(charges)} charges", _r(pt["P"], "kN"))]
                  if len(charges) > 1 else []) + [
                  _fx("f_cd", "α_cc·f_ck / γ_c", f"{_d(p.alpha_cc)} × {_d(fck)} / {_d(p.gamma_c)}", _r(plr["f_cd"], "N/mm²")),
                  _fx("A_c0", "l'aire que couvrent les semelles", "", _r(plr["A_c0"], "mm²")) if ensemble else
                  _fx("A_c0", "a·b", f"{_d(a, 1)} × {_d(b, 1)}", _r(plr["A_c0"], "mm²")),
                  _fx("A_c1", "min(3a ; a + h)·min(3b ; b + h ; b + 2e)" if plr.get("borne_bord") else "min(3a ; a + h)·min(3b ; b + h)",
                      f"{_d(plr['a1'], 1)} × {_d(plr['b1'], 1)}", _r(plr["A_c1"], "mm²")),
                  _fx("F_Rdu", "min(A_c0·f_cd·√(A_c1/A_c0) ; 3·f_cd·A_c0)",
                      f"min({_v(plr['A_c0'], 'mm²')} × {_v(plr['f_cd'], 'N/mm²')} × √({_v(plr['A_c1'], 'mm²')} / {_v(plr['A_c0'], 'mm²')}) ; "
                      f"3 × {_v(plr['f_cd'], 'N/mm²')} × {_v(plr['A_c0'], 'mm²')}) / 10³", _r(plr["F_Rdu_kN"], "kN")),
                  _eta("η_loc", p.gamma_Q * pt["P"], plr["F_Rdu_kN"], "kN"),
                  *([tour] if biais else []),
                  _fx("u_1", u1_txt[0], u1_txt[1], _r(po["u1_mm"], "mm")),
                  _fx("k", "1 + √(200/d) ≤ 2", f"1 + √(200 / {_d(pl.d * 1e3, 1)})", _d(po["k"], 3)),
                  _fx("v_Rd,c", "max(0,18/γ_c·k·(100·ρ_l·f_ck)^(1/3) ; 0,035·k^1,5·√f_ck)",
                      f"max(0,18 / {_d(p.gamma_c)} × {_d(po['k'], 3)} × (100 × {_d(po['rho_l'], 5)} × {_d(fck)})^(1/3) ; "
                      f"0,035 × {_d(po['k'], 3)}^1,5 × √{_d(fck)})", _r(po["v_Rd_c"], "N/mm²")),
                  _fx("v_Ed", "β·γ_Q·P / (u_1·d)", f"{_d(p.beta_poinconnement)} × {_d(p.gamma_Q)} × {_v(pt['P'], 'kN')} × 10³ / ({_v(po['u1_mm'], 'mm')} × {_d(pl.d * 1e3, 1)})",
                      _r(po["v_Ed"], "N/mm²")),
                  _eta("η_p", po["v_Ed"], po["v_Rd_c"], "N/mm²")]
            if "v_Rd_max" in po:
                nu = 0.6 * (1 - fck / 250)                    # ν de l'EN 1992-1-1 (6.6N), écrit avec la valeur que le moteur a prise
                fx += [*([] if biais else [_fx("u_0", "2·(a + b)", f"2 × ({_d(a, 1)} + {_d(b, 1)})", _r(po["u0_mm"], "mm"))]),
                       _fx("v_Ed,0", "β·γ_Q·P / (u_0·d)", f"{_d(p.beta_poinconnement)} × {_d(p.gamma_Q)} × {_v(pt['P'], 'kN')} × 10³ / "
                           f"({_v(po['u0_mm'], 'mm')} × {_d(pl.d * 1e3, 1)})", _r(po["v_Ed0"], "N/mm²")),
                       _fx("v_Rd,max", "c·ν·f_cd, ν = 0,6·(1 − f_ck/250)", f"{_d(p.coef_vrd_max)} × {_d(nu, 4)} × {_v(plr['f_cd'], 'N/mm²')}",
                           _r(po["v_Rd_max"], "N/mm²")),
                       _eta("η_0", po["v_Ed0"], po["v_Rd_max"], "N/mm²")]
            # (réunion de l'étape 5 — la garde des écritures a TROUVÉ : « 800 × 2700 mm » dans ce titre, « 2 700 » dans la formule dessous)
            detail += _groupe(f"Sous {C.esc(ref)} · {'enveloppe ' if ensemble else ''}" + C.milliers(f"a × b = {_d(a, 1)} × {_d(b, 1)} mm"), fx)
    if pl.type == "hourdis":
        hyps = [f"p<sub>adm</sub> du fabricant : {_s(pl.p_loc_adm, 'N/mm²') if pl.p_loc_adm else 'non renseignée'}",
                ("diffusion à 45° dans la chape de " + _s(pl.chape.epaisseur * 1e3, "mm")) if pl.chape else "sans chape",
                "P = charge de service × φ, sous l'aire efficace du répartiteur s'il y en a un"]
    else:
        hyps = [f"EN 1992-1-1 §6.7 et §6.4 · ELU, γ<sub>Q</sub> = {_d(p.gamma_Q)} sur la charge",
                f"γ<sub>c</sub> = {_d(p.gamma_c)} · α<sub>cc</sub> = {_d(p.alpha_cc)} · β = {_d(p.beta_poinconnement)}",
                f"d = {_s(pl.d * 1e3, 'mm')} · ρ<sub>l</sub> = √(ρ<sub>ly</sub>·ρ<sub>lz</sub>) = √({_d(pl.rho_ly, 5)} × "
                f"{_d(pl.rho_lz, 5)}) = {_d(pl.rho_l, 5)}",
                "ρ<sub>lz</sub> en travers : " + ("20 % de ρ<sub>ly</sub>, le minimum que garantit la case « armature transversale "
                                                   "≥ 20 % »" if pl.armature_transversale_ok else "0, sans la case : v<sub>Rd,c</sub> = v<sub>min</sub>"),
                "près d'un bord libre (y = 0, y = B) : aire coupée au bord, contour de bord s'il est plus court (§6.4.2(4)), "
                "A<sub>c1</sub> dans le béton (§6.7)"]
        if res.get("groupes"):
            hyps.append(f"semelles à moins de 4d = {_s(4e3 * pl.d, 'mm')} l'une de l'autre : jugées aussi ensemble, Σ P sur leur enveloppe (§6.4.2(1))")
    reste = tries[MAX_LIGNES:]
    t_reste = max((v["taux"] for v in reste if v["taux"] is not None), default=None)
    pied = (f'<div class="ck-autres">{C.compte(len(vs), "vérification locale", "vérifications locales", "aucune")}, les plus défavorables d\'abord'
            + (f" ; les {len(reste)} autres restent sous {C.pc(C.pct(t_reste))} % (vue « Détail »)" if reste and t_reste is not None else "")
            + (f" ; le détail montre les {len(vus)} premières." if len(vs) > len(vus) else ".") + "</div>")
    return _fenetre("local", "Effets locaux", f"cas {C.esc(cas['nom'])} · sous chaque appui, après répartition", hyps, lignes, detail, pied)


def _groupe_bois(v: Dict, gQ: float) -> str:
    """Le détail d'une vérification propre au bois d'un répartiteur (``repartiteurs_bois``) : la résistance, réduite comme f l'est de
    f_m,k, puis l'effet — chaque nombre est celui du moteur."""
    b = v["bois"]
    ecrase = v["critere"] == RB.ECRASEMENT
    fk = "f_c,90" if ecrase else "f_v"
    fx = [_fx("k", f"min(f/f_m,k ; {_d(b['k_max'], 3)})", f"min({_d(b['f'])}/{_d(b['fm_k'])} ; {_d(b['k_max'], 3)})", _d(b["k"], 3)),
          _fx(f"{fk},d", f"k·{fk},k", f"{_d(b['k'], 3)} × {_d(b['fc90_k' if ecrase else 'fv_k'])}", _r(b["fc90_d" if ecrase else "fv_d"], "N/mm²"))]
    if ecrase:
        fx += [_fx("l_ef", f"l + 2 × {_d(RB.BD.MAJORATION_APPUI)} mm au plus", f"{_d(v['l'])} + {_d(v['l_ef'] - v['l'])}", _r(v["l_ef"], "mm")),
               _fx("σ_c,90,d", "γ_Q·P/(b·l_ef)", f"{_d(gQ)} × {_r(v['P'])} × 10³/({_d(v['b'])} × {_d(v['l_ef'])})", _r(v["E"], "N/mm²")),
               _fx("limite", "k_c,90·f_c,90,d", f"{_d(v['kc90'])} × {_r(b['fc90_d'], '')}", _r(v["R"], "N/mm²"))]
    else:
        fx += [_fx("V", f"à h = {_d(v['h'])} mm du bord de la semelle", "", _r(v["V"], "kN")),
               _fx("τ_d", f"{_d(RB.BD.COEF_TAU_RECTANGLE)}·γ_Q·V/(k_cr·b·h)",
                   f"{_d(RB.BD.COEF_TAU_RECTANGLE)} × {_d(gQ)} × {_r(v['V'])} × 10³/({_d(v['k_cr'])} × {_d(v['b'])} × {_d(v['h'])})", _r(v["E"], "N/mm²"))]
    sous = v.get("sous") or v["objet"].split(" sous ", 1)[-1]
    return _groupe(f"{v['critere'].capitalize()} sous {C.esc(sous)} · {C.esc(b['classe'])}, EN 1995-1-1 §{'6.1.5' if ecrase else '6.1.7'}",
                   fx + [_eta("η", v["E"], v["R"], "N/mm²")],
                   f'<div class="hint">b et l — {RB.DECALEE}.</div>' if v.get("decalee") else "")


def _fen_plateau(cas: Dict, calc: Dict) -> str:
    """Les plateaux : la bande efficace c = t·√(f/(3·p_Ed)) de chaque côté de l'empreinte (EN 1993-1-8 §6.2.5,
    distribution plastique), plafonnée au bord du plateau ; l'aire efficace qui en résulte."""
    p, res, index = calc["params"], calc["res"], calc["index"]
    vs = [v for v in res["verifications"] if v["famille"] == "plateau"]
    lignes = [_ligne_tab(v, "Rd", p.gamma_Q, nom="Plateau", noms=calc["noms"]) for v in vs]
    patches = {pt["ref"]: pt for pt in res.get("patches", [])}
    detail = ""
    for v in [v for v in vs if not v.get("critere")][:4]:
        ref = v["objet"].split(" sous ", 1)[-1]
        pt, e, pla = patches.get(ref), index["empreintes"].get(ref), index["plateaux"].get(ref)
        if not (pt and e and pla):
            continue
        a, b = e.a * 1e3, e.b * 1e3
        if pla.rigide_declare:
            fx = [_fx("a_eff × b_eff", "A × B (plaque déclarée rigide)", "", f"{_d(pla.A)} × {_d(pla.Bp)} mm"),
                  _fx("p", "P / (A·B)", f"{_r(pt['P'])} × 10³ / ({_d(pla.A)} × {_d(pla.Bp)})", _r(pt["pression"], "N/mm²"))]
        else:
            pEd = p.gamma_Q * pt["P"] * 1e3 / (v["a_eff"] * v["b_eff"])
            c_brut = RP.bande_c(pla.t, pla.f, pEd)
            t_max = (" ; t", f" ; {_d(pla.t)}") if v.get("massif") else ("", "")       # un bois massif : c ≤ t
            fx = [_fx("p_Ed", "γ_Q·P / (a_eff·b_eff)", f"{_d(p.gamma_Q)} × {_r(pt['P'])} × 10³ / ({_v(v['a_eff'], 'mm')} × {_v(v['b_eff'], 'mm')})", _r(pEd, "N/mm²")),
                  _fx("c", "t·√(f / (3·p_Ed))", f"{_d(pla.t)} × √({_d(pla.f)} / (3 × {_v(pEd, 'N/mm²')}))", _r(c_brut, "mm")),
                  (_fx("c_max", f"min((A − 2|Δx| − a)/2 ; (B − 2|Δy| − b)/2{t_max[0]})",
                       f"min(({_d(pla.A)} − {_d(2 * abs(pla.dx) * 1e3)} − {_d(a)})/2 ; ({_d(pla.Bp)} − "
                       f"{_d(2 * abs(pla.dy) * 1e3)} − {_d(b)})/2{t_max[1]})", _r(v["R"], "mm")) if (pla.dx or pla.dy) else
                   _fx("c_max", f"min((A − a)/2 ; (B − b)/2{t_max[0]})", f"min(({_d(pla.A)} − {_d(a)})/2 ; ({_d(pla.Bp)} − {_d(b)})/2{t_max[1]})",
                       _r(v["R"], "mm"))),
                  _fx("a_eff", "a + 2·min(c ; c_max)", f"{_d(a)} + 2 × {_r(v['E'])}", _r(v["a_eff"], "mm")),
                  _fx("b_eff", "b + 2·min(c ; c_max)", f"{_d(b)} + 2 × {_r(v['E'])}", _r(v["b_eff"], "mm")),
                  _fx("p", "P / (a_eff·b_eff)", f"{_r(pt['P'])} × 10³ / ({_v(v['a_eff'], 'mm')} × {_v(v['b_eff'], 'mm')})", _r(pt["pression"], "N/mm²"))]
        etat = ("le plateau travaille en entier" if pt["complet"] else "pression admissible du fournisseur à renseigner" if pla.rigide_declare
                else f"part efficace {C.pc(C.pct(v.get('part_efficace') or 0))} %")
        if v.get("massif"):
            etat += f" ; {V.BOIS_MASSIF}"
        if pla.dx or pla.dy:
            etat += (" ; plateau décalé : la charge reste sous la semelle, l'aire efficace est centrée sur elle dans la partie du "
                     "plateau symétrique autour d'elle")
        detail += _groupe(f"{C.esc(PS._court(pla.nom))} sous {C.esc(ref)}", fx, f'<div class="hint">{etat}.</div>')
        detail += "".join(_groupe_bois(w, p.gamma_Q) for w in vs if w.get("critere") and w["E"] is not None and w["objet"] == v["objet"])
    hyps = [f"EN 1993-1-8 §6.2.5 · distribution plastique · γ<sub>Q</sub> = {_d(p.gamma_Q)} sur la pression",
            "f = f<sub>y</sub>/γ<sub>M0</sub> (acier) ou f<sub>m,d</sub> (bois, OSB), saisi avec sa source"]
    return _fenetre("plateau", "Plateaux sous les appuis", f"cas {C.esc(cas['nom'])} · aire efficace de chaque plateau", hyps, lignes, detail)


def _groupe_sens_porteur(v: Dict, calc: Dict) -> str:
    """Une charge sur une filière DANS LE SENS PORTEUR (verification._appliquer_filiere) : la console c que porte le profilé
    et la longueur a + 2c sur laquelle il étale l'effet local — la flexion du plancher, elle, garde la charge à sa place."""
    p = calc["params"]
    nom, _, ref = v["objet"].partition(" sous ")
    f = next((x for x in calc["index"]["filieres"].values() if x.nom == nom), None)
    if f is None:
        return ""
    M, Fd, a = v["M_Rd"], v["F_d"], v["a"] / 1e3
    return _groupe(f"{C.esc(nom)} sous {C.esc(ref)} · dans le sens porteur, L = {_d(f.longueur, 3)} m", [
        _fx("M_Rd", "W_el·f_y / γ_M0", f"{_d(f.W_el, 1)} × 10³ × {_d(f.fy)} / {_d(f.gamma_M0)} / 10⁶", _r(M, "kN·m")),
        _fx("F_d", "γ_Q·P", f"{_d(p.gamma_Q)} × {_r(Fd / p.gamma_Q)}", _r(Fd, "kN")),
        _fx("c", "(2·M_Rd + √(4·M_Rd² + 2·F_d·M_Rd·a)) / F_d",
            f"(2 × {_r(M)} + √(4 × {_r(M)}² + 2 × {_r(Fd)} × {_r(M)} × {_d(a, 3)})) / {_r(Fd)}", _r(RP.console_filiere(Fd, a, M) * 1e3, "mm")),
        _fx("c_max", "de la semelle au bout de la filière", "", _r(v["R"], "mm")),
        _fx("a_eff", "a + 2·min(c ; c_max)", f"{_d(v['a'])} + 2 × {_r(v['E'])}", _r(v["a_eff"], "mm"))],
        f'<div class="hint">{C.symb_math("c : p·c²/2 = M_Rd sous la pression p = F_d/(a + 2c). La charge garde son abscisse pour la flexion et le tranchant.")}</div>')


def _fen_filiere(cas: Dict, calc: Dict) -> str:
    """Les filières : poutre sur appuis élastiques (un ressort par élément), réactions, flexion à l'ELU ; dans le sens
    porteur, la longueur de l'effet local sous chaque charge."""
    p, res, index = calc["params"], calc["res"], calc["index"]
    vs = [v for v in res["verifications"] if v["famille"] == "filiere"]
    t_max = max((v["taux"] for v in vs if v["taux"] is not None), default=None)
    lignes = [_ligne_tab(v, "Rd", p.gamma_Q, gov=v["taux"] is not None and v["taux"] == t_max, nom="Filière", noms=calc["noms"]) for v in vs]
    fils = {f.nom: f for f in index["filieres"].values()}
    detail = ""
    for v in vs:
        f = fils.get(v["objet"])
        if f is None or v["E"] is None:
            continue
        if v.get("critere"):
            detail += _groupe_bois(v, p.gamma_Q)
            continue
        reac = [(C.esc(pt["ref"].split("→")[-1]), _r(pt["P"], "kN")) for pt in res.get("patches", []) if pt.get("repartiteur") == f.nom and pt["via"] == "filiere"]
        tab = _mini_table(("élément", "réaction"), reac) if reac else ""
        souleves = v.get("souleve") or []
        apres = tab + (f'<div class="hint">{"Éléments soulevés" if len(souleves) > 1 else "Élément soulevé"} : {C.esc(", ".join(souleves))} — le modèle linéaire n\'est plus exact.</div>' if souleves else "")
        if v.get("ecart"):
            apres += (f'<div class="hint">Charge à {_d(abs(v["ecart"]) * 1e3, 1)} mm de l\'axe du profilé : les réactions sont posées sous elle, sur '
                      f'{_d(v["larg"] * 1e3, 1)} mm de semelle.</div>')
        detail += _groupe(f"{C.esc(f.nom)} · L = {_m(f.longueur)} m", [
            _fx("M_max", "poutre sur ressorts k = 3·E·I·L/(a²·(L − a)²)", "", _r(v["E_service"], "kN·m")),
            _fx("M_Rd", "W_el·f_y / γ_M0", f"{_d(f.W_el, 1)} × 10³ × {_d(f.fy)} / {_d(f.gamma_M0)} / 10⁶", _r(v["R"], "kN·m")),
            _fx("M_Ed", "γ_Q·M_max", f"{_d(p.gamma_Q)} × {_r(v['E_service'])}", _r(v["E"], "kN·m")),
            _eta("η", v["E"], v["R"], "kN·m")], apres)
    sens = [v for v in vs if v.get("unite") == "mm"]
    detail += "".join(_groupe_sens_porteur(v, calc) for v in sens)
    travers = any(f["orientation"] == V.EN_TRAVERS for f in res["filieres"])        # (un bois dans le sens porteur a d'autres lignes que les siennes)
    hyps = (["poutre d'Euler sur appuis élastiques · un ressort par élément"] if travers else []) + [
        f"ELU : γ<sub>Q</sub> = {_d(p.gamma_Q)} sur les charges de chantier", "poids propre de la filière négligé"]
    return _fenetre("filiere", "Filières", f"cas {C.esc(cas['nom'])} · réactions sur les éléments et flexion", hyps, lignes, detail)


def _fen_joint(cas: Dict, calc: Dict) -> str:
    p, res = calc["params"], calc["res"]
    vs = [v for v in res["verifications"] if v["famille"] == "joint"]
    lignes = [_ligne_tab(v, "Rd", p.gamma_Q, nom="Joint", noms=calc["noms"]) for v in vs]
    fx = []
    for v in vs[:6]:
        fx.append(_fx("γ_Q·F", C.esc(v["objet"]), f"{_d(p.gamma_Q)} × {_r(v['E_service'])}", _r(v["E"], "kN")))
    if p.joint_adm_kN_m is not None and p.joint_longueur_m is not None:
        cap = p.joint_adm_kN_m * p.joint_longueur_m
        fx.append(_fx("R_j·ℓ_j", "", f"{_d(p.joint_adm_kN_m)} × {_d(p.joint_longueur_m)}", _r(cap, "kN")))
    hyps = ["parts de la figure C.1 de l'EN 1168",
            f"résistance du joint : {_r(p.joint_adm_kN_m, 'kN/m') if p.joint_adm_kN_m is not None else 'à transcrire'}"
            f" · longueur mobilisée : {_r(p.joint_longueur_m, 'm') if p.joint_longueur_m is not None else 'à transcrire'}"]
    return _fenetre("joint", "Joints longitudinaux", f"cas {C.esc(cas['nom'])} · effort transmis par chaque joint", hyps, lignes,
                    _groupe("Efforts transmis", fx))
