# -*- coding: utf-8 -*-
"""Les formules de la vérification, écrites comme à la main, pour la méthode
CHOISIE — note (page 1) et écran (onglet Détail).

Chaque ligne est une substitution « grandeur = formule = valeurs = résultat »
(``Sub`` du kit des assemblages, ``acier.assemblages….formules``) : le gabarit
Python de la formule est rempli une fois avec les symboles, une fois avec les
nombres tels qu'ils sont imprimés, et ``verifier(sub)`` ré-évalue le gabarit
imprimé pour retrouver le résultat du moteur — ce qui rend chaque formule de
la note TESTABLE (la leçon de l'audit béton du 21/09/2026, reprise ici).

Rien n'est recalculé : tous les nombres sont ceux de ``etat.verifier`` (le
point gouvernant, les propriétés du groupe, les limites) ; les formules ne
font que les relier.
"""
import re
from collections import Counter
from dataclasses import replace
from typing import Dict, List, Tuple

from acier.assemblages.poutre_poutre.doubles_cornieres.formules import Sub, fmt, morceaux as _morceaux_kit, rendre, verifier  # noqa: F401 (ré-exportés)

from . import criteres as K
from .affichage import decimales_saisie, taux_texte

# ------------------------------------------------------------------ l'écriture (jamais le calcul), commune à l'écran et à la note
# (un terme négatif élevé à une puissance s'écrit entre parenthèses : la règle a UNE écriture, ``acier.substitution
# .parentheses``, que la forme numérique de chaque substitution suit — sa copie d'ici, « parentheses », y est fondue
# depuis le lot NA4 4/7, constat 12 de la relecture NA3)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


_MAX_DE_TAUX = re.compile(r"max\([A-Za-z_]\w*(?:, [A-Za-z_]\w*)+\)")


def max_en_pourcentage(s: Sub, parts: List[str]) -> List[str]:
    """Un taux « η = max(η_c, η⊥) » écrit ses deux termes en pourcentage, comme son résultat : « max(60,7 % ; 40,8 %) =
    60,7 % » et non « max(0,6069, 0,4081) = 60,7 % » (SDR-12). Seul un max de TAUX nommés (``_MAX_DE_TAUX``) : le
    plafond signé « η⊥ = max(σ⊥, 0)/lim_⊥ » garde ses contraintes. Les autres substitutions passent telles quelles."""
    if s.nd != -1 or not _MAX_DE_TAUX.fullmatch(s.template) or len(parts) < 3:
        return parts
    termes = [s.vals[k][1] for k in _IDENT.findall(s.template) if k in s.vals]
    return parts[:-1] + ["max(" + " ; ".join(taux_texte(v) for v in termes) + ")"]


# les grandeurs qu'une ligne de la note a déjà imprimées à une décimale (σ⊥, τ⊥, τ∥ au point gouvernant ; I_x, I_y du
# groupe) : reprises dans une formule plus bas, elles s'y écrivent de même (SDR-12 : « τ∥ = 31,6 » puis « 31,58² »)
UNE_DECIMALE = ("σ⊥", "τ⊥", "τ∥", "σ", "I_x", "I_y")


def morceaux(s: Sub, reprises: int = 1) -> Tuple[List[str], str]:
    """Les membres d'une substitution tels que la NOTE les écrit (``morceaux`` du kit — les termes négatifs élevés à une
    puissance y sont déjà entre parenthèses —, puis ``max_en_pourcentage``, et les grandeurs de ``UNE_DECIMALE`` à
    ``reprises`` décimales — une, ou deux dans la note « à la main » du 07/12/2026, qui imprime σ⊥, τ⊥, τ∥ à deux
    décimales dans sa projection sur la gorge, comme la carte).
    Les substitutions elles-mêmes ne changent pas : l'écran du site et l'écran Streamlit (parité des nombres,
    tests/test_api_web_soudures.py section B), comme l'écran du garde-corps (ses photos), écrivent les leurs."""
    vals = {k: (v[0], v[1], reprises) if len(v) == 2 and v[0] in UNE_DECIMALE else v for k, v in s.vals.items()}
    s1 = replace(s, vals=vals)
    parts, r = _morceaux_kit(s1)
    if s.nd == -1:
        # un TAUX s'écrit par la règle unique du module (``affichage.taux_texte`` : deux décimales si une seule cachait le
        # franchissement de 100 %), comme la carte, le ◉ et l'écran. Avant (relecture du 04/12/2026), le kit l'écrivait à une
        # décimale : CHS en torsion à 99,96 % « conforme » et à 100,04 % « non conforme », la formule de la note disait
        # « η = |f|/F_w,Rd = 831,1/831,4 = 100,0 % » dans les deux cas
        r = taux_texte(s.res)
    return max_en_pourcentage(s1, parts), r


def ecrire(s: Sub, reprises: int = 1) -> str:
    """La ligne « grandeur = formule = valeurs = résultat » de la note (``rendre`` du kit, écrit par ``morceaux``)."""
    parts, r = morceaux(s, reprises)
    return " = ".join(parts + [r])

# le critère de chaque méthode, en typographie mathématique (mini-LaTeX de ndc_pdf/mathx)
CRITERES_MATH = {
    # le plafond est SIGNÉ (σ⊥ > 0 : traction) — criteres.directionnelle ; la convention interne |σ⊥| a sa propre clé
    "directionnelle": r"\sqrt{σ_⊥^2 + 3(τ_⊥^2 + τ_∥^2)} \le \frac{f_u}{β_w \cdot γ_{M2}} \t{  et, en traction,  } σ_⊥ \le \frac{0,9 \cdot f_u}{γ_{M2}}",
    "directionnelle_abs": r"\sqrt{σ_⊥^2 + 3(τ_⊥^2 + τ_∥^2)} \le \frac{f_u}{β_w \cdot γ_{M2}} \t{  et  } |σ_⊥| \le \frac{0,9 \cdot f_u}{γ_{M2}} \t{ (convention interne)}",
    "simplifiee": r"|f| \le F_{w,Rd} = f_{vw,d} \cdot a = \frac{f_u}{\sqrt{3} \cdot β_w \cdot γ_{M2}} \cdot a",
    "els": r"|f| \le F_{adm} = τ_{adm} \cdot a = \frac{k \cdot g}{10} \cdot a",
    "pleine": r"\sqrt{σ^2 + 3 τ^2} \le \frac{f_y}{γ_{M0}}",
    "pleine_els": r"\sqrt{σ^2 + 3 τ^2} \le \frac{f_y}{γ_F}",
}
TITRES = {"directionnelle": "Eurocode, méthode directionnelle (EN 1993-1-8 §4.5.3.2)",
          "simplifiee": "Eurocode, méthode simplifiée (EN 1993-1-8 §4.5.3.3)",
          "els": "Méthode ELS du bureau (efforts de service)",
          "pleine": "Pleine pénétration : la pièce gouverne (EN 1993-1-8 §4.7.1)",
          "pleine_els": "Pleine pénétration : la pièce gouverne (§4.7.1), efforts de service"}


def methode_du_point(res: Dict, g: Dict) -> str:
    """La clé de la méthode qui juge le point gouvernant : directionnelle | simplifiee | els | pleine | pleine_els."""
    m = res["methode"]
    if g.get("pleine"):
        return "pleine_els" if m.mode == K.ELS else "pleine"
    if m.mode == K.ELS:
        return "els"
    return "simplifiee" if m.ec == K.SIMPLIFIEE else "directionnelle"


def groupe(res: Dict) -> List[Sub]:
    """A_w = Σ a·l_eff (regroupé par gorge et longueur), I_x, I_y, J : les propriétés du groupe. Une ligne sans longueur (le
    centre d'un rond plein à pleine pénétration) n'écrit pas de terme."""
    pr = res.get("proprietes") or {}
    cordons = res.get("cordons") or []
    if not pr or not cordons:
        return []
    groupes = Counter((round(c["a"], 3), round(c["l_eff"], 3)) for c in cordons if round(c["l_eff"], 3) > 0)
    termes, vals = [], {}
    for i, ((a, l), n) in enumerate(sorted(groupes.items(), key=lambda kv: (-kv[0][0], -kv[0][1])), 1):
        vals[f"a{i}"] = ("a", a)
        vals[f"l{i}"] = ("l_eff", l)
        termes.append((f"{n}*" if n > 1 else "") + f"a{i}*l{i}")
    out = [Sub("A_w", " + ".join(termes), vals, pr["A_w"], "mm²", 0)]
    if pr.get("Ix", 0) > 0 or pr.get("Iy", 0) > 0:
        out.append(Sub("I_x", "", {}, pr["Ix"] / 1e4, "cm⁴", 1))
        out.append(Sub("I_y", "", {}, pr["Iy"] / 1e4, "cm⁴", 1))
        # (SDR-12 : la note écrit I_x et I_y à une décimale dans J, ``morceaux`` ; l'écran garde celle-ci, qui est aussi
        # celle de l'écran du garde-corps et que ses photos figent)
        out.append(Sub("J", "Ix + Iy", {"Ix": ("I_x", pr["Ix"] / 1e4), "Iy": ("I_y", pr["Iy"] / 1e4)}, pr["J"] / 1e4, "cm⁴", 1))
    return out


def point(res: Dict, g: Dict) -> List[Sub]:
    """Au point gouvernant : la force par unité de longueur |f| et ses composantes sur la gorge. Un recouvrement long
    (βLw < 1, §4.11) écrit la force de la répartition élastique |f|₁, βLw de CE cordon (L_j du recouvrement, sa gorge), puis
    |f| = |f|₁/βLw (audit du 28/11/2026, SDR-14 : avant, |f| était déjà divisé par βLw sans que la formule le dise)."""
    fx, fy, fz = g["f_vec"]
    a = g["a"]
    blw = float(g.get("beta_Lw", 1.0) or 1.0)
    if blw < 1.0:
        out = [Sub("|f|₁", "sqrt(fx**2 + fy**2 + fz**2)", {"fx": ("f_x", fx * blw), "fy": ("f_y", fy * blw), "fz": ("f_z", fz * blw)},
                   g["f"] * blw, "N/mm", 1),
               Sub("β_Lw", "1.2 - 0.2*L/(150*aj)", {"L": ("L_j", g["joint_long"]["L_j"]), "aj": ("a", g["joint_long"]["a"])}, blw, "", 3),
               Sub("|f|", "f1/bLw", {"f1": ("|f|₁", g["f"] * blw, 1), "bLw": ("β_Lw", blw, 3)}, g["f"], "N/mm", 0)]
    else:
        out = [Sub("|f|", "sqrt(fx**2 + fy**2 + fz**2)", {"fx": ("f_x", fx), "fy": ("f_y", fy), "fz": ("f_z", fz)}, g["f"], "N/mm", 0)]
    out.append(Sub("σ⊥", "fn/a", {"fn": ("f·n_t", g["sigma_perp"] * a), "a": ("a", a)}, g["sigma_perp"], "N/mm²", 1))
    out.append(Sub("τ⊥", "ft/a", {"ft": ("f·t⊥", g["tau_perp"] * a), "a": ("a", a)}, g["tau_perp"], "N/mm²", 1))
    out.append(Sub("τ∥", "fa/a", {"fa": ("f·e_a", g["tau_par"] * a), "a": ("a", a)}, g["tau_par"], "N/mm²", 1))
    return out


def critere(res: Dict, g: Dict) -> List[Sub]:
    """Le critère de la méthode choisie, substitué au point gouvernant."""
    m = res["methode"]
    ac = res["acier"]
    cle = methode_du_point(res, g)
    sp, tp, tpar, a, f = g["sigma_perp"], g["tau_perp"], g["tau_par"], g["a"], g["f"]
    out: List[Sub] = []
    if cle in ("pleine", "pleine_els"):
        d = K.metal_base(sp, tp, tpar, ac["fy_min"], K.GAMMA_M0 if cle == "pleine" else m.gamma_F, service=(cle == "pleine_els"))
        out.append(Sub("σ_c", "sqrt(sp**2 + 3*(tp**2 + tpar**2))", {"sp": ("σ", sp), "tp": ("τ⊥", tp), "tpar": ("τ∥", tpar)}, d["sigma_c"], "N/mm²", 1))
        if cle == "pleine":
            out.append(Sub("lim", "fy/gM0", {"fy": ("f_y", ac["fy_min"]), "gM0": ("γ_M0", K.GAMMA_M0)}, d["lim_c"], "N/mm²", 1))
        else:
            out.append(Sub("lim", "fy/gF", {"fy": ("f_y", ac["fy_min"]), "gF": ("γ_F", m.gamma_F)}, d["lim_c"], "N/mm²", 1))
        out.append(Sub("η", "sc/lim", {"sc": ("σ_c", d["sigma_c"]), "lim": ("lim", d["lim_c"])}, d["taux"], "", -1))
        return out
    if cle == "directionnelle":
        d = K.directionnelle(sp, tp, tpar, ac["fu"], ac["bw"], m.gamma_M2, m.plafond_compression)
        out.append(Sub("σ_c", "sqrt(sp**2 + 3*(tp**2 + tpar**2))", {"sp": ("σ⊥", sp), "tp": ("τ⊥", tp), "tpar": ("τ∥", tpar)}, d["sigma_c"], "N/mm²", 1))
        out.append(Sub("lim_c", "fu/(bw*gM2)", {"fu": ("f_u", ac["fu"]), "bw": ("β_w", ac["bw"]), "gM2": ("γ_M2", m.gamma_M2)}, d["lim_c"], "N/mm²", 1))
        out.append(Sub("η_c", "sc/lim", {"sc": ("σ_c", d["sigma_c"]), "lim": ("lim_c", d["lim_c"])}, d["taux_c"], "", -1))
        out.append(Sub("lim_⊥", "0.9*fu/gM2", {"fu": ("f_u", ac["fu"]), "gM2": ("γ_M2", m.gamma_M2)}, d["lim_perp"], "N/mm²", 1))
        # le plafond SIGNÉ (EC3) : seule la traction compte, « max(σ⊥, 0) » ; la convention interne, « |σ⊥| »
        gab = "abs(sp)/lim" if m.plafond_compression else "max(sp, 0)/lim"
        out.append(Sub("η⊥", gab, {"sp": ("σ⊥", sp), "lim": ("lim_⊥", d["lim_perp"])}, d["taux_perp"], "", -1))
        out.append(Sub("η", "max(ec, ep)", {"ec": ("η_c", d["taux_c"]), "ep": ("η⊥", d["taux_perp"])}, d["taux"], "", -1))
        return out
    if cle == "simplifiee":
        s = K.simplifiee(f, a, ac["fu"], ac["bw"], m.gamma_M2)
        out.append(Sub("f_vw,d", "fu/(sqrt(3)*bw*gM2)", {"fu": ("f_u", ac["fu"]), "bw": ("β_w", ac["bw"]), "gM2": ("γ_M2", m.gamma_M2)}, s["f_vw_d"], "N/mm²", 1))
        out.append(Sub("F_w,Rd", "fv*a", {"fv": ("f_vw,d", s["f_vw_d"]), "a": ("a", a)}, s["F_w_Rd"], "N/mm", 0))
        out.append(Sub("η", "f/Fw", {"f": ("|f|", f), "Fw": ("F_w,Rd", s["F_w_Rd"])}, s["taux"], "", -1))
        return out
    e = K.els_bureau(f, a, m.k, m.g)
    # (lot DH, étape 3, P7) k, une SAISIE, s'écrit telle que tapée (« 100,125 » ; à quatre chiffres, « 100,1 »)
    out.append(Sub("τ_adm", "k*g/10", {"k": ("k", m.k, decimales_saisie(m.k)), "g": ("g", m.g)}, e["tau_adm"], "N/mm²", 1))
    out.append(Sub("F_adm", "tau*a", {"tau": ("τ_adm", e["tau_adm"]), "a": ("a", a)}, e["F_adm"], "N/mm", 0))
    out.append(Sub("η", "f/Fadm", {"f": ("|f|", f), "Fadm": ("F_adm", e["F_adm"])}, e["taux"], "", -1))
    kq = res.get("k_equivalent") or {}
    if kq:
        out.append(Sub("k équivalent Eurocode", "fv/gF*10/g", {"fv": ("f_vw,d", kq["f_vw_d"]), "gF": ("γ_F", m.gamma_F), "g": ("g", m.g)},
                       kq["k_kg_mm_cm"], "kg/(mm·cm)", 0))
    return out


def toutes(res: Dict) -> Dict[str, List[Sub]]:
    """Les trois blocs (groupe, point gouvernant, critère) d'un résultat ; vides sur un refus."""
    g = res.get("gouvernant")
    if not g or "f_vec" not in g:
        return {"groupe": [], "point": [], "critere": []}
    return {"groupe": groupe(res), "point": point(res, g), "critere": critere(res, g)}


def lignes(res: Dict) -> List[str]:
    """Toutes les substitutions, rendues en texte (« σ_c = √(σ⊥² + 3(τ⊥² + τ∥²)) = √(106² + …) = 218,5 N/mm² »)."""
    t = toutes(res)
    return [rendre(s) for s in t["groupe"] + t["point"] + t["critere"]]
