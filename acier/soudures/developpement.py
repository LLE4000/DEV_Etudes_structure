# -*- coding: utf-8 -*-
"""Le DÉVELOPPEMENT des soudures pour la note A3 (lot NA4 4/7, gabarit partagé des notes acier) : ce que le moteur
ÉCRIT de chaque chapitre de la note — les lignes « formule | valeurs remplacées | résultat » au contrat du kit
(``acier/note_a3/developpement.py``). Seule la note le lit ; l'écran garde ses propres lignes (``formules.py``).

Les chapitres (``etat.verifier`` calcule, ici on écrit) :

- les LIMITES de la méthode choisie (chapitre 1) : fu/(βw·γM2) et 0,9·fu/γM2 (directionnelle, §4.5.3.2), fvw,d
  (simplifiée, §4.5.3.3), τadm = k·g/10 (règle du bureau), fy/γM0 ou fy/γF (pleine pénétration, §4.7.1) ;
- le GROUPE de cordons : A = Σ a·Leff, le centre G, Ix, Iy, Ixy, J = Ix + Iy ;
- le TRANSPORT en G : MG = MR + (R − G) × F, composante par composante ;
- le FLUX au point qui gouverne : X, Y, puis q = a·[F/A + (b·X + c·Y)·n + (Mz,G/J)·(−Y ; X)] composante par
  composante, |q| (et f = q/βLw d'un joint long, §4.11) ;
- les CONTRAINTES dans le plan de gorge : σ⊥, τ⊥, τ∥ (fig. 4.5) ;
- la VÉRIFICATION de la méthode du point (``Developpement`` : sa dernière ligne porte Ed, Rd et η du moteur) —
  directionnelle : la contrainte de comparaison (4.1) et le plafond de σ⊥ (§4.5.3.2(6)), deux vérifications ;
  simplifiée : |f| ≤ Fw,Rd ; règle du bureau : |f| ≤ Fadm ; pleine pénétration : la pièce, √(σ² + 3τ²) ≤ fy/γM0.

Chaque résultat imprimé est une grandeur du moteur ; un intermédiaire qu'il ne garde pas est une COPIE NOMMÉE
(``COPIES``), prouvée par la ligne qui l'emploie (l'évaluateur indépendant de tests/test_note_a3_substitutions.py).
Unités : le moteur calcule en N, mm, N/mm, N/mm² ; la note imprime les forces en kN, les moments en kN·m et les
inerties en cm⁴ (le facteur 10ⁿ s'écrit dans les valeurs remplacées). Les inerties d'un groupe qui porte un ARC
(intégrales exactes de l'arc, ``arc.CordonArc.inerties``) s'impriment par leur valeur, avec leur phrase : des
grandeurs d'algorithme nommées (``PHRASE_ARCS``, tests/test_note_a3_relecture.py)."""
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from acier.note_a3.developpement import Developpement, Fin, Limite, SubFixe, SubLit, Taux, Texte, fmt, renvoi, resultat_a3, valeur
from acier.substitution import terme

from . import criteres as K
from . import groupe as GR
from .affichage import decimales_saisie, gorge_soudure, taux_texte

# les COPIES NOMMÉES : ce que la note écrit et que le moteur ne garde pas, chacune prouvée par la ligne qui l'emploie
COPIES = {
    "xm, ym": "le centre d'un cordon : le milieu d'un segment efficace, le centre de l'arc efficace (∫x dA/(a·Leff), "
              "arc.CordonArc.moments)",
    "X1, Y1, X2, Y2": "les bouts efficaces d'un segment depuis G (groupe._proprietes)",
    "X, Y": "le point qui gouverne depuis G : x − xG, y − yG",
    "max(σ⊥ ; 0)": "le σ⊥ que retient le plafond (EC3 : la traction ; |σ⊥| en convention interne, criteres.directionnelle)",
}
PHRASE_ARCS = "intégrales exactes des lignes de gorge (segments et arcs) autour de G"

# les clés des chapitres et des vérifications
CLE_GROUPE, CLE_TRANSPORT, CLE_FLUX, CLE_GORGE = "groupe", "transport", "flux", "gorge"
TITRES = {"comparaison": "Contrainte de comparaison", "normale": "Contrainte normale σ⊥", "simplifiee": "Résistance du cordon",
          "els": "Force admissible du cordon", "piece": "Pièce soudée"}
REFS = {"comparaison": "EN 1993-1-8 §4.5.3.2 (4.1)", "normale": "EN 1993-1-8 §4.5.3.2(6)", "simplifiee": "EN 1993-1-8 §4.5.3.3",
        "els": "règle du bureau (ELS)", "piece": "EN 1993-1-8 §4.7.1"}
AXES = ("x", "y", "z")


@dataclass
class Verification:
    """Une vérification du moteur au point qui gouverne, sous les noms que le contrat du gabarit lit."""
    key: str
    Ed: float
    Rd: float
    eta: float
    ok: bool
    unit: str = "N/mm²"
    active: bool = True

    @property
    def titre(self):
        return TITRES[self.key]

    @property
    def ref(self):
        return REFS[self.key]


@dataclass
class Resultat:
    """Le cas, le résultat du moteur (``res``), le point qui gouverne (``g``), son point critique nommé (``critique``) et
    ses vérifications au contrat du gabarit (``checks``)."""
    cas: dict
    res: dict
    g: Optional[dict]
    critique: Optional[dict]
    checks: List[Verification] = field(default_factory=list)
    # (24/12/2026) la FORME du groupe et du tableau des cordons, que la note choisit (``note._document``) : 0, chaque ligne de gorge
    # développée ; quand un chapitre dépasse ainsi sa colonne — la note ne sortait pas (un C5 à pénétration partielle, dix tronçons) —,
    # 1 : les inerties par leur valeur et leur phrase, comme celles d'un groupe à arcs ; 2 : l'aire et G aussi, les tronçons d'un cordon
    # sur une ligne du tableau (``note_calcul.par_cordon``), les réserves semblables de plusieurs cordons en une (``reunir``)
    forme: int = 0

    @property
    def cle(self) -> str:
        """La méthode qui juge le point : directionnelle | simplifiee | els | pleine | pleine_els."""
        m = self.res["methode"]
        if self.g is not None and self.g.get("pleine"):
            return "pleine_els" if m.mode == K.ELS else "pleine"
        if m.mode == K.ELS:
            return "els"
        return "simplifiee" if m.ec == K.SIMPLIFIEE else "directionnelle"


def calcule(res: Dict) -> bool:
    """Un résultat dont le moteur a vérifié les points (un verdict, même « à vérifier ») — ``note_calcul.calcule``."""
    from .controles import A_VERIFIER, CONFORME, NON_CONFORME
    return res.get("statut") in (CONFORME, NON_CONFORME, A_VERIFIER) and res.get("gouvernant") is not None


def point_gouvernant(res: Dict) -> Tuple[Optional[Dict], Optional[Dict]]:
    """(le point vérifié qui gouverne, son point critique nommé) — le moteur nomme les deux."""
    g = res.get("gouvernant")
    if not g:
        return None, None
    i = next((k for k, p in enumerate(res.get("points") or []) if p is g), None)
    return g, next((c for c in res.get("critiques") or [] if c.get("id") == i), None)


def resultat(cas: Dict, res: Dict, charge: bool = True) -> Resultat:
    """``Resultat`` d'un cas et de sa sortie de ``etat.verifier`` ; ``charge`` faux (« charge ? » de l'écran) : aucune
    vérification. Les vérifications sont celles de la méthode du point qui gouverne, avec les nombres du moteur
    (``criteres``, les fonctions que le moteur appelle au même point)."""
    g, crit = point_gouvernant(res)
    R = Resultat(cas, res, g, crit)
    if not (charge and calcule(res) and g is not None and "q" in g):
        return R
    m, ac = res["methode"], res["acier"]
    cle = R.cle
    sp, tp, tpar, a, f = g["sigma_perp"], g["tau_perp"], g["tau_par"], g["a"], g["f"]
    if cle == "directionnelle":
        d = K.directionnelle(sp, tp, tpar, ac["fu"], ac["bw"], m.gamma_M2, m.plafond_compression)
        ed_perp = abs(sp) if m.plafond_compression else max(sp, 0.0)
        R.checks = [Verification("comparaison", float(d["sigma_c"]), float(d["lim_c"]), float(d["taux_c"]), not _depasse(d["taux_c"])),
                    Verification("normale", float(ed_perp), float(d["lim_perp"]), float(d["taux_perp"]), not _depasse(d["taux_perp"]))]
    elif cle == "simplifiee":
        s = K.simplifiee(f, a, ac["fu"], ac["bw"], m.gamma_M2)
        R.checks = [Verification("simplifiee", f, s["F_w_Rd"], s["taux"], not _depasse(s["taux"]), "N/mm")]
    elif cle == "els":
        e = K.els_bureau(f, a, m.k, m.g)
        R.checks = [Verification("els", f, e["F_adm"], e["taux"], not _depasse(e["taux"]), "N/mm")]
    else:
        d = K.metal_base(sp, tp, tpar, ac["fy_min"], K.GAMMA_M0 if cle == "pleine" else m.gamma_F, service=(cle == "pleine_els"))
        R.checks = [Verification("piece", d["sigma_c"], d["lim_c"], d["taux"], not _depasse(d["taux"]))]
    return R


def _depasse(t: float) -> bool:
    from .controles import depasse
    return depasse(t)


# ------------------------------------------------------------------ l'écriture d'une substitution
def _negatif(x: Tuple) -> bool:
    """Le terme s'imprime-t-il négatif ? (un « −0 » s'imprime « 0 » : il ne l'est pas)"""
    t = terme(x)
    return t.startswith("−") and any(ch not in "−0,  " for ch in t)


def _signes(template: str, vals: Dict) -> Tuple[str, Dict]:
    """Un terme NÉGATIF s'écrit par le signe de son opération (« 0 + −293,4 » → « 0 − 293,4 ») ; un FACTEUR négatif entre
    parenthèses (« 90 × (−90) ») ; élevé à une puissance, la règle des parenthèses (``substitution.parentheses``) le
    prend. Un terme qui s'imprime « −0 » vaut 0. La forme numérique s'évalue au même résultat ; la forme littérale reste
    celle de la formule."""
    vals = {k: (x if _negatif(x) or not terme(x).startswith("−") else (x[0], 0.0) + tuple(x[2:])) for k, x in vals.items()}
    t, v = template, dict(vals)
    for k, x in vals.items():
        if not _negatif(x):
            continue
        for op, inverse in ((" + ", " - "), (" - ", " + ")):
            # (pas un terme élevé à une puissance : « + (−90)² » n'est pas « − 90² »)
            motif = re.compile(re.escape(op) + k + r"(?![A-Za-z0-9_])(?!\*\*)")
            if motif.search(t):
                t = motif.sub(inverse + k + "_o", t)
                v[k + "_o"] = (x[0], -x[1]) + tuple(x[2:])
        t = re.sub(r"(?<=[*/])" + k + r"(?![A-Za-z0-9_])", "(" + k + ")", t)
    v = {k: x for k, x in v.items() if re.search(r"(?<![A-Za-z0-9_])" + k + r"(?![A-Za-z0-9_])", t)}
    return t, v


def sub(nom: str, lit: str, template: str, vals: Dict, res: float, unit: str = "", nd: Optional[int] = None) -> SubLit:
    """La ligne « nom = lit | = valeurs remplacées | = résultat unité » : ``lit`` la formule écrite, ``template`` le
    gabarit que l'évaluateur relit (les signes : ``_signes``)."""
    t, v = _signes(template, vals)
    return SubLit(nom, t, v, float(res), unit, nd, lit)


def nuls_reunis(lignes: List) -> List:
    """(02/01/2027, l'avis du même jour : « des lignes qui valent zéro, six sur quatorze ») Les grandeurs NULLES d'un chapitre sur une
    ligne, en tête (« Nuls : b · qx,F · qz,F »), au lieu d'un calcul chacune ; les autres lignes, telles quelles."""
    nuls = [s for s in lignes if isinstance(s, SubLit) and resultat_a3(s).split(" ")[0] == "0"]
    if not nuls:
        return lignes
    return [Texte("Nuls : " + " · ".join(s.nom for s in nuls) + ".")] + [s for s in lignes if not any(s is x for x in nuls)]


def _somme(prefixe: str, termes: List[Tuple[str, Dict]]) -> Tuple[str, Dict]:
    """Les termes ``(gabarit, valeurs)`` réunis en une somme, chaque identifiant suffixé de son rang."""
    parties, vals = [], {}
    for i, (t, v) in enumerate(termes):
        ren = {k: f"{k}_{prefixe}{i}" for k in v}
        parties.append(re.sub(r"[A-Za-z_][A-Za-z0-9_]*", lambda m: ren.get(m.group(0), m.group(0)), t))
        vals.update({ren[k]: x for k, x in v.items()})
    return " + ".join(parties), vals


# ------------------------------------------------------------------ 1 · les limites
def limites(R: Resultat) -> List[Limite]:
    """Les limites de la méthode du point qui gouverne : le coefficient à deux décimales, la limite à une."""
    if not R.checks:
        return []
    m, ac = R.res["methode"], R.res["acier"]
    piece = f"Cordons, acier de référence {ac['nuance_ref']}"
    # (lot DH, étape 3, P7) une SAISIE (γM2, k, g, γF) s'écrit telle que tapée : au moins les décimales de la ligne, plus si la
    # saisie en a (``affichage.decimales_saisie`` : k = 100,125 s'écrivait « 100 », γM2 = 1,375 « 1,38 »)
    fu, bw, g2 = ("fu", ac["fu"], 0), ("βw", ac["bw"], 2), ("γM2", m.gamma_M2, decimales_saisie(m.gamma_M2, 2))
    cle = R.cle
    if cle == "directionnelle":
        d = K.directionnelle(R.g["sigma_perp"], R.g["tau_perp"], R.g["tau_par"], ac["fu"], ac["bw"], m.gamma_M2, m.plafond_compression)
        return [Limite(piece, "comparaison (4.1)", SubFixe("fu/(βw·γM2)", "fu/(bw*g)", {"fu": fu, "bw": bw, "g": g2}, d["lim_c"], "N/mm²", 1)),
                Limite(piece, "σ⊥, traction (4.1)", SubFixe("0,9·fu/γM2", "0.9*fu/g", {"fu": fu, "g": g2}, d["lim_perp"], "N/mm²", 1))]
    if cle == "simplifiee":
        s = K.simplifiee(R.g["f"], R.g["a"], ac["fu"], ac["bw"], m.gamma_M2)
        return [Limite(piece, "cisaillement de la gorge", SubFixe("fvw,d", "fu/(sqrt(3)*bw*g)",
                                                                  {"fu": fu, "bw": bw, "g": g2}, s["f_vw_d"], "N/mm²", 1))]
    if cle == "els":
        e = K.els_bureau(R.g["f"], R.g["a"], m.k, m.g)
        return [Limite(piece, "règle du bureau (service)", SubFixe("τadm", "k*g/10", {"k": ("k", m.k, decimales_saisie(m.k)),
                                                                                         "g": ("g", m.g, decimales_saisie(m.g, 2))},
                                                                   e["tau_adm"], "N/mm²", 1))]
    gam = K.GAMMA_M0 if cle == "pleine" else m.gamma_F
    sym = "γM0" if cle == "pleine" else "γF"
    fy = ("fy", ac["fy_min"], 0 if float(ac["fy_min"]).is_integer() else 1)
    return [Limite(f"Pièce soudée, {ac['nuance_ref']}", "pleine pénétration (§4.7.1)",
                   SubFixe(f"fy/{sym}", "fy/g", {"fy": fy, "g": (sym, gam, decimales_saisie(gam, 2))}, ac["fy_min"] / gam, "N/mm²", 1))]


# ------------------------------------------------------------------ le groupe
def _cordons(res: Dict) -> List[Dict]:
    return [c for c in res.get("cordons") or [] if c.get("l_eff")]


def centre(c: Dict) -> Tuple[float, float]:
    """(xm ; ym) : le centre du cordon EFFICACE — le milieu d'un segment, le centre de gravité d'un arc (copie nommée)."""
    if c.get("arc"):
        ar = c["arc"]
        r, t1 = ar["r"], math.radians(ar["ang1"])
        t2 = t1 + math.radians(ar["balayage"])
        D = t2 - t1
        if abs(D) < 1e-12:
            return ar["xc"] + r * math.cos(t1), ar["yc"] + r * math.sin(t1)
        return ar["xc"] + r * (math.sin(t2) - math.sin(t1)) / D, ar["yc"] - r * (math.cos(t2) - math.cos(t1)) / D
    (x1, y1), (x2, y2) = c["efficace"]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def ou_groupe(R: Resultat) -> str:
    cs = _cordons(R.res)
    n = len(cs)
    # (24/12/2026) d'où vient « a = 0,6667 » d'une pénétration p 4 : le poids d'une de ses trois lignes (``cordon.lignes_bande``)
    trois = any(abs(gorge_soudure(c) - float(c["a"])) > 1e-9 for c in cs)
    return (f"{n} ligne{'s' if n > 1 else ''} de gorge d'aire a·Leff, Leff = L − 2a par passe (§4.5.1)"
            + (" ; une soudure à pénétration en a trois : 1/6, 2/3 et 1/6 de sa gorge" if trois else ""))


def lignes_groupe(R: Resultat) -> List:
    """A, xG, yG, Ix, Iy, Ixy, J — chacun avec ses valeurs remplacées ; les inerties d'un groupe qui porte un arc, ou de trop de
    lignes pour une colonne (``Resultat.forme``), par leur valeur et leur phrase (``PHRASE_ARCS``)."""
    pr, cs = R.res.get("proprietes") or {}, _cordons(R.res)
    if not pr or not cs:
        return []
    A, xG, yG = float(pr["A_w"]), float(pr["xG"]), float(pr["yG"])
    # un ZÉRO de symétrie : le bruit d'arrondi du moteur (10⁻⁹ de l'étendue, 10⁻¹² des inerties) s'écrit et se prouve 0
    etendue = max([1.0] + [abs(float(v)) for c in cs for p_ in (c.get("p1") or [], c.get("p2") or []) for v in p_[:2]])
    xG, yG = (0.0 if abs(v) <= 1e-9 * etendue else v for v in (xG, yG))
    a_s = {round(float(c["a"]), 9) for c in cs}
    if len(a_s) == 1:
        t, v = _somme("L", [("L", {"L": ("Leff", c["l_eff"])}) for c in cs])
        v["a"] = ("a", cs[0]["a"])
        out = [sub("A", "Σ a·Leff", "a*(" + t + ")" if len(cs) > 1 else "a*" + t, v, A, "mm²")]
    else:
        paires: Dict[Tuple[float, float], int] = {}
        for c in cs:
            k = (round(float(c["a"]), 9), round(float(c["l_eff"]), 9))
            paires[k] = paires.get(k, 0) + 1
        t, v = _somme("A", [(("n*" if n > 1 else "") + "a*L", dict({"a": ("a", a_), "L": ("Leff", l_)}, **({"n": ("n", n)} if n > 1 else {})))
                            for (a_, l_), n in paires.items()])
        out = [sub("A", "Σ a·Leff", t, v, A, "mm²")]
    for k, sym, val in ((0, "xG", xG), (1, "yG", yG)):
        t, v = _somme("G", [("a*L*m", {"a": ("a", c["a"]), "L": ("Leff", c["l_eff"]), "m": ("xm" if k == 0 else "ym", centre(c)[k])})
                            for c in cs])
        out.append(sub(sym, f"Σ a·Leff·{'xm' if k == 0 else 'ym'}/A", "(" + t + ")/A", dict(v, A=("A", A)), val, "mm"))
    Ix, Iy, Ixy, J = (float(pr[k]) / 1e4 for k in ("Ix", "Iy", "Ixy", "J"))
    Ixy = 0.0 if abs(Ixy) <= 1e-12 * (abs(Ix) + abs(Iy)) else Ixy
    valeurs = f"Ix = {_nb(Ix)} · Iy = {_nb(Iy)} · Ixy = {_nb(Ixy)} cm⁴ : {PHRASE_ARCS}"
    if R.forme >= 2:
        out = [Texte(f"A = {_nb(A)} mm² · G = ({_nb(xG)} ; {_nb(yG)}) mm · {valeurs}")]
    elif R.forme or any(c.get("arc") for c in cs):
        out.append(Texte(valeurs))
    else:
        for sym, lit, gab, val in (("Ix", "Σ a·Leff·(Y1² + Y1·Y2 + Y2²)/3", "a*L*(V1**2 + V1*V2 + V2**2)/3", Ix),
                                   ("Iy", "Σ a·Leff·(X1² + X1·X2 + X2²)/3", "a*L*(U1**2 + U1*U2 + U2**2)/3", Iy),
                                   ("Ixy", "Σ a·Leff·(2·X1·Y1 + X1·Y2 + X2·Y1 + 2·X2·Y2)/6",
                                    "a*L*(2*U1*V1 + U1*V2 + U2*V1 + 2*U2*V2)/6", Ixy)):
            termes = []
            for c in cs:
                (x1, y1), (x2, y2) = c["efficace"]
                termes.append((gab, {"a": ("a", c["a"]), "L": ("Leff", c["l_eff"]), "U1": ("X1", x1 - xG), "V1": ("Y1", y1 - yG),
                                     "U2": ("X2", x2 - xG), "V2": ("Y2", y2 - yG)}))
            t, v = _somme("I", termes)
            out.append(sub(sym, lit, "(" + t + ")/1e4", v, val, "cm⁴"))
    out = nuls_reunis(out)
    out.append(sub("J", "Ix + Iy", "Ix + Iy", {"Ix": ("Ix", Ix), "Iy": ("Iy", Iy)}, J, "cm⁴"))
    return out


def _nb(x: float) -> str:
    """Un nombre écrit comme un terme (quatre chiffres significatifs) ; « −0 » s'écrit « 0 »."""
    t = fmt(x)
    return "0" if t.startswith("−") and all(ch in "−0," for ch in t) else t


# ------------------------------------------------------------------ le transport en G
def ou_transport(R: Resultat) -> str:
    t = R.res.get("torseur") or {}
    F = [float(v) / 1e3 for v in t.get("F") or (0.0, 0.0, 0.0)]
    if t.get("en_G"):
        return "torseur saisi en G : aucun transport"
    Rp = t.get("R") or (0.0, 0.0, 0.0)
    return (f"F = ({' ; '.join(_nb(x) for x in F)}) kN appliquée en R = ({' ; '.join(_nb(float(x)) for x in Rp)}) mm, "
            + texte_g(t["G"]))


def texte_g(G) -> str:
    """« G = (100 ; 0) mm » : le centre de gravité du joint écrit comme les termes de la page (``_nb``) — la ligne du
    transport en G ET la légende du croquis quand G n'a pas de place libre sur le dessin (lot DH, étape 4, Traitement —
    constat de relecture « écritures » 11 : la légende écrivait « G (100,00 ; 0,00) », deux décimales sans unité, sur la
    page qui écrit « G = (100 ; 0) mm »)."""
    return f"G = ({_nb(float(G[0]))} ; {_nb(float(G[1]))}) mm"


# (NA4 7/7) COPIE NOMMÉE de la correspondance des efforts d'un PROFILÉ (ou d'un tube) saisis dans ses axes avec le repère
# du joint (``configurations`` : ``Efforts(N=N, Vy=Vz, Vx=Vy, Mx=My, My=Mz, Mz=T)``, le gabarit du profilé et une pièce
# posée en « repère profil » ; tests/test_note_a3_relecture.py § 17 la lie au moteur) : (composante du joint, effort saisi)
EFFORTS_PROFIL = (("F", 0, "Vy"), ("F", 1, "Vz"), ("F", 2, "N"), ("M", 0, "My"), ("M", 1, "Mz"), ("M", 2, "T"))


def correspondance(R: Resultat) -> Optional[str]:
    """La ligne qui écrit les efforts saisis dans les axes du PROFILÉ (N, Vy, Vz, My, Mz, T) dans le repère du joint, en
    tête du transport en G : « Repère du joint (x, y dans le plan, z normale) : Fx = Vy = 10 kN · … · Mz,R = T = 2 kN·m »
    — sans elle, « Mz » du croquis (saisi) et « Mz,R » du transport nomment deux moments différents ; None sinon."""
    t, e = R.res.get("torseur"), R.cas.get("efforts") or {}
    if not t or t.get("en_G") or not {"Vy", "Vz", "T"} <= set(e) or (R.cas.get("params") or {}).get("repere", "profil") != "profil":
        return None
    ax = _axes(R.res)
    morceaux = []
    for g, i, saisi in EFFORTS_PROFIL:
        if g == "F":
            morceaux.append(f"F{ax[i]} = {saisi} = {_nb(float(t['F'][i]) / 1e3)} kN")
        else:
            morceaux.append(f"M{ax[i]},R = {saisi} = {_nb(float(t['M_R'][i]) / 1e6)} kN·m")
    return f"Repère du joint ({ax[0]}, {ax[1]} dans le plan, {ax[2]} normale) : " + " · ".join(morceaux)


def lignes_transport(R: Resultat) -> List:
    """MG = MR + (R − G) × F, une ligne par composante non nulle (|M| > 1 N·mm, en kN·m) ; en tête, la correspondance
    des efforts d'un profilé avec le repère du joint (``correspondance``)."""
    t = R.res.get("torseur")
    if not t:
        return []
    F = [float(v) / 1e3 for v in t["F"]]
    d = [float(v) for v in t["R_moins_G"]]
    MR = [float(v) / 1e6 for v in t["M_R"]]
    MG = [float(v) / 1e6 for v in t["M_G"]]
    ax = _axes(R.res)
    cor = correspondance(R)
    out = [Texte(cor)] if cor else []
    # (R − G) × F = (dy·Fz − dz·Fy ; dz·Fx − dx·Fz ; dx·Fy − dy·Fx)
    paires = ((1, 2, 2, 1), (2, 0, 0, 2), (0, 1, 1, 0))
    for i, (p, q, r_, s_) in enumerate(paires):
        if abs(MG[i]) * 1e6 <= 1.0 and abs(MR[i]) * 1e6 <= 1.0:
            continue
        n = ax[i]
        if t.get("en_G"):
            out.append(Texte(f"M{n},G = M{n},R = {_nb(MG[i])} kN·m : torseur saisi en G"))
            continue
        c1, c2 = PLAN[p], PLAN[r_]
        lit = (f"M{n},R + ({c1}R − {c1}G)·F{ax[q]} − ({c2}R − {c2}G)·F{ax[s_]}")
        vals = {"MR": (f"M{n},R", MR[i]), "d1": (f"{c1}R − {c1}G", d[p]), "F1": (f"F{ax[q]}", F[q]),
                "d2": (f"{c2}R − {c2}G", d[r_]), "F2": (f"F{ax[s_]}", F[s_])}
        out.append(sub(f"M{n},G", lit, "MR + (d1*F1 - d2*F2)/1000", vals, MG[i], "kN·m"))
    return out


PLAN = ("x", "y", "z")         # les coordonnées du plan du joint (x, y) et sa normale (z), comme le croquis et l'écran


def _axes(res: Dict) -> List[str]:
    """Les noms des axes du joint, ceux du moteur (``noms_axes`` : x, y, z d'une pièce plane ; X, Y, Z d'une pose)."""
    return list(res.get("noms_axes") or ["x", "y", "z"])


# ------------------------------------------------------------------ le flux au point qui gouverne
def lignes_flux(R: Resultat) -> List:
    """X, Y ; q = q,F + q,M composante par composante ; |q| ; f = q/βLw d'un joint long (§4.11), ses composantes et |f|."""
    g, res = R.g, R.res
    if g is None or "q" not in g:
        return []
    pr, t = res["proprietes"], res["torseur"]
    ax = _axes(res)
    a = float(g["a"])
    x, y = float(g["point"][0]), float(g["point"][1])
    xG, yG = float(pr["xG"]), float(pr["yG"])
    X, Y = x - xG, y - yG
    out = [sub("X", "x − xG", "x - xG", {"x": ("x", x), "xG": ("xG", xG)}, X, "mm"),
           sub("Y", "y − yG", "y - yG", {"y": ("y", y), "yG": ("yG", yG)}, Y, "mm")]
    F = [float(v) for v in t["F"]]
    A, J = float(pr["A_w"]), float(pr["J"])
    MGz = float(t["M_G"][2])
    hp = res.get("hors_plan") or {}
    b, c = float(hp.get("b") or 0.0), float(hp.get("c") or 0.0)
    z = any(abs(v) >= 0.005 for v in (g["q"][2], g["q_direct"][2], g["q_moment"][2]))
    comps = (0, 1, 2) if z else (0, 1)
    if z and (abs(b) > 0.0 or abs(c) > 0.0):
        out += _flexion(R, b, c)
    for i in comps:
        n = ax[i]
        out.append(sub(f"q{n},F", f"a·F{n}/A", "a*F/A*1000", {"a": ("a", a), "F": (f"F{n}", F[i] / 1e3), "A": ("A", A)},
                       float(g["q_direct"][i]), "N/mm"))
    for i in comps:
        n = ax[i]
        qm = float(g["q_moment"][i])
        if i == 0:
            s = sub(f"q{n},M", f"−a·M{ax[2]},G·Y/J", "-a*M*Y/J*1e2", {"a": ("a", a), "M": (f"M{ax[2]},G", MGz / 1e6), "Y": ("Y", Y),
                                                               "J": ("J", J / 1e4)}, qm, "N/mm")
        elif i == 1:
            s = sub(f"q{n},M", f"a·M{ax[2]},G·X/J", "a*M*X/J*1e2", {"a": ("a", a), "M": (f"M{ax[2]},G", MGz / 1e6), "X": ("X", X),
                                                             "J": ("J", J / 1e4)}, qm, "N/mm")
        else:
            s = sub(f"q{n},M", "a·(b·X + c·Y)", "a*(b*X + c*Y)", {"a": ("a", a), "b": ("b", b), "X": ("X", X), "c": ("c", c),
                                                                 "Y": ("Y", Y)}, qm, "N/mm")
        out.append(s)
    for i in comps:
        n = ax[i]
        out.append(sub(f"q{n}", f"q{n},F + q{n},M", "qF + qM", {"qF": (f"q{n},F", float(g["q_direct"][i])),
                                                                "qM": (f"q{n},M", float(g["q_moment"][i]))}, float(g["q"][i]), "N/mm"))
    lit = "√(" + " + ".join(f"q{ax[i]}²" for i in comps) + ")"
    out.append(sub("|q|", lit, "sqrt(" + " + ".join(f"q{i}**2" for i in comps) + ")",
                   {f"q{i}": (f"q{ax[i]}", float(g["q"][i])) for i in comps}, float(g["q_n"]), "N/mm"))
    blw = float(g.get("beta_Lw", 1.0) or 1.0)
    if blw < 1.0:
        jl = g["joint_long"]
        out.append(sub("βLw", "1,2 − 0,2·Lj/(150·a)", "1.2 - 0.2*L/(150*a)", {"L": ("Lj", float(jl["L_j"])), "a": ("a", float(jl["a"]))}, blw, "", 3))
        for i in comps:                                      # (les composantes que la gorge projette : ``lignes_gorge``)
            out.append(sub(f"f{ax[i]}", f"q{ax[i]}/βLw", "q/b", {"q": (f"q{ax[i]}", float(g["q"][i])), "b": ("βLw", blw)}, float(g["f_vec"][i]), "N/mm"))
        out.append(sub("|f|", "|q|/βLw", "q/b", {"q": ("|q|", float(g["q_n"])), "b": ("βLw", blw)}, float(g["f"]), "N/mm"))
    return nuls_reunis(out)


def _flexion(R: Resultat, b: float, c: float) -> List:
    """b et c du champ hors plan σ = b·X + c·Y (N/mm³) : la solution de Iy·b + Ixy·c = −My,G et Ixy·b + Ix·c = Mx,G
    (``groupe.flexion``) ; un groupe EN LIGNE : la composante du moment perpendiculaire à la ligne, sur I0."""
    pr, t = R.res["proprietes"], R.res["torseur"]
    Ix, Iy, Ixy = (float(pr[k]) for k in ("Ix", "Iy", "Ixy"))
    mx, my = float(t["M_G"][0]), float(t["M_G"][1])
    ax = _axes(R.res)
    vals = {"Mx": (f"M{ax[0]},G", mx / 1e6), "My": (f"M{ax[1]},G", my / 1e6), "Ix": ("Ix", Ix / 1e4), "Iy": ("Iy", Iy / 1e4),
            "Ixy": ("Ixy", Ixy / 1e4)}
    lig = GR.ligne(Ix, Iy, Ixy)
    if lig is None:
        det = "(Ix·Iy − Ixy²)"
        return [sub("b", f"−(M{ax[1]},G·Ix + M{ax[0]},G·Ixy)/{det}", "-(My*Ix + Mx*Ixy)/(Ix*Iy - Ixy**2)*1e2", vals, b, "N/mm³"),
                sub("c", f"(M{ax[0]},G·Iy + M{ax[1]},G·Ixy)/{det}", "(Mx*Iy + My*Ixy)/(Ix*Iy - Ixy**2)*1e2", vals, c, "N/mm³")]
    d, I0 = lig
    k = (-my * d[0] + mx * d[1]) / I0 if I0 > 0 else 0.0
    vk = {"Mx": vals["Mx"], "My": vals["My"], "dx": ("dx", d[0]), "dy": ("dy", d[1]), "I0": ("I0", I0 / 1e4)}
    return [Texte(f"Groupe en ligne, direction d = ({_nb(d[0])} ; {_nb(d[1])}), I0 = {_nb(I0 / 1e4)} cm⁴ : seul le moment "
                  "perpendiculaire à la ligne a une inertie (groupe.flexion)"),
            sub("k", f"(−M{ax[1]},G·dx + M{ax[0]},G·dy)/I0", "(-My*dx + Mx*dy)/I0*1e2", vk, k, "N/mm³"),
            sub("b", "k·dx", "k*dx", {"k": ("k", k), "dx": ("dx", d[0])}, b, "N/mm³"),
            sub("c", "k·dy", "k*dy", {"k": ("k", k), "dy": ("dy", d[1])}, c, "N/mm³")]


# ------------------------------------------------------------------ la construction des cordons
_INDICES = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
CONCLUSION_SEULE = "morceaux non contigus"      # une note de construction que la conclusion porte (une réserve)


def notes_construction(R: Resultat) -> List[str]:
    """Ce que le moteur dit de la CONSTRUCTION des cordons (``configurations.construire``, ses ``notes`` : « pénétration
    des deux faces avec p₁ + p₂ = 12 ≥ t = 12 mm : la pénétration est complète → soudure bout à bout à pleine
    pénétration, la pièce gouverne (§4.7.1) », une passe soudée d'un trait), ses mots, l'indice en ligne — écrit au
    chapitre des cordons (NA4 7/7 : un bout à bout « partielle p 6 » vérifié en pleine pénétration dit pourquoi) ;
    sans celle que la conclusion porte."""
    from . import configurations as CF
    try:
        built = CF.construire(R.cas["config"], R.cas["params"], R.cas["efforts"])
    except (ValueError, KeyError):
        return []
    out = []
    for n in built.get("notes") or []:
        t = str(n).translate(_INDICES)
        if CONCLUSION_SEULE not in t:
            out.append(t[:1].upper() + t[1:] + ("" if t.endswith(".") else "."))
    return out


# ------------------------------------------------------------------ les contraintes dans le plan de gorge
def ou_gorge(R: Resultat) -> str:
    if R.g.get("pleine"):
        return f"ligne de poids de la pièce, a = {_nb(float(R.g['a']))} mm : σ ⊥ à la section, τ⊥ et τ∥ dans son plan"
    return "n ⊥ plan de gorge, t dans ce plan ⊥ au cordon, e le long du cordon (fig. 4.5)"


def repere(R: Resultat) -> Optional[Tuple[tuple, tuple, tuple]]:
    """(n, t, e) du cordon qui gouverne au point qui gouverne : la normale au plan de gorge, la perpendiculaire au cordon
    dans ce plan, la direction du cordon (fig. 4.5) — LUS sur l'objet du moteur (``configurations.construire`` :
    ``cordon.Cordon.n_t``, ``t_perp``, ``e_a`` ; un arc : ``arc.CordonArc.n_t_en``, ``t_perp_en``, ``e_a_en`` à l'angle
    du point). None quand le cordon n'est pas retrouvé ou que ses projections ne redonnent pas, à 10⁻⁹ près, les σ⊥,
    τ⊥, τ∥ du moteur (la note écrit alors la projection par sa valeur, ``lignes_gorge``)."""
    from . import configurations as CF
    g = R.g
    if g is None or g.get("pleine") or "f_vec" not in g:
        return None
    try:
        built = CF.construire(R.cas["config"], R.cas["params"], R.cas["efforts"])
    except (ValueError, KeyError):
        return None
    c = next((c for c in built["cordons"] if c.nom == g["cordon"] and c.utile), None)
    if c is None:
        return None
    if getattr(c, "est_arc", False):
        t = c.theta(float(g["s"]))
        n, tp, e = c.n_t_en(t), c.t_perp_en(t), c.e_a_en(t)
    else:
        n, tp, e = c.n_t, c.t_perp, c.e_a
    n, tp, e = (tuple(float(v) for v in x) for x in (n, tp, e))
    f, a = [float(v) for v in g["f_vec"]], float(g["a"])
    for u, cle in ((n, "sigma_perp"), (tp, "tau_perp"), (e, "tau_par")):
        if abs(sum(fi * ui for fi, ui in zip(f, u)) / a - float(g[cle])) > 1e-9 * max(1.0, abs(float(g[cle]))):
            return None
    return n, tp, e


def _vecteur(u: tuple) -> str:
    return "(" + " ; ".join(fmt(v if abs(v) > 1e-12 else 0.0) for v in u) + ")"


def lignes_gorge(R: Resultat) -> List:
    """σ⊥ = (f·n)/a, τ⊥ = (f·t)/a, τ∥ = (f·e)/a au point qui gouverne (σ d'une pièce à pleine pénétration). NA4 7/7 :
    la projection est écrite composante par composante, depuis q du chapitre du flux et le repère (n, t, e) du cordon que
    le moteur donne (``repere``, une ligne le nomme) : « σ⊥ = (qx·nx + qy·ny + qz·nz)/a » — avant, « (q·n)/a = 250,7/10 »
    remplaçait q·n par σ⊥·a, le résultat même de la ligne."""
    g = R.g
    if g is None or "sigma_perp" not in g:
        return []
    a = float(g["a"])
    v = "f" if float(g.get("beta_Lw", 1.0) or 1.0) < 1.0 else "q"
    sym_s = "σ" if g.get("pleine") else "σ⊥"
    rep = repere(R)
    out = []
    if rep is not None:
        ax = _axes(R.res)
        f = [float(x) for x in g["f_vec"]]
        out.append(Texte(f"Repère du cordon « {g['cordon']} » au point : n = {_vecteur(rep[0])} · t = {_vecteur(rep[1])} · "
                         f"e = {_vecteur(rep[2])}"))
        for (sym, cle, proj), u in zip(((sym_s, "sigma_perp", "n"), ("τ⊥", "tau_perp", "t"), ("τ∥", "tau_par", "e")), rep):
            lit = "(" + " + ".join(f"{v}{ax[i]}·{proj}{ax[i]}" for i in range(3)) + ")/a"
            vals = {}
            for i in range(3):
                vals[f"f{i}"] = (f"{v}{ax[i]}", f[i])
                vals[f"u{i}"] = (f"{proj}{ax[i]}", u[i] if abs(u[i]) > 1e-12 else 0.0)
            vals["a"] = ("a", a)
            out.append(sub(sym, lit, "(f0*u0 + f1*u1 + f2*u2)/a", vals, float(g[cle]), "N/mm²"))
        return out
    for sym, cle, proj in ((sym_s, "sigma_perp", "n"), ("τ⊥", "tau_perp", "t"), ("τ∥", "tau_par", "e")):
        x = float(g[cle])
        out.append(sub(sym, f"({v}·{proj})/a", "p/a", {"p": (f"{v}·{proj}", x * a), "a": ("a", a)}, x, "N/mm²"))
    return out


# ------------------------------------------------------------------ les vérifications
def ou(R: Resultat, c: Verification) -> str:
    """La ligne « où / quoi » d'une vérification : le critère, au point qui gouverne (§ du flux)."""
    return {"comparaison": "Au point qui gouverne " + "(" + renvoi(CLE_FLUX) + ") : σc ≤ fu/(βw·γM2)",
            "normale": "Au même point : σ⊥ ≤ 0,9·fu/γM2, la traction seule" if not R.res["methode"].plafond_compression
            else "Au même point : |σ⊥| ≤ 0,9·fu/γM2 (convention interne nommée)",
            "simplifiee": "Au point qui gouverne " + "(" + renvoi(CLE_FLUX) + ") : |f| ≤ Fw,Rd = fvw,d·a",
            "els": "Au point qui gouverne " + "(" + renvoi(CLE_FLUX) + ") : |f| ≤ Fadm = τadm·a, efforts de service",
            "piece": "Au point qui gouverne " + "(" + renvoi(CLE_FLUX) + ") : √(σ² + 3·(τ⊥² + τ∥²)) ≤ fy/γ"}[c.key]


def developpement(R: Resultat, c: Verification) -> Developpement:
    """Le développement d'une vérification au point qui gouverne : ses lignes, puis la dernière (Ed, Rd, η du moteur)."""
    g, m, ac = R.g, R.res["methode"], R.res["acier"]
    sp, tp, tpar, a, f = (float(g[k]) for k in ("sigma_perp", "tau_perp", "tau_par", "a", "f"))
    vs = {"sp": ("σ⊥", sp), "tp": ("τ⊥", tp), "tpar": ("τ∥", tpar)}
    if c.key == "comparaison":
        lignes = [sub("σc", "√(σ⊥² + 3·(τ⊥² + τ∥²))", "sqrt(sp**2 + 3*(tp**2 + tpar**2))", vs, c.Ed, "N/mm²")]
        return Developpement(c.key, ou(R, c), lignes, _fin(c, "contrainte de comparaison", "σc", "fu/(βw·γM2)"))
    if c.key == "normale":
        if m.plafond_compression:
            lignes = [sub("|σ⊥|", "|σ⊥|", "abs(sp)", {"sp": ("σ⊥", sp)}, c.Ed, "N/mm²")]
            ed = "|σ⊥|"
        else:
            lignes = [sub("max(σ⊥ ; 0)", "max(σ⊥ ; 0)", "max(sp, 0)", {"sp": ("σ⊥", sp)}, c.Ed, "N/mm²")]
            ed = "max(σ⊥ ; 0)"
        return Developpement(c.key, ou(R, c), lignes, _fin(c, "contrainte normale", ed, "0,9·fu/γM2"))
    if c.key == "simplifiee":
        s = K.simplifiee(f, a, ac["fu"], ac["bw"], m.gamma_M2)
        lignes = [sub("Fw,Rd", "fvw,d·a", "fv*a", {"fv": ("fvw,d", s["f_vw_d"]), "a": ("a", a)}, s["F_w_Rd"], "N/mm")]
        return Developpement(c.key, ou(R, c), lignes, _fin(c, "force par mm de cordon", "|f|", "Fw,Rd"))
    if c.key == "els":
        e = K.els_bureau(f, a, m.k, m.g)
        lignes = [sub("Fadm", "τadm·a", "t*a", {"t": ("τadm", e["tau_adm"]), "a": ("a", a)}, e["F_adm"], "N/mm")]
        kq = R.res.get("k_equivalent") or {}
        if kq:
            # (fvw,d écrit par sa formule : la note de la règle du bureau n'en a pas la limite — la valeur seule n'aurait pas
            # de source ; criteres.k_equivalent_eurocode, l'acier de référence des limites)
            lignes.append(sub("k équivalent Eurocode", "fu/(√3·βw·γM2)/γF·10/g", "fu/(sqrt(3)*bw*g2)/gF*10/g",
                              {"fu": ("fu", ac["fu"]), "bw": ("βw", ac["bw"]), "g2": ("γM2", m.gamma_M2), "gF": ("γF", m.gamma_F),
                               "g": ("g", m.g)}, kq["k_kg_mm_cm"], "kg/(mm·cm)"))
        return Developpement(c.key, ou(R, c), lignes, _fin(c, "force par mm de cordon, service", "|f|", "Fadm"))
    cle = R.cle
    sym = "γM0" if cle == "pleine" else "γF"
    vsp = {"sp": ("σ", sp), "tp": ("τ⊥", tp), "tpar": ("τ∥", tpar)}
    lignes = [sub("σc", "√(σ² + 3·(τ⊥² + τ∥²))", "sqrt(sp**2 + 3*(tp**2 + tpar**2))", vsp, c.Ed, "N/mm²")]
    return Developpement(c.key, ou(R, c), lignes, _fin(c, "pièce, contrainte de comparaison", "σc", f"fy/{sym}"))


@dataclass
class TauxLit(Taux):
    """Le taux de la dernière ligne, sa forme littérale écrite (« σc/(fu/(βw·γM2)) ») ; il s'écrit par la règle de
    l'écran des soudures (``affichage.taux_texte`` : une décimale, deux quand une seule cacherait le franchissement de
    100 % — « 99,96 % » conforme, « 100,04 % » non conforme), comme la carte, la phrase et le résumé."""
    lit: str = ""

    def ecrire(self) -> str:
        return taux_texte(self.res)


def _fin(c: Verification, quoi: str, ed: str, rd: str) -> Fin:
    """La dernière ligne : Ed et Rd du moteur, nommés, et η = Ed/Rd (une limite composée entre parenthèses)."""
    rd_lit = rd if re.fullmatch(r"[^·/()]+", rd) else "(" + rd + ")"
    eta = TauxLit("η", "Ed/Rd", {"Ed": (ed, c.Ed), "Rd": (rd, c.Rd)}, c.eta, "", -1, bool(c.ok), ed + "/" + rd_lit)
    return Fin(quoi, valeur(ed, c.Ed, c.unit), valeur(rd, c.Rd, c.unit), eta)
