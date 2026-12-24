# -*- coding: utf-8 -*-
"""Le cordon : un segment de gorge a dans un dièdre, et la décomposition
exacte d'une force par unité de longueur sur sa gorge (EN 1993-1-8 fig. 4.5).

Repère du groupe : le PLAN DE JOINT est z = 0 (x, y dedans), z sa normale.
Un cordon porte l'axe e_a (de P1 vers P2), et les directions u_A, u_B de ses
deux ailes, de la racine vers chaque face, perpendiculaires à l'axe et entre
elles. Le plan de gorge contient l'axe et la bissectrice (u_A + u_B)/√2 :
  n_t = (u_B − u_A)/√2   normale au plan de gorge  → σ⊥
  t_⊥ = (u_A + u_B)/√2   dans la gorge, en travers → τ⊥
  e_a                    dans la gorge, le long    → τ∥
Une force f (N/mm) sur le cordon donne σ⊥ = f·n_t/a, τ⊥ = f·t_⊥/a, τ∥ = f·e_a/a.
SIGNE de σ⊥ : > 0 quand la pièce rapportée s'arrache (traction sur la gorge :
un cordon d'angle tiré par un effort normal au plan de joint, ou le cordon du
côté dont la pièce s'éloigne sous un effort en travers), < 0 quand elle
comprime le cordon. Le signe COMPTE : le critère combiné n'utilise que σ⊥²,
mais le plafond σ⊥ ≤ 0,9·fu/γM2 ne borne que la traction
(``criteres.directionnelle``, EN 1993-1-8 §4.5.3.2(6)).

Cordon d'angle usuel : u_B = +z (le long de la face de la pièce rapportée),
u_A dans le plan de joint, perpendiculaire à l'axe, dirigé HORS de la pièce
rapportée. Soudure bout à bout à pénétration partielle : « ailes virtuelles »
u_A = (n + z)/√2, u_B = (z − n)/√2 avec n la normale au cordon dans le plan :
la gorge est alors perpendiculaire à n (σ⊥ = effort normal / (a·l), > 0 en
traction). Unités : mm, N, N/mm, N/mm².
"""
import math
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

import numpy as np

from .affichage import saisie

A_MIN = 3.0            # gorge minimale (EN 1993-1-8 §4.5.2)
L_MIN_ABS = 30.0       # longueur efficace minimale : max(30 mm ; 6a) (§4.5.1)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("vecteur nul")
    return v / n


def _axe(nom: str, p1, p2) -> np.ndarray:
    """L'axe unitaire P1 → P2 d'un cordon ; un cordon de longueur nulle est refusé EN LE NOMMANT (audit du 28/11/2026,
    SDR-14 : avant, « Refus : vecteur nul », sans dire lequel)."""
    d = np.asarray(p2, float) - np.asarray(p1, float)
    if float(np.linalg.norm(d)) < 1e-12:
        raise ValueError(f"{nom} : longueur nulle (P1 = P2)")
    return _unit(d)


def _gauche(ea: np.ndarray) -> np.ndarray:
    """e_z × e_a, la normale dans le plan de joint à GAUCHE d'un axe e_a du plan (e_a,z = 0) : (−e_a,y ; e_a,x ; 0) —
    le produit vectoriel écrit composante par composante, sans le coût de ``np.cross`` (SDR-18)."""
    return np.array([-ea[1], ea[0], 0.0 * ea[1] - 0.0 * ea[0]])


@dataclass
class Cordon:
    nom: str
    p1: Tuple[float, float, float]
    p2: Tuple[float, float, float]
    a: float
    u_A: Tuple[float, float, float]
    u_B: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    retours: bool = False                 # retours d'angle exécutés → longueur entière (§4.5.1)
    bout_a_bout: bool = False             # pénétration partielle : gorge = pénétration
    pleine: bool = False                  # pleine pénétration : la soudure vaut la pièce (gorge = épaisseur, métal de base)
    continu: bool = False                 # segment d'une chaîne (pourtour, arc, tronçon) : pas de longueur minimale propre
    chaine: str = ""                      # nom de la chaîne dont le cordon est un segment ("" : cordon droit seul)
    ferme: bool = False                   # segment d'une chaîne fermée (pourtour) : pas de bout
    l_chaine: float = 0.0                 # longueur réelle de la chaîne (avant raccourcissement)
    exclu: bool = False                   # exclu par sa chaîne (trop courte) : ne compte pas
    t_piece: float = 0.0                  # pleine pénétration : l'épaisseur de la pièce que la soudure vaut (affichage)
    bande: float = 0.0                    # pénétration partielle sans renfort : la gorge p de la soudure dont cette ligne est
                                          # l'une des trois lignes de Simpson (``lignes_bande``) ; 0 : une ligne seule
    ligne_bande: str = ""                 # « face », « milieu » ou « racine » : la place de la ligne dans la bande
    passe: str = ""                       # la passe (cordons libres) dont ce cordon est un morceau ; "" : sa propre passe
    l_passe: float = 0.0                  # la longueur déposée de cette passe
    note: str = ""
    element: int = -1                     # l'élément saisi (cordons libres) dont il vient ; −1 : un gabarit
    beta_Lw: Optional[float] = None       # SA réduction dans un recouvrement long (§4.11, ``libres.reduire``) ; None : celle du groupe
    dessous: bool = False                 # posé contre le BOUT de la pièce support, sous la pièce rapportée (C1, « bout de A ») :
                                          # le dessin met sa bande du côté de la pièce rapportée (``etat._ligne_cordon``)
    _cache: Dict = field(default_factory=dict, repr=False)

    est_arc = False                       # un segment ; l'arc de cordon est ``arc.CordonArc``

    # ------------------------------------------------------------ géométrie
    # Un cordon ne se modifie pas après sa construction (``dataclasses.replace`` en fait un nouveau, ``_cache`` vide) :
    # ses vecteurs se calculent une fois (``_memo``, mêmes opérations, mêmes nombres) — le sélecteur de tube recalcule
    # 186 tubes de 300 lignes de gorge (audit du 28/11/2026, SDR-18). Les tableaux gardés sont en lecture seule : une
    # écriture en place lèverait une erreur au lieu de fausser le cordon.
    def _memo(self, cle: str, calcul) -> np.ndarray:
        v = self._cache.get(cle)
        if v is None:
            v = calcul()
            if isinstance(v, np.ndarray):
                v.setflags(write=False)
            self._cache[cle] = v
        return v

    @property
    def P1(self) -> np.ndarray:
        return self._memo("P1", lambda: np.array(self.p1, dtype=float))

    @property
    def P2(self) -> np.ndarray:
        return self._memo("P2", lambda: np.array(self.p2, dtype=float))

    @property
    def longueur(self) -> float:
        return self._memo("longueur", lambda: float(np.linalg.norm(self.P2 - self.P1)))

    @property
    def l_eff(self) -> float:
        """Longueur efficace : l − 2a sans retours d'angle (§4.5.1), bornée à 0 ;
        longueur entière pour un tronçon de cordon continu (a : la gorge de la soudure, ``gorge``)."""
        return self.longueur if (self.retours or self.continu) else max(0.0, self.longueur - 2.0 * self.gorge)

    @property
    def gorge(self) -> float:
        """La gorge de la SOUDURE : p pour une ligne de la bande d'une pénétration partielle (``bande``), a sinon."""
        return self.bande or self.a

    @property
    def utile(self) -> bool:
        """Un cordon compte si l_eff ≥ max(30 mm ; 6a) et a ≥ 3 mm (§4.5.1, §4.5.2) ;
        un segment de chaîne ne porte pas de longueur minimale propre (sa chaîne
        la porte et l'exclut s'il le faut). Une ligne de la bande d'une pénétration
        partielle est jugée sur la gorge p de sa soudure, pas sur son poids p/6 ou 2p/3."""
        if self.exclu:
            return False
        if self.pleine:                     # pleine pénétration : la pièce, pas de gorge minimale
            return self.l_eff > 1e-9
        if self.gorge < A_MIN - 1e-9:
            return False
        return self.continu or self.l_eff >= max(L_MIN_ABS, 6.0 * self.gorge) - 1e-9

    @property
    def e_a(self) -> np.ndarray:
        return self._memo("e_a", lambda: _unit(self.P2 - self.P1))

    @property
    def n_t(self) -> np.ndarray:
        """Normale au plan de gorge, orientée vers la pièce rapportée qui s'arrache (σ⊥ > 0 : traction)."""
        return self._memo("n_t", lambda: _unit(np.asarray(self.u_B, float) - np.asarray(self.u_A, float)))

    @property
    def t_perp(self) -> np.ndarray:
        return self._memo("t_perp", lambda: _unit(np.asarray(self.u_A, float) + np.asarray(self.u_B, float)))

    def milieu(self) -> np.ndarray:
        return self._memo("milieu", lambda: (self.P1 + self.P2) / 2.0)

    def point(self, s: float) -> np.ndarray:
        """Point d'abscisse réduite s ∈ [0, 1] sur la longueur EFFICACE,
        centrée sur le cordon (les 2a de bout ne comptent pas)."""
        c = self.milieu()
        return c + (s - 0.5) * self.l_eff * self.e_a

    def inverse(self) -> "Cordon":
        """Le même cordon parcouru en sens inverse, la pièce gardée du même côté : P1 et P2 échangés, l'axe retourné,
        les ailes inchangées (elles ne dépendent que du côté physique de la pièce)."""
        return replace(self, p1=self.p2, p2=self.p1, _cache={})

    def verifier_geometrie(self) -> None:
        ea, ua, ub = self.e_a, _unit(self.u_A), _unit(self.u_B)
        if abs(float(np.dot(ea, ua))) > 1e-6 or abs(float(np.dot(ea, ub))) > 1e-6 or abs(float(np.dot(ua, ub))) > 1e-6:
            raise ValueError(f"{self.nom} : ailes non perpendiculaires à l'axe ou entre elles")

    # ------------------------------------------------------------ gorge
    def composantes(self, f) -> Dict[str, float]:
        """σ⊥, τ⊥, τ∥ (N/mm²) et |f| (N/mm) pour une force f (N/mm) sur le cordon."""
        f = np.asarray(f, dtype=float)
        return {"sigma_perp": float(np.dot(f, self.n_t)) / self.a,
                "tau_perp": float(np.dot(f, self.t_perp)) / self.a,
                "tau_par": float(np.dot(f, self.e_a)) / self.a,
                "f": float(np.linalg.norm(f))}


def cordon_angle(nom: str, p1, p2, a: float, cote: int = +1, **kw) -> Cordon:
    """Cordon d'angle dans le plan de joint : la pièce rapportée est à GAUCHE
    de l'axe (côté e_z × e_a) pour cote = +1, à droite pour −1 ; u_A pointe
    hors de la pièce, u_B = +z."""
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    if len(p1) == 2:
        p1 = np.array([p1[0], p1[1], 0.0])
    if len(p2) == 2:
        p2 = np.array([p2[0], p2[1], 0.0])
    ea = _axe(nom, p1, p2)
    gauche = _gauche(ea)          # normale dans le plan, à gauche de l'axe
    u_A = -cote * gauche                                         # hors de la pièce rapportée
    return Cordon(nom, tuple(p1), tuple(p2), float(a), tuple(u_A), (0.0, 0.0, 1.0), **kw)


def cordon_bout_a_bout(nom: str, p1, p2, a: float, cote: int = +1, **kw) -> Cordon:
    """Soudure bout à bout à pénétration partielle, de gorge a = pénétration :
    ailes virtuelles telles que la gorge soit perpendiculaire à la normale n
    du cordon dans le plan (n = e_z × e_a pour cote = +1)."""
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    if len(p1) == 2:
        p1 = np.array([p1[0], p1[1], 0.0])
    if len(p2) == 2:
        p2 = np.array([p2[0], p2[1], 0.0])
    ea = _axe(nom, p1, p2)
    n = cote * _gauche(ea)
    z = np.array([0.0, 0.0, 1.0])
    u_A = _unit(n + z)
    u_B = _unit(z - n)
    return Cordon(nom, tuple(p1), tuple(p2), float(a), tuple(u_A), tuple(u_B), bout_a_bout=True, **kw)


def cordon_bout_a_bout_T(nom: str, p1, p2, a: float, cote: int = +1, **kw) -> Cordon:
    """Soudure bout à bout d'une jonction en T (pièce rapportée debout sur la face
    d'appui) : la gorge est PARALLÈLE à la face d'appui — σ⊥ = effort normal à la
    face / (a·l) (> 0 : arrachement), τ⊥ en travers, τ∥ le long. Ailes virtuelles
    u_A = (n − z)/√2, u_B = (n + z)/√2 (n normale au cordon dans le plan, côté hors
    de la pièce) : n_t = (u_B − u_A)/√2 = z, t_⊥ = n."""
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    if len(p1) == 2:
        p1 = np.array([p1[0], p1[1], 0.0])
    if len(p2) == 2:
        p2 = np.array([p2[0], p2[1], 0.0])
    ea = _axe(nom, p1, p2)
    n = -cote * _gauche(ea)        # hors de la pièce rapportée
    z = np.array([0.0, 0.0, 1.0])
    u_A = _unit(n - z)
    u_B = _unit(n + z)
    return Cordon(nom, tuple(p1), tuple(p2), float(a), tuple(u_A), tuple(u_B), bout_a_bout=True, **kw)


def lignes_pleine_penetration(nom: str, p1, p2, t: float, cote: int = +1, **kw) -> list:
    """Une soudure à PLEINE PÉNÉTRATION sur le bord d'une pièce rapportée
    d'épaisseur t, posée en T sur la face d'appui : trois lignes de gorge
    (bords ±t/2 à t/6, milieu à 2t/3 — poids de Simpson) qui rendent EXACTEMENT
    l'aire t·l et l'inertie l·t³/12 de la section de la pièce ; vérifiées au
    métal de base (``pleine``). ``p1``, ``p2`` : le plan moyen de la pièce."""
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    if len(p1) == 2:
        p1 = np.array([p1[0], p1[1], 0.0])
    if len(p2) == 2:
        p2 = np.array([p2[0], p2[1], 0.0])
    ea = _axe(nom, p1, p2)
    n = -cote * _gauche(ea)        # hors de la pièce (depuis son plan moyen)
    out = []
    for lib, d, part in (("bord 1", +0.5, 1.0 / 6.0), ("milieu", 0.0, 2.0 / 3.0), ("bord 2", -0.5, 1.0 / 6.0)):
        q1, q2 = p1 + n * d * t, p2 + n * d * t
        out.append(cordon_bout_a_bout_T(f"{nom} ({lib})", tuple(q1), tuple(q2), t * part, cote=cote, pleine=True, retours=True,
                                        chaine=nom, l_chaine=float(np.linalg.norm(p2 - p1)), t_piece=t, **kw))
    return out


BANDE = (("face", 0.0, 1.0 / 6.0), ("milieu", 0.5, 2.0 / 3.0), ("racine", 1.0, 1.0 / 6.0))


def _onglets(cordons: list) -> dict:
    """Le déplacement, par millimètre de profondeur, des bouts qui sont un ANGLE VIF d'une chaîne : {(rang du cordon, 0 au
    début ou 1 à la fin): vecteur}. Deux cordons droits qui se touchent, d'une même chaîne, se rentrent jusqu'à
    l'intersection de leurs deux lignes rentrées : m·n₁ = m·n₂ = 1 (n : la normale unitaire vers la pièce), soit
    m = (n₁ + n₂)/(1 + n₁·n₂). Un rectangle h × b rentré de d mesure alors 2(h + b) − 8d : Simpson est exact sur l'aire et
    l'inertie de l'anneau. Une simple translation compterait deux fois les coins (24/12/2026, SOUD-08 : Plat 80 × 20, p 5,
    1000 mm² au lieu de 900). Deux côtés dans le prolongement l'un de l'autre, un arc : rien (la translation est juste)."""
    out: dict = {}
    premier: dict = {}                                                # la première place de chaque chaîne (une chaîne fermée y revient)
    for i, a in enumerate(cordons):
        premier.setdefault(a.chaine, i)
        j = i + 1 if i + 1 < len(cordons) and cordons[i + 1].chaine == a.chaine else premier[a.chaine]
        b = cordons[j]
        if i == j or not (a.continu and b.continu) or getattr(a, "est_arc", False) or getattr(b, "est_arc", False) \
                or float(np.linalg.norm(a.P2 - b.P1)) > 1e-6:
            continue
        n1, n2 = -np.asarray(a.t_perp, float), -np.asarray(b.t_perp, float)
        c12 = float(np.dot(n1, n2))
        if -1.0 + 1e-6 < c12 < 1.0 - 1e-9:
            out[i, 1] = out[j, 0] = (n1 + n2) / (1.0 + c12)
    return out


def lignes_bande(cordons: list, p: float, reporter=None) -> list:
    """Une soudure à pénétration PARTIELLE sans renfort, dans l'ÉPAISSEUR de la pièce rapportée (audit du 28/11/2026,
    SDR-01) : le chanfrein est taillé dans la pièce, le métal fondu occupe la bande [face − p ; face] (le dessin de la
    coupe, ``schemas._jonction_coupe``, la remplit ainsi). Chaque cordon ``c`` de gorge p posé à la FACE devient trois
    lignes de gorge (Simpson, la règle de ``lignes_pleine_penetration`` appliquée à la bande) : à la face (p/6), au
    milieu de la bande (2p/3) et à la racine (p/6). Elles rendent EXACTEMENT l'aire p·l et l'inertie de la bande, et la
    fibre extrême (la face) est vérifiée. Avant, une seule ligne de gorge p était posée à la face : l'inertie de flexion
    d'un T valait 2·p·l·(t/2)², jusqu'à trois fois celle du plat entier (C2, t = 10, p = 4,99 : 49 900 mm⁴ contre
    l·t³/12 = 16 667 mm⁴), et une partielle était jugée trois fois plus résistante que la pleine pénétration.
    ``reporter(P, δ)`` : le point P de la face reporté à la profondeur δ dans la pièce (pourtour d'un tube : le contour
    rentré de δ) ; par défaut, une translation de δ vers la pièce (droite d'un plat), et à un ANGLE VIF d'une même chaîne
    l'intersection des deux côtés rentrés (``_onglets`` : le métal du coin compté une fois). Les lignes gardent le nom de
    leur soudure comme chaîne (``etat._chaines`` en montre UNE, de gorge p) et ses attributs (tronçon, exclusion)."""
    out = []
    p = float(p)
    onglets = _onglets(cordons) if reporter is None else {}
    for k, c in enumerate(cordons):
        if getattr(c, "est_arc", False):                       # un arc : le pourtour rentré de d (même centre, rayon réduit)
            for lib, frac, part in BANDE:
                q = c.decaler(frac * p)
                if q is not None:
                    out.append(replace(q, nom=f"{c.nom} ({lib})", a=p * part, bande=p, ligne_bande=lib, chaine=c.chaine or c.nom,
                                       l_chaine=c.l_chaine or c.longueur, _cache={}))
            continue
        vers_ext = np.asarray(c.t_perp, float)                  # dans le plan, hors de la pièce (t_⊥ d'une soudure en T)
        for lib, frac, part in BANDE:
            d = frac * p
            if reporter is None:
                q1, q2 = c.P1 - vers_ext * d, c.P2 - vers_ext * d
                if (k, 0) in onglets:
                    q1 = c.P1 + onglets[k, 0] * d
                if (k, 1) in onglets:
                    q2 = c.P2 + onglets[k, 1] * d
                if d > 0.0 and ((k, 0) in onglets or (k, 1) in onglets) and float(np.dot(q2 - q1, c.e_a)) <= 1e-9:
                    raise ValueError(f"{c.chaine or c.nom} : pénétration p = {saisie(p)} mm plus grande que la moitié d'un côté "
                                     f"({saisie(c.longueur)} mm) — la soudure traverse la pièce : pleine pénétration")
            else:
                q1, q2 = np.asarray(reporter(c.P1, d), float), np.asarray(reporter(c.P2, d), float)
            out.append(replace(c, nom=f"{c.nom} ({lib})", p1=tuple(float(v) for v in q1), p2=tuple(float(v) for v in q2), a=p * part,
                               bande=p, ligne_bande=lib, chaine=c.chaine or c.nom, l_chaine=c.l_chaine or c.longueur, _cache={}))
    return out


def beta_Lw(L_j: float, a: float) -> float:
    """Assemblage long par recouvrement (§4.11) : βLw,1 = 1,2 − 0,2·L_j/(150·a) ≤ 1,
    borné à 0 ; 1 si L_j ≤ 150·a."""
    if L_j <= 150.0 * a:
        return 1.0
    return max(0.0, min(1.0, 1.2 - 0.2 * L_j / (150.0 * a)))
