# -*- coding: utf-8 -*-
"""Résistances des PIÈCES du joint par éclisses : pression diamétrale dans le sens de la poutre, sections nettes,
flambement d'un couvre-joint comprimé entre boulons, modes de rupture de bloc. Fonctions pures, sans écran.

Références : EN 1993-1-8 Tableau 3.4 (pression diamétrale), §3.6.1(10) (recouvrement simple à une seule rangée),
Tableau 3.3 note 2 (flambement entre fixations), §3.10.2 (rupture de bloc) ; EN 1993-1-1 §6.2.3 (traction), §6.3.1.2
(courbes de flambement).
Unités : mm, mm², MPa ; résistances en kN.
"""
import math

from acier.assemblages import une_rangee as UR
from acier.js import INF, dv, mn

S3 = math.sqrt(3)
E_ACIER = 210000.0
ALPHA_PLAT = 0.49            # courbe c : section pleine (EN 1993-1-1 tableau 6.2), retenue par le SCI P398 étape 4
K_ELANCEMENT_PLAT = 9.0      # p1/t ≤ 9·ε : pas de flambement entre fixations (EN 1993-1-8 tableau 3.3, note 2)
K_LONGUEUR_PLAT = 0.6        # longueur de flambement 0,6·p1 (même note)
# recouvrement simple à une seule rangée : F_b,Rd ≤ 1,5·f_u·d·t/γM2 (EN 1993-1-8 (3.2)) et deux rondelles — la valeur et les mots
# des attaches (``une_rangee.py``), lus ici et jamais recopiés
K_UNE_RANGEE, MOT_UNE_RANGEE = UR.K, UR.MOT


def epsilon(fy):
    return math.sqrt(dv(235.0, fy)) if fy and fy > 0 else 0.0


def une_rangee(nr, plans):
    """Un recouvrement SIMPLE (un seul plan de cisaillement) à UNE seule rangée de boulons (EN 1993-1-8 §3.6.1(10)) : le
    boulon bascule, sa pression diamétrale est plafonnée (``K_UNE_RANGEE``) et il lui faut une rondelle sous la tête et
    sous l'écrou."""
    return nr == 1 and plans == 1


def portance_axiale(t, fu, fub, d, d0, e_bout, p1, nr, e2s, p2s, gM2, plans):
    """Pression diamétrale d'un boulon de SEMELLE sur une pièce d'épaisseur ``t``, l'effort dans le sens de la poutre.

    ``e_bout`` : la pince dans le sens de l'effort (bout du plat ou about de la poutre) ; ``e2s`` : les pinces
    transversales de la pièce ; ``p2s`` : ses entraxes transversaux. On retient, pour tous les boulons, le plus petit
    αb (boulon d'extrémité ou intérieur) et le plus petit k1 (boulon de rive ou intérieur) : le sens de l'effort,
    traction ou compression, n'y change rien. ``plans`` : les plans de cisaillement du groupe — un seul, avec une seule
    rangée, plafonne k1·αb à 1,5 (``une_rangee``). Rend {ab, k1, Fb} (kN)."""
    ab = mn(e_bout / (3 * d0), p1 / (3 * d0) - 0.25 if nr > 1 else INF, dv(fub, fu), 1.0)
    k1 = mn(*([2.8 * e / d0 - 1.7 for e in e2s] + [1.4 * p / d0 - 1.7 for p in p2s] + [2.5]))
    k = mn(k1 * ab, K_UNE_RANGEE) if une_rangee(nr, plans) else k1 * ab
    return dict(ab=ab, k1=k1, Fb=dv(k * fu * d * t, gM2) / 1000)


def phi_flambement(lam, alpha=ALPHA_PLAT):
    """Φ de l'EN 1993-1-1 §6.3.1.2 pour l'élancement réduit ``lam`` : 0,5·[1 + α·(λ̄ − 0,2) + λ̄²]."""
    return 0.5 * (1 + alpha * (lam - 0.2) + lam * lam)


def chi_flambement(lam, alpha=ALPHA_PLAT):
    """χ de l'EN 1993-1-1 §6.3.1.2 pour l'élancement réduit ``lam`` : 1 jusqu'à 0,2."""
    if lam <= 0.2:
        return 1.0
    phi = phi_flambement(lam, alpha)
    return min(1.0, 1 / (phi + math.sqrt(max(phi * phi - lam * lam, 0.0))))


def flambement_plat(p, t, fy):
    """Un plat comprimé entre deux rangées de boulons distantes de ``p`` : faut-il le vérifier au flambement, et avec
    quel χ ? {requis, p_t, limite, Lcr, lam, phi, chi} — L_cr = 0,6·p, i = t/√12, λ1 = π·√(E/f_y), courbe c (Φ : la
    ligne qui écrit χ)."""
    eps = epsilon(fy)
    p_t, limite = dv(p, t), K_ELANCEMENT_PLAT * eps
    Lcr = K_LONGUEUR_PLAT * p
    lam = dv(Lcr, t / math.sqrt(12)) / (math.pi * math.sqrt(dv(E_ACIER, fy))) if fy and t else 0.0
    requis = bool(p_t > limite)
    return dict(requis=requis, p_t=p_t, limite=limite, Lcr=Lcr, lam=lam, phi=phi_flambement(lam),
                chi=chi_flambement(lam) if requis else 1.0)


def veff(Ant, Anv, fu, fy, gM2n, gM0, k=1.0):
    """Résistance à la rupture de bloc (kN) : k·f_u·A_nt/γM2 + f_y·A_nv/(√3·γM0) — k = 1 pour un groupe symétrique
    centré (EN 1993-1-8 (3.9)), 0,5 pour un groupe excentré (3.10)."""
    return (dv(k * fu * Ant, gM2n) + dv(fy * Anv, S3 * gM0)) / 1000


def _bloc(nom, Ant, Anv, k, part, fu, fy, gM2n, gM0, gab="", vals=None, plans=2):
    """Un mode de rupture de bloc : ses aires, son coefficient k, la PART de l'effort de la pièce qu'il reprend, sa
    résistance ; ``gab`` et ``vals`` : la formule de A_nt (gabarit et valeurs, pour la substitution imprimée) ;
    ``plans`` : le nombre de plans de cisaillement."""
    return dict(nom=nom, Ant=Ant, Anv=Anv, k=k, part=part, Veff=veff(Ant, Anv, fu, fy, gM2n, gM0, k), gab=gab,
                vals=dict(vals or {}), plans=plans)


def blocs_plat_centre(t, B, ys, Lv, d0, fu, fy, gM2n, gM0, centre=True):
    """Les modes de rupture de bloc d'une pièce SYMÉTRIQUE par rapport à l'axe de la poutre, tirée dans le sens de la
    poutre : un couvre-joint extérieur (``centre`` vrai), ou la semelle de la poutre (faux : l'âme retient la bande
    centrale, seules les deux rives peuvent s'arracher).

    ``ys`` : les positions des files d'UNE demi-largeur, de l'âme vers le bord (mm depuis l'axe) ; ``B`` : la largeur ;
    ``Lv`` : la longueur NETTE de chaque plan de cisaillement, e + (n − 1)·p1 − (n − 0,5)·d0. Chaque mode porte la PART
    de l'effort de la pièce que reprennent ses boulons.

    - « bande centrale j » : la traction entre les deux files de rang j, deux plans de cisaillement sur ces files ;
    - « deux rives k »     : la traction de chaque bord à la file de rang k, deux plans de cisaillement ;
    - « deux bandes entre les files » (deux files par demi-largeur) : la traction entre les deux files de chaque côté,
      QUATRE plans de cisaillement, tous les boulons (second audit du 23/12/2026, ECLI-05 : ce mode manquait).
    Tous sont symétriques : k = 1 (EN 1993-1-8 §3.10.2(2)). Tout autre contour symétrique est une réunion de ceux-là et
    n'est jamais le pire (un test les énumère tous)."""
    m = len(ys)
    out = []
    if centre:
        for j in range(1, m + 1):
            Ant = (2 * ys[j - 1] - (2 * j - 1) * d0) * t
            out.append(_bloc("bande centrale" if m == 1 else f"bande centrale (files {j})", Ant, 2 * Lv * t, 1.0, j / m,
                             fu, fy, gM2n, gM0, "(2*y - nh*d0)*t",
                             dict(y=("y", ys[j - 1]), nh=("n_trous", 2 * j - 1), d0=("d0", d0), t=("t", t))))
    for k in range(1, m + 1):
        Ant = 2 * (B / 2 - ys[k - 1] - (m - k + 0.5) * d0) * t
        out.append(_bloc("deux rives" if m == 1 else f"deux rives (files {k})", Ant, 2 * Lv * t, 1.0, (m - k + 1) / m,
                         fu, fy, gM2n, gM0, "2*(b/2 - y - nh*d0)*t",
                         dict(b=("b", B), y=("y", ys[k - 1]), nh=("n_trous", m - k + 0.5), d0=("d0", d0), t=("t", t))))
    if m == 2:
        out.append(_bloc("deux bandes entre les files", 2 * (ys[1] - ys[0] - d0) * t, 4 * Lv * t, 1.0, 1.0, fu, fy, gM2n, gM0,
                         "2*(p2 - d0)*t", dict(p2=("p2", ys[1] - ys[0]), d0=("d0", d0), t=("t", t)), plans=4))
    return [b for b in out if b["Ant"] >= 0]


def blocs_rangees(t, n, p1, e1, Lv, d0, fu, fy, gM2n, gM0, plats=1):
    """Les modes de rupture de bloc d'une pièce percée de ``n`` rangées au pas ``p1`` et tirée le long de ces rangées : les
    éclisses d'âme (``plats`` = 2) et l'âme de la poutre sous l'effort normal. ``e1`` : la pince de rive, None quand les
    rives ne se rompent pas (l'âme tient aux semelles) ; ``Lv`` : la longueur NETTE d'un plan de cisaillement.

    - le bloc entre les rangées extrêmes (sans nom : le mode courant), deux plans de cisaillement ; à partir de quatre
      rangées, deux bandes de deux rangées, quatre plans ;
    - les deux rives, chacune avec une rangée, ou avec la moitié des rangées : deux plans.
    Symétriques haut et bas : k = 1 (EN 1993-1-8 §3.10.2(2)) ; chaque mode porte la part de ses boulons. Les autres
    contours symétriques sont entre ces extrêmes ou en sont des réunions : jamais les pires (un test les énumère tous)."""
    demi = n // 2                                                # les rangées d'une rive, au plus

    def mode(nom, largeur, plans, rangees, gab, **vals):
        return _bloc(nom, plats * largeur * t, plats * plans * Lv * t, 1.0, rangees / n, fu, fy, gM2n, gM0,
                     ("2*" if plats == 2 else "") + gab, dict(vals, d0=("d0", d0), t=("t", t)), plans)
    pas, rive = dict(p1=("p1", p1)), dict(e1=("e1", e1))
    out = [mode("", (n - 1) * (p1 - d0), 2, n, "(n - 1)*(p1 - d0)*t", n=("n", n), **pas)]
    if n > 3:
        out.append(mode("deux bandes de 2 rangées", 2 * (p1 - d0), 4, 4, "2*(p1 - d0)*t", **pas))
    if e1 is not None and n > 1:
        out.append(mode("deux rives", 2 * (e1 - d0 / 2), 2, 2, "2*(e1 - d0/2)*t", **rive))
    if e1 is not None and n > 3:
        out.append(mode(f"deux rives de {demi} rangées", 2 * (e1 - d0 / 2 + (demi - 1) * (p1 - d0)), 2, 2 * demi,
                        "2*(e1 - d0/2 + (n - 1)*(p1 - d0))*t", n=("n_rive", demi), **rive, **pas))
    return out


def blocs_demi_plat(t, y_a, y_b, ys, Lv, d0, fu, fy, gM2n, gM0):
    """Les modes de rupture de bloc d'UN demi-plat intérieur (de ``y_a`` à ``y_b`` depuis l'axe de la poutre), tiré
    dans le sens de la poutre : le coin vers chaque bord (un plan de cisaillement, k = 0,5 : bloc excentré, EN
    1993-1-8 §3.10.2(3)) et, avec deux files, la bande entre elles (k = 1)."""
    m = len(ys)
    out = []
    for k in range(1, m + 1):
        out.append(_bloc("coin vers le bord" if m == 1 else f"coin vers le bord (file {k})",
                         (y_b - ys[k - 1] - (m - k + 0.5) * d0) * t, Lv * t, 0.5, (m - k + 1) / m, fu, fy, gM2n, gM0,
                         "(e2 - nh*d0)*t", dict(e2=("e2", y_b - ys[k - 1]), nh=("n_trous", m - k + 0.5), d0=("d0", d0),
                                                t=("t", t)), plans=1))
        out.append(_bloc("coin vers l'âme" if m == 1 else f"coin vers l'âme (file {k})",
                         (ys[k - 1] - y_a - (k - 0.5) * d0) * t, Lv * t, 0.5, k / m, fu, fy, gM2n, gM0,
                         "(e2 - nh*d0)*t", dict(e2=("e2'", ys[k - 1] - y_a), nh=("n_trous", k - 0.5), d0=("d0", d0),
                                                t=("t", t)), plans=1))
    if m == 2:
        out.append(_bloc("bande entre les files", (ys[1] - ys[0] - d0) * t, 2 * Lv * t, 1.0, 1.0, fu, fy, gM2n, gM0,
                         "(p2 - d0)*t", dict(p2=("p2", ys[1] - ys[0]), d0=("d0", d0), t=("t", t))))
    return [b for b in out if b["Ant"] >= 0]


def pire_bloc(blocs, F):
    """Le mode le plus chargé sous l'effort ``F`` de la pièce : (mode, taux). Un mode SANS résistance (aire de
    cisaillement négative : des entraxes plus petits que les trous) est le pire — jamais écarté par son taux négatif."""
    if not blocs:
        return None, 0.0

    def taux(x):
        return dv(x["part"] * F, x["Veff"]) if x["Veff"] > 0 else INF
    b = max(blocs, key=taux)
    return b, taux(b)


def section_nette_plat(t, hp, ys, d0, n_plats=1):
    """Un plat vertical (éclisse d'âme, âme entre les semelles) percé d'une colonne de trous aux ordonnées ``ys`` :
    {A, An, I, In, W, Wn} de ``n_plats`` plats (mm², mm⁴, mm³)."""
    I = t * hp ** 3 / 12
    In = I - sum(t * d0 * y * y + t * d0 ** 3 / 12 for y in ys)
    return dict(A=n_plats * t * hp, An=n_plats * t * (hp - len(ys) * d0), I=n_plats * I, In=n_plats * In,
                W=dv(n_plats * I, hp / 2), Wn=dv(n_plats * In, hp / 2))
