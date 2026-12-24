# -*- coding: utf-8 -*-
"""Le MODÈLE MÉCANIQUE du joint par éclisses : la section de la poutre, la répartition des efforts entre semelles
et âme, le groupe de boulons d'âme. Fonctions pures (bibliothèque standard), sans écran ni dessin.

Répartition retenue — celle de la note du bureau, que le guide SCI P398 (§4.1, p. 52) admet comme la variante
PRUDENTE (« or, conservatively, ignoring the contribution of the web ») :

- les SEMELLES reprennent TOUT le moment : F = M/(h − t_f), plus leur part de l'effort normal ; à l'AXE du joint, où
  seuls les plats passent, leurs COUVRE-JOINTS : F = M/z, z = min(h − t_f ; vrai bras des plats) (``bras_plats``) ;
- l'ÂME reprend l'effort tranchant, SA part élastique du moment M_w = M·I_w/I (comptée une seconde fois : c'est le
  côté sûr), le moment d'excentricité V·e et sa part de l'effort normal ;
- l'effort normal se partage au prorata des aires, les congés avec les semelles : N_w = N·A_w/A dans l'âme,
  N·(1 − A_w/A)/2 dans chaque semelle — la somme redonne N (SCI P398 §4.3 étape 1 ; « Steel Buildings in Europe »,
  SSB05, annexe A : « The fillets are appointed to the flange »).

Le joint transmet tout : à l'AXE du joint, les abouts ne se touchent pas, l'effort d'une semelle passe entier par
ses couvre-joints. Les boulons d'un côté transmettent donc l'effort des couvre-joints À L'AXE (``effort_plats``) ; la
semelle elle-même, au droit de sa dernière rangée, porte le moment qui règne là (M + V·x) à son propre bras h − t_f
(``effort_semelle``) : la poutre y est entière.

Le bras h − t_f du SCI P398 (§4.2) suppose des plats dehors, ou dehors et dedans : il y est prudent. Des demi-plats
intérieurs SEULS sont plus près de l'axe (h − 2·t_f − t_i) : h − t_f n'équilibrait que 72 à 90 % du moment demandé
(audit du 23/12/2026, ECLI-01). Pour la même raison, quand les plats du haut et du bas ne sont pas à la même distance de
l'axe (dehors en haut, dedans en bas), N se partage par la règle du levier (``part_plats``), pas par moitié : les plats les
plus proches de l'axe en portent plus. Deux couvre-joints extérieurs gardent la règle du guide, pour M et pour N.

Signes : N > 0 en traction ; M > 0 tend la semelle inférieure ; x se compte depuis l'axe du joint.
Unités : mm, mm², mm⁴, kN, kN·m.
"""
import math

from acier.js import dv, hyp

SIGNE = {"s": -1.0, "i": 1.0}        # sens de l'effort d'une semelle sous un moment positif (traction +)


def section(h, b, tw, tf, r):
    """Les grandeurs de la section en I/H : aire, aire d'âme, moments quadratiques, module plastique.

    I et W_pl avec les congés (formules des catalogues de profilés laminés) ; A_w = (h − 2·t_f)·t_w et
    I_w = t_w·(h − 2·t_f)³/12 : l'âme entre les semelles (SCI P398 §4.3)."""
    hw = h - 2 * tf
    A = 2 * b * tf + hw * tw + (4 - math.pi) * r * r
    I = (b * h ** 3 - (b - tw) * hw ** 3) / 12 + 0.03 * r ** 4 + 0.2146 * r * r * (hw - 0.4468 * r) ** 2
    Wpl = tw * h * h / 4 + (b - tw) * (h - tf) * tf + (4 - math.pi) / 2 * r * r * hw + (3 * math.pi - 10) / 3 * r ** 3
    Aw = hw * tw
    return dict(A=A, I=I, Wpl=Wpl, hw=hw, Aw=Aw, Iw=tw * hw ** 3 / 12, kN_w=dv(Aw, A), kM_w=dv(tw * hw ** 3 / 12, I))


def distance_plats(h, tf, te=None, ti=None, tfo=0.0):
    """La distance de l'axe de la poutre au centre des couvre-joints d'UNE semelle (mm) : h/2 + t_fo + t_e/2 pour un plat
    extérieur (d'épaisseur ``te``), h/2 − t_f − t_fo − t_i/2 pour des demi-plats intérieurs (``ti``) ; les deux : la
    moyenne, chaque jeu de plats porte la moitié de l'effort. ``tfo`` : la fourrure."""
    d = ([h / 2 + tfo + te / 2] if te is not None else []) + ([h / 2 - tf - tfo - ti / 2] if ti is not None else [])
    return sum(d) / len(d)


def bras_plats(h, tf, zs, zi):
    """Le bras de levier z des couvre-joints (mm), ``zs`` et ``zi`` leurs distances à l'axe (``distance_plats``) :
    z = min(h − t_f ; z_s + z_i) — jamais plus que la règle h − t_f du guide, jamais plus que leur vrai bras ; 0 quand
    les plats se rejoignent (aucun moment ne passe). Égal à h − t_f à l'arrondi du calcul près, il VAUT h − t_f."""
    z = zs + zi
    return h - tf if z >= h - tf - 1e-9 else max(0.0, z)


def part_plats(X, zs, zi):
    """La part de l'effort normal des semelles que portent les couvre-joints de la semelle ``X`` : z'/(z_s + z_i), z' la
    distance à l'axe des couvre-joints de l'AUTRE semelle (la règle du levier) ; ½ quand les deux sont à la même distance."""
    return dv(zi if X == "s" else zs, zs + zi)


def effort_plats(X, N, M, kN_w, z, zs, zi):
    """L'effort que les couvre-joints de la semelle ``X`` transmettent À L'AXE du joint, traction positive (kN) :
    ±M/z + N·(1 − A_w/A)·``part_plats`` (``z`` : ``bras_plats``). Avec l'effort normal de l'âme, ces efforts équilibrent N
    et, au moins, M autour de l'axe de la poutre."""
    return dv(SIGNE[X] * M * 1000, z) + N * ((1 - kN_w) * part_plats(X, zs, zi))


def effort_semelle(X, N, M, h, tf, kN_w, V=0.0, x=0.0):
    """L'effort dans la semelle ``X`` (« s » ou « i ») de la poutre, traction positive (kN) :
    ±M/(h − t_f) + N·(1 − A_w/A)/2.

    ``x`` > 0 : la section à la distance ``x`` de l'axe, du côté DÉFAVORABLE — le moment y vaut M ± V·x, on retient
    le signe qui TEND la semelle ``X`` (le terme |V|·x s'ajoute toujours à sa traction)."""
    return dv((SIGNE[X] * M + abs(V) * x / 1000) * 1000, h - tf) + N * (1 - kN_w) / 2


def positions(n, pas):
    """Les ``n`` positions d'une rangée de boulons centrée, au pas ``pas`` (mm)."""
    return [(i - (n - 1) / 2) * pas for i in range(int(n))]


def groupe_ame(nr, nc, p1, p2, e, N_w, V, M_w):
    """Le groupe de boulons d'âme d'UN côté du joint, du côté le plus chargé (répartition élastique sur l'inertie
    polaire J = Σx² + Σy²).

    ``e`` : de l'axe du joint au centre du groupe (mm). Moment du groupe M_g = |M_w| + |V|·e ; boulon le plus chargé :
    F_z = |V|/n + M_g·x_max/J, F_x = |N_w|/n + M_g·y_max/J (les composantes s'ajoutent en valeur absolue, comme le
    SCI P398 étape 2 et les trois attaches du site)."""
    xs, ys = positions(nc, p2), positions(nr, p1)
    n = len(xs) * len(ys)
    J = sum(x * x + y * y for x in xs for y in ys)
    Mg = abs(M_w) + abs(V) * e / 1000
    xm, ym = (max(xs) if xs else 0.0), (max(ys) if ys else 0.0)
    Fz = dv(abs(V), n) + (dv(Mg * 1000 * xm, J) if J > 0 else 0.0)
    Fx = dv(abs(N_w), n) + (dv(Mg * 1000 * ym, J) if J > 0 else 0.0)
    return dict(n=n, J=J, xm=xm, ym=ym, Mg=Mg, Fz=Fz, Fx=Fx, F=hyp(Fz, Fx))


def efforts_boulons_ame(nr, nc, p1, p2, e, N_w, V, M_w):
    """Les efforts SIGNÉS que chaque boulon d'âme applique aux ÉCLISSES, des deux côtés du joint — le corps libre
    est la paire d'éclisses, qui transmet à l'axe V, M_w et N_w.

    Repère du dessin : x vers la droite, z vers le bas ; un moment positif tend la fibre inférieure. Côté droit
    (x > 0) : les boulons appliquent V vers le bas, N_w vers la droite et le moment M_w + V·e ; côté gauche : V vers
    le haut, N_w vers la gauche et V·e − M_w. Rend une liste de dictionnaires {cote, i, j, x, y, fx, fz, f} (kN, mm ;
    x et y depuis le centre du groupe, i la rangée du haut vers le bas, j la colonne depuis le joint)."""
    xs, ys = positions(nc, p2), positions(nr, p1)
    n = len(xs) * len(ys)
    J = sum(x * x + y * y for x in xs for y in ys)
    out = []
    for cote, Vd, Nd, Mg in ((-1, -V, -N_w, V * e / 1000 - M_w), (1, V, N_w, M_w + V * e / 1000)):
        k = dv(Mg * 1000, J) if J > 0 else 0.0
        for i, y in enumerate(ys):
            for x in xs:
                fx, fz = dv(Nd, n) + k * y, dv(Vd, n) - k * x
                j = (xs.index(x) if cote > 0 else len(xs) - 1 - xs.index(x)) + 1
                out.append(dict(cote=cote, i=i + 1, j=j, x=x, y=y, fx=fx, fz=fz, f=hyp(fx, fz)))
    return out


def equilibre(table, e):
    """(ΣF_x, ΣF_z, ΣM autour de l'axe du joint) des efforts d'``efforts_boulons_ame`` : trois zéros, le corps libre
    des éclisses est en équilibre (kN, kN·mm)."""
    return (sum(b["fx"] for b in table), sum(b["fz"] for b in table),
            sum((b["cote"] * e + b["x"]) * b["fz"] - b["y"] * b["fx"] for b in table))
