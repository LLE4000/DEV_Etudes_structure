# -*- coding: utf-8 -*-
"""Les substitutions des COMPOSANTS communs aux assemblages — boulons, pression diamétrale, bloc, sections brute et
nette, poutre grugée, cordons, limites — que les ``developpement.py`` des types assemblent (le contrat : ``acier/note_a3/developpement.py``,
le gabarit partagé des notes acier).

Chaque fonction reçoit les grandeurs du moteur et rend des ``Sub`` dont le RÉSULTAT est la grandeur que le moteur a
calculée (``R…``, ``c.Ed``, ``c.Rd``) : le gabarit écrit la formule du moteur, terme pour terme, et le test l'évalue
avec les nombres imprimés. Un terme que le moteur ajoute à zéro (le moment d'un groupe à une file, le pas d'une seule
rangée) n'est pas écrit : la valeur est la même, la ligne plus courte.

COPIES NOMMÉES — les intermédiaires que ``R`` ne garde pas, recalculés ici ou dans le ``developpement.py`` d'un type
avec la formule du moteur, terme pour terme. Chacune est TENUE par la ligne qui l'emploie : le test des substitutions
évalue cette ligne et y retrouve le résultat du moteur (``c.Rd``, ``R…``) ; une copie qui divergerait la ferait rougir.
Le jour où l'empreinte de calcul peut bouger, elles se versent dans ``R`` :

- plat d'âme (``poutre_poutre/plat_ame/developpement.py``) : Φ de l'expression (6.56) du déversement du plat,
  Av,net de l'âme de la poutre portée, ρ de la réduction de ``moteur.Mc_2`` (et ρ de la section BC), Anet du plat,
  s = a/0,7, β1 et η1 du poinçonnement, Mpl de l'âme porteuse ;
- plat d'âme sur poteau (``poutre_poteau/plat_ame_poteau/developpement.py``) : fy/γM0 et fy/(√3·γM0) des limites
  de la famille, relus pour l'âme du poteau ;
- doubles cornières sur poteau (``poutre_poteau/doubles_cornieres_poteau/developpement.py``) : Mpl,2 de l'aile du
  poteau (``mecanique.troncon_T``), fvw,u des cordons ;
- ici : les limites (fy/γM0, fy/(√3·γM0), fu/γM2, αv·fub/γM2, 0,9·fub/γM2, fvw,d), écrites pour le chapitre 1 de
  la note (« Limites »)."""
import math

from acier import ecriture as EC
from acier.formats import F
from acier.assemblages import ed_saisi as ES
from acier.assemblages import trous as TR
from acier.assemblages import une_rangee as UR
from acier.note_a3.developpement import (Directions, Limite, Sub, SubFixe, SubLit, Texte, colonnes, fmt, renvoi,
                                         valeur)
from acier.bibliotheques import PERSO

S3 = math.sqrt(3)


def gamma_net(u):
    """Le symbole du coefficient des sections nettes : « γM2 » quand il vaut γM2 (cas courant), « γM2,net » sinon
    (exemple britannique : 1,1 pour les sections nettes, 1,25 pour les boulons)."""
    return ("γM2" if abs(u.gamma_M2n - u.gamma_M2) < 1e-12 else "γM2,net", u.gamma_M2n)


# --- limites ------------------------------------------------------------------------------------------------------
# la forme des notes du bureau : « fy/γM0 = 355/1,00 = 355,0 » — le coefficient partiel à deux décimales au moins, la
# limite à une (``SubFixe`` : les zéros restent) ; un coefficient SAISI avec plus de décimales les garde (``coef``)
def coef(sym, v):
    """``(symbole, valeur, décimales)`` d'un coefficient SAISI dans une ``SubFixe`` (γM0, γM2, γM2,net, βw, αcc…) : deux
    décimales au moins — la forme des notes du bureau, « 1,00 » —, celles de la saisie jusqu'à trois, par l'écrivain
    « comme saisi » du moteur (``acier.ecriture.decimales``) : « γM2 = 1,375 », jamais « 1,38 » (deux décimales FIXES
    l'écrivaient ; lot DH, étape 4, reliquat 48 — décision du bureau du 19/12/2026)."""
    return (sym, v, EC.decimales(v, 2, 3))



def designation(objet, profil, nuance, fy, fu):
    """« Poutre portée IPE 400 S355 » — une pièce PERSONNALISÉE s'écrit par ce que le moteur en lit : sa nuance par
    « fy 275 / fu 430 », son profil omis (« Personnalisé Personnalisé » ne dit rien)."""
    nu = ("fy " + fmt(fy) + " / fu " + fmt(fu)) if str(nuance) == PERSO else str(nuance)
    return " ".join(x for x in (objet, "" if str(profil) == PERSO else str(profil), nu) if x)


def limites_acier(piece, fy, fu, u):
    """Les trois limites d'une pièce d'acier : fy/γM0 (flexion, traction brute), fy/(√3·γM0) (cisaillement),
    fu/γM2 (section nette, bloc)."""
    g0 = coef("γM0", u.gamma_M0)
    gn = coef(*gamma_net(u))
    return [Limite(piece, "flexion, traction", SubFixe("fy/γM0", "fy/gM0", dict(fy=("fy", fy), gM0=g0), fy / u.gamma_M0,
                                                       "N/mm²", 1)),
            Limite(piece, "cisaillement", SubFixe("fy/(√3·γM0)", "fy/(sqrt(3)*gM0)", dict(fy=("fy", fy), gM0=g0),
                                                  fy / (S3 * u.gamma_M0), "N/mm²", 1)),
            Limite(piece, "section nette, bloc", SubFixe("fu/" + gn[0], "fu/gM2n", dict(fu=("fu", fu), gM2n=gn),
                                                         fu / u.gamma_M2n, "N/mm²", 1))]


def limite_boulons(R, piece, traction=False):
    """Les boulons : αv·fub/γM2 (cisaillement, par plan) et, s'ils sont tendus, 0,9·fub/γM2."""
    u = R.u
    g2 = coef("γM2", u.gamma_M2)
    kj, vj = TR.terme(R, "v")                      # (M12 à 2 mm de jeu : × 0,85, §3.6.1(5))
    out = [Limite(piece, "cisaillement, par plan", SubFixe("αv·fub/γM2" + ("·" + vj["kj"][0] if kj else ""), "av*fub/gM2" + kj,
                                                            dict(av=("αv", R.a_v), fub=("fub", R.f_ub), gM2=g2, **vj),
                                                            TR.fv(R.a_v * R.f_ub / u.gamma_M2, R.get("k_jeu", 1)), "N/mm²", 1))]
    if traction:
        out.append(Limite(piece, "traction", SubFixe("0,9·fub/γM2", "0.9*fub/gM2", dict(fub=("fub", R.f_ub), gM2=g2),
                                                     0.9 * R.f_ub / u.gamma_M2, "N/mm²", 1)))
    return out


def limite_cordons(piece, fu, bw, g, fvw):
    """La résistance des cordons d'angle (méthode simplifiée) : fvw,d = fu/(√3·βw·γM2) — ``fvw`` : celle du moteur."""
    return Limite(piece, "cordons d'angle", SubFixe("fvw,d", "fu/(sqrt(3)*bw*gM2)",
                                                    dict(fu=("fu", fu), bw=coef("βw", bw), gM2=coef("γM2", g)),
                                                    fvw, "N/mm²", 1))


# --- distances (02/01/2027, « il n'y a pas le détail de toutes les lignes de calcul » : le tableau des pinces et les vérifications
# lisent des distances que le moteur calcule — « géométrie » de chaque ``moteur.py`` — ; la note les écrit avant eux) ----------------
def pas(signe, i, n, p, fin=""):
    """« ± (n1 − 1)·p1 » : le terme d'une distance qui court sur plusieurs rangées (``i`` = 1) ou plusieurs files (2), (gabarit,
    valeurs) ; rien quand il n'y en a qu'une."""
    if n <= 1:
        return "", {}
    return f" {signe} (n{i} - 1)*p{i}{fin}", {f"n{i}": (f"n{i}", n), f"p{i}": (f"p{i}", p)}


def nombre_boulons(nom, n1, n2, n):
    """n = n1·n2, les boulons d'un groupe."""
    return Sub(nom, "n1*n2", dict(n1=("n1", n1), n2=("n2", n2)), n, "")


def e1_mini(nom, L, e1, n1, p1, res):
    """La plus petite pince verticale d'une pièce de hauteur ``L`` (symbole, valeur) : e1 en haut, ce qui reste en bas."""
    t, v = pas("-", 1, n1, p1)
    return Sub(nom, "min(e1, L - e1" + t + ")", dict(v, e1=("e1", e1), L=L), res, "mm")


def geometrie_ame(R, e1, e2b, n1, n2, p1, p2, z):
    """Les distances des boulons dans l'âme de la poutre portée : e1,b vers le dessus (ou le grugeage), he vers le grugeage du bas,
    et z, de la face d'appui au centre du groupe."""
    u = R.u
    (t1, v1), (tz, vz) = pas("-", 1, n1, p1), pas("+", 2, n2, p2, "/2")
    haut = dict(zc=("zc", u.z_C), e1=("e1", e1))
    out = [Sub("e1,b", "zc + e1" + (" - dnt" if u.d_nt else ""), dict(haut, **(dict(dnt=("dc,sup", u.d_nt)) if u.d_nt else {})),
               R.e1b_S, "mm")]
    if u.d_nb > 0:
        out.append(Sub("he", "h - dnb - zc - e1" + t1, dict(haut, h=("h", R.h_S), dnb=("dc,inf", u.d_nb), **v1), R.h_e, "mm"))
    return out + [Sub("z", "gh + e2b" + tz, dict(vz, gh=("gh", u.g_h), e2b=("e2,b", e2b)), z, "mm")]


def pince_ame(R):
    """La pince verticale que la pression diamétrale lit dans l'âme de la poutre portée, (symbole, valeur) : e1,b, ou he quand le
    grugeage du bas est plus près."""
    return ("he", R.h_e) if R.u.d_nb > 0 and R.h_e < R.e1b_S else ("e1,b", R.e1b_S)


# --- boulons ------------------------------------------------------------------------------------------------------
def boulon_le_plus_sollicite(tab):
    """« rangée 1, file 1 » : le boulon que la table du moteur charge le plus (CHOISI, pas recalculé)."""
    if not tab:
        return ""
    b = max(tab, key=lambda e: e.f)
    return "rangée " + str(b.i) + ", file " + str(b.j)


def fv_rd(R, g=None, g_sym="γM2", nom="Fv,Rd", res=None):
    """Fv,Rd = αv·fub·A/γM2 (Tableau 3.4), par plan — × 0,85 pour un M12 à 2 mm de jeu (§3.6.1(5), ``trous``)."""
    g = R.u.gamma_M2 if g is None else g
    kj, vj = TR.terme(R, "v")
    return Sub(nom, "av*fub*A/g/1000" + kj, dict(av=("αv", R.a_v), fub=("fub", R.f_ub), A=("A", R.A_cis), g=(g_sym, g), **vj),
               R.Fv_Rd if res is None else res, "kN")


def beta_lf(n1, p1, Lj, bLf, d, i=1):
    """Lj et βLf (§3.8) : la réduction n'est écrite que si le moteur l'applique ; sinon βLf = 1 est joint à la
    condition qui le donne (``acier.resistances.beta_Lf`` : une rangée, Lj ≤ 15·d, ou l'option « βLf » sur Non) —
    jamais une valeur seule sur sa ligne (NA4). ``i`` = 2 : la longueur court sur les files."""
    if n1 <= 1:
        return [Texte("Une rangée (Lj = 0) : βLf = 1")]
    lj = Sub("Lj", "(n1 - 1)*p1", dict(n1=(f"n{i}", n1), p1=(f"p{i}", p1)), Lj, "mm")
    if bLf < 1:
        return [lj, Sub("βLf", "max(0.75, 1 - (Lj - 15*d)/(200*d))", dict(Lj=("Lj", Lj), d=("d", d)), bLf, "", 3)]
    # une ligne, comme celle qu'elle remplace : Lj écrit par ses colonnes (formule, valeurs, résultat), la condition et
    # βLf — l'option « βLf » sur Non (Lj > 15·d) est aussi une réserve de la conclusion (l'alerte du moteur)
    lit = " ".join(x for x in colonnes(lj) if x)
    if Lj <= 15 * d:
        return [Texte(lit + " ≤ 15·d = " + fmt(15 * d) + " mm : βLf = 1")]
    return [Texte(lit + " > 15·d = " + fmt(15 * d) + " mm : βLf = 1 (option)")]


def moment_groupe(V, z, Mabs, MS, z_sym="z", nom="MS"):
    """MS = VEd·z + |MEd| : le moment d'excentricité du groupe (|MEd| n'est écrit que s'il existe)."""
    if Mabs > 0:
        return Sub(nom, "V*z/1000 + M", dict(V=("VEd", V), z=(z_sym, z), M=("|MEd|", Mabs)), MS, "kNm")
    return Sub(nom, "V*z/1000", dict(V=("VEd", V), z=(z_sym, z)), MS, "kNm")


def inertie_groupe(n, n1, n2, p1, p2, Ip):
    """Ip = n·[p1²·(n1² − 1) + p2²·(n2² − 1)]/12."""
    termes, vals = [], dict(n=("n", n))
    if n1 > 1:
        termes.append("p1**2*(n1**2 - 1)")
        vals.update(p1=("p1", p1), n1=("n1", n1))
    if n2 > 1:
        termes.append("p2**2*(n2**2 - 1)")
        vals.update(p2=("p2", p2), n2=("n2", n2))
    if not termes:
        return Texte("Un seul boulon : Ip = 0")
    t = termes[0] if len(termes) == 1 else "(" + " + ".join(termes) + ")"
    return Sub("Ip", "n*" + t + "/12", vals, Ip, "mm²")


def efforts_boulon(V, N, n, n1, n2, p1, p2, MS, Ip, xm, ym, Fz, Fx, F, N_sym="|NEd|"):
    """xmax, ymax, Fz, Fx et FEd du boulon le plus sollicité (répartition élastique sur Ip)."""
    out = []
    mz = Ip > 0 and MS != 0 and xm != 0
    mx_ = Ip > 0 and MS != 0 and ym != 0
    if mz:
        out.append(Sub("xmax", "(n2 - 1)*p2/2", dict(n2=("n2", n2), p2=("p2", p2)), xm, "mm"))
    if mx_:
        out.append(Sub("ymax", "(n1 - 1)*p1/2", dict(n1=("n1", n1), p1=("p1", p1)), ym, "mm"))
    vz = dict(V=("VEd", V), n=("n", n))
    vx = dict(N=(N_sym, abs(N)), n=("n", n))
    if mz:
        out.append(Sub("Fz", "V/n + MS*1000*xm/Ip", dict(vz, MS=("MS", MS), xm=("xmax", xm), Ip=("Ip", Ip)), Fz, "kN"))
    else:
        out.append(Sub("Fz", "V/n", vz, Fz, "kN"))
    if mx_ and N != 0:
        out.append(Sub("Fx", "N/n + MS*1000*ym/Ip", dict(vx, MS=("MS", MS), ym=("ymax", ym), Ip=("Ip", Ip)), Fx, "kN"))
    elif mx_:
        out.append(Sub("Fx", "MS*1000*ym/Ip", dict(MS=("MS", MS), ym=("ymax", ym), Ip=("Ip", Ip)), Fx, "kN"))
    else:
        out.append(Sub("Fx", "N/n", vx, Fx, "kN"))
    out.append(Sub("FEd", "sqrt(Fz**2 + Fx**2)", dict(Fz=("Fz", Fz), Fx=("Fx", Fx)), F, "kN"))
    return out


# --- pression diamétrale --------------------------------------------------------------------------------------------
def _mini(nom, termes, vals, res, unit=""):
    t = termes[0] if len(termes) == 1 else "min(" + ", ".join(termes) + ")"
    return Sub(nom, t, vals, res, unit)


def portance(R, K, t_sym, t, fu, e1, p1, n1, e2, p2, n2, p3=None, fu_sym="fu", e1_sym="e1", e2_sym="e2",
             p3_sym="p3"):
    """Le tableau des deux directions de la pression diamétrale de la pièce ``K`` (Tableau 3.4) : αb, k1 et Fb,Rd,
    vertical et horizontal — les termes que le moteur prend (``e1``/``e2`` à None : pas de bord libre dans cette
    direction ; ``p3`` : le « gauge » des deux files d'un groupe P), ses coefficients ``R["abv_" + K]``… ; à une seule
    rangée, le plafond de Fb,ver,Rd (``une_rangee``)."""
    u = R.u
    d0, fub = R.d_0, R.f_ub
    v = dict(d0=("d0", d0), fub=("fub", fub), fu=(fu_sym, fu))
    if e1 is not None:
        v["e1"] = (e1_sym, e1)
    if e2 is not None:
        v["e2"] = (e2_sym, e2)
    if n1 > 1:
        v.update(p1=("p1", p1))
    if n2 > 1:
        v.update(p2=("p2", p2))
    if p3 is not None:
        v["p3"] = (p3_sym, p3)
    abv = ([] if e1 is None else ["e1/(3*d0)"]) + (["p1/(3*d0) - 0.25"] if n1 > 1 else []) + ["fub/fu", "1"]
    k1v = (([] if e2 is None else ["2.8*e2/d0 - 1.7"]) + ([] if p3 is None else ["1.4*p3/d0 - 1.7"])
           + (["1.4*p2/d0 - 1.7"] if n2 > 1 else []) + ["2.5"])
    abh = (([] if e2 is None else ["e2/(3*d0)"]) + ([] if p3 is None else ["p3/(3*d0) - 0.25"])
           + (["p2/(3*d0) - 0.25"] if n2 > 1 else []) + ["fub/fu", "1"])
    k1h = ([] if e1 is None else ["2.8*e1/d0 - 1.7"]) + (["1.4*p1/d0 - 1.7"] if n1 > 1 else []) + ["2.5"]

    base = dict(fu=(fu_sym, fu), d=("d", R.d_b), t=(t_sym, t), gM2=("γM2", u.gamma_M2))
    kt, vt = TR.terme(R, "b")
    base.update(vt)

    def fb(sens, k1, ab, res):
        gabarit = UR.gabarit(R, K, "k1", "ab", kt) if sens == "ver" else "k1*ab*fu*d*t/gM2/1000" + kt
        return Sub("Fb," + sens + ",Rd", gabarit, dict(k1=("k1," + sens, k1), ab=("αb," + sens, ab), **base), res, "kN")

    return Directions(("vertical", "horizontal"), [
        ("αb", _mini("αb,ver", abv, v, R["abv_" + K]), _mini("αb,hor", abh, v, R["abh_" + K])),
        ("k1", _mini("k1,ver", k1v, v, R["k1v_" + K]), _mini("k1,hor", k1h, v, R["k1h_" + K])),
        ("Fb,Rd", fb("ver", R["k1v_" + K], R["abv_" + K], R["Fbv_" + K]),
         fb("hor", R["k1h_" + K], R["abh_" + K], R["Fbh_" + K]))])


def portance_equivalente(c, F_sym, Fz, Fx, Fbv, Fbh, ipd, div=1):
    """La résistance équivalente de l'interaction √[(Fz/Fb,ver,Rd)² + (Fx/Fb,hor,Rd)²] (MSB P5 §3.2) : le moteur
    prend Rd = FEd/η, et Fb,ver,Rd quand le boulon n'est pas chargé. Une résistance de direction nulle ou négative
    (une pince sous le minimum du Tableau 3.3 : k1 ou αb ≤ 0 — une géométrie que le moteur bloque) n'a pas de
    combinaison à écrire : une phrase la dit, avec les valeurs du moteur, au lieu d'une division par zéro."""
    if Fbv <= 0 or (ipd > 0 and Fbh <= 0):
        return Texte("Fb,ver,Rd = " + fmt(Fbv) + " kN, Fb,hor,Rd = " + fmt(Fbh) + " kN : une pince est sous le minimum "
                     "du Tableau 3.3 (k1 ou αb ≤ 0), la pression diamétrale n'est pas calculable — Fb,Rd = "
                     + fmt(c.Rd) + " kN")
    if ipd <= 0:
        return Sub("Fb,Rd", "Fbv", dict(Fbv=("Fb,ver,Rd", Fbv)), c.Rd, "kN")
    d = "/2" if div == 2 else ""
    return Sub("Fb,Rd", f"FEd/sqrt((Fz{d}/Fbv)**2 + (Fx{d}/Fbh)**2)",
               dict(FEd=(F_sym, c.Ed), Fz=("Fz", Fz), Fx=("Fx", Fx), Fbv=("Fb,ver,Rd", Fbv), Fbh=("Fb,hor,Rd", Fbh)),
               c.Rd, "kN")


# --- sections ---------------------------------------------------------------------------------------------------------
def bloc(nom, Ant, Anv, fu, fy, u, res, mult=1, gn=None):
    """Veff,2,Rd = 0,5·fu·Ant/γM2 + fy·Anv/(√3·γM0) (§3.10.2(3)), × ``mult`` pièces."""
    m = "2*" if mult == 2 else ""
    return Sub(nom, m + "(0.5*fu*Ant/gM2n + fy*Anv/(sqrt(3)*gM0))/1000",
               dict(fu=("fu", fu), Ant=("Ant", Ant), gM2n=gn or gamma_net(u), fy=("fy", fy), Anv=("Anv", Anv),
                    gM0=("γM0", u.gamma_M0)), res, "kN")


def aire_cisaillement_poutre(R, k_double):
    """Av de l'âme de la poutre portée : profil entier (EN 1993-1-1 §6.2.6(3)), section en Té (une semelle grugée) ou
    rectangle (deux semelles grugées, ``k_double`` : 0,9 pour les plats d'âme du SCI P358, 1 pour les cornières)."""
    u = R.u
    pr = dict(b=("b", R.b_S), tf=("tf", R.tf_S), tw=("tw", R.tw_S), r=("r", R.r_S), h=("h", R.h_S))
    if R.cas_g == 0:
        return [Sub("A", "2*b*tf + (h - 2*tf)*tw + (4 - pi)*r**2", pr, R.Asec_S, "mm²", 0),
                Sub("Av", "max(A - 2*b*tf + (tw + 2*r)*tf, (h - 2*tf)*tw)", dict(pr, A=("A", R.Asec_S)), R.Av_S, "mm²", 0)]
    out = [Sub("hT", "h - dnt - dnb", dict(h=("h", R.h_S), dnt=("dc,sup", u.d_nt), dnb=("dc,inf", u.d_nb)), R.h_T, "mm")]
    if R.cas_g == 1:
        out.append(Sub("AT", "b*tf + tw*(hT - tf)", dict(b=pr["b"], tf=pr["tf"], tw=pr["tw"], hT=("hT", R.h_T)), R.A_Tee,
                       "mm²", 0))
        out.append(Sub("Av", "AT - b*tf + (tw + 2*r)*tf/2", dict(AT=("AT", R.A_Tee), b=pr["b"], tf=pr["tf"], tw=pr["tw"],
                                                                r=pr["r"]), R.Av_S, "mm²", 0))
    elif k_double != 1:
        out.append(Sub("Av", "k*tw*hT", dict(k=("0,9", k_double), tw=pr["tw"], hT=("hT", R.h_T)), R.Av_S, "mm²", 0))
    else:
        out.append(Sub("Av", "tw*hT", dict(tw=pr["tw"], hT=("hT", R.h_T)), R.Av_S, "mm²", 0))
    return out


def module_te(R):
    """Le module élastique de la section à l'extrémité du grugeage : Té (une semelle grugée : hw, zb, I) ou rectangle."""
    u = R.u
    if R.cas_g == 2:
        return [Sub("hT", "h - dnt - dnb", dict(h=("h", R.h_S), dnt=("dc,sup", u.d_nt), dnb=("dc,inf", u.d_nb)), R.h_T, "mm"),
                Sub("Wel,N", "tw*hT**2/6", dict(tw=("tw", R.tw_S), hT=("hT", R.h_T)), R.W_N, "mm³", 0)]
    b, tf, tw = ("b", R.b_S), ("tf", R.tf_S), ("tw", R.tw_S)
    return [Sub("hT", "h - dnt - dnb", dict(h=("h", R.h_S), dnt=("dc,sup", u.d_nt), dnb=("dc,inf", u.d_nb)), R.h_T, "mm"),
            Sub("AT", "b*tf + tw*(hT - tf)", dict(b=b, tf=tf, tw=tw, hT=("hT", R.h_T)), R.A_Tee, "mm²", 0),
            Sub("hw", "hT - tf", dict(hT=("hT", R.h_T), tf=tf), R.hw_T, "mm"),
            Sub("zb", "(b*tf**2/2 + tw*hw*(tf + hw/2))/AT", dict(b=b, tf=tf, tw=tw, hw=("hw", R.hw_T), AT=("AT", R.A_Tee)),
                R.zb_T, "mm"),
            Sub("I", "b*tf**3/12 + b*tf*(zb - tf/2)**2 + tw*hw**3/12 + tw*hw*(tf + hw/2 - zb)**2",
                dict(b=b, tf=tf, tw=tw, hw=("hw", R.hw_T), zb=("zb", R.zb_T)), R.I_N, "mm⁴", 0),
            Sub("Wel,N", "I/max(zb, hT - zb)", dict(I=("I", R.I_N), zb=("zb", R.zb_T), hT=("hT", R.h_T)), R.W_N, "mm³", 0)]


def reduction(V, vpl_sym, vpl, rho, nom="ρ", saisie=None):
    """La réduction du moment résistant par le cisaillement (MSB P5 §4.2.4) : 1 si VEd ≤ 0,5·Vpl — joint à la
    condition qui le donne, « VEd = 125 kN ≤ 0,5·Vpl,N,Rd : ρ = 1 » (NA4) —, sinon 1 − (2·VEd/Vpl − 1)² (borné à 0).
    ``saisie`` : le VEd saisi — quand V le VAUT, il s'écrit tel que saisi (« VEd = 200,125 kN », lot DH, étape 4,
    K5.3a ; quatre chiffres significatifs écrivaient « 200,1 »)."""
    if V <= 0.5 * vpl:
        v = fmt(V, EC.decimales(V, 0, 3)) if ES.egal(V, saisie) else fmt(V)
        return [Sub("0,5·" + vpl_sym, "0.5*Vpl", dict(Vpl=(vpl_sym, vpl)), 0.5 * vpl, "kN"),
                Texte("VEd = " + v + " kN ≤ 0,5·" + vpl_sym + " : " + nom + " = " + fmt(rho))]
    return [Sub(nom, "max(0, 1 - (2*V/Vpl - 1)**2)", dict(V=("VEd", V), Vpl=(vpl_sym, vpl)), rho, "", 4)]


# le domaine de la règle de la stabilité du grugeage quand il est satisfait (``mecanique`` : nuance ≤ S355, poutre
# maintenue au déversement) : la ligne ne dirait rien que la limite (sa nuance) et les hypothèses ne disent (NA4)
DOMAINE_VALIDE = "Valide"


# --- ce que la conclusion ou les hypothèses citent sans qu'une vérification le calcule (``informations`` de chaque type : (clé, titre,
# référence, « où », lignes) ; ``note_a3_textes.informations``) ---------------------------------------------------------------------------
def gorge_pleine(R, t, fy):
    """La gorge des deux cordons aussi résistants que le plat qu'ils attachent, d'épaisseur ``t`` (symbole, valeur)
    (``mecanique.coef_pleine_resistance``, ``a_pleine_resistance_plat``)."""
    return Sub("a (pleine résistance)", "bw*gM2*fy*t/(sqrt(2)*fu*gM0)", dict(bw=("βw", R.bww), gM2=("γM2", R.u.gamma_M2), fy=("fy", fy), t=t,
                                                                            fu=("fu", R.fuw), gM0=("γM0", R.u.gamma_M0)), R.a_plein, "mm")


def moment_au_poteau(R, attache, avant=()):
    """« Attache sur le poteau » : ``avant``, puis le moment que l'attache, à la distance ``attache`` (symbole, valeur) de sa face, apporte
    au poteau (``moteur`` : e_col, M_col)."""
    face = ("hP", R.h_P) if R.aile else ("tw,P", R.tw_P)
    return [("poteau", "Attache sur le poteau", "", "", [
        *avant, Sub("ecol", "h/2 + x", dict(h=face, x=attache), R.e_col, "mm"),
        Sub("M (au poteau)", "V*e/1000", dict(V=("VEd", R.u.V_Ed), e=("ecol", R.e_col)), R.M_col, "kNm")])]


def reprise(nom, v, unit, cle):
    """Une grandeur REPRISE du chapitre ``cle`` qui la calcule : sa valeur et le numéro de ce chapitre,
    « Fb,hor,Rd (plat) = 124,2 kN (§ 4) » — une valeur n'est jamais imprimée seule, sans formule ni source (NA4)."""
    return Texte(nom + " = " + fmt(v) + (" " + unit if unit else "") + " (" + renvoi(cle) + ")")


def reprise_vrdg(vrdg, cle="vgS"):
    """Vpl,N,Rd = VRd,g : la section brute de l'âme de la poutre portée, REPRISE de son chapitre, qui la nomme
    (« VRd,g (§ 9) » : la pièce d'attache a souvent son propre VRd,g, NA4)."""
    return SubLit("Vpl,N,Rd", "VRdg", dict(VRdg=("VRd,g", vrdg)), vrdg, "kN", lit="VRd,g (" + renvoi(cle) + ")")


def effort_repris(tab, Fz, Fx, cle):
    """« où » d'une pression diamétrale : Fz et Fx du boulon le plus sollicité, REPRIS de la vérification ``cle`` des boulons."""
    b = boulon_le_plus_sollicite(tab)
    return ("boulon le plus sollicité" + (" (" + b + ")" if b else "") + " : Fz = " + F(Fz, 2) + " kN, Fx = " + F(Fx, 2)
            + " kN (" + renvoi(cle) + ")")


def effort_glissement(fed, c, cle, kser=None):
    """Fs,Ed d'un glissement : FEd du boulon le plus sollicité, REPRIS de la vérification ``cle`` ; à l'ELS, son coefficient ``kser``."""
    lit, v = "FEd (" + renvoi(cle) + ")", dict(FEd=("FEd", fed))
    if kser is None:
        return SubLit("Fs,Ed", "FEd", v, c.Ed, "kN", lit=lit)
    return SubLit("Fs,Ed", "FEd*kser", dict(v, kser=("kser", kser)), c.Ed, "kN", lit=lit + "·kser")


def reprise_beff(leff, cle="tfP"):
    """beff,t,wc = Σleff,1 : la largeur de l'âme du poteau tendue, REPRISE du tronçon en T de son aile."""
    return SubLit("beff,t,wc", "l", dict(l=("Σleff,1", leff)), leff, "mm", lit="Σleff,1 (" + renvoi(cle) + ")")


def stabilite_longueur(R, c, fyn):
    """La stabilité locale du grugeage en longueur (MSB P5 §4.2.5) : h/tw, la limite de la nuance avec sa source
    (« h/tw,lim (P358, S355) = 48 » : SCI P358 Check 6, 54,3 jusqu'à S275, 48 au-delà), c,max ; le domaine de la
    règle seulement quand il n'est pas satisfait (une nuance hors des tables, une poutre non maintenue)."""
    el = Sub("h/tw", "h/tw", dict(h=("h", R.h_S), tw=("tw", R.tw_S)), R.el_N, "", 1)
    lim = valeur("h/tw,lim (P358, " + ("S275" if fyn <= 275 else "S355") + ")", R.lim_N, "", 1)
    if R.el_N <= R.lim_N:
        cmax = Sub("c,max", "h", dict(h=("h", R.h_S)), c.Rd, "mm", 0)
        crit = Texte("h/tw ≤ h/tw,lim : c ≤ h")
    else:
        K = 160000 if fyn <= 275 else 110000
        cmax = Sub("c,max", "K*h/(h/tw)**3", dict(K=("K", K), h=("h", R.h_S), tw=("tw", R.tw_S)), c.Rd, "mm", 0)
        crit = Texte("h/tw > h/tw,lim : c ≤ K·h/(h/tw)³ avec K = " + str(K) + (" (S275 et moins)" if fyn <= 275 else " (S355)"))
    lignes = [el, lim, crit, cmax]
    if R.val_N != DOMAINE_VALIDE:
        lignes.append(Texte("Domaine : " + R.val_N))
    return lignes


def stabilite_profondeur(R, c):
    """La stabilité locale du grugeage en profondeur : dc ≤ h/2 (une semelle grugée), h/5 (deux)."""
    u = R.u
    return [Sub("dc", "max(dnt, dnb)", dict(dnt=("dc,sup", u.d_nt), dnb=("dc,inf", u.d_nb)), c.Ed, "mm"),
            Sub("dc,max", "h/2" if R.cas_g == 1 else "h/5", dict(h=("h", R.h_S)), c.Rd, "mm", 1)]
