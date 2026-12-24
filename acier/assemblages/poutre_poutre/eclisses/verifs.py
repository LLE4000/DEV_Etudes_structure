# -*- coding: utf-8 -*-
"""Les VÉRIFICATIONS du joint par éclisses, combinaison par combinaison : boulons de semelle, couvre-joints, semelles
de la poutre, boulons d'âme, éclisses d'âme, âme de la poutre. Le moteur (``moteur.compute``) pose la géométrie et
les matériaux ; ce fichier calcule les résistances, propose chaque vérification pour chaque combinaison, et ne garde
que la plus chargée — avec ses lignes « formule = valeurs = résultat ».

Chaque ligne imprimée est une SUBSTITUTION (un gabarit et ses nombres, ``formules.py``) : un test la réévalue avec
les nombres tels qu'ils sont imprimés et retrouve le résultat du moteur.

Natures : ``EC`` formule directe de l'EN 1993-1-8 ou de l'EN 1993-1-1 ; ``COMP`` règle d'un guide (SCI P398) ;
``INT`` usage du bureau ou interprétation de la méthode, nommée comme telle.
"""
import math
import re

from acier.js import INF, dv, hyp, mn
from acier.assemblages import mecanique as MEC
from acier.assemblages import materiau as MT
from acier import resistances as RS
from acier.resultats import Verification
from . import modele as MO
from . import pieces as PI
from .entrees import DEUX, EXT, INT

S3 = math.sqrt(3)
T34 = "EN 1993-1-8 Tableau 3.4"
P398 = "SCI P398 §4.3"
G_BS, G_CJ, G_SE = "Boulons de semelle", "Couvre-joints", "Semelles"
G_BA, G_EC, G_AM, G_ELS = "Boulons d'âme", "Éclisses d'âme", "Âme", "Service"
GROUPES_VERIF = (G_BS, G_CJ, G_SE, G_BA, G_EC, G_AM, G_ELS)
K_BRUT = 1.27                # cisaillement brut d'un plat fléchi : A_v = h·t/1,27 (SCI P398 étape 5 ; ECCS n°126)
LIMITE_ELS = 1.5             # usage du bureau : f_y/1,5 en service
# les couvre-joints d'une semelle à l'axe de la poutre (``modele.distance_plats``) : leur distance, et leur bras quand
# les deux semelles ont les mêmes — les gabarits des lignes imprimées
Z_PLATS = {EXT: ("h/2 + tfo + te/2", ""), INT: ("h/2 - tf - tfo - ti/2", "h - 2*tf - 2*tfo - ti"),
           DEUX: ("h/2 - tf/2 + (te - ti)/4", "h - tf - (ti - te)/2")}


def S(nom, gab, res, unit="", nd=None, **vals):
    """Une substitution imprimable (``formules.Sub``, en données simples) : ``nom = gabarit = valeurs = résultat``."""
    return dict(nom=nom, template=gab, vals={k: list(v) for k, v in vals.items()}, res=res, unit=unit, nd=nd)


class Registre:
    """Les vérifications : définies une fois, PROPOSÉES combinaison par combinaison ; la plus chargée est gardée."""

    def __init__(self):
        self.defs, self.pire, self.par_cas = [], {}, {}

    def definir(self, key, grp, label, unit, ref, nat, formula, ess=True):
        self.defs.append(dict(key=key, grp=grp, label=label, unit=unit, ref=ref, nat=nat, formula=formula, ess=ess))

    def proposer(self, key, Ed, Rd, cas, lignes, ou="", valide=True):
        """``cas`` : le RANG de la combinaison (deux combinaisons peuvent porter le même nom) ; ``lignes`` : une fonction
        sans argument qui rend les lignes de substitutions (appelée pour la seule proposition gardée) ; ``ou`` : la pièce
        concernée quand la vérification en couvre deux (« semelle inférieure »).

        ``valide`` faux : la pièce n'a PAS de résistance dans cette géométrie (section nette négative, pince négative :
        des rangées hors du plat) — la vérification est refusée, résistance nulle. Sans cela, une résistance négative
        mise au carré dans une interaction, ou divisant une contrainte, rendait un petit taux « vérifié »."""
        if not valide:
            Rd = 0.0
        eta = dv(Ed, Rd) if Rd > 0 else (INF if (Ed > 0 or not valide) else 0.0)
        if eta != eta or Rd != Rd or Ed != Ed:      # une grandeur indéterminée (épaisseur nulle…) n'est jamais « vérifiée »
            eta = INF
        if key not in self.pire or eta > self.pire[key]["eta"]:
            self.pire[key] = dict(eta=eta, Ed=Ed, Rd=Rd, cas=cas, lignes=lignes, ou=ou)
        if cas not in self.par_cas or eta > self.par_cas[cas][0]:
            self.par_cas[cas] = (eta, key)

    def conclure(self, R, noms):
        """Pose sur ``R`` les vérifications (``checks``, ``ck``), leurs substitutions (``subs``) et le rang de la combinaison
        qui gouverne chacune (``cas_de``) ; ``noms`` : les noms écrits des combinaisons, par rang."""
        for d in self.defs:
            p = self.pire.get(d["key"])
            contexte = ""
            if p is not None:
                contexte = " · ".join(x for x in ((noms[p["cas"]] if len(noms) > 1 else ""), p["ou"]) if x)
            c = Verification(key=d["key"], grp=d["grp"], label=d["label"], Ed=p["Ed"] if p else 0.0, Rd=p["Rd"] if p else 0.0,
                             unit=d["unit"], ref=d["ref"], nat=d["nat"], active=p is not None, formula=d["formula"],
                             vals=contexte, ess=bool(d["ess"]))
            if p is not None:
                c.eta = p["eta"]
                c.ok = bool(c.eta <= 1 + 1e-9)
                R.subs[c.key] = p["lignes"]()
                R.cas_de[c.key] = p["cas"]
            R.checks.append(c)
            R.ck[c.key] = c


# ====================================================================== les semelles et leurs couvre-joints
def _ligne_z(K, nom, g, gab, z):
    """La ligne d'une distance ou d'un bras des couvre-joints du groupe ``g`` (``Z_PLATS``), sans la fourrure quand il n'y
    en a pas."""
    if not K.tfo:
        gab = re.sub(r" [+-] (2\*)?tfo", "", gab)
    vals = dict(h=("h", K.h), tf=("tf", K.tf), tfo=("tfo", K.tfo), te=("tp", g.te), ti=("tp,i", g.ti))
    return S(nom, gab, z, "mm", **{k: v for k, v in vals.items() if re.search(rf"\b{k}\b", gab)})


def _lignes_plats(K, X, N, M, F):
    """Les lignes de l'effort des couvre-joints de la semelle ``X`` à l'axe du joint : leur bras z s'il est plus court que
    h − tf, leurs deux distances à l'axe si elles diffèrent (et comptent), puis F."""
    b, gs, gi = K.bras, K.grp.s, K.grp.i
    out = []
    if b.inegal and (b.court or N):
        out.append([_ligne_z(K, "zsup", gs, Z_PLATS[gs.dis][0], b.s), _ligne_z(K, "zinf", gi, Z_PLATS[gi.dis][0], b.i)])
    if b.court:
        out.append([S("z", "zs + zi", b.z, "mm", zs=("zsup", b.s), zi=("zinf", b.i)) if b.inegal
                    else _ligne_z(K, "z", gs, Z_PLATS[gs.dis][1], b.z)])
    return out + [[_lignes_effort(K, X, N, M, F, plats=True)]]


def _lignes_effort(K, X, N, M, F, V=0.0, x=0.0, nom="F", plats=False):
    """La ligne de l'effort d'une semelle (traction +) : de ses couvre-joints à l'axe du joint (``plats``, au bras z), ou de
    la semelle elle-même à la distance ``x`` (M + V·x, au bras h − tf).

    Les signes sont portés par les VALEURS, jamais par un opérateur devant une valeur signée : « −MEd » (semelle
    supérieure) vaut −M, et un effort normal de compression s'écrit « − |NEd|·… » — un moment négatif s'imprimait
    « −−30,51 × 10³ », une compression « + −70 × 0,3997 »."""
    haut, b = X == "s", K.bras
    court, inegal = plats and b.court, plats and b.inegal
    vals = dict(M=("−MEd" if haut else "MEd", -M if haut else M))
    vals.update(dict(z=("z", b.z)) if court else dict(h=("h", K.h), tf=("tf", K.tf)))
    corps = "M"
    if x > 0 and V:
        corps = "(M + V*x/1000)"
        vals.update(V=("|VEd|", abs(V)), x=("x", x))
    gab = f"{corps}*1000/" + ("z" if court else "(h - tf)")
    if N:
        gab += (" + " if N > 0 else " - ") + "N*kf"
        part = ("·zinf" if haut else "·zsup") + "/(zsup + zinf)" if inegal else "/2"
        vals.update(N=("NEd" if N > 0 else "|NEd|", abs(N)),
                    kf=("(1 − Aw/A)" + part, (1 - K.kN_w) * (MO.part_plats(X, b.s, b.i) if inegal else 0.5), 4))
    return S(nom, gab, F, "kN", 2, **vals)


def _lignes_portance(nom, r, t_sym, t, fu, e_sym, e_bout, g, e2, p2, K):
    """αb, k1 et Fb,Rd d'un boulon de semelle sur une pièce (``r`` : le résultat de ``pieces.portance_axiale``)."""
    gab_ab = "min(e/(3*d0), " + ("p1/(3*d0) - 0.25, " if g.nr > 1 else "") + "fub/fu, 1)"
    v_ab = dict(e=(e_sym, e_bout), d0=("d0", K.d0), fub=("fub", K.fub), fu=("fu", fu))
    if g.nr > 1:
        v_ab["p1"] = ("p1", g.p1)
    termes, v_k1 = ["2.8*e2/d0 - 1.7"], dict(e2=("e2", e2), d0=("d0", K.d0))
    if p2 is not None:
        termes.append("1.4*p2/d0 - 1.7")
        v_k1["p2"] = ("p2", p2)
    return [[S("αb", gab_ab, r["ab"], "", 3, **v_ab), S("k1", "min(" + ", ".join(termes) + ", 2.5)", r["k1"], "", 3, **v_k1)],
            [S(nom, (f"min(k1*ab, {PI.K_UNE_RANGEE})" if PI.une_rangee(g.nr, g.plans) else "k1*ab") + "*fu*d*t/gM2/1000", r["Fb"],
               "kN", 2, k1=("k1", r["k1"], 3), ab=("αb", r["ab"], 3), fu=("fu", fu), d=("d", K.d), t=(t_sym, t), gM2=("γM2", K.gM2))]]


def _plan_semelle(g, K, e_sym, e):
    """La longueur nette d'un plan de cisaillement d'une semelle ou de son couvre-joint, ``e`` la pince au bout : le gabarit
    et ses valeurs."""
    return "(e + (n - 1)*p1 - (n - 0.5)*d0)", dict(e=(e_sym, e), n=("n", g.nr), p1=("p1", g.p1), d0=("d0", K.d0))


def _plan_ame(w, K, e_sym, e):
    """La même, pour l'âme et ses éclisses, tirées dans le sens des colonnes."""
    return "(e + (nc - 1)*p2 - (nc - 0.5)*d0)", dict(e=(e_sym, e), nc=("nc", w.nc), p2=("p2", w.p2), d0=("d0", K.d0))


def _lignes_bloc(b, F, plan, t_sym, t, fu, fy, K, nom="Veff,Rd", suf="", effort="F", plats=1):
    """Les lignes d'un mode de rupture de bloc (``pieces._bloc``) : A_nt, A_nv — autant de plans de cisaillement ``plan`` que le
    mode en a, dans ``plats`` plats —, V_eff,Rd et, quand il n'emporte pas tous les boulons, l'effort que reprennent les
    siens. ``suf`` : le suffixe des aires, ``effort`` : le nom de l'effort de la pièce."""
    vals = {k: (t_sym if k == "t" else v[0], v[1]) for k, v in b["vals"].items()}
    longueur, du_plan = plan
    fois = ("2*" if plats == 2 else "") + (f"{b['plans']}*" if b["plans"] > 1 else "")
    Ant, Anv = ("Ant" + suf, b["Ant"], 0), ("Anv" + suf, b["Anv"], 0)
    out = [[S(Ant[0], b["gab"], b["Ant"], "mm²", 0, **vals),
            S(Anv[0], fois + longueur + "*t", b["Anv"], "mm²", 0, t=(t_sym, t), **du_plan)],
           [S(nom, ("0.5*" if b["k"] != 1 else "") + "fu*Ant/gM2/1000 + fy*Anv/(sqrt(3)*gM0)/1000", b["Veff"], "kN", 1,
              fu=("fu", fu), Ant=Ant, gM2=("γM2", K.gM2n), fy=("fy", fy), Anv=Anv, gM0=("γM0", K.gM0))]]
    if b["part"] != 1:
        out.append([S("FEd", "k*F", b["part"] * F, "kN", 2, k=("part des boulons du bloc", b["part"], 3), F=(effort, F, 2))])
    return out


def resistances_semelle(R, K, g):
    """Les résistances d'un groupe de semelle ``g`` (boulons, pressions diamétrales, couvre-joints, semelle), posées
    sur ``g`` : elles ne dépendent pas de la combinaison."""
    u = R.u
    d, d0 = K.d, K.d0

    def tendue(Npl, Nu, Nnet):
        """La résistance d'une pièce tendue et percée ; en catégorie C, sa section nette à f_y la plafonne aussi (EN
        1993-1-8 §3.4.1(1)c, EN 1993-1-1 §6.2.3(4))."""
        return mn(Npl, Nu, Nnet) if u.cat == "C" else mn(Npl, Nu)
    p2s = [g.w] + ([g.p2] if g.m == 2 else [])
    g.bLf = RS.beta_Lf(g.Lj, d, True)
    g.bp = mn(1.0, dv(9 * d, 8 * d + 3 * u.t_fo)) if u.t_fo > d / 3 else 1.0
    g.Fv_b = g.plans * K.Fv * g.bLf * g.bp                       # un boulon, tous ses plans
    g.Fs_b = dv(u.k_s * g.plans * u.mu_s * K.Fp_C, K.g3)         # glissement d'un boulon
    g.pf = PI.portance_axiale(K.tf, K.fu_P, K.fub, d, d0, g.e1b, g.p1, g.nr, [g.e2f], p2s, K.gM2, g.plans)
    g.Af, g.Afn = K.b * K.tf, (K.b - g.nf * d0) * K.tf
    g.Npl_f, g.Nu_f = dv(g.Af * K.fy_P, K.gM0) / 1000, dv(0.9 * g.Afn * K.fu_P, K.gM2n) / 1000
    g.Nnet_f = dv(g.Afn * K.fy_P, K.gM0) / 1000
    g.Nt_f = tendue(g.Npl_f, g.Nu_f, g.Nnet_f)
    g.Lv_f = g.e1b + g.Lj - (g.nr - 0.5) * d0
    g.blocs_f = PI.blocs_plat_centre(K.tf, K.b, g.ys, g.Lv_f, d0, K.fu_P, K.fy_P, K.gM2n, K.gM0, centre=False)
    g.Lv_p = g.e1 + g.Lj - (g.nr - 0.5) * d0
    g.p_max = max(g.p1 if g.nr > 1 else 0.0, g.p_j)              # entraxe le plus grand du couvre-joint, joint compris
    for c in ("e", "i"):
        if not g["a_" + c]:
            continue
        t, fy, fu = g["t" + c], g["fy_" + c], g["fu_" + c]
        if c == "e":
            A, An = g.be * t, (g.be - g.nf * d0) * t
            e2s, pp2 = [g.e2e], p2s
            blocs = PI.blocs_plat_centre(t, g.be, g.ys, g.Lv_p, d0, fu, fy, K.gM2n, K.gM0, centre=True)
        else:
            A, An = 2 * g.bi * t, 2 * (g.bi - g.m * d0) * t
            e2s, pp2 = [g.e2i_ext, g.e2i_int], ([g.p2] if g.m == 2 else [])
            blocs = PI.blocs_demi_plat(t, g.ya, g.yb, g.ys, g.Lv_p, d0, fu, fy, K.gM2n, K.gM0)
        fl = PI.flambement_plat(g.p_max, t, fy)
        Npl, Nu, Nnet = dv(A * fy, K.gM0) / 1000, dv(0.9 * An * fu, K.gM2n) / 1000, dv(An * fy, K.gM0) / 1000
        g["res_" + c] = dict(A=A, An=An, Npl=Npl, Nu=Nu, Nnet=Nnet, Nt=tendue(Npl, Nu, Nnet), fl=fl,
                             Nc=(dv(fl["chi"] * A * fy, K.gM1) / 1000 if fl["requis"] else dv(A * fy, K.gM0) / 1000),
                             pd=PI.portance_axiale(t, fu, K.fub, d, d0, g.e1, g.p1, g.nr, e2s, pp2, K.gM2, g.plans),
                             e2=min(e2s), p2=(min(pp2) if pp2 else None), blocs=blocs)
    g.p2_min = min(p2s)


def definir_semelle(V, g):
    """Les vérifications d'un groupe de semelle (clés suffixées par ``g.cle``)."""
    c, qui = g.cle, g.qui
    de = f" – semelle {qui}" if qui else ""
    # une seule rangée et un seul plan de cisaillement : la pression diamétrale plafonnée (EN 1993-1-8 §3.6.1(10))
    une = PI.une_rangee(g.nr, g.plans)
    ref_pd, k_pd = T34 + (" ; §3.6.1(10)" if une else ""), "min(k1·αb ; 1,5)" if une else "k1·αb"
    suite_pd = " ; " + PI.MOT_UNE_RANGEE if une else ""
    V.definir("bv_" + c, G_BS, "Cisaillement des boulons" + de, "kN", T34 + " ; §3.8 ; §3.6.1(12)", "EC",
              "Fv,Ed = |F|/n ≤ np·αv·fub·A/γM2·βLf·βp — F : effort des couvre-joints ; np plans de cisaillement ; βLf : "
              "assemblage long (Lj\u00a0>\u00a015d) ; βp : fourrure (tp\u00a0>\u00a0d/3)")
    V.definir("gl_" + c, G_BS, "Glissement" + de, "kN", "EN 1993-1-8 §3.9.1", "EC",
              "Fs,Rd = ks·n·μ·Fp,C/γM3 ; Fp,C = 0,7·fub·As ; catégorie B : efforts de service")
    V.definir("pdf_" + c, G_BS, "Pression diamétrale – semelle" + (" " + qui if qui else ""), "kN", ref_pd, "EC",
              f"Fb,Rd = {k_pd}·fu·d·tf/γM2 ; αb et k1 les plus faibles du groupe (extrémité, rive){suite_pd}")
    for p, nom in (("e", "couvre-joint extérieur"), ("i", "demi-plats intérieurs")):
        V.definir(f"pd{p}_" + c, G_BS, f"Pression diamétrale – {nom}" + de, "kN", ref_pd, "EC",
                  f"Fb,Rd = {k_pd}·fu·d·tp/γM2" + (suite_pd or " ; deux plans : la moitié de l'effort du boulon par plan"))
        Nom = nom[:1].upper() + nom[1:]
        V.definir(f"ct{p}_" + c, G_CJ, f"{Nom} – traction" + de, "kN", "EN 1993-1-1 §6.2.3", "EC",
                  "Nt,Rd = min(A·fy/γM0 ; 0,9·Anet·fu/γM2) ; catégorie C : Anet·fy/γM0")
        V.definir(f"cc{p}_" + c, G_CJ, f"{Nom} – compression" + de, "kN",
                  "EN 1993-1-1 §6.2.4 ; flambement entre boulons : EN 1993-1-8 Tableau 3.3 note 2, EN 1993-1-1 §6.3.1.2",
                  "EC", "Nc,Rd = A·fy/γM0 ; si p/t > 9ε : Nb,Rd = χ·A·fy/γM1 avec Lcr = 0,6·p, courbe c")
        V.definir(f"cb{p}_" + c, G_CJ, f"{Nom} – rupture de bloc" + de, "kN", "EN 1993-1-8 §3.10.2", "EC",
                  "Veff,1,Rd = fu·Ant/γM2 + fy·Anv/(√3·γM0) ; bloc excentré : 0,5·fu·Ant/γM2 (Veff,2,Rd)")
    V.definir("stn_" + c, G_SE, "Semelle " + (qui + " " if qui else "") + "– traction (section nette)", "kN",
              "EN 1993-1-1 §6.2.3", "EC",
              "Nt,Rd = min(b·tf·fy/γM0 ; 0,9·(b − n·d0)·tf·fu/γM2) — Ff : effort de la semelle au droit de sa dernière rangée")
    V.definir("sbl_" + c, G_SE, "Semelle " + (qui + " " if qui else "") + "– rupture de bloc", "kN", "EN 1993-1-8 §3.10.2", "EC",
              "Veff,1,Rd = fu·Ant/γM2 + fy·Anv/(√3·γM0) — les deux rives" + (" ou les deux bandes entre les files" if g.m == 2 else "")
              + " (l'âme retient la bande centrale)")
    V.definir("els_cj_" + c, G_ELS, "Couvre-joints – contrainte de service" + de, "MPa", "usage du bureau", "INT",
              "σser = F/(kELS·A) ≤ fy/1,5 — section nette en traction, brute en compression, fy nominale", ess=False)
    V.definir("els_se_" + c, G_ELS, "Semelle " + (qui + " " if qui else "") + "– contrainte de service", "MPa",
              "usage du bureau", "INT", "σser = Ff/(kELS·Anet) ≤ fy/1,5 — section nette tendue, fy nominale", ess=False)


def semelle(V, R, K, g, X, cas, N, Vd, M):
    """Propose les vérifications du groupe ``g`` pour la semelle ``X`` (« s » ou « i ») sous une combinaison."""
    u, c = R.u, g.cle
    ou = "" if g.qui else "semelle " + dict(s="supérieure", i="inférieure")[X]
    F0 = MO.effort_plats(X, N, M, K.kN_w, K.bras.z, K.bras.s, K.bras.i)       # à l'axe : couvre-joints, boulons, bloc
    x_fin = g.x_fin if K.mx else 0.0
    Ff = MO.effort_semelle(X, N, M, K.h, K.tf, K.kN_w, Vd, x_fin)
    Fa, Fb_Ed = abs(F0), dv(abs(F0), g.nb)
    tete = lambda: _lignes_plats(K, X, N, M, F0)                            # noqa: E731
    l_fb = lambda: S("Fv,Ed", "F/n", Fb_Ed, "kN", 2, F=("|F|", Fa, 2), n=("n", g.nb))   # noqa: E731

    def l_fv():
        gab, vals = "av*fub*A/gM2/1000", dict(av=("αv", K.a_v), fub=("fub", K.fub), A=("A", K.A_cis), gM2=("γM2", K.gM2))
        if g.plans == 2:
            gab = "2*" + gab
        if g.bLf < 1:
            gab += "*bLf"
            vals["bLf"] = ("βLf", g.bLf, 3)
        if g.bp < 1:
            gab += "*bp"
            vals["bp"] = ("βp", g.bp, 3)
        return S("Fv,Rd", gab, g.Fv_b, "kN", 2, **vals)
    V.proposer("bv_" + c, Fb_Ed, g.Fv_b, cas, lambda: tete() + [[l_fb(), l_fv()]], ou)
    if u.cat != "A":
        k = K.k_els if u.cat == "B" else 1.0
        V.proposer("gl_" + c, Fb_Ed / k, g.Fs_b, cas, lambda: tete() + [
            [S("Fv,Ed" + (",ser" if u.cat == "B" else ""), "F/n" + ("/k" if u.cat == "B" else ""), Fb_Ed / k, "kN", 2,
               F=("|F|", Fa, 2), n=("n", g.nb), **(dict(k=("kELS", K.k_els)) if u.cat == "B" else {}))],
            [S("Fp,C", "0.7*fub*As/1000", K.Fp_C, "kN", 1, fub=("fub", K.fub), As=("As", K.As)),
             S("Fs,Rd", "ks*n*mu*FpC/g3", g.Fs_b, "kN", 2, ks=("ks", u.k_s), n=("n", g.plans), mu=("μ", u.mu_s),
               FpC=("Fp,C", K.Fp_C, 1), g3=("γM3,ser" if u.cat == "B" else "γM3", K.g3))]], ou)
    V.proposer("pdf_" + c, Fb_Ed, g.pf["Fb"], cas, lambda: tete() + [[l_fb()]] + _lignes_portance(
        "Fb,Rd", g.pf, "tf", K.tf, K.fu_P, "e1,b", g.e1b, g, g.e2f, g.p2_min, K), ou)
    for p in ("e", "i"):
        if not g["a_" + p]:
            continue
        r, part = g["res_" + p], g.part
        t, fy, fu = g["t" + p], g["fy_" + p], g["fu_" + p]
        Fp, Fbp = Fa * part, Fb_Ed * part
        b_sym, larg, mult = ("bp", g.be, "") if p == "e" else ("bp,i", g.bi, "2*")
        n_tr = g.nf if p == "e" else g.m
        nom_Fp = "|F|" if part == 1 else "Fp"                     # l'effort d'un jeu de plats : F, ou Fp = F/2 (dehors ET dedans)

        def l_part(Fp=Fp):
            return [] if part == 1 else [[S("Fp", "F/2", Fp, "kN", 2, F=("|F|", Fa, 2))]]

        def l_pd(r=r, t=t, fu=fu, Fbp=Fbp):
            tete_b = [[S("Fb,Ed", "F/n" + ("/2" if part != 1 else ""), Fbp, "kN", 2, F=("|F|", Fa, 2), n=("n", g.nb))]]
            return tete() + tete_b + _lignes_portance("Fb,Rd", r["pd"], "tp", t, fu, "e1", g.e1, g, r["e2"], r["p2"], K)
        V.proposer(f"pd{p}_" + c, Fbp, r["pd"]["Fb"], cas, l_pd, ou)
        if F0 > 0:
            def l_ct(r=r, t=t, fy=fy, fu=fu, larg=larg, b_sym=b_sym, mult=mult, n_tr=n_tr, l_part=l_part):
                com = dict(b=(b_sym, larg), t=("tp", t))
                out = tete() + l_part() + [
                    [S("Npl,Rd", mult + "b*t*fy/gM0/1000", r["Npl"], "kN", 1, fy=("fy", fy), gM0=("γM0", K.gM0), **com),
                     S("Nu,Rd", "0.9*" + mult + "(b - n*d0)*t*fu/gM2/1000", r["Nu"], "kN", 1, n=("n", n_tr), d0=("d0", K.d0),
                       fu=("fu", fu), gM2=("γM2", K.gM2n), **com)]]
                if u.cat == "C":
                    out.append([S("Nnet,Rd", mult + "(b - n*d0)*t*fy/gM0/1000", r["Nnet"], "kN", 1, n=("n", n_tr),
                                  d0=("d0", K.d0), fy=("fy", fy), gM0=("γM0", K.gM0), **com)])
                return out
            V.proposer(f"ct{p}_" + c, Fp, r["Nt"], cas, l_ct, ou)
            Fbl = Fp if p == "e" else Fp / 2                      # un demi-plat intérieur porte la moitié de la part : Fi
            b_, eta_b = PI.pire_bloc(r["blocs"], Fbl)
            if b_ is not None:
                V.proposer(f"cb{p}_" + c, b_["part"] * Fbl, b_["Veff"], cas,
                           lambda b_=b_, Fbl=Fbl, t=t, fu=fu, fy=fy, l_part=l_part, p=p: tete() + l_part() + (
                               [[S("Fi", "Fp/2", Fbl, "kN", 2, Fp=(nom_Fp, Fbl * 2, 2))]] if p == "i" else [])
                           + _lignes_bloc(b_, Fbl, _plan_semelle(g, K, "e1", g.e1), "tp", t, fu, fy, K,
                                          effort="Fi" if p == "i" else "F" if part == 1 else "Fp"),
                           ou + (" · " if ou else "") + b_["nom"])
        elif F0 < 0:
            def l_cc(r=r, t=t, fy=fy, larg=larg, b_sym=b_sym, mult=mult, l_part=l_part):
                fl, com = r["fl"], dict(b=(b_sym, larg), t=("tp", t), fy=("fy", fy))
                out = tete() + l_part() + [[S("p/t", "p/t", fl["p_t"], "", 2, p=("p", g.p_max), t=("tp", t)),
                                            S("9·ε", "9*sqrt(235/fy)", fl["limite"], "", 2, fy=("fy", fy))]]
                if fl["requis"]:
                    out += [[S("λ̄", "0.6*p/(t/sqrt(12))/(pi*sqrt(E/fy))", fl["lam"], "", 3, p=("p", g.p_max), t=("tp", t),
                               E=("E", PI.E_ACIER), fy=("fy", fy))], _lignes_chi(fl),
                            [S("Nb,Rd", "chi*" + mult + "b*t*fy/gM1/1000", r["Nc"], "kN", 1, chi=("χ", fl["chi"], 3),
                               gM1=("γM1", K.gM1), **com)]]
                else:
                    out += [[S("Nc,Rd", mult + "b*t*fy/gM0/1000", r["Nc"], "kN", 1, gM0=("γM0", K.gM0), **com)]]
                return out
            V.proposer(f"cc{p}_" + c, Fp, r["Nc"], cas, l_cc, ou)
        if K.els and Fa > 0:
            A_s = r["An"] if F0 > 0 else r["A"]
            fyn = g["fyn_" + p]
            sig = dv(Fp * 1000, K.k_els * A_s)
            V.proposer("els_cj_" + c, sig, fyn / LIMITE_ELS, cas, lambda Fp=Fp, A_s=A_s, sig=sig, fyn=fyn, l_part=l_part: tete() + l_part() + [
                [S("σser", "F*1000/(k*A)", sig, "MPa", 1, F=(nom_Fp, Fp, 2), k=("kELS", K.k_els),
                   A=("Anet" if F0 > 0 else "A", A_s, 0)),
                 S("σlim", "fy/1.5", fyn / LIMITE_ELS, "MPa", 1, fy=("fy,nom", fyn))]], ou, valide=A_s > 0)
    # ---- la semelle de la poutre : sa section nette au droit de la DERNIÈRE rangée, et le bloc que ses boulons arrachent
    if Ff > 0:
        def l_stn():
            com = dict(b=("b", K.b), t=("tf", K.tf))
            out = [[_lignes_effort(K, X, N, M, Ff, Vd, x_fin, nom="Ff")],
                   [S("Npl,Rd", "b*t*fy/gM0/1000", g.Npl_f, "kN", 1, fy=("fy", K.fy_P), gM0=("γM0", K.gM0), **com),
                    S("Nu,Rd", "0.9*(b - n*d0)*t*fu/gM2/1000", g.Nu_f, "kN", 1, n=("n", g.nf), d0=("d0", K.d0),
                      fu=("fu", K.fu_P), gM2=("γM2", K.gM2n), **com)]]
            if u.cat == "C":
                out.append([S("Nnet,Rd", "(b - n*d0)*t*fy/gM0/1000", g.Nnet_f, "kN", 1, n=("n", g.nf), d0=("d0", K.d0),
                              fy=("fy", K.fy_P), gM0=("γM0", K.gM0), **com)])
            return out
        V.proposer("stn_" + c, Ff, g.Nt_f, cas, l_stn, ou)
        if K.els:
            fyn = K.fyn_P
            sig = dv(Ff * 1000, K.k_els * g.Afn)
            V.proposer("els_se_" + c, sig, fyn / LIMITE_ELS, cas, lambda sig=sig, fyn=fyn: [
                [_lignes_effort(K, X, N, M, Ff, Vd, x_fin, nom="Ff")],
                [S("σser", "F*1000/(k*A)", sig, "MPa", 1, F=("Ff", Ff, 2), k=("kELS", K.k_els), A=("Anet", g.Afn, 0)),
                 S("σlim", "fy/1.5", fyn / LIMITE_ELS, "MPa", 1, fy=("fy,nom", fyn))]], ou, valide=g.Afn > 0)
    if F0 > 0:
        b_, _eta = PI.pire_bloc(g.blocs_f, F0)
        if b_ is not None:
            V.proposer("sbl_" + c, b_["part"] * F0, b_["Veff"], cas,
                       lambda b_=b_: tete() + _lignes_bloc(b_, F0, _plan_semelle(g, K, "e1,b", g.e1b), "tf", K.tf, K.fu_P, K.fy_P, K),
                       ou + (" · " if ou else "") + b_["nom"])


def moment_semelle(R, K, g, traction):
    """Le moment résistant que donne un groupe de semelle au joint en flexion simple (kN·m), sa semelle tendue ou comprimée,
    avec le nom de ce qui le limite : TOUTES les vérifications de ``semelle`` à l'ELU, leurs résistances ramenées à
    l'effort TOTAL de la semelle et au bras de chacune — z pour les boulons (leur glissement compris en catégorie C : le
    joint ne doit pas glisser à l'ELU, EN 1993-1-8 §3.4.1(1)c), les pressions diamétrales, les couvre-joints et les
    blocs ; h − tf pour la section nette de la semelle. Le glissement de la catégorie B est une limite de SERVICE : il
    n'est pas un moment résistant."""
    lim = [(g.nb * g.Fv_b, "cisaillement des boulons"), (g.nb * g.pf["Fb"], "pression diamétrale dans la semelle")]
    if R.u.cat == "C":
        lim.append((g.nb * g.Fs_b, "glissement à l'ELU"))
    for p, nom in (("e", "couvre-joint extérieur"), ("i", "demi-plats intérieurs")):
        if not g["a_" + p]:
            continue
        r = g["res_" + p]
        lim.append((g.nb * r["pd"]["Fb"] / g.part, f"pression diamétrale – {nom}"))
        if traction:
            lim.append((r["Nt"] / g.part, f"traction – {nom}"))
            for b in r["blocs"]:
                lim.append((b["Veff"] / b["part"] / g.part * (1 if p == "e" else 2), f"rupture de bloc – {nom}"))
        else:
            lim.append((r["Nc"] / g.part, f"compression – {nom}"))
    if traction:
        for b in g.blocs_f:
            lim.append((b["Veff"] / b["part"], "rupture de bloc de la semelle"))
    lim = [(F * (K.bras.z / 1000), nom) for F, nom in lim]
    if traction:
        lim.append((g.Nt_f * ((K.h - K.tf) / 1000), "section nette de la semelle"))
    return min(lim, key=lambda x: x[0])


# ====================================================================== l'âme et ses éclisses
def resistances_ame(R, K, w):
    """Les résistances du groupe d'âme ``w`` (boulons, pressions diamétrales, éclisses, âme), posées sur ``w``."""
    u, d, d0 = R.u, K.d, K.d0
    w.Lj = max((w.nr - 1) * w.p1, (w.nc - 1) * w.p2)
    w.J = sum(x * x + y * y for x in MO.positions(w.nc, w.p2) for y in w.ys)     # inertie polaire du groupe d'un côté
    w.bLf = RS.beta_Lf(w.Lj, d, True)
    w.Fv_b = 2 * K.Fv * w.bLf
    w.Fs_b = dv(u.k_s * 2 * u.mu_s * K.Fp_C, K.g3)
    w.pa = MEC.bearing(K.tw, K.fu_P, K.fub, d, d0, None, w.p1, w.nr, w.e2b, w.p2, w.nc, K.gM2)
    w.pe = MEC.bearing(w.tp, w.fu, K.fub, d, d0, w.e1, w.p1, w.nr, w.e2, w.p2, w.nc, K.gM2)
    w.sec = PI.section_nette_plat(w.tp, w.hp, w.ys, d0, 2)       # les deux éclisses, au droit d'une colonne
    w.sec_a = PI.section_nette_plat(K.tw, K.hw, w.ys, d0, 1)     # l'âme entre les semelles
    w.Vg = dv(w.sec["A"] * w.fy, K_BRUT * S3 * K.gM0) / 1000
    w.Vn = dv(w.sec["An"] * w.fu, S3 * K.gM2n) / 1000
    lh = w.e2 + (w.nc - 1) * w.p2 - (w.nc - 0.5) * d0            # longueur nette horizontale, du bout à la dernière colonne
    # rupture de bloc sous V : le plus défavorable de deux blocs publiés, sur le même plan de cisaillement vertical —
    # (1) tout le bout de l'éclisse depuis la colonne voisine du joint, bloc excentré (0,5·fu·Ant : EN 1993-1-8 (3.10),
    # aires du MSB Part 5 §3.2, comme les plats d'âme du site) ; (2) la bande au-delà de la DERNIÈRE colonne, sans le
    # 0,5 (SCI P398 étape 5)
    w.Ant_V, w.Anv_V = 2 * w.tp * lh, 2 * w.tp * (w.hp - w.e1 - (w.nr - 0.5) * d0)
    w.Ant_V2 = 2 * w.tp * (w.e2 - d0 / 2)
    w.Ant_Ve = mn(0.5 * w.Ant_V, w.Ant_V2)                       # aire tendue EFFICACE (le 0,5 du bloc excentré compris)
    w.Vb = PI.veff(w.Ant_Ve, w.Anv_V, w.fu, w.fy, K.gM2n, K.gM0, 1.0)
    # rupture de bloc sous l'effort normal : le pire de tous les contours symétriques (l'âme, elle, tient aux semelles : ses
    # rives ne se rompent pas)
    w.bloc_N = PI.pire_bloc(PI.blocs_rangees(w.tp, w.nr, w.p1, w.e1, lh, d0, w.fu, w.fy, K.gM2n, K.gM0, 2), 1.0)[0]
    w.Mc = dv(w.sec["W"] * w.fy, K.gM0) / 1e6                    # flexion élastique BRUTE des deux éclisses
    w.Npl = dv(w.sec["A"] * w.fy, K.gM0) / 1000
    # l'âme de la poutre
    w.Av_a = (K.hw - w.nr * d0) * K.tw                           # section nette « rectangulaire » : usage du bureau
    w.Vn_a = dv(w.Av_a * K.fy_P, S3 * K.gM0) / 1000
    lha = w.e2b + (w.nc - 1) * w.p2 - (w.nc - 0.5) * d0
    w.bloc_Na = PI.pire_bloc(PI.blocs_rangees(K.tw, w.nr, w.p1, None, lha, d0, K.fu_P, K.fy_P, K.gM2n, K.gM0), 1.0)[0]


def definir_ame(V):
    V.definir("bv_w", G_BA, "Cisaillement des boulons (2 plans), boulon le plus sollicité", "kN",
              T34 + " ; §3.8 ; groupe excentré : " + P398 + " étape 2", "EC + COMP",
              "Fv,Ed = √(Fz² + Fx²) ≤ 2·αv·fub·A/γM2·βLf ; Fz = |V|/n + Mg·xmax/J ; Fx = |Nw|/n + Mg·ymax/J ; "
              "Mg = |Mw| + |V|·e ; J = Σ(x² + y²)")
    V.definir("gl_w", G_BA, "Glissement (2 surfaces de frottement)", "kN", "EN 1993-1-8 §3.9.1", "EC",
              "Fs,Rd = ks·n·μ·Fp,C/γM3 ; Fp,C = 0,7·fub·As ; catégorie B : efforts de service")
    V.definir("pd_a", G_BA, "Pression diamétrale – âme de la poutre", "kN", T34 + " ; interaction : MSB Part 5 §3.2",
              "EC + COMP", "Fb,Rd = k1·αb·fu·d·tw/γM2 ; η = √[(Fz/Fb,ver)² + (Fx/Fb,hor)²]")
    V.definir("pd_e", G_BA, "Pression diamétrale – éclisses", "kN", T34 + " ; interaction : MSB Part 5 §3.2", "EC + COMP",
              "Fb,Rd = k1·αb·fu·d·tp/γM2 par éclisse ; η = √[(Fz/2/Fb,ver)² + (Fx/2/Fb,hor)²]")
    V.definir("ecg", G_EC, "Cisaillement – section brute", "kN", P398 + " étape 5 ; EN 1993-1-1 §6.2.6", "COMP",
              "VRd,g = 2·hp·tp·fy/(1,27·√3·γM0) — 1,27 : plat fléchi")
    V.definir("ecn", G_EC, "Cisaillement – section nette", "kN", P398 + " étape 5", "COMP",
              "VRd,n = 2·(hp − n·d0)·tp·fu/(√3·γM2)")
    V.definir("ecb", G_EC, "Rupture de bloc", "-",
              "EN 1993-1-8 §3.10.2 ; aires : MSB Part 5 §3.2 (bloc excentré) et " + P398 + " étape 5 (dernière colonne)",
              "EC + COMP",
              "|V|/Veff,Rd + Nw/Veff,1,Rd ≤ 1 ; Veff,Rd = min(0,5·Ant,1 ; Ant,2)·fu/γM2 + fy·Anv/(√3·γM0) : le plus défavorable "
              "du bloc excentré (tout le bout de l'éclisse) et de la bande au-delà de la dernière colonne ; Veff,1,Rd sous "
              "la traction Nw")
    V.definir("evm", G_EC, "Contraintes – section nette à la première colonne", "MPa",
              "EN 1993-1-1 §6.2.1(5) ; moment de la section : statique du joint", "EC + INT",
              "√(σ² + 3·τ²) ≤ fy/γM0 ; σ = (|Mw| + |V|·x1)/Wnet + |Nw|/Anet ; τ = |V|/Anet ; x1 : de l'axe à la première colonne")
    V.definir("efn", G_EC, "Flexion + effort normal – section brute au centre du groupe", "-", P398 + " étape 5", "COMP",
              "|Nw|/Npl,Rd + Mg/Mc,Rd ≤ 1 ; Mc,Rd = W·(1 − ρ)·fy/γM0 ; ρ = (2·V/VRd,g − 1)² si V > VRd,g/2")
    V.definir("avn", G_AM, "Cisaillement – section nette au droit des trous", "kN", "usage du bureau (côté sûr)", "INT",
              "VRd = (h − 2·tf − n·d0)·tw·fy/(√3·γM0) — l'âme seule, trous déduits")
    V.definir("avm", G_AM, "Contraintes – section nette au droit de la dernière colonne", "MPa",
              "EN 1993-1-1 §6.2.1(5) ; usage du bureau", "EC + INT",
              "√(σ² + 3·τ²) ≤ fy/γM0 ; σ = Mw(x)·(hw/2)/Iw,net + |N|/A ; τ = |V|/Av,net")
    V.definir("abl", G_AM, "Rupture de bloc sous la traction", "kN", "EN 1993-1-8 §3.10.2", "EC",
              "Veff,1,Rd = fu·Ant/γM2 + fy·Anv/(√3·γM0) — le pire bloc de l'âme entre les rangées, jusqu'à l'about")
    V.definir("els_ec", G_ELS, "Éclisses – Von Mises de service", "MPa", "usage du bureau", "INT",
              "√(σ² + 3·τ²)/kELS ≤ fy/1,5 — section nette à la première colonne, fy nominale", ess=False)
    V.definir("els_am", G_ELS, "Âme – Von Mises de service", "MPa", "usage du bureau", "INT",
              "√(σ² + 3·τ²)/kELS ≤ fy/1,5 — section nette au droit des trous, fy nominale", ess=False)


def _ligne_J(w, J):
    """J = Σx² + Σy² écrit TERME À TERME : chaque distance non nulle d'une colonne (x) ou d'une rangée (y) au centre
    du groupe, avec le nombre de boulons qui la portent — « 6 × 45² + 4 × 60² », comme la note du bureau
    (« J = Σdx² + Σdy² = 6 × 30² + 4 × 65² »). La forme littérale de la note A3 : « Σx² + Σy² » (``lit``)."""
    termes, vals = [], {}
    for axe, ds, autre in (("x", MO.positions(w.nc, w.p2), w.nr), ("y", list(w.ys), w.nc)):
        for i, a in enumerate(sorted({round(abs(v), 9) for v in ds if abs(v) > 1e-9})):
            n = autre * sum(1 for v in ds if abs(abs(v) - a) < 1e-6)
            k = axe + str(i)
            termes.append("n" + k + "*" + k + "**2")
            vals["n" + k], vals[k] = ("n", n), (axe, a)
    d = S("J", " + ".join(termes) or "0", J, "mm²", 0, **vals)
    d["lit"] = "Σx² + Σy²"
    return d


def _ligne_inertie_nette(nom, k_plats, t_sym, t, h_sym, h, ys, d0, In):
    """L'inertie nette d'un plat vertical (``pieces.section_nette_plat`` : éclisses d'âme, âme entre les semelles)
    percé d'une colonne de trous aux ordonnées ``ys`` : la section brute moins chaque trou (son Steiner d0·t·y² et son
    propre d0³·t/12) — les termes y² regroupés et écrits terme à terme (« 2 × 65² »). La forme littérale (``lit``) :
    « Σy² » — le gabarit nommerait chaque terme « n·y² », un même n pour deux nombres à côté du nombre de trous n
    (NA4) ; l'écran et la note A3 la lisent tous deux."""
    termes, vals = [], {}
    for i, a in enumerate(sorted({round(abs(v), 9) for v in ys if abs(v) > 1e-9})):
        n = sum(1 for v in ys if abs(abs(v) - a) < 1e-6)
        termes.append("n" + str(i) + "*y" + str(i) + "**2")
        vals["n" + str(i)], vals["y" + str(i)] = ("n", n), ("y", a)
    sy2 = " + ".join(termes) or "0"
    k = "2*" if k_plats == 2 else ""
    d = S(nom, k + "t*(h**3/12 - d0*(" + sy2 + ") - k*d0**3/12)", In, "mm⁴", 0, t=(t_sym, t), h=(h_sym, h),
          d0=("d0", d0), k=("n", len(ys)), **vals)
    d["lit"] = ("2·" if k_plats == 2 else "") + t_sym + "·(" + h_sym + "³/12 − d0·Σy² − n·d0³/12)"
    return d


def _lignes_inet(w, d0):
    """Inet et Wnet des deux éclisses au droit d'une colonne (``_ligne_inertie_nette``)."""
    In = w.sec["In"]
    return [_ligne_inertie_nette("Inet", 2, "tp", w.tp, "hp", w.hp, w.ys, d0, In),
            S("Wnet", "In/(hp/2)", w.sec["Wn"], "mm³", 0, In=("Inet", In, 0), hp=("hp", w.hp))]


def _lignes_chi(fl):
    """Φ et χ d'un couvre-joint comprimé (EN 1993-1-1 §6.3.1.2, courbe c : ``pieces.flambement_plat``) ; jusqu'à
    λ̄ = 0,2, χ = 1, joint à sa condition."""
    if fl["lam"] <= 0.2:
        return [S("χ (λ̄ ≤ 0,2)", "", fl["chi"], "", 3)]
    return [S("Φ", "0.5*(1 + a*(lam - 0.2) + lam**2)", fl["phi"], "", 4, a=("α", PI.ALPHA_PLAT), lam=("λ̄", fl["lam"], 3)),
            S("χ", "min(1, 1/(phi + sqrt(phi**2 - lam**2)))", fl["chi"], "", 3, phi=("Φ", fl["phi"], 4),
              lam=("λ̄", fl["lam"], 3))]


def _lignes_groupe(K, w, G, N_w, Vd, M_w, M):
    """Les lignes de l'effort du boulon d'âme le plus chargé."""
    l1 = [S("Mw", "M*kw", abs(M_w), "kNm", 3, M=("|MEd|", abs(M)), kw=("Iw/I", K.kM_w, 4)),
          S("e", "g/2 + e2b + (nc - 1)*p2/2", w.e, "mm", 1, g=("g", K.g), e2b=("e2,b", w.e2b), nc=("nc", w.nc), p2=("p2", w.p2))]
    l2 = [S("Mg", "Mw + V*e/1000", G["Mg"], "kNm", 3, Mw=("|Mw|", abs(M_w), 3), V=("|VEd|", abs(Vd)), e=("e", w.e, 1)),
          _ligne_J(w, G["J"])]
    # (un seul boulon : J = 0, aucun terme de moment — le moteur le signale par une alerte bloquante)
    vz, gz = dict(V=("|VEd|", abs(Vd)), n=("n", G["n"])), "V/n"
    vx, gx = {}, ""
    if G["J"] > 0:
        gz += " + Mg*1000*xm/J"
        vz.update(Mg=("Mg", G["Mg"], 3), xm=("xmax", G["xm"]), J=("J", G["J"], 0))
        gx = "Mg*1000*ym/J"
        vx.update(Mg=("Mg", G["Mg"], 3), ym=("ymax", G["ym"]), J=("J", G["J"], 0))
    if N_w:
        gx = "Nw/n" + (" + " + gx if gx else "")
        vx.update(Nw=("|Nw|", abs(N_w), 2), n=("n", G["n"]))
    l3 = [S("Fz", gz, G["Fz"], "kN", 2, **vz), S("Fx", gx, G["Fx"], "kN", 2, **vx)]
    l4 = [S("Fv,Ed", "sqrt(Fz**2 + Fx**2)", G["F"], "kN", 2, Fz=("Fz", G["Fz"], 2), Fx=("Fx", G["Fx"], 2))]
    out = [l1, l2, l3, l4]
    if N_w:
        out.insert(0, [S("Nw", "N*ka", abs(N_w), "kN", 2, N=("|NEd|", abs(N_w) / K.kN_w if K.kN_w else 0.0),
                         ka=("Aw/A", K.kN_w, 4))])
    return out


def _lignes_pd_ame(K, r, t_sym, t, fu, G, div):
    base = dict(fu=("fu", fu), d=("d", K.d), t=(t_sym, t), gM2=("γM2", K.gM2))
    d_ = "/2" if div == 2 else ""
    return [[S("Fb,ver,Rd", "k1v*abv*fu*d*t/gM2/1000", r["Fbv"], "kN", 2, k1v=("k1,ver", r["k1v"], 3),
               abv=("αb,ver", r["abv"], 3), **base),
             S("Fb,hor,Rd", "k1h*abh*fu*d*t/gM2/1000", r["Fbh"], "kN", 2, k1h=("k1,hor", r["k1h"], 3),
               abh=("αb,hor", r["abh"], 3), **base)],
            [S("η", f"sqrt((Fz{d_}/Fbv)**2 + (Fx{d_}/Fbh)**2)", hyp(dv(G["Fz"] / div, r["Fbv"]), dv(G["Fx"] / div, r["Fbh"])),
               "", -1, Fz=("Fz", G["Fz"], 2), Fx=("Fx", G["Fx"], 2), Fbv=("Fb,ver,Rd", r["Fbv"], 2),
               Fbh=("Fb,hor,Rd", r["Fbh"], 2))]]


def ame(V, R, K, w, cas, N, Vd, M):
    """Propose les vérifications du groupe d'âme sous une combinaison ; rend le groupe (efforts du boulon le plus chargé)."""
    u = R.u
    N_w, M_w = N * K.kN_w, M * K.kM_w
    G = MO.groupe_ame(w.nr, w.nc, w.p1, w.p2, w.e, N_w, Vd, M_w)
    Va, Na = abs(Vd), abs(N_w)
    tete = lambda: _lignes_groupe(K, w, G, N_w, Vd, M_w, M)                 # noqa: E731

    def l_fv():
        gab, vals = "2*av*fub*A/gM2/1000", dict(av=("αv", K.a_v), fub=("fub", K.fub), A=("A", K.A_cis), gM2=("γM2", K.gM2))
        if w.bLf < 1:
            gab += "*bLf"
            vals["bLf"] = ("βLf", w.bLf, 3)
        return S("Fv,Rd", gab, w.Fv_b, "kN", 2, **vals)
    V.proposer("bv_w", G["F"], w.Fv_b, cas, lambda: tete() + [[l_fv()]])
    if u.cat != "A":
        k = K.k_els if u.cat == "B" else 1.0
        V.proposer("gl_w", G["F"] / k, w.Fs_b, cas, lambda: tete() + [
            ([S("Fv,Ed,ser", "F/k", G["F"] / k, "kN", 2, F=("Fv,Ed", G["F"], 2), k=("kELS", K.k_els))] if u.cat == "B" else [])
            + [S("Fp,C", "0.7*fub*As/1000", K.Fp_C, "kN", 1, fub=("fub", K.fub), As=("As", K.As)),
               S("Fs,Rd", "ks*n*mu*FpC/g3", w.Fs_b, "kN", 2, ks=("ks", u.k_s), n=("n", 2), mu=("μ", u.mu_s),
                 FpC=("Fp,C", K.Fp_C, 1), g3=("γM3,ser" if u.cat == "B" else "γM3", K.g3))]])
    for key, r, t_sym, t, fu, div in (("pd_a", w.pa, "tw", K.tw, K.fu_P, 1), ("pd_e", w.pe, "tp", w.tp, w.fu, 2)):
        ipd = hyp(dv(G["Fz"] / div, r["Fbv"]), dv(G["Fx"] / div, r["Fbh"]))
        V.proposer(key, G["F"], dv(G["F"], ipd) if ipd > 0 else r["Fbv"] * div, cas,
                   lambda r=r, t_sym=t_sym, t=t, fu=fu, div=div: tete() + _lignes_pd_ame(K, r, t_sym, t, fu, G, div),
                   valide=r["Fbv"] > 0 and r["Fbh"] > 0)
    # ---- les deux éclisses
    com = dict(hp=("hp", w.hp), tp=("tp", w.tp))
    V.proposer("ecg", Va, w.Vg, cas, lambda: [[S("VRd,g", "2*hp*tp*fy/(1.27*sqrt(3)*gM0)/1000", w.Vg, "kN", 1,
                                                 fy=("fy", w.fy), gM0=("γM0", K.gM0), **com)]])
    V.proposer("ecn", Va, w.Vn, cas, lambda: [[S("VRd,n", "2*(hp - n*d0)*tp*fu/(sqrt(3)*gM2)/1000", w.Vn, "kN", 1, n=("n", w.nr),
                                                 d0=("d0", K.d0), fu=("fu", w.fu), gM2=("γM2", K.gM2n), **com)]])
    Nt = max(N_w, 0.0)
    bN = w.bloc_N
    eta_b = dv(Va, w.Vb) + (dv(bN["part"] * Nt, bN["Veff"]) if Nt else 0.0)

    def l_ecb():
        lh = dict(e2=("e2", w.e2), nc=("nc", w.nc), p2=("p2", w.p2), d0=("d0", K.d0), tp=("tp", w.tp))
        out = [[S("Ant,1", "2*(e2 + (nc - 1)*p2 - (nc - 0.5)*d0)*tp", w.Ant_V, "mm²", 0, **lh),
                S("Ant,2", "2*(e2 - d0/2)*tp", w.Ant_V2, "mm²", 0, e2=("e2", w.e2), d0=("d0", K.d0), tp=("tp", w.tp))],
               [S("Anv", "2*(hp - e1 - (n - 0.5)*d0)*tp", w.Anv_V, "mm²", 0, hp=("hp", w.hp), e1=("e1", w.e1), n=("n", w.nr),
                  d0=("d0", K.d0), tp=("tp", w.tp))],
               [S("Veff,Rd", "min(0.5*A1, A2)*fu/gM2/1000 + fy*Anv/(sqrt(3)*gM0)/1000", w.Vb, "kN", 1, A1=("Ant,1", w.Ant_V, 0),
                  A2=("Ant,2", w.Ant_V2, 0), fu=("fu", w.fu), gM2=("γM2", K.gM2n), fy=("fy", w.fy), Anv=("Anv", w.Anv_V, 0),
                  gM0=("γM0", K.gM0))]]
        if Nt:
            out += _lignes_bloc(bN, Nt, _plan_ame(w, K, "e2", w.e2), "tp", w.tp, w.fu, w.fy, K, "Veff,1,Rd", ",N", "Nw", 2)
            out.append([S("η", "V/Vb + N/Nb", eta_b, "", -1, V=("|VEd|", Va), Vb=("Veff,Rd", w.Vb, 1),
                          N=("Nw" if bN["part"] == 1 else "FEd", bN["part"] * Nt, 2), Nb=("Veff,1,Rd", bN["Veff"], 1))])
        else:
            out.append([S("η", "V/Vb", eta_b, "", -1, V=("|VEd|", Va), Vb=("Veff,Rd", w.Vb, 1))])
        return out
    V.proposer("ecb", eta_b, 1.0, cas, l_ecb, bN["nom"] + " sous Nw" if Nt and bN["nom"] else "",
               valide=w.Vb > 0 and (not Nt or bN["Veff"] > 0))
    M1 = abs(M_w) + Va * w.x1 / 1000
    sig = dv(M1 * 1e6, w.sec["Wn"]) + dv(Na * 1000, w.sec["An"])
    tau = dv(Va * 1000, w.sec["An"])
    vm = hyp(sig, S3 * tau)

    def l_evm():
        gs, vs = "M1*1e6/Wn", dict(M1=("M1", M1, 3), Wn=("Wnet", w.sec["Wn"], 0))
        if Na:
            gs += " + Nw*1000/An"
            vs.update(Nw=("|Nw|", Na, 2), An=("Anet", w.sec["An"], 0))
        return [[S("Mw", "M*kw", abs(M_w), "kNm", 3, M=("|MEd|", abs(M)), kw=("Iw/I", K.kM_w, 4)),
                 S("M1", "Mw + V*x1/1000", M1, "kNm", 3, Mw=("|Mw|", abs(M_w), 3), V=("|VEd|", Va), x1=("x1", w.x1, 1))],
                [S("Anet", "2*(hp - n*d0)*tp", w.sec["An"], "mm²", 0, n=("n", w.nr), d0=("d0", K.d0), **com)],
                _lignes_inet(w, K.d0),
                [S("σ", gs, sig, "MPa", 1, **vs), S("τ", "V*1000/An", tau, "MPa", 1, V=("|VEd|", Va), An=("Anet", w.sec["An"], 0))],
                [S("σVM", "sqrt(sig**2 + 3*tau**2)", vm, "MPa", 1, sig=("σ", sig, 1), tau=("τ", tau, 1)),
                 S("fy/γM0", "fy/gM0", dv(w.fy, K.gM0), "MPa", 1, fy=("fy", w.fy), gM0=("γM0", K.gM0))]]
    net_e = w.sec["An"] > 0 and w.sec["Wn"] > 0             # la section nette des éclisses existe
    V.proposer("evm", vm, dv(w.fy, K.gM0), cas, l_evm, valide=net_e)
    rho = (2 * dv(Va, w.Vg) - 1) ** 2 if Va > w.Vg / 2 else 0.0
    Mc = w.Mc * max(0.0, 1 - rho)
    eta_fn = dv(Na, w.Npl) + (dv(G["Mg"], Mc) if Mc > 0 else (INF if G["Mg"] > 0 else 0.0))

    def l_efn():
        out = [[S("W", "2*tp*hp**2/6", w.sec["W"], "mm³", 0, **com),
                S("Mc,Rd", "W*" + ("(1 - rho)*" if rho else "") + "fy/gM0/1e6", Mc, "kNm", 2, W=("W", w.sec["W"], 0),
                  fy=("fy", w.fy), gM0=("γM0", K.gM0), **(dict(rho=("ρ", rho, 3)) if rho else {}))]]
        if Na:
            out.append([S("Npl,Rd", "2*hp*tp*fy/gM0/1000", w.Npl, "kN", 1, fy=("fy", w.fy), gM0=("γM0", K.gM0), **com)])
        gab, vals = "Mg/Mc", dict(Mg=("Mg", G["Mg"], 3), Mc=("Mc,Rd", Mc, 2))
        if Na:
            gab = "Nw/Npl + " + gab
            vals.update(Nw=("|Nw|", Na, 2), Npl=("Npl,Rd", w.Npl, 1))
        return tete()[:2 if not N_w else 3] + out + [[S("η", gab, eta_fn, "", -1, **vals)]]
    V.proposer("efn", eta_fn, 1.0, cas, l_efn)
    # ---- l'âme de la poutre, au droit de la DERNIÈRE colonne (son moment : M + V·x si l'option le demande)
    V.proposer("avn", Va, w.Vn_a, cas, lambda: [[S("VRd", "(h - 2*tf - n*d0)*tw*fy/(sqrt(3)*gM0)/1000", w.Vn_a, "kN", 1,
                                                  h=("h", K.h), tf=("tf", K.tf), n=("n", w.nr), d0=("d0", K.d0), tw=("tw", K.tw),
                                                  fy=("fy", K.fy_P), gM0=("γM0", K.gM0))]])
    xf = w.x_fin if K.mx else 0.0
    Mx = abs(M) + Va * xf / 1000
    sig_a = dv(Mx * K.kM_w * 1e6 * (K.hw / 2), w.sec_a["In"]) + dv(abs(N) * 1000, K.A)
    tau_a = dv(Va * 1000, w.Av_a)
    vm_a = hyp(sig_a, S3 * tau_a)

    def l_avm():
        gm, vm_ = "M", dict(M=("|MEd|", abs(M)))
        if xf > 0 and Va:
            gm = "M + V*x/1000"
            vm_.update(V=("|VEd|", Va), x=("x", xf, 1))
        gs, vs = "Mx*kw*1e6*(hw/2)/In", dict(Mx=("M(x)", Mx, 3), kw=("Iw/I", K.kM_w, 4), hw=("hw", K.hw), In=("Iw,net", w.sec_a["In"], 0))
        if N:
            gs += " + N*1000/A"
            vs.update(N=("|NEd|", abs(N)), A=("A", K.A, 0))
        return [[S("M(x)", gm, Mx, "kNm", 3, **vm_),
                 _ligne_inertie_nette("Iw,net", 1, "tw", K.tw, "hw", K.hw, w.ys, K.d0, w.sec_a["In"])],
                [S("σ", gs, sig_a, "MPa", 1, **vs),
                 S("τ", "V*1000/((hw - n*d0)*tw)", tau_a, "MPa", 1, V=("|VEd|", Va), hw=("hw", K.hw), n=("n", w.nr),
                   d0=("d0", K.d0), tw=("tw", K.tw))],
                [S("σVM", "sqrt(sig**2 + 3*tau**2)", vm_a, "MPa", 1, sig=("σ", sig_a, 1), tau=("τ", tau_a, 1)),
                 S("fy/γM0", "fy/gM0", dv(K.fy_P, K.gM0), "MPa", 1, fy=("fy", K.fy_P), gM0=("γM0", K.gM0))]]
    net_a = w.sec_a["In"] > 0 and w.Av_a > 0                # la section nette de l'âme existe
    V.proposer("avm", vm_a, dv(K.fy_P, K.gM0), cas, l_avm, valide=net_a)
    if Nt:
        ba = w.bloc_Na
        V.proposer("abl", ba["part"] * Nt, ba["Veff"], cas, lambda: [
            [S("Nw", "N*ka", Nt, "kN", 2, N=("NEd", N), ka=("Aw/A", K.kN_w, 4))]]
            + _lignes_bloc(ba, Nt, _plan_ame(w, K, "e2,b", w.e2b), "tw", K.tw, K.fu_P, K.fy_P, K, "Veff,1,Rd", "", "Nw"), ba["nom"])
    if K.els:
        for key, v_, fyn, net in (("els_ec", vm, w.fyn, net_e), ("els_am", vm_a, K.fyn_P, net_a)):
            V.proposer(key, v_ / K.k_els, fyn / LIMITE_ELS, cas, lambda v_=v_, fyn=fyn: [
                [S("σVM,ser", "s/k", v_ / K.k_els, "MPa", 1, s=("σVM", v_, 1), k=("kELS", K.k_els)),
                 S("σlim", "fy/1.5", fyn / LIMITE_ELS, "MPa", 1, fy=("fy,nom", fyn))]], valide=net)
    return G, N_w, M_w
