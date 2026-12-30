# -*- coding: utf-8 -*-
"""TROISIÈME TOUR (30/12/2026, étape 7 de la migration) — les calculs qu'AUCUNE suite ne parcourait. La carte du calcul
(docs/site/mesures/2026-12-30_carte_du_calcul.md) a joué les 295 suites sous un outil de couverture : presque tout le
calcul tourne, mais quelques branches réelles n'étaient prises par aucun contrôle. Elles ont été relues contre leur norme,
et chacune reçoit ici un contrôle dont la valeur attendue est refaite À LA MAIN dans la docstring — jamais recopiée de ce
que le code rend. Une fonction par branche :

    /usr/bin/python3.12 tests/test_audit3_branches.py                    # tout
    /usr/bin/python3.12 tests/test_audit3_branches.py prs_ame            # ces fonctions-là
"""
import json
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.barre import ec3_classe as CL  # noqa: E402
from acier.barre import parametres as PA  # noqa: E402
from acier.barre import prs as PR  # noqa: E402
from acier.barre import raidisseurs as RA  # noqa: E402
from acier.barre import resultat as RE  # noqa: E402
from acier.barre import section as SE  # noqa: E402
from acier.garde_corps import fixation as FX  # noqa: E402
from acier.garde_corps import membres as ME  # noqa: E402
from acier.soudures import arc as AR  # noqa: E402
from acier.soudures import configurations as CF  # noqa: E402
from acier.soudures import deux_plats as DP  # noqa: E402
from grues.prix import valeurs as VA  # noqa: E402
from sol import imports as SI  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:600]}]" if info and not cond else ""))


def proche(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


# ====================================================================== Choix de profilé · PRS, âme entièrement comprimée
def prs_ame_toute_comprimee():
    """acier/barre/prs.py, ``module_efficace`` : la branche ψ ≥ 0 de l'âme (EN 1993-1-5, tableau 4.1, paroi interne,
    1 > ψ ≥ 0 : b_eff = ρ·b̄, b_e1 = 2·b_eff/(5 − ψ)) n'était prise par aucune suite — il faut que l'axe neutre sorte de
    l'âme. PRS à semelle basse massive : haute 150 × 12, âme 600 × 6, basse 500 × 100, gorge 4 (s = 4·√2 = 5,657),
    S355 (ε = 0,8136), la semelle HAUTE comprimée. Cotes depuis la face inférieure.
      A = 50 000 + 3 600 + 1 800 = 55 400 mm² ; z_G = (50 000·50 + 3 600·400 + 1 800·706)/55 400 = 94,06 mm : DANS la
      semelle basse (100) — toute la largeur c de l'âme, de 105,66 à 694,34, est comprimée.
      Semelle haute : c/t = 66,34/12 = 5,5, pleinement efficace. Âme : c = 600 − 2·5,657 = 588,69 ; c/t = 98,1 ;
      ψ = (105,66 − 94,06)/(694,34 − 94,06) = 0,0193 ; k_σ = 8,2/(1,05 + ψ) = 7,668 ;
      λ̄_p = 98,11/(28,4·0,8136·√7,668) = 1,533 ; ρ = (λ̄_p − 0,055·(3 + ψ))/λ̄_p² = 0,5815 ;
      b_eff = 342,3 mm ; b_e1 = 2·342,3/(5 − 0,0193) = 137,5 mm ; le trou : 246,3 mm, à b_e1 du bord comprimé.
      I_y = 1 257,7·10⁶ mm⁴ ; section efficace : z = 84,75 mm, I_eff = 1 075·10⁶ mm⁴ ;
      W_eff = I_eff/(712 − 84,75) = 1 714·10³ mm³ (84 % de W_el = 2 035·10³).
    La semelle BASSE comprimée : le moment ne comprime pas l'âme (elle est du côté tendu), elle reste entière, et la
    semelle (c/t = 2,4) aussi : W_eff = W_el."""
    b1, t1, hw, tw, b2, t2, a = 150.0, 12.0, 600.0, 6.0, 500.0, 100.0, 4.0
    s = PR.section_prs(b1, t1, hw, tw, b2, t2, a=a)
    eps = math.sqrt(235.0 / 355.0)
    r = CL.module_efficace(s, eps, "y", "haut")
    sv, h = a * math.sqrt(2.0), t1 + hw + t2
    pieces = [(b2 * t2, t2 / 2.0, b2 * t2 ** 3 / 12.0), (hw * tw, t2 + hw / 2.0, tw * hw ** 3 / 12.0),
              (b1 * t1, t2 + hw + t1 / 2.0, b1 * t1 ** 3 / 12.0)]
    A = sum(x[0] for x in pieces)
    zg = sum(x[0] * x[1] for x in pieces) / A
    Iy = sum(x[2] + x[0] * (x[1] - zg) ** 2 for x in pieces)
    z_bas, z_haut, c = t2 + sv, t2 + hw - sv, hw - 2.0 * sv
    psi = (z_bas - zg) / (z_haut - zg)
    k = 8.2 / (1.05 + psi)
    lp = (c / tw) / (28.4 * eps * math.sqrt(k))
    rho = (lp - 0.055 * (3.0 + psi)) / lp ** 2
    beff = rho * c
    be1 = 2.0 * beff / (5.0 - psi)
    trou = c - beff
    z_trou = z_haut - be1 - trou / 2.0
    A_t, I_t = trou * tw, tw * trou ** 3 / 12.0
    z_eff = (A * zg - A_t * z_trou) / (A - A_t)
    I_eff = Iy + A * (zg - z_eff) ** 2 - (I_t + A_t * (z_trou - z_eff) ** 2)
    W_eff = I_eff / max(h - z_eff, z_eff)
    am = r["ame"]
    chk("PRS · l'axe neutre est dans la semelle basse : toute la largeur c de l'âme est comprimée (ψ = 0,0193 ≥ 0)",
        zg < t2 and abs(zg - 94.06) < 0.01 and proche(am["psi"], psi) and abs(psi - 0.0193) < 5e-5, (zg, am["psi"], psi))
    chk("PRS · âme, tableau 4.1 (1 > ψ ≥ 0) : k_σ = 8,2/(1,05 + ψ) = 7,668 ; λ̄_p = 1,533 ; ρ = 0,5815",
        proche(am["k_sigma"], k) and abs(k - 7.668) < 1e-3 and proche(am["lambda_p"], lp) and abs(lp - 1.533) < 1e-3
        and proche(am["rho"], rho) and abs(rho - 0.5815) < 1e-4, (am["k_sigma"], k, am["lambda_p"], lp, am["rho"], rho))
    chk("PRS · b̄ = c tout entier, b_eff = ρ·c = 342,3 mm (et non ρ·b_c d'une âme à moitié tendue)",
        proche(am["b_c"], c) and proche(am["b_eff"], beff) and abs(beff - 342.3) < 0.1, (am["b_c"], c, am["b_eff"], beff))
    chk("PRS · le trou à b_e1 = 2·b_eff/(5 − ψ) = 137,5 mm du bord comprimé : I_eff = 1 075·10⁶ mm⁴, W_eff = 1 714·10³ mm³",
        r["reduit"] is True and abs(be1 - 137.5) < 0.1 and proche(r["I_eff"], I_eff, 1e-9) and abs(I_eff / 1e6 - 1075.0) < 1.0
        and proche(r["W_eff"], W_eff, 1e-9) and abs(W_eff / 1e3 - 1714.0) < 1.0, (r["I_eff"], I_eff, r["W_eff"], W_eff, be1))
    rb = CL.module_efficace(s, eps, "y", "bas")
    Wel = Iy / max(h - zg, zg)
    chk("PRS · semelle basse comprimée : le moment ne comprime pas l'âme, elle reste entière (ρ = 1) et W_eff = W_el = 2 035·10³ mm³",
        rb["ame"]["psi"] is None and rb["ame"]["rho"] == 1.0 and rb["ame"]["b_eff"] == 0.0 and proche(rb["W_eff"], Wel, 1e-9)
        and abs(Wel / 1e3 - 2035.0) < 1.0, (rb["ame"], rb["W_eff"], Wel))


# ====================================================================== Choix de profilé · raidisseur trop souple
def raidisseur_souple():
    """acier/barre/raidisseurs.py, ``ecrire`` : le verdict d'un raidisseur qui tient lieu d'appui rigide de l'âme mais n'en
    a pas l'inertie (EN 1993-1-5 § 9.3.3(3)) — la branche « non conforme » n'était écrite par aucune suite. IPE 750x134
    (h_w = 750 − 2·15,5 = 719 mm, t_w = 12 mm), panneau long : I_st,min = 0,75·h_w·t_w³ = 0,75·719·1 728 = 931 824 mm⁴ =
    93 cm⁴. Le raidisseur dimensionné la dépasse (conforme) ; le même, à qui il en faudrait le double de la sienne, est
    refusé : statut « non conforme », taux N/N_b,Rd, et l'alerte qui le dit."""
    Pm, s = PA.jeu(), SE.du_catalogue("IPE 750x134")
    p = RA.dimensionner(s, 355.0, Pm, 100e3, appui_rigide=True)
    chk("raidisseur · I_st,min = 0,75·h_w·t_w³ = 93 cm⁴ (IPE 750x134, panneau long), et le raidisseur retenu la dépasse",
        proche(p["I_min"], 0.75 * p["hw"] * s["tw"] ** 3) and round(p["I_min"] / 1e4) == 93 and p["rigide"] is True
        and p["Ist"] >= p["I_min"], (p["I_min"], p["hw"], s["tw"], p["Ist"]))
    J = RE.Journal("ame", "x")
    _v1, v2 = RA.ecrire(J, "E-A", "Appui A", s, 355.0, Pm, p)
    chk("raidisseur · rigide : aucune alerte, la phrase « I_st ≥ I_st,min »",
        not any(x["code"] == "raidisseur_souple" for x in J.alertes) and "I_st ≥ I_st,min" in json.dumps(v2, ensure_ascii=False, default=str),
        v2)
    mou = dict(p, I_min=2.0 * p["Ist"], rigide=False)
    J = RE.Journal("ame", "x")
    _v1, v2 = RA.ecrire(J, "E-A", "Appui A", s, 355.0, Pm, mou)
    chk("raidisseur · I_st < I_st,min : « non conforme », taux N/N_b,Rd, l'alerte « raidisseur_souple » nomme l'appui",
        v2["statut"] == RE.NOK and proche(v2["taux"], mou["N"] / mou["NbRd"])
        and [x["niveau"] for x in J.alertes if x["code"] == "raidisseur_souple"] == ["attention"]
        and "Appui A : le raidisseur n'a pas la rigidité d'un appui de l'âme (I_st < I_st,min)" in J.alertes[-1]["message"], (v2, J.alertes))


# ====================================================================== Garde-corps · platine, boulons au nu du montant
def platine_sans_bras():
    """acier/garde_corps/fixation.py, ``_flexion_platine`` : les ancrages au nu du montant (bras m ≤ 0) — aucune suite ne
    passait par là. Sans bras, la platine ne fléchit pas : M_p = 0, σ_p = 0, aucune épaisseur requise, et le message le
    dit. Le témoin, à la main : Z = 5 000 N, m = 20 mm, 2 ancrages, e = 30 mm, platine de 120 × 10 mm, 235 N/mm² :
    ℓ_eff = 2·min(2π·20 ; 4·20 + 1,25·30) = 2·min(125,7 ; 117,5) = 235 mm → b_eff = min(120 ; 235) = 120 mm ;
    M_p = 5 000·20 = 100 000 N·mm ; σ_p = 6·100 000/(120·10²) = 50 N/mm² ; taux = 50/235 = 0,213 ;
    t_p requis = √(6·100 000/(120·235)) = 4,61 mm."""
    lim = {"sigma": 235.0}
    for m in (0.0, -5.0):
        out = {"messages": []}
        FX._flexion_platine(out, 5000.0, m, 2, 120.0, 30.0, 10.0, lim)
        chk(f"platine · bras m = {m:g} mm : pas de flexion (M_p = 0, σ_p = 0, taux 0, aucune épaisseur requise), et c'est dit",
            out["Mp"] == 0.0 and out["sigma_p"] == 0.0 and out["taux_platine"] == 0.0 and out["taux_face"] == 0.0 and out["tp_req"] == 0.0
            and out["b_eff"] == 120.0 and out["lim_req"] == 235.0 and out["critere_platine"] == "flexion"
            and out["messages"] == ["Boulons au nu du montant : pas de flexion de la platine (bras m ≤ 0)"], out)
    out = {"messages": []}
    FX._flexion_platine(out, 5000.0, 20.0, 2, 120.0, 30.0, 10.0, lim, lambda t: {"sigma": 235.0})
    chk("platine · le témoin à bras m = 20 mm : b_eff = 120 mm, M_p = 100 000 N·mm, σ_p = 50 N/mm², taux 0,213, t_p requis 4,61 mm",
        proche(out["leff"], 235.0) and out["b_eff"] == 120.0 and proche(out["Mp"], 1e5) and proche(out["sigma_p"], 50.0)
        and proche(out["taux_platine"], 50.0 / 235.0) and abs(out["tp_req"] - 4.6127) < 1e-3 and out["messages"] == [], out)


# ====================================================================== Garde-corps · un montant, une travée
def montant_sans_inertie_et_travee_seule():
    """acier/garde_corps/membres.py. ``reactions_continue`` : une seule travée L n'est pas une poutre continue — chaque
    appui reprend L/2 (1 000 mm → 500 et 500) ; aucune travée, aucune réaction. ``console_etagee`` : une section sans
    inertie (I ≤ 0) n'a pas de flèche calculable — infinie dès qu'un effort la charge, nulle sinon ; M et V restent
    ceux de la statique (P = 1 000 N à y = 1 000 mm : M = 10⁶ N·mm, V = 1 000 N)."""
    chk("garde-corps · une travée de 1 000 mm : 500 mm à chaque appui ; aucune travée : aucune réaction",
        ME.reactions_continue([1000.0]) == [500.0, 500.0] and ME.reactions_continue([]) == [])
    r = ME.console_etagee([(1000.0, 1000.0)], [], 0.0, 1000.0, 210000.0, 0.0, 1e6)
    chk("garde-corps · console sans inertie dans le plan chargé : M = 10⁶ N·mm, V = 1 000 N, flèche infinie (jamais un nombre fini faux)",
        r["M1"] == 1e6 and r["V1"] == 1000.0 and math.isinf(r["f1"]) and r["f2"] == 0.0 and math.isinf(r["f"]), r)
    r0 = ME.console_etagee([], [], 0.0, 1000.0, 210000.0, 0.0, 0.0)
    chk("garde-corps · console sans inertie et sans effort : flèche nulle", r0["f1"] == 0.0 and r0["f2"] == 0.0 and r0["f"] == 0.0, r0)


# ====================================================================== Soudures · tourner le joint autour de Z
def joint_tourne_autour_de_z():
    """acier/soudures/configurations.py, ``_tourner`` : l'axe Z n'était pris par aucune suite (X et Y l'étaient). Règle de la
    main droite : 90° autour de Z envoie x sur y et y sur −x, z ne bouge pas ; 30° envoie (2 ; 1 ; 5) sur
    (2·cos 30° − 1·sin 30° ; 2·sin 30° + 1·cos 30° ; 5) = (1,2321 ; 1,8660 ; 5). Un axe inconnu est refusé, nommé."""
    def pres(u, v):
        return all(abs(a - b) < 1e-12 for a, b in zip(u, v))
    chk("soudures · 90° autour de Z : x → y, y → −x, z inchangé",
        pres(CF._tourner("Z", 90.0, (1.0, 0.0, 0.0)), (0.0, 1.0, 0.0)) and pres(CF._tourner("Z", 90.0, (0.0, 1.0, 0.0)), (-1.0, 0.0, 0.0))
        and pres(CF._tourner("Z", 90.0, (0.0, 0.0, 7.0)), (0.0, 0.0, 7.0)))
    chk("soudures · 30° autour de Z : (2 ; 1 ; 5) → (1,2321 ; 1,8660 ; 5)",
        pres(CF._tourner("Z", 30.0, (2.0, 1.0, 5.0)), (math.sqrt(3.0) - 0.5, 1.0 + math.sqrt(3.0) / 2.0, 5.0))
        and abs(CF._tourner("Z", 30.0, (2.0, 1.0, 5.0))[0] - 1.2321) < 1e-4)
    chk("soudures · les trois axes tournent dans le même sens (main droite) : X : y → z ; Y : z → x ; Z : x → y",
        pres(CF._tourner("X", 90.0, (0.0, 1.0, 0.0)), (0.0, 0.0, 1.0)) and pres(CF._tourner("Y", 90.0, (0.0, 0.0, 1.0)), (1.0, 0.0, 0.0)))
    try:
        CF._tourner("W", 10.0, (1.0, 0.0, 0.0))
        refus = ""
    except ValueError as e:
        refus = str(e)
    chk("soudures · un axe inconnu est refusé et nommé", refus == "inclinaison : axe « W » inconnu (X, Y ou Z)", refus)


# ====================================================================== Soudures · un cordon en arc, seul
def arc_isole_raccourci():
    """acier/soudures/arc.py, ``CordonArc.angles`` : un arc isolé, sans retours — aucune suite n'en vérifiait. EN 1993-1-8
    § 4.5.1(1) : la longueur efficace est la longueur déposée moins deux fois la gorge. Arc de rayon 100 mm, quart de tour,
    a = 5 mm : chaque bout recule de a/r = 0,05 rad ; l'arc efficace va de 0,05 à π/2 − 0,05, soit 100·(π/2 − 0,1) =
    147,08 mm = 157,08 − 2·5. Dans l'autre sens, les bouts reculent dans l'autre sens. Un arc plus court que 2·a (6 mm)
    n'a plus de longueur efficace : ses deux bouts se rejoignent au milieu."""
    c = AR.CordonArc("c", (0.0, 0.0), 100.0, 0.0, math.pi / 2.0, 5.0)
    t1, t2 = c.angles()
    chk("arc · rayon 100, quart de tour, a = 5 : l'arc efficace va de 0,05 à π/2 − 0,05 rad, soit l − 2·a = 147,08 mm",
        proche(t1, 0.05) and proche(t2, math.pi / 2.0 - 0.05) and proche(100.0 * (t2 - t1), c.l_eff) and abs(c.l_eff - 147.08) < 0.01,
        (t1, t2, c.l_eff))
    t1, t2 = AR.CordonArc("c", (0.0, 0.0), 100.0, 0.0, -math.pi / 2.0, 5.0).angles()
    chk("arc · le même, parcouru dans l'autre sens : de −0,05 à −π/2 + 0,05 rad", proche(t1, -0.05) and proche(t2, -math.pi / 2.0 + 0.05), (t1, t2))
    court = AR.CordonArc("c", (0.0, 0.0), 100.0, 0.0, 0.06, 5.0)
    t1, t2 = court.angles()
    chk("arc · 6 mm de long pour 2·a = 10 mm : plus aucune longueur efficace (les deux bouts au milieu, 0,03 rad)",
        proche(t1, 0.03) and proche(t2, 0.03) and court.l_eff == 0.0, (t1, t2, court.l_eff))
    t1, t2 = AR.CordonArc("c", (0.0, 0.0), 100.0, 0.0, math.pi / 2.0, 5.0, retours=True).angles()
    chk("arc · avec retours : l'arc entier compte", (t1, t2) == (0.0, math.pi / 2.0), (t1, t2))


# ====================================================================== Soudures · deux plats, la moitié proposée
def deux_plats_moitie():
    """acier/soudures/deux_plats.py, ``proposer_par_plat`` hors cordons libres : la proposition est la MOITIÉ de chaque
    effort saisi, pour chacun des deux plats (N = 10 → 5 ; V_y = 4 → 2 ; un effort vide → 0)."""
    p = DP.proposer_par_plat({"config": "C1", "efforts": {"N": 10.0, "Vy": 4.0, "Mz": None}})
    chk("deux plats · hors cordons libres, chaque plat reçoit la moitié de chaque effort saisi",
        [x["nom"] for x in p] == list(DP.NOMS) and all(x["efforts"] == {"N": 5.0, "Vy": 2.0, "Mz": 0.0} for x in p)
        and p[0]["efforts"] is not p[1]["efforts"], p)


# ====================================================================== Sol · un sondage qui ne donne que R_f
def sondage_rapport_de_frottement():
    """sol/imports.py, ``parse_gef`` : un fichier GEF sans colonne f_s mais avec le rapport de frottement R_f (grandeur 4,
    en %) — aucune suite n'en lisait. Par définition R_f = f_s/q_c : f_s = R_f/100·q_c. À 1 m : 1,5 % de 10 MPa = 0,15 MPa =
    150 kPa ; à 3 m : 2,5 % de 8 MPa = 200 kPa ; à 4 m : 1 % de 12 MPa = 120 kPa ; à 5 m : 0,5 % de 20 MPa = 100 kPa ; à 2 m,
    R_f = 0 : pas de frottement mesuré (aucune valeur, pas un zéro). Cinq points : le lecteur en exige autant."""
    gef = ("#GEFID= 1,1,0\n#COLUMN= 3\n#COLUMNINFO= 1, m, Sondeerlengte, 1\n#COLUMNINFO= 2, MPa, Conusweerstand, 2\n"
           "#COLUMNINFO= 3, %, Wrijvingsgetal, 4\n#COLUMNSEPARATOR= ;\n#RECORDSEPARATOR= !\n#TESTID= CPT-RF\n#EOH=\n"
           "1.000;10.000;1.500!\n2.000;4.000;0.000!\n3.000;8.000;2.500!\n4.000;12.000;1.000!\n5.000;20.000;0.500!\n")
    pts = SI.parse_gef(gef.encode(), "fichier")["points"]
    chk("sol · GEF à rapport de frottement : f_s = R_f/100·q_c — 150, 200, 120 et 100 kPa ; R_f = 0 : aucune valeur",
        [(p[0], p[1]) for p in pts] == [(1.0, 10.0), (2.0, 4.0), (3.0, 8.0), (4.0, 12.0), (5.0, 20.0)] and pts[1][2] is None
        and all(proche(pts[i][2], v) for i, v in ((0, 150.0), (2, 200.0), (3, 120.0), (4, 100.0))), pts)


# ====================================================================== Prix des grues · lire un nombre écrit par un loueur
def prix_lecture_des_nombres():
    """grues/prix/valeurs.py, ``lire_nombre`` : trois écritures n'étaient lues par aucune suite — l'anglaise (« 1,234.56 » :
    le dernier séparateur est le point décimal), plusieurs points (« 1.234.567 » : des milliers) et un seul point suivi de
    trois chiffres (« 1.234 » : des milliers, à la belge — la règle écrite du module ; un zéro devant le point, ou plus de
    trois chiffres, et c'est une décimale). Les valeurs attendues se lisent à l'œil.
    DÉFAUT TROUVÉ à cette relecture (30/12/2026) : le signe comptait dans la partie entière. « -0.500 » se lisait −500
    (« -0 » n'était pas reconnu comme un zéro) et « -123.456 » se lisait −123,456 quand « 123.456 » se lit 123 456."""
    cas = [("1,234.56", 1234.56), ("1.234,56", 1234.56), ("1.234.567", 1234567.0), ("1,234,567", 1234567.0),
           ("1.234", 1234.0), ("12.345", 12345.0), ("999.999", 999999.0), ("1,234", 1.234), ("27,5", 27.5),
           ("0.285", 0.285), ("1.5", 1.5), ("27.50", 27.5), ("1234.567", 1234.567), ("9 000 €", 9000.0)]
    faux = [(t, VA.lire_nombre(t), a) for t, a in cas if VA.lire_nombre(t) != a]
    chk("prix · les écritures d'un nombre : anglaise, belge, milliers au point, décimale à la virgule ou au point", not faux, faux)
    signes = [("-0.500", -0.5), ("+0.250", 0.25), ("-1.234", -1234.0), ("-123.456", -123456.0), ("-12,5", -12.5), ("-0,125", -0.125)]
    faux = [(t, VA.lire_nombre(t), a) for t, a in signes if VA.lire_nombre(t) != a]
    chk("prix · le signe ne change pas la lecture : « -0.500 » = −0,5 (et non −500), « -123.456 » = −123 456 comme « 123.456 »",
        not faux, faux)
    chk("prix · ce qui n'est pas un nombre n'en devient pas un",
        VA.lire_nombre("± 30") is None and VA.lire_nombre("abc") is None and VA.lire_nombre("") is None)


FONCTIONS = [prs_ame_toute_comprimee, raidisseur_souple, platine_sans_bras, montant_sans_inertie_et_travee_seule,
             joint_tourne_autour_de_z, arc_isole_raccourci, deux_plats_moitie, sondage_rapport_de_frottement,
             prix_lecture_des_nombres]


def main(argv):
    for f in FONCTIONS:
        if not argv or any(a in f.__name__ for a in argv):
            print(f"\n== {f.__name__}")
            try:
                f()
            except Exception as e:  # noqa: BLE001 — un plantage du moteur est un échec du contrôle, les autres se jouent
                chk(f"{f.__name__} : sans plantage", False, repr(e))
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    for nom, info in KO:
        print("   -", nom, "|", str(info)[:300])
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
