# -*- coding: utf-8 -*-
"""Charges sur plancher — moteur (plancher/charges : résistances,
vérification, balayage, dimensionnement, bibliothèque, pureté).

Garanties, chacune rougit si on retire ce qu'elle verrouille :
  1. COPIE TENUE des formules BA : chaque fonction de ``resistances.py``,
     appelée avec les grandeurs d'une poutre calculée par le MOTEUR des
     poutres (beton/poutre/moteur.py), rend sa valeur au bit près — jusqu'au
     27/12/2026, les expressions étaient retrouvées mot pour mot dans le
     texte de l'écran Streamlit ``modules/poutre.py``, retiré depuis — ; les
     inversions de ``resistances.py`` les retournent exactement
     (hᵤ,min(M_adm,béton) = d, As,req(M_adm,acier) = As, τ(V_adm) = τ) ;
     l'exemple du § 2.1 de l'étude (64,0 · 26,7 · 84,6) est retrouvé.
  2. Classes de béton : arrondi vers le bas de fck(t), Ecm du Tableau 3.1.
  3. Hourdis : nature Rd → M_adm = M_Rd et coefficients γG / γQ sur les
     efforts (ELU, P-2 tranché le 02/11/2026), service → valeur telle
     quelle et coefficients 1, nature inconnue → erreur ; chape : valeurs
     « avec chape » seulement si collaborante ET classe exigée atteinte
     (P-17), sinon valeurs nues et note.
  4. Effets locaux EN 1992-1-1 : §6.7 recalculé à la main (plafond 3·fcd·Ac0),
     §6.4 recalculé à la main (u1, k, v_Rd,c, plancher v_min).
  5. PIPELINE hourdis : charge seule à mi-portée → M_Q = P·L/4, V_Q = P/2,
     M_Ed = γQ·M_Q contre M_Rd ; POIDS PROPRES dans les efforts : M_Ed =
     γG·M_G + γQ·M_Q, V de même, service → coefficients 1, γG = γQ = 1
     retrouve le service ; charge sur un joint → moitié-moitié ; plateau → empreinte
     a + 2c et pression cohérente, membrure à travers la chape ; filière →
     Σ réactions = P, un élément hors filière ne reçoit rien, filière rigide
     sur trois éléments égaux → trois tiers ; parts annexe C → parts de M,
     efforts de joint, non vérifié sans paramètre et vérifié avec (P-15) ;
     tranchant 100 % sur l'élément chargé (P-3) ; fissuration en
     information (P-11).
  6. PIPELINE dalle et prédalle : charge seule → m = (P·L/4)/t_y + w·L²/8 et
     v_A = (P/2)/(t_y + 0,5·L/2) + w·L/2 ; largeur plafonnée à la prédalle et
     note P-16 à cheval sur un joint ; étais en place P-8 ; refus P-7.
  7. REFUS : engin sans charge (P-13), charge hors plancher, plateau sans f,
     prédalle sans chape ; le résultat reste un dict de statut « refus ».
  8. Balayage : la position la plus défavorable d'une charge seule est à
     mi-portée ; dimensionnement : une filière trouvée fait baisser le pire
     taux et fait monter ceux des voisins (P-14).
  9. Bibliothèque : gabarits sans charge bloquent, profilés avec Iy/Wel,
     filière = E·Iy, plateaux ; résultat JSON ; CAS GELÉS ``tests/ref_chp.json``.
 10. PURETÉ : aucun fichier du paquet n'importe streamlit.

Lancement : python3 tests/test_charges_plancher_moteur.py (depuis la racine).
"""
import json
import math
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from beton.poutre import entree as EP  # noqa: E402
from beton.poutre import moteur as PM  # noqa: E402
from plancher.charges import modele as M  # noqa: E402
from plancher.charges import resistances as RS  # noqa: E402
from plancher.charges import verification as V  # noqa: E402
from plancher.charges import bibliotheque as BIB  # noqa: E402
from plancher.charges.parametres import Parametres  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    if cond:      # (le NOM de chaque contrôle vert, comme les autres suites : le lanceur le garde au témoin, 28/11/2026)
        print("OK   " + nom)


def pres(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def verif(res, famille, objet=None):
    return [v for v in res["verifications"] if v["famille"] == famille and (objet is None or objet in v["objet"])]


# 1. copie tenue des formules BA
# (27/12/2026, migration vers le seul site, étape 3) Jusque-là, les cinq expressions étaient retrouvées MOT POUR MOT dans le
# texte de l'écran Streamlit des poutres (modules/poutre.py), d'où le plancher les avait recopiées. L'écran est retiré : la
# source vivante de ces formules est le MOTEUR des poutres (beton/poutre/moteur.py). La copie du plancher lui est tenue par
# la VALEUR, au bit près : sur trois poutres que le moteur calcule, chaque fonction du plancher, appelée avec les grandeurs
# du moteur, rend la sienne (b, h en cm ; M en kN·m ; V en kN).
POUTRES_BA = []
for b_, h_, beton_, m_inf, m_sup, v_ in ((30.0, 60.0, "C30/37", 180.0, 0.0, 120.0), (20.0, 40.0, "C25/30", 45.0, 60.0, 35.0),
                                         (40.0, 80.0, "C40/50", 650.0, 120.0, 400.0)):
    p_ = EP.nouvelle_poutre()
    p_.update(b=b_, h=h_, beton=beton_)
    p_["sections"][0].update(M_inf=m_inf, M_sup=m_sup, V=v_)
    POUTRES_BA.append(PM.verifier(p_)["sections"][0]["grandeurs"])
for frag, grandeur, copie in (
        ("fyd = fyk / γs", "fyd", lambda g: RS.fyd(g["fyk"], g["gamma_s"])),
        ("hᵤ,min = √(M·10⁶ / (α_b·b·10·μ)) / 10", "hu_min", lambda g: RS.hu_min_cm(g["M_hauteur"], g["alpha_b"], g["b"], g["mu"])),
        ("As,req = M·10⁶ / (fyd·0,9·d·10)", "As_req_inf", lambda g: RS.as_req_mm2(g["M_inf"], g["fyd"], g["d_calc_inf"])),
        ("τ = V·10³ / (0,75·b·h·100)", "tau", lambda g: RS.tau_N_mm2(g["V"], g["b"], g["h"])),
        ("τ_adm,I = 0,016·fck,cube / 1,05", "tau_1", lambda g: RS.tau_adm_I(g["fck_cube"]))):
    ecarts = [(g[grandeur], copie(g)) for g in POUTRES_BA if not g[grandeur] > 0 or copie(g) != g[grandeur]]
    chk(f"le moteur des poutres porte « {frag} » : la copie du plancher rend sa valeur au bit près (trois poutres)", not ecarts, ecarts)
# (24/12/2026, CROI-10) la copie tenue porte aussi la VALEUR du coefficient : 1,5 au moteur des poutres, et ici
chk("γs du plancher = le « coefficient acier ELS » du moteur des poutres (1,5)",
    M.GAMMA_S == 1.5 == EP.DEFAUTS_POUTRE["gamma_s"] == EP.nouvelle_poutre()["gamma_s"], (M.GAMMA_S, EP.DEFAUTS_POUTRE["gamma_s"]))
v = RS.BETON["C30/37"]
f = RS.fyd(500.0, M.GAMMA_S)
mb = RS.m_adm_beton_kNm(v["alpha_b"], v["mu_a500"], 100.0, 17.0)
ms = RS.m_adm_acier_kNm(524.0, f, 17.0)
chk("hᵤ,min(M_adm,béton) = d", pres(RS.hu_min_cm(mb, v["alpha_b"], 100.0, v["mu_a500"]), 17.0, 1e-9))
chk("As,req(M_adm,acier) = As", pres(RS.as_req_mm2(ms, f, 17.0), 524.0, 1e-9))
tau1 = RS.tau_adm_I(v["fck_cube"])
chk("τ(V_adm) = τadm,I", pres(RS.tau_N_mm2(RS.v_adm_kN(tau1, 100.0, 20.0), 100.0, 20.0), tau1, 1e-9))
# (24/12/2026, CROI-10, le contrôle SUIT : 524 × 500/1,5 × 0,9 × 170 / 10⁶ = 26,7 kN·m/m, et non les 34,9 du 1,15 copié à tort dans l'étude)
chk("exemple de l'étude : 64,0 · 26,7 · 84,6", (round(mb, 1), round(ms, 1), round(RS.v_adm_kN(tau1, 100.0, 20.0), 1)) == (64.0, 26.7, 84.6),
    str((mb, ms, RS.v_adm_kN(tau1, 100.0, 20.0))))

# 2. classes
chk("classe arrondie vers le bas", RS.classe_pour_fck(24.0) == "C20/25" and RS.classe_pour_fck(30.0) == "C30/37"
    and RS.classe_pour_fck(19.0) is None and RS.classe_pour_fck(60.0) == "C40/50")
chk("Ecm Tableau 3.1", pres(RS.Ecm(30.0), 22.0 * (38.0 / 10.0) ** 0.3 * 1e3))

# 3. hourdis : natures et chape
h = M.Hourdis(nom="H", L=6.0, n_elements=4, M_Rd=90.0, V_Rd=95.0, nature=M.RD)
r = RS.resistance_hourdis(h, 1.35, 1.5)
chk("nature Rd : M_adm = M_Rd, V_adm = V_Rd, coefficients γG = 1,35 et γQ = 1,5 sur les efforts (P-2)",
    pres(r["M_adm"], 90.0) and pres(r["V_adm"], 95.0) and r["gamma_G"] == 1.35 and r["gamma_Q"] == 1.5 and "ELU" in r["methode"])
h.nature = M.SERVICE
rs_ = RS.resistance_hourdis(h, 1.35, 1.5)
chk("nature service : tel quel, coefficients 1", pres(rs_["M_adm"], 90.0) and rs_["gamma_G"] == 1.0 and rs_["gamma_Q"] == 1.0)
h.nature = "Rk"
try:
    RS.resistance_hourdis(h, 1.35, 1.5)
    chk("nature inconnue : erreur", False)
except ValueError:
    chk("nature inconnue : erreur", True)
hc = M.Hourdis(nom="H", L=6.0, n_elements=4, M_Rd=90.0, V_Rd=95.0, M_Rd_chape=112.0, V_Rd_chape=104.0,
               chape=M.Chape(0.05, 24.0, True, 20.0))
chk("chape admise : valeurs avec chape", RS.resistance_hourdis(hc)["avec_chape"] and pres(RS.resistance_hourdis(hc)["M_adm"], 112.0))
hc.chape = M.Chape(0.05, 18.0, True, 20.0)
rc = RS.resistance_hourdis(hc)
# (lot DH, étape 4, K2.6 : la note ne cite plus « (P-17) » — la décision reste écrite dans la doc ; la phrase seule la porte)
chk("classe exigée non atteinte : valeurs nues + note (P-17)", not rc["avec_chape"] and pres(rc["M_adm"], 90.0)
    and "résistances « avec chape » non admises (" in rc["note"] and "(P-" not in rc["note"], rc["note"])
hc.chape = M.Chape(0.05, 30.0, True, None)
chk("classe exigée inconnue : refus des valeurs avec chape", not RS.resistance_hourdis(hc)["avec_chape"])
hc.chape = M.Chape(0.05, 30.0, False, 20.0)
chk("chape non collaborante : valeurs nues", not RS.resistance_hourdis(hc)["avec_chape"])
chk("chape comptée en poids (permanent)", pres(hc.g_perm(), 2.9 + 1.25) and pres(hc.g_total(), 2.9 + 1.25))
# P-17, catalogue Ergon (11/11/2026) : M et V jugés SÉPARÉMENT, épaisseur exigée par le fabricant
he = M.Hourdis(nom="SP 200-4-2X · Ergon 2018", L=7.2, n_elements=4, M_Rd=113.0, V_Rd=94.0, M_Rd_chape=141.0,
               V_Rd_chape=None, e_chape=0.05, chape=M.Chape(0.05, 30.0, True, 30.0))
re_ = RS.resistance_hourdis(he)
chk("Ergon, chape admise : M_Rd avec chape (141), V_Rd nu (94 : avec chape non publié)",
    pres(re_["M_adm"], 141.0) and pres(re_["V_adm"], 94.0) and re_["M_avec_chape"] and not re_["V_avec_chape"]
    and re_["avec_chape"], re_)
chk("Ergon : la note nomme M avec chape et V nu (P-17)", "M_Rd avec chape" in re_["note"] and "V_Rd nu" in re_["note"]
    and "la valeur nue est la plus faible" in re_["note"] and "(P-" not in re_["note"], re_["note"])
he.chape = M.Chape(0.04, 30.0, True, 30.0)
re_ = RS.resistance_hourdis(he)
chk("Ergon, chape de 40 mm < 50 mm des valeurs : valeurs nues, la note dit l'épaisseur",
    pres(re_["M_adm"], 113.0) and pres(re_["V_adm"], 94.0) and not re_["avec_chape"] and "40 mm < 50 mm" in re_["note"], re_)
he.chape = M.Chape(0.08, 30.0, True, 30.0)
chk("Ergon, chape de 80 mm ≥ 50 mm : M_Rd avec chape (la valeur pour 50 mm, prudente)",
    pres(RS.resistance_hourdis(he)["M_adm"], 141.0))
he.chape = M.Chape(0.05, 29.0, True, 30.0)
re_ = RS.resistance_hourdis(he)
chk("Ergon, chape à 29 MPa < C30/37 exigé : valeurs nues, la note dit la classe",
    pres(re_["M_adm"], 113.0) and "29 MPa < 30 MPa" in re_["note"], re_["note"])
he.chape, he.e_chape = M.Chape(0.03, 30.0, True, 30.0), None
chk("épaisseur exigée non précisée (fiche ancienne) : aucune condition d'épaisseur",
    pres(RS.resistance_hourdis(he)["M_adm"], 141.0))
hv = M.Hourdis(nom="H", L=6.0, n_elements=4, M_Rd=90.0, V_Rd=95.0, M_Rd_chape=None, V_Rd_chape=104.0,
               chape=M.Chape(0.05, 30.0, True, 20.0))
rv = RS.resistance_hourdis(hv)
chk("V seul avec chape : V_Rd avec chape (104), M_Rd nu (90)", pres(rv["V_adm"], 104.0) and pres(rv["M_adm"], 90.0)
    and rv["V_avec_chape"] and not rv["M_avec_chape"] and "M_Rd nu" in rv["note"], rv)
ha = M.Hourdis(nom="H", L=6.0, n_elements=4, M_Rd=90.0, V_Rd=95.0, chape=M.Chape(0.05, 30.0, True, 20.0))
ra = RS.resistance_hourdis(ha)
chk("chape admise sans aucune valeur avec chape : valeurs nues, la note le dit", not ra["avec_chape"]
    and pres(ra["M_adm"], 90.0) and "aucune valeur" in ra["note"], ra["note"])
hyp = [x for x in V._hypotheses(ha, Parametres()) if "couche de compression" in x]
chk("hypothèse de chape = ce que la résistance retient (valeurs nues, pas « avec chape »)",
    len(hyp) == 1 and "valeurs nues" in hyp[0] and "avec chape" not in hyp[0], hyp)
hyp = [x for x in V._hypotheses(M.Hourdis(nom="SP", L=7.2, n_elements=4, M_Rd=113.0, V_Rd=94.0, M_Rd_chape=141.0,
                                           e_chape=0.05, chape=M.Chape(0.05, 30.0, True, 30.0)), Parametres())
       if "couche de compression" in x]
chk("hypothèse de chape Ergon : « M_Rd catalogue avec chape, V_Rd nu »", len(hyp) == 1 and "M_Rd catalogue avec chape, V_Rd nu" in hyp[0], hyp)

# 4. effets locaux
pl = RS.pression_localisee_Rd(300.0, 300.0, 200.0, 30.0)
fcd = 30.0 / 1.5
chk("§6.7 : F_Rdu = Ac0·fcd·√(Ac1/Ac0)", pres(pl["F_Rdu_kN"], 300 * 300 * fcd * math.sqrt((500 * 500) / (300 * 300)) / 1e3))
pl2 = RS.pression_localisee_Rd(100.0, 100.0, 1000.0, 30.0)
chk("§6.7 : plafond 3·fcd·Ac0", pres(pl2["F_Rdu_kN"], 3 * fcd * 100 * 100 / 1e3))
po = RS.poinconnement(60.0, 150.0, 150.0, 170.0, 30.0, 524.0 / (1000 * 170.0))
u1 = 2 * (150 + 150) + 2 * math.pi * 340
k = min(1 + math.sqrt(200 / 170), 2.0)
vrdc = max(0.18 / 1.5 * k * (100 * 524.0 / (1000 * 170.0) * 30.0) ** (1 / 3), 0.035 * k ** 1.5 * math.sqrt(30.0))
chk("§6.4 : u1, k, v_Rd,c à la main", pres(po["u1_mm"], u1) and pres(po["k"], k) and pres(po["v_Rd_c"], vrdc)
    and pres(po["v_Ed"], 60e3 / (u1 * 170.0)))
po2 = RS.poinconnement(60.0, 150.0, 150.0, 170.0, 30.0, 0.0001)
chk("§6.4 : plancher v_min", pres(po2["v_Rd_c"], 0.035 * k ** 1.5 * math.sqrt(30.0)))
chk("§6.4 : u0 non vérifié si coef None", "taux_u0" not in RS.poinconnement(60.0, 150.0, 150.0, 170.0, 30.0, 0.003, coef_vrd_max=None))

# 5. pipeline hourdis
H = M.Hourdis(nom="H", L=6.0, n_elements=5, g=0.0, q_presentes=0.0, M_Rd=90.0, V_Rd=95.0, I=1.0e-3, p_loc_adm=0.7)
e = M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 20.0)          # centre de H3 (2,4–3,6)
r = V.verifier(H, [e], {})
h3 = next(x for x in r["elements"] if x["nom"] == "H3")
chk("charge seule : M_Q = P·L/4, M_Ed = γQ·M_Q contre M_Rd", pres(h3["M_Q"], 30.0) and pres(h3["M_max"], 1.5 * 30.0)
    and pres(h3["taux_M"], 1.5 * 30.0 / 90.0) and h3["M_G"] == 0.0)
chk("charge seule : V_Ed = γQ·P/2 contre V_Rd", pres(h3["V_max"], 1.5 * 10.0) and pres(h3["taux_V"], 1.5 * 10.0 / 95.0))
chk("autres éléments vides sans annexe C", all(x["M_max"] == 0.0 for x in r["elements"] if x["nom"] != "H3"))
chk("statut ok, gouverne flexion H3", r["statut"] == "ok" and r["gouverne"]["objet"] == "H3" and r["gouverne"]["famille"] == "flexion")
chk("membrure : pression = P/(a·b) contre p_loc_adm", pres(verif(r, "local")[0]["E"], 20e3 / (300 * 300)) and pres(verif(r, "local")[0]["taux"], 20e3 / 9e4 / 0.7))
ej = M.Empreinte("E", 3.0, 2.4, 0.3, 0.3, 20.0)          # sur le joint H2 | H3
rj = V.verifier(H, [ej], {})
m2 = next(x["M_Q"] for x in rj["elements"] if x["nom"] == "H2")
m3 = next(x["M_Q"] for x in rj["elements"] if x["nom"] == "H3")
chk("charge sur un joint : moitié-moitié (levier)", pres(m2, 15.0) and pres(m3, 15.0))
# plateau
plat = M.Plateau("tôle", 235.0, 20.0, 600.0, 600.0)
rp = V.verifier(H, [e], {"E": plat})
pt = rp["patches"][0]
chk("plateau : empreinte a + 2c, pression P/aire", pres(pt["a"], (300 + 2 * verif(rp, "plateau")[0]["E"]) / 1e3)
    and pres(pt["pression"], 20e3 / (pt["a"] * 1e3 * pt["b"] * 1e3)))
chk("plateau : M de l'élément inchangé (résultante)", pres(next(x["M_Q"] for x in rp["elements"] if x["nom"] == "H3"), 30.0))
# tôle de 20 mm : c plafonné par le bord (plateau entier) ; tôle de 6 mm : bande partielle, calculée sous
# la pression ELU γQ·P / aire efficace (P-2) — plus courte que sous la pression de service
e95 = M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 95.0)          # 95 kN : la bande d'une tôle de 6 mm ne couvre pas le plateau
rp6 = V.verifier(H, [e95], {"E": M.Plateau("tôle fine", 235.0, 6.0, 600.0, 600.0)})
pt6, c6 = rp6["patches"][0], verif(rp6, "plateau")[0]["E"]
p_Ed = 1.5 * 95e3 / (pt6["a"] * 1e3 * pt6["b"] * 1e3)
chk("plateau : bande plastique calculée sous la pression ELU γQ·P (P-2)",
    not verif(rp6, "plateau")[0]["complet"] and pres(c6, 6.0 * math.sqrt(235.0 / (3 * p_Ed)), 1e-3)
    and c6 < 6.0 * math.sqrt(235.0 / (3 * p_Ed / 1.5)) and "γ_Q" in verif(rp6, "plateau")[0]["methode"],
    f"c = {c6}, a_eff = {pt6['a']}")
Hc = M.Hourdis(**{**H.__dict__, "chape": M.Chape(0.05, 30.0, True, 20.0)})
rc = V.verifier(Hc, [e], {"E": plat})
ptc = rc["patches"][0]
chk("membrure à travers la chape : (a + 2t)(b + 2t)", pres(verif(rc, "local")[0]["E"], 20e3 / ((ptc["a"] * 1e3 + 100) * (ptc["b"] * 1e3 + 100))))
Hn = M.Hourdis(**{**H.__dict__, "p_loc_adm": None})
rn = V.verifier(Hn, [e], {})
chk("membrure sans donnée ni répartiteur : nok « répartiteur exigé » (P-5)", verif(rn, "local")[0]["statut"] == "nok" and rn["statut"] == "nok")
rn2 = V.verifier(Hn, [e], {"E": M.Plateau("épais", 235.0, 100.0, 600.0, 600.0)})
chk("membrure sans donnée, plateau complet : non vérifié (P-5)", verif(rn2, "local")[0]["statut"] == "non_verifie" and rn2["statut"] == "ok")
# filière
fil = M.Filiere("fil", EI=1.0e9, W_el=1.0e6, fy=235.0, longueur=3.6, x=3.0, y=3.0, refs=["E"])   # rigide, H2 H3 H4 entiers
rf = V.verifier(H, [e], {"E": fil})
ms = {x["nom"]: x["M_Q"] for x in rf["elements"]}
chk("filière rigide sur trois éléments : trois tiers", all(pres(ms[n], 10.0, 1e-4) for n in ("H2", "H3", "H4")), str(ms))
chk("filière : éléments hors filière vides", ms["H1"] == 0.0 and ms["H5"] == 0.0)
chk("filière : Σ réactions = P", pres(sum(R for _, R in verif(rf, "filiere")[0]["reactions"]), 20.0, 1e-9))
fil2 = M.Filiere("fil", EI=1.0, W_el=100.0, fy=235.0, longueur=3.6, x=3.0, y=3.0, refs=["E"])      # très souple
rf2 = V.verifier(H, [e], {"E": fil2})
chk("filière très souple : la charge reste sur H3", next(x["M_Q"] for x in rf2["elements"] if x["nom"] == "H3") > 29.0)
chk("filière : flexion vérifiée à l'ELU (γQ·M ≤ W·fy/γM0)", verif(rf, "filiere")[0]["taux"] is not None
    and pres(verif(rf, "filiere")[0]["taux"], 1.5 * verif(rf, "filiere")[0]["E_service"] / verif(rf, "filiere")[0]["R"]))
# annexe C et joints
Ha = M.Hourdis(**{**H.__dict__, "parts_annexe_C": {0: 0.5, 1: 0.25}})
ra = V.verifier(Ha, [e], {})
ma = {x["nom"]: x["M_Q"] for x in ra["elements"]}
chk("annexe C : parts de moment 0,25 · 0,5 · 0,25", pres(ma["H3"], 15.0) and pres(ma["H2"], 7.5) and pres(ma["H4"], 7.5))
va = {x["nom"]: x["V_max"] for x in ra["elements"]}
chk("tranchant : 100 % de la réaction sur l'élément chargé, rien aux voisins (P-3), V_Ed = γQ·P/2",
    pres(va["H3"], 1.5 * 10.0) and va["H2"] == 0.0 and va["H4"] == 0.0
    and "sans partage par les joints" in verif(ra, "tranchant")[0]["methode"])
js = verif(ra, "joint")
chk("joints : effort transmis = part du voisin, non vérifié sans paramètre (P-15)",
    len(js) == 2 and all(pres(j["E_service"], 5.0) and pres(j["E"], 1.5 * 5.0) and j["statut"] == "non_verifie" for j in js), str(js))
raj = V.verifier(Ha, [e], {}, Parametres(joint_adm_kN_m=5.0, joint_longueur_m=1.0))
chk("joints : vérifiés avec paramètres, taux = γQ·F/(adm·l)", all(pres(j["taux"], 1.5 * 5.0 / 5.0) for j in verif(raj, "joint")))
Hp = M.Hourdis(**{**H.__dict__, "parts_annexe_C": {0: 0.5, 1: 0.25}, "etat": M.POSES})
chk("annexe C inactive sur des hourdis posés", next(x["M_Q"] for x in V.verifier(Hp, [e], {})["elements"] if x["nom"] == "H3") == 30.0)
Hf = M.Hourdis(**{**H.__dict__, "M_cr": 25.0})
chk("fissuration : ligne d'information (P-11)", verif(V.verifier(Hf, [e], {}), "fissuration")[0]["statut"] == "info")
rr = V.verifier(M.Hourdis(**{**H.__dict__, "nature": M.SERVICE}), [e], {})
chk("nature service dans le pipeline", pres(next(x["taux_M"] for x in rr["elements"] if x["nom"] == "H3"), 30.0 / 90.0))
# charge dynamique et charges réparties présentes
Hg = M.Hourdis(**{**H.__dict__, "g": 2.0, "q_presentes": 1.0})            # b = 1,2 m : w_g = 2,4 kN/m, w_q = 1,2 kN/m
rg = V.verifier(Hg, [M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 20.0, phi=1.4)], {})
hg3 = next(x for x in rg["elements"] if x["nom"] == "H3")
M_G, M_Q = 2.4 * 36 / 8, 1.2 * 36 / 8 + 1.4 * 30.0
chk("P-2 : POIDS PROPRES dans les efforts — M_G = w_g·L²/8, M_Q = w_q·L²/8 + φ·P·L/4", pres(hg3["M_G"], M_G) and pres(hg3["M_Q"], M_Q))
chk("P-2 : M_Ed = 1,35·M_G + 1,5·M_Q (nature Rd)", pres(hg3["M_max"], 1.35 * M_G + 1.5 * M_Q))
chk("P-2 : V_Ed = 1,35·w_g·L/2 + 1,5·(w_q·L/2 + φ·P/2)", pres(hg3["V_max"], 1.35 * 2.4 * 3.0 + 1.5 * (1.2 * 3.0 + 1.4 * 10.0)))
rgs = V.verifier(M.Hourdis(**{**Hg.__dict__, "nature": M.SERVICE}), [M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 20.0, phi=1.4)], {})
chk("P-2 : nature service → M = M_G + M_Q, coefficients 1", pres(next(x["M_max"] for x in rgs["elements"] if x["nom"] == "H3"), M_G + M_Q))
rg1 = V.verifier(Hg, [M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 20.0, phi=1.4)], {}, Parametres(gamma_G=1.0, gamma_Q=1.0))
chk("P-2 : γG = γQ = 1 retrouve le moment de service", pres(next(x["M_max"] for x in rg1["elements"] if x["nom"] == "H3"), M_G + M_Q))
chk("P-2 : l'ancien ÷ 1,5 uniforme n'est plus là (taux ≠ (M_G + M_Q)/(M_Rd/1,5))",
    not pres(hg3["taux_M"], (M_G + M_Q) / (90.0 / 1.5)) and pres(hg3["taux_M"], (1.35 * M_G + 1.5 * M_Q) / 90.0))
rgf = V.verifier(M.Hourdis(**{**Hg.__dict__, "M_cr": 25.0}), [M.Empreinte("E", 3.0, 3.0, 0.3, 0.3, 20.0, phi=1.4)], {})
chk("P-11 : la fissuration compare le moment de SERVICE M_G + M_Q",
    pres(next(v for v in verif(rgf, "fissuration") if v["objet"] == "H3")["E"], M_G + M_Q))
# Le maximum de M_Ed tombe ENTRE la charge et la mi-portée : le moteur doit le trouver (défaut non
# conservatif du 02/11/2026 : seules la charge et la mi-portée étaient regardées, −1 % sur le cas A
# de la validation croisée). Le maximum est intérieur quand la pente du réparti à la charge,
# w_Ed·(L/2 − a), dépasse la pente du terme concentré à droite, γQ·φ·P·a/L : ici 5,04 > 2,8, et
# l'optimum analytique est x* = L/2 − γQ·φ·P·a/(L·w_Ed) = 2,444 m (avec P = 12 kN, il serait à la charge).
Hx = M.Hourdis(**{**H.__dict__, "g": 2.0, "q_presentes": 1.0})
rx = V.verifier(Hx, [M.Empreinte("E", 2.0, 3.0, 0.3, 0.3, 4.0, phi=1.4)], {})
hx3 = next(x for x in rx["elements"] if x["nom"] == "H3")
def _m_ed(x):
    mg = 2.4 * x * (6.0 - x) / 2
    mq = 1.2 * x * (6.0 - x) / 2 + (5.6 * x * 4.0 / 6.0 if x <= 2.0 else 5.6 * 2.0 * (6.0 - x) / 6.0)
    return 1.35 * mg + 1.5 * mq
m_fin = max(_m_ed(k / 2000 * 6.0) for k in range(2001))
x_star = 3.0 - 1.5 * 5.6 * 2.0 / (6.0 * (1.35 * 2.4 + 1.5 * 1.2))
chk("M_Ed maximal cherché entre la charge et la mi-portée : ≥ grille fine − 0,05 %, > valeur à la charge et à mi-portée",
    hx3["M_max"] >= m_fin * (1 - 5e-4) and hx3["M_max"] > _m_ed(2.0) and hx3["M_max"] > _m_ed(3.0)
    and 2.0 < hx3["x_M"] < 3.0 and abs(hx3["x_M"] - x_star) <= 0.05 + 1e-9,
    f"{hx3['M_max']:.3f} vs fin {m_fin:.3f}, à 2 m {_m_ed(2.0):.3f}, à 3 m {_m_ed(3.0):.3f}, x_M {hx3['x_M']:.2f} (x* {x_star:.3f})")
# (lot DH, 16/12/2026) le maximum est EXACT : x* = 2,444… m tombe ENTRE deux points de l'ancienne grille au pas L/60
# (2,4 et 2,5 m) ; M_Ed y vaut sa forme fermée, au zéro de l'effort tranchant de la combinaison (pas de celui que la part
# P-3 du tranchant ferait) — la grille rendait 0,002 % de moins
chk("hourdis : M_Ed = sa forme fermée au zéro de V (x* = 2,444 m, entre 2,4 et 2,5 m de l'ancienne grille L/60), à 1e-12",
    abs(hx3["M_max"] - _m_ed(x_star)) <= 1e-12 * _m_ed(x_star) and abs(hx3["x_M"] - x_star) <= 1e-12
    and _m_ed(x_star) > max(_m_ed(2.4), _m_ed(2.5)),
    f"{hx3['M_max']!r} en {hx3['x_M']!r} ; forme fermée {_m_ed(x_star)!r} en {x_star!r}")
# (lot DH, 16/12/2026) la fissuration (P-11) compare le moment de SERVICE à SON maximum : sur le même hourdis, le zéro de
# l'effort tranchant de service (coefficients 1) est en x_s = 3 − (5,6·2/6)/3,6 = 2,4815 m, pas au maximum de calcul
# (2,444 m) — le moment de service y est plus fort ; avant, M_G + M_Q était lu en x_M
def _m_ser(x):
    return 3.6 * x * (6.0 - x) / 2 + (5.6 * x * 4.0 / 6.0 if x <= 2.0 else 5.6 * 2.0 * (6.0 - x) / 6.0)
x_s = 3.0 - (5.6 * 2.0 / 6.0) / 3.6
rxf = V.verifier(M.Hourdis(**{**Hx.__dict__, "M_cr": 25.0}), [M.Empreinte("E", 2.0, 3.0, 0.3, 0.3, 4.0, phi=1.4)], {})
fx3 = next(v for v in verif(rxf, "fissuration") if v["objet"] == "H3")
ex3 = next(x for x in rxf["elements"] if x["nom"] == "H3")
chk("P-11 : la fissuration compare le maximum du moment de SERVICE, à son zéro de V (x_s = 2,4815 m), à 1e-12 — plus fort "
    "que le moment de service au droit du maximum de calcul (x* = 2,444 m)",
    abs(fx3["E"] - _m_ser(x_s)) <= 1e-12 * _m_ser(x_s) and abs(ex3["x_ser"] - x_s) <= 1e-12 and _m_ser(x_s) > _m_ser(x_star)
    and abs(ex3["M_G_ser"] + ex3["M_Q_ser"] - fx3["E"]) <= 1e-12 * fx3["E"],
    (fx3["E"], _m_ser(x_s), ex3["x_ser"], x_s))
chk("hypothèses : γG, γQ, poids propres et tranchant P-3 écrits en toutes lettres",
    # (lot DH, K4.2 : composés à la virgule par le moteur — « γG = 1.35 » ne se rattrape plus après coup ; étape 5, S3
    #  point 5 : le symbole nommé avec son indice, « γ_G », que l'écran et la note composent)
    any("γ_G = 1,35" in t and "γ_Q = 1,5" in t for t in rg["hypotheses"]) and any("sans partage par les joints" in t for t in rg["hypotheses"])
    and any("poids propres" in t for t in rg["hypotheses"]))

# 6. pipeline dalle et prédalle
D = M.DalleBA(nom="D", L=6.0, largeur=6.0, h=0.20, d=0.17, beton="C30/37", As_inf=524.0)
rd = V.verifier(D, [M.Empreinte("E", 3.0, 3.0, 0.15, 0.15, 40.0)], {})
ty = 0.15 + 0.2
w = 25 * 0.2
chk("dalle : m = (P·L/4)/t_y + w·L²/8", pres(verif(rd, "flexion")[0]["E"], 60.0 / ty + w * 36 / 8))
chk("dalle : v_A = (P/2)/(t_y + 0,5·L/2) + w·L/2", pres(verif(rd, "tranchant")[0]["E"], 20.0 / (ty + 1.5) + w * 3.0))
chk("dalle : résistances de resistance_dalle", pres(verif(rd, "flexion")[0]["R"], RS.resistance_dalle(D)["M_adm"]))
chk("dalle : ligne P-4 (k non transcrit)", any("coefficient k de la largeur efficace en flexion non transcrit" in v["methode"]
                                              and "(P-" not in v["methode"] for v in verif(rd, "hypothese")))
chk("dalle : §6.7 et §6.4 présents", len(verif(rd, "local")) == 3)
chk("dalle : effets locaux à l'ELU, E = γQ·P (P-2, P-9)", pres(verif(rd, "local")[0]["E"], 1.5 * 40.0) and "γ_Q" in verif(rd, "local")[0]["methode"])
# taux par bande : la bande chargée porte le taux global, une bande non chargée porte celui du poids
# propre seul — jamais une valeur « concentrée » sur une largeur nulle (défaut du 02/11/2026, note PDF)
bandes = {b["nom"]: b for b in rd["elements"]}
chk("dalle : taux par bande ≤ taux global, bande chargée = taux global, bande vide = poids propre seul",
    max(b["taux_M"] for b in bandes.values()) <= verif(rd, "flexion")[0]["taux"] * (1 + 1e-9)
    and pres(bandes["B3"]["taux_M"], verif(rd, "flexion")[0]["taux"]) and pres(bandes["B1"]["M_max"], w * 36 / 8),
    str({k: round(b["taux_M"], 3) for k, b in bandes.items()}))
chk("dalle : flexion et tranchant par mètre en service, coefficients 1 (méthode de l'application)",
    any("coefficients 1" in t for t in rd["hypotheses"]))
# (lot DH, 16/12/2026) le maximum de la dalle est celui de sa BANDE la plus chargée : L = 6 m, B = 4 m, w = 10 kN/m²
# (h = 0,40 m), deux charges de 10 kN en (1 ; 0,75) et (5 ; 3,25), b_m = t_y = 0,6 + 0,4 = 1 m — chaque bande ne porte
# qu'une des deux charges : son effort tranchant s'annule en 3 ∓ 1/6 m, où M = 1 805/36 = 50,1389 kN·m/m (forme
# fermée). La grille au pas L/60, ou le zéro de V de la SOMME des charges (x = 3 m), ne donnaient que 50,1333.
D2 = M.DalleBA(nom="D2", L=6.0, largeur=4.0, h=0.40, d=0.35, beton="C30/37", As_inf=524.0)
rd2 = V.verifier(D2, [M.Empreinte("E1", 1.0, 0.75, 0.6, 0.6, 10.0), M.Empreinte("E2", 5.0, 3.25, 0.6, 0.6, 10.0)], {})
fl2 = verif(rd2, "flexion")[0]
chk("dalle à deux charges sur deux bandes : M = 1 805/36 kN·m/m (zéro de V de CHAQUE bande, x = 3 − 1/6 m), à 1e-12 — "
    "ni 50,1333 (grille L/60), ni 50,0 (zéro de V de la somme)",
    abs(fl2["E"] - 1805.0 / 36.0) <= 1e-12 * 50 and abs(fl2["x"] - (3.0 - 1.0 / 6.0)) <= 1e-12 and D2.g_total() == 10.0,
    f"{fl2['E']!r} en x = {fl2['x']!r}")
rdk = V.verifier(D, [M.Empreinte("E", 3.0, 3.0, 0.15, 0.15, 40.0)], {}, Parametres(k_flexion_heft240=2.5))
chk("dalle : k transcrit élargit la bande", verif(rdk, "flexion")[0]["E"] < verif(rd, "flexion")[0]["E"])
P1 = M.Predalle(nom="P", L=6.0, largeur=4.8, h=0.20, d=0.17, b_predalle=2.4, joints_armes=False)
rpd = V.verifier(P1, [M.Empreinte("E", 3.0, 1.2, 0.15, 0.15, 40.0)], {})
chk("prédalle joints non armés : largeur plafonnée", any("plafonnée" in v["methode"] for v in verif(rpd, "hypothese")))
rpj = V.verifier(M.Predalle(**{**P1.__dict__, "joints_armes": True}), [M.Empreinte("E", 3.0, 2.4, 0.15, 0.15, 40.0)], {})
chk("prédalle : charge à cheval sur un joint signalée (P-16)", any("à cheval sur un joint de prédalle" in v["methode"] and "(P-" not in v["methode"]
                                                                  for v in verif(rpj, "hypothese")))
rpe = V.verifier(M.Predalle(**{**P1.__dict__, "portee_etayee": 2.0}), [M.Empreinte("E", 1.0, 1.2, 0.15, 0.15, 40.0)], {})
chk("prédalle étayée : portée réduite et avertissement (P-8)", any("étais en place : portée réduite" in v["methode"] and "(P-" not in v["methode"]
                                                                and v["statut"] == "attention" for v in verif(rpe, "hypothese"))
    and verif(rpe, "flexion")[0]["E"] < verif(rpd, "flexion")[0]["E"])

# 7. refus
gab = M.Gabarit("g", "pieds", [M.AppuiGabarit("P1", 0.0, 0.0, 0.3, 0.3, 0.0)])
chk("refus : engin sans charge (P-13)", V.verifier(H, [M.Engin("E", gab, 3.0, 3.0)], {})["statut"] == "refus")
chk("refus : charge hors plancher", V.verifier(H, [M.Empreinte("E", 7.0, 3.0, 0.3, 0.3, 10.0)], {})["statut"] == "refus")
chk("refus : plateau sans f", V.verifier(H, [e], {"E": M.Plateau("osb", None, 18.0, 600.0, 600.0)})["statut"] == "refus")
chk("refus : prédalle sans chape (P-7)", V.verifier(M.Predalle(**{**P1.__dict__, "chape_durcie": False}), [e], {})["statut"] == "refus")
_msg = V.verifier(M.Predalle(**{**P1.__dict__, "chape_durcie": False}), [e], {})["message"]
# (24/12/2026, BOIS-01 — le contrôle SUIT : avant « seules les charges surfaciques de bétonnage sont admises ; pas d'engin ni
#  d'étai » → après le refus vaut quelles que soient les charges ; tests/test_audit2_plancher_moteur.py)
chk("refus : message présent", "pas de calcul avant le durcissement de la chape" in _msg and "(P-" not in _msg, _msg)
# hourdis sans résistances de catalogue (gabarit vide, M_Rd = V_Rd = 0) : REFUS nommé, jamais un
# taux infini présenté comme « non conforme » (écran, 02/11/2026)
r0 = V.verifier(M.Hourdis(**{**H.__dict__, "M_Rd": 0.0, "V_Rd": 0.0}), [e], {})
chk("refus : hourdis sans M_Rd / V_Rd (catalogue à renseigner)", r0["statut"] == "refus" and "M_Rd et V_Rd" in r0["message"])

# 8. balayage et dimensionnement
gab1 = M.Gabarit("g", "pieds", [M.AppuiGabarit("P", 0.0, 0.0, 0.3, 0.3, 20.0)])
b = V.balayer(H, [M.Engin("E", gab1, 1.0, 3.0)], {}, "E")
chk("balayage : pire position à mi-portée", pres(b["pire"]["x"], 3.0, 1e-6) and len(b["points"]) == 61, str(b["pire"]))
gab2 = M.Gabarit("g", "pieds", [M.AppuiGabarit("P", 0.0, 0.0, 0.3, 0.3, 50.0)])
eng = M.Engin("E", gab2, 3.0, 3.0)
cands = [(n, 210000e3 * BIB.profils()[n]["Iy"] * 1e-8, BIB.profils()[n]["Wel"]) for n in BIB.candidats_filieres(3.6)]
d = V.dimensionner_filiere(H, [eng], {}, [["E.P"]], cands,
                           lambda n, l, x, y, refs: BIB.filiere_profil(n, l, x, y, refs=refs))
chk("dimensionnement : trouvé, pire taux ≤ 1, voisins montés (P-14)",
    d["trouve"] and d["taux_max"] <= 1.0 and d["avant"] > 1.0 and len(d["taux_montes"]) >= 2, str({k: d.get(k) for k in ("trouve", "taux_max", "avant")}))

# 9. bibliothèque, JSON, cas gelés
gabs = BIB.gabarits()
chk("bibliothèque : gabarits génériques sans charge", len(gabs) >= 5 and all(not g.charges_renseignees() for g in gabs.values()))
chk("bibliothèque : profilés avec Iy et Wel", all(p["Iy"] > 0 and p["Wel"] > 0 for p in BIB.profils().values()))
ff = BIB.filiere_profil("HEB 140", 3.6, 3.0, 3.0)
chk("filière catalogue : EI = E·Iy, W_el et b", pres(ff.EI, 210000e3 * BIB.profils()["HEB 140"]["Iy"] * 1e-8) and ff.W_el == BIB.profils()["HEB 140"]["Wel"]
    and pres(ff.b_semelle, BIB.profils()["HEB 140"]["b"] / 1000.0))
chk("bibliothèque : plateaux et types de hourdis", len(BIB.plateaux()) >= 4 and len(BIB.types_hourdis()) >= 1)
th = BIB.types_hourdis()
chk("bibliothèque : la fiche générique d'abord, puis les 53 variantes Ergon 2018 (catalogue de l'application)",
    list(th)[0].startswith("Hourdis générique") and len(th) == 54 and th.get("SP 200-4-2X · Ergon 2018", {}).get("M_Rd") == 113.0)
chk("bibliothèque : une fiche du cas qui reprend un nom du catalogue le remplace (et n'est montrée qu'une fois)",
    BIB.types_hourdis([{"nom": "SP 200-4-2X · Ergon 2018", "M_Rd": 1.0}])["SP 200-4-2X · Ergon 2018"]["M_Rd"] == 1.0
    and sum("SP 200-4-2X · Ergon 2018" in noms for _, noms in BIB.groupes_types_hourdis([{"nom": "SP 200-4-2X · Ergon 2018"}])) == 1)
hd = BIB.hourdis_depuis(th["SP 200-4-2X · Ergon 2018"], L=7.2, n_elements=4) if "SP 200-4-2X · Ergon 2018" in th else None
chk("bibliothèque : un Hourdis construit depuis la fiche Ergon porte l'épaisseur exigée (0,05 m)",
    hd is not None and hd.e_chape == 0.05 and hd.M_Rd_chape == 141.0 and hd.V_Rd_chape is None)
from plancher.charges import etat as ET  # noqa: E402
vieux = ET.payload(ET.nouvel_etat())
del vieux["etat"]["cas"][0]["plancher"]["hourdis"]["e_chape"]
chk("fichier d'avant le catalogue (sans e_chape) : ET.charger complète la clé à vide (aucune condition d'épaisseur)",
    "e_chape" in ET.charger(vieux)["cas"][0]["plancher"]["hourdis"] and ET.charger(vieux)["cas"][0]["plancher"]["hourdis"]["e_chape"] is None)
cas = {}
Hx = M.Hourdis(nom="SP", L=7.2, n_elements=8, I=1.05e-3, M_Rd=90.0, V_Rd=95.0, p_loc_adm=0.7, q_presentes=1.0,
               parts_annexe_C={0: 0.52, 1: 0.24})
gm = gabs["Télescopique rotatif (type MRT 2150) · levage sur stabilisateurs"]
for a in gm.appuis:
    a.P = 60.0 if a.nom in ("P2", "P4") else 40.0
engx = M.Engin("E1", gm, 3.0, 4.8)
plx = BIB.plateaux()["Tôle acier S235 · 600 × 600 × 20"]
cas["hourdis_mrt_plateaux"] = V.verifier(Hx, [engx], {x.ref: plx for x in engx.empreintes()})
fx = BIB.filiere_profil("HEB 140", 3.6, engx.empreintes()[1].x, engx.empreintes()[1].y, refs=["E1.P2"])
cas["hourdis_mrt_filiere"] = V.verifier(Hx, [engx], {"E1.P2": fx})
cas["dalle_etai"] = V.verifier(D, [M.Empreinte("E", 3.0, 3.0, 0.15, 0.15, 40.0), M.ChargeLineaire("F", 2.0, 4.0, 2.0, 0.1, 8.0)], {})
cas["predalle_etais_filiere"] = V.verifier(P1, [M.Empreinte("E1", 2.0, 2.4, 0.15, 0.15, 30.0), M.Empreinte("E2", 2.0, 3.6, 0.15, 0.15, 30.0)],
                                           {"E1": BIB.filiere_profil("IPE 140", 2.4, 2.0, 3.0, refs=["E1", "E2"]), "E2": BIB.filiere_profil("IPE 140", 2.4, 2.0, 3.0, refs=["E1", "E2"])})
txt = json.dumps(cas, ensure_ascii=False, sort_keys=True, default=float)
chk("résultats sérialisables en JSON", len(txt) > 1000)
REF = os.path.join("tests", "ref_chp.json")


def _plat(o, pref=""):
    """Aplatit un résultat en {chemin: valeur} pour la comparaison."""
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(_plat(v, f"{pref}/{k}"))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            out.update(_plat(v, f"{pref}[{i}]"))
    else:
        out[pref] = o
    return out


if os.path.exists(REF):
    with open(REF, "r", encoding="utf-8") as fh:
        ref = json.load(fh)
    a, b_ = _plat(json.loads(txt)), _plat(ref)
    diff = [k for k in set(a) | set(b_) if k not in a or k not in b_
            or (isinstance(a[k], float) and isinstance(b_[k], (int, float)) and not pres(a[k], b_[k], 1e-9))
            or (not isinstance(a[k], float) and a[k] != b_[k])]
    chk("cas gelés ref_chp.json : identiques", not diff, str(sorted(diff)[:8]))
else:
    with open(REF, "w", encoding="utf-8") as fh:
        fh.write(txt)
    chk("cas gelés ref_chp.json : ÉCRITS (première exécution)", True)

# 10. pureté
imp = []
for dp, _, fs in os.walk("plancher"):
    for f_ in fs:
        if f_.endswith(".py"):
            with open(os.path.join(dp, f_), "r", encoding="utf-8") as fh:
                if "streamlit" in fh.read():
                    imp.append(f_)
chk("pureté : aucun streamlit dans plancher/", not imp, str(imp))

# 11. lot A : f_y des tôles et des filières en acier selon l'épaisseur (NBN EN 1993-1-1 ANB:2018 3.2.1(1), option a)
import contextlib  # noqa: E402
import re  # noqa: E402

from acier import materiaux as MA  # noqa: E402
from plancher.charges import operations as OP  # noqa: E402
from plancher.charges import repartiteurs as RP  # noqa: E402


@contextlib.contextmanager
def mutant(obj, nom, valeur):
    """Une mutation : ``obj.nom`` remplacé le temps d'un contrôle, puis remis."""
    ancien = getattr(obj, nom)
    setattr(obj, nom, valeur)
    try:
        yield
    finally:
        setattr(obj, nom, ancien)


def ctl_toles() -> list:
    """Les tôles d'acier livrées (plancher/donnees/plateaux.json : f écrit en dur, COPIE NOMMÉE de la table) : f =
    f_y(nuance du nom, t)/γ_M0 avec γ_M0 = 1,00 — S235 de 20 et 30 mm : 225 (tableau 3.3 ANB, 16 < t ≤ 40 mm)."""
    ko = []
    for d in BIB._lire("plateaux.json"):
        m = re.search(r"\bacier (S\d{3})\b", d["nom"])
        if m and not pres(d["f"], MA.fy(m.group(1), d["t"]) / 1.0):
            ko.append((d["nom"], d["f"], MA.fy(m.group(1), d["t"])))
    return ko


def ctl_filieres() -> bool:
    """Une filière HEB 300 en S235 (t_f 19, t_w 11 → la paroi la plus épaisse, 19 mm) : f_y = 225, M_Rd = W_el·f_y/γ_M0
    = 1677,8 × 225 / 10³ = 377,5 kN·m (394,3 avec 235) ; HEB 200 (t_f 15) : 235 ; la filière du catalogue et la fiche
    d'une tôle S235 de 20 mm : 225."""
    f300, f200 = BIB.filiere_profil("HEB 300", 3.6, 0.0, 0.0), BIB.filiere_profil("HEB 200", 3.6, 0.0, 0.0)
    dispo = ET.repartiteurs_disponibles(ET.nouvel_etat())
    return (pres(f300.fy, 225.0) and pres(RP.verifier_filiere({"M_max": 0.0}, f300.W_el, f300.fy, 1.0, 1.5)["M_Rd"], 1677.78 * 225.0 / 1e3, 1e-6)
            and pres(f200.fy, 235.0) and pres(ET._f_filiere(dispo["HEB 300"]), 225.0) and pres(ET._f_filiere(dispo["HEB 200"]), 235.0)
            and pres(OP.fiche_repartiteur("plateau", "T", "S235", 0.0, 210000.0, 0.0, "", 600.0, 600.0, 20.0, OP.RECTANGLE)["f"], 225.0)
            and pres(OP.fiche_repartiteur("plateau", "T", "S235", 0.0, 210000.0, 0.0, "", 600.0, 600.0, 12.0, OP.RECTANGLE)["f"], 235.0))


chk("tôles d'acier livrées : f = f_y de la nuance à leur épaisseur (S235 de 20 et 30 mm → 225, tableau 3.3 ANB) — copie liée à la table",
    not ctl_toles(), ctl_toles())
pl20 = BIB.plateaux()["Tôle acier S235 · 600 × 600 × 20"]
chk("tôle S235 de 20 mm : c = t·√(f/(3·p)) avec f = 225 → 173,2 mm sous p = 1 MPa (177,0 avec 235, −2,2 %)",
    pres(RP.bande_c(pl20.t, pl20.f, 1.0), 20.0 * math.sqrt(225.0 / 3.0)) and abs(RP.bande_c(pl20.t, pl20.f, 1.0) - 173.2) < 0.05)
chk("filières en acier : f_y à la paroi la plus épaisse du profilé (HEB 300 S235 → 225, M_Rd 377,5 kN·m ; HEB 200 → 235)", ctl_filieres())
chk("rectangle d'acier sur champ : f_y à sa plus petite dimension (S235 30 × 200 → 225)",
    pres(ET._f_filiere({"nom": "R", "materiau": "S235", "section": {"b": 30.0, "h": 200.0}}), 225.0))
with mutant(MA, "fy", lambda n, t, produit="lamine": MA.nominale(n)):
    chk("mutation « f_y nominale quelle que soit l'épaisseur » : le contrôle des tôles et des filières rougit", bool(ctl_toles()) and not ctl_filieres())
vrai_lire = BIB._lire
with mutant(BIB, "_lire", lambda nom: [dict(d, f=235.0) if "acier S235" in d["nom"] else d for d in vrai_lire(nom)] if nom == "plateaux.json" else vrai_lire(nom)):
    chk("mutation « plateaux.json garde f = 235 pour les tôles de 20 et 30 mm » : le contrôle des tôles rougit", bool(ctl_toles()))
with mutant(BIB, "paroi_profil", lambda p: float(p["tw"])):
    chk("mutation « profilé pris à son âme t_w » : le contrôle des filières rougit", not ctl_filieres())


# ---- lot A, deuxième passe (S2, non conservatif, SANS migration) : les fiches enregistrées avant le lot
def etat_fiches_anciennes():
    """Un état dont les fiches « Nouvel élément de répartition » ont été enregistrées AVANT la lecture de f_y selon
    l'épaisseur (l'ancienne table {S235 : 235, S355 : 355}) : une tôle S235 de 25 mm et une filière HEB 300 S235 à f = 235,
    à côté d'une fiche neuve de 25 mm (f = 225), d'une tôle de 12 mm (235, juste) et d'un madrier (f saisi, hors acier)."""
    e = ET.nouvel_etat()
    c = ET.cas_actif(e)
    base = {"type": "plateau", "materiau": "S235", "E": 210000.0, "masse": 0.0, "source": "", "A": 600.0, "Bp": 600.0}
    e["fiches"]["repartiteurs"] += [dict(base, nom="Tôle ancienne 25", f=235.0, t=25.0), dict(base, nom="Tôle neuve 25", f=225.0, t=25.0),
                                    dict(base, nom="Tôle ancienne 12", f=235.0, t=12.0),
                                    dict(base, nom="Madrier", materiau="Bois C24", f=14.8, t=75.0),
                                    {"nom": "HEB 300 ancienne", "type": "filiere", "materiau": "S235", "f": 235.0, "E": 210000.0, "masse": 0.0,
                                     "source": "", "section": {"profil": "HEB 300"}}]
    c["repartiteurs"] = {f"X{i}": {"type": "plateau", "nom": n, "dx": 0.0, "dy": 0.0}
                         for i, n in enumerate(("Tôle ancienne 25", "Tôle neuve 25", "Tôle ancienne 12", "Madrier", "Tôle ancienne 25"))}
    c["filieres"] = [{"id": "F1", "nom": "HEB 300 ancienne", "longueur": 3.6, "orientation": "y", "x": 3.0, "y": 0.6}]
    return e, c


def ctl_avis_fiches() -> bool:
    """La valeur enregistrée est GARDÉE (elle a pu être saisie : le calcul ne change pas), et un avis par fiche le dit —
    « f = 235 N/mm² enregistré ; pour 25 mm, la table donne 225 (tableau 3.3 ANB, 16 < t ≤ 40 mm) : à vérifier » — pour la
    tôle de 25 mm et la filière HEB 300 (t_f 19 mm) seulement, une fois chacune."""
    e, c = etat_fiches_anciennes()
    av = ET.avis_materiau(e, c)
    _, _, _, _, idx = ET.construire(e, c)
    return (len(av) == 2 and av[0].startswith("« Tôle ancienne 25 » : f = 235 N/mm² enregistré ; pour 25 mm, la table donne 225 (tableau 3.3 ANB, 16 < t ≤ 40 mm)")
            and av[0].endswith("à vérifier.") and av[1].startswith("« HEB 300 ancienne » : f = 235 N/mm² enregistré ; pour 19 mm, la table donne 225")
            and pres(idx["plateaux"]["X0"].f, 235.0) and pres(idx["filieres"]["F1"].fy, 235.0) and pres(idx["plateaux"]["X1"].f, 225.0))


chk("S2 · fiche enregistrée avant le lot (f = 235 pour une tôle S235 de 25 mm, une filière HEB 300) : la valeur est gardée, un avis "
    "le dit (« la table donne 225 … à vérifier ») ; rien pour une fiche neuve, une tôle de 12 mm, un madrier", ctl_avis_fiches(),
    ET.avis_materiau(*etat_fiches_anciennes()))
with mutant(ET, "avis_f_enregistre", lambda d, ep: None):
    chk("mutation « aucun avis » (le défaut d'avant) : le contrôle des fiches anciennes rougit", not ctl_avis_fiches())
with mutant(BIB, "fy_piece", lambda n, t: MA.fy(n, 10.0)):
    chk("mutation « avis lu à 10 mm, épaisseur de la fiche ignorée » : le contrôle des fiches anciennes rougit", not ctl_avis_fiches())

# ---- lot A, deuxième passe (S7, R2) : la paroi la plus épaisse d'une filière est LA règle du site (acier/flambement/section.py)
from acier.flambement import section as SEC  # noqa: E402
chk("S7 · paroi la plus épaisse d'une filière : section.epaisseur, la règle des barres, du flambement et des soudures (tout le catalogue IPE, HEA, HEB)",
    all(BIB.paroi_profil(p) == SEC.epaisseur(p) == max(p["tf"], p["tw"]) for p in BIB.profils().values()))
with mutant(SEC, "epaisseur", lambda p: float(p["tw"])):
    chk("mutation « section.epaisseur prise à l'âme » : le plancher la suit (le contrôle des filières rougit) — une seule règle", not ctl_filieres())

# ---- lot A, troisième passe (E7) : docs/site/SUITE_DU_CHANTIER.md ne compte plus le plancher parmi les copies de f_y non liées
with open(os.path.join(RACINE, "docs", "site", "SUITE_DU_CHANTIER.md"), encoding="utf-8") as f_doc:
    DOC_SUITE = " ".join(f_doc.read().split())


def ctl_doc_suite(doc: str) -> bool:
    """La phrase de la suite du chantier dit ce que le code fait : le plancher n'a plus de copie de f_y (pas de FY_MATERIAU ;
    ``operations.fy_materiau`` rend la f_y de la table à l'épaisseur — S235 de 25 mm : 225) ; seule FY_EPAIS reste."""
    return (not hasattr(OP, "FY_MATERIAU") and pres(OP.fy_materiau("S235", "plateau", 600.0, 600.0, 25.0, OP.RECTANGLE), MA.fy("S235", 25.0))
            and "une autre copie de f_y non liée (`choix_profil` FY_EPAIS) — celle du plancher (FY_MATERIAU) est retirée" in doc
            and "deux autres copies de f_y non liées" not in doc)


chk("E7 · SUITE_DU_CHANTIER.md : une seule copie de f_y non liée (FY_EPAIS) ; le plancher lit la table (operations.fy_materiau)",
    ctl_doc_suite(DOC_SUITE))
chk("mutation « la phrase d'avant » (« deux autres copies de f_y non liées … plancher ») : le contrôle de la doc rougit",
    not ctl_doc_suite(DOC_SUITE.replace("une autre copie de f_y non liée (`choix_profil` FY_EPAIS) — celle du plancher (FY_MATERIAU) est retirée,",
                                        "deux autres copies de f_y non liées (`choix_profil` FY_EPAIS ; plancher :")))

print(f"RÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, info)
sys.exit(1 if KO else 0)
