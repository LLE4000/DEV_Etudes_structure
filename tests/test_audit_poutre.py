# -*- coding: utf-8 -*-
"""L'AUDIT du 28/11/2026 du module « Poutres béton armé » : chaque défaut corrigé, sur un cas chiffré, l'ANCIEN et le
NOUVEAU résultat écrits dans l'intitulé du contrôle. Chaque contrôle rougit quand on retire sa correction (mutations
jouées à la livraison : docs/beton/POUTRE_FERRAILLAGE.md, « Audit du 28/11/2026 »).

Non conservatifs d'abord (PF-01, PF-04, PF-05, PF-06/F3, PF-07, F8), puis la note PDF (F1, F2/PF-09, F4/PF-11, F16,
PF-13/F13), l'écran (PF-10/F5, F10, F11, PF-14, PF-15, F12, PF-12, F17, F19), la saisie (F6, F7, F14, F15, F18) et la
documentation (PF-16).

    python3 tests/test_audit_poutre.py
"""
import copy
import json
import math
import os
import re
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from api_web import commun as C  # noqa: E402
from api_web import dalle as D  # noqa: E402
from api_web import etabli_compact as E  # noqa: E402
from api_web import note_poutre as NP  # noqa: E402
from api_web import poutre as P  # noqa: E402
from api_web import profil as PR  # noqa: E402
from api_web import routeur as R  # noqa: E402
from beton.bibliotheque import enrobage as BE  # noqa: E402
from beton.dalle import entree as ED  # noqa: E402
from beton.poutre import dispositions as DI  # noqa: E402
from beton.poutre import entree as EN  # noqa: E402
from beton.poutre import moteur as MO  # noqa: E402
from ndc_pdf import data as ND  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("OK   " if cond else "KO   ") + nom + ("" if cond else f"  | {str(info)[:300]}"))


def leve(f):
    """Le message de l'exception ValueError levée par ``f`` ; None si rien n'est levé ; False pour une AUTRE exception
    (une division par zéro n'est ni un refus ni une acceptation : le contrôle doit rougir, pas s'interrompre)."""
    try:
        f()
    except ValueError as e:
        return str(e)
    except Exception:  # noqa: BLE001
        return False
    return None


def pv(b=30, h=60, **k):
    """Une poutre d'une section (« A »), l'entrée du moteur."""
    s = k.pop("s", {})
    p = {"nom": "V", "b": b, "h": h, "sections": [dict({"nom": "A"}, **s)]}
    p.update(k)
    return p


def item(r, ident, i=0):
    """L'item ``ident`` des dispositions de la section ``i`` ; absent : un item vide (le contrôle rougit, sans s'arrêter)."""
    return next((x for x in r["sections"][i]["dispositions"]["items"] if x["id"] == ident), None) or ABSENT


class _Absent(dict):
    """Un item absent : ses clés valent None, il est faux (``not item(...)`` est le test de l'absence)."""
    def __getitem__(self, k):
        return None

    def __bool__(self):
        return False


ABSENT = _Absent()


def ecran(*saisies, base=None):
    e = copy.deepcopy(base) if base else P.nouvel_etat()
    for ch, v in saisies:
        m = P.modifier(e, ch, v)
        assert m is None, (ch, v, m)
    return e


def texte_pdf(etat):
    """Le texte de la note PDF (pdftotext), blancs réduits."""
    b = NP.pdf(copy.deepcopy(etat))
    return " ".join(subprocess.run(["pdftotext", "-", "-"], input=b, capture_output=True).stdout.decode().split())


def planches(etat):
    """Les planches telles que la note les écrit (``construire_sections`` complétées par ``NP.completer``) : leurs textes
    se lisent sans dépendre de la mise en page (un verdict replié sur deux lignes reste une phrase)."""
    pls = NP.resultats(copy.deepcopy(etat))
    secs = ND.construire_sections(pls)
    for sec, pl in zip(secs, pls):
        NP.completer(sec, pl)
    return secs


def verdicts(sec):
    return [k["texte"] for v in sec["verifs"] for k in v["verdicts"]]


def req(**q):
    return json.loads(R.traiter(json.dumps(q)))


S0 = ["sections", 0]
# la section de référence de l'audit : 30 × 60, 4Ø20 / 2Ø16, étrier Ø8 tous les 15 cm, M = 150 kN·m, V = 120 kN
S_REF = dict(M_inf=150, V=120, inf=[{"n": 4, "d": 20}], sup=[{"n": 2, "d": 16}], etriers=[{"type": "etrier", "d": 8}], pas=15)

# ====================================================================== PF-01 · γs sans borne (non conservatif)
r15 = MO.verifier(pv(s=S_REF))
chk("PF-01 · γs = 0,5 : AVANT f_yd = 1 000 N/mm², A_s,req = 309 mm², section « ok » ; APRÈS refusé (« de 1 à 2 ») — "
    "γs = 1,5 : A_s,req = 925,9 mm² inchangé",
    "de 1 à 2" in (leve(lambda: MO.verifier(pv(s=S_REF, gamma_s=0.5))) or "")
    and abs(r15["sections"][0]["grandeurs"]["As_req_inf"] - 925.926) < 0.01, r15["sections"][0]["grandeurs"]["As_req_inf"])
chk("PF-01 · γs = 0,01 et 2,5 : AVANT acceptés (f_yd = 50 000 et 200 N/mm²) ; APRÈS refusés ; 1,0, 1,15, 1,5 et 2,0 admis",
    all(leve(lambda g=g: EN.normaliser(pv(gamma_s=g))) for g in (0.01, 0.99, 2.01, 2.5))
    and all(leve(lambda g=g: EN.normaliser(pv(gamma_s=g))) is None for g in (1.0, 1.15, 1.5, 2.0)))
chk("PF-01 · une borne, une source : celle de la dalle et de la prédalle (beton/dalle/entree.GAMMA_S_MIN, _MAX = 1, 2)",
    (EN.GAMMA_S_MIN, EN.GAMMA_S_MAX) == (ED.GAMMA_S_MIN, ED.GAMMA_S_MAX) == (1.0, 2.0))
e = P.nouvel_etat()
msg = P.modifier(e, ["gamma_s"], "0,5")
chk("PF-01 · écran, γs = « 0,5 » : AVANT accepté sans message (γs = 0,5) ; APRÈS « Saisie refusée … de 1 à 2 », γs reste 1,5",
    msg is not None and msg.startswith("Saisie refusée") and "de 1 à 2" in msg and e["poutres"][0]["gamma_s"] == 1.5, msg)
opts = P.options_gabarit(P.nouvel_etat())
chk("PF-01 · le champ γs porte ses bornes (data-min = 1, data-max = 2) — AVANT aucune",
    re.search(r'data-chemin="gamma_s"[^>]*data-min="1\.0" data-max="2\.0"', opts) is not None, opts[:200])

# ====================================================================== F6 · γs du gabarit, « ELS »
g = req(module="poutre", action="nouveau", gabarit={"gamma_s": 0.2})
chk("F6 · gabarit du bureau γs = 0,2 : AVANT gardé sans message (toutes les notes neuves à f_yd = 2 500) ; APRÈS refusé, "
    "« la valeur d'usine est gardée », γs = 1,5",
    g["ok"] and g["etat"]["poutres"][0]["gamma_s"] == 1.5 and "la valeur d'usine est gardée" in (g["message"] or ""), g.get("message"))
chk("F6 · l'écran nomme le champ « γs acier ELS » (AVANT « γs acier — Coefficient de l'acier »), comme la note",
    "γ<sub>s</sub> acier ELS" in opts and "Coefficient acier ELS" in opts and "Coefficient de l'acier" not in opts)

# ====================================================================== PF-04 · ρw,min (non conservatif)
S4 = dict(M_inf=60, V=30, inf=[{"n": 3, "d": 16}], sup=[{"n": 3, "d": 16}], etriers=[{"type": "etrier", "d": 6}], pas=30)
r4 = MO.verifier(pv(s=S4))
i4 = item(r4, "rho_w")
rho_min = 0.08 * math.sqrt(30) / 500 * 1e3
chk("PF-04 · 30 × 60, Ø6 tous les 30 cm : AVANT « Conforme » (statut_complet ok) ; APRÈS ρw = 0,63 ‰ < ρw,min = 0,88 ‰ "
    "→ non conforme (statut « ok » de la méthode inchangé)",
    i4 is not None and i4["etat"] == DI.NOK and abs(i4["libre"] - 56.5487 / 90.0) < 1e-3 and abs(i4["mini"] - rho_min) < 1e-9
    and r4["sections"][0]["statut_complet"] == MO.NOK and r4["sections"][0]["statut"] == MO.OK, i4)
r4b = MO.verifier(pv(s=dict(S4, etriers=[{"type": "etrier", "d": 8}])))
chk("PF-04 · le même au Ø8 tous les 30 cm : ρw = 1,12 ‰ ≥ 0,88 ‰ → conforme",
    item(r4b, "rho_w")["etat"] == DI.OK and r4b["sections"][0]["statut_complet"] == MO.OK, item(r4b, "rho_w"))
borne = [item(MO.verifier(pv(s=dict(S4, pas=x))), "rho_w")["etat"] for x in (21.50, 21.52)]
chk("PF-04 · la borne : Ø6, b = 30 cm — pas 21,50 cm conforme, 21,52 cm non (s_lim = A_sw / (ρw,min·b) = 21,509 cm)",
    borne == [DI.OK, DI.NOK], borne)

# ====================================================================== PF-05 · écartement transversal des brins (non conservatif)
S5 = dict(M_inf=200, V=100, inf=[{"n": 8, "d": 20}], sup=[{"n": 8, "d": 16}], etriers=[{"type": "etrier", "d": 10}], pas=20)
r5 = MO.verifier(pv(120, 50, s=S5))
i5 = item(r5, "brins")
chk("PF-05 · 120 × 50, un seul cadre Ø10 : AVANT dispositions toutes conformes ; APRÈS brins à 1 130 mm > s_t,max = "
    "min(0,75 × 440 ; 600) = 330 mm → non conforme",
    i5 is not None and i5["etat"] == DI.NOK and abs(i5["libre"] - 1130.0) < 1e-6 and abs(i5["maxi"] - 330.0) < 1e-6
    and r5["sections"][0]["statut_complet"] == MO.NOK, i5)
S5b = dict(M_inf=150, V=150, inf=[{"n": 5, "d": 20}], sup=[{"n": 3, "d": 16}], pas=15)
a5 = item(MO.verifier(pv(50, 50, s=dict(S5b, etriers=[{"type": "etrier", "d": 10}]))), "brins")
b5 = item(MO.verifier(pv(50, 50, s=dict(S5b, etriers=[{"type": "etrier", "d": 10}, {"type": "epingle", "d": 10}]))), "brins")
chk("PF-05 · 50 × 50 : un cadre seul 430 mm > 330 (non conforme) ; une épingle au milieu en plus : 215 mm ≤ 330 (conforme)",
    a5["etat"] == DI.NOK and abs(a5["libre"] - 430.0) < 1e-6 and b5["etat"] == DI.OK and abs(b5["libre"] - 215.0) < 1e-6, (a5, b5))

# ====================================================================== PF-06 / F3 · lit 1 imposé dans l'enrobage (non conservatif)
S6 = dict(M_inf=150, V=80, sup=[{"n": 3, "d": 12}], etriers=[{"type": "etrier", "d": 8}], pas=15)
r6 = MO.verifier(pv(s=dict(S6, inf=[{"n": 4, "d": 20, "pos": 0.5}])))
i6 = item(r6, "cadre_v:inf:0")
chk("PF-06 · 4Ø20 posés à 0,5 cm du parement : AVANT d = 58,5 cm, A_s,req = 855 mm², « ok » sans observation ; APRÈS "
    "« barres dans l'enrobage, hors de l'étrier », non conforme et impossible (débord 43 mm)",
    i6 is not None and i6["etat"] == DI.NOK and i6["impossible"] and abs(i6["libre"] + 43.0) < 1e-6
    and r6["sections"][0]["statut_complet"] == MO.NOK, i6)
r6b = MO.verifier(pv(s=dict(S6, inf=[{"n": 4, "d": 20, "pos": 4.8}])))
chk("PF-06 · la borne : posé à 4,8 cm (c + Ø étrier + Ø/2) — aucun débord, statut_complet ok",
    not item(r6b, "cadre_v:inf:0") and r6b["sections"][0]["statut_complet"] == MO.OK)
r6s = MO.verifier(pv(h=50, s=dict(M_sup=95, V=60, inf=[{"n": 2, "d": 16}], sup=[{"n": 3, "d": 16, "pos": 1.0}],
                                   etriers=[{"type": "etrier", "d": 8}], pas=20)))
chk("F3 · face supérieure, 3Ø16 posés à 1,0 cm : AVANT d_sup = 48 cm sans observation ; APRÈS « cadre_v:sup:0 » non conforme",
    item(r6s, "cadre_v:sup:0") is not None and item(r6s, "cadre_v:sup:0")["etat"] == DI.NOK)
i6e = item(r6, "enrobage")
chk("F3 · l'enrobage se lit sur la position RÉELLE : AVANT « 38 ≥ 20 » pour la barre sortie du béton ; APRÈS −5 mm < 30",
    i6e["etat"] == DI.NOK and abs(i6e["libre"] + 5.0) < 1e-6 and abs(i6e["mini"] - 30.0) < 1e-6, i6e)

# ====================================================================== PF-07 · Δc_dev, et F8 · l'enrobage de l'étrier
i7 = item(MO.verifier(pv(40, 70, enrobage=3, s=dict(M_inf=100, inf=[{"n": 3, "d": 32}], etriers=[{"type": "etrier", "d": 8}]))),
          "enrobage")
chk("PF-07 · 40 × 70, c = 3 cm, étrier Ø8, 3Ø32 : AVANT « 38 ≥ 32 » conforme ; APRÈS 38 < 32 + Δc_dev 10 = 42 mm, non conforme",
    i7["etat"] == DI.NOK and abs(i7["libre"] - 38.0) < 1e-6 and abs(i7["mini"] - 42.0) < 1e-6, i7)
chk("PF-07 · Δc_dev, le plancher de 10 mm et la majoration du granulat : ceux de la bibliothèque Enrobages (une source)",
    DI.DC_DEV == BE.DEFAUTS["delta_dev"] == 10 and DI.C_MIN_PLANCHER == BE.C_MIN_PLANCHER and DI.DG_MAJORATION == BE.DG_MAJORATION)
r_def = MO.verifier(pv(20, 40, s=dict(M_inf=40, V=20)))
chk("PF-07 · la poutre neuve reste conforme : barres 40 ≥ 16 + 10 = 26 mm, étrier 30 ≥ 10 + 10 = 20 mm",
    item(r_def, "enrobage")["etat"] == DI.OK and abs(item(r_def, "enrobage")["mini"] - 26.0) < 1e-9
    and item(r_def, "enrobage_etrier")["etat"] == DI.OK and r_def["sections"][0]["dispositions"]["etat"] == DI.OK)
r8 = MO.verifier({"nom": "V", "b": 20, "h": 40, "enrobage": 0.5, "sections": [{"nom": "A", "M_inf": 30, "V": 20, "inf": [{"n": 3, "d": 12}],
                                                                              "sup": [{"n": 2, "d": 10}], "etriers": [{"type": "etrier", "d": 8}], "pas": 20}]})
i8 = item(r8, "enrobage_etrier")
chk("F8 · c = 0,5 cm, étrier Ø8 : AVANT « Conforme » (13 ≥ 12) ; APRÈS étrier 5 mm < max(8 ; 10) + 10 = 20 mm, non conforme",
    i8["etat"] == DI.NOK and abs(i8["libre"] - 5.0) < 1e-9 and abs(i8["mini"] - 20.0) < 1e-9 and r8["sections"][0]["statut_complet"] == MO.NOK, i8)

# ====================================================================== F7 · y_G imposé plus près du parement que le lit 1
S7 = dict(M_inf=122, inf=[{"n": 3, "d": 20}], etriers=[{"type": "etrier", "d": 8}])
r7 = MO.verifier(pv(h=50, s=dict(S7, yG_inf=0.5)))
i7g = item(r7, "yG_impose:inf")
chk("F7 · y_G imposé 0,5 cm (lit 1 posé à 4,8 cm) : AVANT d = 49,5 cm, « ok », aucun avertissement ; APRÈS « à examiner » "
    "(d surestimé), statut_complet warn — le calcul (parité) inchangé",
    i7g is not None and i7g["etat"] == DI.WARN and r7["sections"][0]["statut_complet"] == MO.WARN
    and abs(r7["sections"][0]["grandeurs"]["d_inf"] - 49.5) < 1e-9, i7g)
chk("F7 · y_G imposé 5,0 cm (au-delà du lit 1) : aucune observation",
    not item(MO.verifier(pv(h=50, s=dict(S7, yG_inf=5.0))), "yG_impose:inf"))

# ====================================================================== F14 · bornes hautes
chk("F14 · V = 10³⁰⁸ kN : AVANT ZeroDivisionError ; APRÈS ValueError « ≤ 100000 » qui nomme le champ",
    "sections[0].V" in (leve(lambda: MO.verifier(pv(s={"V": 1e308}))) or ""))
chk("F14 · 51 barres dans un lit, 21 latérales, c = 10⁵ cm, b = 501 cm, jeu de pose 21 cm : AVANT acceptés ; APRÈS refusés "
    "(50 barres, la borne de l'écran Streamlit, et c = 20 cm admis)",
    all(leve(f) for f in (lambda: EN.normaliser(pv(s={"inf": [{"n": 51, "d": 10}]})),
                          lambda: EN.normaliser(pv(s={"laterales": {"n": 21}})), lambda: EN.normaliser(pv(enrobage=1e5)),
                          lambda: EN.normaliser(pv(b=501)), lambda: EN.normaliser(pv(jeu_premier_lit=21))))
    and leve(lambda: EN.normaliser(pv(s={"inf": [{"n": 50, "d": 10}]}, enrobage=20))) is None)

# ====================================================================== F15 · messages en mots
e = P.nouvel_etat()
m1 = P.modifier(e, ["sections", "0", "inf", "0", "n"], "0")
m2 = P.modifier(e, ["sections", "5", "M_inf"], "3")
chk("F15 · n = 0 : AVANT « sections[0].inf[0].n : entier ≥ 1 » ; APRÈS « Section A · lit 1 inférieur · nombre de barres »",
    m1 == "Saisie refusée : Section A · lit 1 inférieur · nombre de barres : entier ≥ 1 attendu (reçu 0)", m1)
chk("F15 · une section absente : AVANT « list index out of range » ; APRÈS « champ introuvable « sections/5/M_inf » »",
    m2 == "Saisie refusée : champ introuvable « sections/5/M_inf »", m2)
P.modifier(e, ["sections", "+"], 1)
m3 = P.modifier(e, ["sections", "1", "nom"], "A")
chk("F15 · renommer la section B en « A » (pris) : AVANT gardée « B » sans un mot ; APRÈS « Le nom « A » est déjà pris »",
    m3 is not None and "déjà pris" in m3 and [s["nom"] for s in e["poutres"][0]["sections"]] == ["A", "B"], m3)
ev = P.nouvel_etat()
P.modifier(ev, ["verrou"], True)
rv = req(module="poutre", action="choisir", etat=ev, role="inf-0", nom="3Ø20")
chk("F15 · choisir sur une poutre verrouillée : AVANT « poutre verrouillée » ; APRÈS le message du cadenas, celui de la saisie",
    not rv["ok"] and E.verrou_refus(E.POUTRE) in rv["erreur"], rv.get("erreur"))

# ====================================================================== F18 · nom trop long
e = P.nouvel_etat()
m18 = P.modifier(e, ["nom"], "Poutre très longue " * 8)
chk("F18 · un nom de 151 caractères : AVANT accepté (le titre de la planche recouvrait la date et l'état) ; APRÈS refusé "
    "(60 au plus, la borne des dalles et des barres)",
    m18 is not None and "60 caractères" in m18 and e["poutres"][0]["nom"] == "V1" and P.NOM_MAX == D.NOM_MAX == PR.NOM_MAX, m18)
long_ = P.nouvel_etat()
long_["poutres"][0]["nom"] = "Poutre très longue " * 8          # (une note relue d'avant la borne)
pl18 = NP.resultats(long_)[0]
chk("F18 · une note d'avant la borne : le nom est coupé à 60 caractères (« … ») dans le titre de sa planche",
    len(pl18["poutre"]) == P.NOM_MAX and pl18["poutre"].endswith("…"), pl18["poutre"])

# ====================================================================== F19 · enrobage nul
r19 = MO.verifier(pv(enrobage=0, s=dict(M_inf=150, V=50)))
e19 = ecran((["enrobage"], 0), (S0 + ["M_inf"], 50))
v19 = P.resultat(e19)["volets"]
chk("F19 · enrobage nul : AVANT « il lit « enrobage or 3,0 » » et « enrobage 0 cm » ; APRÈS « le calcul pose les lits avec un "
    "enrobage de 3 cm » et « enrobage 3 cm (saisi 0 cm) » — la valeur de la note",
    "or 3" not in r19["avertissements"][0]["message"] and "enrobage de 3 cm" in r19["avertissements"][0]["message"]
    and "enrobage 3 cm (saisi 0 cm)" in v19, (r19["avertissements"], re.findall(r"enrobage [^<]{0,30}", v19)[:2]))

# ====================================================================== l'écran : bande IV, bande I, résumé, phrases
E_IV = ecran((["b"], 30), (["h"], 60), (S0 + ["M_inf"], 150), (S0 + ["M_sup"], 80), (S0 + ["V"], 200), (S0 + ["inf", 0, "n"], 4),
             (S0 + ["inf", 0, "d"], 20), (S0 + ["sup", 0, "n"], 3), (S0 + ["etriers", 0, "d"], 8), (S0 + ["pas"], 8))
r_iv = P.resultat(E_IV)
m_iv = re.search(r'<b>Effort tranchant</b>.{0,600}?class="pct (\w+)"', r_iv["resultat"], re.S)
chk("PF-10 / F5 · τ en bande IV (V = 200 kN, état « warn ») : AVANT la ligne en vert pâle « p » (66 %) ; APRÈS l'ambre « v »",
    m_iv is not None and m_iv.group(1) == "v", m_iv and m_iv.group(1))
E_I = ecran((["b"], 30), (["h"], 60), (S0 + ["M_inf"], 80), (S0 + ["V"], 40), (S0 + ["inf", 0, "n"], 3), (S0 + ["etriers", 0, "d"], 6),
            (S0 + ["pas"], 30))
r_i = P.resultat(E_I)
chk("F10 · bande I (τ = 0,30 ≤ 0,56) : AVANT « étriers de calcul non requis (minimum constructif) » à côté d'un pas vérifié "
    "au s_th ; APRÈS « bande I … étriers vérifiés au pas s_th »",
    "non requis" not in r_i["resultat"] + r_i["volets"] and "étriers vérifiés au pas s" in r_i["volets"]
    and "bande I" in r_i["resultat"])
e11 = ecran((S0 + ["M_inf"], 40), (S0 + ["inf", 0, "n"], 3), (["sections", "+"], 1), (["sections", 1, "M_inf"], 10),
            (["sections", 1, "inf", 0, "n"], 4), (["sections", 1, "inf", 0, "d"], 32))
rs11 = P.resultat(e11)["resume"]
chk("F11 · section A conforme (hauteur 90 %), section B acier excessif : AVANT « Non conforme · 90 % · section A · hauteur » ; "
    "APRÈS le verdict nomme la section B",
    rs11["statut"] == "Non conforme" and rs11["gouvernant"].endswith("section B · Armatures inférieures") and rs11["taux"] == 4, rs11)
e11d = ecran((["b"], 30), (["h"], 60), (S0 + ["M_inf"], 60), (S0 + ["V"], 30), (S0 + ["inf", 0, "n"], 3),
             (S0 + ["etriers", 0, "d"], 6), (S0 + ["pas"], 30))
rs11d = P.resultat(e11d)["resume"]
chk("F11 · non conforme par ses seules dispositions (ρw) : le verdict nomme « section A · Dispositions constructives »",
    rs11d["statut"] == "Non conforme" and rs11d["gouvernant"].endswith("section A · Dispositions constructives"), rs11d)
chk("PF-14 · « Non vérifiées » : AVANT « la flèche et la fissuration. » ; APRÈS la torsion, les ancrages et l'arrêt des barres "
    "aussi — la dalle garde sa phrase",
    C.aide(P.NON_VERIFIEES_POUTRE) in r_i["resultat"] and "torsion" in P.NON_VERIFIEES_POUTRE
    # (le harnais suit la fusion avec l'audit des dalles, DE-02 : la phrase de la dalle dit aussi l'espacement et les 20 % ;
    #  elle reste la sienne, distincte de celle de la poutre)
    and D.NON_VERIFIEES_CSP.endswith("la flèche et la fissuration.") and D.NON_VERIFIEES_CSP != P.NON_VERIFIEES_POUTRE)
E15 = ecran((["b"], 30), (["h"], 60), (S0 + ["M_inf"], 100), (S0 + ["V"], 50), (S0 + ["laterales", "n"], 1))
r15e = P.resultat(E15)["resultat"]
chk("PF-15 · latérales : AVANT « Armatures latérales : espacement libre » sans valeur ; APRÈS « … espacement libre 2xx mm »",
    re.search(r"Armatures latérales : espacement libre</span><span class=\"v\">2\d\d mm</span>", r15e) is not None,
    re.findall(r"Armatures latérales[^/]{0,120}", r15e)[:1])

# F12 et PF-12 : la section de référence, pas 15,079 (s_lim = 15,0796 cm)
E12 = ecran((["b"], 30), (["h"], 60), (S0 + ["M_inf"], 150), (S0 + ["V"], 120), (S0 + ["inf", 0, "n"], 4), (S0 + ["inf", 0, "d"], 20),
            (S0 + ["sup", 0, "n"], 3), (S0 + ["etriers", 0, "d"], 8), (S0 + ["pas"], "15,079"))
r12 = P.resultat(E12)
chk("F12 · pas 15,079 cm, s_lim = 15,0796 : AVANT « e = 15,1 ≤ s_lim = 15,0 cm » ; APRÈS « e = 15,079 ≤ s_lim = 15,079 »",
    "e = 15,079 ≤ s<sub>lim</sub> = 15,079" in r12["resultat"] and "e = 15,1 ≤" not in r12["resultat"],
    re.findall(r"e = [0-9,]+ . s<sub>lim</sub> = [0-9,]+", r12["resultat"]))
grille = [(p_, l_) for p_ in (8.0, 14.95, 15.0, 15.04, 15.079, 15.08, 15.1, 29.99) for l_ in (15.0, 15.03, 15.0796, 30.0)]
chk("F12 · la règle de l'écran (P._pas_et_limite) et celle de la note (ND.pas_et_limite) : deux copies NOMMÉES, liées "
    "(32 couples identiques)", all(P._pas_et_limite(a, b) == ND.pas_et_limite(a, b) for a, b in grille))
v_pas = next(v for v in MO.verifier(E12["poutres"][0])["sections"][0]["verifications"] if v["cle"] == "pas")
f_sth = next(f for f in v_pas["formules"] if f["cle"] == "s_th")
chk("PF-12 · s_th = 15,08 cm : AVANT écrit « 15,1 cm » à l'écran et « 15,0 cm » dans la note ; APRÈS tronqué « 15,0 cm » partout",
    P._formule(f_sth)["res"] == "15,0 cm", P._formule(f_sth)["res"])
chk("PF-12 · y_G calculé dans la note au centième, sans zéro inutile (la règle de l'écran, E.cm_calcule) : 7,35 ; 6,5 ; 6",
    [ND.cm_calcule(x) for x in (7.35, 6.5, 6.0, 7.3049)] == [E.cm_calcule(x) for x in (7.35, 6.5, 6.0, 7.3049)] == ["7,35", "6,5", "6", "7,3"])

E17 = ecran((["b"], 30), (["h"], 50), (S0 + ["M_inf"], 122), (S0 + ["inf", 0, "n"], 3), (S0 + ["inf", 0, "d"], 20), (S0 + ["etriers", 0, "d"], 8))
sel = P.selecteur(E17, "inf-0")
chk("F17 · sélecteur, 3Ø20 (étrier Ø8, c = 3) : AVANT « un lit à 6 cm du parement » (l'axe de calcul) ; APRÈS « un lit posé à "
    "4,8 cm du parement (axe de calcul 6 cm) »",
    "3Ø20 · A<sub>s</sub> = 942 mm² · un lit posé à 4,8 cm du parement (axe de calcul 6 cm)" in sel and "un lit à 6 cm" not in sel)

# ====================================================================== la note PDF
sec_iv = planches(E_IV)[0]
v_iv = verdicts(sec_iv)
adm_iv = next(it for v in sec_iv["verifs"] for it in v["items"] if it[0] == "v" and it[1] == "Contrainte admissible")
chk("F2 / PF-09 · note, τ = 1,48 en bande IV : AVANT « contrainte tangentielle admissible : 2,26 », ni la bande ni « inclinées » ; "
    "APRÈS « τadm,IV : 2,26 N/mm² — bande IV : barres inclinées et étriers (barres inclinées non dimensionnées par la méthode) »",
    # (lot DH, étape 5, S3 point 5, le test SUIT : le symbole du verdict se compose — « τadm,IV » à plat → « $τ_{adm,IV}$ »)
    any("admissible $τ_{adm,IV}$ : 2,26" in t and t.endswith("bande IV : " + P.BESOINS["barres_inclinees_et_etriers"]) for t in v_iv)
    and adm_iv[2] == r"\tau_{adm,IV}", (v_iv, adm_iv))
chk("PF-13 / F13 · note : AVANT « ≤ pas maximal : 9,0 cm » (s_adm, sous la ligne « Pas maximal s_max = 30 ») ; APRÈS « ≤ pas "
    "admissible : 9,0 cm »", any("≤ pas admissible : 9,0" in t for t in v_iv) and not any("pas maximal" in t for t in v_iv), v_iv)
txt_iv = texte_pdf(E_IV)
chk("F2 / PF-13 · … et le PDF écrit bien « τadm,IV », « inclinées » et « pas admissible » (pdftotext)",
    "admissible τ adm,IV : 2,26" in txt_iv and "inclinées" in txt_iv and "pas admissible" in txt_iv and "pas maximal :" not in txt_iv)
E0 = ecran((["b"], 30), (["h"], 60), (S0 + ["M_inf"], 150), (S0 + ["M_sup"], 80), (S0 + ["inf", 0, "n"], 4), (S0 + ["inf", 0, "d"], 20),
           (S0 + ["sup", 0, "n"], 3), (S0 + ["etriers", 0, "d"], 8))
obs0 = NP.observations_de(planches(E0)[0])
chk("F4 / PF-11 · note, V = 0 : AVANT « VÉRIFIÉ » sans un mot de la flèche, de la fissuration ni de l'effort tranchant ; APRÈS "
    "la phrase de l'écran (P.NON_VERIFIEES_POUTRE) et « Effort tranchant et espacement des étriers : non effectués, sans effort "
    "tranchant (V = 0). »",
    P.NON_VERIFIEES_POUTRE in obs0 and "Effort tranchant et espacement des étriers : non effectués, sans effort tranchant (V = 0)." in obs0,
    obs0)
txt0 = texte_pdf(E0)
chk("F4 / PF-11 · … écrites sur la planche (pdftotext : « Non vérifiées : la flèche, la fissuration », « (V = 0) »)",
    "Non vérifiées : la flèche, la fissuration" in txt0 and "(V = 0)" in txt0, txt0[-500:])
chk("F16 · note : AVANT rien sur le jeu de pose ni l'arrondi (d₁ = 6,0 cm à côté de barres posées à 4,8) ; APRÈS « Lits dessinés "
    "à leur position réelle · le calcul ajoute un jeu de pose de 10 mm et l'arrondi au 5 mm. » (C.rappel_jeu, la ligne de l'écran)",
    C.rappel_jeu(1.0, 0.5, "Lits dessinés") + "." in obs0
    # (lot DH, étape 4, K1.6 : l'insécable entre le nombre et son unité, et devant « · » — le rappel replié ne les sépare plus)
    and "Lits dessinés à leur position réelle\u00a0· le calcul ajoute un jeu de pose de 10\u00a0mm et l'arrondi au 5\u00a0mm." in obs0,
    obs0)
E16 = ecran((["jeu_premier_lit"], 0), (["arrondi"], 0), (S0 + ["M_inf"], 50))
obs16 = NP.observations_de(planches(E16)[0])
chk("F16 · sans jeu de pose ni arrondi : pas de rappel (rien à dire)", not any("position réelle" in t for t in obs16), obs16)
obs19 = NP.observations_de(planches(e19)[0])
chk("F4 · l'avertissement d'enrobage nul de l'écran va aussi dans la note (AVANT : seulement à l'écran)",
    r19["avertissements"][0]["message"] in obs19, obs19)
chk("F6 · note : AVANT « SOLLICITATIONS » ; APRÈS « SOLLICITATIONS (ELS) » (les efforts saisis sont des valeurs de service)",
    "SOLLICITATIONS (ELS)" in txt0 and [t for t, _ in planches(E0)[0]["blocs"]][-1] == "SOLLICITATIONS (ELS)")
E1 = ecran((["b"], 20), (["h"], 30), (S0 + ["M_inf"], 10), (S0 + ["V"], 10), (S0 + ["inf", 0, "n"], 4), (S0 + ["inf", 0, "d"], 32),
           (S0 + ["sup", 0, "d"], 12), (S0 + ["pas"], 10))
v1 = verdicts(planches(E1)[0])
chk("F1 · note, 4Ø32 dans 20 × 30 (acier excessif) : AVANT « 3217 mm² < section d'armature requise : 145 mm² » (faux) ; APRÈS "
    "« 3217 mm² > section d'armature maximale : 2400 mm² (acier excessif) »",
    # (étape 5, S3 point 10 — le harnais SUIT : les milliers à l'espace fine)
    any(t.replace(ND.NBSP, " ") == "Section d'armature inférieure : 3\u202f217 mm² > section d'armature maximale : 2\u202f400 mm² (acier excessif)"
        for t in v1) and not any("217 mm² < section" in t.replace(ND.NBSP, " ") for t in v1), v1)
E1d = ecran((["h"], 40), (S0 + ["M_inf"], 40), (S0 + ["yG_inf"], 45))
sec1d = planches(E1d)[0]
v1d = verdicts(sec1d)
f_as = next(it[2] for it in sec1d["verifs"][1]["items"] if it[0] == "f" and it[1] == "Acier requis")
chk("F1 · note, y_G imposé 45 cm sur h = 40 (d = −5 cm) : AVANT « … · 0,9 · -50 = 133333 mm² » sans dire d ≤ 0 ; APRÈS "
    # (étape 5, S3 point 2 — le harnais SUIT : le signe moins de la note, « −5,0 », avant « -5,0 »)
    "« d = −5,0 cm ≤ 0 » et la formule avec d = 0,1 cm (« · 0,9 · 1 »), qui se recalcule",
    any("d = −5,0" in t and "≤ 0" in t for t in v1d) and r"0,9 \cdot 1}" in f_as and "-50" not in f_as, (v1d, f_as))

v12 = verdicts(planches(E12)[0])
chk("F12 · note, pas 15,079 cm : AVANT « 15,1 cm ≤ pas maximal : 15,0 cm » ; APRÈS « 15,079 cm ≤ pas admissible : 15,079 cm »",
    any(t.replace(ND.NBSP, " ").endswith("15,079 cm ≤ pas admissible : 15,079 cm") for t in v12), v12)
E12h = ecran((["h"], 70), (S0 + ["M_inf"], 100), (S0 + ["inf", 0, "n"], 2), (S0 + ["inf", 0, "d"], 12), (S0 + ["inf", "+"], 1))
yg12 = MO.verifier(E12h["poutres"][0])["sections"][0]["grandeurs"]["yG_hauteur"]
f_h12 = next(it[2] for it in planches(E12h)[0]["verifs"][0]["items"] if it[0] == "f" and it[1] == "Hauteur minimale de la poutre")
chk(f"PF-12 · note, hauteur (2Ø12 + 2Ø12, y_G = {yg12:g} cm) : AVANT « h_u,min + d₁ = … + 7,8 » (y_G à une décimale) ; APRÈS "
    "« + 7,75 », les termes écrits font la somme comme à l'écran",
    abs(yg12 - 7.75) < 1e-9 and "+ 7,75 =" in f_h12, f_h12)
it15 = next(it for v in planches(E15)[0]["verifs"] for it in v["items"] if it[0] == "p" and it[1].startswith("Conformes (mm)"))
chk("PF-15 · note : AVANT les latérales absentes de la phrase des conformes ; APRÈS « latérales 2xx libres »",
    re.search(r"latérales 2\d\d libres", it15[1]) is not None, it15[1])

# ====================================================================== PF-16 · la docstring de dessin_poutre
src_dp = open(os.path.join(RACINE, "api_web", "dessin_poutre.py"), encoding="utf-8").read().split('"""')[1]
chk("PF-16 · dessin_poutre.py : AVANT « Le site (api_web/poutre.py) … dessinent avec ce MÊME fichier » ; APRÈS la coupe du "
    "site est api_web/coupe_ba.py", "coupe_ba.py" in src_dp and "dessinent avec ce MÊME fichier" not in src_dp)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:200])
sys.exit(1 if KO else 0)
