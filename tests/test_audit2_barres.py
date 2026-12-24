# -*- coding: utf-8 -*-
"""Barres en acier (« Choix de profilé ») — les corrections du SECOND AUDIT (24/12/2026), une fonction par constat : l'état du
constat, refait à la main dans la docstring, ses bornes, et une relation générale balayée sur beaucoup d'états. Cinq
relations de CLASSE les réunissent, chacune vraie quelle que soit la barre : la tourner de 90° (moments, longueurs et
diagrammes échangés), la retourner bout pour bout ou haut-bas, taper la valeur que l'écran écrit en « auto », couper une
charge en deux ou par travée, la déplacer d'un millimètre — le verdict ne change pas.

    /usr/bin/python3.12 tests/test_audit2_barres.py            # tout
    /usr/bin/python3.12 tests/test_audit2_barres.py tube_rond  # ces fonctions-là
"""
import json
import math
import os
import random
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.barre import combinaisons as CO  # noqa: E402
from acier.barre import dispositions as DI  # noqa: E402
from acier.barre import ec3_section as ES  # noqa: E402
from acier.barre import entree as EN  # noqa: E402
from acier.barre import formules as FO  # noqa: E402
from acier.barre import historique as HI  # noqa: E402
from acier.barre import moteur as MO  # noqa: E402
from acier.barre import parametres as PA  # noqa: E402
from acier.barre import prs as PR  # noqa: E402
from acier.barre import section as SE  # noqa: E402
from acier.barre import statique as ST  # noqa: E402
from api_web import profil as PF  # noqa: E402
from api_web import routeur as RT  # noqa: E402

OK, KO = [], []
E_ = 210000.0
CONSTANT = {"forme": "constant", "psi": 1.0}


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:600]}]" if info and not cond else ""))


def proche(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


def imposes(profil, elu=None, service=None, Ly=5.0, Lz=5.0, uy=1.0, uz=1.0, Lc=None, dy=None, dz=None, **k):
    """Une barre aux efforts imposés (kN, kN·m, m), telle que le moteur la relit."""
    b = EN.nouvelle_barre("B")
    b.update(profil=profil, mode="efforts", Lc=Lc, diagramme={"y": dict(dy or CONSTANT), "z": dict(dz or CONSTANT)},
             flambement={"y": {"L": Ly, "u": uy, "courbe": None}, "z": {"L": Lz, "u": uz, "courbe": None}},
             efforts={"elu": dict({x: 0.0 for x in EN.EFFORTS}, **(elu or {})), "service": dict({x: 0.0 for x in EN.EFFORTS}, **(service or {}))})
    b.update(k)
    return EN.normaliser(b)


def chargee(profil="IPE 300", travees=(6.0,), cas=(), debords=(0.0, 0.0), maintiens=(), ss=100.0, c=50.0, **k):
    """Une barre chargée (m, kN, kN/m), telle que le moteur la relit : ``cas`` : [(nom, nature, charges[, N])] ; ``maintiens`` :
    [(x, genre)] ; sans poids propre ; les appuis saisis."""
    b = EN.nouvelle_barre("B")
    b.update(profil=profil, modele="appuis" if len(travees) == 1 else "continue", travees=list(travees), debords=list(debords), poids_propre=False,
             maintiens=[{"x": x, "genre": g} for x, g in maintiens], appuis={"mode": "poses", "ss": ss, "c": c, "detail": None},
             cas=[{"nom": x[0], "nature": x[1], "N": x[3] if len(x) > 3 else 0.0, "charges": [dict(ch) for ch in x[2]]} for x in cas])
    b.update(k)
    return EN.normaliser(b)


def q(v, a, b, **k):
    """Une charge répartie de ``v`` kN/m, de ``a`` à ``b`` (m)."""
    return dict({"type": "q", "v": v, "a": a, "b": b}, **k)


def P(v, a, **k):
    """Une charge ponctuelle de ``v`` kN, en ``a`` (m)."""
    return dict({"type": "P", "v": v, "a": a}, **k)


G, Q = "permanent", "exploitation_A"


def lignes(r, bloc="ec3"):
    """{vérification: (taux, statut)} d'une méthode, ou de l'âme."""
    x = r["ame"] if bloc == "ame" else r["methodes"][bloc]
    return {v["id"]: (v["taux"], v["statut"]) for v in x["verifications"]}


def verif(r, id_, bloc="ec3"):
    x = r["ame"] if bloc == "ame" else r["methodes"][bloc]
    return next((v for v in x["verifications"] if v["id"] == id_), None)


# ================================================================== le tube rond (la barre tournée de 90°)
def _annexe_A_tube(s, fy, N, M, L_plan, L_autre):
    """(6.61) et (6.62), le plus grand, d'un tube rond sous N (N) et un moment CONSTANT M (N·mm) dans le plan de longueur de
    flambement ``L_plan`` (mm) : annexe D ANB, étape 2.a, écrite ici à part du moteur (a_LT = 0, γ_M1 = 1,0, courbe a)."""
    def chi(lb):
        phi = 0.5 * (1.0 + 0.21 * (lb - 0.2) + lb * lb)
        return min(1.0, 1.0 / (phi + math.sqrt(phi * phi - lb * lb))) if lb > 0.2 else 1.0
    A, I, Wel, Wpl = s["A"], s["Iy"], s["Wel_y"], s["Wpl_y"]
    NRk, MRk = A * fy, Wpl * fy
    Nm, Na = (math.pi ** 2 * E_ * I / L ** 2 for L in (L_plan, L_autre))
    lm, la = math.sqrt(NRk / Nm), math.sqrt(NRk / Na)
    cm, ca = chi(lm), chi(la)
    C0 = 0.79 + 0.21 + 0.36 * (1.0 - 0.33) * N / Nm
    mum, mua = (1 - N / Nm) / (1 - cm * N / Nm), (1 - N / Na) / (1 - ca * N / Na)
    w, n, lmax = min(Wpl / Wel, 1.5), N / NRk, max(lm, la)
    Cmm = 1 + (w - 1) * (2 - 1.6 / w * C0 ** 2 * lmax - 1.6 / w * C0 ** 2 * lmax ** 2) * n
    Cam = 1 + (w - 1) * (2 - 14 * C0 ** 2 * lmax ** 2 / w ** 5) * n
    kmm, kam = C0 * mum / (1 - N / Nm) / Cmm, C0 * mua / (1 - N / Nm) / Cam * 0.6
    return max(N / (cm * NRk) + kmm * M / MRk, N / (ca * NRk) + kam * M / MRk)


ECHANGE = {"E-661": "E-662", "E-662": "E-661", "E-Nb-y": "E-Nb-z", "E-Nb-z": "E-Nb-y"}


def tube_rond():
    """BARR-01, § 6.3.3, (6.61) et (6.62) : N_cr, χ et C_m sont ceux de l'axe que fléchit le moment. CHS 168,3×6,3 S235,
    N = 150 kN, M = 15 kN·m constant, 8 m dans le plan fléchi, 3 m dans l'autre :
      N_cr = π²·210 000·1 053·10⁴/8 000² = 341,1 kN ; λ̄ = √(753,5/341,1) = 1,486 ; χ = 0,378 ; C_m,0 = 1 + 0,2412·0,4397 = 1,106 ;
      μ = (1 − 0,4397)/(1 − 0,3783·0,4397) = 0,672 ; C_zz = 0,778 ; k_zz = 1,106·0,672/0,5603/0,778 = 1,706 ;
      150/(0,3783·753,5) + 1,706·15/38,87 = 0,526 + 0,658 = 1,184 → 118,4 %, non conforme (79,7 % avec le N_cr de l'autre axe)."""
    s = SE.du_catalogue("CHS 168.3x6.3")
    main_ = _annexe_A_tube(s, 235.0, 150e3, 15e6, 8000.0, 3000.0)
    a = MO.verifier(imposes("CHS 168.3x6.3", dict(N=150.0, My=15.0), Ly=8.0, Lz=3.0))
    b = MO.verifier(imposes("CHS 168.3x6.3", dict(N=150.0, Mz=15.0), Ly=3.0, Lz=8.0))
    t = [max(lignes(r)[i][0] for i in ("E-661", "E-662")) for r in (a, b)]
    chk("CHS 168,3×6,3 S235, N 150, M 15 dans le plan de 8 m : 118,4 % et « nok », que le moment soit saisi M_y ou M_z (avant : 79,7 %, "
        "« ok », sous M_z)", proche(main_, 1.1845, 1e-4) and all(proche(x, main_, 1e-3) for x in t)
        and a["methodes"]["ec3"]["statut"] == b["methodes"]["ec3"]["statut"] == "nok", (main_, t))
    v = verif(b, "E-662")
    chk("sous M_z seul, (6.62) nomme M_z,Ed et k_zz (l'axe que fléchit le moment)", v["critere"] == "N_Ed/(χ_z·N_Rk/γ_M1) + k_zz·M_z,Ed/(M_z,Rk/γ_M1) ≤ 1", v["critere"])

    rnd, tubes = random.Random(20261224), ("CHS 76.1x6", "CHS 114.3x5", "CHS 168.3x6.3", "CHS 219.1x8", "CHS 323.9x8", "SHS 100x100x5", "SHS 200x200x8")
    formes = [CONSTANT, {"forme": "lineaire", "psi": 0.5}, {"forme": "lineaire", "psi": -0.6}, {"forme": "reparti", "psi": 1.0}, {"forme": "ponctuel", "psi": 1.0}]
    ecarts, baisses, egaux, n_deux = [], [], [], 0
    for k in range(300):
        p, N = rnd.choice(tubes), round(10 ** rnd.uniform(0.8, 2.6), 1)
        My, Mz = (round(10 ** rnd.uniform(-1.0, 1.5), 2) if rnd.random() < 0.8 else 0.0 for _ in range(2))
        Ly, Lz, dy, dz = round(rnd.uniform(1, 9), 2), round(rnd.uniform(1, 9), 2), rnd.choice(formes), rnd.choice(formes)
        r = MO.verifier(imposes(p, dict(N=N, My=My, Mz=Mz), dict(N=N, My=My, Mz=Mz), Ly, Lz, dy=dy, dz=dz))
        q = MO.verifier(imposes(p, dict(N=N, My=Mz, Mz=My), dict(N=N, My=Mz, Mz=My), Lz, Ly, dy=dz, dz=dy))
        L, T = lignes(r), lignes(q)
        for i in ("E-661", "E-662", "E-Nb-y", "E-Nb-z"):
            x, y = L.get(i), T.get(ECHANGE[i])
            if (x is None) != (y is None) or (x and (x[1] != y[1] or (x[0] is None) != (y[0] is None) or (x[0] is not None and not proche(x[0], y[0], 1e-6)))):
                ecarts.append((p, N, My, Mz, Ly, Lz, dy, dz, i, x, y))
        if r["methodes"]["historique"]["statut"] != q["methodes"]["historique"]["statut"]:
            ecarts.append((p, N, My, Mz, Ly, Lz, "ELS"))
        if not p.startswith("CHS") or not (My and Mz) or L.get("E-661", (None,))[0] is None:
            continue
        n_deux += 1
        t = max(L["E-661"][0], L["E-662"][0])
        for e in (dict(N=N, My=My), dict(N=N, Mz=Mz)):
            S = lignes(MO.verifier(imposes(p, e, None, Ly, Lz, dy=dy, dz=dz)))
            if max(S["E-661"][0], S["E-662"][0]) > t * (1 + 1e-9):
                baisses.append((p, N, My, Mz, Ly, Lz, dy, dz, t, S["E-661"][0], S["E-662"][0]))
        if len(egaux) < 40:                       # mêmes longueurs, mêmes diagrammes : le tube n'a pas d'axe, la résultante seule compte
            u = [lignes(MO.verifier(imposes(p, e, None, Ly, Ly, dy=dy, dz=dy))) for e in (dict(N=N, My=My, Mz=Mz), dict(N=N, My=math.hypot(My, Mz)))]
            egaux.append(all(i in u[1] and u[0][i][1] == u[1][i][1] and (u[0][i][0] is None or proche(u[0][i][0], u[1][i][0], 1e-9)) for i in u[0]))
    chk("300 tubes ronds et carrés tournés de 90° (moments, longueurs, diagrammes échangés) : mêmes taux de flambement et de (6.61)/(6.62), "
        "mêmes verdicts", not ecarts, ecarts[:3])
    chk(f"{n_deux} tubes ronds sous deux moments : jamais moins que sous un seul des deux", n_deux > 100 and not baisses, (n_deux, baisses[:3]))
    chk(f"{len(egaux)} tubes ronds à longueurs et diagrammes égaux : le taux de la résultante sur un seul axe, comme avant", len(egaux) == 40 and all(egaux), egaux)


# ================================================================== la valeur « auto » tapée
def _memes(r, q, tol=1e-9):
    """Les écarts, ligne par ligne, entre deux résultats (les deux méthodes et l'âme) : vérification, taux, statut."""
    out = []
    for bloc in ("historique", "ec3", "ame"):
        L, T = lignes(r, bloc), lignes(q, bloc)
        for i in dict.fromkeys(list(L) + list(T)):
            x, y = L.get(i), T.get(i)
            if x is None or y is None or x[1] != y[1] or (x[0] is None) != (y[0] is None) or (x[0] is not None and not proche(x[0], y[0], tol)):
                out.append((bloc, i, x, y))
    return out


def valeur_auto_tapee():
    """BARR-06, EN 1993-1-1 § 6.3.1.4 : la torsion prend la distance entre sections tenues en torsion. L_c laissé vide vaut L_z
    (sans u_z), ce que l'écran y écrit en « auto ». IPE A 300 S235, N_Ed = 849 kN, L_y = L_z = 8 m, u_z = 0,25 :
      i₀ = √(124,17² + 33,40²) = 128,58 mm ; N_cr,T = (81 000·13,109·10⁴ + π²·210 000·107 465·10⁶/8 000²)/128,58² = 852,7 kN ;
      λ̄_T = √(4 652,8·235/852 700) = 1,132 ; Φ = 1,300 ; χ (courbe b) = 0,516 ; N_b,T,Rd = 0,516·1 093,4 = 564,4 kN → 150,4 %."""
    r = MO.verifier(imposes("IPE A 300", dict(N=849.0), dict(N=600.0), 8.0, 8.0, uz=0.25))
    v = verif(r, "E-Nb-T")
    s = SE.du_catalogue("IPE A 300")
    i2 = s["iy"] ** 2 + s["iz"] ** 2
    Ncr = (81000.0 * s["It"] + math.pi ** 2 * E_ * s["Iw"] / 8000.0 ** 2) / i2
    lb = math.sqrt(s["A"] * 235.0 / Ncr)
    phi = 0.5 * (1.0 + 0.34 * (lb - 0.2) + lb * lb)
    main_ = 849e3 * (phi + math.sqrt(phi * phi - lb * lb)) / (s["A"] * 235.0)
    chk("IPE A 300 S235, N 849, 8 m, u_z 0,25, L_c vide : torsion sur 8 m, 150,4 % et « nok » (avant : sur 2 m, « ok » 95,0 %)",
        v is not None and proche(main_, 1.5044, 1e-3) and proche(v["taux"], main_, 1e-9) and v["statut"] == r["statut"] == "nok", (main_, v and v["taux"], r["statut"]))
    chk("la longueur de torsion est dite (« L_T = 8,00 m »)", any("L_T = 8,00 m" in h for h in r["methodes"]["ec3"]["hypotheses"]), r["methodes"]["ec3"]["hypotheses"])

    rnd, ecarts, n_T, n_1 = random.Random(6), [], 0, 0
    profils = ("IPE 200", "IPE A 300", "IPE 400", "IPE 600", "HEA 200", "HEA 300", "HEB 200", "HEB 300", "HEM 200", "IPE 750x173")
    for k in range(100):
        p, uz, Lz = rnd.choice(profils), rnd.choice([0.25, 0.5, 0.65, 0.8, 1.0]), rnd.choice([3.0, 5.0, 8.0, 12.0])
        e = dict(N=rnd.choice([200.0, 600.0, 1500.0]), My=rnd.choice([0.0, 0.0, 30.0]), Mz=rnd.choice([0.0, 0.0, 4.0]))
        r, u = (MO.verifier(imposes(p, e, e, Lz, Lz, uz=uz, Lc=Lc)) for Lc in (None, Lz))
        n_T += "E-Nb-T" in lignes(r)
        ecarts += [(p, uz, Lz, e) + x for x in _memes(r, u)]
        n_1 += uz == 1.0
    chk(f"100 barres en I et H, u_z de 0,25 à 1 ({n_T} où la torsion gouverne) : L_c vide et L_c tapé à sa valeur « auto » donnent le même résultat, "
        "ligne par ligne, par les deux méthodes", not ecarts and n_T >= 15 and n_1 >= 10, (n_T, n_1, ecarts[:3]))
    ecarts = []
    for k in (dict(cas=[("G", G, [q(8.0, 0, 6)], 60.0)], maintiens=[(2.0, "complet"), (4.0, "complet")]),
              dict(travees=(5.0, 4.0), cas=[("G", G, [q(9.0, 0, 9)], 40.0)], maintiens=[(2.5, "haut")]),
              dict(travees=(6.0,), debords=(0.0, 2.0), cas=[("G", G, [q(5.0, 0, 8)], 80.0)], maintiens=[(3.0, "complet")])):
        r = MO.verifier(chargee(**k))
        L = {a: {"L": r["longueurs"][a]["L"], "u": 1.0, "courbe": None} for a in ("y", "z")}
        ecarts += _memes(r, MO.verifier(chargee(flambement=L, **k)))
    chk("barre chargée : L_y et L_z vides, puis tapées à leur valeur « auto » : le même résultat", not ecarts, ecarts[:3])


# ================================================================== une charge coupée en deux, ou par travée
def _un_cas_par_travee(b):
    """La même barre, chaque charge d'exploitation saisie en un cas par travée et par débord (coupée ici, à part du moteur) ; son
    effort normal, un cas à lui."""
    ax = [b["debords"][0]]
    for t in b["travees"]:
        ax.append(round(ax[-1] + t, 9))
    bornes = sorted({0.0, *ax, round(ax[-1] + b["debords"][1], 9)})
    cas = []
    for c in b["cas"]:
        if c["nature"] != Q:
            cas.append(c)
            continue
        for k, (u, v) in enumerate(zip(bornes, bornes[1:])):
            chs = [ch for ch in c["charges"] if ch["type"] == "P" and (u <= ch["a"] < v or (v == bornes[-1] and ch["a"] == v))]
            for ch in c["charges"]:
                a, z = max(u, ch["a"]), min(v, ch.get("b") or 0.0)
                if ch["type"] == "P" or z - a <= 1e-9:
                    continue
                pente = {"q": 0.0, "tri": ch["v"] / (ch["b"] - ch["a"])}[ch["type"]]
                qa = ch["v"] if ch["type"] == "q" else pente * (a - ch["a"])                   # (triangulaire : croissante)
                chs += ([q(qa, a, z)] if qa else []) + ([{"type": "tri", "v": pente * (z - a), "a": a, "b": z, "sens": "croissante"}] if pente else [])
            if chs:
                cas.append(dict(c, nom=f"{c['nom']}{k + 1}", charges=chs, N=0.0))
        if c["N"]:
            cas.append(dict(c, nom=c["nom"] + "N", charges=[]))
    return EN.normaliser(dict(b, cas=cas))


def _extremes(r):
    """Les extrêmes publiés d'une barre chargée : M et V de chaque méthode, la flèche de service (mm)."""
    out = {}
    for k, e in r["statique"]["enveloppes"].items():
        out.update({f"{k} {g}": f(e[g]) for g, f in (("M_max", max), ("M_min", min), ("V_max", max), ("V_min", min))})
    out["flèche"] = abs(r["statique"]["fleche"]["valeur"])
    return out


def _enveloppe(r, k):
    """{abscisse: [(M haut, M bas, V haut, V bas)], à gauche puis à droite quand un diagramme y saute} de la méthode ``k`` ; un haut
    négatif ou un bas positif compte pour 0 : G seul à γ_G = 1,00, que le moteur n'écrit pas, n'y change rien de défavorable."""
    e, out = r["statique"]["enveloppes"][k], {}
    for x, M, m, V, v in zip(e["x"], e["M_max"], e["M_min"], e["V_max"], e["V_min"]):
        out.setdefault(round(x, 9), []).append((max(M, 0.0), min(m, 0.0), max(V, 0.0), min(v, 0.0)))
    return out


def _note(b):
    """Le texte de la note PDF de la barre ``b``, ses espaces réduits."""
    import pymupdf
    from api_web import note_profil as NP
    d = pymupdf.open(stream=NP.pdf(PF.normaliser(PF.etat_de([b])), {"nom": "Essai"}), filetype="pdf")
    return " ".join(" ".join(p.get_text() for p in d).split())


def travee_par_travee():
    """BARR-13, EN 1991-1-1 § 6.2.1(1)P : une charge d'exploitation est libre, placée au plus défavorable, travée par travée.
    (1) IPE 300 S235, 6 m et débord de 2 m, G = 5, Q = 15 kN/m (A) sur toute la barre. Q sur la travée seule :
      débord 1,35·5 = 6,75 kN/m → M_B = −6,75·2²/2 = −13,5 kN·m ; travée q = 6,75 + 1,5·15 = 29,25 kN/m → R_A = 29,25·3 − 13,5/6 = 85,5 kN ;
      M = R_A²/(2·q) = 85,5²/58,5 = 125,0 kN·m (d'un bloc : M_B = −58,5, R_A = 78,0, M = 104,0) → E-Mb 108,6 %, non conforme.
    (2) 3 × 6 m, G = 6, Q = 20 kN/m : Q en travées 1 et 3, M_B = −(0,1·8,1 + 0,05·30)·36 = −83,16, R_A = 38,1·3 − 83,16/6 = 100,44,
      M = 100,44²/76,2 = 132,4 kN·m ; Q en travées 1 et 2, M_B = −(0,1·8,1 + 0,11667·30)·36 = −155,2 kN·m (d'un bloc : 109,7 et −137,2)."""
    b1 = chargee(debords=(0.0, 2.0), cas=[("G", G, [q(5.0, 0, 8)]), ("Q", Q, [q(15.0, 0, 8)])], maintiens=[(3.0, "complet")])
    r = MO.verifier(b1)
    e, v = _extremes(r), verif(r, "E-Mb")
    chk("6 m + débord de 2 m, G 5, Q 15 saisie d'un bloc : M = 125,0 kN·m, E-Mb 108,6 %, « nok » (avant : 104,0 kN·m, « ok » 92,0 %)",
        proche(e["ec3 M_max"], 85.5 ** 2 / 58.5, 1e-9) and proche(v["taux"], 1.0863, 1e-3) and r["methodes"]["ec3"]["statut"] == "nok", (e, v["taux"]))
    chk("la combinaison dit ses travées : « 1,35·G + 1,5·Q (travée) »", v["combinaison"] == "1,35·G + 1,5·Q (travée)", v["combinaison"])
    b2 = chargee(travees=(6.0,) * 3, cas=[("G", G, [q(6.0, 0, 18)]), ("Q", Q, [q(20.0, 0, 18)])])
    r2 = MO.verifier(b2)
    e2 = _extremes(r2)
    chk("3 × 6 m, G 6, Q 20 d'un bloc : M = 132,4 et −155,2 kN·m (avant : 109,7 et −137,2)",
        proche(e2["ec3 M_max"], 100.44 ** 2 / 76.2, 1e-9) and proche(e2["ec3 M_min"], -(0.1 * 8.1 + 0.35 / 3.0 * 30.0) * 36.0, 1e-9), e2)
    chk("… Eurocode 3 236,2 %, méthode ELS 316,2 % (avant : 213,5 et 280,8 %)", proche(max(x[0] for x in lignes(r2).values()), 2.362, 1e-3)
        and proche(max(x[0] for x in lignes(r2, "historique").values()), 3.162, 1e-3), (lignes(r2), lignes(r2, "historique")))
    chk("les réactions d'un cas restent celles du cas entier", [x["nom"] for x in r2["statique"]["cas"]] == ["G", "Q"]
        and proche(sum(a["R"] for a in r2["statique"]["cas"][1]["reactions"]), 360.0, 1e-9), r2["statique"]["cas"])

    bloc = MO.verifier(EN.normaliser(dict(b2, combinaisons=dict(b2["combinaisons"], exploitation_bloc=True))))
    eb = _extremes(bloc)
    chk("« Q d'un bloc » coché : 109,7 et −137,2 kN·m, et les deux méthodes le disent", proche(eb["ec3 M_max"], (38.1 * 3 - 0.1 * 38.1 * 6) ** 2 / 76.2, 1e-9)
        and proche(eb["ec3 M_min"], -0.1 * 38.1 * 36, 1e-9) and all(DI.MOT_BLOC in m["hypotheses"] for m in bloc["methodes"].values())
        and not any(DI.MOT_BLOC in m["hypotheses"] for m in r2["methodes"].values()), eb)
    notes = [_note(dict(b2, combinaisons=dict(b2["combinaisons"], exploitation_bloc=x))).count(DI.MOT_BLOC) for x in (True, False)]
    chk("la note l'écrit une fois, et seulement quand la case est cochée", notes == [1, 0], notes)
    etat, vus = PF.nouvel_etat(), []
    for c, v in (("modele", "continue"), ("combinaisons/exploitation_bloc", "true"), ("modele", "appuis")):
        x = json.loads(RT.traiter(json.dumps({"module": "profil", "action": "modifier", "etat": etat, "chemin": c.split("/"), "valeur": v})))
        etat = x["etat"]
        vus.append((x["donnees"].count('data-chemin="combinaisons/exploitation_bloc"'), etat["elements"][0]["combinaisons"]["exploitation_bloc"]))
    chk("à l'écran, la case paraît seulement quand une charge d'exploitation couvre plusieurs travées", vus == [(1, False), (1, True), (0, True)], vus)

    barres = [b1, b2,
              chargee(travees=(5.0, 4.0), debords=(1.5, 0.0), cas=[("G", G, [q(4.0, 0, 10.5)], 30.0), ("Q", Q, [q(12.0, 0, 10.5), P(30.0, 4.0, ss=100.0)])], maintiens=[(4.0, "complet")]),
              chargee(travees=(4.0, 6.0, 5.0), cas=[("G", G, [q(5.0, 0, 15)]), ("Q", Q, [{"type": "tri", "v": 30.0, "a": 1.0, "b": 13.0, "sens": "croissante"}, P(40.0, 4.0, ss=100.0)])],
                      maintiens=[(2.0, "complet"), (7.0, "haut")]),
              chargee(travees=(6.0, 4.0), debords=(0.0, 1.0), cas=[("G", G, [q(5.0, 0, 11)]), ("Q", Q, [q(10.0, 2.0, 11)]), ("S", "neige", [q(6.0, 0, 11)])]),
              chargee(profil="HEA 200", travees=(3.0, 5.0, 4.0, 6.0), cas=[("G", G, [q(5.0, 0, 18)]), ("Q", Q, [q(9.0, 0, 18)])], maintiens=[(5.5, "complet")]),
              chargee(travees=(5.0, 5.0), cas=[("G", G, [q(5.0, 0, 10)]), ("Q", Q, [q(15.0, 0, 10)], 200.0)], maintiens=[(2.5, "complet"), (7.5, "complet")]),
              # (G soulage la travée par son moment et la charge par son effort normal : 1,35·G + 1,5·Q (travée) gouverne E-NM)
              chargee(debords=(0.0, 2.0), cas=[("G", G, [q(10.0, 6, 8)], 250.0), ("Q", Q, [q(15.0, 0, 8)])], maintiens=[(2.0, "complet"), (4.0, "complet")])]
    faux, plus = [], []
    for b in barres:
        r, u = MO.verifier(b), MO.verifier(_un_cas_par_travee(b))
        x, y = _extremes(r), _extremes(u)
        faux += [(b["travees"], b["debords"], k, x[k], y[k]) for k in y if abs(x[k] - y[k]) > 1e-7 * max(1.0, abs(y[k]))]
        for k in r["statique"]["enveloppes"]:
            X, Y = _enveloppe(r, k), _enveloppe(u, k)
            faux += [(b["travees"], k, a, X[a], Y[a]) for a in X if len(X[a]) == len(Y.get(a, ()))
                     and any(abs(s - t) > 1e-7 * max(1.0, abs(t)) for g, h in zip(X[a], Y[a]) for s, t in zip(g, h))]
        faux += [(b["travees"], x["nom"], x["F_Ed"], y["F_Ed"]) for x, y in zip(r["ame"]["lieux"], u["ame"]["lieux"]) if not proche(x["F_Ed"], y["F_Ed"], 1e-9)]
        for bloc_ in ("historique", "ec3", "ame"):
            X, Y = lignes(r, bloc_), lignes(u, bloc_)
            plus += [(b["travees"], bloc_, i, X.get(i), Y[i]) for i in Y if (Y[i][0] or 0) > 0.2 and (i not in X or X[i][1] != Y[i][1] or abs(X[i][0] - Y[i][0]) > 2e-3 * Y[i][0])]
        if any(r["methodes"][k]["statut"] != u["methodes"][k]["statut"] for k in r["methodes"]) or r["ame"]["statut"] != u["ame"]["statut"]:
            plus.append((b["travees"], "statut"))
    chk(f"{len(barres)} barres (débords, 2 à 4 travées, charge triangulaire à cheval sur un appui, neige, N dans Q) : Q d'un bloc et Q en un cas par travée ont les "
        "mêmes enveloppes de M et de V, abscisse par abscisse, les mêmes extrêmes, réactions et flèche", not faux, faux[:4])
    chk("… et les mêmes taux, à 0,2 % près, les mêmes verdicts", not plus, plus[:4])

    # (relecture du 24/12/2026) la flèche d'un débord sous Q et un vent, qui ne se coupe pas : la disposition défavorable changeait de signe
    # entre deux racines de M et de V. L'attendu : la méthode des déplacements, les 2ⁿ dispositions énumérées, à part du moteur
    vus, rnd, faux = [], random.Random(41), []
    for tr, db, g_, q_, w in (((4.4, 6.1), (0.0, 2.3), 5.0, 9.5, 18.2), ((6.8,), (0.0, 3.0), 0.5, 12.5, -11.8)):
        L = round(sum(tr) + sum(db), 6)
        b = chargee(travees=tr, debords=db, cas=[("G", G, [q(g_, 0, L)]), ("Q", Q, [q(q_, 0, L)]), ("W", "vent", [q(w, 0, L)])])
        vus.append(round(MO.verifier(b)["statique"]["fleche"]["rapport"], 1))
    chk("flèche au bout d'un débord sous Q et le vent : L/449,4 et L/206,5 (avant : L/468,4 et L/213,6)", vus == [449.4, 206.5], vus)
    for _ in range(14):
        tr = [round(rnd.uniform(3.0, 7.0), 1) for _k in range(rnd.choice((1, 1, 2, 3)))]
        db = (rnd.choice((0.0, 1.8)) if len(tr) < 3 else 0.0, round(rnd.uniform(1.0, 3.0), 1))         # (quatre morceaux au plus : six cas en tout)
        L = round(sum(tr) + sum(db), 6)
        nat = rnd.choice(("vent", "neige"))
        b = chargee(travees=tr, debords=db, cas=[("G", G, [q(round(rnd.uniform(0.5, 5.0), 1), 0, L)]), ("Q", Q, [q(round(rnd.uniform(3.0, 15.0), 1), 0, L)]),
                                                 ("S", nat, [q(round(rnd.uniform(2.0, 18.0), 1) * (rnd.choice((1, -1)) if nat == "vent" else 1), 0, L)])])
        x, y = (MO.verifier(b_)["statique"]["fleche"]["rapport"] for b_ in (b, _un_cas_par_travee(b)))
        if not proche(x, y, 1e-7):
            faux.append((tr, db, nat, x, y))
    chk("14 barres à débord au hasard, Q avec un vent ou une neige : la flèche de Q d'un bloc est celle de Q en un cas par travée (toutes les dispositions)", not faux, faux[:4])

    ecarts = []
    for b in barres:
        moities = [dict(c, charges=[dict(ch, v=ch["v"] / 2.0) for ch in c["charges"] for _ in range(2)]) for c in b["cas"]]
        bouts = [dict(c, charges=[x for ch in c["charges"] for x in ([dict(ch, b=(ch["a"] + ch["b"]) / 2.0), dict(ch, a=(ch["a"] + ch["b"]) / 2.0)] if ch["type"] == "q" else [ch])])
                 for c in b["cas"]]
        r = MO.verifier(b)
        ecarts += [(b["travees"],) + x for cas in (moities, bouts) for x in _memes(r, MO.verifier(EN.normaliser(dict(b, cas=cas))), 1e-6)]
    chk("une charge coupée en deux (deux moitiés de valeur, ou deux longueurs bout à bout) : le même résultat, ligne par ligne, l'âme comprise", not ecarts, ecarts[:4])

    b7 = chargee(travees=(4.0, 6.0, 5.0, 7.0, 3.0), debords=(1.0, 2.0), cas=[("G", G, [q(6.0, 0, 28)]), ("Q", Q, [q(20.0, 0, 28)])])
    n = []
    for b in (b2, b7):
        cas = DI.couper(b, b["cas"])[0]
        combs = CO.elu(cas, PA.jeu(), b["combinaisons"], DI.chercher(b, cas, ST.resoudre(b, cas, 1e4)))
        n.append((len(combs), {f for x in combs for f in x["facteurs"][1:] if f}, any(x["nom"] == "1,35·G + 1,5·Q (L1, L3)" for x in combs)))
    chk("les dispositions par superposition : 15 combinaisons pour 3 travées, moins de 40 pour 5 travées et 2 débords (255 en les énumérant), un seul γ_Q",
        n[0] == (15, {1.5}, True) and n[1][0] < 40 and n[1][1] == {1.5}, n)


# ================================================================== la barre retournée, l'ordre de la saisie
def _au_hasard(rnd):
    """Une barre au hasard : 1 à 4 travées, des débords, des charges partielles, triangulaires et ponctuelles, la neige, un effort
    normal, des maintiens d'une ou des deux semelles. Rend (la barre, sa longueur (m))."""
    tr = tuple(rnd.choice([3.0, 4.0, 5.0, 6.0]) for _ in range(rnd.choice([1, 2, 3, 4])))
    deb = (rnd.choice([0.0, 0.0, 1.0, 2.0]), rnd.choice([0.0, 0.0, 1.5]))
    L = sum(tr) + sum(deb)
    a = round(rnd.uniform(0.0, L / 2.0), 2)
    cas = [("G", G, [q(5.0, 0.0, L)], rnd.choice([0.0, 0.0, 60.0, -40.0])), ("Q", Q, [q(12.0, 0.0, L), P(rnd.choice([20.0, 50.0]), round(rnd.uniform(0.0, L), 2), ss=100.0)]),
           ("Q2", Q, [{"type": "tri", "v": 15.0, "a": a, "b": round(rnd.uniform(a + 1.0, L), 2), "sens": "croissante"}]), ("S", "neige", [q(4.0, a, L)])]
    return chargee(profil=rnd.choice(["IPE 300", "IPE 400", "HEA 200", "SHS 200x200x8"]), travees=tr, debords=deb, cas=cas[:rnd.choice([2, 3, 4])],
                   maintiens=[(round(rnd.uniform(0.2, L - 0.2), 2), rnd.choice(["complet", "haut", "bas"])) for _ in range(rnd.choice([0, 1, 2, 3]))]), L


def _bout_pour_bout(b, L):
    """La barre lue depuis son autre bout."""
    sens = {"croissante": "decroissante", "decroissante": "croissante"}
    cas = [dict(c, charges=[dict(ch, a=round(L - ch["a"], 9)) if ch["type"] == "P" else
                            dict(ch, a=round(L - ch["b"], 9), b=round(L - ch["a"], 9), **({"sens": sens[ch["sens"]]} if ch["type"] == "tri" else {})) for ch in c["charges"]])
           for c in b["cas"]]
    return EN.normaliser(dict(b, travees=b["travees"][::-1], debords=b["debords"][::-1], cas=cas, maintiens=[dict(m, x=round(L - m["x"], 9)) for m in b["maintiens"]]))


def _haut_bas(b):
    """La barre et ses charges retournées haut-bas : des charges vers le haut, sous la semelle basse, l'autre semelle tenue."""
    autre = {"haut": "bas", "bas": "haut", "complet": "complet"}
    return EN.normaliser(dict(b, cas=[dict(c, charges=[dict(ch, v=-ch["v"], niveau="bas") for ch in c["charges"]]) for c in b["cas"]],
                              maintiens=[dict(m, genre=autre[m["genre"]]) for m in b["maintiens"]]))


def barre_retournee():
    """Une barre lue depuis son autre bout, retournée haut-bas, ou dont les cas, les charges et les maintiens sont saisis dans un
    autre ordre est la même barre : chaque vérification garde son taux. (Haut-bas : les deux méthodes ; un appui posé ne retient pas
    une barre qui se soulève, l'âme n'est pas la même.)"""
    def taux(r, blocs):
        out = {}                                                    # (les lieux de l'âme se comptent de gauche à droite : le plus chargé)
        for bloc in blocs:
            for i, (t, st) in lignes(r, bloc).items():
                cle = (bloc, "A-L" + i[5:] if i.startswith("A-L") else i)
                if cle not in out or (t or 0.0) > (out[cle][0] or 0.0):
                    out[cle] = (t, st)
        return out
    rnd, faux, n = random.Random(24), [], 0
    for _ in range(12):
        b, L = _au_hasard(rnd)
        melee = dict(b, cas=[dict(c, charges=c["charges"][::-1]) for c in b["cas"][::-1]], maintiens=b["maintiens"][::-1])
        r = MO.verifier(b)
        for nom, u, blocs in (("bout pour bout", _bout_pour_bout(b, L), ("historique", "ec3", "ame")), ("haut-bas", _haut_bas(b), ("historique", "ec3")),
                              ("un autre ordre", EN.normaliser(melee), ("historique", "ec3", "ame"))):
            x, y = taux(r, blocs), taux(MO.verifier(u), blocs)
            n += len(x)
            faux += [(nom, b["profil"], b["travees"], b["debords"], i, x.get(i), y.get(i)) for i in dict.fromkeys(list(x) + list(y))
                     if i not in x or i not in y or x[i][1] != y[i][1] or (x[i][0] is None) != (y[i][0] is None) or (x[i][0] and not proche(x[i][0], y[i][0], 1e-6))]
    chk(f"12 barres au hasard (1 à 4 travées, débords, N, maintiens) lues depuis l'autre bout, retournées haut-bas, saisies dans un autre ordre : {n} taux, les mêmes",
        n > 200 and not faux, (n, len(faux), faux[:3]))


# ================================================================== une charge déplacée d'un millimètre
def _lieux(r):
    """[(nom, genre, décision, type, taux, statut)] des lieux de l'âme."""
    return [(L["nom"], L["genre"], L["decision"], L["type"], L["taux"], L["statut"]) for L in r["ame"]["lieux"]]


def _sur_appui(d, v=1000.0, profil="HEA 700", ss=100.0, ss_appui=300.0, travees=(4.0, 4.0), x=4.0, **k):
    """La poutre continue du constat : une ponctuelle ``v`` (kN) à ``d`` (m) de l'axe de l'appui du milieu, tenue à son droit."""
    return chargee(profil=profil, travees=travees, cas=[("G", G, [P(v, round(x + d, 3), ss=ss, **k)])], maintiens=[(round(x + d, 3), "complet")], ss=ss_appui, c=0.0)


PRS_MINCE = {"b1": 300.0, "t1": 12.0, "hw": 600.0, "tw": 8.0, "b2": 300.0, "t2": 12.0, "a": 5.0, "bords": "oxycoupes", "nom": None}


def _sur_prs(xs, v, ss_appui, ss=50.0):
    """PRS 300×12 / 600×8 S235, 4 + 4 m : des forces ``v`` (kN, G) posées en ``xs`` (m) sur la semelle haute, tenue au droit de chacune."""
    return chargee(travees=(4.0, 4.0), cas=[("G", G, [P(v, x, ss=ss) for x in xs])], maintiens=[(x, "complet") for x in xs], ss=ss_appui, c=0.0, prs=dict(PRS_MINCE))


def _F_Rd(kF, ss, hw, tw, b, tf, fy, fyw):
    """F_Rd (kN) de l'âme sous une force, EN 1993-1-5 § 6.2 à 6.5 (k_F : 6 au type (a), 3,5 au type (b) ; m₂ = 0,02·(h_w/t_f)²), écrite ici à
    part du moteur ; ``fy`` : la f_y de calcul de la section, ``fyw`` : celle de l'âme, dans λ̄_F."""
    ly = ss + 2 * tf * (1 + math.sqrt(b / tw + 0.02 * (hw / tf) ** 2))
    return fy * min(1.0, 0.5 / math.sqrt(ly * tw * fyw / (0.9 * kF * E_ * tw ** 3 / hw))) * ly * tw / 1e3


def charge_deplacee():
    """BARR-15, EN 1993-1-5 § 6.1(2) et figure 6.1 : une charge posée au-dessus d'un appui traverse l'âme, type (b), k_F = 3,5,
    sur la plus courte des deux longueurs chargées ; quelques centimètres n'y changent rien. HEA 700 S235, P = 1 000 kN (G) sur
    100 mm, appui sur 300 mm, F_Ed = 1 350 kN :
      F_cr = 0,9·3,5·210 000·14,5³/636 = 3 171 kN ; m₁ = 300/14,5 = 20,69 ; m₂ = 0,02·(636/27)² = 11,10 ;
      l_y = 100 + 54·(1 + √31,79) = 458,5 mm ; λ̄_F = √(458,5·14,5·235/3 171 000) = 0,702 ; χ_F = 0,5/0,702 = 0,712 ;
      F_Rd = 225·0,712·458,5·14,5 = 1 065 kN → 126,7 % : un raidisseur est dû, de 0 à (100 + 300)/2 = 200 mm de l'axe.
    Relecture du 24/12/2026. (1) Une charge qui ne couvre pas l'axe de l'appui garde son lieu, type (a) : PRS 300×12 / 600×8, 325 kN (438,8
      à l'ELU, s_s 50) à 170 mm de l'axe d'un appui de 300 mm : F_cr = 0,9·6·210 000·8³/600 = 967,7 kN ; l_y = 50 + 24·(1 + √(37,5 + 50)) =
      298,5 mm ; λ̄_F = 0,762 ; F_Rd = 235·0,657·298,5·8 = 368,5 kN → 119,1 % : un raidisseur sous ELLE — celui de l'axe ne la tient pas.
      (2) Une longueur non saisie n'exclut pas que la charge porte sur l'appui : HEA 700, 700 kN (945 à l'ELU), à la borne s_s = 0, l_y = 358,5 mm,
      F_Rd = 225·0,806·358,5·14,5 = 942 kN → 100,3 % : « s_s à saisir » à 0, 1 et 50 mm de l'axe, comme sur l'axe."""
    s = SE.du_catalogue("HEA 700")
    hw = s["h"] - 2 * s["tf"]
    Fcr = 0.9 * 3.5 * E_ * s["tw"] ** 3 / hw
    ly = 100.0 + 2 * s["tf"] * (1 + math.sqrt(s["b"] / s["tw"] + 0.02 * (hw / s["tf"]) ** 2))
    FRd = 225.0 * 0.5 / math.sqrt(ly * s["tw"] * 235.0 / Fcr) * ly * s["tw"]
    vus = {}
    for d in (0.0, 0.001, 0.05, 0.1, 0.199, -0.001, -0.05, -0.199, 0.25, 0.7):
        r = MO.verifier(_sur_appui(d))
        L = next((x for x in r["ame"]["lieux"] if x["nom"] == "Appui B"), None)
        vus[d] = (L["decision"], L["type"], round(100 * L["taux"], 1), r["ame"]["statut"], L["sans"]["eta2"], [a["message"] for a in r["ame"]["alertes"] if "proche" in a["message"]])
    chk("HEA 700, 1 000 kN sur l'appui B : type (b), 126,7 % sans raidisseur, à la main comme au moteur",
        proche(1350e3 / FRd, 1.267, 1e-3) and proche(vus[0.0][4], 1350e3 / FRd, 1e-9) and vus[0.0][:2] == ("raidisseur", "b"), (1350e3 / FRd, vus[0.0]))
    pres = [vus[d] for d in vus if abs(d) < 0.2]
    chk("de 0 à 199 mm de l'axe, des deux côtés : la même décision et le même taux, à 1 % près — l'appui et son raidisseur portent sa réaction, 1 345,1 kN à "
        "199 mm (avant : dès 1 mm, âme « ok » 96,8 %, sans raidisseur)",
        all(v[:2] == vus[0.0][:2] and v[3] == vus[0.0][3] and all(proche(v[i], vus[0.0][i], 1e-2) for i in (2, 4)) and not v[5] for v in pres), pres)
    chk("à 250 mm (les longueurs ne se recouvrent plus) : type (a), et la ligne « proche de l'appui B » ; à 700 mm (> h_w = 636), plus rien",
        vus[0.25][0] == "aucun" and vus[0.25][5] == ["Charge à 4,25 m, proche de l'appui B : choisir le type b ou prévoir un raidisseur."] and vus[0.7][5] == [], (vus[0.25], vus[0.7]))
    r = MO.verifier(_sur_appui(0.0, travees=(3.95, 4.0)))
    chk("la première portée ramenée de 4,00 à 3,95 m, la charge restée à 4,00 m : la décision reste « raidisseur » (avant : « Conforme » 94 %)",
        ("Appui B", "appui", "raidisseur", "b") in [x[:4] for x in _lieux(r)], _lieux(r))
    r = MO.verifier(_sur_appui(0.05, introduction="b"))
    chk("un mode d'introduction déclaré garde la charge à son lieu", [x[:4] for x in _lieux(r) if x[1] == "charge"] == [("Charge à 4,05 m", "charge", "raidisseur", "b")], _lieux(r))

    faux, n = [], 0
    for profil in ("IPE 300", "IPE 500", "HEA 200", "HEA 400", "HEB 200", "HEB 400"):
        for v in (60.0, 140.0, 400.0):
            a = MO.verifier(_sur_appui(0.0, v, profil, ss_appui=100.0))
            for d in (0.001, -0.001, 0.02):
                b = MO.verifier(_sur_appui(d, v, profil, ss_appui=100.0))
                n += 1
                La, Lb = ([x for x in _lieux(r_) if x[0] == "Appui B"] for r_ in (a, b))
                if a["ame"]["statut"] != b["ame"]["statut"] or [x[:4] + x[5:] for x in La] != [x[:4] + x[5:] for x in Lb] or not proche(La[0][4], Lb[0][4], 0.02 if d == 0.02 else 1e-3):
                    faux.append((profil, v, d, La, Lb, a["ame"]["statut"], b["ame"]["statut"]))
    chk(f"{n} charges déplacées de 1 et 20 mm sur un appui (six profilés, trois charges) : pour l'âme, la même décision, le même verdict, le même taux", not faux, faux[:3])


    # ---- (relecture) la charge posée sur l'appui sans en couvrir l'axe
    def tenues(r, x, ss_):
        """Un raidisseur (dû ou à décider) se trouve-t-il sous la charge en x, dans sa longueur ?"""
        return any(L["decision"] != "aucun" and abs(L["x"] - x) <= ss_ / 2e3 + 1e-6 for L in r["ame"]["lieux"])
    Fa, vus = _F_Rd(6.0, 50.0, 600.0, 8.0, 300.0, 12.0, 235.0, 235.0), {}
    for x, ss_a in ((4.17, 300.0), (3.83, 300.0), (4.27, 500.0)):
        r = MO.verifier(_sur_prs((x,), 325.0, ss_a))
        vus[x] = {L["genre"]: (L["type"], L["decision"], L["sans"]["eta2"]) for L in r["ame"]["lieux"] if L["F_Ed"] > 100.0}
    chk("PRS 600×8, 325 kN à 170 et 270 mm de l'axe d'un appui de 300 et 500 mm : 438,8 / 368,5 kN = 119,1 %, un raidisseur sous la charge, et la force "
        "transmise vérifiée à l'appui (avant : âme « ok », un seul raidisseur, sur l'axe de l'appui)", proche(438.75 / Fa, 1.1907, 1e-4)
        and all(v["charge"][:2] == ("a", "raidisseur") and proche(v["charge"][2], 438.75 / Fa, 1e-9) and v["appui"][:2] == ("b", "raidisseur") for v in vus.values()), vus)
    faux, n, rnd = [], 0, random.Random(15)
    for _ in range(40):
        p, v, ss_, ss_a, d = rnd.choice(("IPE 300", "IPE 500", "HEA 300", "HEB 200", "PRS")), rnd.uniform(0.7, 1.6), rnd.choice((40.0, 100.0)), rnd.choice((100.0, 300.0)), rnd.uniform(-0.25, 0.25)
        s_ = SE.du_catalogue(p) if p != "PRS" else {"h": 624.0, "tw": 8.0, "b": 300.0, "tf": 12.0}
        F = _F_Rd(6.0, ss_, s_["h"] - 2 * s_["tf"], s_["tw"], s_["b"], s_["tf"], 235.0, 235.0)
        x = round(4.0 + d, 3)
        r = MO.verifier(_sur_prs((x,), v * F / 1.35, ss_a, ss_) if p == "PRS" else _sur_appui(d, v * F / 1.35, p, ss_, ss_a))
        n += v > 1.02
        if v > 1.02 and not tenues(r, x, ss_):          # (à 2 % près : m₂ = 0 donne une F_Rd un peu plus petite quand λ̄_F est voisin de 0,5)
            faux.append((p, v, ss_, ss_a, x, _lieux(r)))
    chk(f"40 charges au hasard autour d'un appui, {n} au-delà de leur F_Rd seules : chacune a un raidisseur sous elle, dans sa longueur d'appui", n > 15 and not faux, faux[:3])
    # ---- (relecture) les longueurs non saisies
    F0 = _F_Rd(3.5, 0.0, hw, s["tw"], s["b"], s["tf"], 225.0, 235.0)
    vus = {(d, a_, b_): (lambda r: (r["ame"]["statut"], next(L["raison"] for L in r["ame"]["lieux"] if L["nom"] == "Appui B")))(MO.verifier(_sur_appui(d, 700.0, ss=a_, ss_appui=b_)))
           for d in (0.0, 0.001, 0.05, -0.05) for a_, b_ in ((None, None), (100.0, None), (None, 300.0))}
    pres = [MO.verifier(_sur_appui(d, 593.0, ss=None, ss_appui=None))["ame"]["statut"] for d in (0.0, 0.001, 0.05)]
    chk("HEA 700, 700 kN, une longueur d'appui non saisie : 945 / 942 kN = 100,3 % à la borne, « s_s à saisir », à 0, 1 et 50 mm de l'axe (avant, dès 1 mm : « ok », sans raidisseur)",
        proche(945.0 / F0, 1.003, 1e-3) and all(v[0] == "bloque" and v[1].startswith("Décision impossible : s_s") for v in vus.values()), vus)
    chk("… même quand la force transmise passe (593 kN, 85 %) : à la borne, le critère 6.2.1(5) ne passe pas, à 1 et 50 mm comme sur l'axe", pres == ["bloque"] * 3, pres)
    chk("… et quand c'est celle de la charge, la ligne de l'appui le dit", vus[0.001, None, 300.0][1] == "Décision impossible : s_s de la charge voisine à saisir."
        and vus[0.001, None, None][1] == "Décision impossible : s_s à saisir.", vus)
    bornes = [next(L["borne"] for L in MO.verifier(_sur_appui(0.1, 60.0, ss=a_, ss_appui=b_))["ame"]["lieux"] if L["nom"] == "Appui B") for a_, b_ in ((None, 300.0), (100.0, None))]
    chk("… comme la borne d'une force qui passe : « s_s de la charge voisine = 0 : borne prudente »",
        bornes == ["s_s de la charge voisine = 0 : borne prudente", "s_s = 0 : borne prudente"], bornes)
    r = MO.verifier(_sur_appui(0.3, 1300.0, ss=None, ss_appui=300.0))
    B = next(L for L in r["ame"]["lieux"] if L["nom"] == "Appui B")
    chk("… l'appui, 300 mm saisis, échoue déjà sous sa seule réaction (1 300 kN, type (a)) : le raidisseur est dû, la longueur de la charge voisine n'y change rien",
        B["decision"] == "raidisseur" and B["F_Ed"] > _F_Rd(6.0, 300.0, hw, s["tw"], s["b"], s["tf"], 225.0, 235.0), (B["decision"], B["raison"], B["F_Ed"]))
    faux, n = [], 0
    for _ in range(24):
        p, v, d, manque = rnd.choice(("IPE 300", "HEA 300", "HEA 700")), rnd.uniform(0.5, 1.1), rnd.choice((0.001, 0.05, 0.15, 0.3, 0.6)), rnd.choice(("charge", "appui", "les deux"))
        s_ = SE.du_catalogue(p)
        v *= _F_Rd(3.5, 0.0, s_["h"] - 2 * s_["tf"], s_["tw"], s_["b"], s_["tf"], 225.0, 235.0) / 1.35

        def barre(x_, p=p, v=v, d=d, manque=manque):
            return MO.verifier(_sur_appui(d, v, p, 100.0 if manque == "appui" else x_, 200.0 if manque == "charge" else x_))["ame"]
        if barre(None)["statut"] == "ok":
            n += 1
            faux += [(p, v, d, manque, x_) for x_ in (0.0, 60.0, 200.0, s_["h"] - 2 * s_["tf"]) if any(L["decision"] != "aucun" for L in barre(x_)["lieux"])]
    chk(f"une longueur non saisie n'est jamais plus favorable qu'une valeur saisie : {n} barres « ok » sans elle le restent pour s_s = 0, 60, 200 mm et h_w", n > 5 and not faux, faux[:4])
    r = MO.verifier(_sur_appui(0.001, 125.0, ss=None, ss_appui=None))
    c_ = next(L for L in r["ame"]["lieux"] if L["nom"] == "Appui B")["sans"]["critere"]
    F, Sf = 1.35 * 125e3, s["b"] * s["tf"] * (s["h"] - s["tf"]) / 2.0          # à un millimètre de l'axe : M ≈ 0, V ≈ F entre l'appui et la charge
    at = (F / (2 * s["tf"] * s["tw"] * 225.0)) ** 2 + 3 * (F * Sf / (s["Iy"] * s["tw"] * 225.0)) ** 2
    chk("… longueur vide, l'effort tranchant entre l'appui et la charge compte : critère 6.2.1(5) = (F/(2·t_f·t_w·f_y))² + 3·(V·S_f/(I_y·t_w·f_y))², à la main",
        proche(c_, at, 3e-3) and 3 * (F * Sf / (s["Iy"] * s["tw"] * 225.0)) ** 2 > 1e-2, (c_, at))
    # ---- (relecture) la fourche de l'appui tient la charge posée sur lui ; l'abscisse écrite est celle de la charge
    vus = {}
    for d in (0.1, 0.25):
        r = MO.verifier(chargee("HEA 700", (4.0, 4.0), [("G", G, [P(1000.0, 4.0 + d, ss=100.0)])], ss=300.0, c=0.0))
        vus[d] = next((L["decision"], L["raison"]) for L in r["ame"]["lieux"] if L["genre"] == "charge")
    chk("HEA 700, 1 000 kN, aucun maintien saisi : à 100 mm de l'axe la fourche de l'appui tient la charge ; à 250 mm, « sans maintien »",
        vus[0.1] == ("aucun", None) and vus[0.25][0] == "impossible" and "sans maintien" in vus[0.25][1], vus)
    vus = [verif(MO.verifier(_sur_appui(d, 60.0, "IPE 300", ss_appui=100.0)), "A-L01-B", "ame")["x"] for d in (0.0, 0.005)]
    chk("l'appui et la charge posée à 5 mm de son axe : l'abscisse écrite est celle qui est saisie, 4,005 m", vus == [4.0, 4.005], vus)
    # ---- (relecture) un maintien sous la longueur chargée tient la semelle
    vus = [_lieux(MO.verifier(chargee(cas=[("G", G, [P(30.0, x, ss=100.0)])], maintiens=[(3.0, "complet")])))[1][2] for x in (3.0, 3.001, 3.049, 3.051)]
    chk("IPE 300, 30 kN sur 100 mm, un maintien complet à 3,00 m : à 0, 1 et 49 mm de la charge il la tient ; à 51 mm, hors de sa longueur, non", vus == ["aucun"] * 3 + ["impossible"], vus)


# ================================================================== la méthode ELS avec C selon la norme
def _els(C, **k):
    return dict(s=1.5, C=C, deversement=k.pop("deversement", True), tolerance=False, Cd=1.0, variante="classeurs", facteur_doc=False, classe_d=None)


def section_au_premier_ordre():
    """BARR-02, NBN B 51-001 (doc p. 20-21) : C pondère l'effet du second ordre entre les bouts ; la section la plus fléchie se
    vérifie sans lui, |P|/A + M_y/W_y + M_z/W_z ≤ f_y/s = 235/1,5 = 156,7 N/mm² :
    (1) SHS 200×200×8, 6 m, G 14 kN/m : M = 14·6²/8 = 63 kN·m, W = 370,9 cm³ → 169,9 N/mm², 108,4 % (C = 0,85 : 144,4, « ok ») ;
    (2) HEB 200, M_y = 150 kN·m, ψ = −1 : 150/569,6 cm³ = 263,3 N/mm², 168,1 % (C = 0,447 : 75,2 %) ;
    (3) HEB 200, P = 400 kN, M_y = 70, ψ = −1, 3 m : 400/78,08 + 70/569,6 = 51,2 + 122,9 = 174,1 N/mm², 111,1 % (98,9 %).
    L'exemple de la doc p. 24-25 (HEA 300, 6 m, u = 1,5, P 168 kN, M 110 kN·m, C 0,85) reste conforme : 153,3 N/mm², 97,9 % ;
    sa section : 168/112,5 + 110/1 260 = 14,9 + 87,3 = 102,2 N/mm², 65,3 %."""
    inverse = {"forme": "lineaire", "psi": -1.0}
    etats = [(1.0842, chargee("SHS 200x200x8", cas=[("G", G, [q(14.0, 0, 6)])], historique=_els("norme"))),
             (1.6808, imposes("HEB 200", dict(My=210.0), dict(My=150.0), 5.0, 5.0, dy=inverse, historique=_els("norme", deversement=False))),
             (1.1114, imposes("HEB 200", dict(N=560.0, My=98.0), dict(N=400.0, My=70.0), 3.0, 3.0, dy=inverse, historique=_els("norme")))]
    vus = []
    for t, b in etats:
        r = MO.verifier(b)
        v = verif(r, "H-SEC", "historique")
        s = MO.section_de(b)
        e = dict(N=0.0, My=63.0) if b["mode"] == "chargee" else b["efforts"]["service"]
        main_ = (e["N"] * 1e3 / s["A"] + e["My"] * 1e6 / s["Wel_y"]) / (235.0 / 1.5)
        vus.append((t, main_, v and v["taux"], r["methodes"]["historique"]["statut"], r["methodes"]["historique"]["taux_max"]))
    chk("les trois états, C selon la norme : 108,4, 168,1 et 111,1 %, « nok », refaits à la main (avant : « ok » 92,2, 75,2 et 98,9 %)",
        all(proche(m, t, 1e-3) and proche(x, m, 1e-9) and s_ == "nok" and proche(tm, m, 1e-9) for t, m, x, s_, tm in vus), vus)
    doc = {"section": SE.du_catalogue("HEA 300"), "fy": 235.0, "P": 168e3, "My": 110e6, "axes": {a: {"L": 6000.0, "u": 1.5} for a in "yz"},
           "C": {"y": {"mode": "charges"}}, "deversement": {"actif": True, "Lc": 6000.0, "variante": "fascicule"}}
    r = HI.verifier(doc)
    t = {v["id"]: v["taux"] for v in r["verifications"]}
    chk("l'exemple de la doc p. 24-25 (HEA 300) reste conforme : méthode 97,9 %, section 65,3 %",
        r["statut"] == "ok" and proche(t["H-SIGMA"], 0.979, 1e-3) and proche(t["H-SEC"], 0.653, 1e-3), t)
    r = MO.verifier(imposes("HEB 200", None, dict(N=100.0, My=60.0, Vz=200.0), 3.0, 3.0, dy=inverse, historique=_els("norme")))
    s = SE.du_catalogue("HEB 200")
    sec, tau = 100e3 / s["A"] + 60e6 / s["Wel_y"], 200e3 / r["methodes"]["historique"]["grandeurs"]["A_ame"]
    v = verif(r, "H-EQ", "historique")
    chk("σ_eq prend la même contrainte : √(σ_sec² + 3·τ²)", proche(v["valeur"], math.sqrt(sec ** 2 + 3 * tau ** 2), 1e-9) and "sigma_sec" in v["formules"], (v["valeur"], sec, tau))
    chk("C = 1 : la ligne n'est pas rendue (σ la couvre)", "H-SEC" not in lignes(MO.verifier(imposes("HEB 200", None, dict(N=400.0, My=70.0), 3.0, 3.0, dy=inverse)), "historique"))

    rnd, faux, ecarts, n = random.Random(2), [], [], 0
    formes = [{"forme": "lineaire", "psi": 0.0}, {"forme": "lineaire", "psi": -1.0}, {"forme": "reparti", "psi": 1.0}, CONSTANT]
    for k in range(300):
        p = rnd.choice(("HEB 200", "IPE 300", "HEA 240", "SHS 200x200x8", "CHS 168.3x6.3", "RHS 200x100x6.3"))
        e = dict(N=rnd.choice([0.0, 0.0, 100.0, 300.0, -150.0]), My=rnd.choice([5.0, 20.0, 60.0, 90.0]), Mz=rnd.choice([0.0, 0.0, 8.0]))
        k_ = dict(Ly=3.0, Lz=3.0, dy=rnd.choice(formes), dz=rnd.choice(formes))
        dv = rnd.random() < 0.5
        r = MO.verifier(imposes(p, None, e, historique=_els("norme", deversement=dv), **k_))["methodes"]["historique"]
        s = SE.du_catalogue(p)
        t = (abs(e["N"]) * 1e3 / s["A"] + e["My"] * 1e6 / s["Wel_y"] + e["Mz"] * 1e6 / s["Wel_z"]) / (235.0 / 1.5)
        if r["statut"] == "ok" and t > 1.0 + 1e-9:
            faux.append((p, e, k_, t, r["taux_max"]))
        if e["N"] == 0.0 and not dv:
            n += 1
            u = MO.verifier(imposes(p, None, e, historique=_els("unite", deversement=False), **k_))["methodes"]["historique"]
            if u["statut"] != r["statut"] or not proche(u["taux_max"], r["taux_max"], 1e-9):
                ecarts.append((p, e, k_, u["taux_max"], r["taux_max"]))
    chk("300 barres, C selon la norme : aucune « ok » dont la section dépasse f_y/s", not faux, faux[:3])
    chk(f"{n} barres sans effort normal ni déversement : C n'a aucun effet, ni sur le taux ni sur le verdict", n > 40 and not ecarts, ecarts[:3])


# ================================================================== un PRS à âme de classe 3, en classe 2 efficace
def _W_pl_eff(bc, tc, hw, tw, bt, tt, eps):
    """W_pl,eff (mm³) d'un I soudé dont l'âme garde deux bandes de 20·ε·t_w, par l'ÉQUILIBRE des aires : l'axe neutre plastique
    cherché par dichotomie sur toute la hauteur, où qu'il tombe, puis Σ ∫|z − z_p|·dA plat par plat (aucune formule d'axe)."""
    b = 20.0 * eps * tw

    def plats(z):                                      # z depuis la face intérieure de la semelle comprimée : [(largeur, z1, z2)]
        zc = min(z, hw)
        bandes = [(tw, 0.0, zc)] if zc <= 2 * b else [(tw, 0.0, b), (tw, zc - b, zc)]
        return [(bc, -tc, 0.0)] + bandes + [(tw, zc, hw), (bt, hw, hw + tt)]

    def net(z):                                        # aire au-dessus de z moins aire au-dessous
        return sum(e * ((min(z2, z) - min(z1, z)) - (max(z2, z) - max(z1, z))) for e, z1, z2 in plats(z))
    u, v = 0.0, hw + tt
    for _ in range(200):
        m = 0.5 * (u + v)
        u, v = (m, v) if net(m) < 0 else (u, m)
    z = 0.5 * (u + v)
    return sum(e * ((max(z2, z) - z) ** 2 - (max(z1, z) - z) ** 2 + (z - min(z1, z)) ** 2 - (z - min(z2, z)) ** 2) / 2.0 for e, z1, z2 in plats(z)), z


def _prs(b1, t1, h, t, b2, t2, nuance="S235", **k):
    return dict(prs={"b1": b1, "t1": t1, "hw": h, "tw": t, "b2": b2, "t2": t2, "a": 5.0, "bords": "oxycoupes", "nom": None}, nuance=nuance, **k)


def prs_axe_dans_la_semelle():
    """BARR-04, EN 1993-1-1 § 5.5.2(11) et § 6.2.2.4 : les bandes de 20·ε·t_w s'appuient sur l'axe neutre plastique de la section
    efficace, où qu'il soit. PRS 200×20 / 500×8 / 400×30 S235, M_y,Ed = 300 kN·m : b = 20·1·8 = 160 mm ; A_c = 4 000, A_t = 12 000,
    2·b·t_w = 2 560 mm² ; A_t > A_c + 2·b·t_w : l'axe est dans la semelle tendue, à s_t = (12 000 − 4 000 − 2 560)/(2·400) = 6,8 mm ;
      W = 4 000·(500 + 6,8 + 10) + 1 280·(506,8 − 80) + 1 280·(6,8 + 80) + 400·(6,8² + 23,2²)/2 = 2 067,2 + 546,3 + 111,1 + 116,9 = 2 841,5 cm³ ;
      M_c,Rd = 2 841,5·225/10³ = 639,3 kN·m → 46,9 % (avant : 140 cm³, 952 %)."""
    r = MO.verifier(imposes("IPE 300", dict(My=300.0), dict(My=200.0), 5.0, 5.0, Lc=0.0, **_prs(200.0, 20.0, 500.0, 8.0, 400.0, 30.0)))
    G = r["methodes"]["ec3"]["grandeurs"]
    chk("PRS 200×20 / 500×8 / 400×30 S235 : W_pl,eff = 2 841,5 cm³, axe à 6,8 mm dans la semelle tendue, 46,9 % « ok » (avant : 140 cm³, 952 %)",
        proche(G["W_y"] / 1e3, 2841.5, 1e-4) and proche(G["classe_2_efficace"]["s_t"], 6.8) and proche(lignes(r)["E-My"][0], 0.469, 1e-3)
        and r["methodes"]["ec3"]["statut"] == "ok", (G["W_y"], G["classe_2_efficace"], lignes(r)))
    f = [x for x in r["methodes"]["ec3"]["calcul"] if x["gabarit"] in ("e_s_t_eff2", "e_W_pl_eff_st")]
    chk("les deux formules (s_t, W_pl,eff) redonnent le chiffre du moteur", len(f) == 2 and all(proche(FO.evaluer(x), x["resultat"], 1e-9) for x in f), f)
    r = MO.verifier(imposes("IPE 300", dict(My=1500.0), dict(My=1000.0), 5.0, 5.0, Lc=0.0, **_prs(180.0, 30.0, 410.0, 6.0, 490.0, 25.0, "S275")))
    chk("PRS 180×30 / 410×6 / 490×25 S275, M_y,Ed 1 500 kN·m : 209 %, « nok » (avant : W_pl,eff = −429 cm³, « ok » −1 318 %)",
        proche(lignes(r)["E-My"][0], 2.092, 1e-3) and r["methodes"]["ec3"]["statut"] == "nok", lignes(r))

    rnd, n, semelle, faux = random.Random(4), 0, 0, []
    while n < 500:
        d = (rnd.choice([150.0, 200.0, 250.0, 300.0]), rnd.choice([15.0, 20.0, 25.0, 30.0]), rnd.uniform(300, 1200), rnd.choice([5.0, 6.0, 8.0, 10.0, 12.0]),
             rnd.choice([150.0, 250.0, 400.0, 500.0]), rnd.choice([15.0, 20.0, 30.0, 40.0]))
        s = PR.section_prs(*d, a=5.0, bords="oxycoupes", nuance=rnd.choice(["S235", "S355"]))
        G = ES.verifier({"section": s, "nuance": s["nuance"], "MyEd": 1e8, "voilement": False})["grandeurs"]
        k = G.get("classe_2_efficace")
        if not k:
            continue
        n += 1
        semelle += k["s_t"] is not None
        W, z = _W_pl_eff(d[0], d[1], d[2], d[3], d[4], d[5], k["eps_w"])
        if not (G["W_y"] > 0 and proche(G["W_y"], W, 1e-6)) or (k["trou"] > 0 and not proche(k["z_p"], z, 1e-6)):
            faux.append((d, G["W_y"], W, k["z_p"], z))
    chk(f"500 PRS à âme de classe 3 ({semelle} dont l'axe tombe dans la semelle tendue) : W_pl,eff > 0, égal à l'équilibre plat par plat",
        semelle > 40 and not faux, (semelle, len(faux), faux[:3]))

    etat, refus = PF.nouvel_etat(), []
    for c, v in (("modele", "continue"), ("travees/0", "5"), ("travees/1", "5"), ("prs", "prs"), ("prs/b1", "600"), ("prs/b2", "600")):
        x = json.loads(RT.traiter(json.dumps({"module": "profil", "action": "modifier", "etat": etat, "chemin": c.split("/"), "valeur": v})))
        if not x["ok"]:
            refus.append((c, v, x.get("erreur")))
        etat = x.get("etat", etat)
    chk("par le routeur, poutre continue 5 + 5 m, un PRS parti de l'IPE 300 : b₁ = 600 est pris (avant : « math domain error »)",
        not refus and etat["elements"][0]["prs"]["b1"] == 600.0, refus)


# ================================================================== deux forces rapprochées, une charge courte
def forces_rapprochees():
    """BARR-08, EN 1993-1-5 § 6.3(2) : deux forces d'une même semelle dont les longueurs chargées se recouvrent se vérifient aussi
    ensemble. HEA 700, 4 + 4 m, 2 × 640 kN (864 à l'ELU, s_s 50) à 0,12 m de part et d'autre de l'appui B : l_y = 344 mm pour 240 mm
    d'écart ; ensemble, sur 240 mm : 1 728/1 588 kN = 108,8 % au type (a), 142,5 % au type (b). L'appui, qui charge l'autre
    semelle, ne les sépare pas. L'écart se mesure de force à force, jamais depuis l'axe d'un appui (relecture du 24/12/2026) : PRS
    300×12 / 600×8, 2 × 195 kN à 200 mm l'une de l'autre, la première sur la longueur d'un appui de 300 mm : ensemble, sur 250 mm, 526,5 /
    476,2 kN = 110,6 % ; l_y = 298,5 mm > 200."""
    def deux(d, ss_appui, x=4.0):
        cs = [round(x - d, 3), round(x + d, 3)]
        return MO.verifier(chargee("HEA 700", (4.0, 4.0), [("G", G, [P(640.0, a, ss=50.0) for a in cs])], maintiens=[(a, "complet") for a in cs], ss=ss_appui, c=0.0))
    r = deux(0.12, 600.0)
    B = next(L for L in r["ame"]["lieux"] if L["nom"] == "Appui B")
    RB = 2 * 864.0 * (0.97 + 3.88 * (16.0 - 3.88 ** 2) / 128.0)           # la réaction de l'appui du milieu, par les formules fermées : 1 725,7 kN
    chk("appui de 600 mm : les deux charges sont au droit de l'appui, un raidisseur est dû sous leur somme, 1 725,7 kN (avant : âme « ok » 85,6 %, sans un mot)",
        B["decision"] == "raidisseur" and proche(B["F_Ed"], RB, 1e-9) and B["sans"]["eta2"] > 1.425, (B["decision"], B["F_Ed"], RB, B["sans"]))
    chk("… et leurs forces, sur la même semelle, restent « à vérifier ensemble »", verif(r, "A-GR", "ame") is not None)
    vus = {xs: (lambda r_: (r_["ame"]["statut"], verif(r_, "A-GR", "ame") is not None))(MO.verifier(_sur_prs(xs, 195.0, 300.0)))
           for xs in ((4.17, 4.37), (4.18, 4.38), (3.83, 3.63), (4.02, 4.31), (4.02, 4.33))}
    chk("PRS 600×8, 2 × 195 kN, la première sur la longueur de l'appui : 526,5 / 476,2 kN = 110,6 % ensemble, « à vérifier ensemble » comme 10 mm plus loin (avant : "
        "« ok ») ; à 20 mm de l'axe, l'écart part de la charge (290 mm < l_y, 310 mm : rien)", proche(526.5 / _F_Rd(6.0, 250.0, 600.0, 8.0, 300.0, 12.0, 235.0, 235.0), 1.1057, 1e-4)
        and all(vus[xs] == ("non_couvert", True) for xs in ((4.17, 4.37), (4.18, 4.38), (3.83, 3.63), (4.02, 4.31))) and vus[4.02, 4.33] == ("ok", False), vus)
    gr = [verif(deux(0.12, 100.0, x), "A-GR", "ame") for x in (4.0, 2.0)]
    chk("appui de 100 mm : « à vérifier ensemble » (A-GR, non couvert), comme les mêmes charges en travée", all(v is not None and v["statut"] == "non_couvert" for v in gr), gr)
    chk("à 0,30 m de part et d'autre (600 mm d'écart, au-delà de l_y) : rien", verif(deux(0.30, 100.0), "A-GR", "ame") is None)


def charge_courte():
    """BARR-09, EN 1993-1-5 § 6 : 290 kN sur 10 cm appuient sur l'âme, qu'on les saisisse en ponctuelle (s_s 100) ou répartis.
    HEA 300 S235, 3 m, semelles tenues au milieu : F_Ed = 391,5 kN ; F_cr = 0,9·6·210 000·8,5³/262 = 2 658 kN ; l_y = 100 +
    28·(1 + √(35,29 + 7,00)) = 310,1 mm ; λ̄_F = √(310,1·8,5·235/2 658 000) = 0,483 : m₂ = 0 → l_y = 100 + 28·(1 + √35,29) = 294,3 mm,
    F_Rd = 235·294,3·8,5 = 588 kN → η₂ = 0,666 ; η₁ = 0,99 : η₂ + 0,8·η₁ = 1,46 > 1,4, un raidisseur est dû."""
    def une(ch, travees=(3.0,), x=1.5, nature=G):
        return MO.verifier(chargee("HEA 300", travees, [("G", nature, ch)], maintiens=[(x, "complet")], ss=200.0, c=50.0))
    p = une([P(290.0, 1.5, ss=100.0)])
    essais = {"répartie sur 0,10 m": [q(2900.0, 1.45, 1.55)], "coupée en deux moitiés de valeur": [q(1450.0, 1.45, 1.55), q(1450.0, 1.45, 1.55)],
              "coupée en deux longueurs": [q(2900.0, 1.45, 1.5), q(2900.0, 1.5, 1.55)]}
    vus = {k: _lieux(une(ch)) for k, ch in essais.items()}
    chk("290 kN : ponctuelle, répartie sur 0,10 m, ou coupée en deux : la même décision, « raidisseur », le même taux 87,7 % (avant, répartie : « ok » 47,5 %)",
        ("Charge à 1,50 m", "charge", "raidisseur", "a") in [x[:4] for x in _lieux(p)] and proche(verif(p, "A-L01-R", "ame")["taux"], 0.877, 1e-3)
        and all([x[:4] + x[5:] for x in v] == [x[:4] + x[5:] for x in _lieux(p)] and all(proche(a[4], b[4], 1e-3) for a, b in zip(v, _lieux(p))) for v in vus.values()), (_lieux(p), vus))
    t = une([{"type": "tri", "v": 5800.0, "a": 1.5 - 0.2 / 3.0, "b": 1.5 + 0.1 / 3.0, "sens": "croissante"}])
    d = une([{"type": "tri", "v": 5800.0, "a": 1.5 - 0.1 / 3.0, "b": 1.5 + 0.2 / 3.0, "sens": "decroissante"}])
    chk("triangulaire sur 0,10 m, croissante ou décroissante : une force à son centre de gravité (aux deux tiers, au tiers), la même décision au même endroit",
        [x[:4] for x in _lieux(t)] == [x[:4] for x in _lieux(d)] == [x[:4] for x in _lieux(p)], (_lieux(t), _lieux(d)))
    hw = 262.0
    r = [len([x for x in _lieux(une([q(290.0 / L, 1.5 - L / 2, 1.5 + L / 2)])) if x[1] == "charge"]) for L in ((hw - 1) / 1e3, (hw + 1) / 1e3)]
    chk("le seuil : plus courte que h_w = 262 mm, une force ; plus longue, une charge répartie", r == [1, 0], r)
    m = [_lieux(MO.verifier(chargee("HEA 300", (3.0, 3.0), [("G", G, [q(1.0, 0, 6)]), ("Q", Q, ch)], ss=200.0, c=50.0))) for ch in
         ([q(3000.0, 2.95, 3.05)], [P(300.0, 3.0, ss=100.0)])]
    chk("sur l'appui d'une poutre continue, coupée par la disposition travée par travée : la force entière, type (b), comme la ponctuelle",
        [x[:4] for x in m[0]] == [x[:4] for x in m[1]] and all(proche(a[4], b[4], 5e-3) for a, b in zip(*m)) and any(x[0] == "Appui B" and x[3] == "b" for x in m[0]), m)


def poids_d_un_tirant():
    """BARR-10, EN 1990 § 6.4.3.1 : le poids propre n'allège pas un tirant. HEB 300 S235, 12 m, N = −200 kN : q = 78,6·149,1·10⁻⁴ =
    1,172 kN/m, q·L = 14,06 kN ; en tête d'une barre suspendue, 200 + 1,35·14,06 = 219,0 kN ; N_t,Rd = 14 908·225/10³ = 3 354 kN →
    6,53 % (5,96 % sans le poids ; avant : 5,40 %) ; méthode ELS, 214,06/200·8,56 = 9,16 %."""
    s = SE.du_catalogue("HEB 300")
    qL = 78.6 * s["A"] * 1e-6 * 12.0
    pp = {"N": True, "M": False}
    vus = {}
    for nom, k in (("sans", {}), ("avec", dict(poids_propre_efforts=pp))):
        r = MO.verifier(imposes("HEB 300", dict(N=-200.0), dict(N=-200.0), 12.0, 12.0, **k))
        vus[nom] = (lignes(r)["E-N"][0], lignes(r, "historique")["H-SIGMA"][0])
    chk("efforts imposés, « dans P » coché : 6,53 % (Eurocode 3) et 9,16 % (ELS), à la main",
        proche(vus["avec"][0], (200.0 + 1.35 * qL) * 1e3 / (s["A"] * 225.0), 1e-9) and proche(vus["avec"][0], 0.0653, 1e-3)
        and proche(vus["avec"][1], (200.0 + qL) * 1e3 / (s["A"] * 235.0 / 1.5), 1e-9), vus)
    t = [_note(imposes("HEB 300", dict(N=-200.0), dict(N=-200.0), 12.0, 12.0, **k)) for k in ({}, dict(poids_propre_efforts=pp))]
    chk("la note écrit l'effort vérifié sous l'effort saisi : « N avec le poids propre (kN) −214,1 −219 »",
        ["avec le poids propre" in x for x in t] == [False, True] and "N avec le poids propre (kN) −214,1 −219 " in t[1], t[1][:600])
    rnd, faux = random.Random(10), []
    for k in range(40):
        p, N, L, My = rnd.choice(("HEB 300", "IPE 300", "SHS 100x100x5")), rnd.choice([-20.0, -60.0, -200.0, 60.0, 200.0]), rnd.choice([4.0, 12.0, 25.0]), rnd.choice([0.0, 5.0])
        e = dict(N=N, My=My)
        a, b = (MO.verifier(imposes(p, e, e, L, L, **x)) for x in ({}, dict(poids_propre_efforts=pp)))
        c = [("G", G, [P(5.0, L / 2)] if My else [], N)]
        d, f = (MO.verifier(chargee(p, (L,), c, position="verticale", poids_propre=x)) for x in (False, True))
        for u, v in ((a, b), (d, f)):
            for bloc in ("ec3", "historique"):
                X, Y = lignes(u, bloc), lignes(v, bloc)
                faux += [(p, N, L, My, bloc, i, X[i][0], Y.get(i)) for i in ("E-N", "H-SIGMA", "E-Nb-z", "H-N-z") if i in X and X[i][0] is not None
                         and (i not in Y or (Y[i][0] is not None and Y[i][0] < X[i][0] * (1 - 1e-12)))]
    chk("40 poteaux et tirants, dans les deux saisies (efforts imposés, barre chargée verticale) : le poids propre ne fait jamais baisser un taux", not faux, faux[:4])
    r = MO.verifier(chargee("HEB 300", (12.0,), [("G", G, [], -200.0)], position="verticale", poids_propre=True))
    chk("barre chargée verticale, −200 kN : la traction en tête, 1,35·(200 + 14,06) = 289,0 kN", proche(verif(r, "E-N")["valeur"], 1.35 * (200.0 + qL), 1e-9), verif(r, "E-N")["valeur"])


def maintiens_confondus():
    """BARR-05 et BARR-16, EN 1993-1-1 § 6.3.2.2(2) (M_cr avec les maintiens réels) : deux maintiens de la même semelle au même
    endroit en valent un ; semelle haute et semelle basse au même endroit, la section ne se déplace ni ne tourne : « complet ».
    IPE 300 S235, 6 m, G = 12 kN/m sur la semelle haute, tenue à 3,00 m : complet, M_cr = 299,8 kN·m (éléments finis de l'audit), E-Mb 63,1 %."""
    def mb(mts, **k):
        return MO.verifier(chargee(cas=[("G", G, [q(12.0, 0, 6)])], maintiens=mts, **k))
    un, deux = mb([(3.0, "haut")]), mb([(3.0, "haut"), (3.0, "haut")])
    chk("deux « semelle haute » à 3,00 m : le résultat d'un seul (avant : « ZeroDivisionError »)", not _memes(un, deux), _memes(un, deux)[:3])
    complet = mb([(3.0, "complet")])
    vus = [verif(mb(m), "E-Mb")["taux"] for m in ([(3.0, "haut"), (3.0, "bas")], [(3.0, "bas"), (3.0, "haut")], [(3.0, "complet"), (3.0, "haut")])]
    t = verif(complet, "E-Mb")["taux"]
    chk("haute et basse, dans les deux ordres, valent « complet » : 63,1 % (avant : 122,5 % ou 66,4 % selon l'ordre)",
        proche(t, 0.631, 1e-2) and all(proche(x, t, 1e-9) for x in vus), (t, vus))

    def lus(*mts):
        b = chargee(cas=[("G", G, [q(12.0, 0, 6)])])
        return [(m["x"], m["genre"], m["neglige"]) for m in EN.normaliser(dict(b, maintiens=[{"x": x, "genre": g, "neglige": n} for x, g, n in mts]))["maintiens"]]
    chk("un maintien négligé dans M_cr ne compte pas pour lui : haute comptée + basse négligée restent « haute », et « complet » hors de M_cr",
        lus((3.0, "bas", True), (3.0, "haut", False)) == [(3.0, "haut", False), (3.0, "complet", True)]
        and lus((3.0, "haut", True), (3.0, "complet", False)) == [(3.0, "complet", False)] and lus((3.0, "haut", True), (3.0, "haut", True)) == [(3.0, "haut", True)]
        and lus((4.0, "haut", False), (2.0, "bas", False)) == [(2.0, "bas", False), (4.0, "haut", False)])
    etat = PF.nouvel_etat()
    refus = []
    for c, v in (("maintiens/0/x", "3"), ("maintiens/0/genre", "haut"), ("maintiens/+", "1"), ("maintiens/0/genre", "haut"), ("maintiens/0/x", "3")):
        x = json.loads(RT.traiter(json.dumps({"module": "profil", "action": "modifier", "etat": etat, "chemin": c.split("/"), "valeur": v})))
        if not x["ok"]:
            refus.append((c, v, x.get("erreur")))
        etat = x.get("etat", etat)
    chk("par le routeur : la saisie du doublon est prise, un seul maintien reste", not refus and [(m["x"], m["genre"]) for m in etat["elements"][0]["maintiens"]] == [(3.0, "haut")],
        (refus, etat["elements"][0]["maintiens"]))


FONCTIONS = [tube_rond, valeur_auto_tapee, travee_par_travee, barre_retournee, charge_deplacee, section_au_premier_ordre, prs_axe_dans_la_semelle,
             forces_rapprochees, charge_courte, poids_d_un_tirant, maintiens_confondus]


def main(noms):
    for f in FONCTIONS:
        if not noms or f.__name__ in noms:
            print(f.__name__)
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
