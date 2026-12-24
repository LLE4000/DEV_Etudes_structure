# -*- coding: utf-8 -*-
"""Barres en acier (« Choix de profilé ») — les corrections du SECOND AUDIT (24/12/2026), une fonction par constat : l'état du
constat, refait à la main dans la docstring, ses bornes, et une relation générale balayée sur beaucoup d'états. Quatre
relations de CLASSE les réunissent, chacune vraie quelle que soit la barre : la tourner de 90° (moments, longueurs et
diagrammes échangés), taper la valeur que l'écran écrit en « auto », couper une charge en deux ou par travée, la déplacer
d'un millimètre — le verdict ne change pas.

    /usr/bin/python3.12 tests/test_audit2_barres.py            # tout
    /usr/bin/python3.12 tests/test_audit2_barres.py tube_rond  # ces fonctions-là
"""
import math
import os
import random
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.barre import entree as EN  # noqa: E402
from acier.barre import moteur as MO  # noqa: E402
from acier.barre import section as SE  # noqa: E402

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
def _memes(r, q):
    """Les écarts, ligne par ligne, entre deux résultats (les deux méthodes et l'âme) : vérification, taux, statut."""
    out = []
    for bloc in ("historique", "ec3", "ame"):
        L, T = lignes(r, bloc), lignes(q, bloc)
        for i in dict.fromkeys(list(L) + list(T)):
            x, y = L.get(i), T.get(i)
            if x is None or y is None or x[1] != y[1] or (x[0] is None) != (y[0] is None) or (x[0] is not None and not proche(x[0], y[0], 1e-9)):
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


FONCTIONS = [tube_rond, valeur_auto_tapee]


def main(noms):
    for f in FONCTIONS:
        if not noms or f.__name__ in noms:
            print(f.__name__)
            f()
    print(f"\n{len(OK)} OK, {len(KO)} ECHEC" + ("" if not KO else " : " + " ; ".join(n[:90] for n, _ in KO)))
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
