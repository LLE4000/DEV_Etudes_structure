# -*- coding: utf-8 -*-
"""Choix de profilé (« Barres en acier »), l'ÉCRAN et la NOTE — les corrections du SECOND AUDIT (24/12/2026), une fonction par
constat : l'état du constat refait à la main dans la docstring, ses bornes, et une relation générale balayée sur beaucoup
d'états. Le moteur des barres a les siennes dans tests/test_audit2_barres.py.

  torsion_els  — la méthode ELS affichée seule disait « Conforme » un I ou un H que le flambement par torsion refuse ;
  portees      — changer une portée laissait les charges à leur abscisse : elles changeaient de travée sans un mot ;
  limites      — les trous de boulons dans la barre n'étaient ni vérifiés ni dits ;
  position     — rien ne disait que l'angle d'une barre ne sert qu'au poids propre.

Chaque fonction est rejouée sous des MUTATIONS (la correction retirée en mémoire) : au moins un contrôle rougit.

    /usr/bin/python3.12 tests/test_audit2_ecran_barres.py            # tout
    /usr/bin/python3.12 tests/test_audit2_ecran_barres.py portees    # ces fonctions-là
"""
import html
import inspect
import json
import math
import os
import random
import re
import sys
import textwrap

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier.barre import entree as EN  # noqa: E402
from acier.barre import moteur as MO  # noqa: E402
from acier.barre import resultat as RE  # noqa: E402
from acier.profiles import catalogue as CAT  # noqa: E402
from api_web import note_profil_page as PG  # noqa: E402
from api_web import profil as P  # noqa: E402
from api_web import profil_mots as M  # noqa: E402
from api_web import profil_resultat as R  # noqa: E402
from api_web import profil_saisie as S  # noqa: E402
from api_web import routeur as RT  # noqa: E402

OK, KO = [], []
META = {"bureau": "Bureau", "date": "24/12/2026", "indice": "A"}


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:600]}]" if info and not cond else ""))


def texte(h):
    """Ce que l'œil lit d'un morceau de HTML : sans balises, les entités rendues, les espaces réduits."""
    return re.sub(r"[\s\u00a0\u202f\u2063]+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h))).strip()


def req(**k):
    """La requête de l'écran, par le routeur (JSON aller et retour, comme dans le navigateur)."""
    return json.loads(RT.traiter(json.dumps(dict(module="profil", **k))))


def fenetre(volets, ident):
    """La fenêtre de calcul ``ck-<ident>`` (HTML), vide si elle n'existe pas."""
    i = volets.find(f'id="ck-{ident}"')
    return "" if i < 0 else volets[i:(volets.find('<div class="flyout calcul"', i) + 1 or len(volets) + 1) - 1]


def detail(volets, ident):
    """Le détail du calcul d'une fenêtre (ses formules écrites), sans son titre ni sa bande."""
    return texte(fenetre(volets, ident).partition('<div class="ck-cols">')[2])


def cartes(h):
    """{titre d'un bloc de résultats : (sa classe, ce qu'on y lit)}."""
    return {texte(n): (cls, texte(c)) for cls, n, c in
            re.findall(r'<section class="et-bloc ([a-z]+)" data-theme="\d+">.*?<span class="n">(.*?)</span>(.*?)</section>', h, re.S)}


def imposes(profil="IPE A 300", nuance="S235", N=849.0, Ns=600.0, Ly=8.0, Lz=8.0, uz=0.25, Lc=8.0, **k):
    """Une barre aux efforts imposés (kN, m) : N de calcul, N de service, ses longueurs — par défaut, celle du constat."""
    e = P.barre_neuve("T")
    zero = {x: 0.0 for x in EN.EFFORTS}
    e.update(profil=profil, nuance=nuance, mode="efforts", Lc=Lc, efforts={"elu": dict(zero, N=N), "service": dict(zero, N=Ns)},
             flambement={"y": {"L": Ly, "u": 1.0}, "z": {"L": Lz, "u": uz}})
    e.update(k)
    return P._completer(e)


def chargee(travees=(6.0,), cas=(), maintiens=(), debords=(0.0, 0.0), profil="IPE 300", **k):
    """Une barre chargée (m, kN, kN/m), sans poids propre : ``cas`` : [[charge…]…] ; ``maintiens`` : [(x, genre)]."""
    e = P.barre_neuve("B")
    e.update(profil=profil, modele="appuis" if len(travees) == 1 else "continue", travees=list(travees), debords=list(debords), poids_propre=False,
             maintiens=[{"x": x, "genre": g} for x, g in maintiens],
             cas=[{"nom": "GQSW"[i], "nature": ("permanent", "exploitation_A", "neige", "vent")[i], "N": 0.0, "charges": [dict(c) for c in ch]}
                  for i, ch in enumerate(cas)])
    e.update(k)
    return P._completer(e)


def mutee(fonction, ancien, nouveau):
    """La fonction, une ligne de son texte changée (l'ancien texte, une seule fois), dans son module."""
    src = textwrap.dedent(inspect.getsource(fonction))
    if src.count(ancien) != 1:
        raise ValueError(f"{fonction.__name__} : le texte à muter y est {src.count(ancien)} fois : {ancien[:80]}")
    espace = {}
    exec(compile(src.replace(ancien, nouveau), fonction.__code__.co_filename, "exec"), fonction.__globals__, espace)
    return espace[fonction.__name__]


# ====================================================================== la torsion, la méthode ELS affichée seule
def torsion_a_la_main(nom, fy, L_T, alpha):
    """N_b,T,Rd (kN) d'un I laminé de classe 1 à 3 (EN 1993-1-1 § 6.3.1.4), depuis les seules valeurs du catalogue."""
    p = CAT.par_nom()[nom]
    A, i02 = p["A"] * 1e2, (p["Iy"] + p["Iz"]) / p["A"] * 1e2
    Ncr = (81000.0 * p["It"] * 1e4 + math.pi ** 2 * 210000.0 * p["Iw"] * 1e6 / (1e3 * L_T) ** 2) / i02
    lb = math.sqrt(A * fy / Ncr)
    phi = 0.5 * (1.0 + alpha * (lb - 0.2) + lb * lb)
    return min(1.0, 1.0 / (phi + math.sqrt(phi * phi - lb * lb))) * A * fy / 1e3


def note(el, impression):
    """(la page de la note, sa conclusion {verdict, état, réserves}, son bandeau (taux, dimensionnant, état))."""
    r, vrai, vu = P.calculer(el), PG.dessin_conclusion, []
    PG.dessin_conclusion = lambda c: vu.append(c)
    try:
        p = PG.page(el, r, impression, META)
    finally:
        PG.dessin_conclusion = vrai
    rv = P.vue(r, impression)
    return p, vu[0], (PG.taux_barre(rv), PG.nom_dimensionnant(rv), PG.mot_etat(rv))


def torsion_els():
    """IPE A 300 S235, N = 849 kN (calcul) et 600 kN (service), L = 8 m, axe faible tenu tous les 2 m (u_z 0,25), sections tenues
    en torsion aux seuls bouts (L_c = 8 m), « Méthode ELS » affichée seule.

        ELS, axe z-z :  P_adm = 607,2 kN ; 600 / 607,2 = 98,8 % — elle ne connaît que le flambement dans un plan
        i₀² = i_y² + i_z² = 124,17² + 33,40² = 16 534 mm²
        N_cr,T = (81 000 × 131 088 + π² × 210 000 × 1,07465·10¹¹ / 8 000²) / 16 534 = 852,7 kN
        λ̄_T = √(4 652,8 × 235 / 852 697) = 1,132 ; courbe b : Φ = 1,300 ; χ = 0,516
        N_b,T,Rd = 0,516 × 4 652,8 × 235 = 564,4 kN ; 849 / 564,4 = 150,4 %

    Avant : « Conforme, attention 99 % », le mot « torsion » nulle part. Après : la ligne de l'Eurocode 3 dans les contrôles
    complémentaires, « Non conforme 150 % ». Relation : affichée seule, la méthode ELS n'est jamais plus favorable que la torsion."""
    out = []

    def c(nom, ok, info=""):
        out.append((nom, bool(ok), info))

    el = imposes()
    main = torsion_a_la_main("IPE A 300", 235.0, 8.0, 0.34)
    ecran = req(action="calculer", etat=P.etat_de([el], 0, "historique"))
    k = cartes(ecran["resultat"])
    c(f"constat, à l'écran : N_b,T,Rd = {main:.1f} kN à la main, 150 %, « Non conforme » (avant : 99 %, « Conforme, attention »), et le "
      "résumé de la note nomme la torsion", abs(main - 564.35) < 0.05
      and (ecran["resume"]["taux"], ecran["resume"]["statut"], ecran["resume"]["gouvernant"])
      == (150, "Non conforme", "T · IPE A 300 · flambement par torsion (Eurocode 3)"), (main, ecran["resume"]))
    c("… le bloc « Contrôles complémentaires » porte la ligne, sous la norme de la torsion ; la carte ELS garde son verdict (99 %)",
      k.get("Contrôles complémentaires", ("", ""))[0] == "nok"
      and "Non conforme · 150 % NBN EN 1993-1-1 · efforts de calcul Flambement par torsion 150 % N Ed 849,0 > N b,T,Rd 564,4 kN"
      in k["Contrôles complémentaires"][1] and k["ELS"][0] == "warn" and "torsion" not in k["ELS"][1], k)
    ec3 = req(action="calculer", etat=P.etat_de([el], 0, "ec3"))
    c("… sa fenêtre de calcul écrit les mêmes formules que celle de l'Eurocode 3 (i₀ … η = 849 / 564,35 = 150,4 %)",
      detail(ecran["volets"], "a-E-Nb-T") == detail(ec3["volets"], "e-E-Nb-T") and "= 150,4 %" in detail(ecran["volets"], "a-E-Nb-T"),
      detail(ecran["volets"], "a-E-Nb-T")[:300])
    tout = texte(fenetre(ecran["volets"], "s2"))
    c("… « Tout le calcul » du bloc : la longueur L_T, la courbe et la classe ; la vue « Taux » a sa barre",
      "Flambement par torsion : L T = 8,00 m, distance entre sections tenues en torsion." in tout and "Courbes de flambement :" in tout
      and "Section de classe 3" in tout and "Flambement par torsion" in texte(next(v for v in ecran["vues"] if v["cle"] == "taux")["svg"]), tout[:300])
    p, ccl, bandeau = note(el, "historique")
    c("la note ELS seule : « BARRE NON CONFORME », dimensionnée par l'Eurocode 3 en torsion, 150,4 % ; le groupe, le récapitulatif et "
      "l'hypothèse de L_T ; la conclusion ne redit pas l'Eurocode 3 « non imprimé »",
      bandeau == ("150,4 %", "Eurocode 3 · flambement par torsion", "Non conforme") and ccl.verdict.startswith("BARRE NON CONFORME")
      and "flambement par torsion selon NBN EN 1993-1-1" in ccl.verdict and "âme" not in ccl.verdict
      and p.groupes[-1].titre == "Contrôles complémentaires (Eurocode 3)" and [b.titre for b in p.groupes[-1].blocs] == ["Flambement par torsion"]
      # (02/01/2027, la suite SUIT : celle qui décide est en tête du tableau, avec le nom de son groupe)
      and p.recap.lignes[0][1:] == ["Contrôles complémentaires · Flambement par torsion", "849 kN", "564,4 kN", "150,4 %", "NON OK"]
      and any("Flambement par torsion : LT = 8,00 m" in h for h in p.hypotheses)
      and not any("non imprimé" in str(x) for x in ccl.reserves), (bandeau, ccl, p.recap.lignes))
    posee = chargee((8.0,), [[{"type": "q", "v": 0.3, "a": 0.0, "b": 8.0}]], profil="IPE A 300", appuis={"mode": "poses", "ss": 100.0, "c": 0.0},
                    flambement={"y": {"L": None, "u": 1.0}, "z": {"L": 2.0, "u": 1.0}})
    posee["cas"][0]["N"] = 450.0
    p, ccl, _ = note(P._completer(posee), "historique")
    c("une barre chargée, posée (G : 450 kN et 0,3 kN/m ; 1,35 × 450 / 564,4 = 107,6 %) : la torsion ouvre le groupe, les lieux de l'âme et leurs "
      "vérifications la suivent ; la conclusion nomme les deux normes",
      [b.titre for b in p.groupes[-1].blocs][:3] == ["Flambement par torsion", "Lieux sous force concentrée", "Appuis A et B : âme sous la réaction"]
      and round(100 * p.groupes[-1].blocs[0].eta, 1) == 107.6 and "flambement par torsion selon NBN EN 1993-1-1, âme selon NBN EN 1993-1-5" in ccl.verdict,
      ([b.titre for b in p.groupes[-1].blocs], ccl.verdict))
    c("les deux méthodes, ou l'Eurocode 3 seul : rien ne change, le bloc de l'âme est celui du moteur",
      all(P.vue(r, i)["ame"] is r["ame"] for r in [P.calculer(el)] for i in ("deux", "ec3"))
      and "Contrôles complémentaires" not in cartes(ec3["resultat"]))
    # ---- les bornes
    sans = {"torsion tenue aussi tous les 2 m (L_c = 2 m)": imposes(Lc=2.0), "axe faible non tenu (u_z = 1)": imposes(uz=1.0),
            "traction": imposes(N=-849.0, Ns=-600.0), "tube (aucune torsion)": imposes(profil="CHS 219.1x8")}
    faux = {n: P.vue(P.calculer(e), "historique")["ame"] for n, e in sans.items()}
    c("bornes : la torsion tenue, l'axe faible non tenu, une traction, un tube — aucune ligne, le bloc de l'âme tel quel",
      all("torsion" not in a and a is P.calculer(sans[n])["ame"] for n, a in faux.items()), [n for n, a in faux.items() if "torsion" in a])
    e0 = req(action="calculer", etat=P.etat_de([imposes(N=0.0)], 0, "historique"))
    p0, ccl0, b0 = note(imposes(N=0.0), "historique")
    c("sans N de calcul (seuls les efforts de service saisis) : la ligne est « bloquée », la donnée à saisir est dite, la barre et la "
      "note « À vérifier » — jamais « Conforme »", e0["resume"]["statut"] == "À vérifier" and "Flambement par torsion bloqué N de calcul (ELU) à saisir."
      in cartes(e0["resultat"])["Contrôles complémentaires"][1] and b0[2] == "À vérifier" and ccl0.verdict.startswith("BARRE À VÉRIFIER")
      and any("Flambement par torsion : N de calcul (ELU) à saisir." in str(x) for x in ccl0.reserves), (e0["resume"], ccl0))
    # (relecture du 24/12/2026) le poids propre ajouté « dans P » donne un effort au calcul : 1,35 × 0,365 × 8 = 3,95 kN. Il n'est pas le N de
    # calcul que l'on a oublié de saisir : 3,95 / 564,4 = 0,7 % était dit « conforme » pour 600 kN en service (849 kN saisis : 151 %)
    pp = {q: imposes(N=N_, Ns=Ns_, poids_propre_efforts={"N": True, "M": False}) for q, N_, Ns_ in
          (("oublié", 0.0, 600.0), ("saisi", 849.0, 600.0), ("seul", 0.0, 0.0))}
    vus = {q: P.vue(P.calculer(e_), "historique") for q, e_ in pp.items()}
    lus = {q: (v_["statut"], ((v_["ame"].get("torsion") or {}).get("verification") or {"taux": 0.0})["taux"]) for q, v_ in vus.items()}
    ppn = note(pp["oublié"], "historique")
    c("… même quand le poids propre est ajouté « dans P » (3,95 kN) : « bloquée », jamais 0,7 % « conforme » ; N de calcul saisi : 151 % ; le poids "
      "propre seul, en service comme au calcul : vérifié",
      lus["oublié"] == (RE.BLOQUE, None) and (lus["saisi"][0], round(100 * (lus["saisi"][1] or 0.0))) == (RE.NOK, 151)
      and (lus["seul"][0], round(100 * (lus["seul"][1] or 0.0), 1)) == (RE.OK, 0.7) and ppn[1].verdict.startswith("BARRE À VÉRIFIER"), (lus, ppn[1].verdict))
    # la même règle pour les deux méthodes, dans les trois affichages (F15) : une méthode montrée dont rien n'est saisi quand l'autre a des efforts est
    # « à vérifier », poids propre ajouté ou non (avant, « Les deux », poids propre dans P : « Conforme, attention 99 % ») ; rien de saisi du tout : le
    # poids propre seul se vérifie. N 500 et 350 kN : 88,6 et 57,6 %
    niv = {}
    for q, N_, Ns_ in (("calcul oublié", 0.0, 350.0), ("service oublié", 500.0, 0.0), ("tout", 500.0, 350.0), ("rien", 0.0, 0.0)):
        for avec in (False, True):
            r_ = P.calculer(imposes(N=N_, Ns=Ns_, poids_propre_efforts={"N": avec, "M": False}))
            niv[q, avec] = "".join(P._niveau(P.vue(r_, imp)) for imp in ("deux", "ec3", "historique"))
    c("un N de calcul ou de service oublié, poids propre ajouté ou non : la méthode sans saisie est « à vérifier » partout où elle est montrée, jamais « conforme » ; "
      "tout saisi : « conforme » ; rien de saisi : « données incomplètes », ou le poids propre seul",
      all(niv["calcul oublié", a] == "vvv" and niv["service oublié", a] == "vpv" and niv["tout", a] == "ppp" for a in (False, True))
      and (niv["rien", False], niv["rien", True]) == ("nnn", "ppp"), niv)
    # une barre chargée, deux charges variables dont une d'exécution, sans ψ₀ : l'Eurocode 3 refuse, l'âme n'a rien à vérifier (« par l'âme »)
    sans_psi = chargee((8.0,), [[{"type": "q", "v": 0.3, "a": 0.0, "b": 8.0}]] + [[{"type": "q", "v": 0.05, "a": 0.0, "b": 8.0}]] * 2, profil="IPE A 300",
                       appuis={"mode": "ame", "ss": None, "c": None}, flambement={"y": {"L": None, "u": 1.0}, "z": {"L": 2.0, "u": 1.0}})
    sans_psi["cas"][0]["N"] = 380.0
    sans_psi["cas"][2]["nature"] = "execution"
    r_ = P.vue(P.calculer(P._completer(sans_psi)), "historique")
    t_ = (r_["ame"].get("torsion") or {}).get("verification") or {}
    c("l'Eurocode 3 refuse la barre (un ψ₀ à saisir) : la ligne est là, « bloquée », avec sa raison — la méthode ELS la disait « conforme »",
      r_["methodes"]["historique"]["statut"] == RE.OK and r_["statut"] == RE.BLOQUE and t_.get("statut") == RE.BLOQUE
      and t_["messages"][0].startswith("ψ₀ à fournir"), (r_["statut"], t_))
    # la liste des profilés : l'étoile (« le plus léger qui tient ») va à un profilé que l'écran dirait conforme. N de calcul oublié, la torsion de tous peut
    # gouverner (u_z = 0,25) : l'étoile allait à l'IPE A 300, que l'écran répond « à vérifier » ; axe faible libre, elle ne gouverne pas, la liste sert encore
    P._CANDIDATS.clear()

    def etoile(e_, imp):
        m = re.search(r'<button class="pk-row[^"]*\bopt\b[^"]*"[^>]*data-choix="([^"]+)"', P.selecteur(P.etat_de([e_], 0, imp), P.ROLE, ["IPE A", "IPE"]))
        return m and (m.group(1), P.vue(P.calculer(dict(e_, profil=m.group(1))), imp)["statut"])
    et = {(q, imp): etoile(e_, imp) for q, e_ in (("saisi", imposes()), ("oublié", imposes(N=0.0)), ("oublié, axe faible libre", imposes(N=0.0, uz=1.0)))
          for imp in ("historique", "deux")}
    c("la liste des profilés suit : N de calcul oublié, l'étoile ne va à aucun profilé que l'écran dirait « à vérifier » (les deux affichages) ; saisi, ou l'axe "
      "faible libre en méthode ELS seule, elle va à un profilé que l'écran dit conforme",
      et["oublié", "historique"] is None and et["oublié", "deux"] is None and all(et[k] and et[k][1] == RE.OK for k in (
          ("saisi", "historique"), ("saisi", "deux"), ("oublié, axe faible libre", "historique"))), et)
    passe = imposes(N=540.0, Ns=360.0)
    r_ = P.vue(P.calculer(passe), "historique")
    c("la torsion qui passe compte dans le taux de la barre : N 540 et 360 kN, ELS 59 %, torsion 96 % → 96 %, « Conforme, attention »",
      r_["statut"] == RE.OK and round(100 * R.taux_barre(r_)) == 96 and round(100 * r_["methodes"]["historique"]["taux_max"]) == 59
      and P._niveau(r_) == "f", (R.taux_barre(r_), P._niveau(r_)))
    prs = imposes(prs={"b1": 200.0, "t1": 15.0, "hw": 400.0, "tw": 8.0, "b2": 300.0, "t2": 20.0, "a": 4.0, "bords": "oxycoupes", "nom": None}, N=900.0, Ns=600.0)
    rp = P.vue(P.calculer(prs), "historique")
    c("un PRS monosymétrique comprimé : la flexion-torsion « non couverte » rejoint aussi le bloc, la barre est « à vérifier »",
      rp["ame"].get("torsion", {}).get("verification", {}).get("statut") == RE.NON_COUVERT and rp["statut"] == RE.NON_COUVERT, rp["ame"].get("torsion"))
    # ---- la relation générale
    rng = random.Random(17)
    noms = [n for n in P._noms(("IPE", "HEA", "HEB", "HEM")) if CAT.par_nom()[n]["tf"] <= 40.0]
    ecarts, caches, lignes, n = [], 0, 0, 0
    for i in range(260):
        L, uz = round(rng.uniform(3.0, 10.0), 1), rng.choice((1.0, 0.8, 0.65, 0.5, 0.33, 0.25))
        if i % 13:
            e = imposes(rng.choice(noms), rng.choice(("S235", "S355")), 1.0, 1.0, L, L, uz, rng.choice((L, L, round(uz * L, 3))))
            h = P.calculer(e)["methodes"]["historique"]
            Ns = round(rng.uniform(0.6, 1.0) / h["taux_max"], 1)
            e["efforts"]["service"]["N"], e["efforts"]["elu"]["N"] = Ns, round(1.4 * Ns, 1)
        else:                                    # une barre chargée : la torsion vient d'une combinaison, l'âme a ses appuis
            e = chargee((L,), [[{"type": "q", "v": 0.5, "a": 0.0, "b": L}]], profil=rng.choice(noms),
                        flambement={"y": {"L": None, "u": 1.0}, "z": {"L": round(L * uz, 3), "u": 1.0}},
                        appuis={"mode": "poses", "ss": 100.0, "c": 50.0})
            e["cas"][0]["N"] = round(rng.uniform(200.0, 900.0), 1)
        r = P.calculer(e)
        v, t = P.vue(r, "historique"), next((x for x in r["methodes"]["ec3"]["verifications"] if x["id"] == "E-Nb-T"), None)
        els = r["methodes"]["historique"]
        n += 1
        lignes += t is not None
        caches += t is not None and els["statut"] == r["ame"]["statut"] == RE.OK and t["statut"] == RE.NOK
        T = v["ame"].get("torsion")
        juste = (T is None and v["ame"] is r["ame"]) if t is None else (
            T is not None and T["verification"] is t and v["ame"]["verifications"] == [t] + r["ame"]["verifications"]
            and v["statut"] == RE.pire_statut([els["statut"], r["ame"]["statut"], t["statut"]])
            and R.taux_barre(v) >= max(els["taux_max"] or 0.0, t["taux"]) - 1e-12
            and len({f["cle"] for f in v["ame"]["calcul"]}) == len(v["ame"]["calcul"]))
        if not juste:
            ecarts.append((e["profil"], L, uz, v["statut"], t and t["taux"]))
    c(f"{n} I et H tirés au sort (efforts imposés et barres chargées) : la ligne est là quand, et seulement quand, l'Eurocode 3 la rend "
      f"({lignes} fois), à son taux ; {caches} étaient dits « conformes » par la méthode ELS seule, la torsion les refuse", not ecarts and caches >= 20, ecarts[:4])
    return out


MUTATIONS_TORSION = (
    ("le poids propre compte pour un effort saisi", MO, "bloquer_sans_efforts", (' and any(saisis[k].values())', "")),
    ("l'oubli n'est dit qu'avec les deux méthodes", P, "vue", ('if "methodes" in r:', 'if "methodes" in r and len(garde) == 2:')),
    ("la torsion n'est pas jointe à la méthode ELS affichée seule", P, "vue", ('if garde == ("historique",):', "if False:")),
    ("la ligne bloquée sans N de calcul oubliée", P, "_torsion_non_verifiee", ('elif b["mode"] == "efforts" and', "elif False and")),
    ("le poids propre pris pour le N de calcul", P, "_avec_torsion",
     ("    v = _torsion_non_verifiee(r)\n", "    v = None if any(x[\"id\"] == M.TORSION_EC3 for x in ec[\"verifications\"]) else _torsion_non_verifiee(r)\n")),
    ("l'Eurocode 3 refusé : la torsion tue", P, "_torsion_non_verifiee", ('if ec.get("refus"):', "if False:")),
    ("la liste des profilés ne sait pas ce que l'écran dirait", P, "_statut_vu", ('([vue(r, impression)["statut"]] if impression else [])', "[]")),
    ("une torsion qui passe ne compte pas dans le taux de la barre", R, "pire", ('elif t.get("taux") is not None:', "elif False:")),
    ("les formules de la torsion ne suivent pas sa ligne", P, "_avec_torsion", ('calcul=[par[k] for k in v["formules"]] + a["calcul"]', 'calcul=a["calcul"]')),
)


# ====================================================================== les charges suivent leur travée
# Une barre DITE par ce qui porte chaque objet, et non par des abscisses : « < » et « > » (ses deux bouts), ("appui", j), ("seg", k, s)
# — à s mètres de l'appui gauche de la travée k, ou de l'appui de son débord ("g" à gauche, "d" à droite). Changer une portée ne
# change que les longueurs : la barre écrite d'emblée avec les nouvelles est ce que l'écran doit rendre.
OBJETS = ("P", "P", "C", "q", "q", "tri", "mt", "mt", "mt", "pt", "pt", "N")


def _ref(rng, g, Ls, d):
    k = rng.choice(list(range(len(Ls))) + (["g"] if g else []) + (["d"] if d else []))
    sort = rng.random()
    if sort < 0.2:
        return ("appui", rng.randrange(len(Ls) + 1))
    if sort < 0.35 and k in ("g", "d"):
        return "<" if k == "g" else ">"
    return ("seg", k, round(rng.uniform(0.1, 0.8) * (g if k == "g" else d if k == "d" else Ls[k]), 3))


def _x(ref, g, Ls, d):
    """L'abscisse (m) d'une position sur la barre de débords ``g``, ``d`` et de travées ``Ls``."""
    if ref in ("<", ">"):
        return 0.0 if ref == "<" else g + sum(Ls) + d
    if ref[0] == "appui":
        return g + sum(Ls[:ref[1]])
    return g - ref[2] if ref[1] == "g" else g + sum(Ls) + ref[2] if ref[1] == "d" else g + sum(Ls[:ref[1]]) + ref[2]


def _barre_dite(rng):
    """(débord gauche, travées, débord droit, [(sorte, position(s))…]) au hasard ; toujours une répartie sur toute la barre."""
    g, d = (round(rng.uniform(0.5, 2.0), 1) if rng.random() < 0.5 else 0.0 for _ in range(2))
    Ls = [round(rng.uniform(3.0, 7.0), 1) for _ in range(rng.choice((1, 2, 3, 4)))]
    n, objets = len(Ls), [("q", "<", ">")]
    for sorte in OBJETS:
        a = _ref(rng, g, Ls, d)
        if sorte in ("q", "tri"):
            a, b = sorted((a, _ref(rng, g, Ls, d)), key=lambda z: _x(z, g, Ls, d))
            if _x(b, g, Ls, d) - _x(a, g, Ls, d) > 0.05:
                # une répartie qui part du bout de la barre, ou y va, le dit ; celle qui part du dernier appui est dans le débord droit
                a = "<" if a == ("appui", 0) and not g else ("seg", "d", 0.0) if a == ("appui", n) else a
                objets.append((sorte, a, ">" if b == ("appui", n) and not d else b))
        elif sorte != "N" or 0.0 < _x(a, g, Ls, d) < g + sum(Ls) + d:
            objets.append((sorte, a))
    return g, Ls, d, objets


def _poser(g, Ls, d, objets):
    """La barre de l'écran que dit une description (None : un objet parti) ; la valeur d'une charge est son rang, qui la nomme."""
    def x(ref):
        return round(_x(ref, g, Ls, d), 6)
    chs = [dict({"type": o[0], "v": float(i + 1), "a": x(o[1])}, **({"b": x(o[2])} if len(o) == 3 else {}))
           for i, o in enumerate(objets) if o and o[0] in ("P", "C", "q", "tri")]
    e = chargee(Ls, [chs[:4], chs[4:]], [(x(o[1]), "haut") for o in objets if o and o[0] == "mt"], (g, d),
                points=[x(o[1]) for o in objets if o and o[0] == "pt"])
    coupe = next((x(o[1]) for o in objets if o and o[0] == "N"), None)
    if coupe is not None:                        # 10 kN jusqu'à la coupe, 20 kN au-delà
        e["cas"][0]["N_troncons"] = [t for t, long in (({"x2": coupe, "N": 10.0}, coupe), ({"x2": x(">"), "N": 20.0}, x(">") - coupe)) if long > 1e-5]
        e["cas"][0]["N_troncons"][-1]["x2"] = x(">")
    return P._completer(e)


def _lu(el):
    """Ce que porte une barre, rangé pour se comparer : charges par valeur, maintiens, points, tronçons de N."""
    return ({ch["v"]: (round(ch["a"], 5), round(ch["b"], 5) if "b" in ch else None) for c in el["cas"] for ch in c["charges"]},
            sorted({round(m["x"], 5) for m in el["maintiens"]}), sorted({round(z, 5) for z in el["points"]}),
            [(round(t["x2"], 5), t["N"]) for t in el["cas"][0].get("N_troncons") or []])


def _retirer(objets, i):
    """La description sans la travée ``i`` : ce qu'elle portait part avec elle, ses deux appuis n'en font plus qu'un."""
    def ref(z):
        if z in ("<", ">"):
            return z
        if z[0] == "appui":
            return ("appui", z[1] - (z[1] > i))
        return z if z[1] in ("g", "d") else None if z[1] == i else ("seg", z[1] - (z[1] > i), z[2])
    out = []
    for o in objets:
        zs = [ref(z) for z in o[1:]]
        if o[0] in ("q", "tri", "N"):            # coupée là où la travée était
            zs = [z or ("appui", i) for z in zs]
        out.append(None if None in zs or (len(zs) == 2 and zs[0] == zs[1]) else (o[0], *zs))
    return out


def _bouge(o, o1, avant, apres):
    """L'objet a-t-il changé de place SUR la barre (sa distance à l'appui A) ? Un bout de répartie sur un appui, ou au bout de la
    barre, le suit en silence — comme la charge qui couvre toute la barre."""
    if o1 is None:
        return True
    for j, z in enumerate(o[1:]):
        muet = o[0] in ("q", "tri", "N") and (z in ("<", ">") or (z[0] == "appui" and (j == 1 or o[0] == "N")))
        if not muet and abs((_x(o1[1 + j], *apres) - apres[0]) - (_x(z, *avant) - avant[0])) > 1e-6:
            return True
    return False


def portees():
    """Continue 5 + 5 m, P = 60 kN (G) au milieu de la travée 2 (x = 7,50 m), q = 15 kN/m (Q) sur la travée 2, un maintien en 7,50 m ;
    travée 1 portée à 7 m. Si tout reste où il était SUR la barre : P à 9,50 m, q de 7 à 12 m, le maintien à 9,50 m.

        6.10 : P_d = 1,35 × 60 = 81 kN ; q_d = 1,5 × 15 = 22,5 kN/m
        trois moments : 2·M_B·(7 + 5) = −(22,5 × 5³/4 + 3 × 81 × 5²/8) = −1 462,5  →  M_B = −60,94 kN·m
        au milieu de la travée 2 : 81 × 5/4 + 22,5 × 5²/8 − 60,94/2 = 171,56 − 30,47 = 141,1 kN·m ; 110,7 %, « Non conforme »

    Avant : P restait à 7,50 m, à 0,50 m de l'appui B : 63 kN·m, 79,6 %, « Conforme », sans un mot. Débord droit de 2 m ajouté à la
    barre neuve de 6 m (IPE 300, G et Q de 5 kN/m de 0 au bout) : M à l'appui = −(1,35 × (5 + 0,422) + 1,5 × 5) × 2²/2 = −29,6 kN·m
    (avant : le débord restait nu, −1,1). La relation : une barre dite par ses travées (chaque position, à sa distance de l'appui
    qui la porte) puis changée donne la même que la barre écrite d'emblée."""
    out = []

    def c(nom, ok, info=""):
        out.append((nom, bool(ok), info))

    def saisir(el, chemin, valeur):
        """(la barre après la saisie, le mot dit : « message » ou « info », le résultat de l'Eurocode 3)"""
        x = req(action="modifier", etat=P.etat_de([el]), chemin=chemin.split("/"), valeur=valeur)
        return x["etat"]["elements"][0], x.get("message"), x.get("info")

    def env(el):
        r = P.calculer(P._completer(el))
        e = r["statique"]["enveloppes"]["ec3"]
        return round(max(e["M_max"]), 1), round(min(e["M_min"]), 1), r["methodes"]["ec3"]["statut"], round(100 * (r["methodes"]["ec3"]["taux_max"] or 0.0), 1)

    cont = chargee((5.0, 5.0), [[{"type": "P", "v": 60.0, "a": 7.5}], [{"type": "q", "v": 15.0, "a": 5.0, "b": 10.0}]], [(7.5, "complet")])
    b, msg, info = saisir(cont, "travees/0", "7")
    c("constat (b), la travée 1 portée à 7 m : P à 9,50 m, q de 7 à 12 m, le maintien à 9,50 m ; 141,1 kN·m, 110,7 %, « nok » (avant : 79,6 %, "
      "« ok ») ; « Charges et maintiens de la travée 2 décalés de 2,00 m. »",
      (b["cas"][0]["charges"][0]["a"], b["cas"][1]["charges"][0]["a"], b["cas"][1]["charges"][0]["b"], b["maintiens"][0]["x"]) == (9.5, 7.0, 12.0, 9.5)
      and env(b)[0] == 141.1 and env(b)[2:] == ("nok", 110.7) and msg is None
      and info == "Charges et maintiens de la travée 2 décalés de 2,00\u00a0m.", (b["cas"], b["maintiens"], env(b), msg, info))
    un = P._completer(dict(chargee((4.0, 5.0, 5.0), [[{"type": "P", "v": 60.0, "a": 6.5}]]),
                           appuis={"mode": "poses", "ss": 100.0, "c": 0.0, "detail": [{"ss": 100.0 * (i + 1), "torsion": "fourche"} for i in range(4)]}))
    ss = {i: [a["ss"] for a in saisir(un, f"travees/{i}/-", "1")[0]["appuis"]["detail"]] for i in range(3)}
    b, msg, info = saisir(un, "travees/0/-", "1")
    c("constat (c), une travée retirée : la première part avec l'appui A (s_s 200, 300, 400 ; avant : 100, 200, 300), les autres avec leur appui "
      "droit ; P reste au milieu de sa travée ; « Travée 1 retirée ; charges suivantes décalées de −4,00 m. »",
      ss == {0: [200.0, 300.0, 400.0], 1: [100.0, 200.0, 400.0], 2: [100.0, 200.0, 300.0]} and b["cas"][0]["charges"][0]["a"] == 2.5
      and info == "Travée 1 retirée ; charges suivantes décalées de −4,00\u00a0m.", (ss, b["cas"][0]["charges"], info))
    b, msg, info = saisir(un, "travees/1/-", "1")
    c("… la travée qui porte la charge : « Travée 2 retirée avec ses charges. »", b["cas"][0]["charges"] == [] and info == "Travée 2 retirée avec ses charges.",
      (b["cas"], msg, info))
    neuve = P.barre_neuve("B")
    d1, g1 = saisir(neuve, "debords/1", "2")[0], saisir(neuve, "debords/0", "2")[0]
    c("constat (d), un débord de 2 m ajouté à la barre neuve : les charges qui couvraient la barre la couvrent encore (0 à 8 m), −29,6 kN·m à "
      "l'appui (avant : −1,1) ; à gauche comme à droite, par symétrie",
      all([(ch["a"], ch["b"]) for k in b_["cas"] for ch in k["charges"]] == [(0.0, 8.0)] * 2 for b_ in (d1, g1)) and env(d1)[:2] == env(g1)[:2] and env(d1)[1] == -29.6,
      (env(d1), env(g1)))
    sur = chargee((4.0, 5.0), [[{"type": "P", "v": 1000.0, "a": 4.0, "ss": 200.0}]], profil="HEA 700")
    b, msg, info = saisir(sur, "travees/0", "3,95")
    c("une charge posée sur un appui y reste (HEA 700, 1 000 kN sur l'appui B, première portée 4,00 → 3,95 m : elle est à 3,95 m, aucun moment)",
      b["cas"][0]["charges"][0]["a"] == 3.95 and env(b)[:2] == (0.0, 0.0) and info == "Charges de la travée 2 décalées de −0,05\u00a0m.", (env(b), info))
    con = P._completer(dict(chargee((2.0,), [[{"type": "P", "v": 40.0, "a": 2.0}, {"type": "q", "v": 5.0, "a": 0.0, "b": 2.0}]]), modele="console"))
    b, msg, info = saisir(con, "travees/0", "3")
    c("la console n'est pas concernée : une force garde son abscisse (2,00 m de l'encastrement), une répartie qui allait au bout la suit",
      [(x["a"], x.get("b")) for x in b["cas"][0]["charges"]] == [(2.0, None), (0.0, 3.0)] and msg is None and info is None, (b["cas"], msg, info))
    court = chargee((5.0, 5.0), [[{"type": "P", "v": 9.0, "a": 4.5}, {"type": "q", "v": 5.0, "a": 4.2, "b": 5.0}, {"type": "P", "v": 8.0, "a": 6.0}]],
                    [(4.8, "haut"), (7.0, "haut")])
    b, msg, info = saisir(court, "travees/0", "4")
    c("une travée raccourcie : ce qu'elle ne contient plus est ramené à son bout ou ôté, et c'est dit comme avant ; le reste suit",
      [(x["v"], x["a"]) for x in b["cas"][0]["charges"]] == [(9.0, 4.0), (8.0, 5.0)] and [m_["x"] for m_ in b["maintiens"]] == [6.0]
      and msg == "Charges et maintiens ramenés dans la barre. Charges et maintiens de la travée 2 décalés de −1,00\u00a0m.", (b["cas"], b["maintiens"], msg))
    bout = chargee((6.0,), [[{"type": "P", "v": 9.0, "a": 8.0}, {"type": "P", "v": 7.0, "a": 6.5}]], debords=(0.0, 2.0))
    b, msg, info = saisir(bout, "debords/1", "3")
    c("au bout d'un débord allongé : ce qui était au bout y reste (8 → 9 m), ce qui était à 0,50 m de l'appui aussi ; une ligne le dit",
      [x["a"] for x in b["cas"][0]["charges"]] == [9.0, 6.5] and info == "Charges du débord droit décalées de 1,00\u00a0m.", (b["cas"], info))
    b, msg, info = saisir(chargee((5.0, 4.0), [[{"type": "P", "v": 9.0, "a": 9.5}]], debords=(0.0, 1.0)), "modele", "appuis")
    c("le modèle passé de « continue » à « deux appuis » : la charge du débord droit reste sur son débord (9,50 → 5,50 m)",
      b["cas"][0]["charges"][0]["a"] == 5.5, (b["travees"], b["cas"]))
    nt = [{"x2": 6.0, "N": 100.0}, {"x2": 10.0, "N": 50.0}]
    for mod, quoi in (("appuis", "sur deux appuis"), ("console", "en console")):
        e = P._completer(dict(chargee((10.0,), [[]]), modele=mod))
        e["cas"][0]["N_troncons"] = [dict(t) for t in nt]
        b = saisir(P._completer(e), "travees/0", "5")[0]
        c(f"N par tronçon (100 kN jusqu'à 6 m, 50 kN au-delà), une barre {quoi} ramenée de 10 à 5 m : 100 kN partout (avant : 50)",
          b["cas"][0]["N_troncons"] == [{"x2": 5.0, "N": 100.0}], b["cas"][0]["N_troncons"])
    # ---- la relation générale
    rng, faux, muets, n = random.Random(7), [], [], 0
    while n < 400:
        g, Ls, d, objets = _barre_dite(rng)
        op, i = rng.choice(("portée", "portée", "retirer", "ajouter", "gauche", "droite")), rng.randrange(len(Ls))
        apres, obj1 = [g, list(Ls), d], objets
        if op == "portée":                       # (0,85 : au-delà de la position la plus lointaine, 0,8·L — rien ne sort de la travée)
            geste = (["travees", str(i)], round(Ls[i] * rng.uniform(0.85, 1.4), 2))
            apres[1][i] = geste[1]
        elif op == "retirer" and len(Ls) > 2:
            geste, obj1 = (["travees", str(i), "-"], "1"), _retirer(objets, i)
            del apres[1][i]
        elif op == "ajouter" and 1 < len(Ls) < 4:
            geste = (["travees", "+"], "1")
            apres[1].append(Ls[-1])
        elif op in ("gauche", "droite"):
            k = 0 if op == "gauche" else 2
            geste = (["debords", str(k // 2)], round(rng.uniform(0.85, 2.0) * (apres[k] or 1.0), 2))
            apres[k] = geste[1]
        else:
            continue
        n += 1
        el = _poser(g, Ls, d, objets)
        mot = P._appliquer(el, *geste, {})
        vu, vrai = _lu(EN.normaliser(el)), _lu(_poser(*apres, obj1))
        if vu != vrai:
            faux.append((geste, (g, Ls, d), [(a, b_) for a, b_ in zip(vu, vrai) if a != b_][:1], objets))
        if (mot is not None) != any(_bouge(a, b_, (g, Ls, d), apres) for a, b_ in zip(objets, obj1)):
            muets.append((geste, (g, Ls, d), mot, objets))
    c(f"{n} barres tirées au sort (une à quatre travées, débords, forces, couples, réparties, maintiens, points, N par tronçon), une portée "
      "changée, une travée ajoutée ou retirée, un débord changé : la même barre que si on l'écrivait d'emblée", not faux, faux[:2])
    c("… et la ligne qui le dit est là quand, et seulement quand, une charge, un maintien ou un point a bougé", not muets, muets[:2])
    return out


MUTATIONS_PORTEES = (
    ("les charges restent à leur abscisse", P, "_suivre", ("y = b1 - (b0 - x) if k == 0 else a1 + (x - a0)", "y = x")),
    ("une charge sur un appui ne le suit pas", P, "_suivre", ("y, k = X1[j], j + 1", "y, k = x, j + 1")),
    ("le débord ajouté reste nu", P, "_suivre", ("(0.0, 0) if gauche else (L1, n)", "(0.0, 0) if gauche else (min(L0, L1), n)")),
    ("le décalage n'est pas dit", P, "_suivre", ('return f"{RAMENES} {suite}".rstrip() if sortis else C.Info(suite)', "return RAMENES if sortis else None")),
    ("l'appui retiré est le dernier, pas le sien", P, "_appliquer", ("[i + 1 if i else 0:i + 2 if i else 1]", "[99:]")),
    ("N par tronçon : le premier tronçon ôté à la place du dernier", P, "_troncons",
     ("[dict(t, x2=min(t[\"x2\"], L)) for t in nt[:-1]]", "[dict(t) for t in nt[:-1] if t[\"x2\"] < L - 1e-9]")),
)


# ====================================================================== ce que le module ne vérifie pas
def limites():
    """IPE 300 S355 tendu, N = −1 850 kN, attache à quatre trous de 22 mm dans les semelles (la barre ne les saisit pas) :

        A_net = 5 381 − 4 × 22 × 10,7 = 4 440 mm² ; N_u,Rd = 0,9 × 4 440 × 470 / 1,25 = 1 502 kN ; 1 850 / 1 502 = 123 %

    quand le module écrit 1 850 / N_pl,Rd = 97 %, « Conforme ». Décision : le dire, dans la note et à l'écran ; aucune saisie de plus."""
    out = []

    def c(nom, ok, info=""):
        out.append((nom, bool(ok), info))

    # (réunion du 24/12/2026, le contrôle SUIT : la phrase tient sur une ligne de la note — huit lignes d'hypothèses au plus, tests/test_note_a3.py)
    trous = "trous (section nette), traînage de cisaillement"
    tirant = imposes("IPE 300", "S355", -1850.0, -1200.0, uz=1.0)
    ecran = req(action="calculer", etat=P.etat_de([tirant]))
    tout = {k: texte(fenetre(ecran["volets"], k)) for k in ("s1", "s2")}
    p, _, _ = note(tirant, "deux")
    c("un tirant (97 %, « Conforme ») : la note et « Tout le calcul » des deux méthodes disent les trous (section nette) et le traînage de cisaillement "
      "parmi ce qui n'est pas vérifié", all("Non vérifiés : " in t and trous in t for t in tout.values()) and ecran["resume"]["taux"] == 97
      and any(h.startswith("Non vérifiés : " + trous) for h in p.hypotheses), (p.hypotheses[-1], tout["s1"][-300:]))
    bandes = {n: (PG.non_verifies(e), texte(R._non_verifies(e))) for n, e in
              (("I", imposes()), ("U", imposes(profil="UPE 200")), ("L", imposes(profil="L 100x100x10")), ("tube", imposes(profil="CHS 219.1x8")))}
    c("un U ou une cornière, que la seule méthode ELS vérifie au flambement plan : la flexion-torsion est dite aussi ; un I et un tube, non",
      {n for n, (a, b) in bandes.items() if "flexion-torsion" in a and "flexion-torsion" in b} == {"U", "L"}
      and not any("flexion-torsion" in a + b for n, (a, b) in bandes.items() if n in ("I", "tube")), bandes)
    c("l'écran et la note écrivent la même phrase, sans ce que la barre ne laisse pas croire couvert (les tassements : une continue seulement)",
      all(b == texte(M.sub(a)) and "tassements" not in a for a, b in bandes.values())
      and "tassements" in PG.non_verifies(chargee((5.0, 5.0), [[]])) and "tassements" in texte(R._non_verifies(chargee((5.0, 5.0), [[]]))), bandes["I"])
    # (relecture du 24/12/2026) la torsion suppose les maintiens de l'axe faible au milieu de l'âme. Fixés sur une semelle, a = (297 − 9,2)/2 = 143,9 mm :
    #   N_cr = [π²·E·(I_z·a² + I_w)/L² + G·I_t]/(i₀² + a²) = [π² × 210 000 × (519·10⁴ × 143,9² + 107 465·10⁶)/8 000² + 81 000 × 13,109·10⁴]/(16 534 + 20 707)
    #        = 472 kN au lieu de 852,7 ; N_b,Rd = 365,5 kN, 849 kN : 232 % au lieu de 150 % (EN 1993-1-1, annexe BB.3.3.1)
    p_ = CAT.par_nom()["IPE A 300"]
    a2, i02 = ((p_["h"] - p_["tf"]) / 2) ** 2, (p_["Iy"] + p_["Iz"]) / p_["A"] * 1e2
    Ncr = (math.pi ** 2 * 210000.0 * (p_["Iz"] * 1e4 * a2 + p_["Iw"] * 1e6) / 8000.0 ** 2 + 81000.0 * p_["It"] * 1e4) / (i02 + a2)

    def tapee(Lz, uz=1.0, N=300.0, **k):
        e_ = chargee((8.0,), [[]], profil="IPE A 300", flambement={"y": {"L": None, "u": 1.0}, "z": {"L": Lz, "u": uz}}, **k)
        e_["cas"][0]["N"] = N
        return P._completer(e_)
    # (L_c vide : la torsion prend L_z sans u_z, que L_z soit la longueur de la barre ou l'écart de ses maintiens — la barre, elle, va jusqu'à L_y)
    oui = {"u_z 0,25 (L_c 8 m)": imposes(), "u_z 0,5, L_c vide": imposes(uz=0.5, Lc=None), "L_y 8 m, L_z 2 m, L_c vide": imposes(Lz=2.0, uz=1.0, Lc=None),
           "axe faible tenu partout (L_z = 0), L_c vide": imposes(Lz=0.0, uz=1.0, Lc=None), "barre chargée, L_z 2 m tapé": tapee(2.0),
           "barre chargée, u_z 0,5": tapee(None, 0.5)}
    non = {"u_z 1": imposes(uz=1.0), "u_z 1, L_c vide": imposes(uz=1.0, Lc=None), "l'axe fort plus court (L_y 2 m, L_z 8 m), L_c vide": imposes(Ly=2.0, uz=1.0, Lc=None),
           "torsion tenue aux mêmes points (L_c 2 m)": imposes(Lc=2.0), "tirant": imposes(N=-849.0, Ns=-600.0), "tube": imposes(profil="CHS 219.1x8"),
           "barre chargée, longueurs automatiques": tapee(None), "un maintien « semelle haute » posé (il ne raccourcit pas l'axe faible)": tapee(
               None, maintiens=[(4.0, "haut")]), "sans compression": tapee(2.0, N=0.0)}
    semelle = "Non vérifiés : une seule semelle tenue (annexe BB.3.3.1) ; "
    c("un I ou un H comprimé dont on raccourcit l'axe faible par une saisie : la note et « Tout le calcul » disent qu'il est supposé tenu au milieu de "
      "l'âme (sur une seule semelle : 472 kN au lieu de 853) ; ailleurs, rien",
      abs(Ncr / 1e3 - 472.0) < 0.1 and all(PG.non_verifies(e_).startswith(semelle) and texte(R._non_verifies(e_)).startswith(semelle) for e_ in oui.values())
      and not any("semelle tenue" in PG.non_verifies(e_) for e_ in non.values()),
      (Ncr, [q for q, e_ in oui.items() if not PG.non_verifies(e_).startswith(semelle)], [q for q, e_ in non.items() if "semelle tenue" in PG.non_verifies(e_)]))
    # (relecture du 24/12/2026) la même barre, 849 kN, vérifiée en torsion sur 2 m au lieu de 8 : 95 % au lieu de 150 %, et rien ne disait cette longueur. La
    # phrase attendue est celle que le moteur écrit pour L_c = 8 m, avec la longueur qu'il a prise
    dit8 = next(h for h in P.calculer(imposes())["methodes"]["ec3"]["hypotheses"] if h.startswith("Flambement par torsion"))
    dit2, dit4, dit0 = dit8.replace("8,00", "2,00"), dit8.replace("8,00", "4,00"), "Flambement par torsion : L_T = 0, sections tenues en torsion en continu, non vérifié."
    attendu = {"L_c 2 m": (imposes(Lc=2.0), dit2), "L_c = 0": (imposes(Lc=0.0), dit2), "L_c vide, L_z 2 m": (imposes(Lz=2.0, uz=1.0, Lc=None), dit2),
               "L_z = 0, L_c vide": (imposes(Lz=0.0, uz=1.0, Lc=None), dit0), "L_c 8 m, le moteur la dit": (imposes(), dit8),
               "L_c 4 m, L_z 3 m : la torsion ne gouverne pas, aucune ligne en ELS seule": (imposes(N=650.0, Ns=460.0, Lz=3.0, uz=1.0, Lc=4.0), dit4),
               "axe faible libre": (imposes(uz=1.0), None), "tirant": (imposes(N=-849.0, Ns=-600.0, Lc=2.0), None), "tube": (imposes(profil="CHS 219.1x8", Lc=2.0), None),
               "barre chargée, maintien complet": (tapee(None, maintiens=[(4.0, "complet")]), None)}
    lus = {}
    for q, (e_, _) in attendu.items():
        for imp in ("deux", "ec3", "historique"):
            t_ = texte(req(action="calculer", etat=P.etat_de([e_], 0, imp))["volets"])
            lus[q, imp] = ([d for d in (dit8, dit4, dit2, dit0) for _n in range(t_.count(texte(M.sub(d))))], [h for h in note(e_, imp)[0].hypotheses if "par torsion :" in h])
    faux = {k: v for k, v in lus.items() if v != (([], []) if attendu[k[0]][1] is None else ([attendu[k[0]][1]], [PG.notation("Eurocode 3 — " + attendu[k[0]][1])]))}
    c("la longueur de torsion plus courte que la barre (L_c 4 m, 2 m, 0, ou vide devant L_z 2 m) est dite, une fois, à l'écran et dans la note, aux trois affichages ; "
      "un axe faible libre, un tirant, un tube, une barre chargée : rien de plus", dit8 != dit2 and not faux, faux)
    # ---- la relation générale : la longueur que le moteur a prise, plus courte que la barre, est écrite une fois et une seule ; sinon, au plus une fois
    rng, tues, n = random.Random(29), [], 0
    for _i in range(70):
        Ly, Lz, uz, Lc = rng.choice((4.0, 8.0)), rng.choice((0.0, 2.0, 3.0, 8.0)), rng.choice((1.0, 0.5, 0.25)), rng.choice((None, 0.0, 1.5, 4.0, 8.0, 9.0))
        e_ = imposes(rng.choice(("IPE A 300", "HEB 200", "HEA 300")), "S235", rng.choice((0.0, 300.0)), rng.choice((0.0, 200.0)), Ly, Lz, uz, Lc,
                     poids_propre_efforts={"N": rng.random() < 0.3, "M": False})
        r_ = P.calculer(e_)
        T_ = ((r_["methodes"]["ec3"].get("grandeurs") or {}).get("flambement") or {}).get("T")
        LT_ = T_["Lcr"] / 1e3 if T_ else 0.0
        courte = any(x["N"] > 0 for x in e_["efforts"].values()) and LT_ < max(Ly, Lz, Lc or 0.0) - 1e-9
        for imp in ("deux", "ec3", "historique"):
            h_ = [h for h in PG.hypotheses(e_, P.vue(r_, imp)) if "par torsion : LT" in h]
            n += courte
            if len(h_) > 1 or (courte and (not h_ or (f"LT = {M.m(LT_)} m" if LT_ else "LT = 0,") not in h_[0])):
                tues.append((Ly, Lz, uz, Lc, e_["efforts"]["elu"]["N"], imp, LT_, h_))
    c(f"70 barres comprimées tirées au sort (L_y, L_z, u_z, L_c, un N oublié, le poids propre dans P), trois affichages : une longueur de torsion plus courte que "
      f"la barre ({n} fois) est écrite une fois, à sa valeur ; jamais deux", n > 60 and not tues, tues[:4])
    return out


MUTATIONS_LIMITES = (
    ("la section nette n'est pas dite", M, "LIMITES", None),
    ("« Tout le calcul » sans ce que le module ne vérifie pas", R, "volets", ("tout + _combinaisons(x) + info, _non_verifies(el))", "tout + _combinaisons(x) + info)")),
    ("la barre tenue sur une seule semelle n'est pas dite", M, "axe_faible_raccourci", ("return comprimee and", "return False and")),
    ("L_c vide : L_z n'est comparée qu'à elle-même", M, "axe_faible_raccourci", ('max(y["L"] or 0.0, z["L"] or 0.0)', '(z["L"] or 0.0)')),
    ("la longueur de torsion plus courte que la barre n'est pas dite", P, "_avec_longueur_de_torsion", ("if LT < barre - 1e-9 else v", "if False else v")),
    ("l'Eurocode 3 la dit, la méthode ELS affichée seule ne montre pas l'Eurocode 3", P, "_avec_longueur_de_torsion",
     ('for x in v["methodes"].values()', 'for x in r["methodes"].values()')),
)


# ====================================================================== la position de la barre
def position():
    """IPE 300, 8 m, maintien à 4 m, barre inclinée de 60° ; un cas permanent, q = 10 kN/m saisi, poids propre g = 0,422 kN/m.

        M_Ed = 1,35·(q + g·cos 60°)·L²/8 = 1,35 × (10 + 0,211) × 8 = 110,3 kN·m : q reste perpendiculaire à la barre
        N_Ed = 1,35·g·L·sin 60° = 1,35 × 0,422 × 8 × 0,866 = 3,95 kN en tout, le seul poids propre

    Le calcul est un choix du bureau : il ne change pas. L'écran le dit sous « Position »."""
    out = []

    def c(nom, ok, info=""):
        out.append((nom, bool(ok), info))

    mot = ("L'angle ne sert qu'au poids propre. Les charges saisies restent perpendiculaires à la barre ; leur effort normal se saisit dans N.")
    dit, M_q = {}, {}
    for pos in ("horizontale", "inclinee", "verticale"):
        e = chargee((8.0,), [[{"type": "q", "v": 10.0, "a": 0.0, "b": 8.0}]], [(4.0, "complet")], poids_propre=True, position=pos,
                    **({"angle": 60.0} if pos == "inclinee" else {}))
        x = req(action="calculer", etat=P.etat_de([e]))
        dit[pos] = texte(x["donnees"]).count(mot)
        r = P.calculer(e)
        fM, _ = {"horizontale": (1.0, 0), "inclinee": (0.5, 0), "verticale": (0.0, 0)}[pos]
        M_q[pos] = max(r["statique"]["enveloppes"]["ec3"]["M_max"]) - 1.35 * fM * r["poids_propre"] * 8.0
    c("la ligne est là, une fois, quand la barre est inclinée ou verticale ; pas quand elle est horizontale", dit == {"horizontale": 0, "inclinee": 1, "verticale": 1}, dit)
    c("sans poids propre, le champ « Position » n'est pas offert, la ligne non plus",
      mot not in texte(S.formulaire(chargee((8.0,), [[]], position="inclinee", angle=60.0), None)))
    c("le moment des charges saisies ne change pas avec l'angle : 1,35 × 10 × 8²/8 = 108,0 kN·m dans les trois positions",
      all(abs(m - 108.0) < 1e-6 for m in M_q.values()), M_q)
    return out


MUTATIONS_POSITION = (("la ligne sous « Position » oubliée", S, "_rubrique_barre", ('if el["position"] != "horizontale":', "if False:")),)

PARTIES = {"torsion_els": (torsion_els, MUTATIONS_TORSION), "portees": (portees, MUTATIONS_PORTEES), "limites": (limites, MUTATIONS_LIMITES),
           "position": (position, MUTATIONS_POSITION)}


def main():
    demandees = [a for a in sys.argv[1:] if a in PARTIES] or list(PARTIES)
    for nom in demandees:
        f, mutations = PARTIES[nom]
        print(f"=== {nom}")
        for x in f():
            chk(*x)
        for quoi, module, attribut, textes in mutations:
            vrai = getattr(module, attribut)
            try:
                setattr(module, attribut, tuple(t for t in vrai if "section nette" not in t) if textes is None else mutee(vrai, *textes))
                try:
                    rouges = [n for n, ok, _ in f() if not ok]
                except Exception as err:  # noqa: BLE001 — une mutation qui fait planter un contrôle le fait rougir
                    rouges = [f"exception {type(err).__name__}: {err}"]
            except ValueError as err:                # (le texte à muter n'y est plus : la mutation ne mute rien)
                chk(f"mutation : {quoi}", False, err)
                continue
            finally:
                setattr(module, attribut, vrai)
            chk(f"mutation : {quoi} → {len(rouges)} contrôle(s) rougissent", rouges, "aucun")
    print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
    return 1 if KO else 0


if __name__ == "__main__":
    sys.exit(main())
