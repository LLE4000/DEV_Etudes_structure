# -*- coding: utf-8 -*-
"""Instantané d'un résultat du moteur, dans la forme du corrigé de référence.

``instantane(R)`` reproduit la fonction ``snap`` de l'oracle Node
(``outils/oracle_double_corniere.js``) : mêmes clés, mêmes conventions
(valeurs non finies écrites « Infinity » / « -Infinity » / « NaN »). C'est
l'objet comparé par les tests de parité — et un format d'échange commode
(JSON) pour rejouer un calcul hors interface.

Les ÉCARTS NOMMÉS (``materiau_du_corrige`` pour le matériau, ``lu_par_le_site``
pour le vocabulaire, ``corrige_lu`` pour les noms des saisies) sont les seules différences admises avec le corrigé.

Ce fichier n'est pas une suite (pas de « test_ » devant son nom) : c'est l'appui des suites qui rejouent le corrigé.
(27/12/2026, migration vers le seul site, étape 3) Il vivait dans le paquet du moteur
(``acier/assemblages/poutre_poutre/doubles_cornieres/parite.py``) alors que SEULS des tests le chargeaient : il est
rangé avec eux, le site n'expédie plus ce code.
"""
import math
import re

from acier.assemblages import materiau as MT
from acier.ecriture import signe
from acier.profiles.designation import ecrite
from api_web.routeur import RENOMMAGES

# (lot DH, étape 4, P8) LES ÉCARTS NOMMÉS DU VOCABULAIRE, comme celui du matériau (``materiau_du_corrige``). Le corrigé
# garde le vocabulaire de l'outil de référence ; le site écrit « la méthode » où il écrivait « l'outil » (K2.6, décision
# Q3 a : un repère interne retiré, le sens gardé), la valeur d'une pince écrite avec le signe « − » (T2, l'écrivain
# commun ``acier.ecriture.signe`` : « Valeur actuelle −165,0 mm », le corrigé « -165,0 » — les autres nombres négatifs
# des textes du moteur gardent le trait d'union, comme le corrigé) et, dans un texte ÉCRIT (l'export texte), la
# désignation d'une cornière par l'écrivain commun (K4.7 : « L100x100x10 » → « L100×100×10 » ; le moteur garde la clé,
# comme le corrigé).
# La parité lit le corrigé et l'oracle avec ces écarts, et SEULEMENT eux : toute autre différence reste un écart.
VOCABULAIRE_K26 = (("hypothèse de l'outil", "hypothèse de la méthode"), ("vérifiée par l'outil", "vérifiée par la méthode"),
                   ("interprétation de l'outil", "interprétation de la méthode"),
                   ("domaine de l'outil", "domaine de la méthode"))
_DESIGNATION = re.compile(r"\bL\d+(?:[.,]\d+)?x\d+(?:[.,]\d+)?x\d+(?:[.,]\d+)?\b")
_PINCE = re.compile(r"(?<=Valeur actuelle )-\d+(?:,\d+)?")      # la valeur d'une pince (T2), et elle seule
# (lot DH, étape 5, E3 — nommé à la réunion du 26/12/2026 : la parité l'a TROUVÉ, l'écart n'avait pas été nommé) LES EFFORTS
# DU TRONÇON EN T : le site écrit chaque effort avec son unité (« FT,1 = 236 kN ; FT,2 = 513 kN ; FT,3 = 847 kN » — une valeur
# porte son unité), le corrigé une seule unité pour les trois (« FT,1 = 236 ; FT,2 = 513 ; FT,3 = 847 kN »). Seules les
# VALEURS se lisent ainsi : la formule de la même ligne (« FT,1 = (8n − 2ew)·Mpl/… ; FT,2 = … ») n'est pas touchée.
_EFFORT_T = re.compile(r"(?<=FT,[12] = )(-?\d[\d,]*)(?= ; FT,[23] = )")     # « -913 » compris : un tronçon dégénéré


# (étape 4-B, 29/12/2026) LES NOMS DES SAISIES, écart NOMMÉ comme les précédents. Le corrigé — et la page HTML que rejoue
# l'oracle — gardent les noms de l'outil de référence (« nu_P », « prof_S », « g_M2 », « classe ») ; le site les a renommés
# (une grandeur, un nom : docs/site/MIGRATION_ETAPE_4.md § 7). La table est celle du routeur, la SEULE : une saisie qu'elle
# ne nomme pas garde son nom des deux côtés.
NOMS_DU_SITE = {a.rsplit("/", 1)[1]: n for a, n in RENOMMAGES["assemblages"].items() if a.count("/") == 3}
NOMS_DU_CORRIGE = {n: a for a, n in NOMS_DU_SITE.items()}


def saisies(u, noms=NOMS_DU_SITE):
    """Des saisies sous d'autres NOMS, les valeurs intactes : celles du corrigé sous les noms du site (par défaut), ou
    celles du site sous les noms du corrigé (``NOMS_DU_CORRIGE`` : ce qu'on envoie à la page HTML de l'oracle)."""
    return {noms.get(k, k): v for k, v in u.items()}


def corrige_lu(ref):
    """Le corrigé (le fichier entier), ou la réponse de l'oracle (une liste de cas), relu sous les noms du site : ses
    saisies (``valeurs_par_defaut``, ``inputs`` de chaque cas) et les champs que NOMMENT ses alertes. Rien d'autre ne
    change — ni une valeur, ni un texte."""
    if isinstance(ref, dict):
        ref["valeurs_par_defaut"] = saisies(ref["valeurs_par_defaut"])
    for c in ref["cas"] if isinstance(ref, dict) else ref:
        c["inputs"] = saisies(c["inputs"])
        for al in c["attendu"]["alertes"]:
            al["champs"] = [NOMS_DU_SITE.get(k, k) for k in al["champs"]]
    return ref


def lu_par_le_site(x, ecrit=False):
    """Une valeur du corrigé (ou de l'oracle) lue avec les écarts NOMMÉS du vocabulaire du site : « l'outil » → « la
    méthode » (K2.6), le signe « − » de la valeur d'une pince (T2) et l'unité de chaque effort du tronçon en T (E3)
    partout ; avec ``ecrit`` (un texte écrit : l'export
    texte), la désignation d'une cornière par l'écrivain commun (K4.7). Récursif sur les dictionnaires et les listes ;
    seules les chaînes changent."""
    if isinstance(x, str):
        if ecrit:
            x = _DESIGNATION.sub(lambda m: ecrite(m.group(0)), x)
        x = _PINCE.sub(lambda m: signe(m.group(0)), x)
        x = _EFFORT_T.sub(r"\1 kN", x)
        for a, b in VOCABULAIRE_K26:
            x = x.replace(a, b)
        return x
    if isinstance(x, dict):
        return {k: lu_par_le_site(v, ecrit) for k, v in x.items()}
    if isinstance(x, list):
        return [lu_par_le_site(v, ecrit) for v in x]
    return x


def num(v):
    """Nombre non fini → chaîne, comme dans le JSON de référence."""
    if isinstance(v, float) and not math.isfinite(v):
        if math.isnan(v):
            return "NaN"
        return "Infinity" if v > 0 else "-Infinity"
    return v


def _scalaire(v):
    return isinstance(v, (bool, int, float, str))


def _ligne_predim(r):
    prop = None
    if r.prop:
        prop = dict(reqs=[list(x) for x in r.prop.reqs], treq=num(r.prop.treq), tC=r.prop.tC,
                    gA=r.prop.gA, legreq=num(r.prop.legreq), leg=r.prop.leg, rC=r.prop.rC)
    return dict(boulon=r.b["n"], n=r.n, e1=r.e1, p1=r.p1, e2=r.e2, Lc=r.Lc, geom=r.geom,
                eta=num(r.eta), etas={k: num(v) for k, v in r.e.items()}, ok=r.ok,
                score=r.score, prop=prop)


def instantane(R, lignes_predim=True):
    """Le résultat ``R`` sous la forme ``attendu`` du corrigé de référence."""
    sc = {k: num(v) for k, v in R.items() if _scalaire(v)}
    p = R.pd
    pd = dict(boulon=p.boulon, n=p.n, e1=p.e1, p1=p.p1, e2=p.e2, LC=p.LC, eta=num(p.eta),
              treq=num(p.treq), tC=p.tC, gA=p.gA, legreq=num(p.legreq), leg=p.leg, rC=p.rC,
              found=p.found, hav=num(p.hav), msg=p.msg,
              reqs=[[x[0], num(x[1])] for x in p.reqs])
    if lignes_predim:
        pd["lignes"] = [_ligne_predim(r) for r in p.rows]
    return dict(
        scalaires=sc, statut=R.statut, verified=R.verified, eta_max=num(R.eta_max),
        gouvernante=R.gov.key if R.gov else None,
        verifications=[dict(key=c.key, active=c.active, Ed=num(c.Ed), Rd=num(c.Rd),
                            eta=num(c.eta), ok=c.ok, vals=c.vals) for c in R.checks],
        alertes=[dict(id=a.id, bloquant=a.block, message=a.msg, explication=a.why,
                      champs=list(a.fields), cotes=list(a.dims), elements=list(a.elems))
                 for a in R.alerts],
        tableau_3_3=[dict(libelle=x.lab, valeur=num(x.val), min=num(x.min),
                          max=num(x.max) if x.max is not None else None, ok=x.ok)
                     for x in R.dist],
        efforts_boulons_S=[dict(i=b.i, j=b.j, x=num(b.x), y=num(b.y), fx=num(b.fx),
                                fz=num(b.fz), f=num(b.f)) for b in R.tabS],
        efforts_boulons_P=[dict(i=b.i, j=b.j, x=num(b.x), y=num(b.y), fx=num(b.fx),
                                fz=num(b.fz), f=num(b.f)) for b in R.tabP],
        predim=pd)


def comparer(attendu, obtenu, tol=1e-9, chemin=""):
    """Compare deux instantanés : écart relatif ≤ ``tol`` sur les nombres,
    égalité stricte sur les booléens, chaînes, None. Retourne
    ``(nombre_de_grandeurs_comparées, [écarts])`` ; une clé ``lignes`` absente
    du corrigé est ignorée (le JSON ne la fournit que pour certains cas)."""
    n = 0
    ecarts = []

    def rec(a, b, path):
        nonlocal n
        if isinstance(a, dict) and isinstance(b, dict):
            for k in a:
                if k not in b:
                    ecarts.append(f"{path}.{k} : absent du résultat")
                    continue
                rec(a[k], b[k], f"{path}.{k}")
            for k in b:
                if k not in a and not (k == "lignes"):
                    ecarts.append(f"{path}.{k} : en trop dans le résultat")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                ecarts.append(f"{path} : {len(a)} éléments attendus, {len(b)} obtenus")
                return
            for i, (x, y) in enumerate(zip(a, b)):
                rec(x, y, f"{path}[{i}]")
        else:
            n += 1
            if a is None and b in ("Infinity", "-Infinity", "NaN"):
                # l'oracle ne convertit en chaîne que les grandeurs de premier
                # niveau ; un nombre non fini IMBRIQUÉ (etas, reqs, efforts par
                # boulon) sort de JSON.stringify comme null : même valeur
                return
            if isinstance(a, bool) or isinstance(b, bool):
                if a is not b:
                    ecarts.append(f"{path} : {a!r} attendu, {b!r} obtenu")
            elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if a != b:
                    d = abs(a - b) / max(abs(a), abs(b), 1e-300)
                    if d > tol:
                        ecarts.append(f"{path} : {a!r} attendu, {b!r} obtenu (écart relatif {d:.2e})")
            elif a != b:
                ecarts.append(f"{path} : {a!r} attendu, {b!r} obtenu")

    rec(attendu, obtenu, chemin)
    return n, ecarts


def materiau_du_corrige(ref):
    """Le matériau du CORRIGÉ de référence : sa table « bibliotheques.aciers » (f_y et f_u de l'EN 1993-1-1
    tableau 3.1, sans épaisseur), à passer à ``moteur.compute(u, materiau=…)``. Le corrigé reste figé ; la parité
    compare des FORMULES. L'écart de matériau avec la table belge du site (NBN EN 1993-1-1 ANB:2018 3.2.1(1),
    tableau 3.3 ANB) est nommé et testé (tests/test_assemblages_bibliotheques.py)."""
    m = MT.fixe({a["n"]: (a["fy"], a["fu"]) for a in ref["bibliotheques"]["aciers"]})
    # … et ses FORMULES : le moteur n'applique pas les corrections du 25/11/2026 quand il rejoue le corrigé
    # (``moteur.compute`` : ``cor``) — la parité continue de valider tout ce qui n'a pas changé ; ce qui a changé est
    # mesuré contre l'ancien résultat dans tests/test_assemblages_corrections.py
    m.formules_du_corrige = True
    return m
