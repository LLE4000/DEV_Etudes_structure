# -*- coding: utf-8 -*-
"""Le TRONC COMMUN des quatre gardes de classe des notes (lot DH, G1) : le corpus, le juge de la garde, son registre —
le même chemin pour les suites et pour l'outil qui écrit les registres (``ecrire_registres.py``).

Chaque suite (``tests/test_<garde>.py``) :
1. assure le corpus (``corpus.assurer`` : généré une fois sous l'empreinte du code, puis lu) ;
2. juge chaque document (le juge de la garde, ``juge_*.py``) ;
3. compare ses fautes au registre : aucune faute nouvelle, aucune entrée qui ne se reproduit plus, un registre qui n'a
   pas grandi — au plus le plus bas versé depuis sa (re)création (``registre.grandit``, lu par git) ;
4. garde le CORPUS lui-même (``tests/donnees/registres/corpus_notes.json``, constat de relecture du 16/12/2026) : chaque
   document attendu est là (un document PERDU — une suite qui plante à mi-chemin, un crochet qui fait refuser une note —
   rougit), chaque refus est un refus attendu, chaque suite source a fini avec le code 0 sous la sonde, aucune suite
   source n'a chargé un fichier hors de la clé du corpus, aucune note faite par une source n'échappe au corpus, les cas
   de référence de TOUS les modules sont joués ;
5. dit les comptes, par motif et par correction du plan."""
import collections
import os
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ICI))

from outils_notes import corpus as CO  # noqa: E402
from outils_notes import registre as RG  # noqa: E402
from outils_notes import juge_coupures, juge_dessins, juge_point, juge_sans_taux  # noqa: E402

JUGES = {"coupures_notes": juge_coupures, "textes_dessins": juge_dessins, "sans_taux_valeurs": juge_sans_taux,
         "point_decimal_notes": juge_point}


CORPUS = os.path.join(os.path.dirname(ICI), "donnees", "registres", "corpus_notes.json")


def fautes(nom, m, sortes=None):
    """Les fautes de la garde ``nom`` sur tout le corpus : [(document, motif, texte, page, correction, genre, origine
    [, lu])] — « lu » (le contexte tel quel, chiffres compris) pour les gardes qui identifient une faute par son contexte
    dans son texte entier (le point, les notes sans les taux : ``texte_entier``) ; ``sortes`` (un Counter) reçoit d'où
    vient chacun de ces textes entiers."""
    J = JUGES[nom]
    out = []
    avec = {}
    docs = list(CO.documents(m))
    if nom == "sans_taux_valeurs":
        avec = {d.meta["entree"]: d for d in docs if d.meta.get("sans") is False}
    for d in docs:
        a = avec.get(d.meta["entree"]) if (nom == "sans_taux_valeurs" and d.meta.get("sans")) else None
        fs = J.fautes(d, a) if nom == "sans_taux_valeurs" else J.fautes(d)
        for motif, texte, page, ou in fs:
            if nom == "point_decimal_notes":
                corr = J.correction(d, motif, texte, ou)
            else:
                corr = J.correction(d, motif)
            f = (d.id, motif, texte, page, corr, d.meta.get("genre"), d.meta.get("origine"))
            if isinstance(ou, dict) and "lu" in ou:
                f += (ou["lu"],)
                if sortes is not None:
                    sortes[ou.get("sorte")] += 1
            out.append(f)
        for x in (d, a):                                 # (la lecture d'un document n'est gardée que le temps de le juger)
            if x is not None:
                x._rel = x._lec = None
    return out, docs


def sources_vides(docs):
    """Les sources du corpus qui n'ont donné aucune note (une suite qui ne fait plus de note, une sonde cassée)."""
    vues = collections.Counter(d.meta.get("source") for d in docs)
    attendues = [s + ".py" for s in CO.SUITES_A3 + CO.SUITES_AUTRES] + ["cas.py"]
    return [s for s in attendues if not vues.get(s)]


def attendus():
    """La liste versée des documents attendus et des refus attendus ({"documents": […], "refus": {id: motif}}), ou None."""
    import json
    if not os.path.exists(CORPUS):
        return None
    with open(CORPUS, encoding="utf-8") as fh:
        return json.load(fh)


def etat_du_corpus(m):
    """(documents présents, refus {id: motif}) du corpus ``m``."""
    import json
    with open(os.path.join(m["dossier_rendus"], "docs", "index.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    presents = sorted(k for k, v in index.items() if not v.get("erreur"))
    refus = {k: v["erreur"].split(":")[0] for k, v in index.items() if v.get("erreur")}
    return presents, refus


def controler_corpus(m, chk, dire=print):
    """Les contrôles du CORPUS (un corpus entier) : documents perdus, refus nouveaux, codes des suites, fichiers chargés."""
    presents, refus = etat_du_corpus(m)
    att = attendus()
    chk("la liste des documents attendus est versée (tests/donnees/registres/corpus_notes.json)", att is not None, CORPUS)
    if att is not None:
        perdus = sorted(set(att["documents"]) - set(presents))
        chk(f"aucun document attendu n'est PERDU ({len(att['documents'])} attendus, {len(presents)} rendus)", not perdus,
            perdus[:20])
        nouveaux_refus = sorted(k for k, v in refus.items() if att["refus"].get(k) != v)
        chk(f"aucun refus nouveau ({len(refus)} refus, {len(att['refus'])} attendus)", not nouveaux_refus,
            [(k, refus[k]) for k in nouveaux_refus[:20]])
        neufs = sorted(set(presents) - set(att["documents"]))
        if neufs:
            dire(f"     ({len(neufs)} document(s) neuf(s), pas encore dans la liste : "
                 "tests/outils_notes/ecrire_registres.py --documents les y verse — " + ", ".join(neufs[:5]) + ")")
    codes = m.get("codes_suites") or {}
    mauvais = {k: v for k, v in codes.items() if v != 0}
    chk(f"chaque suite source a fini avec le code 0 sous la sonde ({len(codes)} sources) — une suite rouge ou "
        "interrompue perd ses notes (reconstruire les paquets si elle les lit)", codes and not mauvais, mauvais)
    hors = sorted(f for f in (m.get("fichiers_charges") or []) if CO.hors_cle(f) and not f.startswith("tests/outils_notes/"))
    chk("aucune suite source ne charge un fichier hors de la clé du corpus (une garde, un registre, l'oracle)", not hors,
        hors[:20])
    perdues = m.get("notes_perdues")
    chk("aucune note faite par une source n'échappe au corpus (sources.ENTREES, EQUIVALENTS ; les exceptions sont nommées : "
        "PAS_DES_NOTES)", perdues == [], (perdues or ["le manifeste ne le dit pas"])[:10])
    chk(f"les cas de référence de TOUS les modules sont joués ({len(CO.REFERENCES)} modules)",
        sorted(CO.REFERENCES) == (m.get("modules_reference") or []),
        sorted(set(CO.REFERENCES) ^ set(m.get("modules_reference") or [])))


def jouer(nom, chk, dire=print):
    """Le corps d'une garde : rend (fautes en entrées, registre, nouvelles, disparues, manifeste)."""
    t0 = time.time()
    m = CO.assurer(dire)
    t1 = time.time()
    dire(f"corpus {m['cle_rendus']}/{m['cle_lectures']} : {m['documents']} documents ({m['refus']} refus), "
         f"{'GÉNÉRÉ' if m['a_froid'] else 'lu dans le cache'} en {t1 - t0:.0f} s "
         f"(sonde {m['duree_sonde']:.0f} s, rendu {m['duree_rendu']:.0f} s, lecture {m['lecture']['duree_lecture']:.0f} s "
         "à la génération)")
    sortes = collections.Counter()
    fs, docs = fautes(nom, m, sortes)
    m["sortes"] = sortes                                 # (d'où viennent les textes entiers : ``texte_entier.SORTES``)
    t2 = time.time()
    dire(f"jugement : {len(docs)} documents en {t2 - t1:.0f} s")
    actuelles = RG.entrees(fs)
    registre = RG.charger(nom)
    if m.get("partiel"):
        presents = {d.id for d in docs}
        dire(f"CORPUS PARTIEL ({len(docs)} documents) : le registre n'est comparé que sur ces documents "
             f"({sum(1 for e in registre if e['document'] in presents)} entrées)")
    else:
        vides = sources_vides(docs)
        chk(f"le corpus est fait par les suites : {len(docs)} documents, chaque source en donne "
            f"({len(CO.SUITES_A3)} suites A3, {len(CO.SUITES_AUTRES)} autres, les cas de référence de "
            f"{len(CO.REFERENCES)} modules)", not vides and len(docs) > 1000, vides)
        controler_corpus(m, chk, dire)
    # le registre ENTIER contre celui du commit qui l'a créé — sur un corpus partiel aussi : une entrée ajoutée à la main
    # se voit quel que soit le corpus jugé
    g = RG.grandit(nom, registre)
    if g is None:
        dire(f"     (registre {nom}.json pas encore versé : le contrôle « il ne grandit pas » attend son commit)")
    else:
        chk(f"{nom} : le registre n'a pas grandi — chaque faute au plus le plus bas versé depuis sa (re)création, recréé "
            f"seulement par un commit nommé (git) — {len(g)} faute(s) en trop", not g,
            [f"{k} ×{n} (le plus bas versé : {o})" for k, n, o in g[:15]])
    if m.get("partiel"):
        registre = [e for e in registre if e["document"] in presents]
    nouvelles, disparues = RG.comparer(actuelles, registre)
    return actuelles, registre, nouvelles, disparues, m


def bilan(nom, actuelles, registre, dire=print, sortes=None):
    dire(f"\n=== {nom} : {len(actuelles)} fautes ({len(registre)} au registre)")
    for k, v in sorted(RG.comptes(actuelles, "motif").items(), key=lambda x: -x[1]):
        dire(f"  {v:6d}  {k}")
    dire("  — par correction du plan :")
    for k, v in sorted(RG.comptes(actuelles, "correction").items(), key=lambda x: -x[1]):
        dire(f"  {v:6d}  {k}")
    if sortes:
        dire("  — le texte entier qui identifie chaque faute (tests/outils_notes/texte_entier.py) :")
        for k, v in sorted(sortes.items(), key=lambda x: -x[1]):
            dire(f"  {v:6d}  {k}")
    docs = {e["document"] for e in actuelles}
    dire(f"  — {len(docs)} documents fautifs")


def controler_identite(chk, juge, sans, m):
    """Les contrôles de l'IDENTITÉ d'une faute (lot DH, étape 3, P0) pour les deux gardes qui l'identifient par son
    contexte dans son texte entier — sans corpus, puis sur le corpus joué : le même document d'essai rendu à DEUX
    LARGEURS (``document_replie`` : un repli de ``Doc.wrap``, un repli riche, une étiquette) donne les MÊMES clés de
    fautes alors que ses lignes lues changent — et la ligne lue, prise pour identité, les changerait (le contrôle
    distingue bien) ; aucune faute du corpus n'est identifiée par la LIGNE LUE (``texte_entier.LIGNE_LUE``)."""
    import collections
    from outils_notes import texte_entier as TE
    (c1, l1), (c2, l2) = cles_deux_largeurs(juge, sans=sans)
    chk(f"l'identité ne dépend pas du repli : le document d'essai rendu à deux largeurs donne les mêmes clés de fautes "
        f"({sum(c1.values())} fautes, {len(c1)} clés), ses lignes lues changent ({len(set(l1) ^ set(l2))} lignes "
        "différentes)", c1 == c2 and sum(c1.values()) >= 3 and set(l1) != set(l2), (c1 - c2, c2 - c1))
    (d1, _l1), (d2, _l2) = cles_deux_largeurs(juge, sans=sans,
                                              identite=lambda doc, f: RG.sans_chiffres(f[3]["ligne"]))
    chk("… et la LIGNE LUE prise pour identité les changerait (le document d'essai distingue bien les deux)",
        d1 != d2, (d1, d2))
    lues = (m.get("sortes") or collections.Counter()).get(TE.LIGNE_LUE, 0)
    chk(f"aucune faute du corpus n'est identifiée par la ligne lue ({lues} sur {sum((m.get('sortes') or {}).values())})",
        lues == 0, dict(m.get("sortes") or {}))


# ------------------------------------------------------------------ une liste qui ne fait que RÉTRÉCIR (lot DH, étape 5)
def liste_au_plus_bas(rel, nom):
    """Les clés de la liste ``nom`` (un dictionnaire LITTÉRAL) du fichier ``rel`` au PLUS BAS qu'elle a atteint : leur
    intersection dans chaque version versée depuis le commit qui l'a créée (git). (clés, versions illisibles) ; clés None :
    pas encore versée."""
    import ast
    import subprocess
    from outils_gardes import registre as RGG
    racine = os.path.dirname(os.path.dirname(ICI))
    illisibles, bas = [], None
    try:
        p = subprocess.run(["git", "log", "--reverse", "--format=%H", "-S", nom + " = {", "--", rel], cwd=racine,
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None, illisibles
    h = [x for x in p.stdout.split() if x.strip()]
    if p.returncode != 0 or not h:
        return None, illisibles
    for texte in RGG.versions(rel, depuis=h[0]) or []:
        try:
            for n in ast.parse(texte).body:
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == nom for t in n.targets):
                    x = set(ast.literal_eval(n.value))
                    bas = x if bas is None else bas & x
        except (ValueError, SyntaxError) as e:
            illisibles.append(f"{type(e).__name__} : {e}")
    return bas, illisibles


def controler_cliquet(chk, rel, nom, liste, trouves, partiel, dire=print):
    """LE CLIQUET d'une liste d'attente d'un juge (``nom`` : {genre: raison}, dans ``rel``) : elle n'a pas grandi au-dessus
    du plus bas versé, chaque genre dit sa raison et, au corpus COMPLET, chacun a encore de quoi attendre (``trouves`` :
    {genre: nombre}) — un genre où le juge ne trouve plus rien sort de la liste."""
    bas, illisibles = liste_au_plus_bas(rel, nom)
    chk(f"{nom} : son histoire est lisible (chaque version versée est un dictionnaire littéral)", not illisibles, illisibles)
    if bas is None:
        dire(f"        ({nom} n'est pas encore versée : le cliquet attend son commit)")
    else:
        grandi = sorted(set(liste) - bas)
        chk(f"LE CLIQUET : {nom} n'a pas grandi au-dessus du plus bas versé ({sorted(bas)} → {sorted(liste)})", not grandi, grandi)
    chk(f"{nom} : chaque genre dit sa raison", all(str(v).strip() for v in liste.values()), liste)
    if partiel:
        dire(f"        ({nom} : le juge y trouve encore {dict(trouves)})")
    else:
        vides = sorted(g for g in liste if not trouves.get(g))
        chk(f"LE CLIQUET : chaque genre de {nom} a encore ce qu'il attend ({dict(trouves)}) — un genre où le juge ne trouve "
            "plus rien sort de la liste", not vides, vides)


# ------------------------------------------------------------------ l'essai « texte en travers » (constat du 16/12/2026)
def page_essai():
    """Un PDF d'une page fait ici (reportlab) : des textes COUCHÉS et EN TRAVERS (tournés de 90° et de −90°), tels que
    ``lecture_pdf`` les lit — la mutation « texte en travers » de la relecture, gardée dans la suite : une cote, une
    étiquette tournée se lisent comme le reste. Rend la lecture de la page."""
    import io
    from reportlab.pdfgen import canvas
    from outils_notes import lecture_pdf as LP
    b = io.BytesIO()
    c = canvas.Canvas(b, pagesize=(400, 300), invariant=1)
    c.setFont("Helvetica", 9)
    c.drawString(20, 270, "témoin couché : marge 85 % et f = 2.5 m")
    for ang, x, y, t in ((90, 120, 40, "taux 85 % et e = 1.5 m"), (-90, 260, 260, "cote 569.6 mm")):
        c.saveState()
        c.translate(x, y)
        c.rotate(ang)
        c.drawString(0, 0, t)
        c.restoreState()
    c.showPage()
    c.save()
    vide = {"zones": [], "textes": [], "lignes": [], "replis": [], "tronques": []}
    return LP.lire(b.getvalue(), vide)


class _DocEssai:
    """Un document du corpus fait de la page d'essai (pour les juges)."""

    def __init__(self, lecture, sans=None, releve=None):
        self.lecture, self.id = lecture, "essai:en travers"
        self.meta = {"genre": "essai", "sans": sans, "entree": "essai"}
        self.releve = releve or {"zones": [], "textes": [], "lignes": [], "replis": [], "tronques": []}


# ------------------------------------------------------------------ l'essai « deux largeurs » (lot DH, étape 3, P0)
REPLI_ESSAI = ("Les charges variables sont pondérées par γQ = 1.5 sur toute la longueur de la travée, comme le "
               "prévoit le module Soudures pour ce calcul ; le taux de travail vaut 85 % de la résistance.")
RICHE_ESSAI = ("La flèche $f_{max}$ = 12.5 mm de la poutre reste sous sa limite, comme le prévoit le module Soudures, "
               "et le taux vaut 85 % pour cette travée.")


def document_replie(largeur, sans=None):
    """Un document d'essai fait par le KIT des notes, relevé allumé, comme une note du corpus : un texte replié par
    ``Doc.wrap`` (``REPLI_ESSAI``), un texte riche replié par ``riche.paragraphe`` (``RICHE_ESSAI``), une étiquette posée
    d'un seul tenant (« e = 2.5 m ») — à la largeur ``largeur`` (pt). Rend un ``_DocEssai`` (relevé ramené à ses pages,
    lecture du PDF). Les deux gardes qui identifient une faute par son contexte dans son texte ENTIER le rendent à deux
    largeurs : mêmes clés de fautes, alors que les lignes lues changent."""
    import io
    from reportlab import rl_config
    racine = os.path.dirname(os.path.dirname(ICI))
    if racine not in sys.path:                           # (le kit des notes est à la racine du dépôt)
        sys.path.insert(0, racine)
    from ndc_pdf import kit as K, mathx as MX, releve_textes as RT, riche as RI
    from outils_notes import lecture_pdf as LP
    rl_config.invariant = 1
    b = io.BytesIO()
    with RT.allume() as r:
        d = K.Doc(b, (440, 400))
        d.new_page()
        fr = K.Frame(20, 380, largeur, 20)
        d.para(fr, REPLI_ESSAI, "Heros", 9, "#000000")
        fr.down(12)
        RI.paragraphe(d, fr, RICHE_ESSAI, "Heros", 9, "#000000", MX.MathStyle(ink=K.hx("#000000")))
        d.t(20, 40, "e = 2.5 m", "Heros", 9, "#000000")
        d.save()
        rel = dict(zones=[], textes=[(t["page"], round(t["x"], 2), round(t["y"], 2), round(t["taille"], 3),
                                      round(t["largeur"], 2), t["texte"], t["police"], -1, round(t["dx"], 3),
                                      round(t["dy"], 3)) for t in r.textes],
                   lignes=[dict(x, zone=-1, toile=None) for x in r.lignes], replis=list(r.replis),
                   tronques=list(r.tronques))
    return _DocEssai(LP.lire(b.getvalue(), rel), sans=sans, releve=rel)


def _un_texte(poser):
    """Un document d'essai d'une page, relevé allumé : ``poser(d)`` y écrit (``d`` : le ``Doc`` du kit)."""
    import io
    from reportlab import rl_config
    racine = os.path.dirname(os.path.dirname(ICI))
    if racine not in sys.path:
        sys.path.insert(0, racine)
    from ndc_pdf import kit as K, releve_textes as RT
    from outils_notes import lecture_pdf as LP
    rl_config.invariant = 1
    b = io.BytesIO()
    with RT.allume() as r:
        d = K.Doc(b, (440, 200))
        d.new_page()
        poser(d)
        d.save()
        rel = dict(zones=[], textes=[(t["page"], round(t["x"], 2), round(t["y"], 2), round(t["taille"], 3),
                                      round(t["largeur"], 2), t["texte"], t["police"], -1, round(t["dx"], 3),
                                      round(t["dy"], 3)) for t in r.textes],
                   lignes=[dict(x, zone=-1, toile=None) for x in r.lignes], replis=list(r.replis), tronques=list(r.tronques))
    return _DocEssai(LP.lire(b.getvalue(), rel), releve=rel)


def document_symbole(texte):
    """Deux documents d'essai (lot DH, étape 5) : ``texte`` COMPOSÉ par le kit (``riche.auto``), puis posé brut."""
    from reportlab.lib.colors import HexColor

    def compose(d):
        from ndc_pdf import mathx as MX, riche as RI
        RI.texte(d, 20, 100, RI.auto(texte), "Heros", 9, "#000000", MX.MathStyle(ink=HexColor("#000000")))
    return _un_texte(compose), _un_texte(lambda d: d.t(20, 100, texte, "Heros", 9, "#000000"))


def document_riche(source):
    """Un document d'essai (lot DH, étape 5) : le texte RICHE ``source`` (« $m_Rd$ », « $m_{Rd}$ ») posé tel quel par le kit."""
    from reportlab.lib.colors import HexColor

    def poser(d):
        from ndc_pdf import mathx as MX, riche as RI
        RI.texte(d, 20, 100, source, "Heros", 9, "#000000", MX.MathStyle(ink=HexColor("#000000")))
    return _un_texte(poser)


def document_formule(morceaux, resultat, phrase):
    """Un document d'essai (27/12/2026, réunion de l'étape 5) : la FORMULE ``morceaux`` → ``resultat`` posée par le kit
    (``riche.formule_calee``, comme la note du garde-corps), et la ``phrase`` posée en texte sous elle."""
    from reportlab.lib.colors import HexColor

    def poser(d):
        from ndc_pdf import kit as K, mathx as MX, riche as RI
        ms = MX.MathStyle(ink=HexColor("#000000"))
        fr = K.Frame(20, 180, 400, 20)
        fr.down(12)
        RI.formule_calee(d, fr, [RI.tex(m) for m in morceaux], RI.tex(resultat), ms, 9, cale="suite")
        d.t(20, 60, phrase, "Heros", 9, "#000000")
    return _un_texte(poser)


def cles_deux_largeurs(juge, largeurs=(400, 230), sans=None, identite=None):
    """Les clés de fautes ``(motif, identité)`` du juge ``juge`` sur ``document_replie`` à chaque largeur, et les lignes
    lues fautives (pour montrer qu'elles CHANGENT) : [(Counter des clés, lignes lues)] ; ``identite`` (mutation) :
    une autre identité, ``identite(page, faute)``."""
    import collections
    out = []
    for w in largeurs:
        doc = document_replie(w, sans=sans)
        fs = juge.fautes(doc, None) if sans is not None else juge.fautes(doc)
        cles = collections.Counter((m, identite(doc, f) if identite else t) for f in fs for m, t in [f[:2]])
        lues = sorted({ln[4] for p in doc.lecture for ln in p["lignes"] if any(c.isdigit() for c in ln[4])})
        out.append((cles, lues))
    return out
