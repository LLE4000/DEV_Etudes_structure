# -*- coding: utf-8 -*-
"""La note de calcul A3 PAYSAGE des assemblages (décisions du propriétaire du 10/12/2026 et du 12/12/2026) — les HUIT
types (doubles cornières, plat d'âme et platine d'about, poutre–poutre et poutre–poteau ; joint par éclisses ; pied
de poteau, ses deux modes), au GABARIT PARTAGÉ des notes acier
(``acier/note_a3`` : la feuille, la mise en page, la composition, le contrat du développement) dont les assemblages
sont un client : ``acier/assemblages/note_a3.py`` (le document), ``note_a3_textes.py`` (les textes),
``note_a3_plan.py`` (les dessins), le ``note_a3.py`` de chaque variante, et leur branchement au site
(``api_web/note_assemblages.py``, qui compose son document avec ``acier/rapport_projet.py``).

(27/12/2026, migration vers le seul site, étape 3.) Les écrans Streamlit sont retirés : les contrôles qui lisaient leur
source ou rejouaient leurs boutons sont partis avec eux (docs/site/mesures/2026-12-27_retrait_streamlit.md en tient le
compte) ; la comparaison « le rapport de projet de Streamlit a le même texte que le site, page à page » est GELÉE
(``tests/parite_gelee``, commit a5c3cf62) — le document du site est comparé à l'empreinte de ce qu'il donnait quand
elle était verte.

Chaque garantie rougit si on la retire :
  1. LA RÈGLE DU DOCUMENT : tout document est en A3 — les HUIT types ont leur note A3 depuis le lot NA3
     (12/12/2026) ; le générateur d'une configuration est son ``note_a3`` (``generer_note``), pour le site.
     (29/12/2026, migration, étape 5 — la suite SUIT : la règle « A3 si et seulement si tous les types sont
     convertis » — ``note_a3.TYPES``, ``en_a3`` — est partie avec la note A4 qu'elle gardait ; ses deux contrôles et sa
     mutation aussi, remplacée par celle du papier de la garde.)
  2. AUCUNE VÉRIFICATION, AUCUNE FORMULE RETIRÉE, sur le cas par défaut et sur CHAQUE exemple publié des huit types,
     avec et sans les taux : chaque vérification active du moteur a son bloc (et aucune inactive), groupé par
     élément ; chaque ligne que le moteur écrit (``developpement.colonnes`` : « symbole = formule » | « = valeurs
     remplacées » | « = résultat unité ») est imprimée telle quelle, dans l'ordre — les cases du tableau des deux
     directions comprises — et la dernière ligne aussi ; aucun débordement ; chaque page est une A3 paysage.
  3. LES TAUX : avec les taux, chacun à UNE décimale (blocs, récapitulatif, taux par élément du bandeau) ; SANS, plus
     un seul pourcentage nulle part (OK / NON OK à droite du titre, la dernière ligne « sollicitant / résistant ») ; la
     ligne « Sans objet » n'existe plus ; les limites (« fy/γM0 = 355/1,00 ») sont celles que le moteur nomme.
  4. LE DOCUMENT ENTIER : une note du site est ENTIÈRE en A3 paysage (garde, récapitulatif, notes, plans) — celle des
     huit types (et du pied de poteau dans ses deux modes) comme celle de deux assemblages —, ses pages d'assemblage
     sont celles du générateur A3 seul ; parité GELÉE avec le rapport de projet de Streamlit (mêmes formats, même
     texte page à page). Sa garde n'a pas de légende des couleurs (son sommaire n'a pas de pastille, NA4),
     le fichier commun des gardes (``ndc_pdf/styles.py`` : notes béton et bois) gardant la sienne.
  5. MUTATIONS : une ligne de calcul retirée, une garde et un récapitulatif qui retomberaient en A4 portrait,
     l'option « sans taux » qui n'atteindrait plus la note A3 — chacune rougit son contrôle.
  6. LA RELECTURE NA2 (10/12/2026) : chacun des douze constats corrigés a son contrôle, qui rougit sur ad36ab4 — les
     taux écrits par la règle de l'écran du site (aux bords des bandes), une décimale dans le récapitulatif du
     document, les limites « 355/1,00 = 355,0 », aucune cote illisible
     (cas gelés ; les textes qui se touchent : tests/test_textes_dessins.py, lot DH du 16/12/2026), aucun « % » sans
     les taux, le récapitulatif aux nombres des blocs, une
     notation (FEd, AT, ecol, la nuance d'une pièce personnalisée), une géométrie impossible dite par une phrase, « >
     999 % » sans « = », et le découpage des fichiers.
  7. LE GABARIT DU 12/12/2026 (« le dessin est trop petit parce que tu as mis les limites en 1 ») : la colonne grise
     est celle du DESSIN — les vues, grandes (plus de la moitié de la colonne) et COTÉES (au moins trois cotes par
     vue, la plus petite imprimée à 6 pt au moins), aucune limite, aucune pince
     dans la colonne grise ; « 1 Limites » est le chapitre 1 en tête de la DEUXIÈME colonne, « 2 Pinces et entraxes »
     le suivant, les vérifications numérotées ensuite, le récapitulatif en dernier ; chaque limite que le moteur écrit
     est imprimée telle quelle. Le kit ne dépend d'aucun module client et ce qui a été déplacé n'existe plus qu'à un
     endroit. Trois dispositions cassées exprès (les limites rendues à la colonne grise, des vues sans cotes, les
     pinces rendues à la colonne grise) rougissent leur contrôle.
  8. LES PAGES (12/12/2026 : « sur la première page il y a toujours le cadre gris, mais on n'est pas obligé de l'avoir
     sur les pages 2, 3, 4 » ; « une page c'est bien, si c'est possible » ; « il y a évidemment une deuxième page avec
     le plan de production ») : la colonne grise n'est que sur la page 1 — une page de suite a trois colonnes de
     calcul sur toute la largeur, sans fond gris (lu dans le PDF) ; le plan de principe a TOUJOURS sa page, la
     dernière, sans aucun calcul dessus ; le récapitulatif ferme le calcul (il continue dans la colonne suivante
     plutôt que de laisser un blanc) et la conclusion le suit, sur la dernière page de calcul ; deux pièces aux mêmes
     limites ne les impriment qu'une fois ; le nombre de pages de calcul des cas par défaut est FIGÉ. Trois
     dispositions cassées exprès (la colonne grise gardée en page 2, le plan rangé sur la dernière page de calcul,
     une mise en page lâche) rougissent leur contrôle.
  9. LES RÉPONSES DU PROPRIÉTAIRE (12/12/2026 : « 2 et laisse plan de principe ») : le texte de calcul garde la taille
     du kit (celle du 10/12, lue dans le PDF) ; le plan s'appelle « PLAN DE PRINCIPE » pour les huit types ; AUCUNE page
     de calcul n'est réduite à quelques lignes (la fin du récapitulatif et la conclusion seules) — la mise en page se
     resserre (les espaces seulement) quand cela retire la page, sinon le récapitulatif passe entier sur la dernière
     page (l'exemple BM4 de la platine sur poteau et l'exemple BM2 des doubles cornières tiennent désormais sur une page
     de moins). Chacun a sa version cassée exprès, qui rougit.
  10 à 12. LES CORNIÈRES, LE CHOIX DE PROFILÉ, LES SOUDURES (lot NA4) au même gabarit : chaque ligne du moteur imprimée,
     la colonne grise du dessin, les pages.
  13. LEUR BRANCHEMENT (NA4 5/7) : la note du site est ENTIÈRE en A3 paysage et, page à page, celle du générateur A3
     seul ; la construction du site relève les fichiers de chaque note A3 et son paquet les porte. Une mutation (les
     cornières rebranchées sur l'A4) rougit.
  15. LE RESSERREMENT AU PLUS PRÈS (la décision 3 du 12/12/2026 — la mise en page se resserre, les espaces seulement —
     exécutée au plus près le 14/12/2026) : la suite des airs, 0,9 … 0,2 au dixième ; chaque note de ce fichier et les
     trois barres « méthode ELS seule » que la ligne de la flèche resserrait (NA6) : une note resserrée l'est au PLUS
     GRAND air de la suite qui retire sa dernière page légère (l'air au-dessus ne la retire pas), sur les pages
     qu'AIR_SERRE lui donnait ; une note non resserrée garde AIR (la règle 2 ne s'applique pas, ou même AIR_SERRE ne
     retire rien). Une ligne de fin du récapitulatif ne coupe pas un groupe insécable (le nom d'une combinaison), sauf
     s'il est plus large qu'elle : il s'y replie alors dans sa colonne, à ses insécables (le repli de secours de LA
     règle des coupures, ``ndc_pdf.coupures``, lot DH étape 3) ; sans groupe trop large, aucune insécable n'est coupée.
     Cinq mutations (le tout ou rien rétabli, la suite ignorée, un air hors de la suite, la règle sans son repli de
     secours, la règle qui ignore les insécables) rougissent.

Lancement : /usr/bin/python3.12 tests/test_note_a3.py
"""
import base64
import copy
import io
import importlib
import importlib.util
import json
import os
import re
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

import pymupdf  # noqa: E402

from acier import registre as RG, rapport_projet as RP  # noqa: E402
from parite_gelee import Gel, conclure  # noqa: E402

GEL = Gel("note_a3")
from acier.assemblages import note_a3 as A3, note_a3_mots as MOTS, note_a3_textes as TX, taux_assemblage as TASS  # noqa: E402
from acier.note_a3 import composer as CO, developpement as D, sans_taux as ST, taux as TA  # noqa: E402
from acier.note_a3.developpement import Directions, Sub, Texte  # noqa: E402
from api_web import registre as REG_SITE  # noqa: E402
REG_SITE.module("assemblages")
from api_web import assemblages as A, note_assemblages as NA, pdf_reunion as PR, routeur as RT  # noqa: E402

OK, KO = [], []
A3_PT, A4_PT = (1190.55, 841.89), (595.28, 841.89)


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:300]}]" if info and not cond else ""))


def formats(pdf):
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        return [(round(p.rect.width, 1), round(p.rect.height, 1)) for p in d]


def est(f, ref, paysage=True):
    w, h = (ref[1], ref[0]) if not paysage and ref[0] > ref[1] else ref
    return abs(f[0] - w) < 1 and abs(f[1] - h) < 1


def textes(pdf, de=1, a=None):
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        return [d[i].get_text() for i in range(de - 1, a or d.page_count)]


def plat(t):
    return re.sub(r"\s+", " ", " ".join(t) if isinstance(t, list) else t)


def asm(cle, rep, exemple=None):
    el = A.nouvel_assemblage(cle, rep)
    e = {"version": 1, "assemblages": [el], "actif": 0}
    if exemple:
        msg = A.modifier(e, ["exemple"], exemple)
        assert msg is None, (cle, exemple, msg)
    return e["assemblages"][0]


INFOS = {"nom": "Essai A3", "chantier": "Halle", "indice": "B", "date": "10/12/2026"}


def note_site(*els, taux=True):
    etat = {"version": 1, "assemblages": [copy.deepcopy(e) for e in els], "actif": 0, "note_taux": taux}
    r = json.loads(RT.traiter(json.dumps({"module": "assemblages", "action": "telecharger", "etat": etat,
                                          "quoi": "note_pdf", "infos": INFOS})))
    assert r.get("ok"), r.get("erreur")
    return base64.b64decode(r["fichier"]["base64"])


# ===================================================================== 1. la règle du document
print("— 1. La règle du document : A3 si et seulement si tous les assemblages sont convertis — les huit le sont")
TOUS = A.ordre()
CONVERTIS = tuple(TOUS)
# (le catalogue que Streamlit calculait : tous sauf le joint par éclisses, un assemblage du site seul — la parité
#  gelée avec son rapport de projet, au point 3, porte sur ces types)
ECRANS_ST = tuple(k for k in TOUS if RG.trouver(k)[1].disponible)
# (29/12/2026, migration, étape 5 — la suite SUIT : ``note_a3.TYPES`` et ``en_a3``, la règle qui gardait en A4 le
#  document d'un type sans note A3, sont partis avec la note A4 ; « les huit ont leur note A3 » se lit deux contrôles
#  plus bas, sur les fichiers eux-mêmes)
chk("generateur : « note_a3 » pour chacune des huit configurations du registre du site",
    len(TOUS) == 8 and all(A3.generateur(RG.trouver(k)[1].paquet) == RG.trouver(k)[1].paquet + ".note_a3" for k in TOUS))
mal = []
for k in TOUS:
    chemin = os.path.join(RACINE, *RG.trouver(k)[1].paquet.split(".")) + os.sep + "note_a3.py"
    m = importlib.import_module(RG.trouver(k)[1].paquet + ".note_a3") if os.path.exists(chemin) else None
    if m is None or not (callable(getattr(m, "generer_note", None)) and m.TYPE.cle == k):
        mal.append(k)
chk("chaque type a son note_a3.py (generer_note, son TYPE nommé par sa clé)", not mal, mal)
d_pa = RG.trouver("plat_ame")[1].paquet
# (27/12/2026, étape 3 de la migration : la moitié « Streamlit tire le générateur de la même règle,
#  rapport_projet._note_de » est partie avec ses écrans)
chk("le site tire le générateur de la règle du document (module_note) — une note du site est en A3 quel que soit le "
    "type",
    all(NA.module_note(k).__name__ == RG.trouver(k)[1].paquet + ".note_a3" for k in TOUS))


# ===================================================================== 2. aucune vérification, aucune formule retirée
print("— 2. Aucune vérification, aucune formule retirée (défaut et chaque exemple publié, avec et sans les taux)")


# (02/01/2027 — la suite SUIT la décision du propriétaire : « améliore un peu les 3 moins bonnes notes ») les assemblages, le choix de
# profilé et les soudures demandent la PREMIÈRE PAGE QUI SUFFIT (``Page.synthese``) : celle qui décide d'abord, puis le tableau
# « Vérifications », puis le détail des autres ; deux vérifications identiques (« Ailes A et B ») n'ont qu'un chapitre
def porteurs(n3):
    """{clé d'une vérification : le chapitre qui la dit} — le sien, ou celui de la jumelle à laquelle elle est réunie."""
    return {k_: b_ for g_ in n3.P.groupes for b_ in g_.blocs for k_ in (b_.cle, *b_.avec)}


def numeros_de(n3):
    """{clé : le numéro imprimé du chapitre qui la dit} — ce que lit un renvoi « § n »."""
    return {**{cle_: num_ for num_, cle_, *_x in n3.chapitres_imprimes}, **{k_: b_.numero for k_, b_ in porteurs(n3).items()}}


def lignes_tues(attendues, imprimees, b, cle):
    """Ce que le chapitre ``b`` ne dit pas des lignes attendues de la vérification ``cle`` : la sienne, TOUTES, dans l'ordre ; une jumelle
    réunie, chacune des siennes s'y lit ou y renvoyait (« kF = 4,69 · Fcr = … (§ 12) »), et sa dernière ligne est la même."""
    if b is None or cle == b.cle:
        return [] if attendues == imprimees else [x for x in attendues if x not in imprimees] or ["l'ordre"]
    return [x for x in attendues[:-1] if x not in imprimees and f"(§ {b.numero})" not in x[0]] + [
        x for x in attendues[-1:] if x != imprimees[-1]]


_LETTRE = re.compile(r"\b(Aile|Appui)s? ((?:[A-Z](?:, | et )?)+)(?![a-zà-ÿ])")


def titre_dit(titre, b):
    """Le titre du chapitre ``b`` dit-il ``titre`` ? Le même — ou, de vérifications réunies, le même sans les lettres, la sienne parmi
    elles (« Ailes A et B – cisaillement brut » dit « Aile A – cisaillement brut »)."""
    if b is None or not b.avec:
        return b is not None and b.titre == titre
    m_, n_ = _LETTRE.search(titre), _LETTRE.search(b.titre)
    return bool(m_ and n_) and _LETTRE.sub(r"\1", titre) == _LETTRE.sub(r"\1", b.titre) and m_.group(2).strip() in re.findall("[A-Z]", n_.group(2))


def rangees_vues(pdf, n3):
    """Les rangées du tableau « Vérifications », lues dans le PDF : ce qui est écrit entre deux filets de sa colonne (et des suivantes,
    quand il y continue), sans les blancs."""
    _n, _c, page_, col_ = next(c for c in n3.chapitres_imprimes if c[1] == "verifications")
    out = set()
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        for dp in n3.disposition:
            pg, debut_ = dd[dp["page"] - 1], dp["page"] == page_
            mots_ = [(pymupdf.Rect(x["bbox"]), x["text"]) for b in pg.get_text("dict")["blocks"] for ln in b.get("lines", []) for x in ln["spans"]
                     if x["text"].strip() and x["size"] > 7.0]           # (sans les en-têtes « Ed », « Rd », « taux », en plus petit)
            traits_ = [dr["rect"] for dr in pg.get_drawings() if dr["rect"].height < 0.3 and dr["rect"].width > 200]
            for i_, fr in enumerate(dp["cadres"]):
                if dp["page"] < page_ or (debut_ and i_ + (1 if page_ == 1 else 0) < col_):
                    continue
                ys = sorted({round(t_.y0, 1) for t_ in traits_ if abs(t_.x0 - fr.x) < 0.6 and abs(t_.x1 - fr.x1) < 0.6})
                for y1_, y2_ in zip(ys, ys[1:]):
                    dedans_ = [(round(r_.x0), r_.y0, t_) for r_, t_ in mots_ if y1_ < (r_.y0 + r_.y1) / 2 < y2_ and fr.x - 1 <= r_.x0 <= fr.x1]
                    out.add(re.sub(r"\s", "", "".join(t_ for _x, _y, t_ in sorted(dedans_))))
    return out


def tableau_tait(pdf, n3, verifs):
    """Les vérifications (clé, taux écrit, mot du verdict, tient) que le tableau ne dit pas : chacune y a sa rangée — le numéro du chapitre
    qui la dit, son titre, ce qui agit « ≤ » ce qui résiste, son taux (aucun d'un minimum de détail qui passe) et son verdict."""
    vues_, P_, dits_ = rangees_vues(pdf, n3), porteurs(n3), {int(c[0]): c for c in n3.P.recap.lignes}
    out = []
    for cle_, taux_, mot_, ok_ in verifs:
        c_ = dits_.get(P_[cle_].numero) if cle_ in P_ else None
        taux_ = "" if c_ and P_[cle_].detail and ok_ else taux_
        if c_ is None or re.sub(r"\s", "", c_[0] + c_[1] + c_[2] + (("≤" if ok_ else ">") if c_[2] and c_[3] else "") + c_[3] + taux_ + mot_) not in vues_:
            out.append((cle_, c_, taux_, mot_))
    return out


def attendu(T, R, c, sans, numeros=None):
    """Les lignes que le moteur écrit pour ``c``, dans l'ordre d'impression : (gauche, milieu, résultat et unité). Un
    renvoi à un chapitre (« §⟨clé⟩ ») se lit par le numéro imprimé de ce chapitre (``numeros`` ; 13/12/2026 : le
    contrôle SUIT ``composer.renvoyer`` — depuis NA4, dans la formule d'une substitution aussi, « VRd,g (§ 9) »).
    (Lot DH, étape 4, K2.5 — le contrôle SUIT : le développement est celui que la note imprime, ``TX.developpement``, une
    interaction marquée pour la note sans les taux : un rapport sans sa valeur, une reprise par son quotient, la somme
    comparée à sa limite par la relation du moteur, la fin « Σ ≤ 1 : OK ».)"""
    dev = TX.developpement(T, R, c)
    inter = dev.interaction if sans else None
    rel = None if inter is None else f"{'≤' if inter.tient else '>'} {inter.limite}"
    out = []
    for x in dev.lignes:
        if isinstance(x, Sub):
            if isinstance(x, D.SubSomme) and x.seulement_sans and not sans:
                continue
            if not (sans and x.nd == -1):
                y = x.sans if (sans and getattr(x, "sans", None) is not None) else x
                g_, m_, r_ = D.colonnes(y)
                if sans and isinstance(x, D.SubRapport):
                    r_ = ""
                elif sans and isinstance(x, D.SubSomme):
                    r_ = rel
                out.append((CO.resoudre(g_, numeros or {}), m_, r_))
        elif isinstance(x, Texte):
            t_ = x.sans if (sans and x.sans is not None) else x.texte
            if t_:
                out.append((CO.resoudre(ST.masquer(t_, sans), numeros or {}), "", ""))
        elif isinstance(x, Directions):
            for i in range(len(x.titres)):
                out += [D.colonnes(cases[i]) for _s, *cases in x.lignes]
    if sans and inter is not None:
        out.append(("fin", f"{inter.somme} {rel} : {ST.verdict(bool(c.ok))}"))
    elif sans:
        out.append(("fin", dev.fin.ed.nom + " " + D.colonnes(dev.fin.ed)[2], dev.fin.rd.nom + " " + D.colonnes(dev.fin.rd)[2]))
    else:
        out.append(D.colonnes(dev.fin.eta))
    return out


def imprime(L):
    if hasattr(L, "sollicitant"):
        if getattr(L, "comparaison", ""):             # (lot DH, étape 3, Q2) la fin sans les taux d'une interaction
            return ("fin", L.comparaison)
        return ("fin", L.sollicitant, L.resistant)
    return (L.gauche, L.milieu, (L.resultat + (" " + L.unite if L.unite else "")) if L.resultat else "")


def ordre_attendu(T, R, n3):
    """Les vérifications actives, groupées par élément (l'ordre de la synthèse), dans l'ordre du moteur — celle qui décide d'abord (celle
    du moteur, sauf quand une pince ou la géométrie décide), une jumelle juste après celle qui la dit."""
    noms = [g for g, _c in T.synthese.ELEMENTS]
    act = [c for c in R.checks if c.active]
    grp = [g for g in noms if any(c.grp == g for c in act)] + list(dict.fromkeys(c.grp for c in act if c.grp not in noms))
    decide = [] if TASS.pince_gouverne(R) is not None or TASS.alerte_gouverne(R) is not None or R.gov is None else [R.gov.key]
    P = porteurs(n3)
    return list(dict.fromkeys(j for k_ in decide + [c.key for g in grp for c in act if c.grp == g]
                              for j in ((P[k_].cle, *P[k_].avec) if k_ in P else (k_,))))


CAS = []
for k in CONVERTIS:
    CAS.append((k, "défaut", asm(k, "A1")))
    for i, _lab, _d in A.exemples(A.CONFIGS[k]):
        CAS.append((k, i, asm(k, "A1", i)))
fautes = {"interaction": [], "blocs": [], "lignes": [], "avert": [], "format": [], "titres": [], "taux": [], "pourcent": [], "sans_objet": [],
          "bandeau": [], "limites": [], "tableau": []}
PDFS = []                    # (tag, pdf, rendu, R, T) : le § 7 les relit
RANGEES = []                 # (tag, NoteA3) : les notes des cornières, des barres et des soudures (§ 10 à 12), relues au § 15
n_blocs = n_lignes = n_inter = n_rangees = 0
tmp = tempfile.mkdtemp(prefix="note_a3_")
for k, nom, el in CAS:
    R = A._bilan(A._cfg(el), el)["R"]
    m = NA.module_note(k)                                  # le générateur que le document lit
    T = m.type_de(R) if hasattr(m, "type_de") else m.TYPE         # (le pied de poteau : le type de son mode)
    for sans in (False, True):
        tag = f"{k} · {nom} · {'sans' if sans else 'avec'} taux"
        pdf = m.generer_note(R, {"nom_projet": "Essai", "partie": "A1", "sans_taux": sans})
        rendu = m.dernier_rendu
        n3 = rendu.note
        PDFS.append((tag, pdf, rendu, R, T))
        # chaque limite que le moteur écrit est imprimée TELLE QUELLE (pièce, usage, calcul, valeur), dans l'ordre
        lim_att = [(p_, u_, cal_, v_) for p_, us_ in CO.limites(T.developpement.limites(R)).pieces for u_, cal_, v_ in us_]
        if n3.limites_imprimees != lim_att:
            fautes["limites"].append((tag, "imprimées", [x for x in lim_att if x not in n3.limites_imprimees][:2]))
        if n3.blocs_imprimes != ordre_attendu(T, R, n3):
            fautes["blocs"].append((tag, n3.blocs_imprimes, ordre_attendu(T, R, n3)))
        par = {}
        for cle, L in n3.lignes_imprimees:
            par.setdefault(cle, []).append(imprime(L))
        numeros, dit_ = numeros_de(n3), porteurs(n3)
        for c in R.checks:
            if c.active:
                b_ = dit_.get(c.key)
                a, p = attendu(T, R, c, sans, numeros), par.get(b_.cle if b_ else c.key, [])
                n_lignes += len(a)
                if lignes_tues(a, p, b_, c.key):
                    fautes["lignes"].append((tag, c.key, lignes_tues(a, p, b_, c.key)[:2], [x for x in p if x not in a][:2]))
            elif c.key in par:
                fautes["blocs"].append((tag, "inactive imprimée", c.key))
        n_blocs += len(n3.blocs_imprimes)
        # (lot DH, étape 4, K2.5 des assemblages) une INTERACTION (sa dernière ligne compare une somme sans unité à sa
        # limite) n'écrit, sans les taux, aucune valeur de sa somme : la fin « Σ ≤ 1 : OK », la ligne de la somme
        # « ≤ 1 » — lu sur ce que la note IMPRIME, indépendamment du développement que le contrôle des lignes relit
        if sans:
            for c in R.checks:
                if c.active and c.unit == "-" and T.developpement.developpement(R, c).fin.rd.nom == TX.LIMITE:
                    n_inter += 1
                    lus = par.get(c.key, [])
                    fins_ = [x for x in lus if x and x[0] == "fin"]
                    sommes_ = [x for x in lus if len(x) == 3 and x[2] and re.match(r"(Σ\w*|β\w+) = ", x[0] + " ")]
                    if not (len(fins_) == 1 and len(fins_[0]) == 2
                            and re.fullmatch(r"Σ\w* [≤>] 1 : (OK|NON OK)", fins_[0][1])) \
                            or any(not re.fullmatch(r"[≤>] 1", x[2]) for x in sommes_):
                        fautes["interaction"].append((tag, c.key, fins_, sommes_[:2]))
        if rendu.avertissements:
            fautes["avert"].append((tag, rendu.avertissements[:3]))
        if not all(est(f, A3_PT) for f in formats(pdf)):
            fautes["format"].append((tag, formats(pdf)))
        t = plat(textes(pdf))
        manque = [MOTS.vocabulaire(T.synthese.court(c)) for c in R.checks
                  if c.active and not (titre_dit(MOTS.vocabulaire(T.synthese.court(c)), dit_.get(c.key)) and dit_[c.key].titre in t)]
        if manque:
            fautes["titres"].append((tag, manque))
        tait_ = tableau_tait(pdf, n3, [(c.key, "" if sans else TA.pct_vu(c.eta, c.ok, 1), ST.verdict(bool(c.ok)), c.ok) for c in R.checks if c.active])
        n_rangees += len(n3.P.recap.lignes)
        if tait_:
            fautes["tableau"].append((tag, tait_[:2]))
        if "Sans objet" in t or "sans objet dans ce cas" in t.lower():
            fautes["sans_objet"].append(tag)
        for L in T.developpement.limites(R):
            g, mi, r = D.colonnes(L.sub)
            # (lot DH, étape 5, S3 point 10 — le harnais SUIT : une limite porte ses milliers à l'espace fine, « 0,6 × 1 000/1,25 »,
            #  que le texte lu de la page rend par une espace)
            if g not in t or (mi and mi[2:].replace("\u202f", " ") not in t):
                fautes["limites"].append((tag, g, mi))
        if sans:
            if "%" in t:
                fautes["pourcent"].append((tag, re.findall(r".{30}%", t)[:2]))
        else:
            taux = [TA.pct_vu(c.eta, c.ok, 1) for c in R.checks if c.active]
            if not all(x in t for x in taux) or not all(re.search(r"\d,\d %$", x) or x.startswith(">") or x == "—"
                                                       for x in taux):
                fautes["taux"].append((tag, [x for x in taux if x not in t][:3]))
            # le bandeau : chaque taux par élément à une décimale (« Boulons 35,4 % »)
            el_taux = [(nom_e, TA.pct_vu(eta, ok_e, 1)) for nom_e, eta, ok_e, _x in T.synthese.taux_par_element(R)]
            if not el_taux or not all(f"{n_e} {x}" in t for n_e, x in el_taux):
                fautes["bandeau"].append((tag, el_taux, re.findall(r"[A-ZÉ][\wéèàç']+ \d+(?:,\d)? %", t)[:6]))

chk(f"{len(CAS)} cas × 2 : chaque vérification ACTIVE a son bloc (ou celui de la jumelle qui la dit), celle qui décide d'abord, puis "
    f"groupées par élément, dans l'ordre du moteur, aucune inactive ({n_blocs} blocs)", not fautes["blocs"], fautes["blocs"][:2])
chk(f"… le tableau « Vérifications » les dit TOUTES, une rangée chacune ({n_rangees} rangées lues dans le PDF) : le numéro de son "
    f"chapitre, son titre, ce qui agit ≤ ce qui résiste, son taux, son verdict", not fautes["tableau"], fautes["tableau"][:2])
chk(f"(K2.5) sans les taux, chaque interaction ({n_inter}) finit par « Σ ≤ 1 : OK » (la relation du moteur) et sa "
    f"somme s'écrit « ≤ 1 » : aucune valeur d'un rapport", n_inter > 0 and not fautes["interaction"],
    (n_inter, fautes["interaction"][:2]))
chk(f"… chaque ligne que le moteur écrit est imprimée TELLE QUELLE, dans l'ordre (formule | valeurs remplacées | "
    f"résultat unité ; les deux directions ; la dernière ligne) — {n_lignes} lignes", not fautes["lignes"], fautes["lignes"][:2])
chk("… aucun débordement (mot trop long, colonne pleine)", not fautes["avert"], fautes["avert"][:2])
chk("… chaque page est une A3 paysage (calcul, suite, plan de principe)", not fautes["format"], fautes["format"][:2])
chk("… chaque titre de vérification est dans le PDF", not fautes["titres"], fautes["titres"][:2])
chk("… la ligne « Sans objet » n'existe plus", not fautes["sans_objet"], fautes["sans_objet"][:3])
chk("… les limites que le moteur nomme sont imprimées telles quelles, toutes, dans l'ordre (« fy/γM0 » | « = 355/1,00 »)",
    not fautes["limites"], fautes["limites"][:2])
chk("avec les taux : chaque taux à UNE décimale, écrit", not fautes["taux"], fautes["taux"][:2])
chk("avec les taux : le bandeau écrit chaque taux par élément à une décimale (« Boulons 35,4 % »)", not fautes["bandeau"],
    fautes["bandeau"][:2])
chk("sans les taux : plus un seul pourcentage", not fautes["pourcent"], fautes["pourcent"][:2])


# ===================================================================== 3. le document entier
print("— 3. Le document entier : en A3 paysage, quels que soient ses types ; parité gelée avec le rapport de Streamlit")
DC, PA = asm("doubles_cornieres", "A1"), asm("plat_ame", "A2")
for taux in (True, False):
    t_ = "avec" if taux else "sans"
    doc = note_site(DC, PA, taux=taux)
    f = formats(doc)
    seules = []
    for el in (DC, PA):
        R = A._bilan(A._cfg(el), el)["R"]
        infos = dict(RP.infos_note(NA.infos_projet(INFOS), el), sans_taux=not taux)
        seules.append(NA.module_note(el["type"]).generer_note(R, infos))
    n = [PR.nombre_de_pages(s) for s in seules]
    chk(f"deux assemblages ({t_} taux) : {len(f)} pages, TOUTES en A3 paysage — garde, récapitulatif, "
        f"notes ({n[0]} + {n[1]} pages), plans", len(f) == 2 + sum(n) and all(est(x, A3_PT) for x in f), f)
    chk(f"… ses pages d'assemblage sont celles du générateur A3 seul ({t_} taux)",
        textes(doc, 3, 2 + n[0]) == textes(seules[0]) and textes(doc, 3 + n[0]) == textes(seules[1]))
    g = plat(textes(doc, 1, 2))
    chk(f"… la garde et le récapitulatif ({t_} taux) nomment chaque assemblage" + ("" if taux else ", sans un pourcentage"),
        "A1" in g and "A2" in g and "Récapitulatif des assemblages" in g and (taux or "%" not in plat(textes(doc))))
# les huit types, le pied de poteau dans ses deux modes (le relevé de la construction du site) : un document A3 entier
HUIT = NA.etat_releve()["assemblages"]
doc8 = note_site(*HUIT)
f8 = formats(doc8)
seules8, types8 = [], []
for el in HUIT:
    R = A._bilan(A._cfg(el), el)["R"]
    seules8.append(NA.module_note(el["type"]).generer_note(R, dict(RP.infos_note(NA.infos_projet(INFOS), el),
                                                                         sans_taux=False)))
    types8.append(el["type"])
n8 = [PR.nombre_de_pages(x) for x in seules8]
debut, egales = len(f8) - sum(n8), []
for x, n_ in zip(seules8, n8):
    egales.append(textes(doc8, debut + 1, debut + n_) == textes(x))
    debut += n_
chk(f"les HUIT types (et le pied de poteau dans ses deux modes, {len(HUIT)} assemblages) : {len(f8)} pages, TOUTES en "
    f"A3 paysage (garde, récapitulatif, {sum(n8)} pages de notes et de plans)",
    sorted(set(types8)) == sorted(TOUS) and all(est(x, A3_PT) for x in f8) and len(f8) > sum(n8), (types8, f8[:3]))
chk("… la note de chaque assemblage y est celle de son générateur A3 seul, page à page", all(egales), egales)
# Streamlit : son rapport de projet suivait la même règle, même texte que le site page à page (les types de son
# catalogue : tous sauf le joint par éclisses, un assemblage du site seul).
# (27/12/2026, migration vers le seul site, étape 3) ``rapport_projet.generer_rapport`` est retiré avec ses écrans : les
# deux comparaisons sont GELÉES — le document du site est comparé à l'empreinte de ce qu'il donnait quand elles étaient
# vertes (``tests/parite_gelee``). Le contrôle de la page d'erreur est parti : seul le rapport de Streamlit en dessinait
# une, le site refuse la note d'un assemblage dont le calcul échoue (tests/test_note_assemblages.py § 5).
ST_ = [el for el in HUIT if el["type"] in ECRANS_ST]
for els, nom_ in (((DC, PA), "de deux assemblages"), (ST_, f"des {len(ST_)} assemblages du catalogue de Streamlit")):
    si_ = note_site(*els)
    chk(f"parité gelée avec Streamlit (rapport de projet), document {nom_} : mêmes formats (A3 paysage) et même texte "
        "que le site, page à page", all(est(x, A3_PT) for x in formats(si_))
        and GEL.tenir(f"rapport de projet · document {nom_}", [formats(si_), [plat(x) for x in textes(si_)]]),
        formats(si_)[:3])
# la garde d'un document A3 : sans la légende des couleurs, son sommaire n'a pas de pastille (relecture NA3, constat 10 ;
# NA4) ; le récapitulatif garde la sienne (ses pastilles) ; le fichier commun des gardes
# (ndc_pdf/styles.py, lu par les notes béton et bois) ne change pas : la garde A4 et le style gardent la leur
from acier.note_a3 import document as DOC_G  # noqa: E402
from ndc_pdf.kit import Doc as Doc_G  # noqa: E402
from ndc_pdf.styles import Encre as Encre_G, Style as Style_G  # noqa: E402
LEGENDE_A3 = "Vert : vérifié"


def legende_garde(doc):
    """(la garde porte la légende, le récapitulatif la porte) — lus dans le PDF du document."""
    with pymupdf.open(stream=doc, filetype="pdf") as d_:
        return LEGENDE_A3 in d_[0].get_text(), LEGENDE_A3 in d_[1].get_text()


def garde_ndc(legende=None):
    """Le texte d'une garde du fichier commun (``Style.garde_lignes``), dessinée seule."""
    t_ = io.BytesIO()
    d_ = Doc_G(t_, A4_PT, title="garde")
    d_.new_page(A4_PT)
    Encre_G().garde_lignes(d_, {"titre": "Essai"}, [dict(titre="Une section", pages=1)], legende=legende)
    d_.save()
    with pymupdf.open(stream=t_.getvalue(), filetype="pdf") as d2_:
        return d2_[0].get_text()


g_site = legende_garde(doc8)
chk("la garde d'un document A3 n'a pas de légende des couleurs (son sommaire n'a pas de pastille) ; le récapitulatif "
    "garde la sienne", g_site == (False, True), g_site)
chk("… le fichier commun des gardes ne change pas : la garde des notes béton et bois garde sa légende, le style aussi "
    "(la garde A3 en dessine une COPIE sans légende : acier/note_a3/document.garde)",
    Style_G.LEGENDE_GARDE.startswith(LEGENDE_A3) and Encre_G().LEGENDE_GARDE == Style_G.LEGENDE_GARDE
    and LEGENDE_A3 in garde_ndc() and "Ocre" in garde_ndc(RP.LEGENDE))
_garde_doc = DOC_G.garde
DOC_G.garde = lambda S_, d_, meta_, lignes_, avant=None: S_.garde_lignes(d_, meta_, lignes_, legende=RP.LEGENDE, avant=avant)
try:
    g_mut = legende_garde(note_site(*HUIT))
finally:
    DOC_G.garde = _garde_doc
chk("mutation — la garde A3 dessinée avec la légende (avant NA4) : le contrôle rougit", g_mut[0], g_mut)


# ===================================================================== 4. mutations
print("— 4. Mutations")
_garde_l = CO.lignes
CO.lignes = lambda dev, sans: _garde_l(dev, sans)[:-1]           # la dernière ligne de calcul de chaque bloc retirée
try:
    m = NA.module_note("plat_ame")
    R = A._bilan(A._cfg(PA), PA)["R"]
    m.generer_note(R, {"nom_projet": "Essai"})
    par = {}
    for cle, L in m.dernier_rendu.note.lignes_imprimees:
        par.setdefault(cle, []).append(imprime(L))
    num_m = {cle_: num_ for num_, cle_, *_x in m.dernier_rendu.note.chapitres_imprimes}
    rougit = any(attendu(m.TYPE, R, c, False, num_m) != par.get(c.key, []) for c in R.checks if c.active)
    chk("mutation : une ligne de calcul retirée de chaque bloc — le contrôle « aucune formule retirée » rougit", rougit)
finally:
    CO.lignes = _garde_l
PB_ = asm("platine_beton", "A2")
# (29/12/2026, migration, étape 5 — la suite SUIT : la mutation « une règle qui laisserait un type en A4 » visait
#  ``note_a3.TYPES``, parti avec la note A4 ; le contrôle « tout en A3 » garde une mutation, celle du papier de la garde
#  et du récapitulatif, ``rapport_projet.papier``)
_garde_p = RP.papier
RP.papier = lambda: A4_PT                                        # la garde et le récapitulatif en A4 portrait
try:
    fm2 = formats(note_site(DC, PB_))
    chk("mutation : une garde et un récapitulatif en A4 portrait — le contrôle « tout en A3 » rougit",
        not all(est(x, A3_PT) for x in fm2) and any(est(x, A3_PT) for x in fm2), fm2[:3])
finally:
    RP.papier = _garde_p
_garde_s = ST.sans_taux
ST.sans_taux = lambda doc: False                                 # l'option qui n'atteint plus la note A3
try:
    chk("mutation : l'option « sans taux » qui n'atteint plus la note A3 — des pourcentages reviennent (le contrôle rougit)",
        "%" in plat(textes(note_site(DC, taux=False), 3)))
finally:
    ST.sans_taux = _garde_s
chk("… et sans les mutations, tout est rétabli", "%" not in plat(textes(note_site(DC, taux=False), 3))
    and all(est(x, A3_PT) for x in formats(note_site(DC, PB_))))

# ===================================================================== 6. la relecture NA2 : chaque constat a son contrôle
print("— 6. Relecture NA2 : chaque constat corrigé a son contrôle (chacun rougit sur ad36ab4)")
from api_web import commun as C  # noqa: E402
from ndc_pdf import data as ndc_data  # noqa: E402
from acier.assemblages import developpement_briques as BR  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import moteur as M_PA, developpement as DV_PA  # noqa: E402
from acier.assemblages.poutre_poteau.plat_ame_poteau import moteur as M_PAP, developpement as DV_PAP  # noqa: E402
from acier.assemblages.poutre_poutre.doubles_cornieres import moteur as M_DC, developpement as DV_DC  # noqa: E402
from acier.assemblages.poutre_poteau.doubles_cornieres_poteau import moteur as M_DCP, developpement as DV_DCP  # noqa: E402
VARIANTES = {"plat_ame": (M_PA, DV_PA, "tests/ref_plat_ame.json"), "plat_ame_poteau": (M_PAP, DV_PAP, "tests/ref_fpc.json"),
             "doubles_cornieres": (M_DC, DV_DC, "tests/ref_doubles_cornieres.json"),
             "doubles_cornieres_poteau": (M_DCP, DV_DCP, "tests/ref_dcc.json")}
taux_vu = getattr(TA, "taux_vu", None)
pct_vu = getattr(TA, "pct_vu", None)

# C1 — le taux de la note est celui de l'écran du site, aux bords des bandes de couleur
GRILLE = [0.0, 0.5, 0.9499, 0.94994, 0.94995, 0.949951, 0.95, 0.95004, 0.95005, 0.99949, 0.99951, 0.99995, 1.0,
          1.0000000005, 1.000001, 1.00004, 1.00005, 1.0002, 1.2345, 9.989, 9.99, 9.995, 12.0, float("inf")]
ecarts = [(e, ok, nd) for e in GRILLE for ok in (True, False) for nd in (0, 1)
          if taux_vu is None or taux_vu(e, ok, nd) != A.taux(A.eta_vu(e, ok), nd)]
chk("C1 · la règle du taux écrit (acier/note_a3/taux.taux_vu, copie nommée) est celle de l'écran (assemblages.taux_c), "
    f"sur {len(GRILLE)} taux aux bords des bandes, vérifiés ou non", not ecarts, ecarts[:4])
e0 = M_PA.compute().ck["bv"].eta
bords = []
for cible, vu, faux in ((1.0002, "100,1 %", "100,0 %"), (0.94995, "94,9 %", "95,0 %")):
    el = asm("plat_ame", "A1")
    el["values"]["V_Ed"] = 125 * cible / e0
    R = A._bilan(A._cfg(el), el)["R"]
    c = R.ck["bv"]
    t = plat(textes(note_site(el), 3))
    ecran = C.pc(A.taux_c(c, 1)) + " %"
    if abs(c.eta - cible) > 1e-9 or ecran.replace(".", ",") != vu or vu not in t or faux in t:
        bords.append((cible, c.eta, ecran, vu in t, faux in t))
chk("C1 · au bord d'une bande, la note écrit le taux de l'écran : η = 1,0002 NON OK → « 100,1 % » (jamais « 100,0 % »), "
    "η = 0,94995 → « 94,9 % » (jamais « 95,0 % »)", not bords, bords)

# C2 — une décimale dans TOUT le document : le récapitulatif comme les notes
doc = note_site(DC, PA)
recap_t = plat(textes(doc, 1, 2))
attendus = []
for el in (DC, PA):
    R = A._bilan(A._cfg(el), el)["R"]
    attendus.append(pct_vu(A.eta_R(R), False) if pct_vu else "?")
chk("C2 · document en A3 : le récapitulatif écrit chaque taux à UNE décimale, celui de la note (" + " ; ".join(attendus)
    + ")", all(x in recap_t and re.search(r"\d,\d %$", x) for x in attendus),
    (attendus, re.findall(r"\d+(?:,\d)? %", recap_t)[:6]))

# C3 — les limites : « fy/γM0 = 355/1,00 = 355,0 » (γ à deux décimales, la limite à une)
mal_lim = []
for k, (M_, DV, _g) in VARIANTES.items():
    for L in DV.limites(M_.compute()):
        g, mi, r = D.colonnes(L.sub)
        if not (re.search(r"= \d+,\d N/mm²$", r) and re.search(r"\d,\d\d\b", mi)):
            mal_lim.append((k, g, mi, r))
lim_pap = {D.colonnes(L.sub)[0] + " " + D.colonnes(L.sub)[1]: D.colonnes(L.sub)[2] for L in DV_PAP.limites(M_PAP.compute())}
t_pap = plat(textes(NA.module_note("plat_ame_poteau").generer_note(M_PAP.compute(), {"nom_projet": "Essai"})))
chk("C3 · chaque limite : le coefficient partiel à deux décimales, la limite à une (« fy/γM0 = 355/1,00 » | « 355,0 »), "
    "imprimée ainsi", not mal_lim and lim_pap.get("fy/γM0 = 355/1,00") == "= 355,0 N/mm²"
    and "355/1,00" in t_pap and "199,2" in t_pap and "345/(√3 × 1,00)" in t_pap, (mal_lim[:3], list(lim_pap.items())[:2]))

# C4 — (un assemblage seul, dans Streamlit : le bouton « Note PDF » de chaque écran imprimait la note du site —
# contrôle parti avec les écrans, 27/12/2026, étape 3 de la migration)

# C6, C9 — les cas GELÉS des quatre variantes (et le plat d'âme M30 10.9 tp 20) : (C5, « aucun texte ne chevauche un
# autre » au seuil de 0,8 pt, est REMPLACÉ le 16/12/2026 par la garde de classe tests/test_textes_dessins.py, qui lit
# l'encre de chaque lettre sur tout le corpus des notes — dont ces cas : le seuil d'ici laissait passer « r = 6 » qui
# cache 57 % de « dy = 2 », lot DH, G1)
# autre, aucun texte de dessin sous 6 pt hors du cartouche, aucune notation hors de celle de la note


from acier.assemblages.poutre_poutre.doubles_cornieres.note import CART_H, M as M_PLAN  # noqa: E402
BAS_CARTOUCHE = M_PLAN + CART_H + 8          # le haut du cartouche du plan de principe (son texte est en petit)


def petits(page):
    """Les textes sous 5,95 pt hors du cartouche du plan de principe (bas de page)."""
    H = page.rect.height
    return [(round(x["size"], 1), x["text"].strip()[:16]) for b in page.get_text("dict")["blocks"]
            for ln in b.get("lines", []) for x in ln["spans"]
            if x["text"].strip() and x["size"] < 5.95 and x["bbox"][1] < H - BAS_CARTOUCHE]


from acier.assemblages.poutre_poutre.platine_about import moteur as M_PAB  # noqa: E402
from acier.assemblages.poutre_poteau.platine_about_poteau import moteur as M_PAC  # noqa: E402
GELES_PLATINES = {"platine_about": (M_PAB, None, "tests/ref_platine_about.json"),
                  "platine_about_poteau": (M_PAC, None, "tests/ref_pac.json")}
GELES = []
for k, (M_, DV, chemin) in list(VARIANTES.items()) + list(GELES_PLATINES.items()):
    with open(chemin, encoding="utf-8") as fh:
        GELES += [(k, "gelé " + n, M_.compute(cas_["inp"])) for n, cas_ in json.load(fh).items()]
GELES.append(("plat_ame", "M30 10.9 tp 20", M_PA.compute(dict(boulon_u="M30", classe_boulon="10.9", tp_u=20, p1_u=90, e1_u=55,
                                                              e2b_u=55, hp_u=340, V_Ed=500))))
f6, f9 = [], []
for k, nom_, R in GELES:
    m = NA.module_note(k)
    with pymupdf.open(stream=m.generer_note(R, {"nom_projet": "Essai"}), filetype="pdf") as dd:
        for pg in dd:
            if petits(pg):
                f6.append((k, nom_, pg.number + 1, petits(pg)[:3]))
            t = pg.get_text()
            for mot in ("F,Ed", "A,T", "e_col"):
                if mot in t:
                    f9.append((k, nom_, pg.number + 1, mot))
    for L in m.TYPE.developpement.limites(R):
        if "Personnalisé" in L.piece:
            f9.append((k, nom_, "limites", L.piece))
chk(f"C6 · {len(GELES)} cas gelés des six variantes à cas gelés (et le plat d'âme M30 10.9 tp 20) : aucun texte sous 6 pt hors du cartouche (12/12/2026 : les dessins de la colonne grise sont COTÉS, leur texte"
    "imprimé à 7 pt)", not f6, f6[:3])
chk("C9 · … une seule notation : FEd (jamais « F,Ed »), AT (jamais « A,T »), ecol (jamais « e_col »), et une pièce "
    "personnalisée nommée par fy / fu (jamais « Personnalisé »)", not f9, f9[:4])

# C7 — sans les taux, aucun « % », même quand HEd ≠ 0 (« HEd > 0,1·VEd »)
with open("tests/ref_dcc.json", encoding="utf-8") as fh:
    R_hed = M_DCP.compute(json.load(fh)["aile_HEd"]["inp"])
el_hm = asm("doubles_cornieres", "A1")
el_hm["values"].update(H_Ed=40, M_Ed=8)
R_hm = A._bilan(A._cfg(el_hm), el_hm)["R"]
t7 = [plat(textes(NA.module_note(k).generer_note(R_, {"nom_projet": "E", "sans_taux": True})))
      for k, R_ in (("doubles_cornieres_poteau", R_hed), ("doubles_cornieres", R_hm))]
chk("C7 · sans les taux, plus un seul « % » même quand HEd ≠ 0 (gelé aile_HEd, H et M) : le seuil s'écrit « HEd > 0,1·VEd »",
    all("%" not in x for x in t7) and all("HEd > 0,1·VEd" in x for x in t7), [re.findall(r".{25}%", x)[:2] for x in t7])

# C8 — le récapitulatif de la note écrit les Ed et Rd de la dernière ligne de chaque bloc, tels quels
T_pap = NA.module_note("plat_ame_poteau").TYPE
R_pap = M_PAP.compute()
pg_ = TX.page(T_pap, R_pap, ndc_data.construire_doc({"nom_projet": "Essai"}, date_defaut="10/12/2026"))
blocs = {b.numero: b for g in pg_.groupes for b in g.blocs}         # (le tableau est dans l'ordre des numéros : celle qui décide d'abord)
c8 = []
for ligne_ in pg_.recap.lignes:
    b = blocs[int(ligne_[0])]
    dev = T_pap.developpement.developpement(R_pap, R_pap.ck[b.cle])
    if (ligne_[2], ligne_[3]) != (D.colonnes(dev.fin.ed)[2][2:], D.colonnes(dev.fin.rd)[2][2:]):
        c8.append((b.cle, ligne_[2], ligne_[3], D.colonnes(dev.fin.ed)[2]))
chk("C8 · le récapitulatif écrit les Ed et Rd de la dernière ligne de chaque bloc, au chiffre près (« 65,85 kN », "
    "« 94,08 kN »)", not c8 and len(blocs) == len(pg_.recap.lignes), c8[:3])

# C9 — le récapitulatif du DOCUMENT nomme la dimensionnante comme le titre de son bloc (plat d'âme sur poteau : le
# libellé du moteur, « Cisaillement des boulons (1 plan), boulon le plus sollicité », n'est pas le titre du bloc)
PAP = asm("plat_ame_poteau", "A3")
recap9 = plat(textes(note_site(DC, PAP), 1, 2))
c9 = []
for el in (DC, PAP):
    R = A._bilan(A._cfg(el), el)["R"]
    titre_ = NA.module_note(el["type"]).TYPE.synthese.court(R.gov)
    # (NA4 7/7, suit le kit : « dimensionnant : », le mot des décisions — acier/note_a3/recapitulatif)
    if "dimensionnant : " + titre_ not in recap9 or (R.gov.label != titre_ and R.gov.label in recap9):
        c9.append((el["type"], titre_))
chk("C9 · le récapitulatif du document nomme la vérification dimensionnante comme le titre de son bloc", not c9,
    (c9, re.findall(r"dimensionnant : [^·]{0,60}", recap9)[:2]))

# C10, C11 — une géométrie impossible (pince e2 = 0, k1 < 0) : une phrase, pas une division par zéro ; « > 999 % »
R10 = M_PA.compute({"boulon_u": "M27", "classe_boulon": "4.6", "V_Ed": 250, "N_Ed": 120, "n1_u": 3, "p1_u": 75, "e1_u": 90,
                    "e2b_u": 90, "tp_u": 8, "nuance_pl": "S235", "hp_u": 332, "bp_u": 100, "a_w": 5, "profil_S": "HEA 300"})
d10 = DV_PA.developpement(R10, R10.ck["pdL"])
chk("C10 · pression diamétrale à résistance de direction ≤ 0 (Fb,ver,Rd = −61,69 kN) : une phrase dit pourquoi elle "
    "n'est pas calculable, aucune substitution ne divise par zéro",
    R10.Fbv_L < 0 and not any(isinstance(x, Sub) and x.nom == "Fb,Rd" for x in d10.lignes)
    and any(isinstance(x, Texte) and "pas calculable" in x.texte for x in d10.lignes))
chk("C11 · un taux hors échelle n'est pas une égalité : « > 999 % », sans « = »", D.colonnes(d10.fin.eta)[2] == "> 999 %",
    D.colonnes(d10.fin.eta))

# C12 — une responsabilité par fichier : le document n'importe plus les internes de la note A4 ni ne dessine le plan
with open(os.path.join(RACINE, "acier", "assemblages", "note_a3.py"), encoding="utf-8") as fh:
    src_doc = fh.read()
chk("C12 · note_a3.py (le document) n'importe aucun nom privé et ne pose plus le plan (note_a3_plan.plan_dans) ; les "
    "copies nommées des intermédiaires sont listées (developpement_briques)",
    not re.search(r"^\s*from\s+\S+\s+import\s+.*(?<![\w.])_\w", src_doc, re.M) and "def plan_dans" not in src_doc
    and importlib.util.find_spec("acier.assemblages.note_a3_plan") is not None
    and all(x in (BR.__doc__ or "") for x in ("COPIES NOMMÉES", "Φ", "ρ", "β1", "η1", "Mpl,2", "fvw,u")))

# ===================================================================== 7. le gabarit du 12/12/2026
print("— 7. Le gabarit du 12/12/2026 : le dessin coté prend la colonne grise ; « 1 Limites » est le chapitre 1 de la 2e "
      "colonne, les pinces le chapitre 2")
import ast  # noqa: E402
from dataclasses import replace as replace_  # noqa: E402
from ndc_pdf.kit import Frame  # noqa: E402
from acier.assemblages import note_a3_plan as PL_  # noqa: E402
from acier.note_a3 import feuille as FE, mise_en_page as MP  # noqa: E402

PART_DESSIN = 0.55           # la part de la colonne grise que les vues occupent, au moins (b58c506 : 36 % à 41 %)
COTES_MIN = 3                # les cotes (textes chiffrés) d'une vue, au moins


from acier.assemblages import schemas_peintre as PEINTRE_  # noqa: E402


def spans(page, rect=None):
    return [(pymupdf.Rect(x["bbox"]), x["text"].strip(), x["size"]) for b in page.get_text("dict", clip=rect)["blocks"]
            for ln in b.get("lines", []) for x in ln["spans"] if x["text"].strip()]


def haut_bas(rect_bas, H):
    """Un rectangle du dessin (origine en bas à gauche : x, y, w, h) dans le repère de pymupdf (origine en haut)."""
    x, y, w, h = rect_bas
    return pymupdf.Rect(x, H - (y + h), x + w, H - y)


def disposition(pdf, rendu, R, T=None, premiers=None):
    """Les fautes de disposition (lues dans le PDF, ce que l'œil voit, et dans le relevé de la mise en page) ; rend
    aussi les mesures de la colonne grise : (part des vues, plus petite cote, cotes par vue). ``T`` : le type (ses
    vues : l'élévation et la vue en plan par défaut ; le pied de poteau, sa vue en plan et sa coupe A-A). ``premiers`` : les
    premiers chapitres, dans l'ordre (par défaut, les limites puis les pinces)."""
    n3 = rendu.note
    f = []
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        pg = dd[0]
        H, W = pg.rect.height, pg.rect.width
        xs, w_c = FE.colonnes_calcul(W)
        gris = haut_bas(n3.colonne_grise, H)
        sp_gris = [x for x in spans(pg, gris) if gris.contains(x[0])]
        # (un titre de section est espacé lettre à lettre : « É L É V A T I O N » — on le lit sans les blancs ; le
        # bloc des HYPOTHÈSES, au bas de la colonne, peut nommer une limite — « Von Mises ≤ fy/γM0 », le calcul manuel
        # du pied de poteau, NA3 4/7 : la recherche s'arrête à son titre)
        h_ = [x[0].y0 for x in sp_gris if re.sub(r"\s+", "", x[1]).upper() == "HYPOTHÈSES"]
        t_gris = re.sub(r"\s+", "", " ".join(x[1] for x in sp_gris if not h_ or x[0].y0 < h_[0])).upper()
        for mot in ("LIMITE", "FY/", "PINCES", "DISTANCE", "ENTRAXE"):
            if mot in t_gris:
                f.append(("colonne grise", mot))
        for v in [re.sub(r"\s+", "", ti).upper() for ti, _f in ((T.vues if T else None) or TX.VUES)]:
            if v not in t_gris:
                f.append(("colonne grise sans", v))
        titres = [x for x in spans(pg) if x[1] in ("Limites", "Pinces et entraxes") and abs(x[2] - MP.S_TITRE) < 0.3]
        lim = [x for x in titres if x[1] == "Limites"]
        if not lim or not all(xs[0] <= x[0].x0 < xs[0] + w_c for x in lim):
            f.append(("« Limites » hors de la 2e colonne", [round(x[0].x0) for x in lim]))
        if R.dist and not [x for x in titres if x[1] == "Pinces et entraxes" and x[0].x0 >= xs[0]]:
            f.append(("« Pinces et entraxes » hors des colonnes de calcul",))
        # les vues : grandes, cotées, lisibles
        h_vues = sum(v["hauteur"] for v in n3.dessins_poses)
        part = h_vues / n3.colonne_grise[3]
        tailles, cotes = [], []
        for v in n3.dessins_poses:
            r = haut_bas((v["x"], v["y"], v["w"], v["h"]), H)
            sp = [x for x in spans(pg, r) if r.contains(x[0])]
            # (02/01/2027, la suite SUIT : l'élévation d'une soudure écrit « Vz = 60 kN » avec son indice — la taille que le peintre lui garde)
            tailles += [x[2] for x in sp if not (re.fullmatch(r"[a-zA-Z,]{1,4}", x[1]) and x[2] >= PEINTRE_.T_MIN_INDICE - 0.01 and any(
                y[2] > 1.3 * x[2] and abs(y[0].x1 - x[0].x0) < 1 and y[0].y0 < x[0].y0 < y[0].y1 for y in sp))]
            cotes.append(sum(1 for x in sp if re.search(r"\d", x[1])))
        # (limitées par la LARGEUR de la colonne — une section seule, un cordon couché, un long joint —, elles sont aussi grandes qu'elle
        # le permet sans en remplir la hauteur)
        large = all(v["largeur"] >= 0.97 * (v["w"] - 2 * n3.P.dessinateur.marge) for v in n3.dessins_poses)
        if part < PART_DESSIN and not large:
            f.append(("vues trop petites", round(part, 2)))
        if not tailles or min(tailles) < 5.95:
            f.append(("texte de dessin sous 6 pt", min(tailles) if tailles else None))
        if not cotes or min(cotes) < COTES_MIN:
            f.append(("vue sans cotes", cotes))
    # l'ordre des chapitres : 1 Limites (2e colonne de la page 1), 2 Pinces, puis les vérifications, le récapitulatif — de la première
    # page qui suffit (``Page.synthese``) : les premiers chapitres, celle qui décide, le tableau de toutes, puis le détail des autres
    ch = n3.chapitres_imprimes
    premiers = premiers or (["limites"] + (["pinces"] if R.dist else []))
    if not ch or ch[0] != (1, premiers[0], 1, 1):
        f.append(("chapitre 1", ch[:1]))
    if [c[1] for c in ch[1:len(premiers)]] != premiers[1:]:
        f.append(("chapitre 2", ch[1:len(premiers)]))
    if [c[0] for c in ch] != list(range(1, len(ch) + 1)) or (ch[-1][1] != "recapitulatif" and not n3.P.synthese):
        f.append(("numérotation", [c[:2] for c in ch]))
    if n3.P.synthese and n3.P.recap.lignes:
        decide = [b.cle for g in n3.P.groupes for b in g.blocs if b.gouverne]
        rang = len(n3.P.chapitres)
        if [c[1:3] for c in ch[rang:rang + len(decide) + 1]] != [(k_, 1) for k_ in decide + ["verifications"]]:
            f.append(("celle qui décide, puis le tableau, en page 1", ch[rang:rang + 2]))
    return f, (part, min(tailles) if tailles else 0.0, cotes)


def hors_cadre(pdf):
    """Les textes qui commencent dans un cadre de calcul (ou la colonne grise) et en passent le trait — ce que l'œil voit
    (NA4 4/7 : l'unité « kg/(mm·cm) » de la règle du bureau des soudures dépassait le cadre de 0,9 pt, « N·mm/mm » des
    platines mordait de 6 pt sur sa marge) ; les pages de plan ne sont pas lues (leurs dessins ne sont pas des cadres)."""
    out = []
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        for pg in dd:
            if "PLAN DE PRINCIPE" in pg.get_text():
                continue
            # (un cadre : un RECTANGLE seul, tracé ou rempli — une hachure coupée par son contour n'en est pas un)
            cadres = [dr["rect"] for dr in pg.get_drawings() if dr["rect"].width > 250 and dr["rect"].height > 500
                      and len(dr["items"]) == 1 and dr["items"][0][0] == "re"]
            for b in pg.get_text("dict")["blocks"]:
                for ln in b.get("lines", []):
                    for sp in ln["spans"]:
                        x0, y0, x1, y1 = sp["bbox"]
                        if sp["text"].strip() and any(c.x0 <= x0 < c.x1 and c.y0 <= (y0 + y1) / 2 <= c.y1 and x1 > c.x1 - PAD_CADRE
                                                      for c in cadres):
                            out.append((pg.number + 1, sp["text"].strip()[:30], round(x1, 1)))
    return out


PAD_CADRE = 2.0              # (pt) l'air que garde un texte avant le trait de son cadre, au moins


f7, mesures, f7h = [], [], []
for tag, pdf, rendu, R, T_ in PDFS:
    fd, m7 = disposition(pdf, rendu, R, T_)
    mesures.append((tag, m7))
    if fd:
        f7.append((tag, fd[:3]))
    if hors_cadre(pdf):
        f7h.append((tag, hors_cadre(pdf)[:3]))
parts = [m[1][0] for m in mesures]
tailles7 = [m[1][1] for m in mesures]
print(f"     colonne grise : les vues y occupent {min(parts):.0%} à {max(parts):.0%} ; plus petite cote imprimée "
      f"{min(tailles7):.2f} pt ; cotes par vue {min(min(m[1][2]) for m in mesures)} au moins")
chk(f"{len(PDFS)} notes : la colonne grise est celle du DESSIN — ses vues en prennent plus de {PART_DESSIN:.0%}, cotées "
    f"({COTES_MIN} cotes par vue au moins), la plus petite imprimée à 6 pt au moins ; aucune limite ni pince n'y est ; "
    "« 1 Limites » est le chapitre 1 en tête de la 2e colonne, « 2 Pinces et entraxes » le suivant, celle qui décide et le tableau "
    "de toutes ensuite, en page 1, puis le détail des autres, numérotés dans l'ordre", not f7, f7[:3])
chk(f"{len(PDFS)} notes : aucun texte ne passe le trait de son cadre (une unité plus large que sa colonne pousse le résultat "
    "à gauche)", not f7h, f7h[:3])
hyp = [(tag, rendu.note.hypotheses_en_colonne) for tag, _p, rendu, _R, _T in PDFS]
chk("… les hypothèses : au bas de la colonne grise quand il reste leur place sous les vues, sinon dans les colonnes de "
    "calcul (jamais perdues)", all("HYPOTHÈSES" in re.sub(r"\s+", "", plat(textes(pdf))) for _t, pdf, _r, _R, _T in PDFS)
    and any(h for _t, h in hyp) and any(not h for _t, h in hyp), hyp[:4])

# les dispositions CASSÉES exprès : chacune rougit le contrôle
PA_ = asm("plat_ame_poteau", "A1")
R_PA_ = A._bilan(A._cfg(PA_), PA_)["R"]
m_pa_ = NA.module_note("plat_ame_poteau")


def faute_sous(mutation, defaire):
    try:
        mutation()
        pdf_ = m_pa_.generer_note(R_PA_, {"nom_projet": "Essai"})
        return disposition(pdf_, m_pa_.dernier_rendu, R_PA_)[0]
    finally:
        defaire()


_cg = MP.NoteA3._colonne_grise


def _limites_en_gris(self, d, x, top, w):
    """L'ancienne disposition : « 1 Limites » en tête de la colonne grise, les vues dessous."""
    lim = self.P.chapitres[0]
    self.P = replace_(self.P, chapitres=list(self.P.chapitres[1:]))     # (une copie : la page sert à chaque passe)
    fr = Frame(x + FE.PAD, top - 2, w - 2 * FE.PAD, FE.BAS + 4)
    d.box(x, FE.BAS, w, top - FE.BAS, fill=self.S.panel)
    self._bloc(d, fr, lim)
    _cg(self, d, x, fr.y, w)


def _pinces_en_gris(self, d, x, top, w):
    """Les pinces rendues à la colonne grise, sous les vues."""
    pin = [b for b in self.P.chapitres if b.cle == "pinces"][0]
    self.P = replace_(self.P, chapitres=[b for b in self.P.chapitres if b.cle != "pinces"])
    _cg(self, d, x, top, w)
    self._bloc(d, Frame(x + FE.PAD, FE.BAS + 140, w - 2 * FE.PAD, FE.BAS + 4), pin)


def _remettre():
    MP.NoteA3._colonne_grise = _cg


def _sans_cotes():
    """Les vues du 10/12 : sans cotes (``lvl`` 0)."""
    TX._vue = lambda T, nom, R: (lambda fs: PL_.dessin_note(getattr(T.schemas, nom)(R, replace_(T.schemas.options_rapport(), lvl=0, fs_force=fs))))


_vue = TX._vue
_tailler = MP.tailler
for titre, mut, defaire, vise in (
        ("« 1 Limites » rendu à la colonne grise", lambda: setattr(MP.NoteA3, "_colonne_grise", _limites_en_gris), _remettre,
         ("colonne grise", "« Limites » hors de la 2e colonne", "chapitre 1")),
        ("les pinces rendues à la colonne grise", lambda: setattr(MP.NoteA3, "_colonne_grise", _pinces_en_gris), _remettre,
         ("colonne grise", "« Pinces et entraxes » hors des colonnes de calcul", "chapitre 2")),
        ("des vues sans cotes (celles du 10/12)", _sans_cotes, lambda: setattr(TX, "_vue", _vue), ("vue sans cotes",)),
        ("des vues réduites de moitié", lambda: setattr(MP, "tailler", lambda v, dz, w, h: _tailler(v, dz, w * 0.5, h * 0.5)),
         lambda: setattr(MP, "tailler", _tailler), ("vues trop petites",))):
    fautes_ = faute_sous(mut, defaire)
    vues_ = {x[0] for x in fautes_}
    chk(f"disposition cassée exprès — {titre} : le contrôle rougit ({', '.join(sorted(vues_))})",
        bool(vues_ & set(vise)), fautes_[:3])
chk("… et sans les mutations, la note du plat d'âme sur poteau est propre", not faute_sous(lambda: None, lambda: None))

# le kit : il ne dépend d'aucun module client ; ce qui a été déplacé n'existe plus qu'à un endroit
# (13/12/2026, relecture NA3 : acier.garde_corps y entre — le kit importait ses seuils de couleur sans que ce contrôle
# le voie ; ils sont désormais une copie nommée du kit, liée par tests/test_note_a3_relecture.py)
CLIENTS = ("acier.assemblages", "acier.corniere", "acier.choix_profil", "acier.soudures", "acier.flambement",
           "acier.garde_corps", "api_web", "modules", "streamlit")
dep = []
KIT = os.path.join(RACINE, "acier", "note_a3")
for f_ in sorted(os.listdir(KIT)):
    if f_.endswith(".py"):
        arbre_ = ast.parse(open(os.path.join(KIT, f_), encoding="utf-8").read())
        for n_ in ast.walk(arbre_):
            mods = ([a.name for a in n_.names] if isinstance(n_, ast.Import)
                    else [n_.module or ""] if isinstance(n_, ast.ImportFrom) else [])
            dep += [(f_, x) for x in mods if x.startswith(CLIENTS)]
chk("le kit (acier/note_a3) n'importe aucun module client (assemblages, cornières, choix de profilé, soudures, "
    "flambement, api_web, Streamlit)", not dep and len([f_ for f_ in os.listdir(KIT) if f_.endswith(".py")]) >= 10, dep)
definitions = {}
# (30/12/2026 : le cartouche et l'en-tête sont dans le gabarit commun à toutes les notes, ndc_pdf/gabarit.py)
for d_, _s, fs in [*os.walk(os.path.join(RACINE, "acier")), (os.path.join(RACINE, "ndc_pdf"), [], ["gabarit.py"])]:
    for f_ in fs:
        if f_.endswith(".py") and "__pycache__" not in d_:
            for n_ in ast.walk(ast.parse(open(os.path.join(d_, f_), encoding="utf-8").read())):
                if isinstance(n_, (ast.FunctionDef, ast.ClassDef)) and n_.col_offset == 0:
                    definitions.setdefault(n_.name, []).append(os.path.relpath(os.path.join(d_, f_), RACINE))
UNIQUES = ("NoteA3", "Sub", "SubFixe", "Developpement", "Limite", "colonnes", "resultat_a3", "taux_vu", "pct_vu", "masquer_taux",
           "masquer", "peindre_cartouche", "en_tete", "bandeau_suite", "tailler", "chapitre_limites", "numeroter", "litteral", "numerique")
doubles = {k: definitions.get(k) for k in UNIQUES if len(definitions.get(k, [])) != 1}
evaluateurs = [f_ for f_ in os.listdir(os.path.join(RACINE, "tests")) if f_.endswith(".py")
               and re.search(r"^def en_python\(", open(os.path.join(RACINE, "tests", f_), encoding="utf-8").read(), re.M)]
chk("pas de copie : chaque pièce du kit n'est définie qu'à un endroit (NoteA3, Sub, colonnes, taux_vu, le cartouche…), "
    "les anciens fichiers n'existent plus (note_a3_page.py, assemblages/developpement.py), l'évaluateur indépendant est "
    "dans un outil de test partagé (tests/note_a3_evaluateur.py)",
    not doubles and not os.path.exists(os.path.join(RACINE, "acier", "assemblages", "note_a3_page.py"))
    and not os.path.exists(os.path.join(RACINE, "acier", "assemblages", "developpement.py"))
    and evaluateurs == ["note_a3_evaluateur.py"], (doubles, evaluateurs))

# ===================================================================== 8. les pages
print("— 8. Les pages : la colonne grise en page 1 seulement, le plan de principe sur sa page, une page de calcul quand "
      "c'est possible")
from acier.note_a3 import document as DOC_, composer as CO_  # noqa: E402
from ndc_pdf.styles import Encre as Encre_  # noqa: E402

PANNEAU = tuple(int(Encre_().panel[i:i + 2], 16) / 255 for i in (1, 3, 5))
# les pages de CALCUL des cas par défaut, figées (avec et sans les taux) — décision du 12/12/2026 : « on essaie de
# limiter une note de calcul à une page quand c'est possible, ou alors à deux pages » ; aucune des quatre premières ne
# tient sur une page sans retirer de formule (voir le rapport de la partie NA3 2/7) ; la platine d'about sur poteau
# (huit vérifications) tient sur une (NA3 3/7) ; le joint par éclisses (dix-huit vérifications, deux combinaisons) sur
# deux, le pied de poteau — son cas neuf est le calcul manuel de la platine — sur une (NA3 4/7) ; 02/01/2027, la première page qui
# suffit : sur deux (celle qui décide y est en grand, avec son image, et le tableau de toutes)
PAGES_DEFAUT = {"doubles_cornieres": 2, "plat_ame": 2, "plat_ame_poteau": 2, "doubles_cornieres_poteau": 2,
                "platine_about": 2, "platine_about_poteau": 1, "eclisses": 2, "platine_beton": 2}


def fonds_gris(page):
    """Les grands fonds gris d'une page (la couleur de la colonne grise, plus de 300 pt de haut), lus dans le PDF."""
    return [d_["rect"] for d_ in page.get_drawings() if d_.get("fill") and d_["rect"].height > 300
            and all(abs(a_ - b_) < 0.006 for a_, b_ in zip(d_["fill"], PANNEAU))]


def pages_fautes(pdf, rendu):
    """Les fautes de pagination d'une note A3 (lues dans le PDF et dans le relevé de la mise en page)."""
    n3 = rendu.note
    f = []
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        W = dd[0].rect.width
        if dd.page_count != n3.pages + 1:
            f.append(("pages", dd.page_count, "calcul", n3.pages))
        # la colonne grise : page 1 seulement ; une page de suite a trois colonnes sur toute la largeur
        for i, pg in enumerate(dd):
            gris = fonds_gris(pg)
            if i == 0 and len(gris) != 1:
                f.append(("page 1 sans colonne grise", len(gris)))
            if i > 0 and gris:
                f.append(("colonne grise en page", i + 1))
        for dp in n3.disposition:
            cad = dp["cadres"]
            if dp["page"] == 1:
                if not dp["grise"] or len(cad) != 2:
                    f.append(("page 1", dp["grise"], len(cad)))
            elif dp["grise"] or len(cad) != 3 or abs(cad[0].x - FE.PAD - FE.M) > 0.5 \
                    or abs(cad[-1].x + cad[-1].w + FE.PAD - (W - FE.M)) > 0.5:
                f.append(("page de suite pas en pleine largeur", dp["page"], len(cad), round(cad[0].x)))
        for i in range(1, n3.pages):
            titres_ = [x for x in spans(dd[i]) if abs(x[2] - MP.S_TITRE) < 0.3 and re.match(r"\d+$", x[1])]
            if not any(x[0].x0 < FE.M + FE.L_GAUCHE for x in titres_):
                f.append(("rien dans l'ancienne colonne grise de la page", i + 1))
        # le plan : la DERNIÈRE page, la sienne, sans aucun calcul
        der = plat(dd[-1].get_text())
        if "PLAN DE PRINCIPE" not in der or "Échelle" not in der:
            f.append(("dernière page sans le plan", der[:60]))
        if any(x in der for x in ("Récapitulatif", "Limites", "η =", "Pinces et entraxes", "sollicitant")):
            f.append(("du calcul sur la page du plan", [x for x in ("Récapitulatif", "Limites", "η =") if x in der]))
        if any("PLAN DE PRINCIPE" in plat(dd[i].get_text()) for i in range(n3.pages)):
            f.append(("le plan sur une page de calcul",))
    ch = n3.chapitres_imprimes
    if not ch or max(c[2] for c in ch) > n3.pages:
        f.append(("chapitre hors des pages de calcul", ch[-1:] if ch else None))
    # le récapitulatif ferme le calcul, la conclusion le suit (dernière page de calcul) ; de la première page qui suffit, la
    # conclusion est au bas de la dernière colonne de la page 1
    if n3.P.conclusion and (n3.conclusion_posee != (1, 2) if n3.P.synthese
                            else n3.conclusion_posee is None or n3.conclusion_posee[0] != n3.pages):
        f.append(("conclusion", n3.conclusion_posee, n3.pages))
    if ch and ch[-1][1] != "recapitulatif" and not n3.P.synthese:
        f.append(("le récapitulatif n'est pas le dernier", ch[-1]))
    return f


f8, pages_ = [], {}
for tag, pdf, rendu, R, T in PDFS:
    fp = pages_fautes(pdf, rendu)
    if fp:
        f8.append((tag, fp[:3]))
    pages_[tag] = rendu.note.pages
print("     pages de calcul : " + " ; ".join(f"{t.split(' · ')[0]}/{t.split(' · ')[1]} {n}" for t, n in pages_.items()
                                           if t.endswith("avec taux")))
chk(f"{len(PDFS)} notes : la colonne grise n'est que sur la PAGE 1 (aucun fond gris ensuite, lu dans le PDF) ; une page "
    "de suite a trois colonnes de calcul sur toute la largeur ; le plan de principe a sa propre page, la dernière, sans "
    "aucun calcul ; la conclusion au bas de la dernière colonne de la page 1", not f8, f8[:3])
fig = {t: n for t, n in pages_.items() if t.split(" · ")[1] == "défaut"}
chk("le nombre de pages de CALCUL des cas par défaut est figé (" + ", ".join(f"{k} {v}" for k, v in PAGES_DEFAUT.items())
    + " ; avec et sans les taux)", all(n == PAGES_DEFAUT[t.split(" · ")[0]] for t, n in fig.items())
    and len(fig) == 2 * len(PAGES_DEFAUT), fig)
# deux pièces aux mêmes limites (même nuance, même classe d'épaisseur) : une seule fois, sous leurs deux noms
lims_ = CO_.limites([D.Limite("Cornières S355", "flexion", Sub("fy/γM0", "fy/gM0", dict(fy=("fy", 355), gM0=("γM0", 1.0)),
                                                                 355.0, "N/mm²", 1)),
                     D.Limite("Poutre portée S355", "flexion", Sub("fy/γM0", "fy/gM0",
                                                                   dict(fy=("fy", 355), gM0=("γM0", 1.0)), 355.0, "N/mm²", 1)),
                     D.Limite("Poteau S355", "flexion", Sub("fy/γM0", "fy/gM0", dict(fy=("fy", 345), gM0=("γM0", 1.0)),
                                                            345.0, "N/mm²", 1))])
chk("… deux pièces aux limites identiques ne les impriment qu'une fois, sous leurs deux noms ; une pièce aux limites "
    "différentes garde les siennes", [p_ for p_, _u in lims_.pieces] == ["Cornières S355" + CO_.SEP_PIECES
                                                                       + "Poutre portée S355", "Poteau S355"],
    lims_.pieces)

# les dispositions CASSÉES exprès : chacune rougit son contrôle (le plat d'âme sur poteau et les doubles cornières)
DC_ = asm("doubles_cornieres", "A1")
R_DC_ = A._bilan(A._cfg(DC_), DC_)["R"]
m_dc_ = NA.module_note("doubles_cornieres")


def fautes_pages(mutation, defaire):
    try:
        mutation()
        pdf_ = m_dc_.generer_note(R_DC_, {"nom_projet": "Essai"})
        return pages_fautes(pdf_, m_dc_.dernier_rendu), m_dc_.dernier_rendu.note.pages
    finally:
        defaire()


_cs, _pied_, _ecrire, _esp, _serre = MP.colonnes_suite, MP.NoteA3._pied, DOC_.ecrire, MP.ESPACE_BLOC, MP.AIR_SERRE


def _gris_partout():
    """L'ancienne page de suite : la colonne grise gardée (son fond peint, deux colonnes de calcul à sa droite)."""
    MP.colonnes_suite = lambda W: FE.colonnes_calcul(W)

    def pied(self, d):
        if self.pages > 1:
            d.box(FE.M, FE.BAS, FE.L_GAUCHE, d.H - 120 - FE.BAS, fill=self.S.panel)
        _pied_(self, d)
    MP.NoteA3._pied = pied


def _plan_partage():
    """L'ancien partage : le plan posé sur la dernière page de calcul (aucune page ouverte pour lui)."""
    def ecrire(page, apres=None, titre=DOC_.TITRE):
        import io as io_
        from ndc_pdf.kit import Doc as Doc_
        tampon = io_.BytesIO()
        d = Doc_(tampon, FE.A3L, title=titre)
        d.new_page(FE.A3L)
        n = MP.NoteA3(page)
        warn = list(n.construire(d)) + (list(apres(d, n)) if apres else [])
        d.save()
        return tampon.getvalue(), n, warn
    DOC_.ecrire = ecrire


def _defaire():
    MP.colonnes_suite, MP.NoteA3._pied, DOC_.ecrire, MP.ESPACE_BLOC, MP.AIR_SERRE = _cs, _pied_, _ecrire, _esp, _serre


def _lache():
    """40 pt entre deux chapitres, et pas de mise en page resserrée qui les ramènerait (§ 9)."""
    MP.ESPACE_BLOC, MP.AIR_SERRE = 40, 1.0


for titre, mut, vise in (
        ("la colonne grise gardée en page 2", _gris_partout,
         ("colonne grise en page", "page de suite pas en pleine largeur", "rien dans l'ancienne colonne grise de la page")),
        ("le plan rangé sur la dernière page de calcul", _plan_partage,
         ("pages", "du calcul sur la page du plan", "le plan sur une page de calcul"))):
    fautes_, _n = fautes_pages(mut, _defaire)
    vues_ = {x[0] for x in fautes_}
    chk(f"disposition cassée exprès — {titre} : le contrôle rougit ({', '.join(sorted(vues_))})",
        bool(vues_ & set(vise)), fautes_[:3])
_f, n_lache = fautes_pages(_lache, _defaire)
chk(f"disposition cassée exprès — une mise en page lâche (40 pt entre deux chapitres) : les doubles cornières par "
    f"défaut passent à {n_lache} pages de calcul, le contrôle des pages figées rougirait", n_lache != PAGES_DEFAUT[
        "doubles_cornieres"], n_lache)
_f, n_ok = fautes_pages(lambda: None, _defaire)
chk("… et sans les mutations, la note des doubles cornières est propre et garde ses pages", not _f
    and n_ok == PAGES_DEFAUT["doubles_cornieres"], (_f[:2], n_ok))

# ===================================================================== 9. les réponses du propriétaire (12/12/2026)
print("— 9. Les réponses du 12/12/2026 : le texte garde sa taille, le plan s'appelle « PLAN DE PRINCIPE », aucune page de "
      "calcul réduite à quelques lignes")
from acier.assemblages.poutre_poutre.doubles_cornieres.note import PlanPrincipe as PlanPrincipe_  # noqa: E402
# (a) « 2 [pages], et on ne réduit pas le texte » : les tailles du kit validé le 10/12/2026 (b58c506), et le texte de
# calcul imprimé à S_CORPS, lu dans le PDF
TAILLES_10_12 = {"S_CORPS": 7.6, "S_TITRE": 10.0, "S_REF": 6.5, "S_GROUPE": 8.2, "S_TAB": 7.3, "S_HYP": 6.9}


def tailles_calcul(pdf, rendu):
    """Les tailles de texte imprimées dans les cadres de calcul de toutes les pages de calcul : {taille: nombre}."""
    compte = {}
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        for dp in rendu.note.disposition:
            pg = dd[dp["page"] - 1]
            for fr in dp["cadres"]:
                r = haut_bas((fr.x - FE.PAD, FE.BAS, fr.w + 2 * FE.PAD, fr.top + 3 - FE.BAS), pg.rect.height)
                for r_, _t, taille in spans(pg, r):
                    if r.contains(r_):
                        compte[round(taille, 1)] = compte.get(round(taille, 1), 0) + 1
    return compte


def fautes_tailles(pdf, rendu):
    """Chaque ligne de calcul imprimée (``lignes_imprimees`` : formule, valeurs remplacées, résultat, dernière ligne)
    porte au moins un texte à S_CORPS ; rien n'est sous S_REF dans les cadres de calcul."""
    c = tailles_calcul(pdf, rendu)
    f = []
    n_lignes = len(rendu.note.lignes_imprimees)
    if c.get(TAILLES_10_12["S_CORPS"], 0) < n_lignes:
        f.append(("des lignes de calcul ne sont pas à S_CORPS", n_lignes, sorted(c.items(), key=lambda x: -x[1])[:3]))
    if c and min(c) < TAILLES_10_12["S_REF"] - 0.05:
        f.append(("texte sous S_REF dans les colonnes de calcul", min(c)))
    return f


ft = [(tag, fautes_tailles(pdf, rendu)) for tag, pdf, rendu, _R, _T in PDFS]
ft = [x for x in ft if x[1]]
_tailles_txt = ", ".join(f"{k} {v}" for k, v in TAILLES_10_12.items())
chk(f"le texte garde sa taille : les constantes du kit sont celles du 10/12/2026 ({_tailles_txt}) ; dans les {len(PDFS)} "
    f"notes, chaque ligne de calcul est imprimée à {TAILLES_10_12['S_CORPS']} pt (lu dans le PDF), rien n'est sous "
    f"{TAILLES_10_12['S_REF']} pt dans les cadres de calcul",
    all(abs(getattr(MP, k) - v) < 1e-9 for k, v in TAILLES_10_12.items()) and not ft, ft[:2])
_corps = MP.S_CORPS
MP.S_CORPS = 7.0                                                  # le texte réduit pour gagner une page
try:
    pdf_ = m_dc_.generer_note(R_DC_, {"nom_projet": "Essai"})
    f_ = fautes_tailles(pdf_, m_dc_.dernier_rendu)
finally:
    MP.S_CORPS = _corps
chk("version cassée exprès — le texte de calcul réduit à 7,0 pt : le contrôle rougit", bool(f_), f_)
# (b) « laisse plan de principe » : le titre de la page du plan, pour les huit types
TITRE_PLAN = "PLAN DE PRINCIPE"


def titre_du_plan(pdf):
    """Le titre de la dernière page (la page du plan) : le plus grand texte qui commence par « PLAN »."""
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        t = [x for x in spans(dd[-1]) if x[1].upper().startswith("PLAN")]
    return max(t, key=lambda x: x[2])[1] if t else None


tp = {}
for tag, pdf, _r, _R, _T in PDFS:
    tp.setdefault(titre_du_plan(pdf), []).append(tag.split(" · ")[0])
chk(f"le plan s'appelle « {TITRE_PLAN} » pour les huit types ({len(PDFS)} notes ; la classe du plan le nomme : "
    "PlanPrincipe.titre_page)", list(tp) == [TITRE_PLAN] and sorted(set(tp[TITRE_PLAN])) == sorted(TOUS)
    and PlanPrincipe_.titre_page == TITRE_PLAN, {k: len(v) for k, v in tp.items()})
PlanPrincipe_.titre_page = "PLAN DE PRODUCTION"                   # le plan renommé
try:
    t_ = titre_du_plan(m_dc_.generer_note(R_DC_, {"nom_projet": "Essai"}))
finally:
    PlanPrincipe_.titre_page = TITRE_PLAN
chk("version cassée exprès — le plan renommé « PLAN DE PRODUCTION » : le contrôle rougit", t_ != TITRE_PLAN, t_)
# (c) aucune page de calcul réduite à quelques lignes (« la fin du récapitulatif et la conclusion seules ») : une page de
# suite porte au moins un chapitre qui y COMMENCE et au moins un quart de colonne
QUELQUES = 0.25


def pages_maigres(rendu):
    n3, out = rendu.note, []
    for dp in n3.disposition[1:]:
        cad = dp["cadres"]
        rempli = sum(fr.top - fr.y for fr in cad) / (cad[0].top - MP.BAS - 4)          # (la colonne ENTIÈRE : une page équilibrée la raccourcit)
        commence = [c[1] for c in n3.chapitres_imprimes if c[2] == dp["page"]]
        if not commence or rempli < QUELQUES:
            out.append((dp["page"], round(rempli, 2), commence[:3]))
    return out


fm = [(tag, pages_maigres(rendu)) for tag, _p, rendu, _R, _T in PDFS]
fm = [x for x in fm if x[1]]
pages_bm = {tag: rendu.note.pages for tag, _p, rendu, _R, _T in PDFS
            if tag.startswith(("doubles_cornieres · BM2 ·", "platine_beton · VAL-A ·"))}
chk(f"aucune page de calcul réduite à quelques lignes ({len(PDFS)} notes : chaque page de suite porte un chapitre qui y "
    f"commence et au moins {QUELQUES:.0%} d'une colonne) ; deux cas dont la mise en page ordinaire finirait par quelques lignes "
    "seules tiennent sur une page de moins — BM2 des doubles cornières et VAL-A du pied de poteau, 2 pages de calcul (avec et "
    "sans les taux)", not fm and len(pages_bm) == 4 and all(n == 2 for n in pages_bm.values()), (fm[:2], pages_bm))


def defaut_sous(mutation):
    """La note des doubles cornières par défaut sous ``mutation`` (défaite ensuite) : (pages maigres, pages de calcul). (02/01/2027 :
    la note BM2, avant la première page qui suffit.)"""
    gardes = (DOC_.ranger, MP.AIR_SERRE)
    try:
        mutation()
        m_dc_.generer_note(R_DC_, {"nom_projet": "Essai"})
        return pages_maigres(m_dc_.dernier_rendu), m_dc_.dernier_rendu.note.pages
    finally:
        DOC_.ranger, MP.AIR_SERRE = gardes


def _ordinaire(page, ouvrir, style=None):
    """La mise en page ordinaire seule : ni resserrée, ni récapitulatif gardé entier."""
    d = ouvrir()
    n = MP.NoteA3(page, style)
    n.construire(d)
    return d, n


maigres_, n_ = defaut_sous(lambda: setattr(DOC_, "ranger", _ordinaire))
chk(f"version cassée exprès — la mise en page ordinaire seule : les doubles cornières par défaut prennent {n_} pages de calcul, la "
    "dernière réduite à quelques lignes — le contrôle rougit", bool(maigres_) and n_ == 3, (maigres_, n_))
maigres_, n_ = defaut_sous(lambda: setattr(MP, "AIR_SERRE", MP.AIR))
chk(f"… et quand resserrer ne retire pas la page (resserrement neutralisé), le détail des vérifications passe à part, sur les pages de "
    f"suite : {n_} pages de calcul, aucune réduite à quelques lignes", not maigres_ and n_ == 3, (maigres_, n_))

# ===================================================================== 10. les cornières d'appui (NA4 2/7)
print("— 10. Les cornières d'appui au gabarit A3 : le dessin coté en colonne grise, « 1 Limites » au chapitre 1, chaque "
      "ligne du moteur imprimée, une page de calcul, le plan de principe sur sa page")
from types import SimpleNamespace  # noqa: E402
from acier.corniere import moteur as M_CO, developpement as DV_CO, note_a3 as N3_CO  # noqa: E402
from acier.corniere import note_a3_plan as PL_CO, note_a3_textes as TX_CO  # noqa: E402
from acier.corniere import developpement_sections as DS_CO, note_a3_sections as SE_CO  # noqa: E402
from acier.note_a3 import dessins as DS_  # noqa: E402


def corniere_(**kw):
    c = M_CO.nouvelle_corniere()
    c.update(kw)
    return c


# le défaut, les deux configurations, les deux modes, l'ELU, la largeur d'appui, la poutre, le pivot haut, la grosse et
# la petite : chaque chemin du moteur, chaque chapitre sans verdict
CAS_CO = [("défaut", [corniere_()]), ("B", [corniere_(nom="Retournée", configuration="B")]),
          ("deux (a = 100, B)", [corniere_(nom="Appui A", a=100), corniere_(nom="Appui B", configuration="B", uV=0, yc=10, dx=0, dy=0)]),
          ("ELU", [corniere_(nom="ELU 60", etat_limite="ELU", R=60)]),
          ("équilibre, pivot haut", [corniere_(nom="Pivot haut", mode="equilibre", yc=40)]),
          ("poutre B", [corniere_(nom="Poutre B", configuration="B", support="poutre", support_haut=160, support_bas=150, Y=45, dy=0)]),
          ("grosse", [corniere_(nom="Grosse", profil="L 250x250x35", X=150, dx=30, Y=180, dy=15, d=24, R=200, L=600, n=4,
                                mode="equilibre")]),
          ("petite", [corniere_(nom="Petite", profil="L 40x40x4", X=25, dx=5, Y=28, dy=2, d=8, R=4, L=200, n=2)]),
          ("inégale, 100 horizontal", [corniere_(nom="Inégale 100", profil="L 150x100x12", aile_horizontale="B", Y=115, X=60, dx=15)])]
PAGES_DEFAUT_CO = 1          # les pages de CALCUL de la cornière par défaut (avec et sans les taux) : une


def pages_de(pdf, debut, n):
    """Les pages ``debut`` (1 = la première) à ``debut + n − 1`` du document : la note d'une cornière, seule."""
    with pymupdf.open(stream=pdf, filetype="pdf") as dd, pymupdf.open() as out:
        out.insert_pdf(dd, from_page=debut - 1, to_page=debut + n - 2)
        return out.tobytes()


def attendu_co(R, cle, lignes_, fin_, sans, numeros, inter=None, mot=""):
    """Les lignes que le moteur des cornières écrit pour le chapitre ``cle`` (une vérification, la largeur efficace ou
    les efforts par ancrage), dans l'ordre d'impression, les renvois lus par leur numéro. (Lot DH, étape 3, Q2 — la note
    sans les taux d'une interaction, marquée par son client : ``inter``, l'``Interaction`` du développement, et ``mot``,
    le verdict du chapitre.) Sans les taux, une ligne marquée s'écrit comme le contrat le dit : un rapport
    (``SubRapport``) sans sa valeur, une reprise par son quotient (``sans``), la somme d'une interaction comparée à sa
    limite par la relation du moteur (« ≤ 1 »), un texte par ``Texte.sans`` (vide : omis), la fin « Σ ≤ 1 : OK » ; avec
    les taux, une somme que seule la note sans les taux écrit (``seulement_sans``) ne l'est pas."""
    out = []
    rel = None if inter is None else f"{'≤' if inter.tient else '>'} {inter.limite}"
    for x in lignes_:
        if isinstance(x, Sub):
            if isinstance(x, D.SubSomme) and x.seulement_sans and not sans:
                continue
            if not (sans and x.nd == -1):
                y = x.sans if (sans and getattr(x, "sans", None) is not None) else x
                g_, m_, r_ = D.colonnes(y)
                if sans and isinstance(x, D.SubRapport):
                    r_ = ""
                elif sans and isinstance(x, D.SubSomme):
                    r_ = rel
                out.append((CO.resoudre(g_, numeros), m_, r_))
        elif isinstance(x, Texte):
            t_ = x.sans if (sans and x.sans is not None) else x.texte
            if t_:
                out.append((CO.resoudre(ST.masquer(t_, sans), numeros), "", ""))
    if fin_ is not None:
        if sans and inter is not None:
            out.append(("fin", f"{inter.somme} {rel} : {mot}"))
        else:
            out.append(("fin", fin_.ed.nom + " " + D.colonnes(fin_.ed)[2], fin_.rd.nom + " " + D.colonnes(fin_.rd)[2])
                       if sans else D.colonnes(fin_.eta))
    return out


def attendu_ailes_co(R, sans, numeros):
    """(NA5) Ce que le côté moteur écrit pour chaque aile (``developpement_sections.ailes``) : ``{clé : (lignes, tableaux)}``
    — les lignes dans l'ordre (la combinaison quand les tableaux en ont plusieurs, les données, la chaîne commune, les
    lignes propres d'une coupe), et chaque tableau : ses en-têtes (symbole, formule) et ses cases, au chiffre de la note."""
    out = {}
    for a in DS_CO.ailes(R):
        ls, tabs = [], []
        plusieurs = len({g.ou for g in a.groupes}) > 1
        for g in a.groupes:
            if plusieurs:
                ls.append((CO.majuscule(g.ou), "", ""))
            if g.donnees:
                ls.append((" · ".join(t_ for _s, t_ in g.donnees), "", ""))
            ls += attendu_co(R, a.cle, g.communes, None, sans, numeros)
            ls += attendu_co(R, a.cle, [p_ for ln in g.lignes for p_ in ln.propres], None, sans, numeros)
            tabs.append(([(k, DS_CO._formule(g.lignes[0].cellules[k])) for k in g.colonnes],
                         [[SE_CO.nombre(ln.cellules[k]) for k in g.colonnes] for ln in g.lignes]))
        out[a.cle] = (ls, tabs)
    return out


f10 = {"disposition": [], "pages": [], "tailles": [], "maigres": [], "lignes": [], "titres": [], "taux": [], "pourcent": [],
       "plan": [], "garde": [], "limites": []}
pages10, n10 = {}, 0
for nom_c, cs in CAS_CO:
    for sans in (False, True):
        tag = f"cornière · {nom_c} · {'sans' if sans else 'avec'} taux"
        doc_ = N3_CO.generer_note({"version": 2, "cornieres": copy.deepcopy(cs)}, {"nom_projet": "Essai", "sans_taux": sans})
        with pymupdf.open(stream=doc_, filetype="pdf") as dd:
            garde_t = dd[0].get_text()
        if "Vert :" in garde_t or "NON CONFORME" in garde_t or "%" in garde_t:
            f10["garde"].append((tag, garde_t[-200:]))
        for r in N3_CO.derniers_rendus:
            RANGEES.append((f"{tag} · {r.nom}", r.note))                  # (le § 15 relit chaque note rangée)
            pdf_ = pages_de(doc_, r.debut, r.note.pages + 1)
            rendu_ = SimpleNamespace(note=r.note)
            R_ = DV_CO.resultat(r.res)
            fd_, _m = disposition(pdf_, rendu_, SimpleNamespace(dist=None), SimpleNamespace(vues=PL_CO.VUES))
            if fd_:
                f10["disposition"].append((tag, r.nom, fd_[:3]))
            fp_ = pages_fautes(pdf_, rendu_)
            if fp_:
                f10["pages"].append((tag, r.nom, fp_[:3]))
            ft_ = fautes_tailles(pdf_, rendu_)
            if ft_:
                f10["tailles"].append((tag, r.nom, ft_[:2]))
            if pages_maigres(rendu_):
                f10["maigres"].append((tag, r.nom, pages_maigres(rendu_)))
            pages10[(tag, r.nom)] = r.note.pages
            if titre_du_plan(pdf_) != TITRE_PLAN:
                f10["plan"].append((tag, r.nom, titre_du_plan(pdf_)))
            # chaque ligne écrite par le moteur, imprimée TELLE QUELLE, dans l'ordre (les vérifications et les deux
            # chapitres sans verdict) ; chaque limite
            par = {}
            for cle_, L_ in r.note.lignes_imprimees:
                par.setdefault(cle_, []).append(imprime(L_))
            numeros = {cle_: num_ for num_, cle_, *_x in r.note.chapitres_imprimes}
            chap = [(DV_CO.CLE_LARGEUR, DV_CO.lignes_largeur(R_), None)] if DV_CO.lignes_largeur(R_) else []
            chap += [(DV_CO.CLE_ANCRAGES, DV_CO.lignes_ancrages(R_), None)]
            for cle_, ls_, fin_ in chap:
                a_, p_ = attendu_co(R_, cle_, ls_, fin_, sans, numeros), par.get(cle_, [])
                n10 += len(a_)
                if a_ != p_:
                    f10["lignes"].append((tag, r.nom, cle_, [x for x in a_ if x not in p_][:2], [x for x in p_ if x not in a_][:2]))
            # (NA5) les deux ailes : leurs lignes telles quelles, et chaque tableau — ses en-têtes, ses cases
            tabs_imp = {}
            for cle_, tab_ in r.note.tableaux_imprimes:
                tabs_imp.setdefault(cle_, []).append(([(c_.symbole, c_.formule) for c_ in tab_.colonnes],
                                                      [list(rg_.cellules) for rg_ in tab_.rangees]))
            for cle_, (a_, tabs_) in attendu_ailes_co(R_, sans, numeros).items():
                p_ = par.get(cle_, [])
                n10 += len(a_) + sum(len(c_) for _e, cs_ in tabs_ for c_ in cs_)
                if a_ != p_ or tabs_ != tabs_imp.get(cle_):
                    f10["lignes"].append((tag, r.nom, cle_, [x for x in a_ if x not in p_][:2], [x for x in p_ if x not in a_][:2],
                                          tabs_ == tabs_imp.get(cle_)))
            lim_att = [(p_, u_, cal_, v_) for p_, us_ in CO.limites(DV_CO.limites(R_)).pieces for u_, cal_, v_ in us_]
            if r.note.limites_imprimees != lim_att:
                f10["limites"].append((tag, r.nom))
            t_ = plat(textes(pdf_))
            manque = [TX_CO.titre(c.v) for c in R_.checks if TX_CO.titre(c.v) not in t_]
            if manque:
                f10["titres"].append((tag, r.nom, manque))
            if sans and "%" in t_:
                f10["pourcent"].append((tag, r.nom, re.findall(r".{30}%", t_)[:2]))
            if not sans and not all(TA.pct_vu(c.eta, c.ok, 1) in t_ for c in R_.checks):
                f10["taux"].append((tag, r.nom))
chk(f"{len(CAS_CO)} notes de cornières × 2 : la colonne grise est le DESSIN — la coupe et l'élévation de l'écran, cotées, "
    "imprimées à 6 pt au moins, plus de la moitié de la colonne ; « 1 Limites » au chapitre 1 de la 2e colonne ; les "
    "vérifications numérotées ensuite, le récapitulatif en dernier", not f10["disposition"], f10["disposition"][:2])
chk("… la colonne grise en page 1 seulement, le plan de principe sur sa propre page, la dernière, sans calcul ; la "
    "conclusion sur la dernière page de calcul ; aucune page de calcul réduite à quelques lignes",
    not f10["pages"] and not f10["maigres"], (f10["pages"][:2], f10["maigres"][:2]))
chk("… le texte de calcul à la taille du kit (lu dans le PDF) ; le plan s'appelle « PLAN DE PRINCIPE »",
    not f10["tailles"] and not f10["plan"], (f10["tailles"][:2], f10["plan"][:2]))
chk(f"… chaque ligne que le moteur des cornières écrit est imprimée TELLE QUELLE, dans l'ordre — les deux tableaux des "
    f"ailes (leurs lignes, chaque en-tête et chaque case), largeur efficace, efforts par ancrage ({n10} lignes et cases) ; "
    f"chaque limite", not f10["lignes"] and not f10["limites"],
    (f10["lignes"][:2], f10["limites"][:2]))
chk("… chaque titre de vérification est dans le PDF ; avec les taux, chacun à une décimale (la règle de l'écran) ; sans "
    "les taux, plus un seul pourcentage", not f10["titres"] and not f10["taux"] and not f10["pourcent"],
    (f10["titres"][:2], f10["taux"][:2], f10["pourcent"][:2]))
chk("… la garde n'a ni légende, ni pastille, ni taux", not f10["garde"], f10["garde"][:2])
fig10 = {t: n for t, n in pages10.items() if " · défaut · " in t[0]}
chk(f"le nombre de pages de CALCUL de la cornière par défaut est figé : {PAGES_DEFAUT_CO} (avec et sans les taux) ; toutes "
    "les notes d'essai tiennent sur une page de calcul", all(n == PAGES_DEFAUT_CO for n in fig10.values()) and len(fig10) == 2
    and all(n == 1 for n in pages10.values()), (fig10, {k: v for k, v in pages10.items() if v != 1}))
# la coupe ne peut pas imprimer son texte à 7 pt dans la colonne grise (ses cotes en files à la taille du texte) : le
# gabarit garde son PLUS GRAND dessin lisible (dessins.T_LISIBLE) — sans ce repli, seize essais vers un dessin minuscule
_res_co = M_CO.verifier(corniere_())
_w_gris = FE.L_GAUCHE - 2 * FE.PAD


def fs_coupe():
    """(fs, texte imprimé, échelle pt/mm) de la coupe par défaut dans la colonne grise."""
    t_ = DS_.tailler(PL_CO.vues(_res_co)[:1], PL_CO.dessinateur(), _w_gris, 10000)
    return t_.dessins[0].fs, t_.textes[0], (_w_gris - 2 * PL_CO.dessinateur().marge) / t_.dessins[0].viewbox[2]


fs_, t_co, e_co = fs_coupe()
_lisible, _fs_max = DS_.T_LISIBLE, PL_CO.FS_MAX
DS_.T_LISIBLE, PL_CO.FS_MAX = 99.0, 99.0               # le repli neutralisé : la vue court après 7 pt
try:
    fs_mut, t_mut, e_mut = fs_coupe()
finally:
    DS_.T_LISIBLE, PL_CO.FS_MAX = _lisible, _fs_max
chk(f"colonne grise : la coupe par défaut garde son plus grand dessin lisible — texte des cotes {t_co:.2f} pt (≥ "
    f"{DS_.T_LISIBLE} pt), {e_co:.2f} pt par mm ; version cassée exprès (le repli neutralisé) : {e_mut:.2f} pt par mm, un "
    f"dessin {e_co / e_mut:.1f} fois plus petit pour un texte de {t_mut:.2f} pt — le contrôle rougit",
    t_co >= DS_.T_LISIBLE - 0.01 and e_co >= 0.75 and e_co > 1.5 * e_mut, (fs_, t_co, e_co, fs_mut, t_mut, e_mut))

# ===================================================================== 11. le choix de profilé (NA4 3/7)
print("— 11. Le choix de profilé au gabarit A3 : la barre et la section cotées en colonne grise, les charges d'abord, les "
      "limites, chaque ligne du moteur imprimée, une ou deux pages de calcul, pas de page de plan")
from api_web import note_profil_a3 as N3_PR, note_profil_page as PG_PR, profil as P_PR  # noqa: E402
from acier.barre import developpement as DV_PR  # noqa: E402


def barre_(*saisies, impression="deux"):
    e_ = P_PR.etat_de([P_PR.barre_neuve()], impression=impression)
    for chemin_, valeur_ in saisies:
        if chemin_ == "profil":
            P_PR.choisir_section(e_, "profil", valeur_)
        else:
            assert P_PR.modifier(e_, chemin_.split("/"), valeur_) is None, (chemin_, valeur_)
    return e_


EFFORTS_PR = (("mode", "efforts"), ("efforts/elu/N", "400"), ("efforts/elu/My", "45"), ("efforts/elu/Vz", "30"),
              ("efforts/service/N", "290"), ("efforts/service/My", "32"), ("efforts/service/Vz", "21"))
# le défaut (les deux méthodes, l'âme bloquée faute de ss), chaque option d'impression, les efforts imposés, une continue,
# un tube, la poutre de reprise (un raidisseur, son tableau avant / après), une console comprimée (non couvert)
CAS_PR = [("défaut", barre_()), ("ELS seule", barre_(impression="historique")), ("Eurocode 3 seul", barre_(impression="ec3")),
          ("poteau en efforts imposés", barre_(("nom", "PT1"), ("profil", "HEB 200"), *EFFORTS_PR)),
          ("continue", barre_(("nom", "C1"), ("modele", "continue"), ("travees/+", 1))),
          ("tube rond", barre_(("nom", "R1"), ("profil", "CHS 219.1x6.3"), *EFFORTS_PR)),
          ("poutre de reprise", barre_(("nom", "PR1"), ("profil", "HEB 300"), ("travees/0", "4"), ("appuis/ss", "200"), ("appuis/c", "0"),
                                       ("cas/0/charges/0/type", "P"), ("cas/0/charges/0/v", "300"), ("cas/1/charges/0/type", "P"),
                                       ("cas/1/charges/0/v", "180"), ("cas/0/charges/0/ss", "0"), ("cas/1/charges/0/ss", "0"),
                                       ("maintiens/0/x", "2"))),
          ("console comprimée", barre_(("nom", "K1"), ("modele", "console"), ("travees/0", "3"), ("maintiens/0/-", "1"), ("cas/0/N", "50")))]
PAGES_DEFAUT_PR = 2          # les pages de CALCUL de la barre par défaut (avec et sans les taux) : deux


def fautes_pages_pr(pdf, n3):
    """La pagination d'une note de barre : la colonne grise en page 1 seulement, une page de suite en pleine largeur,
    une ou deux pages de calcul, aucune page de plan."""
    f = []
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        if dd.page_count != n3.pages:
            f.append(("pages", dd.page_count, n3.pages))
        for i, pg in enumerate(dd):
            gris = fonds_gris(pg)
            if (i == 0) != bool(gris):
                f.append(("colonne grise", i + 1, len(gris)))
            if "PLAN DE PRINCIPE" in pg.get_text():
                f.append(("une page de plan", i + 1))
    for dp in n3.disposition:
        if (dp["page"] == 1) != dp["grise"] or len(dp["cadres"]) != (2 if dp["page"] == 1 else 3):
            f.append(("disposition", dp["page"], dp["grise"], len(dp["cadres"])))
    if not 1 <= n3.pages <= 2:
        f.append(("pages de calcul", n3.pages))
    if n3.conclusion_posee != (1, 2):
        f.append(("conclusion", n3.conclusion_posee))
    return f


f11 = {"disposition": [], "pages": [], "tailles": [], "maigres": [], "lignes": [], "titres": [], "taux": [], "pourcent": [],
       "limites": [], "tableau": []}
pages11, n11 = {}, 0
for nom_b, e_b in CAS_PR:
    for sans in (False, True):
        tag = f"barre · {nom_b} · {'sans' if sans else 'avec'} taux"
        doc_ = N3_PR.generer_note(copy.deepcopy(e_b), {"nom_projet": "Essai", "sans_taux": sans})
        for r in N3_PR.derniers_rendus:
            RANGEES.append((f"{tag} · {r.nom}", r.note))                  # (le § 15 relit chaque note rangée)
            pdf_ = pages_de(doc_, r.debut, r.note.pages)
            rendu_ = SimpleNamespace(note=r.note)
            # (02/01/2027 : les charges et les efforts d'abord, puis les limites — « d'abord les données »)
            premiers_ = [PG_PR.CLE_CHARGES, PG_PR.CLE_MAX, "limites"] if r.el["mode"] != "efforts" else [PG_PR.CLE_EFFORTS, "limites"]
            fd_, _m = disposition(pdf_, rendu_, SimpleNamespace(dist=None), SimpleNamespace(vues=[(v.titre, None) for v in r.page.vues]), premiers_)
            if fd_:
                f11["disposition"].append((tag, fd_[:3]))
            fp_ = fautes_pages_pr(pdf_, r.note)
            if fp_:
                f11["pages"].append((tag, fp_[:3]))
            ft_ = fautes_tailles(pdf_, rendu_)
            if ft_:
                f11["tailles"].append((tag, ft_[:2]))
            if pages_maigres(rendu_):
                f11["maigres"].append((tag, pages_maigres(rendu_)))
            pages11[tag] = r.note.pages
            # le tableau des vérifications : chacune y a sa rangée
            R_ = PG_PR.resultat_note(r.el, r.res, e_b.get("impression", "deux"))
            juge_ = {c.key: c.v["statut"] in ("ok", "nok") for c in R_.checks}
            tait_ = tableau_tait(pdf_, r.note, [(c.key, "" if sans or not c.active else TA.pct_vu(c.eta, c.ok if juge_[c.key] else False, 1),
                                                 ST.verdict(c.ok) if juge_[c.key] else PG_PR._mot(c.v), c.ok and c.active) for c in R_.checks])
            if tait_:
                f11["tableau"].append((tag, tait_[:2]))
            # chaque ligne écrite par le moteur (le développement), imprimée TELLE QUELLE, dans l'ordre ; chaque limite
            par = {}
            for cle_, L_ in r.note.lignes_imprimees:
                par.setdefault(cle_, []).append(imprime(L_))
            numeros, blocs_ = numeros_de(r.note), porteurs(r.note)
            for c in R_.checks:
                if not c.active:
                    continue
                dv_ = DV_PR.developpement(R_, c)
                b_ = blocs_.get(c.key)
                mot_ = ST.verdict(b_.ok, b_.verdict, b_.mot) if b_ is not None else ""
                a_ = attendu_co(R_, c.key, dv_.lignes, dv_.fin, sans, numeros, dv_.interaction, mot_)
                lues_ = par.get(b_.cle if b_ else c.key, [])
                p_ = [x for x in lues_ if x in a_ or x[0] == "fin" or not x[1]]
                n11 += len(a_)
                if b_ is not None and b_.cle != c.key:                    # (une jumelle : « Appuis A et B »)
                    tues_ = lignes_tues([x for x in a_[:-1] if x[1]] + a_[-1:], lues_, b_, c.key)
                    if tues_:
                        f11["lignes"].append((tag, c.key, tues_[:2]))
                elif [x for x in a_ if x[0] != "fin" and x[1]] != [x for x in p_ if x[0] != "fin" and x[1]] or a_[-1] not in lues_:
                    f11["lignes"].append((tag, c.key, [x for x in a_ if x not in lues_][:2]))
            lim_att = [(p_, u_, cal_, v_) for p_, us_ in CO.limites(DV_PR.limites(R_)).pieces for u_, cal_, v_ in us_]
            if r.note.limites_imprimees != lim_att:
                f11["limites"].append((tag, r.note.limites_imprimees[:2], lim_att[:2]))
            t_ = plat(textes(pdf_))
            # (NA4 7/7, suit la note : le titre de l'écran sans l'article que sa référence donne — note_profil_page.titre)
            manque = [PG_PR.titre(c.v) for c in R_.checks
                      if not (titre_dit(PG_PR.titre(c.v), blocs_.get(c.key)) and plat(blocs_[c.key].titre) in t_)]
            if manque:
                f11["titres"].append((tag, manque))
            if sans and "%" in t_:
                f11["pourcent"].append((tag, re.findall(r".{30}%", t_)[:2]))
            if not sans and not all(TA.pct_vu(c.eta, c.ok if c.v["statut"] in ("ok", "nok") else False, 1) in t_
                                    for c in R_.checks if c.active):
                f11["taux"].append(tag)
chk(f"{len(CAS_PR)} notes de barres × 2 : la colonne grise est le DESSIN — la barre chargée et la section cotées (la section "
    "seule en efforts imposés), imprimées à 6 pt au moins ; les charges puis les efforts et la flèche (ou les efforts imposés) "
    "d'abord, les limites ensuite, puis celle qui décide et le tableau de toutes, en page 1 ; chaque vérification y a sa rangée",
    not f11["disposition"] and not f11["tableau"], (f11["disposition"][:2], f11["tableau"][:2]))
chk("… la colonne grise en page 1 seulement, les pages de suite en pleine largeur ; une ou deux pages de calcul, aucune page "
    "de plan (pas de planche à l'échelle) ; la conclusion au bas de la page 1 ; aucune page réduite à quelques lignes",
    not f11["pages"] and not f11["maigres"], (f11["pages"][:2], f11["maigres"][:2]))
chk("… le texte de calcul à la taille du kit (lu dans le PDF)", not f11["tailles"], f11["tailles"][:2])
chk(f"… chaque ligne que le moteur écrit (acier/barre/developpement.py) est imprimée TELLE QUELLE, dans l'ordre — et la "
    f"dernière ligne ({n11} lignes) ; chaque limite", not f11["lignes"] and not f11["limites"], (f11["lignes"][:2], f11["limites"][:1]))
chk("… chaque titre de vérification est dans le PDF ; avec les taux, chacun à une décimale (la règle de l'écran du site) ; "
    "sans les taux, plus un seul pourcentage", not f11["titres"] and not f11["taux"] and not f11["pourcent"],
    (f11["titres"][:2], f11["taux"][:2], f11["pourcent"][:2]))
fig11 = {t: n for t, n in pages11.items() if " · défaut · " in t}
chk(f"le nombre de pages de CALCUL de la barre par défaut est figé : {PAGES_DEFAUT_PR} (avec et sans les taux)",
    all(n == PAGES_DEFAUT_PR for n in fig11.values()) and len(fig11) == 2, fig11)
# le kit écrit les facteurs d'unités du moteur des barres : 10¹ à 10⁸, ôtés de la forme littérale ; π devant son exposant
s_k = D.Sub("x", "pi**2*E*I/L**2/1e5 + M*1e3/W*1e1", dict(E=("E", 210000.0), I=("Iy", 8356.5), L=("L", 6000.0), M=("M", 2.5),
                                                       W=("W", 557.1)), 0.0, "")
g_k, m_k, _r = D.colonnes(s_k)
chk("le kit : un facteur d'unités en puissance de dix (« /1e5 », « *1e3 », « *1e1 ») s'écrit « 10⁵ », « 10³ », « 10 » dans "
    "la forme numérique et quitte la forme littérale ; π² s'écrit « π² »",
    g_k == "x = π²·E·Iy/L² + M/W" and m_k == "= π² × 210\u202f000 × 8\u202f357/6\u202f000²/10⁵ + 2,5 × 10³/557,1 × 10", (g_k, m_k))

# ===================================================================== 12. les soudures (NA4 4/7)
print("— 12. Les soudures au gabarit A3 : le croquis coté en colonne grise, « 1 Limites » au chapitre 1, les cordons et leur "
      "groupe, chaque ligne du moteur imprimée, une page de calcul (deux au plus), pas de page de plan")
from acier.soudures import developpement as DV_SO, etat as ET_SO, note as N3_SO, note_calcul as LN_SO  # noqa: E402
from acier.soudures.affichage import taux_texte as TX_SO  # noqa: E402
from api_web import commun as C_SO, soudures as S_SO  # noqa: E402


def soudure_(*saisies, base=None):
    e_ = base() if base else S_SO.etat_bureau()
    for ch_, v_ in saisies:
        m_ = S_SO.modifier(e_, ch_.split("/"), v_)
        assert not m_ or isinstance(m_, C_SO.Info), (ch_, v_, m_)
    return e_


def gabarit_(cfg, params=None, efforts=None, methode=None):
    e_ = ET_SO.nouvel_etat()
    c_ = ET_SO.nouveau_cas(cfg)
    c_["params"].update(params or {})
    c_["efforts"].update(efforts or {})
    c_["methode"].update(methode or {})
    e_["cas"] = [c_]
    return e_


# le C du bureau (le défaut de l'écran, cas de la recette), les exemples publiés (deux plats, le montant CHS), la règle du
# bureau, la méthode simplifiée, la pièce à pleine pénétration, un profilé sous six efforts, un cercle et un segment (arcs et
# hors-plan), un verdict interrompu (le doublon) et une note sans charge
e_dbl = soudure_(("prereglage", "perso"))
ET_SO.cas_actif(e_dbl)["params"]["elements"].append(copy.deepcopy(ET_SO.cas_actif(e_dbl)["params"]["elements"][0]))
CAS_SO = [("défaut", soudure_()), ("deux plats", soudure_(("deux_plats/mode", "symetrie"), ("efforts/Vy", "-65"))),
          ("montant CHS", soudure_(base=S_SO.etat_montant)), ("règle du bureau", soudure_(("methode/mode", "els"))),
          ("simplifiée", soudure_(("methode/ec", "simplifiee"))), ("pleine pénétration", gabarit_("C7", {"penetration": "partielle", "p": 6})),
          ("profilé, six efforts", gabarit_("C5", {"profil": "HEA 200"}, {"N": -40, "Vz": 60, "Vy": 10, "My": -25, "Mz": 3, "T": 2})),
          ("cercle et segment", gabarit_("C8", {"elements": [{"type": "arc", "xc": 0, "yc": 0, "r": 60, "ang1": 0, "ang2": 360, "a": 4,
                                                              "cote": 1, "troncons": {"n": 3, "l": 50}},
                                                             {"type": "segment", "x1": -120, "y1": -80, "x2": 120, "y2": -80, "a": 5,
                                                              "cote": 1}]}, {"N": 20, "Vx": 10, "Vy": -30, "Mx": 2, "Mz": 1})),
          ("doublon", S_SO.normaliser(e_dbl)), ("sans charge", soudure_(("prereglage", "c_gauche"), base=S_SO.nouvel_etat))]
PAGES_DEFAUT_SO = 1          # les pages de CALCUL du C du bureau (avec et sans les taux) : une


def fautes_pages_so(pdf, n3):
    """La pagination d'une note de soudure : la colonne grise en page 1 seulement, une page de suite en pleine largeur,
    une ou deux pages de calcul, aucune page de plan, la conclusion sur la dernière."""
    f = []
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        if dd.page_count != n3.pages:
            f.append(("pages", dd.page_count, n3.pages))
        for i, pg in enumerate(dd):
            if (i == 0) != bool(fonds_gris(pg)):
                f.append(("colonne grise", i + 1))
            if "PLAN DE PRINCIPE" in pg.get_text():
                f.append(("une page de plan", i + 1))
    for dp in n3.disposition:
        if (dp["page"] == 1) != dp["grise"] or len(dp["cadres"]) != (2 if dp["page"] == 1 else 3):
            f.append(("disposition", dp["page"], dp["grise"], len(dp["cadres"])))
    if not 1 <= n3.pages <= 2:
        f.append(("pages de calcul", n3.pages))
    if n3.conclusion_posee != (1, 2):
        f.append(("conclusion", n3.conclusion_posee))
    return f


f12 = {"disposition": [], "pages": [], "tailles": [], "maigres": [], "lignes": [], "titres": [], "taux": [], "pourcent": [],
       "limites": [], "tableau": [], "garde": [], "cadre": []}
pages12, n12 = {}, 0
for nom_s, e_s in CAS_SO:
    for sans in (False, True):
        tag = f"soudure · {nom_s} · {'sans' if sans else 'avec'} taux"
        doc_ = N3_SO.generer_note(copy.deepcopy(e_s), None, {"nom_projet": "Essai", "sans_taux": sans})
        with pymupdf.open(stream=doc_, filetype="pdf") as dd:
            if "Vert :" in dd[0].get_text() or fonds_gris(dd[0]):
                f12["garde"].append(tag)
        if hors_cadre(doc_):
            f12["cadre"].append((tag, hors_cadre(doc_)[:2]))
        r = N3_SO.derniers_rendus[0]
        RANGEES.append((tag, r.note))                                     # (le § 15 relit chaque note rangée)
        pdf_ = pages_de(doc_, r.debut, r.note.pages)
        rendu_ = SimpleNamespace(note=r.note)
        R_ = DV_SO.resultat(r.calc.cas, r.calc.res, LN_SO.charge_posee(r.calc.cas))
        premiers_ = ["limites", "cordons", DV_SO.CLE_GROUPE] if R_.checks else ["cordons"]
        fd_, _m = disposition(pdf_, rendu_, SimpleNamespace(dist=None), SimpleNamespace(vues=[(v.titre, None) for v in r.page.vues]), premiers_)
        # (l'élévation d'une pièce posée et la coupe de deux plats sont des schémas (une cote de hauteur, aucune) à côté du croquis
        # coté ; une note sans limite — un verdict interrompu, une note sans charge — commence par les cordons)
        if len(r.page.vues) > 1 and _m[2] and _m[2][0] >= COTES_MIN:     # (le croquis coté ; l'encart : un schéma)
            fd_ = [x for x in fd_ if x[0] != "vue sans cotes"]
        if not R_.checks:
            fd_ = [x for x in fd_ if x[0] != "« Limites » hors de la 2e colonne"]
        if fd_:
            f12["disposition"].append((tag, fd_[:3]))
        fp_ = fautes_pages_so(pdf_, r.note)
        if fp_:
            f12["pages"].append((tag, fp_[:3]))
        ft_ = fautes_tailles(pdf_, rendu_)
        if ft_:
            f12["tailles"].append((tag, ft_[:2]))
        if pages_maigres(rendu_):
            f12["maigres"].append((tag, pages_maigres(rendu_)))
        pages12[tag] = r.note.pages
        tait_ = tableau_tait(pdf_, r.note, [(c.key, "" if sans else TX_SO(c.eta), ST.verdict(c.ok), c.ok) for c in R_.checks]) if R_.checks else []
        if tait_:
            f12["tableau"].append((tag, tait_[:2]))
        # chaque ligne écrite par le moteur (acier/soudures/developpement.py), imprimée TELLE QUELLE, dans l'ordre : les
        # vérifications (et leur dernière ligne), le groupe, le transport en G, la force par mm, les contraintes ; chaque limite
        par = {}
        for cle_, L_ in r.note.lignes_imprimees:
            par.setdefault(cle_, []).append(imprime(L_))
        numeros = {cle_: num_ for num_, cle_, *_x in r.note.chapitres_imprimes}
        blocs_ = [(c.key, DV_SO.developpement(R_, c).lignes, DV_SO.developpement(R_, c).fin) for c in R_.checks]
        if R_.checks:
            blocs_ += [(DV_SO.CLE_GROUPE, DV_SO.lignes_groupe(R_), None), (DV_SO.CLE_TRANSPORT, DV_SO.lignes_transport(R_), None),
                       (DV_SO.CLE_FLUX, DV_SO.lignes_flux(R_), None), (DV_SO.CLE_GORGE, DV_SO.lignes_gorge(R_), None)]
        for cle_, lignes_, fin_ in blocs_:
            a_ = attendu_co(R_, cle_, lignes_, fin_, sans, numeros)
            n12 += len(a_)
            if [x for x in a_ if x[0] != "fin"] != [x for x in par.get(cle_, []) if x[0] != "fin"] or (fin_ is not None and a_[-1] not in par.get(cle_, [])):
                f12["lignes"].append((tag, cle_, [x for x in a_ if x not in par.get(cle_, [])][:2]))
        lim_att = [(p_, u_, cal_, v_) for p_, us_ in CO.limites(DV_SO.limites(R_)).pieces for u_, cal_, v_ in us_] if R_.checks else []
        if r.note.limites_imprimees != lim_att:
            f12["limites"].append((tag, r.note.limites_imprimees[:2], lim_att[:2]))
        t_ = plat(textes(pdf_))
        manque = [c.titre for c in R_.checks if plat(c.titre) not in t_]
        if manque:
            f12["titres"].append((tag, manque))
        if sans and "%" in t_:
            f12["pourcent"].append((tag, re.findall(r".{30}%", t_)[:2]))
        if not sans and not all(plat(TX_SO(c.eta)) in t_ for c in R_.checks):
            f12["taux"].append(tag)
chk(f"{len(CAS_SO)} notes de soudures × 2 : la colonne grise est le DESSIN — le croquis de l'écran, coté, imprimé à 6 pt au "
    "moins (et l'élévation d'une pièce posée ou la coupe de deux plats) ; « 1 Limites » au chapitre 1 de la 2e colonne, les "
    "cordons et leur groupe ensuite, puis celle qui décide et le tableau de toutes ; la garde sans légende",
    not f12["disposition"] and not f12["tableau"] and not f12["garde"], (f12["disposition"][:2], f12["tableau"][:2], f12["garde"][:2]))
chk("… la colonne grise en page 1 seulement, les pages de suite en pleine largeur ; une ou deux pages de calcul, aucune page "
    "de plan (pas de planche à l'échelle) ; la conclusion au bas de la page 1 ; aucune page réduite à quelques lignes",
    not f12["pages"] and not f12["maigres"], (f12["pages"][:2], f12["maigres"][:2]))
chk("… le texte de calcul à la taille du kit (lu dans le PDF)", not f12["tailles"], f12["tailles"][:2])
chk(f"… chaque ligne que le moteur écrit (acier/soudures/developpement.py : les vérifications, le groupe, le transport, la force "
    f"par mm, les contraintes) est imprimée TELLE QUELLE, dans l'ordre — et la dernière ligne ({n12} lignes) ; chaque limite",
    not f12["lignes"] and not f12["limites"], (f12["lignes"][:2], f12["limites"][:1]))
chk("… chaque titre de vérification est dans le PDF ; avec les taux, chacun par la règle de l'écran des soudures (une "
    "décimale, deux près de 100 %) ; sans les taux, plus un seul pourcentage", not f12["titres"] and not f12["taux"] and not f12["pourcent"],
    (f12["titres"][:2], f12["taux"][:2], f12["pourcent"][:2]))
chk("… aucun texte ne passe le trait de son cadre (« kg/(mm·cm) » de la règle du bureau)", not f12["cadre"], f12["cadre"][:2])
_vrai_xr = MP.NoteA3._x_resultats
MP.NoteA3._x_resultats = lambda self, d, x0, w, L: x0 + w - (MP.W_UNITE if L.unite or L.resultat else 0)
try:
    hc_ = hors_cadre(N3_SO.generer_note(copy.deepcopy(dict(CAS_SO)["règle du bureau"]), None, {"nom_projet": "Essai"}))
finally:
    MP.NoteA3._x_resultats = _vrai_xr
chk("mutation — la colonne des unités à largeur fixe (le kit d'avant) : « kg/(mm·cm) » passe le trait, le contrôle rougit",
    any("kg/(mm·cm)" in x[1] for x in hc_), hc_[:2])
fig12 = {t: n for t, n in pages12.items() if " · défaut · " in t}
chk(f"le nombre de pages de CALCUL du C du bureau est figé : {PAGES_DEFAUT_SO} (avec et sans les taux)",
    all(n == PAGES_DEFAUT_SO for n in fig12.values()) and len(fig12) == 2, fig12)
vrai_lim = DV_SO.limites
DV_SO.limites = lambda R: []
try:
    doc_ = N3_SO.generer_note(copy.deepcopy(CAS_SO[0][1]), None, {"nom_projet": "Essai"})
finally:
    DV_SO.limites = vrai_lim
r_ = N3_SO.derniers_rendus[0]
chk("mutation — les limites tues : le contrôle du chapitre 1 rougit",
    [c_[1] for c_ in r_.note.chapitres_imprimes][:1] != ["limites"])


# ===================================================================== 13. le branchement des trois modules (NA4 5/7)
print("— 13. Les cornières, le choix de profilé et les soudures branchés : le site et le paquet de la note disent la "
      "même note A3")
sys.path.insert(0, os.path.join(RACINE, "site", "web"))
try:
    import construire as K_SITE  # noqa: E402
finally:
    sys.path.pop(0)
from api_web import corniere as S_CO, note_cas as NCAS, note_corniere as NC_CO, note_profil as NP_PR  # noqa: E402

MODULES13 = {"corniere": S_CO, "profil": P_PR, "soudures": S_SO}


def site_(cle, etat, infos=INFOS):
    """La note du site d'un module : demandée au routeur, comme la page la demande."""
    r = json.loads(RT.traiter(json.dumps({"module": cle, "action": "telecharger", "etat": copy.deepcopy(etat),
                                          "quoi": "note_pdf", "infos": infos})))
    assert r.get("ok"), (cle, r.get("erreur"))
    return base64.b64decode(r["fichier"]["base64"])


def seul_(cle, etat):
    """Le générateur A3 du module, seul, sur l'état que le routeur lui passe (normalisé) et les « infos » que le site
    en tire (``infos_doc`` des cornières et des barres, ``note_cas.infos_du_document`` des soudures)."""
    e_ = MODULES13[cle].normaliser(copy.deepcopy(etat))
    if cle == "corniere":
        e_ = {k_: v_ for k_, v_ in e_.items() if k_ != S_CO.CLE_AVIS}
        return N3_CO.generer_note(e_, NC_CO.infos_doc(e_, INFOS))
    if cle == "profil":
        return N3_PR.generer_note(e_, NP_PR.infos_doc(e_, INFOS))
    return N3_SO.generer_document(e_, NCAS.infos_du_document(S_SO.NOTE, e_, INFOS))


RICHES13 = {}
for cle_ in MODULES13:
    ns_ = {}
    exec(K_SITE.NOTES_RELEVE[cle_], ns_)
    RICHES13[cle_] = ns_["etat"]
CAS13 = [("corniere", "la note riche du relevé (trois cornières)", RICHES13["corniere"]), ("corniere", "le défaut", S_CO.nouvel_etat()),
         ("profil", "la note riche du relevé (trois barres)", RICHES13["profil"]), ("profil", "le défaut", dict(CAS_PR)["défaut"]),
         ("soudures", "la note riche du relevé (deux cas)", RICHES13["soudures"]), ("soudures", "le C du bureau", dict(CAS_SO)["défaut"])]


def fautes_site(cas13):
    """Ce que le site imprime : chaque page en A3 paysage, et le texte page à page du générateur A3 seul."""
    f_ = []
    for cle_, nom_, e_ in cas13:
        doc_ = site_(cle_, e_)
        if not all(est(x, A3_PT) for x in formats(doc_)):
            f_.append((cle_, nom_, "pas tout en A3 paysage", formats(doc_)[:3]))
        elif textes(doc_) != textes(seul_(cle_, e_)):
            f_.append((cle_, nom_, "pages ≠ celles du générateur A3 seul"))
    return f_


f13 = fautes_site(CAS13)
chk(f"le site ({len(CAS13)} notes : la note riche du relevé et le défaut de chaque module) : la note des cornières, du "
    "choix de profilé et des soudures est ENTIÈRE en A3 paysage, page à page celle du générateur A3 seul", not f13, f13)


def note_a4_(etat_ou_cornieres, infos=None, chemin=None):
    """(mutation) Une note au format d'AVANT : une page A4 paysage, la signature du générateur. L'ancienne note A4 des
    cornières (acier/corniere/note.py, du code mort) servait ici ; elle est retirée le 27/12/2026 avec l'application
    Streamlit (migration vers le seul site, étape 3)."""
    from reportlab.pdfgen import canvas
    t_ = io.BytesIO()
    c_ = canvas.Canvas(t_, pagesize=(A4_PT[1], A4_PT[0]))
    c_.drawString(72, 72, "note au format A4")
    c_.showPage()
    c_.save()
    return t_.getvalue()


_vrai_gn = N3_CO.generer_note
N3_CO.generer_note = note_a4_                                    # le site rebranché sur une note A4
try:
    f13m = fautes_site(CAS13[1:2])
finally:
    N3_CO.generer_note = _vrai_gn
chk("mutation — les cornières rebranchées sur une note A4 (le format d'avant) : le contrôle « tout en A3 » rougit",
    f13m and "A3" in f13m[0][2], f13m)

# (27/12/2026, étape 3 de la migration : les contrôles « Streamlit — soudures : le bouton 📄 Note … », sa mutation,
#  « Streamlit — cornières et choix de profilé : leur écran n'a pas de bouton PDF », « l'aide du bouton PDF est UNE
#  phrase du gabarit » et sa mutation sont partis avec les écrans dont ils lisaient la source)
# ce que chaque note charge, relevé comme la construction du site le relève (un sous-processus par module, comme dans
# le navigateur : site/web/construire.releve_note)
rel13 = K_SITE.releve_note(list(MODULES13))["par_module"]
# le paquet de la note (site/web/construire.py) : la construction RELÈVE ce que chaque note A3 charge — le développement
# du moteur, les fichiers de la note, le kit — et le paquet construit (note.zip, à côté de moteur.zip) les porte
ATTENDUS13 = {"corniere": ("acier/corniere/developpement.py", "acier/corniere/note_a3.py", "acier/corniere/note_a3_plan.py",
                           "acier/corniere/note_a3_textes.py"),
              "profil": ("acier/barre/developpement.py", "api_web/note_profil_a3.py", "api_web/note_profil_page.py",
                         "api_web/note_profil_vues.py"),
              "soudures": ("acier/soudures/developpement.py", "acier/soudures/note.py", "acier/soudures/note_a3_textes.py",
                           "acier/soudures/note_a3_vues.py")}
KIT13 = tuple(f_ for f_ in NCAS.KIT_A3)
import zipfile  # noqa: E402
with zipfile.ZipFile(os.path.join(RACINE, "site", "web", "moteur", "note.zip")) as z_:
    dans_note = set(z_.namelist())
with zipfile.ZipFile(os.path.join(RACINE, "site", "web", "moteur", "moteur.zip")) as z_:
    dans_moteur = set(z_.namelist())
manque_rel = {k_: [f_ for f_ in ATTENDUS13[k_] + KIT13 if f_ not in rel13[k_]["depot"]] for k_ in MODULES13}
manque_zip = sorted({f_ for k_ in MODULES13 for f_ in rel13[k_]["depot"]} - dans_note - dans_moteur)
chk("le paquet de la note : le relevé de la construction trouve, pour chaque module, son développement, sa note A3 et le "
    "kit ; le paquet construit (note.zip, et moteur.zip pour api_web) porte tout ce que ces notes chargent",
    not any(manque_rel.values()) and not manque_zip and all(f_ in dans_note for f_ in KIT13), (manque_rel, manque_zip))

# ===================================================================== 14. les réponses du propriétaire (13/12/2026)
print("— 14. Les réponses du 13/12/2026 : un récapitulatif seulement à plusieurs éléments, les moments en « kNm » dans "
      "toutes les notes acier, les hypothèses du choix de profilé en 8 lignes au plus")
from acier.note_a3 import feuille as FE_G, recapitulatif as RC_G  # noqa: E402
from api_web import note_profil_vues as VU_PR, profil_mots as M_PR  # noqa: E402


def genres14(pdf):
    """Le genre de chaque page d'un document : « garde » (son sommaire), « recap » (le titre du récapitulatif, 18 pt),
    « note » (une page de calcul ou un plan)."""
    out = []
    with pymupdf.open(stream=pdf, filetype="pdf") as d_:
        for pg_ in d_:
            sp_ = [x_ for b_ in pg_.get_text("dict")["blocks"] for ln_ in b_.get("lines", []) for x_ in ln_["spans"]]
            if "SOMMAIRE" in pg_.get_text().replace(" ", ""):
                out.append("garde")
            elif any(abs(x_["size"] - 18) < 0.2 and x_["text"].startswith("Récapitulatif") for x_ in sp_):
                out.append("recap")
            else:
                out.append("note")
    return out


def soudures_deux14():
    e_ = S_SO.etat_bureau()
    c2_ = copy.deepcopy(S_SO.etat_montant()["cas"][0])
    c2_["nom"] = "S2"
    e_["cas"].append(c2_)
    return e_


# un document par module, d'UN élément puis de PLUSIEURS — le chemin du site (le routeur)
DOCS14 = [("assemblages", 1, {"version": 1, "assemblages": [asm("plat_ame", "A1")], "actif": 0}),
          ("assemblages", 2, {"version": 1, "assemblages": [asm("plat_ame", "A1"), asm("doubles_cornieres", "A2")], "actif": 0}),
          ("profil", 1, dict(CAS_PR)["défaut"]), ("profil", 3, RICHES13["profil"]),
          ("corniere", 1, S_CO.nouvel_etat()), ("corniere", 3, RICHES13["corniere"]),
          ("soudures", 1, S_SO.etat_bureau()), ("soudures", 2, soudures_deux14())]


def fautes_recap14():
    """Un récapitulatif seulement à plusieurs éléments (décision du 13/12/2026, la règle du kit : ``recapitulatif.pages``) :
    un élément seul, la garde puis sa note, sans ligne « Récapitulatif » au sommaire ; plusieurs, la garde, le
    récapitulatif (ses pages, juste après la garde) et sa ligne au sommaire."""
    f_ = []
    for cle_, n_, e_ in DOCS14:
        pdf_ = site_(cle_, e_)
        g_ = genres14(pdf_)
        somm_ = "Récapitulatif" in textes(pdf_, 1, 1)[0]
        n_rc = 0 if n_ < 2 else 1          # (la décision, écrite ici : un récapitulatif à partir de deux éléments)
        attendu_ = g_[:1] == ["garde"] and g_.count("recap") == n_rc and g_[1:1 + n_rc] == ["recap"] * n_rc and somm_ == bool(n_rc)
        if not attendu_:
            f_.append((cle_, n_, g_[:4], somm_))
    return f_


f14r = fautes_recap14()
chk("un document d'UN élément n'a pas de récapitulatif (la garde puis sa note, aucune ligne « Récapitulatif » au "
    "sommaire) ; à plusieurs, la garde puis le récapitulatif — les quatre modules : assemblages, barres, cornières, "
    "soudures (ces deux derniers le gagnent)", not f14r and RC_G.MIN_ELEMENTS == 2, f14r)
min_ = RC_G.MIN_ELEMENTS
RC_G.MIN_ELEMENTS = 1
try:
    f14r_m = fautes_recap14()
finally:
    RC_G.MIN_ELEMENTS = min_
chk("mutation — la règle d'avant (un récapitulatif même pour un élément seul) : le contrôle rougit",
    len(f14r_m) >= 4, f14r_m)

# les moments en « kNm » : une règle (le kit, ``developpement.UNITES_A3``), écrite par le papier des notes
# (``feuille.Ecriture`` : la page de calcul, la garde, le récapitulatif) et par les dessins SVG de la note des barres
# (``note_profil_vues.dessin``) ; les écrans gardent « kN·m »
UNITES14 = [(c_, n_, e_) for c_, n_, e_ in DOCS14] + [("profil", 1, e_) for _n, e_ in CAS_PR] + [
    ("soudures", 1, e_) for _n, e_ in CAS_SO[:4]] + [
    ("assemblages", 1, {"version": 1, "assemblages": [asm("eclisses", "E1")], "actif": 0}),
    ("assemblages", 1, {"version": 1, "assemblages": [asm("platine_beton", "P1")], "actif": 0})]


def fautes_unites14():
    f_, n_knm = [], 0
    for cle_, _n, e_ in UNITES14:
        t_ = plat(textes(site_(cle_, e_)))
        if re.search(r"kN·m(?!m)", t_):
            f_.append((cle_, re.findall(r".{25}kN·m.{5}", t_)[:2]))
        n_knm += len(re.findall(r"kNm(?!m)", t_))
    return f_, n_knm


f14u, n14u = fautes_unites14()
chk(f"les moments en « kNm » dans toutes les notes acier ({len(UNITES14)} documents des quatre modules, {n14u} moments) : "
    "aucun « kN·m » (textes, tableaux, garde, récapitulatif, dessins) ; les écrans gardent le leur (les unités des efforts "
    "de l'écran des barres)", not f14u and n14u > 100 and "kN·m" in [u_ for _c, _s, u_, _a in M_PR.EFFORTS]
    and D.unite("kN·m") == "kNm", f14u)
u_fe, u_vu = FE_G.unites, VU_PR.unites
FE_G.unites = VU_PR.unites = (lambda t_: t_)
try:
    f14u_m, _n = fautes_unites14()
finally:
    FE_G.unites, VU_PR.unites = u_fe, u_vu
chk("mutation — le papier et les dessins sans la règle des unités : « kN·m » revient, le contrôle rougit",
    len(f14u_m) >= 5, len(f14u_m))

# les hypothèses du choix de profilé : les INDISPENSABLES, 8 lignes imprimées au plus (lues sur le PDF : les lignes à
# 6,9 pt sous le titre « HYPOTHÈSES », à son abscisse)
PRS14 = P_PR.etat_de([dict(P_PR.barre_neuve("PRS-C"), profil="PRS", nuance="S235", travees=[28.0],
                           prs={"b1": 300.0, "t1": 30.0, "hw": 1420.0, "tw": 25.0, "b2": 500.0, "t2": 50.0, "a": None,
                                "bords": "oxycoupes", "nom": None},
                           maintiens=[{"x": 28.0 * i_ / 9, "genre": "haut", "neglige": False} for i_ in range(1, 9)])])
MAX_HYP_PR = 8


def lignes_hypotheses14(pdf):
    out = []
    with pymupdf.open(stream=pdf, filetype="pdf") as d_:
        for pg_ in d_:
            sp_ = [x_ for b_ in pg_.get_text("dict")["blocks"] for ln_ in b_.get("lines", []) for x_ in ln_["spans"]
                   if x_["text"].strip()]
            for t_ in sp_:
                if t_["text"].replace(" ", "") != "HYPOTHÈSES":
                    continue
                x0_, y_ = t_["bbox"][0], t_["bbox"][3]
                bases_ = sorted({round(s_["origin"][1], 1) for s_ in sp_ if abs(s_["size"] - 6.9) < 0.06
                                 and abs(s_["bbox"][0] - x0_) < 1.5 and s_["origin"][1] > y_})
                n_, prec_ = 0, y_ + 4
                for b_ in bases_:
                    if b_ - prec_ > 8.9 * 1.8:
                        break
                    n_, prec_ = n_ + 1, b_
                out.append(n_)
    return out


def fautes_hyp14():
    f_, vus_ = [], []
    for nom_, e_ in list(CAS_PR) + [("PRS monosymétrique", PRS14)]:
        for sans_ in (False, True):
            pdf_ = N3_PR.generer_note(copy.deepcopy(e_), {"nom_projet": "Essai", "sans_taux": sans_})
            n_ = lignes_hypotheses14(pdf_)
            vus_ += n_
            if len(n_) != 1 or n_[0] > MAX_HYP_PR or n_[0] < len(N3_PR.derniers_rendus[0].page.hypotheses):
                f_.append((nom_, sans_, n_))
    return f_, vus_


f14h, vus14h = fautes_hyp14()
chk(f"les hypothèses du choix de profilé : {MAX_HYP_PR} lignes imprimées au plus ({len(vus14h)} notes, de "
    f"{min(vus14h)} à {max(vus14h)} lignes) — les indispensables seulement", not f14h and max(vus14h) <= MAX_HYP_PR, f14h)
ind_ = PG_PR.indispensable
PG_PR.indispensable = lambda *a_, **k_: True
try:
    f14h_m, vus14h_m = fautes_hyp14()
finally:
    PG_PR.indispensable = ind_
chk("mutation — toutes les hypothèses du moteur imprimées (avant le 13/12 : jusqu'à 30 lignes) : le contrôle rougit",
    bool(f14h_m) and max(vus14h_m) > MAX_HYP_PR, max(vus14h_m))

# ===================================================================== 15. le resserrement au plus près (14/12/2026)
print("— 15. Le resserrement au plus près (la décision du 12/12/2026, exécutée au plus près le 14/12/2026) : le plus grand "
      "air de la suite qui retire la page légère ; un groupe insécable ne se coupe pas en fin de récapitulatif")
import dataclasses as DC15  # noqa: E402
import io as IO15  # noqa: E402
from collections import Counter as Counter15  # noqa: E402
from ndc_pdf.kit import Doc as Doc15  # noqa: E402
from ndc_pdf import coupures as CP15  # noqa: E402
# la SUITE des airs décidée le 14/12/2026 — de AIR − 0,1 à AIR_SERRE, au dixième : une copie NOMMÉE de la règle, que le
# premier contrôle lie au kit (``mise_en_page.AIRS``) ; les contrôles suivants la lisent ici, pas dans le kit
SUITE15 = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)
chk(f"la suite des airs du kit est celle du 14/12/2026 : {' ; '.join(str(a_).replace('.', ',') for a_ in SUITE15)} "
    f"(décroissante, de AIR − {str(MP.PAS_AIR).replace('.', ',')} à AIR_SERRE)",
    tuple(MP.AIRS) == SUITE15 and MP.AIRS[-1] == MP.AIR_SERRE and MP.AIR == 1.0, MP.AIRS)


def brouillon15():
    d_ = Doc15(IO15.BytesIO(), FE.A3L, title="")
    d_.new_page(FE.A3L)
    return d_


def pages15(P, air, cache, a_part=False):
    """(pages de calcul, fraction de la dernière page) de la page ``P`` rangée à ``air`` — la mise en page ordinaire, que
    la règle 2 compare ; ``a_part`` : le détail des vérifications à part, que compare la règle 4."""
    if (air, a_part) not in cache:
        n_ = MP.NoteA3(P, air=air, a_part=a_part)
        n_.construire(brouillon15())
        cache[air, a_part] = (n_.pages, n_.derniere_page())
    return cache[air, a_part]


def fautes_a_part15(n3, cible, cache):
    """La règle 4 (02/01/2027, la première page qui suffit) d'une note de plusieurs pages : le détail des vérifications est à part, sur les
    pages de suite, dès que cela n'ajoute pas de page à ``cible`` — au plus grand air de la suite (AIR compris) qui n'en ajoute pas."""
    P, airs = n3.P, (MP.AIR, *SUITE15)
    donne = next((a_ for a_ in airs if pages15(P, a_, cache, True)[0] <= cible), None) if (
        pages15(P, MP.AIR_SERRE, cache, True)[0] <= cible) else None
    if (donne is not None) != n3.a_part:
        return [("le détail à part sans ajouter de page, et pas retenu" if donne is not None else "le détail à part au prix d'une page", donne)]
    if donne is not None and (n3.air != donne or n3.pages > cible):
        return [("le détail à part, pas au plus grand air", n3.air, donne, n3.pages, cible)]
    return []


def fautes15(n3):
    """Les fautes de resserrement d'une note rangée ``n3``. La règle 2 resserre quand la dernière page de calcul
    ordinaire est légère et qu'AIR_SERRE la retire ; un air « retire la page » quand il donne les pages d'AIR_SERRE.
    Resserrée : son air est un terme de la suite, il retire la page, le terme au-dessus (AIR pour le premier) ne la retire
    pas, et la note a les pages qu'AIR_SERRE donnait ; non resserrée : la règle 2 ne s'appliquait pas, ou même AIR_SERRE
    ne retirait rien."""
    P, cache, f = n3.P, {}, []
    p_air, der = pages15(P, MP.AIR, cache)
    legere = p_air > 1 and der < (1.0 if P.synthese else MP.LEGERE)
    p_serre = pages15(P, MP.AIR_SERRE, cache)[0] if legere else p_air
    if P.synthese and p_serre > 1:
        f = fautes_a_part15(n3, p_serre, cache)
        if f or n3.a_part:
            return f
    resserre = legere and p_serre < p_air
    if n3.air == MP.AIR:
        if resserre:
            f.append(("non resserrée, alors qu'AIR_SERRE retire sa page légère", p_air, round(der, 3)))
        return f
    if n3.air not in SUITE15:
        return [("un air hors de la suite", n3.air)]
    if not resserre:
        return [("resserrée sans page légère qu'AIR_SERRE retire", p_air, round(der, 3), p_serre)]
    p_ = pages15(P, n3.air, cache)[0]
    if p_ != p_serre:
        f.append(("l'air retenu ne retire pas la page", n3.air, p_, p_serre))
    i_ = SUITE15.index(n3.air)
    dessus = SUITE15[i_ - 1] if i_ else MP.AIR
    if pages15(P, dessus, cache)[0] <= p_serre:
        f.append(("l'air au-dessus retire aussi la page : trop resserrée", n3.air, dessus))
    if n3.pages != p_serre:
        f.append(("pas les pages qu'AIR_SERRE donnait", n3.air, n3.pages, p_serre))
    return f


# les notes : celles des § 2 (assemblages) et 10 à 12 (cornières, barres, soudures), et les deux autres barres « méthode ELS
# seule » d'une page que la ligne de la flèche resserrait à 0,2 (NA6 ; la troisième, la barre neuve, est « ELS seule »
# au § 11)
TROIS15 = {"HEA 240, 5,00 m, G 9, Q 4": barre_(("nom", "HA"), ("profil", "HEA 240"), ("travees/0", "5"), ("cas/0/charges/0/v", "9"),
                                               ("cas/1/charges/0/v", "4"), impression="historique"),
           "IPE 360, 9,00 m, G 6, Q 2": barre_(("nom", "IP"), ("profil", "IPE 360"), ("travees/0", "9"), ("cas/0/charges/0/v", "6"),
                                               ("cas/1/charges/0/v", "2"), impression="historique")}
NOTES15 = [(tag, rendu.note) for tag, _p, rendu, _R, _T in PDFS] + list(RANGEES)
for nom_, e_ in TROIS15.items():
    for sans in (False, True):
        N3_PR.generer_note(copy.deepcopy(e_), {"nom_projet": "Essai", "sans_taux": sans})
        NOTES15 += [(f"barre ELS seule · {nom_} · {'sans' if sans else 'avec'} taux", r.note) for r in N3_PR.derniers_rendus]
f15 = [(tag, fautes15(n3)) for tag, n3 in NOTES15]
f15 = [x for x in f15 if x[1]]
serrees15 = [(tag, n3) for tag, n3 in NOTES15 if n3.air < MP.AIR]
airs15 = Counter15(n3.air for _t, n3 in serrees15)
print("     resserrées : " + " ; ".join(f"{t_.split(' · ')[0]}/{t_.split(' · ')[1]}/{t_.split(' · ')[2][:4]} {n3.air}"
                                         for t_, n3 in serrees15))
chk(f"{len(NOTES15)} notes rangées, {len(serrees15)} resserrées (airs : "
    + ", ".join(f"{str(a_).replace('.', ',')} × {k_}" for a_, k_ in sorted(airs15.items(), reverse=True))
    + f"), {sum(n3.a_part for _t, n3 in NOTES15)} au détail à part (la règle 4, dès que cela n'ajoute pas de page) : chaque note "
    "resserrée l'est au PLUS GRAND air de la suite qui retire sa dernière page légère (l'air au-dessus ne la retire pas), "
    "sur les pages qu'AIR_SERRE lui donnait ; chaque note non resserrée garde AIR (la règle 2 ne s'applique pas, ou même "
    "AIR_SERRE ne retire rien)", not f15 and serrees15 and any(n3.air > MP.AIR_SERRE for _t, n3 in serrees15), f15[:3])
trois15 = [(t_, n3.air, n3.pages) for t_, n3 in NOTES15 if t_.startswith("barre ELS seule") and "avec" in t_]
trois15.append(next((t_, n3.air, n3.pages) for t_, n3 in NOTES15 if t_.startswith("barre · ELS seule · avec")))
chk("les trois barres « méthode ELS seule » d'une page (avec les taux) gardent leur page, à 0,2 au moins : "
    + " ; ".join(f"{t_.split(' · ')[1]} air {str(a_).replace('.', ',')}" for t_, a_, _p in trois15),
    len(trois15) == 3 and all(a_ >= MP.AIR_SERRE and p_ == 1 for _t, a_, p_ in trois15), trois15)


# les MUTATIONS, rejouées sur les notes resserrées (les six premières dont l'air dépasse AIR_SERRE, puis les autres)
def _tout_ou_rien(page, ouvrir, style, d, n, au_plus=None):
    """La règle 2 d'avant le 14/12/2026 : AIR_SERRE d'emblée, gardé s'il retire la page."""
    d2, n2 = MP._essai(page, ouvrir, style, MP.AIR_SERRE, n.a_part)
    return (d2, n2) if n2.pages <= (au_plus or n.pages - 1) else (d, n)


def _au_centieme(page, ouvrir, style, d, n, au_plus=None):
    """Un air cherché au centième, hors de la suite : le plus grand qui retire la page."""
    def essai(a_):
        return MP._essai(page, ouvrir, style, a_, n.a_part)
    x_, au_ = essai(MP.AIR_SERRE), au_plus or n.pages - 1
    if x_[1].pages > au_:
        return d, n
    bas_, haut_ = 20, 100
    while haut_ - bas_ > 1:
        mi_ = (bas_ + haut_) // 2
        y_ = essai(mi_ / 100)
        if y_[1].pages <= au_:
            bas_, x_ = mi_, y_
        else:
            haut_ = mi_
    return x_


ECHANTILLON15 = [x for a_ in (False, True) for x in sorted((y for y in serrees15 if y[1].a_part == a_), key=lambda x: x[1].air <= MP.AIR_SERRE)[:4]]
vrais15 = (MP._resserrer, MP.AIRS, MP._essai)


def fautes15_sous(mutation):
    """Les fautes de l'échantillon des notes resserrées, rangées à nouveau sous ``mutation`` (défaite ensuite)."""
    try:
        mutation()
        out = []
        for tag, n3 in ECHANTILLON15:
            _d, n_ = MP.ranger(n3.P, brouillon15)
            out += [(tag, x) for x in fautes15(n_)]
        return out
    finally:
        MP._resserrer, MP.AIRS, MP._essai = vrais15


m15 = {"la règle en tout ou rien rétablie (AIR_SERRE d'emblée)": fautes15_sous(lambda: setattr(MP, "_resserrer", _tout_ou_rien)),
       "la suite ignorée (le kit n'essaie qu'AIR_SERRE : sa suite vidée)": fautes15_sous(lambda: setattr(MP, "AIRS", ())),
       "un air hors de la suite (cherché au centième)": fautes15_sous(lambda: setattr(MP, "_resserrer", _au_centieme)),
       "le détail jamais à part (la règle 4 oubliée)": fautes15_sous(
           lambda: setattr(MP, "_essai", lambda page, ouvrir, style, air, a_part=False: vrais15[2](page, ouvrir, style, air)))}
for k_, v_ in m15.items():
    print(f"      {k_} → {v_[0] if v_ else 'rien'}")
temoin15 = fautes15_sous(lambda: None)
chk(f"mutations : chacune des {len(m15)} rougit le contrôle du resserrement ({' ; '.join(m15)}) ; sans mutation, "
    f"l'échantillon ({len(ECHANTILLON15)} notes) est propre", all(m15.values()) and not temoin15,
    ({k_: v_[:1] for k_, v_ in m15.items()}, temoin15[:2]))

# une ligne de fin du récapitulatif : un groupe insécable (le nom d'une combinaison, 14/12/2026) ne se coupe pas ; plus
# large que la ligne entière (six cas aux noms de douze capitales : 423 pt, la ligne en a 295 à 320), il se replie à ses
# insécables plutôt que de sortir de la colonne — le repli de secours de LA règle des coupures (``ndc_pdf.coupures``, lot
# DH, étape 3 : ``Doc.wrap`` le fait pour tout texte, il remplace ``mise_en_page._replier_fin``) ; lu sur le PDF : les
# lignes qui portent ses cas, dans le cadre de leur colonne, et la ligne finale juste dessous ; une ligne de fin sans
# groupe trop large ne coupe aucune de ses insécables
COMB15 = " + ".join(["G"] + ["WWWWWWWWWWW" + c_ for c_ in "BCDEF"])
LIGNE15 = (f"Flèche de service, en information : 29,3{MP.INSECABLE}mm (L/205) sous {COMB15.replace(' ', MP.INSECABLE)}, "
           f"x = 3,00{MP.INSECABLE}m")
# (02/01/2027 : les deux récapitulatifs du kit — celui de la cornière, et le tableau « Vérifications » du choix de profilé, qui n'écrit
# plus lui-même de ligne de fin)
P15 = [next(n3.P for tag, n3 in RANGEES if tag.startswith(f"{q_} · défaut · avec")) for q_ in ("cornière", "barre")]


def fin15(P):
    """La note ``P`` d'un élément par défaut, la ligne insécable trop large juste avant sa ligne finale : (les lignes lues sur
    le PDF qui portent les cas de la combinaison, le plus grand débord de l'une d'elles hors du cadre de sa colonne en pt
    — 999 : hors de tout cadre de calcul)."""
    P2 = DC15.replace(P, plis={}, recap_fin=list(P.recap_fin[:-1]) + [(LIGNE15, None)] + list(P.recap_fin[-1:]))
    t_ = IO15.BytesIO()
    d_ = Doc15(t_, FE.A3L, title="")
    d_.new_page(FE.A3L)
    n_ = MP.NoteA3(P2)
    n_.construire(d_)
    d_.save()
    vus_, deborde = [], 0.0
    with pymupdf.open(stream=t_.getvalue(), filetype="pdf") as dd:
        for dp in n_.disposition:
            for r_, txt_, _z in spans(dd[dp["page"] - 1]):
                if "WWWWWWWWWWW" not in txt_:
                    continue
                fr_ = next((f_ for f_ in dp["cadres"] if f_.x - FE.PAD - 0.5 <= r_.x0 <= f_.x1 + FE.PAD), None)
                vus_.append(txt_)
                deborde = max(deborde, r_.x1 - (fr_.x1 + FE.PAD) if fr_ else 999.0)
    return vus_, deborde


for P_, nom_ in zip(P15, ("la cornière", "la barre")):
    vus15, deb15 = fin15(P_)
    chk(f"{nom_} : une combinaison insécable plus large que sa ligne de fin ({COMB15[:22]}… : six cas aux noms de douze capitales) se "
        f"replie dans sa colonne, à ses insécables ({len(vus15)} lignes lues, débord {max(deb15, 0):.1f} pt) ; chacun de ses "
        "cas est lu", len(vus15) >= 2 and deb15 <= 0.5 and all(("WWWWWWWWWWW" + c_) in " ".join(vus15) for c_ in "BCDEF"),
        (deb15, vus15[:4]))
LIGNES15 = [(LIGNE15.replace(COMB15.replace(" ", MP.INSECABLE), t_), MP.BOLD, MP.S_TAB, w_)
            for t_ in (f"G{MP.INSECABLE}+{MP.INSECABLE}Q", f"1,35·G{MP.INSECABLE}+{MP.INSECABLE}1,5·Q") for w_ in (120.0, 200.0, 300.0)]


def insecables_gardes15():
    """Une ligne de fin sous deux combinaisons (ses groupes insécables : « G + Q », « 29,3 mm »), repliée à trois
    largeurs par le kit : [(texte, largeur, groupe coupé)] — un groupe insécable qui tient dans sa ligne n'est jamais
    coupé."""
    out = []
    for txt, police, taille, w in LIGNES15:
        ls = brouillon15().wrap(txt, police, taille, w)
        for g in (m for m in txt.split(" ") if MP.INSECABLE in m):
            if brouillon15().w(g, police, taille) <= w and not any(g in ln for ln in ls):
                out.append((txt[:40], w, g))
    return out


coupes15 = insecables_gardes15()
vrai_lt15 = CP15.lignes_texte
CP15.lignes_texte = lambda s, tient, convention=CP15.FIN: vrai_lt15(s.replace(MP.INSECABLE, " "), tient, convention)
try:
    coupes15_m = insecables_gardes15()
finally:
    CP15.lignes_texte = vrai_lt15
chk(f"une ligne de fin sans groupe insécable trop large ne coupe aucune de ses insécables : {len(LIGNES15)} essais (deux "
    f"combinaisons, à trois largeurs) ; mutation — la règle qui ignore les insécables (« G + Q » "
    f"redevient sécable) : le contrôle rougit ({len(coupes15_m)} groupe(s) coupé(s))", not coupes15 and coupes15_m,
    (coupes15[:3], coupes15_m[:3]))
vrai_secours15 = CP15.secours
CP15.secours = lambda groupe, *a_, **k_: [groupe]
try:
    deb15_m = min(fin15(P_)[1] for P_ in P15)
finally:
    CP15.secours = vrai_secours15
chk(f"mutation — la règle des coupures sans son repli de secours (un groupe trop large reste entier) : la ligne sort de sa "
    f"colonne de {deb15_m:.0f} pt, le contrôle rougit", deb15_m > 0.5, deb15_m)

# ===================================================================== 16. la première page qui suffit (02/01/2027)
print("— 16. La première page qui suffit (02/01/2027) : les données en tableau, l'effort et les lettres sur le dessin, celle qui décide en "
      "grand, toutes les vérifications d'un coup d'œil, le détail à part")
from acier.assemblages import note_a3_donnees as DO16  # noqa: E402
from acier.js import N as N_JS  # noqa: E402
from acier.note_a3 import images as IM16, synthese as SY16  # noqa: E402
GRISE16 = FE.M + FE.L_GAUCHE


def efforts_lus(donnees):
    """{symbole : valeur} des efforts du tableau des données ; nommé « nul », il vaut 0."""
    txt = dict(donnees)["Efforts"]
    nuls = re.search(r"([^·]*?) nuls?$", txt)
    return {**{m[1]: float(re.sub(r"\s", "", m[2]).replace("−", "-").replace(",", "."))
               for m in re.finditer(r"([NVHMT][xy]?,?Ed) ([−-]?\d[\d\s]*(?:,\d+)?) kN", txt)},
            **({k_.strip(): 0.0 for k_ in nuls[1].split(", ")} if nuls else {})}


def efforts_moteur(R):
    """Les mêmes, lus chez le moteur : les saisies, ou — d'un joint par éclisses — la combinaison la plus chargée."""
    if R.get("cas"):
        c = R.cas[R.cas_gouv]
        return {"NEd": c.N, "VEd": c.V, "MEd": c.M}
    return {re.sub("_", "," if k_[1] != "_" else "", k_): float(v_) for k_, v_ in R.u.items() if re.fullmatch("[NVHMT][xy]?_Ed", k_) and v_ not in (None, "")}


def gris16(pdf):
    """Le texte de la colonne du dessin (page 1)."""
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        return " ".join(t_ for r_, t_, _z in spans(dd[0]) if r_.x1 <= GRISE16)


f16 = {"efforts": [], "dessin": [], "lettres": [], "image": [], "decide": [], "suite": [], "detail": []}
for tag, pdf, rendu, R, T in PDFS:
    n3 = rendu.note
    lus_, vrais_, g_ = efforts_lus(n3.P.donnees), efforts_moteur(R), gris16(pdf)
    faux_ = {k_: (lus_.get(k_), v_) for k_, v_ in vrais_.items() if (k_ in lus_ or v_) and abs(lus_.get(k_, 1e9) - v_) > 0.0501}
    if faux_ or not any(k_ in lus_ for k_ in vrais_):
        f16["efforts"].append((tag, faux_, n3.P.donnees[-1]))
    dessines_ = [k_ for k_ in ("NEd", "VEd", "MEd") if vrais_.get(k_) and (k_ == "NEd" if tag.startswith("platine_beton") else k_ != "MEd" or R.get("cas"))]
    if [k_ for k_ in dessines_ if f"{k_} = " not in g_]:
        f16["dessin"].append((tag, dessines_))
    if tag.startswith("doubles_cornieres") and [x for x in ["aile A", "aile B"] + ["groupe S"] * bool(R.bolt_S) + ["groupe P"] * bool(R.bolt_P) if x not in g_]:
        f16["lettres"].append(tag)
for tag, n3 in NOTES15:
    if not n3.P.synthese:
        continue
    f16["image"] += [(tag, g_.titre, b_.titre) for g_ in n3.P.groupes for b_ in g_.blocs if b_.ok is not None and not IM16.nature(b_.titre, g_.titre)]
    f16["detail"] += [(tag, b_.cle) for g_ in n3.P.groupes for b_ in g_.blocs if b_.detail and b_.cle != "wa"]
chk(f"{len(PDFS)} notes d'assemblages : le tableau des données dit chaque effort du moteur, tel que saisi — un effort nul est nommé nul, aucun autre ne l'est",
    not f16["efforts"], f16["efforts"][:2])
chk("… le dessin porte l'effort à transmettre (VEd, NEd et, d'un joint, MEd ; NEd en tête du poteau) et, des doubles cornières, les lettres "
    "que les chapitres nomment (groupe S, groupe P, aile A, aile B)", not f16["dessin"] and not f16["lettres"], (f16["dessin"][:2], f16["lettres"][:2]))
chk("… chaque vérification des trois notes a sa petite image ; seule la gorge minimale est un minimum de détail (sans taux au tableau)",
    not f16["image"] and not f16["detail"], (f16["image"][:3], f16["detail"][:2]))
LIGNES16 = ("NEd −1\u202f767,0 kN    |    VEd 1\u202f250,5 kN    |    Mx,Ed 0,0 kNm    |    My,Ed 0,00 kNm",)
chk("un effort de 1 000 kN et plus n'est pas « nul » (« −1 767,0 », « 1 250,5 ») ; deux efforts nuls se nomment ensemble",
    DO16.tableau(LIGNES16) == [("Efforts", "NEd −1\u202f767,0 kN · VEd 1\u202f250,5 kN · Mx,Ed, My,Ed nuls")], DO16.tableau(LIGNES16))
try:
    DO16.re = SimpleNamespace(search=lambda m_, t_: N_JS(t_), sub=re.sub, compile=re.compile)
    muet16 = DO16.tableau(LIGNES16)
finally:
    DO16.re = re
chk("mutation — la valeur lue par un nombre JavaScript (« 1 250,5 » : 0) : deux efforts réels deviennent nuls, le contrôle rougit",
    "VEd, Mx,Ed" in str(muet16), muet16)


def pince16(mutation=False):
    """(une distance gouverne, le chapitre qui « décide », « Ce qui décide » et « la première décide » dans le PDF) des doubles cornières dont une
    pince est trop courte."""
    el_ = asm("doubles_cornieres", "A1")
    e_ = {"version": 1, "assemblages": [el_], "actif": 0}
    A.modifier(e_, ["v", "e1"], "20")
    R_ = A._bilan(A._cfg(el_), el_)["R"]
    vraies_ = TASS.pince_gouverne
    try:
        if mutation:
            TASS.pince_gouverne = lambda R: None
        pdf_ = m_dc_.generer_note(R_, {"nom_projet": "Essai"})
    finally:
        TASS.pince_gouverne = vraies_
    t_ = textes(pdf_)
    return vraies_(R_) is not None, SY16.qui_decide(m_dc_.dernier_rendu.note.P)[0], SY16.DECIDE in t_ or "la première décide" in t_


p16, p16m = pince16(), pince16(True)
chk("une distance hors du Tableau 3.3 gouverne : aucune vérification n'est dite « ce qui décide », ni encadrée, ni en tête du tableau ; "
    "mutation — la pince ignorée : le contrôle rougit", p16 == (True, None, False) and p16m[1] is not None and p16m[2], (p16, p16m))


def barres16(pdf):
    """Les barres de taux dessinées : (celles du tableau, celle de la vérification qui décide)."""
    with pymupdf.open(stream=pdf, filetype="pdf") as dd:
        rs_ = [dr["rect"] for pg in dd for dr in pg.get_drawings() if dr["fill"]]
    return (sum(abs(r_.width - SY16.W_BARRE) < 0.2 and abs(r_.height - 4) < 0.2 for r_ in rs_), sum(r_.width > 200 and abs(r_.height - 5) < 0.2 for r_ in rs_))


b16 = {tag: (barres16(pdf), sum(bool(c_[4]) and not next(b_ for b_ in porteurs(rendu.note).values() if b_.numero == int(c_[0])).detail
                                for c_ in rendu.note.P.recap.lignes) if "avec" in tag else 0) for tag, pdf, rendu, _R, _T in PDFS if " · défaut · " in tag}
chk("avec les taux, une barre par vérification et celle, en grand, de la vérification qui décide ; sans les taux, aucune barre",
    len(b16) == 16 and all(x_ == ((n_, 1) if n_ else (0, 0)) for x_, n_ in b16.values()), b16)

# un joint lourd (quarante-quatre vérifications, six réserves) : le tableau, plus long que la colonne même serré, continue dans la suivante
from acier.assemblages.poutre_poutre.eclisses import entrees as EE16, moteur as ME16, note_a3 as NE16  # noqa: E402
R_LOURD = ME16.compute(dict(EE16.defaults(), sym="Non", dis_s=EE16.DEUX, dis_i=EE16.DEUX, nf_s="4", nf_i="4", nr_s=4, nr_i=4, w_s=130, w_i=130,
                            p2_s=55, p2_i=55, bpi_s=110, bpi_i=110, nr_w=3, nc_w=4, els="Oui", cat="C", classe_boulon="10.9",
                            combis=[dict(nom=f"ELU {i + 1} · combinaison au nom assez long", N=10.0 * i, V=88.0 - 20 * i, M=22.88 * (1 - i / 3))
                                    for i in range(8)]))
pdf16 = NE16.generer_note(R_LOURD, {"nom_projet": "Essai"})
n16 = NE16.dernier_rendu.note
t16 = tableau_tait(pdf16, n16, [(c.key, TA.pct_vu(c.eta, c.ok, 1), ST.verdict(bool(c.ok)), c.ok) for c in R_LOURD.checks if c.active])
chk(f"un joint de {len(n16.P.recap.lignes)} vérifications : le tableau continue dans la colonne suivante (« Vérifications (suite) »), toutes "
    "lues, rien ne déborde, la conclusion au bas de la page 1 ; aucune des autres notes n'en a besoin",
    "Vérifications (suite)" in plat(textes(pdf16)) and not t16 and not n16.warnings and n16.conclusion_posee == (1, 2)
    and not [tag for tag, pdf, *_x in PDFS if "Vérifications (suite)" in plat(textes(pdf))], (t16[:2], n16.warnings[:2], n16.conclusion_posee))

# deux vérifications ne se réunissent que si elles disent le même calcul
bl16 = next(rendu.note.P for tag, _p, rendu, _R, _T in PDFS if tag.startswith("doubles_cornieres · défaut · avec"))
reunis16 = [b_ for g_ in bl16.groupes for b_ in g_.blocs if b_.avec]
g16 = copy.deepcopy([g_ for g_ in TX.groupes(m_dc_.TYPE, R_DC_, False) if any(b_.cle == reunis16[0].cle for b_ in g_.blocs)])
next(b_ for b_ in g16[0].blocs if b_.cle == reunis16[0].avec[0]).eta += 0.001
chk(f"« {reunis16[0].titre} » est un seul chapitre ; un taux différent d'un millième, et chacune garde le sien",
    len(reunis16) >= 2 and not any(reunis16[0].avec[0] in b_.avec for g_ in CO.reunir(g16) for b_ in g_.blocs), [b_.titre for b_ in reunis16])

# le document de plusieurs notes redessine chacune telle qu'elle a été rangée, le détail à part compris (§ 3 : « page à page »)
def redessinee16():
    """La note A1 d'un document de deux assemblages est-elle, page à page, celle de son générateur seul ?"""
    doc_ = note_site(DC, PA)
    seule_ = NA.module_note(DC["type"]).generer_note(A._bilan(A._cfg(DC), DC)["R"], dict(RP.infos_note(NA.infos_projet(INFOS), DC), sans_taux=False))
    return m_dc_.dernier_rendu.note.a_part, textes(doc_, 3, 2 + PR.nombre_de_pages(seule_)) == textes(seule_)


r16, vraie16 = redessinee16(), DOC_.NoteA3
DOC_.NoteA3 = lambda page, air, recap_entier, a_part: vraie16(page, air=air, recap_entier=recap_entier)
try:
    r16m = redessinee16()
finally:
    DOC_.NoteA3 = vraie16
chk("mutation — le document redessine une note sans dire son détail à part : sa page 1 n'est plus celle de la note seule, le contrôle du § 3 rougit",
    r16 == (True, True) and not r16m[1], (r16, r16m))

conclure(chk, GEL, 2)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, str(info)[:300])
sys.exit(1 if KO else 0)
