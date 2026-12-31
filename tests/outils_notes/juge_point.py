# -*- coding: utf-8 -*-
"""Le JUGE du point décimal dans les notes (lot DH, G1) — il LIT LE PDF RENDU (``lecture_pdf.lignes``) : la récidive de
PL-E14 (« γQ = 1.5 » du plancher, déclaré corrigé le 28/11/2026) venait d'un test qui vérifiait le convertisseur sur une
phrase recopiée, sans lire la note.

UNE SEULE RÈGLE DU POINT (lot DH, étape 2, 17/12/2026) : quels nombres d'une ligne sont des fautes, c'est la règle de
tests/outils_gardes/regle_point.py qui le dit — la même que celle de l'écran, du routeur et du moteur
(tests/test_point_decimal.py) : ses marqueurs (§, tableau, fig., annexe, expression, éq., une classe de boulon près de son
boulon, un produit nommé…), ses numéros d'expression NOMMÉS (« (6.61) » ; « valeur retenue (0.85) » est une faute), ses
renvois après une norme (« EN 1993-1-5, 6.1(1) », « EC2 8.2(2) »), une liste de renvois qui s'arrête au premier nombre
suivi d'une unité (« fig. 4.1 et 2.5 m »). Ses CAS (``regle_point.CAS``) sont rejoués par les DEUX gardes, ligne par
ligne, par la fonction même qui juge une note (``nombres``). Avant, ce juge avait ses propres marqueurs : deux règles
pour une seule information, qui divergeaient (une liste après « fig. » courait jusqu'à « 2.5 m », « (6.61) » était une
faute ici et un renvoi à l'écran).

CE QUI EST JUGÉ : chaque LIGNE lue (chaque ligne de chaque page, telle que l'œil la lit, en travers comprise) ; ses
nombres fautifs, par la règle unique.

L'IDENTITÉ D'UNE FAUTE (lot DH, étape 3, P0 — décision D8 b du 17/12/2026) : UNE faute par NOMBRE fautif (une ligne à
deux fautes en donne deux), identifiée par (document, motif, contexte) — le CONTEXTE du nombre dans le TEXTE ENTIER
auquel il appartient (``texte_entier`` : le texte d'un repli recollé, ou le texte posé d'un seul tenant), en MOTS,
chiffres masqués : les mots de la règle unique, ``regle_point.identite`` (le principe de la garde du point du moteur ; une
désignation de profilé « 114.3x6.3 » y a une seule identité). Avant, une faute était identifiée par le texte de sa LIGNE
lue : un repli qui déplaçait un mot RENOMMAIT la faute (nouvelle et disparue à la fois) sans qu'aucune faute ne change —
285 entrées renommées sur 467 notes re-rendues par la vérification du plan de l'étape 3 —, et une ligne lue peut joindre
deux colonnes posées sur la même ligne.
- son MOTIF : « référence écrite au point sans son marqueur » (``MOTIF_REFERENCE``, « hors plan » : le marqueur se met,
  « expression (6.61) », « § 6.1(1) ») quand le nombre a la FORME d'une référence (``reference`` : « (6.61) » entre
  parenthèses, « 6.1(1) » suivi de son alinéa), lue dans son texte entier ; sinon « nombre écrit au point décimal »
  (``MOTIF_NOMBRE``) ;
- sa CORRECTION : un nombre pris dans une désignation de profilé → K4.7 ; sinon selon le module de la note
  (``CORRECTIONS``). Elle ne dépend plus des voisins de ligne (avant : toute la ligne prenait K4.7 dès qu'elle portait une
  désignation, et 66 nombres de désignations du garde-corps coupées « CHS ⏎ 48.3x2.5 » prenaient K4.4) ;
- ce qui ne sort pas des suites : le texte d'un CARTOUCHE (son empreinte, ``registre.masque``) et un montant
  (``registre.public``)."""
import re

from outils_gardes import regle_point as RP
from outils_gardes import regle_relation as RR
from outils_gardes import regle_signe as RS
from outils_notes import juge_nombres as JN

MOTIF_NOMBRE = "nombre écrit au point décimal"
MOTIF_REFERENCE = "référence écrite au point sans son marqueur"
# (lot DH, étape 4, Traitement du 22/12/2026 — les constats de relecture) deux motifs de plus, MESURÉS au corpus complet
# avant d'entrer (ils n'y trouvent rien, une fois la règle des relations corrigée : « 35 mm < 2d » n'est pas une relation
# entre 35 et 2) : une RELATION écrite que ses nombres contredisent (la règle unique des relations,
# tests/outils_gardes/regle_relation.py, celle de l'écran — constats de relecture « calcul » 1 à 3 : « 937,43 ≤ 937,4 »,
# « néc. 203 > posé 203 », « gauge p3 88,6 ≥ 102,0 ») ; une VALEUR NON ÉCRITE d'un langage (« None », « nan » —
# constat « écritures » 3).
# (lot DH, étape 5, S3 point 2 — reliquat 57, décision du bureau du 23/12/2026) LE SIGNE MOINS AU TRAIT D'UNION : la règle
# UNIQUE de tests/outils_gardes/regle_signe.py, celle de l'écran et du moteur, ses CAS rejoués par les deux gardes. Au
# corpus complet, elle ne lit que l'ÉTALON du kit (« d u = 40 - 6,0 », tests/outils_notes/etalon_kit.py : la référence d'identité
# de NOTE_DE_CALCUL.pdf, qu'on ne modifie pas, et la note d'aucun module) — exclu PAR SON NOM, jamais par une règle large.
MOTIF_SIGNE = "signe moins écrit au trait d'union (« -2,5 »)"
ETALON_DU_KIT = ("kit", "40 - 6,0")                   # (le genre de l'étalon, les nombres de sa ligne)
MOTIF_RELATION = "relation écrite que ses nombres contredisent"
MOTIF_NON_ECRITE = "valeur non écrite (« None », « nan »…)"
# (lot DH, étape 5, S3 point 5 — reliquat 40) la notation « lettre_indice » d'un moteur imprimée telle quelle : « M_x »,
# « k_mod », « W_el », « l_eff »… Une note écrit l'indice comme l'écran et les formules de la même note : composé (le kit
# ``ndc_pdf`` : ``riche.auto``), ou en ligne dans les notes A3 (« Mz,G », « Leff »). Mesuré le 23/12/2026 au corpus de la
# fin de l'étape 4 : 9 385 lieux (garde-corps 6 824 et 1 215 dans les notes à plusieurs cas, plancher 1 074, assemblages 152,
# bois 96, SAF 16, soudures 8).
MOTIF_INDICE = "symbole à indice écrit avec son tiret bas (« M_x »)"
_INDICE = re.compile(r"[^\W\d_][\u0300-\u036f′']*_[^\W_]+(?:,[^\W_]+)*")
# ce que les autres parts de l'étape 5 corrigent en même temps (E2 : les étiquettes de dessin du garde-corps et de la SAF, les
# messages de refus de la note du garde-corps) : NOMMÉ par genre, compté (``TROUVES_PAS_ENCORE``), jamais inscrit à un
# registre. LE CLIQUET : cette liste ne fait que RÉTRÉCIR (tests/test_point_decimal_notes.py la compare à sa création) ; la
# fusion de l'étape la VIDE — un genre dont le corpus ne donne plus rien en sort.
# VIDÉE le 27/12/2026, à la réunion de l'étape 5 : le juge n'y trouve plus rien au corpus entier (3 355 documents).
PAS_ENCORE_INDICE = {}
TROUVES_PAS_ENCORE = {}


def indices(t):
    """Les symboles à indice écrits bruts d'une ligne lue : [(début, fin, texte)]."""
    return [(m.start(), m.end(), m.group(0)) for m in _INDICE.finditer(t)] if "_" in t else []


# (24/12/2026, vu sur la page par la part E2) … et le même symbole COMPOSÉ À MOITIÉ : le mini-LaTeX du kit ne prend que le signe qui
# suit « _ » — « m_Rd » donné sans accolades s'imprime « m », « R » en indice, puis « d » SUR la ligne ; « k_mod », « kₘod ». Le texte
# lu (« mRd ») ne le dit pas : on lit les textes POSÉS (le relevé). Mesuré au corpus de la fin de l'étape 4 : la note du bois
# (« k_mod », au tableau des combinaisons) et la note de la SAF (« m_Rd », quatre lignes par note).
MOTIF_INDICE_COUPE = "indice coupé : sa suite est posée sur la ligne (« kₘod »)"
_FINIT_EN_LETTRE = re.compile(r"[^\W\d_]$")


def indices_coupes(textes):
    """Les indices coupés des textes posés d'un relevé — (page, x, y, taille, largeur, texte…) : une lettre, un texte plus petit
    et plus bas collé à elle, puis une lettre collée à lui, de la taille et sur la ligne de base de la première :
    [(rang, symbole, page)]."""
    out = []
    for k, (a, b, e) in enumerate(zip(textes, textes[1:], textes[2:])):
        if a[0] == b[0] == e[0] and b[3] < a[3] - 0.02 and abs(e[3] - a[3]) < 0.02 and b[2] < a[2] - 0.1 * a[3] \
                and abs(e[2] - a[2]) < 0.05 and abs(e[1] - b[1] - b[4]) < 0.12 * a[3] and (e[5] or "")[:1].isalpha() \
                and _FINIT_EN_LETTRE.search(a[5] or "") and _FINIT_EN_LETTRE.search(b[5] or ""):
            suite = re.match(r"[^\W\d_]+", e[5]).group(0)
            out.append((k, f"{a[5][-1]}[{b[5]}]{suite}", a[0]))
    return out


# … et le même symbole écrit À PLAT dans une note qui COMPOSE les siens : « Flexion BX1 : m = 143,2 > mRd = 97,3 » sous « m_Rd »
# composé, « contrainte admissible τadm,IV » sous « τ_adm,IV ». Les notes A3 de l'acier écrivent tous leurs symboles en ligne
# (« Fv,Ed », « Leff ») : c'est leur règle, elles n'y sont pas. Mesuré au corpus de la fin de l'étape 4 : 284 lieux (plancher 147,
# SAF 98, dalle 29, poutre 10), aucun faux.
MOTIF_PLAT = "symbole à indice écrit à plat dans une note qui compose les siens (« mRd »)"
COMPOSENT = ("saf", "dalle", "poutre", "bois", "plancher", "garde_corps", "cas", "taux", "age", "flambement", "sol", "enrobage",
            "armatures", "catalogue", "donnees_beton")
_PLAT = re.compile(r"(?<![\w'’.,/_-])[AhdbmMVNFWIfτσηγαλkvwsRpqecltΩxyz](?:u,min|s,(?:req|min|max|néc)|adm(?:,I{1,3}|,IV)?|"
                   r"Rd(?:,c|,max|u|,n)?|Ed(?:,0)?|min|max|néc|req|ck|ctm|yk|yd|cd|eff|trib|mod|def|crit|inst|fin|net,fin|"
                   r"eq|éq|sw|perfos)(?![\w'’])")


def a_plat(doc):
    """[(symbole, page)] des symboles écrits à plat, d'un seul texte posé, dans une note des genres ``COMPOSENT``."""
    if (doc.meta.get("genre") or "") not in COMPOSENT:
        return []
    return [(m.group(0), t[0]) for t in doc.releve["textes"] for m in _PLAT.finditer(t[5] or "")]


_SEGMENT = re.compile(r"\$([^$\n]+)\$")
_INDICE_NU = re.compile(r"_(?!\{)[A-Za-z]{2,}")


def indices_sans_accolades(source):
    """Les segments « $…$ » d'un source Python où un indice de plusieurs lettres n'a pas ses accolades : « $k_mod$ » se compose
    « kₘod » (la première lettre seule passe en indice ; la note du bois, quatre lieux, 23/12/2026), « $k_{mod}$ » non."""
    import ast
    out = []
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and "$" in n.value:
            out += [m.group(0) for m in _SEGMENT.finditer(n.value) if _INDICE_NU.search(m.group(1))]
    return out


def _pas_encore(doc, t, zone):
    """Le symbole brut est-il de ceux que ``PAS_ENCORE_INDICE`` nomme : dans un DESSIN d'un genre de la liste, ou dans un
    message de refus du garde-corps (« Refus : … e_x/2 − h_p/2 = 10 mm < … », que la note replie parfois au milieu) ?"""
    g = doc.meta.get("genre") or ""
    return g in PAS_ENCORE_INDICE and (zone == "dessin" or (g in ("garde_corps", "cas") and bool(re.search(r"\b(?:e_x|h_p)/2\b", t))))


def signes(doc, t):
    """[(début, fin)] des traits d'union qui tiennent lieu de signe moins dans une ligne lue (``regle_signe.fautes``), hors de
    l'étalon du kit (``ETALON_DU_KIT``, nommé)."""
    if doc.meta.get("genre") == ETALON_DU_KIT[0] and ETALON_DU_KIT[1] in re.sub(r"[\u00a0\u202f]", " ", t):
        return []
    return RS.fautes(t)


# les cas de la règle : ceux de la règle UNIQUE (les deux gardes les rejouent)
CAS = RP.CAS


def nombres(t):
    """Les nombres FAUTIFS d'une ligne lue, par la règle unique : [(début des chiffres, fin, nombre)] — le début saute le
    signe (« (−1.50) » n'a pas la forme d'une référence)."""
    return [(i + (1 if n[:1] in "-−" else 0), j, n) for i, j, n, _c, s in RP.lus(t) if s == "faute"]


def regle(t):
    """Les nombres fautifs d'une ligne (pour les cas de la règle) — la fonction même qui juge une note."""
    return [n for _i, _j, n in nombres(t)]


def reference(t, i, j):
    """Le « chiffres.chiffres » ``t[i:j]`` a-t-il la FORME d'une référence (entre parenthèses : « (6.61) » ; suivi de son
    alinéa : « 6.1(1) », « 8.2(2) ») ? C'est une faute quand la règle ne l'excuse pas — le marqueur (« expression »,
    « § ») se met —, mais pas un nombre : la garde la compte à part, le plan ne prévoit que les nombres (K4.1 à K4.7)."""
    avant = t[:i].rstrip()
    return (avant.endswith("(") and t[j:].lstrip().startswith(")")) or bool(re.match(r"\(\d", t[j:]))


def fautes(doc):
    """Les fautes d'un document : [(motif, identité, page, {nombre, lu, designation, sorte, ligne})] — une par NOMBRE
    fautif ; l'identité : le contexte du nombre dans son texte entier, en mots (``regle_point.identite``) ; « lu » : ce
    contexte tel quel (chiffres compris, pour le retrouver) ; « sorte » : d'où vient le texte entier
    (``texte_entier.SORTES``) ; « ligne » : la ligne lue qui le porte (ce qui est JUGÉ — jamais son identité)."""
    from outils_notes import texte_entier as TE
    from outils_notes.registre import masque
    out = []
    tx = None

    def zone(p, ln, i):
        nonlocal tx
        tx = tx or TE.Textes(doc)
        return tx.zone(p, ln, i)

    def sorte(p, ln, i):
        nonlocal tx
        tx = tx or TE.Textes(doc)
        return tx.entier(p, ln, i)[2]

    calcules = JN.lieux(doc, zone, sorte)                                      # (étape 5) les nombres calculés
    for p in doc.lecture:
        for ln in p["lignes"]:
            t = ln[4]
            # (Traitement de l'étape 4) les relations, les valeurs non écrites : chaque ligne lue
            autres = [(i, j, MOTIF_RELATION) for i, j, _x in RR.fausses(t)]
            autres += [(i, j, MOTIF_NON_ECRITE) for i, j, _x in RR.non_ecrites(t) if not JN.tape(doc, t, i, j)]   # (un nom tapé)
            autres += [(i, j, MOTIF_INDICE) for i, j, _x in indices(t)]        # (étape 5)
            autres += [(i, j, MOTIF_SIGNE) for i, j in signes(doc, t)]
            autres += [x for x in calcules.get(id(ln), []) if not JN.pas_encore(doc, x[2])]
            for i, j, motif in autres:
                tx = tx or TE.Textes(doc)
                if motif == MOTIF_INDICE and _pas_encore(doc, t, tx.zone(p, ln, i)):
                    g = doc.meta.get("genre")
                    TROUVES_PAS_ENCORE[g] = TROUVES_PAS_ENCORE.get(g, 0) + 1
                    continue
                w, k, sorte = tx.entier(p, ln, i)
                fin = min(len(w), k + (j - i))
                ctx = RP.contexte(w, k, fin)
                ident = RP.mots_autour(ctx)
                info = {"nombre": t[i:j], "lu": ctx, "designation": False, "sorte": sorte, "ligne": t}
                if tx.cartouche(p, ln, i):
                    ident = info["lu"] = info["ligne"] = masque(ident)
                out.append((motif, ident, p["n"], info))
            if "." not in t:
                continue
            nb = nombres(t)
            if not nb:
                continue
            tx = tx or TE.Textes(doc)
            for i, j, n in nb:
                w, k, sorte = tx.entier(p, ln, i)
                fin = k + (j - i)
                debut = k - (len(n) - (j - i))          # (le signe, quand le texte entier le porte)
                if debut < 0 or w[debut:k] != n[:len(n) - (j - i)]:
                    debut = k
                ctx = RP.contexte(w, debut, fin)
                ident = RP.identite(ctx)
                motif = MOTIF_REFERENCE if reference(w, k, fin) else MOTIF_NOMBRE
                info = {"nombre": n, "lu": ctx, "designation": ident == RP.DESIGNATION, "sorte": sorte, "ligne": t}
                if tx.cartouche(p, ln, i):                # (le texte d'un cartouche ne sort pas des suites)
                    ident = info["lu"] = info["ligne"] = masque(ident)
                out.append((motif, ident, p["n"], info))
    poses = [(MOTIF_INDICE_COUPE, s, page) for _k, s, page in indices_coupes(doc.releve["textes"])]         # (étape 5)
    for motif, symbole, page in poses + [(MOTIF_PLAT, s, page) for s, page in a_plat(doc)]:
        out.append((motif, symbole, page, {"nombre": symbole, "lu": symbole, "designation": False, "sorte": TE.SORTES[3],
                                           "ligne": symbole}))
    return out


CORRECTIONS = {"soudures": "K4.1", "plancher": "K4.2", "fondation_grue": "K4.3", "garde_corps": "K4.4", "saf": "K4.6"}


def correction(doc, motif, texte="", info=None):
    """La correction du plan : un nombre pris dans une DÉSIGNATION de profilé écrite au point → K4.7 (la règle unique le
    dit : ``regle_point.identite``) ; sinon selon le module de la note ; une référence sans son marqueur : « hors plan »
    (le plan ne la prévoit pas)."""
    if motif in (MOTIF_REFERENCE, MOTIF_RELATION, MOTIF_NON_ECRITE):
        return "hors plan"
    if motif in (MOTIF_INDICE, MOTIF_INDICE_COUPE, MOTIF_PLAT):
        return "S3 point 5"
    if motif == MOTIF_SIGNE:
        return "S3 point 2"
    if motif in JN.MOTIFS:
        return {JN.MOTIF_TROP: "S3 point 7 bis", JN.MOTIF_MILLIERS: "S3 point 10"}.get(motif, "S3 point 7")
    if (info or {}).get("designation") or texte == RP.DESIGNATION:
        return "K4.7"
    from outils_notes import juge_dessins as JD
    return CORRECTIONS.get(JD.genre(doc), "hors plan")
