# -*- coding: utf-8 -*-
"""L'outil (HORS SUITE) qui écrit les registres des gardes de classe des notes (lot DH, G1).

    python3.12 tests/outils_notes/ecrire_registres.py --premiere-fois [garde…]   # écrit le registre de l'état du code
    python3.12 tests/outils_notes/ecrire_registres.py --retirer [garde…]         # le fait RÉTRÉCIR : retire les entrées
                                                                                  # qui ne se reproduisent plus
    python3.12 tests/outils_notes/ecrire_registres.py --suivre [garde…]          # suit un document RENOMMÉ
    python3.12 tests/outils_notes/ecrire_registres.py --vider [garde…]           # le vide (la mutation « registre vidé »)
    python3.12 tests/outils_notes/ecrire_registres.py --documents [--accepter-perdus]   # la liste des documents attendus

``--premiere-fois`` refuse d'écraser un registre qui existe : un registre ne s'écrit qu'une fois (sur le 38a8e33). La
seule exception est une RECRÉATION décidée (lot DH, étape 3, P0 — décision D8 b du 17/12/2026 : l'identité des fautes du
point et des notes sans les taux a changé) : le registre est RETIRÉ par un commit (« git rm »), puis réécrit par
``--premiere-fois`` sur le corpus complet par un second commit, la preuve dans son message ; « le registre ne grandit
pas » compte alors depuis cette recréation (``tests/outils_gardes/registre.a_la_creation``).
``--retirer`` n'ajoute jamais rien : une faute nouvelle reste une faute (la garde rougit).
``--suivre`` (constat de relecture du 16/12/2026) : une entrée dont le DOCUMENT a disparu passe au document qui l'a
remplacé — même ORIGINE (la ligne de la suite qui l'a demandé) ou même EMPREINTE d'entrées (un document de suite
renommé), même genre — si, et seulement si, la même faute (motif, texte chiffres masqués) s'y lit : une entrée pour une
faute, jamais une de plus ; le registre ne grandit pas (``registre.grandit`` ne compte pas le document).
``--documents`` écrit ``tests/donnees/registres/corpus_notes.json`` (les documents et les refus attendus) ; il refuse
d'en retirer un document perdu sans ``--accepter-perdus``. Une suite n'appelle jamais cet outil.
Sur un corpus PARTIEL (``NOTES_ENTREES`` ou ``NOTES_FILTRE`` posés), l'outil REFUSE et n'écrit rien (code 1) : un registre
des notes ne s'écrit que sur le corpus complet."""
import collections
import json
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ICI))

from outils_notes import corpus as CO  # noqa: E402
from outils_notes import gardes as G  # noqa: E402
from outils_notes import registre as RG  # noqa: E402


def _empreinte(doc_id):
    """L'empreinte d'entrées portée par le nom d'un document de suite (« suite:genre:empreinte »), ou None."""
    morceaux = doc_id.split(" · ")[0].split(":")
    if len(morceaux) == 3 and not doc_id.startswith(("subst:", "ref:")) and len(morceaux[2]) == 12:
        return morceaux[2]
    return None


def suivre(reg, actuelles, docs):
    """Le registre ``reg`` dont les entrées des documents disparus passent à leur remplaçant (voir l'en-tête)."""
    presents = {d.id: d for d in docs}
    nouvelles, disparues = RG.comparer(actuelles, reg)
    libres = collections.Counter(nouvelles)
    par_origine, par_empreinte = collections.defaultdict(list), collections.defaultdict(list)
    for d in docs:
        suffixe = d.id[len(d.meta["entree"]):]                  # (« · avec taux », « · sans taux » ou rien)
        if d.meta.get("origine"):
            par_origine[(d.meta["origine"], d.meta.get("genre"), suffixe)].append(d.id)
        e = _empreinte(d.id)
        if e:
            par_empreinte[(e, d.meta.get("genre"), suffixe)].append(d.id)
    perdus = collections.Counter(disparues)
    out, suivis = [], 0
    for e in reg:
        k = RG.cle(e)
        if e["document"] in presents or not perdus.get(k):
            out.append(e)
            continue
        suffixe = " · " + e["document"].split(" · ", 1)[1] if " · " in e["document"] else ""
        cands = set(par_origine.get((e.get("origine"), e.get("genre"), suffixe), ()))
        emp = _empreinte(e["document"])
        if emp:
            cands |= set(par_empreinte.get((emp, e.get("genre"), suffixe), ()))
        cands = [c for c in cands if libres.get((c,) + k[1:])]
        if len(cands) == 1:
            libres[(cands[0],) + k[1:]] -= 1
            perdus[k] -= 1
            out.append(dict(e, document=cands[0], origine=presents[cands[0]].meta.get("origine")))
            suivis += 1
        else:
            out.append(e)
    out.sort(key=lambda e: (e["document"], e["motif"], e["texte"], e["page"] or 0))
    return out, suivis


def documents(m, accepter_perdus=False):
    presents, refus = G.etat_du_corpus(m)
    att = G.attendus() or {"documents": [], "refus": {}}
    perdus = sorted(set(att["documents"]) - set(presents))
    if perdus and not accepter_perdus:
        print(f"REFUS : {len(perdus)} document(s) attendu(s) PERDU(S) — rien n'est écrit (--accepter-perdus pour les "
              "retirer de la liste) :", perdus[:20])
        return 1
    x = {"lire": ("Les documents du corpus des notes (tests/outils_notes/corpus.py) qu'une garde de classe des notes "
                  "attend : un document perdu, un refus nouveau rougissent. Écrit par "
                  "tests/outils_notes/ecrire_registres.py --documents (hors suite)."),
         "documents": presents, "refus": dict(sorted(refus.items()))}
    os.makedirs(os.path.dirname(G.CORPUS), exist_ok=True)
    with open(G.CORPUS, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(x, ensure_ascii=False, indent=0, sort_keys=False) + "\n")
    print(f"corpus_notes : {len(presents)} documents, {len(refus)} refus ; {len(perdus)} perdu(s) retiré(s), "
          f"{len(set(presents) - set(att['documents']))} neuf(s)")
    return 0


def main():
    args = sys.argv[1:]
    mode = next((a for a in args if a.startswith("--") and a != "--accepter-perdus"), None)
    noms = [a for a in args if not a.startswith("--")] or list(RG.GARDES)
    if mode not in ("--premiere-fois", "--retirer", "--vider", "--suivre", "--documents"):
        print(__doc__)
        sys.exit(2)
    if mode == "--vider":
        for nom in noms:
            RG.ecrire(nom, [])
            print(f"{nom} : registre vidé")
        return 0
    # Un registre des notes et la liste des documents attendus ne s'écrivent que sur le corpus COMPLET (constat de
    # relecture du plan de l'étape 2, 16/12/2026) : sur un corpus PARTIEL, « --retirer » effacerait sans bruit toutes les
    # entrées des documents hors du filtre (4 334 sur 5 258 pour « :profil: »), et aucune garde partielle ne rougirait.
    # Le refus vient AVANT de générer quoi que ce soit : un corpus généré purge les autres clés de son dossier de cache.
    if CO.ENTREES_DONNEES or CO.FILTRE:
        print("REFUS : corpus PARTIEL (NOTES_ENTREES / NOTES_FILTRE) — un registre des notes et corpus_notes.json ne "
              "s'écrivent que sur le corpus complet ; rien n'est écrit")
        return 1
    m = CO.assurer()
    if m.get("partiel"):
        print("REFUS : corpus PARTIEL — rien n'est écrit")
        return 1
    if mode == "--documents":
        return documents(m, "--accepter-perdus" in args)
    for nom in noms:
        fs, docs = G.fautes(nom, m)
        actuelles = RG.entrees(fs)
        if mode == "--premiere-fois":
            if os.path.exists(RG.chemin(nom)) and RG.charger(nom):
                print(f"{nom} : le registre existe déjà ({len(RG.charger(nom))} entrées) — rien n'est écrit")
                continue
            RG.ecrire(nom, actuelles)
            print(f"{nom} : {len(actuelles)} entrées écrites")
        elif mode == "--suivre":
            reg = RG.charger(nom)
            out, n = suivre(reg, actuelles, docs)
            RG.ecrire(nom, out)
            print(f"{nom} : {n} entrée(s) suivie(s) vers leur document renommé ; {len(out)} entrées (avant : {len(reg)})")
        else:
            reg = RG.charger(nom)
            _nouvelles, disparues = RG.comparer(actuelles, reg)
            reste = list(reg)
            for c in disparues:
                for i, e in enumerate(reste):
                    if RG.cle(e) == c:
                        del reste[i]
                        break
            RG.ecrire(nom, reste)
            print(f"{nom} : {len(reg) - len(reste)} entrées retirées, {len(reste)} restent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
