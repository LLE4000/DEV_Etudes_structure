# -*- coding: utf-8 -*-
"""La GARDE DE CLASSE des COUPURES DE LIGNE des notes (lot DH, correction G1 du 16/12/2026 ; classe 3 de la demande du
15/12/2026 : « corrige les trucs de manière juste »).

Sur TOUT le corpus des notes (``tests/outils_notes/corpus.py`` : les cas des suites du dépôt rejoués proprement — les
notes A3 avec et sans les taux, les notes béton, bois, garde-corps, plancher, fondations de grue, SAF, Prix des grues,
la Bibliothèque, les notes poutre et dalle, faites par le kit : ``api_web/note_poutre.py``, ``note_dalle.py``), chaque
COUPURE VUE — deux lignes d'un même repli (``Doc.wrap``, ``riche.envelopper``, les substitutions de
``riche.formule_calee``, les replis écrits à part ; un ``Paragraph`` de reportlab serait vu aussi, mais aucune note du
site n'en pose : ceux de ``modules/export_pdf*.py`` n'ont plus d'appelant) posées l'une sous l'autre — et chaque texte
TRONQUÉ par « … » sont jugés par ``tests/outils_notes/juge_coupures.py`` (par la FORME, indépendant de LA règle qui
coupe, ``ndc_pdf/coupures.py`` : lot DH, étape 3, P5 ; sa table de paires : ``tests/test_coupures.py``).

Le REGISTRE (``tests/donnees/registres/coupures_notes.json``) garde les fautes du 38a8e33, chacune marquée de sa
correction (K3.1 ; K3.3 pour la convention de ×, + et − de chaque repli, décision Q1). La garde ROUGIT sur une faute
absente du registre ET sur une entrée qui ne se reproduit plus : le registre ne peut que rétrécir.

Mesuré le 16/12/2026 (registre vidé, la garde rougit sur 38a8e33) : 5 349 coupures fautives dans 1 619 documents
(K3.1 : 3 054 ; K3.3 : 2 295). Mutations jouées dans une copie, sur des notes propres : ``Doc.wrap`` qui coupe à 80 %
de la largeur → ROUGE (239 coupures fautives, « 174,3 ⏎ N/mm² ») ; ``Doc.wrap`` sans l'insécable → vert sur 80 notes
(aucune insécable n'y tombait en fin de ligne).

    /usr/bin/python3.12 tests/test_coupures_notes.py        (suite lente : le corpus, généré une fois par état du code)
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from outils_notes import gardes as G  # noqa: E402

NOM = "coupures_notes"
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:1500]}]" if info and not cond else ""))


# la règle elle-même (ses cas : « Fz= », « l'EN », la convention de chaque repli)
from outils_notes import corpus as CO  # noqa: E402
from outils_notes import juge_coupures as JC  # noqa: E402

for s_, a_, b_, att_ in JC.CAS:
    vu_ = JC.juger(s_, a_, b_)
    chk(f"la règle ({s_}) : « {a_} ⏎ {b_} » → {att_ or 'aucune faute'}", vu_ == att_, vu_)

# le BANDEAU de la note A4 du plat d'âme (``_deux_lignes``, un repli écrit à part) : aucune source du corpus ne produit
# cette note — son repli est relevé et jugé ici, sur l'avis long de l'étude SCI (constat de relecture du 16/12/2026 :
# trois replis maison n'appelaient pas le relevé ; la légende de la grue et l'en-tête des tableaux A3, eux, sont dans
# le corpus : leurs mutations rougissent la garde)
sys.path.insert(1, RACINE)                                  # (le paquet du produit, pour la note A4)
from acier.assemblages.poutre_poutre.plat_ame import moteur as _MPA  # noqa: E402
from acier.assemblages.poutre_poutre.plat_ame import note as _NPA  # noqa: E402
from ndc_pdf import releve_textes as _RT  # noqa: E402

with _RT.allume() as _r:
    _pdf_a = _NPA.generer_note(_MPA.compute(dict(nu_S="S460 N/NL", tp_u=12.5)), {})
_b = [x for x in _r.replis if x["sorte"] == "bandeau"]
chk(f"le bandeau de la note A4 du plat d'âme est relevé ({len(_b)} repli(s)) et sa coupure est juste "
    f"(convention « {JC.CONVENTION['bandeau']} »)",
    bool(_b) and all(len(x["lignes"]) == 2 and not JC.juger("bandeau", *x["lignes"]) for x in _b),
    [x["lignes"] for x in _b][:2])

actuelles, registre, nouvelles, disparues, m = G.jouer(NOM, chk)
# le lien de chaque ligne posée à SON repli (constat du 16/12/2026 : il passait par l'adresse d'objets temporaires,
# 10 225 lignes riches pointaient vers le repli d'un autre texte)
_faux, _n = [], 0
for _d in CO.documents(m):
    _n += sum(1 for li in _d.releve["lignes"] if li.get("repli") is not None)
    _faux += [(_d.id,) + x for x in JC.liens_faux(_d.releve)]
    _d._rel = _d._lec = None
chk(f"chaque ligne posée d'un repli est la ligne de SON repli ({_n} lignes liées)", not _faux, _faux[:10])
chk(f"aucune coupure fautive hors du registre ({len(actuelles)} fautes, {len(registre)} entrées au registre)",
    not nouvelles, nouvelles[:15])
chk("chaque entrée du registre se reproduit encore (une faute corrigée sort du registre : il ne fait que rétrécir)",
    not disparues, disparues[:15])
G.bilan(NOM, actuelles, registre)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
