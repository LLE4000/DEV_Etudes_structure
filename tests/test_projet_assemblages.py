# -*- coding: utf-8 -*-
"""Ce que le SITE lit du modèle d'un projet d'assemblages (acier/projet.py).

(27/12/2026, migration vers le seul site, étape 3.) Cette suite tenait la PAGE PROJET de l'application Streamlit — le
catalogue, « Créer », ◀ Projet, le menu ⋯, le verrou, les fichiers — et les opérations du modèle qu'elle seule
appelait (ajouter, dupliquer, renommer, déplacer, supprimer, le fichier projet et sa relecture). La page est retirée
avec l'application, ses contrôles avec elle (docs/site/mesures/2026-12-27_retrait_streamlit.md en tient le compte) ;
le site tient son propre projet (api_web/assemblages.py : les éléments d'une note). Restent les trois choses que le
site lit encore de ce modèle, et le registre qu'il parcourt :

  1. LE REPÈRE LIBRE (``repere_libre``) : le premier « A1, A2, … » que le projet n'utilise pas — il réutilise un trou.
 10. LE REGISTRE et LA LIGNE D'UN ASSEMBLAGE (``description``, ``APPUI_COURT``) : profilés, appui, efforts — sur les
     valeurs par défaut des SEPT types, celles que le site charge (``api_web.assemblages.CONFIGS[type].E.defaults``).

(Les numéros sont ceux d'avant le retrait : un contrôle gardé garde son nom.)

Lancement : python3 tests/test_projet_assemblages.py (depuis la racine).
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(RACINE)
sys.path.insert(0, RACINE)

from acier import projet as modele  # noqa: E402
from acier import registre  # noqa: E402
from api_web import assemblages as A  # noqa: E402

OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom
          + (f"   [{info}]" if info and not cond else ""))


# ================================================================
print("=== 1. Le repère libre ===")
# (le projet est écrit tel que le site le tient : la liste de ses assemblages, chacun avec son repère — A1 a été
#  supprimé, il reste A2 et un repère saisi)
p = {"assemblages": [{"id": 2, "type": "platine_about", "values": {"id_rep": "A2"}},
                     {"id": 3, "type": "doubles_cornieres", "values": {"id_rep": "P7"}}], "suivant": 5}
chk("le repère libre réutilise le trou", modele.repere_libre(p) == "A1")
p["assemblages"].insert(0, {"id": 5, "type": "plat_ame", "values": {"id_rep": " A1 "}})
chk("… et passe au suivant quand il est pris (le repère se lit sans ses espaces)", modele.repere_libre(p) == "A3"
    and [modele.repere(e) for e in modele.entrees(p)] == ["A1", "A2", "P7"], modele.repere_libre(p))

# ================================================================
print("\n=== 10. Le registre, et la ligne d'un assemblage ===")
TYPES = [a.id for f in registre.FAMILLES for a in f.assemblages]
chk("le registre porte TROIS familles et SEPT assemblages, tous disponibles "
    "(poutre–poutre 3, poutre–poteau 3, pied de poteau 1)",
    [(f.id, len(f.assemblages)) for f in registre.FAMILLES]
    == [("poutre_poutre", 3), ("poutre_poteau", 3), ("pied_poteau", 1)]
    and len(TYPES) == 7 and all(a.disponible for f in registre.FAMILLES for a in f.assemblages),
    str([(f.id, [a.id for a in f.assemblages]) for f in registre.FAMILLES]))


def defauts(type_id, **surcharge):
    """Les saisies par défaut d'un type, telles que le SITE les charge."""
    return dict(A.CONFIGS[type_id].E.defaults(), **surcharge)


# la ligne de liste : elle distingue les deux cas d'appui de la famille neuve
lignes = {t: modele.description(defauts(t)) for t in TYPES}
chk("description() rend une ligne juste pour les trois types neufs (profilés · appui · effort)",
    all(lignes[t] == "IPE 400 sur HEB 300 (sur l'aile) · V = 200 kN"
        for t in ("plat_ame_poteau", "doubles_cornieres_poteau", "platine_about_poteau")),
    str({t: lignes[t] for t in TYPES[3:6]}))
chk("…et les quatre anciennes lignes n'ont pas bougé (aucune clé « appui » reconnue)",
    all(lignes[t] == "HEA 300 sur HEA 400 · V = 125 kN"
        for t in ("doubles_cornieres", "plat_ame", "platine_about"))
    and lignes["platine_beton"].startswith("calcul manuel · HEA 300 · platine 500×500×25"),
    str(lignes["platine_beton"]))
u_creux = dict(defauts("platine_beton"), mode="Vérification complète", forme="Profil creux rectangulaire ou carré (RHS / SHS)", profil_c="HEA 300", h_u=250, b_u=150, t_u=8)
chk("un poteau creux se nomme par ses cotes, pas par le profilé resté dans le champ ; un I, par son profilé",
    modele.description(u_creux).startswith("RHS 250×150×8 · platine ") and modele.description(dict(u_creux, forme="Profilé en I ou H")).startswith("HEA 300 · platine "),
    modele.description(u_creux))
u_ame = defauts("doubles_cornieres_poteau", appui="Âme du poteau")
chk("deux entrées qui ne diffèrent que par l'appui donnent DEUX lignes différentes",
    modele.description(u_ame) == "IPE 400 sur HEB 300 (dans l'âme) · V = 200 kN"
    and modele.description(u_ame) != lignes["doubles_cornieres_poteau"], modele.description(u_ame))

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
