# -*- coding: utf-8 -*-
"""Ce que le site lit du modèle d'un PROJET d'assemblages métalliques : le REPÈRE d'une entrée (le champ « Repère de
l'assemblage » de ses saisies, ``values["id_rep"]`` : une seule source, jamais un second nom), le premier repère libre
(``repere_libre``) et la LIGNE qui décrit un assemblage (``description`` : profilés, appui, efforts).

Un projet = ``{"assemblages": [entrée, …]}`` ; une entrée = ``{"type": identifiant du registre, "values": saisies du
type, …}``.

(28/12/2026, migration vers le seul site, étape 3.) Les opérations de la page projet de Streamlit — ajouter, dupliquer,
renommer, déplacer, verrouiller, supprimer, le fichier projet et sa relecture — sont parties avec elle : le site tient
son propre projet (``api_web/assemblages.py`` : les éléments d'une note).
"""
from acier import ecriture as EC
from acier.formats import nb

PREFIXE_REPERE = "A"


def entrees(projet):
    return projet.setdefault("assemblages", [])


def repere(entree):
    return str((entree.get("values") or {}).get("id_rep") or "").strip()


# Les deux cas d'appui de la famille POUTRE – POTEAU, tels que les trois
# modules les écrivent en session (``entrees.APPUI_AILE`` / ``APPUI_AME``) →
# le morceau COURT de la ligne de liste. Deux attaches qui ne diffèrent que
# par l'appui ne donnaient pas deux lignes différentes (consolidation du
# 02/11/2026). Le dict est la CLÉ de reconnaissance : la clé ``appui`` du
# pied de poteau porte un tout autre choix (le modèle d'aire efficace), elle
# n'y figure pas et la ligne du pied de poteau ne change donc pas.
APPUI_COURT = {"Aile du poteau": "sur l'aile", "Âme du poteau": "dans l'âme"}


def description(values):
    """Ligne courte d'une entrée : profilés et efforts (liste, sommaire)."""
    u = values or {}
    morceaux = []
    if isinstance(u.get("combis"), list) and u.get("profil_P") and not u.get("profil_S"):
        # joint par éclisses : UN profilé, des deux côtés, et un tableau de combinaisons
        n = len(u["combis"])
        morceaux.append(f"{u.get('profil_P')} éclissé · {n} combinaison{'s' if n > 1 else ''}")
    elif u.get("profil_S") or u.get("profil_P"):
        appui = APPUI_COURT.get(str(u.get("appui") or ""))
        morceaux.append(f"{u.get('profil_S') or '?'} sur {u.get('profil_P') or '?'}"
                        + (f" ({appui})" if appui else ""))
    elif u.get("profil_c") or u.get("bp_u"):
        # pied de poteau : profilé (ou éléments soudés du calcul manuel), platine, massif
        def _n(k):
            # la dimension comme son champ l'écrit, à la virgule (« 260,5 », jamais « 260.5 » : lot B)
            try:
                return nb(float(u.get(k) or 0))
            except (TypeError, ValueError):
                return "?"
        manuel = str(u.get("mode") or "").startswith("Calcul manuel")
        if manuel:
            elems = [e for e in (u.get("elems") or []) if isinstance(e, dict)]
            noms = []
            for e in elems:
                t = str(e.get("type") or "")
                if t.startswith("Profilé en I"):
                    noms.append(str(e.get("profil") or "I"))
                else:
                    noms.append(t.split(" (")[0].lower())
            prof = "calcul manuel · " + (" + ".join(noms) if noms else "aucun élément")
            n_b = len([t for t in (u.get("tiges") or []) if isinstance(t, dict)])
            morceaux.append(f"{prof} · platine {_n('bp_u')}×{_n('lp_u')}×{_n('tp_u')} · {n_b} boulons {u.get('ancr') or ''}")
        else:
            prof = u.get("profil_c") if u.get("profil_c") and u.get("profil_c") != "Personnalisé" else "Poteau"
            if str(u.get("forme") or "").startswith("Profil creux"):        # (``profil_c`` garde le profilé d'avant)
                prof = f"RHS {_n('h_u')}×{_n('b_u')}×{_n('t_u')}"
            morceaux.append(f"{prof} · platine {_n('bp_u')}×{_n('lp_u')}×{_n('tp_u')} · massif {_n('bc_u')}×{_n('lc_u')}")
    for cle, lab in (("V_Ed", "V"), ("N_Ed", "N"), ("M_Ed", "M"), ("Mx_Ed", "Mx"), ("My_Ed", "My"),
                     ("Vx_Ed", "Vx"), ("Vy_Ed", "Vy")):
        try:
            v = float(u.get(cle) or 0)
        except (TypeError, ValueError):
            v = 0.0
        if v:
            morceaux.append(f"{lab} = {EC.saisie(v)} {'kNm' if lab.startswith('M') else 'kN'}")
    return " · ".join(morceaux)


def repere_libre(projet, prefixe=PREFIXE_REPERE):
    """Le premier repère « A1, A2, … » que le projet n'utilise pas encore."""
    pris = {repere(e) for e in entrees(projet)}
    n = 1
    while f"{prefixe}{n}" in pris:
        n += 1
    return f"{prefixe}{n}"


# ------------------------------------------------------------------ fichier
