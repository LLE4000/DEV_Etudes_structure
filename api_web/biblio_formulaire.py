# -*- coding: utf-8 -*-
"""Les DEUX VUES des outils de la Bibliothèque Autres (docs/site/BIBLIOTHEQUE_AUTRES.md § 9) : « Formulaire » — les
FICHES, lisibles et imprimables sans rien saisir — et « Calculer » — le calculateur, inchangé. Ce fichier porte ce que
Poutres, Plaques et Sections partagent :

  - la LECTURE de la vue, et la compatibilité des adresses : ``vue`` explicite d'abord ; sinon une ``fiche`` ouvre le
    Formulaire ; sinon une donnée de calcul (une ancienne adresse, un lien partagé avant les deux vues) ouvre Calculer ;
    sinon la vue par défaut de la rubrique (Formulaire pour Poutres et Plaques : on vient y chercher une formule) ;
  - la SAISIE GARDÉE : dans le Formulaire, les paramètres du calcul reçus sont rendus tels quels (bornés en longueur) —
    js/biblio.js les garde, l'adresse aussi, et le retour à « Calculer » les relit ; dans Calculer, la fiche ouverte en
    dernier reste dans l'adresse pour le retour au Formulaire ;
  - les ONGLETS « Formulaire | Calculer » (le composant des onglets de la barre, css/bibliotheque.css : .bib-onglets) ;
  - les BRIQUES d'une fiche : le choix visuel, l'en-tête et ses boutons (« Ouvrir ce cas dans le calculateur »,
    « Imprimer la fiche », « Lien direct »), les listes de formules, la légende, et la formule remplacée par ses valeurs.

Rien n'est calculé ici : les formules et leurs valeurs viennent des moteurs (rdm/formulaire_*.py) ; ce fichier COMPOSE
et FORMATE.
"""
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

from api_web import biblio_autres as A
from api_web import biblio_beton as B
from api_web import commun as C
from rdm import formules as RF

VUES = (("formulaire", "Formulaire"), ("calculer", "Calculer"))
ICONES_VUES = {"formulaire": "book-open", "calculer": "calculator"}
CLES_VUE = ("vue", "fiche", "var")
LONGUEUR_MAX = 80                     # une valeur gardée d'une vue à l'autre (elle ne sert qu'à l'adresse et au retour)
n, r, m = A.n, A.r, A.m


# ================================================================================================ la vue et la saisie gardée
def vue_lue(brut: Dict, est_calcul: Callable[[str], bool], defaut: str) -> Tuple[str, Optional[str]]:
    """(vue, message) : ``vue`` explicite ; sinon « formulaire » si une fiche est demandée ; sinon « calculer » si une
    donnée de calcul est là (une ANCIENNE adresse) ; sinon ``defaut``."""
    v = brut.get("vue")
    if v in ("formulaire", "calculer"):
        return v, None
    msg = f"« vue » ignorée : « {str(v)[:40]} » n'est pas proposée" if v not in (None, "") else None
    if brut.get("fiche") not in (None, ""):
        return "formulaire", msg
    if any(est_calcul(k) and brut[k] not in (None, "") for k in brut):
        return "calculer", msg
    return defaut, msg


def garder(brut: Dict, est_calcul: Callable[[str], bool]) -> Dict:
    """Les paramètres de CALCUL reçus, rendus tels quels pour la vue suivante : texte ou nombre seulement, bornés."""
    out = {}
    for k, v in brut.items():
        if not isinstance(k, str) or not est_calcul(k) or v is None or isinstance(v, bool) or not isinstance(v, (str, int, float)):
            continue
        out[k] = v if not isinstance(v, str) else v[:LONGUEUR_MAX]
    return out


def deux_vues(params: Optional[Dict], hote: str, est_calcul: Callable[[str], bool], calculer: Callable, formulaire: Callable,
              defaut: str = "formulaire", fiche_valide: Callable[[str], bool] = lambda f: False) -> Dict:
    """La rubrique rendue dans sa vue. ``calculer(params, hote)`` et ``formulaire(params, hote)`` rendent le contrat des
    bibliothèques ; ``formulaire`` rend ses propres paramètres (fiche, var). Les onglets sont posés en tête de la barre."""
    brut = params if isinstance(params, dict) else {}
    vue, msg = vue_lue(brut, est_calcul, defaut)
    if vue == "calculer":
        out = calculer({k: v for k, v in brut.items() if k not in CLES_VUE}, hote)
        retour = {k: brut[k] for k in ("fiche", "var") if isinstance(brut.get(k), str) and len(brut[k]) <= 40 and (k != "fiche" or fiche_valide(brut[k]))}
        out["params"] = {**out["params"], **retour, "vue": "calculer"}
    else:
        out = formulaire(brut, hote)
        out["params"] = {**garder(brut, est_calcul), **out["params"], "vue": "formulaire"}
    out["barre"] = onglets(vue) + (out.get("barre") or "")
    if msg:
        out["message"] = " ; ".join(x for x in (msg, out.get("message")) if x)
    return out


def onglets(vue: str) -> str:
    """Les deux onglets, en tête de la barre (la ligne des onglets des autres bibliothèques : Enrobages, Hourdis)."""
    seg = "".join(f'<button type="button"{" class=" + chr(34) + "on" + chr(34) if k == vue else ""} data-valeur="{k}" aria-pressed="{"true" if k == vue else "false"}">'
                  f'{C.icon(ICONES_VUES[k])}{t}</button>' for k, t in VUES)
    return (f'<div class="bib-barre-l"><div class="bib-onglets-l"><div class="bib-p bib-onglets"><div class="seg rdm-vues" data-param="vue" role="group" '
            f'aria-label="Formulaire ou calculateur">{seg}</div></div></div></div>')


def lien(rubrique: str, **p) -> str:
    """L'adresse DIRECTE d'une fiche (relative à la page) : « bibliotheque-autres?rubrique=poutres&fiche=appuis_P »."""
    q = {"rubrique": rubrique}
    q.update({k: v for k, v in p.items() if v not in (None, "")})
    return f"{A.PAGE}?{urlencode(q)}"


# ================================================================================================ les briques d'une fiche
def bouton_sel(texte: str, sel: Dict, icone: str = "", cls: str = "btn sm", titre: str = "") -> str:
    return A.bouton(texte, sel, icone, cls, titre)


def actions(sel_calcul: Optional[Dict], href: str, titre_calcul: str = "", libelle: str = "Ouvrir ce cas dans le calculateur") -> str:
    """Les boutons d'une fiche : « Ouvrir ce cas dans le calculateur » (règle appuis, charges et portées), « Imprimer la
    fiche », « Lien direct » (son adresse se copie ; elle est aussi écrite sous le titre)."""
    out = ""
    if sel_calcul is not None:
        out += (f'<button type="button" class="btn primary sm fo-calc"{A.sel(sel_calcul)} title="{C.esc(libelle + " : " + titre_calcul)}">'
                f'{C.icon("calculator")}<span>{libelle}</span></button>')
    out += f'<button type="button" class="btn sm" data-imprimer="1">{C.icon("printer")}<span>Imprimer la fiche</span></button>'
    # (un bouton et non un lien <a> : l'application prendrait le clic pour naviguer vers l'adresse NUE de la fiche, et la
    #  saisie du calculateur, qui n'est que dans l'adresse courante, serait perdue ; le lien est écrit sous le titre)
    out += (f'<button type="button" class="btn sm ghost fo-lien" data-copier="{C.esc(href)}" title="Lien direct : copier le lien de cette fiche">'
            f'{C.icon("share-2")}<span>Lien direct</span></button>')
    return f'<div class="fo-act">{out}</div>'


def entete(titre: str, sous: str, sel_calcul: Optional[Dict], href: str, titre_calcul: str = "", libelle: str = "Ouvrir ce cas dans le calculateur") -> str:
    return (f'<header class="fo-t"><div class="fo-tt"><h2>{C.esc(titre)}</h2><p>{sous}</p></div>{actions(sel_calcul, href, titre_calcul, libelle)}'
            f'<p class="fo-url">Lien direct : {C.esc(href)}</p></header>')


def etape(num: int, titre: str, options: Sequence[Tuple[Dict, str, str, str, bool]]) -> str:
    """Une étape du choix visuel : des boutons (sel, dessin, libellé, sous-libellé, allumé)."""
    bts = "".join(f'<button type="button" class="fo-o{" on" if on else ""}"{A.sel(sel)} aria-pressed="{"true" if on else "false"}">'
                  f'{svg}<span class="fo-ol">{lib}</span>{("<span class=" + chr(34) + "fo-os" + chr(34) + ">" + sous + "</span>") if sous else ""}</button>'
                  for sel, svg, lib, sous, on in options)
    return f'<div class="fo-etape"><h3><span class="fo-n">{num}</span>{titre}</h3><div class="fo-opts" role="group" aria-label="{C.esc(titre)}">{bts}</div></div>'


def choix(etapes: Sequence[str], aide: str = "") -> str:
    a = f'<p class="rdm-aide">{aide}</p>' if aide else ""
    return f'<nav class="fo-choix" aria-label="Choisir une fiche">{"".join(etapes)}{a}</nav>'


def section(titre: str, contenu: str, cls: str = "") -> str:
    return f'<section class="fo-s{(" " + cls) if cls else ""}"><h3>{titre}</h3>{contenu}</section>'


def flux(figure: str, formules: str) -> str:
    """Le schéma, puis les FORMULES — en premier dans la fiche (retour du propriétaire, 01/12/2026 : « je ne vois pas
    les formules »). Une fiche large (le PC) met le schéma à gauche et les formules commencent à côté de lui, puis
    reprennent toute la largeur ; une fiche étroite (le téléphone) : le schéma, puis les formules (css : .fo-flux)."""
    return f'<div class="fo-flux">{figure}{formules}</div>'


def repli(titre: str, contenu: str, cle: str = "hyp") -> str:
    """Un bloc COMPACT et REPLIABLE, sous les formules : le domaine de validité, la convention de signes, la légende.
    Fermé à l'écran, il s'ouvre d'un clic ou au clavier (js/biblio.js, data-replier : il reste ouvert d'une fiche à
    l'autre) ; il s'imprime toujours en entier (css : @media print)."""
    return (f'<section class="fo-repli" data-repli="{C.esc(cle)}"><h3><button type="button" class="fo-repli-b" data-replier="1" aria-expanded="false" '
            f'aria-controls="fo-repli-{C.esc(cle)}">{C.icon("chevron-right")}<span>{titre}</span></button></h3>'
            f'<div class="fo-repli-c" id="fo-repli-{C.esc(cle)}" hidden>{contenu}</div></section>')


def puces(titre: str, items: Sequence[str]) -> str:
    return f'<div class="fo-p"><h4>{titre}</h4><ul>{"".join(f"<li>{x}</li>" for x in items)}</ul></div>'


def legende(rangs: Sequence[Tuple[str, str, str]]) -> str:
    """La légende des variables : symbole, signification, unité."""
    corps = "".join(f'<tr><th>{m(s)}</th><td>{t}</td><td class="u">{m(u)}</td></tr>' for s, t, u in rangs)
    return f'<div class="fo-p"><h4>Légende</h4><table class="fo-leg"><tbody>{corps}</tbody></table></div>'


_ACCOLADES = re.compile(r"_\{([^{}<>]+)\}")


def mf(texte: str) -> str:
    """Un texte de formule (m : les indices, échappé), et l'indice COMPOSÉ écrit entre accolades : « z_{k+1} » →
    z<sub>k+1</sub> (les intégrales de Green d'un contour ; m le laissait tel quel, accolades comprises)."""
    return _ACCOLADES.sub(r"<sub>\1</sub>", m(texte))


def formule(sym: str, f: str, unite: str = "", nom: str = "", ou: str = "", cls: str = "") -> str:
    """Une formule SYMBOLIQUE : « symbole = formule » [unité], son nom, sa position ou sa condition."""
    u = f'<span class="fo-u">{m(unite)}</span>' if unite else ""
    o = f'<span class="fo-ou">{mf(ou)}</span>' if ou else ""
    nm = f'<span class="fo-nom">{mf(nom)}</span>' if nom else ""
    return (f'<div class="fo-f{(" " + cls) if cls else ""}"><span class="fo-s1">{mf(sym)}</span><span class="fo-eg">=</span>'
            f'<span class="fo-e">{mf(f)}</span>{u}{nm}{o}</div>')


def formules(lignes: Sequence[str]) -> str:
    return f'<div class="fo-fl">{"".join(lignes)}</div>'


def remplacer(texte: str, valeurs: Dict[str, float], nd: int = 4) -> str:
    """La formule où chaque variable prend sa valeur, lue par le moteur jeton par jeton (rdm/formules.jetons) :
    « P·L³/(48·E·I) » → « 20 × 6³ / (48 × 17548,65) ». Un nombre négatif s'écrit entre parenthèses."""
    out = ""
    for sorte, t in RF.jetons(texte):
        if sorte == "ident":
            out += t if t == "π" else n(valeurs[t], nd)
        elif sorte == "op":
            out += {"·": " × ", "×": " × ", "*": " × ", "/": " / ", "+": " + ", "−": " − ", "-": " − ", ";": " ; "}.get(t, t)
        else:
            out += t
    return re.sub(r" +", " ", re.sub(r"\( +", "(", out)).strip()             # (l'espace fine d'un nombre reste insécable)
