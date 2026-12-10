// LA CARTE DES SOUDURES (disposition « phrase », js/soudures.js la monte) : une seule carte de résultat — le taux, le
// statut, la méthode, le point, puis G et le moment en G ; tout le reste dans ses volets repliés. Au PC et à la tablette
// en paysage, elle tient la colonne de droite ; en tablette portrait, elle se pose sous le dessin. Au TÉLÉPHONE, elle
// est épinglée en bas, repliée (72 px au plus) : un toucher ou un glisser vers le haut l'ouvre en feuille (85 % de la
// hauteur), un glisser vers le bas la replie.
//
// Ce que la carte porte (le moteur l'écrit, api_web/soudures_carte.py) :
//   #resultat .sdr-carte[data-statut="conforme|non_conforme|a_verifier|a_corriger|impossible|sans_charge"]
//     button.sdr-poignee[data-sd-carte="basculer"]  (la poignée de la feuille, au téléphone)
//     .sdr-tete > .sdr-taux[data-bande], .sdr-statut, .sdr-portee, .sdr-point ; puis .sdr-g, .sdr-reserve, .sdr-plats,
//     .sdr-actions ([data-agir] : js/plan.js les envoie)
//     details[data-plan-volet][data-pli="pourquoi|lectures|cordons|points|controles|referentiel"] (plan.js les garde
//     ouverts) ; une ligne d'un volet peut porter [data-sd-ligne="transport"…] ;
//     .sdr-fiches > template[data-sd-fiche] : le contenu des bulles (js/soudures_dessin.js).
//   Ici : [data-ouverte] sur la carte quand la feuille est ouverte (téléphone), et .bench[data-sd-carte="ouverte"].
const TELEPHONE = "(max-width: 700px)";

export function cablerCarte({ bench, resultat, signal, avantOuverture = null }) {
  const fini = () => signal.aborted;
  const mqTel = matchMedia(TELEPHONE);
  const carte = () => resultat.querySelector(".sdr-carte");
  const voile = document.createElement("div");
  voile.className = "sdr-voile";
  voile.hidden = true;
  bench.appendChild(voile);
  signal.addEventListener("abort", () => voile.remove(), { once: true });
  let ouverte = false;

  function poser() {
    const c = carte();
    if (c) {
      c.toggleAttribute("data-ouverte", ouverte);
      const p = c.querySelector('[data-sd-carte="basculer"]');
      if (p) {
        p.setAttribute("aria-expanded", ouverte ? "true" : "false");
        p.setAttribute("aria-label", ouverte ? "Replier le détail" : "Ouvrir le détail");
      }
    }
    if (ouverte) bench.dataset.sdCarte = "ouverte"; else delete bench.dataset.sdCarte;
    voile.hidden = !ouverte;
  }
  function ouvrir() {
    if (!mqTel.matches || ouverte) return;
    if (avantOuverture) avantOuverture();
    ouverte = true;
    poser();
  }
  function replier() {
    if (!ouverte) return;
    ouverte = false;
    poser();
    const c = carte();
    if (c) c.scrollTop = 0;
  }

  // un toucher sur la carte repliée l'ouvre ; la poignée la replie ou l'ouvre
  resultat.addEventListener("click", (ev) => {
    if (!mqTel.matches) return;
    const p = ev.target.closest('[data-sd-carte="basculer"]');
    if (p) { ev.stopPropagation(); if (ouverte) replier(); else ouvrir(); return; }
    if (!ouverte && ev.target.closest(".sdr-carte") && !ev.target.closest("button, a, summary, [data-agir]")) ouvrir();
  }, { signal });
  voile.addEventListener("click", replier, { signal });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && ouverte) replier(); }, { signal });

  // le glisser : vers le haut ouvre, vers le bas replie (depuis la tête de la carte, ou la feuille tout en haut)
  let glisse = null;
  resultat.addEventListener("pointerdown", (ev) => {
    const c = carte();
    if (!mqTel.matches || !c || !c.contains(ev.target) || ev.target.closest("[data-agir], summary, a")) return;
    const tete = ev.target.closest(".sdr-tete, .sdr-poignee");
    if (ouverte && !tete && c.scrollTop > 0) return;
    glisse = { id: ev.pointerId, y: ev.clientY };
  }, { signal });
  addEventListener("pointermove", (ev) => {
    if (!glisse || ev.pointerId !== glisse.id) return;
    const dy = ev.clientY - glisse.y;
    if (!ouverte && dy < -24) { glisse = null; ouvrir(); }
    else if (ouverte && dy > 40) { glisse = null; replier(); }
  }, { passive: true, signal });
  const lacher = (ev) => { if (glisse && ev.pointerId === glisse.id) glisse = null; };
  addEventListener("pointerup", lacher, { signal });
  addEventListener("pointercancel", lacher, { signal });

  // un volet ouvert depuis le dessin (le bras, le moment en G → « Pourquoi », ligne Transport)
  function ouvrirVolet(pli, ligne = "") {
    const c = carte();
    if (!c) return;
    ouvrir();
    const d = c.querySelector(`details[data-pli="${CSS.escape(pli)}"]`);
    if (!d) return;
    d.open = true;
    const l = (ligne && d.querySelector(`[data-sd-ligne="${CSS.escape(ligne)}"]`)) || d;
    requestAnimationFrame(() => {
      if (fini()) return;
      l.scrollIntoView({ block: "nearest", behavior: "smooth" });
      l.classList.add("sdr-vise");
      setTimeout(() => l.classList.remove("sdr-vise"), 1800);
    });
  }

  // la hauteur de la carte repliée (téléphone) : le dessin s'arrête au-dessus
  const panneau = resultat.closest(".panel") || resultat;
  const mesure = new ResizeObserver(() => {
    if (fini() || ouverte) return;
    const h = mqTel.matches ? panneau.getBoundingClientRect().height : 0;
    if (h) bench.style.setProperty("--sdr-carte-h", `${Math.round(h)}px`); else bench.style.removeProperty("--sdr-carte-h");
  });
  mesure.observe(panneau);
  signal.addEventListener("abort", () => { mesure.disconnect(); bench.style.removeProperty("--sdr-carte-h"); }, { once: true });

  // après chaque réponse : la carte est neuve, son état d'ouverture revient
  const veille = new MutationObserver(() => { if (!fini()) poser(); });
  veille.observe(resultat, { childList: true });
  mqTel.addEventListener("change", () => { if (!mqTel.matches) replier(); }, { signal });
  signal.addEventListener("abort", () => { veille.disconnect(); delete bench.dataset.sdCarte; }, { once: true });
  poser();

  return { ouvrir, replier, ouvrirVolet, ouverte: () => ouverte };
}
