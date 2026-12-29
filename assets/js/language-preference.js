(() => {
  const key = "bryanzhang.language";

  // PaperMod has separate language links in the header and in translated posts.
  document.addEventListener("click", (event) => {
    const link = event.target.closest(".lang-menu a, .i18n_list a");
    if (!link || event.defaultPrevented) return;
    const target = new URL(link.href);
    if (target.origin !== location.origin) return;
    const language = target.pathname.startsWith("/en/") ? "en" : "zh";
    try {
      localStorage.setItem(key, language);
    } catch {
      // A Chinese selection must still work when browser storage is blocked.
      if (target.pathname === "/") {
        target.searchParams.set("lang", "zh");
        link.href = target.href;
      }
    }
  });

  // Only the root doubles as a language-neutral entry point.
  if (location.pathname !== "/" && location.pathname !== "/index.html") return;
  const explicit = new URLSearchParams(location.search).get("lang");
  let saved;
  try {
    saved = localStorage.getItem(key);
  } catch {
    // Browser preferences remain available without storage.
  }
  const preferred = navigator.languages?.length ? navigator.languages : [navigator.language];
  const language = [explicit, saved, ...preferred]
    .map((tag) => tag?.split("-")[0].toLowerCase())
    .find((lang) => lang === "zh" || lang === "en") || "en";

  if (language === "en") {
    location.replace("/en/" + location.search + location.hash);
  }
})();
