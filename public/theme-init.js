(function () {
  try {
    var storedTheme = localStorage.getItem("ursabits-tools-theme");
    var theme =
      storedTheme === "light" || storedTheme === "dark" ? storedTheme : "dark";
    document.documentElement.setAttribute("data-theme", theme);
  } catch (e) {
    // ignore storage access errors
  }

  try {
    if (document.documentElement.dataset.staticLang !== "true") {
      var queryLang = new URLSearchParams(window.location.search).get("lang");
      var resolvedLang = queryLang === "en" || queryLang === "zh" ? queryLang : null;
      if (!resolvedLang) {
        var storedLocale = localStorage.getItem("ursabits-tools-locale");
        if (storedLocale === "en" || storedLocale === "zh") {
          resolvedLang = storedLocale;
        }
      }
      if (resolvedLang) {
        document.documentElement.lang = resolvedLang;
      }
    }
  } catch (e) {
    // ignore storage or URL parsing errors
  }
})();
