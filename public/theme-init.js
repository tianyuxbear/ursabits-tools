(function () {
  try {
    var storedTheme = localStorage.getItem("ursabits-tools-theme");
    var theme =
      storedTheme === "light" || storedTheme === "dark" ? storedTheme : "dark";
    document.documentElement.setAttribute("data-theme", theme);
    var storedLocale = localStorage.getItem("ursabits-tools-locale");
    if (
      document.documentElement.dataset.staticLang !== "true" &&
      (storedLocale === "en" || storedLocale === "zh")
    ) {
      document.documentElement.lang = storedLocale;
    }
  } catch (e) {
    // ignore storage access errors
  }
})();
