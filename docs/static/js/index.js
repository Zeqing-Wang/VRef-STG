(function () {
  function copyBibtex() {
    var pre = document.getElementById("bibtex");
    if (!pre) return;
    var text = pre.innerText.trim();
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () {
        var btn = document.getElementById("copy-bibtex");
        if (!btn) return;
        var old = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(function () { btn.textContent = old; }, 1600);
      });
    }
  }

  var btn = document.getElementById("copy-bibtex");
  if (btn) btn.addEventListener("click", copyBibtex);
})();
