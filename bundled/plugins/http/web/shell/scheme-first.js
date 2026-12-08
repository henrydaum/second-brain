// The person's light or dark before the shell's first paint. scheme.js does this too, but it is a module, and modules
// run only once all of them have arrived: a shell set to Dark on a light device was drawn white until then.
{
  const kept = localStorage.getItem("sb.scheme");
  if (kept === "light" || kept === "dark") document.documentElement.dataset.scheme = kept;
}
