// Home page motion: the clip scan and the class-work bars.
// Everything is finished and readable without this file, and stays still under reduced motion.
(() => {
  const still = matchMedia("(prefers-reduced-motion: reduce)");

  const once = (el) => {
    if (!el || still.matches) return;
    el.classList.add("wait");
    new IntersectionObserver((seen, io) => {
      if (!seen.some((e) => e.isIntersecting)) return;
      io.disconnect();
      el.classList.replace("wait", "play");
    }, { threshold: 0.6 }).observe(el);
  };

  once(document.querySelector(".scan"));
  document.querySelectorAll(".bars").forEach((b) => once(b));
})();
