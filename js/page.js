/* Page chrome: BibTeX copy button, the section index and scroll reveal and the hero mosaic. */
(function () {
  "use strict";
  const COPIED_MS = 1600;
  const READ_LINE = 0.35;      // share of the viewport height; the section that crosses it is the current one
  const LIGHT_UNTIL = 0.3;     // share of the viewport height scrolled while the index still sits over the hero
  const REVEAL_DONE_MS = 700;  // after the transition the classes go, so nothing stays transformed

  const button = document.getElementById("bib-copy");
  const text = document.getElementById("bib-text");
  if (button && text) {
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(text.textContent);
        button.textContent = "Copied";
      } catch (error) {
        // Clipboard access can be refused; select the text so the reader can copy it.
        const range = document.createRange();
        range.selectNodeContents(text);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent = "Selected";
      }
      setTimeout(() => { button.textContent = "Copy"; }, COPIED_MS);
    });
  }


  // Hero mosaic: the clip of one day plays behind the title, and the clock under it follows the clip.
  // The page slides over the hero, so the title fades with the scroll and the clip rests once covered.
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const hero = document.getElementById("top");
  const video = document.getElementById("hero-video");
  const info = (window.CP || {}).mosaic;
  let lift = 0;
  const playHero = () => {
    if (!video || calm) return;
    if (lift < 1) video.play().catch(() => {}); else video.pause();
  };
  const liftHero = () => {
    if (!hero) return;
    lift = Math.min(1, window.scrollY / hero.offsetHeight);
    hero.style.setProperty("--lift", lift.toFixed(3));
    playHero();
  };
  if (video && info && document.getElementById("hero-time")) {  // only when the page shows the clock line
    const day = new Date(info.date + "T00:00:00Z");
    const dateText = new Intl.DateTimeFormat("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric", timeZone: "UTC" })
      .format(day).replace(",", "");
    document.getElementById("hero-date").textContent = dateText;
    document.getElementById("hero-count").textContent = info.cameras;
    const clock = document.getElementById("hero-time");
    const two = (n) => String(n).padStart(2, "0");
    const tick = () => {
      const step = (info.start_step + Math.floor((video.currentTime / info.seconds) * info.steps)) % info.steps;
      const minutes = step * info.step_minutes;
      clock.textContent = two(Math.floor(minutes / 60)) + ":" + two(minutes % 60);
    };
    video.addEventListener("timeupdate", tick);
    if (calm) clock.textContent = two(Math.floor((info.poster_step * info.step_minutes) / 60)) + ":" + two((info.poster_step * info.step_minutes) % 60);
  }
  window.addEventListener("scroll", liftHero, { passive: true });
  liftHero();

  // Formulas: every element of class "tex" holds TeX source. Without KaTeX the source stays as it is.
  if (window.katex) {
    document.querySelectorAll(".tex").forEach((node) => {
      const source = node.textContent;
      try {
        window.katex.render(source, node, { displayMode: node.classList.contains("block"), throwOnError: true });
      } catch (error) {
        console.error("KaTeX could not render: " + source, error);  // the TeX source stays readable in the page
      }
    });
  }

  // How it works: one step panel at a time. Arrow keys move between the step buttons.
  const steps = document.getElementById("steps");
  if (steps) {
    const tabs = Array.from(steps.querySelectorAll(".steptab"));
    const showStep = (chosen) => {
      tabs.forEach((tab) => {
        const on = tab === chosen;
        tab.setAttribute("aria-selected", String(on));
        tab.tabIndex = on ? 0 : -1;
        document.getElementById(tab.getAttribute("aria-controls")).hidden = !on;
      });
    };
    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => showStep(tab));
      tab.addEventListener("keydown", (event) => {
        const move = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
        if (!move) return;
        event.preventDefault();
        const next = tabs[(i + move + tabs.length) % tabs.length];
        showStep(next);
        next.focus();
      });
    });
    showStep(tabs[0]);
  }

  // Section index: mark the section in view. A finger's first tap opens the names; the next one follows the link.
  const index = document.getElementById("index");
  if (index) {
    const links = Array.from(index.querySelectorAll("a"));
    const targets = links.map((a) => document.getElementById(a.getAttribute("href").slice(1)));
    let pending = false;
    const mark = () => {
      pending = false;
      const line = window.innerHeight * READ_LINE;
      index.classList.toggle("light", !!hero && window.scrollY < window.innerHeight * LIGHT_UNTIL);
      const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
      let current = 0;
      targets.forEach((t, i) => { if (t && t.getBoundingClientRect().top <= line) current = i; });
      if (atEnd) current = links.length - 1;
      links.forEach((a, i) => {
        if (i === current) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
      });
    };
    const request = () => { if (!pending) { pending = true; requestAnimationFrame(mark); } };
    window.addEventListener("scroll", request, { passive: true });
    window.addEventListener("resize", request);
    mark();

    let touch = false;
    index.addEventListener("pointerdown", (event) => { touch = event.pointerType === "touch"; });
    index.addEventListener("click", (event) => {
      if (touch && !index.classList.contains("open")) { event.preventDefault(); index.classList.add("open"); return; }
      index.classList.remove("open");
      if (event.target.closest("a")) document.activeElement.blur();
    });
    document.addEventListener("click", (event) => {
      if (!index.contains(event.target)) index.classList.remove("open");
    });
  }

  // Scroll reveal: each block of a section rises in once. Blocks already above the view show at once.
  if (!calm && "IntersectionObserver" in window) {
    const blocks = document.querySelectorAll("main > section.wrap > *, main > section.band > .wrap > *");
    const show = (el) => {
      el.classList.add("in");
      setTimeout(() => el.classList.remove("reveal", "in"), REVEAL_DONE_MS);
    };
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting && entry.boundingClientRect.top > 0) return;
        observer.unobserve(entry.target);
        show(entry.target);
      });
    }, { rootMargin: "0px 0px -8% 0px" });
    blocks.forEach((el) => {
      if (el.getBoundingClientRect().top < window.innerHeight) return;  // the first screen stays as it is
      el.classList.add("reveal");
      observer.observe(el);
    });
  }
})();
