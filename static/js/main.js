// main.js — theme toggle, form-submit loading spinner, toast helper

(function () {
  const root = document.documentElement;
  const toggleBtn = document.getElementById("themeToggle");
  const savedTheme = window.__initialTheme || "light";
  root.setAttribute("data-bs-theme", savedTheme);
  updateToggleIcon(savedTheme);

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const current = root.getAttribute("data-bs-theme");
      const next = current === "dark" ? "light" : "dark";
      root.setAttribute("data-bs-theme", next);
      updateToggleIcon(next);
      try {
        document.cookie = `churn_theme=${next};path=/;max-age=31536000`;
      } catch (e) { /* ignore */ }
    });
  }

  function updateToggleIcon(theme) {
    if (!toggleBtn) return;
    toggleBtn.innerHTML =
      theme === "dark"
        ? '<i class="fa-solid fa-sun"></i>'
        : '<i class="fa-solid fa-moon"></i>';
  }

  // Ensure a spinner overlay exists
  if (!document.getElementById("globalSpinner")) {
    const overlay = document.createElement("div");
    overlay.id = "globalSpinner";
    overlay.className = "spinner-overlay";
    overlay.innerHTML =
      '<div class="spinner-border text-light" style="width:3.5rem;height:3.5rem;" role="status"><span class="visually-hidden">Loading...</span></div>';
    document.body.appendChild(overlay);
  }

  // Show spinner on any form submit that opts in via data-loading
  document.querySelectorAll("form[data-loading]").forEach((form) => {
    form.addEventListener("submit", () => {
      document.getElementById("globalSpinner").classList.add("active");
    });
  });

  window.showToast = function (message, type = "success") {
    const container = document.getElementById("toastContainer");
    if (!container) return;
    const toastEl = document.createElement("div");
    toastEl.className = `toast align-items-center text-bg-${type} border-0`;
    toastEl.setAttribute("role", "alert");
    toastEl.innerHTML = `
      <div class="d-flex">
        <div class="toast-body">${message}</div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
      </div>`;
    container.appendChild(toastEl);
    const toast = new bootstrap.Toast(toastEl, { delay: 4000 });
    toast.show();
    toastEl.addEventListener("hidden.bs.toast", () => toastEl.remove());
  };
})();
