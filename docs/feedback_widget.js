(function () {
  "use strict";

  if (window.__agFeedbackWidgetLoaded) return;
  window.__agFeedbackWidgetLoaded = true;

  var scriptEl =
    document.currentScript ||
    document.querySelector('script[src*="feedback_widget.js"]');
  var repo =
    (scriptEl && scriptEl.getAttribute("data-repo")) ||
    "gheorgheorghe/zub1cg-dsp-lab";

  var STYLE_ID = "ag-feedback-widget-styles";
  if (!document.getElementById(STYLE_ID)) {
    var style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = [
      ".ag-fb-dock {",
      "  position: fixed;",
      "  right: 18px;",
      "  bottom: 18px;",
      "  z-index: 99990;",
      "  display: inline-flex;",
      "  align-items: center;",
      "  gap: 6px;",
      "  padding: 5px;",
      "  border-radius: 999px;",
      "  background: rgba(255, 255, 255, 0.94);",
      "  border: 1px solid rgba(22, 27, 34, 0.14);",
      "  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);",
      "  backdrop-filter: blur(10px);",
      "  -webkit-backdrop-filter: blur(10px);",
      "  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;",
      "}",
      ".ag-fb-btn {",
      "  appearance: none;",
      "  border: 0;",
      "  border-radius: 999px;",
      "  padding: 7px 13px;",
      "  font-size: 13px;",
      "  font-weight: 600;",
      "  line-height: 1.2;",
      "  cursor: pointer;",
      "  display: inline-flex;",
      "  align-items: center;",
      "  gap: 6px;",
      "  transition: transform 0.12s ease, background 0.15s ease, color 0.15s ease;",
      "}",
      ".ag-fb-btn:hover { transform: translateY(-1px); }",
      ".ag-fb-btn:active { transform: translateY(0); }",
      ".ag-fb-btn-q {",
      "  background: #1E4D8C;",
      "  color: #FFFFFF;",
      "}",
      ".ag-fb-btn-q:hover { background: #163B6E; }",
      ".ag-fb-btn-s {",
      "  background: #157F5B;",
      "  color: #FFFFFF;",
      "}",
      ".ag-fb-btn-s:hover { background: #0F6447; }",
      ".ag-fb-backdrop {",
      "  position: fixed;",
      "  inset: 0;",
      "  z-index: 99995;",
      "  background: rgba(15, 23, 42, 0.45);",
      "  backdrop-filter: blur(3px);",
      "  display: none;",
      "  align-items: flex-end;",
      "  justify-content: flex-end;",
      "  padding: 20px;",
      "  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;",
      "}",
      ".ag-fb-backdrop.open { display: flex; }",
      ".ag-fb-modal {",
      "  width: 100%;",
      "  max-width: 430px;",
      "  background: #FFFFFF;",
      "  color: #161B22;",
      "  border: 1px solid #E2E8F0;",
      "  border-radius: 14px;",
      "  box-shadow: 0 20px 50px rgba(15, 23, 42, 0.25);",
      "  overflow: hidden;",
      "  animation: agFbSlideUp 0.16s ease-out;",
      "}",
      "@keyframes agFbSlideUp {",
      "  from { opacity: 0; transform: translateY(12px); }",
      "  to { opacity: 1; transform: translateY(0); }",
      "}",
      ".ag-fb-header {",
      "  display: flex;",
      "  align-items: center;",
      "  justify-content: space-between;",
      "  padding: 12px 16px;",
      "  border-bottom: 1px solid #E8E5DD;",
      "  background: #F8FAFC;",
      "}",
      ".ag-fb-tabs {",
      "  display: inline-flex;",
      "  gap: 6px;",
      "  background: #EDF2F7;",
      "  padding: 3px;",
      "  border-radius: 9px;",
      "}",
      ".ag-fb-tab {",
      "  appearance: none;",
      "  border: 0;",
      "  background: transparent;",
      "  color: #4A5568;",
      "  font-size: 13px;",
      "  font-weight: 600;",
      "  padding: 6px 12px;",
      "  border-radius: 7px;",
      "  cursor: pointer;",
      "  transition: background 0.15s ease, color 0.15s ease;",
      "}",
      ".ag-fb-tab.active-q { background: #1E4D8C; color: #FFFFFF; }",
      ".ag-fb-tab.active-s { background: #157F5B; color: #FFFFFF; }",
      ".ag-fb-close {",
      "  appearance: none;",
      "  border: 0;",
      "  background: transparent;",
      "  color: #64748B;",
      "  font-size: 20px;",
      "  line-height: 1;",
      "  width: 28px;",
      "  height: 28px;",
      "  border-radius: 6px;",
      "  cursor: pointer;",
      "}",
      ".ag-fb-close:hover { background: #E2E8F0; color: #0F172A; }",
      ".ag-fb-body {",
      "  padding: 16px;",
      "  display: flex;",
      "  flex-direction: column;",
      "  gap: 12px;",
      "}",
      ".ag-fb-context {",
      "  font-size: 12px;",
      "  color: #5C6778;",
      "  background: #F1F5F9;",
      "  padding: 7px 10px;",
      "  border-radius: 8px;",
      "  white-space: nowrap;",
      "  overflow: hidden;",
      "  text-overflow: ellipsis;",
      "}",
      ".ag-fb-field { display: flex; flex-direction: column; gap: 5px; }",
      ".ag-fb-label { font-size: 12.5px; font-weight: 600; color: #334155; }",
      ".ag-fb-input, .ag-fb-textarea {",
      "  width: 100%;",
      "  box-sizing: border-box;",
      "  border: 1px solid #CBD5E1;",
      "  border-radius: 8px;",
      "  padding: 9px 11px;",
      "  font-size: 13.5px;",
      "  font-family: inherit;",
      "  color: #0F172A;",
      "  background: #FFFFFF;",
      "  outline: none;",
      "  transition: border-color 0.15s ease, box-shadow 0.15s ease;",
      "}",
      ".ag-fb-input:focus, .ag-fb-textarea:focus {",
      "  border-color: #1E4D8C;",
      "  box-shadow: 0 0 0 3px rgba(30, 77, 140, 0.14);",
      "}",
      ".ag-fb-textarea { min-height: 96px; resize: vertical; }",
      ".ag-fb-submit {",
      "  appearance: none;",
      "  border: 0;",
      "  border-radius: 9px;",
      "  padding: 10px 14px;",
      "  font-size: 13.5px;",
      "  font-weight: 600;",
      "  color: #FFFFFF;",
      "  cursor: pointer;",
      "  transition: opacity 0.15s ease, transform 0.1s ease;",
      "}",
      ".ag-fb-submit.mode-q { background: #1E4D8C; }",
      ".ag-fb-submit.mode-s { background: #157F5B; }",
      ".ag-fb-submit:hover { opacity: 0.93; }",
      ".ag-fb-footer {",
      "  display: flex;",
      "  align-items: center;",
      "  justify-content: space-between;",
      "  font-size: 11.5px;",
      "  color: #64748B;",
      "  padding-top: 2px;",
      "}",
      ".ag-fb-footer a { color: #1E4D8C; text-decoration: none; font-weight: 500; }",
      ".ag-fb-footer a:hover { text-decoration: underline; }",
      "@media (max-width: 520px) {",
      "  .ag-fb-dock { right: 10px; bottom: 10px; }",
      "  .ag-fb-btn { padding: 6px 10px; font-size: 12px; }",
      "  .ag-fb-backdrop { padding: 10px; align-items: center; justify-content: center; }",
      "}",
      "@media print {",
      "  .ag-fb-dock, .ag-fb-backdrop { display: none !important; }",
      "}"
    ].join("\n");
    document.head.appendChild(style);
  }

  function init() {
    if (document.getElementById("ag-fb-dock")) return;

    var mode = "question";

    var dock = document.createElement("div");
    dock.id = "ag-fb-dock";
    dock.className = "ag-fb-dock";
    dock.setAttribute("role", "region");
    dock.setAttribute("aria-label", "Questions and Suggestions");
    dock.innerHTML =
      '<button type="button" class="ag-fb-btn ag-fb-btn-q" id="ag-fb-open-q" title="Ask a question about this page">? Question</button>' +
      '<button type="button" class="ag-fb-btn ag-fb-btn-s" id="ag-fb-open-s" title="Share a suggestion or improvement">+ Suggestion</button>';

    var backdrop = document.createElement("div");
    backdrop.id = "ag-fb-backdrop";
    backdrop.className = "ag-fb-backdrop";
    backdrop.setAttribute("role", "dialog");
    backdrop.setAttribute("aria-modal", "true");
    backdrop.setAttribute("aria-labelledby", "ag-fb-tab-q");
    backdrop.innerHTML =
      '<div class="ag-fb-modal">' +
      '  <div class="ag-fb-header">' +
      '    <div class="ag-fb-tabs" role="tablist">' +
      '      <button type="button" role="tab" class="ag-fb-tab active-q" id="ag-fb-tab-q">Ask a Question</button>' +
      '      <button type="button" role="tab" class="ag-fb-tab" id="ag-fb-tab-s">Make a Suggestion</button>' +
      '    </div>' +
      '    <button type="button" class="ag-fb-close" id="ag-fb-close" aria-label="Close">&times;</button>' +
      '  </div>' +
      '  <form class="ag-fb-body" id="ag-fb-form">' +
      '    <div class="ag-fb-context" id="ag-fb-context"></div>' +
      '    <div class="ag-fb-field">' +
      '      <label class="ag-fb-label" for="ag-fb-title" id="ag-fb-title-label">Question summary</label>' +
      '      <input class="ag-fb-input" id="ag-fb-title" type="text" required maxlength="140" placeholder="e.g., How was the noise floor calibrated?" />' +
      '    </div>' +
      '    <div class="ag-fb-field">' +
      '      <label class="ag-fb-label" for="ag-fb-details" id="ag-fb-details-label">Details</label>' +
      '      <textarea class="ag-fb-textarea" id="ag-fb-details" required placeholder="Add context, section name, or figure number..."></textarea>' +
      '    </div>' +
      '    <div class="ag-fb-field">' +
      '      <label class="ag-fb-label" for="ag-fb-contact">Your name or contact (optional)</label>' +
      '      <input class="ag-fb-input" id="ag-fb-contact" type="text" maxlength="100" placeholder="Name, GitHub handle, or email" />' +
      '    </div>' +
      '    <button type="submit" class="ag-fb-submit mode-q" id="ag-fb-submit">Open Pre-filled Question on GitHub &rarr;</button>' +
      '    <div class="ag-fb-footer">' +
      '      <span>Opens a pre-filled GitHub Issue</span>' +
      '      <a href="https://github.com/' + repo + '/issues" target="_blank" rel="noopener noreferrer">View existing &rarr;</a>' +
      '    </div>' +
      '  </form>' +
      '</div>';

    document.body.appendChild(dock);
    document.body.appendChild(backdrop);

    var tabQ = document.getElementById("ag-fb-tab-q");
    var tabS = document.getElementById("ag-fb-tab-s");
    var ctxEl = document.getElementById("ag-fb-context");
    var titleLabel = document.getElementById("ag-fb-title-label");
    var titleInput = document.getElementById("ag-fb-title");
    var detailsLabel = document.getElementById("ag-fb-details-label");
    var detailsInput = document.getElementById("ag-fb-details");
    var contactInput = document.getElementById("ag-fb-contact");
    var submitBtn = document.getElementById("ag-fb-submit");
    var form = document.getElementById("ag-fb-form");

    function updateContext() {
      var pageTitle = (document.title || "Current Page").trim();
      ctxEl.textContent = "Page: " + pageTitle;
      ctxEl.title = window.location.href;
    }

    function setMode(nextMode) {
      mode = nextMode === "suggestion" ? "suggestion" : "question";
      var isQ = mode === "question";
      tabQ.className = "ag-fb-tab" + (isQ ? " active-q" : "");
      tabS.className = "ag-fb-tab" + (!isQ ? " active-s" : "");
      titleLabel.textContent = isQ ? "Question summary" : "Suggestion summary";
      titleInput.placeholder = isQ
        ? "e.g., How was the noise floor calibrated?"
        : "e.g., Add a comparison with X or clarify section Y";
      detailsLabel.textContent = isQ ? "Your question" : "Your suggestion";
      detailsInput.placeholder = isQ
        ? "Add context, section name, or figure number..."
        : "Describe what would make this study or demo better...";
      submitBtn.className = "ag-fb-submit " + (isQ ? "mode-q" : "mode-s");
      submitBtn.innerHTML = isQ
        ? "Open Pre-filled Question on GitHub &rarr;"
        : "Open Pre-filled Suggestion on GitHub &rarr;";
    }

    function openModal(initialMode) {
      updateContext();
      setMode(initialMode);
      backdrop.classList.add("open");
      setTimeout(function () {
        titleInput.focus();
      }, 30);
    }

    function closeModal() {
      backdrop.classList.remove("open");
    }

    document.getElementById("ag-fb-open-q").addEventListener("click", function () {
      openModal("question");
    });
    document.getElementById("ag-fb-open-s").addEventListener("click", function () {
      openModal("suggestion");
    });
    tabQ.addEventListener("click", function () {
      setMode("question");
    });
    tabS.addEventListener("click", function () {
      setMode("suggestion");
    });
    document.getElementById("ag-fb-close").addEventListener("click", closeModal);
    backdrop.addEventListener("click", function (e) {
      if (e.target === backdrop) closeModal();
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && backdrop.classList.contains("open")) {
        closeModal();
      }
    });

    form.addEventListener("submit", function (e) {
      e.preventDefault();
      var summary = titleInput.value.trim();
      var details = detailsInput.value.trim();
      var contact = contactInput.value.trim();
      if (!summary || !details) return;

      var isQ = mode === "question";
      var prefix = isQ ? "[Question] " : "[Suggestion] ";
      var issueTitle = prefix + summary;
      var pageTitle = (document.title || "Untitled").trim();
      var pageUrl = window.location.href;

      var bodyLines = [
        isQ ? "### Question" : "### Suggestion",
        details,
        "",
        "---",
        "**Page:** " + pageTitle,
        "**URL:** " + pageUrl
      ];
      if (contact) {
        bodyLines.push("**From:** " + contact);
      }

      var issueUrl =
        "https://github.com/" +
        repo +
        "/issues/new?labels=" +
        encodeURIComponent(mode) +
        "&title=" +
        encodeURIComponent(issueTitle) +
        "&body=" +
        encodeURIComponent(bodyLines.join("\n"));

      window.open(issueUrl, "_blank", "noopener,noreferrer");
      form.reset();
      closeModal();
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
