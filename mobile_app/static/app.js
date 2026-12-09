/* ReceiptLens Customer Mobile PWA Logic */
(() => {
  "use strict";

  const STORAGE_KEY = "receiptlens_wallet_v1";
  const MAX_HISTORY_ITEMS = 30;
  const UNCATEGORIZED = "Uncategorized";

  const state = {
    activeTab: "scan",
    selectedFile: null,
    selectedSample: null,
    previewUrl: null,
    scanning: false,
    asking: false,
    currentScan: null,
    photoMode: "highlighted",
    splitPeople: 2,
    tipPercent: 0,
    chatHistory: [],
    starterQuestions: [
      "What was the most expensive item?",
      "How much was the tax?",
      "Does the bill math add up?",
    ],
    wallet: [],
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  const el = {
    cameraInput: $("cameraInput"),
    galleryInput: $("galleryInput"),
    btnNewScanTop: $("btnNewScanTop"),
    viewfinder: $("viewfinder"),
    viewfinderEmpty: $("viewfinderEmpty"),
    previewImage: $("previewImage"),
    scanOverlay: $("scanOverlay"),
    scanError: $("scanError"),
    scanStatusText: $("scanStatusText"),
    captureActions: $("captureActions"),
    scanCtaRow: $("scanCtaRow"),
    btnTakePhoto: $("btnTakePhoto"),
    btnChoosePhoto: $("btnChoosePhoto"),
    btnRetake: $("btnRetake"),
    btnScanNow: $("btnScanNow"),
    samplesStrip: $("samplesStrip"),
    examplesBlock: $("examplesBlock"),

    receiptEmpty: $("receiptEmpty"),
    receiptContent: $("receiptContent"),
    btnGoToScan: $("btnGoToScan"),
    resMerchant: $("resMerchant"),
    resMeta: $("resMeta"),
    resLang: $("resLang"),
    resTotal: $("resTotal"),
    verifyBanner: $("verifyBanner"),
    verifyHead: $("verifyHead"),
    verifyDesc: $("verifyDesc"),
    verifyDetails: $("verifyDetails"),
    verifyCheckList: $("verifyCheckList"),
    btnViewHighlighted: $("btnViewHighlighted"),
    btnViewOriginal: $("btnViewOriginal"),
    btnOpenLightbox: $("btnOpenLightbox"),
    resPhoto: $("resPhoto"),
    resLegend: $("resLegend"),
    resItemCount: $("resItemCount"),
    resItemsList: $("resItemsList"),
    resBreakdown: $("resBreakdown"),
    splitCard: $("splitCard"),
    splitHeading: $("splitHeading"),
    btnJumpSplit: $("btnJumpSplit"),
    btnSplitMinus: $("btnSplitMinus"),
    btnSplitPlus: $("btnSplitPlus"),
    splitPeopleVal: $("splitPeopleVal"),
    tipChips: $("tipChips"),
    splitOutputLabel: $("splitOutputLabel"),
    splitPerPerson: $("splitPerPerson"),
    btnShareReceipt: $("btnShareReceipt"),
    btnExportCsv: $("btnExportCsv"),
    btnJumpAsk: $("btnJumpAsk"),

    askEmpty: $("askEmpty"),
    askActive: $("askActive"),
    btnAskGoScan: $("btnAskGoScan"),
    askThumb: $("askThumb"),
    askMerchant: $("askMerchant"),
    askSub: $("askSub"),
    starterChips: $("starterChips"),
    chatThread: $("chatThread"),
    chatComposer: $("chatComposer"),
    chatInput: $("chatInput"),
    btnSendChat: $("btnSendChat"),

    walletTotals: $("walletTotals"),
    walletCount: $("walletCount"),
    walletSearch: $("walletSearch"),
    historyList: $("historyList"),
    walletEmpty: $("walletEmpty"),
    walletBadge: $("walletBadge"),

    lightboxDialog: $("lightboxDialog"),
    lbViewHighlighted: $("lbViewHighlighted"),
    lbViewOriginal: $("lbViewOriginal"),
    btnCloseLightbox: $("btnCloseLightbox"),
    lightboxImg: $("lightboxImg"),
    toast: $("toast"),
  };

  const screens = {
    scan: $("screenScan"),
    receipt: $("screenReceipt"),
    ask: $("screenAsk"),
    wallet: $("screenWallet"),
  };

  const tabButtons = Array.from(document.querySelectorAll(".tab-btn"));

  // -------------------- Utilities --------------------

  let toastTimer = null;
  function showToast(message) {
    el.toast.textContent = message;
    el.toast.classList.add("is-visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.remove("is-visible"), 2600);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatMoney(amount, currency) {
    if (amount === null || amount === undefined || Number.isNaN(Number(amount))) {
      return "—";
    }
    const n = Number(amount);
    const cur = (currency || "").toUpperCase();
    const digits = currencyDigits(cur);
    const zeroDec = digits === 0;
    try {
      if (cur === "VND") {
        return `${Math.round(n).toLocaleString("vi-VN")}đ`;
      }
      if (cur === "IDR") {
        return `Rp ${Math.round(n).toLocaleString("id-ID")}`;
      }
      if (cur && cur.length === 3) {
        return new Intl.NumberFormat(undefined, {
          style: "currency",
          currency: cur,
          maximumFractionDigits: digits,
        }).format(n);
      }
    } catch {
      // Fall through to plain numeric formatting
    }
    return zeroDec
      ? Math.round(n).toLocaleString()
      : n.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function currencyDigits(currency) {
    const code = (currency || "").toUpperCase();
    if (["VND", "IDR", "JPY", "KRW", "KHR", "LAK"].includes(code)) return 0;
    try {
      return new Intl.NumberFormat(undefined, { style: "currency", currency: code })
        .resolvedOptions().maximumFractionDigits;
    } catch {
      return 2;
    }
  }

  function calculateSplit(total, currency, people, tipPercent) {
    const scale = 10 ** currencyDigits(currency);
    const totalUnits = Math.round(total * scale * (1 + tipPercent / 100));
    const unitsPerPerson = Math.floor(totalUnits / people);
    return {
      low: unitsPerPerson / scale,
      high: (unitsPerPerson + 1) / scale,
      extraPeople: totalUnits - unitsPerPerson * people,
    };
  }

  function getNumericTotal(scan) {
    if (!scan) return null;
    if (scan.verification && typeof scan.verification.extracted_total === "number") {
      return scan.verification.extracted_total;
    }
    const items = scan.extraction?.items || [];
    const sum = items.reduce((acc, it) => acc + (typeof it.total_price === "number" ? it.total_price : 0), 0);
    return sum > 0 ? sum : null;
  }

  // -------------------- Navigation --------------------

  function switchTab(tab, { updateUrl = true } = {}) {
    if (!Object.hasOwn(screens, tab)) tab = "scan";
    const hash = tab === "scan" ? "" : `#${tab}`;
    if (updateUrl && location.hash !== hash) history.pushState(null, "", hash || location.pathname + location.search);
    state.activeTab = tab;
    Object.entries(screens).forEach(([key, node]) => {
      node.classList.toggle("is-active", key === tab);
    });
    tabButtons.forEach((btn) => {
      const active = btn.dataset.tab === tab;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-current", active ? "page" : "false");
    });

    el.btnNewScanTop.hidden = tab === "scan";
    el.chatComposer.hidden = !(tab === "ask" && state.currentScan);
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  // -------------------- Wallet Persistence --------------------

  function loadWallet() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      state.wallet = raw ? JSON.parse(raw) : [];
      if (!Array.isArray(state.wallet)) state.wallet = [];
    } catch {
      state.wallet = [];
    }
    renderWallet();
  }

  function saveWallet() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.wallet.slice(0, MAX_HISTORY_ITEMS)));
    } catch {
      // Storage quota full: trim oldest entries and retry
      state.wallet = state.wallet.slice(0, 10);
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(state.wallet));
      } catch {
        // Ignore storage error in private mode
      }
    }
    renderWallet();
  }

  function addScanToWallet(scan) {
    const ext = scan.extraction;
    if (!ext) return;
    const entry = {
      id: scan.scan_id,
      savedAt: new Date().toISOString(),
      merchant: ext.merchant?.value || "Receipt",
      date: ext.date?.value || new Date().toLocaleDateString(),
      totalDisplay: ext.total?.value || formatMoney(getNumericTotal(scan), ext.currency),
      totalNumeric: getNumericTotal(scan),
      currency: ext.currency || "",
      language: (ext.language || "en").toUpperCase(),
      itemCount: Array.isArray(ext.items) ? ext.items.length : 0,
      status: scan.verification?.status || "INSUFFICIENT_DATA",
      thumbnail: scan.thumbnail || scan.original_image,
      scan: {
        ...scan,
        // Keep compact photo data for offline reopen
        original_image: scan.original_image,
        grounded_image: scan.grounded_image,
      },
    };
    state.wallet = [entry, ...state.wallet.filter((item) => item.id !== entry.id)].slice(0, MAX_HISTORY_ITEMS);
    saveWallet();
  }

  function deleteWalletEntry(id) {
    if (!window.confirm("Remove this receipt from your wallet?")) return;
    state.wallet = state.wallet.filter((item) => item.id !== id);
    saveWallet();
    showToast("Receipt removed");
  }

  function renderWallet() {
    const count = state.wallet.length;
    el.walletBadge.textContent = String(count);
    el.walletBadge.hidden = count === 0;
    el.walletCount.textContent = `${count} ${count === 1 ? "saved receipt" : "saved receipts"}`;

    // Aggregate totals safely per currency (never sum VND + USD together)
    const totalsByCurrency = new Map();
    for (const item of state.wallet) {
      if (typeof item.totalNumeric === "number" && !Number.isNaN(item.totalNumeric)) {
        const key = item.currency ? item.currency.toUpperCase() : "OTHER";
        totalsByCurrency.set(key, (totalsByCurrency.get(key) || 0) + item.totalNumeric);
      }
    }

    if (totalsByCurrency.size === 0) {
      el.walletTotals.textContent = "—";
    } else {
      el.walletTotals.innerHTML = Array.from(totalsByCurrency.entries())
        .map(([cur, val]) => `<span>${escapeHtml(formatMoney(val, cur === "OTHER" ? "" : cur))}</span>`)
        .join("");
    }

    const query = (el.walletSearch.value || "").trim().toLowerCase();
    const filtered = state.wallet.filter((entry) => {
      if (!query) return true;
      const inMerchant = (entry.merchant || "").toLowerCase().includes(query);
      const inItems = (entry.scan?.extraction?.items || []).some((it) =>
        (it.name || "").toLowerCase().includes(query)
      );
      return inMerchant || inItems;
    });

    el.walletEmpty.hidden = filtered.length > 0;
    el.historyList.innerHTML = "";

    for (const entry of filtered) {
      const statusClass =
        entry.status === "MATCH" ? "is-match" : entry.status === "MISMATCH" ? "is-mismatch" : "is-partial";
      const statusText =
        entry.status === "MATCH" ? "Verified" : entry.status === "MISMATCH" ? "Check bill" : "Partial";

      const card = document.createElement("div");
      card.className = "history-card";
      card.innerHTML = `
        <img class="history-thumb" src="${escapeHtml(entry.thumbnail || "")}" alt="${escapeHtml(entry.merchant)}" data-open="${escapeHtml(entry.id)}">
        <div class="history-body" data-open="${escapeHtml(entry.id)}" role="button" tabindex="0">
          <p class="history-merchant">${escapeHtml(entry.merchant)}</p>
          <p class="history-sub">${escapeHtml(entry.date)}, ${entry.itemCount} ${entry.itemCount === 1 ? "item" : "items"}</p>
          <span class="status-tag ${statusClass}">${statusText}</span>
        </div>
        <div class="history-right">
          <span class="history-total tabular">${escapeHtml(entry.totalDisplay || "—")}</span>
          <button type="button" class="icon-btn-subtle" data-delete="${escapeHtml(entry.id)}" aria-label="Delete ${escapeHtml(entry.merchant)} receipt">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <polyline points="3 6 5 6 21 6"></polyline>
              <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path>
              <path d="M10 11v6M14 11v6"></path>
            </svg>
          </button>
        </div>
      `;

      const openHandler = () => {
        if (entry.scan) {
          openScanResult(entry.scan, { save: false });
          switchTab("receipt");
        }
      };
      card.querySelectorAll("[data-open]").forEach((node) => {
        node.addEventListener("click", openHandler);
        node.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            openHandler();
          }
        });
      });
      card.querySelector("[data-delete]").addEventListener("click", () => deleteWalletEntry(entry.id));
      el.historyList.appendChild(card);
    }
  }

  // -------------------- Scan & Camera Flow --------------------

  function showScanError(message = "") {
    el.scanError.textContent = message;
    el.scanError.hidden = !message;
  }

  function setSelectedPreview({ file = null, sample = null, previewUrl = null }) {
    showScanError();
    if (state.previewUrl && state.previewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(state.previewUrl);
    }
    state.selectedFile = file;
    state.selectedSample = sample;
    state.previewUrl = previewUrl;

    const hasPhoto = Boolean(previewUrl);
    el.viewfinder.classList.toggle("has-photo", hasPhoto);
    el.viewfinderEmpty.hidden = hasPhoto;
    el.previewImage.hidden = !hasPhoto;
    if (hasPhoto) {
      el.previewImage.src = previewUrl;
    } else {
      el.previewImage.removeAttribute("src");
    }

    el.captureActions.hidden = hasPhoto;
    el.scanCtaRow.hidden = !hasPhoto;

    // Highlight active example tile if applicable
    el.samplesStrip.querySelectorAll(".sample-tile").forEach((tile) => {
      const selected = tile.dataset.filename === sample;
      tile.classList.toggle("is-selected", selected);
      tile.setAttribute("aria-pressed", String(selected));
    });
  }

  function handleFileChosen(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    const blobUrl = URL.createObjectURL(file);
    setSelectedPreview({ file, sample: null, previewUrl: blobUrl });
    event.target.value = "";
  }

  async function prepareReceiptUpload(file) {
    if (file.size <= 3_900_000) return file;

    const url = URL.createObjectURL(file);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      const scale = Math.min(1, 2200 / Math.max(image.naturalWidth, image.naturalHeight));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
      canvas.getContext("2d", { alpha: false }).drawImage(image, 0, 0, canvas.width, canvas.height);
      const jpeg = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
      if (jpeg && jpeg.size <= 3_900_000) {
        return new File([jpeg], file.name.replace(/\.[^.]+$/, "") + ".jpg", { type: "image/jpeg" });
      }
    } catch {
      return null;
    } finally {
      URL.revokeObjectURL(url);
    }
    return null;
  }

  async function runScan() {
    if (state.scanning || (!state.selectedFile && !state.selectedSample)) return;

    showScanError();
    state.scanning = true;
    el.viewfinder.setAttribute("aria-busy", "true");
    el.scanOverlay.hidden = false;
    el.btnScanNow.disabled = true;
    el.btnRetake.disabled = true;
    el.scanStatusText.textContent = "Reading your receipt…";
    const upload = state.selectedFile;
    const sample = state.selectedSample;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 240_000);

    try {
      const formData = new FormData();
      if (upload) {
        const image = await prepareReceiptUpload(upload);
        if (!image) {
          showScanError("Choose a smaller JPG, PNG, or WEBP photo, then scan again.");
          return;
        }
        formData.append("image", image, image.name || "receipt.jpg");
      } else if (sample) {
        formData.append("sample_name", sample);
      }

      const resp = await fetch("/api/scan", {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });
      const data = await resp.json().catch(() => null);
      if (!resp.ok || !data?.ok) {
        const message = resp.status === 413
          ? "That photo is too large. Choose a smaller photo and try again."
          : "Could not finish the scan. Try again in a moment.";
        showScanError(data?.error || message);
        return;
      }

      openScanResult(data, { save: true });
      if (state.activeTab === "scan") {
        switchTab("receipt");
        el.resMerchant.focus({ preventScroll: true });
      } else {
        showToast("Receipt scanned");
      }
    } catch (error) {
      showScanError(error.name === "AbortError"
        ? "The scan took too long. Try again with this photo."
        : "Could not connect. Check your internet connection and try again.");
    } finally {
      clearTimeout(timeout);
      state.scanning = false;
      el.viewfinder.removeAttribute("aria-busy");
      el.scanOverlay.hidden = true;
      el.btnScanNow.disabled = false;
      el.btnRetake.disabled = false;
    }
  }

  // -------------------- Render Receipt Detail --------------------

  function openScanResult(scan, { save = false } = {}) {
    state.currentScan = scan;
    state.photoMode = scan.grounded_image ? "highlighted" : "original";
    state.splitPeople = 2;
    state.tipPercent = 0;
    state.chatHistory = [];

    if (save) {
      addScanToWallet(scan);
    }

    renderReceiptDetail();
    renderAskScreen();
  }

  function updatePhotoToggleUI() {
    const scan = state.currentScan;
    if (!scan) return;
    const isHighlighted = state.photoMode === "highlighted" && Boolean(scan.grounded_image);
    const activeSrc = isHighlighted ? scan.grounded_image : scan.original_image;

    el.resPhoto.src = activeSrc;
    el.lightboxImg.src = activeSrc;

    [
      [el.btnViewHighlighted, el.btnViewOriginal],
      [el.lbViewHighlighted, el.lbViewOriginal],
    ].forEach(([hiBtn, origBtn]) => {
      hiBtn.classList.toggle("is-active", isHighlighted);
      hiBtn.setAttribute("aria-selected", String(isHighlighted));
      origBtn.classList.toggle("is-active", !isHighlighted);
      origBtn.setAttribute("aria-selected", String(!isHighlighted));
    });
  }

  function renderSplitBill() {
    const scan = state.currentScan;
    const baseTotal = getNumericTotal(scan);
    el.splitPeopleVal.textContent = String(state.splitPeople);

    el.btnSplitMinus.disabled = state.splitPeople <= 1;
    el.btnSplitPlus.disabled = state.splitPeople >= 20;
    el.tipChips.querySelectorAll(".chip-btn").forEach((btn) => {
      const selected = Number(btn.dataset.tip) === state.tipPercent;
      btn.classList.toggle("is-active", selected);
      btn.setAttribute("aria-pressed", String(selected));
    });

    el.splitCard.hidden = baseTotal === null;
    el.btnJumpSplit.hidden = baseTotal === null;
    if (baseTotal === null) return;

    const currency = scan.extraction?.currency || "";
    const split = calculateSplit(baseTotal, currency, state.splitPeople, state.tipPercent);
    const { low, high, extraPeople } = split;
    el.splitOutputLabel.textContent = extraPeople
      ? "Rounded shares"
      : state.tipPercent > 0 ? "Each pays, including tip" : "Each person pays";
    el.splitPerPerson.textContent = extraPeople
      ? `${extraPeople} × ${formatMoney(high, currency)} + ${state.splitPeople - extraPeople} × ${formatMoney(low, currency)}`
      : formatMoney(low, currency);
  }

  function getItemCategoryLabel(item, labels) {
    return Object.hasOwn(labels, item.category) ? labels[item.category] : null;
  }

  function renderItemRows(items, currency) {
    return items.map((item) => {
      const qty = `${item.qty ?? 1}×`;
      const price = formatMoney(item.total_price ?? item.unit_price, currency);
      return `
        <li class="item-row">
          <span class="item-qty tabular">${escapeHtml(qty)}</span>
          <span class="item-name">${escapeHtml(item.name)}</span>
          <span class="item-price tabular">${escapeHtml(price)}</span>
        </li>
      `;
    }).join("");
  }

  function renderReceiptItems(scan) {
    const { items = [], currency } = scan.extraction;
    const labels = scan.item_categories || {};
    el.resItemCount.textContent = String(items.length);
    if (items.length === 0) {
      el.resItemsList.innerHTML = `<li class="empty-items">No itemized lines detected</li>`;
      return;
    }

    const groups = new Map(Object.keys(labels).map((category) => [category, []]));
    const uncategorized = [];
    for (const item of items) {
      (groups.get(item.category) ?? uncategorized).push(item);
    }
    if (uncategorized.length === items.length) {
      el.resItemsList.innerHTML = renderItemRows(items, currency);
      return;
    }

    groups.set(null, uncategorized);
    el.resItemsList.innerHTML = Array.from(groups).filter(([, rows]) => rows.length).map(([category, rows]) => {
      const label = category === null ? UNCATEGORIZED : labels[category];
      const subtotal = rows.every((item) => Number.isFinite(item.total_price))
        ? rows.reduce((sum, item) => sum + item.total_price, 0)
        : null;
      return `
        <li class="item-category">
          <div class="item-category-head">
            <h4>${escapeHtml(label)}</h4>
            ${subtotal === null ? "" : `<span class="item-category-amount tabular"><span class="sr-only">Subtotal </span>${escapeHtml(formatMoney(subtotal, currency))}</span>`}
          </div>
          <ul class="items-list">${renderItemRows(rows, currency)}</ul>
        </li>
      `;
    }).join("");
  }

  function renderReceiptDetail() {
    const scan = state.currentScan;
    const hasScan = Boolean(scan && scan.extraction);
    el.receiptEmpty.hidden = hasScan;
    el.receiptContent.hidden = !hasScan;
    if (!hasScan) return;

    const ext = scan.extraction;
    const ver = scan.verification;
    const cur = ext.currency || "";

    el.resMerchant.textContent = ext.merchant?.value || "Receipt";
    const metaParts = [];
    if (ext.date?.value) metaParts.push(ext.date.value);
    if (ext.payment_method) metaParts.push(ext.payment_method);
    el.resMeta.textContent = metaParts.join(", ") || "Scanned receipt";
    el.resLang.textContent = (ext.language || "en").toUpperCase();
    el.resTotal.textContent = ext.total?.value || formatMoney(getNumericTotal(scan), cur);

    // Verification Banner (plain customer language)
    el.verifyBanner.classList.remove("is-match", "is-mismatch", "is-partial");
    const status = ver?.status || "INSUFFICIENT_DATA";
    if (status === "MATCH") {
      el.verifyBanner.classList.add("is-match");
      el.verifyHead.innerHTML = `
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"></polyline></svg>
        <span>Bill verified</span>
      `;
      el.verifyDesc.textContent = "The amounts we read add up to the printed total.";
    } else if (status === "MISMATCH") {
      el.verifyBanner.classList.add("is-mismatch");
      el.verifyHead.innerHTML = `
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>
        <span>Check your bill</span>
      `;
      const diffTxt =
        typeof ver.delta === "number"
          ? `Difference of ${formatMoney(Math.abs(ver.delta), cur)} detected between the items and printed total.`
          : "The printed total does not match the sum of line items and tax.";
      el.verifyDesc.textContent = diffTxt;
    } else {
      el.verifyBanner.classList.add("is-partial");
      el.verifyHead.innerHTML = `
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg>
        <span>Partial bill details</span>
      `;
      el.verifyDesc.textContent = "Some amounts could not be read well enough to check the total.";
    }

    const checks = ver?.checks || [];
    el.verifyDetails.hidden = checks.length === 0;
    el.verifyDetails.open = status === "MISMATCH";
    el.verifyCheckList.innerHTML = checks
      .map(
        (c) =>
          `<li>${c.passed ? "OK" : "Mismatch"}: ${escapeHtml(c.name)} (${escapeHtml(c.formula)})</li>`
      )
      .join("");

    // Photo & Legend
    updatePhotoToggleUI();
    const legend = scan.legend || [];
    el.resLegend.innerHTML = legend
      .map(
        (item) =>
          `<span class="legend-chip"><span class="legend-swatch" style="background-color:${escapeHtml(item.color)}"></span>${escapeHtml(item.label)}</span>`
      )
      .join("");

    renderReceiptItems(scan);

    // Totals breakdown
    const rows = [];
    if (ext.subtotal?.value) rows.push({ label: "Subtotal", val: ext.subtotal.value });
    if (ext.discount?.value) rows.push({ label: "Discount", val: ext.discount.value });
    if (ext.tax?.value) rows.push({ label: "Tax / VAT", val: ext.tax.value });
    if (ext.total?.value) rows.push({ label: "Total", val: ext.total.value, grand: true });

    el.resBreakdown.innerHTML = rows
      .map(
        (r) => `
        <div class="breakdown-row ${r.grand ? "is-grand" : ""}">
          <span>${escapeHtml(r.label)}</span>
          <span class="tabular">${escapeHtml(r.val)}</span>
        </div>
      `
      )
      .join("");

    renderSplitBill();
  }

  // -------------------- Share & Export --------------------

  function buildShareText(scan) {
    const ext = scan.extraction;
    const total = getNumericTotal(scan);
    const hasSplit = total !== null && state.splitPeople > 1;
    const lines = [
      ext.merchant?.value || "Receipt",
      ext.date?.value ? `Date: ${ext.date.value}` : null,
      "",
      ...(ext.items || []).map(
        (it) => `- ${it.qty || 1}x ${it.name}: ${formatMoney(it.total_price ?? it.unit_price, ext.currency)}`
      ),
      "",
      ext.subtotal?.value ? `Subtotal: ${ext.subtotal.value}` : null,
      ext.tax?.value ? `Tax: ${ext.tax.value}` : null,
      ext.total?.value ? `Total: ${ext.total.value}` : null,
      hasSplit
        ? `Split among ${state.splitPeople}${state.tipPercent ? ` with ${state.tipPercent}% tip` : ""}: ${el.splitPerPerson.textContent}`
        : null,
    ].filter((l) => l !== null);
    return lines.join("\n");
  }

  async function shareCurrentReceipt() {
    if (!state.currentScan?.extraction) return;
    const text = buildShareText(state.currentScan);
    const title = state.currentScan.extraction.merchant?.value || "Receipt summary";

    if (navigator.share) {
      try {
        await navigator.share({ title, text });
        return;
      } catch (err) {
        if (err && err.name === "AbortError") return;
      }
    }

    try {
      await navigator.clipboard.writeText(text);
      showToast("Receipt summary copied");
    } catch {
      showToast("Unable to copy on this browser");
    }
  }

  function exportCurrentCsv() {
    const scan = state.currentScan;
    if (!scan?.extraction) return;
    const items = scan.extraction.items || [];
    const labels = scan.item_categories || {};
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const header = ["Item", "Qty", "Unit Price", "Total Price", "Category"].join(",");
    const body = items.map((item) => [
      esc(item.name), item.qty ?? "", item.unit_price ?? "", item.total_price ?? "",
      esc(getItemCategoryLabel(item, labels) ?? (scan.item_categories ? UNCATEGORIZED : "")),
    ].join(","));
    const csv = [header, ...body].join("\n");

    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug = (state.currentScan.extraction.merchant?.value || "receipt")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_|_$/g, "");
    a.href = url;
    a.download = `${slug || "receipt"}_items.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast("CSV downloaded");
  }

  // -------------------- Ask AI Flow --------------------

  function renderAskScreen() {
    const scan = state.currentScan;
    const hasScan = Boolean(scan && scan.extraction);
    el.askEmpty.hidden = hasScan;
    el.askActive.hidden = !hasScan;
    el.chatComposer.hidden = !(state.activeTab === "ask" && hasScan);
    if (!hasScan) return;

    const ext = scan.extraction;
    el.askThumb.src = scan.thumbnail || scan.original_image;
    el.askMerchant.textContent = ext.merchant?.value || "Receipt";
    el.askSub.textContent = `${ext.total?.value || "—"}, ${(ext.items || []).length} items`;

    el.starterChips.innerHTML = "";
    for (const q of state.starterQuestions) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "starter-chip";
      btn.textContent = q;
      btn.addEventListener("click", () => sendQuestion(q));
      el.starterChips.appendChild(btn);
    }

    renderChatMessages();
  }

  function renderChatMessages() {
    el.chatThread.innerHTML = "";
    if (state.chatHistory.length === 0 && !state.asking) {
      const hint = document.createElement("div");
      hint.className = "bubble bubble-ai";
      hint.textContent = "Ask about item prices, tax, or how the total was calculated.";
      el.chatThread.appendChild(hint);
    }
    for (const msg of state.chatHistory) {
      const div = document.createElement("div");
      div.className = `bubble ${msg.role === "user" ? "bubble-user" : "bubble-ai"}`;
      div.textContent = msg.content;
      el.chatThread.appendChild(div);
    }
    if (state.asking) {
      const typing = document.createElement("div");
      typing.className = "bubble bubble-ai bubble-typing";
      typing.setAttribute("aria-label", "Thinking");
      typing.innerHTML = `<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>`;
      el.chatThread.appendChild(typing);
    }
    window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
  }

  async function sendQuestion(questionText) {
    const q = questionText.trim();
    if (!q || state.asking || !state.currentScan) return;

    const scan = state.currentScan;
    const priorTurns = state.chatHistory.slice();
    state.chatHistory.push({ role: "user", content: q });
    state.asking = true;
    el.chatInput.value = "";
    el.btnSendChat.disabled = true;
    renderChatMessages();

    try {
      const resp = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scan_id: scan.scan_id,
          image_data_url: scan.original_image,
          extraction: scan.extraction,
          question: q,
          history: priorTurns,
        }),
      });
      const data = await resp.json();
      if (state.currentScan !== scan) return;
      if (!resp.ok || data.error) {
        state.chatHistory.push({
          role: "assistant",
          content: data.error || "Sorry, I could not answer that right now.",
        });
      } else {
        state.chatHistory.push({ role: "assistant", content: data.answer });
      }
    } catch {
      if (state.currentScan !== scan) return;
      state.chatHistory.push({
        role: "assistant",
        content: "Connection error. Please make sure your phone is connected to the server.",
      });
    } finally {
      state.asking = false;
      el.btnSendChat.disabled = false;
      renderChatMessages();
    }
  }

  // -------------------- Initial Bootstrap --------------------

  async function loadInitialData() {
    try {
      const [statusRes, samplesRes] = await Promise.all([
        fetch("/api/status"),
        fetch("/api/samples"),
      ]);
      if (statusRes.ok) {
        const statusData = await statusRes.json();
        if (Array.isArray(statusData.starter_questions) && statusData.starter_questions.length) {
          state.starterQuestions = statusData.starter_questions;
        }
      }
      if (samplesRes.ok) {
        const samplesData = await samplesRes.json();
        const samples = samplesData.samples || [];
        el.examplesBlock.hidden = samples.length === 0;
        el.samplesStrip.innerHTML = "";
        for (const s of samples) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "sample-tile";
          btn.dataset.filename = s.filename;
          btn.setAttribute("aria-pressed", "false");
          btn.innerHTML = `
            <img class="sample-thumb" src="${escapeHtml(s.url)}" alt="${escapeHtml(s.label)}" loading="lazy">
            <span class="sample-text">
              <span class="sample-name">${escapeHtml(s.label)}</span>
              <span class="sample-sub">${escapeHtml(s.sub.replace(" · ", ", "))}</span>
            </span>
          `;
          btn.addEventListener("click", () => {
            if (state.scanning) return;
            setSelectedPreview({ file: null, sample: s.filename, previewUrl: s.url });
          });
          el.samplesStrip.appendChild(btn);
        }
      }
    } catch {
      el.examplesBlock.hidden = true;
    }
  }

  // -------------------- Event Wiring --------------------

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  el.btnNewScanTop.addEventListener("click", () => {
    if (state.scanning) {
      switchTab("scan");
      return;
    }
    setSelectedPreview({ file: null, sample: null, previewUrl: null });
    switchTab("scan");
  });

  el.btnTakePhoto.addEventListener("click", () => el.cameraInput.click());
  el.btnChoosePhoto.addEventListener("click", () => el.galleryInput.click());
  el.cameraInput.addEventListener("change", handleFileChosen);
  el.galleryInput.addEventListener("change", handleFileChosen);

  el.btnRetake.addEventListener("click", () => {
    setSelectedPreview({ file: null, sample: null, previewUrl: null });
  });
  el.btnScanNow.addEventListener("click", runScan);

  el.btnGoToScan.addEventListener("click", () => switchTab("scan"));
  el.btnAskGoScan.addEventListener("click", () => switchTab("scan"));
  el.btnJumpAsk.addEventListener("click", () => switchTab("ask"));

  // Highlighted / Original view toggles
  const setMode = (mode) => {
    state.photoMode = mode;
    updatePhotoToggleUI();
  };
  el.btnViewHighlighted.addEventListener("click", () => setMode("highlighted"));
  el.btnViewOriginal.addEventListener("click", () => setMode("original"));
  el.lbViewHighlighted.addEventListener("click", () => setMode("highlighted"));
  el.lbViewOriginal.addEventListener("click", () => setMode("original"));

  // Lightbox modal (<dialog> with click-outside fallback)
  el.btnOpenLightbox.addEventListener("click", () => {
    if (typeof el.lightboxDialog.showModal === "function") {
      el.lightboxDialog.showModal();
    }
  });
  el.btnCloseLightbox.addEventListener("click", () => el.lightboxDialog.close());
  el.lightboxDialog.addEventListener("click", (ev) => {
    if (ev.target === el.lightboxDialog) {
      el.lightboxDialog.close();
    }
  });

  // Split bill controls
  el.btnJumpSplit.addEventListener("click", () => {
    el.splitHeading.focus({ preventScroll: true });
    el.splitHeading.scrollIntoView({ block: "start" });
  });
  el.btnSplitMinus.addEventListener("click", () => {
    state.splitPeople = Math.max(1, state.splitPeople - 1);
    renderSplitBill();
  });
  el.btnSplitPlus.addEventListener("click", () => {
    state.splitPeople = Math.min(20, state.splitPeople + 1);
    renderSplitBill();
  });
  el.tipChips.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.tipPercent = Number(btn.dataset.tip) || 0;
      renderSplitBill();
    });
  });

  // Share & Export
  el.btnShareReceipt.addEventListener("click", shareCurrentReceipt);
  el.btnExportCsv.addEventListener("click", exportCurrentCsv);

  // Ask form
  el.chatComposer.addEventListener("submit", (ev) => {
    ev.preventDefault();
    sendQuestion(el.chatInput.value);
  });

  // Wallet search
  el.walletSearch.addEventListener("input", renderWallet);

  // Register Service Worker for installable PWA experience
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    });
  }

  const restoreTab = () => switchTab(location.hash.slice(1), { updateUrl: false });
  window.addEventListener("popstate", restoreTab);
  window.addEventListener("hashchange", restoreTab);
  restoreTab();
  loadWallet();
  loadInitialData();
})();
