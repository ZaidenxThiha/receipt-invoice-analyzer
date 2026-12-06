/* ReceiptLens Customer Mobile PWA Logic */
(() => {
  "use strict";

  const STORAGE_KEY = "receiptlens_wallet_v1";
  const MAX_HISTORY_ITEMS = 30;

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
    const zeroDec = ["VND", "IDR", "JPY", "KRW"].includes(cur);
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
          maximumFractionDigits: zeroDec ? 0 : 2,
        }).format(n);
      }
    } catch {
      // Fall through to plain numeric formatting
    }
    return zeroDec
      ? Math.round(n).toLocaleString()
      : n.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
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

  function switchTab(tab) {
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
          <p class="history-sub">${escapeHtml(entry.date)} · ${entry.itemCount} ${entry.itemCount === 1 ? "item" : "items"}</p>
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

  function setSelectedPreview({ file = null, sample = null, previewUrl = null }) {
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
      tile.classList.toggle("is-selected", tile.dataset.filename === sample);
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

    state.scanning = true;
    el.scanOverlay.hidden = false;
    el.btnScanNow.disabled = true;
    el.btnRetake.disabled = true;

    const messages = [
      "Reading items and prices...",
      "Locating key bill details...",
      "Checking totals and tax...",
    ];
    let step = 0;
    el.scanStatusText.textContent = messages[0];
    const msgTimer = setInterval(() => {
      step = (step + 1) % messages.length;
      el.scanStatusText.textContent = messages[step];
    }, 3200);

    try {
      const formData = new FormData();
      if (state.selectedFile) {
        const image = await prepareReceiptUpload(state.selectedFile);
        if (!image) {
          showToast("Choose a smaller JPG, PNG, or WEBP photo.");
          return;
        }
        formData.append("image", image, image.name || "receipt.jpg");
      } else if (state.selectedSample) {
        formData.append("sample_name", state.selectedSample);
      }

      const resp = await fetch("/api/scan", { method: "POST", body: formData });
      const data = await resp.json();

      if (!resp.ok || !data.ok) {
        showToast(data.error || "Could not read this receipt. Please try again.");
        return;
      }

      openScanResult(data, { save: true });
      switchTab("receipt");
      showToast("Receipt scanned");
    } catch {
      showToast("Could not reach server. Check your Wi-Fi connection.");
    } finally {
      clearInterval(msgTimer);
      state.scanning = false;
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

    el.tipChips.querySelectorAll(".chip-btn").forEach((btn) => {
      btn.classList.toggle("is-active", Number(btn.dataset.tip) === state.tipPercent);
    });

    if (baseTotal === null) {
      el.splitCard.hidden = true;
      return;
    }
    el.splitCard.hidden = false;
    const withTip = baseTotal * (1 + state.tipPercent / 100);
    const perPerson = withTip / state.splitPeople;
    const currency = scan.extraction?.currency || "";
    el.splitOutputLabel.textContent =
      state.tipPercent > 0
        ? `Each of ${state.splitPeople} pays (incl. ${state.tipPercent}% tip)`
        : `Each of ${state.splitPeople} pays`;
    el.splitPerPerson.textContent = formatMoney(perPerson, currency);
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
    el.resMeta.textContent = metaParts.join(" · ") || "Scanned receipt";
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
      el.verifyDesc.textContent = "Line items, tax, and grand total add up accurately.";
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
      el.verifyDesc.textContent = "Some item prices or subtotals were not printed on this receipt.";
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

    // Line items
    const items = ext.items || [];
    el.resItemCount.textContent = String(items.length);
    if (items.length === 0) {
      el.resItemsList.innerHTML = `<li class="item-row"><span class="item-name" style="color:var(--ink-muted)">No itemized lines detected</span></li>`;
    } else {
      el.resItemsList.innerHTML = items
        .map((it) => {
          const qty = it.qty !== null && it.qty !== undefined ? `${it.qty}×` : "1×";
          const price = formatMoney(it.total_price ?? it.unit_price, cur);
          return `
            <li class="item-row">
              <span class="item-qty tabular">${escapeHtml(qty)}</span>
              <span class="item-name">${escapeHtml(it.name)}</span>
              <span class="item-price tabular">${escapeHtml(price)}</span>
            </li>
          `;
        })
        .join("");
    }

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
    if (!state.currentScan?.extraction) return;
    const items = state.currentScan.extraction.items || [];
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const header = ["Item", "Qty", "Unit Price", "Total Price"].join(",");
    const body = items.map((it) => [esc(it.name), it.qty ?? "", it.unit_price ?? "", it.total_price ?? ""].join(","));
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
    el.askSub.textContent = `${ext.total?.value || "—"} · ${(ext.items || []).length} items`;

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
      hint.textContent = "Ask me anything about this receipt — item prices, tax percentage, or checking the math.";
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
          scan_id: state.currentScan.scan_id,
          image_data_url: state.currentScan.original_image,
          extraction: state.currentScan.extraction,
          question: q,
          history: priorTurns,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) {
        state.chatHistory.push({
          role: "assistant",
          content: data.error || "Sorry, I could not answer that right now.",
        });
      } else {
        state.chatHistory.push({ role: "assistant", content: data.answer });
      }
    } catch {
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
          btn.innerHTML = `
            <img class="sample-thumb" src="${escapeHtml(s.url)}" alt="${escapeHtml(s.label)}" loading="lazy">
            <span class="sample-name">${escapeHtml(s.label)}</span>
            <span class="sample-sub">${escapeHtml(s.sub)}</span>
          `;
          btn.addEventListener("click", () => {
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

  loadWallet();
  loadInitialData();
})();
