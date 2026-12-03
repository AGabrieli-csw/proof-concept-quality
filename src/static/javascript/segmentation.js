(function () {
    "use strict";

    const API = "/api/segmentation";
    const POLL_RUNNING_MS = 2500;
    const POLL_JUDGING_MS = 7000;
    const $ = (id) => document.getElementById(id);
    const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[character]));
    const pct = (value, digits = 1) => value === null || value === undefined ? "n/d" : `${(Number(value) * 100).toFixed(digits)}%`;
    const number = (value, digits = 0) => value === null || value === undefined ? "n/d" : Number(value).toFixed(digits);
    const timestamp = (value) => {
        const date = new Date(value);
        if (!value || Number.isNaN(date.getTime())) return String(value || "n/d");
        return new Intl.DateTimeFormat("it-IT", {
            dateStyle: "short", timeStyle: "short", timeZone: "UTC"
        }).format(date) + " UTC";
    };

    const form = $("segRunForm");
    let activeRun = null;
    let timer = null;
    let latestRun = null;
    let lengthChart = null;
    let deleteRunId = null;
    let deletingRun = false;

    function setBusy(busy, text = "") {
        if (!form) return;
        $("segFormFields").disabled = busy;
        $("segSubmitSpinner").hidden = !busy;
        $("segSubmitIcon").hidden = busy;
        $("segSubmitLabel").textContent = busy ? "L'analisi è in corso. Attendi il suo completamento..." : "Avvia una nuova analisi";
        $("segRunStatus").textContent = busy ? text : "";
    }

    if (form) {
        form.addEventListener("submit", async (event) => {
            event.preventDefault();
            $("segFormError").textContent = "";
            const body = new FormData(form);
            setBusy(true, "Invio...");

            try {
                const response = await fetch(API + "/run", {
                    method: "POST",
                    body
                });
                const data = await response.json();
                if (!response.ok) throw new Error(data.error || "Errore nell'avvio dell'analisi");
                openRun(data.run_id);
            } catch (error) {
                $("segFormError").textContent = error.message;
                setBusy(false);
            }
        });
    }
    
    function openRun(runId) {
        clearTimeout(timer);
        activeRun = runId;
        history.replaceState(null, "", "?run=" + encodeURIComponent(runId));
        $("segResults").hidden = false;
        poll();
    }

    async function poll() {
        const runId = activeRun;
        let delay = POLL_JUDGING_MS;
        try {
            const response = await fetch(`${API}/runs/${runId}`, {
                cache: "no-store"
            });
            if (runId !== activeRun) return;
            if (!response.ok) throw new Error(response.status === 404 ? "L'esecuzione non è stata trovata" : `Errore ${response.status}`);
            const run = await response.json();
            render(run);
            if (run.status === "running") {
                setBusy(true, run.stage || "Il calcolo è in corso");
                delay = POLL_RUNNING_MS;
            } else if (run.status === "judging") {
                setBusy(true, run.stage || "Classificazione con LLM");
            } else {
                setBusy(false);
                loadRecent();
                return;
            }
        } catch (error) {
            if (runId !== activeRun) return;
            $("segRunStatus").textContent = `La connessione è stata persa, riprovo... (${error.message})`;
        }
        timer = setTimeout(poll, delay);
    }

    function statusBadge(status) {
        const labels = {
            running: ["primary", "Calcolo in corso"], 
            judging: ["warning", "Giudizio con LLM in corso"],
            done: ["success", "Completata"], 
            failed: ["danger", "Fallita"]
        };
        const [color, label] = labels[status] || ["secondary", status || "n/d"];
        return `<span class="badge text-bg-${color}">${esc(label)}</span>`;
    }

    function render(run) {
        latestRun = run;
        $("segResults").hidden = false;
        ensureLengthChartElements();
        const active = run.status === "running" || run.status === "judging";
        $("segRunHeader").innerHTML = `
            <h3 class="h5 mb-0">Esecuzione #${run.id}</h3>
            ${statusBadge(run.status)}
            ${active ? '<span class="spinner-border spinner-border-sm"></span>' : ""}
            <span class="text-secondary small">${esc(run.kb_name)} · ${esc(timestamp(run.created_at))}${run.stage ? " · " + esc(run.stage) : ""}</span>
        `;

        const result = run.result;
        renderAlerts(run, result || {});
        if (!result) {
            $("segSummary").innerHTML = "";
            $("segLengthSummary").textContent = "";
            $("segChartFallback").hidden = false;
            $("segChartFallback").textContent = run.status === "failed" ? "" : "I risultati sono in preparazione...";
            if (lengthChart) {
                lengthChart.data.labels = [];
                lengthChart.data.datasets[0].data = [];
                lengthChart.update();
            }
            $("segChunkDetails").innerHTML = "";
            return;
        }
        renderSummary(run, result);
        renderLengths(result);
        renderChunks(result);
    }
    
    function ensureLengthChartElements() {
        const details = $("segLengthDetails");
        if (details && !$("segLengthChart")) {
            details.innerHTML = '<p class="small text-secondary" id="segLengthSummary"></p>' +
                '<div class="seg-chart-container"><canvas id="segLengthChart" role="img" aria-label="Istogramma delle lunghezze dei chunk"></canvas></div>' +
                '<div class="small text-secondary mt-2" id="segChartFallback" hidden></div>';
        }
    }

    function renderAlerts(run, result) {
        let html = "";
        if (run.status === "failed") {
            html += `<div class="alert alert-danger">${esc(run.error || "Errore sconosciuto")}</div>`;
        } else if (!result || !Object.keys(result).length) {
            html += '<div class="alert alert-info py-2">I calcoli sono in corso...</div>';
        }
        (result.warnings || []).forEach((warning) => { 
            html += `<div class="alert alert-warning py-2">${esc(warning)}</div>`; 
        });
        $("segAlerts").innerHTML = html;
    }

    function metric(title, value, detail, extraClass = '') {
        return `
            <div class="col-md-4">
                <div class="card seg-metric-card ${extraClass} h-100">
                    <div class="card-body">
                        <div class="small text-secondary">${title}</div>
                        <div class="seg-metric-value">${value}</div>
                        <div class="small text-secondary">${detail}</div>
                    </div>
                </div>
            </div>`;
    }

    function renderSummary(run, result) {
        const summary = result.summary;
        const lengths = result.lengths;
        const truncation = result.truncation;
        const g = result.g || {};
        const weights = g.weights || {};
        const provisional = g.provisional ? " · temporaneo" : "";
        const judgeSource = truncation.source === "llm" ? "stima LLM" : "euristiche";
        $("segSummary").innerHTML =
            metric("Qualità", `${pct(g.value)}${provisional}`, `1 - (${number(weights.w1, 2)} * Sl + ${number(weights.w2, 2)} * St)`, "seg-score-card") +
            metric("Sl (out of bound)", pct(summary.gl), `${lengths.n_short} troppo corti · ${lengths.n_long} troppo lunghi`) +
            metric("St (non-autonomous)", pct(summary.gt), `${judgeSource} · ${truncation.heuristic.n_suspect} sospetti euristici`) +
            `<div class="col-12">
                <p class="seg-formula mb-1">
                    <strong><var>S = 1 - (w<sub>1</sub> * Sl + w<sub>2</sub> * St)</var></strong>
                    <span class="ms-2 small text-secondary">con <var>w<sub>1</sub> + w<sub>2</sub> = 1</var></span>
                </p>
                <p class="small text-secondary mb-0">${summary.n_chunks} chunk · ${summary.n_documents} documenti · ${number(summary.seconds, 1)} s.</p>
            </div>`;
    }

    function renderLengths(result) {
        const stats = result.lengths;
        const histogram = stats.hist || {edges: [], counts: []};
        const labels = histogram.counts.map((_, index) => `${number(histogram.edges[index])}-${number(histogram.edges[index + 1])}`);
        $("segLengthSummary").textContent = `
            Intervallo ammesso per la lunghezza: [${stats.l_min}, ${stats.l_max}] caratteri. 
            Media: ${number(stats.mean, 1)} caratteri; 
            Mediana: ${number(stats.median, 1)} caratteri; 
            5° percentile (p5): ${number(stats.p5, 0)} caratteri; 
            95° percentile (p95): ${number(stats.p95, 0)} caratteri.`;

        if (!window.Chart) {
            $("segChartFallback").hidden = false;
            $("segChartFallback").textContent = "Il grafico non è disponibile (impossibile caricare Chart.js)";
            return;
        }

        $("segChartFallback").hidden = true;
        const data = {
            labels,
            datasets: [{
                label: "Chunk",
                data: histogram.counts,
                backgroundColor: "rgba(53, 119, 109, 0.72)",
                borderColor: "#35776d",
                borderWidth: 1,
                categoryPercentage: 1,
                barPercentage: 1
            }]
        };
        const options = {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        label: (context) => `Chunk: ${context.parsed.y}`
                    }
                }
            },
            scales: {
                x: {
                    title: {
                        display: true, text: "Lunghezza dei chunk (caratteri)"
                    },
                    grid: {
                        display: false
                    },
                    ticks: {
                        maxRotation: 0, autoSkip: true, maxTicksLimit: 12
                    }
                },
                y: {
                    beginAtZero: true,
                    title: {
                        display: true, text: "Numero di chunk"},
                    ticks: {
                        precision: 0
                    },
                    grid: {
                        color: "rgba(100, 116, 139, 0.14)"
                    }
                }
            }
        };

        if (lengthChart) {
            lengthChart.data = data;
            lengthChart.options = options;
            lengthChart.update();
        } else {
            lengthChart = new window.Chart($("segLengthChart"), {
                type: "bar", data, options
            });
        }
    }

    function renderChunks(result) {
        const examples = result.examples || {};
        const rows = examples.suspect || [];
        const classified = new Map((result.classified || []).map((item) => [item.chunk_id, item]));
        if (!rows.length) {
            $("segChunkDetails").innerHTML = '<div class="p-3 text-secondary small">Dalle euristiche non emerge alcun chunk sospetto</div>';
            return;
        }

        const items = rows.map((row) => {
            const judgement = classified.get(row.chunk_id);
            const reasonTags = (row.reasons || []).map((reason) => `<span class="seg-reason-badge">${esc(reason)}</span>`).join("") || '<span class="text-secondary">n/d</span>';
            const verdict = judgement ? judgement.classe : "non classificato";
            const verdictColor = {
                autonomo: "success", 
                parziale: "warning", 
                ambiguo: "danger", 
                invalid: "secondary"
            }[verdict] || "secondary";
            const judgementDetail = judgement ? `
                <div class="seg-chunk-judgement">
                    <div class="small fw-semibold">Output: <span class="badge text-bg-${verdictColor}">${esc(verdict)}</span></div>
                    ${judgement.motivo ? `<p class="small text-secondary mb-0 mt-1">${esc(judgement.motivo)}</p>` : ""}
                </div>`
                : '<div class="seg-chunk-judgement small text-secondary">Chunk escluso dalla analisi</div>';
            return `
                <details class="seg-chunk-item" name="seg-suspect-chunks">
                    <summary class="seg-chunk-summary">
                        <code class="seg-chunk-id">${esc(row.chunk_id)}</code>
                        <span class="seg-chunk-doc" title="${esc(row.doc_id)}">${esc(row.doc_id)}</span>
                        <span class="seg-chunk-size">${row.length} caratteri</span>
                        <span class="seg-chunk-signals">${reasonTags}</span>
                        <span class="badge text-bg-${verdictColor}">${esc(verdict)}</span>
                        <i class="bi bi-chevron-right seg-chunk-chevron" aria-hidden="true"></i>
                    </summary>
                    <div class="seg-chunk-detail">
                        <div><div class="small fw-semibold">Estratto del chunk</div><p class="seg-chunk-excerpt">${esc(row.snippet)}</p></div>
                        ${judgementDetail}
                    </div>
                </details>
            `;
        }).join("");
        $("segChunkDetails").innerHTML = `<div class="seg-chunk-list">${items}</div>`;
    }

    async function loadRecent() {
        try {
            const response = await fetch(API + "/runs", {
                cache: "no-store"
            });
            if (!response.ok) throw new Error("Errore nel caricamento dello storico");
            const runs = await response.json();
            if (!runs.length) {
                $("segRecentRuns").innerHTML = '<div class="p-3 text-secondary small">Non è salvata alcuna esecuzione. Sii tu ad avviare la prima.</div>'
                return;
            }
            const cards = runs.map((run) => {
                const active = run.status === "running" || run.status === "judging";
                return `
                    <article class="seg-run-card">
                        <div class="seg-run-heading">
                            <div><span class="seg-run-id">Run #${run.id}</span><h4 class="seg-run-name">${esc(run.kb_name)}</h4></div>
                            ${statusBadge(run.status)}
                        </div>
                        <time class="seg-run-date">${esc(timestamp(run.created_at))}</time>
                        ${run.stage ? `<div class="seg-run-stage text-secondary">${esc(run.stage)}</div>` : ""}
                        <dl class="seg-run-metrics">
                            <div><dt>Sl</dt><dd><var>${pct(run.gl)}</var></dd></div>
                            <div><dt>St</dt><dd><var>${pct(run.gt)}</var></dd></div>
                            <div><dt>S</dt><dd><var>${pct(run.g)}</var></dd></div>
                        </dl>
                        <div class="seg-run-actions">
                            <button type="button" class="btn btn-sm btn-outline-primary" data-open-run="${run.id}" aria-label="Apri i risultati">
                                <i class="bi bi-box-arrow-up-right"></i><span class="ms-1">Apri</span>
                            </button>
                            <button type="button" class="btn btn-sm btn-outline-danger" data-delete-run="${run.id}" data-kb-name="${esc(run.kb_name)}"
                                aria-label="Elimina esecuzione ${run.id}" title="${active ? 'Una run attualmente in esecuzione non può essere eliminata' : 'Elimina esecuzione'}" ${active ? "disabled" : ""}>
                                <i class="bi bi-trash"></i>
                            </button>
                        </div>
                    </article>
                `;
            }).join("");
            $("segRecentRuns").innerHTML = `<div class="seg-recent-grid">${cards}</div>`;
        } catch (error) {
            $("segRecentRuns").innerHTML = `<div class="p-3 text-danger small">${esc(error.message)}</div>`;
        }
    }

    $("segRecentRuns").addEventListener("click", (event) => {
        const openButton = event.target.closest("[data-open-run]");
        if (openButton) {
            openRun(openButton.dataset.openRun);
            return;
        }
        const deleteButton = event.target.closest("[data-delete-run]");
        if (deleteButton && !deleteButton.disabled) showDeleteRunModal(deleteButton.dataset.deleteRun, deleteButton.dataset.kbName);
    });

    function showDeleteRunModal(runId, kbName) {
        deleteRunId = runId;
        $("segDeleteRunMessage").textContent = `L'esecuzione #${runId} sarà eliminta. Sei sicuro?`;
        $("segDeleteRunError").hidden = true;
        $("segDeleteRunError").textContent = "";
        window.bootstrap.Modal.getOrCreateInstance($("segDeleteRunModal")).show();
    }

    async function confirmDeleteRun() {
        if (deletingRun || deleteRunId === null) return;
        deletingRun = true;
        const runId = deleteRunId;
        const button = $("segConfirmDeleteBtn");
        button.disabled = true;
        $("segDeleteRunSpinner").hidden = false;
        $("segDeleteRunIcon").hidden = true;
        $("segDeleteRunLabel").textContent = "Eliminazione...";

        try {
            const response = await fetch(`${API}/runs/${runId}`, {
                method: "DELETE"
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || "Errore durante l'eliminazione");
            window.bootstrap.Modal.getOrCreateInstance($("segDeleteRunModal")).hide();
            if (String(activeRun) === String(runId)) {
                clearTimeout(timer);
                activeRun = null;
                $("segResults").hidden = true;
                history.replaceState(null, "", location.pathname);
            }
            deleteRunId = null;
            loadRecent();
        } catch (error) {
            $("segDeleteRunError").textContent = error.message;
            $("segDeleteRunError").hidden = false;
        } finally {
            deletingRun = false;
            button.disabled = false;
            $("segDeleteRunSpinner").hidden = true;
            $("segDeleteRunIcon").hidden = false;
            $("segDeleteRunLabel").textContent = "Elimina";
        }
    }

    const confirmDeleteButton = $("segConfirmDeleteBtn");
    if (confirmDeleteButton) confirmDeleteButton.addEventListener("click", confirmDeleteRun);

    loadRecent();
    const requestedRun = new URLSearchParams(location.search).get("run");
    if (requestedRun && /^\d+$/.test(requestedRun)) openRun(requestedRun);

}) ();