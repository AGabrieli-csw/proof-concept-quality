(function () {
    "use strict";

    const API = "/api/contents";
    const POLL_RUNNING_MS = 3000;       // Calcolo
    const POLL_JUDGING_MS = 10000;      // Polling giudizio

    const $ = (id) => document.getElementById(id);
    const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
    
    const pct = (v, d = 1) => (v === null || v === undefined) ? "n/d" : (v * 100).toFixed(d) + "%";
    const fix = (v, d = 2) => (v === null || v === undefined) ? "n/d" : Number(v).toFixed(d);
    const formatTimestamp = (value) => {
        const date = new Date(value);
        if (!value || Number.isNaN(date.getTime())) return String(value || "n/d");
        return new Intl.DateTimeFormat("it-IT", {
            day: "2-digit", 
            month: "2-digit", 
            year: "numeric",
            hour: "2-digit", 
            minute: "2-digit", 
            timeZone: "UTC"
        }).format(date);
    };

    const form = $("runForm");
    let timer = null;
    let activeRun = null;

    // Copertura e Ridondanza non richiedono il giudizio
    let staticRenderedFor = null;
    let latentRunId = null;
    let latentSignature = "";
    let latestRun = null;
    const latentColors = [
        "#3478b8", "#d07b37", "#5a9b70", "#9a6db0", "#c25b61", "#4b9eaa", "#a38a32", "#5974b8", "#bd6b9b", "#668c4c", "#ce6842", "#72777f"
    ];

    // Stato del form
    function setBusy(busy, text) {
        if (!form) return;
        $("formFields").disabled = busy;
        $("submitSpinner").hidden = !busy;
        $("submitIcon").hidden = busy;
        $("submitLabel").textContent = busy ? "L'analisi è in corso. Attendi il suo completamento..." : "Avvia una nuova analisi";
        $("runStatus").textContent = busy ? (text || "") : "";
    }

    // Avvio, polling
    if (form) {
        form.addEventListener("submit", async (event) => {
            event.preventDefault();
            $("formError").textContent = "";
            
            const body = new FormData(form);
            setBusy(true, "Invio...");
            try {
                const response = await fetch(API + "/run", {
                    method: "POST",
                    body
                });
                const data = await response.json();
                if (!response.ok) throw new Error(data.error || "Errore durante l'avvio dell'analisi.");
                openRun(data.run_id);
            } catch (err) {
                $("formError").textContent = err.message;
                setBusy(false);
            }
        });
    }

    function openRun(id) {
        clearTimeout(timer);
        activeRun = id;
        staticRenderedFor = null;
        history.replaceState(null, "", "?run=" + id);
        $("results").hidden = false;
        poll();
    }

    async function poll() {
        const id = activeRun;
        let nextDelay = POLL_JUDGING_MS;
        try {
            const response = await fetch(`${API}/runs/${id}`, {
                cache: "no-store"
            });
            if (id !== activeRun) return;
            if (!response.ok) throw new Error(response.status === 404 ? "Esecuzione non trovata" : "Errore " + response.status);
            const run = await response.json();
            render(run);

            if (run.status === "running") {
                setBusy(true, run.stage || "");
                nextDelay = POLL_RUNNING_MS;
            } else if (run.status === "judging") {
                setBusy(true, run.stage || "");
            } else {
                setBusy(false);
                loadRecent();
                return;
            }
        } catch (err) {
            if (id !== activeRun) return;
            $("runStatus").textContent = "Connessione persa, riprovo... (" + err.message + ")";
        }
        timer = setTimeout(poll, nextDelay);
    }

    function statusBadge(status) {
        const map = {
            running: ["primary", "Calcolo in corso"],
            judging: ["warning", "Giudizio LLM in corso"],
            done: ["success", "Completata"],
            failed: ["danger", "Fallita"]
        };
        const [cls, label] = map[status] || ["secondary", status];
        return `<span class="badge text-bg-${cls}">${esc(label)}</span>`;
    }

    function render(run) {
        latestRun = run;
        const response = run.result;
        renderHeader(run);
        if (!response) {
            $("summary").innerHTML = "";
            return;
        }
        renderLatentSpace(run);
        renderAlerts(run, response);
        renderSummary(run, response);
        if (staticRenderedFor !== run.id) {
            renderCoverage(response);
            renderRedundancy(response);
            staticRenderedFor = run.id;
        }
        renderCoherence(run, response);
    }

    function renderLatentSpace(run) {
        const card = $("latentSpaceCard");
        const plotElement = $("latentPlot");
        const plot = run.plot;
        const points = plot && Array.isArray(plot.points) ? plot.points : [];
        card.hidden = false;

        if (!points.length) {
            $("latentSpaceControls").hidden = true;
            plotElement.textContent = "Le coordinate della PCA non sono disponibili in questa esecuzione.";
            return;
        }
        if (!window.Plotly) {
            $("latentSpaceControls").hidden = true;
            plotElement.textContent = "Il grafico non è disponibile: impossibile caricare Plotly.";
            return;
        }

        $("latentSpaceControls").hidden = false;
        if (latentRunId !== run.id) {
            const documents = [...new Set(points.map((point) => point.doc))].sort((a, b) => a.localeCompare(b, "it"));
            const filter = $("latentDocFilter");
            filter.replaceChildren(new Option("Tutti i documenti", "*"));
            documents.forEach((doc) => filter.add(new Option(doc, doc)));
            filter.value = "*";
            latentRunId = run.id;
            latentSignature = "";
        }

        const colorBy = $("latentColorBy").value;
        const documentFilter = $("latentDocFilter").value;
        const visiblePoints = points.map((point, index) => ({...point, index})).filter((point) => documentFilter === "*" || point.doc === documentFilter);
        const clusterNames = plot.cluster_names || [];
        
        const coverageAreas = run.result.copertura.areas || [];
        const coverageNames = new Map(coverageAreas.map((area) => [area.cluster, `${area.name}${area.terms && area.terms.length ? `: ${area.terms.slice(0, 3).join(", ")}` : ""}`]));
        
        const clusterLabel = (point) => point.cluster >= 0 ? (clusterNames[point.cluster] || coverageNames.get(point.cluster) || `Cluster ${point.cluster + 1}`) : "Frammento escluso";
        const categoryFor = (point) => colorBy === "doc" ? point.doc : `C${point.cluster + 1}`;
        const categories = [...new Set(visiblePoints.filter((point) => !point.frag).map(categoryFor))];
        
        const candidatePairs = (run.result.coerenza && run.result.coerenza.candidates) || [];
        const signature = JSON.stringify([run.id, colorBy, documentFilter, candidatePairs.map((pair) => [pair.a, pair.b, pair.relation])]);
        if (signature === latentSignature) return;
        latentSignature = signature;

        const visibleIndices = new Set(visiblePoints.map((point) => point.index));
        const pointById = new Map(points.map((point, index) => [point.id, {point, index}]));
        const traces = [];
        const hover = (point) => [point.id, point.doc, clusterLabel(point), point.group >= 0 ? `Gruppo ${point.group + 1}` : "No", point.text || ""];

        categories.forEach((category, categoryIndex) => {
            const categoryPoints = visiblePoints.filter((point) => !point.frag && categoryFor(point) === category);
            const color = latentColors[categoryIndex % latentColors.length];
            traces.push({
                type: "scatter3d", 
                mode: "markers", 
                name: category,
                x: categoryPoints.map((point) => point.x),
                y: categoryPoints.map((point) => point.y),
                z: categoryPoints.map((point) => point.z),
                customdata: categoryPoints.map(hover),
                marker: {
                    size: 4, color, opacity: 0.82
                },
                hovertemplate: "<b>%{customdata[0]}</b><br>Documento: %{customdata[1]}<br>Area: %{customdata[2]}<br>Quasi-duplicato: %{customdata[3]}<br>%{customdata[4]}<extra></extra>"
            });
            const duplicates = categoryPoints.filter((point) => point.group >= 0);
            if (duplicates.length) {
                traces.push({
                    type: "scatter3d", 
                    mode: "markers", 
                    name: category,
                    x: duplicates.map((point) => point.x), 
                    y: duplicates.map((point) => point.y), 
                    z: duplicates.map((point) => point.z),
                    customdata: duplicates.map(hover),
                    marker: {
                        symbol: "circle-open", size: 8, color: "#172b3a", 
                        line: {
                            width: 1.5
                        }
                    },
                    showlegend: false,
                    hovertemplate: "<b>%{customdata[0]}</b><br>Documento: %{customdata[1]}<br>Area: %{customdata[2]}<br>Quasi-duplicato: %{customdata[3]}<br>%{customdata[4]}<extra></extra>"
                });
            }
        });

        const fragments = visiblePoints.filter((point) => point.frag);
        if (fragments.length) {
            traces.push({
                type: "scatter3d",
                mode: "markers", 
                name: "Frammenti esclusi",
                x: fragments.map((point) => point.x), 
                y: fragments.map((point) => point.y), 
                z: fragments.map((point) => point.z),
                customdata: fragments.map(hover), 
                marker: {
                    symbol: "x", size: 5, color: "#7b8794"
                },
                hovertemplate: "<b>%{customdata[0]}</b><br>Documento: %{customdata[1]}<br>Frammento escluso<br>%{customdata[4]}<extra></extra>"
            });
        }

        const addLines = (pairs, color, name, dash, width) => {
            const x = [], y = [], z = [];
            pairs.forEach(([first, second]) => {
                if (!visibleIndices.has(first) || !visibleIndices.has(second)) return;
                x.push(points[first].x, points[second].x, null);
                y.push(points[first].y, points[second].y, null);
                z.push(points[first].z, points[second].z, null);
            });
            if (x.length) traces.push({
                type: "scatter3d", 
                mode: "lines", 
                name, x, y, z,
                line: {
                    color, width, dash
                }, 
                hoverinfo: "skip", 
                showlegend: false
            });
        };
        addLines(plot.edges || [], "#263746", "Legami di ridondanza", "solid", 2);

        const candidateGroups = {
            candidate: [], conflict: []
        };
        candidatePairs.slice(0, 500).forEach((pair) => {
            const first = pointById.get(pair.a), second = pointById.get(pair.b);
            if (!first || !second) return;
            (pair.relation === "contraddizione" ? candidateGroups.conflict : candidateGroups.candidate).push([first.index, second.index]);
        });
        addLines(candidateGroups.candidate, "#e39b2f","Coppie candidate", "dash", 2);
        addLines(candidateGroups.conflict, "#d64b45", "Contraddizioni", "solid", 4);

        const variance = plot.variance || [];
        const axisTitle = (index) => variance[index] === undefined ? `PC${index + 1}` : `PC${index + 1} · ${(variance[index] * 100).toFixed(1)}%`;
        const totalVariance = variance.length ? `${(variance.slice(0, 3).reduce((sum, value) => sum + value, 0) * 100).toFixed(1)}%` : `${((run.result.summary.var3 || 0) * 100).toFixed(1)}%`;
        $("latentMeta").textContent = `${visiblePoints.length} chunk · ${points.length} totali · varianza spiegata nelle 3 componenti: ${totalVariance}`;
        
        window.Plotly.react(plotElement, traces, {
            autosize: true,
            height: 560,
            margin: {
                l: 0, r: 0, t: 12, b: 12
            },
            paper_bgcolor: "#ffffff",
            font: {
                family: "Georgia, serif", color: "#334155", size: 11
            },
            showlegend: categories.length <= 12,
            legend: {
                orientation: "h", x: 0, y: -0.08, bgcolor: "rgba(255,255,255,0.82)", 
                font: {
                    size: 10
                }
            },
            scene: {
                aspectmode: "data",
                xaxis: {
                    title: axisTitle(0), backgroundcolor: "#f8fafc", gridcolor: "#dce4ea", zerolinecolor: "#cbd5e1"
                },
                yaxis: {
                    title: axisTitle(1), backgroundcolor: "#f8fafc", gridcolor: "#dce4ea", zerolinecolor: "#cbd5e1"
                },
                zaxis: {
                    title: axisTitle(2), backgroundcolor: "#f8fafc", gridcolor: "#dce4ea", zerolinecolor: "#cbd5e1"
                },
            },
            uirevision: `latent-${run.id}`
        }, {
            responsive: true, displaylogo: false, scrollZoom: true
        });
    }
    ["latentColorBy", "latentDocFilter"].forEach((id) => {
        $(id).addEventListener("change", () => {
            latentSignature = "";
            if (latestRun) renderLatentSpace(latestRun);
        });
    });

    function renderHeader(run) {
        const live = run.status === "running" || run.status === "judging";
        const spinner = live ? '<span class="spinner-border spinner-border-sm"></span>' : "";
        let html = `
            <h3 class="h5 mb-0">Esecuzione #${run.id}</h3>
            ${statusBadge(run.status)}${spinner}
            <span class="text-secondary small">${esc(run.kb_name)} · ${esc(formatTimestamp(run.created_at))} UTC${run.stage ? ' · ' + esc(run.stage) : ''}</span>
        `;
        if (run.status === "judging") {
            html += '<span class="text-secondary small ms-auto">Risultati parziali: viene effettuato un polling ogni 10 secondi.</span>';
        }
        $("runHeader").innerHTML = html;
    }

    function renderAlerts(run, res) {
        let html = "";
        if (run.status === "failed") {
            html += `<div class="alert alert-danger">${esc(run.error || "Errore sconosciuto")}</div>`;
        }
        (res.warnings || []).forEach((w) => { 
            html += `<div class="alert alert-warning py-2">${esc(w)}</div>`; 
        });
        $("alerts").innerHTML = html;
    }

    function metricCard(title, value, sub) {
        return `
            <div class="col-md-3">
                <div class="card metric-card h-100">
                    <div class="card-body">
                        <div class="text-secondary small">${title}</div>
                        <div class="metric-value">${value}</div>
                        <div class="small text-secondary">${sub}</div>
                    </div>
                </div>
            </div>
        `;
    }

    function renderSummary(run, res) {
        const s = res.summary, cov = res.copertura.summary, coh = res.coerenza;
        const judging = run.status === "judging";
        const cohValue = coh.coerenza === null || coh.coerenza === undefined ? (judging ? "..." : "n/d") : pct(coh.coerenza);
        const cohSub = coh.C_pairs === null || coh.C_pairs === undefined
         ? (run.params && run.params.judge ? "l'LLM sta valutando; attendi che completa l'analisi sui primi candidati" : "il giudice non è stato utilizzato")
         : `C = ${pct(coh.C_pairs)} · ${coh.n_contradictions} contraddizioni${judging ? " (temporaneo)" : ""}`;
        $("summary").innerHTML =
            metricCard("Chunk analizzati", s.n_analyzed, `${s.n_fragments} frammenti esclusi · ${s.n_documents} documenti · ${s.seconds}s`) +
            metricCard("Copertura", pct(cov.cp_kb_topics), cov.cp_kb_topics === null ? `nessun argomento atteso · aree sottorappresentate ${cov.n_under}/${cov.k}` : `aree sottorappresentate ${cov.n_under}/${cov.k}`) +
            metricCard("Ridondanza", pct(res.ridondanza.R), `${res.ridondanza.metrics.n_groups} gruppi di quasi-duplicati`) +
            metricCard("Coerenza", cohValue, cohSub);
    }

    function renderCoverage(res) {
        const cov = res.copertura, s = cov.summary;
        let html = `<p class="small text-secondary">${s.k} aree semantiche (k-means${s.auto ? ", k scelto mediante silhouette" : ""})
            · silhouette ${fix(s.silhouette)} · se l'area è inferiore a τ = ${pct(s.threshold)} è una potenziale lacuna.</p>`;
        html += '<div class="coverage-grid">';
        cov.areas.forEach((a) => {
            const badge = a.status === "coperta" ? '<span class="badge text-bg-success">coperta</span>' : '<span class="badge text-bg-warning">sottorappresentata</span>';
            const terms = (a.terms || []).map((term) => `<span class="coverage-term">${esc(term)}</span>`).join("");
            html += `
                <article class="coverage-area-card">
                    <div class="coverage-area-heading"><h4>${esc(a.name)}</h4>${badge}</div>
                    <div class="coverage-terms">${terms || '<span class="text-secondary small">Nessun termine caratteristico</span>'}</div>
                    <dl class="coverage-area-metrics">
                        <div><dt>Chunk</dt><dd>${a.size}</dd></div>
                        <div><dt>Copertura</dt><dd>${pct(a.cp)}</dd></div>
                        <div><dt>Densità</dt><dd>${fix(a.density)}</dd></div>
                        <div><dt>Documenti</dt><dd>${a.n_docs}</dd></div>
                    </dl>
                    ${a.single_doc ? '<span class="badge text-bg-secondary">1 solo documento</span>' : ""}
                </article>
            `;
        });
        html += "</div>";

        const t = cov.topics;
        if (t) {
            html += `
                <h4 class="h6 mt-4">Argomenti attesi: Copertura = ${t.n_covered}/${t.n_expected} (${pct(t.cp_kb)}), soglia ${fix(t.topic_threshold)}</h4>
                <div class="coverage-grid coverage-topic-grid">
            `;
            Object.entries(t.per_area).forEach(([area, e]) => {
                const missing = t.missing.filter((m) => m.area === area).map((m) => `
                    <span class="coverage-missing-topic">${esc(m.topic)} 
                        <span>(${fix(m.best_sim)})</span>
                    </span>`).join("");
                html += `
                    <article class="coverage-area-card coverage-topic-card">
                        <div class="coverage-area-heading"><h4>${esc(area)}</h4></div>
                        <dl class="coverage-area-metrics coverage-topic-metric">
                            <div><dt>C(area)</dt><dd>${e.covered}/${e.expected} (${pct(e.cp, 0)})</dd></div>
                        </dl>
                        <div class="coverage-topic-missing">
                            <span class="coverage-topic-label">Argomenti non coperti</span>
                            <div class="coverage-terms">${missing || '<span class="text-secondary small">Nessuno</span>'}</div>
                        </div>
                    </article>
                `;
            });
            html += "</div>";
        }
        $("sec-coverage").innerHTML = html;
    }

    function renderRedundancy(res) {
        const red = res.ridondanza, m = red.metrics;
        let html = `<p class="small text-secondary">Soglia τ = ${fix(m.threshold)} · ${m.redundant_chunks} chunk in ${m.n_groups} gruppo/i
            (max: ${m.max_group_size}) · quota eliminabile ${pct(m.redundancy_rate)} · coppie tra documenti diversi ${m.pairs_cross_doc},
            nello stesso documento ${m.pairs_same_doc}.</p>`;

        html += '<h4 class="h6">Sensibilità alla soglia</h4><div class="redundancy-sweep-grid">';
        red.sweep.forEach((row, i) => {
            const raw = red.sweep_raw[i];
            const selected = Math.abs(row.threshold - m.threshold) < 1e-9;
            html += `
                <article class="redundancy-sweep-card${selected ? ' is-selected' : ''}">
                    <h5>Soglia τ = ${fix(row.threshold)}</h5>
                    <dl>
                        <div><dt>R con filtro numeri</dt><dd>${pct(row.redundant_chunk_share)}</dd></div>
                        <div><dt>R formula pura</dt><dd>${pct(raw.redundant_chunk_share)}</dd></div>
                        <div><dt>Gruppi</dt><dd>${row.n_groups}</dd></div>
                    </dl>
                </article>
            `;
        });
        html += "</div>";

        if (red.groups.length) {
            html += `
                <h4 class="h6 mt-3">Gruppi di quasi-duplicati (primi ${red.groups.length})</h4>
                <div class="redundancy-groups-grid">
            `;
            red.groups.forEach((g, i) => {
                html += `
                    <details class="redundancy-group-card">
                        <summary>Gruppo ${i + 1}: ${g.size} chunk</summary>
                        <ul class="small mb-0 mt-1">` +
                    g.members.map((x) => `<li><code>${esc(x.id)}</code>: ${esc(x.text)}</li>`).join("") + 
                        '</ul></details>';
            });
            html += "</div>";
        } else {
            html += '<p class="text-secondary small mb-0">Nessun gruppo di quasi-duplicati alla soglia scelta.</p>';
        }
        $("sec-redundancy").innerHTML = html;
    }

    function relationBadge(r) {
        if (r.pending) return '<span class="badge text-bg-light border"><span class="spinner-border spinner-border-sm" style="width:.7rem;height:.7rem"></span> in attesa</span>';
        const map = {
            "contraddizione": "danger", 
            "equivalente": "success", 
            "complementare": "info", 
            "non correlato": "secondary"
        };
        if (r.relation === "invalid") return '<span class="badge text-bg-dark">risposta non valida</span>';
        if (!r.relation) return '<span class="badge text-bg-light border">non giudicata</span>';
        return `<span class="badge text-bg-${map[r.relation] || 'secondary'}">${esc(r.relation)}</span>`;
    }

    function renderCoherence(run, res) {
        const coh = res.coerenza, rows = coh.candidates || [], cm = coh.metrics || {};
        const planned = rows.filter((r) => r.to_judge || r.pending).length;
        const judged = rows.filter((r) => r.to_judge).length;

        let html = `
            <p class="small text-secondary">${cm.candidate_pairs || 0} coppie candidate (similarità ≥ soglia, testo non identico):
            ${cm.candidate_numeric_diff || 0} con numeri diversi, ${cm.candidates_cross_doc || 0} tra documenti diversi.</p>`;

        if ((cm.candidate_pairs || 0) === 0) {
            html += '<div class="alert alert-success py-2">Nessuna coppia candidata sopra soglia</div>';
        } else if (run.status === "judging" || (planned && judged < planned)) {
            const p = planned ? Math.round(100 * judged / planned) : 0;
            html += `
                <div class="mb-3">
                    <div class="small mb-1">Giudizio LLM: ${judged}/${planned} coppie</div>
                    <div class="progress" role="progressbar" aria-valuenow="${p}" aria-valuemin="0" aria-valuemax="100">
                        <div class="progress-bar progress-bar-striped progress-bar-animated" style="width:${p}%"></div>
                    </div>
                </div>
            `;
        }

        if (coh.C_pairs !== null && coh.C_pairs !== undefined) {
            const provisional = run.status === "judging" ? ' <span class="badge text-bg-warning">risultato momentaneo</span>' : "";
            html += `
                <div class="row g-3 mb-3">
                    <div class="col-md-3">
                        <div class="text-secondary small">C (coppie)</div>
                        <div class="fs-5">${pct(coh.C_pairs)}${provisional}</div>
                        <div class="small text-secondary">${coh.n_contradictions}/${coh.n_judged} coppie giudicate</div>
                    </div>
                    <div class="col-md-3">
                        <div class="text-secondary small">C (chunk)</div>
                        <div class="fs-5">${pct(coh.C_chunks)}</div>
                        <div class="small text-secondary">${coh.n_chunks_in_contradiction} chunk coinvolti</div>
                    </div>
                    <div class="col-md-3">
                        <div class="text-secondary small">Coerenza = 1 - C</div>
                        <div class="fs-5">${pct(coh.coerenza)}</div>
                    </div>
                    <div class="col-md-3">
                        <div class="text-secondary small">Candidati giudicati</div>
                        <div class="fs-5">${coh.judged_share === null || coh.judged_share === undefined ? "n/d" : pct(coh.judged_share, 0)}</div>
                    </div>
                </div>
            `;
        }

        const conflicts = coh.conflicts || [];
        if (conflicts.length) {
            html += `<h4 class="h6">Contraddizioni rilevate (${conflicts.length})</h4>`;
            conflicts.forEach((c) => {
                html += `
                    <div class="card border-danger mb-2">
                        <div class="card-body py-2">
                            <div class="small mb-1">
                                <code><var>${esc(c.a)}</var></code> vs <code><var>${esc(c.b)}</var></code> · similarità ${fix(c.sim)} 
                                ${c.cross_doc ? '<span class="badge text-bg-secondary">documenti diversi</span>' : ""}
                            </div>
                            <div class="row">
                                <div class="col-md-6 conflict-text">
                                    <strong><var>(a)</var></strong>: ${esc(c.text_a)}
                                </div>
                                <div class="col-md-6 conflict-text">
                                    <strong><var>(b)</var></strong>: ${esc(c.text_b)}
                                </div>
                            </div>
                            ${c.explanation ? `<div class="small mt-1 text-danger-emphasis">${esc(c.explanation)}</div>` : ""}<
                        /div>
                    </div>
                `;
            });
        }

        if (rows.length) {
            html += '<h4 class="h6 mt-3">Coppie candidate</h4><div class="candidate-pairs-grid">';
            rows.forEach((r) => {
                const tags = (r.cross_doc ? '<span class="badge text-bg-secondary me-1">documenti diversi</span>' : "") +
                    (r.numeric_diff ? '<span class="badge text-bg-warning me-1">numeri diversi</span>' : "");
                html += `
                    <article class="candidate-pair-card">
                        <div class="candidate-pair-heading">
                            <div class="candidate-pair-ids">
                                <code><var>${esc(r.a)}</var></code><span> vs </span>
                                <code><var>${esc(r.b)}</var></code>
                            </div>
                            <div class="candidate-pair-sim">
                                <span>Similarità</span><strong>${fix(r.sim)}</strong>
                            </div>
                        </div>
                        ${tags ? `<div class="candidate-pair-tags">${tags}</div>` : ""}
                        <div class="candidate-pair-texts">
                            <div class="pair-text"><strong><var>a</var>)</strong> ${esc(r.ta)}</div>
                            <div class="pair-text"><strong><var>b</var>)</strong> ${esc(r.tb)}</div>
                        </div>
                        <div class="candidate-pair-verdict">
                            <span class="candidate-pair-label">Output</span>
                            <div>${relationBadge(r)}${r.explanation ? `<div class="pair-text">${esc(r.explanation)}</div>` : ""}</div>
                        </div>
                    </article>
                `;
            });
            html += "</div>";
        }
        $("sec-coherence").innerHTML = html;
    }

    // Esecuzioni recenti
    async function loadRecent() {
        try {
            const resp = await fetch(API + "/runs", {cache: "no-store"});
            const runs = await resp.json();
            if (!runs.length) {
                $("recentRuns").innerHTML = '<div class="p-3 text-secondary small">Non è salvata alcuna esecuzione. Sii tu ad avviare la prima.</div>';
                return;
            }
            let html = '<div class="recent-runs-grid">';
            runs.forEach((r) => {
                const active = r.status === 'running' || r.status === 'judging';
                html += `
                    <article class="recent-run-card">
                        <div class="recent-run-heading">
                            <div><span class="recent-run-id">Run #${r.id}</span><h3>${esc(r.kb_name)}</h3></div>
                            ${statusBadge(r.status)}
                        </div>
                        <time class="recent-run-date">${esc(formatTimestamp(r.created_at))} UTC</time>
                        <dl class="recent-run-metrics">
                            <div><dt>Copertura</dt><dd><var>${pct(r.cp_kb)}</var></dd></div>
                            <div><dt>Ridondanza</dt><dd><var>${pct(r.redundancy_r)}</var></dd></div>
                            <div><dt>Coerenza</dt><dd><var>${pct(r.coherence)}</var></dd></div>
                        </dl>
                        <div class="recent-run-actions">
                            <button type="button" class="btn btn-sm btn-outline-primary" data-action="open" data-run="${r.id}" title="Apri i risultati">
                                <i class="bi bi-box-arrow-up-right"></i><span class="ms-1">Apri</span>
                            </button>
                            <button type="button" class="btn btn-sm btn-outline-danger" data-action="delete" data-run="${r.id}"
                                title="Elimina esecuzione" aria-label="Elimina esecuzione ${r.id}" ${active ? "disabled" : ""}>
                                <i class="bi bi-trash"></i>
                            </button>
                        </div>
                    </article>
                `;
            });
            $("recentRuns").innerHTML = html + "</div>";
        } catch (err) {
            $("recentRuns").innerHTML = '<div class="p-3 text-danger small">Impossibile caricare lo storico.</div>';
        }
    }
    
    let deleteRunId = null;
    let deleteRunModal = null;

    $("recentRuns").addEventListener("click", (event) => {
        const btn = event.target.closest("button[data-action][data-run]");
        if (!btn || btn.disabled) return;
        const id = Number(btn.dataset.run);
        if (btn.dataset.action === "open") {
            openRun(id);
            return;
        }
        if (btn.dataset.action !== "delete") return;
        deleteRunId = id;
        $("deleteRunModalMessage").textContent = `L'esecuzione #${id} ed i suoi risultati associati verrano eliminati. Sicuro di procedere?`;
        $("deleteRunModalError").hidden = true;
        deleteRunModal = bootstrap.Modal.getOrCreateInstance($("deleteRunModal"));
        deleteRunModal.show();
    });
    $("confirmDeleteRunBtn").addEventListener("click", async () => {
        if (!deleteRunId) return;
        const id = deleteRunId;
        $("confirmDeleteRunBtn").disabled = true;
        $("deleteRunSpinner").hidden = false;
        $("deleteRunIcon").hidden = true;
        $("deleteRunLabel").textContent = "Eliminazione in corso...";
        $("deleteRunModalError").hidden = true;
        try {
            const resp = await fetch(`${API}/runs/${id}`, {method: "DELETE"});
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.error || "Impossibile eliminare l'esecuzione.");
            if (id === activeRun) {
                clearTimeout(timer);
                activeRun = null;
                $("results").hidden = true;
                const url = new URL(location.href);
                url.searchParams.delete("run");
                history.replaceState(null, "", url.pathname + url.search + url.hash);
                setBusy(false);
            }
            deleteRunModal.hide();
            loadRecent();
        } catch (err) {
            $("deleteRunModalError").textContent = err.message;
            $("deleteRunModalError").hidden = false;
        } finally {
            $("confirmDeleteRunBtn").disabled = false;
            $("deleteRunSpinner").hidden = true;
            $("deleteRunIcon").hidden = false;
            $("deleteRunLabel").textContent = "Elimina";
        }
    });
    $("deleteRunModal").addEventListener("hidden.bs.modal", () => {
        deleteRunId = null;
    });

    // Avvio pagina
    loadRecent();
    const requested = Number(new URLSearchParams(location.search).get("run"));
    if (Number.isInteger(requested) && requested > 0) openRun(requested);

}) ();

